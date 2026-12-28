"""Tests for our voice towards the station, with real local connections."""

from __future__ import annotations

import asyncio
import fractions
import threading
import time
from collections.abc import AsyncIterator, Callable

import pytest
from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription
from aiortc.mediastreams import MediaStreamError, MediaStreamTrack
from av import AudioFrame, CodecContext, Packet

from custom_components.aiphone_jo import voice as voice_module
from custom_components.aiphone_jo.vendor.aiphone_jo.sdp import media_sections
from custom_components.aiphone_jo.voice import (
    BUFFER_MAX,
    BUFFER_START,
    FRAME_BYTES,
    StationVoice,
    VoiceTrack,
)

LOUD = (8000).to_bytes(2, "little", signed=True)


def _loudest(frame: AudioFrame | Packet) -> int:
    if isinstance(frame, Packet):
        decoder = CodecContext.create("pcm_mulaw", "r")
        decoder.sample_rate = 8000
        decoder.layout = "mono"
        assert frame.size == 160
        [frame] = decoder.decode(Packet(bytes(frame)))
    data = bytes(frame.planes[0])[: frame.samples * 2]
    return max(abs(sample) for sample in memoryview(data).cast("h"))


async def _until(condition: Callable[[], bool], seconds: float = 5) -> None:
    async with asyncio.timeout(seconds):
        while not condition():
            await asyncio.sleep(0.02)


class Station:
    """The station's side: receives our voice."""

    def __init__(self) -> None:
        self.pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        self.levels: list[int] = []
        self.pc.on("track", self._track)

    def _track(self, track: MediaStreamTrack) -> None:
        self._reader = asyncio.ensure_future(self._read(track))

    async def _read(self, track: MediaStreamTrack) -> None:
        while True:
            try:
                self.levels.append(_loudest(await track.recv()))
            except MediaStreamError:
                return

    async def answer(self, offer: str) -> str:
        await self.pc.setRemoteDescription(RTCSessionDescription(offer, "offer"))
        await self.pc.setLocalDescription(await self.pc.createAnswer())
        return self.pc.localDescription.sdp


class Microphone(MediaStreamTrack):
    """A steady loud sound."""

    kind = "audio"

    def __init__(self) -> None:
        super().__init__()
        self._count = 0
        self._started = time.monotonic()

    async def recv(self) -> AudioFrame:
        delay = self._started + self._count * 0.02 - time.monotonic()
        await asyncio.sleep(max(delay, 0))
        frame = AudioFrame(format="s16", layout="mono", samples=160)
        frame.planes[0].update(LOUD * 160)
        frame.sample_rate = 8000
        frame.pts = self._count * 160
        frame.time_base = fractions.Fraction(1, 8000)
        self._count += 1
        return frame


@pytest.fixture(autouse=True)
def loopback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Connect over the loopback address (tests have no other network)."""
    monkeypatch.setattr(
        "aioice.ice.get_host_addresses", lambda *args, **kwargs: ["127.0.0.1"]
    )


@pytest.fixture
async def station(socket_enabled: None) -> AsyncIterator[Station]:
    """Station side."""
    side = Station()
    yield side
    await side.pc.close()


@pytest.fixture
async def voice(socket_enabled: None) -> AsyncIterator[StationVoice]:
    """Our side."""
    path = StationVoice()
    yield path
    await path.async_close()


# ------------------------------------------------------------------ track


async def test_track_is_never_silent_on_the_wire() -> None:
    """Without a microphone, 20 ms frames of silence flow in real time."""
    track = VoiceTrack()
    started = time.monotonic()
    frames = [await track.recv() for _ in range(26)]
    assert 0.45 < time.monotonic() - started < 1.5
    assert [frame.pts for frame in frames[:3]] == [0, 160, 320]
    assert max(map(_loudest, frames)) == 0
    assert track.voice_frames == 0
    track.stop()
    with pytest.raises(MediaStreamError):
        await track.recv()


async def test_track_plays_the_microphone_then_silence() -> None:
    """Microphone audio replaces silence once there is enough of it."""
    track = VoiceTrack()
    track.feed(LOUD * (BUFFER_START // 2 - 1))
    assert _loudest(await track.recv()) == 0
    track.feed(LOUD)
    count = BUFFER_START // FRAME_BYTES
    levels = [_loudest(await track.recv()) for _ in range(count + 1)]
    assert all(7000 < level < 9000 for level in levels[:count])
    assert levels[count] == 0
    assert track.voice_frames == count


async def test_track_does_not_build_up_delay() -> None:
    """Too much buffered audio is dropped, oldest first."""
    track = VoiceTrack()
    track.feed(bytes(BUFFER_MAX))
    assert len(track._buffer) == BUFFER_MAX
    track.feed(LOUD * (BUFFER_START // 2))
    assert len(track._buffer) == BUFFER_START
    assert _loudest(await track.recv()) > 7000


async def test_track_skips_after_a_stall() -> None:
    """After Home Assistant was blocked, frames do not leave in a burst."""
    track = VoiceTrack()
    await track.recv()
    track._started -= 1.0
    frame = await track.recv()
    assert frame.pts >= 45 * 160


# ---------------------------------------------------------------- station


async def test_station_hears_silence_then_microphone(
    station: Station, voice: StationVoice
) -> None:
    """The station gets a continuous stream, then the microphone in it."""
    offer = await voice.async_offer()
    [section] = media_sections(offer)
    assert (section.kind, section.direction, section.formats) == (
        "audio",
        "sendonly",
        ("0",),
    )
    assert offer.count("a=fingerprint:sha-256") == 1
    assert "sha-384" not in offer and "sha-512" not in offer
    assert "a=candidate:" in offer
    assert await voice.async_connect(await station.answer(offer))
    await _until(lambda: len(station.levels) >= 25)
    assert max(station.levels) == 0

    # go2rtc delivers a microphone, then goes away.
    browser = RTCPeerConnection(RTCConfiguration(iceServers=[]))
    browser.addTransceiver(Microphone(), direction="sendonly")
    await browser.setLocalDescription(await browser.createOffer())
    answer = await voice.async_microphone(browser.localDescription.sdp)
    await browser.setRemoteDescription(RTCSessionDescription(answer, "answer"))
    await _until(lambda: station.levels[-1] > 4000)
    await browser.close()
    await _until(lambda: station.levels[-1] == 0)
    count = len(station.levels)
    await _until(lambda: len(station.levels) >= count + 10)

    await voice.async_close()
    report = await voice.async_report()
    assert report["opened"] is True
    assert report["packets_sent"] >= 35
    assert report["voice_frames"] > 0
    timeline = " | ".join(report["timeline"])
    for step in ("station connected", "microphone audio", "closed"):
        assert step in timeline
    # Nothing that identifies the installation.
    assert "candidate" not in timeline and "IN IP4" not in timeline


async def test_station_uses_its_own_mid(station: Station, voice: StationVoice) -> None:
    """An answer naming the section differently is still applied."""
    answer = await station.answer(await voice.async_offer())
    answer = answer.replace("a=mid:0", "a=mid:7").replace("BUNDLE 0", "BUNDLE 7")
    assert await voice.async_connect(answer)


async def test_unusable_answers(
    station: Station, voice: StationVoice, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refusal is an error; a silent peer only a False."""
    monkeypatch.setattr(voice_module, "CONNECT_WAIT", 0.2)
    with pytest.raises(ValueError):
        await voice.async_connect("v=0\r\n")
    answer = await station.answer(await voice.async_offer())
    port = media_sections(answer)[0].port
    with pytest.raises(ValueError, match="refused"):
        await voice.async_connect(answer.replace(f"m=audio {port} ", "m=audio 0 "))
    await station.pc.close()
    assert not await voice.async_connect(answer)
    assert (await voice.async_report())["opened"] is False


async def test_no_microphone_after_the_call(voice: StationVoice) -> None:
    """A late dial from go2rtc is refused; closing twice is harmless."""
    await voice.async_close()
    await voice.async_close()
    with pytest.raises(ValueError, match="ended"):
        await voice.async_microphone("v=0\r\n")


async def test_busy_workers_do_not_hold_the_voice_back(
    station: Station, voice: StationVoice
) -> None:
    """Our packets leave on time while Home Assistant's worker threads are busy."""
    loop = asyncio.get_running_loop()
    stop = threading.Event()
    jobs = [loop.run_in_executor(None, stop.wait, 10) for _ in range(80)]
    try:
        assert await voice.async_connect(
            await station.answer(await voice.async_offer())
        )
        await asyncio.sleep(1)
        report = await voice.async_report()
        assert report["packets_sent"] >= 40
    finally:
        stop.set()
        await asyncio.gather(*jobs)
