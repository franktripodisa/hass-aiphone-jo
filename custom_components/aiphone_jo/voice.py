"""Our voice towards the entrance station during an answered call.

The official app sends microphone audio from the moment a call is picked up,
silence included. go2rtc only sends when a browser gives it a microphone, so an
answered call stayed mute: a JO-1MDW hung up 15 seconds after the pick-up, and
the relay dropped the talk path before that. This module keeps the connection to
the station itself: it sends a continuous PCMU stream, silence until microphone
audio arrives, and go2rtc only delivers the microphone to it, locally.

Nothing it reports identifies the installation: states, durations and counts.
"""

from __future__ import annotations

import asyncio
import contextlib
import fractions
import logging
import time
from collections.abc import Callable
from typing import Any

from aiortc import (
    RTCConfiguration,
    RTCPeerConnection,
    RTCRtpReceiver,
    RTCRtpSender,
    RTCSessionDescription,
)
from aiortc.jitterbuffer import JitterBuffer
from aiortc.mediastreams import MediaStreamError, MediaStreamTrack
from av import AudioFrame, AudioResampler, CodecContext, Packet

from .vendor.aiphone_jo.sdp import _rename, media_sections

_LOGGER = logging.getLogger(__name__)

SAMPLE_RATE = 8000
FRAME_SAMPLES = 160  # 20 ms, as WebRTC phones send PCMU.
FRAME_BYTES = FRAME_SAMPLES * 2
FRAME_TIME = FRAME_SAMPLES / SAMPLE_RATE
BYTES_PER_SECOND = SAMPLE_RATE * 2
# Microphone audio kept before it is sent, against uneven arrival: go2rtc groups
# PCMU in packets of 128 ms. Beyond the maximum the oldest is dropped, so that the
# delay never builds up.
BUFFER_START = int(BYTES_PER_SECOND * 0.2)
BUFFER_MAX = int(BYTES_PER_SECOND * 0.6)
# Late by more than this, frames are skipped rather than sent in a burst.
MAX_LATE = 0.2
# The relay's answers complete ICE and DTLS in about 0.2 s.
CONNECT_WAIT = 3.0
# States of a connection that ended.
GONE = ("failed", "closed")


def _configuration() -> RTCConfiguration:
    # Local candidates only: aiortc would otherwise contact a public STUN server.
    return RTCConfiguration(iceServers=[])


def _release_at_once(receiver: RTCRtpReceiver) -> None:
    """Do not hold back received packets.

    aiortc keeps 4 packets against reordering, half a second with go2rtc's
    packets, which come from the same host, in order. If aiortc changes this
    internal, the microphone is only later.
    """
    name = "_RTCRtpReceiver__jitter_buffer"
    if hasattr(receiver, name):
        setattr(receiver, name, JitterBuffer(capacity=16, prefetch=0))


def _one_fingerprint(sdp: str) -> str:
    """Keep the sha-256 fingerprint: the app and go2rtc send no other."""
    return "".join(
        line
        for line in sdp.splitlines(keepends=True)
        if not line.startswith(("a=fingerprint:sha-384", "a=fingerprint:sha-512"))
    )


class VoiceTrack(MediaStreamTrack):
    """Continuous audio: the microphone when it speaks, silence otherwise.

    It gives encoded packets: aiortc encodes frames in Home Assistant's shared
    worker threads, where they wait their turn. In a test with those threads
    busy, most of our packets never left.
    """

    kind = "audio"

    def __init__(self) -> None:
        """Initialize."""
        super().__init__()
        self._buffer = bytearray()
        self._playing = False
        self._started: float | None = None
        self._count = 0
        self.voice_frames = 0
        self._encoder = CodecContext.create("pcm_mulaw", "w")
        self._encoder.sample_rate = SAMPLE_RATE
        self._encoder.layout = "mono"
        self._encoder.format = "s16"

    def feed(self, data: bytes) -> None:
        """Add microphone audio (16-bit mono, 8 kHz)."""
        self._buffer += data
        if len(self._buffer) > BUFFER_MAX:
            del self._buffer[: len(self._buffer) - BUFFER_START]

    def _next(self) -> bytes:
        if not self._playing and len(self._buffer) >= BUFFER_START:
            self._playing = True
        if self._playing and len(self._buffer) >= FRAME_BYTES:
            data = bytes(self._buffer[:FRAME_BYTES])
            del self._buffer[:FRAME_BYTES]
            self.voice_frames += 1
            return data
        self._playing = False
        return bytes(FRAME_BYTES)

    def _encode(self, data: bytes) -> bytes:
        frame = AudioFrame(format="s16", layout="mono", samples=FRAME_SAMPLES)
        frame.planes[0].update(data)
        frame.sample_rate = SAMPLE_RATE
        return b"".join(bytes(packet) for packet in self._encoder.encode(frame))

    async def recv(self) -> Packet:
        """Next 20 ms, in real time."""
        if self.readyState != "live":
            raise MediaStreamError
        now = time.monotonic()
        if self._started is None:
            self._started = now
        due = self._started + self._count * FRAME_TIME
        if now - due > MAX_LATE:
            self._count += int((now - due) / FRAME_TIME)
        elif due > now:
            await asyncio.sleep(due - now)
        packet = Packet(self._encode(self._next()))
        packet.pts = packet.dts = self._count * FRAME_SAMPLES
        packet.time_base = fractions.Fraction(1, SAMPLE_RATE)
        self._count += 1
        return packet


class StationVoice:
    """Sends our voice to the station; receives the microphone from go2rtc."""

    def __init__(self, feed: Callable[[bytes], None] | None = None) -> None:
        """Initialize; ``feed`` gets the microphone instead of our own track."""
        self._created = time.monotonic()
        self._track = VoiceTrack()
        self._feed = feed or self._track.feed
        self._station: RTCPeerConnection | None = None
        self._microphone: RTCPeerConnection | None = None
        self._reader: asyncio.Task[None] | None = None
        self._connected = asyncio.Event()
        # Set while no microphone is connected (or about to be).
        self._microphone_gone = asyncio.Event()
        self._microphone_gone.set()
        self._closed = False
        self._packets: int | None = None
        self._reports: int | None = None
        # What the connections did, by time, for the diagnostics.
        self._timeline: list[str] = []

    def _note(self, text: str) -> None:
        self._timeline.append(f"{time.monotonic() - self._created:.1f} s {text}")
        del self._timeline[:-20]

    def _follow(self, pc: RTCPeerConnection, name: str) -> None:
        def changed() -> None:
            self._note(f"{name} {pc.connectionState}")
            if pc is not self._station:
                if pc is self._microphone and pc.connectionState in GONE:
                    self._microphone_gone.set()
                return
            if pc.connectionState == "connected":
                self._connected.set()
            elif pc.connectionState in GONE and not self._closed:
                _LOGGER.warning(
                    "The voice path to the station ended (%s) during the call",
                    pc.connectionState,
                )

        pc.on("connectionstatechange", changed)

    # ----------------------------------------------------------- station

    async def async_offer(self) -> str:
        """Offer of one PCMU section we send, candidates included."""
        pc = RTCPeerConnection(_configuration())
        self._station = pc
        self._follow(pc, "station")
        transceiver = pc.addTransceiver(self._track, direction="sendonly")
        transceiver.setCodecPreferences(
            [
                codec
                for codec in RTCRtpSender.getCapabilities("audio").codecs
                if codec.mimeType.lower() == "audio/pcmu"
            ]
        )
        await pc.setLocalDescription(await pc.createOffer())
        self._note("offer ready")
        return _one_fingerprint(pc.localDescription.sdp)

    async def async_connect(self, answer: str) -> bool:
        """Apply the station's answer; True once the voice path is open.

        The path may still open after a False: nothing is torn down.
        """
        pc = self._station
        if pc is None:
            raise ValueError("No offer was made")
        self._note("answer received")
        [offered] = media_sections(pc.localDescription.sdp)
        answered = media_sections(answer)
        if len(answered) != 1 or answered[0].port == 0:
            raise ValueError("The station refused the voice path")
        if (mid := answered[0].mid) is not None and mid != offered.mid:
            answer = _rename(answer, {mid: str(offered.mid)})
        try:
            await pc.setRemoteDescription(
                RTCSessionDescription(sdp=answer, type="answer")
            )
        except Exception as err:
            # aiortc raises many types on an answer it cannot use.
            raise ValueError(f"Unusable answer: {type(err).__name__}") from err
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(CONNECT_WAIT):
                await self._connected.wait()
        return self._connected.is_set()

    # -------------------------------------------------------- microphone

    async def async_microphone(self, offer: str) -> str:
        """Answer go2rtc, which delivers the microphone (one sendonly section)."""
        await self._async_drop_microphone()
        if self._closed:
            raise ValueError("The call has ended")
        pc = RTCPeerConnection(_configuration())
        self._microphone = pc
        self._microphone_gone.clear()
        self._follow(pc, "microphone")

        def on_track(track: MediaStreamTrack) -> None:
            self._reader = asyncio.ensure_future(self._async_read(track))

        pc.on("track", on_track)
        try:
            await pc.setRemoteDescription(
                RTCSessionDescription(sdp=offer, type="offer")
            )
            for transceiver in pc.getTransceivers():
                _release_at_once(transceiver.receiver)
            await pc.setLocalDescription(await pc.createAnswer())
        except Exception as err:
            self._microphone_gone.set()
            raise ValueError(f"Unusable offer: {type(err).__name__}") from err
        return _one_fingerprint(pc.localDescription.sdp)

    async def async_wait_microphone_gone(self) -> None:
        """Return once go2rtc stopped delivering the microphone.

        It closes its signaling as soon as the connection is open: only the
        connection itself tells.
        """
        await self._microphone_gone.wait()

    async def _async_read(self, track: MediaStreamTrack) -> None:
        resampler = AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
        heard = False
        with contextlib.suppress(MediaStreamError):
            while True:
                frame = await track.recv()
                if not heard:
                    heard = True
                    self._note("microphone audio")
                for part in resampler.resample(frame):
                    self._feed(bytes(part.planes[0])[: part.samples * 2])

    async def _async_drop_microphone(self) -> None:
        reader, self._reader = self._reader, None
        if reader is not None:
            reader.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await reader
        pc, self._microphone = self._microphone, None
        self._microphone_gone.set()
        if pc is not None:
            await pc.close()

    # -------------------------------------------------------------- end

    async def _async_count(self) -> None:
        """Packets sent, and whether the station's side reports receiving them."""
        if self._station is None:
            return
        with contextlib.suppress(Exception):
            stats = (await self._station.getStats()).values()
            self._packets = sum(
                item.packetsSent for item in stats if item.type == "outbound-rtp"
            )
            self._reports = sum(item.type == "remote-inbound-rtp" for item in stats)

    async def async_report(self) -> dict[str, Any]:
        """What the voice path did, for the diagnostics (no address)."""
        if not self._closed:
            await self._async_count()
        return {
            "opened": self._connected.is_set(),
            "packets_sent": self._packets,
            "receipts": self._reports,
            "voice_frames": self._track.voice_frames,
            "timeline": list(self._timeline),
        }

    async def async_close(self) -> None:
        """Close both connections (end of the call)."""
        if self._closed:
            return
        await self._async_count()
        self._closed = True
        self._note("closed")
        await self._async_drop_microphone()
        self._track.stop()
        if self._station is not None:
            await self._station.close()
