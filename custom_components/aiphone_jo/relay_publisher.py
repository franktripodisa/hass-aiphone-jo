"""Publisher connection of each monitoring session, opened as the official app does.

The app sends a real offer with ``STA_RELAY_REQ`` (30001) and completes ICE
then DTLS with the relay's answer before ``MNT_REQ`` (23021). The library does
the same with :class:`AiortcRelayPublisher`; this keeps what the last one did
(answer ``a=setup``, ICE and DTLS durations, final state) for the journal.
Nothing in it identifies the installation: no address, only counts, durations
and fixed words.

That connection is the app's voice towards the station (PCMU, ``sendonly``).
Nothing is sent on it until someone talks from the live view: from then on it
carries the microphone, or silence, until the session ends.
"""

from __future__ import annotations

import contextlib
from typing import Any

from .vendor.aiphone_jo.publisher import AiortcRelayPublisher
from .voice import VoiceTrack


class VoicePublisher(AiortcRelayPublisher):
    """Publisher connection that can carry our voice."""

    def __init__(self, publishers: RelayPublishers) -> None:
        """Initialize."""
        super().__init__()
        self._publishers = publishers
        self.voice: VoiceTrack | None = None
        self.connected = False

    async def connect(self, answer: str) -> None:
        """Connect; a renewed session goes on carrying the voice."""
        await super().connect(answer)
        self.connected = True
        if self._publishers.talking:
            self.speak()

    def speak(self) -> None:
        """Send the voice from now on, until the session ends."""
        if self.voice is not None or self._pc is None or not self.connected:
            return
        self.voice = VoiceTrack()
        self._pc.getSenders()[0].replaceTrack(self.voice)

    async def async_packets(self) -> int | None:
        """Packets sent to the relay."""
        pc = self._pc
        if pc is None:
            return None
        with contextlib.suppress(Exception):
            return sum(
                item.packetsSent
                for item in (await pc.getStats()).values()
                if item.type == "outbound-rtp"
            )
        return None

    async def close(self) -> None:
        """Close the connection."""
        self.connected = False
        await super().close()


class RelayPublishers:
    """Factory given to the client; remembers the last publisher connection."""

    def __init__(self) -> None:
        """Initialize."""
        self._last: VoicePublisher | None = None
        self.current: VoicePublisher | None = None
        # True while someone talks: the next session then carries the voice too.
        self.talking = False

    def create(self) -> AiortcRelayPublisher:
        """New publisher connection, for one monitoring session."""
        self._last = self.current = VoicePublisher(self)
        return self._last

    def take_trace(self) -> dict[str, Any] | None:
        """What the last publisher connection did, once (None without one)."""
        last, self._last = self._last, None
        if last is None:
            return None
        return dict(last.trace)

    def talk(self, talking: bool) -> None:
        """Someone starts or stops talking from the live view."""
        self.talking = talking
        if talking and self.current is not None:
            self.current.speak()

    def feed(self, data: bytes) -> None:
        """Microphone audio (16-bit mono, 8 kHz) for the session in progress."""
        if self.current is not None and self.current.voice is not None:
            self.current.voice.feed(data)
