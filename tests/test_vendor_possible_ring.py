"""A ring the station does not announce to the client that monitors it."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from custom_components.aiphone_jo.vendor.aiphone_jo import client as library
from custom_components.aiphone_jo.vendor.aiphone_jo.client import AiphoneJoClient
from custom_components.aiphone_jo.vendor.aiphone_jo.exceptions import (
    CommandRejectedError,
)
from custom_components.aiphone_jo.vendor.aiphone_jo.models import (
    PossibleRingEvent,
    RingEvent,
)

GATE = 101


class _Station:
    """Client whose cloud is replaced by scripted answers of the station."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(library, "header", lambda message: message["HEADER"])
        monkeypatch.setattr(library, "body", lambda message: message.get("BODY", {}))
        self.cids = 0

        def relay(command: Any, *_a: Any, cid: str = "", **_k: Any) -> Any:
            if not cid:
                self.cids += 1
                cid = f"cid-{self.cids}"
            return SimpleNamespace(label=command.name, header={"CID": cid})

        monkeypatch.setattr(library, "build_relay_request", relay)
        monkeypatch.setattr(
            library,
            "build_monitor_request",
            lambda *_a: SimpleNamespace(label="MONITOR", header={}),
        )
        for name in ("build_disconnect_reply", "build_disconnect_request"):
            monkeypatch.setattr(
                library, name, lambda *_a: SimpleNamespace(label="BYE", header={})
            )
        self.client = AiphoneJoClient(
            SimpleNamespace(client_id="own", send_topic="t")  # type: ignore[arg-type]
        )
        self.client._connection = SimpleNamespace()  # type: ignore[assignment]
        self.monitor = 200
        self.events: list[Any] = []
        self.client.add_listener(self.events.append)
        monkeypatch.setattr(self.client, "request", self._request)
        monkeypatch.setattr(self.client, "publish", self._publish)

    async def _request(self, message: Any, **_kwargs: Any) -> dict[str, Any]:
        rslt = self.monitor if message.label == "MONITOR" else 200
        return {"HEADER": {"RSLT": rslt}, "BODY": {"SDP": "v=0"}}

    async def _publish(self, message: Any) -> None:
        """Nothing to answer."""

    async def look(self) -> Any:
        return await self.client.start_monitor(GATE)

    async def cut(self, session: Any) -> None:
        message = {"HEADER": {"MID": "23003", "CID": session.cid}}
        self.client._on_station_disconnect(message)
        await asyncio.sleep(0)
        await session.close()

    @property
    def possible(self) -> list[int]:
        return [e.term_id for e in self.events if isinstance(e, PossibleRingEvent)]


async def test_cut_short_then_refused(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """What a JO-1MDW did twice: reported once, however often it refuses."""
    station = _Station(monkeypatch)
    await station.cut(await station.look())
    assert not station.possible
    station.monitor = 480
    for _ in range(3):
        with pytest.raises(CommandRejectedError):
            await station.look()
    assert station.possible == [GATE]
    assert not [e for e in station.events if isinstance(e, RingEvent)]
    assert "sent no ring message" in caplog.text


async def test_normal_end_then_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """The usual end after about 60 s says nothing of a ring."""
    station = _Station(monkeypatch)
    monkeypatch.setattr(library, "EARLY_MONITOR_END", -1.0)
    await station.cut(await station.look())
    station.monitor = 480
    with pytest.raises(CommandRejectedError):
        await station.look()
    assert not station.possible


async def test_cut_short_then_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    """The station shows the picture again: nobody rings."""
    station = _Station(monkeypatch)
    await station.cut(await station.look())
    await (await station.look()).close()
    station.monitor = 480
    with pytest.raises(CommandRejectedError):
        await station.look()
    assert not station.possible


async def test_refused_much_later(monkeypatch: pytest.MonkeyPatch) -> None:
    """A refusal long after the cut is not linked to it."""
    station = _Station(monkeypatch)
    monkeypatch.setattr(library, "EARLY_END_MEMORY", -1.0)
    await station.cut(await station.look())
    station.monitor = 480
    with pytest.raises(CommandRejectedError):
        await station.look()
    assert not station.possible


async def test_announced_ring_is_not_doubled(monkeypatch: pytest.MonkeyPatch) -> None:
    """The station did send its ring message: a ring, and nothing more."""
    station = _Station(monkeypatch)
    await station.cut(await station.look())
    station.client._track_call(
        {"HEADER": {"MID": "23001", "CID": "ring", "CLIID": "s", "TMID": GATE}}, "t"
    )
    station.monitor = 480
    with pytest.raises(CommandRejectedError):
        await station.look()
    assert not station.possible
    assert len([e for e in station.events if isinstance(e, RingEvent)]) == 1
    station.client._call_timer.cancel()  # type: ignore[union-attr]


async def test_ring_during_a_session(monkeypatch: pytest.MonkeyPatch) -> None:
    """A ring message received while a picture is open is a ring like any other."""
    station = _Station(monkeypatch)
    await station.look()
    station.client._track_call(
        {"HEADER": {"MID": "23001", "CID": "ring", "CLIID": "s", "TMID": GATE}}, "t"
    )
    assert len([e for e in station.events if isinstance(e, RingEvent)]) == 1
    station.client._call_timer.cancel()  # type: ignore[union-attr]
