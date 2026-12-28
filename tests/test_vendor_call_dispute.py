"""A 25001 naming another client only counts once that client picks up."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from custom_components.aiphone_jo.vendor.aiphone_jo import client as library
from custom_components.aiphone_jo.vendor.aiphone_jo.client import AiphoneJoClient
from custom_components.aiphone_jo.vendor.aiphone_jo.exceptions import (
    CallAnsweredElsewhereError,
)
from custom_components.aiphone_jo.vendor.aiphone_jo.models import (
    CallEndReason,
    CallStatus,
)

OWN, STATION, OTHER = "own-client", "station-client", "phone-client"


class _Cloud:
    """Client whose cloud is replaced by scripted answers of the station."""

    def __init__(
        self, monkeypatch: pytest.MonkeyPatch, *, named: str, pick_up: int = 200
    ) -> None:
        monkeypatch.setattr(library, "OTHER_PICK_UP_WAIT", 0.2)
        monkeypatch.setattr(library, "header", lambda message: message["HEADER"])
        monkeypatch.setattr(library, "body", lambda message: message.get("BODY", {}))
        self.client = AiphoneJoClient(
            SimpleNamespace(client_id=OWN, send_topic="t")  # type: ignore[arg-type]
        )
        self.client._connection = SimpleNamespace()  # type: ignore[assignment]
        self.named, self.pick_up = named, pick_up
        self.sent: list[str] = []
        self.publishes: list[str] = []
        self.on_reply: Any = None
        monkeypatch.setattr(self.client, "request", self._request)
        monkeypatch.setattr(self.client, "publish", self._publish)
        monkeypatch.setattr(
            library,
            "build_call_signal",
            lambda _c, signal, _cid, call_kind=None: SimpleNamespace(
                label=signal.name,
                reply_mid={"REPLY": "25001", "START": "24008"}.get(signal.name),
            ),
        )
        monkeypatch.setattr(
            library,
            "build_relay_request",
            lambda command, *_a, **_k: SimpleNamespace(
                label=command.name, reply_mid="31"
            ),
        )
        self.receive("23001", CLIID=STATION, CKIND=1, TMID=1)

    def receive(self, mid: str, **head: Any) -> dict[str, Any]:
        message = {"HEADER": {"MID": mid, "CID": "cid", **head}}
        self.client._track_call(message, "t")
        return message

    async def _request(self, message: Any, **_kwargs: Any) -> dict[str, Any]:
        self.sent.append(message.label)
        if message.label == "REPLY":
            answer = self.receive("25001", RSLT=0, PCLIID=self.named)
            if self.on_reply is not None:
                asyncio.get_running_loop().call_later(0.05, self.on_reply)
            return answer
        if message.label == "START":
            self.receive("23004", RSLT=0)
            return self.receive("24008", RSLT=self.pick_up)
        return {"HEADER": {"RSLT": 200}, "BODY": {"SDP": "v=0"}}

    async def _publish(self, message: Any) -> None:
        self.publishes.append(message.label)

    async def answer(self) -> Any:
        async def negotiate(_offer: str) -> str:
            return "v=0"

        return await self.client.answer_call(None, negotiate)


async def test_named_first_picks_up(monkeypatch: pytest.MonkeyPatch) -> None:
    """The usual case: no wait, and our own 23004 keeps the call."""
    cloud = _Cloud(monkeypatch, named=OWN)
    session = await cloud.answer()
    assert session.active
    assert not session.disputed
    call = cloud.client.current_call
    assert call is not None
    assert call.status is CallStatus.TALKING
    assert [s.named for s in call.signals if s.mid == "25001"] == ["us"]


async def test_other_named_without_pick_up(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Nobody picks up: we do, and the log names nobody by its id."""
    cloud = _Cloud(monkeypatch, named=OTHER)
    session = await cloud.answer()
    assert session.active
    assert session.disputed
    assert cloud.client.current_call.status is CallStatus.TALKING
    assert "another client first (other)" in caplog.text
    assert OTHER not in caplog.text


async def test_other_named_picks_up(monkeypatch: pytest.MonkeyPatch) -> None:
    """The other phone picks up: the station stops the ringing and we leave."""
    cloud = _Cloud(monkeypatch, named=OTHER)
    cloud.on_reply = lambda: cloud.receive("23004", RSLT=0)
    with pytest.raises(CallAnsweredElsewhereError):
        await cloud.answer()
    await asyncio.sleep(0)
    assert "START" not in cloud.sent
    assert cloud.client.current_call.end_reason is CallEndReason.ANSWERED_ELSEWHERE
    assert cloud.client.active_session is None


async def test_station_refuses_disputed_pick_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The station keeps the call for the client it named."""
    cloud = _Cloud(monkeypatch, named=OTHER, pick_up=486)
    with pytest.raises(CallAnsweredElsewhereError):
        await cloud.answer()
    assert cloud.sent.count("START") == 1
    assert cloud.client.current_call.end_reason is CallEndReason.ANSWERED_ELSEWHERE
    assert cloud.client.active_session is None


@pytest.mark.parametrize(
    ("named", "expected"),
    [
        (OWN, "us"),
        (OWN.upper(), "us, written differently"),
        (f"{OWN}-2", "partly us"),
        (STATION, "station"),
        (OTHER, "other"),
        ("", "nobody"),
    ],
)
async def test_named(
    monkeypatch: pytest.MonkeyPatch, named: str, expected: str
) -> None:
    """Who the 25001 names, in words that hold no identifier."""
    cloud = _Cloud(monkeypatch, named=named)
    call = cloud.client.current_call
    assert cloud.client._named(call, {"PCLIID": named}) == expected
