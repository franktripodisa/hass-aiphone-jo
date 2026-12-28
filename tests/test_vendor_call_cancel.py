"""The station's 23004 after our own answer only stops the ringing."""

from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from custom_components.aiphone_jo.vendor.aiphone_jo.client import (
    AiphoneJoClient,
    CallSession,
)
from custom_components.aiphone_jo.vendor.aiphone_jo.models import (
    CallStatus,
    IncomingCall,
)


def _message(mid: str) -> dict:
    return {"HEADER": {"MID": mid, "CID": "cid-1", "CLIID": "station"}}


@pytest.fixture
def engaged(monkeypatch: pytest.MonkeyPatch):
    module = "custom_components.aiphone_jo.vendor.aiphone_jo.client.header"
    monkeypatch.setattr(module, lambda message: message["HEADER"])
    call = IncomingCall(
        cid="cid-1",
        station_client_id="station",
        display_name="",
        display_name_2="",
        call_kind=1,
        term_kind=None,
        term_id=101,
        topic="t",
        ringing_at=datetime.now().astimezone(),
    )
    session = MagicMock(spec=CallSession)
    session.active = True
    session.cid = "cid-1"
    session.cor_cli_id = "x"
    session._replied = False
    session.first_answer = None
    client = SimpleNamespace(
        _call=call,
        _session=session,
        _credentials=SimpleNamespace(client_id="own"),
        _detach_session=MagicMock(),
        _spawn=MagicMock(),
        _answer_engaged_cancel=MagicMock(),
        _end_call=MagicMock(),
    )

    def track(mid: str) -> None:
        AiphoneJoClient._track_call(client, _message(mid), "t")

    return client, session, call, track


@pytest.mark.parametrize("status", [CallStatus.RINGING, CallStatus.TALKING])
@pytest.mark.parametrize("first", [None, True])
def test_cancel_after_our_answer_keeps_the_call(engaged, status, first) -> None:
    client, session, call, track = engaged
    session._replied = True
    session.first_answer = first
    call.status = status
    track("23004")
    client._end_call.assert_not_called()
    client._detach_session.assert_not_called()
    track("23003")
    client._end_call.assert_called_once()


@pytest.mark.parametrize(("replied", "first"), [(False, None), (True, False)])
def test_cancel_otherwise_ends_the_call(engaged, replied, first) -> None:
    client, session, _call, track = engaged
    session._replied = replied
    session.first_answer = first
    track("23004")
    client._end_call.assert_called_once()
    client._detach_session.assert_called_once()
