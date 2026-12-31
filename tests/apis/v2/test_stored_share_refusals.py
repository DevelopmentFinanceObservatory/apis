"""The status each refusal of a stored share operation answers under
`/internal/presentation/shares`."""

from contextlib import nullcontext
from unittest.mock import Mock

import pytest

from dfo_apis.contract import document
from dfo_apis.presentation.shares import operations as shares
from dfo_apis.presentation.wire.refusals import _LOGGED_REASONS, SHARE_STATUSES
from dfo_apis.v2 import stored_shares
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.stored_shares import _operation
from dfo_data_tools.assembler.core.errors import (
    AssemblerRefusal,
    BindingInvalid,
    ConstraintViolation,
    ReleaseMismatch,
    ResourceExhausted,
    SchemaInvalid,
)
from dfo_data_tools.assembler.core.ports import FRAME_UNAVAILABLE_OUTCOME, FrameUnavailable
from dfo_data_tools.platform.wire.caller import CallerUnresolved
from tests.apis.presentation.wire.test_share_statuses import REFUSALS
from tests.apis.v2.test_components_routes import _FIRST_PARTY, Store, _client

_FRAME_STATUS = {
    "ops_unsupported": 503,
    "recipe_pending": 503,
    "busy": 503,
    "io": 503,
    "recipe_unreadable": 500,
    "revoked": 410,
}
"""The status of each frame that cannot be read. A reason not listed here is a 404."""


def _answer(monkeypatch: pytest.MonkeyPatch, refusal: Exception) -> tuple[int, dict]:
    async def refuse(*args: object) -> None:
        raise refusal

    monkeypatch.setattr(shares, "read_share_history", refuse)
    client = _client(Store(), raise_server_exceptions=False)
    shares.SHARES_DEPS_SLOT.set(client.app, object())
    client.headers.update(_FIRST_PARTY)
    reply = client.get("/internal/presentation/shares/Ab3dEf7h/history")
    return reply.status_code, reply.json()


@pytest.mark.parametrize("reason", sorted(FRAME_UNAVAILABLE_OUTCOME))
def test_a_frame_that_cannot_be_read_answers_why(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, reason: str
) -> None:
    status, body = _answer(monkeypatch, FrameUnavailable(reason=reason, detail="gone"))

    assert status == _FRAME_STATUS.get(reason, 404), body
    logged = [each for each in caplog.records if each.name == stored_shares.logger.name]
    assert len(logged) == (reason in _LOGGED_REASONS)


def test_a_service_that_cannot_name_its_caller_answers_a_logged_fault(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    status, body = _answer(monkeypatch, CallerUnresolved("no key"))

    assert (status, body["code"]) == (500, "internal_error")
    assert [each for each in caplog.records if each.name == stored_shares.logger.name]


def test_the_contract_lists_every_cause_a_share_refusal_sends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shares, "SHARES_DEPS_SLOT", lambda _request: None)
    runtime = Mock(request_scope=nullcontext)
    sent = set()
    for refusal, _, _ in REFUSALS:
        with pytest.raises(ProblemError) as refused, _operation(Mock(), runtime):
            raise refusal
        sent.add(refused.value.cause)

    assert {code for _, _, code in REFUSALS} == set(SHARE_STATUSES)
    listed = document()["components"]["schemas"]["StoredShareCause"]["enum"]
    assert sent - {None} == set(listed)


def test_withdrawn_data_in_a_new_share_names_the_cards(monkeypatch: pytest.MonkeyPatch) -> None:
    status, body = _answer(monkeypatch, shares.ShareDataWithdrawn({0: "w1"}, elsewhere=False))

    assert (status, body["code"]) == (410, "version_withdrawn")
    [issue] = body["params"]["share_issues"]
    assert issue["member"] == "w1"


def test_a_card_of_another_release_answers_a_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    status, body = _answer(monkeypatch, ReleaseMismatch(catalog_version="1", detail="another"))

    assert (status, body["code"]) == (503, "service_unavailable")


@pytest.mark.parametrize(
    "refusal",
    [
        SchemaInvalid(pointer="/type", detail="unknown", legal_fields=("type",)),
        BindingInvalid(
            pointer="/select",
            dimension="recipient",
            legal_values=("country/USA",),
            truncated=False,
            detail="unknown",
        ),
        ConstraintViolation(constraint_id="log", pointer="/scale", detail="no", fix="linear"),
        ResourceExhausted(pointer="/select", limit_name="MAX_SELECTORS", detail="too many"),
    ],
    ids=lambda each: type(each).__name__,
)
def test_a_stored_chart_this_release_cannot_draw_names_the_refusal(
    monkeypatch: pytest.MonkeyPatch, refusal: AssemblerRefusal
) -> None:
    status, body = _answer(monkeypatch, refusal)

    assert (status, body["code"]) == (400, "request_invalid")
    assert body.get("cause"), body
