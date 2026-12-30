"""The status each refusal of a stored share operation answers under
`/internal/presentation/shares`."""

import pytest

from dfo_apis.presentation.shares import operations as shares
from dfo_data_tools.assembler.core.errors import ReleaseMismatch
from dfo_data_tools.assembler.core.ports import FRAME_UNAVAILABLE_OUTCOME, FrameUnavailable
from tests.apis.v2.test_components_routes import _REFRESH, Store, _client

_FRAME_STATUS = {
    "expired": 503,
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
    client.headers.update({"x-dfo-principal": _REFRESH})
    reply = client.get("/internal/presentation/shares/Ab3dEf7h/history")
    return reply.status_code, reply.json()


@pytest.mark.parametrize("reason", sorted(FRAME_UNAVAILABLE_OUTCOME))
def test_a_frame_that_cannot_be_read_answers_why(
    monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    status, body = _answer(monkeypatch, FrameUnavailable(reason=reason, detail="gone"))

    assert status == _FRAME_STATUS.get(reason, 404), body


def test_withdrawn_data_in_a_new_share_names_the_cards(monkeypatch: pytest.MonkeyPatch) -> None:
    status, body = _answer(monkeypatch, shares.ShareDataWithdrawn({0: "w1"}, elsewhere=False))

    assert (status, body["code"]) == (410, "version_withdrawn")


def test_a_card_of_another_release_answers_a_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    status, body = _answer(monkeypatch, ReleaseMismatch(catalog_version="1", detail="another"))

    assert (status, body["code"]) == (503, "service_unavailable")
