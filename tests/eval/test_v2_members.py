"""The native gate needs complete, authorised StatVar membership."""

import httpx
import pytest

from search.eval.checks.base import MembersRefused
from search.eval.v2_members import members_reader
from tests.service_accounts import service_headers


def test_exact_members_are_authorised_and_read_once():
    calls = []

    def serve(request):
        calls.append(request)
        return httpx.Response(200, json={"members": [{"ref": "dcid:Amount"}], "served_count": 1})

    with httpx.Client(transport=httpx.MockTransport(serve)) as client:
        read = members_reader(
            "https://example.test/", headers=service_headers("records"), client=client
        )
        assert read("spec_1", {}) == ["Amount"]
        assert read("spec_1", {}) == ["Amount"]
    assert len(calls) == 1
    assert calls[0].url.path == "/internal/datasets/records/spec_1/members"
    sent = calls[0].headers["x-dfo-service-token"]
    assert sent == service_headers("records")["x-dfo-service-token"]


@pytest.mark.parametrize(
    "body",
    [
        {"members": [], "served_count": 1},
        {"members": [{"ref": "x"}, {"ref": "x"}], "served_count": 2},
        {"members": [{"ref": "x"}, {"ref": "dcid:x"}], "served_count": 2},
        {"members": [{}], "served_count": 1},
        {"members": [], "served_count": True},
        {},
    ],
)
def test_incomplete_or_malformed_members_never_pass(body):
    with httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=body))
    ) as client:
        read = members_reader(
            "https://example.test", headers=service_headers("records"), client=client
        )
        with pytest.raises(httpx.RemoteProtocolError):
            read("spec_1", {})


def test_a_missing_records_grant_is_not_empty_membership():
    with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(403))) as client:
        read = members_reader(
            "https://example.test", headers=service_headers("records"), client=client
        )
        with pytest.raises(httpx.HTTPStatusError):
            read("spec_1", {})


@pytest.mark.parametrize("code", ["member_not_resolvable", "derived_membership_requires_version"])
def test_documented_unsupported_membership_is_typed(code):
    body = {"type": "about:blank", "status": 422, "code": code, "action": "fix"}
    with httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(422, json=body))
    ) as client:
        read = members_reader(
            "https://example.test", headers=service_headers("records"), client=client
        )
        with pytest.raises(MembersRefused) as exc:
            read("spec_1", {})
    assert exc.value.code == code


@pytest.mark.parametrize(
    "body",
    [
        {"type": "about:blank", "status": 422, "code": "unknown_refusal", "action": "fix"},
        {"code": "member_not_resolvable"},
        {"type": "about:blank", "status": 422, "code": [], "action": "fix"},
        {"type": "about:blank", "status": 422, "code": "member_not_resolvable", "action": "retry"},
    ],
)
def test_unknown_or_malformed_refusal_remains_infrastructure(body):
    with httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(422, json=body))
    ) as client:
        read = members_reader(
            "https://example.test", headers=service_headers("records"), client=client
        )
        with pytest.raises(httpx.HTTPStatusError):
            read("spec_1", {})
