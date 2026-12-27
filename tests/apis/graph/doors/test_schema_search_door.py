"""Refusals specific to the public Schema Search response."""

import pytest

from tests.apis.graph.doors.support import make_client
from tests.apis.graph.schema.test_schema_search import _Indicators, _options, _read_error
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import FakeCatalogue

pytestmark = pytest.mark.usefixtures("_register_dfo_graph_pack")

_ROUTE = "/api/graph/schema/search"


@pytest.mark.parametrize(
    ("status", "waits", "retry_after", "cause"),
    [
        (503, (None, None), None, None),
        (429, (7.2, None), "8", "upstream_rate_limited"),
        (429, (5.0, 30.0), "30", "upstream_rate_limited"),
        (429, (None, None), "5", "upstream_rate_limited"),
    ],
    ids=["failing", "rate-limited", "rate-limited-longest", "rate-limited-no-wait"],
)
def test_every_leg_failing_answers_503(
    serve_catalogue,
    shared_resolver,
    status: int,
    waits: tuple[float | None, float | None],
    retry_after: str | None,
    cause: str | None,
):
    """A query with whitespace past the resolver's 200 characters runs only the indicator
    legs. A rate-limited refusal waits the longest `Retry-After` the reads named, and the
    schema routes' 5 s where none named one."""
    serve_catalogue(FakeCatalogue())
    failing = {
        key: _read_error(status, wait)
        for key, wait in zip((("custom_only", False), ("custom_only", True)), waits, strict=True)
    }

    with make_client(**_options(shared_resolver, _Indicators({}, failing=failing))) as client:
        response = client.get(_ROUTE, params={"q": "a " * 110, "un": 1})

    assert response.status_code == 503, response.text
    body = response.json()
    assert (body["code"], body["retryable"]) == ("service_unavailable", True)
    assert (body.get("cause") or {}).get("code") == cause
    assert response.headers.get("Retry-After") == retry_after


@pytest.mark.parametrize(
    "params", [{"q": "   "}, {"q": "x" * 257}, {}], ids=["blank", "long", "none"]
)
def test_a_blank_or_long_query_is_refused(serve_catalogue, shared_resolver, params):
    serve_catalogue(FakeCatalogue())
    indicators = _Indicators({})

    with make_client(**_options(shared_resolver, indicators)) as client:
        response = client.get(_ROUTE, params=params)

    assert response.status_code == 400, response.text
    assert response.json()["code"] == "request_invalid"
    assert indicators.calls == []
