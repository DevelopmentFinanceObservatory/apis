"""FastAPI app tests using TestClient."""

from __future__ import annotations

import asyncio
import json
import threading

import httpx
import pytest

from dfo_apis.search.runtime.clients.llm import LLM
from dfo_apis.search.runtime.clients.parser_contract import Target
from dfo_apis.search.runtime.clients.spend import SPEND_SCOPE
from dfo_apis.search.runtime.response_cache import ResponseCache
from dfo_data_tools.datacommons.graph.client import GraphClient
from dfo_data_tools.datacommons.graph.read_tally import ReadTally
from dfo_data_tools.platform.wire.caller import UNRESOLVED_IDENTITY
from search.engine.core import ResolveRecord, _log_resolve
from search.engine.resolve_trace import TraceOutcome
from tests.apis.search.support._harness import make_request, resolve_log_lines
from tests.apis.search.support._reading import (
    HEALTH_ODA,
    script_readings,
    target,
)
from tests.fixtures import FakeGraph, FakeLLM

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_scripted_readings",
)


# The readings of the data-bearing queries the app tests post.
_READINGS = {
    "health ODA grants from USA to Ethiopia": HEALTH_ODA,
    "fertility rate in Kenya": target(measures=["fertility rate"], entities=["Kenya"]),
}


@pytest.fixture
def _scripted_readings(monkeypatch):
    """Answer the fallback read of each query in `_READINGS` with its reading."""
    script_readings(monkeypatch, _READINGS)


def _assert_error(
    resp,
    *,
    status: int,
    code: str,
    detail: str | None = None,
    retryable: bool | None = None,
) -> dict:
    """Check problem-details fields and return the parsed body."""
    assert resp.status_code == status
    body = resp.json()
    assert body["code"] == code
    if detail is not None:
        assert body["detail"] == detail
    if retryable is not None:
        assert body["retryable"] is retryable
    return body


def _parse_sse(body: str) -> list[tuple[str, dict]]:
    """Parse SSE frames into event/data pairs and skip `: ping` comments."""
    frames: list[tuple[str, dict]] = []
    event_type: str | None = None
    for line in body.splitlines():
        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            event_type = line[len("event:") :].strip()
        elif line.startswith("data:") and event_type is not None:
            frames.append((event_type, json.loads(line[len("data:") :].strip())))
            event_type = None
    return frames


def _base_identity_with_facets(facets: dict) -> dict:
    return {
        "shape": {"kind": "statvar_schema", "population_type": "some_shape"},
        "slots": [],
        "entities": {},
        "requested_window": {"kind": "all"},
        "facets": facets,
    }


class _WiredGraph(FakeGraph):
    """`FakeGraph` sending one request to a mock Data Commons for each arc and label read, so
    the request's graph read tally counts at the transport."""

    def __init__(self) -> None:
        super().__init__()
        self.sent: list[httpx.Request] = []
        self._lock = threading.Lock()
        self._wire = GraphClient(
            base_url="http://graph.test", transport=httpx.MockTransport(self._answer)
        )

    def _answer(self, request: httpx.Request) -> httpx.Response:
        with self._lock:
            self.sent.append(request)
        return httpx.Response(200, json={"data": {}})

    def _send(self) -> None:
        self._wire.post("/v2/node", {"nodes": ["x"], "property": "->name"})

    def node_arcs_many(self, dcids, *args, **kwargs):
        self._send()
        return super().node_arcs_many(dcids, *args, **kwargs)

    def node_labels_batch(self, dcids):
        self._send()
        return super().node_labels_batch(dcids)


def test_resolve_line_rounds_the_summed_graph_time_once():
    """Ten phases of 0.4 ms each sum to 4 ms. Rounding each phase first would log 0."""
    tally = ReadTally()
    for i in range(10):
        tally.sent(f"phase{i}")
        tally.answered(f"phase{i}", 0.4)
    with resolve_log_lines() as lines:
        _log_resolve(
            make_request("fertility rate in Kenya"),
            ResolveRecord(graph_reads=tally),
            caller=None,
            transport="buffered",
            identity=UNRESOLVED_IDENTITY,
            trace=TraceOutcome.off,
        )
    [logged] = lines
    assert logged["graph_request_ms"] == 4


# ---------------------------------------------------------------------------
# response_options.skip_cache
# ---------------------------------------------------------------------------

_PRINCIPAL = "website-secret"
_API_KEY_CALLER = {"x-dfo-caller-principal": _PRINCIPAL, "x-dfo-caller": "user:" + "a" * 32}


class _CountingLLM(FakeLLM):
    """`FakeLLM` that counts the model calls a request makes."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    async def generate_structured(self, *, prompt, system, schema):
        self.calls += 1
        return await super().generate_structured(prompt=prompt, system=system, schema=schema)


class _CountingMemo(ResponseCache):
    """The LLM memo, counting its reads."""

    def __init__(self) -> None:
        super().__init__(max_bytes=1 << 24, max_entry_bytes=1 << 20, ttl_s=3600)
        self.reads = 0

    async def acquire(self, key: str):
        self.reads += 1
        return await super().acquire(key)


class _StoredLLM(LLM):
    """The production client type (`app._open_search_deps`) with a memo, whose provider
    call answers from `FakeLLM`'s recorded bank."""

    def __init__(self, *, memo: _CountingMemo) -> None:
        super().__init__(memo=memo)
        self._bank = FakeLLM()

    async def _fetch_text(self, *, prompt, config):
        answer, usage = await self._bank.generate_structured(
            prompt=prompt, system=config.system_instruction, schema=config.response_schema
        )
        return answer.model_dump_json(), usage


# ---------------------------------------------------------------------------
# Request budget: the soft deadline's partial answer, then the hard cap
# ---------------------------------------------------------------------------


async def _stalled_pipeline(*_args: object, **_kwargs: object):
    """A pipeline that never finishes, cut from outside. Bounded so a test whose cut does not
    arrive fails instead of hanging."""
    await asyncio.sleep(5)
    return
    yield  # pragma: no cover - makes this an async generator


class _ScopeSeeingLLM(FakeLLM):
    """`FakeLLM` that records the spend scope each model call runs under."""

    def __init__(self) -> None:
        super().__init__()
        self.scopes: list[object] = []

    async def generate_structured(self, *, prompt, system, schema):
        self.scopes.append(SPEND_SCOPE.get(None))
        if schema is Target:
            return Target.model_validate(HEALTH_ODA), None
        return await super().generate_structured(prompt=prompt, system=system, schema=schema)
