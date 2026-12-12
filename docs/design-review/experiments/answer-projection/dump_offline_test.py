"""Record today's resolve answers for every eval corpus case, offline.

Each case runs through the same offline harness as `tests/eval/test_corpus_offline.py`: the
suite's fake graph, the recorded FakeLLM bank, fixture-backed SDMX and empty materialise
doubles. Each case writes one JSON line to the scratchpad with its request, every stream event
in order, and the buffered response (the `response` event's body). A refusal raised before an
answer (`EngineInputError`) is written as the problem it becomes.

Run from the repo root (pytest loads the suite's conftest as a plugin for its fakes):
    .venv/bin/python -m pytest -q -p tests.conftest -p no:cacheprovider \
        docs/design-review/experiments/answer-projection/dump_offline_test.py
Set DUMP_LIMIT=n to run the first n cases only.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from materialise.rate_tables import RateTableCache
from search.engine.errors import EngineInputError
from search.engine.events import ResponseEvent
from search.eval.cases import load_cases
from search.eval.runner import build_request
from search.models import ResolveRequest
from tests.engine._fake_sdmx import FakeSdmxClient
from tests.engine._harness import build_materialise_double, offline_events

OUT = Path("/tmp/claude-0/s/798083557427/scratchpad/answer-projection/offline")
_CASES = load_cases()
_LIMIT = int(os.environ.get("DUMP_LIMIT", "0")) or len(_CASES)


@pytest.mark.parametrize("case", _CASES[:_LIMIT], ids=[c.id for c in _CASES[:_LIMIT]])
def test_dump(case) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    body = build_request(case)
    request = ResolveRequest.model_validate(body)
    materialise_graph, materialise_sdmx, _requests = build_materialise_double({})
    record: dict[str, object] = {"case": case.id, "door": case.door, "request": body}
    try:
        events = offline_events(
            request,
            sdmx=FakeSdmxClient(),
            materialise_graph=materialise_graph,
            materialise_sdmx=materialise_sdmx,
            rate_cache=RateTableCache(),
        )
    except EngineInputError as exc:
        record["refused"] = {
            "type": type(exc).__name__,
            "code": getattr(exc, "code", None),
            "detail": str(exc),
        }
        events = []
    record["events"] = [
        {"kind": e.kind, "data": json.loads(e.model_dump_json(exclude={"kind"}, by_alias=True))}
        if not isinstance(e, ResponseEvent)
        else {"kind": "response", "data": None}
        for e in events
    ]
    responses = [e for e in events if isinstance(e, ResponseEvent)]
    if responses:
        from search.models.response import RESOLVE_RESPONSE_ADAPTER

        record["response"] = json.loads(RESOLVE_RESPONSE_ADAPTER.dump_json(responses[0].response))
    (OUT / f"{case.id}.json").write_text(json.dumps(record))
