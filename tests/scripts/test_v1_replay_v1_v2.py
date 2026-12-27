"""The v1/v2 replay integration retained for rollback."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from contextlib import nullcontext
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest

from scripts.project_consumer_fixtures import route_7_calls
from scripts.replay_v1_v2 import CaseBank, load_approved, replay, report
from search.eval.bank import Bank
from tests.apis.search.support._search_app import search_app
from tests.version_2 import version_2


def offline_app(*, llm: Any, generation: Any, rate_cache: Any, deps_cell: Any = None) -> Any:
    """Search's app over `FakeGraph`, its resolver and `FakeSdmxClient`, with no lifespan;
    `deps_cell`, when given, holds its deps."""
    from unittest.mock import AsyncMock

    from dfo_data_tools.indexes.skills_index.shared import SharedSkillsIndex
    from dfo_data_tools.indexes.skills_index.types import SkillsIndex
    from tests.apis.search.support._fake_sdmx import FakeSdmxClient
    from tests.fixtures import FakeGraph, make_resolver

    graph = FakeGraph()
    skills = Mock(spec=SharedSkillsIndex)
    skills.index = SkillsIndex(
        skills={}, node_to_skills={}, issues=(), may_omit_published_skills=False
    )
    skills.ready = AsyncMock(return_value=skills.index)
    skills.wait_for_first_build_attempt = AsyncMock()
    application = search_app(
        graph=graph,
        resolver=make_resolver(graph),
        sdmx=FakeSdmxClient(),
        llm=llm,
        skills_index=skills,
        rate_cache=rate_cache,
        generation=generation,
    )
    application.router.lifespan_context = lambda _: nullcontext()
    if deps_cell is not None:
        from fastapi import Request

        from search.engine.deps import SEARCH_DEPS_SLOT

        deps = SEARCH_DEPS_SLOT(Request({"type": "http", "app": application}))
        deps_cell.set(deps, request_scope=nullcontext)
    return application


_LONG_QUESTION = "GDP India " + "for each year " * 160


@pytest.fixture
def _version_2() -> Iterator[None]:
    with version_2():
        yield


@pytest.mark.usefixtures("_version_2")
def test_a_slice_replays_through_both_routes_and_a_missed_read_fails_only_its_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A recorded question replays to a v1 body and route 4's answer, whose emit step
    writes the definition row of every part's dataset; `std-03`, never recorded, misses its
    model samples and is unreplayable without failing the run; a question past 2000
    characters is route 4's `400 request_invalid` beside v1's `422 query_too_long`."""
    from dfo_apis.search.runtime.clients.llm import LLM
    from search.eval.bank_cli import run_cases
    from search.eval.cases import load_cases
    from search.eval.runner import build_request
    from tests.fixtures import FakeLLM

    (unrecorded,) = (c for c in load_cases() if c.id == "std-03")
    recorded = {
        "input": {"kind": "raw_text", "query": "GDP India"},
        "response_options": {"include_skills": True},
    }
    fake = FakeLLM()

    async def sample(self, *, config, prompt):
        result, usage = await fake.generate_structured(
            system=config.system_instruction, prompt=prompt, schema=config.response_schema
        )
        return result.model_dump_json(), usage

    long = {"input": {"kind": "raw_text", "query": _LONG_QUESTION}}
    assert len(_LONG_QUESTION) > 2000
    monkeypatch.setattr("search.engine.app.create_app", offline_app)
    recording = Bank(tmp_path / "reads.gz", recording=True)
    with patch.object(LLM, "_fetch_text", sample):
        asyncio.run(run_cases(recording, requests={"recorded": recorded}))
    recording.save()

    bank = CaseBank(recording.path)
    requests = {"recorded": recorded, "std-03": build_request(unrecorded), "long": long}
    pairs = asyncio.run(replay(bank, requests, observations=False, both_on_miss=True))

    replayed = pairs["recorded"]
    assert (replayed["status"], replayed["v2_status"]) == (200, 200)
    assert replayed["v2"]["question"] == recorded["input"]["query"]
    assert len(replayed["v2"]["parts"]) == len(replayed["v1"]["parts"])
    datasets = {part["dataset"]["id"] for part in replayed["v2"]["parts"] if "dataset" in part}
    assert datasets
    assert datasets <= set(replayed["v2_written"])
    assert pairs["std-03"]["status"] == "unreplayable"
    assert pairs["std-03"]["misses"]
    assert pairs["std-03"]["v2_misses"]
    assert pairs["long"]["v2_problem"] == "request_invalid"
    assert {i: p["corpus_request"] for i, p in pairs.items()} == requests
    # Route 4's answer names the dataset of each part, and the case reads route 7 for the
    # role of every menu the v1 part prefetched on it.
    calls = route_7_calls(replayed["v1"], replayed["v2"])
    assert calls
    assert [(p["part"], p["role"]) for p in replayed["v2_route_7"]] == [
        (c.part, c.role) for c in calls
    ]
    bank.check()
    # By default v1 asks for the observations route 4 reads and the counts route 7 gives.
    asked = asyncio.run(replay(CaseBank(recording.path), {"long": long}))["long"]["request"]
    assert asked["response_options"] == {
        "include_observations": True,
        "include_option_coverage": True,
    }

    result = report(pairs, load_approved())
    assert result["http"]["long"] == {"v1": 422, "v2": 400}
    (problem,) = result["cases"]["long"]["differences"]
    assert problem == {
        "kind": "problem",
        "name": "code",
        "v1": "query_too_long",
        "v2": "request_invalid",
    }
    assert result["cases"]["std-03"]["verdict"] == "unreplayable"
    # The offline app cannot describe the stored dataset, so route 7 serves no page and every
    # slot row v1 holds differs.
    assert {
        d["name"] for d in result["cases"]["recorded"]["differences"] if d["kind"] == "route_7"
    } >= {"SlotOption.value"}
