"""One process issues identity version 1 on `/api` and version 2 on `/v2`. The requests run where no version is stated, so each surface states its
own (`dfo_apis.stores.specs.issued`)."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable

import pytest

from dfo_apis.stores.specs.issued import (
    IdentityVersion,
    admitting,
)
from search.engine.core import resolve_events
from tests.apis.search.support._described import described
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import (
    make_request,
    member_walk_reader,
    offline_events,
)
from tests.apis.search.test_response_cache_flow import _new_cache
from tests.apis.v2.answer.recorded_questions import QuestionLLM
from tests.fixtures import FakeGraph

_QUESTION = "fertility rate in Kenya"
_FERTILITY = "FertilityRate_Person_Female"
_KENYA = "country/KEN"
_SPEC_ID = re.compile(r"spec_[0-9a-f]{32}")
_EVENTS = {"accept": "text/event-stream"}


def test_a_cached_answer_and_a_describe_serve_the_version_they_were_issued_at_alone(
    search_settings: Callable[..., object],
) -> None:
    """`/v2` runs the engine with more settings than the version, and they key its entries apart
    too. Here the version is the one thing that differs.

    An answer whose related measures were cut is not cached, so their reads get a budget that a
    loaded machine does not reach."""
    search_settings(related_measures_timeout_s=600.0)
    cache, graph = _new_cache(), FakeGraph()
    walk = member_walk_reader(graph)

    def versions(version: IdentityVersion) -> list[object]:
        asked = offline_events(
            make_request(_QUESTION),
            identity_version=version,
            graph=graph,
            llm=QuestionLLM(),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            materialise_graph=walk,
            response_cache=cache,
        )
        (answer,) = [event.response for event in asked if hasattr(event, "response")]
        stored = answer.parts[0].spec.definition.identity
        again = described(stored, identity_version=version)
        return [part.identity_version for part in (stored, again.spec.definition.identity)]

    for version in ("spec1", 2, "spec1", 2):
        with admitting(version):
            assert versions(version) == [version, version]
    assert cache.stats().hits == 2


def test_work_that_states_no_version_fails() -> None:
    with pytest.raises(TypeError, match="identity_version"):
        resolve_events(make_request(_QUESTION))  # type: ignore[call-arg]


def test_an_unknown_version_fails_before_the_search_starts() -> None:
    async def run() -> None:
        events = resolve_events(make_request(_QUESTION), identity_version=3)  # type: ignore[arg-type]
        await anext(events)

    with pytest.raises(ValueError, match="unsupported identity version"):
        asyncio.run(run())
