"""The `/v2` app with every route group over the offline fixtures, for the contract's examples
and the mock world their actions reach (`scripts/contract_examples.py`).

Route 4 answers through the offline engine: the shared fixture graph, the recorded model bank
(`QuestionLLM`), no SDMX data and the member walk over the graph, on the pinned day. Routes 5 to 7
read and write one in-memory dataset store (`StoredDatasets`), so an edit an answer offers
stores on route 5 and the stored dataset reads back on routes 6 and 7.

Under pytest the suite's conftest has bound the session release and the fake catalogue. A
script run binds the same itself (`_session`), so both answer alike.
"""

from __future__ import annotations

import itertools
import os
import tempfile
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from fastapi import FastAPI

import dfo_data_tools.indexes.binding.release as release_binding
import dfo_data_tools.indexes.origin_catalogue.serving.service as catalogue_service
from dfo_apis.datasets.admission.principals import Principals
from dfo_apis.search.binding.binders.gemini.decision import DecisionAnswers
from dfo_apis.search.runtime.response_cache import ResponseCache
from dfo_apis.v2.answer.route import AnswerCallers, AnswerServices
from dfo_apis.v2.callers import Tier, V2Caller
from dfo_apis.v2.limits.admission import Admitted
from dfo_apis.v2.limits.ledger import Window
from dfo_apis.v2.limits.minute import MinuteBuckets
from dfo_apis.v2.mount import RouteGroup, build_v2_app
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.entity_resolution.shared import acquire_shared, release_shared
from dfo_data_tools.indexes.skills_index.types import SkillsIndex
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.platform.generation.fake import FakeGeneration
from dfo_data_tools.platform.runtime.config import CallerSettings
from dfo_data_tools.release.serving.service import get_release_service, reset_release_service
from search.engine.app import search_documents
from search.engine.deps import SearchDepsCell, search_deps
from search.engine.region import phase_rank_bind
from search.engine.response_cache_memo import PartMemo
from search.engine.withheld_figures import WithdrawnReader
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import member_walk_reader
from tests.apis.v2.answer.conftest import RELEASE
from tests.apis.v2.answer.doubles import Ledger
from tests.apis.v2.answer.recorded_questions import QuestionLLM
from tests.apis.v2.options_support import StoredDatasets
from tests.apis.v2.support import fake_graph_checks
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import (
    FakeCatalogue,
    fake_catalogue_service,
)
from tests.data_tools.release.support import build_session_release
from tests.fixtures import FakeGraph, PinnedDatetime

_SKILLS = SkillsIndex(skills={}, node_to_skills={}, issues=(), may_omit_published_skills=False)
"""A built skills index that matches no skill."""


class _Admitted:
    """The Datasets admission, admitting every request with a full per-minute window."""

    async def admit(self, request: object, kind: object) -> Admitted:
        return Admitted(
            caller=V2Caller(tier=Tier.ANONYMOUS, key="unresolved"),
            window=Window(limit=20, used=1, reset_seconds=3),
        )


async def _decide(state, questions, *, settings, deadline=None) -> DecisionAnswers:
    """The house move's questions answered 0.1 each, as the suite's offline tests answer them
    (`tests/conftest.py::_offline_decision_model`)."""
    return DecisionAnswers(nouls=dict.fromkeys(questions, 0.1), input_tokens=0, ms=0)


@contextmanager
def _session() -> Iterator[None]:
    """The session release, the fake catalogue and the offline shared resolver the suite's
    conftest sets up, set up here when no release is bound: a run outside pytest."""
    if release_binding.BOUND.get() is not None:
        yield
        return
    with tempfile.TemporaryDirectory(prefix="offline-graph-release-") as root, ExitStack() as stack:
        uri = (Path(root) / "releases").as_uri()
        resolvekit = Path(root) / "resolvekit"
        stack.enter_context(
            patch.dict(
                os.environ,
                {
                    release_binding.URI_ENV_VAR: uri,
                    "RESOLVEKIT_CACHE_DIR": str(resolvekit),
                    "RESOLVEKIT_OFFLINE": "1",
                },
            )
        )
        stack.enter_context(catalogue_service.singleton.poisoned_for_test(fake_catalogue_service()))
        stack.enter_context(bound_catalogue(FakeCatalogue()))
        build_session_release(uri)
        stack.callback(reset_release_service)
        stack.enter_context(release_binding.bound_served_release(get_release_service()))
        stack.callback(release_shared, acquire_shared(cache_dir=resolvekit))
        yield


@contextmanager
def offline_app(
    *,
    cell: SearchDepsCell | None = None,
    response_cache: ResponseCache | None = None,
    part_memo: PartMemo | None = None,
    withdrawn: WithdrawnReader | None = None,
) -> Iterator[FastAPI]:
    """The `/v2` app over the offline fixtures, on the pinned day, with every route group but
    Graph and components, which no contract example reaches. Its Search dependencies are set in
    `cell`, for a Search app that shares them, and keep answers in the caches given. `withdrawn`
    has the withdrawn datasets and source rows its answers are compared with."""
    with ExitStack() as stack:
        stack.enter_context(_session())
        graph = FakeGraph()
        walk = member_walk_reader(graph)
        cell = cell or SearchDepsCell()
        cell.set(
            search_deps(
                graph=graph,
                resolver=None,  # type: ignore[arg-type]
                llm=QuestionLLM(),
                sdmx=FakeSdmxClient(observations={}, availability={}),
                documents=search_documents(),
                generation=FakeGeneration(token="offline"),
                materialise_graph=walk,
                rate_cache=RateTableCache(),
                skills_index=SimpleNamespace(index=_SKILLS),  # type: ignore[arg-type]
                response_cache=response_cache,
                part_memo=part_memo,
                withdrawn_datasets=withdrawn,
            ),
            request_scope=nullcontext,
        )
        runtime: Any = SimpleNamespace(
            store=StoredDatasets({}),
            admission=_Admitted(),
            request_scope=nullcontext,
            definition_deps=lambda: SimpleNamespace(code_index=get_index(), graph=walk),
        )
        services = AnswerServices(
            callers=AnswerCallers(
                principals=Principals(header="x-dfo-principal", secrets=()), caller=CallerSettings()
            ),
            ledger=Ledger,  # type: ignore[arg-type]
            release_id=lambda: RELEASE,
            # A clock a minute on at each read, so every bucket is full again for the next request.
            buckets=MinuteBuckets(clock=itertools.count(10**12, 60 * 10**9).__next__),
        )
        # The day route 4 answers for, the engine's cache day and the reading prompt's year.
        for module in ("search.engine.core", "dfo_apis.search.runtime.durable_memo"):
            stack.enter_context(patch(f"{module}.datetime", PinnedDatetime))
        stack.enter_context(patch.object(phase_rank_bind, "decide", _decide))
        yield build_v2_app(
            set(RouteGroup) - {RouteGroup.GRAPH, RouteGroup.COMPONENTS},
            release_id=lambda: RELEASE,
            datasets=runtime,
            search_deps=cell,
            search_answers=services,
            edit_checks=fake_graph_checks(walk),
        )
