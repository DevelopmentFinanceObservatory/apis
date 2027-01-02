"""The fixture world of `test_answer_invariants`: one table of `(place, facet, years)` rows, served
by a role route or the standard route. Every double is built from it alone. A recorder ticks once
per request after the control flow that made it last waited, so the largest tick is an answer's
serial depth without wall-clock time.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import sys
import threading
import weakref
from collections import Counter
from collections.abc import Coroutine, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import httpx
import pytest

from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.models.response import CandidatesPart, DefinitePart, NoDataPart, Part
from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.search.models.terms.grammar import TimeWindow
from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.search.reading.words.dates import DateRequest
from dfo_apis.search.runtime.errors import EngineInputError
from dfo_apis.search.scope.sources import SourceScope
from dfo_apis.stores.specs.issued import IdentityVersion
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.datacommons.graph.wire.facets import Facet as MaterialiseFacet
from dfo_data_tools.datacommons.graph.wire.records import SubjectPage
from dfo_data_tools.datacommons.sdmx.client import SdmxClient as MaterialiseSdmxClient
from dfo_data_tools.indexes.origin_catalogue.tables.origins import BASE, DFO
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata, RoleNames
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from dfo_data_tools.indexes.statvar_members.cache import shared_enumerator
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.rates.recipe_bodies import RECIPE_BODIES
from dfo_data_tools.platform.runtime import executor as platform_executor
from search.engine.conjoin import assemble_region
from search.engine.region import (
    definition_ground,
    definition_phases,
    grounding,
    phase_answer,
    phase_place_materialise,
    pipeline,
)
from search.engine.region.definition_read import (
    resolve_definition,
)
from search.engine.region.definition_request import DefinitionPayload
from search.engine.region.pipeline import resolve_variable
from search.engine.region.result import RegionResult
from search.engine.region.state import EngineOptions
from tests.apis.search.support._binders import elected_reply
from tests.apis.search.support._facet_option_builds import wrap_facet_option_builds
from tests.apis.search.support._fake_coverage import FakeCoverageService, build_coverage_index
from tests.apis.search.support._fake_sdmx import FakeSdmxClient, scope_availability_of
from tests.apis.search.support._harness import (
    MATERIALISE_BASE_URL,
    SDMX_CSV_CONTENT_TYPE,
    ObsFacetFixture,
    csv_header,
    csv_row,
    door_roles_for_test_query,
)
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import FakeCatalogue, provenance_row
from tests.data_tools.materialise._rate_table_support import conversion_arcs, recipe_table_bodies
from tests.data_tools.materialise.conftest import FakeGraphReader
from tests.fixtures import FakeGraph, make_resolver

ALAND, BLAND, CREDITOR = "country/AAA", "country/BBB", "country/CRA"
PLACE_NAMES = {ALAND: "Aland", BLAND: "Bland"}
IDS, ALT, PROJ = "dc/base/Ids", "dc/base/Alt", "dc/base/Proj"
SOURCE_LABELS = {IDS: "IDS", ALT: "Alternative", PROJ: "Projections"}
USD, EUR = "CurrencyUSD", "CurrencyEUR"
_RECIPE = RECIPE_BODIES["ConversionRecipeDAC"]
_RATES, _RATE_TABLE = _RECIPE.exchange_rate_variable, _RECIPE.table_provenance
# The catalogue lists every provenance the world serves, so naming one reads no node.
CATALOGUE = FakeCatalogue(
    provenances={
        **{
            source: provenance_row(source, BASE, name=label)
            for source, label in SOURCE_LABELS.items()
        },
        _RATE_TABLE: provenance_row(_RATE_TABLE, DFO, name="ONE Conversion Tables (DAC)"),
    }
)
_ROLE_NAMES = RoleNames(donor="creditor", recipient="debtor")
# The code index has real flow families measured as `amount`, so the world's variables have a
# measured property to themselves and resolve to themselves alone.
_AMOUNT = "answerInvariantsAmount"
PURPOSE, _PURPOSE_ASKED, _PURPOSE_HELD = (
    "answerInvariantsPurpose",
    "AnswerInvariantsPurposeAsked",
    "AnswerInvariantsPurposeHeld",
)

FACETS: dict[str, tuple[str | None, str]] = {
    "f-ids": (IDS, USD),
    "f-alt": (ALT, USD),
    "f-eur": (ALT, EUR),
    "f-proj": (PROJ, USD),
    "f-none": (None, USD),
}


def _years(*spans: tuple[int, int]) -> tuple[int, ...]:
    return tuple(year for first, last in spans for year in range(first, last + 1))


type Holdings = Mapping[str, tuple[tuple[str, tuple[int, ...]], ...]]

# The pinned clock reads 2026. In `overlap` the long series has more points over its life and the
# short one more from 2019 on; in `gap` the long series' span covers years it has no point in.
ROW_SETS: dict[str, Holdings] = {
    "overlap": {
        ALAND: (("f-ids", _years((2000, 2021))), ("f-alt", _years((2019, 2023)))),
        BLAND: (("f-ids", _years((2000, 2021))),),
    },
    "projection": {
        ALAND: (("f-ids", _years((2010, 2020))), ("f-proj", _years((2021, 2030)))),
        BLAND: (("f-ids", _years((2010, 2020))), ("f-proj", _years((2021, 2030)))),
    },
    "unsourced": {
        ALAND: (("f-none", _years((2010, 2020))), ("f-alt", _years((2016, 2018)))),
        BLAND: (("f-none", _years((2010, 2020))),),
    },
    "other_unit": {
        ALAND: (("f-ids", _years((2010, 2020))), ("f-eur", _years((2012, 2023)))),
        BLAND: (("f-ids", _years((2010, 2020))),),
    },
    "gap": {
        ALAND: (("f-ids", _years((2010, 2015), (2027, 2030))), ("f-alt", _years((2021, 2022)))),
        BLAND: (("f-ids", _years((2010, 2015), (2027, 2030))),),
    },
    "one_empty": {ALAND: (("f-ids", _years((2010, 2020))),), BLAND: ()},
}

# This row set's member walk fails, so its doors warn `membership_unverified`.
UNSETTLED_ROW_SET = "one_empty"

DATES: dict[str, DateRequest | None] = {
    "dateless": None,
    "latest": DateRequest(window=None, latest=True),
    "year": DateRequest(window=TimeWindow(start_year=2018, end_year=2018), latest=False),
    "clip_start": DateRequest(window=TimeWindow(start_year=1995, end_year=2012), latest=False),
    "clip_end": DateRequest(window=TimeWindow(start_year=2019, end_year=2024), latest=False),
    "since": DateRequest(window=TimeWindow(start_year=2016, end_year=None), latest=False),
    "future": DateRequest(window=TimeWindow(start_year=2027, end_year=2029), latest=False),
    "unreached": DateRequest(window=TimeWindow(start_year=1950, end_year=1955), latest=False),
}

ROUTES = ("standard", "named_pair", "named_bulk", "discovered_pair", "discovered_bulk")
KINDS = ("definite", "candidates", "collapse", "nearest_real")
UNIT_TEXT = {"none": None, "native": "USD", "converting": "EUR"}


_CLOCK: contextvars.ContextVar[int] = contextvars.ContextVar("answer_invariants_clock", default=0)
_RELAXATION_WALK: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "answer_invariants_relaxation_walk", default=False
)
_ALTERNATE_WALK: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "answer_invariants_alternate_walk", default=False
)
_FACET_OPTIONS: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "answer_invariants_facet_options", default=False
)
RATE_TABLE_READ = " of the rate table"
# Above the two candidates a world has, so a part keeps every Spec.
_MAX_CANDIDATES = 10
# `GraphClient` answers these with no wire call.
_NO_WIRE = frozenset(
    {
        "default_facet_policies",
        "default_facet_policy",
        "generation_stamp",
        "observation_read_groups",
        "scope_availability",
        "source_key",
        "un_availability",
        "un_observation_reader",
    }
)


@dataclass
class Recorder:
    requests: list[tuple[str, str, int]] = field(default_factory=list)
    phases: list[tuple[str, int]] = field(default_factory=list)
    unit_decisions: list[Mapping[str, tuple[Mapping[str, Any], ...]]] = field(default_factory=list)
    relaxation_requests: list[str] = field(default_factory=list)
    relaxation_walks: list[tuple[int, int]] = field(default_factory=list)
    alternate_requests: list[str] = field(default_factory=list)
    facet_requests: list[str] = field(default_factory=list)
    facet_builds: list[tuple[int, int]] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def request(self, client: str, method: str) -> None:
        tick = _CLOCK.get() + 1
        _CLOCK.set(tick)
        with self._lock:
            self.requests.append((client, method, tick))
            if _RELAXATION_WALK.get():
                self.relaxation_requests.append(f"{client}.{method}")
            if _ALTERNATE_WALK.get():
                self.alternate_requests.append(f"{client}.{method}")
            if _FACET_OPTIONS.get():
                self.facet_requests.append(f"{client}.{method}")

    def relaxation_walk(self) -> dict[str, Any] | None:
        if not self.relaxation_walks:
            return None
        return {
            "requests": dict(sorted(Counter(self.relaxation_requests).items())),
            "depth": max(end - start for start, end in self.relaxation_walks),
        }

    def alternate_walk(self) -> dict[str, Any] | None:
        if not self.alternate_requests:
            return None
        return {"requests": dict(sorted(Counter(self.alternate_requests).items()))}

    def facet_options(self) -> dict[str, Any] | None:
        if not self.facet_requests:
            return None
        return {
            "requests": dict(sorted(Counter(self.facet_requests).items())),
            "depth": max(end - start for start, end in self.facet_builds),
        }

    def counts(self) -> Counter[str]:
        """Reads of the rate table count once: parallel previews can each load it before the rate
        cache has it, so their number varies between runs.
        """
        counts = Counter(f"{client}.{method}" for client, method, _tick in self.requests)
        for request in counts:
            if request.endswith(RATE_TABLE_READ):
                counts[request] = 1
        return counts

    def depth(self) -> int:
        return max((tick for _client, _method, tick in self.requests), default=0)

    def requests_from(self, phase: str) -> list[str]:
        began = next((n for name, n in self.phases if name == phase), len(self.requests))
        return [f"{client}.{method}" for client, method, _tick in self.requests[began:]]


_ACTIVE: list[Recorder] = []


def _record(client: str, method: str) -> None:
    if _ACTIVE:
        _ACTIVE[-1].request(client, method)


_INSIDE = threading.local()


class _Recording:
    _client: str

    def __getattribute__(self, name: str):
        attr = super().__getattribute__(name)
        if name.startswith("_") or name in _NO_WIRE or not callable(attr):
            return attr
        client = super().__getattribute__("_client")

        def call(*args, **kwargs):
            if getattr(_INSIDE, client, 0) == 0:
                rates = _RATE_TABLE in str(args) + str(kwargs)
                _record(client, name + RATE_TABLE_READ if rates else name)
            setattr(_INSIDE, client, getattr(_INSIDE, client, 0) + 1)
            try:
                return attr(*args, **kwargs)
            finally:
                setattr(_INSIDE, client, getattr(_INSIDE, client) - 1)

        return call


class _Graph(_Recording, FakeGraph):
    _client = "graph"


class _Sdmx(_Recording, FakeSdmxClient):
    _client = "sdmx"


class MaterialiseGraph(_Recording, FakeGraphReader):
    _client = "materialise_graph"

    def node_subjects(
        self, dcid: str, *, filters: Mapping[str, str] | None = None, **kwargs
    ) -> SubjectPage:
        page = super().node_subjects(dcid, filters=filters, **kwargs)
        node_arcs = super().node_arcs_many(page.dcids, properties=tuple(filters or ()))
        return SubjectPage(
            dcids=tuple(
                subject
                for subject in page.dcids
                if all(
                    value in (node_arcs[subject] or {}).get(prop, ())
                    for prop, value in (filters or {}).items()
                )
            ),
            truncated=page.truncated,
        )


class UnwalkableGraph(MaterialiseGraph):
    def node_subjects(self, dcid: str, **kwargs) -> SubjectPage:
        raise GraphReadError(f"the reverse query on {dcid!r} failed")


def _join(end: int) -> None:
    if end > _CLOCK.get():
        _CLOCK.set(end)


class _ClockTask(asyncio.Task):
    def __await__(self):
        try:
            return (yield from super().__await__())
        finally:
            if self.done():
                _join(self.get_context().get(_CLOCK, 0))

    __iter__ = __await__


def carry_logical_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Carry the recorder's tick across each hand-off to a pool thread or task.

    `submit_with_context` runs its job in a second copy of the context, where a tick is out of the
    pool's sight, so every module submits to the pool's `submit` directly.
    """
    real_submit, real_result = ThreadPoolExecutor.submit, Future.result
    real_to_thread, real_gather = asyncio.to_thread, asyncio.gather
    ends: weakref.WeakKeyDictionary[Future, list[int]] = weakref.WeakKeyDictionary()

    def submit(self, fn, /, *args, **kwargs):
        context, end = contextvars.copy_context(), [0]

        def run():
            try:
                return fn(*args, **kwargs)
            finally:
                end[0] = _CLOCK.get()

        future = real_submit(self, context.run, run)
        ends[future] = end
        return future

    def result(self, timeout=None):
        try:
            return real_result(self, timeout)
        finally:
            _join(ends.get(self, [0])[0])

    async def to_thread(func, /, *args, **kwargs):
        end = [0]

        def run():
            try:
                return func(*args, **kwargs)
            finally:
                end[0] = _CLOCK.get()

        try:
            return await real_to_thread(run)
        finally:
            _join(end[0])

    async def gather(*aws, return_exceptions=False):
        tasks = [asyncio.ensure_future(aw) for aw in aws]
        try:
            return await real_gather(*tasks, return_exceptions=return_exceptions)
        finally:
            for task in tasks:
                if isinstance(task, asyncio.Task) and task.done():
                    _join(task.get_context().get(_CLOCK, 0))

    def submit_in_context(executor, fn, /, *args, **kwargs):
        return executor.submit(fn, *args, **kwargs)

    real_submit_with_context = platform_executor.submit_with_context
    for module in list(sys.modules.values()):
        if getattr(module, "submit_with_context", None) is real_submit_with_context:
            monkeypatch.setattr(module, "submit_with_context", submit_in_context)

    monkeypatch.setattr(ThreadPoolExecutor, "submit", submit)
    monkeypatch.setattr(Future, "result", result)
    monkeypatch.setattr(asyncio, "to_thread", to_thread)
    monkeypatch.setattr(asyncio, "gather", gather)


class _ClassExecutor(ThreadPoolExecutor):
    def __init__(self) -> None:
        super().__init__()
        self._jobs: set[Future] = set()
        self._jobs_lock = threading.Lock()

    def submit(self, fn, /, *args, **kwargs):
        future = super().submit(fn, *args, **kwargs)
        with self._jobs_lock:
            self._jobs.add(future)
        future.add_done_callback(self._ended)
        return future

    def _ended(self, future: Future) -> None:
        with self._jobs_lock:
            self._jobs.discard(future)

    def drain(self) -> None:
        with self._jobs_lock:
            jobs = list(self._jobs)
        wait(jobs)


_DOOR_LOOP: list[tuple[asyncio.AbstractEventLoop, _ClassExecutor]] = []


@contextmanager
def door_loop() -> Iterator[None]:
    """One loop and pool for every first door, as a server keeps, so no answer pays to start
    threads.
    """
    loop, executor = asyncio.new_event_loop(), _ClassExecutor()
    loop.set_default_executor(executor)
    loop.set_task_factory(lambda loop, coro, **kwargs: _ClockTask(coro, loop=loop, **kwargs))
    _DOOR_LOOP.append((loop, executor))
    try:
        yield
    finally:
        _DOOR_LOOP.pop()
        executor.shutdown()
        loop.close()


def run_to_completion[T](main: Coroutine[Any, Any, T]) -> T:
    loop, executor = _DOOR_LOOP[-1]
    try:
        return loop.run_until_complete(main)
    finally:
        leftover = asyncio.all_tasks(loop)
        for task in leftover:
            task.cancel()
        if leftover:
            loop.run_until_complete(asyncio.wait(leftover))
        executor.drain()


def log_unit_decisions(monkeypatch: pytest.MonkeyPatch) -> None:
    for module in (phase_answer, definition_ground):
        real = module.decide_spec_unit

        def decide(*args, _real=real, **kwargs):
            decided = _real(*args, **kwargs)
            if _ACTIVE:
                _ACTIVE[-1].unit_decisions.append(decided)
            return decided

        monkeypatch.setattr(module, "decide_spec_unit", decide)


def log_relaxation_walks(monkeypatch: pytest.MonkeyPatch) -> None:
    walk = getattr(grounding, "elected_role_class_shape", None)
    if walk is None:
        # A base tree for the I9 fixture, whose relaxations walk no members.
        return

    def logged(*args, **kwargs):
        token, start = _RELAXATION_WALK.set(True), _CLOCK.get()
        try:
            return walk(*args, **kwargs)
        finally:
            _RELAXATION_WALK.reset(token)
            if _ACTIVE:
                with _ACTIVE[-1]._lock:
                    _ACTIVE[-1].relaxation_walks.append((start, _CLOCK.get()))

    monkeypatch.setattr(grounding, "elected_role_class_shape", logged)


def log_alternate_walks(monkeypatch: pytest.MonkeyPatch) -> None:
    walk = getattr(phase_place_materialise, "walk_alternate", None)
    if walk is None:
        # A base tree for the I9 fixture, whose alternates walk no members ahead.
        return

    def logged(*args, **kwargs):
        token = _ALTERNATE_WALK.set(True)
        try:
            return walk(*args, **kwargs)
        finally:
            _ALTERNATE_WALK.reset(token)

    monkeypatch.setattr(phase_place_materialise, "walk_alternate", logged)


def log_facet_options(monkeypatch: pytest.MonkeyPatch) -> None:
    def logged(build):
        def run(*args, **kwargs):
            token, start = _FACET_OPTIONS.set(True), _CLOCK.get()
            try:
                return build(*args, **kwargs)
            finally:
                _FACET_OPTIONS.reset(token)
                if _ACTIVE:
                    with _ACTIVE[-1]._lock:
                        _ACTIVE[-1].facet_builds.append((start, _CLOCK.get()))

        return run

    wrap_facet_option_builds(monkeypatch, logged)


def log_phases(monkeypatch: pytest.MonkeyPatch) -> None:
    def logged(phase):
        def begin() -> None:
            if _ACTIVE:
                _ACTIVE[-1].phases.append((phase.__name__, len(_ACTIVE[-1].requests)))

        if asyncio.iscoroutinefunction(phase):

            async def run(state):
                begin()
                return await phase(state)

        else:

            def run(state):
                begin()
                return phase(state)

        return run

    monkeypatch.setattr(pipeline, "_PHASES", tuple(logged(p) for p in pipeline._PHASES))
    monkeypatch.setattr(
        phase_answer, "_ground_elected_answer", logged(phase_answer._ground_elected_answer)
    )
    monkeypatch.setattr(
        definition_phases,
        "_DEFINITION_PHASES",
        tuple(logged(p) for p in definition_phases._DEFINITION_PHASES),
    )


@contextmanager
def recorded() -> Iterator[Recorder]:
    # Each answer walks members cold, so two answers the grid compares make the same walk.
    shared_enumerator().clear()
    recorder = Recorder()
    token = _CLOCK.set(0)
    _ACTIVE.append(recorder)
    try:
        yield recorder
    finally:
        _ACTIVE.pop()
        _CLOCK.reset(token)


@dataclass(frozen=True)
class Row:
    """`years` are what the index and graph state; `sdmx_years`, when given, are what SDMX returns,
    for an index ahead of or behind it. SDMX returns `blank_years` with an empty value.
    """

    stat_var: str
    facet_id: str
    place: str
    years: tuple[int, ...]
    creditor: str = CREDITOR
    sdmx_years: tuple[int, ...] | None = None
    blank_years: tuple[int, ...] = ()

    @property
    def read_years(self) -> tuple[int, ...]:
        return self.years if self.sdmx_years is None else self.sdmx_years


@dataclass(frozen=True)
class Answer:
    result: RegionResult | None
    refusal: str | None
    recorder: Recorder
    error: str | None = None

    @cached_property
    def part(self) -> Part | None:
        if self.result is None:
            return None
        response = assemble_region(
            self.result,
            extra_warnings=[],
            start_ms=0,
            engine_build="answer-invariants",
            max_candidates=_MAX_CANDIDATES,
        )
        return response.parts[0]

    @cached_property
    def specs(self) -> tuple[Spec, ...]:
        part = self.part
        if isinstance(part, DefinitePart):
            return (part.spec,)
        if isinstance(part, CandidatesPart) and self.result is not None:
            stated = {spec.spec_id: spec for spec in part.candidates.specs}
            return tuple(stated[spec.spec_id] for spec in self.result.specs)
        if isinstance(part, NoDataPart):
            return tuple(part.no_data.nearest_real or ())
        return ()


class _Bind:
    def __init__(self, also_plausible: Sequence[int], bindings: Sequence[SlotBindingDraft]):
        self._also_plausible, self._bindings = list(also_plausible), list(bindings)

    async def generate_structured(self, *, prompt, system, schema):
        return (
            elected_reply(0, bindings=self._bindings, also_plausible=self._also_plausible),
            None,
        )


def _fixture(facet_id: str) -> ObsFacetFixture:
    provenance, unit = FACETS[facet_id]
    return ObsFacetFixture(facet_id=facet_id, provenance_id=provenance, unit=unit)


_YEARS = range(1990, 2031)
RATE_BODY = recipe_table_bodies(
    _RECIPE.recipe_id,
    rates={USD: dict.fromkeys(_YEARS, 1.0), EUR: dict.fromkeys(_YEARS, 0.9)},
)[_RATES]
_RATE_AVAILABILITY = json.dumps(
    {
        "data": {
            "dataConstraints": [
                {"cubeRegions": [{"keyValues": [{"id": "observationAbout", "values": [USD, EUR]}]}]}
            ]
        }
    }
)


@dataclass(frozen=True, eq=False)
class World:
    route: str
    rows: tuple[Row, ...]
    stat_vars: Mapping[str, tuple[str, str | None]]
    also_plausible: tuple[int, ...] = ()
    asked_purpose: str | None = None
    walk_settles: bool = True
    build_year: int | None = None

    @property
    def role(self) -> bool:
        return self.route != "standard"

    @property
    def discovered(self) -> bool:
        return self.route.startswith("discovered")

    def lacks_total(self, stat_var: str) -> bool:
        """Whether the family has no total: every variable of the property asserts a purpose and
        they differ, so none narrows the family on nothing.
        """
        if self.role:
            return False
        measured = self.stat_vars[stat_var][0]
        purposes = [p for m, p in self.stat_vars.values() if m == measured]
        return self.asked_purpose is None and None not in purposes and len(set(purposes)) > 1

    @property
    def label(self) -> str:
        return "Test flow" if self.role else "Test amount"

    @property
    def bulk(self) -> bool:
        return self.route.endswith("bulk")

    @property
    def declared_roles(self) -> tuple[str, ...]:
        return ("creditor", "debtor") if self.role else ("observationAbout",)

    @cached_property
    def index(self) -> CoverageIndex:
        if not self.role:
            return build_coverage_index([], role_names={})
        return build_coverage_index(
            [(r.stat_var, r.facet_id, r.creditor, r.place, list(r.years)) for r in self.rows],
            role_names=dict.fromkeys(self.stat_vars, _ROLE_NAMES),
            facet_metadata={
                facet_id: FacetMetadata(provenance_id=provenance, unit=unit)
                for facet_id, (provenance, unit) in FACETS.items()
            },
            build_year=self.build_year,
        )

    @cached_property
    def coverage(self) -> CoverageSnapshot:
        return FakeCoverageService(self.index).snapshot()

    def _stat_var_arcs(self, stat_var: str) -> dict[str, tuple[str, ...]]:
        measured_property, purpose = self.stat_vars[stat_var]
        return {
            "typeOf": ("StatisticalVariable",),
            "populationType": ("FinancialFlow",),
            "measuredProperty": (measured_property,),
            "statType": ("measuredValue",),
            "measurementQualifier": ("Nominal",),
            **({"observationProperties": ("creditor", "debtor")} if self.role else {}),
            **({"constraintProperties": (PURPOSE,), PURPOSE: (purpose,)} if purpose else {}),
        }

    @cached_property
    def _nodes(self) -> dict:
        def arcs(stat_var: str) -> dict:
            return {
                prop: {"nodes": [{"dcid": value} for value in values]}
                for prop, values in self._stat_var_arcs(stat_var).items()
            }

        return {
            **{dcid: {"label": name, "type": "Country"} for dcid, name in PLACE_NAMES.items()},
            CREDITOR: {"label": "Credland", "type": "Country"},
            **{
                row.creditor: {"label": row.creditor, "type": "Country"}
                for row in self.rows
                if row.creditor != CREDITOR
            },
            **{
                stat_var: {
                    "label": "Test flow" if self.role else "Test amount",
                    "type": "StatisticalVariable",
                    "arcs": arcs(stat_var),
                }
                for stat_var in self.stat_vars
            },
            **{dcid: {"label": label} for dcid, label in SOURCE_LABELS.items()},
            _PURPOSE_ASKED: {"label": "Asked purpose"},
            _PURPOSE_HELD: {"label": "Held purpose"},
        }

    @cached_property
    def _resolved_places(self) -> dict:
        names = list(PLACE_NAMES.values())
        places = {name: dcid for dcid, name in PLACE_NAMES.items()}
        resolver = make_resolver(FakeGraph(nodes=self._nodes, resolve=places))
        return dict(zip(names, asyncio.run(resolver.resolve(names)), strict=True))

    @cached_property
    def _graph_obs(self) -> dict[str, list[dict]]:
        obs: dict[str, list[dict]] = {}
        for row in self.rows if not self.role else ():
            provenance, unit = FACETS[row.facet_id]
            obs.setdefault(f"{row.stat_var}|{row.place}", []).append(
                {
                    "facetId": row.facet_id,
                    **({"provenanceId": provenance} if provenance else {}),
                    "unit": unit,
                    "earliestDate": str(row.years[0]),
                    "latestDate": str(row.years[-1]),
                    "obsCount": len(row.years),
                    "dates": [str(y) for y in row.years],
                    "values": [1.0] * len(row.years),
                }
            )
        return obs

    @cached_property
    def _graphs(self) -> dict[str | None, FakeGraph]:
        return {}

    def graph(self, query: str | None = None) -> FakeGraph:
        if query not in self._graphs:
            scores = [0.9 - 0.05 * i for i in range(len(self.stat_vars))]
            detect = {query: {"svs": list(self.stat_vars), "cosine_scores": scores}}
            self._graphs[query] = _Graph(
                nodes=self._nodes,
                obs=self._graph_obs,
                detect=detect if query else {},
                resolve={name: dcid for dcid, name in PLACE_NAMES.items()},
            )
        return self._graphs[query]

    @cached_property
    def sdmx(self) -> FakeSdmxClient:
        observations: dict = {}
        for row in self.rows if self.role else ():
            provenance, unit = FACETS[row.facet_id]
            dates = tuple(str(y) for y in row.read_years)
            observations.setdefault(row.stat_var, {}).setdefault(
                (("creditor", row.creditor), ("debtor", row.place)), []
            ).append(
                Facet(
                    facet_id=row.facet_id,
                    provenance_id=provenance,
                    unit=unit,
                    earliest_date=dates[0],
                    latest_date=dates[-1],
                    obs_count=len(dates),
                    dates=dates,
                    values=tuple(
                        None if year in row.blank_years else 1.0 for year in row.read_years
                    ),
                )
            )
        return _Sdmx(
            observations=observations,
            availability={},
            scope_availability=scope_availability_of(self._graph_obs),
        )

    def _materialise_rows(self, request: httpx.Request) -> httpx.Response:
        params = request.url.params
        stat_var = params.get("c[variableMeasured]", "").removeprefix("dcid:")
        _record("materialise_sdmx", "GET" + RATE_TABLE_READ if stat_var == _RATES else "GET")
        if stat_var == _RATES and "/availability/" in request.url.path:
            return httpx.Response(
                200,
                text=_RATE_AVAILABILITY,
                headers={"content-type": "application/vnd.sdmx.structure+json;version=2.0.0"},
            )
        body = RATE_BODY if stat_var == _RATES else csv_header(self.declared_roles)
        place_key = "c[debtor]" if self.role else "c[observationAbout]"
        places = params[place_key].split(",") if place_key in params else None
        facet_ids = params["c[facetId]"].split(",") if "c[facetId]" in params else None
        period = params.get("c[TIME_PERIOD]")
        for row in self.rows:
            if row.stat_var != stat_var or (places is not None and row.place not in places):
                continue
            if facet_ids is not None and row.facet_id not in facet_ids:
                continue
            years = row.read_years[-1:] if period == "LATEST" else row.read_years
            if period not in (None, "LATEST"):
                years = tuple(year for year in years if str(year) in period.split(","))
            for year in years:
                body += csv_row(
                    stat_var=row.stat_var,
                    role_dcids=[row.creditor, row.place] if self.role else [row.place],
                    fixture=_fixture(row.facet_id),
                    date_str=str(year),
                    value=None if year in row.blank_years else 1.0,
                )
        return httpx.Response(200, text=body, headers={"content-type": SDMX_CSV_CONTENT_TYPE})

    @cached_property
    def materialise_graph(self) -> FakeGraphReader:
        facets: dict[tuple[str, str], list[MaterialiseFacet]] = {}
        for row in self.rows if not self.role else ():
            provenance, unit = FACETS[row.facet_id]
            facets.setdefault((row.stat_var, row.place), []).append(
                MaterialiseFacet(
                    facet_id=row.facet_id,
                    provenance_id=provenance,
                    measurement_method=None,
                    unit=unit,
                    obs_count=len(row.years),
                    earliest_date=str(row.years[0]),
                    latest_date=str(row.years[-1]),
                    scaling_factor=None,
                    dates=tuple(str(y) for y in row.years),
                    values=(1.0,) * len(row.years),
                )
            )
        arcs = {
            **{stat_var: self._stat_var_arcs(stat_var) for stat_var in self.stat_vars},
            **{
                node: node_arcs
                for source in SOURCE_LABELS
                for node, node_arcs in conversion_arcs(
                    recipe_id=_RECIPE.recipe_id, provenance_id=source, currencies=[USD, EUR]
                ).items()
            },
        }
        subjects: dict[tuple[str, str], list[str]] = {}
        for stat_var, (measured_property, _purpose) in self.stat_vars.items():
            subjects.setdefault((measured_property, "measuredProperty"), []).append(stat_var)
        return (MaterialiseGraph if self.walk_settles else UnwalkableGraph)(
            facets=facets,
            arcs=arcs,
            subjects={
                key: SubjectPage(dcids=tuple(dcids), truncated=False)
                for key, dcids in subjects.items()
            },
        )

    @cached_property
    def materialise_sdmx(self) -> MaterialiseSdmxClient:
        return MaterialiseSdmxClient(
            base_url=MATERIALISE_BASE_URL, transport=httpx.MockTransport(self._materialise_rows)
        )

    def _options(self, *, preview: bool) -> EngineOptions:
        return EngineOptions(
            include_observations=preview,
            materialise_graph=self.materialise_graph,
            materialise_sdmx=self.materialise_sdmx,
            rate_cache=RateTableCache(),
        )

    def first(
        self,
        places: Sequence[str],
        date_request: DateRequest | None,
        *,
        preview: bool,
        identity_version: IdentityVersion = "spec1",
        unit_text: str | None,
        source_scope: SourceScope | None = None,
    ) -> Answer:
        names = [] if self.discovered else [PLACE_NAMES[p] for p in places]
        if self.role:
            query = "debt flows" + (f" to {' and '.join(names)}" if names else "")
        else:
            query = "amount in " + " and ".join(names)
        graph = self.graph(query)
        pre_resolved = self._resolved_places
        bindings = (
            [
                SlotBindingDraft(
                    axis="what",
                    property_dcid=PURPOSE,
                    kind="value",
                    value_dcids=[self.asked_purpose],
                )
            ]
            if self.asked_purpose
            else []
        )

        async def run(recorder: Recorder) -> RegionResult:
            return await resolve_variable(
                "amount",
                identity_version=identity_version,
                entities=names,
                date_request=date_request,
                detect_query=query,
                role_query=query,
                entity_roles=door_roles_for_test_query(query, names) if self.role else None,
                pac=True,
                graph=graph,
                resolver=make_resolver(graph),
                pre_resolved=pre_resolved,
                llm=_Bind(self.also_plausible, bindings),
                sdmx=self.sdmx,
                base_timing={},
                unit_text=unit_text,
                coverage=self.coverage,
                options=self._options(preview=preview),
                source_scope=source_scope,
            )

        with recorded() as recorder:
            try:
                return Answer(run_to_completion(run(recorder)), None, recorder)
            except EngineInputError as refusal:
                return Answer(None, refusal.code, recorder)
            except Exception as error:
                return Answer(None, None, recorder, f"{type(error).__name__}: {error}")

    def resubmit(
        self,
        spec: Spec,
        *,
        preview: bool,
        facets: Mapping[str, object] | None = None,
        window: Mapping[str, object] | None = None,
    ) -> Answer:
        identity = spec.definition.identity
        if facets is not None or window is not None:
            payload = identity.model_dump(mode="python")
            if facets is not None:
                payload["facets"] = {**(payload.get("facets") or {}), **facets}
            if window is not None:
                payload["requested_window"] = window
            identity = BaseIdentity.model_validate(payload)
        with recorded() as recorder:
            try:
                result = resolve_definition(
                    identity_version="spec1",
                    inp=DefinitionPayload(
                        identity=identity,
                    ),
                    graph=self.graph(),
                    sdmx=self.sdmx,
                    coverage=self.coverage,
                    options=self._options(preview=preview),
                )
            except EngineInputError as refusal:
                return Answer(None, refusal.code, recorder)
            except Exception as error:
                return Answer(None, None, recorder, f"{type(error).__name__}: {error}")
            return Answer(result, None, recorder)

    def held(self, stat_var: str, place: str) -> dict[str, tuple[int, ...]]:
        return {
            row.facet_id: row.years
            for row in self.rows
            if row.stat_var == stat_var and row.place == place
        }


def _stat_var(route: str, name: str) -> str:
    return f"TESTFIXTURE/AnswerInvariants/{'Amount' if route == 'standard' else 'Flow'}{name}"


def world(route: str, row_set: str, kind: str, *, relaxed: bool = False) -> World:
    held = [
        (place, facet_id, years)
        for place, facets in ROW_SETS[row_set].items()
        for facet_id, years in facets
    ]
    first, second = _stat_var(route, ""), _stat_var(route, "Alt")
    walk_settles = row_set != UNSETTLED_ROW_SET
    if kind == "nearest_real":
        return World(
            route=route,
            rows=tuple(Row(second, facet_id, place, years) for place, facet_id, years in held),
            stat_vars={first: (_AMOUNT, _PURPOSE_ASKED), second: (_AMOUNT, _PURPOSE_HELD)},
            asked_purpose=None if relaxed else _PURPOSE_ASKED,
            walk_settles=walk_settles,
        )
    rows = [
        Row(first, facet_id, place, years)
        for place, facet_id, years in held
        if kind != "candidates" or place == ALAND
    ]
    if kind == "candidates":
        rows += [Row(second, facet_id, place, years) for place, facet_id, years in held]
    if kind == "definite":
        return World(
            route=route,
            rows=tuple(rows),
            stat_vars={first: (_AMOUNT, None)},
            walk_settles=walk_settles,
        )
    return World(
        route=route,
        rows=tuple(rows),
        stat_vars={first: (_AMOUNT, None), second: ("amountAlt", None)},
        also_plausible=(1,),
        walk_settles=walk_settles,
    )
