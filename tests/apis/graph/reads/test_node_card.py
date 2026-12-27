"""A variable's card on the node route and its `facets` list on the members route, read through
the surface: one profile read per response, place kinds from each place's own node, the national
currencies once per generation, and a failed read leaving a transient gap."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Executor, ThreadPoolExecutor
from contextlib import contextmanager

import httpx
import pytest

from dfo_apis.graph.reads.card_reads import (
    CardReadCaches,
    FactsRead,
)
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.datacommons.graph.wire.records import SubjectPage
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue, current_catalogue
from dfo_data_tools.indexes.binding.release import (
    bound_release,
    current_release,
    served_content_key,
)
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Catalogue
from dfo_data_tools.indexes.origin_catalogue.tables.origins import DFO
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata, RoleNames
from dfo_data_tools.materialise.reads.place_scope import (
    DEFAULT_SCOPE_CHILD_TYPE,
    DEFAULT_SCOPE_PARENT,
)
from dfo_data_tools.materialise.run.pipeline import materialise_spec
from dfo_data_tools.materialise.run.request import MaterialisationRequest
from dfo_data_tools.materialise.vocabulary.window import RequestedWindow
from dfo_data_tools.platform.generation.provider import UNKNOWN_GENERATION
from tests.apis.graph.conftest import FakeGraphNodeReader, native_graph_client, wait_until
from tests.apis.search.support._fake_coverage import FakeCoverageService, build_coverage_index
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import (
    provenance_row,
    restrictive_catalogue,
)
from tests.data_tools.materialise.conftest import FakeGraphReader
from tests.data_tools.release.support import KEYED_ALIKE_CHANGES, release_keyed_alike

pytestmark = pytest.mark.usefixtures("_register_dfo_graph_pack")

_GDP = "GDP_Nominal"
_DEFLATOR = "GDP_Deflator"
_FLOWS = "Amount_Flows"
_WEO = "provenance/IMFWorldEconomicOutlook"
_OTHER = "provenance/SomewhereElse"
_FRANCE, _GERMANY, _AFRICA = "country/FRA", "country/DEU", "africa"
_SDMX_BASE = "https://datacommons.one.org/core/api"


def _facet(facet_id: str, unit: str, method: str | None) -> Facet:
    """An annual facet at one place: reported values from 2000 to 2020, or estimates for 2019
    and 2020, one observation a year."""
    first = 2000 if method is None else 2019
    return Facet(
        facet_id=facet_id,
        provenance_id=_WEO,
        measurement_method=method,
        unit=unit,
        observation_period="P1Y",
        obs_count=2020 - first + 1,
        earliest_date=str(first),
        latest_date="2020",
    )


_USD = _facet("fUSD", "CurrencyUSD", None)
_EUR = _facet("fEUR", "CurrencyEUR", "Estimated")
_PERCENT = _facet("fPct", "Percent", None)


class _ProfileGraph(FakeGraphReader):
    """`FakeGraphReader` taking the facet read's byte cap, and calling `before_facets_read`
    before each facet read when it is set."""

    before_facets_read: Callable[[], object] | None = None

    def observation_facets_batch_many(
        self,
        *,
        stat_vars: Sequence[str],
        entities: Sequence[str],
        deadline: float | None = None,
        max_bytes: int | None = None,
    ) -> dict[str, dict[str, list[Facet]]]:
        if self.before_facets_read is not None:
            self.before_facets_read()
        return super().observation_facets_batch_many(
            stat_vars=stat_vars, entities=entities, deadline=deadline
        )


def _profile_graph() -> _ProfileGraph:
    return _ProfileGraph(
        facets={
            (_GDP, _FRANCE): [_USD, _EUR],
            (_GDP, _GERMANY): [_USD, _EUR],
            (_DEFLATOR, _FRANCE): [_PERCENT],
            (_DEFLATOR, _AFRICA): [_PERCENT],
        },
        child_places={(DEFAULT_SCOPE_PARENT, DEFAULT_SCOPE_CHILD_TYPE): [_FRANCE, _GERMANY]},
    )


_NODES: dict[str, dict[str, tuple[str, ...]]] = {
    _GDP: {"typeOf": ("StatisticalVariable",), "name": ("GDP, current prices",)},
    _DEFLATOR: {"typeOf": ("StatisticalVariable",), "name": ("GDP deflator",)},
    _FLOWS: {"typeOf": ("StatisticalVariable",), "name": ("Flows",)},
    _FRANCE: {"typeOf": ("Country",), "name": ("France",)},
    _GERMANY: {"typeOf": ("Country",), "name": ("Germany",)},
    _AFRICA: {"typeOf": ("Continent",), "name": ("Africa",)},
    "Estimated": {"typeOf": ("MeasurementMethodEnum",), "name": ("estimated",)},
    "Percent": {"typeOf": ("UnitOfMeasure",), "name": ("percent",)},
    "CurrencyEUR": {"typeOf": ("CurrencyUnit",), "nationalCurrencyOf": (_FRANCE, _GERMANY)},
    "CurrencyUSD": {"typeOf": ("CurrencyUnit",), "nationalCurrencyOf": ("country/USA",)},
}
_CURRENCY_UNITS = {
    ("CurrencyUnit", "typeOf"): SubjectPage(dcids=("CurrencyEUR", "CurrencyUSD"), truncated=False)
}


_FACTS = ("name", "typeOf")


class _Reads(FakeGraphNodeReader):
    """Records each name and type read, and fails one that names a dcid in `fail_facts`, or
    the national-currency listing when `fail_currencies` is set. With `release`, a facts read
    waits for it, or only one naming a dcid in `hold` when that is set."""

    def __init__(
        self,
        *,
        fail_facts: frozenset[str] = frozenset(),
        fail_currencies: bool = False,
        release: threading.Event | None = None,
        hold: frozenset[str] | None = None,
    ) -> None:
        super().__init__(nodes=_NODES, subjects=_CURRENCY_UNITS)
        self.fail_facts = fail_facts
        self._fail_currencies = fail_currencies
        self._release = release
        self._hold = hold
        self.fact_reads: list[tuple[str, ...]] = []
        self.facts_landed = threading.Event()

    def node_arcs_many(self, dcids, *, properties, deadline=None):
        if tuple(properties) != _FACTS:
            return super().node_arcs_many(dcids, properties=properties, deadline=deadline)
        self.fact_reads.append(tuple(sorted(dcids)))
        if self._release is not None and (self._hold is None or self._hold.intersection(dcids)):
            assert self._release.wait(timeout=5.0), "the test never released the facts read"
        if self.fail_facts.intersection(dcids):
            raise GraphReadError("names and types unavailable")
        found = super().node_arcs_many(dcids, properties=properties, deadline=deadline)
        self.facts_landed.set()
        return found

    def node_subjects(self, dcid, *, property, filters=None, max_results, deadline=None):
        if self._fail_currencies:
            raise GraphReadError("currency listing unavailable")
        return super().node_subjects(
            dcid, property=property, filters=filters, max_results=max_results, deadline=deadline
        )


@pytest.fixture
def weo_catalogue(serve_catalogue) -> Catalogue:
    catalogue = restrictive_catalogue(
        provenances=[provenance_row(_WEO, DFO)], dfo_variables=[_GDP, _DEFLATOR, _FLOWS]
    )
    serve_catalogue(catalogue)
    return catalogue


def _coverage() -> FakeCoverageService:
    """A role-bearing variable with one facet in percent, between two parties."""
    return FakeCoverageService(
        build_coverage_index(
            [(_FLOWS, "fFlows", "donor/A", "recipient/B", [2010, 2011])],
            role_names={
                _FLOWS: RoleNames(donor="financingProvider", recipient="financingRecipient")
            },
            facet_metadata={
                "fFlows": FacetMetadata(
                    provenance_id=_WEO, unit="Percent", observation_period="P1Y"
                )
            },
        )
    )


def _two_facet_coverage() -> FakeCoverageService:
    """The role-bearing variable with a facet in percent between two pairs of parties, and one
    in US dollars between one pair over more years."""
    return FakeCoverageService(
        build_coverage_index(
            [
                (_FLOWS, "fFlows", "donor/A", "recipient/B", [2010, 2011]),
                (_FLOWS, "fFlows", "donor/A", "recipient/C", [2010, 2011]),
                (_FLOWS, "fFlowsUSD", "donor/A", "recipient/B", [2008, 2009, 2010, 2011, 2012]),
            ],
            role_names={
                _FLOWS: RoleNames(donor="financingProvider", recipient="financingRecipient")
            },
            facet_metadata={
                "fFlows": FacetMetadata(
                    provenance_id=_WEO, unit="Percent", observation_period="P1Y"
                ),
                "fFlowsUSD": FacetMetadata(
                    provenance_id=_WEO, unit="CurrencyUSD", observation_period="P1Y"
                ),
            },
        )
    )


def _mint_dispatches(
    stat_var: str,
    declared_roles: tuple[str, ...],
    *,
    profile_graph: _ProfileGraph,
    coverage: FakeCoverageService,
) -> set[str]:
    """The facet ids a mint of `stat_var` binding no place, year or facet dispatches, over the
    card's graph, availability and coverage. Each data read answers no rows."""
    availability = profile_graph.scope_availability()

    header = (
        f"STRUCTURE,STRUCTURE_ID,ACTION,variableMeasured,{','.join(declared_roles)},unit,"
        "measurementMethod,observationPeriod,provenance,TIME_PERIOD,OBS_VALUE,scalingFactor,"
        "facetId\r\n"
    )

    def answer(request: httpx.Request) -> httpx.Response:
        if (response := availability.respond(request)) is not None:
            return response
        return httpx.Response(
            200, text=header, headers={"content-type": "application/vnd.sdmx.data+csv"}
        )

    result = materialise_spec(
        MaterialisationRequest(
            stat_var=f"dcid:{stat_var}",
            role_bindings={},
            declared_roles=declared_roles,
            facet_bindings={},
            window=RequestedWindow(kind="all"),
        ),
        sdmx=SdmxClient(base_url=_SDMX_BASE, transport=httpx.MockTransport(answer)),
        graph=profile_graph,
        parties={},
        materialiser_build="build",
        capability_version="cap",
        coverage=coverage.snapshot().index,
    )
    return {str(entry["dispatch_facet_id"]) for entry in result.trace.facets}


@pytest.mark.parametrize(
    ("stat_var", "declared_roles"),
    [
        pytest.param(_GDP, ("observationAbout",), id="subject-only"),
        pytest.param(_FLOWS, ("financingProvider", "financingRecipient"), id="role-bearing"),
    ],
)
def test_a_cards_default_facets_are_the_ones_a_no_place_mint_dispatches(
    weo_catalogue, stat_var, declared_roles
):
    profile_graph = _profile_graph()
    with native_graph_client(
        graph=_Reads(),
        coverage=_two_facet_coverage(),
        profile_graph=profile_graph,
        availability=profile_graph.scope_availability(),
    ) as client:
        response = client.get("/internal/graph/nodes", params={"id": stat_var})
    assert response.status_code == 200, response.text
    (item,) = response.json()["items"]
    card = item["detail"]
    with bound_catalogue(weo_catalogue):
        dispatched = _mint_dispatches(
            stat_var,
            declared_roles,
            profile_graph=_profile_graph(),
            coverage=_two_facet_coverage(),
        )

    default = card["stat_var"]["availability"]["default"]["facets"]
    assert dispatched
    assert set(default) == dispatched


@contextmanager
def _caches(
    graph: FakeGraphNodeReader, dcp: Executor, *, chunk_size: int, drivers: int = 1
) -> Iterator[CardReadCaches]:
    caches = CardReadCaches(
        graph=graph,
        executor=dcp,
        drivers=drivers,
        generation=UNKNOWN_GENERATION,
        maxsize=100,
        chunk_size=chunk_size,
        chunk_timeout_s=5.0,
        detached_timeout_s=5.0,
    )
    try:
        yield caches
    finally:
        caches.close()


def test_facts_land_chunk_by_chunk_and_a_later_read_takes_only_the_missing():
    graph = _Reads(fail_facts=frozenset({_AFRICA}))
    wanted = [_FRANCE, _GERMANY, _AFRICA, "Percent"]

    async def read(caches: CardReadCaches) -> tuple[FactsRead, FactsRead]:
        first = await caches.node_facts(wanted, deadline=time.monotonic() + 5.0)
        graph.fail_facts = frozenset()
        return first, await caches.node_facts(wanted, deadline=time.monotonic() + 5.0)

    with ThreadPoolExecutor(max_workers=2) as dcp, _caches(graph, dcp, chunk_size=2) as caches:
        first, second = asyncio.run(read(caches))

    assert (sorted(first.facts), first.complete) == ([_GERMANY, _FRANCE], False)
    assert (sorted(second.facts), second.complete) == (sorted(wanted), True)
    assert second.facts[_AFRICA].types == ("Continent",)
    assert graph.fact_reads == [
        (_GERMANY, _FRANCE),
        ("Percent", _AFRICA),
        ("Percent", _AFRICA),
    ]


class _ReleaseNames(_Reads):
    """Names each node after the release bound to the read, as the release answers a DFO
    variable's name."""

    def node_arcs_many(self, dcids, *, properties, deadline=None):
        if tuple(properties) != _FACTS:
            return super().node_arcs_many(dcids, properties=properties, deadline=deadline)
        self.fact_reads.append(tuple(sorted(dcids)))
        release = current_release().release_id
        return {dcid: {"name": (f"{dcid} at {release}",), "typeOf": ("Thing",)} for dcid in dcids}


@pytest.mark.parametrize(
    ("changed", "shared"), KEYED_ALIKE_CHANGES.values(), ids=KEYED_ALIKE_CHANGES
)
def test_facts_read_under_one_release_are_read_again_under_the_next(
    changed: tuple[str, ...], shared: bool
):
    """A release serving other views is read afresh, and one serving the same views reads the
    facts the first read."""
    first = release_keyed_alike("rev-1")
    second = release_keyed_alike("rev-2", changed=changed)
    graph = _ReleaseNames()

    async def read(caches: CardReadCaches) -> list[str | None]:
        names = []
        for release in (first, second, first):
            with bound_release(release):
                found = await caches.node_facts([_FRANCE], deadline=time.monotonic() + 5.0)
            names.append(found.facts[_FRANCE].name)
        return names

    with ThreadPoolExecutor(max_workers=2) as dcp, _caches(graph, dcp, chunk_size=2) as caches:
        names = asyncio.run(read(caches))

    read_under = (first, first, first) if shared else (first, second, first)
    assert names == [f"{_FRANCE} at {release.release_id}" for release in read_under]
    assert len(graph.fact_reads) == (1 if shared else 2)


def test_the_driver_reads_every_chunk_after_its_caller_stops_waiting():
    release = threading.Event()
    graph = _Reads(release=release)
    wanted = [_FRANCE, _GERMANY]

    async def read(caches: CardReadCaches) -> tuple[FactsRead, FactsRead]:
        first = await caches.node_facts(wanted, deadline=time.monotonic() + 0.1)
        release.set()
        await asyncio.to_thread(wait_until, lambda: len(graph.fact_reads) == 2)
        return first, await caches.node_facts(wanted, deadline=time.monotonic() + 5.0)

    with ThreadPoolExecutor(max_workers=2) as dcp, _caches(graph, dcp, chunk_size=1) as caches:
        first, second = asyncio.run(read(caches))

    assert (first.facts, first.complete) == ({}, False)
    assert second.complete
    assert graph.fact_reads == [(_FRANCE,), (_GERMANY,)]


def test_a_cached_read_returns_at_once_while_every_driver_is_held():
    release = threading.Event()
    graph = _Reads(release=release, hold=frozenset({_GERMANY, _AFRICA, "Percent"}))

    async def read(caches: CardReadCaches) -> tuple[FactsRead, FactsRead, float, FactsRead, int]:
        warm = await caches.node_facts([_FRANCE], deadline=time.monotonic() + 5.0)
        for held in (_GERMANY, _AFRICA):
            await caches.node_facts([held], deadline=time.monotonic() + 0.05)
        await asyncio.to_thread(wait_until, lambda: len(graph.fact_reads) == 3)
        started = time.monotonic()
        cached = await caches.node_facts([_FRANCE], deadline=started + 2.0)
        waited = time.monotonic() - started
        cold = await caches.node_facts(["Percent"], deadline=time.monotonic() + 0.1)
        return warm, cached, waited, cold, caches._drivers._work_queue.qsize()

    with (
        ThreadPoolExecutor(max_workers=4) as dcp,
        _caches(graph, dcp, chunk_size=1, drivers=2) as caches,
    ):
        try:
            warm, cached, waited, cold, queued = asyncio.run(read(caches))
        finally:
            release.set()

    assert warm.complete
    assert (list(cached.facts), cached.complete, waited < 1.0) == ([_FRANCE], True, True)
    # The cold read found no free driver by its deadline, so it left none queued to read later.
    assert (cold.facts, cold.complete, queued) == ({}, False, 0)
    assert graph.fact_reads == [(_FRANCE,), (_GERMANY,), (_AFRICA,)]


class _CatalogueReads(_Reads):
    """`_Reads` whose facts read needs the request's origin catalogue bound, as the
    catalogue-aware graph reader's does."""

    def node_arcs_many(self, dcids, *, properties, deadline=None):
        current_catalogue()
        return super().node_arcs_many(dcids, properties=properties, deadline=deadline)


def test_the_driver_reads_under_the_callers_bound_catalogue():
    graph = _CatalogueReads()

    async def read(caches: CardReadCaches) -> FactsRead:
        with bound_catalogue(restrictive_catalogue(provenances=[provenance_row(_WEO, DFO)])):
            return await caches.node_facts([_FRANCE], deadline=time.monotonic() + 5.0)

    with ThreadPoolExecutor(max_workers=2) as dcp, _caches(graph, dcp, chunk_size=1) as caches:
        read_facts = asyncio.run(read(caches))
        key = (_FRANCE, served_content_key())
        cached = caches._facts.cached_many([key])

    assert read_facts.complete
    assert read_facts.facts[_FRANCE].types == ("Country",)
    assert cached == {key: read_facts.facts[_FRANCE]}


def test_a_read_past_its_deadline_starts_no_driver_though_a_slot_is_free():
    graph = _Reads()

    async def read(caches: CardReadCaches) -> tuple[FactsRead, bool]:
        expired = await caches.node_facts([_FRANCE], deadline=time.monotonic() - 1.0)
        return expired, caches._driver_slots.locked()

    with ThreadPoolExecutor(max_workers=2) as dcp, _caches(graph, dcp, chunk_size=1) as caches:
        expired, held = asyncio.run(read(caches))

    assert (expired.facts, expired.complete, held) == ({}, False, False)
    assert graph.fact_reads == []
