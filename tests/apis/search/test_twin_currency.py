"""A registered twin is equivalent only in its cluster's currency.

IMF WEO GDP reports each country's national currency beside US dollars, with equal counts
and spans, so an unbound unit elects the national currency on the unit tiebreak. The
registry declares the GDP cluster in US dollars, so the twin serves and lists its US dollar
facets and binds them in its identity. A twin that reads another currency in the answer is
dropped.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence

import httpx
import pytest

from dfo_apis.search.binding.binders.base import Binder
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.models.terms.base import ROW_IDENTITY_CONTEXT
from dfo_apis.search.models.terms.grammar import TimeWindow
from dfo_apis.search.models.terms.identity import IdentityBindingValue
from dfo_apis.search.reading.words.dates import DateRequest
from dfo_apis.stores.specs.issued import IdentityVersion, admitting
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from search.engine.region.pipeline import resolve_variable
from search.engine.region.resubmit import resolve_spec_resubmit
from search.engine.region.resubmit_request import ResubmitIdentityPayload
from search.engine.region.state import EngineOptions
from tests.apis.search.support._binders import ReplyBinder
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import (
    MATERIALISE_BASE_URL,
    ObsFacetFixture,
    csv_header,
    csv_row,
    facet_from_fixture,
    walk_options,
)
from tests.apis.search.test_admissibility_table import (
    GDP_SOLE_OPTION,
    IMF_BINDINGS,
    IMF_GDP_NODE,
    IMF_GDP_SV,
    KEN,
    KENYA,
    NOMINAL_GDP_SV,
    SOMALIA,
    TIED,
    WB_NOMINAL_GDP_NODES,
    SoleOptionLLM,
)
from tests.data_tools.materialise._rate_table_support import (
    CONVERTIBLE_STAT_VAR_ARCS,
    RateTableServer,
    conversion_arcs,
    recipe_table_bodies,
)
from tests.data_tools.materialise.conftest import FakeGraphReader
from tests.fixtures import FakeGraph, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_WB_PROVENANCE = "dc/base/WorldDevelopmentIndicators"
_IMF_PROVENANCE = "provenance/IMFWorldEconomicOutlook"
_SPAN = {"earliestDate": "1980", "latestDate": "2024", "obsCount": 45}
_WB = {
    **_SPAN,
    "provenanceId": _WB_PROVENANCE,
    "unit": "USDollar",
    "facetId": "wb-usd",
}
_NATIONAL = {"country/KEN": "KES", "country/SOM": "SOS", "country/IND": "INR"}
_INDIA = {"India": "country/IND"}


def _imf(place: str, *, usd: bool) -> list[dict]:
    """The IMF facets at `place`, as dev serves them: one national-currency facet per
    country, and one US dollar facet shared by every country."""
    national = _NATIONAL[place]
    facets = [
        {
            **_SPAN,
            "provenanceId": _IMF_PROVENANCE,
            "unit": f"Currency{national}",
            "facetId": f"imf-{national}",
        }
    ]
    if usd:
        facets.append(
            {
                **_SPAN,
                "provenanceId": _IMF_PROVENANCE,
                "unit": "CurrencyUSD",
                "facetId": "imf-usd",
            }
        )
    return facets


def _wb_national(place: str) -> dict:
    national = _NATIONAL[place]
    return {**_WB, "unit": f"Currency{national}", "facetId": f"wb-{national}"}


_RECIPE = "ConversionRecipeDAC"
_SDMX_CSV = "application/vnd.sdmx.data+csv;version=2.0.0"


def _converting_options() -> EngineOptions:
    """Materialise clients that convert World Bank GDP at Kenya into Kenyan shillings and
    serve the IMF series in its native shilling facet."""
    wb = ObsFacetFixture(
        facet_id="wb-usd",
        points=(("2024", 100.0),),
        provenance_id=_WB_PROVENANCE,
        unit="USDollar",
    )
    imf = [
        ObsFacetFixture(
            facet_id=f"imf-{currency}",
            points=(("2024", value),),
            provenance_id=_IMF_PROVENANCE,
            unit=f"Currency{currency}",
        )
        for currency, value in (("KES", 13000.0), ("USD", 100.0))
    ]
    rows = {
        sv: csv_header(["observationAbout"])
        + "".join(
            csv_row(stat_var=sv, role_dcids=[KEN], fixture=f, date_str="2024", value=v)
            for f in fixtures
            for _, v in f.points
        )
        for sv, fixtures in ((NOMINAL_GDP_SV, [wb]), (IMF_GDP_SV, imf))
    }

    def observations(request: httpx.Request) -> httpx.Response:
        body = rows.get(request.url.params.get("c[variableMeasured]", ""), "")
        return httpx.Response(200, text=body, headers={"content-type": _SDMX_CSV})

    server = RateTableServer(
        recipe_table_bodies(
            _RECIPE,
            rates={
                currency: dict.fromkeys(range(1980, 2025), rate)
                for currency, rate in (("CurrencyUSD", 1.0), ("CurrencyKES", 130.0))
            },
        ),
        fallback=observations,
    )
    graph = FakeGraphReader(
        arcs={
            NOMINAL_GDP_SV: dict(CONVERTIBLE_STAT_VAR_ARCS),
            IMF_GDP_SV: dict(CONVERTIBLE_STAT_VAR_ARCS),
            **conversion_arcs(
                recipe_id=_RECIPE,
                provenance_id=_WB_PROVENANCE,
                currencies={"CurrencyUSD": (), "CurrencyKES": (KEN,)},
            ),
            **conversion_arcs(
                recipe_id=_RECIPE,
                provenance_id=_IMF_PROVENANCE,
                currencies={"CurrencyUSD": (), "CurrencyKES": (KEN,)},
            ),
        },
        facets={
            (NOMINAL_GDP_SV, KEN): [facet_from_fixture(wb)],
            (IMF_GDP_SV, KEN): [facet_from_fixture(f) for f in imf],
        },
    )
    return EngineOptions(
        materialise_graph=graph,
        materialise_sdmx=server.client(base_url=MATERIALISE_BASE_URL),
        rate_cache=RateTableCache(),
    )


def _resolve(
    svs: dict[str, dict],
    bindings: Sequence[SlotBindingDraft],
    places: Mapping[str, str],
    *,
    identity_version: IdentityVersion = "spec1",
    binder: Binder | None = None,
    wb_absent: frozenset[str] = frozenset(),
    imf_absent: frozenset[str] = frozenset(),
    wb_national: bool = False,
    imf_usd: bool = True,
    unit_text: str | None = None,
    date_request: DateRequest | None = None,
    imf_facets=None,
    wb_facets: Sequence[dict] = (_WB,),
):
    """`wb_national` adds a World Bank facet in each place's national currency, as WDI
    reports at India. `imf_facets` stands in for `_imf` and `wb_facets` for the World Bank
    US dollar facet."""
    imf_facets = imf_facets or _imf
    query = "GDP of " + " and ".join(places)
    obs = {
        f"{IMF_GDP_SV}|{dcid}": imf_facets(dcid, usd=imf_usd)
        for dcid in places.values()
        if dcid not in imf_absent
    }
    obs |= {
        f"{NOMINAL_GDP_SV}|{dcid}": [*wb_facets, *([_wb_national(dcid)] if wb_national else [])]
        for dcid in places.values()
        if dcid not in wb_absent
    }
    graph = FakeGraph(
        nodes={
            **{dcid: {"label": name, "type": "Country"} for name, dcid in places.items()},
            **svs,
        },
        detect={query: {"svs": list(svs), "cosine_scores": TIED}},
        resolve=dict(places),
        obs=obs,
    )
    return asyncio.run(
        resolve_variable(
            query,
            identity_version=identity_version,
            entities=list(places),
            date_request=date_request,
            detect_query=query,
            role_query=query,
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            binder=binder,
            llm=SoleOptionLLM([1], bindings),
            base_timing={},
            sdmx=FakeSdmxClient(
                observations={}, availability={}, scope_availability=graph.scope_availability
            ),
            coverage=empty_coverage_snapshot(),
            unit_text=unit_text,
            options=_converting_options() if unit_text is not None else None,
        )
    )


def _reading(spec) -> tuple[str, str | None, object]:
    """A spec's StatVar, served unit and identity unit binding."""
    (stat_var,) = [sv.ref.ref for sv in spec.resolved.members]
    unit = spec.resolved.facets.get("unit")
    return (
        stat_var,
        unit.ref if unit is not None else None,
        (spec.definition.identity.facets or {}).get("unit"),
    )


_IMF_IN_USD = (IMF_GDP_SV, "CurrencyUSD", IdentityBindingValue(ref="CurrencyUSD"))
_WB_IN_USD = (NOMINAL_GDP_SV, "USDollar", None)


@pytest.mark.parametrize(
    ("svs", "bindings", "places", "wb_absent", "served", "listed", "binder"),
    [
        pytest.param(
            {**WB_NOMINAL_GDP_NODES, IMF_GDP_SV: IMF_GDP_NODE},
            GDP_SOLE_OPTION,
            KENYA,
            frozenset(),
            _WB_IN_USD,
            _IMF_IN_USD,
            None,
            id="imf-listed",
        ),
        pytest.param(
            {IMF_GDP_SV: IMF_GDP_NODE, **WB_NOMINAL_GDP_NODES},
            IMF_BINDINGS,
            SOMALIA,
            frozenset({"country/SOM"}),
            _IMF_IN_USD,
            _WB_IN_USD,
            ReplyBinder(),
            id="imf-served-first",
        ),
    ],
)
def test_the_imf_twin_reads_us_dollars(svs, bindings, places, wb_absent, served, listed, binder):
    """Each twin serves US dollars. The engine binds the IMF twin's unit, which has other
    currencies, and only a dump for `/v2` says so."""
    result = _resolve(svs, bindings, places, wb_absent=wb_absent, binder=binder)

    assert result.status == "definite", result
    (spec,) = result.specs
    assert _reading(spec) == served
    assert [_reading(twin) for twin in spec.resolved.equivalent_readings] == [listed]
    for reading in (spec, *spec.resolved.equivalent_readings):
        unit = reading.resolved.facets["unit"]
        chosen = _reading(reading) == _IMF_IN_USD
        assert (unit.basis == "bound", unit.chosen_by_engine) == (chosen, chosen)
        assert "chosen_by_engine" not in unit.model_dump()
        assert ("chosen_by_engine" in unit.model_dump(context=ROW_IDENTITY_CONTEXT)) == chosen


@pytest.mark.parametrize("version", ["spec1", 2])
def test_a_latest_answer_elected_among_twins_merges_by_its_plan_on_v2(version):
    """A same-shape merge rebuilds the plan of a region with a `coverage_form`, and so elects one
    latest year over the places of its parts. An answer of version 1 keeps its parts' years."""
    latest = DateRequest(window=None, latest=True)
    with admitting(version):
        result = _resolve(
            {**WB_NOMINAL_GDP_NODES, IMF_GDP_SV: IMF_GDP_NODE},
            GDP_SOLE_OPTION,
            KENYA,
            date_request=latest,
            identity_version=version,
        )
    assert result.status == "definite", result
    assert (result.coverage_form is not None) is (version == 2)


@pytest.mark.parametrize(
    ("svs", "places", "imf_absent", "served"),
    [
        pytest.param(
            {IMF_GDP_SV: IMF_GDP_NODE, **WB_NOMINAL_GDP_NODES},
            _INDIA,
            frozenset({"country/IND"}),
            (NOMINAL_GDP_SV, "USDollar", IdentityBindingValue(ref="USDollar")),
            id="no-data-election-answered-in-usd",
        ),
        pytest.param(
            {IMF_GDP_SV: IMF_GDP_NODE},
            KENYA,
            frozenset(),
            _IMF_IN_USD,
            id="lone-imf-in-usd",
        ),
    ],
)
def test_a_cluster_member_serves_the_cluster_currency_with_no_twin_beside_it(
    svs, places, imf_absent, served
):
    """A member of the GDP cluster serves US dollars whatever else is on the menu. World
    Bank GDP answering for an IMF election with no data at India serves its US dollar facet
    beside the rupee one, and a lone IMF candidate serves its US dollar facet beside the
    shilling one."""
    result = _resolve(svs, IMF_BINDINGS, places, imf_absent=imf_absent, wb_national=True)

    assert result.status == "definite", result
    (spec,) = result.specs
    assert _reading(spec) == served
    assert not spec.resolved.equivalent_readings


@pytest.mark.parametrize(
    ("imf_usd", "unit_text", "unit"),
    [
        pytest.param(False, None, "USDollar", id="no-usd-facet"),
        pytest.param(True, "Kenyan shillings", "CurrencyKES", id="unit-request-kes"),
    ],
)
def test_a_twin_read_outside_the_cluster_currency_is_dropped(imf_usd, unit_text, unit):
    """Where the IMF series serves Kenyan shillings, because it has no US dollar facet or
    the query asks for shillings, it is not World Bank GDP's reading. It was admitted as the
    same concept, so it is dropped rather than offered, and World Bank GDP answers in the
    served unit."""
    result = _resolve(
        {**WB_NOMINAL_GDP_NODES, IMF_GDP_SV: IMF_GDP_NODE},
        GDP_SOLE_OPTION,
        KENYA,
        imf_usd=imf_usd,
        unit_text=unit_text,
    )

    assert result.status == "definite", result
    (spec,) = result.specs
    assert _reading(spec)[:2] == (NOMINAL_GDP_SV, unit)
    assert not spec.resolved.equivalent_readings


def _dated(facet: dict, first: int, last: int) -> dict:
    """`facet` holding a point in every year from `first` to `last`, its dates listed."""
    years = [str(year) for year in range(first, last + 1)]
    return {
        **facet,
        "earliestDate": years[0],
        "latestDate": years[-1],
        "obsCount": len(years),
        "dates": years,
        "values": [1.0] * len(years),
    }


@pytest.mark.parametrize(
    ("wb_last", "served", "listed", "binder"),
    [
        pytest.param(2023, _IMF_IN_USD, _WB_IN_USD, ReplyBinder(), id="world-bank-lacks-two-years"),
        pytest.param(2025, _WB_IN_USD, _IMF_IN_USD, None, id="world-bank-holds-every-year"),
    ],
)
def test_the_preferred_twin_answers_only_where_it_holds_every_requested_year(
    wb_last, served, listed, binder
):
    """ "GDP of Kenya from 2010 to 2025" elects IMF GDP, which holds all 16 years. World Bank
    GDP is the registry's preferred member and answers in its place only when it holds
    them all; holding 2010 to 2023 it is listed beside the IMF answer, which keeps its 16
    observations."""
    result = _resolve(
        {IMF_GDP_SV: IMF_GDP_NODE, **WB_NOMINAL_GDP_NODES},
        IMF_BINDINGS,
        KENYA,
        date_request=DateRequest(window=TimeWindow(start_year=2010, end_year=2025), latest=False),
        imf_facets=lambda place, *, usd: [_dated(f, 2010, 2025) for f in _imf(place, usd=usd)],
        wb_facets=[_dated(_WB, 2010, wb_last)],
        binder=binder,
    )

    assert result.status == "definite", result
    (spec,) = result.specs
    assert _reading(spec) == served
    assert [_reading(twin) for twin in spec.resolved.equivalent_readings] == [listed]
    assert spec.resolved.coverage.window == TimeWindow(
        start_year=2010, end_year=2025 if served == _IMF_IN_USD else wb_last
    )


def _imf_with_unitless(place: str, *, usd: bool) -> list[dict]:
    """The IMF facets at `place`, and one stating no unit that holds more observations than
    either."""
    return [
        *_imf(place, usd=usd),
        {
            **_SPAN,
            "obsCount": 60,
            "latestDate": "2025",
            "provenanceId": _IMF_PROVENANCE,
            "facetId": "imf-unitless",
        },
    ]


@pytest.mark.parametrize(
    ("svs", "bindings", "wb_absent"),
    [
        pytest.param({IMF_GDP_SV: IMF_GDP_NODE}, IMF_BINDINGS, frozenset(), id="definite"),
        pytest.param(
            {IMF_GDP_SV: IMF_GDP_NODE, **WB_NOMINAL_GDP_NODES},
            IMF_BINDINGS,
            frozenset({KEN}),
            id="candidates",
        ),
    ],
)
def test_a_cluster_currency_answer_serves_what_its_resubmit_serves(svs, bindings, wb_absent):
    """IMF GDP at Kenya reports shillings, US dollars and a facet stating no unit. The
    answer binds US dollars in its identity, so it serves the US dollar facet alone, and an
    unchanged resubmit of that identity serves the same facets and observations."""
    result = _resolve(svs, bindings, KENYA, wb_absent=wb_absent, imf_facets=_imf_with_unitless)

    assert result.status == "definite", result
    spec = result.specs[0]
    assert _reading(spec) == _IMF_IN_USD
    graph = FakeGraph(
        nodes={KEN: {"label": "Kenya", "type": "Country"}, IMF_GDP_SV: IMF_GDP_NODE},
        obs={f"{IMF_GDP_SV}|{KEN}": _imf_with_unitless(KEN, usd=True)},
    )
    posted = resolve_spec_resubmit(
        identity_version="spec1",
        inp=ResubmitIdentityPayload(
            identity=spec.definition.identity,
        ),
        graph=graph,
        sdmx=FakeSdmxClient(
            observations={}, availability={}, scope_availability=graph.scope_availability
        ),
        coverage=empty_coverage_snapshot(),
        options=walk_options(graph),
    )

    assert posted.status == "definite", posted
    (resubmitted,) = posted.specs
    assert _reading(resubmitted) == _reading(spec)
    assert {axis: f.ref for axis, f in resubmitted.resolved.facets.items()} == {
        axis: f.ref for axis, f in spec.resolved.facets.items()
    }
    assert resubmitted.resolved.coverage == spec.resolved.coverage
    assert spec.resolved.coverage.observation_count == 45


def _imf_split(place: str, *, usd: bool) -> list[dict]:
    """The IMF facets at `place`, US dollars from 2017 to 2019 and the national currency from
    2020 to 2022."""
    usd_facet, national_facet = _imf(place, usd=True)[::-1]
    return [_dated(usd_facet, 2017, 2019), _dated(national_facet, 2020, 2022)]


def test_a_cluster_answer_states_its_own_currency_s_years_for_a_window_outside_them():
    """IMF GDP at Kenya runs 2017 to 2019 in US dollars, the GDP cluster's currency, and
    2020 to 2022 in shillings. The part reads only the US dollar series
    (`phase_place_materialise._cluster_hold`), so 2021 answers the window gap, naming the
    years the US dollar series runs, though the shilling series holds 2021."""
    result = _resolve(
        {IMF_GDP_SV: IMF_GDP_NODE},
        IMF_BINDINGS,
        KENYA,
        date_request=DateRequest(window=TimeWindow(start_year=2021, end_year=2021), latest=False),
        imf_facets=_imf_split,
    )

    assert result.status == "no_data", result
    assert result.no_data_reason == "no_observations"
    fact = result.window_gap_fact
    assert fact is not None, result
    assert (fact.code, fact.data_years) == ("year_unavailable", (2017, 2019)), fact


def test_a_cluster_hold_reads_its_probe_within_the_request_deadline():
    """The facet read that decides a twin cluster's hold (`_cluster_hold`) runs within the
    part's deadline, as every other read of the part does, and holds IMF GDP at Kenya to US
    dollars."""
    from types import SimpleNamespace
    from typing import Any, cast

    from search.engine.region.phase_place_materialise import _cluster_hold
    from search.engine.region.place_context import PlaceContext
    from tests.apis.search.support._builders import subject_place_roles

    deadlines: list[float | None] = []

    class _Recording(FakeGraph):
        def observation_facets_batch(self, stat_vars, entities, needs_dates=False, **kwargs):
            deadlines.append(kwargs.get("deadline"))
            return super().observation_facets_batch(stat_vars, entities, needs_dates, **kwargs)

    graph = _Recording(obs={f"{IMF_GDP_SV}|{KEN}": _imf(KEN, usd=True)})
    state = SimpleNamespace(
        unit_request=None, unit_facet_filter=None, code_unit=None, graph=graph, deadline=123.0
    )
    shape = SimpleNamespace(declared_roles=None, sv_arc_facts={IMF_GDP_SV: {}})
    target = PlaceContext(
        roles=subject_place_roles(KEN), probe_dcids=None, mode="bound", scope_warning=None
    )

    hold = _cluster_hold(cast(Any, state), cast(Any, shape), target)

    assert hold is not None
    assert hold.currency == "USD"
    assert deadlines == [123.0]
