"""Related measures: the other members of the smallest StatVarGroup a definite answer's one
StatVar belongs to, with data at its places (`related`, `ResolvedSpec.related_measures`).

`related_measures_pakistan.json` holds dc/g/SDG_17.13.1 (Macroeconomic Dashboard), its 20
members and their facets at Pakistan as the dfo-dev graph serves them, the group "inflation
in Pakistan" elects from. Synthetic graphs pin the group rule, the member filters and the
minted identities; offline resolves pin the wiring into a definite answer, its fallback to
null and its serial depth.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from collections.abc import Callable, Coroutine, Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from dfo_apis.datasets.identities.adapter import resolve_definition_members
from dfo_apis.search.families.series.facts import read_five_tuple
from dfo_apis.search.families.shape import identity_shape_for
from dfo_apis.search.models.request import (
    ResubmitIdentityPayload,
)
from dfo_apis.search.models.response import ResolveResponse
from dfo_apis.search.models.spec.resolved_facts import (
    RelatedMeasure,
)
from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_apis.search.models.spec.spec_id import mint_identity
from dfo_apis.search.models.terms.grammar import (
    GraphRef,
    RequestedWindow,
    TimeWindow,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityFacetValueRequest,
    IdentityUnitRequest,
)
from dfo_apis.search.reading.words.dates import DateRequest
from dfo_apis.search.retrieval.clients.graph import SubjectsPage
from dfo_apis.search.retrieval.graph_reads import related
from dfo_apis.search.retrieval.graph_reads.related import (
    NO_RELATED,
    Related,
    RelatedMember,
    read_related,
    related_measures,
)
from dfo_apis.search.runtime.budgets.concurrency import scoped_concurrency
from dfo_apis.search.runtime.degraded_reads import recording_degraded_reads
from dfo_apis.search.runtime.errors import EngineInputError, GraphInfraError
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.views.members import MemberQuery
from dfo_data_tools.indexes.statvar_members.cache import MemberEnumerator
from search.engine.core import resolve_async
from search.engine.region import related_read
from search.engine.region.resubmit import resolve_spec_resubmit
from search.engine.region.result import RegionResult
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets._member_bounds import mint_bounds
from tests.apis.datasets.identities.test_resolve_definition_members_index import _STAMP
from tests.apis.search.support._base_identity import make_base, subject_entity
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import make_request, offline_resolve, walk_options
from tests.apis.search.support._virtual_clock import VirtualRequests
from tests.apis.search.test_facet_unit_gate_multi_statvar import NODES as _UNIT_GATE_NODES
from tests.apis.search.test_facet_unit_gate_multi_statvar import SV_A as _UNIT_GATE_A
from tests.apis.search.test_facet_unit_gate_multi_statvar import SV_B as _UNIT_GATE_B
from tests.apis.search.test_facet_unit_gate_multi_statvar import SV_C as _UNIT_GATE_ALT
from tests.apis.search.test_facet_unit_gate_multi_statvar import (
    SetPlusAltBindLLM,
    obs_facet,
)
from tests.apis.search.test_facet_unit_gate_multi_statvar import resolution as _unit_gate_resolution
from tests.apis.search.test_first_answer_place_scenarios import (
    EXECUTORS,
    FREE_CALLS,
    POOL_MODULES,
)
from tests.data_tools.materialise.conftest import FakeGraphReader
from tests.fixtures import FakeGraph, FakeLLM, PinnedDatetime, _load_json

pytestmark = pytest.mark.usefixtures(
    "common_readings",
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_FIXTURE = json.loads(
    (Path(__file__).parents[2] / "fixtures" / "related_measures_pakistan.json").read_text()
)
_INFLATION = "sdg/FP_CPI_TOTL_ZG"
_DASHBOARD = "dc/g/SDG_17.13.1"
_PAK, _KEN, _GHA = "country/PAK", "country/KEN", "country/GHA"
# Every reading of a 23-year Pakistan series overlaps inflation's 2000 to 2022 in full.
_FIRST_FIVE = [
    "sdg/BN_CAB_XOKA_GD_ZS",
    "sdg/BN_KLT_PTXL_CD",
    "sdg/BX_KLT_DINV_WD_GD_ZS",
    "sdg/DT_DOD_DECT_GN_ZS",
    "sdg/FI_RES_TOTL_MO",
]


_TWINNED = "sdg/BN_KLT_PTXL_CD"
# The deadline of the tests whose reads keep their threads and sleep up to 0.4 s: past every
# sleep, with room for a worker's garbage collection pause, which runs to about 2 s.
_THREADED_DEADLINE_S = 5.0


def _pakistan_graph(*, twins: bool = False) -> FakeGraph:
    nodes, obs = _pakistan_nodes(twins=twins)
    return FakeGraph(nodes=nodes, obs=obs, detect={}, resolve={})


def _pakistan_nodes(*, twins: bool = False) -> tuple[dict, dict]:
    """The dfo-dev graph's nodes and facets around inflation in Pakistan. `twins` adds to the
    dashboard a copy of `_TWINNED` and one of inflation, each sharing its original's
    five-tuple and constraints and so its identity, with its original's Pakistan facets."""
    nodes = {**_load_json("graph_nodes.json"), **_FIXTURE["nodes"]}
    obs = {**_load_json("graph_obs.json"), **_FIXTURE["obs"]}
    if twins:
        for original in (_TWINNED, _INFLATION):
            twin = f"{original}_TWIN"
            arcs = {**nodes[original]["arcs"], "name": {"nodes": [{"value": f"{twin} name"}]}}
            nodes[twin] = {**nodes[original], "arcs": arcs}
            obs[f"{twin}|{_PAK}"] = obs[f"{original}|{_PAK}"]
    return nodes, obs


def _read(
    graph: FakeGraph,
    *,
    stat_var: str = _INFLATION,
    arcs: Mapping | None = None,
    places: tuple[str, ...] = (_PAK,),
    window: RequestedWindow | None = None,
) -> Related:
    return read_related(
        stat_var=stat_var,
        arcs=arcs,
        places=places,
        window=window,
        graph=graph,
        deadline=time.monotonic() + 30,
    )


def _inflation_arcs() -> dict:
    return _FIXTURE["nodes"][_INFLATION]["arcs"]


def test_inflation_in_pakistan_offers_five_macroeconomic_dashboard_members():
    found = _read(_pakistan_graph(), arcs=_inflation_arcs())

    assert found.group == GraphRef(ref=_DASHBOARD, label="17.13.1: Macroeconomic Dashboard")
    assert [m.dcids for m in found.members] == [(dcid,) for dcid in _FIRST_FIVE]
    assert found.members[0].stat_var == GraphRef(
        ref=_FIRST_FIVE[0], label="Current account balance as a proportion of GDP"
    )


def test_members_order_by_shared_years_then_dcid_and_a_range_keeps_those_with_a_year_in_it(
    monkeypatch,
):
    """Bank capital (2013 to 2022) shares 10 years with inflation, the two cash and tax
    series (2000 only) 1; central government debt holds no Pakistan data."""
    monkeypatch.setattr(related, "RELATED_MEASURES_MAX", 20)
    graph = _pakistan_graph()

    every = [m.dcids[0] for m in _read(graph, arcs=_inflation_arcs()).members]
    in_range = [
        m.dcids[0]
        for m in _read(
            graph, arcs=_inflation_arcs(), window=TimeWindow(start_year=2015, end_year=2020)
        ).members
    ]

    assert len(every) == 18
    assert every[-3:] == ["sdg/FB_BNK_CAPA_ZS", "sdg/GC_BAL_CASH_GD_ZS", "sdg/GC_TAX_TOTL_GD_ZS"]
    assert {_INFLATION, "sdg/DP_DOD_DLD2_CR_CG_Z1"}.isdisjoint(every)
    assert in_range == every[:-2]


def test_a_stat_var_without_its_arcs_reads_its_groups():
    graph = _pakistan_graph()

    assert _read(graph) == _read(graph, arcs=_inflation_arcs())


# ---------------------------------------------------------------------------
# The group rule and the member filters, on synthetic graphs.
# ---------------------------------------------------------------------------

_SV = "Elected_Var"


def _var(
    *groups: str, measured: str = "count", constraints: Mapping[str, Mapping] | None = None
) -> dict:
    """A StatVar of Person in `groups`. Members sharing `measured` and `constraints` share
    one identity, so each member of a synthetic group names its own `measured`."""
    arcs: dict = {
        "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
        "populationType": {"nodes": [{"dcid": "Person"}]},
        "measuredProperty": {"nodes": [{"dcid": measured}]},
        "statType": {"nodes": [{"dcid": "measuredValue"}]},
        "memberOf": {"nodes": [{"dcid": group} for group in groups]},
    }
    for prop, target in (constraints or {}).items():
        arcs.setdefault("constraintProperties", {"nodes": []})["nodes"].append({"dcid": prop})
        arcs[prop] = {"nodes": [target]}
    return {"label": None, "type": "StatisticalVariable", "arcs": arcs}


def _group_graph(sizes: Mapping[str, int], *, elected_in: tuple[str, ...]) -> FakeGraph:
    """`_SV` in `elected_in`, and each group of `sizes` holding that many members, `_SV`
    among them where it belongs, every member with data at Kenya."""
    nodes = {_SV: _var(*elected_in)}
    for group, size in sizes.items():
        nodes[group] = _group(group)
        others = size - (group in elected_in)
        for i in range(others):
            nodes[f"{group}_member_{i:02d}"] = _var(group, measured=f"{group}_{i:02d}")
    obs = {f"{dcid}|{_KEN}": [_facet("2010", "2020")] for dcid in nodes}
    return FakeGraph(nodes=nodes, obs=obs, detect={}, resolve={})


def _group(dcid: str) -> dict:
    return {
        "label": f"Group {dcid}",
        "type": "StatVarGroup",
        "arcs": {"name": {"nodes": [{"value": f"Group {dcid}"}]}},
    }


def _facet(earliest: str, latest: str) -> dict:
    return {"earliestDate": earliest, "latestDate": latest, "obsCount": 1}


@pytest.mark.parametrize(
    ("sizes", "elected_in", "chosen"),
    [
        ({"g/a": 5, "g/b": 3}, ("g/a", "g/b"), "g/b"),
        ({"g/b": 3, "g/a": 3}, ("g/a", "g/b"), "g/a"),
        ({"g/a": 41, "g/b": 40}, ("g/a", "g/b"), "g/b"),
        ({"g/a": 1, "g/b": 4}, ("g/a", "g/b"), "g/b"),
        ({"g/a": 41}, ("g/a",), None),
        ({"g/a": 1}, ("g/a",), None),
    ],
    ids=["smallest", "tie_by_dcid", "over_40_ignored", "alone_ignored", "only_over_40", "alone"],
)
def test_the_smallest_group_of_2_to_40_members_is_read(sizes, elected_in, chosen):
    found = _read(
        _group_graph(sizes, elected_in=elected_in),
        stat_var=_SV,
        arcs=_var(*elected_in)["arcs"],
        places=(_KEN,),
    )

    if chosen is None:
        assert found == NO_RELATED
        return
    assert found.group == GraphRef(ref=chosen, label=f"Group {chosen}")
    assert [m.dcids for m in found.members] == [
        (f"{chosen}_member_{i:02d}",) for i in range(min(5, sizes[chosen] - 1))
    ]


class _Logged(FakeGraph):
    """Logs every graph method called by name."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.log: list[str] = []

    def node_arcs_many(self, *args, **kwargs):
        self.log.append("node_arcs_many")
        return super().node_arcs_many(*args, **kwargs)

    def node_subjects_many(self, *args, **kwargs) -> dict[str, SubjectsPage]:
        self.log.append("node_subjects_many")
        return super().node_subjects_many(*args, **kwargs)

    def node_arcs_batch(self, *args, **kwargs):
        self.log.append("node_arcs_batch")
        return super().node_arcs_batch(*args, **kwargs)

    def observation_facets_batch(self, *args, **kwargs):
        self.log.append("observation_facets_batch")
        return super().observation_facets_batch(*args, **kwargs)


def test_a_stat_var_in_no_group_reads_nothing():
    graph = _Logged(nodes={_SV: _var()}, obs={}, detect={}, resolve={})

    assert _read(graph, stat_var=_SV, arcs=_var()["arcs"], places=(_KEN,)) == NO_RELATED
    assert graph.log == []


def test_a_member_needs_data_at_every_place_and_resolved_constraints():
    resolved = {"gender": {"dcid": "Female"}}
    unresolved = {"gender": {"types": ["ProvisionalNode"]}}
    nodes = {
        _SV: _var("g/a"),
        "g/a": _group("g/a"),
        "Both_Places": _var("g/a", constraints=resolved),
        "One_Place": _var("g/a", measured="age"),
        "Unresolved": _var("g/a", constraints=unresolved),
    }
    both = [_facet("2010", "2020")]
    obs = {
        f"{_SV}|{_KEN}": both,
        f"{_SV}|{_GHA}": both,
        f"Both_Places|{_KEN}": both,
        f"Both_Places|{_GHA}": both,
        f"One_Place|{_KEN}": both,
        f"Unresolved|{_KEN}": both,
        f"Unresolved|{_GHA}": both,
    }
    graph = FakeGraph(nodes=nodes, obs=obs, detect={}, resolve={})

    found = _read(graph, stat_var=_SV, arcs=nodes[_SV]["arcs"], places=(_KEN, _GHA))

    assert [(m.dcids, dict(m.constraints)) for m in found.members] == [
        (("Both_Places",), {"gender": "Female"})
    ]


@pytest.mark.parametrize(
    ("window", "kept"),
    [
        (TimeWindow(start_year=2000, end_year=2000), False),
        (TimeWindow(start_year=2020, end_year=2020), False),
        (TimeWindow(start_year=1990, end_year=2020), True),
        (None, True),
    ],
    ids=["neither_place", "one_place", "both_places", "every_year"],
)
def test_a_range_keeps_a_member_only_when_every_place_holds_a_year_in_it(
    window: TimeWindow | None, kept: bool
):
    """Kenya holds the member in 1990 and Ghana in 2020, so their combined span covers 2000
    though neither place holds it then; the card offers it at both places."""
    nodes = {_SV: _var("g/a"), "g/a": _group("g/a"), "Split": _var("g/a", measured="age")}
    obs = {
        f"{_SV}|{_KEN}": [_facet("1990", "2020")],
        f"{_SV}|{_GHA}": [_facet("1990", "2020")],
        f"Split|{_KEN}": [_facet("1990", "1990")],
        f"Split|{_GHA}": [_facet("2020", "2020")],
    }
    graph = FakeGraph(nodes=nodes, obs=obs, detect={}, resolve={})

    found = _read(graph, stat_var=_SV, arcs=nodes[_SV]["arcs"], places=(_KEN, _GHA), window=window)

    assert [m.dcids for m in found.members] == ([("Split",)] if kept else [])


def test_a_group_with_no_other_member_kept_states_none():
    """The group qualifies, but its other member holds no facet at Kenya, so no measure is
    offered and no group is named."""
    nodes = {_SV: _var("g/a"), "g/a": _group("g/a"), "No_Data": _var("g/a", measured="age")}
    obs = {f"{_SV}|{_KEN}": [_facet("2010", "2020")]}
    graph = FakeGraph(nodes=nodes, obs=obs, detect={}, resolve={})

    assert _read(graph, stat_var=_SV, arcs=nodes[_SV]["arcs"], places=(_KEN,)) == NO_RELATED


@pytest.mark.parametrize("pin", ["CurrencyUSD", "national_currency"], ids=["ngdpd", "ngdp"])
def test_a_series_code_s_unit_pin_leaves_its_related_measures_every_unit(pin):
    """A part naming WEO's GDP code (NGDPD, in US dollars, or NGDP, in each place's own
    currency) reads under the code's unit hold (`pipeline._unit_hold`), and its related
    measures under the same hold. The hold narrows the code's StatVar alone, so a member
    reporting growth in percent keeps its facet at Kenya and is offered."""
    from types import MappingProxyType

    from dfo_apis.search.binding.source_code import SeriesCodeMembers
    from dfo_apis.search.retrieval.units.conversion_catalogue import (
        ConversionCatalogue,
        bound_conversion_catalogue,
    )
    from dfo_data_tools.indexes.binding.catalogue import bound_catalogue, unit_held_reads
    from dfo_data_tools.indexes.code_index.model.types import NationalCurrency
    from search.engine.region import pipeline
    from tests.data_tools.indexes.origin_catalogue.fake_catalogue import FakeCatalogue

    nodes = {_SV: _var("g/a"), "g/a": _group("g/a"), "Growth": _var("g/a", measured="growth")}
    obs = {
        f"{_SV}|{_KEN}": [
            {**_facet("2010", "2020"), "unit": "CurrencyUSD"},
            {**_facet("2010", "2020"), "unit": "CurrencyKES"},
        ],
        f"Growth|{_KEN}": [{**_facet("2010", "2020"), "unit": "Percent"}],
    }
    graph = FakeGraph(nodes=nodes, obs=obs, detect={}, resolve={})
    code = SeriesCodeMembers(
        code="NGDPD" if pin == "CurrencyUSD" else "NGDP",
        provenance="dc/base/IMF_WorldEconomicOutlook",
        dcids=(_SV,),
        unit=pin if pin == "CurrencyUSD" else NationalCurrency(role="observationAbout"),
    )
    conversion = ConversionCatalogue(
        recipes=MappingProxyType({}),
        tables=MappingProxyType({}),
        national_currencies=MappingProxyType({_KEN: "KES"}),
        default_base_year=2024,
    )
    with (
        bound_catalogue(FakeCatalogue()),
        bound_conversion_catalogue(conversion),
        unit_held_reads(pipeline._unit_hold(code)),
    ):
        found = _read(graph, stat_var=_SV, arcs=nodes[_SV]["arcs"], places=(_KEN,))

    assert [m.dcids for m in found.members] == [("Growth",)]


# ---------------------------------------------------------------------------
# Each member's identity.
# ---------------------------------------------------------------------------


def test_a_member_identity_is_its_own_shape_and_constraints_with_the_answer_places_and_years():
    nodes = {"Both_Places": _var("g/a", constraints={"gender": {"dcid": "Female"}})}
    arcs = nodes["Both_Places"]["arcs"]
    member = related.RelatedMember(
        dcids=("Both_Places",),
        stat_var=GraphRef(ref="Both_Places", label="Female count"),
        five_tuple=read_five_tuple(arcs),
        constraints={"gender": "Female"},
    )
    window = TimeWindow(start_year=2015, end_year=2020)
    _spec_id, elected = make_base(
        identity_shape_for(
            pop_type_dcid="EconomicActivity",
            meas_prop_dcid="amount",
            stat_type_dcid="measuredValue",
            meas_qual_dcid="Nominal",
            meas_denom_dcid=None,
        ),
        entities=[subject_entity(_KEN)],
        requested_window=window,
        explicit_facets={
            "unit": IdentityFacetValueRequest(
                request=IdentityUnitRequest(currency="EUR", prices="current")
            )
        },
    )

    # A hand-built open role on the elected identity. The elected family's roles say nothing
    # about the member's.
    elected = elected.model_copy(update={"open_roles": ["origin"]})

    [measure] = related_measures(
        Related(group=GraphRef(ref="g/a", label="Group a"), members=(member,)), elected
    )

    identity = measure.definition.identity
    assert measure.stat_var == GraphRef(ref="Both_Places", label="Female count")
    assert identity.model_dump(include={"shape"}, exclude_none=True)["shape"] == {
        "kind": "statvar_schema",
        "population_type": "Person",
        "measured_property": "count",
        "stat_type": "measuredValue",
    }
    assert [(s.property, s.binding.model_dump()) for s in identity.slots] == [
        ("gender", {"state": "value", "ref": "Female"})
    ]
    assert identity.facets is None
    assert identity.open_roles is None
    assert identity.entities == elected.entities
    assert identity.requested_window == elected.requested_window
    assert measure.definition.spec_id == mint_identity(identity.model_dump(exclude_none=True))[0]


@pytest.mark.parametrize("twins", [False, True], ids=["dev_graph", "twin_identities"])
def test_every_inflation_in_pakistan_member_resubmits_to_a_definite_answer_electing_it(
    monkeypatch, twins: bool
):
    """Each of the 18 Macroeconomic Dashboard measures with Pakistan data, posted back as its
    identity, answers definitely from the StatVars it names. Members
    sharing an identity make one measure naming them all, and one sharing inflation's makes
    none, since a mint of an identity reads every member that holds it."""
    monkeypatch.setattr(related, "RELATED_MEASURES_MAX", 20)
    nodes, obs = _pakistan_nodes(twins=twins)
    graph = FakeGraph(nodes=nodes, obs=obs, detect={}, resolve={})
    pairs = _pakistan_pairs(graph)
    assert len(pairs) == 18
    named = [dcid for member, _measure in pairs for dcid in member.dcids]
    assert f"{_INFLATION}_TWIN" not in named
    twinned, twinned_measure = next(pair for pair in pairs if _TWINNED in pair[0].dcids)
    assert twinned_measure.stat_var == twinned.stat_var
    assert twinned.stat_var.ref == _TWINNED
    assert twinned.dcids == ((_TWINNED, f"{_TWINNED}_TWIN") if twins else (_TWINNED,))

    mint_graph = _mint_graph(nodes)
    for member, measure in pairs:
        region = _resubmit(measure, graph)

        assert region.status == "definite", (measure.stat_var, region.no_data_reason)
        [spec] = region.specs
        assert spec.spec_id == measure.definition.spec_id
        assert spec.resolved.stat_vars.member_count == len(member.dcids)
        assert {sv.ref.ref for sv in spec.resolved.members} <= set(member.dcids)
        # A Datasets mint of the definition reads them.
        family = resolve_definition_members(
            MemberQuery(measure.definition.identity.model_dump(exclude_none=True)),
            spec_id=measure.definition.spec_id,
            graph=mint_graph,
            enumerator=MemberEnumerator(),
            code_index=CodeIndex(stamp=_STAMP, declarations=(), codes=(), statvars=()),
            bounds=mint_bounds(),
        ).family
        assert family == set(member.dcids), measure.stat_var
        # An answer reading several StatVars offers no related measures (`related_read`).
        if len(member.dcids) > 1:
            assert spec.resolved.related_measures is None
            continue
        # The answer lists its own siblings, never itself.
        assert spec.resolved.related_group == GraphRef(
            ref=_DASHBOARD, label="17.13.1: Macroeconomic Dashboard"
        )
        listed = {m.stat_var.ref for m in spec.resolved.related_measures or ()}
        assert listed
        assert listed.isdisjoint(member.dcids)


def test_a_resubmitted_sibling_lists_its_own_siblings():
    measure = next(m for m in _pakistan_measures() if m.stat_var.ref == "sdg/BN_CAB_XOKA_GD_ZS")

    [spec] = _resubmit(measure, _pakistan_graph()).specs

    assert [m.stat_var.ref for m in spec.resolved.related_measures or ()] == [
        "sdg/BN_KLT_PTXL_CD",
        "sdg/BX_KLT_DINV_WD_GD_ZS",
        "sdg/DT_DOD_DECT_GN_ZS",
        "sdg/FI_RES_TOTL_MO",
        "sdg/FM_LBL_BMNY_IR_ZS",
    ]


_CAB = "sdg/BN_CAB_XOKA_GD_ZS"


@pytest.mark.related_read_threads
@pytest.mark.parametrize(
    ("places", "facets", "outcome", "reads"),
    [
        ([_PAK], None, "definite", [_CAB]),
        ([_KEN], None, "no_observations", [_CAB]),
        ([], None, "no_observations", []),
        (
            [_PAK],
            {"measurementMethod": {"state": "value", "ref": "NoSuchMethod"}},
            "facet_not_available",
            [_CAB],
        ),
    ],
    ids=["definite", "no_data_at_place", "no_place", "refusal"],
)
def test_a_resubmit_waits_for_its_related_read_however_it_answers(
    monkeypatch,
    search_settings,
    places: list[str],
    facets: dict | None,
    outcome: str,
    reads: list[str],
):
    """The resubmit door waits for the related-measures read it started before it answers,
    so no read outlives the response. The read sleeps 0.2 s to outlast grounding, so only that
    wait lets it finish before an answer that ends before finalisation returns. An answer
    with no place starts no read (`related_read._qualifies`), so `no_matching_slice`, which
    grounding answers only with no place bound, never has one to wait for."""
    search_settings(related_measures_timeout_s=_THREADED_DEADLINE_S)
    finished: list[str] = []

    def _slow_read(**kwargs: Any) -> Related:
        time.sleep(0.2)
        finished.append(kwargs["stat_var"])
        return NO_RELATED

    monkeypatch.setattr(related_read, "read_related", _slow_read)
    measure = next(m for m in _pakistan_measures() if m.stat_var.ref == _CAB)
    posted = measure.definition.identity.model_dump(exclude_none=True)
    posted["entities"] = {"observationAbout": places} if places else {}
    if facets is not None:
        posted["facets"] = facets
    identity = BaseIdentity.model_validate(posted)

    try:
        region = resolve_spec_resubmit(
            identity_version="spec1",
            inp=ResubmitIdentityPayload(
                identity=identity,
            ),
            graph=_pakistan_graph(),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            coverage=empty_coverage_snapshot(),
            options=walk_options(_pakistan_graph()),
        )
        answered = region.no_data_reason or region.status
    except EngineInputError as refusal:
        answered = refusal.code

    assert answered == outcome
    assert finished == reads


def test_a_resubmit_logs_a_failed_related_read_it_answers_without(monkeypatch, caplog):
    """A defect in the read of a resubmit that answers before finalisation, which never
    takes it, is logged at error with its traceback, as one the answer takes is."""

    def _broken_read(**_kwargs: Any) -> Related:
        raise ValueError("a malformed page")

    monkeypatch.setattr(related_read, "read_related", _broken_read)
    measure = next(m for m in _pakistan_measures() if m.stat_var.ref == _CAB)
    posted = measure.definition.identity.model_dump(exclude_none=True)
    posted["entities"] = {"observationAbout": [_KEN]}
    identity = BaseIdentity.model_validate(posted)

    with caplog.at_level(logging.WARNING, logger=related_read.__name__):
        region = resolve_spec_resubmit(
            identity_version="spec1",
            inp=ResubmitIdentityPayload(
                identity=identity,
            ),
            graph=_pakistan_graph(),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            coverage=empty_coverage_snapshot(),
            options=walk_options(_pakistan_graph()),
        )

    assert region.no_data_reason == "no_observations"
    [record] = [r for r in caplog.records if r.name == related_read.__name__]
    assert record.levelno == logging.ERROR
    assert record.exc_info is not None


def _pakistan_pairs(graph: FakeGraph | None = None) -> list[tuple[RelatedMember, RelatedMeasure]]:
    """Every Macroeconomic Dashboard member with Pakistan data, up to
    `RELATED_MEASURES_MAX`, with the measure related to inflation in Pakistan it makes."""
    found = _read(graph or _pakistan_graph(), arcs=_inflation_arcs())
    return list(zip(found.members, related_measures(found, _inflation_elected()), strict=True))


def _pakistan_measures(graph: FakeGraph | None = None) -> list[RelatedMeasure]:
    """The measures of `_pakistan_pairs`."""
    return [measure for _member, measure in _pakistan_pairs(graph)]


def _inflation_elected() -> BaseIdentity:
    """Inflation in Pakistan's identity."""
    _spec_id, elected = make_base(
        identity_shape_for(
            pop_type_dcid="SDG_FP_CPI_TOTL_ZG",
            meas_prop_dcid="value",
            stat_type_dcid="measuredValue",
            meas_qual_dcid=None,
            meas_denom_dcid=None,
        ),
        entities=[subject_entity(_PAK, "Pakistan")],
    )
    return elected


def _mint_graph(nodes: Mapping[str, dict]) -> FakeMintGraphReader:
    """`nodes` as the Datasets member walk reads them."""
    return FakeMintGraphReader(
        arcs={
            dcid: {
                prop: tuple(n["dcid"] for n in arc.get("nodes", ()) if "dcid" in n)
                for prop, arc in node["arcs"].items()
            }
            for dcid, node in nodes.items()
            if isinstance(node, dict) and node.get("arcs")
        }
    )


def _resubmit(measure: RelatedMeasure, graph: FakeGraph) -> RegionResult:
    """`measure` posted back as its identity, as a client switching to it does."""
    definition = measure.definition
    return resolve_spec_resubmit(
        identity_version="spec1",
        inp=ResubmitIdentityPayload(
            identity=definition.identity,
        ),
        graph=graph,
        sdmx=FakeSdmxClient(observations={}, availability={}),
        coverage=empty_coverage_snapshot(),
        options=walk_options(graph),
    )


# ---------------------------------------------------------------------------
# Wiring into a definite answer.
# ---------------------------------------------------------------------------


def test_a_definite_answer_carries_its_related_group_and_measures():
    """Kenya's population reads Count_Person, whose smallest fixture group is Demographics."""
    [part] = offline_resolve(make_request("population of Kenya")).parts

    resolved = part.spec.resolved
    assert resolved.related_group == GraphRef(ref="dc/g/Demographics", label="dc/g/Demographics")
    assert [m.stat_var for m in resolved.related_measures or ()] == [
        GraphRef(ref="GrowthRate_Count_Person", label="Rate of Population Growth"),
        GraphRef(ref="LifeExpectancy_Person", label="Life Expectancy"),
        GraphRef(ref="Count_Person_PerArea", label="Population Density"),
    ]


class _FailingSubjects(FakeGraph):
    def node_subjects_many(self, *args, **kwargs) -> dict[str, SubjectsPage]:
        raise GraphInfraError("the reverse read failed", upstream_status=503)


class _HeldSubjects(FakeGraph):
    """Holds its reverse read until `answered` is set, so the read outlasts the answer
    however long the machine stalls."""

    def __init__(self, answered: threading.Event) -> None:
        super().__init__()
        self._answered = answered

    def node_subjects_many(self, *args, **kwargs) -> dict[str, SubjectsPage]:
        self._answered.wait(60)
        return super().node_subjects_many(*args, **kwargs)


class _BrokenSubjects(FakeGraph):
    def node_subjects_many(self, *args, **kwargs) -> dict[str, SubjectsPage]:
        raise ValueError("a malformed page")


@pytest.mark.parametrize(
    ("graph_type", "degraded"),
    [(FakeGraph, False), (_FailingSubjects, True)],
    ids=["read", "read-failed"],
)
def test_a_resubmit_whose_related_read_failed_is_degraded(graph_type, degraded: bool):
    """The resubmit door joins its related read as it finalises (`joined_related`); a failed
    read leaves the Spec without related measures and marks the region degraded, so no cache
    stores it. The figures are whole, so the search is not unfinished."""
    nodes, obs = _pakistan_nodes()
    measure = next(m for m in _pakistan_measures() if m.stat_var.ref == _CAB)

    region = _resubmit(measure, graph_type(nodes=nodes, obs=obs, detect={}, resolve={}))

    [spec] = region.specs
    assert (spec.resolved.related_group is None) is degraded
    assert region.degraded is degraded
    assert not region.search_unfinished


@pytest.mark.related_read_threads
@pytest.mark.parametrize(
    ("graph_for", "timeout_s", "level"),
    [
        (lambda _answered: _FailingSubjects(), 60.0, logging.WARNING),
        (_HeldSubjects, 0.05, logging.WARNING),
        (lambda _answered: _BrokenSubjects(), 60.0, logging.ERROR),
    ],
    ids=["fails", "late", "raises"],
)
def test_a_failed_or_late_read_leaves_the_answer_definite_with_null_related_measures(
    graph_for: Callable[[threading.Event], FakeGraph],
    timeout_s: float,
    level: int,
    search_settings,
    caplog,
):
    """A graph failure or a timeout logs a warning; any other exception in the read is a
    defect, logged at error with its traceback, and still leaves the answer standing.

    Only the late read meets its deadline. It is held until the answer has returned, and
    released inside `asyncio.run`, which waits for its thread. A failing read ends when the
    graph raises, so its budget is one no stalled worker reaches: under a 0.05 s budget, a
    thread started late on a loaded runner timed out before the graph raised, and logged the
    timeout's warning."""
    search_settings(related_measures_timeout_s=timeout_s)
    answered = threading.Event()

    async def answer() -> ResolveResponse:
        try:
            return await _first_answer(graph_for(answered))
        finally:
            answered.set()

    with caplog.at_level(logging.WARNING, logger=related_read.__name__):
        [part] = asyncio.run(answer()).parts

    assert part.status == "definite"
    assert part.spec.resolved.related_group is None
    assert part.spec.resolved.related_measures is None
    [record] = [r for r in caplog.records if r.name == related_read.__name__]
    assert record.levelno == level
    assert (record.exc_info is not None) is (level == logging.ERROR)


class _StalledSubjects(FakeGraph):
    def node_subjects_many(self, *args, deadline: float, **kwargs) -> dict[str, SubjectsPage]:
        time.sleep(max(0.0, deadline - time.monotonic()) + 0.01)
        return super().node_subjects_many(*args, deadline=deadline, **kwargs)


def _stalled_first_answer() -> Spec:
    [part] = offline_resolve(make_request("population of Kenya"), graph=_StalledSubjects()).parts
    return part.spec


def _stalled_resubmit() -> Spec:
    nodes, obs = _pakistan_nodes()
    measure = next(m for m in _pakistan_measures() if m.stat_var.ref == _CAB)
    graph = _StalledSubjects(nodes=nodes, obs=obs, detect={}, resolve={})
    [spec] = _resubmit(measure, graph).specs
    return spec


@pytest.mark.parametrize(
    ("answer", "group"),
    [(_stalled_first_answer, "dc/g/Demographics"), (_stalled_resubmit, _DASHBOARD)],
    ids=["first", "resubmit"],
)
def test_an_offline_read_stalled_past_its_deadline_is_still_stated(
    answer, group: str, search_settings
):
    """These tests run each related read on the thread that starts it
    (`conftest._related_reads_inline`), so an answer states what the doubles serve however
    long the machine stalls. On its own thread a read stalled past its deadline, as a garbage
    collection pausing a loaded worker stalls it, leaves the answer without it."""
    search_settings(related_measures_timeout_s=0.05)

    spec = answer()

    assert spec.resolved.related_group is not None
    assert spec.resolved.related_group.ref == group


def _first_answer(graph: FakeGraph | None = None) -> Coroutine[Any, Any, ResolveResponse]:
    return resolve_async(
        make_request("population of Kenya"),
        identity_version="spec1",
        graph=FakeGraph() if graph is None else graph,
        llm=FakeLLM(),
        sdmx=FakeSdmxClient(),
    )


def _sibling_resubmit() -> Coroutine[Any, Any, object]:
    """A resubmit of the current account balance, a Macroeconomic Dashboard member, in
    Pakistan, run off the event loop as the resubmit door runs it."""
    measure = next(m for m in _pakistan_measures() if m.stat_var.ref == "sdg/BN_CAB_XOKA_GD_ZS")
    return asyncio.to_thread(_resubmit, measure, _pakistan_graph())


_ALT_GROUP = "g/unit_gate_alt"
_ALT_SIBLING = "Test_UnitGate_AltSibling"


def _alternate_survivor() -> Coroutine[Any, Any, object]:
    """A bound USD unit drops the elected SET group, whose members hold only EUR and the rate
    table no euro rate, so its conversion refuses, and the alternate answers alone over a
    streamed preview. The alternate belongs to a two-member group whose other member has
    data at Kenya."""
    usd = [obs_facet(unit="CurrencyUSD", value=20.0)]
    alternate = _UNIT_GATE_NODES[_UNIT_GATE_ALT]
    nodes = {
        **_UNIT_GATE_NODES,
        _UNIT_GATE_ALT: {
            **alternate,
            "arcs": {**alternate["arcs"], "memberOf": {"nodes": [{"dcid": _ALT_GROUP}]}},
        },
        _ALT_GROUP: _group(_ALT_GROUP),
        _ALT_SIBLING: _var(_ALT_GROUP, measured="age"),
    }
    resolution = _unit_gate_resolution(
        obs={
            f"{_UNIT_GATE_A}|{_KEN}": [obs_facet(unit="CurrencyEUR", value=10.0)],
            f"{_UNIT_GATE_B}|{_KEN}": [obs_facet(unit="CurrencyEUR", value=5.0)],
            f"{_UNIT_GATE_ALT}|{_KEN}": usd,
            f"{_ALT_SIBLING}|{_KEN}": usd,
        },
        unit_text="US dollars",
        llm=SetPlusAltBindLLM(),
        also_plausible_svs=[_UNIT_GATE_ALT],
        stream_observations=True,
        nodes=nodes,
    )

    async def scoped() -> object:
        # A streamed answer launches its observations task into the request's scope.
        async with scoped_concurrency():
            return await resolution

    return scoped()


@pytest.mark.related_read_threads
@pytest.mark.parametrize(
    "door",
    [_first_answer, _sibling_resubmit, _alternate_survivor],
    ids=["first", "resubmit", "alternate_survivor"],
)
def test_the_related_reads_add_no_serial_step(monkeypatch, search_settings, door):
    """An answer takes as many serial steps with its related reads as without them on the
    first door, the resubmit door and this candidates answer whose survivor is an alternate.
    The guarantee in general is weaker. The reads start once the elected StatVar is known and
    run concurrently with the answer's other reads, so they delay it by at most their
    deadline. On the alternate-survivor path they add no step only because the options and
    preview take at least two serial reads."""
    search_settings(related_measures_timeout_s=_THREADED_DEADLINE_S)

    def depth() -> tuple[int, list[str]]:
        requests = VirtualRequests()
        with monkeypatch.context() as patched:
            requests.install(
                patched,
                doubles=(FakeGraph, FakeSdmxClient, FakeGraphReader, SdmxClient),
                pools=(*POOL_MODULES, related, related_read),
                executors=EXECUTORS,
                free=FREE_CALLS,
            )
            patched.setattr("dfo_apis.search.runtime.durable_memo.datetime", PinnedDatetime)
            requests.run(door())
        return requests.serial_depth(), [name for name, *_ in requests.spans]

    with_reads, names = depth()
    monkeypatch.setattr(related_read, "read_related", lambda **_kwargs: NO_RELATED)
    without_reads, _ = depth()

    assert "node_subjects_many" in names
    assert with_reads == without_reads


_GDP_NOMINAL = "Amount_EconomicActivity_GrossDomesticProduction_Nominal"


def _population_and_gdp() -> Coroutine[Any, Any, object]:
    """Brazil's population answers definitely and takes its read. Its GDP answers with
    candidates, which take none of the read the elected `_GDP_NOMINAL` started."""
    return resolve_async(
        make_request("population and GDP in Brazil"),
        identity_version="spec1",
        graph=FakeGraph(),
        llm=FakeLLM(),
        sdmx=FakeSdmxClient(),
    )


@pytest.mark.related_read_threads
@pytest.mark.parametrize(
    ("door", "read_s"),
    [(_first_answer, {"Count_Person": 0.2}), (_population_and_gdp, {_GDP_NOMINAL: 0.4})],
    ids=["taken", "untaken"],
)
def test_a_pass_waits_for_every_related_read_it_started(
    monkeypatch, search_settings, door, read_s: dict[str, float]
):
    """However a pass answers, every related-measures read it started has ended when the
    answer returns, including one no answer takes. The read named in `read_s` sleeps past
    the rest of the answer, others 0.05 s, and the check runs before `asyncio.run` shuts
    the loop's executor down, which would wait for them too."""
    search_settings(related_measures_timeout_s=_THREADED_DEADLINE_S)
    started: list[str] = []
    finished: list[str] = []

    def _slow_read(**kwargs: Any) -> Related:
        started.append(kwargs["stat_var"])
        time.sleep(read_s.get(kwargs["stat_var"], 0.05))
        finished.append(kwargs["stat_var"])
        return NO_RELATED

    monkeypatch.setattr(related_read, "read_related", _slow_read)

    async def answer() -> tuple[list[str], list[str]]:
        await door()
        return sorted(started), sorted(finished)

    started_by_return, finished_by_return = asyncio.run(answer())

    assert set(read_s) <= set(started_by_return)
    assert finished_by_return == started_by_return


@pytest.mark.related_read_threads
def test_a_read_that_finished_while_the_loop_was_held_is_stated(held_loop, search_settings):
    """The loop is held past the read's timer, as other questions on a busy server hold it,
    and the read finishes inside the hold. The answer states it, and no read is lost, so the
    answer can be stored."""
    search_settings(related_measures_timeout_s=600.0)

    with recording_degraded_reads() as lost:
        [part] = offline_resolve(make_request("population of Kenya"), graph=FakeGraph()).parts

    # The related read and the source listing, each held.
    assert len(held_loop.loops) == 2
    assert part.spec.resolved.related_group is not None
    assert (lost.reads, lost.cut) == ([], [])


@pytest.mark.related_read_threads
def test_a_cancelled_pass_ends_without_waiting_for_its_related_read(monkeypatch, search_settings):
    """A pass being cancelled, as on a client disconnect, cancels its related-measures reads
    and ends at once, with the read still held. Waiting would hold the cancellation for the
    read's remaining time, which the related budget here leaves far past the 20 s allowed."""
    search_settings(related_measures_timeout_s=600.0)
    started, release, returned = threading.Event(), threading.Event(), threading.Event()

    def _held_read(**_kwargs: Any) -> Related:
        started.set()
        release.wait(60)
        returned.set()
        return NO_RELATED

    monkeypatch.setattr(related_read, "read_related", _held_read)

    async def cancel_after_the_read_starts() -> None:
        answer = asyncio.create_task(_first_answer())
        try:
            assert await asyncio.to_thread(started.wait, 30), "the pass started no related read"
            answer.cancel()
            done, _ = await asyncio.wait({answer}, timeout=20)
            assert done and answer.cancelled(), "the cancellation waited for the read"
            assert not returned.is_set()
        finally:
            release.set()

    asyncio.run(cancel_after_the_read_starts())


class _HeldTask:
    """A related read's task that records whether it was cancelled."""

    def __init__(self) -> None:
        self.cancelled = False

    def cancel(self) -> None:
        self.cancelled = True


@pytest.mark.parametrize(
    ("asked", "answered", "partition", "restarted"),
    [
        ((2015, 2020), _INFLATION, None, False),
        ((2018, 2020), _INFLATION, None, True),
        ((2015, 2020), "Count_Person", None, True),
        ((2015, 2020), _INFLATION, "a-partition", True),
    ],
    ids=["same-years", "narrowed-years", "another-stat-var", "in-a-measure-family"],
)
def test_a_definite_answer_joins_its_related_read_only_for_its_own_stat_var_and_years(
    monkeypatch, asked: tuple[int, int], answered: str, partition: str | None, restarted: bool
):
    """A definite answer joins the related read the pass started only where it reads the
    answer's one StatVar, outside a measure family, over the answer's years. A request
    narrowed after the read started, as a conversion's period narrows it, an answer serving
    another StatVar, or one inside a measure family cancels that read and starts its own."""
    held = related_read.RelatedRead(
        stat_var=_INFLATION,
        window=TimeWindow(start_year=2015, end_year=2020),
        task=cast(Any, _HeldTask()),
    )
    fresh = related_read.RelatedRead(stat_var=answered, window=None, task=cast(Any, None))
    state = SimpleNamespace(
        related_read=held,
        measure_family=None,
        date_request=DateRequest(
            window=TimeWindow(start_year=asked[0], end_year=asked[1]), latest=False
        ),
        place=SimpleNamespace(roles=SimpleNamespace(roles=())),
        shape_draft=SimpleNamespace(sv_arc_facts=None),
    )
    monkeypatch.setattr(
        related_read, "_elected_measure_family", lambda _state, _mat: (partition, ())
    )
    monkeypatch.setattr(related_read, "start_related_read", lambda _state, **_kwargs: fresh)

    related_read.start_answer_related_read(
        cast(Any, state), cast(Any, SimpleNamespace(sv_dcids=[answered]))
    )

    assert (state.related_read is fresh, cast(_HeldTask, held.task).cancelled) == (
        restarted,
        restarted,
    )
    assert state.measure_family == (partition, ())
