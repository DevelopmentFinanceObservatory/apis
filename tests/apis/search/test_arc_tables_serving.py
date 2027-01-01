"""Search reads a DFO or base candidate's schema from the catalogue's arc tables, and a variable
outside them live.
"""

from __future__ import annotations

import asyncio
import contextvars
import dataclasses
import gc
import json
import logging
import threading
import weakref
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NoReturn, cast

import httpx
import pytest

from dfo_apis.search.binding.bind import PopulationKind, population_kind
from dfo_apis.search.families.places.place import ConsultedPresence
from dfo_apis.search.families.representative import shape_disagreement_props
from dfo_apis.search.families.series.facts import (
    read_constraints,
    read_five_tuple,
    read_name,
)
from dfo_apis.search.families.shape import ShapeDraft
from dfo_apis.search.families.values import bound_values, walked_members
from dfo_apis.search.families.values.bound_values import (
    RoleClassWalks,
    elected_role_class_shape,
    five_tuple_member_facts,
    held_members,
    read_held_families,
    shape_member_facts,
)
from dfo_apis.search.families.values.measure_election import (
    RoleKeys,
    shape_query,
)
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.families.values.walked_members import (
    MembershipAuthority,
    MembershipResolution,
    held_family_exact,
    held_family_memo,
    narrowed_to,
)
from dfo_apis.search.models.parts.warning_codes import REDUNDANT_BINDING_DROPPED
from dfo_apis.search.models.terms.grammar import GraphRef
from dfo_apis.search.reading.matches.quantity import QuantityRequirement
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.clients.graph_client import LiveGraphClient
from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient
from dfo_apis.search.retrieval.graph_reads.derive import derive_shapes, member_group_class
from dfo_apis.search.retrieval.materialise.results import NoDataDraft
from dfo_apis.search.retrieval.materialise.standard_members import (
    AdmittedStandardMembers,
    admit_standard_members,
    default_scope_members,
)
from dfo_apis.search.runtime.clients.llm_clients import SupportsLLM
from dfo_apis.search.runtime.errors import FamilyNotResolvableError
from dfo_apis.search.scope.state import ScopeState
from dfo_data_tools.indexes.binding.release import ReleaseNotBound, bound_release
from dfo_data_tools.indexes.code_index.tokens import tokenize
from dfo_data_tools.indexes.entity_resolution.admission import Admission
from dfo_data_tools.indexes.entity_resolution.resolver import EntityResolver
from dfo_data_tools.indexes.origin_catalogue.serving.artifact import load_catalogue
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Catalogue, CatalogueSnapshot
from dfo_data_tools.indexes.origin_catalogue.serving.graph_reads import table_arcs
from dfo_data_tools.indexes.origin_catalogue.tables.arc_tables import ArcTablesBuilder
from dfo_data_tools.indexes.origin_catalogue.tables.families import (
    FamilyKey,
    FamilySummary,
    family_tables,
    summarise_table,
)
from dfo_data_tools.indexes.origin_catalogue.tables.frozen_arcs import served_arcs
from dfo_data_tools.indexes.origin_catalogue.tables.origins import BASE, UN_SYSTEM
from dfo_data_tools.indexes.origin_catalogue.tables.un_mirror import (
    EMPTY_UN_MIRROR,
    UnArc,
    UnVariable,
)
from dfo_data_tools.indexes.statvar_members.member_groups import MultiValuedConstraint
from dfo_data_tools.materialise.reads.place_scope import DefaultPlaceScope, DefaultPresence
from dfo_data_tools.release.serving.service import Release, ReleaseService
from scripts.stage_origin_catalogue_fixture import stage_fixture
from search.engine.region import phase_place_materialise
from search.engine.region import state as region_state
from search.engine.region.alternate_guard import AlternateJudge, query_pins
from search.engine.region.arcs import standard_bindings_from_arcs
from search.engine.region.candidates import (
    _Alternate,
    _materialise_alt_shapes,
    _prewarm_places,
    alternate_representative,
)
from search.engine.region.option_coverage import RoleServedFilter, _pick_population
from search.engine.region.phase_place_materialise import (
    _cover_unbound,
    _group_stat_vars,
    _lacks_presence,
    _place_contexts,
    _read_taker_stat_vars,
    _stand_in_members,
)
from search.engine.region.phase_rank_bind import (
    _family_constraints,
    _named_value_bindings,
    _selected_members,
    _value_label_spans,
    value_requirements,
)
from search.engine.region.phase_shared import _elected_flagged_match
from search.engine.region.pipeline import resolve_variable
from search.engine.region.place_context import PlaceContext, place_context
from search.engine.region.place_roles import PlaceAssignment
from search.engine.region.state import (
    EngineOptions,
    ResolveState,
    _elected_stat_vars,
    taker_stat_vars,
)
from tests.apis.search.support._binders import elected_reply
from tests.apis.search.support._builders import subject_place_roles
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._presence import raw_presence
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import (
    provenance_row,
    restrictive_catalogue,
    un_mirror,
    un_variable,
)
from tests.data_tools.indexes.origin_catalogue.support import (
    JobTables,
    build_arc_tables,
    build_labelled,
)
from tests.data_tools.release.recorded import recorded_dfo_arcs
from tests.data_tools.release.support import TEST_REVISION, build_view_release
from tests.fixtures import FakeGraph, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_OURS_HOST = "ours.example.org"
_UN_HOST = "un.example.org"

_WDI = "dc/base/WorldDevelopmentIndicators"
_TOPIC = "dc/topic/GDP"
_NOMINAL = "Amount_EconomicActivity_GrossDomesticProduction_Nominal"
_REAL = "Amount_EconomicActivity_GrossDomesticProduction_RealValue"
_UNLISTED = "Amount_EconomicActivity_GrossNationalIncome_Nominal"


def _variable(name: str, gdp_type: str) -> dict:
    def target(dcid: str, *types: str) -> dict:
        return {"nodes": [{"dcid": dcid, "name": dcid, "types": list(types)}]}

    return {
        "typeOf": target("StatisticalVariable", "Class"),
        "name": {"nodes": [{"value": name}]},
        "populationType": target("EconomicActivity", "Class"),
        "measuredProperty": target("amount", "Property"),
        "statType": target("measuredValue", "Property"),
        "constraintProperties": {
            "nodes": [
                {"dcid": "activitySource", "name": "activitySource", "types": ["Property"]},
                {"dcid": "gdpType", "name": "gdpType", "types": ["Property"]},
            ]
        },
        "activitySource": target("GrossDomesticProduction", "EconomicActivitySourceEnum"),
        "gdpType": target(gdp_type, "GDPTypeEnum"),
    }


def _catalogue():
    return restrictive_catalogue(
        provenances=[provenance_row(_WDI, BASE)],
        base_variables={_NOMINAL: ([_WDI], []), _REAL: ([_WDI], [])},
        topics={_TOPIC: (_NOMINAL, _REAL)},
        arcs=build_arc_tables(
            dfo={},
            base={
                _NOMINAL: _variable("Nominal GDP", "Nominal"),
                _REAL: _variable("Real GDP", "RealValue"),
            },
            schema={},
        ),
    )


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[httpx.Request]:
    """Every HTTP request the process sends, each answered as the mixer answers nodes it does not
    have.
    """
    requests: list[httpx.Request] = []

    def send(self: httpx.Client, request: httpx.Request, **_kwargs: object) -> httpx.Response:
        requests.append(request)
        nodes = json.loads(request.content).get("nodes", []) if request.content else []
        return httpx.Response(200, json={"data": {node: {} for node in nodes}}, request=request)

    monkeypatch.setattr(httpx.Client, "send", send)
    return requests


@pytest.fixture
def client() -> LiveGraphClient:
    return LiveGraphClient(base=f"https://{_OURS_HOST}", un_base_url=f"https://{_UN_HOST}/core/api")


def test_deriving_our_topic_and_held_variables_sends_the_graph_nothing(
    sent: list[httpx.Request], client: LiveGraphClient, bind_catalogue
) -> None:
    bind_catalogue(_catalogue())

    (shape,) = derive_shapes(
        confirmed_svs=[_TOPIC, _NOMINAL],
        graph=client,
        sv_scores={_TOPIC: 0.9, _NOMINAL: 0.8},
        sv_types={_TOPIC: "Topic", _NOMINAL: "StatisticalVariable"},
    )

    assert set(shape.sv_arc_facts or {}) == {_NOMINAL, _REAL}
    assert "gdpType" in {slot.property_dcid for slot in shape.slot_keys}
    assert shape.pop_type_name == "EconomicActivity"
    assert sent == []


def test_a_variable_outside_the_arc_tables_is_read_live(
    sent: list[httpx.Request], client: LiveGraphClient, bind_catalogue
) -> None:
    bind_catalogue(_catalogue())

    labels = client.node_labels_batch([_NOMINAL, _UNLISTED])

    assert labels == {_NOMINAL: "Nominal GDP"}
    assert [request.url.host for request in sent] == [_OURS_HOST]
    assert _UNLISTED in sent[0].content.decode()
    assert _NOMINAL not in sent[0].content.decode()


def test_every_recalled_hit_is_grouped_and_only_unmirrored_hits_are_read_live(
    monkeypatch: pytest.MonkeyPatch,
    client: LiveGraphClient,
    bind_catalogue,
    caplog: pytest.LogCaptureFixture,
) -> None:
    held = {f"{_NOMINAL}_{i}": _variable(f"GDP {i}", f"Type{i}") for i in range(45)}
    unmirrored = [f"{_UNLISTED}_{i}" for i in range(2)]
    bind_catalogue(
        restrictive_catalogue(
            provenances=[provenance_row(_WDI, BASE)],
            base_variables={variable: ([_WDI], []) for variable in held},
            arcs=build_arc_tables(dfo={}, base=held, schema={}),
        )
    )
    posted: list[dict] = []

    def send(self: httpx.Client, request: httpx.Request, **_kwargs: object) -> httpx.Response:
        payload = json.loads(request.content)
        posted.append(payload)
        data = {
            dcid: {"arcs": _variable(dcid, "Type0")}
            for dcid in payload.get("nodes", ())
            if payload.get("property") == "->*" and dcid in unmirrored
        }
        return httpx.Response(200, json={"data": data}, request=request)

    monkeypatch.setattr(httpx.Client, "send", send)
    hits = [*held, *unmirrored]

    with caplog.at_level(logging.INFO, logger="dfo_apis.search.retrieval.graph_reads.derive"):
        shapes = derive_shapes(
            confirmed_svs=hits,
            graph=client,
            sv_scores={dcid: 0.9 - rank * 0.001 for rank, dcid in enumerate(hits)},
        )

    assert {sv for shape in shapes for sv in shape.sv_arc_facts or {}} == set(hits)
    assert posted == [{"nodes": unmirrored, "property": "->*"}]
    (fields,) = [vars(r) for r in caplog.records if "live_read" in vars(r)]
    assert (fields["table_answered"], fields["live_read"]) == (45, 2)


_TOTAL = "Amount_Debt_Outstanding"
_BONDS = "Amount_Debt_Outstanding_Bondholders"
_IMF_GG = "Amount_Debt_Outstanding_IMF_GeneralGovernment"


def _debt(name: str, **constraints: str) -> dict:
    def target(dcid: str, *types: str) -> dict:
        return {"nodes": [{"dcid": dcid, "name": dcid, "types": list(types)}]}

    arcs = {
        "typeOf": target("StatisticalVariable", "Class"),
        "name": {"nodes": [{"value": name}]},
        "populationType": target("Debt", "Class"),
        "measuredProperty": target("amountOutstanding", "Property"),
        "statType": target("measuredValue", "Property"),
        **{prop: target(value, "Enum") for prop, value in constraints.items()},
    }
    if constraints:
        arcs["constraintProperties"] = {
            "nodes": [{"dcid": prop, "name": prop, "types": ["Property"]} for prop in constraints]
        }
    return arcs


_DEBT = {
    _TOTAL: _debt("Outstanding external debt"),
    _BONDS: _debt("Outstanding external debt to bondholders", creditorType="Bondholders"),
    _IMF_GG: _debt(
        "Outstanding external debt to the IMF, general government",
        creditorType="IMF",
        debtorType="GeneralGovernment",
    ),
}


def test_a_held_family_gives_the_shape_its_slots_values_and_total_label(
    sent: list[httpx.Request], client: LiveGraphClient, bind_catalogue
) -> None:
    bind_catalogue(
        restrictive_catalogue(
            provenances=[provenance_row(_WDI, BASE)],
            base_variables={variable: ([_WDI], []) for variable in _DEBT},
            arcs=build_arc_tables(dfo={}, base=_DEBT, schema={}),
        )
    )

    (shape,) = derive_shapes(confirmed_svs=[_BONDS], graph=client, sv_scores={_BONDS: 0.8})

    assert list(shape.sv_arc_facts or {}) == [_BONDS]
    assert [slot.property_dcid for slot in shape.slot_keys][:2] == ["creditorType", "debtorType"]
    assert shape.slot_taxonomy == {
        "how:creditorType": ["Bondholders", "IMF"],
        "how:debtorType": ["GeneralGovernment"],
    }
    assert shape.label == "Outstanding external debt"
    assert sent == []


def test_a_family_the_tables_do_not_hold_keeps_its_recalled_members() -> None:
    graph = FakeGraph(
        nodes={dcid: {"label": dcid, "arcs": arcs} for dcid, arcs in _DEBT.items()},
        obs={},
        detect={},
        resolve={},
    )

    (shape,) = derive_shapes(confirmed_svs=[_BONDS], graph=graph, sv_scores={_BONDS: 0.8})

    assert shape.slot_taxonomy == {"how:creditorType": ["Bondholders"]}
    assert shape.label == "Outstanding external debt to bondholders"


_CODED = "Amount_Debt_Outstanding_Coded"


def _coded(code: str) -> dict:
    return {
        **_debt(f"Debt {code}"),
        "constraintProperties": {
            "nodes": [
                {
                    "dcid": "sourceIndicatorCode",
                    "name": "sourceIndicatorCode",
                    "types": ["Property"],
                }
            ]
        },
        "sourceIndicatorCode": {"nodes": [{"value": code}]},
    }


def test_an_import_added_constraint_gives_a_held_family_no_slot(
    sent: list[httpx.Request], client: LiveGraphClient, bind_catalogue
) -> None:
    """Served reads leave out the `sourceIndicatorCode` target of `constraintProperties`, so a
    family differing only in code has no slot.
    """
    other = f"{_CODED}_Other"
    variables = {_CODED: _coded("DT.DOD.DECT.CD"), other: _coded("DT.DOD.DLXF.CD")}
    bind_catalogue(
        restrictive_catalogue(
            provenances=[provenance_row(_WDI, BASE)],
            base_variables={variable: ([_WDI], []) for variable in variables},
            arcs=build_arc_tables(dfo={}, base=variables, schema={}),
        )
    )

    (shape,) = derive_shapes(confirmed_svs=[other], graph=client, sv_scores={other: 0.8})

    assert "sourceIndicatorCode" not in {slot.property_dcid for slot in shape.slot_keys}
    assert shape.slot_taxonomy == {}
    assert shape.label == "Debt DT.DOD.DECT.CD"
    assert sent == []


def test_a_shape_reads_its_family_summary_without_reading_the_members_it_did_not_recall(
    client: LiveGraphClient, bind_catalogue, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalogue = restrictive_catalogue(
        provenances=[provenance_row(_WDI, BASE)],
        base_variables={variable: ([_WDI], []) for variable in _DEBT},
        arcs=build_arc_tables(dfo={}, base=_DEBT, schema={}),
    )
    bind_catalogue(catalogue)
    asked: list[str] = []
    held_arcs = type(catalogue).held_arcs

    def spy(self: object, dcid: str) -> object:
        asked.append(dcid)
        return held_arcs(self, dcid)  # ty: ignore[invalid-argument-type]

    monkeypatch.setattr(type(catalogue), "held_arcs", spy)

    (shape,) = derive_shapes(confirmed_svs=[_BONDS], graph=client, sv_scores={_BONDS: 0.8})

    assert shape.label == "Outstanding external debt"
    assert _BONDS in asked
    assert not {_TOTAL, _IMF_GG} & set(asked)


def test_the_family_tables_summarise_each_family_as_derive_reads_its_members() -> None:
    provisional = {"nodes": [{"dcid": "dangling", "types": ["ProvisionalNode"]}]}
    variables = {
        **_DEBT,
        "Debt_Qualified": {**_debt("Qualified"), "measurementQualifier": provisional},
        "Debt_Dangling": {**_debt("Dangling"), "measurementDenominator": provisional},
        "Debt_Unvalued": {**_debt("Unvalued"), "measurementDenominator": {"nodes": [{}]}},
        "Debt_ByCreditor": {
            **_debt("By creditor", creditorType="IMF"),
            "observationProperties": {"nodes": [{"dcid": "financingProvider"}]},
        },
        "Debt_Degenerate": {
            **_debt("Degenerate"),
            "observationProperties": {"nodes": [{"dcid": "observationAbout"}]},
        },
        "Debt_Literal": {**_debt("Literal"), "statType": {"nodes": [{"value": "literalStat"}]}},
        _CODED: _coded("DT.DOD.DECT.CD"),
        _NOMINAL: _variable("Nominal GDP", "Nominal"),
        _REAL: _variable("Real GDP", "RealValue"),
    }
    tables = build_arc_tables(dfo={}, base=variables, schema={"dangling": None})

    by_family: dict[FamilyKey, list[dict]] = {}
    for dcid in sorted(tables.base):
        arcs = served_arcs(tables.base[dcid])
        role_bearing, _ = member_group_class(dcid, read_five_tuple(arcs), arcs)
        key = FamilyKey.from_shape(read_five_tuple(arcs), role_bearing)
        by_family.setdefault(key, []).append({"dcid": dcid, "arcs": arcs})
    expected = {}
    for key, members in by_family.items():
        values: dict[str, dict[str, None]] = {}
        for member in members:
            for prop, value in read_constraints(member["arcs"]).items():
                values.setdefault(prop, {})[value] = None
        total = next(
            (
                m
                for m in members
                if not read_constraints(m["arcs"]) and read_name(m["arcs"], m["dcid"])
            ),
            None,
        )
        expected[key] = FamilySummary(
            members=tuple(m["dcid"] for m in members),
            values={prop: tuple(found) for prop, found in values.items()},
            shared={
                prop: next(iter(found))
                for prop, found in values.items()
                if len(found) == 1 and all(prop in read_constraints(m["arcs"]) for m in members)
            },
            total=None if total is None else total["dcid"],
            total_name=None if total is None else read_name(total["arcs"], total["dcid"]),
            un_only=False,
        )

    assert family_tables(dfo={}, base=tables.base, un=EMPTY_UN_MIRROR).arcs == expected
    assert len(expected) == 6


_FLOWS = FamilyKey("FinancialFlow", "amount", "measuredValue", "Nominal", None, False, True)
_FLOW_TOTAL = "Amount_FinancialFlow_Base_Nominal"
_FLOW_DEBT = "AAA_Amount_FinancialFlow_Debt_Nominal"
_UN_FLOW = "undata/WB/Amount_FinancialFlow_Nominal"
_FLOW_TOPIC = "dc/topic/Flows"


def _flow(name: str, **constraints: str) -> dict:
    def node(dcid: str) -> dict:
        return {"nodes": [{"dcid": dcid}]}

    return {
        "typeOf": node("StatisticalVariable"),
        "populationType": node("FinancialFlow"),
        "measuredProperty": node("amount"),
        "statType": node("measuredValue"),
        "measurementQualifier": node("Nominal"),
        "observationProperties": node("financingRecipient"),
        "name": {"nodes": [{"value": name}]},
        **(
            {"constraintProperties": {"nodes": [{"dcid": p} for p in constraints]}}
            if constraints
            else {}
        ),
        **{prop: node(value) for prop, value in constraints.items()},
    }


def _recorded_catalogue(*, with_dfo: bool) -> CatalogueSnapshot:
    builder = ArcTablesBuilder()
    read = recorded_dfo_arcs(builder)
    denominators = {
        arc.dcid
        for rows in builder.table("dfo").values()
        for arc in rows
        if arc.property == "measurementDenominator"
        and arc.dcid is not None
        and arc.dcid not in read.variables
    }
    if not with_dfo:
        builder = ArcTablesBuilder()
    for denominator in sorted(denominators - {"Count_Person"}):
        builder.add("schema", denominator, None)
    builder.add("base", _FLOW_TOTAL, _flow("Financial flows"))
    builder.add("base", _FLOW_DEBT, _flow("Debt flows", financialFlowType="Debt"))
    builder.add("base", "Count_Person", {"typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]}})
    un_flow = UnVariable(
        series="FinancialFlow",
        arcs=tuple(
            UnArc(property=prop, dcid=target.get("dcid"), value=target.get("value"))
            for prop, arcs in _flow("UN financial flows").items()
            for target in arcs["nodes"]
        ),
    )
    return restrictive_catalogue(
        dfo_variables=read.variables,
        topics={_FLOW_TOPIC: [_FLOW_DEBT, *sorted(read.variables)[:2]]},
        un_mirror=un_mirror({_UN_FLOW: un_flow}),
        arcs=build_labelled(builder),
    )


def _origin_release(root: Path, *, revision: str = TEST_REVISION) -> Release:
    uri = (root / "releases").as_uri()
    build_view_release(uri, dc_serving_revision=revision)
    return ReleaseService(uri=uri, local_dir=root / "local", recheck_seconds=0).snapshot()


def test_a_release_s_dfo_half_serves_the_catalogue_s_families_and_arcs(tmp_path: Path) -> None:
    full, stripped = _recorded_catalogue(with_dfo=True), _recorded_catalogue(with_dfo=False)
    release = _origin_release(tmp_path)
    keys = [*full.families.arcs, *full.families.un]
    dcids = [*full.arcs.dfo, *full.arcs.base, *full.arcs.schema, _UN_FLOW, _FLOW_TOPIC, _UNLISTED]

    def reads(catalogue: Catalogue) -> tuple[dict, dict]:
        return (
            {key: catalogue.held_family(key) for key in keys},
            {dcid: table_arcs(catalogue, dcid) for dcid in dcids},
        )

    served = reads(cast("Catalogue", JobTables(full)))
    with bound_release(release):
        assert reads(full) == served
        assert reads(stripped) == served

    flows = served[0][_FLOWS]
    assert flows is not None
    dfo = sorted(dcid for dcid in full.arcs.dfo if dcid in flows.members)
    assert flows.members == (*dfo, _FLOW_DEBT, _FLOW_TOTAL, _UN_FLOW)
    assert len(dfo) > 1
    assert flows.total == _FLOW_TOTAL


def test_a_base_variable_the_release_owns_appears_once_with_the_release_s_values(
    tmp_path: Path,
) -> None:
    release = _origin_release(tmp_path)
    released = release.origin.families[_FLOWS]
    owned, elsewhere = released.members[:2]
    real = FamilyKey("FinancialFlow", "amount", "measuredValue", "RealValue", None, False, True)
    builder = ArcTablesBuilder()
    builder.add("base", _FLOW_TOTAL, _flow("Financial flows"))
    builder.add("base", owned, _flow("A stale copy", financialFlowType="Stale"))
    moved = _flow("A stale copy elsewhere")
    moved["measurementQualifier"] = {"nodes": [{"dcid": "RealValue"}]}
    builder.add("base", elsewhere, moved)
    catalogue = restrictive_catalogue(arcs=build_labelled(builder))
    assert catalogue.families.arcs[real].members == (elsewhere,)

    with bound_release(release):
        flows = catalogue.held_family(_FLOWS)
        gone = catalogue.held_family(real)

    assert flows is not None
    assert flows.members == (*released.members, _FLOW_TOTAL)
    assert flows.values == released.values
    assert gone is None


@pytest.mark.unbound_release
def test_a_read_refuses_with_no_release_bound() -> None:
    catalogue = _recorded_catalogue(with_dfo=False)

    with pytest.raises(ReleaseNotBound):
        catalogue.held_family(_FLOWS)
    with pytest.raises(ReleaseNotBound):
        table_arcs(catalogue, _FLOW_TOTAL)


def test_a_held_decode_keys_on_the_bound_release(tmp_path: Path, bind_catalogue) -> None:
    bind_catalogue(_recorded_catalogue(with_dfo=False))
    first = _origin_release(tmp_path / "a", revision="rev-a")
    alike = _origin_release(tmp_path / "c", revision="rev-c")
    origin = first.origin
    dropped = origin.families[_FLOWS].members[0]
    arcs = {dcid: rows for dcid, rows in origin.arcs.items() if dcid != dropped}
    second = _origin_release(tmp_path / "b", revision="rev-b")
    # The origin view a release would build if its `edges` part dropped the member.
    second = dataclasses.replace(
        second,
        origin=dataclasses.replace(origin, arcs=arcs, families=summarise_table(arcs)),
        inputs={**second.inputs, "origin": "without-the-member"},
    )
    assert len({first.release_id, alike.release_id, second.release_id}) == 3

    with bound_release(first), held_family_memo():
        held = held_members(_FLOWS)
    # `held` keeps the first request's decode alive, so `_held_decodes` still holds it.
    with bound_release(second), held_family_memo():
        swapped = list(held_members(_FLOWS).arcs)
    with bound_release(alike), held_family_memo():
        shared = held_members(_FLOWS)

    assert dropped in held.arcs
    assert dropped not in swapped
    assert swapped == [dcid for dcid in held.arcs if dcid != dropped]
    assert shared is held


def test_a_request_reads_each_held_family_off_the_loop_once(
    tmp_path: Path, bind_catalogue, monkeypatch: pytest.MonkeyPatch
) -> None:
    bind_catalogue(_recorded_catalogue(with_dfo=False))
    release = _origin_release(tmp_path, revision="rev-a")
    shape = cast("ShapeDraft", SimpleNamespace(held_family=_FLOWS, twin_families=()))
    to_thread = asyncio.to_thread
    reads: list[object] = []

    async def counted(func, /, *args, **kwargs):
        reads.append(func)
        return await to_thread(func, *args, **kwargs)

    monkeypatch.setattr(bound_values.asyncio, "to_thread", counted)
    with bound_release(release), held_family_memo():
        asyncio.run(read_held_families([shape]))
        asyncio.run(read_held_families([shape]))

    assert len(reads) == 1


def _held_debt_shape(
    client: LiveGraphClient, bind_catalogue, variables: dict[str, dict] = _DEBT
) -> ShapeDraft:
    bind_catalogue(
        restrictive_catalogue(
            provenances=[provenance_row(_WDI, BASE)],
            base_variables={variable: ([_WDI], []) for variable in variables},
            arcs=build_arc_tables(dfo={}, base=variables, schema={}),
        )
    )
    (shape,) = derive_shapes(confirmed_svs=[_BONDS], graph=client, sv_scores={_BONDS: 0.8})
    return shape


def _imf() -> SlotBindingDraft:
    return SlotBindingDraft(
        axis="how", property_dcid="creditorType", kind="value", value_dcids=["IMF"]
    )


def _flagged_member_constraint_properties(shape: ShapeDraft) -> list[list[str] | None]:
    graph = FakeGraph(
        nodes={
            dcid: {"label": read_name(arcs, dcid), "arcs": arcs} for dcid, arcs in _DEBT.items()
        },
        obs={},
        detect={},
        resolve={},
    )
    state = ResolveState(
        identity_version="spec1",
        variable="external debt",
        entities=[],
        date_request=None,
        detect_query="external debt",
        role_query="external debt",
        pac=True,
        graph=graph,
        resolver=cast("EntityResolver", None),
        admission=cast("Admission", None),
        llm=cast("SupportsLLM", None),
        sdmx=cast("EngineSdmxClient", None),
        deadline=None,
        pre_resolved=None,
        variable_index=0,
        include_option_coverage=False,
        include_observations=False,
        unit_text=None,
        materialise_graph=None,
        materialise_sdmx=None,
        timing={},
        warnings=[],
        shape_draft=shape,
        coverage=empty_coverage_snapshot(),
        coverage_judged=True,
    )
    with held_family_memo():
        spec = asyncio.run(_elected_flagged_match(state, members=[_IMF_GG])).spec
    return [member.constraint_properties for member in spec.resolved.members]


def _sibling(shape: ShapeDraft, elected: list[SlotBindingDraft]) -> ShapeDraft:
    return narrowed_to(shape, _stand_in_members(shape, elected))


def _unbound_sibling(shape: ShapeDraft) -> ShapeDraft:
    return _sibling(shape, [])


def _sibling_walk_seeds(shape: ShapeDraft) -> list[tuple[str, ...]]:
    seeds: list[tuple[str, ...]] = []

    class _Walks:
        def family(self, query: object, candidates: tuple[str, ...], *, deadline: object):
            seeds.append(tuple(candidates))
            return MembershipResolution(None, MembershipAuthority.FAILED)

    sibling = _unbound_sibling(shape)
    elected_role_class_shape(
        sibling,
        shape_query(sibling, [], ()),
        walks=cast("RoleClassWalks", _Walks()),
        arcs_graph=cast("EngineGraphClient", object()),
    )
    return seeds


_OWED_TO_THE_IMF = "debt owed to the IMF"


def _value_state(shape: ShapeDraft) -> ResolveState:
    return cast(
        "ResolveState",
        SimpleNamespace(
            variable=_OWED_TO_THE_IMF,
            capped_shapes=[shape],
            shape_draft=shape,
            variable_spans_by_vocabulary={},
            variable_spans_in_every_system=[],
            entity_texts=(),
            entity_roles={},
        ),
    )


@pytest.mark.parametrize(
    ("reader", "expected"),
    [
        pytest.param(
            lambda shape: sorted(five_tuple_member_facts(shape)[0]),
            sorted(_DEBT),
            id="pre-bind-members",
        ),
        pytest.param(
            lambda shape: [
                read_name(arcs, dcid) for dcid, arcs in _selected_members(shape, [_imf()]).items()
            ],
            ["Outstanding external debt to the IMF, general government"],
            id="requirement-judging",
        ),
        pytest.param(
            lambda shape: _elected_stat_vars(
                NoDataDraft(reason="no_observations", sv_dcids=[_IMF_GG]), shape
            ),
            [
                GraphRef(
                    ref=_IMF_GG, label="Outstanding external debt to the IMF, general government"
                )
            ],
            id="no-observations-member-labels",
        ),
        pytest.param(
            lambda shape: alternate_representative(
                shape, elected_bindings=[_imf()], elected_has_data=True
            ),
            _IMF_GG,
            id="alternate-representative",
        ),
        pytest.param(
            shape_disagreement_props,
            {"creditorType"},
            id="disagreement-axes",
        ),
        pytest.param(
            _flagged_member_constraint_properties,
            [["creditorType", "debtorType"]],
            id="flagged-identity-constraints",
        ),
        pytest.param(
            lambda shape: _value_label_spans([shape], tokenize(_OWED_TO_THE_IMF)),
            [(17, 20)],
            id="value-label-spans",
        ),
        pytest.param(
            lambda shape: [
                requirement.term.text for requirement in value_requirements(_value_state(shape), ())
            ],
            ["IMF"],
            id="value-requirements",
        ),
        pytest.param(
            lambda shape: list(_stand_in_members(shape, [_imf()])),
            [_IMF_GG],
            id="stand-in-members",
        ),
        pytest.param(
            lambda shape: list(taker_stat_vars(shape, [_imf()], RoleKeys())),
            [_IMF_GG],
            id="presence-read-served-alone",
        ),
        pytest.param(_sibling_walk_seeds, [(_BONDS,)], id="sibling-walk-seeds-recalled"),
        pytest.param(
            lambda shape: [
                member.dcid
                for member in AlternateJudge(
                    query_pins(_OWED_TO_THE_IMF, bindings=[_imf()], quantity=QuantityRequirement()),
                    shape,
                )
                .verdict(shape)
                .passing
            ],
            [_TOTAL, _IMF_GG],
            id="guard-passing-members",
        ),
        pytest.param(
            lambda shape: [
                (binding.property_dcid, binding.value_dcids)
                for binding in standard_bindings_from_arcs(shape=shape, rep_sv_dcid=_IMF_GG)
            ],
            [("creditorType", ["IMF"]), ("debtorType", ["GeneralGovernment"])],
            id="representative-bindings",
        ),
        pytest.param(
            lambda shape: _named_value_bindings(shape, "external debt owed to the IMF"),
            [_imf()],
            id="named-value-bindings",
        ),
    ],
)
def test_every_reader_of_a_held_shape_reads_its_family(
    client: LiveGraphClient, bind_catalogue, reader, expected
) -> None:
    assert reader(_held_debt_shape(client, bind_catalogue)) == expected


_IMF = "Amount_Debt_Outstanding_IMF"


@pytest.mark.parametrize(
    ("elected", "bindings", "expected"),
    [
        pytest.param([], [], [_TOTAL], id="unbound"),
        pytest.param(
            [_imf()],
            [
                _imf(),
                SlotBindingDraft(
                    axis="how",
                    property_dcid="debtorType",
                    kind="value",
                    value_dcids=["GeneralGovernment"],
                ),
            ],
            [_IMF_GG],
            id="representative-narrower-than-a-member",
        ),
    ],
)
def test_a_narrowed_siblings_presence_read_covers_the_family_its_resolve_elects(
    client: LiveGraphClient,
    bind_catalogue,
    elected: list[SlotBindingDraft],
    bindings: list[SlotBindingDraft],
    expected: list[str],
) -> None:
    shape = _held_debt_shape(
        client,
        bind_catalogue,
        {**_DEBT, _IMF: _debt("Outstanding external debt to the IMF", creditorType="IMF")},
    )
    sibling = _sibling(shape, elected)
    state = cast("ResolveState", SimpleNamespace(capped_shapes=[], taker_stat_vars={}))
    roles = cast("PlaceAssignment", SimpleNamespace(role_keys=RoleKeys()))

    stat_vars = _group_stat_vars(state, [], [(sibling, bindings, roles)])
    admitted = admit_standard_members(sibling, bindings, ())

    presence = _presence_of(stat_vars)
    members, _ = shape_member_facts(sibling, shape_query(sibling, bindings, ()))
    prewarmed = _prewarm_places(
        sibling,
        bindings,
        RoleKeys(),
        list(members),
        cast("PlaceContext", SimpleNamespace(presence_for=lambda read: read)),
        presence,
        (),
    )

    assert isinstance(admitted, AdmittedStandardMembers)
    assert set(admitted.family.order) <= set(stat_vars)
    assert stat_vars == expected
    assert len(stat_vars) < len(sibling.sv_arc_facts or {})
    assert list(prewarmed) == expected


def _presence_of(stat_vars: Iterable[str], *, unsettled: Iterable[str] = ()) -> ConsultedPresence:
    return ConsultedPresence(
        DefaultPresence(
            countries=("country/KEN",),
            scopes={
                sv: DefaultPlaceScope(places=("country/KEN",), every_place=False)
                for sv in stat_vars
            },
            unsettled=frozenset(unsettled),
        )
    )


_DEBTOR_GG = SlotBindingDraft(
    axis="how", property_dcid="debtorType", kind="value", value_dcids=["GeneralGovernment"]
)


def _debt_by_creditor_and_debtor(client: LiveGraphClient, bind_catalogue) -> ShapeDraft:
    return _held_debt_shape(
        client,
        bind_catalogue,
        {
            _BONDS: _debt("Debt to bondholders", creditorType="Bondholders", debtorType="Private"),
            _IMF_GG: _DEBT[_IMF_GG],
            "Debt_IMF_Private": _debt("Debt to the IMF", creditorType="IMF", debtorType="Private"),
        },
    )


def _alternate_bound_past_its_recall(client: LiveGraphClient, bind_catalogue) -> _Alternate:
    shape = _held_debt_shape(
        client,
        bind_catalogue,
        {
            _BONDS: _debt("Debt to bondholders", creditorType="Bondholders", debtorType="Private"),
            _IMF_GG: _DEBT[_IMF_GG],
            "Debt_Bilateral_Public": _debt(
                "Bilateral public debt", creditorType="Bilateral", debtorType="Public"
            ),
        },
    )
    public = SlotBindingDraft(
        axis="how", property_dcid="debtorType", kind="value", value_dcids=["Public"]
    )
    return _Alternate(shape, [_imf(), public])


def test_unbinding_reads_the_presence_the_relaxed_resolve_needs(
    client: LiveGraphClient, bind_catalogue, monkeypatch: pytest.MonkeyPatch
) -> None:
    shape = _debt_by_creditor_and_debtor(client, bind_catalogue)
    debtor = _DEBTOR_GG
    creditor = _creditor("Bondholders")
    roles = cast("PlaceAssignment", SimpleNamespace(role_keys=RoleKeys()))
    read = _group_stat_vars(
        cast("ResolveState", SimpleNamespace(capped_shapes=[], taker_stat_vars={})),
        [],
        [(shape, [creditor, debtor], roles)],
    )
    asked: list[list[str]] = []

    def read_default_presence(*, stat_vars, known, **_kwargs: object) -> ConsultedPresence:
        asked.append(list(stat_vars))
        return _presence_of([*raw_presence(known).scopes, *stat_vars])

    monkeypatch.setattr(region_state, "read_default_presence", read_default_presence)
    state = SimpleNamespace(
        default_presence=_presence_of(read),
        place=SimpleNamespace(
            default_scope=object(),
            roles=SimpleNamespace(resolved_entities={}, open_axes=frozenset()),
        ),
        shape_draft=shape,
        bindings=[debtor],
        graph=None,
        sdmx=None,
        deadline=None,
    )

    asyncio.run(_cover_unbound(cast("ResolveState", state)))

    assert read == []
    assert asked == [[_IMF_GG]]
    assert set(default_scope_members(shape, [debtor], ())) <= set(
        raw_presence(state.default_presence).scopes
    )


_UN_SERIES = "undata/wb/SERIES-DEBT"
_UN_BONDS = "undata/wb/DEBT.CREDITOR--BONDS"
_UN_DEBT = {
    "undata/wb/DEBT": un_variable(_UN_SERIES, name="Outstanding external debt"),
    _UN_BONDS: un_variable(
        _UN_SERIES,
        name="Outstanding external debt to bondholders",
        constraints={"creditorType": ("Creditor type", "Bondholders", "Bondholders")},
    ),
    "undata/wb/DEBT.CREDITOR--IMF.DEBTOR--GG": un_variable(
        _UN_SERIES,
        name="Outstanding external debt to the IMF, general government",
        constraints={
            "creditorType": ("Creditor type", "IMF", "IMF"),
            "debtorType": ("Debtor type", "GeneralGovernment", "General government"),
        },
    ),
}


def _held_un_debt_shape(client: LiveGraphClient, bind_catalogue) -> ShapeDraft:
    bind_catalogue(
        restrictive_catalogue(
            provenances=[provenance_row("undata/p/WB", UN_SYSTEM, segment="wb")],
            un_mirror=un_mirror(_UN_DEBT),
        )
    )
    (shape,) = derive_shapes(confirmed_svs=[_UN_BONDS], graph=client, sv_scores={_UN_BONDS: 0.8})
    return shape


def test_a_un_series_whose_other_role_class_holds_a_base_member_is_not_settled_by_the_tables(
    sent: list[httpx.Request], client: LiveGraphClient, bind_catalogue
) -> None:
    def target(dcid: str, *types: str) -> dict:
        return {"nodes": [{"dcid": dcid, "name": dcid, "types": list(types)}]}

    by_creditor = {
        "typeOf": target("StatisticalVariable", "Class"),
        "name": {"nodes": [{"value": "Debt by creditor"}]},
        "populationType": target(_UN_SERIES, "Class"),
        "measuredProperty": target("value", "Property"),
        "statType": target("measuredValue", "Property"),
        "observationProperties": {"nodes": [{"dcid": "financingProvider"}]},
    }
    bind_catalogue(
        restrictive_catalogue(
            provenances=[
                provenance_row("undata/p/WB", UN_SYSTEM, segment="wb"),
                provenance_row(_WDI, BASE),
            ],
            base_variables={"Debt_ByCreditor": ([_WDI], [])},
            arcs=build_arc_tables(dfo={}, base={"Debt_ByCreditor": by_creditor}, schema={}),
            un_mirror=un_mirror(_UN_DEBT),
        )
    )
    (shape,) = derive_shapes(confirmed_svs=[_UN_BONDS], graph=client, sv_scores={_UN_BONDS: 0.8})
    assert shape.held_family is not None
    assert held_family_exact(shape)

    membership = elected_role_class_shape(shape, shape_query(shape, [_imf()], ()))

    assert (membership.authority, membership.walked) == (MembershipAuthority.SAMPLED, None)


@pytest.mark.parametrize(
    ("held", "exact"),
    [
        pytest.param(_held_un_debt_shape, True, id="un"),
        pytest.param(_held_debt_shape, False, id="base"),
    ],
)
def test_a_held_family_is_exact_only_where_the_tables_hold_every_member(
    sent: list[httpx.Request], client: LiveGraphClient, bind_catalogue, held, exact: bool
) -> None:
    shape = held(client, bind_catalogue)
    served_filter = cast(
        "RoleServedFilter", SimpleNamespace(probe_entities={}, open_axes=frozenset())
    )

    admitted = admit_standard_members(shape, [_imf()], ())
    constraints = _family_constraints(shape)
    pick = _pick_population(shape, [_imf()], served_filter, index_only=True)
    membership = elected_role_class_shape(shape, shape_query(shape, [_imf()], ()))

    assert held_family_exact(shape) is exact
    assert (population_kind(shape) is PopulationKind.HELD_FAMILY_EXACT) is exact
    assert membership.authority.settled is exact
    assert isinstance(admitted, AdmittedStandardMembers)
    assert admitted.exact is exact
    if exact:
        assert constraints is not None
        assert sorted(sorted(c.items()) for c in constraints) == [
            [],
            [("creditorType", "Bondholders")],
            [("creditorType", "IMF"), ("debtorType", "GeneralGovernment")],
        ]
        assert pick is not None
        assert len(pick.members) == 1
    else:
        assert constraints is None
        assert pick is None


_IMF = "Amount_Debt_Outstanding_IMF"


def test_a_binding_a_held_member_realises_is_kept(bind_catalogue) -> None:
    debt = {**_DEBT, _IMF: _debt("Outstanding external debt to the IMF", creditorType="IMF")}
    bind_catalogue(
        restrictive_catalogue(
            provenances=[provenance_row(_WDI, BASE)],
            base_variables={variable: ([_WDI], []) for variable in debt},
            arcs=build_arc_tables(dfo={}, base=debt, schema={}),
        )
    )
    query = "external debt owed to the IMF by Kenya"
    facet = {"earliestDate": "2015", "latestDate": "2020", "obsCount": 5}
    graph = FakeGraph(
        nodes={
            "country/KEN": {"label": "Kenya", "type": "Country"},
            **{dcid: {"label": dcid, "arcs": arcs} for dcid, arcs in debt.items()},
        },
        obs={f"{dcid}|country/KEN": [facet] for dcid in (_IMF, _IMF_GG)},
        detect={query: {"svs": [_IMF], "cosine_scores": [0.9]}},
        resolve={"Kenya": "country/KEN"},
    )
    bindings = [
        _imf(),
        SlotBindingDraft(
            axis="how",
            property_dcid="debtorType",
            kind="value",
            value_dcids=["GeneralGovernment"],
            evidence="mentioned",
        ),
    ]

    class _BindLLM:
        async def generate_structured(self, *, prompt, system, schema):
            return elected_reply(0, bindings=bindings), None

    result = asyncio.run(
        resolve_variable(
            query,
            identity_version="spec1",
            entities=["Kenya"],
            date_request=None,
            detect_query=query,
            role_query=query,
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            sdmx=FakeSdmxClient(observations={}, availability={}),
            llm=_BindLLM(),
            base_timing={},
            coverage=empty_coverage_snapshot(),
            options=EngineOptions(deadline=None),
        )
    )

    (answer,) = result.specs
    assert [sv.ref.ref for sv in answer.resolved.members] == [_IMF_GG]
    assert REDUNDANT_BINDING_DROPPED not in {warning.code for warning in result.warnings}


_EVAL_FIXTURE_DIR = Path(__file__).resolve().parents[2] / "fixtures" / "origin_catalogue_eval"


def test_concurrent_requests_share_one_decode_of_a_held_family_and_free_it(
    client: LiveGraphClient, bind_catalogue, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = _held_debt_shape(client, bind_catalogue).held_family
    assert key is not None
    decoding, release = threading.Event(), threading.Event()
    decoded: list[str] = []
    mirrored_arcs = walked_members.mirrored_arcs

    def spy(dcid: str, *, catalogue: object) -> dict | None:
        decoded.append(dcid)
        if threading.current_thread().name == "first":
            decoding.set()
            assert release.wait(timeout=10)
        return mirrored_arcs(dcid, catalogue=catalogue)  # ty: ignore[invalid-argument-type]

    monkeypatch.setattr(walked_members, "mirrored_arcs", spy)
    # An earlier test's decode of this family can linger in uncollected garbage.
    monkeypatch.setattr(walked_members, "held_decodes", weakref.WeakValueDictionary())
    held: dict[str, weakref.ref[object]] = {}
    both_hold, end = threading.Barrier(3, timeout=10), threading.Event()

    def request() -> None:
        with held_family_memo():
            held[threading.current_thread().name] = weakref.ref(held_members(key))
            both_hold.wait()
            assert end.wait(timeout=10)

    first, second = (
        threading.Thread(target=contextvars.copy_context().run, args=(request,), name=name)
        for name in ("first", "second")
    )
    first.start()
    assert decoding.wait(timeout=10)
    second.start()
    second.join(timeout=0.2)
    assert second.is_alive()
    release.set()
    both_hold.wait()
    shared = held["first"]() is held["second"]() is not None
    end.set()
    first.join(timeout=10)
    second.join(timeout=10)

    assert shared
    assert sorted(decoded) == sorted(_DEBT)
    assert held["first"]() is None
    assert not walked_members.held_decodes


def _creditor(value: str) -> SlotBindingDraft:
    return SlotBindingDraft(
        axis="how", property_dcid="creditorType", kind="value", value_dcids=[value]
    )


@pytest.mark.parametrize(
    ("binding", "fault", "outcome", "elections"),
    [
        pytest.param(_creditor("IMF"), None, ("authoritative", 1), 1, id="settled"),
        pytest.param(_creditor("Nobody"), None, ("failed", None), 1, id="no-member"),
        pytest.param(_creditor("IMF"), "member-cap", ("failed", None), 1, id="past-member-cap"),
        pytest.param(
            _creditor("IMF"),
            MultiValuedConstraint(stat_var=_UN_BONDS, property="creditorType", values=("a", "b")),
            "FamilyNotResolvableError",
            1,
            id="member-at-fault",
        ),
        # A failure the tables and query do not decide is elected again.
        pytest.param(_creditor("IMF"), OSError("decode"), "OSError", 3, id="other-failure"),
    ],
)
def test_a_query_of_a_family_the_tables_hold_whole_is_elected_once(
    sent: list[httpx.Request],
    client: LiveGraphClient,
    bind_catalogue,
    monkeypatch: pytest.MonkeyPatch,
    binding: SlotBindingDraft,
    fault: object,
    outcome: object,
    elections: int,
) -> None:
    shape = _held_un_debt_shape(client, bind_catalogue)
    query = shape_query(shape, [binding], ())
    elected: list[object] = []
    group_of_arcs = bound_values.group_of_arcs

    def spy(*args: Any, **kwargs: Any) -> object:
        elected.append(args[0])
        if isinstance(fault, Exception):
            raise fault
        return group_of_arcs(*args, **kwargs)

    monkeypatch.setattr(bound_values, "group_of_arcs", spy)
    monkeypatch.setattr(walked_members, "held_decodes", weakref.WeakValueDictionary())
    if fault == "member-cap":
        monkeypatch.setattr(
            bound_values, "shared_enumerator", lambda: SimpleNamespace(member_cap=0)
        )

    def read() -> object:
        try:
            resolution = elected_role_class_shape(shape, query)
        except Exception as exc:
            return type(exc).__name__
        stated = resolution.walked.stated.served_count if resolution.walked else None
        return (resolution.authority.value, stated)

    # Another request: the bound catalogue with no memo.
    other_request = contextvars.copy_context()
    with held_family_memo():
        first, again = read(), read()
        with ThreadPoolExecutor(max_workers=1) as pool:
            other = pool.submit(other_request.run, read).result()

    assert first == again == other == outcome
    assert len(elected) == elections


def test_a_refused_query_keeps_no_state_of_the_requests_that_read_it(
    sent: list[httpx.Request],
    client: LiveGraphClient,
    bind_catalogue,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The decode keeps the refusal while a request holds it; the refusal must hold no frames of the
    requests that read it.
    """
    shape = _held_un_debt_shape(client, bind_catalogue)
    query = shape_query(shape, [_imf()], ())

    def refuse(*_args: Any, **_kwargs: Any) -> object:
        raise MultiValuedConstraint(stat_var=_UN_BONDS, property="creditorType", values=("a",))

    monkeypatch.setattr(bound_values, "group_of_arcs", refuse)
    monkeypatch.setattr(walked_members, "held_decodes", weakref.WeakValueDictionary())

    class _RequestState:
        pass

    def request() -> weakref.ref[_RequestState]:
        state = _RequestState()
        with pytest.raises(FamilyNotResolvableError):
            elected_role_class_shape(shape, query)
        return weakref.ref(state)

    with held_family_memo():
        requests = [contextvars.copy_context().run(request) for _ in range(2)]
        gc.collect()
        freed = [state() is None for state in requests]

    assert freed == [True, True]


@pytest.fixture(scope="module")
def eval_catalogue(tmp_path_factory: pytest.TempPathFactory) -> CatalogueSnapshot:
    return load_catalogue(stage_fixture(_EVAL_FIXTURE_DIR, tmp_path_factory.mktemp("eval")))


def test_a_request_reads_each_held_family_once_however_it_alternates(
    eval_catalogue: CatalogueSnapshot, bind_catalogue, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The two largest subject-only families of the dev build, 8,248 BLS members each: smaller ones
    would fit a memo too small for these.
    """
    bind_catalogue(eval_catalogue)
    first, second = sorted(
        (key for key in eval_catalogue.families.arcs if not key.role_bearing),
        key=lambda key: -len(eval_catalogue.families.arcs[key].members),
    )[:2]
    sizes = [len(eval_catalogue.families.arcs[key].members) for key in (first, second)]
    decoded: list[str] = []
    mirrored_arcs = walked_members.mirrored_arcs

    def spy(dcid: str, *, catalogue: object) -> dict | None:
        decoded.append(dcid)
        return mirrored_arcs(dcid, catalogue=catalogue)  # ty: ignore[invalid-argument-type]

    monkeypatch.setattr(walked_members, "mirrored_arcs", spy)

    with held_family_memo():
        read = [len(held_members(key).arcs) for key in (first, second) * 3]

    assert sizes == [8_248, 8_248]
    assert read == sizes * 3
    assert len(decoded) == sum(sizes)


def test_an_alternate_whose_bindings_no_member_holds_together_is_dropped_unread(
    sent: list[httpx.Request],
    client: LiveGraphClient,
    bind_catalogue,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    alternate = _alternate_bound_past_its_recall(client, bind_catalogue)
    shape = alternate.shape
    known = _presence_of([_BONDS])

    def read_default_presence(**_kwargs: object) -> NoReturn:
        raise AssertionError("no presence read is made for a dropped alternate")

    monkeypatch.setattr(region_state, "read_default_presence", read_default_presence)

    read = _materialise_alt_shapes(
        [alternate],
        identity_version="spec1",
        places=[place_context(shape, subject_place_roles(), stat_vars=[_BONDS], presence=known)],
        presence=known,
        named_place_dcids=[],
        graph=client,
        sdmx=FakeSdmxClient(observations={}, availability={}),
        date_request=None,
        coverage=empty_coverage_snapshot(),
        selection=ScopeState(),
        operations=(),
        excluded=frozenset(),
    )

    assert (read.candidates, read.blocking) == ([], None)


@pytest.mark.parametrize(
    ("group", "consulted"),
    [
        pytest.param([], [_IMF_GG, _TOTAL], id="takers-alone"),
        pytest.param([0], [_IMF_GG, _TOTAL, _BONDS], id="with-an-alternate"),
    ],
)
def test_the_election_read_consults_every_stat_var_a_decision_can_read(
    client: LiveGraphClient,
    bind_catalogue,
    monkeypatch: pytest.MonkeyPatch,
    group: list[int],
    consulted: list[str],
) -> None:
    """The recalled bondholder member is left out unless an alternate recalled through it makes the
    status rule read D over its recalled members.
    """
    shape = _held_debt_shape(client, bind_catalogue)
    roles = cast("PlaceAssignment", SimpleNamespace(sets={}, role_keys=RoleKeys()))
    takers = [(shape, [_imf()], roles), (shape, [], roles)]
    reads: list[dict[str, object]] = []

    def read_default_presence(**kwargs: object) -> ConsultedPresence:
        reads.append({name: list(kwargs[name]) for name in ("consulted", "stat_vars")})
        return _presence_of([])

    async def no_places(*_args: object) -> list[object]:
        return []

    monkeypatch.setattr(phase_place_materialise, "read_default_presence", read_default_presence)
    monkeypatch.setattr(phase_place_materialise, "_unsettled_places", no_places)
    state = SimpleNamespace(
        capped_shapes=[shape],
        taker_stat_vars={},
        default_presence=None,
        countries_listing=None,
        graph=None,
        sdmx=None,
        deadline=None,
    )

    async def elect() -> None:
        await read_held_families([shape])
        await _place_contexts(cast("ResolveState", state), takers, group=group)

    with held_family_memo():
        asyncio.run(elect())

    assert reads == [{"consulted": consulted, "stat_vars": consulted}]


def test_each_default_scope_taker_is_elected_once_off_the_event_loop(
    client: LiveGraphClient, bind_catalogue, monkeypatch: pytest.MonkeyPatch
) -> None:
    sibling = _unbound_sibling(_held_debt_shape(client, bind_catalogue))
    taker = (sibling, [], cast("PlaceAssignment", SimpleNamespace(sets={}, role_keys=RoleKeys())))
    elections: list[bool] = []
    elect = phase_place_materialise.taker_stat_vars

    def spy(*args: Any) -> object:
        elections.append(threading.current_thread() is threading.main_thread())
        return elect(*args)

    monkeypatch.setattr(phase_place_materialise, "taker_stat_vars", spy)
    state = cast(
        "ResolveState",
        SimpleNamespace(capped_shapes=[], taker_stat_vars={}, default_presence=None),
    )

    asyncio.run(_read_taker_stat_vars(state, [taker]))
    asyncio.run(_read_taker_stat_vars(state, [taker]))
    covered = _group_stat_vars(state, [], [taker])
    lacks = _lacks_presence(state, [], [taker])

    assert elections == [False]
    assert covered == [_TOTAL]
    assert lacks
