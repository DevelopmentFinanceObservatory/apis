"""Test search's role rule on IDS-style total/by-creditor twin groups.

A total declares `financingRecipient`; its by-creditor twin declares
`financingProvider` and `financingRecipient` under the same constraints. The
group derives one shape carrying both roles, and admission keeps the member
that answers the roles the query binds.
"""

from __future__ import annotations

import asyncio
import dataclasses

import pytest

from dfo_apis.search.binding.bind import _UniversalBindOutput
from dfo_apis.search.families.series.facts import GroupRoles, group_roles
from dfo_apis.search.families.shape import (
    ShapeDraft,
    declares_shape_roles,
    is_role_bearing,
    required_role_names,
    role_names_by_axis,
)
from dfo_apis.search.retrieval.graph_reads.derive import derive_shapes
from dfo_apis.search.retrieval.materialise.dispatch import materialise
from dfo_apis.search.retrieval.materialise.results import Materialised, NoDataDraft
from dfo_apis.search.retrieval.materialise.role_resolve import graph_confirm_resolve
from dfo_apis.search.runtime.errors import RoleSignatureError
from dfo_data_tools.indexes.series_coverage.schema import RoleNames
from search.engine.region.candidate_measure_fold import _shapes_are_measure_siblings
from search.engine.region.pipeline import resolve_variable
from tests.apis.search.support._fake_coverage import (
    FakeCoverageService,
    build_coverage_index,
    empty_coverage_snapshot,
)
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.fixtures import FakeGraph, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


TOTAL = "Amount_DebtFixture_PublicOrPubliclyGuaranteed_Nominal"
BY_CREDITOR = "Amount_DebtFixture_PublicOrPubliclyGuaranteed_ByCreditor_Nominal"
_LENDER_NAMED = "Amount_DebtFixture_IDSNonConcessional_Nominal"

_RECIPIENT_ONLY = RoleNames(donor=None, recipient="financingRecipient")
_BOTH_ROLES = RoleNames(donor="financingProvider", recipient="financingRecipient")
_YEARS = [2019, 2020, 2021]


def _debt_arcs(roles: list[str], *, lender: str = "AllCreditors") -> dict:
    return {
        "populationType": {"nodes": [{"dcid": "DebtFixture"}]},
        "measuredProperty": {"nodes": [{"dcid": "amount"}]},
        "statType": {"nodes": [{"dcid": "measuredValue"}]},
        "constraintProperties": {"nodes": [{"dcid": "idsCreditorType"}]},
        "idsCreditorType": {"nodes": [{"dcid": lender}]},
        "observationProperties": {"nodes": [{"dcid": role} for role in roles]},
    }


def twin_shape_draft(nodes: dict[str, dict], order: list[str]) -> ShapeDraft:
    graph = FakeGraph(nodes=nodes, obs={}, detect={}, resolve={})
    shapes = derive_shapes(confirmed_svs=order, graph=graph)
    assert len(shapes) == 1
    return shapes[0]


def twin_nodes() -> dict[str, dict]:
    return {
        TOTAL: {"label": "Debt total", "arcs": _debt_arcs(["financingRecipient"])},
        BY_CREDITOR: {
            "label": "Debt by creditor",
            "arcs": _debt_arcs(["financingProvider", "financingRecipient"]),
        },
    }


def twin_coverage() -> FakeCoverageService:
    index = build_coverage_index(
        [
            (TOTAL, "f_total", "", "country/KEN", _YEARS),
            (BY_CREDITOR, "f_creditor", "country/CHN", "country/KEN", _YEARS),
        ],
        role_names={TOTAL: _RECIPIENT_ONLY, BY_CREDITOR: _BOTH_ROLES},
    )
    return FakeCoverageService(index)


@pytest.mark.parametrize("order", [[TOTAL, BY_CREDITOR], [BY_CREDITOR, TOTAL]])
def test_twin_group_derives_one_shape_with_the_creditor_role_optional(order) -> None:
    shape = twin_shape_draft(twin_nodes(), order)

    assert shape.declared_roles == ("financingProvider", "financingRecipient")
    assert shape.optional_roles == frozenset({"financingProvider"})
    assert required_role_names(shape) == ("financingRecipient",)
    assert role_names_by_axis(shape) == {
        "origin": "financingProvider",
        "destination": "financingRecipient",
    }


def test_twin_shape_accepts_either_member_role_set() -> None:
    shape = twin_shape_draft(twin_nodes(), [TOTAL, BY_CREDITOR])

    assert declares_shape_roles(shape, ("financingRecipient",))
    assert declares_shape_roles(shape, ("financingRecipient", "financingProvider"))
    assert not declares_shape_roles(shape, ("financingProvider",))
    assert not declares_shape_roles(shape, ("financingRecipient", "creditor"))


def test_optional_roles_keep_measure_siblings_apart() -> None:
    shape = twin_shape_draft(twin_nodes(), [TOTAL, BY_CREDITOR])
    sibling = dataclasses.replace(shape, meas_prop_dcid="debtService")

    assert _shapes_are_measure_siblings(shape, sibling)
    assert not _shapes_are_measure_siblings(
        shape, dataclasses.replace(sibling, optional_roles=frozenset())
    )


def test_agreeing_group_has_no_optional_role() -> None:
    arcs = _debt_arcs(["financingProvider", "financingRecipient"])
    roles = group_roles({"a": arcs, "b": arcs})

    assert roles == GroupRoles(
        declared=("financingProvider", "financingRecipient"), optional=frozenset()
    )


def test_subject_only_member_beside_a_role_bearing_one_is_refused() -> None:
    subject_only = _debt_arcs([])
    flow = _debt_arcs(["financingProvider", "financingRecipient"])

    with pytest.raises(RoleSignatureError):
        group_roles({"a": subject_only, "b": flow})


# Nominal GDP and a sector's gross value added declare no role; two IDS country series on
# the same EconomicActivity/amount/measuredValue/Nominal five-tuple declare the debtor as
# `financingRecipient`, as on the dev graph.
_GDP_NOMINAL = "Amount_EconomicActivity_GrossDomesticProduction_Nominal"
_GVA_CONSTRUCTION = "Nominal_Amount_EconomicActivity_GrossValueAdded_ConstructionSector"
_GNI = "Amount_EconomicActivity_GrossNationalIncome_Nominal"
_EXPORTS = "Amount_EconomicActivity_ExportsOfGoodsServicesAndPrimaryIncome_Nominal"


def _economic_activity_node(
    name: str, constraints: dict[str, str], roles: tuple[str, ...] = ()
) -> dict:
    arcs = {
        "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
        "name": {"nodes": [{"value": name}]},
        "populationType": {"nodes": [{"dcid": "EconomicActivity"}]},
        "measuredProperty": {"nodes": [{"dcid": "amount"}]},
        "statType": {"nodes": [{"dcid": "measuredValue"}]},
        "measurementQualifier": {"nodes": [{"dcid": "Nominal"}]},
        "constraintProperties": {"nodes": [{"dcid": prop} for prop in constraints]},
        **{prop: {"nodes": [{"dcid": value}]} for prop, value in constraints.items()},
    }
    if roles:
        arcs["observationProperties"] = {"nodes": [{"dcid": role} for role in roles]}
    return {"label": name, "type": "StatisticalVariable", "arcs": arcs}


def _gdp_nodes() -> dict[str, dict]:
    return {
        _GDP_NOMINAL: _economic_activity_node(
            "Nominal gross domestic product", {"activitySource": "GrossDomesticProduction"}
        ),
        _GVA_CONSTRUCTION: _economic_activity_node(
            "Gross value added in construction sector at current prices",
            {"activitySource": "GrossValueAdded", "economicSector": "ConstructionSector"},
        ),
        _GNI: _economic_activity_node(
            "Gross national income (current US$)",
            {
                "economicActivityType": "GrossNationalIncome",
                "sourceIndicatorCode": "NY.GNP.MKTP.CD",
            },
            ("financingRecipient",),
        ),
        _EXPORTS: _economic_activity_node(
            "Exports of goods, services and primary income (current US$)",
            {
                "economicActivityType": "ExportsOfGoodsServicesAndPrimaryIncome",
                "sourceIndicatorCode": "BX.GSR.TOTL.CD",
            },
            ("financingRecipient",),
        ),
    }


@pytest.mark.parametrize("reverse", [False, True], ids=["recall-order", "reversed"])
def test_subject_only_members_split_from_role_bearing_members_of_one_five_tuple(
    reverse: bool,
) -> None:
    """Members that declare no role and members that declare `financingRecipient` have no
    single role signature, so derive builds one shape for each instead of skipping both.
    The subject-only shape keeps the five-tuple's `shape_id` and the role-bearing one takes
    a suffix."""
    nodes = _gdp_nodes()
    graph = FakeGraph(nodes=nodes, obs={}, detect={}, resolve={})
    confirmed = list(nodes)[::-1] if reverse else list(nodes)

    shapes = derive_shapes(confirmed_svs=confirmed, graph=graph)

    assert len(shapes) == 2
    subject, flow = sorted(shapes, key=lambda shape: is_role_bearing(shape))
    assert set(subject.sv_arc_facts or {}) == {_GDP_NOMINAL, _GVA_CONSTRUCTION}
    assert subject.declared_roles == ("observationAbout",)
    assert not is_role_bearing(subject)
    assert subject.optional_roles == frozenset()
    assert set(flow.sv_arc_facts or {}) == {_GNI, _EXPORTS}
    assert flow.declared_roles == ("financingRecipient",)
    assert flow.optional_roles == frozenset()
    assert flow.shape_id == f"{subject.shape_id}_by_role"


class _RecordingBindLLM:
    """Records the bind prompt and elects the first shape."""

    def __init__(self) -> None:
        self.bind_prompts: list[str] = []

    async def generate_structured(self, *, prompt, system, schema):
        assert schema.__name__ == "_UniversalBindOutput"
        self.bind_prompts.append(prompt)
        return _UniversalBindOutput(chosen_shape_index=0, bindings=[]), None


def test_gdp_of_ghana_puts_nominal_gdp_on_the_bind_menu() -> None:
    """The recall pool for "GDP of Ghana", as traced on the dev graph: Nominal GDP ranks
    behind the growth-rate series and ahead of both IDS country series. With the
    five-tuple split on subject-only members, the Nominal GDP shape reaches the menu."""
    nodes = {
        **_gdp_nodes(),
        "GrowthRate_Amount_EconomicActivity_GrossDomesticProduction": {
            "label": "Gross domestic product growth rate",
            "type": "StatisticalVariable",
            "arcs": {
                "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
                "name": {"nodes": [{"value": "Gross domestic product growth rate"}]},
                "populationType": {"nodes": [{"dcid": "EconomicActivity"}]},
                "measuredProperty": {"nodes": [{"dcid": "amount"}]},
                "statType": {"nodes": [{"dcid": "growthRate"}]},
                "constraintProperties": {"nodes": []},
            },
        },
        "country/GHA": {"label": "Ghana", "type": "Country"},
    }
    recalled = [
        "GrowthRate_Amount_EconomicActivity_GrossDomesticProduction",
        _GDP_NOMINAL,
        _GNI,
        _GVA_CONSTRUCTION,
        _EXPORTS,
    ]
    facet = {"earliestDate": "1960", "latestDate": "2024", "obsCount": 65}
    graph = FakeGraph(
        nodes=nodes,
        obs={f"{sv}|country/GHA": [facet] for sv in recalled},
        detect={"GDP": {"svs": recalled, "cosine_scores": [0.7898, 0.7883, 0.7508, 0.72, 0.6967]}},
        resolve={"Ghana": "country/GHA"},
    )
    llm = _RecordingBindLLM()

    asyncio.run(
        resolve_variable(
            "GDP",
            identity_version="spec1",
            entities=["Ghana"],
            date_request=None,
            detect_query="GDP",
            role_query="GDP",
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            llm=llm,
            sdmx=FakeSdmxClient(observations={}),
            base_timing={},
            coverage=empty_coverage_snapshot(),
        )
    )

    assert llm.bind_prompts, "expected the binder to run"
    assert "label: Nominal gross domestic product" in llm.bind_prompts[0]


def test_two_roles_on_one_axis_skip_the_group() -> None:
    """`creditor` and `financingProvider` both name the origin axis."""
    nodes = {
        "Amount_DebtFixture_CreditorA": {
            "label": "A",
            "arcs": _debt_arcs(["creditor", "financingRecipient"]),
        },
        "Amount_DebtFixture_ProviderB": {
            "label": "B",
            "arcs": _debt_arcs(["financingProvider", "financingRecipient"]),
        },
    }
    graph = FakeGraph(nodes=nodes, obs={}, detect={}, resolve={})

    with pytest.raises(RoleSignatureError):
        derive_shapes(confirmed_svs=list(nodes), graph=graph)


def test_debtor_without_creditor_resolves_to_the_total() -> None:
    """Kenya as debtor, no creditor named: the total answers and no donor axis opens."""
    shape = twin_shape_draft(twin_nodes(), [BY_CREDITOR, TOTAL])

    result = materialise(
        shape,
        [],
        {"financingRecipient": ["country/KEN"]},
        identity_version="spec1",
        graph=FakeGraph(raise_on_call=True),
        sdmx=FakeSdmxClient(observations={}),
        coverage=twin_coverage().snapshot(),
        discover_scope=True,
        within=None,
    )

    assert isinstance(result, Materialised)
    assert result.sv_dcids == [TOTAL]
    assert result.open_origin_dcids is None
    assert result.facets_by_sv is not None
    assert [f.facet_id for f in result.facets_by_sv[TOTAL]] == ["f_total"]


def test_an_open_creditor_resolves_to_the_breakdown_and_opens_the_creditor_axis() -> None:
    """Kenya as debtor with every creditor asked for. The by-creditor twin covers the open
    origin, so it displaces the total and the answer lists its creditors."""
    shape = twin_shape_draft(twin_nodes(), [TOTAL, BY_CREDITOR])

    result = materialise(
        shape,
        [],
        {"financingRecipient": ["country/KEN"]},
        identity_version="spec1",
        graph=FakeGraph(raise_on_call=True),
        sdmx=FakeSdmxClient(observations={}),
        coverage=twin_coverage().snapshot(),
        discover_scope=True,
        open_axes=frozenset({"origin"}),
        within=None,
    )

    assert isinstance(result, Materialised)
    assert result.sv_dcids == [BY_CREDITOR]
    assert result.open_axes == frozenset({"origin"})
    assert result.open_origin_dcids == frozenset({"country/CHN"})


@pytest.mark.parametrize("open_axes", [frozenset(), frozenset({"origin"})])
def test_an_open_creditor_on_a_recipient_only_family_still_answers_the_total(
    open_axes: frozenset,
) -> None:
    """The open role is soft. A family no member of which declares a creditor answers with
    its total, refuses nothing, and leaves the creditor unnamed."""
    shape = twin_shape_draft({TOTAL: twin_nodes()[TOTAL]}, [TOTAL])

    result = graph_confirm_resolve(
        shape=shape,
        bindings=[],
        subject_dcids=["country/KEN"],
        graph=FakeGraph(raise_on_call=True),
        sdmx=FakeSdmxClient(observations={}),
        discover_scope=True,
        open_axes=open_axes,
        coverage_snapshot=twin_coverage().snapshot(),
        within=None,
    )

    assert isinstance(result, Materialised)
    assert result.sv_dcids == [TOTAL]
    assert result.open_axes == frozenset()
    assert result.open_origin_dcids is None


def test_bound_creditor_resolves_to_the_breakdown() -> None:
    shape = twin_shape_draft(twin_nodes(), [TOTAL, BY_CREDITOR])

    result = materialise(
        shape,
        [],
        {"financingProvider": ["country/CHN"], "financingRecipient": ["country/KEN"]},
        identity_version="spec1",
        graph=FakeGraph(raise_on_call=True),
        sdmx=FakeSdmxClient(observations={}),
        coverage=twin_coverage().snapshot(),
        within=None,
    )

    assert isinstance(result, Materialised)
    assert result.sv_dcids == [BY_CREDITOR]
    assert result.facets_by_sv is not None
    assert [f.facet_id for f in result.facets_by_sv[BY_CREDITOR]] == ["f_creditor"]


def test_admission_requires_a_bound_origin_the_shape_declares_no_role_for() -> None:
    """A bound origin fails step 1 of the role rule on a recipient-only population."""
    shape = twin_shape_draft({TOTAL: twin_nodes()[TOTAL]}, [TOTAL])

    result = graph_confirm_resolve(
        shape=shape,
        bindings=[],
        subject_dcids=["country/KEN"],
        origin_dcids=["country/CHN"],
        graph=FakeGraph(raise_on_call=True),
        sdmx=FakeSdmxClient(observations={}),
        coverage_snapshot=twin_coverage().snapshot(),
        within=None,
    )

    assert isinstance(result, NoDataDraft)
    assert result.reason == "role_incompatible"


def test_breakdown_with_an_extra_unbound_constraint_gives_way_to_the_total() -> None:
    """The mint's antichain drops a two-role breakdown whose constraints refine the
    one-role total's, so search resolves the total as the mint does."""
    breakdown_arcs = _debt_arcs(["financingProvider", "financingRecipient"])
    breakdown_arcs["constraintProperties"]["nodes"].append({"dcid": "guaranteeStatus"})
    breakdown_arcs["guaranteeStatus"] = {"nodes": [{"dcid": "PublicOrPubliclyGuaranteed"}]}
    nodes = {
        TOTAL: {"label": "Debt total", "arcs": _debt_arcs(["financingRecipient"])},
        BY_CREDITOR: {"label": "Debt by creditor, PPG", "arcs": breakdown_arcs},
    }
    shape = twin_shape_draft(nodes, [TOTAL, BY_CREDITOR])

    result = materialise(
        shape,
        [],
        {"financingRecipient": ["country/KEN"]},
        identity_version="spec1",
        graph=FakeGraph(raise_on_call=True),
        sdmx=FakeSdmxClient(observations={}),
        coverage=twin_coverage().snapshot(),
        within=None,
    )

    assert isinstance(result, Materialised)
    assert result.sv_dcids == [TOTAL]


def test_a_lender_named_member_of_other_constraint_values_gives_way_to_the_total() -> None:
    """A two-role lender-named member holds its own constraint value, so it is no twin of
    the total. The query names no creditor and reads the total, the series published
    without one."""
    nodes = {
        TOTAL: {"label": "Debt total", "arcs": _debt_arcs(["financingRecipient"])},
        _LENDER_NAMED: {
            "label": "Debt, non-concessional",
            "arcs": _debt_arcs(
                ["financingProvider", "financingRecipient"], lender="PrivateNonGuaranteedCreditors"
            ),
        },
    }
    shape = twin_shape_draft(nodes, [TOTAL, _LENDER_NAMED])

    result = materialise(
        shape,
        [],
        {"financingRecipient": ["country/KEN"]},
        identity_version="spec1",
        graph=FakeGraph(raise_on_call=True),
        sdmx=FakeSdmxClient(observations={}),
        coverage=twin_coverage().snapshot(),
        within=None,
    )

    assert isinstance(result, Materialised)
    assert result.sv_dcids == [TOTAL]


def test_members_whose_role_sets_do_not_nest_still_refuse() -> None:
    """A debtor-only total beside a creditor-only member of another constraint value, with
    no place named: neither role set holds the other, so the survivors disagree."""
    nodes = {
        TOTAL: {"label": "Debt total", "arcs": _debt_arcs(["financingRecipient"])},
        _LENDER_NAMED: {
            "label": "Debt, non-concessional",
            "arcs": _debt_arcs(["financingProvider"], lender="PrivateNonGuaranteedCreditors"),
        },
    }
    shape = twin_shape_draft(nodes, [TOTAL, _LENDER_NAMED])

    result = materialise(
        shape,
        [],
        {},
        identity_version="spec1",
        graph=FakeGraph(raise_on_call=True),
        sdmx=FakeSdmxClient(observations={}),
        coverage=twin_coverage().snapshot(),
        discover_scope=True,
        within=None,
    )

    assert isinstance(result, NoDataDraft)
    assert result.reason == "role_signature_incompatible"
