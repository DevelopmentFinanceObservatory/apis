"""A query naming both flow ends elects among role-bearing shapes only.

A subject-only shape has one subject slot, so it cannot hold an origin and a destination
at once, and `place_roles.bind_place_roles` refuses it ``role_incompatible``. When the
query's places name both ends and a role-bearing shape survives the score floor,
`_phase_prune_and_rank` drops subject-only shapes before the bind menu is built
(`subject_shapes_refused`). A query naming one end or none keeps every shape on the menu.
The fixtures mirror "Kenya's debt to
China" on the dev graph: a subject-only government debt series outranks the by-creditor
series that declares both roles.

A role-bearing shape that declares no role on an axis the query needs, a directed place's
or an operation's, leaves the menu the same way (`lacks_query_axis`): a creditor-only
series, ranked first, cannot hold "to Kenya" or rank debtors.

The converse holds once the per-vocabulary readings exist (`without_unasked_axes`). A
role-bearing shape publishing on an axis the query neither needs nor opens leaves for one
that reads every query phrase it reads without that axis, so "aid from France" reads DAC1's
donor totals over CRS flows by recipient.

An axis the query asks every member of removes a shape only when the code index carries
the shape and another role-bearing shape declares the axis (`without_open_axis_gaps`). The
index fixtures are fixture rows: a CRS flow, whose dataset declares donor and recipient,
and a DAC1 provider total, whose dataset declares the donor alone. A synthetic index holds
a provider-only family beside a recipient-only one, for a query that opens both axes.
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import json
import logging
from collections.abc import Mapping, Sequence
from types import ModuleType, SimpleNamespace
from typing import Literal

import httpx
import pytest

from dfo_apis.search.binding.bind import ShapeRating, _UniversalBindOutput
from dfo_apis.search.binding.binders.base import BindRequest, BindResult, PolicyContractError
from dfo_apis.search.binding.binders.gemini import decision as gemini_decision
from dfo_apis.search.binding.binders.gemini.binder import GeminiBinder
from dfo_apis.search.binding.binders.gemini.decision import DecisionAnswers, DecisionFailure
from dfo_apis.search.binding.binders.jev.binder import JevBinder, JevCall, JevFailure
from dfo_apis.search.binding.binders.jev.menu import jev_menu
from dfo_apis.search.binding.binders.jev.request import bind_request
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.models.doors.request import Operation
from dfo_apis.search.reading.model_reads.quantity_read import QuantityOutput
from dfo_apis.search.resolve.election import phase_intake
from dfo_apis.search.resolve.election.rank_bind import (
    house_moves,
    house_policy_step,
    house_shapes,
    menus,
    quantity_reads,
    query_records,
)
from dfo_apis.search.resolve.election.rank_bind import phase as phase_rank_bind
from dfo_apis.search.resolve.grounding.state import ResolveState
from dfo_apis.search.resolve.parts.pipeline import resolve_variable
from dfo_apis.search.runtime.clients.llm_clients import sum_usage
from dfo_apis.search.runtime.degraded_reads import DegradedReads, note_degraded_read
from dfo_apis.search.scope.sources import SourceScope
from dfo_apis.search.scope.state import AxisRecord
from dfo_data_tools.indexes.binding import catalogue as binding_catalogue
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.model.types import DatasetDeclaration, IndexStamp, StatVarRow
from dfo_data_tools.indexes.entity_resolution.shared import shared_membership_policy
from dfo_data_tools.indexes.series_coverage.schema import RoleNames
from dfo_data_tools.platform.vocabulary.roles import RoleAxis
from tests.apis.search.support._binders import MenuRecordingBinder, elected_reply
from tests.apis.search.support._fake_coverage import FakeCoverageService, build_coverage_index
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import door_roles_for_test_query
from tests.apis.search.support._quantity import NO_QUANTITY
from tests.apis.search.support._source_scopes import part_scope
from tests.data_tools.release.support import serving_index
from tests.fixtures import FakeGraph, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "decisions",
)


_KEN = "country/KEN"
_CHN = "country/CHN"
SUBJECT_SV = "TESTFIXTURE/TwoEndedMenu/DebtGovernment"
_FLOW_SV = "TESTFIXTURE/TwoEndedMenu/DebtByCreditor"
_CREDITOR_SV = "TESTFIXTURE/TwoEndedMenu/DebtLentByCreditor"
_DEBTOR_SV = "TESTFIXTURE/TwoEndedMenu/DebtOwedByDebtor"
_FRA = "country/FRA"
CRS_SV = (
    "Amount_FinancialFlow_Gross_Disbursement_CRSTypeOfFlow10_CRSTypeOfFinance110_"
    "CRSPurposeCode11110_Nominal"
)
_DAC1_SV = "Amount_FinancialFlow_Gross_Disbursement_DAC1AidType1010_Nominal"
# One of the two DAC1 rows that hold a recipient beside the donor.
_DAC1_FLOW_SV = "Amount_FinancialFlow_Net_Disbursement_DAC1AidType8863_Nominal"
_DAC1_MULTILATERAL_SV = "Amount_FinancialFlow_Gross_Disbursement_DAC1AidType2000_Nominal"
_DAC2A_IMPUTED_SV = "AttributedAmount_FinancialFlow_Gross_Disbursement_DAC2aAidType106_Nominal"
DAC2A_ODA_SV = "Amount_FinancialFlow_Gross_Disbursement_DAC2aAidType206_Nominal"
# DAC2a's row with the fewest constraints, the row `clients.graph.house_family_rows` gives
# for DAC2a's family (`phase_rank_bind._house_dataset_step`).
_DAC2A_SV = "Amount_FinancialFlow_Disbursement_DAC2aAidType210_Nominal"
_DEU = "country/DEU"
_NOR = "country/NOR"
_JPN = "country/JPN"
_GHA = "country/GHA"
_USA = "country/USA"
_UGA = "country/UGA"
_IND = "country/IND"
_UNSPECIFIED = "DACBilateralUnallocated"
_CRS_COMMITMENT_SV = (
    "Amount_FinancialObligation_Commitment_CRSTypeOfFlow10_CRSTypeOfFinance110_"
    "CRSPurposeCode11110_Nominal"
)
# The DAC1 commitments total recall adds beside CRS commitments
# (`clients.graph.with_rival_families`).
_DAC1_COMMITMENT_SV = "Amount_FinancialObligation_Commitment_DAC1AidType1010_Nominal"
_SECTORS_SV = (
    "AttributedAmount_FinancialFlow_Gross_Disbursement_CRSTypeOfFlow10_DAC2aAidType106_"
    "CRSPurposeCode11220_Nominal"
)
_CRS_GRANT_EQUIVALENT_SV = (
    "GrantEquivalent_FinancialFlow_Disbursement_CRSTypeOfFlow10_CRSTypeOfFinance110_"
    "CRSPurposeCode99810_Nominal"
)


_ONE_END_DATASET = "provenance/TwoEndedMenu"
_PROVIDER_ROW = StatVarRow(
    dcid="TESTFIXTURE/TwoEndedMenu/GivenByProvider",
    population_type="FinancialFlow",
    measured_property="amount",
    stat_type="measuredValue",
    measurement_qualifier="Nominal",
    measurement_denominator=None,
    observation_properties=("financingProvider",),
    constraint_properties={"flowType": "Disbursement"},
    datasets=(_ONE_END_DATASET,),
)
_RECIPIENT_ROW = StatVarRow(
    dcid="TESTFIXTURE/TwoEndedMenu/ReceivedByRecipient",
    population_type="FinancialFlow",
    measured_property="amountReceived",
    stat_type="measuredValue",
    measurement_qualifier="Nominal",
    measurement_denominator=None,
    observation_properties=("financingRecipient",),
    constraint_properties={"flowType": "Disbursement"},
    datasets=(_ONE_END_DATASET,),
)


def _one_end_index() -> CodeIndex:
    """An index of two one-row families of one dataset: a provider-only flow and, on
    another measured property, a recipient-only one."""
    return CodeIndex(
        stamp=IndexStamp(
            graph_endpoint="test",
            code_counts={},
            statvar_shape_counts={},
            content_hash="two-ended-menu/one-end",
        ),
        declarations=(),
        codes=(),
        statvars=(_PROVIDER_ROW, _RECIPIENT_ROW),
        datasets=(
            DatasetDeclaration(
                id=_ONE_END_DATASET,
                label=_ONE_END_DATASET,
                description="A test table.",
                opt_in=False,
                absent_observation="zero",
                account="provider",
                rank=0,
                invariants={},
            ),
        ),
    )


def _debt_arcs(qualifier: str, roles: tuple[str, ...] = ()) -> dict:
    arcs = {
        "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
        "populationType": {"nodes": [{"dcid": "EconomicActivity"}]},
        "measuredProperty": {"nodes": [{"dcid": "amount"}]},
        "statType": {"nodes": [{"dcid": "measuredValue"}]},
        "measurementQualifier": {"nodes": [{"dcid": qualifier}]},
    }
    if roles:
        arcs["observationProperties"] = {"nodes": [{"dcid": role} for role in roles]}
    return arcs


def index_row_node(found: str | StatVarRow) -> dict:
    """The graph node of the index row `found`, a row or the dcid of a fixture index row, with
    the roles and constraints the row declares."""
    row = (
        found
        if isinstance(found, StatVarRow)
        else next(r for r in get_index().statvars if r.dcid == found)
    )
    dcid = row.dcid
    arcs = {
        "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
        "populationType": {"nodes": [{"dcid": row.population_type}]},
        "measuredProperty": {"nodes": [{"dcid": row.measured_property}]},
        "statType": {"nodes": [{"dcid": row.stat_type}]},
        "measurementQualifier": {"nodes": [{"dcid": row.measurement_qualifier}]},
        "constraintProperties": {"nodes": [{"dcid": p} for p in row.constraint_properties]},
        **{p: {"nodes": [{"dcid": v}]} for p, v in row.constraint_properties.items()},
        "observationProperties": {"nodes": [{"dcid": r} for r in row.observation_properties]},
    }
    return {"label": dcid, "arcs": arcs}


NODES = {
    SUBJECT_SV: {"label": "Government debt", "arcs": _debt_arcs("Government")},
    _FLOW_SV: {
        "label": "Debt by creditor",
        "arcs": _debt_arcs("ByCreditor", ("creditor", "debtor")),
    },
    _CREDITOR_SV: {
        "label": "Debt lent by creditor",
        "arcs": _debt_arcs("LentByCreditor", ("creditor",)),
    },
    _DEBTOR_SV: {
        "label": "Debt owed by debtor",
        "arcs": _debt_arcs("OwedByDebtor", ("debtor",)),
    },
    CRS_SV: index_row_node(CRS_SV),
    _DAC1_SV: index_row_node(_DAC1_SV),
    _DAC1_FLOW_SV: index_row_node(_DAC1_FLOW_SV),
    _DAC1_MULTILATERAL_SV: index_row_node(_DAC1_MULTILATERAL_SV),
    _DAC2A_IMPUTED_SV: index_row_node(_DAC2A_IMPUTED_SV),
    DAC2A_ODA_SV: index_row_node(DAC2A_ODA_SV),
    _DAC2A_SV: index_row_node(_DAC2A_SV),
    _CRS_GRANT_EQUIVALENT_SV: index_row_node(_CRS_GRANT_EQUIVALENT_SV),
    _SECTORS_SV: index_row_node(_SECTORS_SV),
    _CRS_COMMITMENT_SV: index_row_node(_CRS_COMMITMENT_SV),
    _DAC1_COMMITMENT_SV: index_row_node(_DAC1_COMMITMENT_SV),
    _PROVIDER_ROW.dcid: index_row_node(_PROVIDER_ROW),
    _RECIPIENT_ROW.dcid: index_row_node(_RECIPIENT_ROW),
    _FRA: {"label": "France", "type": "Country"},
    _KEN: {"label": "Kenya", "type": "Country"},
    _CHN: {"label": "China", "type": "Country"},
    _DEU: {"label": "Germany", "type": "Country"},
    _NOR: {"label": "Norway", "type": "Country"},
    _JPN: {"label": "Japan", "type": "Country"},
    _GHA: {"label": "Ghana", "type": "Country"},
    _USA: {"label": "United States", "type": "Country"},
    _UGA: {"label": "Uganda", "type": "Country"},
    _IND: {"label": "India", "type": "Country"},
    _UNSPECIFIED: {
        "label": "Developing countries unspecified",
        "type": "DACRecipientUnallocatedByCountry",
    },
}


class _ElectFirst:
    """Elects the first shape on the menu with no bindings."""

    async def generate_structured(self, *, prompt, system, schema):
        if schema is QuantityOutput:
            return NO_QUANTITY
        assert schema.__name__ == "_UniversalBindOutput"
        return elected_reply(0), None


def resolve_two_ended(
    query: str,
    entities: list[str],
    *,
    variable: str = "debt",
    recalled: tuple[tuple[str, float], ...] = ((SUBJECT_SV, 0.9), (_FLOW_SV, 0.8)),
    operations: tuple[Operation, ...] = (),
    open_axes: frozenset[RoleAxis] = frozenset(),
    query_text: str | None = None,
    entity_words: dict[str, str] | None = None,
    source_scope: SourceScope | None = None,
    binder: MenuRecordingBinder | JevBinder | None = None,
    binds: int = 1,
    served: tuple[tuple[str, str, str], ...] = (),
    emit=None,
    places: Mapping[str, str] = {},
):
    """Resolve `query` over the `recalled` StatVars and their scores, and return the result
    with the StatVars of each bind-menu shape. `query_text` is the raw query the part's
    codes are also read from, `entity_words` the request's own words for an entity,
    `source_scope` the sources the part names or excludes, `binder` the binder, the
    Gemini binder electing the first shape by default, `binds` the bind calls the part
    makes, `served` the (StatVar, donor, recipient) series the coverage holds beside the
    by-creditor debt series, `emit` the part's event sink, and `places` further place
    names the resolver reads, each with its dcid, a group's members included."""
    binder = binder or MenuRecordingBinder()
    graph = FakeGraph(
        nodes={
            **NODES,
            **{
                dcid: {"label": name, "type": "Place"}
                for name, dcid in places.items()
                for dcid in (dcid, *shared_membership_policy().members(dcid).members)
            },
        },
        detect={
            query: {
                "svs": [sv for sv, _score in recalled],
                "cosine_scores": [score for _sv, score in recalled],
            }
        },
        resolve={
            "Kenya": _KEN,
            "China": _CHN,
            "France": _FRA,
            "Germany": _DEU,
            "Norway": _NOR,
            "Japan": _JPN,
            "Ghana": _GHA,
            "United States": _USA,
            "Uganda": _UGA,
            "India": _IND,
            "developing countries unspecified": _UNSPECIFIED,
            **places,
        },
        obs={},
    )
    coverage = FakeCoverageService(
        build_coverage_index(
            [
                (_FLOW_SV, "f1", _CHN, _KEN, [2020, 2021, 2022]),
                *(
                    (sv, f"f{i}", donor, recipient, [2020, 2021, 2022])
                    for i, (sv, donor, recipient) in enumerate(served, start=2)
                ),
            ],
            role_names={
                _FLOW_SV: RoleNames(donor="creditor", recipient="debtor"),
                **{sv: RoleNames(donor="donor", recipient="recipient") for sv, _d, _r in served},
            },
        )
    )
    result = asyncio.run(
        resolve_variable(
            variable,
            entities=entities,
            date_request=None,
            detect_query=query,
            role_query=query,
            entity_roles=door_roles_for_test_query(query, entities),
            operations=operations,
            open_axes=open_axes,
            query_text=query_text,
            entity_words=entity_words,
            source_scope=source_scope,
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            llm=_ElectFirst(),
            binder=binder,
            sdmx=FakeSdmxClient(observations={}),
            base_timing={},
            coverage=coverage.snapshot(),
            emit=emit,
        )
    )
    assert len(binder.menus) == binds, binder.menus
    return result, binder.menus[0] if binder.menus else []


def test_a_two_ended_query_elects_the_role_bearing_shape() -> None:
    """With China as origin and Kenya as destination the menu holds only the by-creditor
    series, so the top-ranked government debt series cannot be elected and refuse."""
    result, menu = resolve_two_ended("debt from China to Kenya", ["China", "Kenya"])

    assert menu == [(_FLOW_SV,)]
    assert result.status == "definite", result
    spec = result.specs[0]
    assert [item.ref.ref for item in spec.resolved.members] == [_FLOW_SV]
    assert spec.definition.identity.entities == {"origin": [_CHN], "destination": [_KEN]}


@pytest.mark.parametrize(
    ("recalled", "menu"),
    [
        # "Aid from Norway to Ethiopia": the flow ranks first and evicts the subject series.
        pytest.param(((CRS_SV, 0.8), (SUBJECT_SV, 0.7)), [(CRS_SV,)], id="flow-ranked-first"),
        # "GDP of Ethiopia" beside it: a flow only the floor's index exemption admits,
        # ranked below the subject series, evicts nothing.
        pytest.param(
            ((SUBJECT_SV, 0.9), (CRS_SV, 0.61)),
            [(SUBJECT_SV,), (CRS_SV,)],
            id="exempt-flow-ranked-below",
        ),
    ],
)
def test_subject_shapes_leave_only_for_a_role_bearing_shape_that_outranks_them(
    recalled, menu
) -> None:
    """dq-crs-066 asks for aid from Norway to Ethiopia and GDP of Ethiopia, and the GDP part
    carries both flow ends."""
    _result, got = resolve_two_ended(
        "debt from China to Kenya", ["China", "Kenya"], recalled=recalled
    )

    assert got == menu


@pytest.mark.parametrize(
    ("query", "entities"),
    [
        pytest.param("debt to Kenya", ["Kenya"], id="one-flow-end"),
        pytest.param("debt of Kenya", ["Kenya"], id="no-flow-end"),
        pytest.param("debt of Kenya and China", ["Kenya", "China"], id="two-undirected-places"),
    ],
)
def test_a_query_naming_one_flow_end_or_none_keeps_every_shape(
    query: str, entities: list[str]
) -> None:
    """The subject-only series stays on the menu, ranked first by its recall score."""
    _result, menu = resolve_two_ended(query, entities)

    assert menu == [(SUBJECT_SV,), (_FLOW_SV,)]


@pytest.mark.parametrize(
    ("query", "operations"),
    [
        pytest.param("debt to Kenya", (), id="directed-place"),
        pytest.param(
            "top debtors of China",
            (Operation(verb="rank", phrase="top debtors", over="destination"),),
            id="operation-over-the-axis",
        ),
    ],
)
def test_a_shape_without_an_axis_the_query_needs_leaves_the_menu(
    query: str, operations: tuple[Operation, ...]
) -> None:
    """The creditor-only series ranks first but declares no debtor, so the menu holds the
    by-creditor series that does."""
    entities = ["Kenya"] if "Kenya" in query else ["China"]
    _result, menu = resolve_two_ended(
        query,
        entities,
        recalled=((_CREDITOR_SV, 0.95), (_FLOW_SV, 0.8)),
        operations=operations,
    )

    assert menu == [(_FLOW_SV,)]


@pytest.mark.parametrize(
    ("query", "open_axis", "recalled"),
    [
        pytest.param("debt from China", "destination", (_CREDITOR_SV,), id="the-only-shape"),
        pytest.param(
            "debt from China",
            "destination",
            (_CREDITOR_SV, SUBJECT_SV),
            id="beside-a-subject-only-shape",
        ),
        pytest.param(
            "debt from China",
            "destination",
            (_CREDITOR_SV, _FLOW_SV),
            id="beside-a-shape-declaring-the-axis",
        ),
        pytest.param(
            "debt of Kenya", "origin", (_DEBTOR_SV, _FLOW_SV), id="a-sample-holding-only-totals"
        ),
    ],
)
def test_an_open_axis_keeps_a_shape_the_index_does_not_carry(
    query: str, open_axis: RoleAxis, recalled: tuple[str, ...]
) -> None:
    """Every member of `open_axis` is asked for and the first-ranked series declares no
    role there. The index does not carry it, so its recalled members do not show what its
    family declares, and it stays whatever is recalled beside it."""
    _result, menu = resolve_two_ended(
        query,
        ["Kenya"] if "Kenya" in query else ["China"],
        recalled=tuple((sv, 0.95 - 0.05 * rank) for rank, sv in enumerate(recalled)),
        open_axes=frozenset({open_axis}),
    )

    assert menu == [(sv,) for sv in recalled]


@pytest.mark.parametrize(
    ("open_axes", "recalled", "expected"),
    [
        pytest.param(
            frozenset({"destination"}),
            (_DAC1_SV, CRS_SV),
            [(CRS_SV,)],
            id="beside-a-shape-declaring-the-axis",
        ),
        pytest.param(
            frozenset({"destination"}),
            (_DAC1_FLOW_SV, CRS_SV),
            [(CRS_SV,)],
            id="recalled-by-a-member-holding-the-axis",
        ),
        pytest.param(
            frozenset({"destination"}),
            (_DAC1_SV, SUBJECT_SV),
            [(_DAC1_SV,), (SUBJECT_SV,)],
            id="beside-a-subject-only-shape",
        ),
        # With no recipient asked for, the CRS flow publishes on an axis the query does not
        # name and DAC1 reads the query as well without it (`without_unasked_axes`).
        pytest.param(frozenset(), (_DAC1_SV, CRS_SV), [(_DAC1_SV,)], id="no-open-axis"),
    ],
)
def test_an_open_axis_removes_an_index_shape_only_for_one_declaring_it(
    open_axes: frozenset[RoleAxis],
    recalled: tuple[str, ...],
    expected: list[tuple[str, ...]],
) -> None:
    """ "Aid from France to every recipient" recalls a DAC1 shape first. Its dataset
    declares no recipient, whichever member recall confirmed, so it leaves for the CRS flow
    that lists recipients, and stays when no role-bearing shape does. With no recipient
    asked for, the CRS flow leaves instead."""
    _result, menu = resolve_two_ended(
        "aid from France",
        ["France"],
        variable="aid",
        recalled=tuple((sv, 0.95 - 0.05 * rank) for rank, sv in enumerate(recalled)),
        open_axes=open_axes,
    )

    assert menu == expected


@pytest.mark.parametrize(
    "recalled",
    [
        pytest.param((_PROVIDER_ROW.dcid, _RECIPIENT_ROW.dcid), id="provider-only-first"),
        pytest.param((_RECIPIENT_ROW.dcid, _PROVIDER_ROW.dcid), id="recipient-only-first"),
    ],
)
def test_two_open_axes_keep_the_index_shape_declaring_the_destination(
    recalled: tuple[str, ...],
) -> None:
    """ "Aid from every donor to every recipient" names no place and recalls two index
    shapes, each declaring one of the two axes. The axes are read in sorted order, so the
    destination is read first: the provider-only shape leaves for the recipient-only one,
    whichever ranks first, and no shape left declares the origin, so that one stays."""
    with serving_index(_one_end_index()):
        _result, menu = resolve_two_ended(
            "aid",
            [],
            variable="aid",
            recalled=tuple((sv, 0.95 - 0.05 * rank) for rank, sv in enumerate(recalled)),
            open_axes=frozenset({"origin", "destination"}),
        )

    assert menu == [(_RECIPIENT_ROW.dcid,)]


@pytest.mark.parametrize(
    ("query", "entities", "variable", "recalled", "expected"),
    [
        # DAC1 publishes donor totals and CRS each donor's flows by recipient. Both read
        # "aid" alike, so the query naming no recipient reads DAC1's totals.
        pytest.param(
            "aid from France",
            ["France"],
            "aid",
            (CRS_SV, _DAC1_SV),
            [(_DAC1_SV,)],
            id="donor-only",
        ),
        pytest.param("aid worldwide", [], "aid", (CRS_SV, _DAC1_SV), [(_DAC1_SV,)], id="worldwide"),
        # Kenya may be the donor or the recipient, and no rule settles which, so no axis is
        # unasked.
        pytest.param(
            "Kenya aid",
            ["Kenya"],
            "aid",
            (CRS_SV, _DAC1_SV),
            [(CRS_SV,), (_DAC1_SV,)],
            id="undirected-place",
        ),
        # DAC1 declares France a provider, so France reads as the donor
        # (`undirected.settle_undirected_axis`) and the query reads as "aid from France".
        pytest.param(
            "France aid",
            ["France"],
            "aid",
            (CRS_SV, _DAC1_SV),
            [(_DAC1_SV,)],
            id="declared-provider",
        ),
        # DAC1 reads "multilateral ODA" and DAC2a "imputed multilateral ODA", so DAC1 does
        # not read as much of the query and DAC2a's imputed table stays.
        pytest.param(
            "imputed multilateral ODA from Germany",
            ["Germany"],
            "imputed multilateral ODA",
            (_DAC2A_IMPUTED_SV, _DAC1_MULTILATERAL_SV),
            [(_DAC2A_IMPUTED_SV,), (_DAC1_MULTILATERAL_SV,)],
            id="imputed-from-donor",
        ),
        # No longer label matches, and DAC2a's imputed code reads "imputed" through its
        # declared synonym, which DAC1's donor totals do not read.
        pytest.param(
            "imputed aid from Norway",
            ["Norway"],
            "imputed aid",
            (_DAC2A_IMPUTED_SV, _DAC1_SV),
            [(_DAC2A_IMPUTED_SV,), (_DAC1_SV,)],
            id="vacuous-words",
        ),
        # "Grant equivalent" names the grant-equivalent five-tuple, which DAC1's donor
        # disbursements do not read, so the CRS grant equivalents the query names stay.
        pytest.param(
            "grant equivalent ODA from France",
            ["France"],
            "grant equivalent ODA",
            (_CRS_GRANT_EQUIVALENT_SV, _DAC1_SV),
            [(_CRS_GRANT_EQUIVALENT_SV,), (_DAC1_SV,)],
            id="measure-word",
        ),
        # A query naming no measure reads nothing on any table, so DAC1's donor totals displace
        # a role-bearing table of another five-tuple too, in either recall order.
        *(
            pytest.param(
                query,
                entities,
                "aid",
                recalled,
                [(_DAC1_SV,)],
                id=f"{row_id}-{rival_id}-{'rival' if recalled[0] != _DAC1_SV else 'dac1'}-first",
            )
            for query, entities, row_id in (
                ("aid from France", ["France"], "donor-only"),
                ("aid worldwide", [], "worldwide"),
            )
            for rival, rival_id in (
                (_DAC2A_IMPUTED_SV, "dac2a-imputed"),
                (_SECTORS_SV, "imputed-sectors"),
                (_CRS_GRANT_EQUIVALENT_SV, "crs-grant-equivalent"),
            )
            for recalled in ((rival, _DAC1_SV), (_DAC1_SV, rival))
        ),
        # CRS commitments, another five-tuple, read "ODA" as DAC1 does, so DAC1's donor
        # totals displace them; "commitments" reads only on the commitments five-tuple, where
        # recall adds DAC1's commitments total and the CRS commitments by recipient leave for it.
        # DAC1's disbursements then collapse into its commitments, the measure the query names
        # (`collapse_measure_families`).
        pytest.param(
            "ODA from Japan",
            ["Japan"],
            "ODA",
            (_CRS_COMMITMENT_SV, _DAC1_SV),
            [(_DAC1_SV,)],
            id="oda-across-five-tuples",
        ),
        pytest.param(
            "ODA commitments from Japan",
            ["Japan"],
            "ODA commitments",
            (_CRS_COMMITMENT_SV, _DAC1_SV),
            [(_DAC1_COMMITMENT_SV,)],
            id="commitments-measure-word",
        ),
        # Recall adds DAC1's commitments total for the CRS commitments, which leave for it.
        # The query did not recall it, so the CRS flows of another five-tuple stay.
        pytest.param(
            "aid from France",
            ["France"],
            "aid",
            (CRS_SV, _CRS_COMMITMENT_SV),
            [(CRS_SV,), (_DAC1_COMMITMENT_SV,)],
            id="rival-displaces-its-own-five-tuple-only",
        ),
        # "Attributed to donors" names the attributed-amount measure, which DAC1's
        # disbursements do not hold, so the attributed measure stays. Recall adds DAC2a's
        # imputed multilateral line beside the opt-in imputed table, and the query names no
        # sector, so DAC2a's line answers for it.
        pytest.param(
            "aid attributed to donors via multilaterals",
            [],
            "aid attributed to donors via multilaterals",
            (_SECTORS_SV, _DAC1_SV),
            [(_DAC2A_IMPUTED_SV,), (_DAC1_SV,)],
            id="attributed-measure",
        ),
        # Both debt series are recalled samples the index does not carry, so the
        # creditor-only one shows no more than its sample's axes and the by-creditor
        # series stays.
        pytest.param(
            "debt worldwide",
            [],
            "debt",
            (_FLOW_SV, _CREDITOR_SV),
            [(_FLOW_SV,), (_CREDITOR_SV,)],
            id="unindexed-sample",
        ),
        # The by-creditor debt series is a recalled sample the index does not carry, so it
        # reads no index code and its axes are its sample's; it stays beside DAC1.
        pytest.param(
            "debt from France",
            ["France"],
            "debt",
            (_FLOW_SV, _DAC1_SV),
            [(_FLOW_SV,), (_DAC1_SV,)],
            id="unindexed-leaver",
        ),
    ],
)
def test_a_shape_publishing_on_an_axis_the_query_does_not_ask_for_leaves_the_menu(
    query: str,
    entities: list[str],
    variable: str,
    recalled: tuple[str, ...],
    expected: list[tuple[str, ...]],
) -> None:
    """A role-bearing shape leaves for one that declares fewer of the axes the query does
    not ask for and reads every phrase it reads (`without_unasked_axes`), across
    five-tuples, unless a named place has no direction. Both shapes are ones the index
    carries."""
    _result, menu = resolve_two_ended(
        query,
        entities,
        variable=variable,
        recalled=tuple((sv, 0.95 - 0.05 * rank) for rank, sv in enumerate(recalled)),
    )

    assert menu == expected


class _Replying:
    """Answers the bind call with `reply`."""

    def __init__(self, reply: _UniversalBindOutput) -> None:
        self.reply = reply

    async def generate_structured(self, *, prompt, system, schema):
        if schema is QuantityOutput:
            return NO_QUANTITY
        return self.reply, None


def _picking_reply(
    request: BindRequest,
    pick: str | None,
    others: float = 0.5,
    bindings: Sequence[SlotBindingDraft] = (),
) -> _UniversalBindOutput:
    """A reply electing the shape holding `pick`, the first when None, at 1, drafting
    `bindings` on it, and rating every other at `others`, by default too far below it to
    share Gemini's rated pool."""
    svs = [tuple(shape.sv_arc_facts or ()) for shape in request.shapes]
    chosen = 0 if pick is None else next(i for i, held in enumerate(svs) if pick in held)
    return _UniversalBindOutput(
        chosen_shape_index=chosen,
        bindings=list(bindings),
        measuring=[
            ShapeRating(index=i, rating=1.0 if i == chosen else others) for i in range(len(svs))
        ],
    )


class _PickingBinder(MenuRecordingBinder):
    """The Gemini binder over a reply that picks the menu shape holding `pick`, drafting
    `bindings` on it and rating the others at `others` (`_picking_reply`)."""

    def __init__(
        self,
        pick: str | None = None,
        *,
        others: float = 0.5,
        bindings: Sequence[SlotBindingDraft] = (),
    ) -> None:
        super().__init__()
        self.pick = pick
        self.others = others
        self.bindings = bindings

    async def bind(self, request: BindRequest, *, llm) -> tuple[BindResult, dict | None]:
        self.menus.append([tuple(shape.sv_arc_facts or ()) for shape in request.shapes])
        return await GeminiBinder.bind(
            self,
            request,
            llm=_Replying(_picking_reply(request, self.pick, self.others, self.bindings)),
        )


class _JevDouble(JevBinder):
    """Jev answering each bind call through the Gemini binder's assembly over a picking
    reply (`_picking_reply`), with no Jev request: the reply picks the shape holding
    `pick`, drafts `bindings` on it and rates the others at `others`. Each question of a
    request of the move questions alone (`judge`), which `judged` records, takes the
    probability `MOVE_ANSWER`, but those `answers` holds, which take its probability; with
    `judging` ``raise`` that request fails. `menus` holds the first call's menu, `calls`
    the menu of every call and `requests` every call's request."""

    MOVE_ANSWER = 0.1

    def __init__(
        self,
        pick: str | None = None,
        *,
        others: float = 0.5,
        bindings: Sequence[SlotBindingDraft] = (),
        answers: Mapping[str, float] | None = None,
        judging: Literal["answer", "raise"] = "answer",
    ) -> None:
        super().__init__()
        self.answers = dict(answers or {})
        self.judging = judging
        self.pick = pick
        self.others = others
        self.bindings = bindings
        self.menus: list[list[tuple[str, ...]]] = []
        self.calls: list[list[tuple[str, ...]]] = []
        self.requests: list[BindRequest] = []
        self.judged: list[tuple[dict, dict]] = []

    async def read_quantity(self, request, *, llm):
        return NO_QUANTITY

    async def rate_words_stated(self, request, *, llm):
        return {}, None

    async def bind(self, request: BindRequest, *, llm) -> tuple[BindResult, dict | None]:
        self.menus.append([tuple(shape.sv_arc_facts or ()) for shape in request.shapes])
        return await super().bind(request, llm=llm)

    async def elect(self, request: BindRequest) -> tuple[BindResult, JevCall]:
        self.calls.append([tuple(shape.sv_arc_facts or ()) for shape in request.shapes])
        self.requests.append(request)
        reply = _picking_reply(request, self.pick, self.others, self.bindings)
        result, _usage = await GeminiBinder().bind(request, llm=_Replying(reply))
        return dataclasses.replace(result, binder=self.name), JevCall(ms=0)

    async def judge(self, state, questions, *, deadline=None) -> tuple[dict[str, float], JevCall]:
        self.judged.append((dict(state), dict(questions)))
        if self.judging == "raise":
            raise JevFailure("http", "HTTP 503", JevCall(ms=3))
        return (
            {q: self.answers.get(q, self.MOVE_ANSWER) for q in questions},
            JevCall(ms=0, input_tokens=0),
        )


class _Decisions:
    """The decision model on the Gemini route (`phase_rank_bind.decide`): each question it
    is asked takes `_JevDouble.MOVE_ANSWER`, but those `answers` holds, which take its
    probability. `asked` records each call's state and questions."""

    def __init__(self) -> None:
        self.answers: dict[str, float] = {}
        self.asked: list[tuple[dict, dict]] = []

    async def __call__(self, state, questions, *, settings, deadline=None) -> DecisionAnswers:
        self.asked.append((dict(state), dict(questions)))
        return DecisionAnswers(
            nouls={q: self.answers.get(q, _JevDouble.MOVE_ANSWER) for q in questions},
            input_tokens=2000,
            ms=200,
        )


@pytest.fixture
def decisions(monkeypatch: pytest.MonkeyPatch) -> _Decisions:
    """The decision model every Gemini-route part in this module asks (`_Decisions`), so
    no test reaches the Decisions API."""
    double = _Decisions()
    monkeypatch.setattr(house_moves, "decide", double)
    return double


@pytest.fixture
def seat(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """What each bind answers with and what the step after it derives: `elected`, the
    StatVars of the shape each bind call elects once the step has run
    (`query_records._elected_index`), and `derived`, the rows each derivation the step
    ran was asked for."""
    seen = SimpleNamespace(elected=[], derived=[])
    log = house_moves._log_bind_decision
    derive = phase_intake._derive_pool

    def logged(state, decision):
        log(state, decision)
        if decision is not None and not state.bind_result.ask:
            elected = state.capped_shapes[query_records._elected_index(state)]
            seen.elected.append(tuple(elected.sv_arc_facts or ()))

    async def derived(state, pool, *, timings):
        seen.derived.append([candidate.dcid for candidate in pool])
        return await derive(state, pool, timings=timings)

    monkeypatch.setattr(phase_rank_bind, "_log_bind_decision", logged)
    monkeypatch.setattr(house_shapes, "_derive_pool", derived)
    return seen


def _datasets(svs: tuple[str, ...]) -> set[str]:
    rows = {row.dcid: row for row in get_index().statvars}
    return {dataset for sv in svs for dataset in rows[sv].datasets}


_CRS = "provenance/OECDCreditorReportingSystem"
_DAC1 = "provenance/OECDDAC1"
_DAC2A = "provenance/OECDDAC2A"
_MEMBERS_ONLY = "region:members_only"


@pytest.mark.parametrize("binder", ["gemini", "jev"])
@pytest.mark.parametrize(
    ("query", "entities", "variable", "recalled", "query_text", "elected"),
    [
        pytest.param(
            "ODA from the United States to Kenya",
            ["United States", "Kenya"],
            "ODA",
            CRS_SV,
            None,
            _DAC2A,
            id="donor-to-recipient-elects-dac2a",
        ),
        pytest.param(
            "ODA in Kenya", ["Kenya"], "ODA", CRS_SV, None, _DAC2A, id="in-kenya-elects-dac2a"
        ),
        pytest.param(
            "Kenya's ODA receipts",
            ["Kenya"],
            "ODA receipts",
            CRS_SV,
            None,
            _DAC2A,
            id="receipts-elect-dac2a",
        ),
        pytest.param(
            "total aid in Kenya in 2022",
            ["Kenya"],
            "total aid",
            CRS_SV,
            "total aid in Kenya in 2022",
            _DAC2A,
            id="total-aid-in-kenya-elects-dac2a",
        ),
        pytest.param(
            "bilateral ODA to Kenya",
            ["Kenya"],
            "bilateral ODA",
            CRS_SV,
            None,
            _DAC2A,
            id="bilateral-to-a-recipient-elects-dac2a",
        ),
        pytest.param(
            "total aid to Uganda across all sectors",
            ["Uganda"],
            "total aid",
            CRS_SV,
            "total aid to Uganda across all sectors",
            _DAC2A,
            id="across-all-sectors-elects-dac2a",
        ),
        pytest.param(
            "total aid to Uganda, not by sector",
            ["Uganda"],
            "total aid",
            CRS_SV,
            "total aid to Uganda, not by sector",
            _DAC2A,
            id="not-by-sector-elects-dac2a",
        ),
        pytest.param(
            "ODA to Kenya by sector",
            ["Kenya"],
            "ODA",
            _DAC2A_SV,
            "ODA to Kenya by sector",
            _CRS,
            id="by-sector-elects-the-crs",
        ),
        pytest.param(
            "aid to Uganda by purpose",
            ["Uganda"],
            "aid",
            _DAC2A_SV,
            "aid to Uganda by purpose",
            _CRS,
            id="by-purpose-elects-the-crs",
        ),
        pytest.param(
            "aid to Uganda per sector",
            ["Uganda"],
            "aid",
            _DAC2A_SV,
            "aid to Uganda per sector",
            _CRS,
            id="per-sector-elects-the-crs",
        ),
        pytest.param(
            "ODA from France", ["France"], "ODA", CRS_SV, None, _DAC1, id="donor-only-elects-dac1"
        ),
    ],
)
def test_the_house_rule_s_dataset_is_seated_after_the_election(
    seat: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    binder: str,
    query: str,
    entities: list[str],
    variable: str,
    recalled: str,
    query_text: str | None,
    elected: str,
) -> None:
    """Recall holds one table's flows, the binder elects them, and the house rule names
    another dataset for the part, which publishes their five-tuple. The step after the
    election derives that dataset's family once and the house policies elect it: a
    recipient, named with a direction or none and with no sector ("across all sectors" and
    "not by sector" ask the total), asks DAC2a's question, a sector or purpose breakdown the
    CRS's, and a donor alone DAC1's. The answers to the move questions let the election
    move, and Jev binds once."""
    if binder == "jev":
        bound: MenuRecordingBinder | _JevDouble = _JevDouble()
    else:
        bound = _PickingBinder()

    _result, menu = resolve_two_ended(
        query,
        entities,
        variable=variable,
        recalled=((recalled, 0.9),),
        query_text=query_text,
        binder=bound,
    )

    assert menu == [(recalled,)]
    assert len(seat.derived) == 1
    assert [_datasets(svs) for svs in seat.elected] == [{elected}]
    if isinstance(bound, _JevDouble):
        assert len(bound.calls) == 1


@pytest.mark.parametrize(
    ("query", "entities", "variable", "recalled", "query_text", "menu", "elected"),
    [
        pytest.param(
            "debt to Kenya",
            ["Kenya"],
            "debt",
            ((SUBJECT_SV, 0.9), (CRS_SV, 0.3)),
            None,
            [(SUBJECT_SV,), (CRS_SV,)],
            SUBJECT_SV,
            id="debt-to-kenya",
        ),
        pytest.param(
            "foreign direct investment to Kenya",
            ["Kenya"],
            "foreign direct investment",
            ((SUBJECT_SV, 0.9), (CRS_SV, 0.61)),
            None,
            [(SUBJECT_SV,), (CRS_SV,)],
            SUBJECT_SV,
            id="fdi-to-kenya",
        ),
        pytest.param(
            "exports from France",
            ["France"],
            "exports",
            ((SUBJECT_SV, 0.9), (CRS_SV, 0.61)),
            None,
            [(SUBJECT_SV,), (CRS_SV,)],
            SUBJECT_SV,
            id="exports-from-france",
        ),
        pytest.param(
            "debt from China to Kenya",
            ["China", "Kenya"],
            "debt",
            ((SUBJECT_SV, 0.9), (_FLOW_SV, 0.8), (CRS_SV, 0.61)),
            None,
            [(_FLOW_SV,), (CRS_SV,)],
            _FLOW_SV,
            id="debt-from-china-to-kenya",
        ),
        pytest.param(
            "debt of Kenya by sector",
            ["Kenya"],
            "debt",
            ((SUBJECT_SV, 0.9), (CRS_SV, 0.61)),
            "debt of Kenya by sector",
            [(SUBJECT_SV,), (CRS_SV,)],
            SUBJECT_SV,
            id="debt-of-kenya-by-sector",
        ),
    ],
)
def test_a_non_aid_part_keeps_its_menu_and_election(
    seat: SimpleNamespace,
    query: str,
    entities: list[str],
    variable: str,
    recalled: tuple[tuple[str, float], ...],
    query_text: str | None,
    menu: list[tuple[str, ...]],
    elected: str,
) -> None:
    """A government debt series leads the recall and the CRS flows sit at its tail. The
    binder elects the series, which no house default dataset publishes, so the step after
    the election derives nothing, Jev binds once, and the menu and the election are the
    ones the part had without the step."""
    binder = _JevDouble()

    _result, got = resolve_two_ended(
        query,
        entities,
        variable=variable,
        recalled=recalled,
        query_text=query_text,
        binder=binder,
    )

    assert got == menu
    assert seat.elected == [(elected,)]
    assert seat.derived == []
    assert len(binder.calls) == 1


@pytest.mark.parametrize(
    ("variable", "recalled", "pick", "scope", "judging", "derived", "elected"),
    [
        pytest.param(
            "ODA",
            (CRS_SV,),
            None,
            ([], [_DAC2A]),
            {},
            0,
            _CRS,
            id="a-scope-excluding-dac2a",
        ),
        pytest.param("ODA", (CRS_SV,), None, ([_CRS], []), {}, 0, _CRS, id="a-named-crs"),
        pytest.param(
            "ODA",
            (CRS_SV, _DAC2A_SV),
            CRS_SV,
            None,
            {},
            0,
            _DAC2A,
            id="dac2a-on-the-menu",
        ),
        pytest.param(
            "other official flows",
            (CRS_SV,),
            None,
            None,
            {},
            1,
            _CRS,
            id="a-phrase-dac2a-does-not-read",
        ),
        pytest.param(
            "ODA",
            (CRS_SV,),
            None,
            None,
            {"narrow|crsTypeOfFlow": 0.5},
            1,
            _CRS,
            id="jev-reads-a-narrowing",
        ),
        pytest.param("ODA", (CRS_SV,), None, None, "raise", 1, _CRS, id="a-failed-question-call"),
    ],
)
def test_the_step_after_the_election_keeps_the_answer_it_cannot_move(
    seat: SimpleNamespace,
    caplog: pytest.LogCaptureFixture,
    variable: str,
    recalled: tuple[str, ...],
    pick: str | None,
    scope: tuple[list[str], list[str]] | None,
    judging: dict[str, float] | Literal["raise"],
    derived: int,
    elected: str,
) -> None:
    """ "ODA from France to Kenya" elects the CRS flows and the house rule names DAC2a. A
    scope that leaves DAC2a out, a part naming the CRS, and a menu that already holds
    DAC2a's shape derive nothing: on that menu the binder's pool admits DAC2a beside the
    pick and the step after the election takes it. "Other official flows" reads a CRS
    flow type no DAC2a code reads, so the family election sets DAC2a's derived shape aside.
    Jev reading a narrowing of the CRS flow type keeps the CRS, and a request of the move
    questions that fails keeps the first answer and logs a warning. Jev binds once."""
    binder = (
        _JevDouble(pick, judging="raise")
        if judging == "raise"
        else _JevDouble(pick, answers=judging)
    )
    source_scope = None if scope is None else part_scope(*scope[0], excluded=scope[1])

    with caplog.at_level(logging.WARNING, logger=quantity_reads.__name__):
        resolve_two_ended(
            f"{variable} from France to Kenya",
            ["France", "Kenya"],
            variable=variable,
            recalled=tuple((sv, 0.9) for sv in recalled),
            source_scope=source_scope,
            binder=binder,
        )

    assert len(seat.derived) == derived
    assert [_datasets(svs) for svs in seat.elected] == [{elected}]
    assert len(binder.calls) == 1
    warned = [r.levelno for r in caplog.records if "the move questions on" in r.getMessage()]
    assert warned == ([logging.WARNING] if judging == "raise" else [])


@pytest.mark.parametrize("binder", ["gemini", "jev"])
@pytest.mark.parametrize(
    ("query", "variable", "recalled", "excluded"),
    [
        pytest.param(
            "bilateral ODA to Kenya",
            "bilateral ODA",
            (_DAC1_SV,),
            [],
            id="bilateral-to-a-recipient",
        ),
        pytest.param(
            "bilateral ODA to Kenya, not including multilateral",
            "bilateral ODA",
            (_DAC1_SV,),
            [],
            id="bilateral-not-including-multilateral",
        ),
        pytest.param(
            "ODA to Kenya excluding the CRS",
            "ODA",
            (CRS_SV, _DAC1_SV),
            [_CRS],
            id="excluding-the-crs",
        ),
        pytest.param("ODA to Kenya", "ODA", (CRS_SV, _DAC1_SV), [_CRS], id="the-crs-excluded"),
    ],
)
def test_a_part_with_no_election_seats_the_house_rule_s_dataset(
    seat: SimpleNamespace,
    binder: str,
    query: str,
    variable: str,
    recalled: tuple[str, ...],
    excluded: list[str],
) -> None:
    """Recall holds house default tables' flows and the part seats no menu: DAC1's donor
    totals publish no recipient, and an excluded CRS leaves them alone. The house rule
    names DAC2a for a recipient question, so its family of the five-tuple is derived once,
    joins the recalled shapes, and the part binds and elects it. "Bilateral ODA", a DAC1
    aid type, reads on DAC2a, whose flows to countries are bilateral."""
    bound: MenuRecordingBinder | _JevDouble = _JevDouble() if binder == "jev" else _PickingBinder()

    _result, menu = resolve_two_ended(
        query,
        ["Kenya"],
        variable=variable,
        recalled=tuple((sv, 0.9) for sv in recalled),
        query_text=query,
        source_scope=part_scope(excluded=excluded) if excluded else None,
        binder=bound,
    )

    assert [_datasets(svs) for svs in menu] == [{_DAC2A}]
    assert len(seat.derived) == 1
    assert [_datasets(svs) for svs in seat.elected] == [{_DAC2A}]


@pytest.mark.parametrize(
    ("query", "entities", "variable", "recalled", "excluded"),
    [
        pytest.param(
            "debt to Kenya", ["Kenya"], "debt", (_CREDITOR_SV,), [], id="no-house-five-tuple"
        ),
        pytest.param(
            "debt to Kenya",
            ["Kenya"],
            "debt",
            (_CREDITOR_SV, _DAC1_SV),
            [],
            id="a-house-five-tuple-behind-a-debt-series",
        ),
        pytest.param(
            "bilateral ODA to Kenya",
            ["Kenya"],
            "bilateral ODA",
            (_DAC1_SV,),
            [_DAC2A],
            id="the-house-rule-s-dataset-excluded",
        ),
    ],
)
def test_a_part_with_no_election_the_house_rule_cannot_serve_stays_no_data(
    seat: SimpleNamespace,
    query: str,
    entities: list[str],
    variable: str,
    recalled: tuple[str, ...],
    excluded: list[str],
) -> None:
    """A debt series that publishes only creditors refuses "debt to Kenya", and recall
    holds no five-tuple of a house default dataset, so nothing is derived. Nor is anything
    where DAC1's donor totals follow the debt series in recall, since the part's leading
    reading is no house default table's. Recall
    holding DAC1's donor totals for a recipient question whose scope excludes DAC2a
    derives nothing either. Each part binds nothing, Jev is never asked, and it answers no
    data."""
    binder = _JevDouble()

    result, _menu = resolve_two_ended(
        query,
        entities,
        variable=variable,
        recalled=tuple((sv, 0.9 - 0.1 * i) for i, sv in enumerate(recalled)),
        source_scope=part_scope(excluded=excluded) if excluded else None,
        binder=binder,
        binds=0,
    )

    assert result.status == "no_data"
    assert seat.derived == []
    assert binder.calls == []


@pytest.mark.parametrize(
    ("binder", "recalled", "derived", "calls"),
    [
        pytest.param("jev", (CRS_SV,), 1, 1, id="jev-after-the-election"),
        pytest.param("gemini", (CRS_SV,), 1, 0, id="gemini-after-the-election"),
        pytest.param("gemini", (CRS_SV, _DAC2A_SV), 0, 0, id="gemini-in-the-band"),
        pytest.param("jev", (CRS_SV, _DAC2A_SV), 0, 1, id="jev-in-the-band"),
    ],
)
def test_the_house_rule_s_dataset_takes_no_phrase_the_pick_reads_and_it_cannot(
    seat: SimpleNamespace,
    decisions: _Decisions,
    binder: str,
    recalled: tuple[str, ...],
    derived: int,
    calls: int,
) -> None:
    """ "Goods donations" names CRS cooperation modalities J and J01, which no DAC2a code
    names, so where Jev or the decision model answers that "ODA goods donations from
    France to Kenya" narrows the measure by the cooperation modality, the part keeps the
    CRS flows though the house rule names DAC2a for a recipient question: after the
    election, where Jev is not asked to bind again, and with DAC2a on the menu, rated as
    well as the CRS."""
    answers = {"narrow|crsCooperationModality": 0.9}
    decisions.answers = answers
    bound: MenuRecordingBinder | _JevDouble = (
        _JevDouble(CRS_SV, answers=answers)
        if binder == "jev"
        else _PickingBinder(CRS_SV, others=1.0)
    )

    resolve_two_ended(
        "ODA goods donations from France to Kenya",
        ["France", "Kenya"],
        variable="ODA goods donations",
        recalled=tuple((sv, 0.9) for sv in recalled),
        binder=bound,
    )

    assert [_datasets(svs) for svs in seat.elected] == [{_CRS}]
    assert len(seat.derived) == derived
    if isinstance(bound, _JevDouble):
        assert len(bound.calls) == 1


@pytest.mark.parametrize("binder", ["gemini", "jev"])
@pytest.mark.parametrize(
    ("query", "variable", "recalled", "operations", "elected"),
    [
        pytest.param(
            "total aid to Uganda across all sectors",
            "total aid",
            CRS_SV,
            (Operation(verb="aggregate", phrase="across all sectors", over="category"),),
            _DAC2A,
            id="a-sum-across-all-sectors-elects-dac2a",
        ),
        pytest.param(
            "aid to Uganda by the private sector",
            "aid",
            _DAC2A_SV,
            (),
            _CRS,
            id="the-private-sector-elects-the-crs",
        ),
    ],
)
def test_the_kind_of_question_follows_the_part_s_operations_and_channels(
    seat: SimpleNamespace,
    binder: str,
    query: str,
    variable: str,
    recalled: str,
    operations: tuple[Operation, ...],
    elected: str,
) -> None:
    """A sum over every sector asks the recipient's total, so the CRS flows recall holds
    move to DAC2a; an operation over sectors asks for the breakdown only when it ranks or
    names each sector. "By the private sector" names the CRS's sectors, as a channel of
    the aid, so DAC2a's recipient total moves to the CRS."""
    bound: MenuRecordingBinder | _JevDouble = _JevDouble() if binder == "jev" else _PickingBinder()

    resolve_two_ended(
        query,
        ["Uganda"],
        variable=variable,
        recalled=((recalled, 0.9),),
        operations=operations,
        query_text=query,
        binder=bound,
    )

    assert len(seat.derived) == 1
    assert [_datasets(svs) for svs in seat.elected] == [{elected}]


_GRANTS = SlotBindingDraft(
    axis="how",
    property_dcid="crsTypeOfFinance",
    kind="value",
    value_dcids=["CRSTypeOfFinance110"],
    evidence="mentioned",
)


@pytest.mark.parametrize("binder", ["gemini", "jev"])
@pytest.mark.parametrize(
    ("query", "entities", "variable", "recalled", "bindings", "refused", "answers"),
    [
        pytest.param(
            "ODA from France to Kenya",
            ["France", "Kenya"],
            "ODA",
            (CRS_SV,),
            (_GRANTS,),
            (),
            {"narrow|crsTypeOfFinance": 0.9},
            id="a-value-the-election-drafted",
        ),
        pytest.param(
            "climate ODA to Kenya",
            ["Kenya"],
            "climate ODA",
            (CRS_SV,),
            (),
            ("climate",),
            {"narrow|crsPurpose": 0.8},
            id="a-term-the-crs-has-no-code-for",
        ),
        pytest.param(
            "non-concessional loans from France to India",
            ["France", "India"],
            "non-concessional loans",
            (CRS_SV,),
            (),
            ("loans", "non-concessional"),
            {"narrow|crsTypeOfFlow": 0.9},
            id="non-concessional-loans",
        ),
        pytest.param(
            "aid to Kenya by type of flow",
            ["Kenya"],
            "aid",
            (CRS_SV,),
            (),
            (),
            {"split|crsTypeOfFlow": 0.9},
            id="by-type-of-flow",
        ),
        pytest.param(
            "ODA to Kenya for each type of flow",
            ["Kenya"],
            "ODA",
            (CRS_SV,),
            (),
            (),
            {"split|crsTypeOfFlow": 0.9},
            id="for-each-type-of-flow",
        ),
        pytest.param(
            "climate ODA to Kenya",
            ["Kenya"],
            "climate ODA",
            (CRS_SV, _DAC2A_SV),
            (),
            ("climate",),
            {"narrow|crsPurpose": 0.5},
            id="in-the-band",
        ),
    ],
)
def test_the_election_moves_only_to_a_table_keeping_what_the_part_asks(
    seat: SimpleNamespace,
    decisions: _Decisions,
    binder: str,
    query: str,
    entities: list[str],
    variable: str,
    recalled: tuple[str, ...],
    bindings: tuple[SlotBindingDraft, ...],
    refused: tuple[str, ...],
    answers: dict[str, float],
) -> None:
    """The binder elects the CRS flows and the house rule names DAC2a, but an answer of
    Jev or the decision model at or over 0.3 says the part asks of the CRS what DAC2a
    lacks (`house_moves._move_verdict`): a type of finance the election drafted, a
    term the CRS declares it has no code for, which the CRS refuses on, non-concessional
    loans, or a breakdown by the CRS's flow type, and an answer in the middle band keeps
    the CRS too. The election stays on the CRS, Jev is not asked to bind again, and the
    part answers as it does with no house rule, with DAC2a seated after the election or
    on the menu, rated as the CRS is."""
    decisions.answers = answers
    bound: MenuRecordingBinder | _JevDouble = (
        _JevDouble(CRS_SV, others=1.0, bindings=bindings, answers=answers)
        if binder == "jev"
        else _PickingBinder(CRS_SV, others=1.0, bindings=bindings)
    )

    result, _menu = resolve_two_ended(
        query,
        entities,
        variable=variable,
        recalled=tuple((sv, 0.9) for sv in recalled),
        query_text=query,
        binder=bound,
    )

    assert [_datasets(svs) for svs in seat.elected] == [{_CRS}]
    if isinstance(bound, _JevDouble):
        assert len(bound.calls) == 1
    if refused:
        assert result.no_data_reason == "qualifier_not_bound"
        assert [q.text for q in result.unbound_qualifiers] == list(refused)


_ODA = SlotBindingDraft(
    axis="how",
    property_dcid="crsTypeOfFlow",
    kind="value",
    value_dcids=["CRSTypeOfFlow10"],
    evidence="mentioned",
)


@pytest.mark.parametrize("binder", ["gemini", "jev"])
@pytest.mark.parametrize(
    "recalled",
    [
        pytest.param((CRS_SV,), id="seated-after-the-election"),
        pytest.param((CRS_SV, _DAC2A_SV), id="in-the-band"),
    ],
)
def test_a_value_the_house_dataset_reads_in_its_own_codes_moves_with_the_election(
    seat: SimpleNamespace, binder: str, recalled: tuple[str, ...]
) -> None:
    """The binder drafts the CRS flow type ODA on "ODA" in "ODA from France to Kenya".
    DAC2a has no flow-type slot, but its aid type 206 reads "ODA", so the value moves with
    the election to DAC2a (`phase_rank_bind._holds_drafted_reading`), whether recall holds
    DAC2a, rated as the CRS is, or the step after the election seats it: one check judges
    the move on both paths."""
    bound: MenuRecordingBinder | _JevDouble = (
        _JevDouble(CRS_SV, others=1.0, bindings=(_ODA,))
        if binder == "jev"
        else _PickingBinder(CRS_SV, others=1.0, bindings=(_ODA,))
    )

    result, _menu = resolve_two_ended(
        "ODA from France to Kenya",
        ["France", "Kenya"],
        variable="ODA",
        recalled=tuple((sv, 0.9) for sv in recalled),
        binder=bound,
        served=((CRS_SV, _FRA, _KEN), (_DAC2A_SV, _FRA, _KEN), (DAC2A_ODA_SV, _FRA, _KEN)),
    )

    assert [_datasets(svs) for svs in seat.elected] == [{_DAC2A}]
    assert result.status == "definite"


# A value the phrase names on a property neither the CRS flows nor DAC2a key by.
_FEMALE = SlotBindingDraft(
    axis="how", property_dcid="gender", kind="value", value_dcids=["Female"], evidence="mentioned"
)


@pytest.mark.parametrize("binder", ["gemini", "jev"])
def test_a_value_no_table_keys_by_keeps_its_refusal_through_the_move(
    seat: SimpleNamespace, binder: str
) -> None:
    """The binder drafts ODA and the female gender no table here keys by on the CRS flows
    for "female ODA from France to Kenya". The move's questions ask only about the CRS
    slots DAC2a lacks, so the gender is no part of the move (`election.held_on_move`):
    DAC2a cannot hold it, the CRS keeps the election, and the answer refuses the value the
    words name and no slot binds, as it does with no move."""
    bound: MenuRecordingBinder | _JevDouble = (
        _JevDouble(CRS_SV, others=1.0, bindings=(_ODA, _FEMALE))
        if binder == "jev"
        else _PickingBinder(CRS_SV, others=1.0, bindings=(_ODA, _FEMALE))
    )

    result, _menu = resolve_two_ended(
        "female ODA from France to Kenya",
        ["France", "Kenya"],
        variable="female ODA",
        recalled=((CRS_SV, 0.9),),
        binder=bound,
        served=((CRS_SV, _FRA, _KEN), (_DAC2A_SV, _FRA, _KEN), (DAC2A_ODA_SV, _FRA, _KEN)),
    )

    assert [_datasets(svs) for svs in seat.elected] == [{_CRS}]
    assert result.no_data_reason == "qualifier_not_bound"
    assert [q.text for q in result.unbound_qualifiers] == ["Female"]


@pytest.mark.parametrize(
    ("rule", "reader", "also"),
    [
        pytest.param(
            "without_open_axis_gaps", phase_rank_bind, house_moves, id="without_open_axis_gaps"
        ),
        pytest.param("on_undirected_axis", phase_rank_bind, house_moves, id="on_undirected_axis"),
        pytest.param("without_unasked_axes", quantity_reads, None, id="without_unasked_axes"),
    ],
)
def test_a_house_dataset_shape_stands_only_where_the_prune_s_rules_keep_it(
    monkeypatch: pytest.MonkeyPatch,
    seat: SimpleNamespace,
    rule: str,
    reader: ModuleType,
    also: ModuleType | None,
) -> None:
    """The step after the election runs the prune's per-shape rules over the elected
    shape and the house rule's dataset's (`house_moves._kept_beside`), so a rule the
    prune would drop DAC2a by keeps the CRS, though the house rule names DAC2a for "ODA
    from France to Kenya" and the move would keep the reading."""
    real = getattr(reader, rule)

    def without_dac2a(state, shapes, *args):
        return [s for s in real(state, shapes, *args) if _DAC2A not in (s.datasets or ())]

    monkeypatch.setattr(reader, rule, without_dac2a)
    if also is not None:
        monkeypatch.setattr(also, rule, without_dac2a)

    resolve_two_ended(
        "ODA from France to Kenya",
        ["France", "Kenya"],
        variable="ODA",
        recalled=((CRS_SV, 0.9),),
        binder=_PickingBinder(CRS_SV, others=1.0, bindings=(_ODA,)),
        served=((CRS_SV, _FRA, _KEN), (_DAC2A_SV, _FRA, _KEN), (DAC2A_ODA_SV, _FRA, _KEN)),
    )

    assert [_datasets(svs) for svs in seat.elected] == [{_CRS}]


@pytest.mark.parametrize("binder", ["gemini", "jev"])
@pytest.mark.parametrize(
    ("query", "variable", "phrase"),
    [
        pytest.param("green ODA from France to Kenya", "green ODA", "green", id="green"),
        pytest.param(
            "ODA from France to Kenya through NGOs",
            "ODA through NGOs",
            "through NGOs",
            id="through-ngos",
        ),
        pytest.param(
            "climate-related ODA from France to Kenya",
            "climate-related ODA",
            "climate-related",
            id="climate-related",
        ),
    ],
)
def test_an_answer_on_the_seated_table_refuses_as_one_on_the_menu(
    seat: SimpleNamespace, binder: str, query: str, variable: str, phrase: str
) -> None:
    """The election moves from the CRS to DAC2a, seated after the menu, and the answer
    on DAC2a refuses on the words no table reads as an answer on DAC2a elected from the
    menu does: the seat reads the query in DAC2a's vocabulary as the prune reads a menu
    shape's (`house_moves._menu_reading`), so the coverage refusal finds
    "ODA" read beside the words it leaves unread."""
    bound: MenuRecordingBinder | _JevDouble = _JevDouble() if binder == "jev" else _PickingBinder()

    result, _menu = resolve_two_ended(
        query,
        ["France", "Kenya"],
        variable=variable,
        recalled=((CRS_SV, 0.9),),
        query_text=query,
        binder=bound,
        served=((CRS_SV, _FRA, _KEN), (_DAC2A_SV, _FRA, _KEN), (DAC2A_ODA_SV, _FRA, _KEN)),
    )

    assert [_datasets(svs) for svs in seat.elected] == [{_DAC2A}]
    assert result.no_data_reason == "qualifier_not_bound"
    assert [(q.text, q.disposition) for q in result.unbound_qualifiers] == [(phrase, "unbound")]


@pytest.mark.parametrize("binder", ["gemini", "jev"])
@pytest.mark.parametrize(
    "served",
    [
        pytest.param(((CRS_SV, _FRA, _KEN), (_DAC2A_SV, _FRA, _GHA)), id="dac2a-elsewhere"),
        pytest.param(
            ((CRS_SV, _FRA, _KEN), (_DAC2A_SV, _FRA, _KEN)), id="dac2a-another-aid-type-here"
        ),
    ],
)
def test_the_election_moves_only_to_a_table_with_data_where_the_part_asks(
    seat: SimpleNamespace, binder: str, served: tuple[tuple[str, str, str], ...]
) -> None:
    """The coverage holds CRS flows from France to Kenya, and DAC2a's either only to Ghana
    or to Kenya only on an aid type other than the total ODA "ODA" reads on DAC2a. "ODA from
    France to Kenya" keeps the CRS, and its answer, though the house rule names DAC2a: the
    move stands only where DAC2a holds a series at the places once the move's bindings
    apply."""
    bound: MenuRecordingBinder | _JevDouble = _JevDouble() if binder == "jev" else _PickingBinder()

    result, _menu = resolve_two_ended(
        "ODA from France to Kenya",
        ["France", "Kenya"],
        variable="ODA",
        recalled=((CRS_SV, 0.9),),
        binder=bound,
        served=served,
    )

    assert [_datasets(svs) for svs in seat.elected] == [{_CRS}]
    assert result.status == "definite"


def test_a_seated_menu_sends_its_frame_before_the_availability_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A part seating a menu of two shapes sends its frame as the menu is seated, before
    the menu's availability read, since no seat on a part with no election can follow
    (`quantity_reads._HeldEvents`). The read is stubbed to run at the places the part
    names."""
    order: list[str] = []

    async def availability(state, shapes, places):
        order.append("availability")
        return shapes

    async def emit(event) -> None:
        order.append(type(event).__name__)

    monkeypatch.setattr(phase_rank_bind, "menu_read_places", lambda *_args: (_KEN,))
    monkeypatch.setattr(phase_rank_bind, "_read_availability", availability)

    resolve_two_ended(
        "debt from China to Kenya",
        ["China", "Kenya"],
        recalled=((SUBJECT_SV, 0.9), (_FLOW_SV, 0.8), (CRS_SV, 0.61)),
        emit=emit,
    )

    assert order.index("FrameEvent") < order.index("availability")


@pytest.mark.parametrize("binder", ["gemini", "jev"])
@pytest.mark.parametrize("fails", [False, True], ids=["answered", "failed"])
def test_a_part_run_again_reads_its_quantity_once(
    monkeypatch: pytest.MonkeyPatch, binder: str, fails: bool
) -> None:
    """ "ODA to Kenya excluding the CRS" seats no menu, so the phase runs again with
    DAC2a's derived shapes. The second run's quantity request is the first's, so it
    reuses the first answer, and the part reads the quantity once. A read that failed
    marks the answer that reuses it degraded, as it marks the run that made it."""
    bound: MenuRecordingBinder | _JevDouble = _JevDouble() if binder == "jev" else _PickingBinder()
    reads: list[str] = []
    read_quantity = type(bound).read_quantity

    async def counted(self, request, *, llm):
        reads.append(request.variable)
        if fails:
            note_degraded_read("quantity read")
            return NO_QUANTITY
        return await read_quantity(self, request, llm=llm)

    monkeypatch.setattr(type(bound), "read_quantity", counted)

    result, _menu = resolve_two_ended(
        "ODA to Kenya excluding the CRS",
        ["Kenya"],
        variable="ODA",
        recalled=((CRS_SV, 0.9), (_DAC1_SV, 0.9)),
        query_text="ODA to Kenya excluding the CRS",
        source_scope=part_scope(excluded=[_CRS]),
        binder=bound,
    )

    assert len(reads) == 1
    assert result.degraded is fails


@pytest.mark.parametrize(
    ("query", "variable", "answers"),
    [
        pytest.param("ODA from France to Kenya", "ODA", {}, id="the-election-moves"),
        pytest.param(
            "climate ODA to Kenya",
            "climate ODA",
            {"narrow|crsPurpose": 0.8},
            id="the-decision-model-refuses-the-move",
        ),
        pytest.param(
            "ODA from the United States to Kenya, imputed multilateral",
            "ODA",
            {},
            id="no-derived-shape-stands",
        ),
    ],
)
def test_the_derivation_s_lost_reads_mark_the_answer_degraded_whether_or_not_it_moves(
    monkeypatch: pytest.MonkeyPatch,
    decisions: _Decisions,
    query: str,
    variable: str,
    answers: dict[str, float],
) -> None:
    """A read the derivation of DAC2a's shape loses marks the answer degraded where the
    election moves to that shape, and where it stays on the CRS: "climate ODA to Kenya",
    which the decision model reads as narrowing the CRS purpose, and imputed multilateral
    ODA, aid type 106, which no derived shape holds. A shape the lost read kept from the
    derivation might have moved the answer, so no cache stores it."""
    decisions.answers = answers
    derive = phase_intake._derive_pool

    async def losing(state, pool, *, timings):
        note_degraded_read("house dataset probe")
        return await derive(state, pool, timings=timings)

    monkeypatch.setattr(house_shapes, "_derive_pool", losing)

    result, _menu = resolve_two_ended(
        query,
        [place for place in ("France", "United States", "Kenya") if place in query],
        variable=variable,
        recalled=((CRS_SV, 0.9),),
        query_text=query,
        binder=_PickingBinder(),
    )

    assert result.degraded is True


_CRS_SLOTS_DAC2A_LACKS = (
    ("crsPurpose", "sector"),
    ("crsTypeOfFinance", "instrument"),
    ("crsTypeOfFlow", "flow"),
    ("crsCooperationModality", "modality"),
)


@pytest.mark.parametrize(
    ("query", "entities", "variable", "answers", "verdict"),
    [
        pytest.param(
            "ODA from France to Kenya",
            ["France", "Kenya"],
            "ODA",
            {},
            "move",
            id="a-move-the-answers-allow",
        ),
        pytest.param(
            "climate ODA to Kenya",
            ["Kenya"],
            "climate ODA",
            {"narrow|crsPurpose": 0.8},
            "refuse",
            id="a-move-the-answers-refuse",
        ),
    ],
)
def test_jev_is_asked_alone_whether_the_query_splits_or_narrows_the_pick(
    caplog: pytest.LogCaptureFixture,
    query: str,
    entities: list[str],
    variable: str,
    answers: dict[str, float],
    verdict: str,
) -> None:
    """Jev elects the CRS flows and DAC2a's derived shape stands beside them. The bind asks
    no move question. Jev is asked alone (`JevBinder.judge`), of each slot the CRS keys by
    and DAC2a lacks, whether the query splits or narrows the measure by it, and the seat
    line logs the answers by question id with the rule's verdict
    (`house_moves._move_verdict`). Where every answer is under 0.3 the election moves
    to DAC2a; where Jev reads "climate" as narrowing the CRS purpose, the CRS stays. Jev
    binds once either way. Neither query asks a breakdown, so Jev is asked no split
    question (`query_records._asks_unplaced_split`)."""
    binder = _JevDouble(CRS_SV, others=1.0, answers=answers)

    with caplog.at_level(logging.INFO):
        resolve_two_ended(
            query,
            entities,
            variable=variable,
            recalled=((CRS_SV, 0.9),),
            query_text=query,
            binder=binder,
        )

    (seated,) = [
        json.loads(message.split(" ", 1)[1])
        for r in caplog.records
        if (message := r.getMessage()).startswith("house_dataset_seat ")
    ]
    asked = {
        qid: answers.get(qid, _JevDouble.MOVE_ANSWER)
        for prop, _label in _CRS_SLOTS_DAC2A_LACKS
        if (qid := f"narrow|{prop}")
    }
    assert len(binder.calls) == 1
    (request,) = binder.requests
    _state, questions = bind_request(jev_menu(request))
    assert not [qid for qid in questions if qid.startswith(("split|", "narrow|"))]
    assert seated["verdict"] == verdict
    assert seated["moved"] is (verdict == "move")
    assert seated["move_slots"] == [prop for prop, _label in _CRS_SLOTS_DAC2A_LACKS]
    assert [sorted(questions) for _state, questions in binder.judged] == [sorted(asked)]
    assert seated["nouls"] == asked


@pytest.mark.parametrize("route", ["gemini", "jev"])
def test_a_house_dataset_shape_on_the_menu_takes_the_move_after_the_election(
    caplog: pytest.LogCaptureFixture, route: str
) -> None:
    """Recall holds the CRS flows and DAC2a's ODA beside them, and the binder elects the
    CRS for "ODA from France to Kenya". The bind's own policies run no dataset policy, so
    the pick stands there, and the step after the election finds DAC2a, the recipient
    house default, on the menu: no derivation runs, and the election moves to the menu
    shape, as it moves to a derived one."""
    binder = (
        _PickingBinder(CRS_SV, others=1.0) if route == "gemini" else _JevDouble(CRS_SV, others=1.0)
    )

    with caplog.at_level(logging.INFO):
        _result, menu = resolve_two_ended(
            "ODA from France to Kenya",
            ["France", "Kenya"],
            variable="ODA",
            recalled=((CRS_SV, 0.9), (DAC2A_ODA_SV, 0.85)),
            query_text="ODA from France to Kenya",
            binder=binder,
        )

    (line,) = [
        json.loads(message.split(" ", 1)[1])
        for r in caplog.records
        if (message := r.getMessage()).startswith("house_dataset_seat ")
    ]
    assert line["rows"] == []
    assert line["verdict"] == "move"
    assert line["moved"] is True
    assert [menu[i] for i in line["menu"]] == [(DAC2A_ODA_SV,)]


# "ODA from France to Kenya" asks no breakdown, so the move asks no split question
# (`query_records._asks_unplaced_split`).
_MOVE_IDS = [f"narrow|{prop}" for prop, _label in _CRS_SLOTS_DAC2A_LACKS]


@pytest.mark.parametrize(
    ("model", "answer", "verdict", "seated"),
    [
        pytest.param(
            "gemini-decision-1",
            0.2,
            "move",
            {
                "nouls": dict.fromkeys(_MOVE_IDS, 0.2),
                "decision": {
                    "judge": "gemini-decision-1",
                    "ms": 180,
                    "input_tokens": 1200,
                    "usd": pytest.approx(0.00012),
                },
            },
            id="an-answered-call",
        ),
        pytest.param(
            "gemini-decision-1",
            DecisionAnswers(nouls=dict.fromkeys(_MOVE_IDS, 0.2), input_tokens=None, ms=180),
            "move",
            {
                "nouls": dict.fromkeys(_MOVE_IDS, 0.2),
                "decision": {
                    "judge": "gemini-decision-1",
                    "ms": 180,
                    "input_tokens": None,
                    "usd": None,
                },
            },
            id="a-call-stating-no-tokens",
        ),
        pytest.param(
            "gemini-decision-1",
            0.5,
            "keep",
            {
                "nouls": dict.fromkeys(_MOVE_IDS, 0.5),
                "decision": {
                    "judge": "gemini-decision-1",
                    "ms": 180,
                    "input_tokens": 1200,
                    "usd": pytest.approx(0.00012),
                },
            },
            id="an-answer-in-the-middle-band",
        ),
        pytest.param(
            "gemini-decision-1",
            0.7,
            "refuse",
            {
                "nouls": dict.fromkeys(_MOVE_IDS, 0.7),
                "decision": {
                    "judge": "gemini-decision-1",
                    "ms": 180,
                    "input_tokens": 1200,
                    "usd": pytest.approx(0.00012),
                },
            },
            id="an-answer-at-the-refusal-cut",
        ),
        pytest.param(
            "gemini-decision-1",
            DecisionFailure("ConnectTimeout", sent=False),
            "keep",
            {"nouls": {}, "decision": {"judge": "gemini-decision-1", "error": "ConnectTimeout"}},
            id="a-failed-call",
        ),
        pytest.param(
            "gemini-decision-1",
            DecisionFailure("TimeoutError", sent=True),
            "keep",
            {"nouls": {}, "decision": {"judge": "gemini-decision-1", "error": "TimeoutError"}},
            id="a-call-over-its-ceiling",
        ),
        pytest.param(
            "gemini-decision-1",
            DecisionFailure("ValueError", sent=True),
            "keep",
            {"nouls": {}, "decision": {"judge": "gemini-decision-1", "error": "ValueError"}},
            id="a-malformed-reply",
        ),
    ],
)
def test_the_gemini_route_asks_the_decision_model_whether_the_query_splits_or_narrows_the_pick(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    search_settings,
    model: str,
    answer: float | DecisionFailure | DecisionAnswers,
    verdict: str,
    seated: dict[str, object],
) -> None:
    """Gemini elects the CRS flows for "ODA from France to Kenya" and the house rule names
    DAC2a. The decision model answers the move questions on each slot the CRS keys by and
    DAC2a lacks, alone over the variable phrase and the query, with DAC2a's description
    and reading quoted in each, and the seat line logs the answers, the call and the
    rule's verdict (`house_moves._move_verdict`). Answers all under 0.3 move the
    election; one at 0.3 or over keeps the CRS, logged as a refusal from 0.7. A failed
    call answers nothing and keeps the CRS. The query asks no breakdown, so only the
    narrowing questions go out (`query_records._asks_unplaced_split`)."""
    search_settings(move_decision_model=model)
    asked: list[tuple[dict, dict]] = []

    async def decide(state, questions, *, settings, deadline=None) -> DecisionAnswers:
        asked.append((dict(state), dict(questions)))
        if isinstance(answer, DecisionFailure):
            raise answer
        if isinstance(answer, DecisionAnswers):
            return answer
        return DecisionAnswers(nouls=dict.fromkeys(questions, answer), input_tokens=1200, ms=180)

    monkeypatch.setattr(house_moves, "decide", decide)

    with caplog.at_level(logging.INFO):
        result, _menu = resolve_two_ended(
            "ODA from France to Kenya",
            ["France", "Kenya"],
            variable="ODA",
            recalled=((CRS_SV, 0.9),),
            query_text="ODA from France to Kenya",
            binder=_PickingBinder(CRS_SV, others=1.0),
        )

    (line,) = [
        json.loads(message.split(" ", 1)[1])
        for r in caplog.records
        if (message := r.getMessage()).startswith("house_dataset_seat ")
    ]
    assert line["verdict"] == verdict
    assert line["moved"] is (verdict == "move")
    assert [sorted(questions) for _state, questions in asked] == [sorted(_MOVE_IDS)]
    assert [sorted(state) for state, _questions in asked] == [["query", "variable_phrase"]]
    assert all(
        "DAC2a" in question["instructions"]
        for _state, questions in asked
        for question in questions.values()
    )
    if isinstance(answer, DecisionFailure):
        line["decision"].pop("ms")
    assert line["move_slots"] == [prop for prop, _label in _CRS_SLOTS_DAC2A_LACKS]
    # A failed call leaves the answer without the move's answers, so no cache stores it.
    assert result.degraded is isinstance(answer, DecisionFailure)
    # The question call's tokens join the part's usage under the decision model's own
    # keys; a call that failed after sending, or stated no tokens, counts as uncounted,
    # one that never sent its request as nothing.
    assert result.llm_usage == (
        None
        if isinstance(answer, DecisionFailure) and not answer.sent
        else {"uncounted_calls": 1}
        if isinstance(answer, DecisionFailure | DecisionAnswers)
        else {"decision_input_tokens": 1200, "decision_output_tokens": 0}
    )
    assert {key: line[key] for key in ("nouls", "decision")} == seated


@pytest.mark.parametrize(
    ("binder", "query", "variable", "recalled", "excluded", "elected"),
    [
        pytest.param(
            "gemini",
            "ODA from France to Kenya",
            "ODA",
            (CRS_SV,),
            [],
            _CRS,
            id="gemini-a-move-that-needs-a-question",
        ),
        pytest.param(
            "gemini",
            "bilateral ODA to Kenya",
            "bilateral ODA",
            (_DAC1_SV,),
            [],
            _DAC2A,
            id="gemini-no-election",
        ),
        pytest.param(
            "gemini",
            "ODA to Kenya excluding the CRS",
            "ODA",
            (CRS_SV, _DAC1_SV),
            [_CRS],
            _DAC2A,
            id="gemini-no-election-excluding-the-crs",
        ),
        pytest.param(
            "jev",
            "bilateral ODA to Kenya",
            "bilateral ODA",
            (_DAC1_SV,),
            [],
            _DAC2A,
            id="jev-no-election",
        ),
    ],
)
def test_an_empty_decision_model_keeps_the_house_rule_and_asks_nothing(
    caplog: pytest.LogCaptureFixture,
    seat: SimpleNamespace,
    decisions: _Decisions,
    search_settings,
    binder: str,
    query: str,
    variable: str,
    recalled: tuple[str, ...],
    excluded: list[str],
    elected: str,
) -> None:
    """With `SEARCH_MOVE_DECISION_MODEL` empty the house rule still applies on the Gemini
    route, and no question goes out. "ODA from France to Kenya" derives DAC2a's shape
    after the CRS election, but the CRS keys by slots DAC2a lacks, so the move needs a
    question nobody is asked: the CRS stays, the seat line reads ``keep`` with no
    decision call, and the answer is not degraded, since the setting is in the cache key.
    A part that seats no menu asks nothing, so DAC2a joins its recalled shapes and answers
    on either route: DAC1's donor totals for "bilateral ODA to Kenya", DAC1's alone once
    the CRS is excluded."""
    search_settings(move_decision_model="")
    entities = ["France", "Kenya"] if "France" in query else ["Kenya"]

    with caplog.at_level(logging.INFO):
        result, _menu = resolve_two_ended(
            query,
            entities,
            variable=variable,
            recalled=tuple((sv, 0.9) for sv in recalled),
            query_text=query,
            source_scope=part_scope(excluded=excluded) if excluded else None,
            binder=_JevDouble() if binder == "jev" else _PickingBinder(),
        )

    lines = [
        json.loads(message.split(" ", 1)[1])
        for r in caplog.records
        if (message := r.getMessage()).startswith("house_dataset_seat ")
    ]
    assert len(seat.derived) == 1
    assert [_datasets(svs) for svs in seat.elected] == [{elected}]
    assert decisions.asked == []
    assert result.degraded is False
    if elected == _CRS:
        (line,) = lines
        assert (line["verdict"], line["moved"], "decision" in line) == ("keep", False, False)
        assert line["nouls"] == {}


_PART_FIELDS = (
    "query_qualifier_matches",
    "query_qualifier_ties",
    "variable_spans_by_vocabulary",
    "variable_matched_qualifier_phrases",
    "capped_shapes",
    "interpretations",
    "admitted_qualifiers",
    "admitted_ties",
    "menu_availability",
    "bind_decision",
)


@pytest.mark.parametrize(
    ("step", "query", "variable", "recalled", "seat_lines"),
    [
        pytest.param(
            "_house_dataset_step",
            "ODA from France to Kenya",
            "ODA",
            CRS_SV,
            1,
            id="the-house-rule-s-dataset",
        ),
        pytest.param(
            "_answer_on_basis_sibling",
            "grant equivalent ODA from France to Kenya",
            "grant equivalent ODA",
            _CRS_GRANT_EQUIVALENT_SV,
            0,
            id="a-basis-sibling",
        ),
    ],
)
def test_a_move_breaking_the_policy_contract_leaves_the_part_as_it_was(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    step: str,
    query: str,
    variable: str,
    recalled: str,
    seat_lines: int,
) -> None:
    """A move after the binder's call, to the house rule's dataset's derived shape or to
    the basis sibling the house policies elected, that breaks the house-policy contract
    refuses the part with the part as it was before the move: no map holds the target's
    matches, ties, spans or phrases, the menu holds no seat after the binder's, and the
    availability and the bind's decision are the binder's. The house step's seat line
    still counts the step."""
    seen: list[tuple[dict[str, object], dict[str, object]]] = []
    real = getattr(phase_rank_bind, step)

    def fields(state) -> dict[str, object]:
        return {name: getattr(state, name) for name in _PART_FIELDS}

    if step == "_house_dataset_step":

        async def recorded(state, *args, **kwargs):
            before = fields(state)
            try:
                return await real(state, *args, **kwargs)
            except PolicyContractError:
                seen.append((before, fields(state)))
                raise

    else:

        def recorded(state, *args, **kwargs):
            before = fields(state)
            try:
                return real(state, *args, **kwargs)
            except PolicyContractError:
                seen.append((before, fields(state)))
                raise

    def breach(*_args, **_kwargs):
        raise PolicyContractError("house policies moved the election to a shape")

    monkeypatch.setattr(phase_rank_bind, step, recorded)
    monkeypatch.setattr(house_moves, "reelect", breach)

    with caplog.at_level(logging.INFO):
        result, _menu = resolve_two_ended(
            query,
            ["France", "Kenya"],
            variable=variable,
            recalled=((recalled, 0.9),),
            query_text=query,
            binder=_PickingBinder(recalled, others=1.0),
        )

    lines = [
        json.loads(message.split(" ", 1)[1])
        for r in caplog.records
        if (message := r.getMessage()).startswith("house_dataset_seat ")
    ]
    assert [line["error"] for line in lines] == ["policy_contract"] * seat_lines
    assert result.no_data_reason == "variable_not_resolved"
    ((before, after),) = seen
    assert after == before


def test_a_word_of_a_place_name_in_the_query_reads_no_code() -> None:
    """ "Unspecified" names CRS purpose 998 ("Unallocated/unspecified"), but inside
    "Developing countries unspecified", the place the part names, it is the place's word.
    Read from the raw query it would make the CRS flow read a phrase DAC2a does not, and
    DAC2a would leave the menu (`elect_five_tuple_family`); read without the place, both
    tables stay for bind."""
    _result, menu = resolve_two_ended(
        "aid to developing countries unspecified",
        ["developing countries unspecified"],
        variable="aid",
        recalled=((CRS_SV, 0.9), (DAC2A_ODA_SV, 0.85)),
        query_text="aid to developing countries unspecified",
    )

    assert sorted(menu) == sorted([(CRS_SV,), (DAC2A_ODA_SV,)])


@pytest.mark.parametrize(
    ("query", "standing"),
    [
        pytest.param(
            "ODA from the United States to Kenya in debt relief", True, id="a-code-d-holds"
        ),
        pytest.param(
            "ODA from the United States to Kenya, imputed multilateral",
            False,
            id="a-code-d-does-not-hold",
        ),
    ],
)
def test_a_derived_house_shape_is_judged_on_the_codes_the_part_pins_in_its_vocabulary(
    caplog: pytest.LogCaptureFixture, query: str, standing: bool
) -> None:
    """Recall holds the CRS flows alone, so the prune read the query's codes in the CRS's
    vocabulary only. The step after the election derives DAC2a and judges it on the codes
    the query names in DAC2a's own vocabulary: debt relief, DAC2a aid type 255, which it
    holds, lets it stand, and imputed multilateral ODA, aid type 106, which it does not
    hold, refuses it as the prune refuses a menu shape, so the part keeps the CRS."""
    with caplog.at_level(logging.INFO):
        resolve_two_ended(
            query,
            ["United States", "Kenya"],
            variable="ODA",
            recalled=((CRS_SV, 0.9),),
            query_text=query,
            binder=_PickingBinder(),
        )

    (line,) = [
        json.loads(message.split(" ", 1)[1])
        for r in caplog.records
        if (message := r.getMessage()).startswith("house_dataset_seat ")
    ]
    assert line["derived"] != []
    assert (line["standing"] is not None) is standing
    assert line["moved"] is standing


@pytest.mark.parametrize(
    ("query", "variable", "recalled", "binds", "derives"),
    [
        pytest.param(
            "bilateral ODA to Kenya",
            "bilateral ODA",
            (_DAC1_SV,),
            1,
            True,
            id="the-derived-shape-takes-a-seat",
        ),
        pytest.param(
            "ODA to Kenya, imputed multilateral",
            "ODA",
            (CRS_SV, _DAC1_SV),
            0,
            True,
            id="the-prune-refuses-the-derived-shape",
        ),
        pytest.param(
            "bilateral ODA to Kenya",
            "bilateral ODA",
            (_DAC1_SV,),
            0,
            False,
            id="the-derivation-gives-no-shape",
        ),
    ],
)
def test_a_part_with_no_election_carries_the_derivation_s_lost_reads_on_every_outcome(
    monkeypatch: pytest.MonkeyPatch,
    query: str,
    variable: str,
    recalled: tuple[str, ...],
    binds: int,
    derives: bool,
) -> None:
    """A part that seats no menu derives DAC2a's shape and runs the prune again with it. A
    read the derivation lost marks the answer degraded where DAC2a's shape takes a seat,
    as for "bilateral ODA to Kenya"; where the second prune refuses it, as with the CRS
    excluded "imputed multilateral" names DAC2a aid type 106, which the derived shape does
    not hold; and where the derivation gives no shape, so the phase runs once. A shape the
    lost read kept out might have answered, so no cache stores the answer."""
    derive = phase_intake._derive_pool

    async def losing(state, pool, *, timings):
        note_degraded_read("house dataset probe")
        shapes = await derive(state, pool, timings=timings)
        return shapes if derives else []

    monkeypatch.setattr(house_shapes, "_derive_pool", losing)

    result, menu = resolve_two_ended(
        query,
        ["Kenya"],
        variable=variable,
        recalled=tuple((sv, 0.9) for sv in recalled),
        query_text=query,
        source_scope=part_scope(excluded=[_CRS]) if CRS_SV in recalled else None,
        binder=_PickingBinder(),
        binds=binds,
    )

    assert [_datasets(svs) for svs in menu] == ([{_DAC2A}] if binds else [])
    assert result.degraded is True


def test_a_part_with_no_election_reads_the_next_five_tuple_where_the_first_derives_nothing(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Recall leads with DAC1's donor totals and holds DAC1's commitments behind them, two
    five-tuples of a house default dataset, and the part seats no menu. Where the house
    rule's rows over the first derive no shape the measure and role rules admit, the step
    reads the second, here given the same DAC2a rows, so DAC2a's flows join the recall and
    the part binds them."""
    rows_of = house_shapes._house_rows_without_election
    derive = house_shapes._derived_house_shapes
    flows: list = []

    def rows(state, pick, *, query_text):
        found = rows_of(state, pick, query_text=query_text)
        flows.extend(found)
        return found or tuple(flows)

    calls: list[str] = []

    async def derived(state, pick, rows):
        calls.append(pick.shape_id)
        if len(calls) == 1:
            return [], DegradedReads()
        return await derive(state, pick, rows)

    monkeypatch.setattr(house_shapes, "_house_rows_without_election", rows)
    monkeypatch.setattr(house_shapes, "_derived_house_shapes", derived)
    monkeypatch.setattr(house_moves, "_derived_house_shapes", derived)

    with caplog.at_level(logging.INFO):
        _result, menu = resolve_two_ended(
            "ODA to Kenya",
            ["Kenya"],
            variable="ODA",
            recalled=((_DAC1_SV, 0.9), (_DAC1_COMMITMENT_SV, 0.85)),
            query_text="ODA to Kenya",
            source_scope=part_scope(excluded=[_CRS]),
            binder=_PickingBinder(),
        )

    lines = [
        json.loads(message.split(" ", 1)[1])
        for r in caplog.records
        if (message := r.getMessage()).startswith("house_dataset_seat ")
    ]
    assert len(calls) == 2
    assert lines[0]["added"] == []
    assert [_datasets(svs) for svs in menu] == [{_DAC2A}]


@pytest.mark.parametrize("binder", ["gemini", "jev"])
def test_a_part_excluding_the_house_rule_s_dataset_keeps_its_election(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, binder: str
) -> None:
    """ "ODA from the United States to Kenya, not from DAC2a" recalls the CRS flows alone,
    and the house rule names DAC2a for the recipient. The part excludes DAC2a, so the step
    after the election derives none of its shapes, asks nothing and answers on the CRS. The
    part's own scope decides, as on a request of several parts whose catalogue allows
    every dataset: here the catalogue reads no scope."""
    catalogue = binding_catalogue.current_catalogue

    class _Unscoped:
        def __init__(self, inner) -> None:
            self._inner = inner

        scope = None

        def __getattr__(self, name: str):
            return getattr(self._inner, name)

    monkeypatch.setattr(house_shapes, "current_catalogue", lambda: _Unscoped(catalogue()))
    monkeypatch.setattr(menus, "current_catalogue", lambda: _Unscoped(catalogue()))
    monkeypatch.setattr(quantity_reads, "current_catalogue", lambda: _Unscoped(catalogue()))
    bound: MenuRecordingBinder | _JevDouble = _JevDouble() if binder == "jev" else _PickingBinder()
    query = "ODA from the United States to Kenya, not from DAC2a"

    with caplog.at_level(logging.INFO):
        _result, menu = resolve_two_ended(
            query,
            ["United States", "Kenya"],
            variable="ODA",
            recalled=((CRS_SV, 0.9),),
            query_text=query,
            source_scope=part_scope(excluded=[_DAC2A]),
            binder=bound,
        )

    assert not [r for r in caplog.records if r.getMessage().startswith("house_dataset_seat ")]
    assert [_datasets(svs) for svs in menu] == [{_CRS}]


def test_a_house_dataset_shape_of_another_reading_on_the_menu_leaves_its_dataset_to_derive(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The binder elects the CRS flows for "ODA from France to Kenya" beside a DAC2a menu
    shape of their five-tuple that states another reading, here marked so
    (`election.same_reading`), and that the binder rates too far below the CRS to pool.
    That shape cannot take the move, and DAC2a holds no shape of the pick's reading on the
    menu, so the step derives DAC2a's family as it does with no DAC2a shape on the menu."""
    reading = phase_rank_bind.same_reading
    other: list[int] = []

    def same(a, b) -> bool:
        if DAC2A_ODA_SV in (b.sv_arc_facts or ()) and not other:
            other.append(id(b))
        return id(b) not in other and reading(a, b)

    monkeypatch.setattr(phase_rank_bind, "same_reading", same)
    monkeypatch.setattr(house_shapes, "same_reading", same)

    with caplog.at_level(logging.INFO):
        resolve_two_ended(
            "ODA from France to Kenya",
            ["France", "Kenya"],
            variable="ODA",
            recalled=((CRS_SV, 0.9), (DAC2A_ODA_SV, 0.85)),
            query_text="ODA from France to Kenya",
            binder=_PickingBinder(CRS_SV),
        )

    (line,) = [
        json.loads(message.split(" ", 1)[1])
        for r in caplog.records
        if (message := r.getMessage()).startswith("house_dataset_seat ")
    ]
    assert line["rows"] == [_DAC2A_SV]
    assert "menu" not in line


def test_a_part_whose_derived_shapes_seat_no_menu_answers_the_first_run_s_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the CRS excluded, "ODA to Kenya, imputed multilateral" recalls DAC1's donor
    totals, which seat no menu, and derives DAC2a, which the second prune refuses: DAC2a
    does not hold aid type 106. The part then answers as it does with nothing derived, the
    first run's refusal, and not a refusal of the shapes it derived."""

    def resolve():
        return resolve_two_ended(
            "ODA to Kenya, imputed multilateral",
            ["Kenya"],
            variable="ODA",
            recalled=((CRS_SV, 0.9), (_DAC1_SV, 0.9)),
            query_text="ODA to Kenya, imputed multilateral",
            source_scope=part_scope(excluded=[_CRS]),
            binder=_PickingBinder(),
            binds=0,
        )[0]

    derived = resolve()
    with monkeypatch.context() as patched:

        async def nothing(state, *, query_text):
            return [], DegradedReads()

        patched.setattr(phase_rank_bind, "_house_shapes_without_election", nothing)
        first = resolve()

    assert (derived.status, derived.no_data_reason) == (first.status, first.no_data_reason)
    assert [w.code for w in derived.warnings] == [w.code for w in first.warnings]
    # DAC2a reads "imputed" as its aid type 106; DAC1's donor totals read nothing of it.
    assert derived.admitted_qualifier_phrases == first.admitted_qualifier_phrases == frozenset()


def test_a_failed_derivation_of_the_house_rule_s_dataset_marks_the_answer_degraded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The graph fails the derivation of DAC2a's shape for "ODA from France to Kenya", so
    the part answers on the CRS without the dataset the house rule names, and no cache
    stores the answer."""

    async def failing(state, pool, *, timings):
        raise TimeoutError("graph")

    monkeypatch.setattr(house_shapes, "_derive_pool", failing)

    result, menu = resolve_two_ended(
        "ODA from France to Kenya",
        ["France", "Kenya"],
        variable="ODA",
        recalled=((CRS_SV, 0.9),),
        query_text="ODA from France to Kenya",
        binder=_PickingBinder(),
    )

    assert [_datasets(svs) for svs in menu] == [{_CRS}]
    assert result.degraded is True


def _bind_decisions(caplog: pytest.LogCaptureFixture) -> list[dict]:
    """The JSON payload of each ``bind_decision`` line."""
    return [
        json.loads(message.split(" ", 1)[1])
        for r in caplog.records
        if (message := r.getMessage()).startswith("bind_decision ")
    ]


@pytest.mark.parametrize("binder", ["gemini", "jev"])
@pytest.mark.parametrize(
    ("recalled", "states", "elected"),
    [
        pytest.param(
            (_CRS_GRANT_EQUIVALENT_SV,), True, _DAC2A, id="a-derived-shape-of-the-sibling-s-reading"
        ),
        pytest.param(
            (_CRS_GRANT_EQUIVALENT_SV, DAC2A_ODA_SV),
            True,
            _DAC2A,
            id="a-menu-shape-of-the-sibling-s-reading",
        ),
        pytest.param(
            (_CRS_GRANT_EQUIVALENT_SV,), False, _CRS, id="no-shape-of-the-sibling-s-reading"
        ),
    ],
)
def test_the_house_rule_s_dataset_follows_a_move_to_a_basis_sibling(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    seat: SimpleNamespace,
    binder: str,
    recalled: tuple[str, ...],
    states: bool,
    elected: str,
) -> None:
    """The binder elects the CRS grant equivalents for "grant equivalent ODA from France to
    Kenya", and the house policies move the election to their basis sibling, the CRS
    amounts (`amount_vs_ge`). The house rule names DAC2a for the recipient, so the step
    after the election runs on the sibling: a DAC2a shape stating the sibling's reading,
    derived or on the menu, takes the election, with ``default_dataset`` fired after
    ``amount_vs_ge``. Where DAC2a holds no shape of the sibling's reading, here marked so
    (`election.same_reading`), the sibling stays and the seat line names no shape
    standing."""
    if not states:
        reading = phase_rank_bind.same_reading
        monkeypatch.setattr(
            phase_rank_bind,
            "same_reading",
            lambda a, b: _DAC2A not in _datasets(tuple(b.sv_arc_facts or ())) and reading(a, b),
        )
        monkeypatch.setattr(
            house_shapes,
            "same_reading",
            lambda a, b: _DAC2A not in _datasets(tuple(b.sv_arc_facts or ())) and reading(a, b),
        )
    query = "grant equivalent ODA from France to Kenya"

    with caplog.at_level(logging.INFO):
        resolve_two_ended(
            query,
            ["France", "Kenya"],
            variable="grant equivalent ODA",
            recalled=tuple((sv, 0.9 - 0.05 * rank) for rank, sv in enumerate(recalled)),
            query_text=query,
            binder=_JevDouble() if binder == "jev" else _PickingBinder(),
        )

    (decision,) = _bind_decisions(caplog)
    (line,) = [
        json.loads(message.split(" ", 1)[1])
        for r in caplog.records
        if (message := r.getMessage()).startswith("house_dataset_seat ")
    ]
    assert [_datasets(svs) for svs in seat.elected] == [{elected}]
    assert decision["fired"] == ["amount_vs_ge", "default_dataset"][: 1 + states]
    assert (line["standing"] is not None) is states
    assert line["moved"] is states


class _Stalling(httpx.AsyncBaseTransport):
    """A transport that never answers: it stalls before the request's headers go out, or,
    `after_headers`, once the transport reports them sent through httpx's ``trace``
    extension, as httpcore does."""

    def __init__(self, *, after_headers: bool) -> None:
        self.after_headers = after_headers

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        trace = request.extensions.get("trace")
        if self.after_headers and trace is not None:
            await trace("http11.send_request_headers.started", {"request": request})
        await asyncio.sleep(30)
        raise AssertionError("the call's ceiling did not fire")


@pytest.mark.parametrize(
    ("after_headers", "usage"),
    [
        pytest.param(False, None, id="a-stall-before-the-headers"),
        pytest.param(True, {"uncounted_calls": 1}, id="a-stall-after-the-headers"),
    ],
)
def test_a_decision_call_counts_only_once_its_request_is_sent(
    monkeypatch: pytest.MonkeyPatch,
    search_settings,
    after_headers: bool,
    usage: dict[str, int] | None,
) -> None:
    """The decision call on "ODA from France to Kenya" stalls until its ceiling fires
    (`gemini_decision.CEILING_S`). A stall before the request's headers go out reached no
    API, so the part's usage counts nothing; one after them is one call that billed tokens
    nobody reported (`UNCOUNTED_CALLS`). Either way the CRS stays and the answer is
    degraded."""
    search_settings(move_decision_model="gemini-decision-1")
    real = httpx.AsyncClient

    def client(**kwargs) -> httpx.AsyncClient:
        return real(transport=_Stalling(after_headers=after_headers), **kwargs)

    monkeypatch.setattr(house_moves, "decide", gemini_decision.decide)
    monkeypatch.setattr(gemini_decision.httpx, "AsyncClient", client)
    monkeypatch.setattr(gemini_decision, "_CLIENTS", gemini_decision.LoopLocal())
    monkeypatch.setattr(gemini_decision, "CEILING_S", 0.05)

    result, _menu = resolve_two_ended(
        "ODA from France to Kenya",
        ["France", "Kenya"],
        variable="ODA",
        recalled=((CRS_SV, 0.9),),
        query_text="ODA from France to Kenya",
        binder=_PickingBinder(CRS_SV, others=1.0),
    )

    assert result.llm_usage == usage
    assert result.degraded is True


@pytest.mark.parametrize(
    ("query", "standing"),
    [
        pytest.param(
            "ODA from the United States to Kenya in debt relief", True, id="a-code-d-holds"
        ),
        pytest.param(
            "ODA from the United States to Kenya, imputed multilateral",
            False,
            id="a-code-d-does-not-hold",
        ),
    ],
)
def test_a_code_pinned_part_takes_the_house_step_like_any_other(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch, query: str, standing: bool
) -> None:
    """A code-pinned part (`ResolveState.code_pinned`) goes through the step after the
    election as any part does, and its bind runs no dataset policy. The CRS flows are
    elected and DAC2a, the recipient default, is derived and judged on the codes the part
    pins in DAC2a's own vocabulary (`_kept_beside`): debt relief, which DAC2a holds, lets it
    stand and take the election, and imputed multilateral ODA, which it does not hold,
    keeps the CRS with no shape standing."""
    monkeypatch.setattr(phase_rank_bind, "_pins_on_code", lambda state, admissible: True)

    with caplog.at_level(logging.INFO):
        resolve_two_ended(
            query,
            ["United States", "Kenya"],
            variable="ODA",
            recalled=((CRS_SV, 0.9),),
            query_text=query,
            binder=_PickingBinder(),
        )

    (line,) = [
        json.loads(message.split(" ", 1)[1])
        for r in caplog.records
        if (message := r.getMessage()).startswith("house_dataset_seat ")
    ]
    (decision,) = _bind_decisions(caplog)
    assert (line["standing"] is not None) is standing
    assert line["moved"] is standing
    assert decision["fired"] == (["default_dataset"] if standing else [])


@pytest.mark.parametrize("binder", ["gemini", "jev"])
def test_a_code_pinned_part_that_seats_no_menu_takes_the_house_rule(
    monkeypatch: pytest.MonkeyPatch, seat: SimpleNamespace, binder: str
) -> None:
    """A code-pinned part (`ResolveState.code_pinned`) that seats no menu takes the house
    rule as any part does (`house_shapes._house_shapes_without_election`): "ODA to
    Kenya excluding the CRS" recalls the CRS flows, which it excludes, and DAC1's donor
    totals, which publish no recipient, so DAC2a's shape is derived, joins them and
    answers."""
    monkeypatch.setattr(phase_rank_bind, "_pins_on_code", lambda state, admissible: True)
    query = "ODA to Kenya excluding the CRS"

    resolve_two_ended(
        query,
        ["Kenya"],
        variable="ODA",
        recalled=((CRS_SV, 0.9), (_DAC1_SV, 0.9)),
        query_text=query,
        source_scope=part_scope(excluded=[_CRS]),
        binder=_JevDouble() if binder == "jev" else _PickingBinder(),
    )

    assert len(seat.derived) == 1
    assert [_datasets(svs) for svs in seat.elected] == [{_DAC2A}]


@pytest.mark.parametrize("binder", ["gemini", "jev"])
@pytest.mark.parametrize(
    ("place", "dcid", "written"),
    [
        pytest.param("Kenya", _KEN, True, id="a-record-the-first-run-writes"),
        pytest.param("Sub-Saharan Africa", "SubSaharanAfrica", False, id="a-region"),
    ],
)
def test_a_part_run_again_starts_from_the_state_the_first_run_started_from(
    monkeypatch: pytest.MonkeyPatch, binder: str, place: str, dcid: str, written: bool
) -> None:
    """ "ODA to Kenya excluding the CRS" and "ODA to Sub-Saharan Africa excluding the CRS"
    seat no menu: each excludes the CRS flows it recalls, and DAC1's donor totals publish
    no recipient, so the phase runs again with DAC2a's derived shapes
    (`phase_rank_bind._phase_prune_and_rank`). The second run starts from the state the
    first started from (`_saved`): every field the snapshot copies reads as it did, but the
    recalled shapes, which gain the derived ones, and the usage, which counts both runs. A
    region record the first run writes on the part's scope selection in place, as a
    shape binding a recipient region does (`place_assignment._with_region_residuals`), is gone
    from the second."""
    # Each run's starting value of each field, and its repr for a value compared by
    # identity, which a copy changes. A set's repr follows its order, which a copy changes.
    starts: list[dict[str, tuple[object, str]]] = []
    real = phase_rank_bind._prune_and_rank
    unread = {*house_policy_step._SHARED_FIELDS, "timing", "shapes_found", "var_usage"}

    async def recorded(state, **kwargs):
        values = {
            f.name: copy.deepcopy(getattr(state, f.name, None))
            for f in dataclasses.fields(state)
            if f.name not in unread
        }
        starts.append({name: (value, repr(value)) for name, value in values.items()})
        result = await real(state, **kwargs)
        if written and len(starts) == 1:
            state.scope_selection.records["region"] = AxisRecord(
                axis="region", rule="region_residuals", active=_MEMBERS_ONLY, provenance="default"
            )
        return result

    monkeypatch.setattr(phase_rank_bind, "_prune_and_rank", recorded)
    query = f"ODA to {place} excluding the CRS"

    resolve_two_ended(
        query,
        [place],
        variable="ODA",
        recalled=((CRS_SV, 0.9), (_DAC1_SV, 0.9)),
        query_text=query,
        source_scope=part_scope(excluded=[_CRS]),
        binder=_JevDouble() if binder == "jev" else _PickingBinder(),
        places={} if place == "Kenya" else {place: dcid},
    )

    first, second = starts
    changed = {
        name: second[name][1]
        for name, (value, shown) in first.items()
        if value != second[name][0] and shown != second[name][1]
    }
    assert changed == {}


@pytest.mark.parametrize("binder", ["gemini", "jev"])
def test_a_second_run_that_seats_no_menu_counts_both_runs_usage(
    monkeypatch: pytest.MonkeyPatch, binder: str
) -> None:
    """ "ODA to Kenya excluding the CRS" seats no menu, so the phase runs again with DAC2a's
    derived shapes. Where the second run seats no menu either, the part refuses as the first
    run did (`phase_rank_bind._phase_prune_and_rank`), and the refusal's usage counts the
    calls of both runs. The second run is stubbed to spend 7 input tokens and seat
    nothing."""
    real = phase_rank_bind._prune_and_rank
    runs: list[dict | None] = []

    async def second_seats_nothing(state, **kwargs):
        result = await real(state, **kwargs)
        runs.append(state.var_usage)
        if len(runs) == 2:
            state.var_usage = sum_usage(state.var_usage, {"input_tokens": 7, "output_tokens": 0})
            state.capped_shapes = []
        return result

    monkeypatch.setattr(phase_rank_bind, "_prune_and_rank", second_seats_nothing)
    query = "ODA to Kenya excluding the CRS"

    result, _menu = resolve_two_ended(
        query,
        ["Kenya"],
        variable="ODA",
        recalled=((CRS_SV, 0.9), (_DAC1_SV, 0.9)),
        query_text=query,
        source_scope=part_scope(excluded=[_CRS]),
        binder=_JevDouble() if binder == "jev" else _PickingBinder(),
        binds=0,
    )

    assert len(runs) == 2
    assert result.status == "no_data"
    assert result.llm_usage == sum_usage(runs[1], {"input_tokens": 7, "output_tokens": 0})


@pytest.mark.parametrize("binder", ["gemini", "jev"])
def test_a_second_run_that_seats_no_menu_hands_on_its_lost_reads(
    monkeypatch: pytest.MonkeyPatch, binder: str
) -> None:
    """ "ODA to Kenya excluding the CRS" runs the phase again with DAC2a's derived shapes.
    Where the second run seats no menu and lost a read, the part refuses as the first run
    did, marked degraded, so no cache stores the refusal. The second run is stubbed to lose
    a read and seat nothing."""
    real = phase_rank_bind._prune_and_rank
    runs: list[int] = []

    async def second_loses_a_read(state, **kwargs):
        result = await real(state, **kwargs)
        runs.append(len(runs))
        if len(runs) == 2:
            note_degraded_read("menu availability")
            state.capped_shapes = []
        return result

    monkeypatch.setattr(phase_rank_bind, "_prune_and_rank", second_loses_a_read)
    query = "ODA to Kenya excluding the CRS"

    result, _menu = resolve_two_ended(
        query,
        ["Kenya"],
        variable="ODA",
        recalled=((CRS_SV, 0.9), (_DAC1_SV, 0.9)),
        query_text=query,
        source_scope=part_scope(excluded=[_CRS]),
        binder=_JevDouble() if binder == "jev" else _PickingBinder(),
        binds=0,
    )

    assert len(runs) == 2
    assert result.status == "no_data"
    assert result.degraded is True


def test_every_state_field_is_copied_or_shared() -> None:
    """Every field of `ResolveState` is one a snapshot copies whole
    (`house_policy_step._COPIED_FIELDS`), one it shares (`_SHARED_FIELDS`), or the timings,
    and none is two of these. A field added to the state fails here until it is
    classified, so a run that starts again never shares a field it should have copied."""
    copied, shared = house_policy_step._COPIED_FIELDS, house_policy_step._SHARED_FIELDS
    names = {f.name for f in dataclasses.fields(ResolveState)}

    assert copied | shared | {"timing"} == names
    assert not copied & shared
    assert "timing" not in copied | shared
