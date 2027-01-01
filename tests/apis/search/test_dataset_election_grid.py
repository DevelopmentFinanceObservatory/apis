"""Search's first resolve elects the dataset, the family and the pins, and every identity door
(mint, options, resubmit) must read them back from the identity it mints, whether or not the pins
are bound.

Datasets whose rows of a five-tuple have one property set form one family (`CodeIndex.family_of`).
On the shared five-tuple `_BROAD` (rank 0), `_DETAIL` (rank 1, alone has channels K1 and K2, pins
`flow`), `_DONORS` (rank 2, donor-only) and the opt-in `_BESIDE` are one family; the opt-in `_ALONE`
publishes a second five-tuple alone.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import itertools
import random
import sys
from collections.abc import Collection, Mapping, Sequence
from types import SimpleNamespace
from typing import cast

import pytest

from dfo_apis.datasets.identities.adapter import resolve_definition_members
from dfo_apis.datasets.wire.codes.materialise import RoleSignatureIncompatible
from dfo_apis.search.binding.bind import (
    _build_universal_bind_prompt,
    _UniversalBindOutput,
)
from dfo_apis.search.families.series.member_facts import IndexMemberFacts, MemberFacts
from dfo_apis.search.families.shape import (
    ShapeDraft,
    SlotKeyDraft,
    identity_shape_for,
    is_role_bearing,
    role_names_by_axis,
)
from dfo_apis.search.families.values.bound_values import (
    elected_role_class_shape,
    shape_member_facts,
)
from dfo_apis.search.families.values.measure_election import (
    PartNotServed,
    RoleKeys,
    SeriesRows,
    bound_source,
    bound_values_from_bindings,
    entity_role_keys,
    identity_dataset,
    identity_query,
    part_datasets,
    part_source,
    refuse_source_outside_family,
    shape_query,
    source_binding,
)
from dfo_apis.search.families.values.measure_families import (
    shape_datasets,
)
from dfo_apis.search.families.values.slot_drafts import (
    SlotBindingDraft,
)
from dfo_apis.search.families.values.walked_members import (
    bind_shared_values,
    canonical_pin_bindings,
    canonicalise_identity,
    index_member_rows,
    shape_invariants,
    stated_members,
)
from dfo_apis.search.models.request import (
    SourceMention,
)
from dfo_apis.search.models.response import (
    DefinitePart,
)
from dfo_apis.search.models.spec.coverage import (
    CoverageExact,
)
from dfo_apis.search.models.spec.options import (
    SlotOption,
    SlotOptions,
)
from dfo_apis.search.models.spec.spec import (
    NearestRealSpec,
    Spec,
)
from dfo_apis.search.models.spec.spec_id import build_spec_identity, mint_identity
from dfo_apis.search.models.spec.trace import (
    ResolvedQualifier,
)
from dfo_apis.search.models.terms.entity import (
    Entity,
    EntityRoleDirectional,
)
from dfo_apis.search.models.terms.grammar import (
    GraphRef,
    SlotKey,
    SlotValue,
    TimeWindow,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityBindingValue,
)
from dfo_apis.search.models.terms.vocab import (
    NO_DATA_RESOLUTION_ORDER,
)
from dfo_apis.search.reading.matches.qualifier_lookup import (
    normalize,
)
from dfo_apis.search.reading.matches.qualifier_match import (
    QualifierMatch,
    declared_measures_named,
)
from dfo_apis.search.reading.matches.quantity import quantity_requirement
from dfo_apis.search.reading.words.role_text import DoorRole
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient
from dfo_apis.search.retrieval.graph_reads.interpret import Recall
from dfo_apis.search.retrieval.materialise.results import (
    BoundValuesUnrealisable,
    Materialised,
    MemberConflict,
    NoDataDraft,
)
from dfo_apis.search.retrieval.materialise.role_resolve import (
    AdmittedPopulation,
    admit_population,
)
from dfo_apis.search.retrieval.plans import plan_kinds
from dfo_apis.search.retrieval.plans.facet_policy import NO_DECLARED_POLICIES
from dfo_apis.search.retrieval.plans.plan_kinds import PairPlan, plan_pairs
from dfo_apis.search.retrieval.plans.plan_series import PlanSeries, PlanYears
from dfo_apis.search.retrieval.units.departures import WarningKey, warning_key
from dfo_apis.search.runtime.degraded_reads import recording_degraded_reads
from dfo_apis.search.scope.sources import SourceReference, SourceScope
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.indexes.code_index.model import shared as shared_module
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.model.types import (
    CodeRow,
    CodeSystemDeclaration,
    DatasetDeclaration,
    DeclaredDefault,
    IndexStamp,
    MeasureAxis,
    MeasureIndex,
    StatVarRow,
)
from dfo_data_tools.indexes.code_index.views import members as members_module
from dfo_data_tools.indexes.code_index.views.members import (
    FamilyQuery,
    MemberQuery,
    canonical_identity,
    elected_pins,
    eligible_datasets,
    family_for_five_tuple,
    invariant_bindings,
    option_families,
)
from dfo_data_tools.indexes.entity_resolution.admission import Admission
from dfo_data_tools.indexes.entity_resolution.resolver import EntityResolver
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata, RoleNames
from dfo_data_tools.indexes.statvar_members.cache import MemberEnumerator
from dfo_data_tools.indexes.statvar_members.digest import member_digest
from dfo_data_tools.indexes.statvar_members.types import FiveTuple
from dfo_data_tools.materialise.facets.candidates import (
    ElectedDataset,
    PendingBreadth,
    bound_variable_breadth,
)
from dfo_data_tools.platform.vocabulary.roles import RoleAxis
from search.engine.app import _note_breadth_fallback
from search.engine.conjoin import _unbound_terms
from search.engine.options.population import options_population
from search.engine.region import phase_election as phase_election_module
from search.engine.region import phase_rank_bind as phase_rank_bind_module
from search.engine.region import related_read as related_read_module
from search.engine.region.alternate_guard import AlternateJudge, inadmissible_reason, query_pins
from search.engine.region.arcs import standard_bindings_from_arcs
from search.engine.region.candidates import walk_alternate
from search.engine.region.grounding import _ground_answer
from search.engine.region.option_coverage import (
    PickServed,
    RoleServedFilter,
    _maybe_enrich_slot_options,
    count_slot_options,
    option_axis_facts,
)
from search.engine.region.phase_election import (
    _install,
    _install_repaired,
    _phase_settle,
    _settle_repair,
    judge_coverage,
    settle_shape,
)
from search.engine.region.phase_rank_bind import (
    _dataset_candidates,
    _out_of_scope_records,
    _phase_prune_and_rank,
    _resolve_query_qualifiers,
    _stray_requirements,
    _undeclared_qualifiers,
    _unheld_bound_codes,
)
from search.engine.region.phase_shared import settle_unjudged_refusal
from search.engine.region.place_context import empty_place_context
from search.engine.region.place_roles import (
    PlaceAssignment,
    bind_place_roles,
    bound_after_election,
    lacks_query_axis,
    placed_roles,
)
from search.engine.region.related_read import start_answer_related_read
from search.engine.region.requirements import judge
from search.engine.region.result import RegionResult
from search.engine.region.state import (
    Requirement,
    ResolveState,
    ValueRule,
    code_requirement,
    shape_vocabulary,
    unapplied_departure,
    unjudged_requirement,
    with_requirement,
)
from search.engine.region.unrealisable import unbind_unrealisable
from search.engine.spec_build import build_slot, pair_slot_drafts, with_served_provenance
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets._member_bounds import mint_bounds
from tests.apis.search.support._binders import as_bound
from tests.apis.search.support._builders import place_sets, settled_place_roles
from tests.apis.search.support._described import describe_request
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot, patch_coverage
from tests.apis.search.support._harness import offline_resolve
from tests.apis.search.support._index_slots import read_text
from tests.apis.search.support._replies import NoCallLLM
from tests.apis.search.support._source_scopes import part_scope
from tests.data_tools.indexes.statvar_members.conftest import FakeMemberArcReader
from tests.data_tools.materialise.conftest import FakeGraphReader
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


BROAD = "provenance/BroadLedger"
_DETAIL = "provenance/DetailLedger"
_DONORS = "provenance/DonorLedger"
_ALONE = "provenance/AloneLedger"
_BESIDE = "provenance/BesideLedger"
_TOTALS = "provenance/TotalLedger"

_SHARED = ("TestFlow", "amount")
_OPT_IN_ONLY = ("TestFlow", "lineAmount")
SOLE = ("TestFlow", "grantAmount")
_MEASURED = ("TestFlow", "netAmount")
_DRILLED = ("TestFlow", "drillAmount")
_PINNED = ("TestFlow", "pinnedAmount")

_DONOR = ("financingProvider",)
_DONOR_RECIPIENT = ("financingProvider", "financingRecipient")

_PROPERTIES = ("basis", "channel", "flow", "netting", "sector")
_SOURCE_KEY = SlotKeyDraft(axis="source", property_dcid=None, label="data source")


def _row(
    dcid: str,
    constraints: dict[str, str],
    *provenances: str,
    roles: tuple[str, ...] = _DONOR_RECIPIENT,
    five_tuple: tuple[str, str] = _SHARED,
) -> StatVarRow:
    population_type, measured_property = five_tuple
    return StatVarRow(
        dcid=dcid,
        population_type=population_type,
        measured_property=measured_property,
        stat_type="measuredValue",
        measurement_qualifier=None,
        measurement_denominator=None,
        observation_properties=roles,
        constraint_properties=constraints,
        datasets=provenances,
    )


ROWS = (
    # K3 outside `_DETAIL` gives all four datasets one property set, so one family. `_BROAD`
    # declares `basis` G.
    _row("broad_a", {"basis": "G", "flow": "F1", "sector": "A"}, BROAD),
    _row("broad_b", {"basis": "G", "flow": "F2", "sector": "B"}, BROAD),
    _row("both_c", {"basis": "G", "channel": "K3", "flow": "F3", "sector": "C"}, BROAD, _DETAIL),
    # `_DETAIL` declares `flow`, which every row of it has at F3.
    _row("detail_d_k1", {"basis": "H", "channel": "K1", "flow": "F3", "sector": "D"}, _DETAIL),
    _row("detail_d_k2", {"basis": "H", "channel": "K2", "flow": "F3", "sector": "D"}, _DETAIL),
    # `_DONORS` declares the donor alone.
    _row("donors_a", {"basis": "G", "flow": "F1", "sector": "A"}, _DONORS, roles=_DONOR),
    _row(
        "donors_b",
        {"basis": "G", "channel": "K3", "flow": "F1", "sector": "B"},
        _DONORS,
        roles=_DONOR,
    ),
    # The opt-in `_BESIDE` alone has sector E.
    _row("beside_a", {"basis": "G", "flow": "F9", "sector": "A"}, _BESIDE),
    _row("beside_e", {"basis": "G", "channel": "K3", "flow": "F9", "sector": "E"}, _BESIDE),
    _row("alone_a", {"basis": "G", "sector": "A"}, _ALONE, five_tuple=_OPT_IN_ONLY),
    _row("alone_b", {"basis": "G", "sector": "B"}, _ALONE, five_tuple=_OPT_IN_ONLY),
    _row("sole_a", {"basis": "G", "sector": "A"}, BROAD, five_tuple=SOLE),
    _row("sole_b", {"basis": "G", "sector": "B"}, BROAD, five_tuple=SOLE),
    # `_BROAD` reports `netting` gross, the measure vote's preferred value, and `_DONORS` net.
    _row(
        "gross_a",
        {"basis": "G", "flow": "F1", "netting": "Gross", "sector": "A"},
        BROAD,
        five_tuple=_MEASURED,
    ),
    _row(
        "gross_b",
        {"basis": "G", "flow": "F2", "netting": "Gross", "sector": "B"},
        BROAD,
        five_tuple=_MEASURED,
    ),
    _row(
        "net_a",
        {"basis": "G", "flow": "F1", "netting": "Net", "sector": "A"},
        _DONORS,
        roles=_DONOR,
        five_tuple=_MEASURED,
    ),
    # `_TOTALS` has no `sector`, so its rows and `_BROAD`'s are separate families; both record the
    # channel K3 row.
    _row("total", {}, _TOTALS, roles=_DONOR, five_tuple=_DRILLED),
    _row("drill_a", {"basis": "G", "channel": "K1", "sector": "A"}, BROAD, five_tuple=_DRILLED),
    _row("drill_b", {"basis": "G", "channel": "K2", "sector": "B"}, BROAD, five_tuple=_DRILLED),
    _row(
        "shared_k3",
        {"basis": "G", "channel": "K3"},
        BROAD,
        _TOTALS,
        roles=_DONOR,
        five_tuple=_DRILLED,
    ),
    # `_BROAD` and `_DETAIL` each pin a different `flow` here.
    _row("pinned_f2_a", {"basis": "G", "flow": "F2", "sector": "A"}, BROAD, five_tuple=_PINNED),
    _row("pinned_f2_b", {"basis": "G", "flow": "F2", "sector": "B"}, BROAD, five_tuple=_PINNED),
    _row("pinned_f3_a", {"basis": "G", "flow": "F3", "sector": "A"}, _DETAIL, five_tuple=_PINNED),
    _row("pinned_f3_b", {"basis": "G", "flow": "F3", "sector": "B"}, _DETAIL, five_tuple=_PINNED),
)

_CODES = {"channel": ("K1", "K2", "K3"), "sector": ("A", "B", "C", "D", "E")}

_RANKS = {BROAD: 0, _DETAIL: 1, _DONORS: 2, _ALONE: 3, _BESIDE: 4, _TOTALS: 5}
_OPT_IN = frozenset({_ALONE, _BESIDE})


def _invariants(rows: tuple[StatVarRow, ...], provenance: str) -> dict[str, str]:
    held = [row.constraint_properties for row in rows if provenance in row.datasets]
    if not held:
        return {}
    return {
        prop: value
        for prop, value in held[0].items()
        if all(constraints.get(prop) == value for constraints in held)
    }


def fixture_index(
    *,
    ranks: Mapping[str, int] = _RANKS,
    opt_in: frozenset[str] = _OPT_IN,
    rows: tuple[StatVarRow, ...] = ROWS,
    codes: Mapping[str, tuple[str, ...]] = _CODES,
    parents: Mapping[str, str] | None = None,
    disjoint: bool = True,
    defaults: Mapping[str, DeclaredDefault] | None = None,
) -> CodeIndex:
    """A code with a parent is hierarchical; parent rows are apart from their children's when
    `disjoint`, else their totals.
    """
    parents = parents or {}
    defaults = defaults or {}
    return CodeIndex(
        stamp=IndexStamp(
            graph_endpoint="test",
            code_counts={},
            statvar_shape_counts={},
            content_hash="test",
        ),
        declarations=tuple(
            CodeSystemDeclaration(
                code_system=prop,
                hierarchical=any(code in parents for code in codes.get(prop, ())),
                disjoint_from_children=disjoint,
                summable=True,
                absent_reading="not_declared",
                plain_name=prop,
                defaults=(defaults[prop],) if prop in defaults else (),
            )
            for prop in _PROPERTIES
        ),
        codes=tuple(
            CodeRow(
                dcid=code,
                code_system=prop,
                code=code,
                label=code,
                synonyms=(),
                parent=parents.get(code),
            )
            for prop, system in codes.items()
            for code in system
        ),
        statvars=rows,
        datasets=tuple(
            DatasetDeclaration(
                id=provenance,
                label=provenance,
                description="A test table.",
                opt_in=provenance in opt_in,
                absent_observation="zero",
                account="provider",
                rank=rank,
                invariants=_invariants(rows, provenance),
            )
            for provenance, rank in ranks.items()
        ),
    )


def use_index(monkeypatch: pytest.MonkeyPatch, index: CodeIndex) -> None:
    packaged = shared_module.get_index
    for module in list(sys.modules.values()):
        if vars(module).get("get_index") is packaged:
            monkeypatch.setattr(module, "get_index", lambda: index)


@pytest.fixture
def index(monkeypatch: pytest.MonkeyPatch) -> CodeIndex:
    index = fixture_index()
    use_index(monkeypatch, index)
    return index


def _derived_shape(
    five_tuple: tuple[str, str],
    *,
    index_rows: tuple[StatVarRow, ...] = ROWS,
    family_of: str | None = None,
) -> ShapeDraft:
    """The slot keys and taxonomy of every row of one index family, plus a source slot."""
    population_type, measured_property = five_tuple
    families = fixture_index(rows=index_rows).families_by_five_tuple[
        FiveTuple(
            population_type=population_type,
            measured_property=measured_property,
            stat_type="measuredValue",
        )
    ]
    family = next((found for found in families if family_of in found.datasets), families[0])
    rows = [row for row in index_rows if row in family.rows]
    props = sorted({prop for row in rows for prop in row.constraint_properties})
    return ShapeDraft(
        shape_id="_".join(five_tuple),
        label=measured_property,
        pop_type_dcid=population_type,
        meas_prop_dcid=measured_property,
        stat_type_dcid="measuredValue",
        meas_qual_dcid=None,
        meas_denom_dcid=None,
        slot_keys=(
            *(SlotKeyDraft(axis="how", property_dcid=prop, label=prop) for prop in props),
            _SOURCE_KEY,
        ),
        slot_taxonomy={
            f"how:{prop}": list(
                dict.fromkeys(
                    row.constraint_properties[prop]
                    for row in rows
                    if prop in row.constraint_properties
                )
            )
            for prop in props
        },
        slot_taxonomy_index_sourced=True,
        sv_arc_facts_complete=False,
    )


_ENTITIES: dict[str, dict[str, list[str]]] = {
    "none": {},
    "donor": {"financingProvider": ["country/DEU"]},
    "donor-recipient": {
        "financingProvider": ["country/DEU"],
        "financingRecipient": ["country/KEN"],
    },
}
_AXES: dict[str, RoleAxis] = {"financingProvider": "origin", "financingRecipient": "destination"}


def _identity_entities(roles: str) -> list[Entity]:
    return [
        Entity(
            ref=GraphRef(ref=dcid, label=dcid),
            role=EntityRoleDirectional(role=GraphRef(ref=role, label=role), axis=_AXES[role]),
        )
        for role, dcids in _ENTITIES[roles].items()
        for dcid in dcids
    ]


@dataclasses.dataclass(frozen=True)
class Outcome:
    """What a first resolve settles for one part."""

    datasets: tuple[str, ...] | None
    withheld: Mapping[str, str] = dataclasses.field(default_factory=dict)
    elected: str | None = None
    members: Mapping[str, ElectedDataset | None] = dataclasses.field(default_factory=dict)
    identity: BaseIdentity | None = None
    spec_id: str | None = None
    shape: ShapeDraft | None = None
    bindings: tuple[SlotBindingDraft, ...] = ()
    pins: Mapping[str, str] = dataclasses.field(default_factory=dict)
    """The elected dataset's pins (`elected_pins`) on the identity's query."""


def first_resolve(
    five_tuple: tuple[str, str],
    source: str | None,
    roles: str,
    model: Mapping[str, str],
    *,
    window: TimeWindow | None = None,
    family_of: str | None = None,
    index_rows: tuple[StatVarRow, ...] = ROWS,
) -> Outcome:
    """Run the first resolve of one part, naming `source` or none, where the bind model binds
    `model`.
    """
    candidates = _dataset_candidates(
        [_derived_shape(five_tuple, index_rows=index_rows, family_of=family_of)], part_scope(source)
    )
    if not candidates:
        return Outcome(datasets=None)
    (shape,) = candidates
    taxonomy = shape.slot_taxonomy or {}
    for prop, value in model.items():
        assert value in taxonomy[f"how:{prop}"], f"the bind model is not offered {prop}={value}"

    drafted = [
        SlotBindingDraft(axis="how", property_dcid=prop, kind="value", value_dcids=[value])
        for prop, value in model.items()
    ]
    # As `_phase_settle` does.
    if shape.named_dataset is not None:
        drafted.append(source_binding(shape.named_dataset))
    return _minted(shape, drafted, roles, window=window)


def _minted(
    shape: ShapeDraft,
    drafted: list[SlotBindingDraft],
    roles: str,
    *,
    window: TimeWindow | None = None,
    open_axes: Collection[RoleAxis] = (),
    open_roles: Collection[RoleAxis] | None = None,
    served: Sequence[str] = (),
) -> Outcome:
    """The members are read under the shape's query, which equals the identity's when it binds no
    source.
    """
    bindings, _shared = bind_shared_values(shape, drafted)
    asked = entity_role_keys(_ENTITIES[roles], open_axes=open_axes)
    bindings = canonical_pin_bindings(shape, bindings, asked)
    role_keys = (
        asked if open_roles is None else entity_role_keys(_ENTITIES[roles], open_axes=open_roles)
    )
    query = shape_query(shape, bindings, role_keys.bound, open_role_keys=role_keys.open)
    facts, index_sourced = shape_member_facts(shape, query)
    assert index_sourced
    members = {dcid: fact.read_dataset() for dcid, fact in facts.items()}
    elected = {dataset.provenance for dataset in members.values() if dataset is not None}
    assert len(elected) <= 1

    slots = [
        build_slot(
            key,
            draft,
            [GraphRef(ref=value, label=value) for value in draft.value_dcids]
            if draft is not None
            else [],
            property_ref=GraphRef(ref=key.property_dcid, label=key.property_dcid)
            if key.property_dcid is not None
            else None,
        )
        for key, draft in pair_slot_drafts(shape.slot_keys, bindings)
    ]
    if served:
        slots = with_served_provenance(slots, served)
    spec_id, identity = build_spec_identity(
        identity_shape_for(
            pop_type_dcid=shape.pop_type_dcid,
            meas_prop_dcid=shape.meas_prop_dcid,
            stat_type_dcid=shape.stat_type_dcid,
            meas_qual_dcid=None,
            meas_denom_dcid=None,
        ),
        slots,
        identity_version="spec1",
        entities=_identity_entities(roles),
        requested_window=window,
        open_roles=sorted(role_keys.open),
    )
    if not served:
        assert identity_query(identity) == query
    return Outcome(
        datasets=shape.datasets,
        withheld=dict(shape_invariants(shape)),
        elected=next(iter(elected), None),
        members=members,
        identity=identity,
        spec_id=spec_id,
        shape=shape,
        bindings=tuple(bindings),
        pins=elected_pins(shared_module.get_index(), query),
    )


class _IndexRoles:
    def __init__(self, rows: Sequence[StatVarRow]) -> None:
        self._roles = {row.dcid: row.observation_properties for row in rows}

    def node_observation_properties_batch(self, dcids: list[str]) -> dict[str, tuple[str, ...]]:
        return {dcid: self._roles[dcid] for dcid in dcids}


def _admitted(
    outcome: Outcome, roles: str, rows: Sequence[StatVarRow]
) -> NoDataDraft | AdmittedPopulation:
    """What `role_resolve.admit_population` admits for the part `outcome` mints."""
    assert outcome.shape is not None and outcome.identity is not None
    entities = _ENTITIES[roles]
    query = identity_query(outcome.identity)
    return admit_population(
        outcome.shape,
        query=query,
        bound_values=bound_values_from_bindings(list(outcome.bindings)),
        names=role_names_by_axis(outcome.shape),
        subject_dcids=entities.get("financingRecipient", []),
        origin_dcids=entities.get("financingProvider", []),
        open_role_keys=sorted(query.open_role_keys),
        graph=cast(EngineGraphClient, _IndexRoles(rows)),
        deadline=None,
    )


def _mint(identity: BaseIdentity, index: CodeIndex) -> dict[str, ElectedDataset | None]:
    graph = FakeMintGraphReader(arcs={})
    resolved = resolve_definition_members(
        MemberQuery(identity.model_dump(mode="json", exclude_none=True)),
        spec_id="spec_test",
        graph=graph,
        enumerator=MemberEnumerator(),
        code_index=index,
        bounds=mint_bounds(),
    )
    assert sum(graph.calls.values()) == 0
    return {shape.stat_var.removeprefix("dcid:"): shape.dataset for shape in resolved.shapes}


def _bound_slots(identity: BaseIdentity) -> dict[str, str]:
    return {
        slot.property: slot.binding.ref
        for slot in identity.slots
        if isinstance(slot.binding, IdentityBindingValue)
    }


def _with_pins_bound(identity: BaseIdentity, pins: Mapping[str, str | None]) -> BaseIdentity:
    """A slot `pins` maps to `None` is left unbound."""
    document = identity.model_dump(mode="json", exclude_none=True)
    for slot in document["slots"]:
        if slot["property"] in pins:
            value = pins[slot["property"]]
            slot["binding"] = (
                {"state": "unbound"} if value is None else {"state": "value", "ref": value}
            )
    return mint_identity(document)[1]


def _assert_doors_agree(outcome: Outcome, index: CodeIndex) -> None:
    """An identity naming its dataset is posted with its invariants unbound; one naming none, with
    every pin bound.
    """
    identity = outcome.identity
    assert identity is not None
    query = identity_query(identity)
    named = query.source is not None
    invariants = index.datasets[outcome.elected].invariants
    pinned = _with_pins_bound(
        identity,
        dict.fromkeys(invariants) if named else dict(outcome.pins),
    )
    for posted in (identity, pinned):
        assert identity_dataset(posted) == outcome.elected
        assert _mint(posted, index) == outcome.members
        population = options_population(posted, FakeMemberArcReader(arcs={}))
        assert population.source == "index"
        assert dict(population.datasets) == outcome.members
        assert canonicalise_identity(posted) == (identity if named else posted)
        refuse_source_outside_family(posted, pointer="/input/identity/facets/provenance")
    assert invariant_bindings(index, query) == {}
    assert elected_pins(index, query) == outcome.pins


@dataclasses.dataclass(frozen=True)
class Expected:
    elected: str
    members: Mapping[str, tuple[str, ...]]
    pins: Mapping[str, str]


@dataclasses.dataclass(frozen=True)
class Scenario:
    five_tuple: tuple[str, str]
    source: str | None
    sector: str
    datasets: tuple[str, ...] | None
    withheld: Mapping[str, str]
    by_roles: Mapping[str, Expected]
    named_by_measure: str | None = None

    @property
    def names(self) -> str | None:
        return self.source or self.named_by_measure


_BROAD_PINS = {"basis": "G"}
_DONORS_PINS = {"basis": "G", "flow": "F1"}

# Keyed by (named, publishers, opt-in).
_SCENARIOS: dict[tuple[str, str, str], Scenario] = {
    ("unnamed", "two", "not-opt-in"): Scenario(
        five_tuple=_SHARED,
        source=None,
        sector="C",
        datasets=(BROAD, _DETAIL, _DONORS),
        withheld={},
        by_roles={
            # `_DONORS` has no sector C row, so neither role set places exactly and the rank picks
            # `_BROAD`.
            "donor": Expected(BROAD, {"both_c": (BROAD, _DETAIL)}, _BROAD_PINS),
            "donor-recipient": Expected(BROAD, {"both_c": (BROAD, _DETAIL)}, _BROAD_PINS),
        },
    ),
    ("unnamed", "two", "opt-in"): Scenario(
        five_tuple=_SHARED,
        source=None,
        sector="A",
        datasets=(BROAD, _DETAIL, _DONORS),
        withheld={},
        by_roles={
            "donor": Expected(_DONORS, {"donors_a": (_DONORS,)}, _DONORS_PINS),
            "donor-recipient": Expected(BROAD, {"broad_a": (BROAD,)}, _BROAD_PINS),
        },
    ),
    ("unnamed", "one", "not-opt-in"): Scenario(
        five_tuple=SOLE,
        source=None,
        sector="A",
        datasets=(BROAD,),
        withheld={},
        by_roles={
            "donor": Expected(BROAD, {"sole_a": (BROAD,)}, _BROAD_PINS),
            "donor-recipient": Expected(BROAD, {"sole_a": (BROAD,)}, _BROAD_PINS),
        },
    ),
    ("unnamed", "one", "opt-in"): Scenario(
        five_tuple=_OPT_IN_ONLY,
        source=None,
        sector="A",
        datasets=(_ALONE,),
        withheld=_BROAD_PINS,
        by_roles={
            "donor": Expected(_ALONE, {"alone_a": (_ALONE,)}, _BROAD_PINS),
            "donor-recipient": Expected(_ALONE, {"alone_a": (_ALONE,)}, _BROAD_PINS),
        },
        named_by_measure=_ALONE,
    ),
    ("named", "two", "not-opt-in"): Scenario(
        five_tuple=_SHARED,
        source=_DETAIL,
        sector="C",
        datasets=(_DETAIL,),
        withheld={"flow": "F3"},
        by_roles={
            "donor": Expected(_DETAIL, {"both_c": (BROAD, _DETAIL)}, {"flow": "F3"}),
            "donor-recipient": Expected(_DETAIL, {"both_c": (BROAD, _DETAIL)}, {"flow": "F3"}),
        },
    ),
    ("named", "two", "opt-in"): Scenario(
        five_tuple=_SHARED,
        source=_BESIDE,
        sector="A",
        datasets=(_BESIDE,),
        withheld={"basis": "G", "flow": "F9"},
        by_roles={
            "donor": Expected(_BESIDE, {"beside_a": (_BESIDE,)}, {"basis": "G", "flow": "F9"}),
            "donor-recipient": Expected(
                _BESIDE, {"beside_a": (_BESIDE,)}, {"basis": "G", "flow": "F9"}
            ),
        },
    ),
    ("named", "one", "not-opt-in"): Scenario(
        five_tuple=SOLE,
        source=BROAD,
        sector="A",
        datasets=(BROAD,),
        withheld=_BROAD_PINS,
        by_roles={
            "donor": Expected(BROAD, {"sole_a": (BROAD,)}, _BROAD_PINS),
            "donor-recipient": Expected(BROAD, {"sole_a": (BROAD,)}, _BROAD_PINS),
        },
    ),
    ("named", "one", "opt-in"): Scenario(
        five_tuple=_OPT_IN_ONLY,
        source=_ALONE,
        sector="A",
        datasets=(_ALONE,),
        withheld=_BROAD_PINS,
        by_roles={
            "donor": Expected(_ALONE, {"alone_a": (_ALONE,)}, _BROAD_PINS),
            "donor-recipient": Expected(_ALONE, {"alone_a": (_ALONE,)}, _BROAD_PINS),
        },
    ),
}


@dataclasses.dataclass(frozen=True)
class Cell:
    id: str
    scenario: Scenario
    roles: str
    model_binds_pins: bool

    @property
    def expected(self) -> Expected | None:
        return self.scenario.by_roles.get(self.roles)

    @property
    def model(self) -> dict[str, str]:
        pins = self.expected.pins if self.expected and self.model_binds_pins else {}
        return {"sector": self.scenario.sector, **pins}

    def resolve(self) -> Outcome:
        return first_resolve(
            self.scenario.five_tuple,
            self.scenario.source,
            self.roles,
            self.model,
        )


_CELLS = {
    cell.id: cell
    for (key, scenario), roles, pins in itertools.product(
        _SCENARIOS.items(), ("donor", "donor-recipient"), ("pins", "none")
    )
    for cell in [
        Cell(
            id="-".join((*key, roles, pins)),
            scenario=scenario,
            roles=roles,
            model_binds_pins=pins == "none",
        )
    ]
}


def _assert_cell(cell: Cell, outcome: Outcome) -> None:
    assert outcome.datasets == cell.scenario.datasets
    expected = cell.expected
    if expected is None:
        return
    assert outcome.withheld == cell.scenario.withheld
    assert outcome.elected == expected.elected
    assert outcome.members == {
        dcid: ElectedDataset(
            provenance=expected.elected,
            provenances=(expected.elected,),
            recorded_provenances=recorded,
        )
        for dcid, recorded in expected.members.items()
    }
    assert outcome.identity is not None
    assert outcome.pins == expected.pins
    bound = _bound_slots(outcome.identity)
    if cell.scenario.names is None:
        # A part that names no dataset keeps the pins the model bound.
        assert {prop: bound.get(prop) for prop in expected.pins} == {
            prop: cell.model.get(prop) for prop in expected.pins
        }
    else:
        # The identity names the dataset, so it binds every invariant of it.
        assert {prop: bound.get(prop) for prop in expected.pins} == expected.pins
    facets = outcome.identity.model_dump(mode="json", exclude_none=True).get("facets", {})
    # The identity binds the dataset only when the part or the elected shape names it.
    assert facets.get("provenance", {}).get("ref") == cell.scenario.names


@pytest.mark.parametrize("cell", _CELLS.values(), ids=_CELLS.keys())
def test_the_first_resolve_and_every_identity_door_elect_one_dataset(index, cell: Cell):
    """An unnamed part never answers from an opt-in dataset beside a default one. A donor-only
    question reads the donor-only dataset where it has the row.
    """
    outcome = cell.resolve()

    _assert_cell(cell, outcome)
    if outcome.identity is not None:
        _assert_doors_agree(outcome, index)


@pytest.mark.parametrize(
    "scenario_roles",
    [(key, roles) for key, scenario in _SCENARIOS.items() for roles in scenario.by_roles],
    ids=lambda pair: "-".join((*pair[0], pair[1])),
)
def test_the_identity_is_one_whether_or_not_the_model_binds_the_pins(index, scenario_roles):
    """Only a part that names no dataset mints two identities, by whether the model binds the pins."""
    key, roles = scenario_roles
    with_pins = _CELLS["-".join((*key, roles, "none"))].resolve()
    without = _CELLS["-".join((*key, roles, "pins"))].resolve()

    assert with_pins.members == without.members
    assert (with_pins.spec_id == without.spec_id) is (_SCENARIOS[key].names is not None)


def test_a_code_only_the_second_dataset_carries_elects_it_at_every_door(index):
    outcome = first_resolve(_SHARED, None, "donor-recipient", {"channel": "K1"})

    assert outcome.elected == _DETAIL
    assert outcome.members == {
        "detail_d_k1": ElectedDataset(
            provenance=_DETAIL, provenances=(_DETAIL,), recorded_provenances=(_DETAIL,)
        )
    }
    assert outcome.identity is not None
    assert _bound_slots(outcome.identity) == {"channel": "K1"}
    assert outcome.pins == {"flow": "F3"}
    _assert_doors_agree(outcome, index)


@pytest.mark.parametrize(
    ("named", "member_name", "refused"),
    [(_DONORS, None, True), (_DETAIL, None, False), (_DONORS, "K1 aid", True)],
    ids=[
        "named-table-without-the-code",
        "named-table-with-the-code",
        "named-table-without-the-code-whose-members-name-it",
    ],
)
def test_a_named_part_refuses_a_code_its_table_does_not_carry(index, named, member_name, refused):
    (shape,) = _dataset_candidates([_derived_shape(_SHARED)], part_scope(named))
    if member_name is not None:
        shape = dataclasses.replace(
            shape,
            sv_arc_facts={
                row.dcid: {"name": {"nodes": [{"value": member_name}]}}
                for row in index_member_rows(shape, index)
            },
        )
    measure_index = MeasureIndex(axes=(), values=(), partition_labels=())
    vocabulary = shape_vocabulary(shape)
    reading = read_text("K1 aid", index, measure_index, vocabularies=[vocabulary])
    spans = reading.everywhere.spans
    assert [row.code_system for span in spans for row in span.rows] == ["channel"]

    undeclared = _undeclared_qualifiers(
        "K1 aid",
        spans,
        [shape],
        {vocabulary: reading.by_vocabulary[vocabulary].spans},
        named=declared_measures_named("K1 aid"),
    )

    assert [record.text for record in undeclared] == (["K1"] if refused else [])


def test_a_part_excluding_a_dataset_answers_from_the_other_publishers(index):
    (unnamed,) = _dataset_candidates([_derived_shape(_SHARED)], None)
    first, *others = unnamed.datasets
    assert others

    (shape,) = _dataset_candidates(
        [_derived_shape(_SHARED)], part_scope(excluded=frozenset({first}))
    )

    assert shape.datasets == tuple(others)
    assert (
        _dataset_candidates(
            [_derived_shape(_SHARED)], part_scope(excluded=frozenset(unnamed.datasets))
        )
        == []
    )


# `_BROAD` and the opt-in `_BESIDE` alone publish this five-tuple, as one family.
_SLOTTED = ("TestFlow", "slotAmount")
_SLOTTED_ROWS = (
    *ROWS,
    _row("slotted_broad", {"basis": "G", "flow": "F1", "sector": "A"}, BROAD, five_tuple=_SLOTTED),
    _row(
        "slotted_beside",
        {"basis": "G", "flow": "F9", "sector": "A"},
        _BESIDE,
        five_tuple=_SLOTTED,
    ),
)

# Marks a source the words exclude.
_EXCLUDED = "excluded:"


def _excluded(provenance: str) -> str:
    return f"{_EXCLUDED}{provenance}"


def _worded_scope(*sources: str) -> SourceScope | None:
    """The scope of a part whose words name `sources` and exclude each `_excluded` one."""
    excluded = {
        source.removeprefix(_EXCLUDED) for source in sources if source.startswith(_EXCLUDED)
    }
    named = [source for source in sources if not source.startswith(_EXCLUDED)]
    if not sources:
        return None
    allowed = frozenset(named) if named else frozenset(get_index().datasets)
    mentions = [
        *(SourceMention(text=table, ref=table) for table in named),
        *(SourceMention(text=table, ref=table, polarity="exclude") for table in sorted(excluded)),
    ]
    return SourceScope(
        allowed=allowed - excluded,
        named=bool(named),
        mentions=tuple(mentions),
        references=tuple(
            SourceReference(ref=m.ref, label=m.ref, kind="provenance")
            for m in mentions
            if m.ref is not None
        ),
        expansions=tuple(frozenset({m.ref}) for m in mentions if m.ref is not None),
    )


def _worded_resolve(
    five_tuple: tuple[str, str],
    source: str,
    roles: str,
    model: Mapping[str, str],
    *,
    index_rows: tuple[StatVarRow, ...] = ROWS,
    admitted: tuple[QualifierMatch, ...] = (),
) -> Outcome | RegionResult:
    """Candidacy under the words' scope, then vetting; `admitted` are the codes the query text
    matches.
    """
    scope = _worded_scope(source)
    assert scope is not None
    derived = dataclasses.replace(
        _derived_shape(five_tuple, index_rows=index_rows),
        # Vetting reads the role keys the identity binds.
        declared_roles=_DONOR_RECIPIENT,
        optional_roles=frozenset({"financingRecipient"}),
    )
    candidates = _dataset_candidates([derived], scope)
    if not candidates:
        state = _repair_state(derived, _PLACES[roles], model)
        return state.no_data(
            "qualifier_not_bound", unbound_sources=_out_of_scope_records([derived], scope)
        )
    (shape,) = candidates
    state = _repair_state(shape, _PLACES[roles], model)
    state.capped_shapes = [shape]
    state.scope = scope
    state.query_qualifier_matches = {shape_vocabulary(shape): admitted}
    state.admitted_qualifiers = admitted
    result = asyncio.run(_phase_settle(as_bound(state)))
    if result is not None:
        return result
    return _minted(state.shape_draft, list(state.bind_result.bindings), roles)


def _described_spec(monkeypatch: pytest.MonkeyPatch, outcome: Outcome) -> Spec:
    assert outcome.identity is not None
    assert outcome.spec_id is not None
    patch_coverage(
        monkeypatch,
        [
            (dcid, served.provenance, _DCIDS["Germany"], _DCIDS["Kenya"], [2020, 2021])
            for dcid, served in outcome.members.items()
            if served is not None
        ],
        role_names=dict.fromkeys(
            outcome.members,
            RoleNames(donor="financingProvider", recipient="financingRecipient"),
        ),
        facet_metadata={
            served.provenance: FacetMetadata(provenance_id=served.provenance, unit="USD")
            for served in outcome.members.values()
            if served is not None
        },
    )
    nodes: dict[str, dict] = {
        place: {"label": place, "type": "Country"} for place in _DCIDS.values()
    }
    for row in ROWS:
        nodes[row.dcid] = {
            "label": row.dcid,
            "type": "StatisticalVariable",
            "arcs": {
                **recall_arcs(row),
                "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
                "observationProperties": {
                    "nodes": [{"dcid": prop} for prop in row.observation_properties]
                },
            },
        }
    response = offline_resolve(
        describe_request(outcome.identity),
        graph=FakeGraph(nodes=nodes, obs={}),
        materialise_graph=FakeGraphReader(
            arcs={
                row.dcid: {
                    "populationType": (row.population_type,),
                    "measuredProperty": (row.measured_property,),
                    "statType": (row.stat_type,),
                    "constraintProperties": tuple(row.constraint_properties),
                    **{prop: (value,) for prop, value in row.constraint_properties.items()},
                }
                for row in ROWS
            }
        ),
    )
    (part,) = response.parts
    assert isinstance(part, DefinitePart), part
    return part.spec


@pytest.mark.parametrize(
    ("source", "roles", "sector", "named"),
    [
        (_DETAIL, "donor-recipient", "C", _DETAIL),
        (_BESIDE, "donor-recipient", "A", _BESIDE),
        (_excluded(BROAD), "donor-recipient", "C", _DETAIL),
        (_excluded(_DONORS), "donor", "A", BROAD),
    ],
    ids=["named", "opt-in-named", "excluded-rank", "excluded-roles"],
)
def test_source_words_name_the_table_the_identity_binds(
    index, monkeypatch, source, roles, sector, named
):
    """Words naming or excluding a table name the one the election serves, so the identity equals
    that of a part naming it.
    """
    outcome = _worded_resolve(_SHARED, source, roles, {"sector": sector})

    assert isinstance(outcome, Outcome)
    assert outcome.elected == named
    assert outcome.datasets == (named,)
    assert outcome.identity is not None
    facets = outcome.identity.model_dump(mode="json", exclude_none=True)["facets"]
    assert facets["provenance"]["ref"] == named
    assert outcome.spec_id == first_resolve(_SHARED, named, roles, {"sector": sector}).spec_id
    described = _described_spec(monkeypatch, outcome)
    assert described.spec_id == outcome.spec_id
    assert identity_dataset(described.definition.identity) == named
    assert described.resolved.shape.member_digest == member_digest(outcome.members)
    _assert_doors_agree(outcome, index)


@pytest.mark.parametrize(
    ("source", "roles", "sector"),
    [
        (_excluded(_DETAIL), "donor-recipient", "A"),
        (_excluded(_BESIDE), "donor-recipient", "A"),
        (_excluded(_DONORS), "donor-recipient", "A"),
    ],
    ids=["excluded-not-serving", "excluded-opt-in", "excluded-other-roles"],
)
def test_an_exclusion_that_changes_no_election_leaves_the_part_unnamed(
    index, monkeypatch, source, roles, sector
):
    outcome = _worded_resolve(_SHARED, source, roles, {"sector": sector})
    plain = first_resolve(_SHARED, None, roles, {"sector": sector})

    assert isinstance(outcome, Outcome)
    assert outcome.elected == plain.elected == BROAD
    assert outcome.identity is not None
    assert identity_query(outcome.identity).source is None
    assert outcome.spec_id == plain.spec_id
    described = _described_spec(monkeypatch, outcome)
    assert described.spec_id == plain.spec_id
    assert described.resolved.shape.member_digest == member_digest(outcome.members)
    _assert_doors_agree(outcome, index)


@pytest.mark.parametrize("excluded", [True, False], ids=["excluded", "not-excluded"])
def test_an_alternate_under_an_exclusion_mints_the_identity_a_fresh_question_mints(index, excluded):
    """`_DETAIL` would serve `_SHARED` once `_BROAD` is excluded, but the alternate's representative
    binds sector A, which `_DETAIL` lacks.
    """
    roled = [
        dataclasses.replace(
            _derived_shape(five_tuple),
            declared_roles=_DONOR_RECIPIENT,
            optional_roles=frozenset({"financingRecipient"}),
        )
        for five_tuple in (_PINNED, _SHARED)
    ]
    scope = _worded_scope(_excluded(BROAD)) if excluded else None
    pinned, shared = _dataset_candidates(roled, scope)
    shared = dataclasses.replace(
        shared,
        sv_arc_facts={
            row.dcid: recall_arcs(row)
            for row in ROWS
            if (row.population_type, row.measured_property) == _SHARED
        },
    )
    state = _repair_state(pinned, _PLACES["donor-recipient"], {})
    state.capped_shapes = [pinned, shared]
    state.bind_result.also_plausible = [1]
    state.scope = scope
    assert asyncio.run(_phase_settle(as_bound(state))) is None
    alternate = state.capped_shapes[1]
    roles = bind_place_roles(state, alternate)
    assert isinstance(roles, PlaceAssignment)

    walked = walk_alternate(
        alternate,
        roles.role_keys,
        standard_bindings_from_arcs(shape=alternate, rep_sv_dcid="donors_a"),
        graph=cast(EngineGraphClient, None),
        scope=state.scope,
    )

    assert walked is not None
    model = {"basis": "G", "flow": "F1", "sector": "A"}
    outcome = _minted(walked.shape, list(walked.bindings), "donor-recipient")
    fresh = (
        _worded_resolve(_SHARED, _excluded(BROAD), "donor-recipient", model)
        if excluded
        else first_resolve(_SHARED, None, "donor-recipient", model)
    )
    assert isinstance(fresh, Outcome)
    assert walked.shape.named_dataset == (_DONORS if excluded else None)
    assert outcome.spec_id == fresh.spec_id


@pytest.mark.parametrize(
    ("source", "refused"),
    [(_excluded(BROAD), [[BROAD], [_BESIDE]]), (_BESIDE, None)],
    ids=["excluded-none-left", "opt-in-named"],
)
def test_words_that_leave_no_table_refuse_naming_the_excluded_and_opt_in_tables(
    monkeypatch, source, refused
):
    """`_BESIDE` is opt-in, so excluding `_BROAD` leaves an unnamed part no table."""
    use_index(monkeypatch, fixture_index(rows=_SLOTTED_ROWS))

    outcome = _worded_resolve(
        _SLOTTED, source, "donor-recipient", {"sector": "A"}, index_rows=_SLOTTED_ROWS
    )

    if refused is None:
        assert isinstance(outcome, Outcome)
        assert outcome.elected == _BESIDE
        assert outcome.members == {
            "slotted_beside": ElectedDataset(
                provenance=_BESIDE, provenances=(_BESIDE,), recorded_provenances=(_BESIDE,)
            )
        }
    else:
        assert isinstance(outcome, RegionResult)
        assert outcome.no_data_reason == "qualifier_not_bound"
        assert [
            [ref.ref for ref in record.named]
            for record in (*outcome.unbound_qualifiers, *outcome.unbound_sources)
        ] == refused


@pytest.mark.parametrize(
    ("source", "sector", "forced", "refused"),
    [
        (_DETAIL, "A", False, True),
        (_BESIDE, "B", False, True),
        (_DETAIL, "A", True, True),
        (_DETAIL, "D", False, False),
        (_DETAIL, "D", True, False),
    ],
    ids=[
        "named-without-the-code",
        "opt-in-named-without-the-code",
        "named-without-the-forced-code",
        "named-with-the-code",
        "named-with-the-forced-code",
    ],
)
def test_words_naming_a_table_refuse_a_bound_code_the_table_lacks(
    index, source, sector, forced, refused
):
    """A code the named table lacks refuses, whether the model drafts it or the query text forces it
    (`_force_qualifier_bindings`).
    """
    match = QualifierMatch(
        code_system="sector", code_dcid=sector, label=sector, source="code", matched_text=sector
    )
    outcome = _worded_resolve(
        _SHARED,
        source,
        "donor-recipient",
        {} if forced else {"sector": sector},
        admitted=(match,) if forced else (),
    )

    if refused:
        assert isinstance(outcome, RegionResult)
        assert outcome.no_data_reason == "qualifier_not_bound"
        assert [[ref.ref for ref in record.named] for record in outcome.unbound_qualifiers] == [
            [sector]
        ]
    else:
        assert isinstance(outcome, Outcome)
        assert outcome.elected == source


@pytest.mark.parametrize(
    ("source", "sector", "elected"),
    [
        (_excluded(BROAD), "A", _DONORS),
        (_excluded(BROAD), "C", _DETAIL),
        (_excluded(_DETAIL), "D", None),
    ],
    ids=["excluded-broad-sector-a", "excluded-broad-sector-c", "excluded-detail-sector-d"],
)
def test_an_exclusion_reads_a_forced_code_as_it_reads_a_drafted_one(index, source, sector, elected):
    match = QualifierMatch(
        code_system="sector", code_dcid=sector, label=sector, source="code", matched_text=sector
    )

    drafted = _worded_resolve(_SHARED, source, "donor-recipient", {"sector": sector})
    forced = _worded_resolve(_SHARED, source, "donor-recipient", {}, admitted=(match,))

    for outcome in (drafted, forced):
        if elected is None:
            assert isinstance(outcome, RegionResult)
            assert outcome.no_data_reason == "qualifier_not_bound"
            assert [[ref.ref for ref in record.named] for record in outcome.unbound_qualifiers] == [
                [sector]
            ]
        else:
            assert isinstance(outcome, Outcome)
            assert outcome.elected == elected
            assert outcome.shape is not None
            assert outcome.shape.named_dataset == elected
    if elected is not None:
        assert isinstance(drafted, Outcome)
        assert isinstance(forced, Outcome)
        assert forced.spec_id == drafted.spec_id


@pytest.mark.parametrize(
    ("excluded", "unheld"),
    [(frozenset(), []), (frozenset({_DETAIL}), [["D"]])],
    ids=["nothing-excluded", "excluded-detail"],
)
def test_the_code_check_reads_the_part_s_tables_less_the_excluded_ones(index, excluded, unheld):
    (shape,) = _dataset_candidates([_derived_shape(_SHARED)], part_scope(excluded=excluded))
    sector_d = SlotBindingDraft(axis="how", property_dcid="sector", kind="value", value_dcids=["D"])

    refused = _unheld_bound_codes([sector_d], shape)

    assert [[ref.ref for ref in record.named] for record in refused] == unheld


@pytest.mark.parametrize(
    ("named", "variable", "refused"),
    [
        (_DETAIL, "sector A aid", True),
        (_DETAIL, "B aid", True),
        (BROAD, "B aid", False),
        (BROAD, "D aid", True),
    ],
    ids=[
        "detail-sector-a",
        "detail-sector-only-broad-holds",
        "broad-own-sector",
        "broad-sector-only-detail-holds",
    ],
)
def test_a_named_part_refuses_a_code_only_another_table_holds_once_bound(
    index, monkeypatch, named, variable, refused
):
    """`sector` is on both tables' `_SHARED` shape, but no row of the named table has the code
    (`_unheld_bound_codes`).
    """
    state = _repair_state(_derived_shape(_SHARED), {}, {})
    state.variable = variable
    state.shapes_found = [_derived_shape(_SHARED)]
    state.scope = part_scope(named)
    monkeypatch.setattr(phase_rank_bind_module, "_record_shape_step", _no_record)
    monkeypatch.setattr(
        phase_election_module,
        "get_measure_index",
        lambda: MeasureIndex(axes=(), values=(), partition_labels=()),
    )
    sector = variable.split()[-2]

    assert asyncio.run(_phase_prune_and_rank(state)) is None
    unavailable = [
        [ref.ref for ref in record.named]
        for record in _resolve_query_qualifiers(
            dataclasses.replace(state, shape_draft=state.capped_shapes[0])
        )
        if record.evidence == "unavailable"
    ]
    vetted = asyncio.run(_phase_settle(as_bound(state)))

    assert unavailable == ([[sector]] if refused else [])
    if refused:
        assert vetted is not None
        assert vetted.no_data_reason == "qualifier_not_bound"
        assert [[ref.ref for ref in record.named] for record in vetted.unbound_qualifiers] == [
            [sector]
        ]
    else:
        assert vetted is None
        assert (
            _install(
                state,
                settle_shape(
                    state,
                    state.shape_draft,
                    state.bind_result.bindings,
                    lambda shape: placed_roles(state, shape),
                ),
            )
            is None
        )
        assert [b.value_dcids for b in state.bindings if b.property_dcid == "sector"] == [[sector]]


async def _no_record(_state: ResolveState) -> None:
    return None


def test_a_donor_only_question_reads_the_donor_only_dataset_though_it_ranks_last(index):
    outcome = first_resolve(_SHARED, None, "donor", {"sector": "A"})

    assert _RANKS[_DONORS] > _RANKS[BROAD]
    assert outcome.elected == _DONORS
    assert set(outcome.members) == {"donors_a"}
    _assert_doors_agree(outcome, index)


def test_the_election_reads_no_observation(index):
    outcome = first_resolve(
        _SHARED, None, "donor-recipient", {"sector": "C"}, window=TimeWindow(start_year=2030)
    )
    plain = first_resolve(_SHARED, None, "donor-recipient", {"sector": "C"})

    assert outcome.elected == plain.elected == BROAD
    assert outcome.members == plain.members
    assert outcome.spec_id != plain.spec_id
    _assert_doors_agree(outcome, index)


def _red_cells() -> set[str]:
    red = set()
    for cell_id, cell in _CELLS.items():
        try:
            _assert_cell(cell, cell.resolve())
        except AssertionError:
            red.add(cell_id)
    return red


def test_the_grid_is_green_on_the_fixture_index(index):
    assert _red_cells() == set()


def test_reversing_the_ranks_turns_the_rank_decided_cells_red(monkeypatch):
    use_index(monkeypatch, fixture_index(ranks={p: len(_RANKS) - r for p, r in _RANKS.items()}))

    red = _red_cells()

    assert {
        "unnamed-two-not-opt-in-donor-pins",
        "unnamed-two-not-opt-in-donor-none",
        "unnamed-two-not-opt-in-donor-recipient-pins",
        "unnamed-two-not-opt-in-donor-recipient-none",
    } <= red
    reversed_outcome = _CELLS["unnamed-two-not-opt-in-donor-recipient-pins"].resolve()
    assert reversed_outcome.elected == _DETAIL


def test_treating_every_dataset_as_not_opt_in_turns_the_unnamed_cells_red(monkeypatch):
    """`_BESIDE` would then serve, and `_ALONE`'s shape would name no dataset."""
    use_index(monkeypatch, fixture_index(opt_in=frozenset()))

    red = _red_cells()

    assert {
        cell_id
        for cell_id in _CELLS
        if cell_id.startswith("unnamed-") and _CELLS[cell_id].scenario.five_tuple != SOLE
    } <= red
    assert _CELLS["unnamed-one-opt-in-donor-pins"].resolve().datasets == (_ALONE,)


def test_dropping_the_exact_role_set_preference_turns_the_donor_only_cells_red(monkeypatch):
    use_index(monkeypatch, fixture_index())
    monkeypatch.setattr(members_module, "places_exactly", lambda facts, rows, role_keys: True)

    red = _red_cells()

    assert {"unnamed-two-opt-in-donor-pins", "unnamed-two-opt-in-donor-none"} <= red
    assert _CELLS["unnamed-two-opt-in-donor-pins"].resolve().elected == BROAD


_NETTING = MeasureAxis(axis="netting", kind="constraint", role="free", prefer=("Gross", "Net"))

# Each question's places with the axis the door read for each.
_PLACES: dict[str, dict[str, RoleAxis]] = {
    "none": {},
    "donor": {"Germany": "origin"},
    "donor-recipient": {"Germany": "origin", "Kenya": "destination"},
}
_DCIDS = {"Germany": "country/DEU", "Kenya": "country/KEN"}


def _flow_shape(
    five_tuple: tuple[str, str],
    *,
    roles: tuple[str, ...],
    index_rows: tuple[StatVarRow, ...] = ROWS,
    source: str | None = None,
    scope: SourceScope | None = None,
) -> ShapeDraft:
    """The recipient is optional."""
    (shape,) = _dataset_candidates(
        [_derived_shape(five_tuple, index_rows=index_rows)],
        scope if scope is not None else part_scope(source),
    )
    return dataclasses.replace(
        shape,
        declared_roles=roles,
        optional_roles=frozenset(roles) & {"financingRecipient"},
    )


def _repair_state(
    shape: ShapeDraft, places: Mapping[str, RoleAxis], model: Mapping[str, str]
) -> ResolveState:
    return ResolveState(
        identity_version="spec1",
        variable="aid",
        entities=list(places),
        date_request=None,
        detect_query="aid",
        role_query="aid from Germany to Kenya",
        pac=True,
        graph=cast(EngineGraphClient, None),
        resolver=cast(EntityResolver, None),
        admission=cast(Admission, None),
        llm=NoCallLLM(),
        sdmx=cast(EngineSdmxClient, None),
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
        rcl=Recall(
            candidates=[],
            resolutions={},
        ),
        place_sets=place_sets({name: _DCIDS[name] for name in places}),
        entity_roles={name: [DoorRole(axis=axis, span=name)] for name, axis in places.items()},
        bind_result=_UniversalBindOutput(
            chosen_shape_index=0,
            bindings=[
                SlotBindingDraft(axis="how", property_dcid=prop, kind="value", value_dcids=[value])
                for prop, value in model.items()
            ],
            also_plausible=None,
            ask=None,
        ),
        shape_draft=shape,
        capped_shapes=[shape],
        coverage=empty_coverage_snapshot(),
    )


def _repair(
    monkeypatch: pytest.MonkeyPatch,
    state: ResolveState,
    *axes: MeasureAxis,
    vetted: bool = True,
) -> list[SlotBindingDraft]:
    """`vetted=False` runs the repair stage alone, so vetting pins no dataset invariant."""
    monkeypatch.setattr(
        phase_election_module,
        "get_measure_index",
        lambda: MeasureIndex(axes=axes, values=(), partition_labels=()),
    )
    disposed: list[list[SlotBindingDraft]] = []

    def _dispositions(state: ResolveState) -> list:
        disposed.append(list(state.bindings))
        return []

    monkeypatch.setattr(phase_election_module, "_query_records", _dispositions)
    if vetted:
        settled = settle_shape(
            state,
            state.shape_draft,
            state.bind_result.bindings,
            lambda shape: placed_roles(state, shape),
        )
        assert _install(state, settled) is None
    else:
        repair = _settle_repair(
            state,
            state.shape_draft,
            state.bind_result.bindings,
            lambda shape: placed_roles(state, shape),
            admitted_qualifiers=state.admitted_qualifiers,
            menu_choices=state.menu_choices,
            engine_authored_properties=state.measure_elected_properties,
        )
        assert _install_repaired(state, repair) is None
    (bindings,) = disposed
    assert bindings == state.bindings
    return bindings


def _values(bindings: list[SlotBindingDraft]) -> dict[str, str]:
    return {
        binding.property_dcid: binding.value_dcids[0]
        for binding in bindings
        if binding.kind == "value" and binding.property_dcid is not None
    }


@pytest.mark.parametrize(
    ("places", "roles", "role_keys", "pins"),
    [
        ("donor", _DONOR_RECIPIENT, {"origin"}, _DONORS_PINS),
        ("donor-recipient", _DONOR_RECIPIENT, {"origin", "destination"}, _BROAD_PINS),
        # A donor-only shape refuses the recipient, and the flagged identity binds no entity.
        ("donor-recipient", _DONOR, "role_incompatible", _BROAD_PINS),
        # A role-bearing shape takes no default scope.
        ("none", _DONOR_RECIPIENT, set(), _BROAD_PINS),
    ],
    ids=["donor", "donor-recipient", "role-incompatible", "no-place"],
)
@pytest.mark.parametrize("model_binds_pins", [False, True], ids=["model-open", "model-pins"])
def test_the_repair_keeps_the_models_pins_before_the_qualifier_dispositions(
    index, monkeypatch, places, roles, role_keys, pins, model_binds_pins
):
    """`_DETAIL` has `basis` H and only `_DONORS` pins `flow`, so neither pin is shared by every
    dataset.
    """
    shape = _flow_shape(_SHARED, roles=roles)
    model = {"sector": "A", **(pins if model_binds_pins else {})}
    state = _repair_state(shape, _PLACES[places], model)
    bound = bind_place_roles(state, shape)
    if isinstance(role_keys, str):
        assert bound == role_keys
        role_keys = set()
    else:
        assert isinstance(bound, PlaceAssignment)
        assert bound.role_keys.bound == role_keys

    bindings = _repair(monkeypatch, state)

    assert _values(bindings) == {"sector": "A", **(pins if model_binds_pins else {})}
    query = shape_query(shape, bindings, role_keys)
    assert invariant_bindings(index, query) == {}
    assert elected_pins(index, query) == pins


def test_a_question_naming_no_place_elects_under_no_role_key_at_every_door(index):
    """With no entity every door reads no role key, so every row stays in the election."""
    outcome = first_resolve(_SHARED, None, "none", {"sector": "A"})

    assert outcome.identity is not None
    query = identity_query(outcome.identity)
    assert query.role_keys == frozenset()
    assert outcome.elected == BROAD
    assert outcome.members == {
        "broad_a": ElectedDataset(
            provenance=BROAD, provenances=(BROAD,), recorded_provenances=(BROAD,)
        )
    }
    assert _bound_slots(outcome.identity) == {"sector": "A"}
    assert outcome.pins == _BROAD_PINS
    families = option_families(index, query, "sector", ["A"])
    assert families is not None
    assert families["A"].provenance == BROAD
    assert [row.dcid for row in families["A"].rows] == ["broad_a"]
    _assert_doors_agree(outcome, index)


def test_unbinding_a_default_and_the_measure_partition_takes_back_what_they_stated(monkeypatch):
    """When no member has the default, the measure vote and the rest together, both give way
    (`unbind_unrealisable`) and take back what they stated.
    """
    default = DeclaredDefault(code="A", when_bound_under=(), when_open=True)
    use_index(monkeypatch, fixture_index(defaults={"sector": default}))
    shape = _flow_shape(_MEASURED, roles=_DONOR_RECIPIENT)
    state = _repair_state(shape, _PLACES["donor-recipient"], {})
    state.bind_result.bindings = [
        SlotBindingDraft(axis="how", property_dcid="sector", kind="unbound")
    ]
    state.dropped_qualifier_phrases = ["sector"]
    _repair(monkeypatch, state, _NETTING, vetted=False)
    assert (state.defaulted_properties, state.measure_elected_properties) == (
        {"sector"},
        {"netting"},
    )
    assert [w.code for w in state.warnings] == ["slot_defaulted"]
    assert state.slot_default_phrases == {"sector"}
    assert state.measure_elected_partition is not None

    unbind_unrealisable(
        state,
        BoundValuesUnrealisable(
            conflicts=(
                MemberConflict(properties=frozenset({"sector", "netting"}), fully_bound=True),
            )
        ),
    )

    assert _values(state.bindings) == {}
    assert (state.defaulted_properties, state.measure_elected_properties) == (set(), set())
    assert state.warnings == []
    assert state.slot_default_phrases == frozenset()
    assert (state.measure_elected_partition, state.measure_dropped_axes) == (None, ())


@pytest.mark.parametrize(
    ("drafted_by", "unbound", "refused_on"),
    [
        pytest.param("engine", {"sector"}, ["sector"], id="engine-written"),
        pytest.param("reply", {"flow"}, [], id="reply-claim"),
    ],
)
def test_only_a_sole_option_claim_of_the_bind_reply_is_refuted_by_a_conflict(
    index, monkeypatch, drafted_by, unbound, refused_on
):
    """A value the engine wrote claims nothing of every member, so the minimal set goes; the bind
    reply's sole-option claim, refuted by its conflict, goes first and silently.
    """
    shape = _flow_shape(_SHARED, roles=_DONOR_RECIPIENT)
    state = _repair_state(shape, _PLACES["donor-recipient"], {"sector": "A"})
    state.bindings = [
        *state.bind_result.bindings,
        SlotBindingDraft(
            axis="how",
            property_dcid="flow",
            kind="value",
            value_dcids=["F1"],
            evidence="sole_option",
            drafted_by=drafted_by,
        ),
    ]
    state.text_recognized_properties = frozenset({"sector"})
    state.variable = "sector A aid"
    state.graph = cast(EngineGraphClient, FakeGraph(nodes={}, obs={}, detect={}, resolve={}))

    unbind_unrealisable(
        state,
        BoundValuesUnrealisable(
            conflicts=(
                MemberConflict(properties=frozenset({"sector"}), fully_bound=True),
                MemberConflict(properties=frozenset({"sector", "flow"}), fully_bound=True),
            )
        ),
    )

    assert {"sector", "flow"} - _values(state.bindings).keys() == unbound
    assert state.text_recognized_properties == {"sector"} - unbound
    assert [r.term.slot for r in state.requirements] == refused_on


def test_the_measure_vote_reads_the_dataset_the_role_keys_elect(index, monkeypatch):
    """Electing by rank alone would force gross, which no `_DONORS` row has."""
    shape = _flow_shape(_MEASURED, roles=_DONOR_RECIPIENT)
    state = _repair_state(shape, _PLACES["donor"], {"sector": "A"})

    bindings = _repair(monkeypatch, state, _NETTING, vetted=False)

    assert _values(bindings) == {"sector": "A", "netting": "Net"}
    assert state.measure_elected_partition is not None
    assert dict(state.measure_elected_partition.values) == {"netting": "Net"}
    query = shape_query(shape, bindings, {"origin"})
    family = family_for_five_tuple(index, query)
    assert family.provenance == _DONORS
    assert [row.dcid for row in family.rows] == ["net_a"]


def test_the_answer_reads_the_measure_partition_of_the_dataset_the_role_keys_elect(
    index, monkeypatch
):
    """The measure partition is read under the identity's role keys; by rank alone the answer would
    have none.
    """
    shape = _flow_shape(_MEASURED, roles=_DONOR_RECIPIENT)
    state = _repair_state(shape, _PLACES["donor"], {"sector": "A"})
    bindings = _repair(monkeypatch, state, _NETTING)
    assignment = bind_place_roles(state, shape)
    assert isinstance(assignment, PlaceAssignment)
    roles = settled_place_roles(shape, assignment)
    query = shape_query(shape, bindings, assignment.role_keys.bound)
    assert query.role_keys == {"origin"}
    state.shape_draft = elected_role_class_shape(shape, query).value
    state.place = dataclasses.replace(empty_place_context(), roles=roles)
    served, _ = shape_member_facts(state.shape_draft, query)
    monkeypatch.setattr(related_read_module, "start_related_read", lambda *_a, **_k: None)
    monkeypatch.setattr(
        related_read_module,
        "get_measure_index",
        lambda: MeasureIndex(axes=(_NETTING,), values=(), partition_labels=()),
    )

    start_answer_related_read(
        state, cast(Materialised, SimpleNamespace(member_facts=served, sv_dcids=list(served)))
    )

    partition, _siblings = state.measure_family
    assert partition is not None
    assert dict(partition.values) == {"netting": "Net"}
    assert partition.members == ("net_a",)


_DONOR_PLACE = "country/DEU"

# Each `_DRILLED` member's facets at the donor, by points.
_DRILLED_POINTS = {
    "drill_a": {BROAD: 2, _TOTALS: 9},
    "drill_b": {BROAD: 4, _TOTALS: 8},
    "shared_k3": {BROAD: 3, _TOTALS: 7},
    "total": {_TOTALS: 5},
}


def recall_arcs(row: StatVarRow) -> dict[str, dict[str, list[dict[str, str]]]]:
    return {
        "populationType": {"nodes": [{"dcid": row.population_type}]},
        "measuredProperty": {"nodes": [{"dcid": row.measured_property}]},
        "statType": {"nodes": [{"dcid": row.stat_type}]},
        "constraintProperties": {"nodes": [{"dcid": prop} for prop in row.constraint_properties]},
        **{prop: {"nodes": [{"dcid": value}]} for prop, value in row.constraint_properties.items()},
    }


class _Labels:
    def node_labels_batch(self, dcids: list[str]) -> dict[str, str]:
        return {}

    def node_types_batch(self, dcids: list[str]) -> dict[str, tuple[str, ...]]:
        return {}


def _menus(outcome: Outcome) -> dict[str, set[str]]:
    assert outcome.shape is not None
    grounded = _ground_answer(
        outcome.shape,
        list(outcome.bindings),
        sorted(outcome.members),
        {_DONOR_PLACE: "origin"},
        cast(EngineGraphClient, _Labels()),
        open_axes=frozenset(),
    )
    slot_options = grounded[7]
    return {
        cast(GraphRef, menu.key.property).ref: {
            cast(GraphRef, option.value.ref).ref for option in menu.options
        }
        for menu in slot_options
    }


def test_a_bound_invariant_scopes_its_slot_menu_around_its_value(monkeypatch):
    """`flow` is hierarchical here, so the menu is the one scoped around F3
    (`level_scoped_options`).
    """
    index = fixture_index(
        codes={**_CODES, "flow": ("F", "F2", "F3")}, parents={"F2": "F", "F3": "F"}
    )
    use_index(monkeypatch, index)
    outcome = first_resolve(_PINNED, _DETAIL, "donor", {})
    assert outcome.identity is not None
    assert _bound_slots(outcome.identity)["flow"] == "F3"
    assert outcome.pins["flow"] == "F3"

    menus = _menus(outcome)

    scoped = {option.dcid for option in index.level_scoped_options("flow", "F3")}
    assert menus["flow"] == scoped
    assert scoped != {option.dcid for option in index.level_scoped_options("flow", None)}


def _option_points(
    outcome: Outcome,
    *,
    rows: tuple[StatVarRow, ...] = ROWS,
    points: Mapping[str, Mapping[str, int]] = _DRILLED_POINTS,
) -> dict[tuple[str, str], int]:
    """Each option's points at the donor, as the trailing coverage probe states them."""
    from dfo_data_tools.datacommons.graph.wire.facets import Facet as MaterialiseFacet

    assert outcome.shape is not None
    shape = dataclasses.replace(
        outcome.shape,
        sv_arc_facts={
            row.dcid: recall_arcs(row) for row in rows if row.measured_property == "drillAmount"
        },
    )
    reader = FakeGraphReader(
        facets={
            (sv, _DONOR_PLACE): [
                MaterialiseFacet(
                    facet_id=f"{sv}-{provenance}",
                    provenance_id=provenance,
                    measurement_method=None,
                    unit=None,
                    obs_count=points,
                    earliest_date="2020",
                    latest_date="2021",
                )
                for provenance, points in by_provenance.items()
            ]
            for sv, by_provenance in points.items()
        }
    )
    enriched, warning = _maybe_enrich_slot_options(
        shape,
        list(outcome.bindings),
        [
            SlotOptions(
                key=SlotKey(axis="how", property=GraphRef(ref=prop, label=prop), label=prop),
                options=[
                    SlotOption(
                        value=SlotValue(ref=GraphRef(ref=code, label=code), value_kind="enum_value")
                    )
                    for code in codes
                ],
                truncated=False,
                source="observed",
            )
            for prop, codes in _CODES.items()
        ],
        identity_version="spec1",
        entities=_ENTITIES["donor"],
        date_request=None,
        materialise_graph=reader,
        place_dcids=[_DONOR_PLACE],
        include_option_coverage=True,
        facets_pinned=False,
        open_axes=frozenset(),
        graph=FakeGraph(),
    )
    assert warning is None
    return {
        (cast(GraphRef, menu.key.property).ref, cast(GraphRef, option.value.ref).ref): (
            option.coverage.observation_count
        )
        for menu in enriched
        for option in menu.options
        if isinstance(option.coverage, CoverageExact)
    }


def test_a_donor_total_and_its_breakdowns_are_two_families(index):
    total = first_resolve(_DRILLED, None, "donor", {}, family_of=_TOTALS)

    assert total.elected == _TOTALS
    assert set(total.members) == {"total", "shared_k3"}
    assert _menus(total) == {"channel": set(_CODES["channel"])}

    breakdowns = first_resolve(_DRILLED, None, "donor", {}, family_of=BROAD)

    assert breakdowns.elected == BROAD
    assert "shared_k3" in breakdowns.members
    assert _menus(breakdowns) == {
        "channel": set(_CODES["channel"]),
        "sector": set(_CODES["sector"]),
    }


def test_a_named_donor_total_offers_no_menu_its_table_does_not_carry(index):
    outcome = first_resolve(_DRILLED, _TOTALS, "donor", {}, family_of=_TOTALS)

    assert outcome.elected == _TOTALS
    assert _menus(outcome) == {"channel": set(_CODES["channel"])}
    assert first_resolve(_DRILLED, _TOTALS, "donor", {}, family_of=BROAD).datasets is None


# A `_TOTALS` donor row of channel K1, beside `_BROAD`'s `drill_a`.
_TOTALS_K1 = _row("totals_k1", {"channel": "K1"}, _TOTALS, roles=_DONOR, five_tuple=_DRILLED)


@pytest.mark.parametrize(
    "extra",
    [(), (_TOTALS_K1,)],
    ids=["broad-serves-k1", "totals-records-k1-in-its-own-family"],
)
def test_each_option_counts_the_facets_of_the_table_its_election_serves(monkeypatch, extra):
    """A `_TOTALS` row of K1 belongs to another family, so the K1 option still elects `_BROAD`."""
    rows = (*ROWS, *extra)
    use_index(monkeypatch, fixture_index(rows=rows))
    outcome = first_resolve(_DRILLED, None, "donor", {}, family_of=BROAD)

    assert _option_points(
        outcome, rows=rows, points={**_DRILLED_POINTS, "totals_k1": {_TOTALS: 1}}
    ) == {
        ("channel", "K1"): 2,
        ("channel", "K2"): 4,
        ("channel", "K3"): 3,
        ("sector", "A"): 2,
        ("sector", "B"): 4,
    }


@pytest.mark.parametrize(
    ("prop", "value", "members"),
    [
        ("sector", "A", {"drill_a": (BROAD,)}),
        ("sector", "B", {"drill_b": (BROAD,)}),
        ("channel", "K1", {"drill_a": (BROAD,)}),
        ("channel", "K3", {"shared_k3": (BROAD, _TOTALS)}),
    ],
)
def test_resubmitting_a_picked_option_elects_the_table_its_coverage_read(
    index, prop, value, members
):
    total = first_resolve(_DRILLED, None, "donor", {})
    families = option_families(
        index, identity_query(cast(BaseIdentity, total.identity)), prop, [value]
    )

    picked = first_resolve(_DRILLED, None, "donor", {prop: value})

    assert families is not None
    assert families[value].provenance == picked.elected == BROAD
    assert picked.members == {
        dcid: ElectedDataset(provenance=BROAD, provenances=(BROAD,), recorded_provenances=recorded)
        for dcid, recorded in members.items()
    }
    assert {row.dcid: row.datasets for row in families[value].rows} == members
    _assert_doors_agree(picked, index)


def test_option_families_share_a_memo_across_the_slot_s_own_binding_alone(index):
    """`option_families` memoises per query less the slot's binding, and per role keys."""
    query = identity_query(
        cast(BaseIdentity, first_resolve(_SHARED, None, "donor-recipient", {}).identity)
    )
    donor = dataclasses.replace(query, role_keys=frozenset({"origin"}))
    picked = dataclasses.replace(query, slots={**query.slots, "sector": ("value", "B")})

    families = {
        name: option_families(index, family_query, "sector", ["A"])
        for name, family_query in (("open", query), ("donor", donor), ("picked", picked))
    }

    assert {name: found and found["A"].provenance for name, found in families.items()} == {
        "open": BROAD,
        "donor": _DONORS,
        "picked": BROAD,
    }
    assert families["picked"] is not None and families["open"] is not None
    assert families["picked"]["A"] is families["open"]["A"]


def test_an_option_another_table_serves_under_another_pinned_value_elects_that_table(index):
    """Sector D is `_DETAIL`'s alone, under `basis` H, and the answer leaves `basis` unbound."""
    answer = first_resolve(_SHARED, None, "donor-recipient", {})
    assert answer.identity is not None
    families = option_families(index, identity_query(answer.identity), "sector", ["D"])
    document = answer.identity.model_dump(mode="json", exclude_none=True)
    for slot in document["slots"]:
        if slot["property"] == "sector":
            slot["binding"] = {"state": "value", "ref": "D"}
    described = canonicalise_identity(mint_identity(document)[1])

    fresh = first_resolve(_SHARED, None, "donor-recipient", {"sector": "D"})

    assert answer.elected == BROAD
    assert families is not None
    assert families["D"].provenance == identity_dataset(described) == fresh.elected == _DETAIL
    assert [row.dcid for row in families["D"].rows] == sorted(fresh.members)
    assert described == fresh.identity
    _assert_doors_agree(fresh, index)


# Neither role set has the other, so `_BROAD`'s election of sector A ties: flow F1 elects `_BROAD`
# and sector A elects `_DETAIL`.
_COLLIDE = ("TestFlow", "collideAmount")
_COLLIDE_ROWS = (
    _row(
        "collide_shared",
        {"flow": "F1", "sector": "A"},
        BROAD,
        _DETAIL,
        roles=_DONOR,
        five_tuple=_COLLIDE,
    ),
    _row(
        "collide_broad",
        {"sector": "A"},
        BROAD,
        roles=("creditor", "financingRecipient"),
        five_tuple=_COLLIDE,
    ),
)
# The rows each dataset's facets have of any series.
_DATASET_ROWS = {BROAD: 1, _DETAIL: 2}


@dataclasses.dataclass(frozen=True)
class _DatasetRowsFilter:
    probe_entities: Mapping[str, list[str]] = dataclasses.field(
        default_factory=lambda: {"financingProvider": [_DONOR_PLACE]}
    )
    open_axes: frozenset[RoleAxis] = frozenset()

    def served_picks(
        self, member_facts: Mapping[str, MemberFacts], picks: Sequence[Sequence[str]]
    ) -> list[PickServed]:
        served = {
            sv: {
                (sv, _DONOR_PLACE): SeriesRows(
                    rows=_DATASET_ROWS[cast(ElectedDataset, facts.read_dataset()).provenance],
                    exact=True,
                )
            }
            for sv, facts in member_facts.items()
        }
        return [
            PickServed({k: r for sv in svs for k, r in served[sv].items()}, None) for svs in picks
        ]


def test_each_pick_counts_the_facets_of_its_own_election_where_picks_share_a_row(monkeypatch):
    """Both picks read `collide_shared`, from different datasets."""
    use_index(monkeypatch, fixture_index(rows=_COLLIDE_ROWS, ranks={BROAD: 0, _DETAIL: 1}))
    shape = dataclasses.replace(
        _derived_shape(_COLLIDE, index_rows=_COLLIDE_ROWS), declared_roles=_DONOR
    )

    facts = option_axis_facts(
        shape,
        [],
        menus={"flow": ["F1"], "sector": ["A"]},
        plan=PairPlan(
            share_latest_year=False, members=(), years=None, declared=NO_DECLARED_POLICIES
        ),
        member_facts={},
        served_members=(),
        served_filter=cast(RoleServedFilter, _DatasetRowsFilter()),
        facets_pinned=False,
    )

    assert {
        (fact.property, value): fact.rows(value).rows for fact in facts for value in fact.served
    } == {
        ("flow", "F1"): _DATASET_ROWS[BROAD],
        ("sector", "A"): _DATASET_ROWS[_DETAIL],
    }


_SUBJECT = ("observationAbout",)
_PLACE_AMOUNT = ("TestFlow", "placeAmount")
_PLACE_ROWS = (
    _row("place_a", {"sector": "A"}, BROAD, roles=_SUBJECT, five_tuple=_PLACE_AMOUNT),
    _row("place_b", {"sector": "B"}, BROAD, roles=_SUBJECT, five_tuple=_PLACE_AMOUNT),
)
# Only `_DETAIL` has sector D.
_PLACE_D = _row("place_d", {"sector": "D"}, _DETAIL, roles=_SUBJECT, five_tuple=_PLACE_AMOUNT)


def _place_plan(years: PlanYears, *, unit_b: str = "USD") -> PairPlan:
    """Sector A has 2016 to 2023 in dollars, sector B 2016 to 2020 in `unit_b`."""
    return plan_pairs(
        [
            PlanSeries(
                stat_var=sv,
                role_tuple=(("observationAbout", "geoId/1"),),
                candidates=(
                    Facet(
                        facet_id=unit,
                        provenance_id=BROAD,
                        obs_count=int(last) - 2015,
                        earliest_date="2016",
                        latest_date=last,
                        dates=tuple(str(year) for year in range(2016, int(last) + 1)),
                        measurement_method=None,
                        unit=unit,
                    ),
                ),
            )
            for sv, last, unit in (("place_a", "2023", "USD"), ("place_b", "2020", unit_b))
        ],
        share_latest_year=False,
        members=["place_a", "place_b"],
        years=years,
        places=["geoId/1"],
        declared=NO_DECLARED_POLICIES,
    )


@pytest.mark.parametrize(
    ("extra", "counted"),
    [((), {"A": 8, "B": 5, "D": 0}), ((_PLACE_D,), None)],
    ids=["one-publisher", "two-publishers"],
)
def test_a_subject_place_menu_is_counted_from_the_plan_only_when_one_dataset_can_serve_it(
    monkeypatch, extra, counted
):
    """A plan does not have the series of a dataset a pick would elect, so the menu is left to the
    probe.
    """
    rows = (*_PLACE_ROWS, *extra)
    use_index(monkeypatch, fixture_index(rows=rows, ranks={BROAD: 0, _DETAIL: 1}))
    facts = option_axis_facts(
        _derived_shape(_PLACE_AMOUNT, index_rows=rows),
        [],
        menus={"sector": ["A", "B", "D"]},
        plan=_place_plan(None),
        member_facts={row.dcid: IndexMemberFacts(row=row, dataset=BROAD) for row in _PLACE_ROWS},
        served_members=(),
        served_filter=None,
        facets_pinned=False,
    )

    counts = {value: facts[0].rows(value).rows for value in ("A", "B", "D")} if facts else None
    assert counts == counted


@pytest.mark.parametrize(
    ("years", "rows"),
    [
        pytest.param("latest", {"A": 1, "B": 1}, id="latest"),
        pytest.param(None, {"A": 8, "B": 5}, id="every-year"),
        pytest.param(TimeWindow(start_year=2019, end_year=2023), {"A": 5, "B": 2}, id="window"),
    ],
)
@pytest.mark.parametrize("unit_b", ["USD", "EUR"])
def test_a_place_menu_counts_each_pick_from_its_own_read(monkeypatch, years, rows, unit_b):
    """A pick of B reads B alone, in its unit and latest year."""
    use_index(monkeypatch, fixture_index(rows=_PLACE_ROWS, ranks={BROAD: 0}))
    plan = _place_plan(years, unit_b=unit_b)
    alone = years == "latest" or unit_b == "EUR"
    assert [s.stat_var for s in plan.served] == ["place_a", "place_b"][: 1 if alone else 2]
    monkeypatch.setattr(plan_kinds, "series_probes", _refuse_read)

    [fact] = option_axis_facts(
        _derived_shape(_PLACE_AMOUNT, index_rows=_PLACE_ROWS),
        [],
        menus={"sector": ["A", "B"]},
        plan=plan,
        member_facts={row.dcid: IndexMemberFacts(row=row, dataset=BROAD) for row in _PLACE_ROWS},
        served_members=["place_a"],
        served_filter=None,
        facets_pinned=False,
    )

    assert {value: fact.rows(value).rows for value in ("A", "B")} == rows
    assert fact.elected == ({"A": "2023", "B": "2020"} if years == "latest" else {})


@pytest.mark.parametrize("read_before", [False, True], ids=["unread", "already-read"])
@pytest.mark.parametrize(
    ("years", "rows"),
    [
        pytest.param("latest", {"A": 1, "B": 1}, id="latest"),
        pytest.param(None, {"A": 8, "B": 5}, id="every-year"),
        pytest.param(TimeWindow(start_year=2019, end_year=2023), {"A": 5, "B": 2}, id="window"),
    ],
)
def test_a_place_option_whose_facets_tie_is_listed_uncounted_with_no_read(
    monkeypatch, years, rows, read_before
):
    """Only the variable's profile settles a tie between units, and counting reads no profile."""
    use_index(monkeypatch, fixture_index(rows=_PLACE_ROWS, ranks={BROAD: 0}))
    plan = _place_plan(years)
    [b] = [s for s in plan.series if s.stat_var == "place_b"]
    euros = dataclasses.replace(b.candidates[0], facet_id="EUR", unit="EUR")
    reads: list[str] = []

    def reader(stat_vars, *, deadline):
        assert read_before, "a count read a variable's profile"
        reads.extend(stat_vars)
        return {sv: {"USD": 190, "EUR": 20} for sv in stat_vars}

    with (
        recording_degraded_reads() as degraded,
        bound_variable_breadth(reader, refuse_unread=False, on_fallback=_note_breadth_fallback),
    ):
        plan = plan_pairs(
            [
                dataclasses.replace(s, candidates=(*s.candidates, euros)) if s is b else s
                for s in plan.series
            ],
            share_latest_year=False,
            members=plan.members,
            years=years,
            places=plan.places,
            declared=NO_DECLARED_POLICIES,
        )
        assert not reads
        if read_before:
            breadth = plan.probes["place_b"].variable_breadth
            assert isinstance(breadth, PendingBreadth)
            breadth.resolve()
        facts = option_axis_facts(
            _derived_shape(_PLACE_AMOUNT, index_rows=_PLACE_ROWS),
            [],
            menus={"sector": ["A", "B"]},
            plan=plan,
            member_facts={
                row.dcid: IndexMemberFacts(row=row, dataset=BROAD) for row in _PLACE_ROWS
            },
            served_members=["place_a"],
            served_filter=None,
            facets_pinned=False,
        )
        [menu] = count_slot_options([_sector_menu("A", "B")], facts, [])

    counts = {o.value.ref.ref: o.served_rows for o in menu.options if o.value.ref}
    assert counts == (rows if read_before else rows | {"B": None})
    assert reads == (["place_b"] if read_before else [])
    assert degraded.reads == []


def _sector_menu(*sectors: str) -> SlotOptions:
    return SlotOptions(
        key=SlotKey(axis="what", property=GraphRef(ref="sector", label="sector"), label="sector"),
        options=[
            SlotOption(value=SlotValue(ref=GraphRef(ref=s, label=s), value_kind="enum_value"))
            for s in sectors
        ],
        truncated=False,
        source="observed",
    )


def _refuse_read(*_args, **_kwargs):
    raise AssertionError("a count probed the graph")


_GUARDED = ("TestFlow", "guardAmount")


# A second table of the family reports sector A alone.
def _guard_rows(second: str) -> tuple[StatVarRow, ...]:
    return (
        _row("guard_a", {"sector": "A"}, BROAD, five_tuple=_GUARDED),
        _row("guard_b", {"sector": "B"}, BROAD, five_tuple=_GUARDED),
        *(
            dataclasses.replace(row, measurement_qualifier="RealValue")
            for row in (
                _row(
                    "guard_real_a_k1", {"channel": "K1", "sector": "A"}, BROAD, five_tuple=_GUARDED
                ),
                _row("guard_real_a", {"sector": "A"}, second, five_tuple=_GUARDED),
                _row(
                    "guard_real_b_k2", {"channel": "K2", "sector": "B"}, second, five_tuple=_GUARDED
                ),
            )
        ),
    )


def _guard_shape(qualifier: str | None) -> ShapeDraft:
    rows = [row for row in _guard_rows(_BESIDE) if row.measurement_qualifier == qualifier]
    props = sorted({prop for row in rows for prop in row.constraint_properties})
    return ShapeDraft(
        shape_id=f"guard_{qualifier}",
        label="guard amount",
        pop_type_dcid=_GUARDED[0],
        meas_prop_dcid=_GUARDED[1],
        stat_type_dcid="measuredValue",
        meas_qual_dcid=qualifier,
        meas_denom_dcid=None,
        slot_keys=tuple(SlotKeyDraft(axis="how", property_dcid=prop, label=prop) for prop in props),
        slot_taxonomy_index_sourced=True,
        sv_arc_facts_complete=False,
    )


@pytest.mark.parametrize(
    ("second", "stamped"),
    [(_BESIDE, (BROAD,)), (_DETAIL, (BROAD, _DETAIL))],
    ids=["opt-in-second-table", "second-table-not-opt-in"],
)
def test_an_alternate_is_judged_by_the_rows_of_the_table_that_serves_it(
    monkeypatch, second, stamped
):
    """Judged by every candidate table's rows, the second table's sector-only row would admit the
    alternate.
    """
    use_index(monkeypatch, fixture_index(rows=ROWS + _guard_rows(second)))
    elected, alternate = _dataset_candidates([_guard_shape(None), _guard_shape("RealValue")], None)
    assert alternate.datasets == stamped

    reason = inadmissible_reason(
        query_pins("guard amount", quantity=quantity_requirement(["guard amount"])),
        elected,
        alternate,
    )

    assert reason is not None
    assert reason.startswith("specialisation:channel")


_FLOW_KEYS = frozenset({"origin", "destination"})


def _real_terms_alternate(constraints: Mapping[str, str]) -> ShapeDraft:
    row = dataclasses.replace(
        _row("alt", dict(constraints), _DETAIL), measurement_qualifier="RealValue"
    )
    return ShapeDraft(
        shape_id=f"alt_{sorted(constraints.items())}",
        label="amount, real terms",
        pop_type_dcid=_SHARED[0],
        meas_prop_dcid=_SHARED[1],
        stat_type_dcid="measuredValue",
        meas_qual_dcid="RealValue",
        meas_denom_dcid=None,
        slot_keys=tuple(
            SlotKeyDraft(axis="how", property_dcid=prop, label=prop) for prop in sorted(constraints)
        ),
        sv_arc_facts={"alt": recall_arcs(row)},
        sv_arc_facts_complete=False,
    )


@pytest.mark.parametrize("evidence", ["mentioned", "sole_option"])
@pytest.mark.parametrize(
    ("constraints", "refusal"),
    [
        ({"basis": "H", "channel": "K1", "flow": "F3", "sector": "D"}, None),
        ({"sector": "D"}, None),
        ({"channel": "K1"}, None),
        ({"sector": "A"}, "concept:sector"),
        ({"basis": "G", "flow": "F1", "sector": "A"}, "concept:basis"),
    ],
    ids=["answer-reading", "answer-sector", "answer-channel", "broad-sector", "broad-reading"],
)
def test_the_guard_judges_alternates_against_the_family_the_answer_serves(
    index, constraints, refusal, evidence
):
    """The guard elects under the same bindings, so an alternate holding only `_BROAD`'s values
    differs in concept.
    """
    outcome = first_resolve(_SHARED, None, "donor-recipient", {"channel": "K1"})
    assert outcome.shape is not None
    assert outcome.elected == _DETAIL
    bindings = [binding.model_copy(update={"evidence": evidence}) for binding in outcome.bindings]
    judge = AlternateJudge(
        query_pins("amount", quantity=quantity_requirement(["amount"]), bindings=bindings),
        outcome.shape,
        role_keys=lambda _s: RoleKeys(bound=_FLOW_KEYS),
    )

    reason = judge.verdict(_real_terms_alternate(constraints)).reason

    assert {member.dcid for member in judge.served} == set(outcome.members)
    if refusal is None:
        assert reason is None
    else:
        assert reason is not None
        assert reason.startswith(refusal)


@pytest.mark.parametrize(
    ("disjoint", "refusal", "named"),
    [(True, None, {"A", "A2"}), (False, "concept:sector", {"A"})],
)
def test_the_guard_widens_an_elected_code_as_its_binding_reads(
    monkeypatch, disjoint, refusal, named
):
    """Where parent rows are apart from their children's, A's reading spans its child A2; where they
    are totals, it does not.
    """
    index = fixture_index(
        codes={**_CODES, "sector": (*_CODES["sector"], "A2")},
        parents={"A2": "A"},
        disjoint=disjoint,
    )
    use_index(monkeypatch, index)
    outcome = first_resolve(_SHARED, None, "donor-recipient", {"sector": "A"})
    assert outcome.shape is not None
    judge = AlternateJudge(
        query_pins("amount", quantity=quantity_requirement(["amount"]), bindings=outcome.bindings),
        outcome.shape,
        role_keys=lambda _s: RoleKeys(bound=_FLOW_KEYS),
    )

    reason = judge.verdict(_real_terms_alternate({"sector": "A2"})).reason

    assert {member.dcid for member in judge.served} == {"broad_a"}
    match = QualifierMatch(
        code_system="sector", code_dcid="A", label="A", source="label", matched_text="A"
    )
    assert query_pins(
        "amount", quantity=quantity_requirement(["amount"]), qualifier_matches=[match]
    ).constraint_matches == {"sector": frozenset(named)}
    if refusal is None:
        assert reason is None
    else:
        assert reason is not None
        assert reason.startswith(refusal)


_TWO_PINS = ("TestFlow", "twoPinAmount")
_PAIRED = "provenance/PairedLedger"

# Leaving both pins open lets `_TOTALS`, ranked above `_PAIRED`, serve unless the identity names
# `_PAIRED`.
_TWO_PIN_ROWS = (
    _row("two_totals", {"basis": "H", "flow": "F9", "sector": "A"}, _TOTALS, five_tuple=_TWO_PINS),
    _row(
        "two_paired_a", {"basis": "G", "flow": "F3", "sector": "A"}, _PAIRED, five_tuple=_TWO_PINS
    ),
    _row(
        "two_paired_b", {"basis": "G", "flow": "F3", "sector": "B"}, _PAIRED, five_tuple=_TWO_PINS
    ),
)
_TWO_PIN_RANKS = {**_RANKS, _PAIRED: 6}


def _two_pin_document(source: str | None = None, **bound: str) -> dict:
    document: dict = {
        "identity_version": "spec1",
        "shape": {
            "kind": "statvar_schema",
            "population_type": _TWO_PINS[0],
            "measured_property": _TWO_PINS[1],
            "stat_type": "measuredValue",
        },
        "slots": [
            {
                "property": prop,
                "binding": {"state": "value", "ref": bound[prop]}
                if prop in bound
                else {"state": "unbound"},
            }
            for prop in ("basis", "flow", "sector")
        ],
        "entities": {},
        "requested_window": {"kind": "all"},
    }
    if source is not None:
        document["facets"] = {"provenance": {"state": "value", "ref": source}}
    return document


@pytest.mark.parametrize(
    "bound",
    [{"basis": "G", "flow": "F3"}, {"basis": "G"}, {"flow": "F3"}],
    ids=["both-pins", "basis-only", "flow-only"],
)
def test_every_binding_of_the_pins_that_elects_one_family_reaches_one_spec_id(monkeypatch, bound):
    """Every door reaches one identity, whichever invariants the input binds."""
    source = _PAIRED
    rows = ROWS + _TWO_PIN_ROWS
    index = fixture_index(rows=rows, ranks=_TWO_PIN_RANKS)
    use_index(monkeypatch, index)
    document = _two_pin_document(source, **bound)
    expected_id, expected = mint_identity(_two_pin_document(source, basis="G", flow="F3"))
    family = family_for_five_tuple(index, MemberQuery(document).family_query(index))

    canonical = canonical_identity(index, document)
    described = canonicalise_identity(mint_identity(document)[1])
    shape = _derived_shape(_TWO_PINS, index_rows=rows)
    drafted = [
        SlotBindingDraft(axis="how", property_dcid=prop, kind="value", value_dcids=[value])
        for prop, value in bound.items()
    ] + [source_binding(source)]
    answered = canonical_pin_bindings(shape, drafted, RoleKeys())

    assert family.provenance == _PAIRED
    assert [row.dcid for row in family.rows] == ["two_paired_a", "two_paired_b"]
    assert mint_identity(canonical)[0] == expected_id
    assert described == expected
    assert _values(answered) == {"basis": "G", "flow": "F3"}
    assert family_for_five_tuple(index, identity_query(expected)) == family


_PARENT_PIN = ("TestFlow", "parentAmount")
_PARENT = "provenance/ParentLedger"

# `_PARENT` declares sector A, which has a child A1, as an invariant.
_PARENT_PIN_ROWS = (
    _row("parent_g", {"basis": "G", "sector": "A"}, _PARENT, five_tuple=_PARENT_PIN),
    _row("parent_h", {"basis": "H", "sector": "A"}, _PARENT, five_tuple=_PARENT_PIN),
)


@pytest.mark.parametrize(
    "sector",
    [{"state": "unbound"}, {"state": "value", "ref": "A"}, {"state": "exact", "ref": "A"}],
    ids=["unbound", "value", "exact"],
)
def test_an_invariant_with_descendants_binds_as_a_value_binding_spells_it(sector):
    """A `value` binding widens A to A1 and an `exact` one does not; unbound and `exact`
    canonicalise to `value`.
    """
    index = fixture_index(
        rows=ROWS + _PARENT_PIN_ROWS,
        ranks={**_RANKS, _PARENT: 6},
        codes={**_CODES, "sector": (*_CODES["sector"], "A1")},
        parents={"A1": "A"},
    )
    document = {
        "identity_version": "spec1",
        "shape": {
            "kind": "statvar_schema",
            "population_type": _PARENT_PIN[0],
            "measured_property": _PARENT_PIN[1],
            "stat_type": "measuredValue",
        },
        "slots": [
            {"property": "basis", "binding": {"state": "unbound"}},
            {"property": "sector", "binding": sector},
        ],
        "entities": {},
        "requested_window": {"kind": "all"},
        "facets": {"provenance": {"state": "value", "ref": _PARENT}},
    }
    value_bound = {
        **document,
        "slots": [
            document["slots"][0],
            {**document["slots"][1], "binding": {"state": "value", "ref": "A"}},
        ],
    }

    family = family_for_five_tuple(index, MemberQuery(document).family_query(index))
    canonical = canonical_identity(index, document)

    assert [row.dcid for row in family.rows] == ["parent_g", "parent_h"]
    if sector["state"] == "value":
        assert canonical is document
    assert canonical == value_bound
    assert mint_identity(canonical)[0] == mint_identity(value_bound)[0]


def _canonical_query(index: CodeIndex, query: FamilyQuery) -> FamilyQuery:
    bound = invariant_bindings(index, query)
    return dataclasses.replace(
        query,
        slots={**query.slots, **{prop: ("value", value) for prop, value in bound.items()}},
    )


def test_the_canonical_form_depends_only_on_the_elected_family():
    """Checked over every family, binding, publisher set and three role-key sets."""
    index = fixture_index(rows=ROWS + _TWO_PIN_ROWS, ranks=_TWO_PIN_RANKS)
    variants = 0
    for five_tuple, index_family in sorted(
        (
            (five_tuple, found)
            for five_tuple, families in index.families_by_five_tuple.items()
            for found in families
        ),
        key=lambda item: (item[0].measured_property or "", item[1].datasets),
    ):
        rows = index_family.rows
        values = {
            prop: sorted(
                {
                    row.constraint_properties[prop]
                    for row in rows
                    if prop in row.constraint_properties
                }
            )
            for prop in sorted({prop for row in rows for prop in row.constraint_properties})
        }
        sources = (None, *index_family.datasets)
        for choice, source, role_keys in itertools.product(
            itertools.product(*([None, *found] for found in values.values())),
            sources,
            (frozenset(), frozenset({"origin"}), frozenset({"origin", "destination"})),
        ):
            query = FamilyQuery(
                five_tuple,
                {
                    prop: ("unbound",) if value is None else ("value", value)
                    for prop, value in zip(values, choice, strict=True)
                },
                source,
                role_keys,
            )
            family = family_for_five_tuple(index, query)
            canonical = _canonical_query(index, query)
            assert family_for_five_tuple(index, canonical) == family
            assert invariant_bindings(index, canonical) == {}
            if query.source is None:
                assert canonical == query
                continue
            if family.provenance is None:
                continue
            pins = index.datasets[family.provenance].invariants
            toggled = [
                prop for prop in pins if query.slots[prop] in (("unbound",), ("value", pins[prop]))
            ]
            for flips in itertools.product((False, True), repeat=len(toggled)):
                variant = dataclasses.replace(
                    query,
                    slots={
                        **query.slots,
                        **{
                            prop: ("value", pins[prop]) if bind else ("unbound",)
                            for prop, bind in zip(toggled, flips, strict=True)
                        },
                    },
                )
                if family_for_five_tuple(index, variant) == family:
                    assert _canonical_query(index, variant) == canonical
                    variants += 1
    assert variants > 1000


_MIXED = ("TestFlow", "mixedAmount")

# `_DETAIL`'s donor-and-recipient row is under `basis` H, `_BROAD`'s subject-only rows pin G.
_MIXED_ROWS = tuple(
    _row(dcid, {**constraints, "channel": "K1"}, dataset, roles=roles, five_tuple=_MIXED)
    for dcid, constraints, dataset, roles in (
        ("mixed_subject_a", {"basis": "G", "sector": "A"}, BROAD, ()),
        ("mixed_subject_b", {"basis": "G", "sector": "B"}, BROAD, ()),
        ("mixed_flow_a", {"basis": "H", "sector": "A"}, _DETAIL, _DONOR_RECIPIENT),
    )
)


def _mixed_shape(*, decided: bool) -> ShapeDraft:
    """Undecided, the shape leaves out `channel`, so the role-class election runs
    (`elected_role_class_shape`).
    """
    props = ("basis", "channel", "sector") if decided else ("basis", "sector")
    members = {}
    for row in _MIXED_ROWS:
        constraints = {
            prop: value for prop, value in row.constraint_properties.items() if prop in props
        }
        arcs = recall_arcs(dataclasses.replace(row, constraint_properties=constraints))
        if row.observation_properties:
            arcs["observationProperties"] = {
                "nodes": [{"dcid": role} for role in row.observation_properties]
            }
        members[row.dcid] = arcs
    return ShapeDraft(
        shape_id=f"mixed_{decided}",
        label="mixed amount",
        pop_type_dcid=_MIXED[0],
        meas_prop_dcid=_MIXED[1],
        stat_type_dcid="measuredValue",
        meas_qual_dcid=None,
        meas_denom_dcid=None,
        slot_keys=tuple(SlotKeyDraft(axis="how", property_dcid=prop, label=prop) for prop in props),
        declared_roles=_DONOR_RECIPIENT,
        optional_roles=frozenset({"financingRecipient"}),
        sv_arc_facts=members,
        sv_arc_facts_complete=False,
    )


@pytest.mark.parametrize("decided", [True, False], ids=["index-decides", "recall-decides"])
def test_the_wire_slots_and_the_identity_agree_when_the_role_class_election_rebinds(
    monkeypatch, decided
):
    """The identity is canonical under the role keys of the shape the role-class election returns."""
    use_index(monkeypatch, fixture_index(rows=ROWS + _MIXED_ROWS))
    shape = _mixed_shape(decided=decided)
    state = _repair_state(shape, _PLACES["none"], {"basis": "G", "sector": "A"})
    bindings = _repair(monkeypatch, state)

    bound = bind_place_roles(state, shape)
    assert isinstance(bound, PlaceAssignment)
    role_query = shape_query(shape, bindings, bound.role_keys.bound)
    elected = elected_role_class_shape(shape, role_query).value
    rebound = bound_after_election(state, shape, bound, elected)
    assert isinstance(rebound, PlaceAssignment)
    assert is_role_bearing(elected) is decided
    assert (rebound is bound) is decided
    assert rebound.sets == {}

    slots = [
        build_slot(
            key,
            draft,
            [GraphRef(ref=value, label=value) for value in draft.value_dcids]
            if draft is not None
            else [],
            property_ref=GraphRef(ref=key.property_dcid, label=key.property_dcid)
            if key.property_dcid is not None
            else None,
        )
        for key, draft in pair_slot_drafts(elected.slot_keys, bindings)
    ]
    _, identity = build_spec_identity(
        identity_shape_for(
            pop_type_dcid=elected.pop_type_dcid,
            meas_prop_dcid=elected.meas_prop_dcid,
            stat_type_dcid=elected.stat_type_dcid,
            meas_qual_dcid=None,
            meas_denom_dcid=None,
        ),
        slots,
        identity_version="spec1",
        entities=[],
        open_roles=(),
    )

    wire = {
        cast(GraphRef, slot.key.property).ref: cast(GraphRef, slot.binding.value.ref).ref
        for slot in slots
        if slot.binding.kind == "value"
    }
    assert wire == _bound_slots(identity)
    assert wire == {"basis": "G", "sector": "A"}


def test_a_constant_no_serving_dataset_declares_stays_in_the_bind_menu_and_the_identity(index):
    """`_DETAIL` does not declare `basis`, so a later export adding `basis` H rows must still serve
    G alone.
    """
    (shape,) = _dataset_candidates([_derived_shape(_PINNED)], None)

    prompt = _build_universal_bind_prompt("pinned amount", [shape])
    outcome = first_resolve(_PINNED, None, "donor-recipient", {"basis": "G", "flow": "F3"})

    assert "property_dcid=basis" in prompt
    assert outcome.withheld == {}
    assert outcome.elected == _DETAIL
    assert outcome.identity is not None
    assert _bound_slots(outcome.identity) == {"basis": "G", "flow": "F3"}


@pytest.mark.parametrize(
    ("five_tuple", "model", "base_roles", "posted_roles", "elected"),
    [
        (_SHARED, {"sector": "A"}, "donor", "donor-recipient", BROAD),
        (_SHARED, {"sector": "A"}, "donor-recipient", "donor", _DONORS),
        # `_DONORS` pins `flow` F1 and `_BROAD`'s sector B row has F2.
        (_SHARED, {"sector": "B"}, "donor", "donor-recipient", BROAD),
        (_PINNED, {"flow": "F3"}, "donor-recipient", "donor-recipient", _DETAIL),
        (_PINNED, {"flow": "F3"}, "donor", "donor-recipient", _DETAIL),
    ],
    ids=[
        "recipient-added",
        "recipient-dropped",
        "recipient-added-other-flow",
        "unchanged-bound-pin",
        "recipient-added-bound-pin",
    ],
)
def test_a_resubmit_that_changes_the_roles_reaches_the_family_a_fresh_question_reaches(
    index, five_tuple, model, base_roles, posted_roles, elected
):
    """A code only one dataset reports stays bound, since unbinding it would elect another."""
    base = first_resolve(five_tuple, None, base_roles, model)
    fresh = first_resolve(five_tuple, None, posted_roles, model)
    assert base.identity is not None
    assert fresh.identity is not None
    document = base.identity.model_dump(mode="json", exclude_none=True)
    document["entities"] = fresh.identity.model_dump(mode="json", exclude_none=True)["entities"]
    _, posted = mint_identity(document)

    described = canonicalise_identity(posted)

    assert fresh.elected == elected
    assert described == fresh.identity
    _assert_doors_agree(dataclasses.replace(fresh, identity=described), index)


_PARTIAL = "provenance/PartialLedger"
_FULL = "provenance/FullLedger"

# `_PARTIAL` ranks first, with a donor-only total beside one donor-and-recipient flow, as DAC1's
# provider totals have.
_PARTIAL_ROWS = (
    _row("partial_a", {"sector": "A"}, _PARTIAL, roles=_DONOR),
    _row("partial_b", {"sector": "B"}, _PARTIAL),
)
_FULL_ROWS = (
    _row("full_a", {"sector": "A"}, _FULL),
    _row("full_b", {"sector": "B"}, _FULL),
)


# Rows no dataset publishes.
_UNPUBLISHED_ROWS = (
    _row("unpublished_a", {"sector": "A"}),
    _row("unpublished_b", {"sector": "B"}),
)

_THIRD = "provenance/ThirdLedger"
_THIRD_ROWS = (_row("third_a", {"sector": "A"}, _THIRD),)


def _axis_index(
    monkeypatch: pytest.MonkeyPatch,
    rows: tuple[StatVarRow, ...],
    *,
    opt_in: frozenset[str] = frozenset(),
) -> CodeIndex:
    index = fixture_index(rows=rows, ranks={_PARTIAL: 0, _FULL: 1, _THIRD: 2}, opt_in=opt_in)
    use_index(monkeypatch, index)
    return index


@pytest.mark.parametrize(
    ("rows", "named", "lacks"),
    [
        (_PARTIAL_ROWS + _FULL_ROWS, None, False),
        (_PARTIAL_ROWS + _FULL_ROWS, _FULL, False),
        (_PARTIAL_ROWS + _FULL_ROWS, _PARTIAL, True),
        (_PARTIAL_ROWS, None, True),
        (_UNPUBLISHED_ROWS, None, False),
        (_PARTIAL_ROWS + _UNPUBLISHED_ROWS, None, True),
    ],
    ids=[
        "beside-a-full-publisher",
        "naming-the-full-publisher",
        "naming-the-partial-publisher",
        "partial-publisher-alone",
        "no-publisher",
        "partial-publisher-beside-unpublished-rows",
    ],
)
def test_a_shape_declares_the_recipient_when_a_table_the_part_reads_holds_it_on_every_row(
    monkeypatch, rows, named, lacks
):
    """A shape declares the recipient only where a table the part reads has it on every row."""
    _axis_index(monkeypatch, rows)
    shape = _flow_shape(_SHARED, roles=_DONOR_RECIPIENT, index_rows=rows, source=named)
    state = _repair_state(shape, {"Kenya": "destination"}, {})

    assert lacks_query_axis(state, shape) is lacks


# `_PARTIAL` and `_FULL` form one family and `_THIRD` another, which a `sector`-only shape selects
# by its keys.
_SPLIT_ROWS = (
    _row("partial_a", {"sector": "A"}, _PARTIAL),
    _row("partial_k", {"sector": "A", "channel": "K1"}, _PARTIAL),
    _row("full_a", {"sector": "A"}, _FULL),
    _row("full_b", {"sector": "B"}, _FULL),
    _row("full_k", {"sector": "B", "channel": "K1"}, _FULL),
    _row("third_a", {"sector": "A"}, _THIRD),
    _row("third_b", {"sector": "B"}, _THIRD),
)
# `_PARTIAL` has donor totals and `_FULL` each recipient.
_SPLIT_TOTAL_ROWS = (
    _row("partial_a", {"sector": "A"}, _PARTIAL, roles=_DONOR),
    _row("partial_k", {"sector": "A", "channel": "K1"}, _PARTIAL, roles=_DONOR),
    _row("full_a", {"sector": "A"}, _FULL),
    _row("full_k", {"sector": "A", "channel": "K1"}, _FULL),
    _row("third_a", {"sector": "A"}, _THIRD),
)
_THIRD_TOTAL = _row("third_total", {"sector": "A"}, _THIRD, roles=_DONOR)
_PARTIAL_TOTAL = _row("partial_total", {"sector": "A"}, _PARTIAL, roles=_DONOR)
# `_PARTIAL` has sector A and channel K2 on separate rows, `_FULL` on one.
_JOINT_ROWS = (
    _row("partial_a_k1", {"sector": "A", "channel": "K1"}, _PARTIAL),
    _row("partial_b_k2", {"sector": "B", "channel": "K2"}, _PARTIAL),
    _row("full_a_k2", {"sector": "A", "channel": "K2"}, _FULL),
)
# The same, with sector A on a row with no channel.
_JOINT_BARE_ROWS = (
    _row("partial_a", {"sector": "A"}, _PARTIAL),
    _row("partial_b_k2", {"sector": "B", "channel": "K2"}, _PARTIAL),
    _row("full_a_k2", {"sector": "A", "channel": "K2"}, _FULL),
)
# `_PARTIAL` has sector A only beside a channel, and `_THIRD`'s family has it alone.
_OTHER_FAMILY_ROWS = (
    _row("partial_b", {"sector": "B"}, _PARTIAL),
    _row("partial_a_k2", {"sector": "A", "channel": "K2"}, _PARTIAL),
    _row("third_a", {"sector": "A"}, _THIRD),
    _row("third_b", {"sector": "B"}, _THIRD),
)


@dataclasses.dataclass(frozen=True)
class NamedPart:
    rows: tuple[StatVarRow, ...]
    sector: str
    bound: frozenset[str]
    names: str | None
    members: frozenset[str]
    """Empty for a part none of its tables serves, which refuses (`PartNotServed`)."""
    open: frozenset[str] = frozenset()
    excluded: frozenset[str] = frozenset()
    recorded_in: str | None = None
    """A shape with none derives from the five-tuple's first family."""
    channel: str | None = None
    opt_in: frozenset[str] = frozenset()

    @property
    def codes(self) -> dict[str, str]:
        return {"sector": self.sector} | ({"channel": self.channel} if self.channel else {})


_ROLE_PLACES = {"origin": "country/DEU", "destination": "country/KEN"}

_NAMED_PARTS = {
    "one-family": NamedPart(
        rows=_PARTIAL_ROWS + _FULL_ROWS + _THIRD_ROWS,
        sector="A",
        bound=frozenset({"destination"}),
        names=None,
        members=frozenset({"full_a"}),
    ),
    "excluding-the-elected-table": NamedPart(
        rows=_PARTIAL_ROWS + _FULL_ROWS + _THIRD_ROWS,
        sector="A",
        bound=frozenset({"destination"}),
        excluded=frozenset({_FULL}),
        names=_THIRD,
        members=frozenset({"third_a"}),
    ),
    "no-table-holds-the-code": NamedPart(
        rows=_PARTIAL_ROWS + _FULL_ROWS + _THIRD_ROWS,
        sector="C",
        bound=frozenset({"destination"}),
        excluded=frozenset({_FULL}),
        names=None,
        members=frozenset(),
    ),
    "excluded-table-alone-holds-the-codes-together": NamedPart(
        rows=_JOINT_ROWS,
        sector="A",
        channel="K2",
        bound=frozenset({"destination"}),
        excluded=frozenset({_FULL}),
        names=None,
        members=frozenset(),
    ),
    "excluded-table-alone-holds-the-codes-together-beside-a-bare-row": NamedPart(
        rows=_JOINT_BARE_ROWS,
        sector="A",
        channel="K2",
        bound=frozenset({"destination"}),
        excluded=frozenset({_FULL}),
        names=None,
        members=frozenset(),
    ),
    "keys-select-a-default-family-that-alone-holds-the-code": NamedPart(
        rows=_OTHER_FAMILY_ROWS,
        sector="A",
        bound=frozenset({"destination"}),
        recorded_in="partial_b",
        names=None,
        members=frozenset(),
    ),
    "keys-select-an-opt-in-family-that-alone-holds-the-code": NamedPart(
        rows=_OTHER_FAMILY_ROWS,
        sector="A",
        bound=frozenset({"destination"}),
        recorded_in="partial_b",
        opt_in=frozenset({_THIRD}),
        names=None,
        members=frozenset(),
    ),
    "keys-select-another-family": NamedPart(
        rows=_SPLIT_ROWS,
        sector="B",
        bound=frozenset({"destination"}),
        recorded_in="partial_a",
        names=_FULL,
        members=frozenset({"full_b"}),
    ),
    "open-role-keys-select-another-family": NamedPart(
        rows=_SPLIT_TOTAL_ROWS,
        sector="A",
        bound=frozenset({"origin"}),
        open=frozenset({"destination"}),
        recorded_in="partial_a",
        names=_FULL,
        members=frozenset({"full_a"}),
    ),
    "open-role-excluding-the-table-that-lists-it": NamedPart(
        rows=(*_FULL_ROWS, _THIRD_TOTAL),
        sector="A",
        bound=frozenset({"origin"}),
        open=frozenset({"destination"}),
        excluded=frozenset({_FULL}),
        names=_THIRD,
        members=frozenset({"third_total"}),
    ),
    "open-role-no-table-lists": NamedPart(
        rows=(_PARTIAL_TOTAL, _THIRD_TOTAL),
        sector="A",
        bound=frozenset({"origin"}),
        open=frozenset({"destination"}),
        names=None,
        members=frozenset({"partial_total"}),
    ),
}


def _named_part_shape(part: NamedPart) -> ShapeDraft:
    if part.recorded_in is None:
        return _derived_shape(_SHARED, index_rows=part.rows)
    recorded = next(row for row in part.rows if row.dcid == part.recorded_in)
    shape = _derived_shape(_SHARED, index_rows=part.rows, family_of=recorded.datasets[0])
    return dataclasses.replace(
        shape,
        slot_keys=tuple(key for key in shape.slot_keys if key.property_dcid != "channel"),
        sv_arc_facts={recorded.dcid: recall_arcs(recorded)},
    )


def _rows_held(
    rows: tuple[StatVarRow, ...],
    tables: tuple[str, ...],
    keys: frozenset[str],
    codes: Mapping[str, str],
) -> set[str]:
    """Read from the rows themselves, with no election."""
    return {
        row.dcid
        for row in rows
        if set(row.datasets) & set(tables)
        and row.constraint_properties.keys() <= keys
        and all(row.constraint_properties.get(prop) == code for prop, code in codes.items())
    }


@pytest.mark.parametrize("part", _NAMED_PARTS.values(), ids=_NAMED_PARTS.keys())
def test_the_table_search_serves_is_the_table_the_mint_elects_for_the_minted_identity(
    monkeypatch, part: NamedPart
):
    """Search and the mint must read one table of the part's and the same members, whichever table
    it excludes or its slot keys select.
    """
    index = _axis_index(monkeypatch, part.rows, opt_in=part.opt_in)
    shape = _named_part_shape(part)
    own = part_datasets(shape, part_scope(excluded=part.excluded), index)
    bindings = [
        SlotBindingDraft(axis="how", property_dcid=prop, kind="value", value_dcids=[code])
        for prop, code in part.codes.items()
    ]
    keys = frozenset(key.property_dcid for key in shape.slot_keys if key.property_dcid)
    held = _rows_held(part.rows, own, keys, part.codes)
    assert bool(held) is bool(part.members)

    if not part.members:
        with pytest.raises(PartNotServed):
            part_source(
                shape,
                bindings,
                lambda: RoleKeys(bound=part.bound, open=part.open),
                scope=part_scope(excluded=part.excluded),
            )
        return
    named = part_source(
        shape,
        bindings,
        lambda: RoleKeys(bound=part.bound, open=part.open),
        scope=part_scope(excluded=part.excluded),
    )

    assert named == part.names
    if named is not None:
        bindings.append(source_binding(named))
    query = shape_query(shape, bindings, part.bound, open_role_keys=part.open)
    served, index_sourced = shape_member_facts(shape, query)
    assert index_sourced
    assert served.keys() == part.members
    tables = {dataset.provenance for fact in served.values() if (dataset := fact.read_dataset())}
    assert tables <= set(own)
    assert len(tables) == 1

    family = members_module.index_family(index, query)
    assert family is not None
    document: dict = {
        "identity_version": "spec1",
        "shape": {
            "kind": "statvar_schema",
            "population_type": _SHARED[0],
            "measured_property": _SHARED[1],
            "stat_type": "measuredValue",
        },
        "slots": [
            {"property": prop, "binding": {"state": "value", "ref": code}}
            for prop, code in sorted(part.codes.items())
        ],
        "entities": {key: [_ROLE_PLACES[key]] for key in sorted(part.bound)},
        "open_roles": sorted(family.role_keys - part.bound),
        "requested_window": {"kind": "all"},
    }
    if named is not None:
        document["facets"] = {"provenance": {"state": "value", "ref": named}}
    minted = _mint(mint_identity(document)[1], index)

    assert minted.keys() == part.members
    assert {dataset.provenance for dataset in minted.values() if dataset} == tables


def _unread_role_keys() -> RoleKeys:
    raise AssertionError("the role keys decide nothing among fewer than two tables")


def test_a_shape_the_index_does_not_carry_names_no_table(monkeypatch):
    """The shape's key selects `_FULL`'s family but covers no row of either, so no table is named."""
    rows = (
        _row("partial_a", {"sector": "A"}, _PARTIAL),
        _row("full_a", {"channel": "K1", "sector": "A"}, _FULL),
    )
    index = _axis_index(monkeypatch, rows)
    unindexed = _row("unindexed", {"channel": "K1"})
    shape = dataclasses.replace(
        _derived_shape(_SHARED, index_rows=rows, family_of=_FULL),
        slot_keys=(SlotKeyDraft(axis="how", property_dcid="channel", label="channel"),),
        slot_taxonomy={"how:channel": ["K1"]},
        slot_taxonomy_index_sourced=False,
        sv_arc_facts={unindexed.dcid: recall_arcs(unindexed)},
    )
    assert shape_datasets(shape, index) == ()
    assert eligible_datasets(index, shape_query(shape, [], ())) == (_FULL,)

    assert part_source(shape, [], _unread_role_keys) is None


def test_the_role_keys_are_not_read_where_one_table_alone_could_serve(monkeypatch):
    _axis_index(monkeypatch, _FULL_ROWS)
    shape = _flow_shape(_SHARED, roles=_DONOR_RECIPIENT, index_rows=_FULL_ROWS)

    assert part_source(shape, [], _unread_role_keys) is None


@pytest.mark.parametrize(
    ("model", "members"),
    [({}, {"full_a", "full_b"}), ({"sector": "B"}, {"full_b"})],
    ids=["open", "sector-with-a-partial-flow"],
)
def test_a_recipient_question_never_reads_a_publisher_holding_the_recipient_on_some_rows(
    monkeypatch, model, members
):
    index = _axis_index(monkeypatch, _PARTIAL_ROWS + _FULL_ROWS)

    outcome = first_resolve(
        _SHARED, None, "donor-recipient", model, index_rows=_PARTIAL_ROWS + _FULL_ROWS
    )

    assert outcome.elected == _FULL
    assert set(outcome.members) == members
    _assert_doors_agree(outcome, index)


# `_BROAD` has sector A and channel K2 on separate rows, `_DETAIL` on one.
_JOINT_LEDGER_ROWS = (
    _row("broad_a_k1", {"sector": "A", "channel": "K1"}, BROAD),
    _row("broad_b_k2", {"sector": "B", "channel": "K2"}, BROAD),
    _row("detail_a_k2", {"sector": "A", "channel": "K2"}, _DETAIL),
)


def _part_state(
    shape: ShapeDraft,
    roles: str,
    model: Mapping[str, str],
    *,
    open_axes: Collection[RoleAxis] = (),
    scope: SourceScope | None = None,
) -> ResolveState:
    state = _repair_state(shape, _PLACES[roles], model)
    state.open_axes = frozenset(open_axes)
    state.capped_shapes = [shape]
    state.scope = scope
    return state


def _settle(monkeypatch: pytest.MonkeyPatch, state: ResolveState) -> RegionResult | None:
    monkeypatch.setattr(
        phase_election_module,
        "get_measure_index",
        lambda: MeasureIndex(axes=(), values=(), partition_labels=()),
    )
    monkeypatch.setattr(phase_election_module, "_query_records", lambda _state: [])
    monkeypatch.setattr(phase_election_module, "_resolve_query_qualifiers", lambda _state: [])
    return asyncio.run(_phase_settle(as_bound(state)))


def _refused_names(result: RegionResult | None) -> list[list[str]]:
    assert result is not None
    assert result.no_data_reason == "qualifier_not_bound"
    return [
        [ref.ref for ref in record.named]
        for record in (*result.unbound_qualifiers, *result.unbound_sources)
    ]


@pytest.mark.parametrize(
    ("rows", "source", "slots", "model", "refused", "elected"),
    [
        (_JOINT_LEDGER_ROWS, None, (_excluded(_DETAIL),), {"sector": "A", "channel": "K2"},
         [[_DETAIL]], None),
        (_JOINT_LEDGER_ROWS, None, (), {"sector": "A", "channel": "K2"}, None, _DETAIL),
        (_JOINT_LEDGER_ROWS, None, (_excluded(_DETAIL),), {"sector": "A", "channel": "K1"},
         None, BROAD),
        (ROWS, None, (_DETAIL,), {"sector": "C", "channel": "K1"}, [[_DETAIL]], None),
        (ROWS, _DETAIL, (), {"sector": "C", "channel": "K1"}, [[_DETAIL]], None),
        (ROWS, _DETAIL, (), {"sector": "D", "channel": "K1"}, None, _DETAIL),
    ],
    ids=[
        "excluded-table-alone-holds-the-codes-together",
        "plain-question-reads-that-table",
        "excluded-table-beside-one-that-holds-them",
        "worded-named-table-lacks-the-codes-together",
        "seam-named-table-lacks-the-codes-together",
        "seam-named-table-holds-them",
    ],
)  # fmt: skip
def test_a_part_none_of_whose_tables_holds_its_codes_together_refuses_naming_the_table(
    monkeypatch, rows, source, slots, model, refused, elected
):
    """No table the part may answer from has its codes on one row, so it refuses naming the table."""
    use_index(monkeypatch, fixture_index(rows=rows))
    scope = part_scope(source) if source is not None else _worded_scope(*slots)
    shape = _flow_shape(_SHARED, roles=_DONOR_RECIPIENT, index_rows=rows, scope=scope)
    state = _part_state(shape, "donor-recipient", model, scope=scope)

    result = _settle(monkeypatch, state)

    if refused is not None:
        assert _refused_names(result) == refused
        return
    assert result is None
    outcome = _minted(state.shape_draft, state.bindings, "donor-recipient")
    assert outcome.elected == elected
    assert outcome.members


def test_a_part_naming_two_tables_neither_serves_refuses_naming_only_those_tables(monkeypatch):
    rows = (*_JOINT_LEDGER_ROWS, _row("beside_b_k1", {"sector": "B", "channel": "K1"}, _BESIDE))
    use_index(monkeypatch, fixture_index(rows=rows))
    scope = _worded_scope(BROAD, _DETAIL)
    shape = _flow_shape(_SHARED, roles=_DONOR_RECIPIENT, index_rows=rows, scope=scope)
    state = _part_state(shape, "donor-recipient", {"sector": "B", "channel": "K1"}, scope=scope)

    result = _settle(monkeypatch, state)

    assert result is not None
    assert result.no_data_reason == "qualifier_not_bound"
    assert result.unbound_sources == ()
    _terms, sources, _naming = _unbound_terms(dataclasses.replace(result, source_scope=scope))
    assert [[ref.ref for ref in record.named] for record in sources or ()] == [
        [BROAD],
        [_DETAIL],
    ]


def test_a_plain_part_with_one_table_is_left_alone_whatever_rows_the_table_holds(monkeypatch):
    """No other table can serve it, so settling refuses nothing and every door resolves no member."""
    rows = _JOINT_LEDGER_ROWS[:2]
    index = fixture_index(rows=rows)
    use_index(monkeypatch, index)
    shape = _flow_shape(_SHARED, roles=_DONOR_RECIPIENT, index_rows=rows)
    model = {"sector": "A", "channel": "K2"}
    state = _part_state(shape, "donor-recipient", model)
    assert eligible_datasets(index, shape_query(shape, [], ())) == shape.datasets == (BROAD,)

    assert _settle(monkeypatch, state) is None

    assert state.shape_draft is shape
    assert state.settled_dataset() is None
    assert bound_source(state.bindings) is None
    assert _values(state.bindings) == model
    assert _minted(shape, state.bindings, "donor-recipient").members == {}


def test_a_part_whose_keys_select_another_family_refuses_naming_its_codes(monkeypatch):
    part = _NAMED_PARTS["keys-select-a-default-family-that-alone-holds-the-code"]
    index = _axis_index(monkeypatch, part.rows)
    (shape,) = _dataset_candidates(
        [dataclasses.replace(_named_part_shape(part), declared_roles=_DONOR_RECIPIENT)], None
    )
    query = shape_query(shape, [], ())
    assert eligible_datasets(index, query) == (_THIRD,)

    result = _settle(monkeypatch, _part_state(shape, "donor-recipient", {"sector": "A"}))

    assert _refused_names(result) == [["A"]]


def _record_stray_female(state: ResolveState) -> None:
    """ "female" is drafted on a slot the elected shape lacks (`_stray_requirements`)."""
    stray = SlotBindingDraft(
        axis="how", property_dcid="gender", kind="value", value_dcids=["Female"]
    )
    labels = SimpleNamespace(
        capped_shapes=[],
        label_dcids=lambda values: values,
        admitted_qualifiers=(),
        menu_choices=(),
        query_qualifiers=[],
        variable="female",
        query_text=None,
        dropped_qualifier_phrases=(),
    )
    for requirement in asyncio.run(_stray_requirements(cast(ResolveState, labels), [stray])):
        state.requirements = with_requirement(state.requirements, requirement)


def _ledger_dispositions(state: ResolveState, result: RegionResult) -> dict[str, list[str]]:
    """What departs is the judgement's `departures()`; a phrase disclosed once reads as one entry."""
    judgement = state.judgement or judge(state.requirements, ())
    departed = {warning_key(warning) for warning, _fact in judgement.departures()}
    named = {normalize(term.text) for term in result.unbound_qualifiers}
    met: set[str] = set()
    if judgement.outcomes:
        met = set.intersection(
            *(
                {phrase for phrase, held in judgement._phrase_outcomes(i).items() if held == "met"}
                for i in range(len(judgement.outcomes))
            )
        )
    disclosing: dict[str, set[WarningKey]] = {}
    for requirement in state.requirements:
        keys = disclosing.setdefault(requirement.phrase, set())
        carried = [requirement.departure, requirement.alone]
        if requirement.phrase not in named | met:
            carried.append(requirement.generic)
        keys.update(
            key
            for departure in carried
            if departure is not None and (key := warning_key(departure[0])) in departed
        )
    return {
        phrase: sorted(
            [
                *(["named"] if phrase in named else []),
                *(["met"] if phrase in met else []),
                *(["departs"] * len(keys)),
            ]
        )
        for phrase, keys in disclosing.items()
    }


@pytest.mark.parametrize("twice", [False, True], ids=["once", "twice"])
def test_the_ledger_dispositions_count_each_departure_disclosing_a_phrase(twice):
    """A phrase departed twice is what the invariant tests reject."""
    joined = unapplied_departure("female and male", asked="female and male", property_dcid="gender")
    alone = unapplied_departure("female", asked="female", property_dcid="gender")
    female = Requirement(
        term=ResolvedQualifier(text="female", named=[], disposition="unbound"),
        origin="value",
        rule=ValueRule(values=frozenset({("gender", "Female")})),
        departure=joined,
        alone=alone,
    )
    departures = (joined, alone) if twice else (alone,)
    state = cast(
        ResolveState,
        SimpleNamespace(
            requirements=(female,),
            judgement=SimpleNamespace(outcomes=(), departures=lambda: departures),
        ),
    )
    refusal = cast(RegionResult, SimpleNamespace(unbound_qualifiers=()))

    assert _ledger_dispositions(state, refusal) == {
        "female": ["departs", "departs"] if twice else ["departs"]
    }


def _early_refusal_state(monkeypatch: pytest.MonkeyPatch, case: str) -> ResolveState:
    """Each case is a way settlement refuses before any answer is judged."""
    if case == "keys-select-another-family":
        part = _NAMED_PARTS["keys-select-a-default-family-that-alone-holds-the-code"]
        _axis_index(monkeypatch, part.rows)
        (shape,) = _dataset_candidates(
            [dataclasses.replace(_named_part_shape(part), declared_roles=_DONOR_RECIPIENT)], None
        )
        return _part_state(shape, "donor-recipient", {"sector": "A"})
    use_index(monkeypatch, fixture_index(rows=ROWS))
    if case == "no-table-serves-a-part-binding-no-code":

        def _not_served(*_args: object) -> None:
            raise PartNotServed

        monkeypatch.setattr(phase_election_module, "_name_served_dataset", _not_served)
        shape = _flow_shape(_SHARED, roles=_DONOR_RECIPIENT, index_rows=ROWS)
        return _part_state(shape, "donor-recipient", {})
    model = {"sector": "A"} if case == "unheld-code" else {"sector": "C", "channel": "K1"}
    scope = part_scope(_DETAIL)
    shape = _flow_shape(_SHARED, roles=_DONOR_RECIPIENT, index_rows=ROWS, scope=scope)
    return _part_state(shape, "donor-recipient", model, scope=scope)


@pytest.mark.parametrize(
    ("case", "refused"),
    [
        ("unheld-code", [["A"], ["Female"]]),
        ("named-table-lacks-the-codes-together", [["Female"], [_DETAIL]]),
        ("keys-select-another-family", [["A"], ["Female"]]),
        ("no-table-serves-a-part-binding-no-code", [["Female"]]),
    ],
    ids=[
        "unheld-code",
        "named-table-lacks-the-codes-together",
        "keys-select-another-family",
        "no-table-serves-a-part-binding-no-code",
    ],
)
def test_a_refusal_before_any_answer_names_a_stray_value_and_departs_nothing_for_it(
    monkeypatch, case, refused
):
    """A refusal before any answer names the stray value (`requirements.settle_unanswered`), and
    nothing departs for it.
    """
    state = _early_refusal_state(monkeypatch, case)
    _record_stray_female(state)

    result = _settle(monkeypatch, state)

    assert _refused_names(result) == refused
    assert result is not None
    assert _ledger_dispositions(state, result) == {"female": ["named"]}


def test_a_part_no_table_serves_with_nothing_to_name_does_not_resolve(monkeypatch):
    state = _early_refusal_state(monkeypatch, "no-table-serves-a-part-binding-no-code")

    result = _settle(monkeypatch, state)

    assert result is not None
    assert result.no_data_reason == "variable_not_resolved"


def _settled_ledger_state(monkeypatch: pytest.MonkeyPatch) -> ResolveState:
    """One requirement of each ledger rule."""
    use_index(monkeypatch, fixture_index(rows=ROWS))
    scope = part_scope(_DETAIL)
    shape = _flow_shape(_SHARED, roles=_DONOR_RECIPIENT, index_rows=ROWS, scope=scope)
    state = _part_state(shape, "donor-recipient", {"sector": "D", "channel": "K1"}, scope=scope)
    _record_stray_female(state)
    assert _settle(monkeypatch, state) is None
    # The pass judges coverage before it judges a refusal.
    asyncio.run(judge_coverage(state))
    # The flagged match of a `qualifier_not_bound` refusal reads labels.
    state.graph = cast(EngineGraphClient, FakeGraph())
    for code in ("D", "C"):
        state.requirements = with_requirement(
            state.requirements,
            code_requirement(
                property_dcid="sector",
                codes=(code,),
                asked=f"{code} sector",
                named=[GraphRef(ref=code, label=code)],
                departure=unapplied_departure(
                    f"{code.lower()} sector", asked=f"{code} sector", property_dcid="sector"
                ),
                origin="tie",
            ),
        )
    widgets = ResolvedQualifier(text="widgets", named=[], disposition="unbound")
    state.requirements = with_requirement(
        state.requirements,
        Requirement(
            term=widgets,
            origin="bind",
            rule="unbound",
            departure=unapplied_departure("widgets", asked="widgets", property_dcid=None),
        ),
    )
    state.requirements = with_requirement(
        state.requirements,
        unjudged_requirement("gizmos", asked="gizmos", property_dcid=None, origin="bind"),
    )
    return state


_OUTRANKED = NO_DATA_RESOLUTION_ORDER[NO_DATA_RESOLUTION_ORDER.index("qualifier_not_bound") + 1 :]


@pytest.mark.parametrize("reason", [*NO_DATA_RESOLUTION_ORDER, "unsupported"], ids=str)
def test_every_refusal_of_a_settled_part_names_or_departs_each_requirement_once(
    monkeypatch, reason
):
    """Each phrase is named, departs or is met, exactly one. A reason ranked after
    `qualifier_not_bound` gives way to it.
    """
    state = _settled_ledger_state(monkeypatch)
    if reason == "unsupported":
        refusal = dataclasses.replace(
            state.no_data("no_observations"), status="unsupported", no_data_reason=None
        )
    else:
        # Kept by a refusal that gives way; their content is not read.
        nearest = cast(tuple[NearestRealSpec, ...], (SimpleNamespace(),))
        refusal = state.no_data(reason, nearest_real=nearest)

    result = asyncio.run(settle_unjudged_refusal(state, refusal))

    assert result.nearest_real is refusal.nearest_real
    unmet = "named" if reason in _OUTRANKED else "departs"
    assert result.no_data_reason == (
        "qualifier_not_bound" if reason in _OUTRANKED else refusal.no_data_reason
    )
    assert _ledger_dispositions(state, result) == {
        "female": [unmet],
        "d sector": ["met"],
        "c sector": [unmet],
        "widgets": [unmet],
        "gizmos": ["departs"],
    }
    if reason in _OUTRANKED:
        (flagged,) = result.flagged_match or ()
        assert [q.text for q in flagged.resolved.trace.query_qualifiers] == [
            q.text for q in result.unbound_qualifiers
        ]


def test_a_refusal_raised_for_a_candidate_is_judged_on_that_candidate(monkeypatch):
    """A refusal made on a candidate's behalf (`RegionResult.refused_answer`) is judged on that
    candidate.
    """
    state = _settled_ledger_state(monkeypatch)
    candidate_bindings = tuple(
        binding.model_copy(update={"value_dcids": ["C"]})
        if binding.property_dcid == "sector"
        else binding
        for binding in state.bindings
    )
    refusal = dataclasses.replace(
        state.no_data("rate_coverage_gap"),
        refused_answer=(state.shape_draft, candidate_bindings, None),
    )

    result = asyncio.run(settle_unjudged_refusal(state, refusal))

    assert result.no_data_reason == "rate_coverage_gap"
    assert _ledger_dispositions(state, result) == {
        "female": ["departs"],
        "d sector": ["departs"],
        "c sector": ["met"],
        "widgets": ["departs"],
        "gizmos": ["departs"],
    }


def test_an_excluded_table_does_not_serve_after_a_slot_default(monkeypatch):
    """The default D is only `_DETAIL`'s, which is excluded, so there is no D to bind."""
    rows = (
        _row("a", {"basis": "G", "flow": "F1", "sector": "A"}, BROAD),
        _row("b", {"basis": "G", "flow": "F2", "sector": "B"}, BROAD),
        _row("d", {"basis": "H", "flow": "F3", "sector": "D"}, _DETAIL),
        _row("e", {"basis": "H", "flow": "F3", "sector": "E"}, _DETAIL),
    )
    default = DeclaredDefault(code="D", when_bound_under=(), when_open=True, note="Default D")
    index = fixture_index(rows=rows, defaults={"sector": default})
    use_index(monkeypatch, index)
    scope = _worded_scope(_excluded(_DETAIL))
    shape = _flow_shape(_SHARED, roles=_DONOR_RECIPIENT, index_rows=rows, scope=scope)
    state = _part_state(shape, "donor-recipient", {}, scope=scope)
    state.bind_result.bindings = [
        *(
            SlotBindingDraft(axis="how", property_dcid=key.property_dcid, kind="unbound")
            for key in shape.slot_keys
            if key.property_dcid
        ),
        *state.bind_result.bindings,
    ]

    assert asyncio.run(_phase_settle(as_bound(state))) is None
    assert state.scope is not None
    assert _DETAIL not in state.scope.allowed
    assert state.shape_draft.datasets == (BROAD,)
    bindings = _repair(monkeypatch, state)

    elected = members_module.index_family(
        index, shape_query(state.shape_draft, bindings, {"origin", "destination"})
    )
    assert elected is not None
    assert elected.provenance == BROAD


@pytest.mark.parametrize(
    ("sources", "sector", "elected"),
    [
        ((_DETAIL, BROAD), "C", BROAD),
        ((_excluded(BROAD), _excluded(_DETAIL)), "A", _DONORS),
        ((_DETAIL, _excluded(BROAD)), "C", _DETAIL),
    ],
    ids=["two-named", "two-excluded", "named-beside-another-excluded"],
)
def test_several_source_words_compose_into_one_scope(index, monkeypatch, sources, sector, elected):
    """Words naming and excluding one table are refused at compile (`source_scope.compile_sources`)."""
    scope = _worded_scope(*sources)
    shape = _flow_shape(_SHARED, roles=_DONOR_RECIPIENT, scope=scope)
    state = _part_state(shape, "donor-recipient", {"sector": sector}, scope=scope)

    result = _settle(monkeypatch, state)

    assert result is None
    assert _minted(state.shape_draft, state.bindings, "donor-recipient").elected == elected


def test_an_exclusion_pin_elects_the_family_and_members_of_the_shape_query(index, monkeypatch):
    """The shape query names no dataset and the identity query names the served table; both elect
    the same members.
    """
    scope = _worded_scope(_excluded(_DETAIL))
    shape = _flow_shape(_SHARED, roles=_DONOR_RECIPIENT, scope=scope)
    state = _part_state(shape, "donor-recipient", {"sector": "C"}, scope=scope)
    assert _settle(monkeypatch, state) is None

    pinned = _minted(state.shape_draft, state.bindings, "donor-recipient", served=(BROAD,))

    role_keys = entity_role_keys(_ENTITIES["donor-recipient"], open_axes=())
    queries = (
        shape_query(state.shape_draft, pinned.bindings, role_keys.bound),
        identity_query(cast(BaseIdentity, pinned.identity)),
    )
    assert [query.source for query in queries] == [None, BROAD]
    by_shape, by_identity = (members_module.index_family(index, query) for query in queries)
    assert by_shape is not None
    assert by_shape == by_identity
    assert by_shape.provenance == BROAD
    shape_members, identity_members = (
        {
            dcid: fact.read_dataset()
            for dcid, fact in shape_member_facts(state.shape_draft, q)[0].items()
        }
        for q in queries
    )
    assert shape_members == identity_members == pinned.members


# Random worlds of default and opt-in tables.
_WORLD_TABLES = (BROAD, _DETAIL, _DONORS)
_OPEN_AXES: tuple[tuple[RoleAxis, ...], ...] = (
    (),
    ("origin",),
    ("destination",),
    ("origin", "destination"),
)
# Role sets that place one flow axis, two beside a role on neither axis.
_ONE_AXIS_ROLES = (
    _DONOR,
    ("financingRecipient",),
    ("financingProvider", "financingChannel"),
    ("financingRecipient", "financingChannel"),
)
_WORLD_CODES = {"sector": ("A", "B"), "channel": ("K1", "K2")}
_WORLD_FIVE_TUPLE = FiveTuple(
    population_type=_SHARED[0], measured_property=_SHARED[1], stat_type="measuredValue"
)


def _world_rows(rng: random.Random) -> tuple[StatVarRow, ...]:
    tables = rng.sample(_WORLD_TABLES, rng.choice((2, 3)))
    if rng.random() < 0.35:
        tables.append(_BESIDE)
    rows: dict[tuple, StatVarRow] = {}
    for number in range(rng.randint(3, 7)):
        constraints = {
            prop: rng.choice(codes)
            for prop, codes in _WORLD_CODES.items()
            if rng.random() < (0.85 if prop == "sector" else 0.4)
        }
        published = rng.sample(tables, 2 if rng.random() < 0.15 else 1)
        roles = rng.choice((_DONOR, _DONOR_RECIPIENT, _DONOR_RECIPIENT))
        rows[tuple(sorted(constraints.items())), roles, published[0]] = _row(
            f"r{number}", constraints, *published, roles=roles
        )
    return tuple(rows.values())


def _one_axis_world_rows(rng: random.Random) -> tuple[StatVarRow, ...]:
    """No table ties alone, and the tables read different open axes."""
    rows = []
    for table, roles in zip(_WORLD_TABLES, rng.sample(_ONE_AXIS_ROLES, 3), strict=True):
        for sector in rng.sample(_WORLD_CODES["sector"], rng.choice((1, 2))):
            rows.append(_row(f"r{len(rows)}", {"sector": sector}, table, roles=roles))
    return tuple(rows)


def _world_shapes(
    index: CodeIndex, rows: tuple[StatVarRow, ...]
) -> list[tuple[ShapeDraft, tuple[str, ...]]]:
    """Shapes whose keys the index does not decide, or reads as another family's, are left out."""
    shapes: list[tuple[ShapeDraft, tuple[str, ...]]] = []
    for family in index.families_by_five_tuple[_WORLD_FIVE_TUPLE]:
        full = dataclasses.replace(
            _derived_shape(_SHARED, index_rows=rows, family_of=family.datasets[0]),
            declared_roles=_DONOR_RECIPIENT,
            optional_roles=frozenset({"financingRecipient"}),
        )
        variants = [full]
        for left_out in sorted(family.properties):
            kept = family.properties - {left_out}
            recorded = next(
                (row for row in family.rows if row.constraint_properties.keys() <= kept), None
            )
            if recorded is not None:
                variants.append(
                    dataclasses.replace(
                        full,
                        slot_keys=tuple(
                            key for key in full.slot_keys if key.property_dcid != left_out
                        ),
                        sv_arc_facts={recorded.dcid: recall_arcs(recorded)},
                    )
                )
        shapes.extend(
            (shape, family.datasets)
            for shape in variants
            if members_module.index_decides(index, shape_query(shape, [], ()))
            and shape_datasets(shape, index) == family.datasets
        )
    return shapes


def test_no_door_serves_a_part_from_a_table_it_excludes_or_does_not_own(monkeypatch):
    """Over seeded random worlds, no door serves a part from a table it excludes or does not own.
    The expected rows are read from the world itself (`_rows_held`). With none the part refuses,
    unless no other table could serve it, when no door resolves a member.
    """
    rng = random.Random(1165)
    answered = refused = tied = unplaced = set_aside = 0
    for world in range(280):
        rows = _one_axis_world_rows(rng) if world % 7 >= 5 else _world_rows(rng)
        with monkeypatch.context() as patched:
            index = fixture_index(rows=rows)
            use_index(patched, index)
            published = index.datasets_by_five_tuple[_WORLD_FIVE_TUPLE]
            for _part in range(12):
                shapes = _world_shapes(index, rows)
                if not shapes:
                    break
                base, family_tables = rng.choice(shapes)
                kind = rng.choice(("plain", "seam", "words", "excluded"))
                table = rng.choice(published)
                roles = rng.choice(("none", "donor", "donor-recipient"))
                open_axes = tuple(
                    axis for axis in rng.choice(_OPEN_AXES) if axis not in _PLACES[roles].values()
                )
                keys = frozenset(key.property_dcid for key in base.slot_keys if key.property_dcid)
                model = {
                    prop: rng.choice(_WORLD_CODES[prop])
                    for prop in sorted(keys)
                    if rng.random() < 0.6
                }
                scope = {
                    "seam": part_scope(table),
                    "words": _worded_scope(table),
                    "excluded": _worded_scope(_excluded(table)),
                }.get(kind)
                candidates = _dataset_candidates([base], scope)
                if not candidates:
                    continue
                (shape,) = candidates
                default = tuple(t for t in family_tables if t not in _OPT_IN)
                if kind in ("seam", "words"):
                    own = (table,) if table in family_tables else ()
                else:
                    own = tuple(
                        t for t in default or family_tables if kind != "excluded" or t != table
                    )
                held = _rows_held(rows, own, keys, model)
                state = _part_state(shape, roles, model, open_axes=open_axes, scope=scope)

                result = _settle(patched, state)

                case = (rows, kind, table, roles, open_axes, model, sorted(keys))
                unnamed = default or family_tables
                selected = eligible_datasets(index, shape_query(base, [], ()))
                alone = (
                    len(unnamed) <= 1
                    and set(selected) <= set(unnamed)
                    and (
                        kind == "plain"
                        or (kind in ("seam", "words") and table in _OPT_IN and own == unnamed)
                    )
                )
                if not held and alone:
                    assert result is None, case
                    assert not _minted(
                        state.shape_draft, state.bindings, roles, open_axes=open_axes
                    ).members, case
                    continue
                if not held:
                    assert result is not None, case
                    if kind == "plain" and not model:
                        assert result.no_data_reason == "variable_not_resolved", case
                    else:
                        assert result.no_data_reason == "qualifier_not_bound", case
                        assert result.unbound_qualifiers or result.unbound_sources, case
                    refused += 1
                    continue
                assert result is None, case
                read = _minted(state.shape_draft, state.bindings, roles, open_axes=open_axes)
                assert read.members, case
                assert read.members.keys() <= held, case
                assert read.elected in own, case
                admitted = _admitted(read, roles, rows)
                if isinstance(admitted, NoDataDraft):
                    assert read.identity is not None
                    if admitted.reason == "role_signature_incompatible":
                        with pytest.raises(RoleSignatureIncompatible):
                            _mint(read.identity, index)
                        assert stated_members(read.identity, None) is None, case
                        tied += 1
                    else:
                        assert admitted.reason == "role_incompatible", case
                        if not open_axes:
                            # No row places every bound role, so the mint keeps every row or refuses
                            # their role sets.
                            with contextlib.suppress(RoleSignatureIncompatible):
                                assert _mint(read.identity, index) == read.members, case
                        unplaced += 1
                    continue
                outcome = _minted(
                    state.shape_draft,
                    state.bindings,
                    roles,
                    open_axes=open_axes,
                    open_roles=admitted.open_axes,
                )
                assert outcome.identity is not None
                assert outcome.elected == read.elected, case
                declared = {axis for axis in admitted.names if axis in open_axes}
                set_aside += admitted.open_axes != declared
                minted = _mint(outcome.identity, index)
                assert minted == outcome.members, case
                assert minted.keys() == set(admitted.surviving_svs), case
                described = canonicalise_identity(outcome.identity)
                assert identity_dataset(described) == outcome.elected, case
                stated = stated_members(outcome.identity, None)
                assert stated is not None and stated.family is not None, case
                assert stated.family.digest == member_digest(outcome.members), case
                answered += 1
    assert answered > 800
    assert refused > 400
    assert tied
    assert unplaced
    assert set_aside
