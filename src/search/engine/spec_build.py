"""Assemble grounded Slot, Shape, `StatVar` and Spec objects. No LLM and no graph calls."""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import chain
from typing import TYPE_CHECKING, Literal, NamedTuple

from dfo_apis.search.binding.bind import slot_label
from dfo_apis.search.binding.source_code import stands_for_code
from dfo_apis.search.binding.whole_reading import (
    total_label,
    unread_whole_group,
    whole_groups_over_identity,
)
from dfo_apis.search.families.places import multilaterals
from dfo_apis.search.families.places.named_group import NamedGroup
from dfo_apis.search.families.series.member_facts import (
    ArcsMemberFacts,
    asserted_constraint_properties,
)
from dfo_apis.search.families.shape import (
    ShapeDraft,
    SlotKeyDraft,
    UpstreamSource,
    identity_shape_for,
    is_ratio_backed_sv,
)
from dfo_apis.search.families.values.measure_election import (
    StatedMembers,
    bound_source,
    identity_dataset,
    measure_without_price_basis,
    mint_sibling_identity,
    price_basis_sibling,
)
from dfo_apis.search.families.values.measure_families import (
    MeasurePartition,
    label_for_partition,
)
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.families.values.walked_members import (
    WalkedMembers,
    apply_slot_summability,
    spans_ratio_twins,
    stated_members,
)
from dfo_apis.search.models.spec.coverage import (
    Coverage,
    CoverageBare,
    CoverageBreadth,
    CoverageExact,
    Headline,
    HeldBack,
    YearsWithData,
)
from dfo_apis.search.models.spec.observations import (
    SpecObservations,
)
from dfo_apis.search.models.spec.options import (
    EntityOptions,
    FacetOptions,
    SlotOptions,
)
from dfo_apis.search.models.spec.resolved_facts import (
    DownloadFacts,
    MeasureAxisValue,
    OpenAxisValueCount,
    OpenConstraintAxisFact,
    ResolvedFacet,
    ResolvedScope,
    RoleAxisFact,
)
from dfo_apis.search.models.spec.spec import (
    ResolvedSpec,
)
from dfo_apis.search.models.spec.spec_id import (
    build_identity_projection,
    build_spec_identity,
    entity_role_key,
    slots_in_identity_order,
)
from dfo_apis.search.models.spec.trace import (
    ResolutionTrace,
    ResolvedFilter,
    ResolvedQualifier,
    TraceDefaultReading,
)
from dfo_apis.search.models.terms.entity import (
    Entity,
    EntityGroup,
    EntityRole,
    EntityRoleDirectional,
    EntityRoleSubject,
    ResolvedEntity,
)
from dfo_apis.search.models.terms.grammar import (
    BindingSet,
    BindingUnbound,
    BindingValue,
    DataCommonsRef,
    GraphRef,
    ProvenanceRef,
    RequestedWindow,
    SentenceToken,
    Shape,
    ShapeUpstream,
    Slot,
    SlotKey,
    SlotValue,
    SourceRef,
    TimeWindow,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityFacetBinding,
    IdentityFacetValueRequest,
    IdentityWindowRange,
)
from dfo_apis.search.models.terms.scope_window import WindowTooLong
from dfo_apis.search.models.terms.statvar import (
    DateRange,
    ResolvedStatVars,
    SourceCode,
    StatVar,
    StatVarSlotValue,
    served_date_range,
)
from dfo_apis.search.models.terms.vocab import (
    SCHEMA_VERSION,
    Confidence,
    QuantityForm,
)
from dfo_apis.search.reading.words.dates import DateRequest
from dfo_apis.search.retrieval.download import (
    answer_recent_parties,
    answer_years,
    composite_recent_parties,
    composite_years,
    converted_headline,
    download_facts,
    download_years,
    window_free,
)
from dfo_apis.search.retrieval.graph_reads.derive import upstream_source
from dfo_apis.search.retrieval.plans.held_back import held_back, plan_runs
from dfo_apis.search.retrieval.plans.plan_kinds import PairPlan, shared_year
from dfo_apis.search.retrieval.plans.read_plan import (
    NoYearsToRead,
    data_years,
    plan_years,
    read_in_years,
    role_years,
    served_dates,
    served_provenances,
    serves_continuation,
    stat_vars_with_points,
    unserved_entities,
    unserved_members,
)
from dfo_apis.search.retrieval.units.conversion import counted_conversion, served_facet_keys
from dfo_apis.search.retrieval.units.conversion_catalogue import current_conversion_catalogue
from dfo_apis.search.retrieval.units.departures import members_left_out
from dfo_apis.search.retrieval.units.rate_years import request_rate_years
from dfo_apis.search.runtime import answer_profile
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.scope.axes.basis import identity_window
from dfo_apis.search.scope.axes.provider import provider_total_code
from dfo_apis.search.scope.axes.region import (
    policy_members,
    region_residuals,
    without_residuals,
)
from dfo_apis.search.scope.axes.sector import sector_concept
from dfo_apis.search.scope.sources import SourceScope, admitted_refs, source_label
from dfo_apis.stores.specs.issued import IdentityVersion
from dfo_data_tools.description.text.blocks import ranked_values
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from dfo_data_tools.indexes.code_index.model.types import PartitionLabelMatch, PartyRow
from dfo_data_tools.indexes.code_index.views.labels import (
    PRICE_BASIS_AXIS,
    PRICES_BY_QUALIFIER,
    bound_code_label,
    compose_measure_label,
    identity_bound_refs,
)
from dfo_data_tools.indexes.code_index.views.party_kinds import party_split
from dfo_data_tools.indexes.origin_catalogue.tables.origins import ORIGINS
from dfo_data_tools.indexes.unit_words.price_basis import price_basis_option_label
from dfo_data_tools.platform.vocabulary.roles import role_key_axis
from search.engine.region.observations.party_totals import (
    definition_party_totals,
    retained_rows,
)
from search.engine.region.scope import stated_menus

if TYPE_CHECKING:
    from dfo_apis.search.families.series.member_facts import MemberFacts
    from dfo_apis.search.families.values.measure_election import ServedRows
    from dfo_apis.search.families.values.measure_families import OpenAxisFact
    from dfo_apis.search.models.spec.resolved_facts import (  # circular at runtime, safe under TYPE_CHECKING
        SpecAlternativeMeasure,
    )
    from dfo_apis.search.models.spec.spec import (  # circular at runtime, safe under TYPE_CHECKING
        Spec,
    )
    from dfo_apis.search.models.terms.vocab import (  # circular at runtime, safe under TYPE_CHECKING
        BindingKind,
        BindingProvenance,
    )
    from dfo_apis.search.retrieval.plans.plan_kinds import ReadPlan

    # Imported for its type alone: at runtime it closes an import cycle.
    from dfo_apis.search.scope.composite import CompositeMint
    from dfo_data_tools.indexes.code_index.model.query import CodeIndex
    from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
    from dfo_data_tools.platform.vocabulary.roles import RoleAxis


def pair_slot_drafts(
    slot_keys: Sequence[SlotKeyDraft], bindings: Sequence[SlotBindingDraft]
) -> list[tuple[SlotKeyDraft, SlotBindingDraft | None]]:
    """A slot without a constraint property takes the property-less draft on its axis, so a source
    binding reaches the source slot alone.
    """
    by_property = {b.property_dcid: b for b in bindings if b.property_dcid is not None}
    by_axis = {b.axis: b for b in bindings if b.property_dcid is None}
    return [
        (
            slot_key,
            by_property.get(slot_key.property_dcid)
            if slot_key.property_dcid is not None
            else by_axis.get(slot_key.axis),
        )
        for slot_key in slot_keys
    ]


def _source_slot_binding(binding_draft: SlotBindingDraft | None) -> BindingValue | BindingUnbound:
    """Must read the same draft as the family election (`bound_values.shape_query`), so the identity
    names the dataset the election used.
    """
    dcid = bound_source([binding_draft] if binding_draft is not None else [])
    if dcid is None:
        return BindingUnbound()
    dataset = get_index().datasets.get(dcid)
    ref = GraphRef(ref=dcid, label=dataset.label if dataset is not None else dcid)
    return BindingValue(value=SlotValue(ref=ref, value_kind="source"))


def with_served_provenance(slots: Sequence[Slot], provenances: Sequence[str]) -> list[Slot]:
    values = [
        SlotValue(ref=GraphRef(ref=dcid, label=source_label(dcid)), value_kind="source")
        for dcid in provenances
    ]
    binding = BindingValue(value=values[0]) if len(values) == 1 else BindingSet(values=values)
    if any(slot.key.axis == "source" for slot in slots):
        return [
            slot.model_copy(update={"binding": binding}) if slot.key.axis == "source" else slot
            for slot in slots
        ]
    return [
        *slots,
        Slot(key=SlotKey(axis="source", property=None, label="data source"), binding=binding),
    ]


def build_slot(
    slot_key_draft: SlotKeyDraft,
    binding_draft: SlotBindingDraft | None,
    grounded_values: list[GraphRef],
    *,
    property_ref: GraphRef | None = None,
    set_ref: GraphRef | None = None,
) -> Slot:
    slot_key = SlotKey(
        axis=slot_key_draft.axis,
        property=property_ref,
        label=slot_label(slot_key_draft),
    )

    if slot_key_draft.axis == "when":
        return Slot(key=slot_key, binding=BindingUnbound())
    if slot_key_draft.axis == "source":
        return Slot(key=slot_key, binding=_source_slot_binding(binding_draft))

    if binding_draft is None:
        return Slot(key=slot_key, binding=BindingUnbound())

    kind = binding_draft.kind

    vk = "entity" if slot_key_draft.axis == "where" else "enum_value"

    if kind == "value":
        if grounded_values:
            sv = SlotValue(ref=grounded_values[0], value_kind=vk)
        else:
            return Slot(key=slot_key, binding=BindingUnbound())
        return Slot(key=slot_key, binding=BindingValue(value=sv))

    if kind == "set":
        # Keep a single where value as `BindingValue` so its identity survives. Confirmed refs echo
        # the dcid on a label miss.
        if slot_key_draft.axis == "where" and len(grounded_values) == 1:
            sv = SlotValue(ref=grounded_values[0], value_kind="entity")
            return Slot(key=slot_key, binding=BindingValue(value=sv))
        if len(grounded_values) < 2:
            return Slot(key=slot_key, binding=BindingUnbound())
        slot_values = [SlotValue(ref=gv, value_kind=vk) for gv in grounded_values]
        return Slot(key=slot_key, binding=BindingSet(values=slot_values, set_ref=set_ref))

    if kind == "unbound":
        return Slot(key=slot_key, binding=BindingUnbound())

    if kind == "absent":
        # "absent" is unbound on the wire. `ResolvedSpec.inapplicable_slots` reports it.
        return Slot(key=slot_key, binding=BindingUnbound())


def inapplicable_property_dcid(
    slot_key_draft: SlotKeyDraft, binding_draft: SlotBindingDraft | None
) -> str | None:
    if binding_draft is None or binding_draft.kind != "absent":
        return None
    return slot_key_draft.property_dcid


def _resolved_entities(
    entities: list[Entity], *, parties: Mapping[str, PartyRow], datasets: Collection[str]
) -> list[ResolvedEntity]:
    resolved = []
    for e in entities:
        role = entity_role_key(e)
        axis = role_key_axis(role)
        row = parties.get(e.ref.ref) if axis is not None else None
        facts = (
            multilaterals.party_facts(row, axis=axis, parties=parties, datasets=datasets)
            if row is not None and axis is not None
            else None
        )
        resolved.append(
            ResolvedEntity(
                ref=e.ref.ref,
                label=e.ref.label,
                entity_type=e.entity_type.ref if e.entity_type else None,
                role=role,
                party_kind=facts.kind if facts is not None else None,
                party_class=facts.party_class if facts is not None else None,
                multilateral=(
                    facts.multilateral if facts is not None and axis == "origin" else None
                ),
                confidence=None,
            )
        )
    return resolved


def spec_named_groups(spec: Spec) -> tuple[NamedGroup, ...]:
    """Served groups' members come from the identity, because `resolved.entities` can collapse
    origin and destination.
    """
    entities = spec.definition.identity.entities
    alone = spec.resolved.named_alone
    groups_by_role = spec.resolved.entity_groups or {}
    group_totals = spec.resolved.group_totals

    def total(role: str, group: EntityGroup) -> str | None:
        # Both entries for a group include its total, so they stay one.
        if group.total is not None:
            return group.total
        return group_totals.get(role) if groups_by_role.get(role) == group else None

    named = [
        NamedGroup(
            label=group.label,
            dcid=group.ref,
            member_dcids=members,
            entity_type=group.entity_type,
            named_alone=frozenset(
                (r, d)
                for r, d in alone
                if r == role and d in members | region_residuals(group, members, get_index())
            ),
            total=total(role, group),
            group_id=group.group_id,
            whole_of=tuple(group.whole_of or ()),
            reported_apart=members == set(entities.get(role, ())) and role not in groups_by_role,
        )
        for role, group, members in spec.resolved.named_sets
    ]
    named.extend(
        NamedGroup(
            label=group.label,
            dcid=group.ref,
            member_dcids=frozenset(entities[role]),
            entity_type=group.entity_type,
            named_alone=frozenset((r, d) for r, d in alone if r == role and d in entities[role]),
            total=total(role, group),
            group_id=group.group_id,
            whole_of=tuple(group.whole_of or ()),
        )
        for role, group in groups_by_role.items()
    )
    return tuple(dict.fromkeys(named))


def role_named_sets(
    groups: Iterable[NamedGroup], entities: Iterable[Entity]
) -> tuple[tuple[str, EntityGroup, frozenset[str]], ...]:
    """Groups whose every member a role binds, alone or beside other places. A group whose node the
    role binds is served at that node, so it is not named here.
    """
    dcids_by_role: dict[str, set[str]] = {}
    for entity in entities:
        dcids_by_role.setdefault(entity_role_key(entity), set()).add(entity.ref.ref)
    distinct = tuple(dict.fromkeys(groups))
    return tuple(
        (
            role,
            EntityGroup(
                ref=group.dcid,
                label=group.label,
                entity_type=group.entity_type,
                group_id=group.group_id,
            ),
            group.member_dcids,
        )
        for role, dcids in dcids_by_role.items()
        for group in distinct
        if group.member_dcids and group.member_dcids <= dcids and group.dcid not in dcids
    )


def role_entity_groups(
    groups: Iterable[NamedGroup], entities: Iterable[Entity]
) -> dict[str, EntityGroup]:
    """A role takes a group only when its dcids are exactly the members or the total. Ties do not
    depend on request order.
    """
    groups = tuple(group for group in groups if not group.reported_apart)
    result: dict[str, EntityGroup] = {}
    for role, dcids in _dcids_by_role(entities).items():
        group = _role_group(groups, role, dcids)
        if group is not None:
            total = group.total if {group.total} == dcids else None
            result[role] = EntityGroup(
                ref=group.dcid,
                label=group.label if total is None else total_label(total),
                entity_type=group.entity_type,
                total=total,
                group_id=group.group_id,
                members=None if total is None else total_members(total),
                whole_of=list(group.whole_of) or None,
            )
    return result


def total_members(total: str) -> list[str] | None:
    """None where the index declares no group for `total` or the membership policy lists no members."""
    row = get_index().parties.get(total)
    if row is None or row.totals is None:
        return None
    return sorted(held) if (held := policy_members(row.totals)) else None


def with_side_classes(
    groups: Mapping[str, EntityGroup], *, dataset: str | None
) -> dict[str, EntityGroup]:
    """Whole-population groups state the party classes `dataset` publishes on their side."""
    by_side = get_index().side_classes
    result = dict(groups)
    for role, group in groups.items():
        axis = role_key_axis(role)
        if not group.whole_of or axis is None or dataset is None:
            continue
        classes = sorted(by_side.get((axis, dataset), ()))
        result[role] = group.model_copy(update={"side_classes": classes or None})
    return result


def with_multilateral_holdings(
    groups: Mapping[str, EntityGroup], *, index: CodeIndex, datasets: Collection[str]
) -> dict[str, EntityGroup]:
    """State whether each provider group's total or whole population includes a multilateral."""
    result = dict(groups)
    for role, group in groups.items():
        if role_key_axis(role) != "origin":
            continue
        if group.members is not None:
            holds = multilaterals.holds_multilaterals(
                group.members, parties=index.parties, datasets=datasets
            )
        elif group.whole_of:
            holds = "official" in group.whole_of and multilaterals.side_holds_multilaterals(
                "origin", index=index, datasets=datasets
            )
        else:
            continue
        result[role] = group.model_copy(update={"holds_multilaterals": holds})
    return result


def role_group_totals(
    groups: Iterable[NamedGroup], entities: Iterable[Entity]
) -> tuple[tuple[str, str], ...]:
    """The total of each role read as its members. A role that binds the total itself is omitted."""
    groups = tuple(groups)
    result: list[tuple[str, str]] = []
    for role, dcids in _dcids_by_role(entities).items():
        group = _role_group(groups, role, dcids)
        if group is not None and group.total is not None and {group.total} != dcids:
            result.append((role, group.total))
    return tuple(result)


def _dcids_by_role(entities: Iterable[Entity]) -> dict[str, set[str]]:
    dcids_by_role: dict[str, set[str]] = {}
    for entity in entities:
        dcids_by_role.setdefault(entity_role_key(entity), set()).add(entity.ref.ref)
    return dcids_by_role


def _role_group(groups: Sequence[NamedGroup], role: str, dcids: set[str]) -> NamedGroup | None:
    """Members match with or without the residual buckets a summed group binds beside them."""
    members = set(without_residuals(dcids, get_index(), axis=role_key_axis(role))) or dcids
    matches = [g for g in groups if g.member_dcids in (dcids, members) or {g.total} == dcids]
    if not matches:
        return None
    return min(matches, key=lambda g: (g.dcid is None, g.dcid or "", g.label))


def entity_from_resolved(re: ResolvedEntity) -> Entity:
    """Role-property provenance is absent on the wire and restored as a placeholder, which identity
    does not read.
    """
    ref = GraphRef(ref=re.ref, label=re.label or re.ref)
    entity_type = GraphRef(ref=re.entity_type, label=re.entity_type) if re.entity_type else None
    role: EntityRole
    if re.role == "observationAbout":
        role = EntityRoleSubject()
    else:
        role = EntityRoleDirectional(role=GraphRef(ref=re.role, label=re.role), axis=re.role)
    return Entity(ref=ref, entity_type=entity_type, role=role)


def _resolved_stat_vars(
    stat_vars: Sequence[StatVar],
    *,
    member_count: int | None,
    member_count_exact: bool,
    stated: StatedMembers | None,
    identity: BaseIdentity,
    provenance: str | None,
    per_series_members: list[GraphRef] | None = None,
) -> ResolvedStatVars:
    """A source code is `exact` when a part naming it would accept this Spec as its answer."""
    index = get_index()
    served = {sv.ref.ref for sv in stat_vars}
    return ResolvedStatVars(
        member_count=member_count if member_count is not None else len(stat_vars),
        member_count_exact=member_count_exact,
        served_count=stated.served_count if stated is not None else None,
        data_date_range=served_date_range(stat_vars),
        source_codes=[
            SourceCode(
                provenance=holder,
                code=code,
                exact=stands_for_code(
                    code,
                    provenance=holder,
                    identity=identity,
                    served=served,
                    read=provenance,
                    index=index,
                ),
            )
            for holder, code in sorted(
                {pair for dcid in served for pair in index.source_codes_of(dcid)}
            )
        ],
        per_series_members=per_series_members,
    )


def _per_series_members(
    stat_vars: Sequence[StatVar],
    facets: Mapping[str, ResolvedFacet] | None,
    plans: Sequence[ReadPlan],
) -> list[GraphRef] | None:
    """The served members, only where a facet is selected per series and the preview does not name
    them all.
    """
    if (
        not plans
        or not answer_profile.current().unshown_left_out
        or all(facet.selection != "per_series" for facet in (facets or {}).values())
    ):
        return None
    served = {
        dcid
        for plan in plans
        for dcid in (
            (series.stat_var for series in plan.served)
            if isinstance(plan, PairPlan)
            else stat_vars_with_points(plan)
        )
    }
    return [sv.ref for sv in stat_vars if sv.ref.ref in served]


def bind_when_slot(slots: list[Slot], *, window: TimeWindow | None) -> list[Slot]:
    if window is None:
        return slots
    result = []
    for slot in slots:
        if slot.key.axis == "when":
            sv = SlotValue(ref=None, value_kind="time_window", time_window=window)
            slot = slot.model_copy(update={"binding": BindingValue(value=sv)})
        result.append(slot)
    return result


def elected_sources(sources: list[ProvenanceRef], identity: BaseIdentity) -> list[ProvenanceRef]:
    """Narrow sources to the family's elected dataset, under its declared label."""
    dataset = identity_dataset(identity)
    if dataset is None:
        return sources
    observed = next((source for source in sources if source.ref == dataset), None)
    if observed is None:
        return []
    return [observed.model_copy(update={"label": get_index().datasets[dataset].label})]


def shape_data_commons(members: Iterable[str]) -> list[DataCommonsRef]:
    catalogue = current_catalogue()
    held = {origin.id for member in members for origin in catalogue.data_commons(member)}
    return [
        DataCommonsRef(id=origin.id, label=origin.label)
        for origin in ORIGINS.values()
        if origin.id in held
    ]


def _shape_upstream(upstream: UpstreamSource | None) -> ShapeUpstream | None:
    if upstream is None:
        return None
    return ShapeUpstream(
        source=SourceRef(ref=upstream.source.ref, label=upstream.source.label),
        data_commons=DataCommonsRef(id=upstream.data_commons.id, label=upstream.data_commons.label),
    )


def build_shape_model(
    shape_draft: ShapeDraft,
    slot_keys: list[SlotKey],
    five_tuple_refs: dict[str, GraphRef],
    member_count: int,
    *,
    members: Sequence[str] | None,
) -> Shape:
    """`members` is None before materialise. A shape with members must already name one denominator."""
    assert members is None or not spans_ratio_twins(shape_draft), (
        f"shape {shape_draft.shape_id!r} spans ratio twins; no identity names one denominator"
    )

    measure_value_labels = {row.dcid: row.label for row in get_measure_index().values}

    def _tuple_ref(dcid: str | None) -> GraphRef | None:
        """None where the SV does not assert the component, so no ref is made up for an absent arc."""
        if not dcid:
            return None
        if ref := five_tuple_refs.get(dcid):
            return ref
        if (measure_label := measure_value_labels.get(dcid)) is not None:
            return GraphRef(ref=dcid, label=measure_label)
        return GraphRef(ref=dcid, label=dcid)

    pop_ref = _tuple_ref(shape_draft.pop_type_dcid)
    meas_ref = _tuple_ref(shape_draft.meas_prop_dcid)
    stat_ref = _tuple_ref(shape_draft.stat_type_dcid)
    qual_ref = _tuple_ref(shape_draft.meas_qual_dcid)
    denom_ref = _tuple_ref(shape_draft.meas_denom_dcid)

    # Ratio suffixes do not fit sibling construction's grammar, so refinement is off for those
    # shapes.
    is_standard_ratio = any(is_ratio_backed_sv(sv) for sv in (shape_draft.sv_arc_facts or {}))
    refine_supported = not is_standard_ratio

    return Shape(
        shape_id=shape_draft.shape_id,
        label=shape_draft.label,
        population_type=pop_ref,
        measured_property=meas_ref,
        stat_type=stat_ref,
        measurement_qualifier=qual_ref,
        measurement_denominator=denom_ref,
        measurement_denominator_unresolved=shape_draft.meas_denom_unresolved,
        slot_keys=slot_keys,
        member_count=member_count,
        refine_supported=refine_supported,
        data_commons=shape_data_commons(members or ()),
        upstream=_shape_upstream(upstream_source(members or ())),
    )


def identity_shape_from_wire(shape: Shape) -> dict:
    return identity_shape_for(
        pop_type_dcid=shape.population_type.ref if shape.population_type else None,
        meas_prop_dcid=shape.measured_property.ref if shape.measured_property else None,
        stat_type_dcid=shape.stat_type.ref if shape.stat_type else None,
        meas_qual_dcid=shape.measurement_qualifier.ref if shape.measurement_qualifier else None,
        meas_denom_dcid=shape.measurement_denominator.ref
        if shape.measurement_denominator
        else None,
        meas_denom_unresolved=shape.measurement_denominator_unresolved,
    )


def build_stat_vars(
    sv_refs: list[GraphRef],
    shape_id: str,
    slots: list[Slot],
    *,
    plan: ReadPlan | None = None,
    destination_confirmed: set[str] | None = None,
    arcs_by_sv: Mapping[str, dict | None] | None = None,
    member_facts: Mapping[str, MemberFacts] | None = None,
) -> list[StatVar]:
    """A member with no arcs has null `constraint_properties`, since `[]` would read as the family's
    root.

    Raises:
        ValueError: not exactly one of `arcs_by_sv` and `member_facts` is given.
    """
    if (arcs_by_sv is None) == (member_facts is None):
        raise ValueError("build_stat_vars requires exactly one of arcs_by_sv or member_facts")
    candidate_slot_values: list[tuple[SlotKey, SlotValue]] = []
    for slot in slots:
        if slot.key.axis in ("when", "source", "where"):
            continue
        binding = slot.binding
        if isinstance(binding, BindingValue):
            candidate_slot_values.append((slot.key, binding.value))
        elif isinstance(binding, BindingSet):
            candidate_slot_values.extend((slot.key, sv) for sv in binding.values)

    served = served_dates(plan) if plan is not None else {}
    stat_vars: list[StatVar] = []
    for sv_ref in sv_refs:
        date_range: DateRange | None = None
        confirmed_at_destination: bool | None = None

        if (dates := served.get(sv_ref.ref)) is not None:
            date_range = DateRange(start=dates[0], end=dates[1])

        if destination_confirmed is not None:
            confirmed_at_destination = sv_ref.ref in destination_confirmed

        if member_facts is not None:
            sv_member = member_facts.get(sv_ref.ref)
        else:
            sv_arcs = (arcs_by_sv or {}).get(sv_ref.ref)
            sv_member = ArcsMemberFacts(sv_arcs) if sv_arcs is not None else None
        sv_constraints = sv_member.read_constraints() if sv_member is not None else {}
        asserted = asserted_constraint_properties(sv_member) if sv_member is not None else None
        sv_constraint_properties = sorted(asserted) if asserted is not None else None
        sv_slot_values = [
            StatVarSlotValue(key=key, value=value)
            for key, value in candidate_slot_values
            if key.property is not None
            and value.ref is not None
            and sv_constraints.get(key.property.ref) == value.ref.ref
        ]

        stat_vars.append(
            StatVar(
                ref=sv_ref,
                shape_id=shape_id,
                slot_values=sv_slot_values,
                constraint_properties=sv_constraint_properties,
                data_date_range=date_range,
                data_confirmed_at_destination=confirmed_at_destination,
            )
        )

    return stat_vars


def _menu_siblings(
    partition: MeasurePartition, siblings: Sequence[MeasurePartition]
) -> tuple[list[MeasurePartition], list[tuple[MeasurePartition, str]]]:
    """Split `siblings` into the measure menu and price-basis unit options. One menu entry per
    measure, preferring `partition`'s price basis.
    """
    elected_basis = dict(partition.values).get(PRICE_BASIS_AXIS)
    menu: dict[tuple[tuple[str, str | None], ...], MeasurePartition] = {}
    unit_options: list[tuple[MeasurePartition, str]] = []
    for sibling in siblings:
        if (basis := price_basis_sibling(partition, sibling)) is not None:
            unit_options.append((sibling, basis))
            continue
        measure = measure_without_price_basis(sibling)
        kept = menu.get(measure)
        if kept is None or (
            dict(sibling.values).get(PRICE_BASIS_AXIS) == elected_basis
            and dict(kept.values).get(PRICE_BASIS_AXIS) != elected_basis
        ):
            menu[measure] = sibling
    return list(menu.values()), unit_options


def _measure_alternatives(
    identity: BaseIdentity,
    partition: MeasurePartition | None,
    siblings: Sequence[MeasurePartition],
    served_rows: Callable[[BaseIdentity], ServedRows | None] | None = None,
) -> tuple[list[SpecAlternativeMeasure] | None, MeasureLabel]:
    """Siblings without authored labels or served rows are omitted. A price-basis option drops the
    unit request, so it serves the basis it names.
    """
    from dfo_apis.search.models.spec.resolved_facts import (
        SpecAlternativeMeasure,
    )
    from dfo_apis.search.models.terms.definition import (
        SpecDefinition,
    )

    if partition is None:
        return None, NO_MEASURE_LABEL
    measure_index = get_measure_index()
    axes, labels, values = measure_index.axes, measure_index.partition_labels, measure_index.values
    menu, unit_options = _menu_siblings(partition, siblings)
    alternatives: list[SpecAlternativeMeasure] = []
    entries: list[tuple[MeasurePartition, Literal["what", "unit"], str | None]] = [
        *((sibling, "what", None) for sibling in menu),
        *((sibling, "unit", basis) for sibling, basis in unit_options),
    ]
    for sibling_partition, axis, basis in entries:
        sibling = mint_sibling_identity(
            identity if basis is None else _without_unit_request(identity),
            sibling_partition,
            axes,
            labels,
        )
        if sibling.label is None:
            continue
        sibling_label = partition_bound_code_label(
            sibling.label, sibling_partition, sibling.identity
        )
        counted = served_rows(sibling.identity) if served_rows is not None else None
        if counted is not None and counted.rows == 0:
            continue
        alternatives.append(
            SpecAlternativeMeasure(
                definition=SpecDefinition(spec_id=sibling.spec_id, identity=sibling.identity),
                label=(
                    compose_measure_label(sibling_label, values)
                    if basis is None
                    else price_basis_option_label(PRICES_BY_QUALIFIER[basis])
                ),
                axis=axis,
                measure_axis_values=measure_axis_values(sibling_partition),
                served_rows=counted.rows if counted is not None else None,
                served_rows_exact=counted.exact if counted is not None else None,
            )
        )
    return alternatives, measure_label_for_partition(partition, identity=identity)


def _without_unit_request(identity: BaseIdentity) -> BaseIdentity:
    """`identity` without its unit request, which would force the requested basis or a refusal on a
    sibling.
    """
    facets = identity.facets or {}
    if not isinstance(facets.get("unit"), IdentityFacetValueRequest):
        return identity
    kept = {axis: binding for axis, binding in facets.items() if axis != "unit"}
    return identity.model_copy(update={"facets": kept or None})


class MeasureLabel(NamedTuple):
    text: str | None
    axes: list[str]
    named_values: tuple[tuple[str, str], ...]


NO_MEASURE_LABEL = MeasureLabel(None, [], ())


def measure_label_for_partition(
    partition: MeasurePartition | None, *, identity: BaseIdentity | None = None
) -> MeasureLabel:
    """The partition's composed label, without price basis, which the byline's unit token states.

    The axes do include price basis, so that no how clause repeats the native value.
    """
    if partition is None:
        return NO_MEASURE_LABEL
    measure_index = get_measure_index()
    partition_match = label_for_partition(partition, measure_index.partition_labels)
    if partition_match is None:
        return NO_MEASURE_LABEL
    if identity is not None:
        partition_match = partition_bound_code_label(partition_match, partition, identity)
    return MeasureLabel(
        compose_measure_label(partition_match, measure_index.values),
        [axis for axis, value in partition.values if value is not None],
        partition_match.named_values,
    )


def partition_bound_code_label(
    match: PartitionLabelMatch, partition: MeasurePartition, identity: BaseIdentity
) -> PartitionLabelMatch:
    """Rename `match` with the short name of a code bound alone on its measure-naming system."""
    return bound_code_label(
        match,
        identity_bound_refs(identity.model_dump(mode="json", exclude_none=True)),
        index=get_index(),
        members=partition.members,
    )


def measure_axis_values(partition: MeasurePartition) -> list[MeasureAxisValue]:
    """Raises `KeyError` for a value the measure index never declared."""
    labels = {value.dcid: value.label for value in get_measure_index().values}
    return [
        MeasureAxisValue(axis=axis, value=GraphRef(ref=value, label=labels[value]))
        for axis, value in partition.values
        if value is not None
    ]


def _open_axis_facts(
    axes: Sequence[OpenAxisFact],
) -> list[OpenConstraintAxisFact] | None:
    """Project constraint axes, None when there are none. An axis appears even with no declared
    values, and a single value only for a constant axis.
    """
    if not axes:
        return None
    index = get_index()

    def _value_ref(axis: OpenAxisFact, dcid: str) -> GraphRef:
        code_row = index.code_by_dcid(dcid)
        label = code_row.label if code_row is not None else axis.value_names.get(dcid, dcid)
        return GraphRef(ref=dcid, label=label)

    facts: list[OpenConstraintAxisFact] = []
    for axis in axes:
        varies = len(axis.values) > 1
        counts = axis.value_counts()
        refs = {dcid: _value_ref(axis, dcid) for dcid in counts}
        value = None
        if not varies and counts:
            (only_value,) = counts
            value = refs[only_value]
        facts.append(
            OpenConstraintAxisFact(
                property=axis.property,
                varies=varies,
                value=value,
                distinct_count=len(counts),
                undeclared_count=axis.undeclared_count,
                values=[
                    OpenAxisValueCount(value=refs[dcid], count=count)
                    for dcid, count in ranked_values(
                        counts.items(), labels={dcid: ref.label for dcid, ref in refs.items()}
                    )
                ],
            )
        )
    return facts


@dataclass(frozen=True, slots=True)
class RoleAxisFactInput:
    """`member_dcids` is None when deriving the population would need another graph read."""

    role: RoleAxis
    member_dcids: frozenset[str] | None


def _role_axis_facts(
    facts: Sequence[RoleAxisFactInput],
    *,
    parties: Mapping[str, PartyRow],
    datasets: Collection[str],
) -> list[RoleAxisFact] | None:
    """Project open role axes, None without facts. A missing population leaves `member_count` None
    and `members_available` False.
    """
    if not facts:
        return None
    stated: list[RoleAxisFact] = []
    for fact in facts:
        stated_fact = RoleAxisFact(
            role=fact.role,
            member_count=None,
            members_available=fact.member_dcids is not None,
            holds_multilaterals=_axis_holds_multilaterals(fact, parties=parties, datasets=datasets),
        )
        if fact.member_dcids is not None:
            stated_fact = stated_fact.counting(
                party_split(fact.member_dcids, axis=fact.role, parties=parties, datasets=datasets)
            )
        stated.append(stated_fact)
    return stated


def _axis_holds_multilaterals(
    fact: RoleAxisFactInput, *, parties: Mapping[str, PartyRow], datasets: Collection[str]
) -> bool | None:
    if fact.role != "origin":
        return None
    if fact.member_dcids is None:
        return multilaterals.side_holds_multilaterals(
            "origin", index=get_index(), datasets=datasets
        )
    return multilaterals.holds_multilaterals(fact.member_dcids, parties=parties, datasets=datasets)


def _shared_qualifiers(
    measure_label: MeasureLabel,
    slots: Sequence[Slot],
    open_axis_facts: Sequence[OpenConstraintAxisFact] | None,
    *,
    index: CodeIndex,
) -> tuple[list[str], list[str]]:
    """(shape label, concept label) qualifiers. Only the concept list keeps values the measure label
    names.
    """
    covered = set(measure_label.axes)
    named = set(measure_label.named_values)
    shown: list[str] = []
    concept: list[str] = []
    for slot in slots:
        prop = slot.key.property
        if prop is None or prop.ref in covered:
            continue
        binding = slot.binding
        if isinstance(binding, BindingValue) and binding.value.ref is not None:
            covered.add(prop.ref)
            if (prop.ref, binding.value.ref.ref) not in named:
                shown.append(binding.value.ref.label)
            concept.append(_concept_value_label(prop.ref, binding.value.ref, index))
        elif isinstance(binding, BindingSet) and (label := _set_label(binding)) is not None:
            covered.add(prop.ref)
            shown.append(label)
            concept.append(label)
    for fact in open_axis_facts or ():
        if fact.property in covered or fact.varies or fact.value is None:
            continue
        covered.add(fact.property)
        if (fact.property, fact.value.ref) not in named:
            shown.append(fact.value.label)
        concept.append(fact.value.label)
    return _distinct_labels(shown), _distinct_labels(concept)


def _distinct_labels(labels: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    distinct: list[str] = []
    for label in labels:
        if (folded := label.casefold()) not in seen:
            seen.add(folded)
            distinct.append(label)
    return distinct


def _concept_value_label(prop: str, ref: GraphRef, index: CodeIndex) -> str:
    total = provider_total_code(prop, ref.ref, index)
    row = index.code_by_dcid(total) if total not in (None, ref.ref) else None
    return row.label if row is not None else ref.label


def _composed_shape_label(measure_label: str | None, qualifiers: Sequence[str]) -> str | None:
    if not qualifiers:
        return measure_label
    joined = ", ".join(qualifiers)
    if measure_label is None:
        return joined
    if measure_label.endswith(")"):
        return f"{measure_label[:-1]}, {joined})"
    return f"{measure_label} ({joined})"


def _published_tables(provenance: ResolvedFacet | None, index: CodeIndex) -> str | None:
    if provenance is None or provenance.ref is None:
        return None
    declared = index.datasets.get(provenance.ref)
    return declared.label if declared is not None else provenance.label


def _set_label(binding: BindingSet) -> str | None:
    """None when a member has no reference."""
    if binding.set_ref is not None:
        return binding.set_ref.label
    labels = [value.ref.label for value in binding.values if value.ref is not None]
    if len(labels) < len(binding.values):
        return None
    return f"{', '.join(labels[:-1])} and {labels[-1]}"


def _check_provenance_disjoint(
    text_recognized_properties: frozenset[str],
    measure_elected_properties: frozenset[str],
    defaulted_properties: frozenset[str],
) -> None:
    overlap = text_recognized_properties & measure_elected_properties
    if overlap:
        raise ValueError(
            "text_recognized_properties and measure_elected_properties overlap "
            f"on {sorted(overlap)!r}; the sets are disjoint by construction and "
            "an overlap is a caller bug"
        )
    overlap = defaulted_properties & (text_recognized_properties | measure_elected_properties)
    if overlap:
        raise ValueError(
            "defaulted_properties overlaps text_recognized_properties or "
            f"measure_elected_properties on {sorted(overlap)!r}; the three sets "
            "are disjoint by construction and an overlap is a caller bug"
        )


def _wire_shape_label(
    shape: Shape,
    *,
    measure_partition: MeasurePartition | None,
    measure_label: str | None,
    qualifiers: Sequence[str],
    stat_vars: list[StatVar],
) -> Shape:
    """Label `shape` for the members the reading serves. A label equal to its dcid is no name."""
    if measure_partition is None:
        if len(stat_vars) != 1:
            return shape
        served = stat_vars[0].ref
        if served.label == served.ref:
            return shape
        return shape.model_copy(update={"label": served.label})
    composed_label = _composed_shape_label(measure_label, qualifiers)
    if composed_label is not None:
        return shape.model_copy(update={"label": composed_label})
    partition_members = set(measure_partition.members)
    served_donor = next((sv for sv in stat_vars if sv.ref.ref in partition_members), None)
    if served_donor is not None:
        return shape.model_copy(update={"label": served_donor.ref.label})
    return shape


def _build_slot_filters(
    slots: list[Slot],
    *,
    text_recognized_properties: frozenset[str],
    grouped_properties: frozenset[str],
    measure_elected_properties: frozenset[str],
    defaulted_properties: frozenset[str],
) -> list[ResolvedFilter]:
    slot_filters: list[ResolvedFilter] = []
    for slot in slots:
        binding = slot.binding
        refs: list[GraphRef] = []
        if isinstance(binding, BindingValue) and binding.value.ref:
            refs = [binding.value.ref]
        elif isinstance(binding, BindingSet):
            refs = [sv.ref for sv in binding.values if sv.ref]

        kind: BindingKind = binding.kind  # type: ignore[assignment]
        prop_dcid = slot.key.property.ref if slot.key.property is not None else None
        provenance: BindingProvenance
        if prop_dcid is not None and prop_dcid in grouped_properties:
            provenance = "declared_grouping"
        elif prop_dcid is not None and prop_dcid in text_recognized_properties:
            provenance = "text_recognized"
        elif prop_dcid is not None and prop_dcid in measure_elected_properties:
            provenance = "measure_elected"
        elif prop_dcid is not None and prop_dcid in defaulted_properties:
            provenance = "declared_default"
        else:
            provenance = "binder"

        slot_filters.append(
            ResolvedFilter(key=slot.key, binding_kind=kind, refs=refs, provenance=provenance)
        )
    return slot_filters


@dataclass(frozen=True)
class AnswerIdentity:
    """What `build_spec` derives from the answer before it reads any option."""

    spec_id: str
    identity: BaseIdentity
    slots: list[Slot]
    facets: dict[str, ResolvedFacet] | None
    hashed_entities: list[Entity]
    resolved_sources: list[ProvenanceRef]
    named_groups: tuple[NamedGroup, ...]
    entity_groups: dict[str, EntityGroup]
    served_datasets: frozenset[str]


def _restate_whole_groups(
    named_groups: tuple[NamedGroup, ...], entities: list[Entity], identity: BaseIdentity
) -> tuple[NamedGroup, ...]:
    """Read whole populations again over `identity`, as a resubmit does. Only roles the request
    named or was offered as a whole are read.
    """
    wholes = tuple(group for group in named_groups if group.whole_of)
    if not wholes:
        return named_groups
    dcids_by_role = _dcids_by_role(entities)
    roles = {
        role: group
        for role, dcids in dcids_by_role.items()
        if (group := _role_group(wholes, role, dcids)) is not None
    }
    read = whole_groups_over_identity(identity, roles)
    unread = (
        plain
        for role in sorted(roles.keys() - read.keys())
        if (plain := unread_whole_group(roles[role], dcids_by_role[role])) is not None
    )
    return (
        *(group for group in named_groups if not group.whole_of),
        *unread,
        *(read[role] for role in sorted(read)),
    )


def answer_identity(
    shape: Shape,
    slots: list[Slot],
    stat_vars: list[StatVar],
    entities: list[Entity],
    *,
    identity_version: IdentityVersion,
    identity_entities: list[Entity] | None,
    open_roles: Collection[RoleAxis],
    requested_window: RequestedWindow | None,
    facet_bindings: dict[str, IdentityFacetBinding] | None,
    facets: dict[str, ResolvedFacet] | None,
    resolved_sources: list[ProvenanceRef] | None,
    plan: ReadPlan | None,
    pin_scope: SourceScope | None,
    named_groups: Iterable[NamedGroup],
) -> AnswerIdentity:
    """The identity `build_spec` mints, read before options are counted so that scope can be decided
    before the preview launches.
    """
    if pin_scope is not None and (served := served_provenances(plan)):
        slots = with_served_provenance(
            slots, admitted_refs(served, scope=pin_scope, code_index=get_index())
        )
        if facets is not None and (provenance_facet := facets.get("provenance")) is not None:
            facets = {
                **facets,
                "provenance": provenance_facet.model_copy(update={"basis": "bound"}),
            }

    hashed_entities = identity_entities if identity_entities is not None else entities
    spec_id, identity_doc = build_spec_identity(
        identity_shape_from_wire(shape),
        slots,
        identity_version=identity_version,
        entities=hashed_entities,
        open_roles=open_roles,
        requested_window=requested_window,
        explicit_facets=facet_bindings,
        sources=[source.ref for source in resolved_sources or ()],
    )
    named_groups = _restate_whole_groups(tuple(named_groups), hashed_entities, identity_doc)
    index = get_index()
    served_datasets = index.statvar_provenances(sv.ref.ref for sv in stat_vars)
    entity_groups = with_multilateral_holdings(
        with_side_classes(
            role_entity_groups(named_groups, hashed_entities),
            dataset=identity_dataset(identity_doc),
        ),
        index=index,
        datasets=served_datasets,
    )
    return AnswerIdentity(
        spec_id=spec_id,
        identity=identity_doc,
        slots=slots,
        facets=facets,
        hashed_entities=hashed_entities,
        resolved_sources=elected_sources(resolved_sources or [], identity_doc),
        named_groups=named_groups,
        entity_groups=entity_groups,
        served_datasets=served_datasets,
    )


def _served_window(years: tuple[int, int] | None, identity: BaseIdentity) -> range | None:
    """The observed years clipped to the identity's requested range, None when unknown."""
    if years is None:
        return None
    first, last = years
    window = identity.requested_window
    if isinstance(window, IdentityWindowRange):
        first = first if window.start_year is None else max(first, window.start_year)
        last = last if window.end_year is None else min(last, window.end_year)
    return range(first, last + 1)


def build_spec(
    shape: Shape,
    slots: list[Slot],
    stat_vars: list[StatVar],
    entities: list[Entity],
    coverage: Coverage,
    *,
    identity_version: IdentityVersion,
    headline: Headline | None = None,
    coverage_stamp: str | None = None,
    resolved_sources: list[ProvenanceRef] | None = None,
    available_at_place: bool | None = None,
    confidence: Confidence | None = None,
    slot_options: list[SlotOptions] | None = None,
    entity_options: list[EntityOptions] | None = None,
    facet_options: list[FacetOptions] | None = None,
    observations: SpecObservations | None = None,
    requested_window: RequestedWindow | None = None,
    identity_entities: list[Entity] | None = None,
    open_roles: Collection[RoleAxis],
    inapplicable_slots: list[str] | None = None,
    unresolved_slots: list[str] | None = None,
    rendered_sentence: str | None = None,
    sentence_plan: list[SentenceToken] | None = None,
    facet_bindings: dict[str, IdentityFacetBinding] | None = None,
    facets: dict[str, ResolvedFacet] | None = None,
    equivalent_readings: list[Spec] | None = None,
    scope: ResolvedScope | None = None,
    text_recognized_properties: frozenset[str] = frozenset(),
    grouped_properties: frozenset[str] = frozenset(),
    query_qualifiers: list[ResolvedQualifier] | None = None,
    default_reading: TraceDefaultReading | None = None,
    stated_form: QuantityForm | None = None,
    measure_elected_properties: frozenset[str],
    defaulted_properties: frozenset[str] = frozenset(),
    measure_partition: MeasurePartition | None = None,
    measure_siblings: Sequence[MeasurePartition] = (),
    open_axis_facts: Sequence[OpenAxisFact] = (),
    role_axis_facts: Sequence[RoleAxisFactInput] = (),
    stat_vars_member_count: int | None = None,
    stat_vars_member_count_exact: bool = True,
    walked: WalkedMembers | None = None,
    plan: ReadPlan | None = None,
    member_plans: Sequence[ReadPlan] = (),
    preview_years: frozenset[int] | None = None,
    named_groups: Iterable[NamedGroup] = (),
    coverage_index: CoverageIndex | None = None,
    measure_served_rows: Callable[[BaseIdentity], ServedRows | None] | None = None,
    pin_scope: SourceScope | None = None,
    answer: AnswerIdentity | None = None,
    scope_settled: bool = True,
    composite: CompositeMint | None,
) -> Spec:
    """Assemble a Spec with a deterministic `spec_id`.

    Pass `answer` only if `answer_identity` computed it from these same arguments. Scope, qualifiers
    and slot provenance never feed identity. `pin_scope` binds the source slot to what `plan`
    serves. Where `scope_settled` is False, no count of the whole is stated as exact.

    With `composite`, the arguments describe its table identity, and the Spec is minted under the
    composite's. `identity_entities` is hashed in place of `entities`, which can collapse origin and
    destination. `plan` is the read plan under the request's facet filter.
    """
    from dfo_apis.search.models.spec.spec import (
        Spec,
    )
    from dfo_apis.search.models.terms.definition import (
        SpecDefinition,
    )

    _check_provenance_disjoint(
        text_recognized_properties, measure_elected_properties, defaulted_properties
    )
    if not grouped_properties <= text_recognized_properties:
        raise ValueError(
            f"grouped_properties {sorted(grouped_properties - text_recognized_properties)!r} "
            "are not text-recognised; a grouping binds only what the text named"
        )

    named_groups = tuple(named_groups)
    if answer is None:
        answer = answer_identity(
            shape,
            slots,
            stat_vars,
            entities,
            identity_version=identity_version,
            identity_entities=identity_entities,
            open_roles=open_roles,
            requested_window=requested_window,
            facet_bindings=facet_bindings,
            facets=facets,
            resolved_sources=resolved_sources,
            plan=plan,
            pin_scope=pin_scope,
            named_groups=named_groups,
        )
    spec_id, identity_doc = answer.spec_id, answer.identity
    named_groups = answer.named_groups
    slots, facets, hashed_entities = answer.slots, answer.facets, answer.hashed_entities
    entity_groups = answer.entity_groups
    index = get_index()
    served_datasets = answer.served_datasets
    definition = (
        SpecDefinition(spec_id=spec_id, identity=identity_doc)
        if composite is None
        else SpecDefinition(spec_id=composite.spec_id, identity=composite.identity)
    )
    slots = slots_in_identity_order(slots, identity_doc)
    stated = stated_members(identity_doc, walked)
    # The admitted population can include members that assert slots the identity leaves out, so the
    # stated family wins.
    if stated is not None and stated.family is not None:
        shape = shape.model_copy(
            update={"member_digest": stated.family.digest, "member_count": stated.family.count}
        )
    elif shape.member_digest is not None:
        shape = shape.model_copy(update={"member_digest": None})

    alternative_measures, measure_label = _measure_alternatives(
        identity_doc, measure_partition, measure_siblings, measure_served_rows
    )
    elected_axis_values = (
        measure_axis_values(measure_partition)
        if measure_partition is not None and measure_label.text is not None
        else []
    )
    resolved_open_axis_facts = _open_axis_facts(
        [axis for axis in open_axis_facts if not axis.bound]
    )
    bound_axis_facts = _open_axis_facts(
        [axis for axis in open_axis_facts if axis.bound and len(axis.values) > 1]
    )
    resolved_role_axis_facts = _role_axis_facts(
        role_axis_facts, parties=index.parties, datasets=served_datasets
    )

    # Identity is minted before the display label is composed.
    qualifiers, concept_qualifiers = (
        _shared_qualifiers(measure_label, slots, resolved_open_axis_facts, index=index)
        if measure_partition is not None
        else ([], [])
    )
    wire_shape = _wire_shape_label(
        shape,
        measure_partition=measure_partition,
        measure_label=measure_label.text,
        qualifiers=qualifiers,
        stat_vars=stat_vars,
    )

    resolved_entity_refs = [e.ref for e in entities]
    resolved_sources = answer.resolved_sources if composite is None else composite.sources()

    slot_filters = _build_slot_filters(
        slots,
        text_recognized_properties=text_recognized_properties,
        grouped_properties=grouped_properties,
        measure_elected_properties=measure_elected_properties,
        defaulted_properties=defaulted_properties,
    )

    trace = ResolutionTrace(
        resolved_entities=resolved_entity_refs,
        resolved_sources=resolved_sources,
        slot_filters=slot_filters,
        query_qualifiers=query_qualifiers or [],
        default_reading=default_reading,
        stated_form=stated_form,
        requested_window=requested_window,
        capability_version=settings().capability_version,
    )

    scope_settled = scope_settled and (scope is None or not scope.unsettled)
    if not scope_settled and isinstance(coverage, (CoverageExact, CoverageBreadth)):
        places = [
            dim
            for dim in coverage.dimensions or ()
            if dim.label in ("places", "countries", "worldwide")
        ]
        coverage = (
            CoverageBreadth(has_data=coverage.has_data, dimensions=places, window=coverage.window)
            if places
            else CoverageBare(has_data=coverage.has_data, window=coverage.window)
        )
    provenance = (facets or {}).get("provenance")
    download: DownloadFacts | None = None
    years_with_data: YearsWithData | None = None
    beside: dict[int, dict[RoleAxis, int]] | None = None
    open_axes = {fact.role for fact in resolved_role_axis_facts or ()}
    if scope is not None and scope.axis != "observationAbout":
        open_axes.add(scope.axis)
    # An answer that names every side states no count of a side.
    counts_beside = answer_profile.current().counts_recent_parties and bool(
        open_axes - {entity_role_key(e) for e in entities}
    )
    conversion_catalogue = current_conversion_catalogue()
    free = window_free(plan) if plan is not None else None
    if composite is not None:
        download = composite.download()
        asked = composite.identity.facets
        converts = isinstance((asked or {}).get("unit"), IdentityFacetValueRequest)
        if scope_settled and (not converts or (free is not None and served_facet_keys(free))):
            free_conversion = counted_conversion(free, asked, catalogue=conversion_catalogue)
            years_with_data = composite_years(
                composite, conversion=free_conversion, catalogue=conversion_catalogue
            )
            if counts_beside:
                beside = composite_recent_parties(
                    composite, conversion=free_conversion, catalogue=conversion_catalogue
                )
    elif plan is not None:
        conversion = counted_conversion(plan, identity_doc.facets, catalogue=conversion_catalogue)
        if coverage_index is not None:
            headline = converted_headline(
                headline,
                plan,
                coverage_index,
                window=identity_window(identity_doc),
                conversion=conversion,
            )
            # A definition leaving party totals out downloads only the rows a build of it keeps.
            totals = definition_party_totals(identity_doc)
            download = download_facts(
                plan,
                coverage_index,
                requested_window=requested_window,
                conversion=conversion,
                provenance=provenance.ref if provenance is not None else None,
                retained=None
                if totals is None
                else retained_rows(
                    plan,
                    coverage_index,
                    totals=totals,
                    years=download_years(plan, requested_window),
                    conversion=conversion,
                ),
                scope_settled=scope_settled,
            )
        if free is not None and scope_settled:
            free_conversion = counted_conversion(
                free, identity_doc.facets, catalogue=conversion_catalogue
            )
            rates = request_rate_years(free, identity_doc.facets, catalogue=conversion_catalogue)
            years_with_data = answer_years(
                free, coverage_index, conversion=free_conversion, rates=rates
            )
            if counts_beside and headline is not None and coverage_index is not None:
                beside = answer_recent_parties(
                    plan,
                    coverage_index,
                    headline=headline,
                    facets=identity_doc.facets,
                    conversion=free_conversion,
                    catalogue=conversion_catalogue,
                )
    unserved = unserved_entities(plan)
    left_out = set(unserved_members(plan))
    resolved_stat_vars = _resolved_stat_vars(
        stat_vars,
        member_count=stat_vars_member_count,
        member_count_exact=stat_vars_member_count_exact and scope_settled,
        stated=stated,
        identity=identity_doc,
        provenance=provenance.ref if provenance is not None else None,
        per_series_members=(
            _per_series_members(stat_vars, facets, member_plans if plan is None else (plan,))
            if composite is None
            else None
        ),
    )
    years = data_years(plan)
    resolved_slots = apply_slot_summability(
        slots,
        identity_doc,
        years=_served_window(years, identity_doc),
        coverage=coverage_index,
        stat_vars=plan.members if plan is not None else None,
        bound=plan.roles.bound if plan is not None and plan.roles is not None else None,
    )
    stated_facets = facets or {}
    published_tables = _published_tables(provenance, index)
    if composite is None and plan is not None:
        stated_held = held_back(plan, plan_runs(plan, coverage_index=coverage_index))
        if stated_held:
            coverage = coverage.model_copy(update={"held_back": stated_held})
    if composite is not None:
        coverage = composite.coverage()
        headline = composite.headline(headline)
        scope, resolved_role_axis_facts = composite.open_axes(scope, resolved_role_axis_facts)
        resolved_stat_vars = composite.stat_vars(resolved_stat_vars)
        resolved_slots = composite.slots(resolved_slots)
        stated_facets = composite.facets(stated_facets)
        published_tables = composite.published_tables()
        observations = None
        years = composite.data_years()
    if headline is not None:
        headline = headline.model_copy(update={"recent_parties": beside or None})
    component_continued: list[tuple[str, frozenset[int], bool]] = []
    component_held: list[tuple[str, list[HeldBack]]] = []
    if (
        composite is not None
        and plan is not None
        and not plan.request_filtered
        and _reads_window_of(plan, composite.read, coverage_index)
    ):
        table_held = held_back(plan, plan_runs(plan, coverage_index=coverage_index))
        for component, component_years in composite.table_components:
            continued = serves_continuation(_previewed(plan, component_years))
            component_continued.append((component, component_years, continued))
            component_held.append((component, table_held))
    spec = Spec(
        spec_id=definition.spec_id,
        definition=definition,
        resolved=ResolvedSpec(
            shape=wire_shape,
            slots=resolved_slots,
            inapplicable_slots=inapplicable_slots or [],
            unresolved_slots=unresolved_slots or [],
            slot_options=stated_menus(slot_options or [], unsettled=not scope_settled),
            entity_options=entity_options or [],
            facet_options=facet_options or [],
            stat_vars=resolved_stat_vars,
            entities=_resolved_entities(entities, parties=index.parties, datasets=served_datasets),
            entity_groups=entity_groups or None,
            coverage=coverage,
            headline=headline,
            years_with_data=years_with_data,
            download=download,
            coverage_stamp=coverage_stamp,
            scope=scope,
            facets=stated_facets,
            trace=trace,
            available_at_place=available_at_place,
            confidence=confidence,
            observations=observations,
            rendered_sentence=rendered_sentence,
            sentence_plan=sentence_plan,
            equivalent_readings=equivalent_readings,
            alternative_measures=alternative_measures,
            measure_label=(
                measure_label.text
                if composite is None
                else composite.measure_label(measure_label.text)
            ),
            measure_label_axes=measure_label.axes,
            measure_axis_values=elected_axis_values,
            concept_label=sector_concept(identity_doc, index)
            or ", ".join(concept_qualifiers)
            or None,
            published_tables=published_tables,
            open_axis_facts=resolved_open_axis_facts,
            bound_axis_facts=bound_axis_facts,
            role_axis_facts=resolved_role_axis_facts,
        )
        .stating_unserved(
            tuple(
                (entity_role_key(e), e.ref.ref)
                for e in entities
                if (entity_role_key(e), e.ref.ref) in unserved
            )
        )
        .stating_unserved_members(
            tuple(member.ref for member in stat_vars if member.ref.ref in left_out)
        )
        .stating_named_sets(
            role_named_sets(named_groups, hashed_entities),
            frozenset(alone for group in named_groups for alone in group.named_alone),
        )
        .stating_group_totals(role_group_totals(named_groups, hashed_entities))
        .stating_data_years(years)
        .stating_shared_year(shared_year(plan) if composite is None else None)
        .stating_components(composite.components() if composite is not None else ())
        .stating_held_members(stat_vars_with_points(plan) if composite is None else frozenset())
        .stating_served_variables(
            frozenset(
                chain(
                    (member.ref.ref for member in stat_vars),
                    *(each.members for each in (plan, *member_plans) if each is not None),
                )
            )
            if composite is None
            else composite.variables()
        )
        .stating_continued(
            composite is None and serves_continuation(_previewed(plan, preview_years))
        )
        .stating_component_continued(component_continued)
        .stating_component_held_back(component_held)
        .stating_members(stat_vars)
        .stating_measure_label_named_values(measure_label.named_values)
        .stating_built_shape_label(shape.label),
    )
    return with_members_left_out(spec)


def _reads_window_of(
    plan: ReadPlan, read: BaseIdentity | None, coverage_index: CoverageIndex | None
) -> bool:
    """Whether `plan` reads the years a resolve of `read` would. A trailing answer re-elects its
    plan on a narrower window, so its plan does not.
    """
    if read is None:
        return False
    window = identity_window(read)
    if not isinstance(window, TimeWindow):
        return plan.years == (None if window == "all" else window)
    request = DateRequest(window=window, latest=False)
    try:
        if plan.years == plan_years(request):
            return True
        return coverage_index is not None and (
            plan.years == role_years(request, coverage_index.horizon).years
        )
    except (NoYearsToRead, WindowTooLong):
        return False


def _previewed(plan: ReadPlan | None, years: frozenset[int] | None) -> ReadPlan | None:
    """`plan` narrowed to `years`, None when it serves none of them. A `latest` plan cannot be
    narrowed.
    """
    if plan is None or years is None or plan.years == "latest":
        return plan
    return read_in_years(plan, years)


def with_members_left_out(spec: Spec) -> Spec:
    """State for each group read as members what they leave out of its total."""
    groups = spec.resolved.entity_groups
    if not groups:
        return spec
    stated = dict(groups)
    for role, group in groups.items():
        if group.whole_of or group.total is not None:
            continue
        excluded, sum_differs = members_left_out(spec, role, group.ref)
        if excluded or sum_differs:
            stated[role] = group.model_copy(
                update={"left_out": list(excluded) or None, "sum_differs": sum_differs or None}
            )
    if stated == groups:
        return spec
    return spec.model_copy(
        update={"resolved": spec.resolved.model_copy(update={"entity_groups": stated})}
    )


def build_unsupported_definition(
    shape: Mapping[str, object],
    slots: list[Slot],
    *,
    identity_version: IdentityVersion,
    entities: list[Entity] | None = None,
    open_roles: Collection[RoleAxis] = (),
    requested_window: RequestedWindow | None = None,
    explicit_facets: dict[str, IdentityFacetBinding] | None = None,
) -> dict[str, object]:
    """Build and validate an unsupported definition without minting a `spec_id`. Validation errors
    propagate.
    """
    projection = build_identity_projection(
        shape,
        slots,
        identity_version=identity_version,
        entities=entities,
        open_roles=open_roles,
        requested_window=requested_window,
        explicit_facets=explicit_facets,
    )
    BaseIdentity.model_validate(projection)
    return {
        "schema_version": SCHEMA_VERSION,
        "identity": projection,
    }
