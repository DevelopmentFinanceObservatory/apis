from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, NamedTuple

from dfo_apis.search.binding.bind import slot_label
from dfo_apis.search.binding.source_code import stands_for_code
from dfo_apis.search.binding.whole_reading import total_label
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
from dfo_apis.search.families.values.measure_families import MeasurePartition, label_for_partition
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.families.values.walked_members import spans_ratio_twins
from dfo_apis.search.models.spec.resolved_facts import (
    MeasureAxisValue,
    OpenAxisValueCount,
    OpenConstraintAxisFact,
)
from dfo_apis.search.models.spec.spec_id import entity_role_key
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
    Shape,
    ShapeUpstream,
    Slot,
    SlotKey,
    SlotValue,
    SourceRef,
    TimeWindow,
)
from dfo_apis.search.models.terms.identity import BaseIdentity, IdentityFacetValueRequest
from dfo_apis.search.models.terms.statvar import (
    DateRange,
    ResolvedStatVars,
    SourceCode,
    StatVar,
    StatVarSlotValue,
    served_date_range,
)
from dfo_apis.search.retrieval.graph_reads.derive import upstream_source
from dfo_apis.search.retrieval.plans.read_plan import served_dates
from dfo_apis.search.scope.axes.region import policy_members, without_residuals
from dfo_apis.search.scope.sources import source_label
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
from dfo_data_tools.indexes.origin_catalogue.tables.origins import ORIGINS
from dfo_data_tools.indexes.unit_words.price_basis import price_basis_option_label
from dfo_data_tools.platform.vocabulary.roles import role_key_axis

if TYPE_CHECKING:
    from dfo_apis.search.families.series.member_facts import MemberFacts
    from dfo_apis.search.families.values.measure_election import ServedRows
    from dfo_apis.search.families.values.measure_families import OpenAxisFact
    from dfo_apis.search.models.spec.resolved_facts import SpecAlternativeMeasure
    from dfo_apis.search.models.spec.spec import Spec
    from dfo_apis.search.retrieval.plans.plan_kinds import ReadPlan
    from dfo_data_tools.indexes.code_index.model.query import CodeIndex
    from dfo_data_tools.platform.vocabulary.roles import RoleAxis


def pair_slot_drafts(
    slot_keys: Sequence[SlotKeyDraft], bindings: Sequence[SlotBindingDraft]
) -> list[tuple[SlotKeyDraft, SlotBindingDraft | None]]:
    """Pair each slot key with its draft in `bindings`, or None, in slot-key order.

    A slot with a constraint property takes the draft on that property. A where, when or
    source slot has none and takes the property-less draft on its axis, so a source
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
    """The source slot's binding: the dataset a source-axis value draft names, under its
    declared label, else unbound. `retrieval.bound_values.shape_query` reads the same
    draft for the family election, so the identity names the dataset the election used."""
    dcid = bound_source([binding_draft] if binding_draft is not None else [])
    if dcid is None:
        return BindingUnbound()
    dataset = get_index().datasets.get(dcid)
    ref = GraphRef(ref=dcid, label=dataset.label if dataset is not None else dcid)
    return BindingValue(value=SlotValue(ref=ref, value_kind="source"))


def with_served_provenance(slots: Sequence[Slot], provenances: Sequence[str]) -> list[Slot]:
    """`slots` with the source slot bound to `provenances`, the provenances an answer's
    read plan serves (`read_plan.served_provenances`) as its scope admits them
    (`source_scope.admitted_refs`), as a value for one and a set for several. A shape with
    no source slot gains one."""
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
    """Build a grounded slot, falling back to unbound when values fail to resolve.

    The source slot binds from its draft (`_source_slot_binding`) and reads no
    grounded value."""
    slot_key = SlotKey(
        axis=slot_key_draft.axis,
        property=property_ref,
        label=slot_label(slot_key_draft),
    )

    # bind_when_slot binds when afterwards.
    if slot_key_draft.axis == "when":
        return Slot(key=slot_key, binding=BindingUnbound())
    if slot_key_draft.axis == "source":
        return Slot(key=slot_key, binding=_source_slot_binding(binding_draft))

    if binding_draft is None:
        return Slot(key=slot_key, binding=BindingUnbound())

    kind = binding_draft.kind

    # where binds entities. what/how bind taxonomy values.
    vk = "entity" if slot_key_draft.axis == "where" else "enum_value"

    if kind == "value":
        if grounded_values:
            sv = SlotValue(ref=grounded_values[0], value_kind=vk)
        else:
            return Slot(key=slot_key, binding=BindingUnbound())
        return Slot(key=slot_key, binding=BindingValue(value=sv))

    if kind == "set":
        # Preserve one resolved where value as BindingValue so its identity survives.
        # Role-confirmed refs echo dcids on label misses. Other set members remain ungrounded.
        if slot_key_draft.axis == "where" and len(grounded_values) == 1:
            sv = SlotValue(ref=grounded_values[0], value_kind="entity")
            return Slot(key=slot_key, binding=BindingValue(value=sv))
        if len(grounded_values) < 2:
            # A set binding needs at least two grounded values.
            return Slot(key=slot_key, binding=BindingUnbound())
        slot_values = [SlotValue(ref=gv, value_kind=vk) for gv in grounded_values]
        return Slot(key=slot_key, binding=BindingSet(values=slot_values, set_ref=set_ref))

    if kind == "unbound":
        return Slot(key=slot_key, binding=BindingUnbound())

    if kind == "absent":
        # "absent" collapses to unbound on the wire. Graph applicability is reported
        # separately through ResolvedSpec.inapplicable_slots.
        return Slot(key=slot_key, binding=BindingUnbound())


def inapplicable_property_dcid(
    slot_key_draft: SlotKeyDraft, binding_draft: SlotBindingDraft | None
) -> str | None:
    """An ``absent`` draft yields its property dcid. Other drafts yield None.

    The wire binding is unbound, so this preserves graph applicability in
    ``ResolvedSpec.inapplicable_slots``.
    """
    if binding_draft is None or binding_draft.kind != "absent":
        return None
    return slot_key_draft.property_dcid


def _resolved_entities(
    entities: list[Entity], *, parties: Mapping[str, PartyRow], datasets: Collection[str]
) -> list[ResolvedEntity]:
    """Project entities with the shared role mapping. An entity on a flow role with a
    `parties` row states its kind and class where `datasets` publish it, and on the origin
    role whether it is a multilateral (`multilaterals.party_facts`), each read on the role's
    axis. Confidence is unset."""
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
    """The groups `spec` names: each set whose every member one of its roles binds
    (`ResolvedSpec.named_sets`), then each group it serves on a role, standing for that
    role's entities in the identity.

    A served group's members come from ``definition.identity.entities``, since
    ``resolved.entities`` is the display projection and can collapse origin and destination.
    """
    entities = spec.definition.identity.entities
    alone = spec.resolved.named_alone
    groups_by_role = spec.resolved.entity_groups or {}
    group_totals = spec.resolved.group_totals

    def total(role: str, group: EntityGroup) -> str | None:
        # A role reading its group as members keeps the group's total aside
        # (`ResolvedSpec.group_totals`). Both entries for that group include it, so they stay one.
        if group.total is not None:
            return group.total
        return group_totals.get(role) if groups_by_role.get(role) == group else None

    named = [
        NamedGroup(
            label=group.label,
            dcid=group.ref,
            member_dcids=members,
            entity_type=group.entity_type,
            named_alone=frozenset((r, d) for r, d in alone if r == role and d in members),
            total=total(role, group),
            group_id=group.group_id,
            whole_of=tuple(group.whole_of or ()),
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
    """The groups whose every member a role binds, as `(role, group, member dcids)` in
    role order, then the order of `groups` (`ResolvedSpec.named_sets`). A role that binds
    a group's members beside other places names the group here and has no entity
    group (`role_entity_groups`). A group whose node the role binds is served at that
    node, so the role does not name it: the members it binds came from other names."""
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
    """The group each role's entities stand for, keyed by identity role key.

    A role takes a group when its bound dcids are exactly the group's members, or exactly
    the group's total (`NamedGroup.total`), which the group then names (`EntityGroup.total`)
    with the members covered by the total (`total_members`), under the total's label
    (`whole_reading.total_label`). A group read as a whole population states the classes it
    covers (`EntityGroup.whole_of`). A role whose entities were capped, widened or edited
    reads as its members instead. Of groups with the same members, one with a node wins over one
    without, then the first by dcid, then label, whatever order the request named them in.
    """
    groups = tuple(groups)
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
    """The members of the group the code index declares `total` the total of
    (`PartyRow.totals`), as the membership policy lists them under its default projection,
    sorted (`EntityGroup.members`). `None` where the index declares no group for `total` or
    the policy does not list any members for it."""
    row = get_index().parties.get(total)
    if row is None or row.totals is None:
        return None
    return sorted(held) if (held := policy_members(row.totals)) else None


def with_side_classes(
    groups: Mapping[str, EntityGroup], *, dataset: str | None
) -> dict[str, EntityGroup]:
    """`groups` with each group read as a whole population (`EntityGroup.whole_of`) stating
    the classes of party, totals aside, `dataset` publishes on its role's side
    (`CodeIndex.side_classes`): `"Official Donors, Total"` read from DAC2a states
    `official`, `private` and `residual`, and from DAC2b `official` and `residual`. A group
    with no whole reading, and every group where no dataset is elected, is unchanged."""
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
    """`groups` with each provider group that binds a published total, or reads as its whole
    population, stating whether that population has a multilateral
    (`EntityGroup.holds_multilaterals`): a total by the members it lists, a whole population
    by the official parties `datasets` publish on its side where it covers them. Any other
    group is unchanged."""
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
    """The total of the group each role reads as its members, as `(role, total)` in role
    order (`ResolvedSpec.group_totals`). A role that binds the total names it on
    `EntityGroup.total` instead, and groups without totals are omitted."""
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
    """The group whose members or total a role's dcids equal, the members with or without
    the residual buckets a summed group binds beside them on `role`'s axis
    (`scope.region.is_residual`).
    Of groups with the same members, one with a node wins over one without, then the first
    by dcid, then label."""
    members = set(without_residuals(dcids, get_index(), axis=role_key_axis(role))) or dcids
    matches = [g for g in groups if g.member_dcids in (dcids, members) or {g.total} == dcids]
    if not matches:
        return None
    return min(matches, key=lambda g: (g.dcid is None, g.dcid or "", g.label))


def entity_from_resolved(re: ResolvedEntity) -> Entity:
    """Rebuild an Entity from its wire projection for same-shape merges.

    Directional role-property provenance is absent on the wire and restored as a
    placeholder. Identity uses the role axis and entity dcid instead.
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
) -> ResolvedStatVars:
    """The wire's counts of `stat_vars` and the dates they serve.

    ``member_count`` is ``len(stat_vars)`` when None and can report a wider confirmed
    population. ``member_count_exact`` tells a total from a lower bound. ``served_count`` is
    the mint's count when Search knows it (``stated``). ``source_codes`` are the
    publisher codes the code index gives the members, whether the members were elected from
    the index or recalled, each under the dataset with it (`CodeIndex.source_codes_of`), so
    two members with the same code in a declared dataset yield one entry under that dataset's id. A
    code is ``exact`` when a part naming it would accept the Spec of
    `identity`, which reads `provenance`, as its answer (`source_code.stands_for_code`)."""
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
    )


def bind_when_slot(slots: list[Slot], *, window: TimeWindow | None) -> list[Slot]:
    """Bind the when-axis slot to a time_window value when a window is available.

    No-op when window is None. Slot order is preserved.
    """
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
    """Narrow an answer's sources to the dataset elected for its family.

    A family the index resolves has one dataset's members (`identity_dataset`), and its
    read serves that dataset's facets alone (`read_plan.in_elected_datasets`), citing the
    declared dataset by its id (`coverage.citable_source_ids`), so the answer names that
    dataset's ref among `sources`, under its declared label, the label a bound source slot
    includes. The loader refuses an index whose rows name an undeclared dataset
    (`dfo_data_tools.indexes.code_index.exchange.loader`), so every elected dataset is declared. The ref keeps its source
    and Data Commons. An answer that served nothing from the dataset names no source.
    `sources` is returned unchanged when the index elects no dataset.
    """
    dataset = identity_dataset(identity)
    if dataset is None:
        return sources
    observed = next((source for source in sources if source.ref == dataset), None)
    if observed is None:
        return []
    return [observed.model_copy(update={"label": get_index().datasets[dataset].label})]


def shape_data_commons(members: Iterable[str]) -> list[DataCommonsRef]:
    """Every Data Commons with data for at least one of
    `members` according to the bound origin catalogue, in wire order."""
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
    suppress_unresolved_population_type_ref: bool = False,
) -> Shape:
    """Build a grounded Shape, using the caller's member count. `build_spec` states its
    `member_digest` (`stated_members`) and, beside it, the size of the family it digests
    as its `member_count`.

    ``members`` are the statistical variables the answer serves. ``data_commons`` lists the origins
    with data for at least one member, and ``upstream`` names the one source all of them come
    through (`derive.upstream_source`). ``None`` marks a shape built before materialise,
    whose members are not yet known, and states neither.
    ``suppress_unresolved_population_type_ref`` omits an unlabelled population type
    in the pre-bind shape event, where a dcid shown as a label would read as a confirmed name.

    A shape for an answer (``members`` given) names one denominator: the role-class
    election resolves a shape spanning a ratio's denominator twins
    (`walked_members.spans_ratio_twins`) to one before any identity is built from it.
    """
    assert members is None or not spans_ratio_twins(shape_draft), (
        f"shape {shape_draft.shape_id!r} spans ratio twins; no identity names one denominator"
    )

    measure_value_labels = {row.dcid: row.label for row in get_measure_index().values}

    def _tuple_ref(dcid: str | None) -> GraphRef | None:
        """Return a tuple ref, or None when the SV leaves the component unasserted.

        Missing graph labels use the release's measure index for declared axes. Other
        dcids fall back to their text. No ref is fabricated for absent arcs.
        """
        if not dcid:
            return None
        if ref := five_tuple_refs.get(dcid):
            return ref
        if (measure_label := measure_value_labels.get(dcid)) is not None:
            return GraphRef(ref=dcid, label=measure_label)
        return GraphRef(ref=dcid, label=dcid)

    pop_ref = (
        None
        if suppress_unresolved_population_type_ref
        and shape_draft.pop_type_dcid not in five_tuple_refs
        else _tuple_ref(shape_draft.pop_type_dcid)
    )
    meas_ref = _tuple_ref(shape_draft.meas_prop_dcid)
    stat_ref = _tuple_ref(shape_draft.stat_type_dcid)
    qual_ref = _tuple_ref(shape_draft.meas_qual_dcid)
    denom_ref = _tuple_ref(shape_draft.meas_denom_dcid)

    # Ratio suffixes fall outside sibling construction's token-per-constraint grammar.
    # Refinement is disabled for those shapes.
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
    """Build the identity shape member from the grounded Shape's dcids."""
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
    """Build statistical variables with the bound what/how values each member asserts and every
    constraint property it asserts.

    A value from a slot binding applies only if it matches the member's constraints.
    When and source include observation context, while where names an
    entity relationship. Neither becomes a `StatVar` slot value. Exactly one of
    ``arcs_by_sv`` or ``member_facts`` is required, or ValueError is raised. A `StatVar`
    with no entry there, such as a member outside a capped recall sample, or with an
    empty arcs mapping, has no slot values and null ``constraint_properties``,
    since an empty list would read as the family's root. A non-empty arcs mapping
    without a ``constraintProperties`` arc serves ``[]``: the graph read lists only
    the arcs a node has, so the wire cannot tell a dropped arc from an absent one.
    ``plan`` is the answer's read plan under the request's facet filter: each `StatVar`'s
    date range spans the dates the plan serves for it (``read_plan.served_dates``), and a
    `StatVar` the plan serves nothing of, or an answer with no plan, includes none.
    ``destination_confirmed`` populates destination
    confirmation.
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
    """Split `siblings` into the measure menu and the unit token's price-basis options.

    A sibling that differs from `partition` only in price basis is a unit option, paired
    with its price-basis value. The others form the measure menu, one entry per measure
    whatever its price basis. Of two siblings that differ only in price basis, the one at
    `partition`'s price basis stays, else the first in `siblings` order.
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
    """Publish alternatives and labels for the partition the served rows use.

    ``partition`` is None when no single measure partition describes the served rows,
    and the result is then ``(None, NO_MEASURE_LABEL)``. Siblings without authored labels are
    omitted. Measures of another basis stay: a part whose scope choices offer those bases
    leaves them out when the choices attach (`assemble.with_scope_choices`). A sibling that
    differs only in price basis is published with axis "unit" and labelled by its prices; the rest are the measure menu, axis "what" (see
    ``_menu_siblings``). The main label is `measure_label_for_partition`'s. Each
    alternative includes its identity definition so resubmission can recover that
    measure family. Each label reads the code its identity binds alone on a system whose
    bound code identifies the measure (`partition_bound_code_label`). A unit option's definition
    binds no unit request (`_without_unit_request`), so it serves the basis its qualifier
    names. ``served_rows`` counts the rows a resubmit of a sibling's identity would serve
    (`option_coverage.measure_served_counter`), and omits a sibling it counts none for.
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
    """`identity` without its unit request so a sibling can serve its native price basis.
    Retaining the request would force the requested basis or a refusal. Observations at
    constant prices support only their published currency."""
    facets = identity.facets or {}
    if not isinstance(facets.get("unit"), IdentityFacetValueRequest):
        return identity
    kept = {axis: binding for axis, binding in facets.items() if axis != "unit"}
    return identity.model_copy(update={"facets": kept or None})


class MeasureLabel(NamedTuple):
    """A measure partition's composed label (``ResolvedSpec.measure_label``), the
    partition axes it states (``measure_label_axes``) and the code pairs its authored
    label names (``measure_label_named_values``)."""

    text: str | None
    axes: list[str]
    named_values: tuple[tuple[str, str], ...]


NO_MEASURE_LABEL = MeasureLabel(None, [], ())


def measure_label_for_partition(
    partition: MeasurePartition | None, *, identity: BaseIdentity | None = None
) -> MeasureLabel:
    """Return the partition's composed label, or `NO_MEASURE_LABEL` without one.

    The label omits price basis (`compose_measure_label`). The byline's unit token
    states it. The axes list every partition axis
    with a value, the price-basis axis included, so no how clause repeats the native
    value. The named values are the matched label's `MeasurePartitionLabel.named_values`.
    Where `identity` binds a code that names the measure (`partition_bound_code_label`),
    the label is that code's short name and names the code alone.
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
    """Rename `match` with the short name of a code bound alone on its measure-naming
    system when a `partition` member declares the code or a descendant
    (`dfo_data_tools.indexes.code_index.views.labels.bound_code_label`).
    The measure-alternative fold (`region.candidate_measure_fold`) names its siblings by it
    too."""
    return bound_code_label(
        match,
        identity_bound_refs(identity.model_dump(mode="json", exclude_none=True)),
        index=get_index(),
        members=partition.members,
    )


def measure_axis_values(partition: MeasurePartition) -> list[MeasureAxisValue]:
    """Return each axis value in the served partition, labelled from the measure index.

    The order follows ``measure_label_axes``. A value the measure index never declared
    raises ``KeyError``, as in ``compose_measure_label``.
    """
    labels = {value.dcid: value.label for value in get_measure_index().values}
    return [
        MeasureAxisValue(axis=axis, value=GraphRef(ref=value, label=labels[value]))
        for axis, value in partition.values
        if value is not None
    ]


def _open_axis_facts(
    axes: Sequence[OpenAxisFact],
) -> list[OpenConstraintAxisFact] | None:
    """Project open constraint axes. Return None when there are no axes.

    An axis appears even with no declared values. A single declared value is
    published only for constant axes. Every declared value is published with its
    member count, in the description composer's `ranked_values` order: highest
    count first, ties by label. Labels come from the code index, then the graph
    name a served member's arc includes, then the dcid.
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
    """Input for an open directional axis from destination confirmation or role-scope reads.

    ``member_dcids`` is None when deriving the population would require another graph
    read.
    """

    role: RoleAxis
    member_dcids: frozenset[str] | None
