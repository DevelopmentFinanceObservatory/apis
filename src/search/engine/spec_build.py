"""Build grounded Slot, Shape, `StatVar`, and Spec objects from draft components,
confirmed GraphRefs, and resolved graph facts.

Pure assembly: no LLM, no graph calls.
"""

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

    # For its type alone: importing it at runtime closes the cycle download.py notes.
    from dfo_apis.search.scope.composite import CompositeMint
    from dfo_data_tools.indexes.code_index.model.query import CodeIndex
    from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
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
            named_alone=frozenset(
                (r, d)
                for r, d in alone
                if r == role and d in members | region_residuals(group, members, get_index())
            ),
            total=total(role, group),
            group_id=group.group_id,
            whole_of=tuple(group.whole_of or ()),
            # A set that is all a role binds names the role, unless its parties are reported
            # apart (`role_entity_groups`).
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
    without, then the first by dcid, then label, whatever order the request named them in. A
    group whose parties are reported apart (`NamedGroup.reported_apart`) names no role.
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
    per_series_members: list[GraphRef] | None = None,
) -> ResolvedStatVars:
    """The wire's counts of `stat_vars` and the dates they serve.

    ``member_count`` is ``len(stat_vars)`` when None and can report a wider confirmed
    population. ``member_count_exact`` tells a total from a lower bound. ``served_count`` is
    the mint's count when Search knows it (``stated``). ``source_codes`` are the
    publisher codes the code index gives the members, whether the members were elected from
    the index or recalled, each under the dataset with it (`CodeIndex.source_codes_of`), so
    two members with the same code in a declared dataset yield one entry under that dataset's id. A
    code is ``exact`` when a part naming it would accept the Spec of
    `identity`, which reads `provenance`, as its answer (`source_code.stands_for_code`).
    ``per_series_members`` pass through (`_per_series_members`)."""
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
    """The members of `stat_vars` that a plan of `plans` serves (`PairPlan.served`, else
    `stat_vars_with_points`), in their order, where some facet of `facets` is selected per
    series. None for any other answer, with no plan, and where the answer shows its whole
    preview, which names them (`AnswerProfile.unshown_left_out`)."""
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
    """Project constraint axes. Return None when there are no axes.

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


def _role_axis_facts(
    facts: Sequence[RoleAxisFactInput],
    *,
    parties: Mapping[str, PartyRow],
    datasets: Collection[str],
) -> list[RoleAxisFact] | None:
    """Project open role axes, returning None when no facts were supplied.

    Each fact counts the population on its axis split into parties and residual members
    (`party_split`), read in `datasets`, the provenances of the served statistical variables. A missing
    member population yields ``member_count=None``, no ``residual_count`` and
    ``members_available=False``. For the origin axis, report whether any member is a
    multilateral. If members are unknown, check for one published by `datasets` on that axis (`RoleAxisFact.holds_multilaterals`).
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
    """The labels of the values the served group shares outside the measure label's axes,
    as the shape label states them and as the concept label does.

    Single bound values and constant open-axis values each add their label, unless the
    measure label covers their axis. A set binding adds the label of the group it was drawn
    from, else its members' labels joined ("official development assistance and private
    sector instruments" for CRS flows 10 and 60). Varying axes are omitted, and duplicate
    label text is removed case-insensitively. The shape label states the first list after
    the measure label (`_composed_shape_label`), less any value the measure label names
    (`MeasurePartitionLabel.named_values`): "climate finance gross disbursements" names the
    climate objective's total, so the shape label leaves that total out. The second list
    describes the measured concept without a basis or provider scope
    (`ResolvedSpec.concept_label`) and keeps named values: a code a provider option reads
    as a scope of a published total in `index`, the release's code index, names that total
    (`provider.provider_total_code`), so DAC1's bilateral ODA names "official development
    assistance" as the total and its multilateral ODA do.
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
    """`labels` in order, each text once, compared case-insensitively."""
    seen: set[str] = set()
    distinct: list[str] = []
    for label in labels:
        if (folded := label.casefold()) not in seen:
            seen.add(folded)
            distinct.append(label)
    return distinct


def _concept_value_label(prop: str, ref: GraphRef, index: CodeIndex) -> str:
    """The label of code `ref` bound on `prop` as the concept label names it: the label of
    the published total a provider option reads it as a scope of (`_shared_qualifiers`),
    else the label of `ref`."""
    total = provider_total_code(prop, ref.ref, index)
    row = index.code_by_dcid(total) if total not in (None, ref.ref) else None
    return row.label if row is not None else ref.label


def _composed_shape_label(measure_label: str | None, qualifiers: Sequence[str]) -> str | None:
    """A shape label from what the served group shares: the authored measure label as the
    head, then the `qualifiers` in brackets. Without a measure label, the qualifiers form
    the whole label."""
    if not qualifiers:
        return measure_label
    joined = ", ".join(qualifiers)
    if measure_label is None:
        return joined
    if measure_label.endswith(")"):
        return f"{measure_label[:-1]}, {joined})"
    return f"{measure_label} ({joined})"


def _published_tables(provenance: ResolvedFacet | None, index: CodeIndex) -> str | None:
    """The name of the table the elected `provenance` publishes: its declared dataset's
    label (`DatasetDeclaration.label`), else the facet's label, None when no provenance
    was elected."""
    if provenance is None or provenance.ref is None:
        return None
    declared = index.datasets.get(provenance.ref)
    return declared.label if declared is not None else provenance.label


def _set_label(binding: BindingSet) -> str | None:
    """The words naming `binding`'s members: the label of the group it was drawn from, else
    each member's label joined into one phrase, None when a member has no reference."""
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
    """Require disjoint provenance sets. Overlap makes a slot's trace ambiguous."""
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
    """Return ``shape`` labelled for the members the reading serves.

    With a measure partition, the label is the one composed from what the served group
    shares (``_composed_shape_label`` of `qualifiers`), else the name of a served member of
    the partition. Without one, a reading that serves one member with a graph name takes that
    name. A label equal to its dcid is no name. Every other reading keeps the label
    ``shape`` came with.
    """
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
    """Build slot filters with refs and provenance. A grouped property is text-recognised
    too, and reads `declared_grouping`."""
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
    """What `build_spec` derives from the answer before it reads any option: the identity
    and `spec_id` it mints, the slots and facets it states once the served provenance is
    pinned, the entities the identity hashes, the sources the answer names
    (`elected_sources`), the groups the request named with each whole population read again
    over the identity (`_restate_whole_groups`), the group each role stands for
    (`ResolvedSpec.entity_groups`, before `with_members_left_out` states what their members
    leave out), and the datasets that publish the answer's statistical variables
    (`CodeIndex.statvar_provenances`)."""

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
    """`named_groups` with each whole population (`NamedGroup.whole_of`) read again over
    `identity`'s dataset and window (`whole_reading.whole_groups_over_identity`), the reading
    a resubmit of the Spec restores: kept where the identity reads the role it stands for
    as that whole population, and otherwise stated as both doors state it
    (`whole_reading.unread_whole_group`): dropped where it stands for one whole total, and
    kept as the plain named set where the role binds a whole total set's members. The roles
    read are those the
    request named as one whole population alone (`place_roles._named_wholes`) or was offered
    one on (`place_roles.whole_total_candidates`), whatever the years the binding judged, so
    the label depends only on the identity and its roles, as a resubmit's does. A request
    whose years depend on the observations ("the last five years") so states the
    whole populations of the range it settled on. No other role gains a reading, so
    `"official donors"` beside `"private donors"` stays two named parties."""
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
    """The identity `build_spec` mints from these of its arguments, and what it states
    beside it (`AnswerIdentity`). The answer phase reads it before the options are counted,
    so the scope an answer states can be decided before its preview launches.

    A role `named_groups` reads as a whole population (`NamedGroup.whole_of`) keeps that
    reading only where the minted identity reads it over its window
    (`_restate_whole_groups`)."""
    if pin_scope is not None and (served := served_provenances(plan)):
        slots = with_served_provenance(
            slots, admitted_refs(served, scope=pin_scope, code_index=get_index())
        )
        if facets is not None and (provenance_facet := facets.get("provenance")) is not None:
            facets = {
                **facets,
                "provenance": provenance_facet.model_copy(update={"basis": "bound"}),
            }

    # spec_id and identity derive from one projection through build_spec_identity.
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
    """The years a mint of `identity` serves: the first to last year of observations
    (`read_plan.data_years`), clipped to the identity's requested range. None when the data
    years are unknown."""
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
    """Assemble a Spec with a deterministic spec_id.

    Args:
        composite: The composite these arguments' identity is the table identity of
            (`dfo_data_tools.indexes.code_index.model.composites.table_identity`), when the Spec answers as the
            composite. The Spec is then minted under the composite's identity and spec_id,
            and each field the composite states is the mint's (`CompositeMint`): coverage
            in place of ``coverage``, headline, open role axes, `StatVar` counts, when slot,
            download, measure label, published tables and sources, provenance facet, data
            years, ``ResolvedSpec.years_with_data``, ``ResolvedSpec.components`` and
            ``ResolvedSpec.served_variables``, with no observation preview, no
            ``ResolvedSpec.shared_year`` or ``held_members``, and ``ResolvedSpec.continued``
            false, since the table identity's plan reads none of the components a composite
            stacks or splices and its component reads state their continuation
            (``SpecObservations.continued``). A component whose preview resolves the read
            ``plan`` was elected for, hashed with its window and populations
            (``CompositeMint.table_components``), is stated from ``plan`` narrowed to the
            years it previews (``ResolvedSpec.component_continued``), so a request reading
            no preview resolves it no second time. A plan the request's filter or window
            narrowed (``ReadPlan.request_filtered``), or one elected under another window
            than the read identity's, clamped as a read clamps it (``_reads_window_of``, as
            a trailing answer's settled plan is), states none. Every other field is the
            table identity's. None mints the table identity itself.
        answer: The `answer_identity` of these same arguments, when the caller decided
            something over it before building. The Spec is then minted from it as given,
            and a caller passes it only when `shape`, `slots`, `stat_vars`, `entities`,
            `identity_entities`, `open_roles`, `requested_window`, `facet_bindings`,
            `facets`, `resolved_sources`, `plan`, `pin_scope` and
            `named_groups` are the ones it computed it from. None computes it here.
        plan: The answer's read plan under the request's facet filter. The entities among
            ``entities`` that it was asked to read and serves no point at on their role
            (``read_plan.unserved_entities``) become ``ResolvedSpec.unserved_entities``,
            and the year range across all dates served
            (``read_plan.data_years``) become ``ResolvedSpec.data_years``, the members
            with data omitted by the group election or unit decision
            (`read_plan.unserved_members`)
            become ``ResolvedSpec.unserved_members``, and whether it serves a
            continuation's points (``read_plan.serves_continuation``) becomes
            ``ResolvedSpec.continued``. The part's departures state all four. They never
            feed identity.
        member_plans: The plans the parts of a merged answer serve, which name its
            per-series variables where no merged plan was rebuilt.
        preview_years: The years the preview reads rows in, a composite component's
            served years (`EngineOptions.preview_years`). ``ResolvedSpec.continued`` then
            reads ``plan`` narrowed to them (``read_plan.read_in_years``), so it states a
            continuation only where one serves a point the preview shows. None reads
            ``plan`` as it stands.
        coverage_index: The request's coverage index, which ``ResolvedSpec.download``
            counts a role-bearing plan from (``download.download_facts``). Without it, or
            without a plan, the Spec states no download facts.
        requested_window: The caller's requested date window, separate from the
            coverage-bound when slot. It is hashed and echoed for resubmission.
        identity_entities: Optional hash-only entity list that preserves directional
            identity when displayed entities collapse origin and destination.
        open_roles: The flow axes the identity asks for member by member, none bound by
            the hashed entities.
        named_groups: The groups the request named. A role whose identity entities are
            exactly one group's members includes that group on
            ``ResolvedSpec.entity_groups`` (`role_entity_groups`), and every group a role
            binds whole becomes one of ``ResolvedSpec.named_sets`` (`role_named_sets`).
        facet_bindings: Measurement-method and unit bindings included in identity.
        inapplicable_slots and unresolved_slots: Graph constraint facts reported in
            ``ResolvedSpec`` and excluded from identity.
        text_recognized_properties, measure_elected_properties, defaulted_properties:
            Slot provenance sources. They must be disjoint.
        grouped_properties: The text-recognised properties a sector concept bound to its
            declared grouping, whose slots read ``declared_grouping``. A subset of
            ``text_recognized_properties``.
        measure_partition and measure_siblings: Served partition and alternatives for
            the response label.
        measure_served_rows: Counts the rows a resubmit of each alternative measure would
            serve (`SpecAlternativeMeasure.served_rows`). An alternative counted at none
            is omitted. None leaves the alternatives uncounted.
        pin_scope: The source scope of a part that names or excludes a source. The
            identity's source slot then binds the provenances ``plan`` serves as the scope
            admits them (``with_served_provenance``, ``source_scope.admitted_refs``), so a
            resubmit or a mint of the ``spec_id`` reads the sources that answered and no
            other, and the provenance facet of ``facets`` reports basis ``bound``. Without
            a plan, or with a plan that serves nothing, the slots and facets stay as given.
        stat_vars: The served members. ``ResolvedSpec.members`` contains them all, and
            ``ResolvedSpec.sentence_facts`` what the renderer reads of them. The wire
            states only the date range they serve (``ResolvedStatVars.data_date_range``).
        stat_vars_member_count and stat_vars_member_count_exact: Population count and
            whether it is exact or a lower bound.
        walked: What the mint states of the members Search's walk settled for the query it
            walked. The Spec states the mint's served count and family digest
            (``stated_members``) for an identity the code index decides and one ``walked``
            walked, and neither otherwise. Where it states the digest, ``shape.member_count``
            is the size of that family. Elsewhere it keeps the count ``shape`` includes.
        scope_settled: Whether the default place scope ``plan`` reads settled, for a Spec
            that states no ``scope``. Where it, or ``scope`` itself, did not
            (`ResolvedScope.unsettled`), a mint reads more places than the answer, so the
            Spec states no count of the whole as exact: no download rows, no coverage
            count, no rows or coverage of a slot option, no years with data, and a member count that
            is a floor.
        Other optional arguments populate response metadata, including render data,
            facets, observations, scope, qualifiers, and open-axis facts. Slot provenance
            properties, scope, qualifiers, open-axis facts, and role-axis facts never feed
            identity.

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
    # A stated family is the one a mint of the definition digests and counts. The admitted
    # population used to build the shape can include members asserting slots the identity
    # leaves out, which that family excludes.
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

    # Identity is minted before the display label is composed. See _wire_shape_label.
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
        # The observations and variables counted are those of the countries alone.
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
        # The units the rows convert from are those of the plan's facets.
        if scope_settled and (not converts or (free is not None and served_facet_keys(free))):
            free_conversion = counted_conversion(free, asked, catalogue=conversion_catalogue)
            years_with_data = composite_years(
                composite, conversion=free_conversion, catalogue=conversion_catalogue
            )
            if counts_beside:
                # Read before the headline, whose own years are among them.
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
            # A definition leaving party totals out downloads the rows a build of it keeps.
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
        # The composite's excluded runs are its components' read plans' runs, stated once
        # those plans settle (`composite_answer.with_composite_plans`).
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
    """Whether `plan` reads the years a resolve of `read`, the identity the answer's rows were
    read for, reads: its requested range as a read clamps it, an open end to the current year
    and a role read's bounds to `coverage_index`'s horizon (`read_plan.plan_years`,
    `read_plan.role_years`). A trailing answer settles on a narrower window after its read
    and elects its plan again there (`trailing.settle_trailing`), so its plan is not the one
    a resolve of `read` elects."""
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
    """`plan` narrowed to `years`, the years its preview reads rows in
    (`read_plan.read_in_years`), None when its years contain none of them. A plan with no
    years given, or a `latest` plan, which served years cannot narrow, stands as it is."""
    if plan is None or years is None or plan.years == "latest":
        return plan
    return read_in_years(plan, years)


def with_members_left_out(spec: Spec) -> Spec:
    """`spec` with each group a role reads as its members stating what those members leave
    out of the group's total (`departures.members_left_out`): the residuals the total counts
    beside them (`EntityGroup.left_out`), and whether the source publishes its figure for
    the group (`EntityGroup.sum_differs`). Each is absent where it states nothing. A group
    read as its total or whole population is unchanged."""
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
    """Build and validate an unsupported definition without minting a spec id.

    ``open_roles`` records flow axes the request breaks down by member, and
    ``explicit_facets`` a completed but unservable facet request, in the definition.
    Validation errors propagate before the payload is returned.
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
