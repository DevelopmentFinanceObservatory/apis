"""Build grounded Slot, Shape, `StatVar`, and Spec objects from draft components,
confirmed GraphRefs, and resolved graph facts.

Pure assembly: no LLM, no graph calls.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from dfo_apis.search.binding.whole_reading import (
    unread_whole_group,
    whole_groups_over_identity,
)
from dfo_apis.search.families.places import multilaterals
from dfo_apis.search.families.places.named_group import NamedGroup
from dfo_apis.search.families.values.measure_election import (
    identity_dataset,
)
from dfo_apis.search.families.values.measure_families import (
    MeasurePartition,
)
from dfo_apis.search.families.values.walked_members import (
    WalkedMembers,
    apply_slot_summability,
    stated_members,
)
from dfo_apis.search.models.spec.coverage import (
    Coverage,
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
)
from dfo_apis.search.models.terms.grammar import (
    BindingSet,
    BindingValue,
    GraphRef,
    ProvenanceRef,
    RequestedWindow,
    SentenceToken,
    Shape,
    Slot,
    TimeWindow,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityFacetBinding,
    IdentityWindowRange,
)
from dfo_apis.search.models.terms.scope_window import WindowTooLong
from dfo_apis.search.models.terms.statvar import (
    StatVar,
)
from dfo_apis.search.models.terms.vocab import (
    SCHEMA_VERSION,
    Confidence,
    QuantityForm,
)
from dfo_apis.search.reading.model_reads.extracted import DateRequest
from dfo_apis.search.resolve.records.spec.spec_parts import (
    MeasureLabel,
    RoleAxisFactInput,
    _dcids_by_role,
    _measure_alternatives,
    _open_axis_facts,
    _resolved_entities,
    _resolved_stat_vars,
    _role_group,
    elected_sources,
    identity_shape_from_wire,
    measure_axis_values,
    role_entity_groups,
    role_group_totals,
    role_named_sets,
    with_multilateral_holdings,
    with_served_provenance,
    with_side_classes,
)
from dfo_apis.search.retrieval.download import answer_years, download_facts, window_free
from dfo_apis.search.retrieval.plans.held_back import held_back, plan_runs
from dfo_apis.search.retrieval.plans.read_plan import (
    NoYearsToRead,
    data_years,
    plan_years,
    read_in_years,
    role_years,
    served_provenances,
    serves_continuation,
    stat_vars_with_points,
    unserved_entities,
    unserved_members,
)
from dfo_apis.search.retrieval.units.conversion import counted_conversion
from dfo_apis.search.retrieval.units.conversion_catalogue import current_conversion_catalogue
from dfo_apis.search.retrieval.units.departures import members_left_out
from dfo_apis.search.retrieval.units.rate_years import request_rate_years
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.scope.axes.basis import identity_window
from dfo_apis.search.scope.axes.provider import provider_total_code
from dfo_apis.search.scope.axes.sector import sector_concept
from dfo_apis.search.scope.sources import SourceScope, admitted_refs
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.model.types import PartyRow
from dfo_data_tools.indexes.code_index.views.party_kinds import party_split

if TYPE_CHECKING:
    from dfo_apis.search.families.values.measure_election import ServedRows
    from dfo_apis.search.families.values.measure_families import OpenAxisFact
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
    request named as one whole population alone (`place_assignment._named_wholes`) or was offered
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
        entities=hashed_entities,
        open_roles=open_roles,
        requested_window=requested_window,
        explicit_facets=facet_bindings,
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
    preview_years: frozenset[int] | None = None,
    named_groups: Iterable[NamedGroup] = (),
    coverage_index: CoverageIndex | None = None,
    measure_served_rows: Callable[[BaseIdentity], ServedRows | None] | None = None,
    pin_scope: SourceScope | None = None,
    answer: AnswerIdentity | None = None,
    composite: CompositeMint | None,
) -> Spec:
    """Assemble a Spec with a deterministic spec_id.

    Args:
        composite: The composite these arguments' identity is the table identity of
            (`dfo_data_tools.indexes.code_index.model.composites.table_identity`), when the Spec answers as the
            composite. The Spec is then minted under the composite's identity and spec_id,
            and each field the composite states is the mint's (`CompositeMint`): coverage
            in place of ``coverage``, headline, open role axes, `StatVar` counts, when slot,
            download, measure label, published tables and sources, provenance facet and
            data years, with no observation preview and ``ResolvedSpec.continued``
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
    resolved_open_axis_facts = _open_axis_facts(open_axis_facts)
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

    provenance = (facets or {}).get("provenance")
    download: DownloadFacts | None = None
    years_with_data: YearsWithData | None = None
    if composite is not None:
        download = composite.download()
    elif plan is not None:
        conversion_catalogue = current_conversion_catalogue()
        conversion = counted_conversion(plan, identity_doc.facets, catalogue=conversion_catalogue)
        if coverage_index is not None:
            download = download_facts(
                plan,
                coverage_index,
                requested_window=requested_window,
                conversion=conversion,
                provenance=provenance.ref if provenance is not None else None,
            )
        free = window_free(plan)
        if free is not None:
            years_with_data = answer_years(
                free,
                coverage_index,
                conversion=counted_conversion(
                    free, identity_doc.facets, catalogue=conversion_catalogue
                ),
                rates=request_rate_years(free, identity_doc.facets, catalogue=conversion_catalogue),
            )
    unserved = unserved_entities(plan)
    left_out = set(unserved_members(plan))
    resolved_stat_vars = _resolved_stat_vars(
        stat_vars,
        member_count=stat_vars_member_count,
        member_count_exact=stat_vars_member_count_exact,
        stated=stated,
        identity=identity_doc,
        provenance=provenance.ref if provenance is not None else None,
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
            slot_options=slot_options or [],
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
        .stating_held_members(stat_vars_with_points(plan) if composite is None else frozenset())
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
