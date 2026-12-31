"""The typed heading and byline a resolved Spec states, built before any text.

`heading_for` reads a Spec and `heading_from_parts` the bind-time parts. Both return a
`HeadingPlan`. Every phrase is chosen here: the possessive lead, the measure noun and the
axes it states, the how values, the roles, the subject, the period, and the byline's unit,
source and bound measurement method. `render.tokens` lays a `HeadingPlan` out as sentence tokens, so casing,
spacing and punctuation live there alone.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal, NamedTuple, Protocol

from dfo_frame_grammar import DeflationBasis

from dfo_apis.search.models.parts.departure import (
    UNIT_REF,
)
from dfo_apis.search.models.spec.coverage import (
    Coverage,
    CoverageBreadth,
    CoverageExact,
)
from dfo_apis.search.models.spec.resolved_facts import (
    OpenConstraintAxisFact,
    ResolvedFacet,
    ResolvedScope,
    RoleAxisFact,
)
from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_apis.search.models.terms.entity import (
    Entity,
    EntityGroup,
    EntityRoleDirectional,
    ResolvedEntity,
)
from dfo_apis.search.models.terms.grammar import (
    BindingSet,
    BindingValue,
    GraphRef,
    Slot,
    SlotValue,
    TimeWindow,
)
from dfo_apis.search.models.terms.identity import (
    IdentityBindingSet,
    IdentityBindingValue,
    IdentityCurrencyRole,
    IdentityFacetValueAbsent,
    IdentityFacetValueNationalCurrency,
    IdentityFacetValueRequest,
    IdentityUnitRequest,
)
from dfo_apis.search.models.terms.statvar import (
    DateRange,
    SentenceFacts,
)
from dfo_apis.search.render.facts.pins import identity_pinned_properties
from dfo_apis.search.render.phrases.how import HowValue, how_values, shared_constraint_values
from dfo_apis.search.render.phrases.labels import (
    axis_ref,
    binding_labels,
    binding_values,
    entity_labels,
    entity_name,
    group_text,
    humanize,
    humanize_ref,
    humanize_source_label,
    join_labels,
)
from dfo_apis.search.render.phrases.what import (
    authored_measure_noun,
    facet_currency_units,
    fallback_what,
    flow_short_names,
    lower_first_word,
    measure_extras,
    names_currency,
    unit_heading_phrase,
    with_short_names,
)
from dfo_apis.search.render.phrases.window import Period, served_period
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.views.flow_family import flow_family
from dfo_data_tools.indexes.code_index.views.labels import PRICE_BASIS_AXIS
from dfo_data_tools.indexes.code_index.views.party_kinds import PartySplit, party_split
from dfo_data_tools.indexes.unit_words.currency_nouns import currency_noun
from dfo_data_tools.indexes.unit_words.price_basis import (
    PriceBasis,
    price_basis,
    price_basis_phrase,
)
from dfo_data_tools.indexes.unit_words.unit_class import classify_unit
from dfo_data_tools.platform.vocabulary.columns import plural_noun
from dfo_data_tools.platform.vocabulary.roles import (
    FlowFamily,
    RoleAxis,
    RoleNoun,
    RoleWording,
    residual_members_text,
    role_wording,
)

__all__ = [
    "LATEST_YEAR_LABEL",
    "Byline",
    "Heading",
    "HeadingPlan",
    "HowValue",
    "MeasureNoun",
    "NounKind",
    "Period",
    "RolePhrase",
    "ShapeLike",
    "SourcePhrase",
    "declared_axis_names",
    "heading_for",
    "heading_from_parts",
    "sibling_how_properties",
    "value_signature",
]


class ShapeLike(Protocol):
    """Shape fields needed to name the measure before binding completes."""

    label: str
    measured_property: GraphRef | None
    population_type: GraphRef | None
    stat_type: GraphRef | None
    measurement_qualifier: GraphRef | None
    measurement_denominator: GraphRef | None


LATEST_YEAR_LABEL = "Latest year with data"
"""The byline's opening item for a request that asked for the latest year."""


NounKind = Literal["bound", "label", "authored", "stat_var_name", "graph_name"]
"""Where a measure noun comes from: a bound what value's label, the engine's measure
label (`ResolvedSpec.measure_label`), an authored IDS or WEO noun (`measure_noun`), one
StatVar's name, or a graph name from the shape (property, population type, label)."""


@dataclass(frozen=True, slots=True)
class MeasureNoun:
    """The noun naming the measure and the how axes it states.

    ``measure_axes`` are the measure-partition axes a label or authored noun states and
    the flow type whose short name it includes ("ODA"). ``named_axes`` are the how axes
    whose shared value the noun's text names, as its code-index entry declares
    (`MeasurePartitionLabel.named_values`: "imputed multilateral ODA" names
    `DAC2aAidType106`). Neither names a value for a graph name, whose values
    `how_values` reads in its text. ``states`` are the refs the noun's token states
    besides its slot (`_noun_states`).
    """

    text: str
    kind: NounKind
    slot: Slot | None
    measure_axes: tuple[str, ...] = ()
    named_axes: tuple[str, ...] = ()
    states: tuple[str, ...] = ()

    @property
    def stated(self) -> bool:
        """Whether a measure label or authored noun states the measure."""
        return self.kind in ("label", "authored")

    @property
    def consumed_axes(self) -> frozenset[str]:
        """Every how axis the noun states, which no how value repeats."""
        return frozenset((*self.measure_axes, *self.named_axes))

    @property
    def inline_text(self) -> str:
        """The noun as it reads inside a sentence, its first word lowered when plain
        Title Case ("external debt stocks")."""
        return lower_first_word(self.text)


@dataclass(frozen=True, slots=True)
class RolePhrase:
    """A flow role's entities or the subject place, as the heading names them.

    ``axis`` is the flow role, None for the subject place. ``preposition`` joins the
    phrase after the noun ("to", "from", "in"). None reads it as body text ("worldwide",
    "across 78 countries"). ``entity_dcids`` are the named entities in display order,
    empty for an open role read as a count. ``slot`` backs the phrase, the where slot of
    the subject or of the destination. ``possessable`` marks one named entity outside a group, which
    can lead the heading in possessive form.
    """

    axis: RoleAxis | None
    preposition: str | None
    text: str
    entity_dcids: tuple[str, ...]
    slot: Slot | None
    possessable: bool


@dataclass(frozen=True, slots=True)
class SourcePhrase:
    """The byline's source: a bound source constraint or the answer's resolved
    provenance. ``text`` is empty for an unbound source slot with no provenance, which
    keeps its place."""

    text: str
    slot: Slot | None


@dataclass(frozen=True, slots=True)
class Heading:
    """What the answer is, in possessive order: lead, modifiers, noun, extras, unit,
    roles, how values, subject, period.

    ``lead`` is the possessive actor ("Germany's"). ``modifiers`` are how values before
    the noun, ``how`` those after the roles, silent ones included. ``extras`` qualify a
    graph name (stat type, measurement qualifier). ``unit`` is the unit phrase that
    changes the magnitude ("per capita", `"in percent"`), and ``unit_states`` the refs its
    token states: `UNIT_REF` when the phrase names the unit (`UnitPhrase.names_unit`).
    ``roles`` follow the noun, destination first.
    ``subject`` is the where slot's phrase when no destination names the place.
    ``when_slot`` backs the period. ``family`` is the flow family the members share.
    """

    lead: RolePhrase | None
    modifiers: tuple[HowValue, ...]
    noun: MeasureNoun
    extras: tuple[str, ...]
    unit: str | None
    unit_states: tuple[str, ...]
    roles: tuple[RolePhrase, ...]
    how: tuple[HowValue, ...]
    subject: RolePhrase | None
    period: Period | None
    when_slot: Slot | None
    family: FlowFamily | None


@dataclass(frozen=True, slots=True)
class Byline:
    """The byline after the heading: the latest-year label under ``latest``, the currency
    with its price basis (``unit_text``, "current US dollars", "constant 2024 euros"),
    the source, and the measurement method the identity binds (``method``, None when it
    binds none). ``unit_states`` are the refs the unit token states besides `UNIT_REF`:
    the price-basis axis when ``unit_text`` names one."""

    latest: bool
    unit_text: str | None
    source: SourcePhrase | None
    unit_states: tuple[str, ...] = ()
    method: str | None = None


@dataclass(frozen=True, slots=True)
class HeadingPlan:
    """A Spec's heading and byline."""

    heading: Heading
    byline: Byline


class _NormalizedEntity(NamedTuple):
    """Common dcid, label, and role view of engine and response entity models."""

    dcid: str
    label: str | None
    axis: RoleAxis | None  # None for the observationAbout/subject role


def _normalize_entities(entities: list[Entity] | list[ResolvedEntity]) -> list[_NormalizedEntity]:
    """Normalise each engine or response entity to the heading's common view."""
    result: list[_NormalizedEntity] = []
    for e in entities:
        if isinstance(e, Entity):
            axis = e.role.axis if isinstance(e.role, EntityRoleDirectional) else None
            result.append(_NormalizedEntity(dcid=e.ref.ref, label=e.ref.label, axis=axis))
        else:
            axis = e.role if e.role in ("origin", "destination") else None
            result.append(_NormalizedEntity(dcid=e.ref, label=e.label, axis=axis))
    return result


def _asks_latest(spec: Spec) -> bool:
    """Whether `spec` answers a request for the latest year: its identity requests it, or,
    for a composite whose identity has the latest year it elected
    (`provider.elect_latest_window`), the request did (`ResolutionTrace.requested_window`)."""
    return (
        spec.definition.identity.requested_window.kind == "latest"
        or spec.resolved.trace.requested_window == "latest"
    )


def heading_for(
    spec: Spec,
    *,
    axis_declarations: Mapping[str, str] | None = None,
    keep_how_properties: frozenset[str] = frozenset(),
) -> HeadingPlan:
    """The heading and byline a resolved Spec states (`heading_from_parts`).

    Resolved statistical variables, sources, coverage, scope, facets, open-axis facts, the measure
    label, entity groups and role-axis facts fill the plan from the answer.
    ``axis_declarations`` supplies how-property names and ordering, the code index's
    (`declared_axis_names`) when None. ``keep_how_properties`` keeps
    sibling-distinguishing constraints visible. The slots the identity's five-tuple pins
    (`identity_pinned_properties`) state no how clause. The byline states the
    measurement method the identity binds (`_bound_method_text`), and a unit converted to
    constant prices whose prices deflated it (`UnitConversion.deflation_basis`). It states
    the latest-year label when the request specifies the latest year (`_asks_latest`).

    A Spec that shows no figure of its dataset (`ResolvedSpec.figures_withheld`) states no
    count, and its period is the span of years the request named (`named_window`).
    """
    resolved = spec.resolved
    withheld = resolved.figures_withheld
    plan = heading_from_parts(
        resolved.slots,
        resolved.entities,
        resolved.shape,
        named_window(spec) if withheld else resolved.coverage.window,
        latest=_asks_latest(spec),
        facts=resolved.sentence_facts,
        served=None if withheld else resolved.stat_vars.data_date_range,
        resolved_sources=resolved.trace.resolved_sources,
        coverage=resolved.coverage,
        scope=resolved.scope,
        facets=resolved.facets,
        keep_how_properties=keep_how_properties,
        pinned_properties=identity_pinned_properties(spec.definition.identity),
        open_axis_facts=resolved.open_axis_facts or (),
        axis_declarations=(
            declared_axis_names() if axis_declarations is None else axis_declarations
        ),
        measure_label=resolved.measure_label,
        measure_label_axes=resolved.measure_label_axes,
        measure_label_named_values=resolved.measure_label_named_values,
        unit_request=_unit_request(spec),
        national_currency=_national_currency(spec),
        deflated_by=(
            resolved.unit_conversion.deflation_basis
            if resolved.unit_conversion is not None
            else None
        ),
        entity_groups=resolved.entity_groups,
        role_axis_facts=resolved.role_axis_facts or (),
        counted=not withheld,
    )
    method = _bound_method_text(spec)
    if method is None:
        return plan
    return replace(plan, byline=replace(plan.byline, method=method))


def named_window(spec: Spec) -> TimeWindow | None:
    """The span of years the request named, from the identity, or None when it named none. A
    composite answering a request for the latest year binds the year its data elected
    (`_asks_latest`), which the request did not name."""
    window = spec.definition.identity.requested_window
    if window.kind != "range" or _asks_latest(spec):
        return None
    return TimeWindow(start_year=window.start_year, end_year=window.end_year)


NO_STATED_METHOD = "no stated method"
"""The byline's method text when the identity binds `measurementMethod` to a null ref."""


def _bound_method_text(spec: Spec) -> str | None:
    """The measurement method the identity binds, as the byline states it, or None when
    it binds none. A null ref reads `NO_STATED_METHOD`. A ref, or a set whose served
    observations share one method, reads the served facet's label (`ResolvedFacet.label`). A
    set with per-variable values, or a ref the facets do not label, reads each bound
    ref's humanised dcid (`humanize_ref`), joined."""
    binding = (spec.definition.identity.facets or {}).get("measurementMethod")
    if binding is None:
        return None
    if isinstance(binding, IdentityFacetValueAbsent):
        return NO_STATED_METHOD
    if isinstance(binding, IdentityBindingValue):
        refs = [binding.ref]
    elif isinstance(binding, IdentityBindingSet):
        refs = binding.refs
    else:
        return None
    served = spec.resolved.facets.get("measurementMethod")
    if served is not None and served.ref is not None and served.ref in refs:
        return humanize_ref(served.ref, served.label)
    return join_labels([humanize_ref(ref, None) for ref in refs])


def declared_axis_names() -> dict[str, str]:
    """The code index's how-property dcids mapped to their plain names, in declaration
    order. These are the ``axis_declarations`` every Spec's sentence plan is rendered
    with."""
    return {dcid: declaration.plain_name for dcid, declaration in get_index().declarations.items()}


# An unbound slot's signature, distinct from every bound value set.
_UNBOUND_HOW_SIGNATURE: frozenset[str] = frozenset()


def sibling_how_properties(specs: Sequence[Spec]) -> frozenset[str]:
    """The how properties whose bindings differ across sibling Specs, which each sibling's
    heading keeps visible (``keep_how_properties``) so folding cannot make two siblings
    read alike. A bound slot's signature is its values' dcids or literals. An unbound
    slot's is empty and differs from every bound one."""
    signatures: dict[str, set[frozenset[str]]] = {}
    for spec in specs:
        for slot in spec.resolved.slots:
            if slot.key.axis != "how" or slot.key.property is None:
                continue
            binding = slot.binding
            if isinstance(binding, BindingValue):
                signature = frozenset({value_signature(binding.value)})
            elif isinstance(binding, BindingSet):
                signature = frozenset(value_signature(v) for v in binding.values)
            else:
                signature = _UNBOUND_HOW_SIGNATURE
            signatures.setdefault(slot.key.property.ref, set()).add(signature)
    return frozenset(prop for prop, seen in signatures.items() if len(seen) > 1)


def value_signature(value: SlotValue) -> str:
    """A slot value's ref dcid or literal, which display-label changes leave alone."""
    return value.ref.ref if value.ref is not None else (value.literal or "")


def _unit_request(spec: Spec) -> IdentityUnitRequest | None:
    """The identity's unit request, when the request converts the answer."""
    unit_binding = (spec.definition.identity.facets or {}).get("unit")
    return unit_binding.request if isinstance(unit_binding, IdentityFacetValueRequest) else None


def _national_currency(spec: Spec) -> IdentityCurrencyRole | None:
    """The role whose entities' currency the identity's unit binds, when it binds one."""
    unit_binding = (spec.definition.identity.facets or {}).get("unit")
    if isinstance(unit_binding, IdentityFacetValueNationalCurrency):
        return unit_binding.national_currency
    return None


def heading_from_parts(
    slots: list[Slot],
    entities: list[Entity] | list[ResolvedEntity],
    shape: ShapeLike,
    window: TimeWindow | None,
    *,
    latest: bool = False,
    facts: SentenceFacts | None = None,
    served: DateRange | None = None,
    resolved_sources: Sequence[GraphRef] | None = None,
    coverage: Coverage | None = None,
    scope: ResolvedScope | None = None,
    facets: Mapping[str, ResolvedFacet] | None = None,
    keep_how_properties: frozenset[str] = frozenset(),
    pinned_properties: frozenset[str],
    open_axis_facts: Sequence[OpenConstraintAxisFact] = (),
    axis_declarations: Mapping[str, str] | None = None,
    measure_label: str | None = None,
    measure_label_axes: Sequence[str] = (),
    measure_label_named_values: Sequence[tuple[str, str]] = (),
    unit_request: IdentityUnitRequest | None = None,
    national_currency: IdentityCurrencyRole | None = None,
    deflated_by: DeflationBasis | None = None,
    entity_groups: Mapping[str, EntityGroup] | None = None,
    role_axis_facts: Sequence[RoleAxisFact] = (),
    member_dcids: Sequence[str] = (),
    counted: bool = True,
) -> HeadingPlan:
    """Build a heading in possessive order (actor, measure noun, counterpart, period),
    then its byline (latest-year label, unit, source).

    The actor leads in possessive form when it names one entity: the flow family's
    possessor role (`RoleWording.possessor`: the provider for aid, the debtor for debt),
    or the subject place when no flow role applies. "Germany's gross ODA disbursements
    to Kenya", "Japan's GDP per capita in PPP international dollars". Every other role
    follows the noun with its family preposition, destination first ("owed to China",
    "from the 27 EU member states"), and before the how values the heading states ("to
    Nigeria for basic health care"). Role wording comes from
    ``dfo_data_tools.platform.vocabulary.roles.role_wording`` for the members' flow family, else
    ``GENERIC_ROLE_WORDING``, and graph role names do not reach the text. A role of more
    than three entities reads as a count, a role asked for as a group
    (``entity_groups``) by the group's size and name, and an open role by its count, or
    "all" when the answer serves the total.

    The noun is a bound what value's label, else the measure label or authored noun with
    each shared flow type's short name, else a graph name (`_resolve_noun`). The how axes
    the noun states (`MeasureNoun.consumed_axes`) are silent. Beside a label or authored
    noun, open axes whose members agree on one value restrict nothing and are silent too.
    With a graph name those values describe the indicator ("female fertility rate", "person
    ... with income") and affect the heading. A bound how value restricts the answer to
    values allowed by the slot's observed options. Those options are a door's sample, the recalled members on a first
    answer and the posted members on a resubmit, so a value read as restricting nothing
    on one door would speak on the other. A unit that changes the magnitude follows the
    noun (`unit_heading_phrase`). A currency and other units stay out. ``unit_request`` is
    the identity's unit request, whose currency and price basis belong to the byline's
    unit, and ``deflated_by`` whose prices deflated its conversion to constant prices.

    The period is the span the answer serves (`served_period`). The byline states "Latest
    year with data" when ``latest`` marks a request for the latest year, the currency
    with its price basis (`_byline_unit`), and the source, a bound
    source constraint or the resolved provenance.

    ``shape`` needs only ``ShapeLike`` fields. ``facts`` are what the served members give
    (`ResolvedSpec.sentence_facts`), namely one member's name and the flow family.
    ``served`` is the date range the answer serves over them
    (`ResolvedStatVars.data_date_range`), which gives the period. ``facts``, ``served``,
    ``resolved_sources``, ``coverage``, ``scope``, ``facets`` and
    ``role_axis_facts`` fill resolved values into open slots and roles.
    Pre-materialisation callers omit them, leaving their slots silent, the unit absent,
    and open roles unstated. ``keep_how_properties`` preserves sibling-distinguishing
    constraints that a `StatVar` name or a single value would fold away.
    ``pinned_properties`` names the slots the identity's five-tuple pins, whose one value
    cannot distinguish members: they and their open-axis facts are silent.
    ``open_axis_facts`` supplies the served members' shared values. ``axis_declarations``
    maps property dcids to code-index names in declaration order. ``measure_label_axes``
    are the partition axes the measure label states, and ``measure_label_named_values``
    the code pairs its authored text names. ``entities`` accepts engine
    ``Entity`` or wire ``ResolvedEntity`` values. ``member_dcids`` are the elected
    members' `StatVar` dcids, which name the flow family before materialise has served any
    `StatVar`, so a bind-time heading orders and words its roles as the final one does.
    With ``counted`` False every phrase that reads as a count names what it counts alone:
    "the DAC donors", "several donors", "several sources".
    """
    norm_entities = _normalize_entities(entities)
    constraints = shared_constraint_values(slots, open_axis_facts)
    family = _flow_family(shape, facts, constraints, member_dcids=member_dcids)
    wording = role_wording(family)
    groups = entity_groups or {}

    noun = _resolve_noun(
        slots,
        shape,
        # A label equal to its dcid is no name (`candidates._graph_name`).
        None if facts is None else [m.label for m in facts.members if m.label != m.ref],
        measure_label,
        measure_label_axes,
        measure_label_named_values,
        constraints,
    )
    modifiers, how = _how_phrases(
        slots,
        noun,
        keep_how_properties=keep_how_properties,
        pinned_properties=pinned_properties,
        open_axis_facts=open_axis_facts,
        axis_declarations=axis_declarations,
        wording=wording,
    )

    where_slot = _find_slot(slots, axis="where")
    roles = _role_phrases(
        norm_entities,
        wording=wording,
        where_slot=where_slot,
        entity_groups=groups,
        role_axis_facts=role_axis_facts,
        scope=scope,
        coverage=coverage,
        # A spoken how value narrows a role's members, so "all" would overstate them.
        states_all=family is not None
        and facts is not None
        and bool(facts.members)
        and not any(value.text for value in (*modifiers, *how)),
        datasets=served_datasets(facts, member_dcids),
        counted=counted,
    )
    subject = (
        None
        if "destination" in roles
        else _subject_phrase(
            where_slot,
            group=groups.get("observationAbout"),
            coverage=coverage,
            counted=counted,
        )
    )
    lead: RolePhrase | None = None
    if wording.possessor in roles and roles[wording.possessor].possessable:
        lead = roles.pop(wording.possessor)
    elif not roles and subject is not None and subject.possessable:
        lead, subject = subject, None

    unit_text, basis = _byline_unit(
        shape,
        facets,
        unit_request=unit_request,
        national_currency=national_currency,
        deflated_by=deflated_by,
        graph_measure_name=None if noun.stated else noun.text,
        wording=wording,
    )
    unit_states = (axis_ref(PRICE_BASIS_AXIS, slots),) if unit_text and basis is not None else ()
    noun = replace(
        noun, states=_noun_states(noun, (*modifiers, *how), slots, unit_states=unit_states)
    )

    extras = tuple(measure_extras(shape)) if noun.kind == "graph_name" else ()
    # Only a graph name can include its unit in the name.
    graph_text = (
        None
        if noun.stated
        else " ".join(text for text in (*(v.text for v in modifiers), noun.text, *extras) if text)
    )
    unit_phrase = unit_heading_phrase(shape, facets, graph_text, wording=wording)
    heading = Heading(
        lead=lead,
        modifiers=tuple(modifiers),
        noun=noun,
        extras=extras,
        unit=unit_phrase.text or None,
        unit_states=(UNIT_REF,) if unit_phrase.text and unit_phrase.names_unit else (),
        roles=tuple(roles.values()),
        how=tuple(how),
        subject=subject,
        period=served_period(served, window),
        when_slot=_find_slot(slots, axis="when"),
        family=family,
    )
    byline = Byline(
        latest=latest,
        unit_text=unit_text or None,
        source=_source_phrase(slots, resolved_sources, counted=counted),
        unit_states=unit_states,
    )
    return HeadingPlan(heading=heading, byline=byline)


def _resolve_noun(
    slots: list[Slot],
    shape: ShapeLike,
    sv_labels: list[str] | None,
    measure_label: str | None,
    measure_label_axes: Sequence[str],
    measure_label_named_values: Sequence[tuple[str, str]],
    constraints: Mapping[str, str],
) -> MeasureNoun:
    """Choose the measure noun and the axes it states.

    Prefer bound what labels, then the engine's ``measure_label``, then the authored
    IDS or WEO noun (`measure_noun`), then ``fallback_what``. A label or noun takes
    each shared flow type's short name before its head ("gross ODA disbursements") and
    states that flow-type axis, and states each axis whose value it names
    (`_stated_noun`).
    """
    what_slot = _find_slot(slots, axis="what")
    what_labels = binding_labels(what_slot.binding) if what_slot else []
    if what_labels:
        return MeasureNoun(join_labels(what_labels), "bound", what_slot)
    if measure_label is not None:
        return _stated_noun(
            measure_label,
            "label",
            what_slot,
            axes=measure_label_axes,
            named_values=measure_label_named_values,
            constraints=constraints,
        )
    authored = authored_measure_noun(shape, constraints)
    if authored is not None:
        return _stated_noun(
            authored.noun,
            "authored",
            what_slot,
            axes=authored.axes,
            named_values=authored.named_values,
            constraints=constraints,
        )
    text, used_sv_name = fallback_what(shape, sv_labels, slots)
    return MeasureNoun(text, "stat_var_name" if used_sv_name else "graph_name", what_slot)


def _stated_noun(
    text: str,
    kind: NounKind,
    slot: Slot | None,
    *,
    axes: Sequence[str],
    named_values: Sequence[tuple[str, str]],
    constraints: Mapping[str, str],
) -> MeasureNoun:
    """A measure label or authored noun with the shared flow type's short name, and the
    axes it states.

    The short name goes before the noun's head (`with_short_names`) unless the noun
    names that flow type itself. Either way the flow-type axis joins the noun's
    ``measure_axes``. Each of the noun's ``named_values`` that the members share names
    its property (`MeasureNoun.named_axes`).
    """
    named = [prop for prop, value in named_values if constraints.get(prop) == value]
    short_names = flow_short_names(constraints)
    measure_axes = (*axes, *(prop for prop, _ in short_names))
    return MeasureNoun(
        with_short_names(text, [name for prop, name in short_names if prop not in named]),
        kind,
        slot,
        measure_axes,
        tuple(prop for prop in named if prop not in measure_axes),
    )


def _noun_states(
    noun: MeasureNoun,
    values: Sequence[HowValue],
    slots: Sequence[Slot],
    *,
    unit_states: Sequence[str],
) -> tuple[str, ...]:
    """The refs the noun's token states besides its slot: each how value silent
    because the noun says it (`HowValue.named_by_noun`), then each axis the noun states
    (`MeasureNoun.consumed_axes`, `axis_ref`). A ref the unit token states
    (``unit_states``) is the unit's."""
    refs = [value.slot.key.as_ref() for value in values if value.named_by_noun and value.slot]
    refs.extend(axis_ref(prop, slots) for prop in (*noun.measure_axes, *noun.named_axes))
    own = noun.slot.key.as_ref() if noun.slot is not None else None
    return tuple(ref for ref in dict.fromkeys(refs) if ref != own and ref not in unit_states)


def _how_phrases(
    slots: list[Slot],
    noun: MeasureNoun,
    *,
    keep_how_properties: frozenset[str],
    pinned_properties: frozenset[str],
    open_axis_facts: Sequence[OpenConstraintAxisFact],
    axis_declarations: Mapping[str, str] | None,
    wording: RoleWording,
) -> tuple[list[HowValue], list[HowValue]]:
    """The modifiers before the noun and the how values after the roles (`how_values`).

    A how slot on one of the noun's ``measure_axes``, or one the identity's five-tuple pins
    (``pinned_properties``), is silent and follows the other how values. One on the noun's
    ``named_axes`` is silent in its place. Open-axis facts on a
    consumed axis say nothing. Beside a label or authored noun, the values the members
    share restrict nothing, so open-axis facts stay silent unless ``keep_how_properties``
    names them, and the noun states their slots (``settled_axes``). A `StatVar` name folds
    other bound how slots unless ``keep_how_properties`` protects them.
    """
    measure_axes = frozenset(noun.measure_axes) | pinned_properties
    consumed = noun.consumed_axes | pinned_properties
    settled = frozenset(
        fact.property
        for fact in open_axis_facts
        if noun.stated
        and fact.property not in consumed
        and fact.property not in keep_how_properties
        and not fact.varies
        and fact.value is not None
    )
    walked: list[Slot] = []
    measure_slots: list[Slot] = []
    for slot in slots:
        prop_dcid = slot.key.property.ref if slot.key.property else None
        if slot.key.axis == "how" and prop_dcid in measure_axes:
            measure_slots.append(slot)
        else:
            walked.append(slot)
    modifiers, how = how_values(
        walked,
        graph_name=None if noun.stated else noun.text,
        used_sv_name=noun.kind == "stat_var_name",
        keep_how_properties=keep_how_properties,
        open_axis_facts=[
            fact
            for fact in open_axis_facts
            if fact.property not in consumed
            and (not noun.stated or fact.property in keep_how_properties)
        ],
        axis_declarations=axis_declarations,
        named_axes=frozenset(noun.named_axes),
        settled_axes=settled,
        wording=wording,
    )
    how.extend(
        HowValue(
            slot.key.property.ref if slot.key.property else None, "", "", slot, named_by_noun=True
        )
        for slot in measure_slots
    )
    return modifiers, how


# More entities than this in one role read as a count (`"27 donors"`).
_MAX_NAMED_ENTITIES = 3

# Flow roles in heading order after the noun: "to Kenya from Germany".
_ROLE_ORDER: tuple[RoleAxis, ...] = ("destination", "origin")

# Coverage dimension labels that count an open role's entities, by the role they count.
_ROLE_COVERAGE_LABELS: Mapping[str, RoleAxis] = {
    "recipients": "destination",
    "providers": "origin",
}


def _entities_text(
    labels: list[str], *, group: EntityGroup | None, plural: str, counted: bool
) -> str:
    """Name a role's entities: by group and count (`group_text`), by count past three,
    else by name. With ``counted`` False a group reads without its size and more than three
    entities read as "several"."""
    if group is not None and len(labels) > 1:
        return group_text(len(labels) if counted else None, group)
    if len(labels) > _MAX_NAMED_ENTITIES:
        return f"{len(labels)} {plural}" if counted else f"several {plural}"
    return join_labels(labels)


def _role_entities_text(
    entities: Sequence[_NormalizedEntity],
    *,
    axis: RoleAxis,
    noun: RoleNoun,
    group: EntityGroup | None,
    plural: str,
    counted: bool,
    datasets: Collection[str],
) -> str:
    """Name the entities a flow role binds (`_entities_text`), its residual members after
    the others and worded by side (`residual_members_text`), since "Africa, unallocated by
    country" is no place in Africa: "the 60 countries and territories in Africa and 7 unallocated
    amounts".
    `party_split` in ``datasets`` says which are residual, as it does for an open role
    (`open_role_reading`). Up to three entities with no group read by name, residual or not.
    With ``counted`` False the residual members read without their number."""
    labels = {entity.dcid: entity_name(entity.dcid, entity.label) for entity in entities}
    residuals: tuple[str, ...] = ()
    if len(labels) > 1 and (group is not None or len(labels) > _MAX_NAMED_ENTITIES):
        residuals = party_split(
            list(labels), axis=axis, parties=get_index().parties, datasets=datasets
        ).residuals
    named = [label for dcid, label in labels.items() if dcid not in residuals]
    named_text = _entities_text(named, group=group, plural=plural, counted=counted)
    if not residuals:
        return named_text
    residual_text = residual_members_text(axis, len(residuals), noun)
    if not counted:
        residual_text = residual_text.removeprefix(f"{len(residuals)} ")
    return f"{named_text} and {residual_text}" if named else residual_text


def open_role_reading(
    axis: RoleAxis,
    noun: RoleNoun,
    *,
    role_axis_facts: Sequence[RoleAxisFact],
    scope: ResolvedScope | None,
    coverage: Coverage | None,
    states_all: bool,
    datasets: Collection[str] = (),
) -> tuple[str, list[_NormalizedEntity]] | None:
    """Return the text and entities naming an open role, or None when nothing is known.

    The scope's members on that axis split as the role axis fact splits them
    (`dfo_data_tools.indexes.code_index.views.party_kinds.party_split`, in ``datasets``, the provenances of the served statistical variables). A
    scope of one member names that member, and one whose members leave one party beside
    its totals and residual members names that party, with its residual members after it
    ("Ethiopia and 2 unallocated amounts"), where the role's `RoleAxisFact`, when there is
    one, also counts one party. Otherwise the members are counted by the role's
    `RoleAxisFact`, else by the scope's split, else by a coverage dimension counting the
    role, each with its residual members (`BreadthDim.residual_count` on the dimension).
    The count reads "{n} {plural}", and residual members follow the parties, worded by side
    (`residual_members_text`): "81 recipients and 10 unallocated amounts", "40 creditors and
    1 unspecified creditor". A side of residual members alone reads them alone. Otherwise a
    count of one party with no name says nothing, so it reads nothing. With no count,
    ``states_all`` reads the role as every entity in it ("all creditors").
    """
    members = list(scope.members) if scope is not None and scope.axis == axis else []
    split = _scope_split(axis, members, datasets=datasets) if len(members) > 1 else None
    named: ResolvedEntity | None = None
    if len(members) == 1:
        named = members[0]
    elif (
        split is not None
        and split.party_count == 1
        and _fact_parties(axis, role_axis_facts)
        in (
            None,
            1,
        )
    ):
        named = next(member for member in members if member.ref == split.parties[0])
    if named is not None:
        entity = _NormalizedEntity(dcid=named.ref, label=named.label, axis=axis)
        name = entity_name(named.ref, named.label)
        residuals = split.residual_count if split is not None else 0
        if residuals:
            name = f"{name} and {residual_members_text(axis, residuals, noun)}"
        return name, [entity]
    counted = _open_role_counts(
        axis, role_axis_facts=role_axis_facts, split=split, coverage=coverage
    )
    if counted is None:
        return (f"all {noun.plural}", []) if states_all else None
    parties, residuals = counted
    if not residuals:
        return (f"{parties} {noun.plural}", []) if parties > 1 else None
    residual_text = residual_members_text(axis, residuals, noun)
    if not parties:
        return residual_text, []
    return f"{parties} {noun.singular if parties == 1 else noun.plural} and {residual_text}", []


def served_datasets(facts: SentenceFacts | None, member_dcids: Sequence[str]) -> frozenset[str]:
    """The provenances that publish the served statistical variables (`CodeIndex.statvar_provenances`),
    the datasets the role axis facts are split in (`spec_build._role_axis_facts`): the
    served members (`SentenceFacts.members`), else the elected `member_dcids`."""
    members = [member.ref for member in (facts.members if facts is not None else ())]
    return get_index().statvar_provenances(members or member_dcids)


def _scope_split(
    axis: RoleAxis, members: Sequence[ResolvedEntity], *, datasets: Collection[str]
) -> PartySplit:
    """The scope's `members` on `axis`, split as the role axis fact splits them
    (`dfo_data_tools.indexes.code_index.views.party_kinds.party_split`), in `datasets`, the provenances the answer serves."""
    return party_split(
        [member.ref for member in members],
        axis=axis,
        parties=get_index().parties,
        datasets=datasets,
    )


def _fact_parties(axis: RoleAxis, role_axis_facts: Sequence[RoleAxisFact]) -> int | None:
    """The parties the role's `RoleAxisFact` on `axis` counts, its members less its
    residual members, or None with no fact counting them."""
    for fact in role_axis_facts:
        if fact.role == axis and fact.member_count is not None:
            return fact.member_count - (fact.residual_count or 0)
    return None


def _open_role_counts(
    axis: RoleAxis,
    *,
    role_axis_facts: Sequence[RoleAxisFact],
    split: PartySplit | None,
    coverage: Coverage | None,
) -> tuple[int, int] | None:
    """The parties and residual members of the open role on `axis`, read as
    `open_role_reading` describes, or None when nothing counts them."""
    for fact in role_axis_facts:
        if fact.role == axis and fact.member_count is not None:
            residuals = fact.residual_count or 0
            return fact.member_count - residuals, residuals
    if split is not None:
        return split.party_count, split.residual_count
    if isinstance(coverage, (CoverageExact, CoverageBreadth)):
        for dim in coverage.dimensions or ():
            if _ROLE_COVERAGE_LABELS.get(dim.label) == axis:
                residuals = dim.residual_count or 0
                return dim.count - residuals, residuals
    return None


def _role_phrases(
    norm_entities: list[_NormalizedEntity],
    *,
    wording: RoleWording,
    where_slot: Slot | None,
    entity_groups: Mapping[str, EntityGroup],
    role_axis_facts: Sequence[RoleAxisFact],
    scope: ResolvedScope | None,
    coverage: Coverage | None,
    states_all: bool,
    datasets: Collection[str] = (),
    counted: bool = True,
) -> dict[RoleAxis, RolePhrase]:
    """Return each flow role's phrase, destination first, with the family's preposition.

    A role with entities names them (`_role_entities_text`). An open role reads its count or
    "all" (`open_role_reading`). The destination includes the where slot, which it shares
    with the subject, so a destination with no entities of its that the heading states
    names the places that slot binds, the subject entities. A destination the role scope
    default filled (`scope` on the destination) keeps its scope reading.
    """
    subject = (
        []
        if scope is not None and scope.axis == "destination"
        else [entity for entity in norm_entities if entity.axis is None]
    )
    phrases: dict[RoleAxis, RolePhrase] = {}
    for axis in _ROLE_ORDER:
        noun = wording.noun(axis)
        entities = [entity for entity in norm_entities if entity.axis == axis]
        group_key: str = axis
        reading = (
            None
            if entities
            else open_role_reading(
                axis,
                noun,
                role_axis_facts=role_axis_facts,
                scope=scope,
                coverage=coverage,
                states_all=states_all,
                datasets=datasets,
            )
        )
        if reading is not None and axis == "destination" and subject:
            entities, group_key, reading = subject, "observationAbout", None
        if entities:
            group = entity_groups.get(group_key) if len(entities) > 1 else None
            plural = noun.plural
            if group is not None and (index := get_index()).reads_party_closure(
                group.ref, [e.dcid for e in entities]
            ):
                # A party read through its closure names its parties, as its departure does.
                group = None
                plural = plural_noun(index.declared_role_noun(datasets, axis))
            text = _role_entities_text(
                entities,
                axis=axis,
                noun=noun,
                group=group,
                plural=plural,
                counted=counted,
                datasets=datasets,
            )
            possessable = len(entities) == 1 and group_key not in entity_groups
        elif reading is None:
            continue
        else:
            text, entities = reading
            possessable = False
        phrases[axis] = RolePhrase(
            axis=axis,
            preposition=noun.preposition,
            text=text,
            entity_dcids=tuple(e.dcid for e in entities),
            slot=where_slot if axis == "destination" else None,
            possessable=possessable,
        )
    return phrases


def _subject_phrase(
    where_slot: Slot | None,
    *,
    group: EntityGroup | None,
    coverage: Coverage | None,
    counted: bool = True,
) -> RolePhrase | None:
    """Return the where slot's phrase for a heading with no destination, or None.

    Bound places read like a role's entities, with "in", and one place can lead the
    heading in possessive form. An unbound slot reads coverage ("worldwide", "across 78
    countries") as body text and has its place with empty text otherwise.
    """
    if where_slot is None:
        return None
    labels = entity_labels(where_slot.binding)
    if labels:
        dcids = tuple(v.ref.ref for v in binding_values(where_slot.binding) if v.ref)
        return RolePhrase(
            axis=None,
            preposition="in",
            text=_entities_text(labels, group=group, plural="places", counted=counted),
            entity_dcids=dcids,
            slot=where_slot,
            possessable=len(labels) == 1 and group is None,
        )
    return RolePhrase(
        axis=None,
        preposition=None,
        text=_resolved_where_text(coverage),
        entity_dcids=(),
        slot=where_slot,
        possessable=False,
    )


def _flow_family(
    shape: ShapeLike,
    facts: SentenceFacts | None,
    constraints: Mapping[str, str],
    *,
    member_dcids: Sequence[str] = (),
) -> FlowFamily | None:
    """The flow family the members share (`flow_family`), or None.

    The members are the elected ``member_dcids`` when known, else the served members
    (`SentenceFacts.members`). For statistical variables outside the index, each constraint property
    list the served members state is one member, valued from the values every member
    shares. With none, the shared values stand for the one member.
    """
    stat_vars = list(member_dcids) or [
        member.ref for member in (facts.members if facts is not None else ())
    ]
    members = [
        {prop_dcid: constraints.get(prop_dcid, "") for prop_dcid in properties}
        for properties in (facts.constraint_properties if facts is not None else ())
    ]
    if not members and constraints:
        members = [dict(constraints)]
    population_type = shape.population_type.ref if shape.population_type else None
    return flow_family(
        index=get_index(),
        population_type=population_type,
        stat_vars=stat_vars,
        members=members,
    )


def _byline_unit(
    shape: ShapeLike,
    facets: Mapping[str, ResolvedFacet] | None,
    *,
    unit_request: IdentityUnitRequest | None,
    national_currency: IdentityCurrencyRole | None,
    deflated_by: DeflationBasis | None,
    graph_measure_name: str | None,
    wording: RoleWording,
) -> tuple[str, PriceBasis | None]:
    """The byline's currency with its price basis, or empty when the byline states none,
    and the price basis it names, None when it names none.

    Every currency reads here, by its plural noun (`currency_noun`): "current US dollars",
    "constant 2024 euros", "current Guatemalan quetzales" (`price_basis_phrase`). The unit
    facet's ISO code (`ResolvedFacet.currency`) says which currency it is. A unit request
    for a role's currency names no single unit facet, so it reads as that role's currency
    (`"constant 2024 donor currency"`, `_role_currency_noun`), as does a unit bound to each
    entity's currency (``national_currency``) whose served facets name no one currency
    ("current national currency"). Other units are stated by
    the heading when they change the magnitude (`unit_heading_phrase`) or needed by no
    reader. A variable-level unit selection whose entries disagree (``per_series``) reads nothing.
    The price basis is the unit request's, else the one the unit facet reports as stated in the data
    (`ResolvedFacet.stated_prices`), with the base year and chaining of a unit the
    registry prices (`price_basis`). A currency unit no fact prices reads as its currency
    alone ("US dollars"). A unit request's constant prices also name
    ``deflated_by``, whose prices deflated the conversion: `"constant 2024 Nigerian naira,
    donor prices"`.

    ``graph_measure_name`` is the graph name the heading states for the measure, None
    when an authored noun or measure label states it. Only a graph name is read as text.
    A name that already states the unit's currency ("gross domestic product at current
    prices in US dollars", `names_currency`) leaves the byline without a unit, so it
    reads once.
    """
    unit = (facets or {}).get("unit")
    unit_class = None
    if unit is not None and unit.ref is not None:
        denominator = shape.measurement_denominator
        unit_class = classify_unit(
            unit=unit.ref,
            denominator=denominator.ref if denominator is not None else None,
            currency_units=facet_currency_units(unit),
        )
    if unit is not None and unit_class is not None and unit_class.currency is not None:
        if graph_measure_name is not None and names_currency(
            graph_measure_name, unit_class.currency
        ):
            return "", None
        noun = currency_noun(unit_class.currency, label=unit.label)
    elif unit_request is not None and isinstance(unit_request.currency, IdentityCurrencyRole):
        noun = _role_currency_noun(unit_request.currency, wording)
    elif national_currency is not None:
        noun = _role_currency_noun(national_currency, wording)
    else:
        return "", None
    stated_prices = unit.stated_prices if unit is not None else None
    stated = stated_prices[0] if stated_prices is not None and len(stated_prices) == 1 else None
    basis = price_basis(
        requested=(
            PriceBasis(
                prices=unit_request.prices,
                base_year=unit_request.base_year,
                deflated_by=deflated_by,
            )
            if unit_request is not None
            else None
        ),
        unit_class=unit_class if stated is not None else None,
        stated=stated,
    )
    return price_basis_phrase(basis, currency_noun=noun), basis


def _role_currency_noun(currency: IdentityCurrencyRole, wording: RoleWording) -> str:
    """The noun of a role's currency: `"donor currency"`, "recipient currency", or
    "national currency" for the subject."""
    if currency.role == "observationAbout":
        return "national currency"
    return f"{wording.noun(currency.role).singular} currency"


def _source_phrase(
    slots: list[Slot], resolved_sources: Sequence[GraphRef] | None, *, counted: bool = True
) -> SourcePhrase | None:
    """The source: a bound source constraint, else the answer's resolved provenance,
    which no slot backs because source options are not published. An unbound source
    slot with no provenance has its place with empty text. No slot and no provenance
    give None."""
    source_slot = _find_slot(slots, axis="source")
    source_labels = binding_labels(source_slot.binding) if source_slot else []
    if source_labels:
        # Humanise before joining because source-identifier matching uses the full label.
        text = join_labels([humanize_source_label(label) for label in source_labels])
        return SourcePhrase(text, source_slot)
    resolved_source = _resolved_source_text(resolved_sources, counted=counted)
    if resolved_source:
        return SourcePhrase(resolved_source, None)
    if source_slot is not None:
        return SourcePhrase("", source_slot)
    return None


def _find_slot(slots: list[Slot], *, axis: str) -> Slot | None:
    """The first Slot on `axis`, or None when the shape declares no such slot."""
    for slot in slots:
        if slot.key.axis == axis:
            return slot
    return None


def _resolved_where_text(coverage: Coverage | None) -> str:
    """Return the resolved place scope label, or empty when unavailable.

    Read ``worldwide``, ``places``, or ``countries`` from exact or breadth coverage. A
    role's count reads through `open_role_reading`. ``worldwide`` renders as-is. Other
    labels use "across N <label>" when count exceeds one. Omit count one because
    coverage has no entity name. Other coverage types and dimensions produce no text.
    """
    if coverage is None or not isinstance(coverage, (CoverageExact, CoverageBreadth)):
        return ""
    if not coverage.dimensions:
        return ""
    for dim in coverage.dimensions:
        if dim.label == "worldwide":
            return "worldwide"
        if dim.label in ("places", "countries"):
            return f"across {dim.count} {dim.label}" if dim.count != 1 else ""
    return ""


def _resolved_source_text(
    resolved_sources: Sequence[GraphRef] | None, *, counted: bool = True
) -> str:
    """Render one to three resolved sources by name, or four or more as a count, "several"
    with ``counted`` False.

    Humanise each source before joining so raw import identifiers are split
    individually. No sources returns empty text.
    """
    if not resolved_sources:
        return ""
    if len(resolved_sources) >= 4:
        return f"{len(resolved_sources)} sources" if counted else "several sources"
    return join_labels([humanize_source_label(humanize(ref)) for ref in resolved_sources])
