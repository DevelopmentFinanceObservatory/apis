"""Facts, without text, about how a part's answer differs from its request;
`render.parts.departures` words them.

A fact's `binding_ref` matches the sentence token whose edit clears it, None when no edit does. A
fact raised mid-pipeline is keyed by its warning and kept only while that warning survives. The rest
are read off the Spec and its operations.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Collection, Iterable, Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

from dfo_apis.search.families.values.measure_election import identity_dataset
from dfo_apis.search.models.parts.departure import (
    SOURCE_REF,
    UNIT_REF,
    WHERE_REF,
    role_ref,
)
from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.request import (
    Operation,
)
from dfo_apis.search.models.spec.observations import (
    ObservationSeries,
)
from dfo_apis.search.models.spec.resolved_facts import (
    ResolvedFacet,
)
from dfo_apis.search.models.spec.scope import (
    ProviderBinding,
    SlotBinding,
)
from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_apis.search.models.terms.entity import (
    EntityGroup,
)
from dfo_apis.search.models.terms.grammar import (
    GraphRef,
    ProvenanceRef,
    Slot,
)
from dfo_apis.search.models.terms.identity import (
    IdentityWindowRange,
)
from dfo_apis.search.models.terms.vocab import (
    BindingProvenance,
    OperationVerb,
    PartyClass,
)
from dfo_apis.search.reading.words.role_sets import GivingRole, givers_noun
from dfo_apis.search.render.facts.departure_fact import (
    DepartureFact,
    SummedCode,
    UndirectedRule,
    UnservedMembers,
    ordered_facts,
)
from dfo_apis.search.render.facts.words import content_words
from dfo_apis.search.render.phrases.labels import join_labels
from dfo_apis.search.scope.axes.region import is_residual, region_residuals
from dfo_apis.search.scope.edits import counted_bilateral_source
from dfo_data_tools.indexes.code_index.model.composites import binds_composite, provenance_datasets
from dfo_data_tools.indexes.code_index.model.declarations import CODE_SYSTEMS, DeclaredParent
from dfo_data_tools.indexes.code_index.model.scope_conventions import destination_side
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.unit_words.currency_nouns import currency_noun
from dfo_data_tools.platform.vocabulary.roles import (
    RoleAxis,
    role_key_axis,
)

if TYPE_CHECKING:
    from dfo_apis.search.retrieval.plans.read_plan import WindowGap
    from dfo_data_tools.indexes.code_index.model.types import CodeRow, PartyRow

WHEN_REF = "when:"
type WarningKey = tuple[str, str]
"""A warning's `(code, message)`."""
type FactsByWarning = Mapping[WarningKey, DepartureFact]
_DECLARED_PARENTS: Mapping[tuple[str, str], DeclaredParent] = MappingProxyType(
    {
        (config.code_system, parent.dcid): parent
        for config in CODE_SYSTEMS
        for parent in config.declared_parents
    }
)
NO_ENTITY_WORDS: Mapping[str, str] = MappingProxyType({})
MODELLED_MEASUREMENT_METHODS: frozenset[str] = frozenset({"Modelled", "Estimated"})
"""DFO's facet methods whose values are modelled or estimated rather than reported."""

OPERATIONS_NOT_RUN: frozenset[OperationVerb] = frozenset(
    {"rank", "aggregate", "growth", "share_of", "forecast"}
)
"""The verbs that compute a new figure. Search runs none of them."""


def warning_key(warning: Warning) -> WarningKey:
    return warning.code, warning.message


def surviving_facts(
    raised: FactsByWarning, warnings: Iterable[Warning]
) -> tuple[DepartureFact, ...]:
    """The raised facts whose warning survives, in `DEPARTURE_ORDER`."""
    return ordered_facts(
        fact for key in dict.fromkeys(map(warning_key, warnings)) if (fact := raised.get(key))
    )


OPERATION_WORDS: frozenset[str] = frozenset(
    {
        "trend",
        "trends",
        "compare",
        "comparing",
        "comparison",
        "versus",
        "vs",
        "rank",
        "ranked",
        "ranking",
        "top",
        "bottom",
        "most",
        "least",
        "highest",
        "lowest",
        "largest",
        "smallest",
        "biggest",
        "total",
        "change",
        "changed",
        "growing",
        "why",
        "overview",
    }
)
"""Words for an operation or for what Search shows anyway; a dropped phrase containing one needs no
departure.
"""


def names_request(phrase: str) -> bool:
    """Whether a dropped phrase asks for something the answer could apply."""
    words = content_words(phrase)
    return bool(words) and not words & OPERATION_WORDS


def stated_facts(
    facts: Iterable[DepartureFact], *, stated: Sequence[frozenset[str]]
) -> tuple[DepartureFact, ...]:
    """The facts a part states, in `DEPARTURE_ORDER`, dropping those that tell the reader nothing
    new.

    Dropped: a price basis not applied where the byline states none, and a measure qualifier already
    in the heading or byline. An exclusion (`left_out`) is never dropped here, since a part stating
    the words shows the thing left out.
    """
    return ordered_facts(
        fact
        for fact in facts
        if not (
            fact.code == "measure_not_applied"
            and fact.binding_ref == UNIT_REF
            and fact.shown is None
        )
        and not _qualifier_stated(fact, stated)
    )


def _qualifier_stated(fact: DepartureFact, stated: Sequence[frozenset[str]]) -> bool:
    if fact.code != "measure_not_applied" or fact.binding_ref == UNIT_REF or fact.left_out:
        return False
    if fact.shown is not None:
        return False
    asked = content_words(fact.asked or "")
    return any(asked <= words for words in stated)


def qualifier_property(named: Sequence[GraphRef]) -> str | None:
    index = get_index()
    properties = {row.code_system for ref in named if (row := index.code_by_dcid(ref.ref))}
    return properties.pop() if len(properties) == 1 else None


def measure_not_applied(*, asked: str, property_dcid: str | None) -> DepartureFact:
    """A measure qualifier the answer does not apply."""
    return DepartureFact(
        code="measure_not_applied",
        binding_ref=f"how:{property_dcid}" if property_dcid else None,
        asked=asked,
    )


def measure_shown_instead(*, read: str, shown: str) -> DepartureFact:
    """An answer showing measure `shown` where the default datasets read `read`."""
    return DepartureFact(code="measure_not_applied", binding_ref=None, shown=shown, values=(read,))


def exclusion_not_applied(
    *, asked: str, kept: Sequence[str] = (), counted: bool = False
) -> DepartureFact:
    """An unapplied exclusion, with the parties it names that the answer still counts, or may count
    unless `counted`.
    """
    return DepartureFact(
        code="measure_not_applied",
        binding_ref=None,
        asked=asked,
        values=tuple(kept),
        left_out=True,
        counted=counted,
    )


def price_basis_not_applied(*, asked: str, shown: str | None) -> DepartureFact:
    """A price basis not applied. A None `shown` is filled from the byline, or the fact is dropped."""
    return DepartureFact(code="measure_not_applied", binding_ref=UNIT_REF, asked=asked, shown=shown)


def breakdown_not_applied(over: RoleAxis, *, asked: str | None) -> DepartureFact:
    """A breakdown over `over` answered with its total."""
    return DepartureFact(
        code="breakdown_not_applied", binding_ref=role_ref(over), asked=asked, over=over
    )


def givers_not_marked(role: GivingRole, *, places: int) -> DepartureFact:
    """Givers asked for by `role`, answered by a series that declares no role."""
    return DepartureFact(
        code="breakdown_not_applied",
        binding_ref=None if places else WHERE_REF,
        asked=givers_noun(role),
        over="origin",
        places="many" if places > 1 else "one" if places else "none",
    )


def direction_discarded(name: str, axis: RoleAxis) -> DepartureFact:
    return DepartureFact(code="direction_discarded", binding_ref=WHERE_REF, asked=name, over=axis)


def direction_inferred(
    name: str, axis: RoleAxis, *, read_by: UndirectedRule, listed_by: str | None = None
) -> DepartureFact:
    """A place named without a direction, read on the flow `axis`."""
    return DepartureFact(
        code="direction_inferred",
        binding_ref=WHERE_REF,
        asked=name,
        over=axis,
        read_by=read_by,
        listed_by=listed_by,
    )


def dataset_defaulted(
    *, shown: str, defaulted_from: Sequence[str], last_year: int
) -> DepartureFact:
    """A dataset chosen because the defaults publish nothing as late as the request."""
    return DepartureFact(
        code="dataset_defaulted",
        binding_ref=SOURCE_REF,
        shown=shown,
        defaulted_from=tuple(defaulted_from),
        last_year=last_year,
    )


def spec_departure_facts(
    spec: Spec | None,
    *,
    operations: Sequence[Operation],
    entity_words: Mapping[str, str] | None = NO_ENTITY_WORDS,
    members_in_words: bool = False,
) -> list[DepartureFact]:
    """The departures read off `spec` and the part's `operations`.

    A forecast to a year that a `year_unavailable` fact states departs as that fact alone. An
    `aggregate` over a side read whole still departs as not run. With `entity_words` None (a
    described dataset) facts carry no request words.
    """
    year_facts = _year_facts(spec, operations=operations) if spec is not None else []
    stated_years = {fact.requested_years for fact in year_facts}
    facts = [
        fact
        for operation in operations
        if not (
            operation.target_year is not None
            and (operation.target_year, operation.target_year) in stated_years
        )
        and (fact := _operation_fact(operation))
    ]
    if spec is None:
        return facts
    words = entity_words if entity_words is not None else NO_ENTITY_WORDS
    facts.extend(_unavailable_entity_facts(spec, entity_words=words))
    if left_out := member_unavailable_fact(spec):
        facts.append(left_out)
    facts.extend(year_facts)
    facts.extend(_scope_window_facts(spec))
    facts.extend(core_contribution_facts(spec))
    facts.extend(_codes_summed_facts(spec))
    if modelled := _modelled_fact(spec):
        facts.append(modelled)
    for role, group in (spec.resolved.entity_groups or {}).items():
        if group.whole_of:
            facts.append(
                _whole_total_fact(
                    spec,
                    role,
                    group,
                    words=words,
                    request_words=entity_words is not None,
                    members_in_words=members_in_words,
                )
            )
            continue
        if group.total is not None:
            continue
        excluded, sum_differs = members_left_out(spec, role, group.ref)
        closure = _party_closure(spec, role, group.ref)
        facts.append(
            DepartureFact(
                code="group_read_as_members",
                binding_ref=role_ref(role),
                asked=words.get(group.label, group.label),
                shown=join_labels(list(closure.parties)) if closure else None,
                group=group.label,
                group_size=len(role_members(spec, role)),
                group_dcid=group.ref,
                excluded=excluded,
                included=residuals_bound(spec, role),
                sum_differs=sum_differs,
                parties=closure.parties if closure else (),
                sources=closure.sources if closure else (),
                party_noun=closure.noun if closure else None,
            )
        )
    return facts


@dataclasses.dataclass(frozen=True, slots=True)
class _Closure:
    """The parties a group binds through its `parentEntity` closure."""

    parties: tuple[str, ...]
    sources: tuple[str, ...]
    noun: str


def _party_closure(
    spec: Spec, role: str, group: str | None, *, members: Collection[str] | None = None
) -> _Closure | None:
    """The closure `spec` reads `group` through on `role`, None for a group read as its members.

    `members` restricts it where the role binds other places too.
    """
    axis = role_key_axis(role)
    index = get_index()
    entities = [
        entity
        for entity in spec.resolved.entities
        if entity.role == role and (members is None or entity.ref in members)
    ]
    if axis is None or not index.reads_party_closure(group, [e.ref for e in entities]):
        return None
    publishing = [
        dataset
        for dataset in sorted(served_datasets(spec))
        if dataset in index.datasets
        and any(index.parties[entity.ref].publishes(axis, (dataset,)) for entity in entities)
    ]
    return _Closure(
        parties=tuple(
            index.parties[entity.ref].label or entity.label or entity.ref for entity in entities
        ),
        sources=tuple(index.datasets[dataset].label for dataset in publishing),
        noun=index.declared_role_noun(publishing, axis),
    )


def _whole_total_fact(
    spec: Spec,
    role: str,
    group: EntityGroup,
    *,
    words: Mapping[str, str],
    request_words: bool,
    members_in_words: bool,
) -> DepartureFact:
    """`whole_total_read` for a role reading a group's whole population; `inferred` when the request
    named nothing on the side.
    """
    asked = words.get(group.label)
    parties = get_index().parties
    totals = [entity.ref for entity in spec.resolved.entities if entity.role == role]
    return DepartureFact(
        code="whole_total_read",
        binding_ref=role_ref(role),
        asked=asked,
        over=role_key_axis(role),
        group=group.label,
        entities=()
        if group.total is not None
        else tuple(
            row.label if (row := parties.get(dcid)) is not None and row.label else dcid
            for dcid in totals
        ),
        whole_of=tuple(group.whole_of or ()),
        side_classes=tuple(group.side_classes or ()),
        inferred=asked is None and request_words,
        members_in_words=members_in_words,
    )


def role_members(spec: Spec, role: str) -> list[str]:
    """The entities bound on `role` without residual buckets, which member counts exclude."""
    index = get_index()
    return [
        entity.ref
        for entity in spec.resolved.entities
        if entity.role == role and not is_residual(entity.ref, index, axis=role_key_axis(role))
    ]


def residuals_bound(spec: Spec, role: str) -> tuple[str, ...]:
    index = get_index()
    return tuple(
        index.parties[entity.ref].label or entity.ref
        for entity in spec.resolved.entities
        if entity.role == role and is_residual(entity.ref, index, axis=role_key_axis(role))
    )


def served_datasets(spec: Spec) -> frozenset[str]:
    return datasets_served(spec.resolved.facets, spec.resolved.trace.resolved_sources)


def datasets_served(
    facets: Mapping[str, ResolvedFacet], sources: Iterable[ProvenanceRef]
) -> frozenset[str]:
    """The provenances `facets` bind, a composite's component tables, else every named source."""
    provenance = facets.get("provenance")
    if provenance is not None and provenance.ref is not None:
        return frozenset(provenance_datasets(provenance.ref))
    return frozenset(source.ref for source in sources)


def members_left_out(spec: Spec, role: str, group: str | None) -> tuple[tuple[str, ...], bool]:
    """The residuals the group's total counts that `role` does not bind, and whether the total can
    differ from the members' sum.
    """
    index = get_index()
    kept = spec.resolved.group_totals.get(role)
    if kept is not None:
        total = index.parties.get(kept)
    else:
        total = None if group is None else index.totals_by_group.get(group)
    axis = role_key_axis(role)
    if total is None or axis is None:
        return (), False
    served = served_datasets(spec)
    bound = {entity.ref for entity in spec.resolved.entities if entity.role == role}

    def published(party: PartyRow) -> bool:
        return party.publishes(axis, served)

    residuals = (index.parties.get(dcid) for dcid in total.residuals if dcid not in bound)
    excluded = tuple(
        party.label or party.dcid for party in residuals if party is not None and published(party)
    )
    return excluded, not total.sums_members and published(total)


def without_request_words(fact: DepartureFact, *, unasked: bool = False) -> DepartureFact:
    """`fact` without request words, for a resubmit. `unasked` is a described dataset, where nothing
    was asked.
    """
    if unasked:
        fact = dataclasses.replace(fact, unasked=True)
        if fact.code == "member_unavailable":
            return dataclasses.replace(fact, asked=None)
    if fact.asked is None or fact.code == "member_unavailable":
        return fact
    values = (fact.asked,) if fact.code == "measure_not_applied" else fact.values
    return dataclasses.replace(fact, asked=None, values=values)


def _operation_fact(operation: Operation) -> DepartureFact | None:
    if operation.verb not in OPERATIONS_NOT_RUN:
        return None
    return DepartureFact(
        code="operation_not_applied",
        binding_ref=None,
        asked=operation.phrase,
        verb=operation.verb,
    )


ENGINE_CHOSEN_PROVENANCES: frozenset[BindingProvenance] = frozenset(
    {"declared_default", "measure_elected"}
)
"""Binding provenances of values the engine supplied without the request's text."""


def scope_limited_fact(spec: Spec) -> DepartureFact | None:
    """`scope_limited` for a no-data part, naming the limits the engine applied beyond the request;
    None for none.

    A value with no name is left out, so no dcid reaches prose.
    """
    index = get_index()
    consumed = set(spec.resolved.measure_label_axes)
    limits: dict[str, str] = {}
    for slot_filter in spec.resolved.trace.slot_filters:
        prop = slot_filter.key.property
        if (
            slot_filter.key.axis != "how"
            or prop is None
            or slot_filter.provenance not in ENGINE_CHOSEN_PROVENANCES
            or prop.ref in consumed
        ):
            continue
        for ref in slot_filter.refs:
            row = index.code_by_dcid(ref.ref)
            # A ref the graph did not name has its dcid as its label.
            label = ref.label if ref.label != ref.ref else ""
            name = (row.short_name if row is not None else None) or label
            if name:
                limits.setdefault(name, prop.ref)
    if not limits:
        return None
    return DepartureFact(
        code="scope_limited",
        binding_ref=f"how:{next(iter(limits.values()))}",
        limits=tuple(limits),
    )


def member_unavailable_fact(spec: Spec) -> DepartureFact | None:
    """`member_unavailable` for members with data that the answer's one group leaves out."""
    left_out = spec.resolved.unserved_members
    if not left_out:
        return None
    labels = tuple(ref.label or ref.ref for ref in left_out)
    return DepartureFact(
        code="member_unavailable",
        binding_ref=_member_binding_ref(spec.resolved.slots),
        asked=", ".join(labels),
        shown=_served_source(spec),
        members=labels,
        unit=_served_unit(spec),
    )


def _served_source(spec: Spec) -> str | None:
    provenance = spec.resolved.facets.get("provenance")
    if provenance is None or provenance.ref is None:
        return None
    return provenance.label or provenance.ref


def _member_binding_ref(slots: Sequence[Slot]) -> str | None:
    for slot in slots:
        if slot.key.axis == "source" and slot.binding.kind != "unbound":
            return SOURCE_REF
    for slot in slots:
        if slot.key.axis == "how" and slot.binding.kind == "set" and slot.key.property:
            return f"how:{slot.key.property.ref}"
    return None


def _served_unit(spec: Spec) -> str | None:
    unit = spec.resolved.facets.get("unit")
    if unit is None or unit.ref is None:
        return None
    if unit.currency is not None:
        return currency_noun(unit.currency, label=unit.label)
    return unit.label or unit.ref


def _unavailable_entity_facts(
    spec: Spec, *, entity_words: Mapping[str, str]
) -> list[DepartureFact]:
    return unavailable_entity_facts(
        spec, unserved=frozenset(spec.resolved.unserved_entities), entity_words=entity_words
    )


def unavailable_entity_facts(
    spec: Spec,
    *,
    unserved: Collection[tuple[str, str]],
    entity_words: Mapping[str, str] = NO_ENTITY_WORDS,
) -> list[DepartureFact]:
    """`entity_unavailable` for each role of `spec` naming entities in `unserved`.

    Each role is judged alone: an entity unserved on one can be served on another. A group or named
    set is counted as the request asked for it, and only places named one by one are listed. A
    residual bucket departs only if the request named it.
    """
    window = spec.resolved.coverage.window
    latest_years = (
        (window.start_year, window.end_year)
        if spec.definition.identity.requested_window.kind == "latest"
        and window is not None
        and window.start_year is not None
        and window.end_year is not None
        else None
    )
    groups = spec.resolved.entity_groups or {}
    alone = spec.resolved.named_alone
    index = get_index()
    beside_sets = {
        (role, dcid)
        for role, group, members in spec.resolved.named_sets
        for dcid in region_residuals(group, members, index)
    }
    names_by_role: dict[str, dict[str, str]] = {}
    size_by_role: dict[str, int] = {}
    for entity in spec.resolved.entities:
        key = (entity.role, entity.ref)
        beside = key in beside_sets or (
            entity.role in groups
            and is_residual(entity.ref, index, axis=role_key_axis(entity.role))
        )
        if beside and key not in alone:
            continue
        if not beside:
            size_by_role[entity.role] = size_by_role.get(entity.role, 0) + 1
        if (entity.role, entity.ref) in unserved:
            names_by_role.setdefault(entity.role, {})[entity.ref] = entity.label or entity.ref
    facts: list[DepartureFact] = []
    for role, names in names_by_role.items():
        group = groups.get(role)
        if group is not None and not any((role, dcid) in alone for dcid in names):
            closure = _party_closure(spec, role, group.ref)
            facts.append(
                DepartureFact(
                    code="entity_unavailable",
                    binding_ref=role_ref(role),
                    asked=entity_words.get(group.label, group.label),
                    entities=tuple(names.values()),
                    group=group.label,
                    group_size=size_by_role[role],
                    group_dcid=group.ref,
                    party_noun=closure.noun if closure else None,
                    latest_years=latest_years,
                )
            )
            continue
        sets, entities = _unserved_members(spec, role, names, entity_words=entity_words)
        facts.append(
            DepartureFact(
                code="entity_unavailable",
                binding_ref=role_ref(role),
                asked=_asked_entities(entities, sets),
                entities=entities,
                sets=sets,
                latest_years=latest_years,
            )
        )
    return facts


def _unserved_members(
    spec: Spec, role: str, names: Mapping[str, str], *, entity_words: Mapping[str, str]
) -> tuple[tuple[UnservedMembers, ...], tuple[str, ...]]:
    """The named sets with unserved members, and the other unserved names. An entity in several sets
    counts towards the largest.
    """
    alone = spec.resolved.named_alone
    named = sorted(
        (
            (group, members)
            for set_role, group, members in spec.resolved.named_sets
            if set_role == role
        ),
        key=lambda named_set: (
            -len(named_set[1]),
            named_set[0].ref is None,
            named_set[0].ref or "",
            named_set[0].label,
        ),
    )
    uncounted = dict(names)
    one_by_one = dict(names)
    sets: list[UnservedMembers] = []
    for group, members in named:
        held = [dcid for dcid in uncounted if dcid in members]
        if held:
            closure = _party_closure(spec, role, group.ref, members=members)
            sets.append(
                UnservedMembers(
                    label=group.label,
                    dcid=group.ref,
                    size=len(members),
                    asked=entity_words.get(group.label, group.label),
                    entities=tuple(uncounted.pop(dcid) for dcid in held),
                    noun=closure.noun if closure else None,
                )
            )
            for dcid in held:
                if (role, dcid) not in alone:
                    del one_by_one[dcid]
    return tuple(sets), tuple(one_by_one.values())


def _asked_entities(entities: Sequence[str], sets: Sequence[UnservedMembers]) -> str:
    return ", ".join((*entities, *(members.asked for members in sets)))


def merged_entity_facts(facts: Iterable[DepartureFact]) -> list[DepartureFact]:
    """One `entity_unavailable` fact per `binding_ref`, whichever reads raised them."""
    merged: list[DepartureFact] = []
    position: dict[str | None, int] = {}
    for fact in facts:
        if fact.code != "entity_unavailable":
            merged.append(fact)
            continue
        at = position.setdefault(fact.binding_ref, len(merged))
        if at == len(merged):
            merged.append(fact)
        else:
            merged[at] = _folded(merged[at], fact)
    return merged


def merged_year_facts(facts: Iterable[DepartureFact]) -> list[DepartureFact]:
    """Fold the plain `year_unavailable` fact into the side's-total fact on the same years."""
    facts = list(facts)
    totals = {
        fact.requested_years: fact
        for fact in facts
        if fact.code == "year_unavailable" and fact.limited_by == "whole_total"
    }
    if not totals:
        return facts
    plain = {
        fact.requested_years: fact
        for fact in facts
        if fact.requested_years in totals and _plain_window_fact(fact)
    }
    return [
        dataclasses.replace(fact, shown=plain[fact.requested_years].shown)
        if fact.limited_by == "whole_total" and fact.requested_years in plain
        else fact
        for fact in facts
        if not (_plain_window_fact(fact) and fact.requested_years in totals)
    ]


def _plain_window_fact(fact: DepartureFact) -> bool:
    return (
        fact.code == "year_unavailable"
        and fact.binding_ref == WHEN_REF
        and fact.limited_by is None
        and not fact.covered_years
    )


def _folded(first: DepartureFact, other: DepartureFact) -> DepartureFact:
    entities = tuple(dict.fromkeys((*first.entities, *other.entities)))
    by_label = {members.label: members for members in first.sets}
    for members in other.sets:
        held = by_label.get(members.label)
        by_label[members.label] = (
            members
            if held is None
            else dataclasses.replace(
                held, entities=tuple(dict.fromkeys((*held.entities, *members.entities)))
            )
        )
    sets = tuple(by_label.values())
    return dataclasses.replace(
        first,
        asked=first.asked if first.group is not None else _asked_entities(entities, sets),
        entities=entities,
        sets=sets,
        sources=tuple(dict.fromkeys((*first.sources, *other.sources))),
    )


def _modelled_fact(spec: Spec) -> DepartureFact | None:
    """`modelled_values` when the served values are modelled, estimated or projected. A window of
    only projected years names those years, not the method.
    """
    projected = _projected_fact(spec)
    if projected is not None and _shows_only_projected(spec, projected):
        return projected
    method = spec.resolved.facets.get("measurementMethod")
    if method is not None and method.ref in MODELLED_MEASUREMENT_METHODS:
        return DepartureFact(code="modelled_values", binding_ref=None, shown=method.label)
    if projected is not None:
        return projected
    observations = spec.resolved.observations
    series = observations.series if observations is not None else []
    continued = spec.resolved.continued
    if observations is not None and observations.continued is not None:
        continued = observations.continued
    if not continued and not any(_holds_estimates(one) for one in series):
        return None
    return DepartureFact(code="modelled_values", binding_ref=None, some_series=True)


def _projected_fact(spec: Spec) -> DepartureFact | None:
    """The projected years `spec` serves and their sources, clipped to the coverage window."""
    coverage = spec.resolved.coverage
    runs = [run for run in coverage.held_back or [] if run.kind == "projected" and run.served]
    if not runs:
        return None
    first = min(r.start_year for r in runs)
    last = max(r.end_year for r in runs)
    if (window := coverage.window) is not None:
        first = max(first, window.start_year) if window.start_year is not None else first
        last = min(last, window.end_year) if window.end_year is not None else last
    return DepartureFact(
        code="modelled_values",
        binding_ref=None,
        projected_years=(first, last),
        sources=tuple(dict.fromkeys(r.source_name for r in runs if r.source_name)),
    )


def _shows_only_projected(spec: Spec, projected: DepartureFact) -> bool:
    window = spec.resolved.coverage.window
    if window is None or window.start_year is None or projected.projected_years is None:
        return False
    first, last = projected.projected_years
    return window.start_year == first and (window.end_year is None or window.end_year == last)


def _holds_estimates(series: ObservationSeries) -> bool:
    facet = series.facet.get("measurementMethod")
    if series.holds_estimates or (facet is not None and facet.ref in MODELLED_MEASUREMENT_METHODS):
        return True
    return series.conversion is not None and series.conversion.projected_count > 0


def _year_facts(spec: Spec, *, operations: Sequence[Operation]) -> list[DepartureFact]:
    """`year_unavailable` for requested or target years outside the span with data, which served
    projected years extend.
    """
    served = _served_span(spec)
    data_years = spec.resolved.data_years
    if served is None or data_years is None:
        return []
    if (projected := _projected_fact(spec)) is not None and projected.projected_years is not None:
        data_years = (data_years[0], max(data_years[1], projected.projected_years[1]))
    requested: list[tuple[int | None, int | None]] = []
    window = spec.definition.identity.requested_window
    if isinstance(window, IdentityWindowRange):
        requested.append((window.start_year, window.end_year))
    requested.extend(
        (operation.target_year, operation.target_year)
        for operation in operations
        if operation.target_year is not None
    )
    return [
        DepartureFact(
            code="year_unavailable",
            binding_ref=WHEN_REF,
            asked=_range_text(start, end),
            shown=_span_text(_shown_years(start, end, span=served)),
            requested_years=(start, end),
            data_years=data_years,
        )
        for start, end in requested
        if _outside(start, end, first=data_years[0], last=data_years[1])
    ]


_SCOPE_LIMITS: Mapping[str, Literal["imputed_multilateral", "published_total"]] = MappingProxyType(
    {"imputed_coverage": "imputed_multilateral", "option_not_covered": "published_total"}
)


def _scope_window_facts(spec: Spec) -> list[DepartureFact]:
    """`year_unavailable` for each scope option the request asked for that covers only part of its
    years.
    """
    scope = spec.resolved.scope_choices
    if scope is None:
        return []
    stated = {
        (entry.axis, entry.option_id)
        for entry in scope.entries
        if entry.provenance == "explicit" and entry.read_from_text
    }
    window = scope.base.identity.requested_window
    requested = (
        (window.start_year, window.end_year) if isinstance(window, IdentityWindowRange) else None
    )
    facts = []
    for choice in scope.choices:
        if (choice.axis, choice.active) not in stated:
            continue
        option = next(o for o in choice.options if o.option_id == choice.active)
        binding = option.binding
        served = binding.window if isinstance(binding, SlotBinding | ProviderBinding) else None
        availability = option.availability
        if availability.status != "partial" or not availability.years or served is None:
            continue
        facts.append(
            DepartureFact(
                code="year_unavailable",
                binding_ref=WHEN_REF,
                asked=_range_text(*requested) if requested is not None else None,
                shown=_span_text(served),
                requested_years=requested,
                covered_years=tuple(availability.years),
                limited_by=_SCOPE_LIMITS.get(availability.code or ""),
            )
        )
    return facts


def core_contribution_facts(spec: Spec) -> list[DepartureFact]:
    """`core_contribution_read` for each multilateral destination of DAC2a total ODA, whose figures
    there are the provider's core contributions. Composites read no published total and get none.
    """
    identity = spec.definition.identity
    key = next((key for key in identity.entities if role_key_axis(key) == "destination"), None)
    if key is None:
        return []
    if binds_composite(identity.model_dump(mode="json", include={"facets"})):
        return []
    source = counted_bilateral_source(identity, dataset_of=identity_dataset)
    if source is None:
        return []
    index = get_index()
    datasets = (source.dataset,)
    facts: list[DepartureFact] = []
    for dcid in identity.entities[key]:
        party = index.parties.get(dcid)
        if (
            party is None
            or destination_side(party, datasets=datasets, index=index) != "multilateral"
        ):
            continue
        facts.append(
            DepartureFact(
                code="core_contribution_read",
                binding_ref=role_ref(key),
                shown=party.label or dcid,
                recipient=party.kind_over("destination", datasets) or party.kind,
            )
        )
    return facts


def _codes_summed_facts(spec: Spec) -> list[DepartureFact]:
    """`codes_summed` for each declared parent code whose served data has a child other than the one
    its name means.
    """
    held = spec.resolved.held_members
    if not held:
        return []
    index = get_index()
    facts: list[DepartureFact] = []
    for slot in spec.resolved.slots:
        prop = slot.key.property
        if slot.key.axis != "how" or prop is None or slot.binding.kind != "value":
            continue
        bound = slot.binding.value.ref
        parent = _DECLARED_PARENTS.get((prop.ref, bound.ref)) if bound is not None else None
        if parent is None:
            continue
        carried = {
            row.constraint_properties.get(prop.ref)
            for sv in held
            if (row := index.statvar_by_dcid(sv)) is not None
        }
        children = [child for child in parent.children if child in carried]
        if not children or children == [parent.named_for]:
            continue
        summed = tuple(_summed_code(index.code_by_dcid(child), child) for child in children)
        absent = (
            _summed_code(index.code_by_dcid(parent.named_for), parent.named_for)
            if parent.named_for is not None and parent.named_for not in children
            else None
        )
        declaration = index.declarations.get(prop.ref)
        facts.append(
            DepartureFact(
                code="codes_summed",
                binding_ref=f"how:{prop.ref}",
                shown=join_labels([code.name for code in summed]),
                summed=summed,
                code_noun=declaration.plain_name if declaration is not None else None,
                absent=absent,
            )
        )
    return facts


def _summed_code(row: CodeRow | None, dcid: str) -> SummedCode:
    if row is None:
        return SummedCode(name=dcid, code=None)
    return SummedCode(name=row.short_name or row.label, code=row.code)


def window_gap_fact(gap: WindowGap | None) -> DepartureFact | None:
    """`year_unavailable` for a no-data answer with data outside the years read."""
    if gap is None:
        return None
    start, end = gap.years.start_year, gap.years.end_year
    data_years = (
        (int(gap.first[:4]), int(gap.last[:4]))
        if gap.first is not None and gap.last is not None
        else None
    )
    return DepartureFact(
        code="year_unavailable",
        binding_ref=WHEN_REF,
        asked=_range_text(start, end),
        requested_years=(start, end),
        data_years=data_years,
    )


def whole_total_ended_fact(
    *,
    requested: tuple[int | None, int | None],
    total_years: tuple[int, int],
    over: RoleAxis,
    whole_of: tuple[PartyClass, ...],
    total: tuple[str, ...],
) -> DepartureFact:
    """`year_unavailable` for an answer listing a side's members because the side's total has no
    point in the requested years.
    """
    return DepartureFact(
        code="year_unavailable",
        binding_ref=WHEN_REF,
        asked=_range_text(*requested),
        requested_years=requested,
        data_years=total_years,
        over=over,
        whole_of=whole_of,
        total=total,
        limited_by="whole_total",
    )


def conversion_period_fact(
    *,
    served: tuple[int, int],
    converted: tuple[int, int],
    limited_by: Literal["exchange_rates", "deflators"],
    requested: tuple[int | None, int | None] | None,
    shown: tuple[int, int],
) -> DepartureFact:
    """`year_unavailable` for an answer a unit request converts over only part of its years."""
    return DepartureFact(
        code="year_unavailable",
        binding_ref=WHEN_REF,
        asked=_range_text(*requested) if requested is not None else None,
        shown=_span_text(shown),
        requested_years=requested,
        data_years=served,
        converted_years=converted,
        limited_by=limited_by,
    )


def stale_trailing_fact(
    *, asked: tuple[int, int], data_years: tuple[int, int], shown: tuple[int, int]
) -> DepartureFact:
    """`year_unavailable` for a trailing span whose newest year with data is stale."""
    return DepartureFact(
        code="year_unavailable",
        binding_ref=WHEN_REF,
        asked=_range_text(*asked),
        shown=_span_text(shown),
        requested_years=asked,
        data_years=data_years,
    )


def shortened_trailing_fact(
    *, asked: tuple[int, int], shown: tuple[int, int], data_years: tuple[int, int] | None
) -> DepartureFact:
    """`year_unavailable` for a trailing span starting after a higher-ranked member's newest year.
    `data_years` is None unless stale, since earlier years can have data.
    """
    return DepartureFact(
        code="year_unavailable",
        binding_ref=WHEN_REF,
        asked=_range_text(*asked),
        shown=_span_text(shown),
        requested_years=asked,
        data_years=data_years,
        limited_by="passed_over",
    )


def deflator_omission_fact(
    omitted: Sequence[tuple[str, tuple[int, ...], tuple[int, ...]]], *, unnamed: int = 0
) -> DepartureFact:
    """`year_unavailable` for a constant-price answer whose missing deflators leave out rows."""
    return DepartureFact(
        code="year_unavailable",
        binding_ref=UNIT_REF,
        omitted_years=tuple(omitted),
        omitted_unnamed=unnamed,
    )


def deflator_omission_undecided_fact() -> DepartureFact:
    """`year_unavailable` where rows may be left out but the tables cannot say whose."""
    return DepartureFact(code="year_unavailable", binding_ref=UNIT_REF, omission_undecided=True)


def _shown_years(start: int | None, end: int | None, *, span: tuple[int, int]) -> tuple[int, int]:
    first, last = span
    shown_first = first if start is None else max(start, first)
    shown_last = last if end is None else min(end, last)
    return (shown_first, shown_last) if shown_first <= shown_last else span


def _span_text(years: tuple[int, int]) -> str:
    first, last = years
    return str(first) if first == last else f"{first} to {last}"


def _served_span(spec: Spec) -> tuple[int, int] | None:
    starts: list[int] = []
    ends: list[int] = []
    for stat_var in spec.resolved.members:
        served = stat_var.data_date_range
        if served is not None and served.start and served.end:
            starts.append(int(served.start[:4]))
            ends.append(int(served.end[:4]))
    if not starts:
        return None
    return min(starts), max(ends)


def _outside(start: int | None, end: int | None, *, first: int, last: int) -> bool:
    return any(year is not None and not first <= year <= last for year in (start, end))


def _range_text(start: int | None, end: int | None) -> str:
    if start is not None and end is not None:
        return str(start) if start == end else f"{start} to {end}"
    if start is not None:
        return f"{start} or later"
    return f"{end} or earlier"
