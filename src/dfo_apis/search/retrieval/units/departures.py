"""Facts about how a part's answer differs from its request.

A `DepartureFact` (`dfo_apis.search.render.facts.departure_fact`) is the engine's record of one departure,
without text. The part's `Departure` objects (`models.departure.Departure`) are rendered
from these facts by `dfo_apis.search.render.parts.departures`. Each fact's `binding_ref` equals the
`binding_ref` of the sentence token whose edit clears it (`when:` for a year,
`how:<property dcid>` for a measure value, `role_ref` for a role's entities), or is `None`
when no slot edit clears it.

Facts come from two places. Some are raised mid-pipeline beside the warning that discloses
them: `measure_not_applied` (`query_qualifier_dropped` on a measure qualifier),
`breakdown_not_applied` (`query_qualifier_dropped` on an operation over a flow axis the
answer does not include), `direction_discarded`, `closest_match` (`elected_shape_no_data` and
`family_total_absent`), and `entity_unavailable` (`un_system_unavailable` on refused places,
`withheld_by_registry`), and `year_unavailable` for a unit request whose conversion tables
cover only part of the answer's years (`date_coverage_partial`,
`conversion_period_fact`) or whose deflators leave out some entities' rows
(`deflator_missing_omitted`, `deflator_omission_fact`). Each is recorded in a `FactsByWarning`
table under its warning's `warning_key`. Keep the fact while the warning appears on
the part or its envelope (`surviving_facts`), so the fact follows
every filter, merge, and retraction the warning goes through. The other codes are read off
the Spec the part answers with and the operations it includes (`spec_departure_facts`). A
no-data answer with observations outside the requested years includes `year_unavailable`
(`window_gap_fact`), and a no-data answer whose check the engine narrowed includes
`scope_limited` (`scope_limited_fact`). An answer reading DAC2a's total ODA at a multilateral
recipient includes `core_contribution_read` (`core_contribution_facts`). An answer binding a
declared parent code whose data has a child other than the one the parent's name means
includes `codes_summed` (`_codes_summed_facts`). An answer the pass
for a dataset declaring `default_after_others` gives in place of the default datasets'
no-data answer includes `dataset_defaulted` (`dataset_defaulted`,
`region.pipeline._default_after_others`), and `measure_not_applied` when it shows another
measure than the default datasets read (`measure_shown_instead`), beside the answer's other
unwarned departures (`RegionResult.inferred_facts`).

A part states one `entity_unavailable` per role whichever reads raised it
(`merged_entity_facts`), and only the facts that tell its reader something its heading and
byline do not (`stated_facts`).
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
"""The `binding_ref` of the `when` token."""

type WarningKey = tuple[str, str]
"""A warning's `(code, message)`, the key a raised fact is recorded under."""
type FactsByWarning = Mapping[WarningKey, DepartureFact]
"""Raised departure facts, each under the key of the warning that discloses it."""

_DECLARED_PARENTS: Mapping[tuple[str, str], DeclaredParent] = MappingProxyType(
    {
        (config.code_system, parent.dcid): parent
        for config in CODE_SYSTEMS
        for parent in config.declared_parents
    }
)
"""Each parent code DFO declares (`CodeSystemConfig.declared_parents`), keyed by its code
system and dcid."""

NO_ENTITY_WORDS: Mapping[str, str] = MappingProxyType({})
"""No request words for any entity name, for a part whose door holds none."""

MODELLED_MEASUREMENT_METHODS: frozenset[str] = frozenset({"Modelled", "Estimated"})
"""The `measurementMethod` dcids whose values are modelled or estimated rather than
reported. They are DFO's own facet methods, `Modelled` on the ONE Imputed Multilateral
Sectors series and `Estimated` on projected series."""

OPERATIONS_NOT_RUN: frozenset[OperationVerb] = frozenset(
    {"rank", "aggregate", "growth", "share_of", "forecast"}
)
"""The operation verbs that compute a new figure from the part's data. Search runs none
of them, and the part shows the amounts the operation needs. `explain` and `report`
compute nothing, so the amounts are the answer."""


def warning_key(warning: Warning) -> WarningKey:
    """The key a fact raised beside `warning` is recorded under."""
    return warning.code, warning.message


def surviving_facts(
    raised: FactsByWarning, warnings: Iterable[Warning]
) -> tuple[DepartureFact, ...]:
    """The facts in `raised` whose warning is still in `warnings`, in `DEPARTURE_ORDER`."""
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
"""Wording for an operation or for what Search shows anyway (a comparison, a series over
time), case-folded. A dropped phrase holding one is operation wording, which the part's
operations already record or which needs no departure."""


def names_request(phrase: str) -> bool:
    """Whether a dropped phrase asks for something the answer could apply: it has a
    content word (`heading.words.content_words`) and no operation word
    (`OPERATION_WORDS`). "fragile states" and "through regional development banks" do.
    "Trend in", "compare the" and "countries have the highest external debt stocks" do
    not. Whether the answer already states it is the part's to decide (`stated_facts`)."""
    words = content_words(phrase)
    return bool(words) and not words & OPERATION_WORDS


def stated_facts(
    facts: Iterable[DepartureFact], *, stated: Sequence[frozenset[str]]
) -> tuple[DepartureFact, ...]:
    """The facts in `facts` a part states, in `DEPARTURE_ORDER`. `stated` has the
    content words of the heading and byline of each Spec the part shows
    (`render.tokens.plan_words`): one on a definite part, one per reading on a
    candidates part.

    Two kinds say nothing the part does not already state, and are left out:

    - a price basis the answer did not apply with no `shown`, because the part's byline
      states no price basis (a per cent, an index, or a part with no one byline);
    - a measure qualifier (`measure_not_applied` cleared by a `how` slot, or by none) whose
      content words already appear in one of `stated`, including source names: "gross" beside "Gross
      capital formation", "IMF" beside the byline "IMF World Economic Outlook (WEO)", "net"
      beside a reading of net outbound ODA. A phrase that asked to leave something out
      (`DepartureFact.left_out`) is never cleared here: a part that states "grants" shows the
      thing left out. Only an answer that leaves it out withholds the fact, at the door
      (`RegionResult.met_exclusions`).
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
    """Whether one `stated` set includes every content word of an unapplied measure qualifier.
    Skip unit facts, exclusions and measures shown in place of the default."""
    if fact.code != "measure_not_applied" or fact.binding_ref == UNIT_REF or fact.left_out:
        return False
    if fact.shown is not None:
        return False
    asked = content_words(fact.asked or "")
    return any(asked <= words for words in stated)


def qualifier_property(named: Sequence[GraphRef]) -> str | None:
    """The one constraint property the code rows `named` belong to, or `None` when they
    span several or the index contains none of them."""
    index = get_index()
    properties = {row.code_system for ref in named if (row := index.code_by_dcid(ref.ref))}
    return properties.pop() if len(properties) == 1 else None


def measure_not_applied(*, asked: str, property_dcid: str | None) -> DepartureFact:
    """A measure qualifier the request named as `asked` that the answer does not apply.
    Editing the slot of `property_dcid` clears it. `None` when no one slot does."""
    return DepartureFact(
        code="measure_not_applied",
        binding_ref=f"how:{property_dcid}" if property_dcid else None,
        asked=asked,
    )


def measure_shown_instead(*, read: str, shown: str) -> DepartureFact:
    """An answer showing the measure labelled `shown` where the part's default datasets
    read the measure labelled `read` ("net ODA"), from a dataset that publishes the years
    asked on `shown` alone (`region.pipeline._default_after_others`). It names no request
    words, so it reads the same on every door, and no slot edit clears it."""
    return DepartureFact(code="measure_not_applied", binding_ref=None, shown=shown, values=(read,))


def exclusion_not_applied(
    *, asked: str, kept: Sequence[str] = (), counted: bool = False
) -> DepartureFact:
    """An unapplied exclusion in the original words `asked` ("excluding
    humanitarian aid"), with the organisations it names that the answer still counts, or
    may count unless `counted`, as parties to the money, `kept`. No single slot clears it."""
    return DepartureFact(
        code="measure_not_applied",
        binding_ref=None,
        asked=asked,
        values=tuple(kept),
        left_out=True,
        counted=counted,
    )


def price_basis_not_applied(*, asked: str, shown: str | None) -> DepartureFact:
    """A price basis the request named as `asked` that the answer does not apply. `shown`
    is the price basis the byline's unit token states ("current US dollars"), `None` when
    the raise site does not know the served unit. A part fills it from its byline or leaves
    the fact out (`stated_facts`). The unit token clears it."""
    return DepartureFact(code="measure_not_applied", binding_ref=UNIT_REF, asked=asked, shown=shown)


def breakdown_not_applied(over: RoleAxis, *, asked: str | None) -> DepartureFact:
    """A breakdown over the flow axis `over`, answered with the total over it. `asked` is
    the operation's phrase, or `None` for an open role, which has no words. Naming an
    entity in that role clears it."""
    return DepartureFact(
        code="breakdown_not_applied", binding_ref=role_ref(over), asked=asked, over=over
    )


def givers_not_marked(role: GivingRole, *, places: int) -> DepartureFact:
    """The givers the request asked for by `role`, answered by a series that
    declares no role and names `places` places. The place slot clears it where that is none; a
    named place is the request's own, which no edit drops."""
    return DepartureFact(
        code="breakdown_not_applied",
        binding_ref=None if places else WHERE_REF,
        asked=givers_noun(role),
        over="origin",
        places="many" if places > 1 else "one" if places else "none",
    )


def direction_discarded(name: str, axis: RoleAxis) -> DepartureFact:
    """A place `name` the request's words put on the flow `axis` (`DoorRole.stated`),
    which the answer reads as its subject."""
    return DepartureFact(code="direction_discarded", binding_ref=WHERE_REF, asked=name, over=axis)


def direction_inferred(
    name: str, axis: RoleAxis, *, read_by: UndirectedRule, listed_by: str | None = None
) -> DepartureFact:
    """A place `name` the request named without a direction, which the answer reads on the
    flow `axis` for the reason `read_by` names. `listed_by` names the dataset that declares
    the place a provider where a declaration settled the axis, for the text alone."""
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
    """An answer from the dataset labelled `shown` to a request naming no dataset, whose
    years start after `last_year`, the last year the datasets labelled `defaulted_from`
    publish. Naming a source clears it."""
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
    named_sides: Collection[RoleAxis] | None = None,
) -> list[DepartureFact]:
    """The departures read off `spec` and the `operations` its part includes: operations
    not run, entities the data has no values for, members the one group the answer reads
    leaves out (`member_unavailable_fact`), years outside the served span,
    modelled values, groups read as members, and sides read as their whole population. On a
    flow role a group read as members names the residuals the role binds beside them, and
    those its total counts that the role leaves out and the served dataset publishes on
    that role. Its size counts the members alone. A group read as its total
    departs nothing. A side read whole (`EntityGroup.whole_of`) departs as
    `whole_total_read`, which names the population and the way back to its members, in the
    question's words where the part's door asks for members in them (`members_in_words`),
    and states that nothing was named on it where the request named nothing on the side: a
    side absent from `named_sides` on a part the dataset_resubmit door rebuilt from its
    question record (`RegionResult.named_sides`), else one whose population the request
    has no words for. An
    `aggregate` over that side still departs as not run: it may filter its members, which
    the total does not answer. With no `spec`, only the operations not run.

    A forecast to a target year that a `year_unavailable` fact states departs as that
    fact alone. Any other forecast departs as `operation_not_applied`. A group, read as
    members or including members without values, is described in the request's words for
    it: `entity_words` maps each entity name the request gave to those words
    (`RegionResult.entity_words`), and a group absent from it is asked by its label. A door
    that has no words for any entity (a resubmit, `entity_words` `None`) reads none, and its
    part states its departures without them (`without_request_words`)."""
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
                    named_sides=named_sides,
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
    """The parties a group read through its `parentEntity` closure binds
    (`place_roles._with_party_closures`): their names in the answer's entity order, the
    labels of the datasets that publish them on the role's axis, and the noun of the role
    those datasets declare there (`dfo_data_tools.platform.vocabulary.columns.role_noun`)."""

    parties: tuple[str, ...]
    sources: tuple[str, ...]
    noun: str


def _party_closure(
    spec: Spec, role: str, group: str | None, *, members: Collection[str] | None = None
) -> _Closure | None:
    """The closure `spec` reads `group` through on `role` (`CodeIndex.reads_party_closure`):
    on IATI "the UK" binds the Foreign, Commonwealth and Development Office. A party is named
    by its code index label, else its graph name. `members` are the entities the group stands
    for on a role that binds other places beside them, every entity of the role without it.
    `None` for a group read as its members."""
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
    named_sides: Collection[RoleAxis] | None = None,
) -> DepartureFact:
    """`whole_total_read` for `role`, which reads `group`'s whole population. The request's
    words for it (`words`, keyed by the group's label) are `asked`; with none on a door that
    has the request's words (`request_words`), the request named nothing on the side, so
    the fact is `inferred`; where `named_sides` is given, a rebuilt part's, it is `inferred`
    only for a side absent from it, since the population's label can differ on the dataset
    the part now reads. A union of totals (`EntityGroup.total` `None`) names each by its
    code index label, as the group names a single total. `side_classes` is the group's
    (`spec_build.with_side_classes`). `members_in_words` is whether the door asks for the
    side's members in the question's words."""
    asked = words.get(group.label)
    parties = get_index().parties
    axis = role_key_axis(role)
    totals = [entity.ref for entity in spec.resolved.entities if entity.role == role]
    return DepartureFact(
        code="whole_total_read",
        binding_ref=role_ref(role),
        asked=asked,
        over=axis,
        group=group.label,
        entities=()
        if group.total is not None
        else tuple(
            row.label if (row := parties.get(dcid)) is not None and row.label else dcid
            for dcid in totals
        ),
        whole_of=tuple(group.whole_of or ()),
        side_classes=tuple(group.side_classes or ()),
        inferred=asked is None
        and request_words
        and (named_sides is None or axis not in named_sides),
        members_in_words=members_in_words,
    )


def role_members(spec: Spec, role: str) -> list[str]:
    """The entities `spec` binds on `role`, less the residual buckets a summed region binds
    beside its members (`scope.region.is_residual`). Member counts exclude those buckets."""
    index = get_index()
    return [
        entity.ref
        for entity in spec.resolved.entities
        if entity.role == role and not is_residual(entity.ref, index, axis=role_key_axis(role))
    ]


def residuals_bound(spec: Spec, role: str) -> tuple[str, ...]:
    """The labels of the residual buckets `spec` binds on `role` beside a group's members
    (`scope.region.is_residual`), each by the code index's label, as `members_left_out`
    names them, else its dcid."""
    index = get_index()
    return tuple(
        index.parties[entity.ref].label or entity.ref
        for entity in spec.resolved.entities
        if entity.role == role and is_residual(entity.ref, index, axis=role_key_axis(role))
    )


def served_datasets(spec: Spec) -> frozenset[str]:
    """The datasets `spec` is served from (`datasets_served`)."""
    return datasets_served(spec.resolved.facets, spec.resolved.trace.resolved_sources)


def datasets_served(
    facets: Mapping[str, ResolvedFacet], sources: Iterable[ProvenanceRef]
) -> frozenset[str]:
    """The datasets an answer stating `facets` and naming `sources` is served from: the
    provenance its facets bind, the tables of its components for a composite
    (`dfo_data_tools.indexes.code_index.model.composites`), else every source it names."""
    provenance = facets.get("provenance")
    if provenance is not None and provenance.ref is not None:
        return frozenset(provenance_datasets(provenance.ref))
    return frozenset(source.ref for source in sources)


def members_left_out(spec: Spec, role: str, group: str | None) -> tuple[tuple[str, ...], bool]:
    """What the members of `group`, read on `role`, leave out of the group's total, by the
    code index: the labels of the residuals the total counts beside them
    (`PartyRow.residuals`) that the role does not bind beside them, and whether the total is
    a figure that can differ from their sum (`PartyRow.sums_members` false). Each counts only
    where a dataset `spec` serves publishes the party on the flow axis of `role`
    (`PartyRow.publishes`).

    Use the role's recorded total (`ResolvedSpec.group_totals`), which a resolver group
    needs when it lacks a node. Otherwise find the total by `group` in the index. A subject
    role or a group without a total contributes no departure."""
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
    """`fact` as a part states it on a door that has no words of the request (a resubmit):
    `asked` is `None`, and a measure value it names (`measure_not_applied`) moves to
    `values`, so its text still names what the answer left out. `member_unavailable` asks
    for the Spec's members, which no request words name, and stands. Of a stored dataset
    described, `unasked`, no request named anything, its members included."""
    if unasked:
        fact = dataclasses.replace(fact, unasked=True)
        if fact.code == "member_unavailable":
            return dataclasses.replace(fact, asked=None)
    if fact.asked is None or fact.code == "member_unavailable":
        return fact
    values = (fact.asked,) if fact.code == "measure_not_applied" else fact.values
    return dataclasses.replace(fact, asked=None, values=values)


def _operation_fact(operation: Operation) -> DepartureFact | None:
    """`operation_not_applied` for an operation Search does not run."""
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
"""The binding provenances of a value the engine supplied without the request's text:
a code system's declared default, and the elected measure partition. `binder` is the
bind call's reading of the request, and `text_recognized` a code its text named."""


def scope_limited_fact(spec: Spec) -> DepartureFact | None:
    """`scope_limited` for a no-data part with engine-supplied how values in `spec`.
    Report the limits applied beyond what the request named, each as
    the code index names it (its short name, else its label). Editing the slot of the first
    limit clears it. `None` when the engine supplied none.

    A value counts when its provenance is in `ENGINE_CHOSEN_PROVENANCES` and its axis is not
    one the measure noun states (`measure_label_axes`). A value with neither a short name
    nor a graph label (its label is its dcid) is left out, so no dcid reaches prose. A value
    the `StatVar` declares on an open slot does not constrain that slot."""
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
            # A ref the graph did not give any name includes its dcid as its label.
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
    """`member_unavailable` for the members with data that the one group `spec`'s answer
    reads leaves out (`ResolvedSpec.unserved_members`), by label, else by dcid, or `None`
    when the group serves every member with data. A group is one source, unit and
    method, so the fact states the source the answer reads as `shown` and its unit as
    `unit`, both from `ResolvedSpec.facets`. Editing the source slot clears it if bound.
    Otherwise edit the how slot whose set binding names the members."""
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
    """Label the selected provenance, falling back to its dcid. Return `None` if the
    resolved facet has no single provenance ref."""
    provenance = spec.resolved.facets.get("provenance")
    if provenance is None or provenance.ref is None:
        return None
    return provenance.label or provenance.ref


def _member_binding_ref(slots: Sequence[Slot]) -> str | None:
    """The ref of the slot whose edit serves a member the answer leaves out: the source
    slot where the answer binds one, else the first how slot with a set binding, else
    `None`."""
    for slot in slots:
        if slot.key.axis == "source" and slot.binding.kind != "unbound":
            return SOURCE_REF
    for slot in slots:
        if slot.key.axis == "how" and slot.binding.kind == "set" and slot.key.property:
            return f"how:{slot.key.property.ref}"
    return None


def _served_unit(spec: Spec) -> str | None:
    """Name the selected unit by its plural currency noun (`currency_noun`), label, or dcid. Return `None` when
    the resolved facet has no single unit ref."""
    unit = spec.resolved.facets.get("unit")
    if unit is None or unit.ref is None:
        return None
    if unit.currency is not None:
        return currency_noun(unit.currency, label=unit.label)
    return unit.label or unit.ref


def _unavailable_entity_facts(
    spec: Spec, *, entity_words: Mapping[str, str]
) -> list[DepartureFact]:
    """`entity_unavailable` for each role naming entities the answer's read plan serves no
    point at on that role (`ResolvedSpec.unserved_entities`, `unavailable_entity_facts`).
    On a `latest` request an entity whose data ends before the latest period the answer
    serves is unserved there (`read_plan.unserved_entities`)."""
    return unavailable_entity_facts(
        spec, unserved=frozenset(spec.resolved.unserved_entities), entity_words=entity_words
    )


def unavailable_entity_facts(
    spec: Spec,
    *,
    unserved: Collection[tuple[str, str]],
    entity_words: Mapping[str, str] = NO_ENTITY_WORDS,
) -> list[DepartureFact]:
    """`entity_unavailable` for each role of `spec` naming entities the data has no
    values for, `unserved` as `(role, dcid)` pairs, in entity order, under the ref of the
    token naming the role's entities. An entity unserved on one role and served on another
    departs on the first alone, since a member of a group named on one role counts towards
    that group's members. Each names the entities by label, else by dcid. A role the
    request named as a group (`ResolvedSpec.entity_groups`) is asked as that group, in the
    request's words for it (`entity_words`, else its label), with its label and member
    count, since the request named none of its members. Any other role that binds every
    member of a set the request named (`ResolvedSpec.named_sets`) counts that set's members
    under the set (`DepartureFact.sets`) and names only the places the request named one by
    one, a member the request named alone on this role (`ResolvedSpec.named_alone`)
    included. Apply the same rule to a role whose group includes such a member. A residual
    bucket a role binds beside the members of its group (`scope.region.is_residual`) or of a
    set the request named (`scope.region.region_residuals`) is no member, so it neither counts
    towards the group nor departs, unless the request named the bucket itself. On a `latest` request each
    names the latest period the answer serves."""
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
    """The sets `role` of `spec` binds whole (`ResolvedSpec.named_sets`) that have one of
    the unserved entities `names`, dcid to name, each with its members among them, and the
    names of the entities the request named one by one or that sit in no set. A member the
    request also named separately on `role` (`ResolvedSpec.named_alone`) is counted under
    its set and named individually. An entity in several sets counts towards the
    largest, of equals one with a node before one without, then the first by dcid, then
    label."""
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
    """What the request named on a role with no group: the places it named one by one,
    then each set it named."""
    return ", ".join((*entities, *(members.asked for members in sets)))


def merged_entity_facts(facts: Iterable[DepartureFact]) -> list[DepartureFact]:
    """`facts` with every `entity_unavailable` fact on one `binding_ref` folded into the
    first, so a part states one per role whichever reads raised them: the Spec's read plan,
    a UN front door that refused places, or a registry that withholds every source with
    values there. The first keeps its place, its group and its latest period, and gains the
    entities and sources it lacks in the order the others name them."""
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
    """`facts` with the plain `year_unavailable` fact on the years asked folded into the
    side's-total fact on the same years (`whole_total_ended_fact`), so a part states one
    fact. It gives the total's years, and the years its members' answer shows (`shown`)
    where the members' data misses some of the years asked too (`_year_facts`)."""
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
    """Whether `fact` is `_year_facts`' `year_unavailable` on the years asked: the data's
    years against them, with nothing else limiting them."""
    return (
        fact.code == "year_unavailable"
        and fact.binding_ref == WHEN_REF
        and fact.limited_by is None
        and not fact.covered_years
    )


def _folded(first: DepartureFact, other: DepartureFact) -> DepartureFact:
    """`first` naming the entities, set members and sources of `other` too. A fact on no
    group asks for every entity and set it names."""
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
    """`modelled_values` when the served method is modelled or estimated. Otherwise, when
    the answer serves projected years its window opted in to (`HeldBack.served` on
    `resolved.coverage.held_back`), it fires with those years (`projected_years`) and the
    sources projecting them. Otherwise it fires with `some_series` set when the answer serves
    estimates after the reported observations end (`ResolvedSpec.continued`). Use the
    preview's `SpecObservations.continued` if supplied, as for a composite. Also set
    `some_series` if a preview group uses a modelled method, serves an estimated point
    (`ObservationSeries.holds_estimates`), or used a projected exchange rate or deflator
    (`ObservationSeriesConversion.projected_count`, `deflator_projected`).

    If the coverage window contains only projected years (`_shows_only_projected`),
    prefer their years and sources to the projection method."""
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
    """`modelled_values` naming the projected years `spec` serves and the sources projecting
    them, from its coverage's served projected runs clipped to the coverage's window (a run
    spans every projected year its source provides, whatever the window), or None when it
    serves none."""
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
    """Whether every year of `spec`'s coverage window is one of the projected years
    `projected` names (`_projected_fact`): the window starts at or after the first of them
    and ends at or before the last, or is open after them."""
    window = spec.resolved.coverage.window
    if window is None or window.start_year is None or projected.projected_years is None:
        return False
    first, last = projected.projected_years
    return window.start_year == first and (window.end_year is None or window.end_year == last)


def _holds_estimates(series: ObservationSeries) -> bool:
    """Whether `series` uses a modelled or estimated method, serves an estimated point,
    or includes points converted with projected rates or deflators."""
    facet = series.facet.get("measurementMethod")
    if series.holds_estimates or (facet is not None and facet.ref in MODELLED_MEASUREMENT_METHODS):
        return True
    return series.conversion is not None and series.conversion.projected_count > 0


def _year_facts(spec: Spec, *, operations: Sequence[Operation]) -> list[DepartureFact]:
    """`year_unavailable` for a named year or range, and for each operation's target year,
    that falls outside the full span with data (`ResolvedSpec.data_years`), which the projected
    years the answer serves extend (`_projected_fact`). `shown` is
    the part of the answer's served span (earliest
    start to latest end over the Spec's statistical variables, clipped to the window) the request
    overlaps. None when the answer states no span or the data's years are unknown."""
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
"""What leaves out the years a partial scope option does not cover, by its reason."""


def _scope_window_facts(spec: Spec) -> list[DepartureFact]:
    """`year_unavailable` for each scope choice whose active option the request's words
    asked for (an explicit entry with a text origin) and that covers fewer years than the
    part asks for (`OptionAvailability.status` partial), so the answer serves the latest
    run of them, the window its binding sets (`scope.build._compiles_over_window`). A
    switch to such an option states its years in its label, so it departs nothing.
    `asked` is the range the part asked for, None for every year."""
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
    """`core_contribution_read` for each destination the answer names on the multilateral
    side (`dfo_data_tools.indexes.code_index.model.scope_conventions.destination_side`) of a published total that
    declares a bilateral source (`dfo_data_tools.indexes.code_index.model.scope_conventions.BILATERAL_SOURCES`), DAC2a's
    total ODA, read on its dataset: its numbers at that destination are the provider's core
    contributions to it. The fact follows from the destination, with or without
    a provider axis, as for every provider's ODA to one agency, and a resubmit states it too.
    `shown` is the recipient's name in the code index, and `recipient` its kind as a
    destination of that dataset: an organisation, a total or a residual. An answer binding a
    composite, or a provenance set naming one (`dfo_data_tools.indexes.code_index.model.composites.binds_composite`), reads
    no published total, so it includes none."""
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
    """`codes_summed` for each how slot binding a declared parent code
    (`dfo_data_tools.indexes.code_index.model.declarations.DeclaredParent`) whose served data has one of its children
    other than the one its name means (`DeclaredParent.named_for`): the children the
    statistical variables with points include (`ResolvedSpec.held_members`), as the code index records
    their constraints, in the parent's declared order. Data with `named_for` alone, or no child, states nothing, so "IATI
    disbursements by UNFPA in 2024", which UNFPA files as expenditure alone, says it shows
    expenditure, and an answer with only type 3 disbursements yields no departure."""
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
    """A child of a `codes_summed` departure by its short name, else its label, else its
    dcid, with its classification code."""
    if row is None:
        return SummedCode(name=dcid, code=None)
    return SummedCode(name=row.short_name or row.label, code=row.code)


def window_gap_fact(gap: WindowGap | None) -> DepartureFact | None:
    """`year_unavailable` for a `no_observations` answer whose elected result contains data at
    the place but no point in the years read (`Materialised.window_gap`): the years asked,
    and the first and last years with data, `None` when these are unknown. The answer
    shows nothing, so `shown` is `None`. None without a gap."""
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
    """`year_unavailable` for an answer that lists the members of a side because the
    source's total of the side (`over`, covering the `whole_of` classes) has no point in
    the `requested` years, though it has `total_years`
    (`phase_election._settle_places`). The members have the requested years, so the
    answer shows them. `data_years` are the total's, and `total` its parties, empty where the
    total is read on other bindings than the members."""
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
    """`year_unavailable` for an answer a unit request converts over `converted` alone: the
    years its tables cover inside the `served` years with data. `shown` is the span
    the narrowed answer serves, and `requested` the range the request named, None for
    every year."""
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
    """`year_unavailable` for a trailing span whose newest year with data is stale
    (`region.trailing`). Record the requested calendar years, the full years with data,
    and the trailing span the answer shows."""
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
    """`year_unavailable` for a span counted back from now whose range starts after the
    newest year with data for a higher-ranked member
    (`region.trailing.settle_trailing`), so it shows fewer years than the span counts: the
    calendar years the words cover and the years the answer shows. `data_years` is the
    years with data when its newest year is stale (`stale_trailing_fact`). Otherwise
    it is None, since the years before the range can contain data."""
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
    """`year_unavailable` for an answer whose constant-price conversion leaves out the rows
    of `omitted` entities, each by name with the years it leaves out and keeps, and of
    `unnamed` entities without a name. Choosing another unit or base year on the
    unit token clears it."""
    return DepartureFact(
        code="year_unavailable",
        binding_ref=UNIT_REF,
        omitted_years=tuple(omitted),
        omitted_unnamed=unnamed,
    )


def deflator_omission_undecided_fact() -> DepartureFact:
    """`year_unavailable` for a constant-price answer whose conversion may leave out rows a
    missing deflator lacks, when the loaded tables cannot say whose
    (`unit.conversion.UNDECIDED`), cleared by another unit or base year on the unit token."""
    return DepartureFact(code="year_unavailable", binding_ref=UNIT_REF, omission_undecided=True)


def _shown_years(start: int | None, end: int | None, *, span: tuple[int, int]) -> tuple[int, int]:
    """The years an answer over the requested range shows: the part of the data's `span`
    the range overlaps, or the whole span when they do not share any year."""
    first, last = span
    shown_first = first if start is None else max(start, first)
    shown_last = last if end is None else min(end, last)
    return (shown_first, shown_last) if shown_first <= shown_last else span


def _span_text(years: tuple[int, int]) -> str:
    """A span of years: one year, or `S to E`."""
    first, last = years
    return str(first) if first == last else f"{first} to {last}"


def _served_span(spec: Spec) -> tuple[int, int] | None:
    """The earliest start year and latest end year over the Spec's statistical variables' served
    ranges, or None when no `StatVar` states both bounds."""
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
    """Whether a requested range, either bound open, reaches past the served span."""
    return any(year is not None and not first <= year <= last for year in (start, end))


def _range_text(start: int | None, end: int | None) -> str:
    """A requested range as the request names it: one year, `S to E`, `S or later`, or
    `E or earlier`."""
    if start is not None and end is not None:
        return str(start) if start == end else f"{start} to {end}"
    if start is not None:
        return f"{start} or later"
    return f"{end} or earlier"
