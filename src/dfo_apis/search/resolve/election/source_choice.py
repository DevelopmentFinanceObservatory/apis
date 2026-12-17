"""A part's source scope as the region pipeline reads it.

A part's source mentions compile into a `SourceScope` before the pipeline runs
(`dfo_apis.search.scope.sources`). This module has what the pipeline reads from it. That is
the unbound-qualifier records that name the scope's sources in a refusal (`scope_records`),
the mark and warning of an excluding mention that removes nothing (`with_idle_exclusions`,
`idle_exclusion_warnings`, lifted where the mention withheld a composite the part was offered,
`with_withheld_composites`) and of an including mention that serves nothing of the answer
(`with_idle_inclusions`, `idle_inclusion_warnings`), and whether the scope allows a
provenance of the UN System Data Commons (`allows_un_system`). It also decides, before a
part's pass, whether the part reads each organisation its query names as its source or as a
party to the flow (`read_organisations`, `choose_readings`), and how the answer discloses
each reading (`read_as_source`, `read_as_party`).
"""

from __future__ import annotations

import asyncio
import dataclasses
from collections.abc import Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from dfo_apis.search.binding.source_code import PartCode, SeriesCodeMembers
from dfo_apis.search.families.shape import ShapeDraft
from dfo_apis.search.families.values.measure_election import shape_listed_rows
from dfo_apis.search.families.values.measure_families import shape_datasets
from dfo_apis.search.models.doors.request import (
    SourceMention,
)
from dfo_apis.search.models.parts.asked import (
    AskedExclusion,
)
from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.parts.warning_codes import (
    ORGANISATION_READ_AS_PARTY,
    ORGANISATION_READ_AS_SOURCE,
    QUERY_QUALIFIER_DROPPED,
)
from dfo_apis.search.models.spec.scope import (
    PartScope,
)
from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_apis.search.models.spec.trace import (
    ResolvedQualifier,
)
from dfo_apis.search.models.terms.grammar import (
    GraphRef,
)
from dfo_apis.search.models.terms.identity import (
    IdentityBindingSet,
    IdentityBindingValue,
)
from dfo_apis.search.render.facts.departure_fact import PartyReason
from dfo_apis.search.render.heading import heading_for
from dfo_apis.search.resolve.facets.flow_governance import governs
from dfo_apis.search.resolve.records.result import with_departure_facts
from dfo_apis.search.retrieval.clients.graph import DetectedSV, EngineGraphClient
from dfo_apis.search.retrieval.graph_reads.interpret import Detected, detect_measure
from dfo_apis.search.retrieval.graph_reads.topics import is_topic_candidate
from dfo_apis.search.retrieval.units.departures import (
    organisation_read_as_party,
    organisation_read_as_source,
    served_datasets,
    warning_key,
)
from dfo_apis.search.scope.sources import (
    NamedSource,
    SourceCollection,
    SourceRefusal,
    SourceScope,
    normalise_source_text,
    read_provenances,
    source_label,
)
from dfo_data_tools.indexes.binding.catalogue import current_catalogue, scoped_reads
from dfo_data_tools.indexes.code_index.model.composites import provenance_datasets
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.model.types import WholeMarker
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Catalogue
from dfo_data_tools.indexes.origin_catalogue.tables.origins import UN_SYSTEM
from dfo_data_tools.platform.vocabulary.declared_roles import roles_by_axis
from dfo_data_tools.platform.vocabulary.roles import RoleAxis, RoleNoun, role_key_axis, role_wording

if TYPE_CHECKING:
    from dfo_apis.search.render.facts.departure_fact import DepartureFact
    from dfo_apis.search.resolve.records.result import RegionResult


def source_record(ref: str) -> ResolvedQualifier:
    """The unbound record of the source `ref`, under its label (`source_label`)."""
    label = source_label(ref)
    return ResolvedQualifier(
        text=label, named=[GraphRef(ref=ref, label=label)], slot=None, disposition="unbound"
    )


def _named_record(named: NamedSource) -> ResolvedQualifier:
    """The unbound record of a reference, or of a collection under its label with its
    members named."""
    members = named.members if isinstance(named, SourceCollection) else (named,)
    return ResolvedQualifier(
        text=named.label,
        named=[GraphRef(ref=member.ref, label=member.label) for member in members],
        slot=None,
        disposition="unbound",
    )


def scope_records(scope: SourceScope) -> tuple[ResolvedQualifier, ...]:
    """The unbound records naming the sources `scope` was compiled from: those its part
    includes when it names any (`SourceScope.named`), else those it excludes, less a
    mention that resolved to no source or is marked idle (`SourceScope.idle`), which
    limited no answer."""
    polarity = "include" if scope.named else "exclude"
    return tuple(
        _named_record(named)
        for position, (mention, named) in enumerate(
            zip(scope.mentions, scope.references, strict=True)
        )
        if mention.polarity == polarity and named is not None and position not in scope.idle
    )


def with_idle_exclusions(
    scope: SourceScope | None, shapes: Sequence[ShapeDraft]
) -> SourceScope | None:
    """`scope` with each excluding mention that removes nothing from a part that recalled
    `shapes` marked idle (`SourceScope.idle`). One mark decides both the warning that the
    exclusion was not applied (`idle_exclusion_warnings`) and that no refusal names it
    (`scope_records`).

    A mention whose words resolved to no source stands for no provenance, so it always
    removes nothing. Any other mention removes nothing when the provenances it stands for
    (`SourceScope.expansions`) may publish none of `shapes` (`_may_publish`): candidacy
    then keeps every shape it would keep without the mention, and no read of them meets a
    facet of those provenances. The mark stands unless the mention withholds a composite
    the part is offered (`with_withheld_composites`), which only the answer's scope shows."""
    if scope is None:
        return None
    index = get_index()
    catalogue = current_catalogue()
    idle = frozenset(
        position
        for position, (mention, expansion) in enumerate(
            zip(scope.mentions, scope.expansions, strict=True)
        )
        if mention.polarity == "exclude"
        and not any(_may_publish(shape, expansion, index, catalogue) for shape in shapes)
    )
    return dataclasses.replace(scope, idle=idle)


def with_withheld_composites(scope: SourceScope, stated: Iterable[PartScope | None]) -> SourceScope:
    """`scope` with no idle mark on an excluding mention that withheld a composite the part
    was offered: an option of the scope choices the part states (`stated`) is unavailable
    as `source_excluded`, naming a table one of whose members (`source_scope.read_provenances`)
    the mention removes (`SourceScope.removed`). The mention removed no recalled shape
    (`with_idle_exclusions`), but it changed what the part may read, so it is applied. A
    mention that could withhold a composite the part was not offered stays idle."""
    index = get_index()
    tables = {
        option.availability.detail["source"]
        for choices in stated
        if choices is not None
        for choice in choices.choices
        for option in choice.options
        if option.availability.code == "source_excluded"
    }
    if not tables or not scope.idle:
        return scope
    members = read_provenances(tables, code_index=index)
    applied = frozenset(position for position in scope.idle if scope.removed(position) & members)
    return dataclasses.replace(scope, idle=scope.idle - applied) if applied else scope


def idle_exclusion_warnings(scope: SourceScope | None) -> list[Warning]:
    """One `query_qualifier_dropped` warning per excluding mention of `scope` marked idle
    (`with_idle_exclusions`), quoting the mention's words (`idle_exclusion_warning`)."""
    return [idle_exclusion_warning(words) for words in idle_exclusion_words(scope)]


def idle_exclusion_words(scope: SourceScope | None) -> list[str]:
    """The words of each excluding mention of `scope` marked idle, in posted order, which a
    part's `asked.exclusions` records (`models.AskedExclusion.idle_measure`)."""
    return _idle_words(scope, "exclude")


def idle_exclusion_warning(words: str) -> Warning:
    """The `query_qualifier_dropped` warning that the exclusion `words` removed nothing, its
    `params` the quoted words (`{exclusion}`), as an organisation warning's quote them."""
    return Warning(
        code=QUERY_QUALIFIER_DROPPED,
        severity="degraded",
        message=(
            f'The requested exclusion "{words}" was not applied: no data this question reads '
            "comes from it."
        ),
        params={"exclusion": words},
    )


def asked_exclusion_warnings(
    spec: Spec, exclusions: Sequence[AskedExclusion], *, measure: str
) -> list[Warning]:
    """The warnings `spec`, a rebuilt part's answer reading `measure`, its measure_id
    (`engine.asked.measure_id`), states for the exclusions its question asked
    (`PartAsked.exclusions`), with no model call: one per mention that removed nothing from
    an answer of the same measure (`idle_exclusion_warning`), then one for the
    organisations the exclusions left out as a source that `spec` counts or may count as
    parties (`organisation_exclusion_warning`)."""
    found = [
        idle_exclusion_warning(exclusion.phrase)
        for exclusion in exclusions
        if exclusion.idle_measure == measure
    ]
    found += [
        warning
        for exclusion in exclusions
        if exclusion.organisations
        and (
            warning := organisation_exclusion_warning(
                spec,
                phrase=exclusion.phrase,
                organisations=[(o.name, frozenset(o.parties)) for o in exclusion.organisations],
            )
        )
        is not None
    ]
    return found


def organisation_exclusion_warning(
    spec: Spec, *, phrase: str, organisations: Sequence[tuple[str, AbstractSet[str]]]
) -> Warning | None:
    """The `query_qualifier_dropped` warning of the exclusion quoted as `phrase`, which left
    `organisations`, each by its name with its parties, out as a source, on `spec`, under
    its `spec_id`, naming those `spec` counts or may count as a party, each with the roles in `spec`'s flow family it is counted in or that may
    include it (`_role_nouns`). A reading counts an organisation where a total it binds is
    shown to have one of its parties (`parties_counted`), and may count it where it reads
    every party on an axis whose dataset publishes one (`parties_eligible`). Its `params`
    include the quoted phrase (`exclusion`), the organisations (`organisations`) and, in their
    order, each one's roles, " or "-joined (`roles`), and whether the reading counts it there
    or those roles may include it, "counted" or "eligible" (`evidence`): an organisation
    counted on one role and eligible on another is named twice, once with each. None where
    `spec` counts none. The raw-text door and the dataset_resubmit door both state it, so a
    part rebuilt on another dataset identifies that dataset's roles."""
    read: list[tuple[str, tuple[RoleNoun, ...], bool]] = []
    for name, parties in organisations:
        if counted := parties_counted(spec, parties):
            read.append((name, _role_nouns(spec, counted), True))
        if eligible := parties_eligible(spec, parties):
            read.append((name, _role_nouns(spec, eligible), False))
    if not read:
        return None
    names = " and ".join(dict.fromkeys(name for name, _, _ in read))
    roles = " or ".join(dict.fromkeys(noun.plural for _, nouns, _ in read for noun in nouns))
    each = " and ".join(
        f"this answer counts {name} among its {' or '.join(n.plural for n in nouns)}"
        if counted
        else f"this answer's {' or '.join(n.plural for n in nouns)} may include {name}"
        for name, nouns, counted in read
    )
    return Warning(
        code=QUERY_QUALIFIER_DROPPED,
        severity="degraded",
        message=(
            f'The requested exclusion "{phrase}" left out {names} as a source of '
            f"data only: {each}, and search does not leave out {roles}."
        ),
        spec_id=spec.spec_id,
        params={
            "exclusion": phrase,
            "organisations": [name for name, _, _ in read],
            "roles": [" or ".join(noun.singular for noun in nouns) for _, nouns, _ in read],
            "evidence": ["counted" if counted else "eligible" for _, _, counted in read],
        },
    )


def _role_nouns(spec: Spec, axes: Sequence[RoleAxis]) -> tuple[RoleNoun, ...]:
    """The noun of each of `axes` in `spec`'s flow family (`dfo_data_tools.platform.vocabulary.roles.role_wording`),
    as its `open_role` assumptions name it: a creditor in a debt answer, a provider in aid."""
    wording = role_wording(heading_for(spec).heading.family)
    return tuple(wording.noun(axis) for axis in axes)


def with_idle_inclusions(scope: SourceScope, served: frozenset[str]) -> SourceScope:
    """`scope` with each including mention none of whose provenances
    (`SourceScope.expansions`) is among `served`, the provenances that serve the part's
    answer (`answer_provenances`), marked idle (`SourceScope.idle`). Such a mention served nothing
    of the answer, so the part warns that it was not served (`idle_inclusion_warnings`)."""
    idle = frozenset(
        position
        for position, (mention, expansion) in enumerate(
            zip(scope.mentions, scope.expansions, strict=True)
        )
        if mention.polarity == "include" and expansion.isdisjoint(served)
    )
    return dataclasses.replace(scope, idle=scope.idle | idle)


def idle_inclusion_warnings(scope: SourceScope | None) -> list[Warning]:
    """One `query_qualifier_dropped` warning per including mention of `scope` marked idle
    (`with_idle_inclusions`), quoting the mention's words."""
    return [
        _dropped_warning(
            f'The requested source "{words}" was not served: no data in this answer comes from it.'
        )
        for words in _idle_words(scope, "include")
    ]


def answer_provenances(specs: Sequence[Spec]) -> frozenset[str] | None:
    """The provenances that serve `specs`: each provenance their identities bind as their
    source (`facets.provenance`, `spec_parts.with_served_provenance`) and its dataset
    (`CodeIndex.dataset_of`), so a member's pin serves the dataset a mention expands to, and
    for a declared composite its component datasets too
    (`dfo_data_tools.indexes.code_index.model.composites.provenance_datasets`), so the OECD headline serves DAC1. `None`
    when one binds none, so what served it is unknown."""
    bound: set[str] = set()
    for spec in specs:
        binding = (spec.definition.identity.facets or {}).get("provenance")
        if isinstance(binding, IdentityBindingValue):
            bound.add(binding.ref)
        elif isinstance(binding, IdentityBindingSet):
            bound.update(binding.refs)
        else:
            return None
    index = get_index()
    return frozenset(bound).union(
        map(index.dataset_of, bound), *(provenance_datasets(ref) for ref in bound)
    )


def _idle_words(scope: SourceScope | None, polarity: Literal["include", "exclude"]) -> list[str]:
    """The words of each mention of `scope` with `polarity` marked idle, in posted order."""
    if scope is None:
        return []
    return [
        _mention_words(mention, named)
        for position, (mention, named) in enumerate(
            zip(scope.mentions, scope.references, strict=True)
        )
        if position in scope.idle and mention.polarity == polarity
    ]


def _dropped_warning(message: str) -> Warning:
    return Warning(code=QUERY_QUALIFIER_DROPPED, severity="degraded", message=message)


def _may_publish(
    shape: ShapeDraft, provenances: frozenset[str], index: CodeIndex, catalogue: Catalogue
) -> bool:
    """Whether one of `provenances`, datasets as a scope contains them
    (`SourceScope.expansions`), may publish `shape`, read as candidacy reads a shape's
    publishers (`house_shapes._in_scope`): the datasets publishing its family
    (`shape_datasets`), else the datasets with the rows the index lists for its
    five-tuple (`shape_listed_rows`), else the datasets that the catalogue associates with
    one of its members (`Catalogue.variable_provenances`,
    `CodeIndex.dataset_of`). Where none of these is known, any dataset but one the index
    declares may, since a declared dataset publishes only the index's rows."""
    if datasets := shape_datasets(shape, index):
        return not provenances.isdisjoint(datasets)
    if listed := shape_listed_rows(shape, index):
        return any(not provenances.isdisjoint(row.datasets) for row in listed)
    known = frozenset(
        index.dataset_of(row.id)
        for sv in shape.sv_arc_facts or ()
        for row in catalogue.variable_provenances(sv)
    )
    if not known:
        return not provenances <= index.datasets.keys()
    return not provenances.isdisjoint(known)


def _mention_words(mention: SourceMention, named: NamedSource | None) -> str:
    """The words a mention was posted with, else the label of what its ref names."""
    if mention.text is not None or named is None:
        return mention.text or ""
    return named.label


def allows_un_system(scope: SourceScope | None) -> bool:
    """Whether a part under `scope` may answer from the UN System Data Commons.
    Allow this without a scope or when the scope includes a provenance from that origin."""
    if scope is None:
        return True
    catalogue = current_catalogue()
    return any(
        row is not None and row.data_commons == UN_SYSTEM
        for row in map(catalogue.provenance, scope.provenances)
    )


@dataclass(frozen=True, slots=True)
class ContestedOrganisation:
    """An organisation a part's query identifies that it may read as its source or as a party to
    the flow (`source_scan.SourceHit.contested`): its words, the dcids the entity pack names
    it (`dfo_data_tools.indexes.entity_resolution.pack.pack.organisations_named`), whether the extraction states its role
    in the part, with a cue the query includes (`role_stated`, `extraction_prep._role_stated`), the
    position of its mention among the part's source mentions in the reading with it as the
    source (`mention`, from `source_scan.SourceScan.hit_mentions`, `None` where the part's
    mentions were full), and the entity its party reading names it by (`entity`,
    `extraction_prep._entity_key`)."""

    words: str
    parties: frozenset[str]
    role_stated: bool
    mention: int | None
    entity: str


@dataclass(frozen=True, slots=True)
class RecalledFamily:
    """A family a detection recalls, as one of its rows stands for it: the provenances
    publishing it, the flow axes it declares and the row's measured recall score."""

    datasets: frozenset[str]
    axes: frozenset[RoleAxis]
    score: float | None = None


@dataclass(frozen=True, slots=True)
class OrganisationReading:
    """How a part reads one contested organisation (`choose_reading`): as `"party"` to the
    flow or as its `"source"`, whether the source reading was possible, why a party reading
    was chosen (`reason`, `None` on a source reading), and the words of the other sources the
    part names that list the organisation as a party (`listed_by`)."""

    role: Literal["party", "source"]
    source_possible: bool
    reason: PartyReason | None = None
    listed_by: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class OrganisationEvidence:
    """What one contested organisation brings to its reading (`choose_readings`): its words,
    whether the extraction states its role (`ContestedOrganisation.role_stated`), its
    tables (`organisation_tables`) and the `(dataset, axis)` pairs that publish it as a
    party (`PartyRow.published`)."""

    words: str
    role_stated: bool
    allowed: frozenset[str]
    published: frozenset[tuple[str, RoleAxis]]


@dataclass(frozen=True, slots=True)
class OrganisationReadings:
    """How a part reads each of its contested organisations (`read_organisations`), parallel
    to them, and the detection the pass of that assignment recalls from (`detected`): the
    party reading's probe detection where every organisation reads as a party, the source
    reading's where every one reads as the source, and `None` where the readings differ, since
    that pass's text and scope are neither probe's."""

    readings: tuple[OrganisationReading, ...]
    detected: Detected | None


def choose_reading(
    *,
    measure: Sequence[RecalledFamily],
    scoped: Sequence[RecalledFamily],
    allowed: frozenset[str],
    named: Mapping[str, frozenset[str]] | None = None,
    published: AbstractSet[tuple[str, RoleAxis]],
    role_stated: bool,
    refused: bool = False,
) -> OrganisationReading:
    """The reading of one contested organisation, from the families the party
    reading's pass recalls (`measure`) and those the source reading's pass recalls
    (`scoped`), each in recall order, the organisations' tables (`allowed`,
    `organisation_tables`), the tables of each other source the part names by its words
    (`named`, `other_named_tables`), whether the source reading's scope refused
    (`refused`), the `(dataset, axis)` pairs that publish the organisation as a party
    (`PartyRow.published`), and whether the extraction states its role (`role_stated`).

    One rule judges both readings: a family governs a recall as the pass reads a flow
    family (`flow_governance.governs`: the first family, or one whose score is at least
    ``SEARCH_UNKNOWN_SCORE_THRESHOLD``). A party reading is possible where a flow family of
    `measure` governs and a family of `measure` is published by a dataset that publishes the
    organisation on an axis the family declares. A debt family recalled at 0.61 under GDP
    families leaves "GDP of Kenya from the IMF" no party reading. DAC1 families leading
    "contributions" let the DAC2a family recalled under them, which publishes the World
    Bank, make one possible. A source reading is possible where a family of `scoped` with a
    publisher among `allowed` governs, so DAC1 families leading the scoped recall of "World
    Bank core contributions" leave a World Bank family recalled at 0.53 no source reading,
    and none is possible where the party reading is and another source the part names
    publishes the organisation as a party: that source identifies whose data the part reads, so
    "CRS World Bank disbursements to Kenya", the CRS publishing IDA and IBRD as providers,
    reads the World Bank as a party. Where no party reading is possible the listing rules
    out nothing, as `choose_readings` lists one organisation by another: "CRS World Bank
    GDP of Kenya" reads the World Bank as the source, since GDP has no flow it can be a
    party to.

    Where one reading is possible the part takes it, whatever the extraction states. Where
    both are, the extraction decides: an organisation whose role it states, with a cue the
    query contains, reads as a party ("what does Zambia owe the IMF", the IMF's cue "owe";
    "How much goes through the World Bank?", the World Bank's cue "through"), any other as
    the source. Where neither is, the part reads it as a party, whose pass refuses on the
    organisation's words.

    A party reading includes why it was chosen (`PartyReason`): the query stating its role,
    where the source reading was possible. Else another named source listing the
    organisation as a party. Else the source reading's scope refusing. Else none of the
    organisation's data leading the source reading's recall."""
    party = party_possible(measure, published)
    listed_by = tuple(
        words
        for words, tables in (named or {}).items()
        if party and any(dataset in tables for dataset, _ in published)
    )
    source = not listed_by and any(
        not family.datasets.isdisjoint(allowed) and governs(top=position == 0, score=family.score)
        for position, family in enumerate(scoped)
    )
    if source and not (party and role_stated):
        return OrganisationReading(role="source", source_possible=True)
    reason: PartyReason
    if source:
        reason = "named_as_party"
    elif listed_by:
        reason = "named_source"
    elif refused:
        reason = "source_unresolved"
    else:
        reason = "no_own_data"
    return OrganisationReading(
        role="party", source_possible=source, reason=reason, listed_by=listed_by
    )


def party_possible(
    measure: Sequence[RecalledFamily], published: AbstractSet[tuple[str, RoleAxis]]
) -> bool:
    """Whether a party reading of an organisation that the `(dataset, axis)` pairs
    `published` publish as a party is possible against `measure`, the families the party
    reading's pass recalls (`choose_reading`): a flow family of `measure` governs, and a
    family of `measure` is published by a dataset that publishes the organisation on an axis
    the family declares.

    The judgement is a forecast of the pass's. It reads the raw recall in recall order,
    while the pass applies the same rule (`flow_governance.governs`) to the shapes it
    admitted, in rank order (`quantity_reads._role_bearing_outranks`). Where the pass
    admits no flow shape that governs, as when the recall's leading flow family is not
    admitted and a subject-only shape ranks first, the party reading refuses
    `entity_role_not_admitted` on the organisation's words, and the answer says it was read
    as a party (`read_as_party`)."""
    return any(
        family.axes and governs(top=position == 0, score=family.score)
        for position, family in enumerate(measure)
    ) and any(
        (dataset, axis) in published
        for family in measure
        for dataset in family.datasets
        for axis in family.axes
    )


def choose_readings(
    organisations: Sequence[OrganisationEvidence],
    *,
    measure: Sequence[RecalledFamily],
    scoped: Sequence[RecalledFamily],
    named: Mapping[str, frozenset[str]] | None = None,
    refused: bool = False,
) -> tuple[OrganisationReading, ...]:
    """The reading of each of a part's contested `organisations`, parallel to them, each
    judged on its evidence by `choose_reading` against the families both readings'
    passes recall (`measure`, `scoped`), the other sources the part names (`named`) and
    whether the source reading's scope refused (`refused`).

    An organisation read as the source identifies a source as any other does, so where its
    tables list another organisation whose party reading is possible (`party_possible`),
    the other reads as a party (`OrganisationReading.listed_by`): with the World Bank read as
    the source of IDS debt service, the IMF, an IDS creditor, reads as a party, so "World
    Bank debt service from Kenya to the IMF", whose words state no role for the World Bank,
    reads it as the source and the IMF as a creditor.
    "World Bank and IMF GDP of Kenya" reads both as sources, since GDP has no flow in which
    the IMF can be a party.

    Only an organisation read as the source that no other such organisation can list in
    this way names a source for the others, so the listing goes one step: where A lists B and
    B lists C, B reads as a party and C stays a source, and two organisations that list each
    other both stay sources, since the data do not give any ground to choose which one names the
    data."""
    first = [
        choose_reading(
            measure=measure,
            scoped=scoped,
            allowed=organisation.allowed,
            named=named,
            published=organisation.published,
            role_stated=organisation.role_stated,
            refused=refused,
        )
        for organisation in organisations
    ]
    sources = [
        organisation
        for organisation, reading in zip(organisations, first, strict=True)
        if reading.role == "source"
    ]

    def listed_by(
        organisation: OrganisationEvidence, among: Sequence[OrganisationEvidence]
    ) -> list[OrganisationEvidence]:
        """The organisations of `among`, other than `organisation`, whose tables list it,
        where its party reading is possible. None where it is not."""
        if not party_possible(measure, organisation.published):
            return []
        return [
            source
            for source in among
            if source is not organisation and _lists(source, organisation)
        ]

    naming = [source for source in sources if not listed_by(source, sources)]
    readings: list[OrganisationReading] = []
    for organisation, reading in zip(organisations, first, strict=True):
        listing = {source.words: source.allowed for source in listed_by(organisation, naming)}
        if listing:
            reading = choose_reading(
                measure=measure,
                scoped=scoped,
                allowed=organisation.allowed,
                named={**(named or {}), **listing},
                published=organisation.published,
                role_stated=organisation.role_stated,
                refused=refused,
            )
        readings.append(reading)
    return tuple(readings)


def _lists(source: OrganisationEvidence, party: OrganisationEvidence) -> bool:
    """Whether one of `source`'s tables publishes `party` as a party."""
    return any(dataset in source.allowed for dataset, _ in party.published)


async def read_organisations(
    contested: Sequence[ContestedOrganisation],
    *,
    party_text: str,
    party_variable: str,
    party_scope: SourceScope | SourceRefusal | None,
    party_code: PartCode | None = None,
    source_text: str,
    source_variable: str,
    source_scope: SourceScope | SourceRefusal | None,
    source_code: PartCode | None = None,
    graph: EngineGraphClient,
) -> OrganisationReadings:
    """The reading of each of a part's `contested` organisations (`choose_readings`), from the
    recall each uniform reading's pass makes: the reading of every organisation as a party
    from `party_text`, `party_variable`, `party_scope` and `party_code`, and of every one as
    the source from `source_text`, `source_variable`, `source_scope` and `source_code`.

    A reading whose `series` code compiled to statistical variables recalls those statistical variables and searches
    nothing (`interpret.recall`), so it is judged on their families, each at score 1.0, and
    a reading whose code refused recalls nothing and is judged on none. Any other reading's
    text is detected under its scope, read through the catalogue scoped as that pass's
    recall reads it (`interpret.detect_measure`). The searches run together, and a failed
    search raises. Where every organisation takes one reading, the readings include that
    reading's detection (`OrganisationReadings.detected`), which its pass takes as its
    recall's (`interpret.recall`), so the pass searches its text once.

    Each organisation's source reading counts only its tables (`organisation_tables`),
    so another source the part names cannot make it possible: in "CRS World Bank
    disbursements to Kenya" the CRS families leading the scoped recall leave the World Bank
    no source reading. Every organisation's source reading is judged on the one recall
    scoped to all the part's sources, so another organisation's family can lead it. A part
    whose source reading names none of the organisations' tables, its scope refused, runs no
    scoped search and has no source reading."""
    index = get_index()
    tables = [organisation_tables(organisation, source_scope) for organisation in contested]
    others = other_named_tables(contested, source_scope)
    all_tables = frozenset().union(*tables)

    async def recall_of(
        text: str,
        variable: str,
        scope: SourceScope | SourceRefusal | None,
        code: PartCode | None,
    ) -> tuple[list[DetectedSV], Detected | None]:
        """The candidates the reading's pass recalls, and the detection made for them."""
        if isinstance(code, SeriesCodeMembers):
            return [
                DetectedSV(dcid=dcid, score=1.0, type_of="StatisticalVariable", sentence=None)
                for dcid in code.dcids
            ], None
        if code is not None:
            return [], None
        with scoped_reads(scope.provenances if isinstance(scope, SourceScope) else None):
            detected = await detect_measure(graph, text, variable=variable)
        return detected.candidates, detected

    async def scoped_recall() -> tuple[list[DetectedSV], Detected | None]:
        if not all_tables:
            return [], None
        return await recall_of(source_text, source_variable, source_scope, source_code)

    (measure, party_detected), (scoped, source_detected) = await asyncio.gather(
        recall_of(party_text, party_variable, party_scope, party_code), scoped_recall()
    )
    catalogue = current_catalogue()
    readings = choose_readings(
        [
            OrganisationEvidence(
                words=organisation.words,
                role_stated=organisation.role_stated,
                allowed=allowed,
                published=frozenset(
                    pair
                    for dcid in organisation.parties
                    if (party := index.parties.get(dcid)) is not None
                    for pair in party.published
                ),
            )
            for organisation, allowed in zip(contested, tables, strict=True)
        ],
        measure=_recalled(measure, index, catalogue, unrecorded=frozenset()),
        # As candidacy reads a shape no one records a publisher for (`_may_publish`), any of
        # the organisations' tables but a declared dataset may publish such an indicator.
        scoped=_recalled(scoped, index, catalogue, unrecorded=all_tables - index.datasets.keys()),
        named=others,
        refused=isinstance(source_scope, SourceRefusal),
    )
    roles = {reading.role for reading in readings}
    if roles == {"party"}:
        return OrganisationReadings(readings=readings, detected=party_detected)
    if roles == {"source"}:
        return OrganisationReadings(readings=readings, detected=source_detected)
    return OrganisationReadings(readings=readings, detected=None)


def organisation_tables(
    contested: ContestedOrganisation, scope: SourceScope | SourceRefusal | None
) -> frozenset[str]:
    """The provenances `scope` allows for `contested`'s mention
    (`ContestedOrganisation.mention`): its expansion within `scope.allowed`. None for a
    scope that refused or has no mention of it."""
    return frozenset().union(
        *(
            tables
            for position, _, tables in _included_tables(scope)
            if position == contested.mention
        )
    )


def other_named_tables(
    contested: Sequence[ContestedOrganisation], scope: SourceScope | SourceRefusal | None
) -> dict[str, frozenset[str]]:
    """The provenances `scope` allows for each source the part names that is none of the
    `contested` organisations, by its words (`_mention_words`): the expansions of its
    included mentions that are no organisation's mention (`ContestedOrganisation.mention`),
    within `scope.allowed`."""
    own = {organisation.mention for organisation in contested}
    named: dict[str, frozenset[str]] = {}
    for position, words, tables in _included_tables(scope):
        if position not in own:
            named[words] = named.get(words, frozenset()) | tables
    return named


def _included_tables(
    scope: SourceScope | SourceRefusal | None,
) -> list[tuple[int, str, frozenset[str]]]:
    """Each included mention of `scope`, its position among the scope's mentions, its words
    (`_mention_words`) and its expansion within `scope.allowed`. None for a scope that
    refused."""
    if not isinstance(scope, SourceScope):
        return []
    references = scope.references or (None,) * len(scope.mentions)
    return [
        (position, _mention_words(mention, reference), expansion & scope.allowed)
        for position, (mention, reference, expansion) in enumerate(
            zip(scope.mentions, references, scope.expansions, strict=True)
        )
        if mention.polarity == "include"
    ]


def _recalled(
    hits: Sequence[DetectedSV],
    index: CodeIndex,
    catalogue: Catalogue,
    *,
    unrecorded: frozenset[str],
) -> list[RecalledFamily]:
    """The family each indicator in `hits` stands for, in their order, with its hit's score; a
    topic stands for none. An index row's family is published by its family's datasets
    (`CodeIndex.family_by_dcid`), else by the row's datasets, and declares the flow axes
    of the row's roles. Any other indicator is published by the datasets of the provenances
    recorded to contain it (`CodeIndex.dataset_of`), else by `unrecorded`, and
    declares no axis the index records."""
    recalled: list[RecalledFamily] = []
    for hit in hits:
        if is_topic_candidate(hit.dcid, hit.type_of):
            continue
        row = index.statvar_by_dcid(hit.dcid)
        if row is None:
            provenances = frozenset(
                index.dataset_of(p.id) for p in catalogue.variable_provenances(hit.dcid)
            )
            recalled.append(
                RecalledFamily(
                    datasets=provenances or unrecorded, axes=frozenset(), score=hit.score
                )
            )
            continue
        family = index.family_by_dcid.get(hit.dcid)
        recalled.append(
            RecalledFamily(
                datasets=frozenset(family.datasets if family is not None else row.datasets),
                axes=frozenset(roles_by_axis(row.observation_properties)),
                score=hit.score,
            )
        )
    return recalled


def read_as_source(region: RegionResult, contested: ContestedOrganisation) -> RegionResult:
    """`region`, the answer of a part reading `contested` as its source, disclosing that
    reading where the extraction states the organisation's role
    (`ContestedOrganisation.role_stated`) and the answer's measure has a flow axis
    (`_answers_a_flow`): an `organisation_read_as_source` warning and its departure. The
    part reads an organisation whose role the extraction states as its source only
    where the source reading is the only one the data allow (`choose_reading`): no flow
    family governs the recall, or none of its families lists the organisation as a party.
    The text says that the data that best matches the question does not list it as a
    party, which applies in both cases. `"GDP of Kenya from the IMF"` answers from a GDP indicator
    with no flow axis and is `region` as it is, as is any part whose extraction states no
    role for the organisation."""
    if not contested.role_stated or not _answers_a_flow(region):
        return region
    names = contested.words
    warning = Warning(
        code=ORGANISATION_READ_AS_SOURCE,
        severity="warn",
        message=(
            f"{names}, named as a party to the flow, was read as the source of the data, "
            "since the data that best matches this question does not list it as a party to "
            "a flow."
        ),
    )
    return _disclosed(region, warning, organisation_read_as_source(names))


def _answers_a_flow(region: RegionResult) -> bool:
    """Whether an indicator `region` answers from, or elected and did not find any data for
    (`RegionResult.elected_stat_vars`), is an index row declaring a role on a flow axis."""
    index = get_index()
    dcids = [
        *(member.ref.ref for spec in region.specs for member in spec.resolved.members),
        *(ref.ref for ref in region.elected_stat_vars or ()),
    ]
    return any(
        (row := index.statvar_by_dcid(dcid)) is not None
        and bool(roles_by_axis(row.observation_properties))
        for dcid in dcids
    )


def read_as_party(
    region: RegionResult, contested: ContestedOrganisation, reading: OrganisationReading
) -> RegionResult:
    """`region`, the answer of a part reading `contested` as a party to the flow
    (`reading`), disclosing that where the answer reads it as a party: an
    `organisation_read_as_party` warning and its departure, which give the reading's reason
    (`OrganisationReading.reason`).
    It discloses where a Spec binds one of the organisation's dcids
    (`ContestedOrganisation.parties`) or the part refuses on its words, as ambiguous,
    unresolved or with no admitted role. Any other answer turns on something else, says
    nothing of a party reading, and is `region` as it is."""
    if not _reads_as_party(region, contested):
        return region
    names = contested.words
    reason = reading.reason or "no_own_data"
    listed_by = _join_words(reading.listed_by) or None
    because = {
        "named_as_party": "as the question names it, not as the source of the data",
        "named_source": f"since {listed_by} lists it as a party",
        "source_unresolved": "since its words name no single source of data",
        "no_own_data": "since none of the data it publishes measures this",
    }[reason]
    warning = Warning(
        code=ORGANISATION_READ_AS_PARTY,
        severity="info",
        message=f"{names} was read as a party to the flow, {because}.",
    )
    return _disclosed(
        region,
        warning,
        organisation_read_as_party(names, reason=reason, listed_by=listed_by),
    )


def _reads_as_party(region: RegionResult, contested: ContestedOrganisation) -> bool:
    """Whether `region` binds one of `contested`'s dcids or refuses on its entity
    (`ContestedOrganisation.entity`), the two names compared under `normalise_source_text`,
    the key the entity is found by, so casing, punctuation or a leading "the" does not part
    them."""
    bound = any(
        dcid in contested.parties
        for spec in region.specs
        for dcids in spec.definition.identity.entities.values()
        for dcid in dcids
    )
    refused_on = {
        normalise_source_text(name)
        for name in (
            *(entity.text for entity in region.ambiguous_entities),
            *region.unresolved_entity_names,
            *(entity.text for entity in region.role_not_admitted_entities),
        )
    }
    return bound or normalise_source_text(contested.entity) in refused_on


_FLOW_AXES: tuple[RoleAxis, ...] = ("origin", "destination")


def parties_counted(spec: Spec, parties: AbstractSet[str]) -> tuple[RoleAxis, ...]:
    """The flow axes on which `spec`'s data is shown to count one of `parties`, code-index
    parties (`CodeIndex.parties`), in axis order. A dataset serving `spec` (`served_datasets`)
    must publish the party on the axis, and `spec` must bind there the party itself, a party
    above it (`CodeIndex.party_ancestors`), or a whole total whose marker in that dataset
    covers its class (`PartyRow.marker_over`), the total's declared composition: "ODA to
    Nigeria" from DAC2a binds Official Providers, Total, which contains IDA and IBRD, the World
    Bank's provider rows. The party's class is that of each kind it takes in the dataset
    (`PartyRow.kinds_over`, which reads a composite as its tables), and a marker with a year
    window applies only where the years `spec`'s data serve meet it (`_marker_holds`). An axis
    `spec` binds only other parties or totals without a marker that contains counts none, since
    the index cannot show the party is among what it reads. An entity the answer's read plan
    serves no point at on its role (`ResolvedSpec.unserved_entities`) binds nothing the data
    count, and its axis stays bound. An axis `spec` leaves open or binds nothing on may count
    a party, which `parties_eligible` reads."""
    index = get_index()
    datasets = served_datasets(spec)
    bound = _bound_parties(spec)
    open_roles = spec.definition.identity.open_roles or ()
    counted: list[RoleAxis] = []
    for axis, refs in bound.items():
        if axis in open_roles:
            continue
        for dcid in parties:
            row = index.parties.get(dcid)
            if row is None or not row.publishes(axis, datasets):
                continue
            above = {dcid, *index.party_ancestors(dcid)}
            if any(ref in above for ref in refs) or any(
                (total := index.parties.get(ref)) is not None
                and (marker := total.marker_over(dataset)) is not None
                and _marker_holds(marker, spec)
                and any(
                    row.class_of(kind) in marker.covers for kind in row.kinds_over(axis, (dataset,))
                )
                for ref in refs
                for dataset in datasets
                if row.publishes(axis, (dataset,))
            ):
                counted.append(axis)
                break
    return tuple(axis for axis in _FLOW_AXES if axis in counted)


def parties_eligible(spec: Spec, parties: AbstractSet[str]) -> tuple[RoleAxis, ...]:
    """The flow axes on which `spec`'s data may count one of `parties`, in axis order: each
    axis `spec` leaves open (`identity.open_roles`: `"ODA to Nigeria by donor"`) or binds no
    entity on, which reads every party there, where a dataset serving `spec` publishes one of
    `parties` on that axis. The dataset's declaration makes the party eligible there. Neither
    the answer's rows nor a total's definition show the answer counts it (`parties_counted`).
    An axis bound only to an entity the read plan serves no point at is bound, and reads no
    party."""
    index = get_index()
    datasets = served_datasets(spec)
    bound = _bound_parties(spec)
    open_roles = spec.definition.identity.open_roles or ()
    return tuple(
        axis
        for axis in _FLOW_AXES
        if (axis in open_roles or axis not in bound)
        and any(
            (row := index.parties.get(dcid)) is not None and row.publishes(axis, datasets)
            for dcid in parties
        )
    )


def _bound_parties(spec: Spec) -> dict[RoleAxis, list[str]]:
    """The entities `spec` binds on each flow axis it binds, less those its read plan serves
    no point at (`ResolvedSpec.unserved_entities`), whose axis stays with no entity."""
    unserved = frozenset(spec.resolved.unserved_entities)
    bound: dict[RoleAxis, list[str]] = {}
    for entity in spec.resolved.entities:
        if (axis := role_key_axis(entity.role)) is None:
            continue
        refs = bound.setdefault(axis, [])
        if (entity.role, entity.ref) not in unserved:
            refs.append(entity.ref)
    return bound


def _marker_holds(marker: WholeMarker, spec: Spec) -> bool:
    """Whether `marker` applies to `spec`. A marker without a window always applies.
    Otherwise the served years (`ResolvedStatVars.data_date_range`) must overlap
    the window. Without served years, the overlap is unknown."""
    if marker.years is None:
        return True
    served = spec.resolved.stat_vars.data_date_range
    if served is None:
        return False
    years = [(date or "")[:4] for date in (served.start, served.end)]
    if not all(year.isdigit() for year in years):
        return False
    first, last = marker.years
    return int(years[0]) <= last and first <= int(years[1])


def _join_words(words: Sequence[str]) -> str:
    """`words` joined with "and"."""
    return " and ".join(words)


def _disclosed(region: RegionResult, warning: Warning, fact: DepartureFact) -> RegionResult:
    """`region` with `warning` and, under its key, the departure `fact` it raises."""
    warned = dataclasses.replace(region, warnings=(*region.warnings, warning))
    return with_departure_facts(warned, {warning_key(warning): fact})
