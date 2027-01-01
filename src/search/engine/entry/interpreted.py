"""One interpreted part per posted part, the only input the fan-out reads. Every door builds through
`parsed.interpret_parts`, so a posted restatement reaches the fan-out as the first answer's did.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence

from dfo_apis.search.binding.source_code import PartCode
from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.parts.warning_codes import QUERY_QUALIFIER_DROPPED
from dfo_apis.search.models.request import (
    PARSED_MAX_PART_QUALIFIERS,
    Operation,
    ParsedPart,
    ParsedQuantity,
    SourceMention,
)
from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.search.models.terms.identity import IdentityBindingValue
from dfo_apis.search.models.terms.vocab import EntryPath
from dfo_apis.search.reading.matches.qualifier_lookup import normalize
from dfo_apis.search.reading.matches.qualifier_match import CodedQualifier
from dfo_apis.search.reading.words.dates import DateRequest, forecast_target_of
from dfo_apis.search.reading.words.extracted_date import ExtractedDate
from dfo_apis.search.reading.words.role_sets import (
    GivingRole,
    Receiver,
    asks_for_all,
    asks_for_each,
    asks_for_givers,
    giver_word,
    lists_givers,
    names_givers,
)
from dfo_apis.search.reading.words.role_text import DoorRole
from dfo_apis.search.render.parts.assumptions import NameCorrection
from dfo_apis.search.retrieval.plans.read_plan import current_year
from dfo_apis.search.retrieval.units.departures import warning_key
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.scope.sources import SourceRefusal, SourceScope, normalise_source_text
from dfo_apis.search.scope.state import ScopeIntake
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.entity_resolution.types import Resolution
from dfo_data_tools.platform.vocabulary.roles import RoleAxis, role_key_axis
from search.engine.asked import whole_sides_of
from search.engine.entry.dropped_phrases import (
    NARROWING_WORDS,
    binds_value_named,
    dropped_phrase_fact,
)
from search.engine.entry.exclusions import (
    OrganisationExclusion,
    exclusion_fact,
    exclusion_warning,
    shown_specs,
)
from search.engine.region.result import (
    RegionResult,
    marks_no_side,
    with_departure_facts,
    with_entity_words,
)
from search.engine.region.source_choice import idle_exclusion_warning, with_idle_words
from search.engine.region.state import PartExclusions, qualifier_dropped_warning


@dataclasses.dataclass(frozen=True, slots=True)
class Reading:
    """A reader's `parts` after the corrections, those `posted` to the stage, and what the
    corrections say beside them.
    """

    parts: Sequence[ParsedPart] = ()
    posted: Sequence[ParsedPart] = ()
    unread: tuple[str, ...] = ()
    unclaimed: tuple[str, ...] = ()
    every_place: frozenset[int] = frozenset()
    unapplied: tuple[tuple[str, ...], ...] = ()
    unread_sectors: tuple[tuple[str, ...], ...] = ()
    cut: tuple[list[Warning], ...] = ()


@dataclasses.dataclass(frozen=True, slots=True)
class ReaderContext:
    """The reader of a request's parts. A client's post and a replay have none."""

    query: str
    reader: str
    reading: Reading = Reading()


@dataclasses.dataclass(frozen=True, slots=True)
class InterpretedPart:
    """One posted part as its fan-out leg reads it.

    Every field is required, so a door cannot build a part that leaves one out.
    """

    pointer: str
    variable_text: str
    source_code: PartCode | None
    quantity: ParsedQuantity | None
    entities: tuple[str, ...]
    entity_surfaces: Mapping[str, str]
    entity_words: Mapping[str, str]
    entity_roles: Mapping[str, list[DoorRole]]
    member_entities: frozenset[str]
    whole_entities: frozenset[str]
    role_query: str
    bind_query: str
    open_axes: frozenset[RoleAxis]
    giving_role: GivingRole | None
    pins: Mapping[str, Resolution]
    dates: tuple[ExtractedDate, ...]
    date_request: DateRequest | None
    unit_text: str | None
    unit_best_effort: bool
    source_scope: SourceScope | SourceRefusal | None
    coded_qualifiers: tuple[CodedQualifier, ...]
    bind_phrases: tuple[str, ...]
    unread_sectors: tuple[str, ...]
    measure_qualifiers: tuple[str, ...]
    exclusions: PartExclusions
    organisation_exclusions: tuple[OrganisationExclusion, ...]
    operations: tuple[Operation, ...]
    scope_intake: ScopeIntake
    separate: bool
    warnings: tuple[Warning, ...]
    restatement: ParsedPart | None
    table_words: str | None
    unprojected: Operation | None = None
    giver_phrases: tuple[str, ...] = ()
    every_place: bool = False
    each_giver: bool = False
    by_giver: bool = False
    by_receiver: Receiver | None = None

    @property
    def givers_alone(self) -> GivingRole | None:
        return self.giving_role if self.each_giver and not self.every_place else None

    def __post_init__(self) -> None:
        """A flow axis must not be both open and bound, and no forecast's target year may stay in
        `dates`.

        Raises:
            AssertionError: the code that built the part is at fault.
        """
        bound = {role.axis for roles in self.entity_roles.values() for role in roles}
        if both := sorted(self.open_axes & bound):
            raise AssertionError(f"{self.pointer}: {both} both open and bound by an entity")
        targets = {
            op.target_year for op in self.operations if op.verb == "forecast" and op.target_year
        }
        if targets and any(
            forecast_target_of(date, today_year=current_year()) in targets for date in self.dates
        ):
            raise AssertionError(f"{self.pointer}: a forecast keeps its target year")


@dataclasses.dataclass(frozen=True, slots=True)
class InterpretedRequest:
    """A request's interpreted parts, in posted order, and what the request adds to every leg.

    `query_text` and `unclaimed` are set only on a request of one part, whose bind reads them.
    """

    parts: tuple[InterpretedPart, ...]
    door: EntryPath
    query_text: str | None
    unclaimed: tuple[str, ...]
    members_in_words: bool
    name_corrections: tuple[NameCorrection, ...]
    timing: dict[str, int]


_SIDE: dict[GivingRole, str] = {"creditor": "to", "lender": "to"}
"""Givers who are owed take "to" where the others take "from"."""


def _restated_givers(
    restatement: ParsedPart, region: RegionResult, part: InterpretedPart
) -> dict[str, list[str]]:
    """The restatement's qualifiers, with a word for the givers added where the answer's data does
    not mark `giving_role`, since a client's post has no query to read it from.

    A phrase opens no side, so the repost asks the binder what the question asked.
    """
    posted, role = restatement.qualifiers, part.giving_role
    if role in (None, "origin") or not (
        marks_no_side(region) or region.unmarked_givers is not None
    ):
        return {}
    places_named = any(spec.definition.identity.entities for spec in region.specs)
    each = part.each_giver and (places_named or not part.every_place)
    said = [phrase for phrase in posted if asks_for_givers(phrase) or names_givers(phrase)]
    if said and all(
        giver_word(p) == role
        and asks_for_each(p) == each
        and lists_givers(p, place=None, lone=True) == part.by_giver
        for p in said
    ):
        return {}
    if not said and not part.by_giver and any(giver_word(phrase) == role for phrase in posted):
        return {}
    kept = [phrase for phrase in posted if phrase not in said]
    if len(kept) < PARSED_MAX_PART_QUALIFIERS:
        listed = f"of every {role}" if each else f"per {role}"
        kept.append(listed if part.by_giver else f"{_SIDE.get(role, 'from')} all {role}s")
    return {"qualifiers": kept}


def finished_region(
    region: RegionResult,
    part: InterpretedPart,
    *,
    request: InterpretedRequest,
    max_candidates: int | None = None,
) -> RegionResult:
    """`region`, one leg's answer, with the part's warnings, entity words and restatement, and a
    warning and departure for each phrase or exclusion it leaves unapplied.
    """
    if max_candidates is None:
        max_candidates = settings().max_candidates
    restatement = part.restatement
    if restatement is not None:
        restatement = restatement.model_copy(
            update={
                "sources": restated_sources(part.source_scope, answered_provenance(region)),
                **_restated_givers(restatement, region, part),
            }
        )
    unmet = [
        stretch
        for stretch in part.exclusions.stretches
        if not (region.specs and stretch.phrase in region.met_exclusions)
    ]
    specs = shown_specs(region, max_candidates=max_candidates)
    answered = specs if region.status in ("definite", "candidates") else ()
    unmet_warnings = [exclusion_warning(stretch.phrase) for stretch in unmet]
    facts = {
        warning_key(warning): exclusion_fact(stretch, answered)
        for warning, stretch in zip(unmet_warnings, unmet, strict=True)
    }
    shown = {coded.phrase: _posted_name(coded) for coded in part.coded_qualifiers if coded.posted}
    within = _posted_within(part, region)
    unapplied = [
        shown.get(phrase, phrase)
        for phrase in _unapplied_phrases(region, part)
        if phrase not in within
    ]
    unapplied_warnings = [qualifier_dropped_warning(phrase) for phrase in unapplied]
    for warning, phrase in zip(unapplied_warnings, unapplied, strict=True):
        if (fact := dropped_phrase_fact(phrase)) is not None:
            facts[warning_key(warning)] = fact
    # A stretch already reported as not applied gets no organisation warning too.
    stated = [
        exclusion for exclusion in part.organisation_exclusions if exclusion.stretch not in unmet
    ]
    # A region with an answer records the idle mentions of its scope alone.
    scope = region.source_scope
    if scope is None and isinstance(part.source_scope, SourceScope):
        scope = with_idle_words(part.source_scope, region.idle_exclusions)
    organisation_warnings = []
    counted: set[str] = set()
    for exclusion in stated:
        found = exclusion.warnings(specs, scope=scope)
        organisation_warnings += found
        idle = exclusion.counted_idle(specs, scope=scope)
        counted.update(normalise_source_text(source.text) for source in idle)
        if found and answered:
            fact = exclusion_fact(exclusion.stretch, answered)
            facts |= {warning_key(warning): fact for warning in found}
    idle_words = {w for w in region.idle_exclusions if normalise_source_text(w) in counted}
    withdrawn = [idle_exclusion_warning(words) for words in idle_words]
    return dataclasses.replace(
        with_entity_words(
            with_departure_facts(region, facts),
            dict(part.entity_words),
            surfaces=dict(part.entity_surfaces),
        ),
        warnings=(
            *(warning for warning in region.warnings if warning not in withdrawn),
            *part.warnings,
            *unapplied_warnings,
            *within.values(),
            *unmet_warnings,
            *organisation_warnings,
        ),
        restatement=restatement,
        members_in_words=request.members_in_words or region.members_in_words,
        parsed_form=restatement,
        name_corrections=request.name_corrections or region.name_corrections,
    )


def _posted_name(coded: CodedQualifier) -> str:
    posted = coded.posted
    if posted is None or posted.shown:
        return coded.shown
    return f"{coded.phrase} ({posted.label})"


def _posted_within(part: InterpretedPart, region: RegionResult) -> dict[str, Warning]:
    """Posted codes left unbound where a posted code within or around them is bound (111 beside
    110).
    """
    index = get_index()
    bound = {
        ref.ref
        for spec in region.specs
        for slot in spec.resolved.trace.slot_filters
        for ref in slot.refs
    }
    posted = [(coded, match) for coded in part.coded_qualifiers if (match := coded.posted)]
    warnings: dict[str, Warning] = {}
    for coded, match in posted:
        for wider, other in posted:
            if other.code_dcid == match.code_dcid or (
                match.code_dcid not in index.descendants(other.code_dcid)
            ):
                continue
            inner, outer = _posted_name(coded), _posted_name(wider)
            if other.code_dcid in bound:
                left, shows = coded, f"so the answer shows one figure for {outer}"
            elif match.code_dcid in bound:
                left, shows = wider, f"and the answer shows {inner} alone"
            else:
                continue
            warnings[left.phrase] = Warning(
                code=QUERY_QUALIFIER_DROPPED,
                severity="warn",
                message=f"{inner} is part of {outer}, {shows}.",
            )
    return warnings


def _unapplied_phrases(region: RegionResult, part: InterpretedPart) -> list[str]:
    """The phrases of `part` that `region` leaves unapplied.

    A phrase for all givers is met by a total, and a word for givers alone is applied wherever that
    side is listed.
    """
    lists_givers = "origin" in part.open_axes | region.listed_axes
    some_givers = any(_binds_some_givers(spec) for spec in region.specs)
    judged = [
        *(qualifier.phrase for qualifier in part.coded_qualifiers),
        *part.bind_phrases,
        *(part.measure_qualifiers if region.specs else ()),
        *(
            name
            for name in part.unread_sectors
            if any(
                _has_sectors(spec) and not binds_value_named(name, spec) for spec in region.specs
            )
        ),
        *(
            phrase
            for phrase in part.giver_phrases
            if region.specs
            and not lists_givers
            and not marks_no_side(region)
            and (some_givers or not asks_for_all(phrase))
        ),
    ]
    return [
        phrase
        for phrase in judged
        if normalize(phrase) not in region.admitted_qualifier_phrases
        and not (lists_givers and names_givers(phrase))
        and not (
            region.specs
            and phrase.casefold() in NARROWING_WORDS
            and all(binds_value_named(phrase, spec) for spec in region.specs)
        )
    ]


def _has_sectors(spec: Spec) -> bool:
    """A flow or a debt goes to a purpose, and GDP does not."""
    shape = spec.definition.identity.shape
    return getattr(shape, "population_type", None) in ("FinancialFlow", "FinancialObligation")


def _binds_some_givers(spec: Spec) -> bool:
    sides = {role_key_axis(role) for role in spec.definition.identity.entities}
    return "origin" in sides and "origin" not in dict(whole_sides_of(spec))


def answered_provenance(region: RegionResult) -> str | None:
    """The declared dataset a leg's answer binds, or the one a no-data run settled on. An opt-in
    table that an elected shape names counts though it was not asked for, so a repost reads only
    that table.
    """
    if not region.specs:
        return region.settled_dataset
    bound: set[str | None] = set()
    for spec in region.specs:
        binding = (spec.definition.identity.facets or {}).get("provenance")
        bound.add(binding.ref if isinstance(binding, IdentityBindingValue) else None)
    if len(bound) == 1 and (source := bound.pop()) in get_index().datasets:
        return source
    return None


def restated_sources(
    scope: SourceScope | SourceRefusal | None,
    answered: str | None,
) -> list[SourceMention]:
    """A part naming no source restates the dataset its answer binds, so a repost mints the same
    `spec_id`.
    """
    if scope is not None:
        return list(scope.mentions)
    return [SourceMention(ref=answered)] if answered is not None else []
