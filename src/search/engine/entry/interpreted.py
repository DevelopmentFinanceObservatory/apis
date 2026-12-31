"""One interpreted part per posted part, the only input the fan-out reads.

Every door builds its request through `parsed.interpret_parts`: the parsed door for a
client's post or a reader's reading of raw text, and `dataset_resubmit` for its parsed
entries. A leg reads its part whole (`InterpretedPart`), so a field one door fills is
filled on every door, and a resubmitted restatement reaches the fan-out as the first
answer's part did.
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
    """A reader's `parts` as the corrections leave them (`corrections`), those `posted` to the
    stage, and what the corrections say beside them. `unread` are words for a currency that no part is in. `unclaimed` are the stretches of
    the question with a word no field holds. `every_place` are the positions of the parts that
    named every place as an entity they no longer hold. For each part, `unapplied` are the words
    it says it did not apply, `unread_sectors` the sectors' names left unread on a measure that
    does not ask for aid, and `cut` the warnings of the lists past the door's caps. All are empty
    for none."""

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
    """The reader a request's parts were read by, on the parser contract: the parser service or
    its Gemini fallback. `query` is the text it read, `reader` the reader's name
    (`EntryParams.read_by`), and `reading` the parts read against the question
    (`corrections.read_parser_query`). A client's post, a dataset resubmit and a replay have no
    reader, and every rule that reads a reader's parts apart from a client's tests for it."""

    query: str
    reader: str
    reading: Reading = Reading()


@dataclasses.dataclass(frozen=True, slots=True)
class InterpretedPart:
    """One posted part as its fan-out leg reads it. Every field is required, so a door
    cannot build a part that leaves one out.

    `pointer` is the posted part's JSON pointer, which its refusals point into.
    `variable_text` is its measure: its variable text less the words its sources and
    publisher code state, with a unit member the unit grammar cannot state ("PPP")
    joined. `source_code` is its publisher code compiled within its source scope
    (`source_code.compile_part_code`), and `quantity` the form and base it posts, None for
    a plain amount or count.

    Its `entities` are their identities (`ParsedEntity.identity`), less the ones it
    leaves out (`parsed_fields.without_excluded`). `entity_surfaces` map each unpinned
    entity's identity to its text where the text names it in other words, the words its
    resolution reads beside the name (`surface_resolution.resolve_names`).
    `entity_words` map every identity that is not its row's text to that text, the words
    bind masks and its refusals quote (`RegionResult.entity_words`). `entity_roles` map
    each identity to its declared axes (`DoorRole`), `member_entities` and
    `whole_entities` are the identities it posts `members` true and false for, and
    `role_query` is its variable text and bare entity names, which checks its roles
    against their words, and `bind_query` that text with the words for the sides it opens
    (`parsed_fields.parsed_bind_query`), which its bind reads in place of a query. `open_axes`
    are the flow axes it asks every member of, and `giving_role` the word it asks for givers by,
    its own or its query's (`parsed._givers_asked`), which its answer notes where the data does
    not mark them. `giver_phrases` are the posted
    phrases that ask for them and open no axis, which the part reports where its answer's data
    has sides. `every_place` is whether the query a part with a `giving_role` was read from names
    every place beside them, by its words ("of all countries", `role_sets.names_every_place`) or
    as an entity its reading left out (`Reading.every_place`). `each_giver` is whether it
    asks for a figure of each of them (`role_sets.asks_for_each`), and `by_giver` whether it asks
    for its answer giver by giver, "per donor" included (`role_sets.lists_givers`). `by_receiver`
    is what it asks for its answer receiver by receiver in (`role_sets.listed_receiver`).
    `pins` are its confirmed pinned entities by identity (`parsed.confirm_part_pins`).

    `dates` are its posted or parsed dates, less the years a forecast it posts targets,
    and `date_request` the window they ask for. `unprojected` is the forecast it asks for where
    no source projects those years (`operations.with_forecast`). `unit_text` is its unit text, or its
    posted unit written in the unit grammar (`posted_unit.unit_text`), and
    `unit_best_effort` whether the unit is read as the raw-text door reads its typed unit
    phrase. `source_scope` is its compiled source mentions: None when it names none, a
    `SourceRefusal` when they resolve to no source or to several.

    `coded_qualifiers` are its posted qualifiers read as coded qualifiers, and
    `bind_phrases` the phrases its bind reads beside them, its dropped qualifiers less the
    words of its provider scope (`parsed_fields.read_qualifiers`). `unread_sectors` are the
    sectors' names it leaves unread (`Reading.unread_sectors`). `measure_qualifiers`
    are the words narrowing its measure that no posted qualifier states
    (`dropped_phrases.narrowing_words`). `exclusions` are the stretches of the query it
    discloses, with the requirements judging its answers on them, and
    `organisation_exclusions` those leaving out an organisation by its bare name
    (`parsed_fields.parsed_exclusions`). `operations` are its posted ones, then those its
    reading derives (`parsed.interpret_parts`). `scope_intake` is its stated scope and
    total intent (`stated_scope.part_scope_intakes`).

    `separate` marks a part compared with the others, `warnings` are the warnings its
    reading raised, `restatement` the part as a client posts it back, None when its text
    is empty, and `table_words` the request's words for the tables it covers when the
    request's text names sources and nothing else (`source_scan.SourcesAlone`).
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
        """The `giving_role` of a part that asks for each of its givers and names no class of
        places beside them."""
        return self.giving_role if self.each_giver and not self.every_place else None

    def __post_init__(self) -> None:
        """Refuse a part that breaks the reading's invariants: a flow axis both open and
        bound by an entity's role, or a date a forecast of the part targets
        (`dates.forecast_target_of`) left among its dates.
        The builder checks the third, that each posted phrase lands in one place
        (`parsed.interpret_parts`).

        Raises:
            AssertionError: The part breaks one, a fault of the code that built it.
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
    """A request's interpreted parts, in posted order, and what the request adds to every
    leg.

    `door` is the door the parts were posted on (`resolve_variable`). `query_text` is the
    query a reader read, each admitted stretch blanked, and `unclaimed` the stretches of
    it no field claims; both are set only on a request of one part, whose bind reads them.
    `members_in_words` is whether the parts were read from a query, whose asker lists a
    side's members in words (`RegionResult.members_in_words`). `name_corrections` are the
    corrections a reader's entity names took (`parser_parts.parser_name_corrections`).
    `timing` has how long each step before the fan-out took, from which every leg's
    timing starts.
    """

    parts: tuple[InterpretedPart, ...]
    door: EntryPath
    query_text: str | None
    unclaimed: tuple[str, ...]
    members_in_words: bool
    name_corrections: tuple[NameCorrection, ...]
    timing: dict[str, int]


_SIDE: dict[GivingRole, str] = {"creditor": "to", "lender": "to"}
"""The word for the side of givers who are owed, where the others give "from" theirs."""


def _restated_givers(
    restatement: ParsedPart, region: RegionResult, part: InterpretedPart
) -> dict[str, list[str]]:
    """The qualifiers `restatement` posts back. Where `region` answers or refuses on data that does
    not mark the part's `giving_role` (`result.with_dropped_open_roles`), they include that word
    as a phrase, since a client's post has no query to read it from: "of every donor" where the
    repost must refuse or names the places, "per donor" where the part asks giver by giver
    (`InterpretedPart.by_giver`) and answers, and else "from all donors", which asks for their
    total. "Per donor" also stands for a part that names every place, as a post cannot
    (`InterpretedPart.every_place`). A posted phrase with the word that asks the same ("top 5
    donors") stays instead. A phrase opens no
    side (`parsed_fields.QualifierReading.givers`), so the repost asks the binder what the
    question asked, and both doors state it as posted, where `/v2` has one word for every giving
    role. An open side with no word (`role_sets.GivingRole`) is restated as posted, and a part
    at the door's cap restates without the phrase."""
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
    """`region`, the fan-out leg of `part`, with the part's warnings after the region's
    warnings, the words of each entity (`with_entity_words`), and its restatement with its
    source mentions and their resolved references, or for a part naming none the dataset
    the leg's answer binds (`restated_sources`), and with the word for its givers that the
    answer's note reads (`_restated_givers`).

    Each phrase the answer leaves unapplied (`_unapplied_phrases`) adds a
    `query_qualifier_dropped` warning, with the departure a dropped phrase asks for
    (`dropped_phrases.dropped_phrase_fact`), and so does each stretch of the part's
    `exclusions` the answer does not leave out, with its `measure_not_applied` departure
    (`exclusions.exclusion_fact`), as on the raw-text door. Each reading the part shows
    warns for an organisation a stretch left out as a source that it still counts as a
    party (`exclusions.OrganisationExclusion`), which the region records as asked
    (`RegionResult.asked_exclusions`): a definite part's one, the first `max_candidates`
    of a candidates part's (`exclusions.shown_specs`), the setting's when None. Where no data
    comes from that organisation, the warning replaces the one that says so. An answer's
    sentence states it too, by a `measure_not_applied` departure. The request's name corrections
    replace the region's when it has any."""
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
    # A stretch the part already reports as not applied does not get an organisation warning.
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
    asked = tuple(read for exclusion in stated if (read := exclusion.asked(specs, scope=scope)))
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
        asked_exclusions=asked or region.asked_exclusions,
        restatement=restatement,
        members_in_words=request.members_in_words or region.members_in_words,
        parsed_form=restatement,
        name_corrections=request.name_corrections or region.name_corrections,
    )


def _posted_name(coded: CodedQualifier) -> str:
    """A posted code as a warning names it: by its name alone where the question does not
    write the number, else "110 (education)"."""
    posted = coded.posted
    if posted is None or posted.shown:
        return coded.shown
    return f"{coded.phrase} ({posted.label})"


def _posted_within(part: InterpretedPart, region: RegionResult) -> dict[str, Warning]:
    """Each posted code of `part` that `region` does not bind though it binds one within it or
    around it that the part posts too, by its phrase, with the warning that says which of the two
    the answer shows: 111 beside 110."""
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
    """The phrases of `part` its answer, `region`, leaves unapplied: each coded qualifier
    and bind phrase, and on an answer with Specs each of its `measure_qualifiers`, that the
    region did not admit (`RegionResult.admitted_qualifier_phrases`), compared stripped and
    case-folded. A narrowing word is applied when every Spec binds a value or party it
    names (`dropped_phrases.binds_value_named`): "concessional" on a part that binds IDS
    Concessional. A phrase that asks for givers (`InterpretedPart.giver_phrases`) is unapplied
    on an answer whose data has sides and lists none of them, and one for all of them
    (`role_sets.asks_for_all`) on an answer that binds some alone, since the total over them
    meets it. A sector's name the part leaves unread (`InterpretedPart.unread_sectors`) is
    unapplied on an answer with a flow or a debt (`_has_sectors`). An answer whose data has no side notes the word
    (`result.with_dropped_open_roles`), so a word for givers alone ("donor",
    `role_sets.names_givers`) is applied wherever the part lists that side."""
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
    """Whether `spec` measures money that goes to a purpose, a flow or a debt: "disbursements"
    for "health", and no GDP."""
    shape = spec.definition.identity.shape
    return getattr(shape, "population_type", None) in ("FinancialFlow", "FinancialObligation")


def _binds_some_givers(spec: Spec) -> bool:
    """Whether `spec` binds its giving side to places other than the whole of it."""
    sides = {role_key_axis(role) for role in spec.definition.identity.entities}
    return "origin" in sides and "origin" not in dict(whole_sides_of(spec))


def answered_provenance(region: RegionResult) -> str | None:
    """The declared dataset a leg's answer binds: the one every Spec's identity binds as
    its source, else the one a no-data run settled on (`RegionResult.settled_dataset`),
    else none.

    The one opt-in table electing a shape names is bound but was not asked for, so naming
    it makes a reposted part read only that table. With no `specs`, use the region's
    `settled_dataset` even if there is no flagged match.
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
    """The source mentions a leg's restatement includes: those its part posted, each with
    the reference it resolved to (`SourceScope.mentions`, `SourceRefusal.mentions`), else,
    for a part that names no source, the dataset its answer binds (`answered`, from
    `answered_provenance`) as one included mention, so posting the restatement mints the
    same `spec_id`."""
    if scope is not None:
        return list(scope.mentions)
    return [SourceMention(ref=answered)] if answered is not None else []
