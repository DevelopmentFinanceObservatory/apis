"""Read the parsed door's structured part fields into the inputs the raw-text door builds.

A parsed part may post its times as `ParsedPart.dates`, its unit as `ParsedPart.unit`, the
form of its measure as `ParsedPart.quantity`, phrases acting on its measure as
`ParsedPart.qualifiers`, the dimensions it splits by as `ParsedPart.breakdowns`, the CRS
purpose codes it names as `ParsedPart.purpose_codes`, and places it leaves out as
`ParsedEntity.excluded`. Each reads
here, without a model call, into what the raw-text door hands the fan-out for the same
reading: extracted dates, a typed unit phrase, a quantity read's output, coded qualifiers
and dropped phrases, the part's entities, and the stretches its negated qualifiers and
excluded places leave out of the query (`parsed_exclusions`). `parsed.interpret_parts` and
`parsed.handle` wire them in.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Collection, Iterator, Sequence
from typing import TYPE_CHECKING, NamedTuple

from pydantic import ValidationError

from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.request import (
    PARSED_MAX_PART_ENTITIES,
    ParsedDate,
    ParsedEntity,
    ParsedPart,
    ParsedUnit,
    SourceMention,
)
from dfo_apis.search.reading.matches.exclusion_admission import (
    ExcludedItem,
    Exclusion,
    ExclusionRead,
    admit_exclusions,
)
from dfo_apis.search.reading.matches.qualifier_lookup import normalize
from dfo_apis.search.reading.matches.qualifier_match import (
    CodedQualifier,
    QualifierMatch,
    QualifierSpan,
    is_coded_only_phrase,
    label_runs,
)
from dfo_apis.search.reading.matches.source_scan import scan_sources
from dfo_apis.search.reading.matches.stated_scope import negation_start
from dfo_apis.search.reading.words.extracted_date import ExtractedDate
from dfo_apis.search.reading.words.function_words import (
    DATA_WORDS,
    FUNCTION_WORDS,
    NEGATION_CUE,
    NEGATORS,
)
from dfo_apis.search.reading.words.role_sets import asks_for_givers, giver_word
from dfo_apis.search.reading.words.role_text import (
    breakdown_axis,
    parsed_role_query,
)
from dfo_apis.search.reading.words.time_bind import parse_time_text
from dfo_apis.search.reading.words.unit_lexicon import PRICE_BASIS_PHRASES
from dfo_apis.search.reading.words.unit_text import (
    currencies_named,
    local_currency_named,
    names_unit_request,
    unit_members,
)
from dfo_apis.search.reading.words.word_runs import (
    folded_words,
    holds_run,
    run_starts,
)
from dfo_apis.search.scope.sources import (
    match_source_words,
    normalise_source_text,
    source_dictionary,
)
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from dfo_data_tools.indexes.code_index.model.types import MeasureIndex
from dfo_data_tools.indexes.entity_resolution.pack.pack import organisations_named
from dfo_data_tools.platform.vocabulary.roles import RoleAxis, role_axis_for_text
from dfo_data_tools.platform.vocabulary.whole_sets import class_noun_axis
from search.engine.entry.exclusions import (
    OrganisationExclusion,
    judged_exclusions,
    organisation_exclusions,
)
from search.engine.region.state import PartExclusions, qualifier_dropped_warning

if TYPE_CHECKING:
    from search.engine.entry.question_words import QuestionWords


def extracted_dates(dates: Sequence[ParsedDate], *, current_year: int) -> list[ExtractedDate]:
    """`dates` as the raw-text door's extraction gives them, which `dates_to_request` reads.

    A recent span reads as the time text "last N years" reads (`time_bind.parse_time_text`),
    a closed range ending at `current_year` that trails its count of years."""
    out: list[ExtractedDate] = []
    for date in dates:
        match date.kind:
            case "point":
                year = str(date.start)
                out.append(ExtractedDate(kind="point", start=year, end=year))
            case "range":
                out.append(
                    ExtractedDate(
                        kind="range",
                        start=None if date.start is None else str(date.start),
                        end=None if date.end is None else str(date.end),
                    )
                )
            case "latest":
                out.append(ExtractedDate(kind="latest"))
            case "recent":
                recent, _ = parse_time_text(f"last {date.years} years", current_year=current_year)
                out.extend(recent)
    return out


def part_dates(part: ParsedPart, *, current_year: int) -> list[ExtractedDate]:
    """The dates `part` posts, else those of its time text."""
    if part.dates:
        return extracted_dates(part.dates, current_year=current_year)
    return parse_time_text(part.time_text or "", current_year=current_year)[0]


def with_local_currency(words: QuestionWords, parts: Sequence[ParsedPart]) -> Sequence[ParsedPart]:
    """`parts`, each in its places' own currency where the question asks for that and the
    reading gives no part a currency (`unit_text.local_currency_named`). A part with no currency
    answers in the default one, and nothing says that the question named another. The price basis
    is the reading's, else the one that the question names. A local currency that the measure is
    held in ("debt denominated in local currency") is not the one it is shown in."""
    named, prices = local_currency_named(words.query)
    held = [mention.held for mention in words.currencies if "local" in mention.codes]
    if not named or (held and all(held)) or any(p.unit and p.unit.currency for p in parts):
        return parts
    units = [part.unit or ParsedUnit(currency="local") for part in parts]
    return [
        part.model_copy(
            update={
                "unit": unit.model_copy(
                    update={"currency": "local", "prices": unit.prices or prices}
                )
            }
        )
        for part, unit in zip(parts, units, strict=True)
    ]


_CONSTANT_PRICES = [name for name, prices in PRICE_BASIS_PHRASES.items() if prices == "constant"]


def with_price_basis(part: ParsedPart) -> ParsedPart:
    """`part`, a reader's, without a unit that says again what its measure says. "Real GDP" and
    "inflation-adjusted spending" name a series published in constant prices, and a unit would convert it to the tables'
    base year (`base_year.declared_base_year`). A unit naming a currency or a base year is a
    request of its own, and so are constant prices that the measure does not name: "aid in constant
    prices"."""
    unit = part.unit
    if unit is None or (unit.prices, unit.currency, unit.base_year) != ("constant", None, None):
        return part
    measure = f" {' '.join(folded_words(part.variable_text)).replace('-', ' ')} "
    if not any(f" {name} " in measure for name in _CONSTANT_PRICES):
        return part
    return part.model_copy(update={"unit": None})


def scope_text(part: ParsedPart) -> str:
    """`part`'s measure with its qualifiers before it, as a query writes "total aid": the
    words a part of a request of several states its scope in
    (`stated_scope.part_scope_intakes`)."""
    return " ".join([*part.qualifiers, part.variable_text])


def without_excluded(part: ParsedPart) -> tuple[ParsedPart, list[Warning]]:
    """`part` without the entities it leaves out (`ParsedEntity.excluded`), and one
    `query_qualifier_dropped` warning naming each, since no answer subtracts a place. A
    request with a query discloses them as stretches instead (`parsed_exclusions`)."""
    entities = part.entities or []
    excluded = [entity for entity in entities if entity.excluded]
    if not excluded:
        return part, []
    kept = [entity for entity in entities if not entity.excluded]
    warnings = [qualifier_dropped_warning(f"except {entity.text}") for entity in excluded]
    return part.model_copy(update={"entities": kept or None}), warnings


def negated_words(phrase: str) -> str | None:
    """The words a qualifier leaves out when it opens with a negation cue
    (`function_words.NEGATION_CUE`), as the parser posts an exclusion filter: "humanitarian
    aid" in "excluding humanitarian aid", "including grants" in "not including grants",
    whose function words judge nothing (`state.exclusion_requirements`). None for a
    qualifier that opens with no cue, which acts on its measure as written."""
    phrase = phrase.strip()
    cue = NEGATION_CUE.match(phrase)
    return None if cue is None else phrase[cue.end() :].strip(" ,;:")


_ASKED_ABOUT = (*NEGATORS, "without")
"""The cues after which a question can be about the thing negated."""


def measure_left_out(words: QuestionWords, measure: str, qualifiers: Sequence[str]) -> bool:
    """Whether the question writes `measure` only straight after a cue that leaves it out
    (`QuestionWords.left_out_by`), so a part that measures it asks for what the question does
    not want: "humanitarian aid" of "everything but humanitarian aid to Kenya". The words of its
    `qualifiers` may stand between. "No aid", "not net ODA" and "countries without aid" ask
    about what they negate (`_ASKED_ABOUT`). A reader that posts the exclusion as more words than the measure
    read the two apart: "debt", "excluding debt relief"."""
    measured = folded_words(measure)
    negated = [folded_words(negated_words(phrase) or "") for phrase in qualifiers]
    if any(len(phrase) > len(measured) and holds_run(phrase, measured) for phrase in negated):
        return False
    beside = FUNCTION_WORDS.union(*map(folded_words, qualifiers))

    def led(start: int) -> bool:
        cue = words.left_out_by(start)
        if cue is None or cue[0].casefold() in _ASKED_ABOUT:
            return False
        return beside.issuperset(folded_words(words.query[cue.end() : start]))

    starts = run_starts(folded_words(words.query), measured)
    return bool(starts) and all(led(words.tokens[at].start) for at in starts)


# "Provider", the word `/v2` has for every giver but a creditor, names a provider of care in health.
_PROVIDER_WORDS = "provider or donor"


def parsed_bind_query(part: ParsedPart) -> str:
    """What the bind reads in place of a query for a part posted without one, or one of several:
    its role query (`role_text.parsed_role_query`) and "by" with the word for each side it opens,
    so "health spending" by "donor" elects a table with donors as the question does. "Provider"
    reads with "donor" (`_PROVIDER_WORDS`). "Origin" and "destination" are no words of a
    question. A phrase for the givers ("from all donors") adds nothing, since a restatement can
    hold one its question's part was bound without (`interpreted._restated_givers`)."""
    sides = [
        f"by {_PROVIDER_WORDS if giver_word(role) == 'provider' else role}"
        for role in part.open_roles or ()
        if giver_word(role) is not None
        or (role != "destination" and class_noun_axis(role) == "destination")
    ]
    return " ".join([parsed_role_query(part), *sides])


def _labelled_measure(
    measure: str, phrase: str, *, query: str, runs: Sequence[tuple[int, int]]
) -> str | None:
    """The words of the run of `query` one code, measure or party label names
    (`qualifier_match.label_runs`) that contain both `measure` and the negated qualifier
    `phrase`, which exclusion admission leaves unblanked as words of the label: "official
    development assistance excluding debt relief" (DAC2a aid type 250) for the measure
    "official development assistance" and "excluding debt relief". None where no run contains
    both."""
    measure_words, phrase_words = folded_words(measure), folded_words(phrase)
    for start, end in runs:
        words = folded_words(query[start:end])
        if holds_run(words, measure_words) and holds_run(words, phrase_words):
            return query[start:end]
    return None


class _WrittenAt(NamedTuple):
    """Where a query first writes a name, and where the negation cue before it begins, `start`
    itself where none is in reach (`stated_scope.negation_start`)."""

    cue: int
    start: int
    end: int


def _written_at(name: str, *, query: str) -> _WrittenAt | None:
    found = re.search(rf"(?<!\w){re.escape(name)}(?!\w)", query, re.IGNORECASE)
    if found is None:
        return None
    return _WrittenAt(negation_start(query, found.start()), found.start(), found.end())


def _entity_exclusions(texts: Sequence[str], *, query: str) -> list[Exclusion]:
    """One exclusion per negation cue before the entities `query` leaves out, by their
    `texts`: its phrase runs from the cue before an entity's first occurrence
    (`stated_scope.negation_start`) to the end of the last entity it leads, so "except Ghana
    and Togo" leaves out both. An entity the query writes with no cue before it is a phrase by
    itself, and one it does not write is a phrase admission keeps unblanked and discloses. Each item is an organisation
    where the entity pack stores the entity's name as one (`pack.organisations_named`),
    which the source scope can leave out, else other. It is a publisher alone where the phrase
    asks for data ("excluding data from the World Bank")."""
    phrases: dict[int, tuple[int, list[ExcludedItem]]] = {}
    unplaced: list[Exclusion] = []
    for text in texts:
        at = _written_at(text, query=query)
        before = query[at.cue : at.start] if at else ""
        item = ExcludedItem(
            span=text,
            text=text,
            kind="organisation" if organisations_named(text) else "other",
            publisher=not DATA_WORDS.isdisjoint(folded_words(before)),
        )
        if at is None:
            unplaced.append(Exclusion(phrase=text, items=[item]))
            continue
        end, items = phrases.get(at.cue, (at.end, []))
        phrases[at.cue] = (max(end, at.end), [*items, item])
    return [
        *(
            Exclusion(phrase=query[start:end], items=items)
            for start, (end, items) in phrases.items()
        ),
        *unplaced,
    ]


@dataclasses.dataclass(frozen=True, slots=True)
class ParsedExclusions:
    """What a parsed request's query leaves out, read as the raw-text door reads it
    (`parsed_exclusions`). `text` is the query with each admitted stretch blanked, which
    the fan-out and the stated scope read in place of the query. Each list runs parallel to
    the parts: `per_part` the stretches each part discloses and the requirements judging
    its answers on them, `organisations` the stretches leaving out an organisation by its
    bare name that qualify it (`exclusions.OrganisationExclusion`), `sources` the
    excluding source mentions the stretches give it (`source_scan.scan_sources`), and
    `measures` its measure's words where a negated qualifier is part of a label the query
    writes with them (`_labelled_measure`), else None. `parties` are the organisations each part
    posts as an excluded source that the query leaves out by their bare name, which its
    restatement states as excluded entities (`with_excluded_parties`). `negated` are the negated
    qualifiers the read took, normalised (`qualifier_lookup.normalize`)."""

    text: str
    per_part: list[PartExclusions]
    organisations: list[tuple[OrganisationExclusion, ...]]
    sources: list[tuple[SourceMention, ...]]
    measures: list[str | None]
    parties: list[tuple[str, ...]]
    negated: frozenset[str] = frozenset()


def part_words(part: ParsedPart) -> str:
    """`part` written as one query: its measure, then its qualifiers, then
    "except" before each entity it leaves out, so a label the measure writes with a negated
    qualifier ("official development assistance excluding debt relief") stays one run."""
    excluded = [f"except {entity.text}" for entity in part.entities or () if entity.excluded]
    return " ".join([part.variable_text, *part.qualifiers, *excluded])


def _own_exclusions(parts: Sequence[ParsedPart]) -> ParsedExclusions:
    """What each of `parts` leaves out, read with no query: each part alone, as
    `parsed_exclusions` reads a query of the part's words (`part_words`). Every stretch
    a part's negated qualifiers and excluded entities name qualifies that part, so a
    resubmit of a restatement reads what the reader's request read. `text` is empty, since
    there is no query to blank."""
    readings = [
        parsed_exclusions([part], query=words)
        if (words := part_words(part)).strip()
        else _no_exclusions("", 1)
        for part in parts
    ]
    return ParsedExclusions(
        text="",
        per_part=[reading.per_part[0] for reading in readings],
        organisations=[reading.organisations[0] for reading in readings],
        sources=[reading.sources[0] for reading in readings],
        measures=[reading.measures[0] for reading in readings],
        parties=[reading.parties[0] for reading in readings],
        negated=frozenset().union(*(reading.negated for reading in readings)),
    )


def _no_exclusions(query: str, count: int) -> ParsedExclusions:
    """A reading of `count` parts that leaves nothing out of `query`."""
    return ParsedExclusions(
        text=query,
        per_part=[PartExclusions() for _ in range(count)],
        organisations=[() for _ in range(count)],
        sources=[() for _ in range(count)],
        measures=[None] * count,
        parties=[()] * count,
    )


def parsed_exclusions(parts: Sequence[ParsedPart], *, query: str) -> ParsedExclusions:
    """Read what `query` leaves out from `parts`.

    The parts' negated qualifiers (`negated_words`) and excluded entities
    (`_entity_exclusions`) are the exclusions of one `ExclusionRead`, which
    `admit_exclusions` admits and blanks in `query` unchanged. The source scan of the blanked
    text (`source_scan.scan_sources`, over the parts' measures and kept entities) attaches
    each stretch to the parts it qualifies and gives the sources it leaves out.
    `exclusions.judged_exclusions` and `exclusions.organisation_exclusions` read the rest.
    A negated qualifier whose words a label of the query contains together with its part's
    measure is no exclusion: it joins the measure (`_labelled_measure`). With no query,
    each part is read alone against its words (`_own_exclusions`)."""
    count = len(parts)
    if not query.strip():
        return _own_exclusions(parts)
    measures: list[str | None] = [None] * count
    named: list[list[tuple[str, str]]] = [[] for _ in parts]
    runs: Sequence[tuple[int, int]] | None = None
    exclusions: dict[str, Exclusion] = {}
    negated: set[str] = set()
    for i, part in enumerate(parts):
        for phrase in part.qualifiers:
            if (words := negated_words(phrase)) is None:
                continue
            if runs is None:
                runs = label_runs(query, get_index(), get_measure_index())
            if labelled := _labelled_measure(part.variable_text, phrase, query=query, runs=runs):
                measures[i] = labelled
            else:
                items = [ExcludedItem(span=words, text=words, kind="other", publisher=False)]
                exclusions.setdefault(
                    normalize(phrase), Exclusion(phrase=phrase.strip(), items=items)
                )
            negated.add(normalize(phrase))
        excluded = [entity.text for entity in part.entities or () if entity.excluded]
        # An organisation read as a source left out is a party too where a cue leads to its name.
        # With none in reach, as in "excluding data from the World Bank", it is a source alone.
        posted = dict.fromkeys(m.text for m in part.sources if m.polarity == "exclude" and m.text)
        sources = [
            name
            for name in posted
            if name not in excluded
            and organisations_named(name)
            and (at := _written_at(name, query=query)) is not None
            and at.cue < at.start
        ]
        for exclusion in _entity_exclusions([*excluded, *sources], query=query):
            exclusions.setdefault(normalize(exclusion.phrase), exclusion)
            named[i] += [
                (normalize(exclusion.phrase), item.text)
                for item in exclusion.items
                if item.text in sources and not item.publisher
            ]
    if not exclusions:
        return dataclasses.replace(
            _no_exclusions(query, count), measures=measures, negated=frozenset(negated)
        )
    dictionary = source_dictionary(current_catalogue())
    reading = admit_exclusions(
        query, ExclusionRead(exclusions=list(exclusions.values())), sources=dictionary
    )
    variables = [
        measure or part.variable_text.strip() for measure, part in zip(measures, parts, strict=True)
    ]
    scan = scan_sources(
        reading.text,
        dictionary=dictionary,
        measures=variables,
        entity_spans=[
            entity.text for part in parts for entity in part.entities or () if not entity.excluded
        ],
        index=get_index(),
        left_out=reading.left_out,
    )
    admitted = {normalize(stretch.phrase) for stretch in reading.left_out if stretch.at}
    judged = judged_exclusions(reading.left_out, scan, variables=variables)
    organisations = organisation_exclusions(reading.left_out, scan.stretch_targets)
    return ParsedExclusions(
        text=reading.text,
        per_part=judged.per_part,
        organisations=[
            tuple(exclusion for exclusion in organisations if i in exclusion.targets)
            for i in range(count)
        ],
        sources=[
            tuple(mention for mention in mentions if mention.polarity == "exclude")
            for mentions in scan.per_measure
        ],
        measures=measures,
        parties=[tuple(text for phrase, text in names if phrase in admitted) for names in named],
        negated=frozenset(negated),
    )


def with_excluded_parties(part: ParsedPart, names: Sequence[str]) -> ParsedPart:
    """`part` with each organisation of `names` as an entity it leaves out, up to the door's cap.
    A post with no query has no words that say an excluded source is a party to the money too, so
    the restatement states it (`ParsedExclusions.parties`)."""
    entities = part.entities or []
    posted = {entity.text for entity in entities}
    added = [ParsedEntity(text=name, excluded=True) for name in names if name not in posted]
    if not added:
        return part
    return part.model_copy(
        update={"entities": [*entities, *added][: max(PARSED_MAX_PART_ENTITIES, len(entities))]}
    )


def with_excluded_sources(part: ParsedPart, mentions: Sequence[SourceMention]) -> ParsedPart:
    """`part` with each of `mentions` it does not already post, by its normalised words and
    polarity (`sources.normalise_source_text`), after those it has."""
    posted = {(normalise_source_text(m.text or ""), m.polarity) for m in part.sources}
    added = [m for m in mentions if (normalise_source_text(m.text or ""), m.polarity) not in posted]
    if not added:
        return part
    return part.model_copy(update={"sources": [*part.sources, *added]})


def with_currency_qualifier(
    words: QuestionWords, part: ParsedPart, *, unclaimed: Sequence[str]
) -> ParsedPart:
    """`part` with its posted currency read from the question's words, as the raw-text door
    splits a dropped phrase (`unit_text.split_unit_phrases`). The currency's words are
    among the stretches no field claims (`unclaimed`, `interpreted.Reading.unclaimed`).
    Where the one stretch that names the currency also says what the unit grammar cannot
    ("denominated in US dollars"), the stretch qualifies the measure: it joins the
    qualifiers, which the bind reads as a slot value, and the currency leaves the unit.
    A stretch that is only a unit phrase ("in US dollars"), a currency no stretch or
    several stretches name, or one the answer is shown in ("in Saudi Arabian riyals", also where a
    place holds a word of it), leaves `part` as posted."""
    unit = part.unit
    if unit is None or unit.currency is None or unit.currency == "local":
        return part
    if any(mention.unit and unit.currency in mention.codes for mention in words.currencies):
        return part
    naming = [stretch for stretch in unclaimed if unit.currency in currencies_named(stretch)]
    if len(naming) != 1 or names_unit_request(naming[0]):
        return part
    rest = unit.model_copy(update={"currency": None})
    return part.model_copy(
        update={
            "unit": rest if rest.model_dump(exclude_none=True) else None,
            "qualifiers": [*part.qualifiers, naming[0]],
        }
    )


def with_unit_qualifiers(part: ParsedPart, *, current_year: int) -> ParsedPart:
    """`part` with each qualifier that states only its unit, or its unit and its time, read as
    those: "latest year, in euros" on a part that asks for the latest year asks for euros. Such
    a qualifier leaves the list, and its unit joins the posted one. One with any other words, a
    time the part does not post, or a unit at odds with the posted one stays, and so does
    "current" alone, which says when and no price basis."""
    if part.unit_text is not None:
        return part
    dates = part_dates(part, current_year=current_year)
    unit, kept = part.unit, []
    for phrase in part.qualifiers:
        joined = _unit_stated(phrase, unit, dates=dates, current_year=current_year)
        if joined is None:
            kept.append(phrase)
        else:
            unit = joined
    if len(kept) == len(part.qualifiers):
        return part
    return part.model_copy(update={"unit": unit, "qualifiers": kept})


def _unit_stated(
    phrase: str, unit: ParsedUnit | None, *, dates: Sequence[ExtractedDate], current_year: int
) -> ParsedUnit | None:
    """`unit` with the members `phrase` states, None where the phrase is more than a unit and
    `dates`, or states another value of a member `unit` has."""
    posted = {} if unit is None else unit.model_dump(exclude_none=True)
    stated: dict[str, object] = {}
    for piece in filter(None, map(str.strip, phrase.split(","))):
        if piece.casefold() == "current" or (members := unit_members(piece)) is None:
            if not dates or parse_time_text(piece, current_year=current_year)[0] != list(dates):
                return None
            continue
        for name, value in dataclasses.asdict(members).items():
            if value is None:
                continue
            if posted.get(name, value) != value or stated.get(name, value) != value:
                return None
            stated[name] = value
    if not stated:
        return None
    try:
        return ParsedUnit.model_validate({**posted, **stated})
    except ValidationError:
        return None


def with_known_sources(part: ParsedPart) -> ParsedPart:
    """`part` with each included source mention whose words name no admitted source
    (`sources.match_source_words`) as a qualifier. A reader's mention is soft, as the
    raw-text door's scan is: words that name no source are no mention, and the part warns
    for them as a dropped phrase in place of refusing `source_not_resolved`."""
    dictionary = source_dictionary(current_catalogue())
    kept: list[SourceMention] = []
    unmatched: list[str] = []
    for mention in part.sources:
        if (
            mention.polarity == "include"
            and mention.ref is None
            and mention.text
            and not match_source_words(dictionary, mention.text)
        ):
            unmatched.append(mention.text)
        else:
            kept.append(mention)
    qualifiers = [*part.qualifiers, *unmatched]
    return part.model_copy(update={"sources": kept, "qualifiers": qualifiers})


@dataclasses.dataclass(frozen=True, slots=True)
class QualifierReading:
    """A part's posted qualifiers, read as the raw-text door reads its dropped phrases:
    `coded`, the phrases the code index reads as codes alone (`is_coded_only_phrase`),
    which ride beside the variable; `dropped`, every other phrase, which the bind reads;
    `open_axes`, the flow axes a breakdown phrase among them asks one value per member of
    (`role_text.breakdown_axis`), and `axis_phrases` those phrases; and `negated`, the phrases that open with a negation cue
    (`negated_words`), which leave out what they name and so neither narrow the measure
    nor reach the bind (`parsed_exclusions`); and `givers`, the phrases that ask for donors or
    creditors ("of every donor", `role_sets.asks_for_givers`) and open no axis, which a part's
    restatement states for a series that marks none
    (`interpreted.InterpretedPart.giving_role`). Each leaves `dropped`, as does each phrase an
    operation states (`operations.read_operations`)."""

    coded: tuple[CodedQualifier, ...] = ()
    dropped: tuple[str, ...] = ()
    open_axes: frozenset[RoleAxis] = frozenset()
    axis_phrases: tuple[str, ...] = ()
    negated: tuple[str, ...] = ()
    givers: tuple[str, ...] = ()


# The code system a posted purpose code (`ParsedPart.purpose_codes`) reads in, and the
# words a code it does not contain is reported under.
PURPOSE_SYSTEM = "crsPurpose"
PURPOSE_PHRASE = "purpose code"


# What follows a number that is an amount: "120 million", "151%".
SCALE = re.compile(
    r"[\s-]*(?:%|(?:hundred|thousand|million|billion|trillion|percent|per cent|[kmb]|[mbt]n)s?\b)",
    re.IGNORECASE,
)


def code_numbers(query: str, code: str, index: CodeIndex) -> Iterator[tuple[int, int]]:
    """The character range of each place where `query` writes the purpose `code` as a number,
    alone or in a list ("15110,15120"). A number within a longer one ("1,120", "1998") and an
    amount ("120 million") write no code."""
    for run in re.finditer(r"\d+(?:[.,]\d+)*", query):
        listed = run[0].split(",")
        if code not in listed or SCALE.match(query, run.end()):
            continue
        thousands = re.fullmatch(r"\d{1,3}(?:,\d{3})+", run[0])
        if not thousands or all(index.code_by_code(PURPOSE_SYSTEM, n) for n in listed):
            start = run.start() + sum(len(n) + 1 for n in listed[: listed.index(code)])
            yield start, start + len(code)


def writes_code(query: str, code: str, index: CodeIndex) -> bool:
    """Whether `query` writes the purpose `code` as a number (`code_numbers`)."""
    return any(True for _ in code_numbers(query, code, index))


def purpose_qualifier(
    code: str, index: CodeIndex, *, query: str = "", compared: bool = False
) -> CodedQualifier | None:
    """`code`, a posted purpose code, as the coded qualifier the raw-text door reads from
    "purpose code <code>": the `crsPurpose` row whose code is `code`, matched by its code.
    The phrase is the code itself, the text the bind admits when it binds the row, so an
    applied code does not warn. The answer names it by its label where `query` does not write
    the number (`writes_code`). `compared` says that `query` compares it with another sector.
    None when crsPurpose lacks such a code."""
    row = index.code_by_code(PURPOSE_SYSTEM, code)
    if row is None:
        return None
    shown = row.label if query and not writes_code(query, code, index) else None
    span = QualifierSpan(matched_text=code, start=0, end=len(code), rows=(row,))
    match = QualifierMatch(
        code_system=PURPOSE_SYSTEM,
        code_dcid=row.dcid,
        label=row.label,
        source="code",
        matched_text=code,
        posted=True,
        shown=shown,
        compared=compared,
    )
    return CodedQualifier(phrase=code, spans=(span,), matches=(match,))


def qualifier_phrases(part: ParsedPart) -> list[str]:
    """`part`'s qualifiers, then each of its breakdowns as the phrase 'by <breakdown>',
    which the raw-text door's extraction leaves among its dropped phrases."""
    return [*part.qualifiers, *(f"by {breakdown}" for breakdown in part.breakdowns)]


def read_qualifiers(
    part: ParsedPart,
    *,
    query: str,
    index: CodeIndex,
    measure_index: MeasureIndex,
    consumed: Collection[str] = (),
    compared: bool = False,
) -> QualifierReading:
    """Read `part`'s qualifiers and breakdowns (`qualifier_phrases`).

    A phrase an operation states in any case (`consumed`, `operations.read_operations`) is
    that operation's wording and none of these. A breakdown phrase opens its axis where no
    entity of the part binds that side through role text, as `open_roles` may not. A
    negated phrase is none of these (`QualifierReading.negated`), nor is one that asks for
    givers (`QualifierReading.givers`). Each posted purpose code
    reads as its `crsPurpose` code (`purpose_qualifier`), shown by its name where `query` does not
    write it and marked `compared` where `query` compares the part's sectors, and one crsPurpose lacks as the dropped phrase "purpose code <number>", which
    warns."""
    bound = {role_axis_for_text(entity.role_text) for entity in part.entities or ()}
    coded: list[CodedQualifier] = []
    dropped: list[str] = []
    stated = {normalize(phrase) for phrase in consumed}
    axes: set[RoleAxis] = set()
    axis_phrases: list[str] = []
    negated: list[str] = []
    givers: list[str] = []
    for phrase in qualifier_phrases(part):
        if normalize(phrase) in stated:
            continue
        if negated_words(phrase) is not None:
            negated.append(phrase)
        elif (matched := is_coded_only_phrase(phrase, index, measure_index)) is not None:
            spans, matches = matched
            coded.append(CodedQualifier(phrase=phrase, spans=spans, matches=matches))
        elif (axis := breakdown_axis(phrase, query=query)) is not None and axis not in bound:
            axes.add(axis)
            axis_phrases.append(phrase)
        elif "origin" not in bound and asks_for_givers(phrase):
            givers.append(phrase)
        else:
            dropped.append(phrase)
    for code in dict.fromkeys(part.purpose_codes):
        if (
            qualifier := purpose_qualifier(code, index, query=query, compared=compared)
        ) is not None:
            coded.append(qualifier)
        else:
            dropped.append(f"{PURPOSE_PHRASE} {code}")
    return QualifierReading(
        coded=tuple(coded),
        dropped=tuple(dropped),
        open_axes=frozenset(axes),
        axis_phrases=tuple(axis_phrases),
        negated=tuple(negated),
        givers=tuple(givers),
    )
