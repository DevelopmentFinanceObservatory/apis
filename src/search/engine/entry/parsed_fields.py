"""Read the parsed door's structured part fields, without a model call, into what the raw-text door
hands the fan-out for the same reading.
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
    """A recent span reads as "last N years" does."""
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
    if part.dates:
        return extracted_dates(part.dates, current_year=current_year)
    return parse_time_text(part.time_text or "", current_year=current_year)[0]


def with_local_currency(words: QuestionWords, parts: Sequence[ParsedPart]) -> Sequence[ParsedPart]:
    """`parts` in their places' currencies where the question asks for that and no part has one,
    since a part with none answers in the default and nothing says another was named.
    """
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
    """Drop a reader's unit that only repeats its measure: "real GDP" names a series in constant
    prices, and a unit would convert it to the tables' base year.
    """
    unit = part.unit
    if unit is None or (unit.prices, unit.currency, unit.base_year) != ("constant", None, None):
        return part
    measure = f" {' '.join(folded_words(part.variable_text)).replace('-', ' ')} "
    if not any(f" {name} " in measure for name in _CONSTANT_PRICES):
        return part
    return part.model_copy(update={"unit": None})


def scope_text(part: ParsedPart) -> str:
    return " ".join([*part.qualifiers, part.variable_text])


def without_excluded(part: ParsedPart) -> tuple[ParsedPart, list[Warning]]:
    """`part` without its excluded entities, each warned, since no answer subtracts a place."""
    entities = part.entities or []
    excluded = [entity for entity in entities if entity.excluded]
    if not excluded:
        return part, []
    kept = [entity for entity in entities if not entity.excluded]
    warnings = [qualifier_dropped_warning(f"except {entity.text}") for entity in excluded]
    return part.model_copy(update={"entities": kept or None}), warnings


def negated_words(phrase: str) -> str | None:
    """None for a qualifier that opens with no negation cue."""
    phrase = phrase.strip()
    cue = NEGATION_CUE.match(phrase)
    return None if cue is None else phrase[cue.end() :].strip(" ,;:")


_ASKED_ABOUT = (*NEGATORS, "without")


def measure_left_out(words: QuestionWords, measure: str, qualifiers: Sequence[str]) -> bool:
    """Whether the question writes `measure` only straight after a cue that leaves it out. "No aid"
    and "countries without aid" ask about what they negate.
    """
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


# `/v2` says "provider" for every giver but a creditor, and in health it names a provider of care.
_PROVIDER_WORDS = "provider or donor"


def parsed_bind_query(part: ParsedPart) -> str:
    """What the bind reads in place of a query. A phrase for the givers adds nothing, since a
    restatement can hold one its question's part was bound without.
    """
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
    """The words of one label run in `query` holding both `measure` and `phrase`, which admission
    leaves unblanked as part of the label.
    """
    measure_words, phrase_words = folded_words(measure), folded_words(phrase)
    for start, end in runs:
        words = folded_words(query[start:end])
        if holds_run(words, measure_words) and holds_run(words, phrase_words):
            return query[start:end]
    return None


class _WrittenAt(NamedTuple):
    cue: int
    start: int
    end: int


def _written_at(name: str, *, query: str) -> _WrittenAt | None:
    found = re.search(rf"(?<!\w){re.escape(name)}(?!\w)", query, re.IGNORECASE)
    if found is None:
        return None
    return _WrittenAt(negation_start(query, found.start()), found.start(), found.end())


def _entity_exclusions(texts: Sequence[str], *, query: str) -> list[Exclusion]:
    """One exclusion per negation cue, so "except Ghana and Togo" leaves out both. An organisation
    is a publisher alone where the phrase asks for data ("excluding data from the World Bank").
    """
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
    """What a parsed request's query leaves out. `text` is the query with each admitted stretch
    blanked, and the lists run parallel to the parts.
    """

    text: str
    per_part: list[PartExclusions]
    organisations: list[tuple[OrganisationExclusion, ...]]
    sources: list[tuple[SourceMention, ...]]
    measures: list[str | None]
    parties: list[tuple[str, ...]]
    negated: frozenset[str] = frozenset()


def part_words(part: ParsedPart) -> str:
    """ "except" goes before each entity left out, so a measure label with a negated qualifier stays
    one run.
    """
    excluded = [f"except {entity.text}" for entity in part.entities or () if entity.excluded]
    return " ".join([part.variable_text, *part.qualifiers, *excluded])


def _own_exclusions(parts: Sequence[ParsedPart]) -> ParsedExclusions:
    """With no query, each part's stretches qualify that part, so a resubmit of a restatement reads
    what the reader's request read.
    """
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
    return ParsedExclusions(
        text=query,
        per_part=[PartExclusions() for _ in range(count)],
        organisations=[() for _ in range(count)],
        sources=[() for _ in range(count)],
        measures=[None] * count,
        parties=[()] * count,
    )


def parsed_exclusions(parts: Sequence[ParsedPart], *, query: str) -> ParsedExclusions:
    """Read what `query` leaves out from `parts`. A negated qualifier that a label in the query
    writes together with the measure is no exclusion and joins the measure.
    """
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
        # An organisation left out as a source is a party too only where a cue leads to its name.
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
    """A post with no query has no words saying an excluded source is a party too, so the
    restatement states it.
    """
    entities = part.entities or []
    posted = {entity.text for entity in entities}
    added = [ParsedEntity(text=name, excluded=True) for name in names if name not in posted]
    if not added:
        return part
    return part.model_copy(
        update={"entities": [*entities, *added][: max(PARSED_MAX_PART_ENTITIES, len(entities))]}
    )


def with_excluded_sources(part: ParsedPart, mentions: Sequence[SourceMention]) -> ParsedPart:
    posted = {(normalise_source_text(m.text or ""), m.polarity) for m in part.sources}
    added = [m for m in mentions if (normalise_source_text(m.text or ""), m.polarity) not in posted]
    if not added:
        return part
    return part.model_copy(update={"sources": [*part.sources, *added]})


def with_currency_qualifier(
    words: QuestionWords, part: ParsedPart, *, unclaimed: Sequence[str]
) -> ParsedPart:
    """`part` with its posted currency read from the question's words. Where the stretch naming it
    says more than the unit grammar can ("denominated in US dollars"), it joins the qualifiers
    and leaves the unit.
    """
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
    """Read a qualifier that states only a unit, or unit and time, as those. "Current" alone stays,
    since it says when.
    """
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
    """None where the phrase is more than a unit and `dates`, or contradicts `unit`."""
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
    """A reader's source is soft: words naming no admitted source become a dropped phrase that
    warns, not `source_not_resolved`.
    """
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
    """A part's posted qualifiers, read as the raw-text door reads its dropped phrases. Each phrase
    read into another field leaves `dropped`.
    """

    coded: tuple[CodedQualifier, ...] = ()
    dropped: tuple[str, ...] = ()
    open_axes: frozenset[RoleAxis] = frozenset()
    axis_phrases: tuple[str, ...] = ()
    negated: tuple[str, ...] = ()
    givers: tuple[str, ...] = ()


# The code system of a posted purpose code, and the words an unknown code is reported under.
PURPOSE_SYSTEM = "crsPurpose"
PURPOSE_PHRASE = "purpose code"


# What follows a number that is an amount: "120 million", "151%".
SCALE = re.compile(
    r"[\s-]*(?:%|(?:hundred|thousand|million|billion|trillion|percent|per cent|[kmb]|[mbt]n)s?\b)",
    re.IGNORECASE,
)


def code_numbers(query: str, code: str, index: CodeIndex) -> Iterator[tuple[int, int]]:
    """A number within a longer one ("1,120") and an amount ("120 million") write no code."""
    for run in re.finditer(r"\d+(?:[.,]\d+)*", query):
        listed = run[0].split(",")
        if code not in listed or SCALE.match(query, run.end()):
            continue
        thousands = re.fullmatch(r"\d{1,3}(?:,\d{3})+", run[0])
        if not thousands or all(index.code_by_code(PURPOSE_SYSTEM, n) for n in listed):
            start = run.start() + sum(len(n) + 1 for n in listed[: listed.index(code)])
            yield start, start + len(code)


def writes_code(query: str, code: str, index: CodeIndex) -> bool:
    return any(True for _ in code_numbers(query, code, index))


def purpose_qualifier(
    code: str, index: CodeIndex, *, query: str = "", compared: bool = False
) -> CodedQualifier | None:
    """The posted purpose `code` as a coded qualifier, or None when crsPurpose lacks it. The phrase
    is the code itself, the text the bind admits, so an applied code does not warn.
    """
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
    """Read `part`'s qualifiers and breakdowns. A breakdown opens its axis only where no entity of
    the part binds that side through role text. An unknown purpose code becomes a dropped phrase,
    which warns.
    """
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
