"""Read the parsed door's structured part fields into the inputs the raw-text door builds.

A parsed part may post its times as `ParsedPart.dates`, its unit as `ParsedPart.unit`, the
form of its measure as `ParsedPart.quantity`, phrases acting on its measure as
`ParsedPart.qualifiers`, the dimensions it splits by as `ParsedPart.breakdowns`, and places
it leaves out as `ParsedEntity.excluded`. Each reads
here, without a model call, into what the raw-text door hands the fan-out for the same
reading: extracted dates, a typed unit phrase, a quantity read's output, coded qualifiers
and dropped phrases, the part's entities, and the stretches its negated qualifiers and
excluded places leave out of the query (`parsed_exclusions`). `parsed.interpret_parts` and
`parsed.handle` wire them in.
"""

from __future__ import annotations

import copy
import dataclasses
import re
from collections.abc import Sequence

from dfo_apis.search.binding.binders.base import Binder, QuantityRequest
from dfo_apis.search.models.doors.request import (
    Operation,
    ParsedDate,
    ParsedEntity,
    ParsedPart,
    ParsedQuantity,
    ParsedUnit,
    SourceMention,
)
from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.terms.grammar import GraphRef
from dfo_apis.search.reading.matches.exclusion_admission import (
    ExcludedItem,
    Exclusion,
    ExclusionRead,
    admit_exclusions,
)
from dfo_apis.search.reading.matches.qualifier_lookup import normalize
from dfo_apis.search.reading.matches.qualifier_match import (
    CodedQualifier,
    declared_measures_named,
    is_coded_only_phrase,
    label_runs,
)
from dfo_apis.search.reading.matches.quantity import SHARE_FORMS, QuantityOutput
from dfo_apis.search.reading.matches.source_scan import scan_sources
from dfo_apis.search.reading.matches.stated_scope import negation_start
from dfo_apis.search.reading.words.dates import (
    date_target_year,
    is_forecast_target,
    without_forecast_targets,
)
from dfo_apis.search.reading.words.extracted_date import ExtractedDate
from dfo_apis.search.reading.words.function_words import NEGATION_CUE
from dfo_apis.search.reading.words.role_text import (
    breakdown_axis,
    fold_word,
    party_nouns_axis,
)
from dfo_apis.search.reading.words.time_bind import parse_time_text
from dfo_apis.search.reading.words.unit_lexicon import AMBIGUOUS_ISO_CODES, CURRENCY_ALIASES
from dfo_apis.search.reading.words.unit_text import (
    currencies_named,
    names_unit_request,
    split_unit_phrases,
)
from dfo_apis.search.reading.words.word_runs import folded_words, holds_run
from dfo_apis.search.runtime.clients.llm_clients import SupportsLLM
from dfo_apis.search.scope.sources import (
    match_source_words,
    normalise_source_text,
    source_dictionary,
)
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from dfo_data_tools.indexes.code_index.model.types import MeasureIndex, MeasurePartitionLabel
from dfo_data_tools.indexes.entity_resolution.pack.pack import organisations_named
from dfo_data_tools.indexes.unit_words.currency_codes import ISO_4217_CODES
from dfo_data_tools.platform.vocabulary.roles import RoleAxis, role_axis_for_text
from search.engine.entry.exclusions import (
    OrganisationExclusion,
    judged_exclusions,
    organisation_exclusions,
)
from search.engine.region.state import PartExclusions, qualifier_dropped_warning

LOCAL_CURRENCY_PHRASE = "local currency"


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


def _currency_words(code: str) -> str:
    """The unit grammar's words for currency `code` alone: an ISO code that collides with no
    English word, else its first registered name, else the code as posted ("PPP"), which the
    grammar then cannot bind."""
    if code not in ISO_4217_CODES or code not in AMBIGUOUS_ISO_CODES:
        return code
    return next((alias for alias, named in CURRENCY_ALIASES.items() if named == code), code)


# Unit members the unit grammar cannot state that name a measure family rather than a
# currency: the raw-text door's variable keeps "PPP" ("GDP per capita PPP").
_MEASURE_UNIT_WORDS = frozenset({"ppp"})


@dataclasses.dataclass(frozen=True, slots=True)
class UnitReading:
    """A posted unit as the raw-text door reads a unit phrase (`unit_text`): `text` in the
    unit grammar, None when it claims no member, `measure_words` the members that join the
    measure's words, and `dropped` the members the answer cannot apply."""

    text: str | None
    measure_words: tuple[str, ...] = ()
    dropped: tuple[str, ...] = ()


def unit_text(unit: ParsedUnit) -> UnitReading:
    """`unit` as the raw-text door reads a unit phrase: the text its members bind as in the
    unit grammar (`unit_text.bind_unit_text`), and the members the grammar cannot state.

    Each member is written as a phrase (a currency, then "constant 2015 prices" or "current
    prices") and split as the raw-text door splits its dropped phrases
    (`unit_text.split_unit_phrases`). The text names each member it claims and nothing else,
    so completion fills the rest from the deployment's defaults as it fills an unnamed
    member of typed unit text; None when it claims none. A local currency is claimed
    without the split, since the grammar binds it only once the answer's roles are bound.
    A member left over that names a measure family ("PPP", `_MEASURE_UNIT_WORDS`) stays with
    the measure's words, as the raw-text door's variable keeps it (`extracted.peeled_variable`):
    "GDP per capita" in PPP reads as the measure "GDP per capita PPP". Any other member left
    over, such as a currency the registry lacks, is dropped, and its part warns
    `query_qualifier_dropped`."""
    phrases: list[str] = []
    if unit.currency is not None and unit.currency != "local":
        phrases.append(_currency_words(unit.currency))
    if unit.base_year is not None:
        phrases.append(f"constant {unit.base_year} prices")
    elif unit.prices is not None:
        phrases.append(f"{unit.prices} prices")
    claimed, rest = split_unit_phrases(phrases)
    local = [LOCAL_CURRENCY_PHRASE] if unit.currency == "local" else []
    return UnitReading(
        text=" ".join([*local, *([claimed] if claimed else [])]) or None,
        measure_words=tuple(word for word in rest if word.casefold() in _MEASURE_UNIT_WORDS),
        dropped=tuple(word for word in rest if word.casefold() not in _MEASURE_UNIT_WORDS),
    )


def with_price_basis(part: ParsedPart) -> ParsedPart:
    """`part`, a reader's, with a unit stating constant prices alone read as the price
    basis "real" names on the raw-text door: no unit, so no conversion to the tables' base
    year (`base_year.declared_base_year`), and "real" in the measure, where the bind reads
    it as the RealValue measure qualifier. A unit naming a currency or a base year, and a
    client's post, keep their unit request."""
    unit = part.unit
    if unit is None or (unit.prices, unit.currency, unit.base_year) != ("constant", None, None):
        return part
    words = part.variable_text.casefold().split()
    text = part.variable_text if "real" in words else f"real {part.variable_text}"
    return part.model_copy(update={"unit": None, "variable_text": text})


def measure_text(variable_text: str, unit_words: Sequence[str]) -> str:
    """`variable_text` followed by the `unit_words` its unit reads as measure words
    (`UnitReading.measure_words`)."""
    return " ".join([variable_text, *unit_words])


def sibling_share_operations(parts: Sequence[ParsedPart]) -> list[tuple[Operation, ...]]:
    """For each of `parts`, the `share_of` its posted share or rate asks for when no
    published series has that form and the base is another part over the same scope:
    "health aid" posted as a share of "total aid" beside a part "aid" with the qualifier
    "total", both about Kenya. Search computes no such share, so the operation spans the
    part's variable (`quantity.share_spans_variable`): the part binds as its plain amount,
    the posted form and base are set aside, and the answer says the share was not computed
    (`operation_not_applied`).

    A base naming a declared measure (`declared_measures_named`: "GDP", "GNI") is one
    published ratios divide by, so the published series wins and "debt to GDP" beside
    "GDP" asks for none. The base names a sibling by its measure, alone or with its
    qualifiers (`scope_text`), casefolded. The sibling must have the share's places,
    dates and sources (`_part_scope`), since a share of an amount about another place or
    year divides by nothing the share is about. A share whose base names no other part,
    as "% of GNI", asks for none and reads the published share."""
    return [
        (Operation(verb="share_of", phrase=part.variable_text),)
        if _shares_a_sibling(part, [other for j, other in enumerate(parts) if j != i])
        else ()
        for i, part in enumerate(parts)
    ]


def _shares_a_sibling(part: ParsedPart, others: Sequence[ParsedPart]) -> bool:
    quantity = part.quantity
    if quantity is None or quantity.base is None or quantity.form not in SHARE_FORMS:
        return False
    if declared_measures_named(quantity.base):
        return False
    base = _folded(quantity.base)
    return any(
        base in {_folded(other.variable_text), _folded(scope_text(other))}
        and _part_scope(other) == _part_scope(part)
        for other in others
    )


def scope_text(part: ParsedPart) -> str:
    """`part`'s measure with its qualifiers before it, as a query writes "total aid": the
    words a part of a request of several states its scope in
    (`stated_scope.part_scope_intakes`)."""
    return " ".join([*part.qualifiers, part.variable_text])


def _part_scope(part: ParsedPart) -> tuple[object, ...]:
    """The places, dates and sources `part` is posted with, equal for two parts exactly
    when they post the same ones."""
    return (
        [entity.model_dump() for entity in part.entities or ()],
        [date.model_dump() for date in part.dates or ()],
        part.time_text,
        [source.model_dump() for source in part.sources],
        part.source_text,
        part.provenance,
        part.source_code,
    )


def _folded(text: str) -> str:
    return " ".join(text.casefold().split())


def forecast_reading(
    dates: Sequence[ExtractedDate], operations: Sequence[Operation], *, today_year: int
) -> tuple[list[ExtractedDate], tuple[Operation, ...]]:
    """A part's dates and the forecast it asks for, as the raw-text door reads a future year.

    A part that posts no forecast and dates a forecast can target, lying wholly after
    `today_year` (`dates.is_forecast_target`), asks for one: "aid to Ethiopia in 2030". The
    forecast targets the latest year its dates give (`dates.date_target_year`), as
    `dates.targeted_forecast` targets a forecast whose phrase names none; its phrase is that
    year, and its target years leave the dates (`dates.without_forecast_targets`),
    so the part resolves over the years with data, as `extract.target_forecasts` and
    `extract.drop_forecast_years` read the extraction's forecast. A posted forecast is taken
    as given with its dates, and a part with no such date asks for none: both return
    `dates` and no operation."""
    if any(op.verb == "forecast" for op in operations) or not any(
        is_forecast_target(d, today_year=today_year) for d in dates
    ):
        return list(dates), ()
    target = max(
        year for d in dates if (year := date_target_year(d, today_year=today_year)) is not None
    )
    forecast = Operation(verb="forecast", phrase=str(target), target_year=target)
    return without_forecast_targets(dates, today_year=today_year), (forecast,)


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


def _labelled_measure(
    measure: str, phrase: str, *, query: str, runs: Sequence[tuple[int, int]]
) -> str | None:
    """The words of the run of `query` one code, measure or party label names
    (`qualifier_match.label_runs`) that hold both `measure` and the negated qualifier
    `phrase`, which exclusion admission leaves unblanked as the label's own words: "official
    development assistance excluding debt relief" (DAC2a aid type 250) for the measure
    "official development assistance" and "excluding debt relief". None where no run holds
    both."""
    measure_words, phrase_words = folded_words(measure), folded_words(phrase)
    for start, end in runs:
        words = folded_words(query[start:end])
        if holds_run(words, measure_words) and holds_run(words, phrase_words):
            return query[start:end]
    return None


def _entity_exclusions(entities: Sequence[ParsedEntity], *, query: str) -> list[Exclusion]:
    """One exclusion per negation cue before the entities `query` leaves out: its phrase
    runs from the cue before an entity's first occurrence (`stated_scope.negation_start`)
    to the end of the last entity it leads, so "except Ghana and Togo" leaves out both. An
    entity the query writes with no cue before it is its own phrase, and one it does not
    write is a phrase admission keeps unblanked and discloses. Each item is an organisation
    where the entity pack stores the entity's name as one (`pack.organisations_named`),
    which the source scope can leave out, else other."""
    phrases: dict[int, tuple[int, list[ExcludedItem]]] = {}
    unplaced: list[Exclusion] = []
    for entity in entities:
        item = ExcludedItem(
            span=entity.text,
            text=entity.text,
            kind="organisation" if organisations_named(entity.text) else "other",
            publisher=False,
        )
        found = re.search(rf"(?<!\w){re.escape(entity.text)}(?!\w)", query, re.IGNORECASE)
        if found is None:
            unplaced.append(Exclusion(phrase=entity.text, items=[item]))
            continue
        cue = negation_start(query, found.start())
        end, items = phrases.get(cue, (found.end(), []))
        phrases[cue] = (max(end, found.end()), [*items, item])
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
    writes with them (`_labelled_measure`), else None. `negated` are the negated qualifiers
    the read took, normalised (`qualifier_lookup.normalize`), and `read` says whether a
    query was read at all; with none, every negated qualifier and excluded entity is a
    phrase left unapplied."""

    text: str
    per_part: list[PartExclusions]
    organisations: list[tuple[OrganisationExclusion, ...]]
    sources: list[tuple[SourceMention, ...]]
    measures: list[str | None]
    negated: frozenset[str] = frozenset()
    read: bool = False


def _no_exclusions(query: str, count: int, *, read: bool) -> ParsedExclusions:
    """A reading of `count` parts that leaves nothing out of `query`."""
    return ParsedExclusions(
        text=query,
        per_part=[PartExclusions() for _ in range(count)],
        organisations=[() for _ in range(count)],
        sources=[() for _ in range(count)],
        measures=[None] * count,
        read=read,
    )


def parsed_exclusions(parts: Sequence[ParsedPart], *, query: str) -> ParsedExclusions:
    """Read what `query` leaves out from `parts`, as `raw_text._prepare_extraction` reads it
    from Gemini's exclusion read.

    The parts' negated qualifiers (`negated_words`) and excluded entities
    (`_entity_exclusions`) are the exclusions of one `ExclusionRead`, which
    `admit_exclusions` admits and blanks in `query` unchanged. The source scan of the blanked
    text (`source_scan.scan_sources`, over the parts' measures and kept entities) attaches
    each stretch to the parts it qualifies and gives the sources it leaves out;
    `exclusions.judged_exclusions` and `exclusions.organisation_exclusions` read the rest.
    A negated qualifier whose words a label of the query holds together with its part's
    measure is no exclusion: it joins the measure (`_labelled_measure`). With no query,
    nothing is read."""
    count = len(parts)
    if not query.strip():
        return _no_exclusions(query, count, read=False)
    measures: list[str | None] = [None] * count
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
        excluded = [entity for entity in part.entities or () if entity.excluded]
        for exclusion in _entity_exclusions(excluded, query=query):
            exclusions.setdefault(normalize(exclusion.phrase), exclusion)
    if not exclusions:
        return dataclasses.replace(
            _no_exclusions(query, count, read=True), measures=measures, negated=frozenset(negated)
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
        negated=frozenset(negated),
        read=True,
    )


def with_excluded_sources(part: ParsedPart, mentions: Sequence[SourceMention]) -> ParsedPart:
    """`part` with each of `mentions` it does not already post, by its normalised words and
    polarity (`sources.normalise_source_text`), after its own."""
    posted = {(normalise_source_text(m.text or ""), m.polarity) for m in part.sources}
    added = [m for m in mentions if (normalise_source_text(m.text or ""), m.polarity) not in posted]
    if not added:
        return part
    return part.model_copy(update={"sources": [*part.sources, *added]})


def with_currency_qualifier(part: ParsedPart, *, unclaimed: Sequence[str]) -> ParsedPart:
    """`part` with its posted currency read from the query's words, as the raw-text door
    splits a dropped phrase (`unit_text.split_unit_phrases`). The currency's words are
    among the stretches no field claims (`unclaimed`, `ParserQueryReading.unclaimed`).
    Where the one stretch that names the currency also says what the unit grammar cannot
    ("denominated in US dollars"), the stretch qualifies the measure: it joins the
    qualifiers, which the bind reads as a slot value, and the currency leaves the unit.
    A stretch that is only a unit phrase ("in US dollars"), or a currency no stretch or
    several stretches name, leaves `part` as posted."""
    unit = part.unit
    if unit is None or unit.currency is None or unit.currency == "local":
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


def without_unmatched_sources(part: ParsedPart) -> tuple[ParsedPart, tuple[str, ...]]:
    """`part` without the included source mentions whose words name no admitted source
    (`sources.match_source_words`), and those words. A reader's mention is soft, as the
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
    if not unmatched:
        return part, ()
    return part.model_copy(update={"sources": kept}), tuple(unmatched)


@dataclasses.dataclass(frozen=True, slots=True)
class QualifierReading:
    """A part's posted qualifiers, read as the raw-text door reads its dropped phrases:
    `coded`, the phrases the code index reads as codes alone (`is_coded_only_phrase`),
    which ride beside the variable; `dropped`, every other phrase, which the bind reads;
    `open_axes`, the flow axes a breakdown phrase among them asks one value per member of
    (`role_text.breakdown_axis`); `operations`, a rank over the side a ranked party
    phrase names (`rank_axis`); and `negated`, the phrases that open with a negation cue
    (`negated_words`), which leave out what they name and so neither narrow the measure
    nor reach the bind (`parsed_exclusions`). The last three leave `dropped`."""

    coded: tuple[CodedQualifier, ...] = ()
    dropped: tuple[str, ...] = ()
    open_axes: frozenset[RoleAxis] = frozenset()
    operations: tuple[Operation, ...] = ()
    negated: tuple[str, ...] = ()


# The words that rank a party phrase ("top 10 donors", "largest creditors", "los 5
# principales donantes", "wafadhili 5 wakuu"), in English and the other languages the
# parser serves, kept folded (`role_text.fold_word`).
_RANK_CUES: frozenset[str] = frozenset(
    fold_word(word)
    for word in (
        "top", "largest", "biggest", "main", "leading", "most", "highest", "major", "bottom",
        # Spanish
        "principal", "principales", "mayor", "mayores", "primeros", "grandes",
        # French
        "principaux", "premiers", "grands", "importants",
        # Portuguese
        "principais", "maiores", "primeiros",
        # German
        "größten", "größte", "wichtigsten", "wichtigste", "führenden", "führende",
        # Swahili
        "wakuu", "wakubwa",
    )
)  # fmt: skip
# Words a ranked party phrase may hold beside its cue, count and nouns: articles, and the
# comparative words of a superlative ("les plus grands", "los más grandes").
_RANK_FILLERS: frozenset[str] = frozenset(
    fold_word(word)
    for word in (
        "the", "los", "las", "el", "la", "les", "le", "os", "as", "o", "a", "die", "der",
        "den", "de", "des", "du", "del", "más", "plus", "mais", "am",
    )
)  # fmt: skip
# The number words a ranked party phrase may count with, in the same languages.
_NUMBER_WORDS: frozenset[str] = frozenset(
    fold_word(word)
    for word in (
        "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
        "eleven", "twelve", "fifteen", "twenty", "fifty", "hundred",
        "tres", "cinco", "diez", "veinte", "trois", "cinq", "dix", "vingt", "três", "dez",
        "drei", "fünf", "zehn", "zwanzig", "tatu", "watatu", "tano", "watano", "kumi",
    )
)  # fmt: skip


def rank_axis(phrase: str) -> RoleAxis | None:
    """The flow side a ranked party phrase ranks: a rank cue (`_RANK_CUES`), nouns naming
    one side's parties (`role_text.party_nouns_axis`, the role lexicon's nouns and those of
    the other languages the parser serves), and at most articles, comparative words and a
    count beside them, in any order, since the languages order them differently: "top 10
    donors", "the largest donor countries", "los 5 principales donantes" and "wafadhili 5
    wakuu" rank origin, "top five recipients" destination. Any other shape, such as "top 5
    sectors", "most generous donors" or "donors" alone, ranks none."""
    words = [fold_word(word) for word in folded_words(phrase)]
    words = [word for word in words if word not in _RANK_FILLERS]
    if not any(word in _RANK_CUES for word in words):
        return None
    nouns = [
        word
        for word in words
        if word not in _RANK_CUES and not word[0].isdigit() and word not in _NUMBER_WORDS
    ]
    return party_nouns_axis(nouns) if nouns else None


def qualifier_phrases(part: ParsedPart) -> list[str]:
    """`part`'s qualifiers, then each of its breakdowns as the phrase 'by <breakdown>',
    which the raw-text door's extraction leaves among its dropped phrases."""
    return [*part.qualifiers, *(f"by {breakdown}" for breakdown in part.breakdowns)]


def read_qualifiers(
    part: ParsedPart, *, query: str, index: CodeIndex, measure_index: MeasureIndex
) -> QualifierReading:
    """Read `part`'s qualifiers and breakdowns (`qualifier_phrases`).

    A ranked party phrase ("top 10 donors", `rank_axis`) reads as the operation the raw-text
    door's extraction gives it: a rank over that side, with the phrase as its wording,
    which opens the side at intake as a posted `ParsedPart.operations` entry does
    (`request.asked_open_axes`). One the part already posts, a rank over the same side, is
    not added twice. A breakdown phrase opens its axis. Either opens its side only where no
    entity of the part binds that side through role text, as `open_roles` may not. A
    negated phrase is none of these (`QualifierReading.negated`)."""
    bound = {role_axis_for_text(entity.role_text) for entity in part.entities or ()}
    ranked = {op.over for op in part.operations if op.verb == "rank"}
    coded: list[CodedQualifier] = []
    dropped: list[str] = []
    axes: set[RoleAxis] = set()
    operations: list[Operation] = []
    negated: list[str] = []
    for phrase in qualifier_phrases(part):
        if negated_words(phrase) is not None:
            negated.append(phrase)
        elif (matched := is_coded_only_phrase(phrase, index, measure_index)) is not None:
            spans, matches = matched
            coded.append(CodedQualifier(phrase=phrase, spans=spans, matches=matches))
        elif (side := rank_axis(phrase)) is not None and side not in bound:
            if side not in ranked:
                operations.append(Operation(verb="rank", phrase=phrase, over=side))
                ranked.add(side)
        elif (axis := breakdown_axis(phrase, query=query)) is not None and axis not in bound:
            axes.add(axis)
        else:
            dropped.append(phrase)
    return QualifierReading(
        coded=tuple(coded),
        dropped=tuple(dropped),
        open_axes=frozenset(axes),
        operations=tuple(operations),
        negated=tuple(negated),
    )


def _denominator_index(base: str, denominators: Sequence[GraphRef]) -> int:
    """The index in `denominators` of the one `base` names, else `len(denominators)`, the
    "none of these" entry. A name matches a denominator's label whole, case-folded, or as
    its opening words before a space or parenthesis when one label alone opens so. Failing
    both, a base that is wholly a declared measure's name (`_declared_measures`: "GDP",
    "gross domestic product", the acronym "GNI") matches the one denominator whose label
    names that measure, so "GDP" names "Nominal gross domestic product"."""
    name = normalize(base)
    labels = [normalize(ref.label or ref.ref) for ref in denominators]
    exact = [i for i, label in enumerate(labels) if label == name]
    if exact:
        return exact[0]
    opening = [i for i, label in enumerate(labels) if label.startswith((f"{name} ", f"{name}("))]
    if len(opening) == 1:
        return opening[0]
    if measures := _declared_measures(base, whole=True):
        named = [
            i
            for i, ref in enumerate(denominators)
            if measures & _declared_measures(ref.label or ref.ref)
        ]
        if len(named) == 1:
            return named[0]
    return len(denominators)


def _declared_measures(text: str, *, whole: bool = False) -> frozenset[MeasurePartitionLabel]:
    """The declared measures `text` names (`declared_measures_named`), each the label or
    noun of the bound release; under `whole`, only those a name spanning all of `text`
    names."""
    stripped = text.strip()
    return frozenset(
        entry
        for named in declared_measures_named(stripped)
        if not whole or (0, len(stripped)) in named.occurrences
        for entry in named.alternatives
    )


def quantity_output(quantity: ParsedQuantity, denominators: Sequence[GraphRef]) -> QuantityOutput:
    """The quantity read's output for a posted `quantity`: its form, its base as the quoted
    words, and the denominator the base names (`_denominator_index`)."""
    if quantity.base is None:
        return QuantityOutput(stated_form=quantity.form)
    return QuantityOutput(
        stated_form=quantity.form,
        base_words=quantity.base,
        denominator_index=_denominator_index(quantity.base, denominators),
    )


# The words before a base in a measure's text: "to" ("debt to GDP", "relative to GNI") or a
# share word and "of" ("% of GDP", "as a share of GNI").
_BASE_CUE_RE = re.compile(
    r"(?:\bto|(?:%|\b(?:shares?|percent|percentages?|proportions?|fractions?))\s+of)\s*$",
    re.IGNORECASE,
)


def measure_text_base(variable: str, denominators: Sequence[GraphRef]) -> QuantityOutput:
    """The base `variable`, a measure's text posted with no quantity, names: the one
    declared measure it names straight after "to" or a share word and "of"
    (`_BASE_CUE_RE`), matched to `denominators` as a posted base is (`_denominator_index`),
    with no form. "debt to GDP" names GDP and "GDP per capita" names no base. A text naming
    none, or more than one, reads as a plain amount (`QuantityOutput()`)."""
    spaced = variable.replace("-", " ")
    bases = [
        variable[start:end]
        for named in declared_measures_named(variable)
        for start, end in named.occurrences
        if _BASE_CUE_RE.search(spaced[:start])
    ]
    if len(bases) != 1:
        return QuantityOutput()
    (base,) = bases
    return QuantityOutput(base_words=base, denominator_index=_denominator_index(base, denominators))


def with_posted_quantities(
    binder: Binder,
    quantities: Sequence[ParsedQuantity | None],
    *,
    plain_when_none: bool = False,
) -> Binder:
    """`binder`, reading the quantity of each part that posts one from the post
    (`quantity_output`) in place of a model call, with no usage. A part posting none reads
    through `binder`, or under `plain_when_none` reads as a plain amount or count with no
    call, holding only the base its measure text names (`measure_text_base`): the parser
    service leaves `quantity` out exactly when it read the measure so. `quantities` runs parallel to the fan-out's parts, which a
    `QuantityRequest.part` indexes.

    The result is a shallow copy of `binder` with its `read_quantity` replaced, so the
    engine's checks of the binder's class (`FallbackBinder`, `JevBinder`) read as they do
    for `binder`. The copy's `start_quantity`, where `binder` has one, sends no early read
    for a part the copy answers itself. `binder` itself is left unchanged. With nothing to
    answer it is returned as is."""
    if not plain_when_none and all(quantity is None for quantity in quantities):
        return binder
    read_through = binder.read_quantity

    def answers(part: int | None) -> bool:
        return part is not None and (plain_when_none or quantities[part] is not None)

    async def read_quantity(
        request: QuantityRequest, *, llm: SupportsLLM
    ) -> tuple[QuantityOutput, dict | None]:
        if not answers(request.part):
            return await read_through(request, llm=llm)
        assert request.part is not None
        posted = quantities[request.part]
        if posted is None:
            return measure_text_base(request.variable, request.denominators), None
        return quantity_output(posted, request.denominators), None

    reading = copy.copy(binder)
    setattr(reading, "read_quantity", read_quantity)  # noqa: B010  (shadows the method on the copy)
    start_through = getattr(binder, "start_quantity", None)
    if start_through is not None:

        def start_quantity(request: QuantityRequest) -> None:
            if not answers(request.part):
                start_through(request)

        setattr(reading, "start_quantity", start_quantity)  # noqa: B010  (as above)
    return reading
