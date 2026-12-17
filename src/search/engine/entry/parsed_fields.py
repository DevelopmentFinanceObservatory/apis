"""Read the parsed door's structured part fields into the inputs the raw-text door builds.

A parsed part may post its times as `ParsedPart.dates`, its unit as `ParsedPart.unit`, the
form of its measure as `ParsedPart.quantity`, phrases acting on its measure as
`ParsedPart.qualifiers`, the dimensions it splits by as `ParsedPart.breakdowns`, and places
it leaves out as `ParsedEntity.excluded`. Each reads
here, without a model call, into what the raw-text door hands the fan-out for the same
reading: extracted dates, a typed unit phrase, a quantity read's output, coded qualifiers
and dropped phrases, and the part's entities. `parsed.interpret_parts` and `parsed.handle`
wire them in.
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
    ParsedPart,
    ParsedQuantity,
    ParsedUnit,
)
from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.terms.grammar import GraphRef
from dfo_apis.search.reading.matches.qualifier_lookup import normalize
from dfo_apis.search.reading.matches.qualifier_match import CodedQualifier, is_coded_only_phrase
from dfo_apis.search.reading.matches.quantity import QuantityOutput
from dfo_apis.search.reading.words.dates import (
    date_target_year,
    is_forecast_target,
    without_forecast_targets,
)
from dfo_apis.search.reading.words.extracted_date import ExtractedDate
from dfo_apis.search.reading.words.role_text import breakdown_axis, party_nouns_axis
from dfo_apis.search.reading.words.time_bind import parse_time_text
from dfo_apis.search.reading.words.unit_lexicon import AMBIGUOUS_ISO_CODES, CURRENCY_ALIASES
from dfo_apis.search.reading.words.unit_text import split_unit_phrases
from dfo_apis.search.runtime.clients.llm_clients import SupportsLLM
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import MeasureIndex
from dfo_data_tools.indexes.unit_words.currency_codes import ISO_4217_CODES
from dfo_data_tools.platform.vocabulary.roles import RoleAxis, role_axis_for_text
from search.engine.region.state import qualifier_dropped_warning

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


def unit_text(unit: ParsedUnit) -> tuple[str | None, list[str]]:
    """`unit` as the raw-text door reads a unit phrase: the text its members bind as in the
    unit grammar (`unit_text.bind_unit_text`), and the members the grammar cannot state.

    Each member is written as a phrase (a currency, then "constant 2015 prices" or "current
    prices") and split as the raw-text door splits its dropped phrases
    (`unit_text.split_unit_phrases`). The text names each member it claims and nothing else,
    so completion fills the rest from the deployment's defaults as it fills an unnamed
    member of typed unit text; None when it claims none. A local currency is claimed
    without the split, since the grammar binds it only once the answer's roles are bound.
    A member left over ("PPP", or a
    currency the registry lacks) stays with the measure's words, as the raw-text door's
    variable keeps a unit phrase the binder cannot read (`extracted.peeled_variable`): "GDP
    per capita" in PPP reads as the measure "GDP per capita PPP"."""
    phrases: list[str] = []
    if unit.currency is not None and unit.currency != "local":
        phrases.append(_currency_words(unit.currency))
    if unit.base_year is not None:
        phrases.append(f"constant {unit.base_year} prices")
    elif unit.prices is not None:
        phrases.append(f"{unit.prices} prices")
    claimed, rest = split_unit_phrases(phrases)
    local = [LOCAL_CURRENCY_PHRASE] if unit.currency == "local" else []
    return (" ".join([*local, *([claimed] if claimed else [])]) or None), rest


def measure_text(variable_text: str, unit_words: Sequence[str]) -> str:
    """`variable_text` followed by the `unit_words` its unit could not state (`unit_text`)."""
    return " ".join([variable_text, *unit_words])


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
    `query_qualifier_dropped` warning naming each, since no answer subtracts a place."""
    entities = part.entities or []
    excluded = [entity for entity in entities if entity.excluded]
    if not excluded:
        return part, []
    kept = [entity for entity in entities if not entity.excluded]
    warnings = [qualifier_dropped_warning(f"except {entity.text}") for entity in excluded]
    return part.model_copy(update={"entities": kept or None}), warnings


@dataclasses.dataclass(frozen=True, slots=True)
class QualifierReading:
    """A part's posted qualifiers, read as the raw-text door reads its dropped phrases:
    `coded`, the phrases the code index reads as codes alone (`is_coded_only_phrase`),
    which ride beside the variable; `dropped`, every other phrase, which the bind reads;
    `open_axes`, the flow axes a breakdown phrase among them asks one value per member of
    (`role_text.breakdown_axis`); and `operations`, a rank over the side a ranked party
    phrase names (`rank_axis`). The last two leave `dropped`."""

    coded: tuple[CodedQualifier, ...] = ()
    dropped: tuple[str, ...] = ()
    open_axes: frozenset[RoleAxis] = frozenset()
    operations: tuple[Operation, ...] = ()


# The words that open a ranked party phrase ("top 10 donors", "largest creditors"). A count
# may follow them, as digits or a number word.
_RANK_CUES: frozenset[str] = frozenset(
    {"top", "largest", "biggest", "main", "leading", "most", "highest", "major", "bottom"}
)
_NUMBER_WORDS: frozenset[str] = frozenset(
    {
        "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
        "eleven", "twelve", "fifteen", "twenty", "fifty", "hundred",
    }
)  # fmt: skip
_WORD = re.compile(r"[a-z0-9]+(?:[,.'-][a-z0-9]+)*")


def rank_axis(phrase: str) -> RoleAxis | None:
    """The flow side a ranked party phrase ranks: an optional "the", a rank cue
    (`_RANK_CUES`), an optional count, then nouns naming one side's parties
    (`role_text.party_nouns_axis`, the role lexicon's nouns): "top 10 donors" and "the
    largest donor countries" rank origin, "top five recipients" destination. Any other
    shape, such as "top 5 sectors", "most generous donors" or "donors" alone, ranks none.
    """
    tokens = _WORD.findall(phrase.casefold())
    if tokens[:1] == ["the"]:
        tokens = tokens[1:]
    if not tokens or tokens[0] not in _RANK_CUES:
        return None
    rest = tokens[1:]
    if rest and (rest[0][0].isdigit() or rest[0] in _NUMBER_WORDS):
        rest = rest[1:]
    return party_nouns_axis(rest) if rest else None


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
    entity of the part binds that side through role text, as `open_roles` may not."""
    bound = {role_axis_for_text(entity.role_text) for entity in part.entities or ()}
    ranked = {op.over for op in part.operations if op.verb == "rank"}
    coded: list[CodedQualifier] = []
    dropped: list[str] = []
    axes: set[RoleAxis] = set()
    operations: list[Operation] = []
    for phrase in qualifier_phrases(part):
        if (matched := is_coded_only_phrase(phrase, index, measure_index)) is not None:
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
    )


def unapplied_qualifiers(phrases: Sequence[str], *, admitted: frozenset[str]) -> list[Warning]:
    """One `query_qualifier_dropped` warning for each of `phrases` the answer did not admit
    (`RegionResult.admitted_qualifier_phrases`), compared stripped and case-folded."""
    return [qualifier_dropped_warning(p) for p in phrases if normalize(p) not in admitted]


def _denominator_index(
    base: str, denominators: Sequence[GraphRef], *, aliases: dict[str, str]
) -> int:
    """The index in `denominators` of the one `base` names, else `len(denominators)`, the
    "none of these" entry. A name matches a denominator's label whole, case-folded, or as
    its opening words before a space or parenthesis when one label alone opens so; a code
    index alias ("gdp" for "gross domestic product") reads as the term it stands for."""
    names = {normalize(base)}
    if (term := aliases.get(normalize(base))) is not None:
        names.add(normalize(term))
    labels = [normalize(ref.label or ref.ref) for ref in denominators]
    exact = [i for i, label in enumerate(labels) if label in names]
    if exact:
        return exact[0]
    opening = [
        i
        for i, label in enumerate(labels)
        if any(label.startswith((f"{name} ", f"{name}(")) for name in names)
    ]
    return opening[0] if len(opening) == 1 else len(denominators)


def quantity_output(
    quantity: ParsedQuantity, denominators: Sequence[GraphRef], *, aliases: dict[str, str]
) -> QuantityOutput:
    """The quantity read's output for a posted `quantity`: its form, its base as the quoted
    words, and the denominator the base names (`_denominator_index`)."""
    if quantity.base is None:
        return QuantityOutput(stated_form=quantity.form)
    return QuantityOutput(
        stated_form=quantity.form,
        base_words=quantity.base,
        denominator_index=_denominator_index(quantity.base, denominators, aliases=aliases),
    )


def with_posted_quantities(
    binder: Binder,
    quantities: Sequence[ParsedQuantity | None],
    *,
    aliases: dict[str, str],
    plain_when_none: bool = False,
) -> Binder:
    """`binder`, reading the quantity of each part that posts one from the post
    (`quantity_output`) in place of a model call, with no usage. A part posting none reads
    through `binder`, or under `plain_when_none` reads as a plain amount or count
    (`QuantityOutput()`) with no call: the parser service leaves `quantity` out exactly when
    it read the measure so. `quantities` runs parallel to the fan-out's parts, which a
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
            return QuantityOutput(), None
        return quantity_output(posted, request.denominators, aliases=aliases), None

    reading = copy.copy(binder)
    setattr(reading, "read_quantity", read_quantity)  # noqa: B010  (shadows the method on the copy)
    start_through = getattr(binder, "start_quantity", None)
    if start_through is not None:

        def start_quantity(request: QuantityRequest) -> None:
            if not answers(request.part):
                start_through(request)

        setattr(reading, "start_quantity", start_quantity)  # noqa: B010  (as above)
    return reading
