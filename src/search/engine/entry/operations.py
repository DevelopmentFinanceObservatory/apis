"""Read the operations a request's parts ask for and do not post.

The parser contract states no operations, so the door derives them from each part's
qualifiers, breakdowns, entities and dates (`read_operations`). Every part of the request
is read together, so a forecast one part states is that part's alone. Each operation is
derived from one phrase of one part, its `phrase`, and rides on that part; the phrase
leaves the part's dropped qualifiers (`parsed_fields.read_qualifiers`), except a
threshold's, which still reaches the bind.

The cue words are listed in the five languages the parser serves, kept folded
(`role_text.fold_word`). `tests/apis/search/test_read_operations.py` measures them on the
recorded reader bank (`corpus/readers.jsonl`).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Collection, Sequence
from typing import TYPE_CHECKING

from dfo_apis.search.models.request import Operation, ParsedPart
from dfo_apis.search.models.terms.vocab import OperationAxis
from dfo_apis.search.reading.matches.qualifier_lookup import slot_noun_named
from dfo_apis.search.reading.matches.qualifier_match import declared_measures_named
from dfo_apis.search.reading.matches.quantity import SHARE_FORMS
from dfo_apis.search.reading.words.dates import (
    date_target_year,
    dates_to_request,
    forecast_target_of,
    is_forecast_target,
    without_forecast_targets,
)
from dfo_apis.search.reading.words.extracted_date import ExtractedDate
from dfo_apis.search.reading.words.role_text import (
    breakdown_axis,
    fold_word,
    party_nouns_axis,
)
from dfo_apis.search.reading.words.word_runs import folded_words
from dfo_apis.search.retrieval.plans.read_plan import current_year
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.platform.vocabulary.roles import RoleAxis, role_axis_for_text
from search.engine.entry.parsed_fields import (
    extracted_dates,
    part_dates,
    qualifier_phrases,
    scope_text,
)

if TYPE_CHECKING:
    from search.engine.entry.interpreted import InterpretedPart


def _folded_set(*words: str) -> frozenset[str]:
    return frozenset(fold_word(word) for word in words)


# The words that rank ("top 10 donors", "the most", "rank", "los 5 principales donantes",
# "wafadhili 5 wakuu").
RANK_CUES: frozenset[str] = _folded_set(
    "top", "largest", "biggest", "main", "leading", "most", "highest", "major", "bottom",
    "lowest", "smallest", "rank", "ranked", "ranking", "rankings",
    # Spanish
    "principal", "principales", "mayor", "mayores", "primeros", "grandes", "clasificar",
    # French
    "principaux", "premiers", "grands", "importants", "classer", "classement",
    # Portuguese
    "principais", "maiores", "primeiros", "classificar",
    # German
    "größten", "größte", "wichtigsten", "wichtigste", "führenden", "führende", "Rangliste",
    # Swahili
    "wakuu", "wakubwa",
)  # fmt: skip
# Words a ranked phrase may contain beside its cue, count and nouns: articles, the
# comparative words of a superlative ("les plus grands", "los más grandes"), the question
# words of a which-question ("which sectors get the most") and the verbs it asks with.
_RANK_FILLERS: frozenset[str] = _folded_set(
    "the", "los", "las", "el", "la", "les", "le", "os", "as", "o", "a", "die", "der",
    "den", "de", "des", "du", "del", "más", "plus", "mais", "am", "by", "por", "par", "nach",
    "kwa",
    "which", "what", "who", "cuál", "cuáles", "qué", "quién", "quiénes", "quel", "quels",
    "quelle", "quelles", "qui", "qual", "quais", "que", "quem", "welche", "welcher",
    "welches", "wer", "gani", "nani", "ipi",
    "get", "gets", "got", "receive", "receives", "received", "give", "gives", "gave",
    "has", "have", "had", "recibe", "reciben", "recibieron", "da", "dan", "dieron",
    "tiene", "tienen", "reçoit", "reçoivent", "donne", "donnent", "ont", "recebe",
    "recebem", "dá", "dão", "tem", "têm", "erhält", "erhalten", "gibt", "geben", "hat",
    "haben", "hupokea", "wanapokea", "hutoa", "wanatoa",
)  # fmt: skip
# The number words a ranked phrase may count with.
_NUMBER_WORDS: frozenset[str] = _folded_set(
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "fifteen", "twenty", "fifty", "hundred",
    "tres", "cinco", "diez", "veinte", "trois", "cinq", "dix", "vingt", "três", "dez",
    "drei", "fünf", "zehn", "zwanzig", "tatu", "watatu", "tano", "watano", "kumi",
)  # fmt: skip
# The nouns that name places as a class ("top 10 countries"), singular and plural.
_PLACE_NOUNS: frozenset[str] = _folded_set(
    "country", "countries", "nation", "nations", "economy", "economies", "place", "places",
    "país", "países", "nación", "naciones", "economía", "economías", "pays", "nation",
    "économie", "économies", "nação", "nações", "economia", "economias", "Land", "Länder",
    "Staat", "Staaten", "nchi", "taifa", "mataifa",
)  # fmt: skip
# The comparison words that open a threshold ("above 1 billion", "more than 0.7%").
_THRESHOLD_CUES: frozenset[str] = _folded_set(
    "above", "over", "below", "under", "exceeding", "exceeds", "exceeded", "than", "least",
    "most", "encima", "debajo", "superior", "inferior", "dessus", "dessous", "acima",
    "abaixo", "über", "unter", "mindestens", "höchstens", "zaidi", "chini", "angalau",  # codespell:ignore unter
)  # fmt: skip
# The words that state a forecast ("forecast", "pronóstico"). Projection words stay out:
# "debt service projections" names the indicator a publisher projects, which a forecast
# does not compute.
FORECAST_CUES: frozenset[str] = _folded_set(
    "forecast", "forecasts", "forecasted", "prediction", "predictions", "predicted",
    "pronóstico", "pronósticos", "predicción", "predicciones", "prévision", "prévisions",
    "prédiction", "previsão", "previsões", "Prognose", "Prognosen", "Vorhersage",
    "utabiri",
)  # fmt: skip


@dataclasses.dataclass(frozen=True, slots=True)
class _Words:
    """A qualifier's folded words, split by what they do in a ranked phrase: `cued` when
    one is a rank cue, and the `nouns` left beside cues, fillers and counts."""

    cued: bool
    nouns: tuple[str, ...]


def _rank_words(phrase: str) -> _Words:
    words = [fold_word(word) for word in folded_words(phrase)]
    words = [word for word in words if word not in _RANK_FILLERS]
    nouns = tuple(
        word
        for word in words
        if word not in RANK_CUES and not word[0].isdigit() and word not in _NUMBER_WORDS
    )
    return _Words(cued=any(word in RANK_CUES for word in words), nouns=nouns)


def _names_places(nouns: Sequence[str]) -> bool:
    return bool(nouns) and all(noun in _PLACE_NOUNS for noun in nouns)


def _category_noun(phrase: str, nouns: Sequence[str]) -> str | None:
    """The one category slot `phrase` names by its declared plain name
    (`qualifier_lookup.slot_noun_named`) when its `nouns` are that name's words alone:
    "which sectors get the most" names the sector."""
    plain_names = {declaration.plain_name for declaration in get_index().declarations.values()}
    named = slot_noun_named(phrase, plain_names)
    if named is None:
        return None
    name_words = {fold_word(word) for word in folded_words(named)}
    if all(noun.rstrip("s") in name_words or noun in name_words for noun in nouns):
        return named
    return None


def _is_threshold(phrase: str) -> bool:
    words = {fold_word(word) for word in folded_words(phrase)}
    return any(char.isdigit() for char in phrase) and bool(words & _THRESHOLD_CUES)


def _states_forecast(phrase: str) -> bool:
    """Whether `phrase` states a forecast: a forecast cue (`FORECAST_CUES`) with at most
    articles beside it ("forecast", "the projections")."""
    words = [fold_word(word) for word in folded_words(phrase)]
    cued = [word for word in words if word in FORECAST_CUES]
    return bool(cued) and all(word in FORECAST_CUES or word in _RANK_FILLERS for word in words)


def _set_axis(part: ParsedPart, open_axes: Collection[RoleAxis]) -> OperationAxis | None:
    """The one set `part` lists member by member: its one open axis, else the axis of the
    one entity it asks members of, or `place` for a set of places on no side (the G20)."""
    if len(open_axes) == 1:
        return next(iter(open_axes))
    if open_axes:
        return None
    sides = {
        role_axis_for_text(entity.role_text) for entity in part.entities or () if entity.members
    }
    if len(sides) != 1:
        return None
    side = next(iter(sides))
    return "place" if side is None else side


def _rank_over(
    part: ParsedPart,
    phrase: str,
    *,
    bound: Collection[RoleAxis | None],
    open_axes: Collection[RoleAxis],
) -> OperationAxis | None:
    """The axis `phrase`, one of `part`'s qualifiers, ranks, or None.

    A ranked party phrase ranks its side unless an entity binds that side (`bound`). A phrase
    naming places as a class ("top 10 countries") ranks over places. A phrase naming a category
    slot ("which sectors get the most") ranks over that category. A rank cue alone ("the most",
    "rank") ranks the one set the part lists (`_set_axis`), else its one breakdown that
    names no flow party, a category. A threshold ("above 1 billion") ranks the set the part
    lists and nothing else."""
    words = _rank_words(phrase)
    if words.cued and words.nouns:
        side = party_nouns_axis(list(words.nouns))
        if side is not None:
            return None if side in bound else side
        if _names_places(words.nouns):
            return "place"
        return "category" if _category_noun(phrase, words.nouns) is not None else None
    listed = _set_axis(part, open_axes)
    if words.cued:
        if listed is not None:
            return listed
        return "category" if len(part.breakdowns) == 1 and not open_axes else None
    if _is_threshold(phrase):
        return listed
    return None


def _ranks(part: ParsedPart, *, query: str) -> tuple[tuple[Operation, ...], frozenset[str]]:
    """The ranks `part`'s qualifiers ask for (`_rank_over`), one per axis, and the phrases
    that ask for a rank the part already posts over the same axis, which state that rank
    and are not added again."""
    bound = {role_axis_for_text(entity.role_text) for entity in part.entities or ()}
    open_axes: set[RoleAxis] = {
        axis
        for phrase in qualifier_phrases(part)
        if phrase.startswith("by ")
        and (axis := breakdown_axis(phrase, query=query)) is not None
        and axis not in bound
    }
    open_axes |= {
        axis for word in part.open_roles or () if (axis := role_axis_for_text(word)) is not None
    }
    posted = {op.over for op in part.operations if op.verb == "rank"}
    ranked: set[OperationAxis | None] = set(posted)
    ranks: list[Operation] = []
    restated: set[str] = set()
    for phrase in part.qualifiers:
        over = _rank_over(part, phrase, bound=bound, open_axes=open_axes)
        if over is None:
            continue
        if over in posted:
            restated.add(phrase)
        elif over not in ranked:
            ranks.append(Operation(verb="rank", phrase=phrase, over=over))
            ranked.add(over)
    return tuple(ranks), frozenset(restated)


def forecast_reading(
    dates: Sequence[ExtractedDate], *, stated: str | None, today_year: int
) -> tuple[list[ExtractedDate], tuple[Operation, ...]]:
    """A part's dates and the forecast it asks for where no source projects its years.

    A part whose dates lie wholly after `today_year` (`dates.is_forecast_target`) asks for
    one: "aid to Ethiopia in 2030", the year as its phrase, or the qualifier `stated` that
    states it ("forecast"). A part with no dates asks for one under `stated`, and a part
    dated up to today's year asks for none, whatever its words. The forecast targets the latest
    year its dates give (`dates.date_target_year`), and its target years leave the dates
    (`dates.without_forecast_targets`), so the part resolves over the years with data. A part
    with neither returns `dates` and no operation."""
    future = any(is_forecast_target(d, today_year=today_year) for d in dates)
    if not future:
        if stated is None or dates:
            return list(dates), ()
        return list(dates), (Operation(verb="forecast", phrase=stated),)
    target = max(
        year for d in dates if (year := date_target_year(d, today_year=today_year)) is not None
    )
    forecast = Operation(verb="forecast", phrase=stated or str(target), target_year=target)
    return without_forecast_targets(dates, today_year=today_year), (forecast,)


@dataclasses.dataclass(frozen=True, slots=True)
class PartOperations:
    """What `read_operations` reads for one part: the `operations` it derives, in the
    order forecast, ranks, share; the part's `dates`; the forecast it asks for where no source
    projects its dates (`unprojected`); and the qualifiers an operation or the dates state
    (`consumed`), which leave the bind's dropped phrases: each derived rank's and forecast's, but
    a threshold's, which the bind still reads, a qualifier stating a rank or forecast the
    part posts, as a restatement posts a forecast back, and one stating a forecast beside a date
    past today's year, which the years say again."""

    operations: tuple[Operation, ...]
    dates: list[ExtractedDate]
    consumed: frozenset[str] = frozenset()
    unprojected: Operation | None = None


def _forecast_targets(operations: Sequence[Operation]) -> frozenset[int]:
    return frozenset(
        op.target_year for op in operations if op.verb == "forecast" and op.target_year
    )


def read_operations(
    parts: Sequence[ParsedPart],
    dates: Sequence[Sequence[ExtractedDate]],
    *,
    query: str,
    read: bool,
    today_year: int,
) -> list[PartOperations]:
    """The operations each of `parts` asks for and does not post, read across the request.

    Every part reads its ranks (`_ranks`) and the share of another part it asks for
    (`sibling_share_operations`). Under `read`, a part a reader read on the parser
    contract, a part also reads its forecast (`forecast_reading`): a part whose qualifier
    states one owns it, and when any part states one or posts one, a future year does not add
    a forecast to the others. When no part states one, each part whose dates lie wholly in the
    future asks for one. A source may publish those years, so such a part keeps its dates and
    asks for the forecast only where none does (`PartOperations.unprojected`). A client's posted
    time is the window it fetches, so a request no reader read
    reads no forecast. A posted forecast is taken as given, and a date it targets
    (`dates.forecast_target_of`) leaves the part's `dates`, as a reader's forecast takes its
    target years (`with_operations`), so the part fetches the years with data
    and the forecast projects to the target."""
    stated = [
        next((phrase for phrase in part.qualifiers if _states_forecast(phrase)), None)
        for part in parts
    ]
    owned = any(stated) or any(op.verb == "forecast" for part in parts for op in part.operations)
    shares = sibling_share_operations(parts)
    out: list[PartOperations] = []
    for part, own_dates, phrase, share in zip(parts, dates, stated, shares, strict=True):
        posted_forecast = any(op.verb == "forecast" for op in part.operations)
        posted_targets = _forecast_targets(part.operations)
        kept = [
            date
            for date in own_dates
            if forecast_target_of(date, today_year=today_year) not in posted_targets
        ]
        forecast: tuple[Operation, ...] = ()
        unprojected: Operation | None = None
        if read and not posted_forecast and (phrase is not None or not owned):
            _, forecast = forecast_reading(own_dates, stated=phrase, today_year=today_year)
            if forecast and forecast[0].target_year is not None:
                (dated,), forecast = forecast, ()
                # A part that also names a year with data answers over both, and says where the
                # data ends.
                if all(is_forecast_target(d, today_year=today_year) for d in own_dates):
                    unprojected = dated
        ranks, restated = _ranks(part, query=query)
        consumed = {op.phrase for op in (*forecast, *ranks) if not _is_threshold(op.phrase)}
        consumed |= {phrase for phrase in restated if not _is_threshold(phrase)}
        future = any(date_target_year(d, today_year=today_year) is not None for d in own_dates)
        if phrase is not None and (posted_forecast or future):
            consumed.add(phrase)
        out.append(
            PartOperations(
                operations=(*forecast, *ranks, *share),
                dates=kept,
                consumed=frozenset(consumed),
                unprojected=unprojected,
            )
        )
    return out


def sibling_share_operations(parts: Sequence[ParsedPart]) -> list[tuple[Operation, ...]]:
    """For each of `parts`, the `share_of` its posted share or rate asks for when no
    published indicator has that form. The base is another part over the same scope:
    "health aid" posted as a share of "total aid" beside a part "aid" with the qualifier
    "total", both about Kenya. Or it is the part's own measure, told apart from the part by
    places alone (`_shares_its_measure`): "aid" from Germany to Ukraine posted as a share of
    "aid". Search computes no such share, so the operation spans the
    part's variable (`quantity.share_spans_variable`): the part binds as its plain amount,
    the posted form and base are set aside, and the answer says the share was not computed
    (`operation_not_applied`).

    A base naming a declared measure (`declared_measures_named`: "GDP", "GNI") is one
    published ratios divide by, so the published indicator wins and "debt to GDP" beside
    "GDP" asks for none. The base names a sibling by its measure, alone or with its
    qualifiers (`scope_text`), casefolded. The sibling must have the share's places,
    dates and sources (`_part_scope`), since a share of an amount about another place or
    year divides by nothing the share is about. A share whose base names neither,
    as "% of GNI", asks for none and reads the published share."""
    return [
        (Operation(verb="share_of", phrase=part.variable_text),)
        if _shares_its_measure(part)
        or _shares_a_sibling(part, [other for j, other in enumerate(parts) if j != i])
        else ()
        for i, part in enumerate(parts)
    ]


def _shares_its_measure(part: ParsedPart) -> bool:
    """Whether `part` is posted as a share of its own measure with nothing beside its places
    telling the two apart, so the whole is the measure over more places: "what share of
    Kenya's debt is owed to China". A published ratio divides by such a whole only for a kind
    of the measure, which a qualifier, a sector or a breakdown states."""
    quantity = part.quantity
    return (
        quantity is not None
        and quantity.base is not None
        and quantity.form in SHARE_FORMS
        and _folded(quantity.base) == _folded(part.variable_text)
        and not (part.qualifiers or part.purpose_codes or part.breakdowns)
        and not declared_measures_named(quantity.base)
    )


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


def with_operations(part: ParsedPart, operations: Sequence[Operation]) -> ParsedPart:
    """`part` posting `operations` after those it has. A forecast among them takes the dates it
    targets out of the part's dates and time text, so the part posted back reads the
    forecast as given over the years with data. `part` itself when `operations` is
    empty."""
    if not operations:
        return part
    update: dict[str, object] = {"operations": [*part.operations, *operations]}
    if any(op.verb == "forecast" for op in operations):
        year = current_year()

        def targeted(dates: Sequence[ExtractedDate]) -> bool:
            return bool(dates) and all(is_forecast_target(d, today_year=year) for d in dates)

        if part.dates:
            kept = [
                date
                for date in part.dates
                if not targeted(extracted_dates([date], current_year=year))
            ]
            update["dates"] = kept or None
        elif targeted(part_dates(part, current_year=year)):
            update["time_text"] = None
    return part.model_copy(update=update)


def with_forecast(part: InterpretedPart) -> InterpretedPart:
    """`part` asking for the forecast of a year that no source projects (`unprojected`) over the
    years with data: "aid to Ethiopia in 2030". Its restatement posts the forecast."""
    if (forecast := part.unprojected) is None:
        return part
    dates = without_forecast_targets(part.dates, today_year=current_year())
    restatement = part.restatement
    if restatement is not None:
        bare = restatement.model_copy(update={"operations": []})
        restatement = with_operations(bare, [forecast, *restatement.operations])
    return dataclasses.replace(
        part,
        dates=tuple(dates),
        date_request=dates_to_request(dates),
        operations=(forecast, *part.operations),
        restatement=restatement,
        unprojected=None,
    )
