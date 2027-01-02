"""Read the operations a request's parts ask for and do not post, since the parser contract states
none. All parts are read together, so a forecast one states is that part's alone. Cue words are
kept folded, in the five languages the parser serves.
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


# Words that rank.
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
# Words a ranked phrase may contain beside its cue, count and nouns.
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
_NUMBER_WORDS: frozenset[str] = _folded_set(
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "fifteen", "twenty", "fifty", "hundred",
    "tres", "cinco", "diez", "veinte", "trois", "cinq", "dix", "vingt", "três", "dez",
    "drei", "fünf", "zehn", "zwanzig", "tatu", "watatu", "tano", "watano", "kumi",
)  # fmt: skip
_PLACE_NOUNS: frozenset[str] = _folded_set(
    "country", "countries", "nation", "nations", "economy", "economies", "place", "places",
    "país", "países", "nación", "naciones", "economía", "economías", "pays", "nation",
    "économie", "économies", "nação", "nações", "economia", "economias", "Land", "Länder",
    "Staat", "Staaten", "nchi", "taifa", "mataifa",
)  # fmt: skip
_THRESHOLD_CUES: frozenset[str] = _folded_set(
    "above", "over", "below", "under", "exceeding", "exceeds", "exceeded", "than", "least",
    "most", "encima", "debajo", "superior", "inferior", "dessus", "dessous", "acima",
    "abaixo", "über", "unter", "mindestens", "höchstens", "zaidi", "chini", "angalau",  # codespell:ignore unter
)  # fmt: skip
# Projection words stay out: "debt service projections" names an indicator a publisher projects.
FORECAST_CUES: frozenset[str] = _folded_set(
    "forecast", "forecasts", "forecasted", "prediction", "predictions", "predicted",
    "pronóstico", "pronósticos", "predicción", "predicciones", "prévision", "prévisions",
    "prédiction", "previsão", "previsões", "Prognose", "Prognosen", "Vorhersage",
    "utabiri",
)  # fmt: skip


@dataclasses.dataclass(frozen=True, slots=True)
class _Words:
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
    words = [fold_word(word) for word in folded_words(phrase)]
    cued = [word for word in words if word in FORECAST_CUES]
    return bool(cued) and all(word in FORECAST_CUES or word in _RANK_FILLERS for word in words)


def _set_axis(part: ParsedPart, open_axes: Collection[RoleAxis]) -> OperationAxis | None:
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
    """The axis `phrase` ranks, or None. A party phrase does not rank a side an entity binds, and a
    threshold ranks only the set the part lists.
    """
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
    """Also returns phrases that ask for a rank the part already posts, which are not added again."""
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
    """A part's dates and the forecast it asks for. A part dated up to today's year asks for none,
    whatever its words, and the target years leave the dates.
    """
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
    """`consumed` qualifiers leave the bind's dropped phrases. A threshold's stays, since the bind
    reads it.
    """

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
    """The operations each of `parts` asks for and does not post.

    Forecasts are read only under `read`: a client's posted time is the window it fetches. A source
    may publish the future years, so a part dated wholly ahead keeps its dates and forecasts only
    where none does.
    """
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
                # A part that also names a year with data answers over both, and says where the data
                # ends.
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
    """The `share_of` each posted share or rate asks for where no published indicator has that form.
    The base is a sibling part over the same places, dates and sources. Search computes no such
    share, so the part binds as its amount and the answer says so. A base that is a declared
    measure asks for none, since the published indicator wins.
    """
    return [
        (Operation(verb="share_of", phrase=part.variable_text),)
        if _shares_its_measure(part)
        or _shares_a_sibling(part, [other for j, other in enumerate(parts) if j != i])
        else ()
        for i, part in enumerate(parts)
    ]


def _shares_its_measure(part: ParsedPart) -> bool:
    """A published ratio divides by such a whole only for a kind of the measure."""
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
    """A forecast takes its target dates out of the part, so a repost reads the forecast as given."""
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
