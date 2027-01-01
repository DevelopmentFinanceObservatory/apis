"""Read the scope a user states in words: explicit entries and the total intent.

Pure and deterministic, which the response cache's layer-2 key relies on. A negated occurrence
states nothing, and an axis stating two options is left unstated. "multilateral" before a kind of
provider names no scope. A request of one part reads the user's message first; several parts read
each part's text.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, replace

from dfo_apis.search.models.spec.scope import Entry, TextOrigin
from dfo_apis.search.models.terms.vocab import SCOPE_AXES, ScopeAxis
from dfo_apis.search.reading.words.function_words import NEGATION_CUE
from dfo_apis.search.reading.words.negation import occurrence_negated
from dfo_apis.search.reading.words.normalise import normalise_query
from dfo_apis.search.reading.words.time_bind import fold_accents, scan_named_years
from dfo_apis.search.runtime import request_clock
from dfo_apis.search.scope.state import ScopeIntake
from dfo_apis.search.scope.vocabulary import measure_basis_option_id, provider_option_id
from dfo_data_tools.indexes.code_index.model.scope_conventions import MeasureBasis

# Words that make a basis word part of another measure or a verb ("net worth", "net the two").
_NET_HEADS = (
    "of",
    "the",
    "them",
    "it",
    "out",
    "off",
    "debt",
    "worth",
    "income",
    "national",
    "migration",
    "zero",
    "enrolment",
    "enrollment",
    "exports",
    "imports",
    "lending",
    "savings",
    "assets",
    "present",
    "primary",
)
_GROSS_HEADS = (
    "domestic",
    "national",
    "capital",
    "fixed",
    "enrolment",
    "enrollment",
    "savings",
    "income",
)


def _heads(words: Sequence[str]) -> str:
    return r"(?!\s+(?:" + "|".join(words) + r")\b)"


_BASIS_WORDS: tuple[tuple[re.Pattern[str], MeasureBasis], ...] = (
    (re.compile(r"\bgrant[\s-]+equivalents?\b", re.IGNORECASE), "grant_equivalent"),
    (re.compile(r"\bnet\b" + _heads(_NET_HEADS), re.IGNORECASE), "net"),
    (re.compile(r"\bgross\b" + _heads(_GROSS_HEADS), re.IGNORECASE), "gross"),
    (re.compile(r"\bcommitments\b", re.IGNORECASE), "commitments"),
)
_BASIS_MENTION = re.compile(r"\b(?:net|gross|grant[\s-]+equivalents?|commitments)\b", re.IGNORECASE)
# Nouns that, after "multilateral", name a kind of provider, so it states no scope.
_PROVIDER_HEADS = (
    "development",
    "banks?",
    "institutions?",
    "organi[sz]ations?",
    "agency",
    "agencies",
    "bodies",
    "donors?",
    "creditors?",
    "lenders?",
    "funds?",
    "providers?",
    "partners?",
)
_BILATERAL = re.compile(r"\bbilateral\b", re.IGNORECASE)
_MULTILATERAL = re.compile(r"\bmultilaterals?\b", re.IGNORECASE)
# `bilateral` and `imputed` mark the phrase that sums both lines with no imputed share.
_INCLUSIVE = re.compile(
    r"\b(?P<bilateral>bilateral\s+)?(?:including|incl\b\.?|inclusive\s+of|plus)\s+"
    r"(?:the\s+)?(?P<imputed>imputed\s+)?multilaterals?\b" + _heads(_PROVIDER_HEADS),
    re.IGNORECASE,
)
# A provider's core contributions, short of DAC2a's "imputed multilateral ODA".
_MULTILATERAL_ROW = re.compile(
    r"(?<!imputed\s)\bmultilateral\s+(?:oda|official\s+development\s+assistance)\b"
    r"|\bto\s+(?:the\s+)?multilaterals\b" + _heads(_PROVIDER_HEADS),
    re.IGNORECASE,
)
_TOTAL = re.compile(r"\btotal(?:s|led|ed|ling|ing)?\b", re.IGNORECASE)
_CUE_REACH_WORDS = 3
# "due to" is a cause, so excluded. French "perspectives" is also English, so it needs a French word
# beside it.
_PROJECTION = re.compile(
    r"\b(?:projected|projections?|expected|forecasts?|forecasted|outlook"
    r"|will\s+(?:pay|owe|be|receive|spend|need|cost)|due(?!\s+to\b)"
    r"|projete(?:e|es|s)?|previsions?|prevu(?:e|es|s)?|attendu(?:e|es|s)?"
    r"|(?:les|des|nos|vos|ses|leurs|quelles)\s+perspectives"
    r"|perspectives\s+(?:de|du|des|pour|economiques|budgetaires|financieres)"
    r"|perspectives\s+d['\u2019]"
    r"|sera|seront|devra|devront"
    r"|proyectad[oa]s?|proyecc?ion(?:es)?|previst[oa]s?|esperad[oa]s?|pronosticos?"
    r"|perspectivas|seran|pagara|pagaran)(?:\b|(?<=['\u2019]))",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class StatedScope:
    """What one text states of its scope.

    `mentions` lists every provider option named, before an axis stating two is dropped.
    `named_years` and `projection` are for clients and stay out of the response cache key.
    """

    entries: tuple[Entry, ...] = ()
    total: bool = False
    sums_providers: bool = False
    mentioned: frozenset[ScopeAxis] = frozenset()
    mentions: tuple[str, ...] = ()
    named_years: tuple[int, ...] = ()
    projection: bool = False


@dataclass(frozen=True, slots=True)
class _Stated:
    option_id: str
    start: int
    end: int
    sums: bool = False


def read_stated_scope(text: str, *, current_year: int | None = None) -> StatedScope:
    """`current_year` resolves "last year" and defaults to the UTC year."""
    if current_year is None:
        current_year = request_clock.today().year
    stated: dict[ScopeAxis, list[_Stated] | None] = {
        "measure_basis": _basis_stated(text),
        "provider": _provider_stated(text),
    }
    entries = []
    sums_providers = False
    for axis in SCOPE_AXES:
        found = stated.get(axis)
        if not found or len({s.option_id for s in found}) != 1:
            continue
        first = min(found, key=lambda s: s.start)
        origin = TextOrigin(text=text[first.start : first.end], start=first.start, end=first.end)
        entries.append(
            Entry(axis=axis, option_id=first.option_id, provenance="explicit", origin=origin)
        )
        sums_providers = sums_providers or first.sums
    total = any(not occurrence_negated(text, m.start(), m.end()) for m in _TOTAL.finditer(text))
    mentions = tuple(
        dict.fromkeys(s.option_id for s in sorted(stated["provider"] or (), key=lambda s: s.start))
    )
    return StatedScope(
        entries=tuple(entries),
        total=total,
        sums_providers=sums_providers,
        mentioned=frozenset(axis for axis, found in stated.items() if found or found is None).union(
            ["measure_basis"] if _BASIS_MENTION.search(text) else []
        ),
        mentions=mentions,
        named_years=tuple(scan_named_years(text, current_year=current_year)),
        projection=_PROJECTION.search(fold_accents(text)) is not None,
    )


def _basis_stated(text: str) -> list[_Stated]:
    return [
        _Stated(measure_basis_option_id(basis), m.start(), m.end())
        for pattern, basis in _BASIS_WORDS
        for m in pattern.finditer(text)
        if not occurrence_negated(text, m.start(), m.end())
    ]


def _provider_stated(text: str) -> list[_Stated] | None:
    """None when "multilateral" names a kind of provider, leaving the axis unstated."""
    inclusive = list(_INCLUSIVE.finditer(text))
    found = [
        _Stated(provider_option_id("bilateral"), negation_start(text, m.start()), m.end())
        if occurrence_negated(text, m.start(), m.end())
        else _Stated(
            provider_option_id("inclusive"),
            m.start(),
            m.end(),
            sums=m.group("bilateral") is not None and m.group("imputed") is None,
        )
        for m in inclusive
    ]

    def within_inclusive(start: int) -> bool:
        return any(m.start() <= start < m.end() for m in inclusive)

    for m in _BILATERAL.finditer(text):
        if within_inclusive(m.start()) or occurrence_negated(text, m.start(), m.end()):
            continue
        found.append(_Stated(provider_option_id("bilateral"), m.start(), m.end()))
    rows = list(_MULTILATERAL_ROW.finditer(text))
    for m in _MULTILATERAL.finditer(text):
        if within_inclusive(m.start()):
            continue
        if occurrence_negated(text, m.start(), m.end()):
            found.append(
                _Stated(provider_option_id("bilateral"), negation_start(text, m.start()), m.end())
            )
            continue
        row = next((r for r in rows if r.start() <= m.start() < r.end()), None)
        if row is None:
            return None
        found.append(_Stated(provider_option_id("multilateral"), row.start(), row.end()))
    return found


def without_scope_phrases(text: str, intake: ScopeIntake | None) -> str:
    """`text` less each phrase that states the provider entry `intake` read.

    Left in, its words would be read again as code terms ("imputed" names a DAC2a aid type). Phrases
    that state no entry stay, so the part can say what it did not apply.
    """
    spans = scope_phrase_spans(text, intake)
    if not spans:
        return text
    rest = text
    for start, end in reversed(spans):
        rest = f"{rest[:start]} {rest[end:]}"
    return " ".join(rest.split())


def scope_phrase_spans(text: str, intake: ScopeIntake | None) -> list[tuple[int, int]]:
    stated = _stated_provider(intake)
    spans: list[tuple[int, int]] = []
    for m in _INCLUSIVE.finditer(text):
        negated = occurrence_negated(text, m.start(), m.end())
        if provider_option_id("bilateral" if negated else "inclusive") == stated:
            spans.append((negation_start(text, m.start()) if negated else m.start(), m.end()))
    return spans


def _stated_provider(intake: ScopeIntake | None) -> str | None:
    return next(
        (
            entry.option_id
            for entry in (intake.entries if intake is not None else ())
            if entry.axis == "provider"
            and entry.provenance == "explicit"
            and isinstance(entry.origin, TextOrigin)
        ),
        None,
    )


def negation_start(text: str, start: int) -> int:
    """A fused "non" returns `start` itself."""
    words = list(re.finditer(r"[\w']+", text[:start]))
    window_start = words[-_CUE_REACH_WORDS].start() if len(words) >= _CUE_REACH_WORDS else 0
    cues = list(NEGATION_CUE.finditer(text, window_start, start))
    return cues[-1].start() if cues else start


def part_scope_intakes(
    *,
    message: str | None,
    part_texts: Sequence[str],
    carried: Sequence[Entry] = (),
    unblanked: str | None = None,
) -> list[ScopeIntake]:
    """The scope each part is posted with, in part order.

    The text is read normalised and origins index it, so requests the cache serves alike point at
    the same words. An axis a non-English message does not mention is read from the part's text,
    which its reader writes in English.
    """
    raw = [message] if len(part_texts) == 1 and message is not None else part_texts
    intakes = []
    for text, part_text in zip(map(normalise_query, raw), part_texts, strict=True):
        stated = read_stated_scope(text)
        if raw is not part_texts:
            whole = read_stated_scope(normalise_query(unblanked or text))
            unread = {*SCOPE_AXES} - whole.mentioned - {entry.axis for entry in carried}
            stated = _with_axes_of(stated, read_stated_scope(normalise_query(part_text)), unread)
        intakes.append(
            ScopeIntake(
                entries=(*stated.entries, *carried),
                total=stated.total,
                sums_providers=stated.sums_providers,
                text=text,
            )
        )
    return intakes


def _with_axes_of(
    stated: StatedScope, part: StatedScope, axes: AbstractSet[ScopeAxis]
) -> StatedScope:
    added = [
        entry.model_copy(update={"origin": entry.origin.model_copy(update={"start": 0, "end": 0})})
        for entry in part.entries
        if entry.axis in axes
    ]
    return replace(
        stated,
        entries=tuple(
            sorted((*stated.entries, *added), key=lambda entry: SCOPE_AXES.index(entry.axis))
        ),
        sums_providers=stated.sums_providers
        or (part.sums_providers and any(entry.axis == "provider" for entry in added)),
    )


def intake_key_document(intake: ScopeIntake) -> dict[str, object] | None:
    """`sums_providers` is keyed because it moves the provider option a dataset settles."""
    if not intake.entries and not intake.total:
        return None
    return {
        "entries": [entry.model_dump(mode="json") for entry in intake.entries],
        "total": intake.total,
        **({"sums_providers": True} if intake.sums_providers else {}),
    }
