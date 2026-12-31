"""Read the scope a user states in words: explicit scope entries and the total intent.

Pure and deterministic: the same text always reads the same entries, which the response
cache's layer-2 keys rely on (`response_cache_keys.interpreted_key`, `parsed_key`).

Two axes are read:

- Provider scope. "bilateral" states `provider:bilateral`, as does "multilateral" under a
  negation or exclusion ("excluding multilateral", "not multilateral institutions",
  `negation.occurrence_negated`). "including multilateral" (also "incl.", "inclusive of",
  "plus", and "bilateral plus imputed multilateral") states `provider:inclusive`. Where
  "bilateral plus multilateral" names no imputed share, the part's dataset reads it as the dataset's option that sums the two lines (`provider.with_summed_provider`): the inclusive
  composite on the CRS and DAC2a, total ODA (`provider:contributions`) on DAC1. Words
  naming a provider's core contributions to the multilaterals, "multilateral ODA" (not
  "imputed multilateral ODA") or "to multilaterals" ("what share of US ODA goes to
  multilaterals"), state `provider:multilateral`, DAC1's multilateral ODA. A part whose
  provider table does not offer any such option drops that entry only where its answer reads the
  rows a dataset declares "multilateral" names, as DAC2a's flows from `DACMultilaterals` to
  a country do (`provider.without_unoffered_multilateral`). Elsewhere the entry is reported
  as not applied (`provider.unserved_provider_cause`). On an aid part, as on the CRS, the
  cause is `provider_not_offered`, which warns `stated_choice_not_applied`. On a part
  counting no provider scope, as climate finance or GNI, it is `axis_absent`, which warns
  nothing. Any
  other mention of "multilateral" ("multilateral development banks", "bilateral/multilateral", "aid from
  multilaterals", "including multilateral lenders") names a kind of provider and leaves the
  axis unstated, even beside a "bilateral".
- Measure basis. "net", "gross", "grant equivalent(s)" and "commitments" state their
  basis. The singular "commitment" is a pledge ("has the US kept its commitment") and
  states none. A word that heads another measure ("net worth", "gross national income", "ODA net
  of debt relief") states none.

A negated or excluded occurrence (`"not just gross disbursements"`, "non-bilateral") states
nothing. An axis whose words state two options ("both gross and net ODA", "commitments and
gross disbursements") is left unstated, since the text asks for both and neither is the
scope. "total" ("total health aid", `"totalled across donors"`) states the total intent the
provider default reads. It is a fact about the request and sits outside the entries.

A phrase naming only the provider scope ("including
imputed multilateral", "not including multilateral") leaves the text a part's binders and
qualifier matching read, and the raw-text door's dropped phrases (`without_scope_phrases`),
so its words bind the scope alone. It stays where the part's words state no provider entry,
and a dropped phrase stays on a request of several parts.

Which text a part is read from is the door's choice (`part_scope_intakes`): a request of one
part reads the user's message, then the part's text for an axis the message does not mention,
and a request of several reads each part's text, so each part's words stay with that part.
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
from dfo_apis.search.runtime import durable_memo
from dfo_apis.search.scope.state import ScopeIntake
from dfo_apis.search.scope.vocabulary import measure_basis_option_id, provider_option_id
from dfo_data_tools.indexes.code_index.model.scope_conventions import MeasureBasis

# Words that, after a basis word, make it part of another measure ("net worth", "gross
# national income", "net of debt relief") or a verb ("net the two"), so it states no basis.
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
# A basis word, also where the text leaves it out ("not net") or it states none.
_BASIS_MENTION = re.compile(r"\b(?:net|gross|grant[\s-]+equivalents?|commitments)\b", re.IGNORECASE)
# Nouns that, after "multilateral", name a kind of provider ("including multilateral
# development banks", "plus multilateral lenders"), so the phrase states no scope.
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
# `bilateral` and `imputed` mark the phrase summing the bilateral and multilateral lines
# with no imputed share named ("bilateral plus multilateral"), which each dataset reads as
# its option summing the two (`StatedScope.sums_providers`).
_INCLUSIVE = re.compile(
    r"\b(?P<bilateral>bilateral\s+)?(?:including|incl\b\.?|inclusive\s+of|plus)\s+"
    r"(?:the\s+)?(?P<imputed>imputed\s+)?multilaterals?\b" + _heads(_PROVIDER_HEADS),
    re.IGNORECASE,
)
# Words naming a provider's core contributions to the multilaterals, DAC1's multilateral ODA:
# "multilateral ODA", short of DAC2a's "imputed multilateral ODA", and "to multilaterals".
_MULTILATERAL_ROW = re.compile(
    r"(?<!imputed\s)\bmultilateral\s+(?:oda|official\s+development\s+assistance)\b"
    r"|\bto\s+(?:the\s+)?multilaterals\b" + _heads(_PROVIDER_HEADS),
    re.IGNORECASE,
)
_TOTAL = re.compile(r"\btotal(?:s|led|ed|ling|ing)?\b", re.IGNORECASE)
_CUE_REACH_WORDS = 3
# Words that ask about the future or about projections, read with accents folded: English,
# French and Spanish. "due" counts as a payment falling due, and "due to" (a cause) is excluded. French
# "perspectives" is also English (`"the perspectives of donors"`), so it counts only beside a
# French word: a determiner before it or a preposition or adjective after it.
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
    """What one text states of its scope: an explicit entry per axis it states, in axis
    order, each with the words it was read from as a text origin, whether it asks for a
    total, and whether its provider entry sums the bilateral and multilateral lines naming
    no imputed share (`ScopeIntake.sums_providers`). `mentioned` holds each axis the text
    speaks of, one it leaves unstated included ("net or gross", "not net"). `mentions` lists every
    provider option the text names, in order of first occurrence, read before the collapse that leaves an
    axis stating two options without an entry ("bilateral aid as a share of aid including
    imputed multilateral" has no entry and mentions `provider:bilateral` and
    `provider:inclusive`). It is empty where a mention of a kind of provider leaves the axis
    unstated. `named_years` lists the calendar years the text names (`time_bind.scan_named_years`),
    and `projection` is whether it asks about the future (`_PROJECTION`). All three are readings
    for clients and do not enter the response cache key."""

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
    """The explicit scope entries, total intent, named years and projection intent `text`
    states (see the module docstring). `current_year` resolves "last year" and its kin and
    is the UTC year when omitted."""
    if current_year is None:
        current_year = durable_memo.today().year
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
    """The provider options `text` states, or None when a mention of "multilateral" names a
    kind of provider, which leaves the axis unstated. A mention inside words naming DAC1's
    multilateral ODA (`_MULTILATERAL_ROW`) states it, read from those words."""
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
    """`text` less each phrase that states the provider entry the part's `intake` read from
    its words: the inclusive scope ("including imputed multilateral", "bilateral plus imputed
    multilateral") for a `provider:inclusive` entry or, negated, the bilateral one ("not
    including multilateral") for a `provider:bilateral` entry. Whitespace collapses around
    them, and the result is empty when nothing else is left. Every other phrase stays, and
    `text` is itself when no phrase goes. Words stating two provider options ("bilateral aid
    including imputed multilateral") state no entry, and a phrase another part's words state
    is not this part's, so each stays, reaches the binders and the dropped-qualifier warning,
    and the part says what it did not apply.

    Such a phrase contributes only its provider-scope entry. Left in the text, its words would read
    again as code terms ("imputed" names DAC2a's imputed multilateral aid type), which the
    part's tables do not publish. The other scope words stay: "bilateral", "net", "gross" and
    "commitments" also name measures and parties outside the scope axes ("net FDI
    inflows", "bilateral creditors")."""
    spans = scope_phrase_spans(text, intake)
    if not spans:
        return text
    rest = text
    for start, end in reversed(spans):
        rest = f"{rest[:start]} {rest[end:]}"
    return " ".join(rest.split())


def scope_phrase_spans(text: str, intake: ScopeIntake | None) -> list[tuple[int, int]]:
    """The character ranges of `text` that `without_scope_phrases` removes, in order."""
    stated = _stated_provider(intake)
    spans: list[tuple[int, int]] = []
    for m in _INCLUSIVE.finditer(text):
        negated = occurrence_negated(text, m.start(), m.end())
        if provider_option_id("bilateral" if negated else "inclusive") == stated:
            spans.append((negation_start(text, m.start()) if negated else m.start(), m.end()))
    return spans


def _stated_provider(intake: ScopeIntake | None) -> str | None:
    """The option of the explicit provider entry `intake` read from the part's words, None
    when it contains none."""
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
    """Where the negation or exclusion before `text[start:]` begins, within its reach;
    `start` itself when there is none, or for a fused "non"."""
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

    A request of one part reads `message`, or the part's text when there is none; a
    request of several reads each part's text. The text is read normalised
    (`normalise.normalise_query`), and every text origin of the part indexes it
    (`ScopeIntake.text`), so requests the response cache serves alike (layer 1 by the
    normalised query, layer 2 by a single part's whitespace-collapsed query or by each
    part's text) point at the same words. A message in another language can state an axis these
    English patterns do not read ("APD nette"), so an axis the message does not
    mention is read from the part's text, which its reader writes in English. `unblanked` is the
    message with what it leaves out, whose words are mentions too. Every part also
    takes every `carried` entry, which attaches to it by axis and concept once its binders have run
    (`ScopeState.attached`)."""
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
    """`stated` with the entries `part` states on `axes`, whose words the text of `stated` does
    not hold (`TextOrigin`)."""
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
    """`intake` as the response cache key states it, every entry whole, since its origin
    reaches the answer, and `sums_providers` where it is set, since it moves the provider
    option a dataset settles. None when it posts nothing."""
    if not intake.entries and not intake.total:
        return None
    return {
        "entries": [entry.model_dump(mode="json") for entry in intake.entries],
        "total": intake.total,
        **({"sums_providers": True} if intake.sums_providers else {}),
    }
