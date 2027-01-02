"""Description-arc lookups: the fallback for misses, and places sharing a resolvekit hit's name.

The ladder tries Country, Continent, UNGeoRegion, then unrestricted description arcs, which avoid
unrelated `name` matches from enums and facilities. An exact listing on any rung settles a text.
Otherwise it takes its earliest match under `listing_key`, which folds dash, whitespace, soft hyphen
and apostrophe spellings. Every match is kept for ambiguity handling.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Mapping

from resolvekit.core.util import NormalizationError

from dfo_data_tools.indexes.entity_resolution.types import GraphLookup

_DESCRIPTION_ARC = "<-description->dcid"

# The okina U+02BB is a letter, and U+0060 and U+00B4 are accents, so all three stay.
_APOSTROPHES = str.maketrans(dict.fromkeys("\u2018\u2019\u02bc\uff07", "'"))
_SOFT_HYPHEN = str.maketrans("", "", "\u00ad")
_LISTING_TRANSLATION = _APOSTROPHES | _SOFT_HYPHEN
# Unicode category Pd and the minus sign U+2212. A test checks the set against `unicodedata`.
DASHES = (
    "\u002d\u058a\u05be\u1400\u1806\u2010\u2011\u2012\u2013\u2014\u2015\u2e17\u2e1a\u2e3a"
    "\u2e3b\u2e40\u2e5d\u301c\u3030\u30a0\ufe31\ufe32\ufe58\ufe63\uff0d\U00010d6e\U00010ead"
    "\u2212"
)
# A run at the start or end of the text stays as written.
_SEPARATOR_CHARS = "\\s" + re.escape(DASHES)
_INNER_SEPARATORS = re.compile(
    f"(?<=[^{_SEPARATOR_CHARS}])[{_SEPARATOR_CHARS}]+(?=[^{_SEPARATOR_CHARS}])"
)


_LADDER_ARCS: tuple[str, ...] = (
    "<-description{typeOf:Country}->dcid",
    "<-description{typeOf:Continent}->dcid",
    "<-description{typeOf:UNGeoRegion}->dcid",
    _DESCRIPTION_ARC,
)


def resolve_fallback(
    graph: GraphLookup,
    texts: Mapping[int, str],
    *,
    normalize: Callable[[str], str],
    deadline: float | None = None,
) -> tuple[dict[int, tuple[str, ...]], frozenset[int]]:
    """Resolve indexed texts through the fallback ladder.

    `NormalizationError` is a miss. `GraphDeadlineExceededError` propagates, so partial results
    cannot look complete. Returns the matched dcids and the indices admitted by `listing_key`.
    """
    remaining: dict[int, str] = dict(texts)
    found: dict[int, tuple[str, ...]] = {}
    first_folded: dict[int, tuple[str, ...]] = {}
    for arc in _LADDER_ARCS:
        if not remaining:
            break
        exact, folded = _listing_nodes(
            graph, arc, remaining, known={}, normalize=normalize, fold=True, deadline=deadline
        )
        found |= exact
        for index, dcids in folded.items():
            first_folded.setdefault(index, dcids)
        remaining = {index: text for index, text in remaining.items() if index not in exact}
    folded_only = {index: dcids for index, dcids in first_folded.items() if index in remaining}
    return found | folded_only, frozenset(folded_only)


def resolve_sharing(
    graph: GraphLookup,
    texts: Mapping[int, str],
    *,
    known: Mapping[int, Collection[str]],
    normalize: Callable[[str], str],
    deadline: float | None = None,
) -> dict[int, tuple[str, ...]]:
    """The other nodes listing each text, outside `known`, from the unrestricted rung, which reaches
    places resolvekit's packs leave out (US state `geoId/13` beside Georgia). A text with none is
    left out.
    """
    exact, _ = _listing_nodes(
        graph,
        _DESCRIPTION_ARC,
        texts,
        known=known,
        normalize=normalize,
        fold=False,
        deadline=deadline,
    )
    return exact


def _listing_nodes(
    graph: GraphLookup,
    arc: str,
    texts: Mapping[int, str],
    *,
    known: Mapping[int, Collection[str]],
    normalize: Callable[[str], str],
    fold: bool,
    deadline: float | None,
) -> tuple[dict[int, tuple[str, ...]], dict[int, tuple[str, ...]]]:
    """Returns `(exact, folded)` by text, in the arc's order. `folded` is filled only with `fold`,
    and only for texts with no exact node.
    """
    names = list(dict.fromkeys(texts.values()))
    answers = graph.resolve_by_arc(names, arc=arc, deadline=deadline)
    answered: dict[int, list[str]] = {
        index: [dcid for dcid in answers.get(text) or [] if dcid not in known.get(index, ())]
        for index, text in texts.items()
    }
    answered_dcids = dict.fromkeys(dcid for dcids in answered.values() for dcid in dcids)
    if not answered_dcids:
        return {}, {}
    node_names = graph.node_names_many(list(answered_dcids), deadline=deadline)
    distinct_strings = set(names) | {
        name for names_for_dcid in node_names.values() for name in names_for_dcid
    }
    normalized = {value: normalize_or_none(normalize, value) for value in distinct_strings}
    folded_keys = {value: _fold_or_none(key) for value, key in normalized.items()} if fold else {}

    def listed_under(keys: Mapping[str, str | None], index: int, text: str) -> tuple[str, ...]:
        key = keys.get(text)
        if key is None:
            return ()
        return tuple(
            dcid
            for dcid in answered[index]
            if any(keys[name] == key for name in node_names.get(dcid, ()))
        )

    exact: dict[int, tuple[str, ...]] = {}
    folded: dict[int, tuple[str, ...]] = {}
    for index, text in texts.items():
        if listed := listed_under(normalized, index, text):
            exact[index] = listed
        elif listed := listed_under(folded_keys, index, text):
            folded[index] = listed
    return exact, folded


def normalize_or_none(normalize: Callable[[str], str], text: str) -> str | None:
    try:
        return normalize(text)
    except NormalizationError:
        return None


def listing_key(normalize: Callable[[str], str], text: str) -> str | None:
    """`None` also when the text folds to nothing, as a lone soft hyphen does."""
    return _fold_or_none(normalize_or_none(normalize, text))


def _fold_or_none(normalized: str | None) -> str | None:
    return None if normalized is None else fold_listing(normalized) or None


def fold_listing(normalized: str) -> str:
    """Fold normalised text so dash, whitespace, soft hyphen, and apostrophe spellings of one
    listed name compare equal.

    Each run of whitespace and `DASHES` between two other characters reads as one space, so
    "Taita-Taveta County" folds as "Taita\u2013Taveta County" does and "Trans Nzoia County" as
    "Trans-Nzoia county" does. U+2018, U+2019, U+02BC and U+FF07 read as the straight apostrophe
    U+0027. The soft hyphen U+00AD is removed. A run at either end of the text stays as written,
    so "Guinea-" and "Guinea" fold apart."""
    return _INNER_SEPARATORS.sub(" ", normalized.translate(_LISTING_TRANSLATION))
