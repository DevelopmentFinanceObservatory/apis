"""Description-arc lookups: the fallback for misses from resolvekit or dcid mapping, and the
places that share a resolvekit hit's name.

The fallback tries Country, Continent, UNGeoRegion, then unrestricted description arcs. A rung
admits the candidates whose `name` or `alternateName` lists the normalised query. When none
does, it admits those that list it under `listing_key`, which folds dash, whitespace, soft
hyphen, and apostrophe spellings. An exact listing on any rung settles the text, and the text
leaves the later rungs. A text that no rung lists exactly takes its earliest folded match.
Keep every match for ambiguity handling. Description arcs avoid unrelated `name` matches from
`SDG_CounterpartEnum`, `Source`, `DebtFinancerEnum`, and EIA facilities.
Each rung batches remaining queries into one `resolve_by_arc` call, and one `node_names_many`
call when the arc answers any node."""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Mapping

from resolvekit.core.util import NormalizationError

from dfo_data_tools.indexes.entity_resolution.types import GraphLookup

_DESCRIPTION_ARC = "<-description->dcid"

# Apostrophe-like characters that fold to the straight apostrophe U+0027: U+2018, U+2019, U+02BC
# and U+FF07. The okina U+02BB is a letter, and the grave accent U+0060 and the acute accent
# U+00B4 are accents. All three stay as written.
_APOSTROPHES = str.maketrans(dict.fromkeys("\u2018\u2019\u02bc\uff07", "'"))
_SOFT_HYPHEN = str.maketrans("", "", "\u00ad")
_LISTING_TRANSLATION = _APOSTROPHES | _SOFT_HYPHEN
# The Unicode dash punctuation characters (category Pd in Unicode 16.0) and the minus sign U+2212
# (category Sm). tests/data_tools/indexes/entity_resolution/test_graph.py checks the set against `unicodedata`.
DASHES = (
    "\u002d\u058a\u05be\u1400\u1806\u2010\u2011\u2012\u2013\u2014\u2015\u2e17\u2e1a\u2e3a"
    "\u2e3b\u2e40\u2e5d\u301c\u3030\u30a0\ufe31\ufe32\ufe58\ufe63\uff0d\U00010d6e\U00010ead"
    "\u2212"
)
# A run of whitespace and dashes between two other characters reads as one space. A run at the
# start or end of the text stays as written.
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

    A rung admits the answering nodes that list a text under the supplied normaliser. An exact
    listing settles the text, and the text leaves the later rungs. A text with no exact listing
    on any rung takes the nodes that list it under `listing_key` on the earliest rung that has
    any. Treat
    `NormalizationError` as a miss. Normalize each distinct text and graph name once per rung.
    Results preserve each arc's candidate order.

    Pass the absolute monotonic `deadline` unchanged to graph reads. Propagate
    `GraphDeadlineExceededError` so partial rung results cannot look complete. Return each
    match's dcids and the indices admitted by `listing_key`."""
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
    """The other nodes that list each indexed text, beside the dcids `known` lists for it.

    Reads the fallback's last, unrestricted rung, which reaches the places resolvekit's packs
    leave out (the US state `geoId/13` beside the country Georgia). One `resolve_by_arc` call
    covers every text, and one `node_names_many` call follows only when the arc answers a node
    outside `known`. A text with no such node is left out. `deadline` follows
    `resolve_fallback`."""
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
    """The nodes `arc` answers for each text, outside `known`, in the arc's order, as
    `(exact, folded)`.

    `exact` has the nodes whose normalised names list the text. With `fold`, `folded` lists,
    for each text with no exact node, the nodes that list it under `listing_key`; otherwise it
    is empty. A text with neither is left out."""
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
    """Return the normalised text, or `None` when normalisation raises `NormalizationError`."""
    try:
        return normalize(text)
    except NormalizationError:
        return None


def listing_key(normalize: Callable[[str], str], text: str) -> str | None:
    """`text` under `normalize` and then `fold_listing`, or `None` when `normalize` raises
    `NormalizationError` or the text folds to nothing, as a lone soft hyphen U+00AD does."""
    return _fold_or_none(normalize_or_none(normalize, text))


def _fold_or_none(normalized: str | None) -> str | None:
    """`fold_listing` of normalised text, or `None` for a failed normalisation or an empty fold."""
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
