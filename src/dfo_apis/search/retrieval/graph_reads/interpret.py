"""Recall stage: detect candidate `StatVar`s and resolve entity names concurrently."""

from __future__ import annotations

import asyncio
import functools
import logging
import re
from collections.abc import Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from concurrent.futures import Future
from dataclasses import dataclass, replace

from pydantic import BaseModel, ConfigDict, Field

from dfo_apis.search.reading.matches.qualifier_lookup import (
    cross_vocabulary_codes,
)
from dfo_apis.search.reading.matches.qualifier_match import (
    read_by_vocabulary,
)
from dfo_apis.search.reading.matches.surface_resolution import resolve_names
from dfo_apis.search.retrieval.clients.graph import (
    UN_REFUSED,
    DetectedSV,
    Detection,
    EngineGraphClient,
    UnResolve,
    cut_hits,
    settled_un,
    stand_candidates,
    stand_in,
    with_reading_families,
)
from dfo_apis.search.retrieval.graph_reads.topics import is_topic_candidate
from dfo_apis.search.runtime.config import settings
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from dfo_data_tools.indexes.code_index.model.types import CodeRow
from dfo_data_tools.indexes.code_index.tokens import word_tokens
from dfo_data_tools.indexes.entity_resolution.resolver import EntityResolver
from dfo_data_tools.indexes.entity_resolution.types import Resolution, Resolved

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class PinnedResolved(Resolved):
    """A caller-pinned dcid, confirmed by type only. The caller's text is only the key it was pinned
    under, so it never overrides the graph label.
    """


# Room for the served code index's aliases and the one it replaced.
@functools.lru_cache(maxsize=2)
def _alias_pattern(aliases: tuple[str, ...]) -> re.Pattern[str] | None:
    if not aliases:
        return None
    return re.compile(r"\b(" + "|".join(map(re.escape, aliases)) + r")\b", re.IGNORECASE)


def _canonicalize_acronyms(text: str) -> str:
    """Expand the code index's aliases at word boundaries, for recall's variable query only."""
    if not settings().acronym_canonicalize:
        return text
    aliases = get_index().variable_aliases
    pattern = _alias_pattern(tuple(aliases))
    if pattern is None:
        return text
    return pattern.sub(lambda m: aliases[m.group(0).lower()], text)


class Recall(BaseModel):
    """Graph-backed recall: candidate SVs (dcid + score + type_of + sentence) and
    entity resolution.

    candidates is the single source of truth; candidate_svs and candidate_sv_scores
    are thin derived views kept so existing call sites (region/__init__.py, shape.py) that
    only need the dcid/score parallel lists stay unchanged.

    resolutions carries every entity name's own dfo_data_tools.indexes.entity_resolution.types.Resolution
    (Resolved, Group, Ambiguous, NotHeld, or NotFound) -- a hit or a miss,
    always present for every name in the entities recall() was called with,
    plus any pre_resolved name still carried over.
    region/phase_intake.py's _phase_resolve_places reads this
    result into the request's place sets (`ResolveState.place_sets`), which
    every later phase reads for the places a name binds.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    candidates: list[DetectedSV]  # descending by score (detect_svs's contract)
    resolutions: dict[str, Resolution]  # surface name → Resolution (hit or miss)
    # The resolve may still be running.
    un_leg: Future[UnResolve] = Field(default_factory=lambda: settled_un(()))
    # None reads as `candidates`.
    hits: list[DetectedSV] | None = None

    async def settle_un(self) -> None:
        await asyncio.wrap_future(self.un_leg)

    @property
    def un_candidates(self) -> list[DetectedSV]:
        """Raises `TimeoutError` while the resolve is running."""
        un = self.un_leg.result(timeout=0)
        return _above_recall_floor(un) if isinstance(un, tuple) else []

    @property
    def un_unavailable(self) -> bool:
        """Raises `TimeoutError` while the resolve is running."""
        return not isinstance(self.un_leg.result(timeout=0), tuple)

    @property
    def un_refused(self) -> bool:
        """Raises `TimeoutError` while the resolve is running."""
        return self.un_leg.result(timeout=0) is UN_REFUSED

    @property
    def candidate_svs(self) -> list[str]:
        return [c.dcid for c in self.candidates]

    @property
    def candidate_sv_scores(self) -> list[float]:
        return [c.score for c in self.candidates]


def _above_recall_floor(candidates: Sequence[DetectedSV]) -> list[DetectedSV]:
    floor = settings().recall_score_floor
    if floor <= 0:
        return list(candidates)
    # Topics are exempt: Topic expansion runs after this floor, so a dropped root would silently
    # lose its whole subtree.
    return [c for c in candidates if c.score >= floor or is_topic_candidate(c.dcid, c.type_of)]


def without_stated_words(
    text: str, index: CodeIndex, party_words: AbstractSet[str] = frozenset()
) -> tuple[str, frozenset[str]] | None:
    """`text` less the words datasets state of their rows and `party_words`, plus the words removed.
    None when it has none, or nothing else.

    The graph's text search matches variable names, so "Bilateral ODA" returns only indicators
    naming the word, never the tables that state it of every row.
    """
    stated = {
        word.word for dataset in index.datasets.values() for word in dataset.stated_words
    } | party_words
    tokens = word_tokens(text)
    removed = [token for token in tokens if token.text.casefold() in stated]
    if not removed or len(removed) == len(tokens):
        return None
    kept: list[str] = []
    position = 0
    for token in removed:
        kept.append(text[position : token.start])
        position = token.end
    kept.append(text[position:])
    return " ".join("".join(kept).split()), frozenset(token.text.casefold() for token in removed)


def states_a_word(
    dcid: str,
    words: AbstractSet[str],
    index: CodeIndex,
    party_words: AbstractSet[str] = frozenset(),
) -> bool:
    """An indicator the index has no row for states nothing."""
    row = index.statvar_by_dcid(dcid)
    return row is not None and any(
        declared.word in words and declared.measured_property == row.measured_property
        for provenance in row.datasets
        if provenance in index.datasets
        for declared in (
            *index.datasets[provenance].stated_words,
            *(
                named
                for named in index.datasets[provenance].party_words
                if named.word in party_words
            ),
        )
    )


def pooled_detection(
    first: Detection, second: Detection, joins: Callable[[str], bool]
) -> Detection:
    """`first` with the indicators of `second` that `joins` admits.

    The pool is not cut again, so it has up to twice `SEARCH_DETECT_K` hits: the two scores rate
    different texts. Rival rows of `second` do not join, and the UN leg is `first`'s.
    """
    catalogue = current_catalogue()

    def joining(svs: Sequence[DetectedSV]) -> list[DetectedSV]:
        return [
            sv
            for sv in svs
            if not sv.rival
            and (standing := stand_in(sv.dcid, catalogue=catalogue)) is not None
            and joins(standing)
        ]

    def union(ours: Sequence[DetectedSV], theirs: Sequence[DetectedSV]) -> tuple[DetectedSV, ...]:
        best: dict[str, DetectedSV] = {}
        for sv in (*ours, *joining(theirs)):
            held = best.get(sv.dcid)
            if held is None or (sv.rival, -sv.score) < (held.rival, -held.score):
                best[sv.dcid] = sv
        return tuple(sorted(best.values(), key=lambda sv: sv.score, reverse=True))

    hits = None
    if first.hits is not None or second.hits is not None:
        hits = union(
            first.candidates if first.hits is None else first.hits,
            second.candidates if second.hits is None else second.hits,
        )
    return replace(first, candidates=union(first.candidates, second.candidates), hits=hits)


async def detect(
    graph: EngineGraphClient,
    text: str,
    party_words: AbstractSet[str] = frozenset(),
    *,
    variable: str,
) -> Detection:
    """The graph's detection of `text`, widened in two ways.

    A text with a dataset-stated or party word is also searched without it, and rows are added for
    families that read a code `variable` names. A failure of either search raises.
    """
    index = get_index()
    unstated = without_stated_words(text, index, party_words)
    phrases = asyncio.to_thread(code_phrases, variable, index)
    if unstated is None:
        detection, read = await asyncio.gather(asyncio.to_thread(graph.detect_svs, text), phrases)
    else:
        rest, removed = unstated
        first, second, read = await asyncio.gather(
            asyncio.to_thread(graph.detect_svs, text),
            asyncio.to_thread(graph.detect_svs, rest),
            phrases,
        )
        detection = pooled_detection(
            first, second, lambda dcid: states_a_word(dcid, removed, index, party_words)
        )
    return _with_reading_families(detection, read, index)


def code_phrases(variable: str, index: CodeIndex) -> list[list[CodeRow]]:
    """The code rows each span of `variable` names, read as the bind phase reads them, so recall
    adds families for exactly the phrases later checks find.
    """
    (reading,) = read_by_vocabulary((variable,), index, get_measure_index(), vocabularies=())
    return [codes for span in reading.everywhere.spans if (codes := cross_vocabulary_codes(span))]


def _with_reading_families(
    detection: Detection, phrases: Sequence[Sequence[CodeRow]], index: CodeIndex
) -> Detection:
    if not phrases:
        return detection
    catalogue = current_catalogue()
    hits = detection.candidates if detection.hits is None else detection.hits
    widened = with_reading_families(hits, phrases=phrases, catalogue=catalogue, index=index)
    if len(widened) == len(hits):
        return detection
    return replace(
        detection, candidates=stand_candidates(widened, catalogue=catalogue), hits=widened
    )


def member_detection(members: Sequence[str]) -> Detection:
    catalogue = current_catalogue()
    pool = [
        DetectedSV(dcid=dcid, score=1.0, type_of="StatisticalVariable", sentence=None)
        for dcid in members
    ]
    hits = cut_hits(pool, catalogue=catalogue, detect_k=len(pool))
    return Detection(
        candidates=stand_candidates(hits, catalogue=catalogue), un=settled_un(()), hits=hits
    )


async def recall(
    variable: str,
    entities: list[str],
    *,
    graph: EngineGraphClient,
    resolver: EntityResolver,
    raw_query: str | None = None,
    pre_resolved: dict[str, Resolution] | None = None,
    entity_surfaces: Mapping[str, str] | None = None,
    members: Sequence[str] | None = None,
    party_words: AbstractSet[str] = frozenset(),
) -> Recall:
    """Recall candidate statistical variables and resolve entity names concurrently.

    `raw_query` overrides `variable` for graph detection, to add retrieval hints that do not
    constrain the population. `members`, the variables a publisher code names, are the candidates at
    score 1.0, and no resolver is asked. Results are unconfirmed until materialise reads the graph.
    """
    detect_query = raw_query or variable
    _pre = pre_resolved or {}
    cache_hits = {name: _pre[name] for name in entities if name in _pre}
    misses = [name for name in entities if name not in _pre]
    surfaces = entity_surfaces or {}

    canonical = _canonicalize_acronyms(detect_query)
    if members is not None:
        detection = member_detection(members)
        miss_resolutions = await resolve_names(misses, resolver=resolver, surfaces=surfaces)
    else:
        detection, miss_resolutions = await asyncio.gather(
            detect(graph, canonical, party_words, variable=variable),
            resolve_names(misses, resolver=resolver, surfaces=surfaces),
        )
    candidates = _above_recall_floor(detection.candidates)
    resolutions: dict[str, Resolution] = dict(cache_hits)
    resolutions.update(zip(misses, miss_resolutions, strict=True))
    for c in candidates:
        logger.debug(
            "recall candidate dcid=%s score=%.4f sentence=%r",
            c.dcid,
            c.score,
            c.sentence,
        )

    return Recall(
        candidates=candidates,
        resolutions=resolutions,
        un_leg=detection.un,
        hits=None if detection.hits is None else _above_recall_floor(detection.hits),
    )
