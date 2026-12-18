"""Find the countries a parser reading names that its query does not (`unsupported_entities`).

The parser writes every place under its English name with the spelling fixed, so an entity's
text need not appear in the query. A badly misspelt name can then come back as a confident,
wrong country: a GNI question with "Bangladesh" and two other words misspelt read as Canada.
This module checks that hazard, a swapped country, and nothing else.

An entity text is checked only when resolvekit's geo modules (`shared.GEO_MODULE_IDS`, the
modules the entity resolver reads its places from) resolve it to a country by an exact
match. Regions, groups and organisations ("World", "Sub-Saharan Africa", "World Bank") pass
unchecked. A country entity is supported when one of these rules matches:

1. Its words appear in the query, casing, accents and punctuation aside.
2. A span of the query is one of the names those modules store for the country, in any
   language ("Kenia", "Allemagne", "Viet Nam"). A stored name of three letters or fewer
   counts only in capitals and as written, so the ISO2 alias "IN" is not the word "in".
3. A span of the query is the country's ISO3 code in capitals ("KEN"). A lowercase code
   counts only in a keyword query of at most `_KEYWORD_QUERY_TOKENS` words ("ken gdp"),
   since "sur", "est", "com" and "cod" are ordinary words in a sentence.
4. A span of the query resolves to the same country id, by an exact match or resolvekit's
   name search. Its fuzzy tier does not count. Spelling correction covers typos
   ("bangladseh"), and name search the demonyms it stores ("Canadian", "Swedish"). A code
   match counts only for a span in capitals.
5. A word of the query is the country's demonym by the whole-name rule (`_demonyms`): the
   one-word name, or the name less a final vowel or "y", plus a demonym suffix ("German",
   "Chinese", "Kenyan"). A word inside a span that resolves exactly to another country does
   not count, so "Nigerian" (Nigeria) does not support Niger and "Dominican Republic" does
   not support Dominica.

Resolvekit's stores are thread-affine, so one dedicated worker thread opens the resolver
and runs every check (`_executor`), as `shared.SharedResolver` runs its jobs. The app opens
it at startup (`warm`). A check stops
at `GUARD_BUDGET_S` or the request's deadline, whichever comes first, and raises
`GuardTimeout`.

Known misses, which send a correct reading to the fallback: demonyms resolvekit does not
store and the whole-name rule cannot build ("Dutch", "British").
"""

from __future__ import annotations

import asyncio
import os
import re
import threading
import time
import unicodedata
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

from resolvekit import Resolver
from resolvekit.core.api import RoutingMode
from resolvekit.core.model.result import MatchTier, ResolutionResult

from dfo_apis.search.runtime.clients.parser_contract import Target
from dfo_data_tools.indexes.entity_resolution.shared import GEO_MODULE_IDS

GUARD_BUDGET_S = 0.15
"""The most a check may take. Past it the read falls back, with time left for the fallback."""

_COUNTRY = "geo.country"
_EXACT = frozenset({MatchTier.EXACT_NAME, MatchTier.EXACT_CODE})
_MAX_SPAN_TOKENS = 4
"""The most query words a span joins: every country name the rules need to see but "the
Democratic Republic of the Congo" is this short or shorter."""
_SHORT_NAME = 3
_KEYWORD_QUERY_TOKENS = 3
_DEMONYM_SUFFIXES = ("", "n", "an", "ian", "ese", "ish", "i")
_MIN_DEMONYM = 5
_TOKEN = re.compile(r"\w+")


class GuardTimeout(TimeoutError):
    """The check ran out of its budget or the request's deadline."""


@dataclass(frozen=True, slots=True)
class _Country:
    entity_id: str
    canonical: str
    names: frozenset[str]
    iso3: str | None


@dataclass(frozen=True, slots=True)
class _Span:
    text: str
    first: int
    last: int


_executor_lock = threading.Lock()
_pool: ThreadPoolExecutor | None = None
_worker_resolver: Resolver | None = None
"""Opened and read on the worker thread alone."""


def _executor() -> ThreadPoolExecutor:
    global _pool
    with _executor_lock:
        if _pool is None:
            _pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="entity-guard")
        return _pool


def warm() -> Future[Resolver]:
    """Open the guard's resolver on its worker now, so no read pays for the open within its
    budget. The app's lifespan calls it at startup."""
    return _executor().submit(_resolver)


def _resolver() -> Resolver:
    """The worker's resolver over the geo modules, opened offline on first use as
    `shared._build_memberships` opens the shared one."""
    global _worker_resolver
    if _worker_resolver is None:
        os.environ["RESOLVEKIT_OFFLINE"] = "1"
        _worker_resolver = Resolver.lite(
            module_ids=list(GEO_MODULE_IDS),
            routing_mode=RoutingMode.EXPLICIT,
            cache_size=0,
            warm=False,
        )
    return _worker_resolver


def _fold(text: str) -> str:
    """`text` casefolded, accents dropped and punctuation marks read as spaces."""
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    kept = (
        " " if unicodedata.category(char)[0] in "PZS" else char
        for char in decomposed
        if not unicodedata.combining(char)
    )
    return " ".join("".join(kept).split())


def _in_query(text: str, query: str) -> bool:
    """Whether `text`'s words appear in `query` in order (rule 1)."""
    return f" {_fold(text)} " in f" {_fold(query)} "


def _spans(query: str) -> list[_Span]:
    """Every run of one to `_MAX_SPAN_TOKENS` words of `query`, as the query writes it, once."""
    tokens = list(_TOKEN.finditer(query))
    seen: dict[str, _Span] = {}
    for start, first in enumerate(tokens):
        for offset, last in enumerate(tokens[start : start + _MAX_SPAN_TOKENS]):
            text = query[first.start() : last.end()]
            seen.setdefault(text, _Span(text, start, start + offset))
    return list(seen.values())


def _demonyms(name: str) -> frozenset[str]:
    """The demonyms the whole-name rule builds for a one-word country name (rule 5)."""
    folded = _fold(name)
    if not folded or " " in folded:
        return frozenset()
    stems = {folded} | ({folded[:-1]} if folded[-1] in "aeiouy" else set())
    forms = {stem + suffix for stem in stems for suffix in _DEMONYM_SUFFIXES}
    return frozenset(form for form in forms - {folded} if len(form) >= _MIN_DEMONYM)


class _Check:
    """One read's check, run on the worker: resolutions memoised per text, and a clock."""

    def __init__(self, query: str, until: float) -> None:
        self.query = query
        self.until = until
        self.spans = _spans(query)
        self.words = _TOKEN.findall(query)
        self._memo: dict[str, ResolutionResult] = {}

    def _resolve(self, text: str) -> ResolutionResult:
        found = self._memo.get(text)
        if found is None:
            if time.monotonic() > self.until:
                raise GuardTimeout
            found = _resolver().resolve(text, as_result=True, include_entity=True)
            self._memo[text] = found
        return found

    def country(self, text: str) -> _Country | None:
        """The country `text` resolves to exactly, None when it names none."""
        result = self._resolve(text)
        entity = result.entity
        if not result.is_resolved or result.match_tier not in _EXACT or entity is None:
            return None
        if entity.entity_type != _COUNTRY:
            return None
        iso3 = next((c.value_norm for c in entity.codes if c.system == "iso3"), None)
        names = frozenset(name.value for name in entity.names)
        return _Country(entity.entity_id, entity.canonical_name, names, iso3)

    def _span_country(self, span: _Span, *, exact: bool) -> str | None:
        """The country id `span` resolves to outside the fuzzy tier (only exactly when
        `exact`). A code match counts only for a span in capitals."""
        result = self._resolve(span.text)
        entity = result.entity
        if not result.is_resolved or entity is None or entity.entity_type != _COUNTRY:
            return None
        tier = result.match_tier
        if tier == MatchTier.FUZZY or (exact and tier not in _EXACT):
            return None
        if tier == MatchTier.EXACT_CODE and not span.text.isupper():
            return None
        return entity.entity_id

    def _named(self, span: _Span, country: _Country) -> bool:
        """Whether `span` is a stored name or the ISO3 code of `country` (rules 2 and 3)."""
        if len(span.text) <= _SHORT_NAME:
            if span.text.isupper() and span.text in country.names:
                return True
        elif any(len(n) > _SHORT_NAME and _fold(n) == _fold(span.text) for n in country.names):
            return True
        if country.iso3 is None or _fold(span.text) != country.iso3:
            return False
        return span.text.isupper() or len(self.words) <= _KEYWORD_QUERY_TOKENS

    def supports(self, country: _Country) -> bool:
        """Whether the query supports `country` by rules 2 to 5."""
        if any(self._named(span, country) for span in self.spans):
            return True
        if any(self._span_country(span, exact=False) == country.entity_id for span in self.spans):
            return True
        demonyms = _demonyms(country.canonical)
        if not demonyms:
            return False
        claimed = {
            index
            for span in self.spans
            if self._span_country(span, exact=True) not in (None, country.entity_id)
            for index in range(span.first, span.last + 1)
        }
        return any(
            _fold(word) in demonyms and index not in claimed
            for index, word in enumerate(self.words)
        )


def _unsupported_texts(texts: Sequence[str], query: str, until: float) -> set[str]:
    """The entity texts in `texts` that name a country `query` does not support. Runs on the
    worker. Raises `GuardTimeout` past `until`."""
    check = _Check(query, until)
    unsupported: set[str] = set()
    for text in texts:
        country = check.country(text)
        if country is not None and not check.supports(country):
            unsupported.add(text)
    return unsupported


async def unsupported_entities(target: Target, query: str, *, deadline: float) -> list[str]:
    """Where `target` names a country `query` does not support, as JSON-style pointers into
    the reading: ``entities/0``, ``parts/1/entities/0``. Excluded entities are checked too,
    every distinct text once. The pointers give only positions, so a log line can name them.

    A reading whose entity texts all appear in the query does not call the resolver. The rest
    run on the guard's worker within `GUARD_BUDGET_S` and `deadline`, a monotonic time.

    Raises:
        GuardTimeout: The check ran past its budget or the deadline.
    """
    entries = [(f"entities/{i}", e.text) for i, e in enumerate(target.entities)]
    for p, part in enumerate(target.parts):
        entries.extend((f"parts/{p}/entities/{i}", e.text) for i, e in enumerate(part.entities))
    texts = list(dict.fromkeys(text for _, text in entries if not _in_query(text, query)))
    if not texts:
        return []
    until = min(time.monotonic() + GUARD_BUDGET_S, deadline)
    job = asyncio.get_running_loop().run_in_executor(
        _executor(), _unsupported_texts, texts, query, until
    )
    try:
        unsupported = await asyncio.wait_for(job, timeout=max(0.0, until - time.monotonic()))
    except TimeoutError as exc:
        raise GuardTimeout from exc
    return [pointer for pointer, text in entries if text in unsupported]
