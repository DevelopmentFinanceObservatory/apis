"""The cache of resolved frames that `dfo_apis.presentation.frames.frame_store.LiveFrameStore.load` serves from.

`load()` caches resolved frames by `(spec_id, content_version)` up to 64 MiB, a canonical frame
counted at its estimated resident size (`dfo_apis.presentation.frames.decode._document_bytes`) and a frame1 document at its byte
length. A pair keeps
its first recipe, so the anchor is cached with the frame. A derived frame cached before it had a
recipe is marked so, and each later load reads the recipe again until one exists. A load whose
citation or documentation read failed is cached too, with the citation that read left, and a
load once `dfo_apis.presentation.frames.frame_store._RECHECK` has passed re-runs only the citation read, until one completes, so a
failing read costs at most one read a minute and never refetches the frame bytes. A cached
frame without a final description record is read the same way, at most once
per `dfo_apis.presentation.frames.frame_store._RECHECK`: a load that late reads only the record, and the labels it names,
until the record is final. One load at a time refreshes a cached frame. A load that finds it
refreshing waits for that load and serves what it cached, or, once its deadline passes,
the words the cache has. A load caches its result only over the entry it read, so it never
replaces a newer entry another load cached meanwhile. `load()` re-checks revocation and working-tier servability on every
call, cache hit or not, so a later takedown refuses the next load.
"""

from __future__ import annotations

import datetime
import threading
import time
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass

from dfo_data_tools.assembler.core.ports import ResolvedFrame

_FRAME_CACHE_MAX_BYTES = 64 * 1024 * 1024
"""Provisional (`limits.py`'s own naming-constant convention, mirrored here
rather than added there -- this bound is `presentation_store`'s own cache,
not an assembler-core resource maximum): total raw frame bytes this store's
per-instance cache holds before it evicts, oldest insertion first."""


@dataclass(frozen=True, slots=True)
class _CachedFrame:
    """A cached load: the frame bytes' size, the resolved frame, when a load next retries a
    citation read that did not complete (`None` once one has), whether its anchor is final, when
    a load next reads its description record, and when its words were read. A citation read
    that failed, or whose documentation read failed, is retried once `_RECHECK` has passed, and
    the frame serves the citation that read left in between. The anchor of a derived frame is final
    once its recipe has been read, and that of any other frame always. The description record
    is final once a read finds every member Datasets fills later
    (`_description_records`), and always for a store with no description reader. No load reads
    a final record again (`None`). A load reads one that is not final once
    `_RECHECK` has passed since its last read. The frame's words are its labels,
    its anchor's left-out labels, its citation and its source documents, all read from the
    graph and the origin catalogue under the frame's stamps (`LiveFrameStore._words_stale`).
    `words_retry_at` is when a load next tries to refresh stale words whose last refresh
    failed, `None` when none has. `unread_described` has the refs a card's description labels
    that the last description label read left unread (`dfo_apis.presentation.frames.labels.read_described`).
    While any ref is unread, `ref_labels` keeps the labels from before the computed
    variables were named. A load from `described_retry_at` on reads only those refs again,
    under the frame's stamps, and names the computed variables afresh. A failed refresh puts
    the retry off with the words', so words gone stale on a moved graph generation or
    catalogue build are always refreshed whole first (`LiveFrameStore._words_stale`)."""

    size_bytes: int
    resolved: ResolvedFrame
    citation_retry_at: datetime.datetime | None
    anchor_final: bool
    description_recheck_at: datetime.datetime | None
    words_read_at: datetime.datetime
    words_retry_at: datetime.datetime | None = None
    unread_described: tuple[str, ...] = ()
    ref_labels: Mapping[str, str] | None = None
    described_retry_at: datetime.datetime | None = None

    def citation_due(self, now: datetime.datetime) -> bool:
        """Whether a load at `now` retries the citation read."""
        return self.citation_retry_at is not None and now >= self.citation_retry_at

    def description_due(self, now: datetime.datetime) -> bool:
        """Whether a load at `now` reads the description record again."""
        return self.description_recheck_at is not None and now >= self.description_recheck_at

    def described_due(self, now: datetime.datetime) -> bool:
        """Whether a load at `now` reads the refs in `unread_described` again."""
        return self.described_retry_at is not None and now >= self.described_retry_at


class FrameCache:
    """One store's frame cache under `(spec_id, content_version)`: the entries, their byte
    count against `max_bytes`, and the keys a load is refreshing. One lock guards them all,
    and the condition a load waits on for its refresh turn is built over it."""

    def __init__(self, *, max_bytes: int) -> None:
        self._max_bytes = max_bytes
        self._lock = threading.Lock()
        self._entries: dict[tuple[str, str], _CachedFrame] = {}
        self._bytes = 0
        self._refreshing: set[tuple[str, str]] = set()
        self._refresh_ended = threading.Condition(self._lock)

    def get(self, cache_key: tuple[str, str]) -> _CachedFrame | None:
        with self._lock:
            return self._entries.get(cache_key)

    def put(
        self, cache_key: tuple[str, str], entry: _CachedFrame, *, expected: _CachedFrame | None
    ) -> None:
        """Byte-bounded insertion-order cache keyed by `(spec_id, content_version)`. Frame refs
        identify immutable bytes, so entries do not need any expiry; `load` refreshes an entry's words
        and record in place (`_words_stale`, `_CachedFrame.description_due`). `entry` replaces
        the entry under `cache_key` only while that entry is `expected`, the one its load read
        (`None` for a key it found absent), so a load never overwrites a newer entry another
        load cached meanwhile. Eviction follows insertion order and can drop hot entries. Keep
        one oversized frame. Adjust byte counts on replacement.
        """
        with self._lock:
            prior = self._entries.get(cache_key)
            if prior is not expected:
                return
            if prior is not None:
                self._bytes -= prior.size_bytes
            self._entries[cache_key] = entry
            self._bytes += entry.size_bytes
            while self._bytes > self._max_bytes and self._entries:
                oldest_key = next(iter(self._entries))
                if oldest_key == cache_key and len(self._entries) == 1:
                    # Keep one oversized frame so repeated reads can hit the cache.
                    break
                self._bytes -= self._entries.pop(oldest_key).size_bytes

    @contextmanager
    def refresh_turn(self, cache_key: tuple[str, str], *, deadline: float) -> Generator[bool]:
        """Run one refresh of a cached frame at a time: wait until no other load refreshes the
        frame under `cache_key`, then have the turn for the body. Yields `False`, with no
        turn, when the wait reaches the monotonic `deadline` first."""
        with self._refresh_ended:
            turn = self._refresh_ended.wait_for(
                lambda: cache_key not in self._refreshing,
                timeout=max(0.0, deadline - time.monotonic()),
            )
            if turn:
                self._refreshing.add(cache_key)
        if not turn:
            yield False
            return
        try:
            yield True
        finally:
            with self._refresh_ended:
                self._refreshing.discard(cache_key)
                self._refresh_ended.notify_all()
