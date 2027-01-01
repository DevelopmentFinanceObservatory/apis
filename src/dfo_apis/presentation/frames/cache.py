"""The cache of resolved frames that `LiveFrameStore.load` serves from, up to 64 MiB.

Frame bytes are immutable; only words and records are refreshed, one load at a time. A load caches
only over the entry it read, so it never replaces a newer one. Revocation and working-tier
servability are rechecked on every load, so a takedown refuses the next one.
"""

from __future__ import annotations

import datetime
import threading
import time
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass

from dfo_data_tools.assembler.core.ports import ResolvedFrame

FRAME_CACHE_MAX_BYTES = 64 * 1024 * 1024
"""Provisional. Total raw frame bytes per instance before eviction, oldest first."""


@dataclass(frozen=True, slots=True)
class CachedFrame:
    """A cached load.

    The retry times are `None` once nothing is left to read. While any `unread_described` ref is
    unread, `ref_labels` keeps the labels from before the computed variables were named. A failed
    refresh puts the retry of those refs off with the words', so stale words are refreshed whole
    first.
    """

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
        return self.citation_retry_at is not None and now >= self.citation_retry_at

    def description_due(self, now: datetime.datetime) -> bool:
        return self.description_recheck_at is not None and now >= self.description_recheck_at

    def described_due(self, now: datetime.datetime) -> bool:
        return self.described_retry_at is not None and now >= self.described_retry_at


class FrameCache:
    """One lock guards the entries, byte count and refreshing keys."""

    def __init__(self, *, max_bytes: int) -> None:
        self._max_bytes = max_bytes
        self._lock = threading.Lock()
        self._entries: dict[tuple[str, str], CachedFrame] = {}
        self._bytes = 0
        self._refreshing: set[tuple[str, str]] = set()
        self._refresh_ended = threading.Condition(self._lock)

    def get(self, cache_key: tuple[str, str]) -> CachedFrame | None:
        with self._lock:
            return self._entries.get(cache_key)

    def put(
        self, cache_key: tuple[str, str], entry: CachedFrame, *, expected: CachedFrame | None
    ) -> None:
        """Replace the entry only while it is `expected`, the one the load read (`None` for a key
        found absent). Eviction follows insertion order and can drop hot entries.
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
        """Yields `False`, with no turn, when the wait reaches the monotonic `deadline` first."""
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
