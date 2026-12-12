from __future__ import annotations

import datetime
from collections.abc import Mapping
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
    that the last description label read left unread (`LiveFrameStore._read_described`).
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
