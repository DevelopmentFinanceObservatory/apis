"""Stores a later revision of a live share, as the shares the first build stored have, for tests
that read or convert one."""

from __future__ import annotations

from collections.abc import Sequence

from dfo_apis.presentation.store.shares import (
    LiveShareStore,
    Renderings,
    ShareCard,
    ShareRecord,
    ShareSlot,
    _insert_revision,
    _read,
    _record_revision,
)
from dfo_apis.stores.database.store import Transaction


def store_next_revision(
    store: LiveShareStore,
    *,
    share_id: str,
    cards: Sequence[ShareCard],
    renderings: Renderings | None = None,
) -> ShareRecord:
    """Store the share's next revision with `cards` in slots 1 to `len(cards)`, every further
    slot of the latest one empty, and what each slot shows in the share's timeline."""

    def write(tx: Transaction) -> ShareRecord:
        current = _read(tx, share_id=share_id, for_update=True)
        slots = tuple(
            ShareSlot(slot=n, card=cards[n - 1] if n <= len(cards) else None)
            for n in range(1, max(len(current.slots), len(cards)) + 1)
        )
        at = _insert_revision(tx, share_id=share_id, revision=current.revision + 1, slots=slots)
        _record_revision(
            tx, share_id=share_id, mode="live", slots=slots, renderings=renderings or {}, at=at
        )
        return _read(tx, share_id=share_id, for_update=False)

    return store._in_transaction("storing a share's next revision", write)
