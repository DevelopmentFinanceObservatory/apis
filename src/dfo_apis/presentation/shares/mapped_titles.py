"""Close a mapped v2 component with its v1 card, and drop its title once the data it was written on
may not be shown.

A copied title can state a figure of that data, and the page stays readable after a withdrawal. A
title changed by an edit is the editor's and stays.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Mapping, Sequence, Set
from typing import cast

from dfo_apis.presentation.reads.withdrawn import withdrawn_among, withheld_frames
from dfo_apis.presentation.shares.withdrawn_cards import (
    PayloadReading,
    StoreReads,
    read_payload,
    shares_without_title,
)
from dfo_apis.presentation.store.shares import (
    CardRevision,
    ShareKind,
    SlotCards,
    card_versions,
    slot_cards,
    slot_versions,
)
from dfo_apis.presentation.store.v2_component_reads import (
    ComponentRevision,
    LegacyCard,
    legacy_cards,
    may_come_from_card,
)
from dfo_apis.presentation.store.v2_components import Row, closed_cards, removed_by_operator
from dfo_apis.stores.database.definition_rows import bound_statement
from dfo_apis.stores.database.errors import DeadlinePassed
from dfo_apis.stores.database.pinned_map import VersionReference
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_data_tools.assembler.core.ports import FrameRef
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline

# The most payload text one statement asks for. A larger payload is asked for alone.
_PAYLOAD_BYTES = 10 * 1024 * 1024

# Batches held per instance. One share's maximum payload of small objects takes up to 520 MB while
# searched, so two take about 1 GB. A batch outlives its connection, so the pool does not limit
# them.
_BATCHES_HELD = threading.BoundedSemaphore(2)


def closed_with_card(
    tx: Transaction, components: Sequence[ComponentRevision]
) -> set[tuple[str, int]]:
    """No reader may see a component from a v1 card whose component was withdrawn: a live slot has a
    separate one, and the v1 slot routes answer 404 for it.
    """
    cards = legacy_cards(tx, components)
    closed = closed_cards(tx, {card for card, _ in cards.values()})
    return {place for place, (card, _) in cards.items() if card in closed}


def without_withdrawn_titles(
    components: Sequence[ComponentRevision], *, presentation: DatasetStore, datasets: DatasetStore
) -> list[ComponentRevision]:
    """Untitled components and first revisions made in v2 cost no read."""
    pages = sorted({each.id for each in components if each.kind == "page" and _title(each)})
    drawings = [each for each in components if _title(each) and may_come_from_card(each)]
    if not pages and not drawings:
        return list(components)
    with presentation.transaction() as tx:
        shares = _titled_shares(tx, pages)
        mapped = legacy_cards(tx, drawings)
        cards = {
            id(each): card
            for each in drawings
            if (card := mapped.get((each.id, each.revision))) is not None
        }
        written = _written_on(tx, sorted(set(cards.values())))
    # Only a title that is still the card's has the card's frame to answer for.
    copied = {
        key: frame
        for each in components
        if (key := id(each)) in cards
        and (found := written.get(cards[key])) is not None
        and found[0] == _title(each)
        and (frame := found[1]) is not None
    }
    titles = {(each.id, _title(each)) for each in components}
    lost = _without_title(
        {page: share for page, share in shares.items() if (page, share["title"]) in titles},
        presentation=presentation,
        datasets=datasets,
    )
    # Read after the payloads, which can take long, so that a withdrawal meanwhile counts.
    withheld: set[FrameRef] = set()
    if copied:
        with datasets.transaction() as tx:
            withheld = withheld_frames(tx, set(copied.values()))
    return [
        _untitled(each)
        if copied.get(id(each)) in withheld
        or (each.id in lost and _title(each) == shares[each.id]["title"])
        else each
        for each in components
    ]


def _title(component: ComponentRevision) -> str | None:
    title = component.editing_state.get("title")
    return title if isinstance(title, str) and title else None


def _untitled(component: ComponentRevision) -> ComponentRevision:
    state = {key: value for key, value in component.editing_state.items() if key != "title"}
    return component.model_copy(update={"editing_state": state})


def _titled_shares(tx: Transaction, pages: Sequence[str]) -> dict[str, Row]:
    """The share each page was mapped from whose title can be a card's, deleted ones included, since
    an edited page outlives its share. Judging is costly, so other `canvas` shares are left out.
    """
    if not pages:
        return {}
    rows = tx.fetch_all(
        "SELECT m.comp_id, s.id, s.kind, s.title FROM presentation.v2_component_map m "
        "JOIN presentation.share s ON s.id = m.old_id "
        "WHERE m.comp_id = ANY(%s) AND m.kind = 'share' "
        "AND s.title IS NOT NULL AND (s.kind = 'card' OR (s.kind = 'canvas' AND EXISTS ("
        "SELECT 1 FROM presentation.share_slot sl JOIN presentation.component_revision r "
        "ON r.component_id = sl.component_id AND r.revision = sl.component_revision "
        "WHERE sl.share_id = s.id AND r.stored_intent ->> 'title' = s.title)))",
        (list(pages),),
    )
    return {cast(str, row["comp_id"]): row for row in rows}


def _readings(presentation: DatasetStore, shares: Sequence[Row]) -> dict[str, PayloadReading]:
    """What each share's payload names; a share whose payload did not come back has no entry.

    Each statement has a separate transaction and a batch is searched after it closes, so other
    requests can use the connection.

    Raises:
        DeadlinePassed: The request deadline ended a wait, a statement or a batch's turn.
        PoolTimeoutError: No connection freed up within the store's limit.
    """
    by_id = {cast(str, share["id"]): share for share in shares}

    def fetch(sql: str, share_ids: Sequence[str]) -> list[Row]:
        deadline = bounded_deadline(None)
        with presentation.transaction(deadline=deadline) as tx:
            bound_statement(tx, deadline)
            return tx.fetch_all(sql, (list(share_ids),))

    def read(share_id: str, payload: object) -> PayloadReading:
        share = by_id[share_id]
        kind, title = cast("ShareKind", share["kind"]), cast(str, share["title"])
        return read_payload(payload, kind=kind, title=title)

    def read_batch(share_ids: Sequence[str]) -> dict[str, PayloadReading]:
        deadline = bounded_deadline(None)
        left = None if deadline is None else max(0.0, deadline - time.monotonic())
        if not _BATCHES_HELD.acquire(timeout=left):
            raise DeadlinePassed
        try:
            rows = fetch("SELECT id, payload FROM presentation.share WHERE id = ANY(%s)", share_ids)
            return {
                (share_id := cast(str, row["id"])): read(share_id, row["payload"]) for row in rows
            }
        finally:
            _BATCHES_HELD.release()

    stored = fetch(
        "SELECT id, pg_column_size(payload) AS size FROM presentation.share "
        "WHERE id = ANY(%s) ORDER BY id",
        sorted(by_id),
    )
    readings = {
        (share_id := cast(str, row["id"])): read(share_id, None)
        for row in stored
        if row["size"] is None
    }
    # Measuring payload text unpacks the compressed payload, so one statement measures a small
    # group.
    for group in _batches([row for row in stored if row["size"] is not None]):
        texts = fetch(
            "SELECT id, octet_length(payload::text) AS size FROM presentation.share "
            "WHERE id = ANY(%s) ORDER BY id",
            group,
        )
        for batch in _batches(texts):
            readings |= read_batch(batch)
    return readings


def _batches(rows: Sequence[Row]) -> list[list[str]]:
    """A larger share gets a separate batch."""
    batches: list[list[str]] = []
    room = 0
    for row in rows:
        size = cast(int, row["size"])
        if not batches or size > room:
            batches.append([])
            room = _PAYLOAD_BYTES
        batches[-1].append(cast(str, row["id"]))
        room -= size
    return batches


def _written_on(
    tx: Transaction, cards: Sequence[LegacyCard]
) -> dict[LegacyCard, tuple[str | None, FrameRef | None]]:
    if not cards:
        return {}
    rows = tx.fetch_all(
        "SELECT r.component_id, r.revision, r.stored_intent ->> 'title' AS title, "
        "r.stored_intent -> 'frame_ref' ->> 'spec_id' AS dataset, "
        "r.stored_intent -> 'frame_ref' ->> 'content_version' AS version "
        "FROM unnest(%s::text[], %s::int[]) AS card(id, revision) "
        "JOIN presentation.component_revision r "
        "ON r.component_id = card.id AND r.revision = card.revision",
        ([card for card, _ in cards], [revision for _, revision in cards]),
    )
    written = {}
    for row in rows:
        dataset, version = row["dataset"], row["version"]
        frame = (
            FrameRef(dataset, version)
            if isinstance(dataset, str) and isinstance(version, str)
            else None
        )
        card = (cast(str, row["component_id"]), cast(int, row["revision"]))
        written[card] = (cast("str | None", row["title"]), frame)
    return written


def _without_title(
    shares: Mapping[str, Row], *, presentation: DatasetStore, datasets: DatasetStore
) -> set[str]:
    """Includes shares whose payload could not be read. Each store read opens one transaction."""
    if not shares:
        return set()

    def slots(share_ids: Set[str]) -> dict[str, SlotCards]:
        with presentation.transaction() as tx:
            return slot_cards(tx, share_ids)

    def drawn(cards: Sequence[CardRevision]) -> dict[CardRevision, set[VersionReference]]:
        with presentation.transaction() as tx:
            return card_versions(tx, cards)

    def served(
        numbers: Mapping[str, Set[int]],
    ) -> dict[str, dict[int, set[VersionReference]]]:
        with presentation.transaction() as tx:
            return slot_versions(tx, numbers)

    def removed(components: Set[str]) -> set[str]:
        with presentation.transaction() as tx:
            return removed_by_operator(tx, components)

    def withdrawn(references: Set[VersionReference]) -> set[VersionReference]:
        with datasets.transaction() as tx:
            return withdrawn_among(tx, references)

    readings = _readings(presentation, list(shares.values()))
    lost = shares_without_title(
        readings,
        StoreReads(slots=slots, drawn=drawn, served=served, withdrawn=withdrawn, removed=removed),
    )
    return {
        page for page, share in shares.items() if share["id"] in lost or share["id"] not in readings
    }
