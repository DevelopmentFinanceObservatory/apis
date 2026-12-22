"""Closes a mapped v2 component with its v1 card, and leaves out its title once what that was written
on may not be shown.

The mapping copies two titles into v2. The page of a `card` share has the share's, which is a copy of
its one card's, and the component of a v1 card or slot has the card's own. A share given more cards
since is a `canvas` one, and can keep the first card's title. Either can state a figure
of the data the card was written on, and the page and a live slot stay readable after that data is
withdrawn. So a page loses the title when a read of the share does (`withdrawn_cards.withhold`), and a
card or slot when the frame its card revision was written on is withdrawn, as the v1 slot does
(`slots.ShownRevision`). An edit in v2 of what a slot draws leaves the title as the card's. A title
that an edit changed is the editor's own, and stays.
"""

from __future__ import annotations

from collections.abc import Sequence, Set
from typing import cast

from dfo_apis.presentation.reads.withdrawn import withdrawn_among, withheld_frames
from dfo_apis.presentation.shares.withdrawn_cards import ShareWithheld, withhold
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
from dfo_apis.stores.database.pinned_map import VersionReference
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_data_tools.assembler.core.ports import FrameRef
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline


def closed_with_card(
    tx: Transaction, components: Sequence[ComponentRevision]
) -> set[tuple[str, int]]:
    """The id and revision of each of `components` that comes from a v1 card whose own component an
    operator or owner withdrew. No reader may see one: a live slot has a component apart from the
    card's, and the v1 slot routes answer 404 for it."""
    cards = legacy_cards(tx, components)
    closed = closed_cards(tx, {card for card, _ in cards.values()})
    return {place for place, (card, _) in cards.items() if card in closed}


def without_withdrawn_titles(
    components: Sequence[ComponentRevision], *, presentation: DatasetStore, datasets: DatasetStore
) -> list[ComponentRevision]:
    """`components` in order, each without its title when that may not be shown. Components with
    no title, and first revisions made in v2, cost no read."""
    pages = sorted({each.id for each in components if each.kind == "page" and _title(each)})
    drawings = [each for each in components if _title(each) and may_come_from_card(each)]
    if not pages and not drawings:
        return list(components)
    with presentation.transaction(deadline=bounded_deadline(None)) as tx:
        shares = _titled_shares(tx, pages)
        mapped = legacy_cards(tx, drawings)
        cards = {
            id(each): card
            for each in drawings
            if (card := mapped.get((each.id, each.revision))) is not None
        }
        written = _written_on(tx, sorted(set(cards.values())))
    # Only a title that is still the card's own has the card's frame to answer for.
    copied = {
        key: frame
        for each in components
        if (key := id(each)) in cards
        and (found := written.get(cards[key])) is not None
        and found[0] == _title(each)
        and (frame := found[1]) is not None
    }
    withheld: set[FrameRef] = set()
    if copied:
        with datasets.transaction(deadline=bounded_deadline(None)) as tx:
            withheld = withheld_frames(tx, set(copied.values()))
    lost = {
        page
        for page, share in shares.items()
        if any(each.id == page and _title(each) == share["title"] for each in components)
        and _loses_title(share, presentation=presentation, datasets=datasets)
    }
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
    """The share each of `pages` was mapped from whose title can be a card's, by the page's id: a
    `card` one, or a `canvas` one titled as a card one of its slots was given. Judging a share
    reads its payload and several tables, so no other `canvas` share is taken. One that was deleted
    counts too, since an edited page outlives its share."""
    if not pages:
        return {}
    rows = tx.fetch_all(
        "SELECT m.comp_id, s.id, s.kind, s.title, s.payload FROM presentation.v2_component_map m "
        "JOIN presentation.share s ON s.id = m.old_id "
        "WHERE m.comp_id = ANY(%s) AND m.kind = 'share' "
        "AND s.title IS NOT NULL AND (s.kind = 'card' OR (s.kind = 'canvas' AND EXISTS ("
        "SELECT 1 FROM presentation.share_slot sl JOIN presentation.component_revision r "
        "ON r.component_id = sl.component_id AND r.revision = sl.component_revision "
        "WHERE sl.share_id = s.id AND r.stored_intent ->> 'title' = s.title)))",
        (list(pages),),
    )
    return {cast(str, row["comp_id"]): row for row in rows}


def _written_on(
    tx: Transaction, cards: Sequence[LegacyCard]
) -> dict[LegacyCard, tuple[str | None, FrameRef | None]]:
    """The title of each of `cards` and the frame its author wrote it on, `None` for a note."""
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


def _loses_title(share: Row, *, presentation: DatasetStore, datasets: DatasetStore) -> bool:
    """Whether a read of `share` leaves out its title or withholds it whole."""
    share_id = cast(str, share["id"])

    def slots() -> SlotCards:
        with presentation.transaction(deadline=bounded_deadline(None)) as tx:
            return slot_cards(tx, share_id=share_id)

    def drawn(cards: Sequence[CardRevision]) -> dict[CardRevision, set[VersionReference]]:
        with presentation.transaction(deadline=bounded_deadline(None)) as tx:
            return card_versions(tx, cards)

    def served(numbers: Set[int]) -> dict[int, set[VersionReference]]:
        with presentation.transaction(deadline=bounded_deadline(None)) as tx:
            return slot_versions(tx, numbers, share_id=share_id)

    def removed(components: Set[str]) -> set[str]:
        with presentation.transaction(deadline=bounded_deadline(None)) as tx:
            return removed_by_operator(tx, components)

    def withdrawn(references: Set[VersionReference]) -> set[VersionReference]:
        with datasets.transaction(deadline=bounded_deadline(None)) as tx:
            return withdrawn_among(tx, references)

    try:
        _, title = withhold(
            share["payload"],
            kind=cast("ShareKind", share["kind"]),
            title=cast(str, share["title"]),
            slots=slots,
            drawn=drawn,
            withdrawn=withdrawn,
            removed=removed,
            served=served,
        )
    except ShareWithheld:
        return True
    return title is None
