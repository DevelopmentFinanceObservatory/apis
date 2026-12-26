"""Read immutable component revisions and their current Presentation state."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict

from dfo_apis.stores.database.store import Transaction

type OwnerKind = Literal["user", "guest", "first_party"]
type LegacyCard = tuple[str, int]
"""A v1 card and its revision."""
type ItemRef = tuple[str, int | None]
"""A page item's component and the revision the page fixes it at, if any."""


class ComponentRevision(BaseModel):
    """The selected revision and the head that made it visible."""

    model_config = ConfigDict(frozen=True)

    id: str
    kind: str
    owner_kind: OwnerKind | None
    owner: str | None
    published: bool
    listed: bool
    current_revision: int
    state_seq: int
    drawn_on: str | None
    drawn_since: datetime | None
    fallback: dict[str, Any] | None
    history: list[dict[str, Any]]
    created_at: datetime
    withdrawn_at: datetime | None
    revision: int
    editing_state: dict[str, Any]
    drawn_version: str | None

    @property
    def public(self) -> bool:
        return self.published and self.editing_state.get("published", True) is True

    @property
    def current(self) -> bool:
        return self.revision == self.current_revision


class RevisionEntry(BaseModel):
    """An immutable revision entry exposed by the component read."""

    revision: int
    created_at: datetime
    drawn_version: str | None
    published: bool


class ReadPageItem(BaseModel):
    """An item reference, including its recorded revision and saved frame when fixed."""

    item_id: str
    item_revision: int | None
    frame_spec_id: str | None
    frame_content_version: str | None
    available: bool = True


class SavedDrawing(BaseModel):
    """One frame served by a mapped slot during its page revision."""

    frame_spec_id: str
    frame_content_version: str
    since: datetime
    slot_id: str | None = None
    truncated: bool = False


# The raw served frames read for one slot. Withdrawn and repeated frames among them leave room
# for older ones under the public limit of 50, and a longer timeline is marked truncated.
MAX_SLOT_DRAWINGS = 200

_PROJECTION = "SELECT c.*, r.revision, r.editing_state, r.drawn_version "
_REVISION_ENTRY_FIELDS = (
    "revision, created_at, drawn_version, "
    "COALESCE((editing_state->>'published')::boolean, true) AS published "
)
_PAGE_ITEM_FIELDS = "item_id, item_revision, frame_spec_id, frame_content_version "


def component_revision(
    tx: Transaction, component_id: str, *, revision: int | None = None
) -> ComponentRevision | None:
    """Read the selected or current revision and visibility together."""
    row = tx.fetch_one(
        _PROJECTION + "FROM presentation.v2_component AS c "
        "JOIN presentation.v2_component_revision AS r ON r.component_id = c.id "
        "AND r.revision = COALESCE(%s, c.current_revision) WHERE c.id = %s",
        (revision, component_id),
    )
    return ComponentRevision.model_validate(row) if row is not None else None


def legacy_card(component: ComponentRevision) -> LegacyCard | None:
    """The v1 card revision that `component` copies, `None` once an edit changed what it draws."""
    state = component.editing_state
    card, revision = state.get("legacy_component_id"), state.get("legacy_revision")
    return (card, revision) if isinstance(card, str) and isinstance(revision, int) else None


def may_come_from_card(component: ComponentRevision) -> bool:
    """Whether `legacy_cards` can find a card for `component`. A first revision with none in its
    state was made in v2."""
    return component.kind != "page" and (
        legacy_card(component) is not None or component.revision > 1
    )


def legacy_cards(
    tx: Transaction, components: Iterable[ComponentRevision]
) -> dict[tuple[str, int], LegacyCard]:
    """The v1 card revision each of `components` comes from, by component id and revision. An edit
    of the selection or the source drops the card from the editing state, so the card of an edited
    component is that of the last mapped revision before it."""
    cards: dict[tuple[str, int], LegacyCard] = {}
    edited: list[ComponentRevision] = []
    for each in components:
        if (card := legacy_card(each)) is not None:
            cards[each.id, each.revision] = card
        elif may_come_from_card(each):
            edited.append(each)
    if not edited:
        return cards
    rows = tx.fetch_all(
        """
        SELECT head.id, head.revision, mapped.card, mapped.card_revision
        FROM unnest(%s::text[], %s::integer[]) AS head(id, revision)
        CROSS JOIN LATERAL (
            SELECT r.editing_state ->> 'legacy_component_id' AS card,
                   (r.editing_state ->> 'legacy_revision')::integer AS card_revision
            FROM presentation.v2_component_revision r
            WHERE r.component_id = head.id AND r.revision < head.revision
              AND r.editing_state ->> 'legacy_component_id' IS NOT NULL
              AND r.editing_state ->> 'legacy_revision' IS NOT NULL
            ORDER BY r.revision DESC LIMIT 1
        ) mapped
        WHERE EXISTS (SELECT 1 FROM presentation.v2_component_map m
                      WHERE m.comp_id = head.id AND m.kind IN ('component', 'slot'))
        """,
        ([each.id for each in edited], [each.revision for each in edited]),
    )
    for row in rows:
        place = (cast(str, row["id"]), cast(int, row["revision"]))
        cards[place] = (cast(str, row["card"]), cast(int, row["card_revision"]))
    return cards


def mapped_revision(tx: Transaction, component_id: str, old_id: str, revision: int) -> int | None:
    """Translate a saved revision even when the head has since changed."""
    row = tx.fetch_one(
        """
        SELECT revision FROM presentation.v2_component_revision
        WHERE component_id = %s AND (
            (editing_state->>'legacy_component_id' = %s AND editing_state->>'legacy_revision' = %s)
            OR (editing_state->>'legacy_share_id' = %s AND editing_state->>'legacy_share_revision' = %s)
        )
        ORDER BY revision LIMIT 1
        """,
        (component_id, old_id, str(revision), old_id, str(revision)),
    )
    return cast(int, row["revision"]) if row else None


def revision_entries(tx: Transaction, revision: ComponentRevision) -> list[RevisionEntry]:
    """Read the history as it stood at the head observed with `revision`."""
    return [
        RevisionEntry.model_validate(row)
        for row in tx.fetch_all(
            "SELECT "
            + _REVISION_ENTRY_FIELDS
            + "FROM presentation.v2_component_revision WHERE component_id = %s AND revision <= %s "
            "ORDER BY revision",
            (revision.id, revision.current_revision),
        )
    ]


def page_items(tx: Transaction, component_id: str, revision: int) -> list[ReadPageItem]:
    """Return the items from exactly one page revision in saved order."""
    return [
        ReadPageItem.model_validate(row)
        for row in tx.fetch_all(
            "SELECT "
            + _PAGE_ITEM_FIELDS
            + "FROM presentation.v2_page_item WHERE page_id = %s AND page_revision = %s "
            "ORDER BY position",
            (component_id, revision),
        )
    ]


def live_pages(tx: Transaction, pages: Mapping[str, Iterable[ItemRef]]) -> set[str]:
    """The pages with an item that has no fixed revision, directly or through a page they contain.

    The references are the recorded ones (`page_items`), so a page reads live exactly when a
    strict fix of the same references is refused. An empty page is fixed. A fixed item that is a
    page counts by the items recorded for that revision, so the result does not change.
    """
    refs = [(page, *ref) for page, items in pages.items() for ref in items]
    live = {page for page, _, revision in refs if revision is None}
    fixed = [ref for ref in refs if ref[0] not in live]
    if not fixed:
        return live
    rows = tx.fetch_all(
        """
        WITH RECURSIVE items(page_id, item_id, item_revision) AS (
            SELECT * FROM unnest(%s::text[], %s::text[], %s::integer[])
            UNION
            SELECT parent.page_id, child.item_id, child.item_revision
            FROM items AS parent
            JOIN presentation.v2_page_item AS child
              ON child.page_id = parent.item_id AND child.page_revision = parent.item_revision
        )
        SELECT DISTINCT page_id FROM items WHERE item_revision IS NULL
        """,
        tuple(list(column) for column in zip(*fixed, strict=True)),
    )
    return live | {cast(str, row["page_id"]) for row in rows}


def item_refs(items: Iterable[ReadPageItem]) -> list[ItemRef]:
    return [(item.item_id, item.item_revision) for item in items]


def external_legacy_slots(
    tx: Transaction, item_ids: Sequence[str], *, page_id: str | None
) -> set[str]:
    """Find v1 live slots that can be retired by a different page's legacy edit."""
    if not item_ids:
        return set()
    rows = tx.fetch_all(
        """
        SELECT DISTINCT slot.comp_id
        FROM presentation.v2_component_map AS slot
        WHERE slot.kind = 'slot' AND slot.authority = 'v1' AND slot.comp_id = ANY(%s)
          AND NOT EXISTS (
              SELECT 1
              FROM presentation.v2_component_map AS parent
              WHERE parent.kind = 'share' AND parent.comp_id = %s
                AND parent.old_id = split_part(slot.old_id, ':', 1)
          )
        """,
        (list(item_ids), page_id),
    )
    return {cast(str, row["comp_id"]) for row in rows}


def revision_page_items(
    tx: Transaction, page: ComponentRevision, *, recorded_items: list[ReadPageItem] | None = None
) -> list[ReadPageItem]:
    """Use the saved members of a past revision or a retired live projection."""
    items = page_items(tx, page.id, page.revision) if recorded_items is None else recorded_items
    old_id = page.editing_state.get("legacy_share_id")
    old_revision = page.editing_state.get("legacy_share_revision")
    if not isinstance(old_id, str) or not isinstance(old_revision, int):
        return items
    if all(item.item_revision is not None for item in items):
        return items
    if (
        page.current
        and tx.fetch_one(
            "SELECT 1 FROM presentation.share s JOIN presentation.v2_component_map m ON m.old_id = s.id "
            "WHERE s.id = %s AND s.mode = 'snapshot' AND m.comp_id = %s AND m.authority = 'v1'",
            (old_id, page.id),
        )
        is None
    ):
        return items
    saved = page.editing_state.get("legacy_saved_items")
    if isinstance(saved, list):
        recorded = [ReadPageItem.model_validate(item) for item in saved]
        return _still_shared(tx, old_id, recorded) if page.current else recorded

    # Earlier mappers recorded only the moving slot id. Recover its saved pair
    # from the append-only v1 slots and the canonical card's immutable revision.
    rows = tx.fetch_all(
        """
        SELECT frozen.comp_id AS item_id, frozen.revision AS item_revision,
               s.frame_spec_id, s.frame_content_version
        FROM presentation.share_slot s
        LEFT JOIN LATERAL (
            SELECT m.comp_id, r.revision
            FROM presentation.v2_component_map m
            JOIN presentation.v2_component_revision r ON r.component_id = m.comp_id
            WHERE m.old_id = s.component_id AND m.kind = 'component'
              AND r.editing_state->>'legacy_component_id' = s.component_id
              AND r.editing_state->>'legacy_revision' = s.component_revision::text
            ORDER BY r.revision LIMIT 1
        ) frozen ON true
        WHERE s.share_id = %s AND s.revision = %s AND s.component_id IS NOT NULL
        ORDER BY s.slot
        """,
        (old_id, old_revision),
    )
    recovered = []
    for index, item in enumerate(items):
        row = rows[index] if index < len(rows) else None
        if row is not None and row["item_id"] is not None:
            recovered.append(ReadPageItem.model_validate(row))
        else:
            recovered.append(item.model_copy(update={"available": False}))
    return _still_shared(tx, old_id, recovered) if page.current else recovered


def _still_shared(tx: Transaction, share_id: str, items: list[ReadPageItem]) -> list[ReadPageItem]:
    """`items` with each card that the share no longer shows made unavailable. The mapper can
    refuse the share's newest revision, and the page then stands at an earlier one."""
    rows = tx.fetch_all(
        """
        SELECT m.comp_id FROM presentation.share_slot s
        JOIN presentation.v2_component_map m ON m.old_id = s.component_id AND m.kind = 'component'
        WHERE s.share_id = %s AND s.revision = (
            SELECT max(revision) FROM presentation.share_revision WHERE share_id = %s)
        """,
        (share_id, share_id),
    )
    shared = {cast(str, row["comp_id"]) for row in rows}
    return [
        item if item.item_id in shared else item.model_copy(update={"available": False})
        for item in items
    ]


@dataclass(frozen=True, slots=True)
class StoredComponent:
    """One revision of a component with the listed entries, items and `live` state it is read by."""

    revision: ComponentRevision
    entries: list[RevisionEntry]
    items: list[ReadPageItem]
    live: bool


def stored_revision(tx: Transaction, revision: ComponentRevision) -> StoredComponent:
    """`revision` with its entries, and on a page its items."""
    recorded = page_items(tx, revision.id, revision.revision) if revision.kind == "page" else []
    return StoredComponent(
        revision=revision,
        entries=revision_entries(tx, revision),
        items=revision_page_items(tx, revision, recorded_items=recorded) if recorded else [],
        live=bool(live_pages(tx, {revision.id: item_refs(recorded)})),
    )


def stored_component(tx: Transaction, component_id: str) -> StoredComponent:
    """The current revision of a component that exists, withdrawn or not."""
    revision = component_revision(tx, component_id)
    assert revision is not None
    return stored_revision(tx, revision)


def historical_page_drawings(
    tx: Transaction, page: ComponentRevision, *, before: datetime | None
) -> dict[int, list[SavedDrawing]]:
    """Read the v1 and v2 live slot timelines inside the saved membership interval."""
    old_id = page.editing_state.get("legacy_share_id")
    old_revision = page.editing_state.get("legacy_share_revision")
    if not isinstance(old_id, str) or not isinstance(old_revision, int):
        return {}
    # A legacy edit can precede projection of the next page. A v2 edit can end
    # the interval without writing a legacy revision at all.
    rows = tx.fetch_all(
        """
        WITH membership AS (
            SELECT s.*, r.created_at AS starts_at, LEAST(%s::timestamptz, later.created_at) AS ends_at,
                   row_number() OVER (ORDER BY s.slot) AS position
            FROM presentation.share_slot s
            JOIN presentation.share_revision r USING (share_id, revision)
            LEFT JOIN presentation.share_revision later
                ON later.share_id = s.share_id AND later.revision = s.revision + 1
            WHERE s.share_id = %s AND s.revision = %s AND s.component_id IS NOT NULL
        ), legacy_window AS (
            SELECT m.position, f.frame_spec_id, f.frame_content_version,
                   GREATEST(m.starts_at, f.first_served_at) AS since, f.id AS ordinal,
                   count(*) OVER (PARTITION BY m.position) > %s AS truncated,
                   row_number() OVER (
                       PARTITION BY m.position ORDER BY f.first_served_at DESC, f.id DESC
                   ) AS rank
            FROM membership m
            CROSS JOIN LATERAL (
                SELECT timeline.* FROM (
                    (
                        SELECT * FROM presentation.served_frame f
                        WHERE f.share_id = m.share_id AND f.slot = m.slot
                          AND f.first_served_at <= m.starts_at
                        ORDER BY f.first_served_at DESC, f.id DESC LIMIT 1
                    )
                    UNION ALL
                    (
                        SELECT * FROM presentation.served_frame f
                        WHERE f.share_id = m.share_id AND f.slot = m.slot
                          AND f.first_served_at > m.starts_at AND f.first_served_at < m.ends_at
                          AND f.component_id = m.component_id
                          AND f.component_revision = m.component_revision
                          AND f.frame_spec_id IS NOT NULL
                        ORDER BY f.first_served_at DESC, f.id DESC LIMIT %s
                    )
                ) timeline
                WHERE timeline.component_id = m.component_id
                  AND timeline.component_revision = m.component_revision
                  AND timeline.frame_spec_id IS NOT NULL
                ORDER BY timeline.first_served_at DESC, timeline.id DESC LIMIT %s
            ) f
            WHERE m.starts_at < m.ends_at
        ), legacy AS (
            SELECT position, frame_spec_id, frame_content_version, since, ordinal, truncated
            FROM legacy_window WHERE rank <= %s
        ), projected AS (
            SELECT m.position, m.starts_at, m.ends_at, slot.id AS slot_id,
                   r.editing_state->'source'->>'dataset' AS frame_spec_id,
                   draw.entry->>'version' AS frame_content_version,
                   (draw.entry->>'since')::timestamptz AS since,
                   -draw.ordinal AS ordinal, r.drawn_version,
                   jsonb_array_length(slot.history) >= 50 AS truncated,
                   row_number() OVER (PARTITION BY m.position ORDER BY draw.ordinal DESC) AS oldest
            FROM membership m
            JOIN presentation.v2_page_item item ON item.page_id = %s AND item.page_revision = %s
                AND item.position = m.position AND item.item_revision IS NULL
            JOIN presentation.v2_component slot ON slot.id = item.item_id AND slot.published
            JOIN presentation.v2_component_revision r ON r.component_id = slot.id
                AND r.editing_state->>'legacy_component_id' = m.component_id
                AND r.editing_state->>'legacy_revision' = m.component_revision::text
                AND COALESCE((r.editing_state->>'published')::boolean, true)
            LEFT JOIN presentation.component_withdrawal w ON w.component_id = slot.id
            CROSS JOIN LATERAL jsonb_array_elements(slot.history) WITH ORDINALITY AS draw(entry, ordinal)
            WHERE m.starts_at < m.ends_at AND (draw.entry->>'revision')::int = r.revision
              AND (slot.withdrawn_at IS NULL OR w.cause IN ('legacy_slot_empty', 'legacy_share_snapshotted'))
        ), merged AS (
            SELECT *, NULL::text AS slot_id, false AS is_v2 FROM legacy
            UNION ALL
            SELECT position, frame_spec_id, frame_content_version, since, ordinal,
                   truncated, slot_id, true AS is_v2
            FROM projected
            WHERE starts_at <= since AND since < ends_at AND frame_spec_id IS NOT NULL
              -- The mapper's initialization can have its commit time. The immutable
              -- drawing and the legacy timeline already provide the starting frame.
              AND (oldest > 1 OR frame_content_version IS DISTINCT FROM drawn_version)
        )
        -- Each input is bounded. A draw may appear under both ids or have been
        -- withdrawn, so the public limit applies after they are resolved.
        SELECT position, frame_spec_id, frame_content_version, since, slot_id, truncated
        FROM merged ORDER BY position, since DESC, is_v2 DESC, ordinal DESC
        """,
        (
            before,
            old_id,
            old_revision,
            MAX_SLOT_DRAWINGS,
            MAX_SLOT_DRAWINGS + 1,
            MAX_SLOT_DRAWINGS + 1,
            MAX_SLOT_DRAWINGS,
            page.id,
            page.revision,
        ),
    )
    drawings: dict[int, list[SavedDrawing]] = {}
    for row in rows:
        drawings.setdefault(cast(int, row["position"]), []).append(SavedDrawing.model_validate(row))
    return drawings


def list_components(
    tx: Transaction,
    *,
    owner: tuple[OwnerKind, str] | None,
    limit: int,
    after: tuple[datetime, str] | None,
) -> list[ComponentRevision]:
    """List live components for an owner, or the published Library, using a stable cursor."""
    scope = "c.published AND c.listed" if owner is None else "c.owner_kind = %s AND c.owner = %s"
    params: list[object] = list(owner or ())
    cursor = ""
    if after is not None:
        cursor = "AND (c.created_at < %s OR (c.created_at = %s AND c.id > %s)) "
        params.extend((after[0], after[0], after[1]))
    params.append(limit)
    return [
        ComponentRevision.model_validate(row)
        for row in tx.fetch_all(
            _PROJECTION + "FROM presentation.v2_component AS c "
            "JOIN presentation.v2_component_revision AS r ON r.component_id = c.id "
            "AND r.revision = c.current_revision WHERE c.withdrawn_at IS NULL "
            f"AND {scope} {cursor}ORDER BY c.created_at DESC, c.id LIMIT %s",
            params,
        )
    ]


@dataclass(slots=True)
class ListingDetails:
    entries: list[RevisionEntry] = field(default_factory=list)
    items: list[ReadPageItem] = field(default_factory=list)
    live: bool = False


def listing_details(
    tx: Transaction, components: Sequence[ComponentRevision]
) -> dict[str, ListingDetails]:
    """Fetch metadata in batches under the exact heads selected for a listing."""
    details = {component.id: ListingDetails() for component in components}
    if not details:
        return details
    for row in tx.fetch_all(
        "SELECT component_id, "
        + _REVISION_ENTRY_FIELDS
        + "FROM presentation.v2_component_revision "
        "JOIN unnest(%s::text[], %s::integer[]) AS selected(head_id, head_revision) "
        "ON component_id = head_id AND revision <= head_revision "
        "ORDER BY component_id, revision",
        ([head.id for head in components], [head.current_revision for head in components]),
    ):
        details[str(row["component_id"])].entries.append(RevisionEntry.model_validate(row))
    pages = [component for component in components if component.kind == "page"]
    if pages:
        for row in tx.fetch_all(
            "SELECT page_id, " + _PAGE_ITEM_FIELDS + "FROM presentation.v2_page_item "
            "JOIN unnest(%s::text[], %s::integer[]) AS selected(head_id, head_revision) "
            "ON page_id = head_id AND page_revision = head_revision "
            "ORDER BY page_id, position",
            ([page.id for page in pages], [page.revision for page in pages]),
        ):
            details[str(row["page_id"])].items.append(ReadPageItem.model_validate(row))
        for page_id in live_pages(
            tx, {page.id: item_refs(details[page.id].items) for page in pages}
        ):
            details[page_id].live = True
        for page in pages:
            saved = details[page.id]
            saved.items = revision_page_items(tx, page, recorded_items=saved.items)
    return details


def sample_components(
    tx: Transaction,
    *,
    limit: int,
    created_after: datetime | None,
    created_before: datetime | None,
    pages_only: bool = False,
) -> list[dict[str, Any]]:
    """Draw a bounded random sample of published current components."""
    rows = tx.fetch_all(
        """
        WITH sample AS MATERIALIZED (
            SELECT id, kind, created_at, current_revision, source_dataset, source_version
            FROM presentation.v2_component AS c
            WHERE c.published AND c.withdrawn_at IS NULL
              AND (NOT %s OR c.kind = 'page')
              AND (%s::timestamptz IS NULL OR c.created_at >= %s)
              AND (%s::timestamptz IS NULL OR c.created_at < %s)
            ORDER BY random()
            LIMIT %s
        )
        SELECT c.id, c.kind, c.created_at,
               CASE WHEN (c.source_dataset IS NOT NULL AND c.source_version IS NULL)
                          OR members.live THEN 'live' ELSE 'fixed' END AS mode,
               COALESCE(members.items, '{}') AS items,
               members.frames
        FROM sample c
        CROSS JOIN LATERAL (
            SELECT array_agg(i.item_id ORDER BY i.position) AS items,
                   bool_or(i.item_revision IS NULL AND m.source_dataset IS NOT NULL
                           AND m.source_version IS NULL) FILTER (
                       WHERE m.published AND m.withdrawn_at IS NULL
                         AND COALESCE((r.editing_state->>'published')::boolean, true)
                   ) AS live,
                   jsonb_agg(jsonb_build_object(
                       'id', i.item_id, 'revision', r.revision,
                       'spec_id', COALESCE(i.frame_spec_id, r.editing_state->>'legacy_frame_spec_id'),
                       'content_version', COALESCE(i.frame_content_version,
                           r.editing_state->>'legacy_frame_content_version')
                   ) ORDER BY i.position) FILTER (
                       WHERE m.published AND m.withdrawn_at IS NULL
                         AND COALESCE((r.editing_state->>'published')::boolean, true)
                         AND r.editing_state ? 'legacy_frame_spec_id'
                   ) AS frames
            FROM presentation.v2_page_item i
            JOIN presentation.v2_component m ON m.id = i.item_id
            JOIN presentation.v2_component_revision r ON r.component_id = m.id
                AND r.revision = COALESCE(i.item_revision, m.current_revision)
            WHERE i.page_id = c.id AND i.page_revision = c.current_revision
        ) members
        """,
        (pages_only, created_after, created_after, created_before, created_before, limit),
    )
    # Only the replay probe needs the legacy ids for recomputing derived frames.
    return [{k: v for k, v in row.items() if k != "frames" or (pages_only and v)} for row in rows]
