"""Read immutable component revisions and their current Presentation state."""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from itertools import zip_longest
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict

from dfo_apis.stores.database.store import Transaction

# The protection `withdrawn_or_closed` gives. The rollback check (`stores/database/migrate.py`)
# refuses an image without this line while a closed account has a component left to withdraw.
HONOURS = "closed_accounts_in_components"

type OwnerKind = Literal["user", "guest", "first_party"]
type LegacyCard = tuple[str, int]
"""A v1 card and its revision."""
type ItemRef = tuple[str, int | None]
"""A component and one of its revisions, or `None` for the current one: how a page refers to an
item, and what `component_revisions` reads."""

COMPONENT_ID = re.compile(r"comp_[0-9A-HJKMNP-TV-Z]{26}")
"""The id of a component, matched whole."""

ROWS_KINDS = frozenset({"line", "bar", "table", "key_number"})
"""The kinds of a component that draws rows of a dataset version."""


def withdrawn_or_closed(component: str) -> str:
    """The SQL condition that the `v2_component` row `component` is withdrawn. Closing the account
    that owns it, or that its guest owner moved to, withdraws it at once
    (`v2_components.fence_subject`), before its own withdrawal is recorded. The owner is read as a
    scalar, one index probe a row, since the planner answers an `EXISTS` in a listing with a scan of
    every subject."""
    return f"""({component}.withdrawn_at IS NOT NULL OR COALESCE((
        SELECT 'deleted' IN (owner.state, COALESCE(account.state, ''))
        FROM presentation.component_subject owner
        LEFT JOIN presentation.component_subject account
          ON account.owner_kind = 'user' AND account.owner = owner.moved_to
        WHERE owner.owner_kind = {component}.owner_kind AND owner.owner = {component}.owner
    ), false))"""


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
    withdrawn: bool
    """Whether it is withdrawn, or the account that owns it is closed (`withdrawn_or_closed`)."""
    share_code: str | None = None
    share_code_behind: bool = False
    """Whether the code is the id of a v1 share that changed since the page was made from it, so that
    the id leads to the share and not to the page."""
    code_share: dict[str, Any] | None = None
    """The `kind` of the v1 share whose id the code is, and the part of its `payload` that
    `share_layout.shows_more` reads, where the payload may hold more than the page does."""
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

    @property
    def ref(self) -> ItemRef:
        return self.item_id, self.item_revision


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

# The part of a share's payload that `share_layout.shows_more` reads. A payload can be megabytes long
# and a listing reads up to 500 of them, so a card keeps what identifies it and leaves out its rows,
# and a note, title or view keeps the id of its card alone. When `shows_more` or `shown_cards` reads
# another field of the payload, or of a card, this list or the card's needs it too.
_SHOWN_PAYLOAD = """(
    SELECT jsonb_object_agg(field.key, CASE
        WHEN field.key IN ('widgets', 'textCards') THEN (
            SELECT COALESCE(jsonb_agg(jsonb_build_object(
                'id', card->'id', 'kind', card->'kind', 'turn', card->'turn', 'slot', card->'slot'
            ) ORDER BY place), '[]')
            FROM jsonb_array_elements(
                CASE jsonb_typeof(field.value) WHEN 'array' THEN field.value ELSE '[]' END
            ) WITH ORDINALITY AS cards (card, place))
        WHEN field.key IN ('notes', 'titles', 'views') THEN (
            SELECT COALESCE(jsonb_object_agg(card_id, true), '{}')
            FROM jsonb_object_keys(
                CASE jsonb_typeof(field.value) WHEN 'object' THEN field.value ELSE '{}' END
            ) AS card_id)
        ELSE field.value END)
    FROM jsonb_each(
        CASE jsonb_typeof(s.payload) WHEN 'object' THEN s.payload ELSE '{}' END
    ) AS field
    WHERE field.key IN (
        'widgets', 'textCards', 'notes', 'titles', 'views', 'theme', 'canvas', 'localIds',
        'removedIds', 'owedRemovals', 'pinnedIds', 'graceIds', 'graceTurn')
)"""

# `share_code_behind` applies `mapping.current_alias` to the code of a page made from a v1 share.
# `code_share` is read only for a payload with something that `share_layout.shows_more` counts, on
# a shown card or a hidden one.
_PROJECTION = f"""
SELECT c.*, {withdrawn_or_closed("c")} AS withdrawn, r.revision, r.editing_state, r.drawn_version,
       c.share_code IS NOT NULL AND EXISTS (
           SELECT 1 FROM presentation.v2_component_map m
           JOIN presentation.share s ON s.id = m.old_id
           WHERE m.old_id = c.share_code AND m.kind = 'share' AND m.authority = 'v1'
             AND (m.legacy_revision, m.legacy_owner, m.legacy_deleted_at) IS DISTINCT FROM (
                 (SELECT max(sr.revision) FROM presentation.share_revision sr
                  WHERE sr.share_id = s.id), s.owner, s.deleted_at)
       ) AS share_code_behind,
       (
           SELECT jsonb_build_object('kind', s.kind, 'payload', {_SHOWN_PAYLOAD})
           FROM presentation.v2_component_map m JOIN presentation.share s ON s.id = m.old_id
           WHERE m.old_id = c.share_code AND m.kind = 'share' AND (
               EXISTS (
                   SELECT 1
                   FROM (VALUES ('notes'), ('titles'), ('textCards'), ('views')) AS more (name)
                   WHERE s.payload->name NOT IN ('null', '{{}}', '[]'))
               OR jsonb_path_exists(
                   s.payload,
                   '$.widgets[*] ? (!exists(@.slot) || @.slot.type() != "number" || @.kind == "text")')
               OR s.payload->'theme' NOT IN ('null', '{{"preset": "default", "overrides": {{}}}}'))
       ) AS code_share"""
_REVISION_ENTRY_FIELDS = (
    "revision, created_at, drawn_version, "
    "COALESCE((editing_state->>'published')::boolean, true) AS published "
)
_PAGE_ITEM_FIELDS = "item_id, item_revision, frame_spec_id, frame_content_version "


def component_revision(
    tx: Transaction, component_id: str, *, revision: int | None = None
) -> ComponentRevision | None:
    """The one revision that `component_revisions` reads for a component."""
    ref = (component_id, revision)
    return component_revisions(tx, [ref]).get(ref)


def component_revisions(
    tx: Transaction, refs: Collection[ItemRef]
) -> dict[ItemRef, ComponentRevision]:
    """The selected or current revision that each of `refs` names, with the visibility of its
    component, for those that exist. One statement reads them all."""
    if not refs:
        return {}
    ids, revisions = zip(*dict.fromkeys(refs), strict=True)
    rows = tx.fetch_all(
        _PROJECTION + ", asked.revision AS asked_revision "
        "FROM unnest(%s::text[], %s::integer[]) AS asked(id, revision) "
        "JOIN presentation.v2_component AS c ON c.id = asked.id "
        "JOIN presentation.v2_component_revision AS r ON r.component_id = c.id "
        "AND r.revision = COALESCE(asked.revision, c.current_revision)",
        (list(ids), list(revisions)),
    )
    return {
        (cast(str, row["id"]), cast("int | None", row["asked_revision"])): (
            ComponentRevision.model_validate(row)
        )
        for row in rows
    }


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
    """The revision of `component_id` mapped from `revision` of the v1 card or share `old_id`,
    `None` where there is none. It is found even when the head has since changed."""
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


def mapped_page_versions(tx: Transaction, component_id: str) -> set[str]:
    """The versions that the revisions of a page mapped from a v1 share saved, up to the one the
    mapping made last. They stay kept once the page is edited in v2."""
    return {
        cast(str, row["version_id"])
        for row in tx.fetch_all(
            "SELECT DISTINCT v.version_id FROM presentation.v2_component_map m "
            "JOIN presentation.v2_component_version v ON v.comp_id = m.comp_id "
            "WHERE m.comp_id = %s AND m.kind = 'share' AND v.role = 'snapshot' "
            "AND v.revision <= m.legacy_revision",
            (component_id,),
        )
    }


def _entries(
    tx: Transaction, revisions: Iterable[ComponentRevision]
) -> dict[str, list[RevisionEntry]]:
    """The history of each component of `revisions` as it stood at its head, by component id."""
    heads: dict[str, int] = {}
    for each in revisions:
        heads[each.id] = max(each.current_revision, heads.get(each.id, 0))
    entries: dict[str, list[RevisionEntry]] = {component_id: [] for component_id in heads}
    if not heads:
        return entries
    for row in tx.fetch_all(
        "SELECT component_id, "
        + _REVISION_ENTRY_FIELDS
        + "FROM presentation.v2_component_revision "
        "JOIN unnest(%s::text[], %s::integer[]) AS selected(head_id, head_revision) "
        "ON component_id = head_id AND revision <= head_revision "
        "ORDER BY component_id, revision",
        (list(heads), list(heads.values())),
    ):
        entries[cast(str, row["component_id"])].append(RevisionEntry.model_validate(row))
    return entries


def page_items(tx: Transaction, component_id: str, revision: int) -> list[ReadPageItem]:
    """Return the items from exactly one page revision in saved order."""
    return _recorded_items(tx, [(component_id, revision)])[component_id, revision]


def _recorded_items(
    tx: Transaction, pages: Collection[tuple[str, int]]
) -> dict[tuple[str, int], list[ReadPageItem]]:
    """The items of each of `pages`, a page and one of its revisions, in saved order."""
    items: dict[tuple[str, int], list[ReadPageItem]] = {page: [] for page in pages}
    if not items:
        return items
    ids, revisions = zip(*items, strict=True)
    for row in tx.fetch_all(
        "SELECT page_id, page_revision, " + _PAGE_ITEM_FIELDS + "FROM presentation.v2_page_item "
        "JOIN unnest(%s::text[], %s::integer[]) AS selected(head_id, head_revision) "
        "ON page_id = head_id AND page_revision = head_revision "
        "ORDER BY page_id, page_revision, position",
        (list(ids), list(revisions)),
    ):
        page = (cast(str, row["page_id"]), cast(int, row["page_revision"]))
        items[page].append(ReadPageItem.model_validate(row))
    return items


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
    return [item.ref for item in items]


def external_legacy_slots(
    tx: Transaction, item_ids: Sequence[str], *, page_id: str | None
) -> set[str]:
    """Those of `item_ids` that are v1 live slots which a different page's legacy edit can
    retire."""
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


def _shown_items(
    tx: Transaction,
    pages: Sequence[ComponentRevision],
    recorded: Mapping[tuple[str, int], list[ReadPageItem]],
) -> dict[tuple[str, int], list[ReadPageItem]]:
    """The items each of `pages` shows, by its id and revision: those `recorded` for it, or the
    saved members of a past revision or of a retired live projection."""
    items = {(page.id, page.revision): recorded[page.id, page.revision] for page in pages}
    projected = [
        (page, share)
        for page in pages
        if (share := _legacy_share(page)) is not None
        and any(item.item_revision is None for item in items[page.id, page.revision])
    ]
    retired = _snapshots(tx, {page.id: share for page, (share, _) in projected if page.current})
    projected = [each for each in projected if not each[0].current or each[0].id in retired]
    recovered = _recovered(
        tx,
        {
            share
            for page, share in projected
            if not isinstance(page.editing_state.get("legacy_saved_items"), list)
        },
    )
    shared = _still_shared(tx, {share for page, (share, _) in projected if page.current})
    for page, share in projected:
        place = (page.id, page.revision)
        if (rows := recovered.get(share)) is None:
            saved = page.editing_state["legacy_saved_items"]
            kept = [ReadPageItem.model_validate(item) for item in saved]
        else:
            kept = [
                row or item.model_copy(update={"available": False})
                for item, row in zip_longest(items[place], rows[: len(items[place])])
            ]
        if page.current:
            on_share = shared.get(share[0], set())
            kept = [
                item if item.item_id in on_share else item.model_copy(update={"available": False})
                for item in kept
            ]
        items[place] = kept
    return items


def _legacy_share(page: ComponentRevision) -> tuple[str, int] | None:
    """The v1 share and its revision that `page` was mapped from."""
    share = page.editing_state.get("legacy_share_id")
    revision = page.editing_state.get("legacy_share_revision")
    return (share, revision) if isinstance(share, str) and isinstance(revision, int) else None


def _snapshots(tx: Transaction, shares: Mapping[str, str]) -> set[str]:
    """The pages of `shares`, share ids by page id, whose share is a snapshot that v1 still
    writes."""
    if not shares:
        return set()
    rows = tx.fetch_all(
        "SELECT DISTINCT m.comp_id FROM unnest(%s::text[], %s::text[]) AS asked(page_id, share_id) "
        "JOIN presentation.share s ON s.id = asked.share_id AND s.mode = 'snapshot' "
        "JOIN presentation.v2_component_map m ON m.old_id = s.id "
        "AND m.comp_id = asked.page_id AND m.authority = 'v1'",
        (list(shares), list(shares.values())),
    )
    return {cast(str, row["comp_id"]) for row in rows}


def _recovered(
    tx: Transaction, shares: Collection[tuple[str, int]]
) -> dict[tuple[str, int], list[ReadPageItem | None]]:
    """The saved card and frame of each slot of `shares`, a v1 share and its revision, in slot
    order, `None` for a card that has none. A mapper that recorded only the moving slot id left
    them to the append-only v1 slots and the canonical card's immutable revision."""
    slots: dict[tuple[str, int], list[ReadPageItem | None]] = {share: [] for share in shares}
    if not slots:
        return slots
    ids, revisions = zip(*slots, strict=True)
    for row in tx.fetch_all(
        """
        SELECT s.share_id, s.revision AS share_revision,
               frozen.comp_id AS item_id, frozen.revision AS item_revision,
               s.frame_spec_id, s.frame_content_version
        FROM unnest(%s::text[], %s::integer[]) AS asked(share_id, revision)
        JOIN presentation.share_slot s
          ON s.share_id = asked.share_id AND s.revision = asked.revision
        LEFT JOIN LATERAL (
            SELECT m.comp_id, r.revision
            FROM presentation.v2_component_map m
            JOIN presentation.v2_component_revision r ON r.component_id = m.comp_id
            WHERE m.old_id = s.component_id AND m.kind = 'component'
              AND r.editing_state->>'legacy_component_id' = s.component_id
              AND r.editing_state->>'legacy_revision' = s.component_revision::text
            ORDER BY r.revision LIMIT 1
        ) frozen ON true
        WHERE s.component_id IS NOT NULL
        ORDER BY s.share_id, s.revision, s.slot
        """,
        (list(ids), list(revisions)),
    ):
        slots[cast(str, row["share_id"]), cast(int, row["share_revision"])].append(
            None if row["item_id"] is None else ReadPageItem.model_validate(row)
        )
    return slots


def _still_shared(tx: Transaction, shares: Collection[str]) -> dict[str, set[str]]:
    """The cards that each of `shares` still shows, by share id. The mapper can refuse a share's
    newest revision, and its page then stands at an earlier one."""
    shown: dict[str, set[str]] = {}
    if not shares:
        return shown
    for row in tx.fetch_all(
        """
        SELECT s.share_id, m.comp_id FROM presentation.share_slot s
        JOIN presentation.v2_component_map m ON m.old_id = s.component_id AND m.kind = 'component'
        WHERE s.share_id = ANY(%s) AND s.revision = (
            SELECT max(r.revision) FROM presentation.share_revision r
            WHERE r.share_id = s.share_id)
        """,
        (sorted(shares),),
    ):
        shown.setdefault(cast(str, row["share_id"]), set()).add(cast(str, row["comp_id"]))
    return shown


@dataclass(frozen=True, slots=True)
class StoredComponent:
    """One revision of a component with the listed entries, items and `live` state it is read by."""

    revision: ComponentRevision
    entries: list[RevisionEntry]
    items: list[ReadPageItem]
    live: bool


def stored_revisions(
    tx: Transaction, revisions: Sequence[ComponentRevision]
) -> list[StoredComponent]:
    """Each of `revisions` with its entries, and for a page its items, in a number of statements
    that does not grow with them."""
    entries = _entries(tx, revisions)
    pages = {(each.id, each.revision): each for each in revisions if each.kind == "page"}
    recorded = _recorded_items(tx, pages.keys())
    # A page can stand at two of its revisions, whose items differ.
    keys = {page: f"{page[0]}:{page[1]}" for page in pages}
    live = live_pages(tx, {keys[page]: item_refs(items) for page, items in recorded.items()})
    shown = _shown_items(tx, list(pages.values()), recorded)
    return [
        StoredComponent(
            revision=each,
            entries=[row for row in entries[each.id] if row.revision <= each.current_revision],
            items=shown.get((each.id, each.revision), []),
            live=keys.get((each.id, each.revision)) in live,
        )
        for each in revisions
    ]


def stored_component(tx: Transaction, component_id: str) -> StoredComponent:
    """The current revision of a component that exists, withdrawn or not."""
    revision = component_revision(tx, component_id)
    assert revision is not None
    return stored_revisions(tx, [revision])[0]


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
            _PROJECTION + " FROM presentation.v2_component AS c "
            "JOIN presentation.v2_component_revision AS r ON r.component_id = c.id "
            f"AND r.revision = c.current_revision WHERE NOT {withdrawn_or_closed('c')} "
            f"AND {scope} {cursor}ORDER BY c.created_at DESC, c.id LIMIT %s",
            params,
        )
    ]


def sample_components(
    tx: Transaction,
    *,
    limit: int,
    created_after: datetime | None,
    created_before: datetime | None,
    pages_only: bool = False,
) -> list[dict[str, Any]]:
    """Draw a bounded random sample of published current components. Those of a closed account are
    left out once it is drawn, so the draw reads no owner of the rest."""
    rows = tx.fetch_all(
        f"""
        WITH sample AS MATERIALIZED (
            SELECT id, kind, created_at, current_revision, source_dataset, source_version,
                   owner_kind, owner, withdrawn_at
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
               COALESCE(members.items, '{{}}') AS items,
               members.frames
        FROM sample c
        CROSS JOIN LATERAL (
            SELECT array_agg(i.item_id ORDER BY i.position) AS items,
                   bool_or(i.item_revision IS NULL AND m.source_dataset IS NOT NULL
                           AND m.source_version IS NULL) FILTER (
                       WHERE m.published AND NOT {withdrawn_or_closed("m")}
                         AND COALESCE((r.editing_state->>'published')::boolean, true)
                   ) AS live,
                   jsonb_agg(jsonb_build_object(
                       'id', i.item_id, 'revision', r.revision,
                       'spec_id', COALESCE(i.frame_spec_id, r.editing_state->>'legacy_frame_spec_id'),
                       'content_version', COALESCE(i.frame_content_version,
                           r.editing_state->>'legacy_frame_content_version')
                   ) ORDER BY i.position) FILTER (
                       WHERE m.published AND NOT {withdrawn_or_closed("m")}
                         AND COALESCE((r.editing_state->>'published')::boolean, true)
                         AND r.editing_state ? 'legacy_frame_spec_id'
                   ) AS frames
            FROM presentation.v2_page_item i
            JOIN presentation.v2_component m ON m.id = i.item_id
            JOIN presentation.v2_component_revision r ON r.component_id = m.id
                AND r.revision = COALESCE(i.item_revision, m.current_revision)
            WHERE i.page_id = c.id AND i.page_revision = c.current_revision
        ) members
        WHERE NOT {withdrawn_or_closed("c")}
        """,
        (pages_only, created_after, created_after, created_before, created_before, limit),
    )
    # Only the replay probe needs the legacy ids for recomputing derived frames.
    return [{k: v for k, v in row.items() if k != "frames" or (pages_only and v)} for row in rows]
