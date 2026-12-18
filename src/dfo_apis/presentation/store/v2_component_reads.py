"""Read immutable component revisions and their current Presentation state."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict

from dfo_apis.stores.database.store import Transaction

type OwnerKind = Literal["user", "guest", "first_party"]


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
    return details


def sample_components(
    tx: Transaction, *, limit: int, created_after: datetime | None, created_before: datetime | None
) -> list[dict[str, Any]]:
    """Draw a bounded random sample of published current components."""
    return [
        dict(row)
        for row in tx.fetch_all(
            """
            SELECT c.id, c.kind, c.created_at,
                   CASE WHEN c.source_dataset IS NOT NULL AND c.source_version IS NULL
                        THEN 'live' ELSE 'fixed' END AS mode,
                   ARRAY(SELECT item_id FROM presentation.v2_page_item
                         WHERE page_id = c.id AND page_revision = c.current_revision
                         ORDER BY position) AS items
            FROM presentation.v2_component AS c
            WHERE c.published AND c.withdrawn_at IS NULL
              AND (%s::timestamptz IS NULL OR c.created_at >= %s)
              AND (%s::timestamptz IS NULL OR c.created_at < %s)
            ORDER BY random()
            LIMIT %s
            """,
            (created_after, created_after, created_before, created_before, limit),
        )
    ]
