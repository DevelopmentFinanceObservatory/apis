"""Commit one withdrawal and deliver its release to Datasets."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import cast

from dfo_apis.datasets.serving.builds import component_retention
from dfo_apis.datasets.serving.builds.share_holds import release_share_slots
from dfo_apis.presentation.store import v2_components
from dfo_apis.presentation.store.shares import MAX_SHARE_CARDS
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline
from dfo_data_tools.platform.telemetry.job_output import key_digest

logger = logging.getLogger(__name__)


def release_withdrawal(
    *,
    presentation: DatasetStore,
    datasets: DatasetStore,
    component_id: str,
    deadline: float | None = None,
) -> bool:
    """Deliver an unacknowledged release and mark it delivered, after those of the slots of a
    mapped share and of the items withdrawn with a page.

    Every connection borrow ends by `deadline`, a `time.monotonic` instant, when one is given.
    A release refused there stays unacknowledged for `recover_component_writes` to deliver.
    """
    with presentation.transaction(deadline=deadline) as tx:
        pending = tx.fetch_one(
            """
            SELECT w.state_seq, ARRAY(
                SELECT old_id FROM presentation.v2_component_map
                WHERE comp_id = w.component_id AND kind = 'share'
                UNION
                SELECT s.id FROM presentation.v2_component_map m
                JOIN presentation.share s ON s.id = split_part(m.old_id, ':', 1)
                WHERE m.comp_id = w.component_id AND m.kind = 'slot'
                  AND m.authority = 'v1' AND s.deleted_at IS NOT NULL
                  AND NOT EXISTS (
                      SELECT 1 FROM presentation.v2_component_map parent
                      WHERE parent.old_id = s.id AND parent.kind = 'share'
                  )
                ORDER BY 1
            ) AS shares, ARRAY(
                SELECT slot.comp_id FROM presentation.v2_component_map parent
                JOIN presentation.v2_component_map slot
                  ON slot.kind = 'slot' AND slot.authority = 'v1'
                  AND starts_with(slot.old_id, parent.old_id || ':')
                JOIN presentation.component_withdrawal child ON child.component_id = slot.comp_id
                WHERE parent.comp_id = w.component_id AND parent.kind = 'share'
                  AND child.released_at IS NULL
                UNION
                SELECT shown.item_id FROM presentation.v2_page_item shown
                JOIN presentation.component_withdrawal child ON child.component_id = shown.item_id
                WHERE shown.page_id = w.component_id
                  AND child.cause = %s AND child.released_at IS NULL
                ORDER BY 1
            ) AS members
            FROM presentation.component_withdrawal w
            WHERE w.component_id = %s AND w.released_at IS NULL
            """,
            (v2_components.PAGE_CAUSE, component_id),
        )
    if pending is None:
        return False

    for share_id in cast(list[str], pending["shares"]):
        release_share_slots(
            datasets, share_id=share_id, max_slots=MAX_SHARE_CARDS, deadline=deadline
        )
    for member in cast(list[str], pending["members"]):
        release_withdrawal(
            presentation=presentation, datasets=datasets, component_id=member, deadline=deadline
        )
    component_retention.release_withdrawn(
        datasets,
        component_id=component_id,
        state_seq=cast(int, pending["state_seq"]),
        deadline=deadline,
    )
    with presentation.transaction(deadline=deadline) as tx:
        tx.execute(
            "UPDATE presentation.component_withdrawal SET released_at = now() "
            "WHERE component_id = %s AND released_at IS NULL",
            (component_id,),
        )
    return True


class NoLongerDrawn(Exception):
    """The component left the versions a takedown withdraws it for."""


def withdraw_component(
    *,
    presentation: DatasetStore,
    datasets: DatasetStore,
    component_id: str,
    cause: str,
    by: str,
    tags: Sequence[str] = (),
    expected_state_seq: int | None = None,
    expected_empty_slot: tuple[str, int] | None = None,
    drawing: Sequence[str] | None = None,
    deadline: float | None = None,
) -> bool:
    """Withdraw one component, optionally only at the sequence read by the caller, or only while
    it counts as drawing on one of the versions `drawing` (`v2_components.STILL_DRAWS`). An
    operator's `cause` takes over a withdrawal made for another one
    (`v2_components.raise_to_operator`). Any other cause leaves an earlier one as it is. The
    result is whether this call withdrew the component or took its withdrawal over.

    Every connection borrow ends by `deadline`, a `time.monotonic` instant, when one is given.

    Raises:
        NoLongerDrawn: The component draws on none of `drawing`.
    """
    with presentation.transaction(deadline=deadline) as tx:
        if expected_empty_slot is None:
            v2_components.lock_legacy_components(tx, [component_id])
        else:
            # A second mapper may have refilled this slot after the page read.
            old_slot, revision = expected_empty_slot
            share_id = old_slot.split(":", 1)[0]
            v2_components.lock_legacy(tx, [share_id])
            stamp = v2_components.legacy_stamp(tx, share_id, kind="share")
            if stamp is None or stamp[0] != revision or stamp[2] is not None:
                raise v2_components.LegacyOutOfDate
            mapped = tx.fetch_one(
                "SELECT 1 FROM presentation.v2_component_map WHERE old_id = %s "
                "AND comp_id = %s AND kind = 'slot' AND authority = 'v1' "
                "AND NOT EXISTS (SELECT 1 FROM presentation.v2_component_map "
                "WHERE old_id = %s AND authority = 'v2')",
                (old_slot, component_id, share_id),
            )
            if mapped is None:
                raise v2_components.LegacyOutOfDate
        component = v2_components.lock_components(tx, [component_id]).get(component_id)
        if component is None or (
            expected_state_seq is not None and component["state_seq"] != expected_state_seq
        ):
            return False
        changed = component["withdrawn_at"] is None
        # Under the lock, since a live slot can move after the caller read what draws.
        if changed and drawing is not None and not _still_draws(tx, component_id, drawing):
            raise NoLongerDrawn(component_id)
        if changed:
            v2_components.record_withdrawal(
                tx,
                component_id=component_id,
                state_seq=cast(int, component["state_seq"]) + 1,
                cause=cause,
                by=by,
                tags=tags,
            )
        elif cause.startswith(v2_components.OPERATOR_CAUSE):
            changed = v2_components.raise_to_operator(
                tx,
                component_id,
                reason=cause.removeprefix(v2_components.OPERATOR_CAUSE),
                by=by,
            )
    release_withdrawal(
        presentation=presentation, datasets=datasets, component_id=component_id, deadline=deadline
    )
    return changed


def _still_draws(tx: Transaction, component_id: str, versions: Sequence[str]) -> bool:
    row = tx.fetch_one(
        "SELECT 1 FROM presentation.v2_component_version v "
        "JOIN presentation.v2_component c ON c.id = v.comp_id "
        f"WHERE c.id = %s AND v.version_id = ANY(%s) AND {v2_components.STILL_DRAWS} LIMIT 1",
        (component_id, list(versions)),
    )
    return row is not None


def purge_tags(
    *, versions: Iterable[str] = (), components: Iterable[str] = (), pages: Iterable[str] = ()
) -> tuple[str, ...]:
    """Collect the origin cache tags of a withdrawal."""
    return tuple(sorted({*versions, *components, *pages}))


@dataclass(frozen=True, slots=True)
class TakedownImpact:
    """The component and page ids found by a Dataset takedown."""

    versions: tuple[str, ...]
    components: tuple[str, ...] = ()
    pages: tuple[str, ...] = ()
    failed: tuple[str, ...] = ()
    # Live share slots left to the component pass, which moves them to clean data.
    moving: tuple[str, ...] = ()
    # Live share slots that no component pass is scheduled to move: withdrawn, or left up and in
    # `failed` when the caller did not accept their withdrawal.
    unscheduled: tuple[str, ...] = ()

    @property
    def tags(self) -> tuple[str, ...]:
        """The origin tags that cover every affected representation."""
        return purge_tags(
            versions=self.versions, components=[*self.components, *self.moving], pages=self.pages
        )


def pages_referencing(tx: Transaction, component_ids: Sequence[str]) -> dict[str, set[str]]:
    """Page ancestors of each id across immutable page revisions."""
    if not component_ids:
        return {}
    rows = tx.fetch_all(
        """
        WITH RECURSIVE linked(item_id, page_id) AS (
            SELECT item_id, page_id FROM presentation.v2_page_item WHERE item_id = ANY(%s)
            UNION
            SELECT l.item_id, p.page_id
            FROM linked l JOIN presentation.v2_page_item p ON p.item_id = l.page_id
        )
        SELECT item_id, page_id FROM linked
        """,
        (list(component_ids),),
    )
    by_item: dict[str, set[str]] = {}
    for row in rows:
        by_item.setdefault(cast(str, row["item_id"]), set()).add(cast(str, row["page_id"]))
    return by_item


def withdraw_drawn_on(
    *,
    presentation: DatasetStore,
    datasets: DatasetStore,
    versions: Sequence[str],
    cause: str,
    by: str,
    withdraw_live_slots: bool = True,
) -> TakedownImpact:
    """Withdraw components indexed on these versions and collect affected page tags.

    Pages stay readable. Their withdrawn items stay as ids in every saved revision.
    The immutable index covers prior drawings and components that never wrote a `hold` row. A
    live share slot that shows another version by the time it is locked stays up
    (`v2_components.STILL_DRAWS`). One that shows a withdrawn version and that the component pass
    can still move stays up too, and its pass job is queued
    (`component_retention.moving_components`). Its reads refuse the withdrawn version until then.
    While no pass is scheduled it is withdrawn, and named in `unscheduled`. Without
    `withdraw_live_slots` it stays up and is named in `failed` too.
    """
    withdrawn_versions = tuple(sorted(set(versions)))
    if not withdrawn_versions:
        return TakedownImpact(())
    deadline = bounded_deadline(None)
    with presentation.transaction(deadline=deadline) as tx:
        rows = tx.fetch_all(
            f"""
            SELECT c.id, c.kind, v.version_id,
                c.withdrawn_at IS NULL AND {v2_components.LEGACY_LIVE_SLOT} AS live_slot
            FROM presentation.v2_component_version v
            JOIN presentation.v2_component c ON c.id = v.comp_id
            WHERE v.version_id = ANY(%s) AND {v2_components.STILL_DRAWS}
            """,
            (list(withdrawn_versions),),
        )
        direct_pages = {cast(str, row["id"]) for row in rows if row["kind"] == "page"}
        components: dict[str, set[str]] = {}
        for row in rows:
            if row["kind"] != "page":
                components.setdefault(cast(str, row["id"]), set()).add(cast(str, row["version_id"]))
        page_parents = pages_referencing(tx, sorted({*direct_pages, *components}))
        page_draws = (
            tx.fetch_all(
                """
            SELECT c.id, c.state_seq, array_agg(v.version_id ORDER BY v.version_id) AS roots
            FROM presentation.v2_component c
            JOIN presentation.v2_component_version v ON v.comp_id = c.id
                AND v.revision = c.current_revision AND v.role = 'snapshot'
            WHERE c.id = ANY(%s) AND c.kind = 'page' AND c.withdrawn_at IS NULL
            GROUP BY c.id, c.state_seq ORDER BY c.id
            """,
                (sorted(direct_pages),),
            )
            if direct_pages
            else []
        )

    failed, moved = [], set()
    moves = component_retention.SlotMoves()
    slots = {cast(str, row["id"]) for row in rows if row["live_slot"]}
    if slots:
        try:
            with datasets.transaction(deadline=deadline) as tx:
                moves = component_retention.moving_components(
                    tx, slots, versions=withdrawn_versions, job="add"
                )
        except Exception:
            # Withdrawing them would close for good what the pass could still move.
            failed.extend(slots)
            logger.exception("the live slots of a takedown could not be checked")
        if not withdraw_live_slots:
            failed.extend(moves.unscheduled)
    for component_id, displayed_versions in sorted(components.items()):
        if component_id in moves.moving or component_id in failed:
            continue
        tags = purge_tags(
            versions=displayed_versions,
            components=[component_id],
            pages=page_parents.get(component_id, ()),
        )
        try:
            withdraw_component(
                presentation=presentation,
                datasets=datasets,
                component_id=component_id,
                cause=cause,
                by=by,
                tags=tags,
                drawing=withdrawn_versions,
                deadline=deadline,
            )
        except NoLongerDrawn:
            moved.add(component_id)
        except Exception:
            failed.append(component_id)
            logger.exception(
                "component takedown failed for component_digest=%s",
                key_digest("component", component_id),
            )

    for page in page_draws:
        page_id = cast(str, page["id"])
        try:
            component_retention.reconcile_page_holds(
                datasets,
                component_id=page_id,
                state_seq=cast(int, page["state_seq"]),
                page_roots=cast(list[str], page["roots"]),
            )
        except Exception:
            failed.append(page_id)
            logger.exception(
                "page hold reconciliation failed for page_digest=%s", key_digest("page", page_id)
            )

    pages = set(direct_pages)
    for linked in page_parents.values():
        pages.update(linked)
    return TakedownImpact(
        versions=withdrawn_versions,
        components=tuple(sorted(components.keys() - moved - moves.moving)),
        pages=tuple(sorted(pages)),
        failed=tuple(sorted(failed)),
        moving=tuple(sorted(moves.moving)),
        unscheduled=tuple(sorted(moves.unscheduled - moved)),
    )
