"""Project v1 cards and shares to v2 without changing saved revisions and frames."""

from __future__ import annotations

import json
import logging
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence, Set
from contextlib import nullcontext, suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from time import monotonic
from typing import Literal, cast
from uuid import uuid4

from pydantic_settings import BaseSettings, SettingsConfigDict

from dfo_apis.datasets.serving.builds import component_retention, keeping
from dfo_apis.presentation.components.mapped_card import (
    CARD_KINDS,
    INTENT_FIELDS,
    CardCheck,
    DeferralCode,
    MappingDeferred,
    mapped_intent,
)
from dfo_apis.presentation.components.withdraw import withdraw_component
from dfo_apis.presentation.components.write import (
    Edit,
    EditConflict,
    IntentAbandoned,
    LegacyProjection,
    PageItem,
    write_component,
)
from dfo_apis.presentation.store import v2_components
from dfo_apis.presentation.store.revisions import read_revision_under
from dfo_apis.presentation.store.v2_components import Owner, Row
from dfo_apis.stores.artifacts.named import NamedCopies
from dfo_apis.stores.database import pinned_map, v2_versions
from dfo_apis.stores.database.connection import default_is_broken
from dfo_apis.stores.database.errors import PoolTimeoutError
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_data_tools.assembler.core.ports import FrameRef, RevisionRecord
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline
from dfo_data_tools.platform.wire.store_errors import extract_sqlstate

logger = logging.getLogger(__name__)
_MAP_BATCH = 500
# The scheduled Cloud Run Job stops after one hour. Reclaim a cursor whose runner died.
_MAP_LEASE = timedelta(hours=1)
_SCHEDULED_SECONDS = 120.0
"""How long one scheduled scan starts new ids for. A card is drawn before it maps, and the ids that
stay on v1 are drawn again on every scan, so the scan stops here and the next one goes on."""
# Connection failures, exhausted resources and a server shutting down or starting up. A
# cancelled statement (57014) can come from one id's rows, so it defers that id alone.
_OUTAGE_SQLSTATES = ("08", "53", "57P")

type LegacyKind = Literal["component", "share", "slot"]
type Frame = tuple[str, str]


class _MappingSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DFO_")

    v2_mount_components: bool = False


def mapping_enabled() -> bool:
    """The periodic map follows the component mount setting."""
    return _MappingSettings().v2_mount_components


type Undrawn = Literal["no_figures", "frame_gone"]
"""Why a mapped card has no rows on `/v2`: a note or source card draws none (`no_figures`), and
a card whose frame expired or was withdrawn can draw none (`frame_gone`). The website keeps a
link that shows one on its v1 page."""


@dataclass(frozen=True, slots=True)
class Outcome:
    """What one run did with an old id, or would do in a dry run. `kind` is the `/v2` kind of a
    card and of the card a one-card share shows, or `canvas`. `mode` is `live` or `snapshot`
    for a share and `card` for a card, which has no link of its own. `code` says why the id
    stays on v1: a `DeferralCode` when `result` is `deferred`, and an `Undrawn` for a mapped id
    with an item that `/v2` draws without rows."""

    old_id: str
    kind: str
    mode: str
    result: Literal["mapped", "repaired", "deferred"]
    code: DeferralCode | Undrawn | None = None
    detail: str = ""


def outcome_counts(outcomes: Iterable[Outcome]) -> list[dict[str, object]]:
    """The outcomes counted by result, code, kind and mode, in that order."""
    counts = Counter((o.result, o.code or "", o.kind, o.mode) for o in outcomes)
    return [
        {"result": result, "code": code or None, "kind": kind, "mode": mode, "count": count}
        for (result, code, kind, mode), count in sorted(counts.items())
    ]


@dataclass(frozen=True, slots=True)
class Mapped:
    """How many old ids advanced and which need another pass, with each id's `Outcome`."""

    mapped: int
    deferred: int
    next_after: str | None
    outcomes: tuple[Outcome, ...] = field(default=(), compare=False)


def mapped_component_id(presentation: DatasetStore, old_id: str) -> str | None:
    """Resolve a current map, leaving missing or stale identities on the v1 reader."""
    with presentation.transaction(deadline=bounded_deadline(None)) as tx:
        return current_alias(tx, old_id)


def current_alias(tx: Transaction, old_id: str) -> str | None:
    """Resolve the alias in the same transaction that checks the target's visibility."""
    mapped = _current(tx, old_id)
    if mapped is None:
        return None
    if mapped["authority"] == "v1":
        observed = v2_components.legacy_stamp(tx, old_id, kind=cast(LegacyKind, mapped["map_kind"]))
        if observed != (
            mapped["legacy_revision"],
            mapped["legacy_owner"],
            mapped["legacy_deleted_at"],
        ):
            return None
    return cast(str, mapped["id"])


def current_card_projection(tx: Transaction, component_id: str) -> bool:
    """Check that a mapped card or slot still represents its legacy identity."""
    matches = tx.fetch_all(
        "SELECT old_id FROM presentation.v2_component_map "
        "WHERE comp_id = %s AND kind IN ('component', 'slot') LIMIT 2",
        (component_id,),
    )
    return len(matches) == 1 and current_alias(tx, cast(str, matches[0]["old_id"])) == component_id


def reconcile_owners(presentation: DatasetStore, owners: Mapping[str, str | None]) -> int:
    """Apply a signed-in share owner export to v1 rows still under legacy authority."""
    changed = 0
    for old_id, owner in sorted(owners.items()):
        with presentation.transaction(deadline=bounded_deadline(None)) as tx:
            v2_components.lock_legacy(tx, [old_id])
            taken = tx.fetch_one(
                """
                SELECT 1 FROM presentation.v2_component_map
                WHERE authority = 'v2' AND (old_id = %s OR starts_with(old_id, %s)) LIMIT 1
                """,
                (old_id, old_id + ":"),
            )
            if taken is not None:
                continue
            row = tx.fetch_one(
                "UPDATE presentation.share SET owner = %s "
                "WHERE id = %s AND owner IS DISTINCT FROM %s RETURNING id",
                (owner, old_id, owner),
            )
            changed += row is not None
    return changed


def _store_outage(exc: Exception) -> bool:
    """Whether the error looks like a store that cannot be reached, which fails every id alike,
    as opposed to one id's stored projection or statement failing."""
    return (
        default_is_broken(exc)
        or isinstance(exc, PoolTimeoutError)
        or (extract_sqlstate(exc) or "").startswith(_OUTAGE_SQLSTATES)
    )


def _answers(store: DatasetStore) -> bool:
    """Whether the store answers a query now."""
    try:
        with store.transaction(deadline=bounded_deadline(None)) as tx:
            return tx.fetch_one("SELECT 1 AS up") is not None
    except Exception:
        return False


_DEFERRED = (
    MappingDeferred,
    EditConflict,
    IntentAbandoned,
    v2_components.LegacyOutOfDate,
    v2_components.SubjectInactive,
    component_retention.ComponentWithdrawn,
    component_retention.ReservationCancelled,
    keeping.KeepUnfinished,
    keeping.VersionExpired,
    keeping.VersionUnknown,
    keeping.VersionWithdrawn,
)
"""The refusals that defer one old id."""


def _deferral_code(exc: Exception) -> DeferralCode:
    if isinstance(exc, MappingDeferred):
        return exc.code
    if isinstance(exc, keeping.KeepUnfinished):
        return "keep_unfinished"
    if isinstance(exc, keeping.VersionExpired | keeping.VersionUnknown | keeping.VersionWithdrawn):
        return "version_unavailable"
    return "changed_during_map"


_WITHOUT_INTENT = f"""
    r.editing_state->>'legacy_frame_spec_id' IS NOT NULL
    AND r.editing_state->>'legacy_component_id' IS NOT NULL
    AND r.editing_state->>'kind' IN ({", ".join(f"'{kind}'" for kind in INTENT_FIELDS)})
    AND r.editing_state->'select'->'intent' IS NULL
"""
"""Whether revision `r` is a mapped card that draws rows and has no intent. A `/v2` edit of the
selection or the source drops the legacy fields, so its revision never matches."""

_REVISIONS_OF = """
    SELECT r.component_id, r.revision, true AS own
    FROM presentation.v2_component_map old
    JOIN presentation.v2_component_revision r ON r.component_id = old.comp_id
    WHERE (old.kind = 'component' AND old.old_id = {old_id})
       OR (old.kind = 'slot' AND starts_with(old.old_id, {old_id} || ':'))
    UNION ALL
    SELECT i.item_id, i.item_revision, false
    FROM presentation.v2_component_map old
    JOIN presentation.v2_component page ON page.id = old.comp_id
    JOIN presentation.v2_page_item i
      ON i.page_id = page.id AND i.page_revision = page.current_revision
    WHERE old.kind = 'share' AND old.old_id = {old_id} AND i.item_revision IS NOT NULL
"""
"""The stored revisions behind an old id: its own, which are the card's or its live slots', and
the card revisions a saved page pins, which belong to those cards."""


def map_components(
    *,
    presentation: DatasetStore,
    datasets: DatasetStore,
    copies: NamedCopies,
    check: CardCheck,
    limit: int = _MAP_BATCH,
    after: str = "",
    dry_run: bool = False,
    stop_at: float | None = None,
) -> Mapped:
    """Map at most one batch of changed v1 ids and return its continuation.

    A card that draws rows maps with its v1 intent as `select.intent`, once `check` finds that
    `/v2` draws it as v1 does. A card mapped earlier without an intent gets one in its stored
    revisions, under the same check. With `dry_run` the same ids go through the same reads and
    checks, and nothing is written. The batch ends early once `time.monotonic()` passes
    `stop_at`.

    Each revision commits through the recoverable writer. A missing equivalent
    frame leaves the old id on its v1 reader. A withdrawn or expired frame is recorded
    without a hold, so a page that shows one still maps. Search and conversation shares
    stay on that reader because they have no page representation. An id that fails
    is logged and deferred. An error that looks like a store outage raises when a store also
    fails a probe, and otherwise defers its id alone.
    """
    if limit < 1:
        raise ValueError("the mapping limit must be positive")
    with presentation.transaction(deadline=bounded_deadline(None)) as tx:
        if (
            tx.fetch_one("SELECT 1 WHERE to_regclass('presentation.v2_component_map') IS NOT NULL")
            is None
        ):
            return Mapped(0, 0, None)
        candidates = _candidates(tx, after=after, limit=limit + 1)

    mapper = _Mapper(presentation, datasets, copies, check, dry_run=dry_run)
    outcomes: list[Outcome] = []
    old_id = after
    for row in candidates[:limit]:
        old_id = cast(str, row["old_id"])
        kind = CARD_KINDS.get(cast(str, row["shape"]), cast(str, row["shape"]))
        mode = cast(str | None, row["mode"]) or "card"
        mapper.undrawn.clear()
        try:
            if row["changed"]:
                if row["kind"] == "component":
                    mapper.card(old_id)
                else:
                    mapper.share(old_id)
            repaired = mapper.repair(old_id)
        except _DEFERRED as exc:
            code = _deferral_code(exc)
            logger.info("component_mapping_deferred id=%s code=%s reason=%s", old_id, code, exc)
            outcomes.append(Outcome(old_id, kind, mode, "deferred", code, str(exc)))
        except Exception as exc:
            if _store_outage(exc) and not (_answers(presentation) and _answers(datasets)):
                # The cursor stays before this batch, so the next run starts it again.
                raise
            logger.exception("component_mapping_failed id=%s", old_id)
            outcomes.append(
                Outcome(old_id, kind, mode, "deferred", "failed", f"{type(exc).__name__}: {exc}")
            )
        else:
            if row["changed"] or repaired:
                result = "mapped" if row["changed"] else "repaired"
                undrawn = min(mapper.undrawn, default=None)
                outcomes.append(Outcome(old_id, kind, mode, result, undrawn))
        if stop_at is not None and monotonic() >= stop_at:
            break
    more = bool(candidates) and old_id != candidates[-1]["old_id"]
    next_after = old_id if more else None
    deferred = sum(outcome.result == "deferred" for outcome in outcomes)
    return Mapped(len(outcomes) - deferred, deferred, next_after, tuple(outcomes))


def map_scheduled_components(
    *,
    presentation: DatasetStore,
    datasets: DatasetStore,
    copies: NamedCopies,
    check: CardCheck,
) -> Mapped:
    """Claim the periodic cursor and scan the next batch without blocking an overlapping run."""
    lease = uuid4()
    with presentation.transaction(deadline=bounded_deadline(None)) as tx:
        if (
            tx.fetch_one(
                "SELECT 1 WHERE to_regclass('presentation.component_mapping_cursor') IS NOT NULL"
            )
            is None
        ):
            return Mapped(0, 0, None)
        row = tx.fetch_one(
            """
            UPDATE presentation.component_mapping_cursor
            SET lease_id = %s, lease_until = now() + %s::interval
            WHERE singleton AND (lease_until IS NULL OR lease_until <= now())
            RETURNING resume_after
            """,
            (lease, _MAP_LEASE),
        )
    if row is None:
        return Mapped(0, 0, None)
    after = cast(str, row["resume_after"])
    try:
        result = map_components(
            presentation=presentation,
            datasets=datasets,
            copies=copies,
            check=check,
            after=after,
            stop_at=monotonic() + _SCHEDULED_SECONDS,
        )
        after = result.next_after or ""
        return result
    finally:
        with presentation.transaction(deadline=bounded_deadline(None)) as tx:
            tx.execute(
                "UPDATE presentation.component_mapping_cursor "
                "SET resume_after = %s, lease_id = NULL, lease_until = NULL "
                "WHERE singleton AND lease_id = %s",
                (after, lease),
            )


def _candidates(tx: Transaction, *, after: str, limit: int) -> list[Row]:
    """The old ids after `after` whose v1 row changed since it was mapped (`changed`), and those
    that show a mapped revision without an intent (`_REVISIONS_OF`). `shape` is the card's v1
    type, the type of the card a one-card share shows, or `canvas`."""
    return tx.fetch_all(
        f"""
        WITH share_head AS (
            SELECT share_id, max(revision) AS revision FROM presentation.share_revision GROUP BY share_id
        ), source AS (
            SELECT h.component_id AS old_id, 'component' AS kind, h.revision, NULL::text AS owner,
                   NULL::timestamptz AS deleted_at, NULL::text AS mode,
                   h.component_id AS card_id, h.revision AS card_revision
            FROM (SELECT component_id, max(revision) AS revision FROM presentation.component_revision
                  GROUP BY component_id) h
            UNION ALL
            SELECT s.id, 'share', h.revision, s.owner, s.deleted_at, s.mode,
                   sl.component_id, sl.component_revision
            FROM presentation.share s JOIN share_head h ON h.share_id = s.id
            LEFT JOIN presentation.share_slot sl
              ON s.kind = 'card' AND sl.share_id = s.id AND sl.revision = h.revision AND sl.slot = 1
            WHERE s.kind IN ('card', 'canvas')
        ), candidate AS (
            SELECT s.*, (m.old_id IS NULL OR (m.authority = 'v1' AND (
                m.legacy_revision < s.revision OR m.legacy_owner IS DISTINCT FROM s.owner
                OR m.legacy_deleted_at IS DISTINCT FROM s.deleted_at
                OR ((s.deleted_at IS NOT NULL OR s.mode = 'snapshot') AND EXISTS (
                    SELECT 1 FROM presentation.v2_component_map slot
                    JOIN presentation.v2_component c ON c.id = slot.comp_id
                    WHERE slot.kind = 'slot' AND slot.authority = 'v1'
                      AND starts_with(slot.old_id, s.old_id || ':') AND c.withdrawn_at IS NULL
                ))
            ))) AS changed
            FROM source s LEFT JOIN presentation.v2_component_map m ON m.old_id = s.old_id
            WHERE s.old_id > %s
              -- A withdrawn card takes no later revision.
              AND NOT (s.kind = 'component' AND EXISTS (
                  SELECT 1 FROM presentation.v2_component c
                  WHERE c.id = m.comp_id AND c.withdrawn_at IS NOT NULL
              ))
        )
        SELECT s.old_id, s.kind, s.mode, s.changed,
            COALESCE(card.stored_intent->>'type', 'canvas') AS shape
        FROM candidate s LEFT JOIN presentation.component_revision card
          ON card.component_id = s.card_id AND card.revision = s.card_revision
        WHERE s.changed OR EXISTS (
            SELECT 1 FROM ({_REVISIONS_OF.format(old_id="s.old_id")}) mine
            JOIN presentation.v2_component c ON c.id = mine.component_id AND c.withdrawn_at IS NULL
            JOIN presentation.v2_component_revision r
              ON r.component_id = mine.component_id AND r.revision = mine.revision
            WHERE {_WITHOUT_INTENT}
        )
        ORDER BY s.old_id LIMIT %s
        """,
        (after, limit),
    )


def _current(tx: Transaction, old_id: str) -> Row | None:
    return tx.fetch_one(
        "SELECT c.*, m.kind AS map_kind, m.authority, m.legacy_revision, m.legacy_owner, m.legacy_deleted_at, w.cause AS withdrawal_cause "
        "FROM presentation.v2_component_map m JOIN presentation.v2_component c ON c.id = m.comp_id "
        "LEFT JOIN presentation.component_withdrawal w ON w.component_id = c.id "
        "WHERE m.old_id = %s",
        (old_id,),
    )


@dataclass(frozen=True, slots=True)
class _Source:
    old_id: str
    kind: LegacyKind
    head: int
    owner: str | None
    deleted_at: datetime | None
    current: Row | None

    @property
    def mapped_revision(self) -> int:
        return cast(int, self.current["legacy_revision"]) if self.current else 0

    @property
    def mapped_id(self) -> str | None:
        return cast(str, self.current["id"]) if self.current else None

    def includes(self, revision: int) -> bool:
        return bool(
            self.current
            and (
                self.current["authority"] == "v2"
                or self.current["withdrawn_at"] is not None
                or (
                    self.mapped_revision >= revision
                    and self.current["legacy_owner"] == self.owner
                    and self.current["legacy_deleted_at"] == self.deleted_at
                )
            )
        )


@dataclass(frozen=True, slots=True)
class _Mapper:
    """Maps one old id at a time. A dry run takes the same path, and `commit` records the row it
    would write in `planned`, which `source` reads back."""

    presentation: DatasetStore
    datasets: DatasetStore
    copies: NamedCopies
    check: CardCheck
    dry_run: bool = False
    planned: dict[str, Row] = field(default_factory=dict)
    undrawn: set[Undrawn] = field(default_factory=set)
    checked: dict[tuple[object, ...], MappingDeferred | None] = field(default_factory=dict)

    def source(self, old_id: str, *, kind: LegacyKind) -> _Source:
        with self.presentation.transaction(deadline=bounded_deadline(None)) as tx:
            stamp = v2_components.legacy_stamp(tx, old_id, kind=kind)
            current = self.planned.get(old_id) or _current(tx, old_id)
        if stamp is None:
            raise MappingDeferred("record_missing", "the source has no recorded revision")
        return _Source(old_id, kind, *stamp, current)

    def card(self, old_id: str, *, through: int | None = None) -> tuple[str, int]:
        """Map the card and return its id with the revision a page can pin.

        That is `through`, or the last mapped revision of a card withdrawn before it.
        """
        source = self.source(old_id, kind="component")
        target = through if through is not None else source.head
        while not source.includes(target):
            revision = min(target, source.mapped_revision + 1)
            if source.mapped_revision >= revision:
                revision = source.mapped_revision
            self.card_revision(source, old_id, revision)
            updated = self.source(old_id, kind="component")
            if updated == source:
                raise MappingDeferred(
                    "changed_during_map", "the component projection did not advance"
                )
            source = updated
        assert source.current is not None and source.mapped_id is not None
        if source.mapped_revision < target and source.current["withdrawn_at"] is None:
            raise MappingDeferred(
                "changed_during_map", "the mapped component cannot record the requested revision"
            )
        return source.mapped_id, min(target, source.mapped_revision)

    def share(self, old_id: str) -> str:
        if not self.dry_run:
            with self.presentation.transaction(deadline=bounded_deadline(None)) as tx:
                v2_components.record_legacy_snapshot_slots(tx, old_id)
        source = self.source(old_id, kind="share")
        while not source.includes(source.head):
            revision = min(source.head, source.mapped_revision + 1)
            row, slots = self.read_share_revision(old_id, revision)
            live = row["mode"] == "live" and revision == source.head and source.deleted_at is None
            items, saved_items, versions = self.page_items(source, slots, live=live)
            state: dict[str, object] = {
                "kind": "page",
                "items": [item.id for item in items],
                "published": source.deleted_at is None,
                "legacy_share_id": old_id,
                "legacy_share_revision": revision,
            }
            if live:
                state["legacy_saved_items"] = [
                    {
                        "item_id": item.id,
                        "item_revision": item.revision,
                        "frame_spec_id": item.frame_spec_id,
                        "frame_content_version": item.frame_content_version,
                    }
                    for item in saved_items
                ]
            if row["title"] is not None:
                state["title"] = row["title"]
            roots = versions | self.retained_page_versions(source)
            self.commit(
                source,
                state=state,
                revision=revision,
                created_at=cast(datetime, row["created_at"]),
                items=items,
                # The index names every saved version, and the page holds the available ones.
                versions=tuple(sorted(self.available(roots))),
                snapshot_versions=tuple(sorted(roots)),
                retain_existing=True,
            )
            updated = self.source(old_id, kind="share")
            if updated == source:
                raise MappingDeferred("changed_during_map", "the share projection did not advance")
            source = updated
        if source.deleted_at is not None and not self.dry_run:
            self.withdraw_share_slots(source.old_id)
        assert source.mapped_id is not None
        return source.mapped_id

    def withdraw_share_slots(self, old_id: str) -> None:
        with self.presentation.transaction(deadline=bounded_deadline(None)) as tx:
            slots = tx.fetch_all(
                "SELECT comp_id FROM presentation.v2_component_map "
                "WHERE kind = 'slot' AND authority = 'v1' AND starts_with(old_id, %s)",
                (old_id + ":",),
            )
        for slot in slots:
            withdraw_component(
                presentation=self.presentation,
                datasets=self.datasets,
                component_id=cast(str, slot["comp_id"]),
                cause="legacy_share_deleted",
                by="v1",
                deadline=bounded_deadline(None),
            )

    def page_items(
        self, source: _Source, slots: Sequence[Row], *, live: bool
    ) -> tuple[tuple[PageItem, ...], tuple[PageItem, ...], set[str]]:
        items = []
        saved_items = []
        versions = set()
        for slot in slots:
            card_id = cast(str | None, slot["component_id"])
            old_slot = f"{source.old_id}:{slot['slot']}"
            if card_id is None:
                if live and not self.dry_run:
                    self.withdraw_empty_slot(old_slot, revision=source.head)
                continue
            card_revision = cast(int, slot["component_revision"])
            saved = _frame(slot)
            item_id, item_revision = self.card(card_id, through=card_revision)
            fixed = PageItem(
                id=item_id,
                revision=item_revision,
                frame_spec_id=saved[0] if saved else None,
                frame_content_version=saved[1] if saved else None,
            )
            saved_items.append(fixed)
            if saved and source.deleted_at is None:
                version = self.resolve(saved)
                versions.add(version.version_id)
                record, kind = self.saved_card(card_id, card_revision)
                self.selection(record, kind, saved, version)
            if live:
                items.append(
                    PageItem(id=self.slot(old_slot, source.head, card_id, card_revision, slot))
                )
            else:
                items.append(fixed)
        return tuple(items), tuple(saved_items), versions

    def retained_page_versions(self, source: _Source) -> set[str]:
        if source.mapped_id is None or source.deleted_at is not None:
            return set()
        # Return the saved frames only, without the transitive inputs that Datasets retains.
        with self.presentation.transaction(deadline=bounded_deadline(None)) as tx:
            roots = [
                cast(str, row["version_id"])
                for row in tx.fetch_all(
                    "SELECT version_id FROM presentation.v2_component_version "
                    "WHERE comp_id = %s AND revision = %s AND role = 'snapshot'",
                    (source.mapped_id, source.mapped_revision),
                )
            ]
        if not roots:
            return set()
        with self.datasets.transaction(deadline=bounded_deadline(None)) as tx:
            return {
                cast(str, row["version_id"])
                for row in tx.fetch_all(
                    "SELECT h.version_id FROM datasets.hold h "
                    "WHERE h.holder_kind = 'component' AND h.holder_id = %s AND h.released_at IS NULL "
                    "AND h.version_id = ANY(%s) "
                    "AND NOT EXISTS (SELECT 1 FROM datasets.withdrawal w WHERE w.version_id = h.version_id)",
                    (source.mapped_id, roots),
                )
            }

    def slot(self, old_slot: str, revision: int, card_id: str, card_revision: int, row: Row) -> str:
        source = self.source(old_slot, kind="slot")
        frame = _frame(row, prefix="served_") or _frame(row)
        if (
            source.current is not None
            and source.current["authority"] == "v1"
            and revision > source.mapped_revision
            and v2_components.can_replace_withdrawn_slot(source.current["withdrawal_cause"])
            and (frame is None or self.available({self.resolve(frame).version_id}))
        ):
            source = _Source(old_slot, "slot", source.head, source.owner, source.deleted_at, None)
        if not source.includes(revision):
            self.card_revision(source, card_id, card_revision, frame=frame, revision=revision)
            source = self.source(old_slot, kind="slot")
        if source.mapped_id is None:
            raise MappingDeferred("changed_during_map", "the live slot has no current component")
        return source.mapped_id

    def available(self, versions: Set[str]) -> set[str]:
        """The versions that a component can keep (`v2_versions.SavedFrames`)."""
        with self.datasets.transaction(deadline=bounded_deadline(None)) as tx:
            return v2_versions.saved_frames(tx, sorted(versions)).keepable

    def withdraw_empty_slot(self, old_slot: str, *, revision: int) -> None:
        source = self.source(old_slot, kind="slot")
        if source.current and source.current["authority"] == "v1" and source.mapped_id:
            withdraw_component(
                presentation=self.presentation,
                datasets=self.datasets,
                component_id=source.mapped_id,
                cause="legacy_slot_empty",
                expected_empty_slot=(old_slot, revision),
                by="v1",
                deadline=bounded_deadline(None),
            )

    def read_share_revision(self, old_id: str, revision: int) -> tuple[Row, list[Row]]:
        with self.presentation.transaction(deadline=bounded_deadline(None)) as tx:
            row = tx.fetch_one(
                "SELECT s.mode, s.title, r.created_at FROM presentation.share s "
                "JOIN presentation.share_revision r ON r.share_id = s.id "
                "WHERE s.id = %s AND r.revision = %s",
                (old_id, revision),
            )
            slots = tx.fetch_all(
                """
                SELECT sl.*, ck.frame_spec_id AS served_frame_spec_id,
                    ck.frame_content_version AS served_frame_content_version
                FROM presentation.share_slot sl LEFT JOIN presentation.share_slot_check ck
                  ON ck.share_id = sl.share_id AND ck.slot = sl.slot AND ck.component_id = sl.component_id
                  AND ck.component_revision = sl.component_revision
                WHERE sl.share_id = %s AND sl.revision = %s ORDER BY sl.slot
                """,
                (old_id, revision),
            )
        if row is None:
            raise MappingDeferred("record_missing", "the saved share revision is missing")
        if sum(slot["component_id"] is not None for slot in slots) > 24:
            raise MappingDeferred("too_many_items", "the saved share exceeds the v2 item limit")
        return row, slots

    def saved_card(self, card_id: str, revision: int) -> tuple[RevisionRecord, str]:
        """The v1 revision and its `/v2` kind."""
        with self.presentation.transaction(deadline=bounded_deadline(None)) as tx:
            record = read_revision_under(tx, component_id=card_id, revision=revision)
        if record is None:
            raise MappingDeferred("record_missing", "the saved component revision is missing")
        kind = CARD_KINDS.get(cast(str, record.stored_intent.get("type")))
        if kind is None:
            raise MappingDeferred(
                "kind_unsupported", "the legacy card kind has no v2 representation"
            )
        return record, kind

    def selection(
        self, record: RevisionRecord, kind: str, frame: Frame, version: v2_versions.Version
    ) -> dict[str, object] | None:
        """The card's intent, once `/v2` draws it on `version` as v1 draws it on `frame`, or
        `None` for a kind that draws no rows. A frame that can no longer be kept is not drawn."""
        if kind not in INTENT_FIELDS:
            self.undrawn.add("no_figures")
            return None
        intent = mapped_intent(kind, record.stored_intent)
        if self.available({version.version_id}):
            # A card and the shares that show it repeat the same drawing.
            key = (record.component_id, record.revision, frame, version.version_id)
            if key not in self.checked:
                try:
                    self.check(
                        record, kind=kind, intent=intent, frame=FrameRef(*frame), version=version
                    )
                    self.checked[key] = None
                except MappingDeferred as exc:
                    self.checked[key] = exc
            if (refusal := self.checked[key]) is not None:
                raise MappingDeferred(refusal.code, str(refusal))
        else:
            self.undrawn.add("frame_gone")
        return intent

    def repair(self, old_id: str) -> bool:
        """Record the intent of each mapped revision of `old_id`, and of its live slots, that
        has none, and return whether there were any. The cards a saved page pins are checked
        here and repaired under their own ids, so the page is deferred with its card. The check covers every frame the revision is drawn on: its own, the frame a
        saved page pins it with, and the one a live refresh has moved it to since."""
        with self.presentation.transaction(deadline=bounded_deadline(None)) as tx:
            rows = tx.fetch_all(
                f"""
                SELECT c.id, r.revision, r.editing_state, mine.own, ARRAY(
                    SELECT DISTINCT ARRAY[i.frame_spec_id, i.frame_content_version]
                    FROM presentation.v2_page_item i
                    WHERE i.item_id = c.id AND i.item_revision = r.revision
                      AND i.frame_spec_id IS NOT NULL
                ) AS pinned,
                CASE WHEN r.revision = c.current_revision THEN c.drawn_on ELSE r.drawn_version END
                    AS drawn, r.editing_state->'source'->>'dataset' AS dataset
                FROM ({_REVISIONS_OF.format(old_id="%s")}) mine
                JOIN presentation.v2_component c ON c.id = mine.component_id AND c.withdrawn_at IS NULL
                JOIN presentation.v2_component_revision r
                  ON r.component_id = mine.component_id AND r.revision = mine.revision
                WHERE {_WITHOUT_INTENT}
                ORDER BY c.id, r.revision
                """,
                (old_id, old_id, old_id),
            )
        for row in rows:
            state = cast(Mapping[str, object], row["editing_state"])
            record, kind = self.saved_card(
                cast(str, state["legacy_component_id"]), cast(int, state["legacy_revision"])
            )
            frames = [
                cast(Frame, (state["legacy_frame_spec_id"], state["legacy_frame_content_version"])),
                *(cast(Frame, tuple(pair)) for pair in cast(list[list[str]], row["pinned"])),
            ]
            if row["dataset"] and row["drawn"]:
                frames.append((cast(str, row["dataset"]), cast(str, row["drawn"])))
            drawn: dict[str, tuple[Frame, v2_versions.Version]] = {}
            for frame in frames:
                version = self.resolve(frame)
                drawn.setdefault(version.version_id, (frame, version))
            intent = None
            for frame, version in drawn.values():
                intent = self.selection(record, kind, frame, version)
            if row["own"] and not self.dry_run:
                self.fill_intent(cast(str, row["id"]), cast(int, row["revision"]), intent)
        return any(row["own"] for row in rows)

    def fill_intent(
        self, component_id: str, revision: int, intent: Mapping[str, object] | None
    ) -> None:
        """Add the intent to the stored revision and advance the component's state, so an edit
        begun from the earlier state is refused and a read's `ETag` changes."""
        with self.presentation.transaction(deadline=bounded_deadline(None)) as tx:
            tx.fetch_one(
                "SELECT 1 FROM presentation.v2_component WHERE id = %s FOR UPDATE", (component_id,)
            )
            filled = tx.fetch_one(
                "SELECT presentation.fill_component_intent(%s, %s, %s::jsonb) AS filled",
                (component_id, revision, json.dumps(intent)),
            )
            if filled is not None and filled["filled"]:
                tx.execute(
                    "UPDATE presentation.v2_component "
                    "SET state_seq = state_seq + 1, updated_at = now() WHERE id = %s",
                    (component_id,),
                )

    def card_revision(
        self,
        source: _Source,
        card_id: str,
        card_revision: int,
        *,
        frame: Frame | None = None,
        revision: int | None = None,
    ) -> None:
        record, kind = self.saved_card(card_id, card_revision)
        stored = record.stored_intent
        recorded_frame = cast(Mapping[str, str] | None, stored.get("frame_ref"))
        if frame is None and recorded_frame:
            frame = recorded_frame["spec_id"], recorded_frame["content_version"]
        resolved = self.resolve(frame) if frame else None
        unavailable = resolved is not None and not self.available({resolved.version_id})
        # A deleted share is recorded to close its v2 read, whatever its cards draw.
        intent = (
            self.selection(record, kind, frame, resolved)
            if frame and resolved and source.deleted_at is None
            else None
        )
        live = source.kind == "slot"
        state: dict[str, object] = {
            "kind": kind,
            "published": source.deleted_at is None,
            "legacy_component_id": card_id,
            "legacy_revision": card_revision,
            "legacy_payload": record.resolved_payload,
        }
        if frame:
            state["legacy_frame_spec_id"], state["legacy_frame_content_version"] = frame
        for key in ("title", "text"):
            if isinstance(stored.get(key), str):
                state[key] = stored[key]
        if intent is not None:
            state["select"] = {"intent": intent}
        if resolved:
            state["source"] = (
                {"dataset": resolved.dataset_id}
                if live
                else {"dataset": resolved.dataset_id, "version": resolved.version_id}
            )

        # Settling a withdrawn version raises after the revision commits and the component is
        # withdrawn. The caller reads the result from the map.
        with suppress(keeping.VersionWithdrawn) if unavailable else nullcontext():
            self.commit(
                source,
                state=state,
                revision=revision or card_revision,
                created_at=cast(datetime, record.created_at),
                source_dataset=resolved.dataset_id if resolved else None,
                source_version=resolved.version_id if resolved and not live else None,
                drawn=resolved.version_id if resolved else None,
                retain_existing=resolved is not None and resolved.kept_at is not None,
                unavailable=unavailable,
                history=self.slot_history(
                    source.old_id, card_id, card_revision, slot_revision=revision or card_revision
                )
                if live
                else (),
            )

    def slot_history(
        self, old_id: str, card_id: str, revision: int, *, slot_revision: int
    ) -> tuple[dict[str, object], ...]:
        """The frames the slot served, newest first, without those withdrawn by now."""
        share_id, slot = old_id.split(":", 1)
        with self.presentation.transaction(deadline=bounded_deadline(None)) as tx:
            rows = tx.fetch_all(
                "SELECT frame_spec_id, frame_content_version, first_served_at "
                "FROM presentation.served_frame WHERE share_id = %s AND slot = %s "
                "AND component_id = %s AND component_revision = %s "
                "ORDER BY first_served_at DESC, id DESC LIMIT 50",
                (share_id, int(slot), card_id, revision),
            )
        history: list[dict[str, object]] = []
        for row in rows:
            frame = _frame(row)
            assert frame is not None
            try:
                version = self.resolve(frame).version_id
            except MappingDeferred:
                continue
            history.append(
                {
                    "version": version,
                    "since": cast(datetime, row["first_served_at"]).astimezone(UTC).isoformat(),
                    "revision": slot_revision,
                }
            )
        served: set[pinned_map.VersionReference] = {
            cast(str, entry["version"]) for entry in history
        }
        with self.datasets.transaction(deadline=bounded_deadline(None)) as tx:
            withdrawn = pinned_map.withdrawn_references(tx, served)
        return tuple(entry for entry in history if entry["version"] not in withdrawn)

    def resolve(self, frame: Frame) -> v2_versions.Version:
        spec_id, version_id = frame
        with self.datasets.transaction(deadline=bounded_deadline(None)) as tx:
            direct = v2_versions.get_version(tx, version_id)
            if direct is not None and direct.dataset_id == spec_id:
                return direct
            mapping = pinned_map.get_pinned_mapping(tx, spec_id, version_id)
            if mapping is not None and (target := v2_versions.get_version(tx, mapping.new_version)):
                return target
        raise MappingDeferred(
            "frame_unmapped", f"no equivalent v2 frame for {spec_id}/{version_id}"
        )

    def commit(
        self,
        source: _Source,
        *,
        state: dict[str, object],
        revision: int,
        created_at: datetime,
        items: tuple[PageItem, ...] = (),
        versions: tuple[str, ...] = (),
        snapshot_versions: tuple[str, ...] | None = None,
        source_dataset: str | None = None,
        source_version: str | None = None,
        drawn: str | None = None,
        retain_existing: bool = False,
        unavailable: bool = False,
        history: tuple[dict[str, object], ...] = (),
    ) -> None:
        legacy = LegacyProjection(
            old_id=source.old_id,
            kind=source.kind,
            revision=revision,
            head_revision=source.head,
            legacy_owner=source.owner,
            deleted_at=source.deleted_at,
            created_at=created_at,
            retain_existing=retain_existing,
            unavailable=unavailable,
            history=history,
        )
        base_seq = cast(int, source.current["state_seq"]) if source.current else 0
        if self.dry_run:
            self.planned[source.old_id] = self.planned_row(source, legacy, drawn=drawn)
            return
        edit = Edit(
            actor_key="system:legacy-map",
            dedup_key=json.dumps(
                [
                    source.old_id,
                    revision,
                    source.head,
                    base_seq,
                    source.owner,
                    source.deleted_at.isoformat() if source.deleted_at else None,
                ],
                separators=(",", ":"),
            ),
            component_id=source.mapped_id,
            base_seq=base_seq,
            expected_owner=v2_components.owner_of(source.current) if source.current else None,
            owner=Owner(kind="user", subject=source.owner) if source.owner else None,
            editing_state=state,
            items=items,
            versions=versions,
            snapshot_versions=snapshot_versions,
            source_dataset=source_dataset,
            source_version=source_version,
            drawn_on=drawn,
            legacy=legacy,
        )
        write_component(
            presentation=self.presentation, datasets=self.datasets, copies=self.copies, edit=edit
        )

    def planned_row(self, source: _Source, legacy: LegacyProjection, *, drawn: str | None) -> Row:
        """The map row (`_current`) that `write_component` would leave for this projection."""
        with self.datasets.transaction(deadline=bounded_deadline(None)) as tx:
            withdrawn = drawn is not None and v2_versions.get_withdrawal(tx, drawn) is not None
        gone = legacy.withdraws or (legacy.unavailable and withdrawn)
        return {
            **(source.current or {"id": f"planned:{source.old_id}", "authority": "v1"}),
            "legacy_revision": legacy.revision,
            "legacy_owner": legacy.legacy_owner,
            "legacy_deleted_at": legacy.deleted_at,
            "withdrawn_at": datetime.now(UTC) if gone else None,
            "withdrawal_cause": None,
            "state_seq": 0,
        }


def _frame(row: Row, *, prefix: str = "") -> Frame | None:
    spec = cast(str | None, row[f"{prefix}frame_spec_id"])
    version = cast(str | None, row[f"{prefix}frame_content_version"])
    return (spec, version) if spec and version else None
