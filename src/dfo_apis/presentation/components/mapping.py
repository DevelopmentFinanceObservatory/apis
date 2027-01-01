"""Project v1 cards and shares to v2 without changing saved revisions and frames."""

from __future__ import annotations

import json
import logging
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence, Set
from contextlib import nullcontext, suppress
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from functools import partial
from time import monotonic
from types import MappingProxyType
from typing import Literal, cast
from uuid import uuid4

from dfo_apis.datasets.serving.builds import component_retention, keeping
from dfo_apis.presentation.components.mapped_card import (
    CARD_KINDS,
    INTENT_FIELDS,
    CardCheck,
    DeferralCode,
    MappingDeferred,
    Originals,
    StatedDifference,
    mapped_intent,
)
from dfo_apis.presentation.components.saved_on import ORIGINAL_VALUES
from dfo_apis.presentation.components.share_layout import LayoutCode, share_layout
from dfo_apis.presentation.components.share_slots import unshown_slots
from dfo_apis.presentation.components.withdraw import withdraw_component
from dfo_apis.presentation.components.write import (
    Edit,
    EditConflict,
    IntentAbandoned,
    LegacyProjection,
    PageItem,
    page_layout,
    write_component,
)
from dfo_apis.presentation.store import v2_components
from dfo_apis.presentation.store.revisions import read_revision_under
from dfo_apis.presentation.store.v2_component_reads import component_revision, mapped_revision
from dfo_apis.presentation.store.v2_components import Owner, Row
from dfo_apis.stores.artifacts.named import NamedCopies
from dfo_apis.stores.database import ops_proofs, pinned_map, saved_frames, v2_versions
from dfo_apis.stores.database.connection import default_is_broken
from dfo_apis.stores.database.errors import PoolTimeoutError
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_data_tools.assembler.core.ports import FrameRef, RevisionRecord
from dfo_data_tools.platform.telemetry.job_output import JobRefusal, failure_text, key_digest
from dfo_data_tools.platform.wire.store_errors import extract_sqlstate

logger = logging.getLogger(__name__)
_MAP_BATCH = 500
# The scheduled Cloud Run Job stops after one hour. Reclaim a cursor whose runner died.
_MAP_LEASE = timedelta(hours=1)
_SCHEDULED_SECONDS = 120.0
"""The ids that stay on v1 are drawn again on every scan, so a scan stops starting new ids here."""
# A cancelled statement (57014) can come from one id's rows, so it defers that id alone.
_OUTAGE_SQLSTATES = ("08", "53", "57P")

type LegacyKind = Literal["component", "share", "slot"]
type Frame = tuple[str, str]


type Undrawn = Literal["no_figures", "frame_gone"]
"""A card with an expired or withdrawn frame gets no intent, since its drawing there cannot be
compared. The website keeps a link showing one on v1.
"""

type Reading = Literal["stored"] | LayoutCode
_SLOTS_CHECKED = "legacy_slots_checked"
"""Set in a page's state when its share has no unshown slot."""


@dataclass(frozen=True, slots=True)
class Outcome:
    """What one run did with an old id, or would do in a dry run. `kind` is the `/v2` kind of a
    card and of the card a one-card share shows, or `canvas`. `mode` is `live` or `snapshot`
    for a share and `card` for a card, which has no link of its own. `result` is `mapped`,
    `repaired` for an id mapped earlier that got the intent it lacked, `unchanged` for one that
    still cannot get it, or whose page has a slot that the share's page does not show, and
    `deferred`. `code` says why the id stays on v1: a `DeferralCode`
    when `result` is `deferred`, and an `Undrawn` for a mapped id with an item that `/v2` draws
    without rows or an intent. `stated` names what `/v2` states otherwise about the data of the
    drawings the id shows. `layout` is the `Reading` of a share that this run mapped.
    `slot` and `card_id` are a share's first slot that shows a card, and
    that card. `old_id` and `card_id` open a page, so a log states them only through `named`."""

    old_id: str
    kind: str
    mode: str
    result: Literal["mapped", "repaired", "unchanged", "deferred"]
    code: DeferralCode | Undrawn | None = None
    detail: str = ""
    stated: tuple[StatedDifference, ...] = ()
    layout: Reading | None = None
    slot: int | None = None
    card_id: str | None = None

    def named(self) -> dict[str, object]:
        """A share's short digest can fit several shares; the slot card's digest tells them apart."""
        card = self.mode == "card"
        named: dict[str, object] = {
            "digest": key_digest("component" if card else "share", self.old_id),
            "kind": self.kind,
            "mode": self.mode,
        }
        if self.slot is not None and self.card_id is not None:
            named |= {"slot": self.slot, "card_digest": key_digest("component", self.card_id)}
        return named


def outcome_counts(outcomes: Iterable[Outcome]) -> list[dict[str, object]]:
    counts = Counter((o.result, o.code or "", o.kind, o.mode) for o in outcomes)
    return [
        {"result": result, "code": code or None, "kind": kind, "mode": mode, "count": count}
        for (result, code, kind, mode), count in sorted(counts.items())
    ]


def stated_counts(outcomes: Iterable[Outcome]) -> list[dict[str, object]]:
    counts = Counter((name, o.kind, o.mode) for o in outcomes for name in o.stated)
    return [
        {"difference": name, "kind": kind, "mode": mode, "count": count}
        for (name, kind, mode), count in sorted(counts.items())
    ]


def layout_counts(outcomes: Iterable[Outcome]) -> list[dict[str, object]]:
    counts = Counter((o.layout, o.kind, o.mode) for o in outcomes if o.layout is not None)
    return [
        {"layout": layout, "kind": kind, "mode": mode, "count": count}
        for (layout, kind, mode), count in sorted(counts.items())
    ]


@dataclass(frozen=True, slots=True)
class Mapped:
    """`awaited` is the datasets that live cards on a proven calculation wait for, which the caller
    builds.
    """

    mapped: int
    deferred: int
    next_after: str | None
    outcomes: tuple[Outcome, ...] = field(default=(), compare=False)
    awaited: frozenset[str] = frozenset()


def mapped_component_id(presentation: DatasetStore, old_id: str) -> str | None:
    """`None` leaves a missing or stale identity on the v1 reader."""
    with presentation.transaction() as tx:
        return current_alias(tx, old_id)


def current_alias(tx: Transaction, old_id: str) -> str | None:
    """In the same transaction that checks the target's visibility."""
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


def card_answers(presentation: DatasetStore, card_id: str, revision: int) -> bool:
    with presentation.transaction() as tx:
        component_id = current_alias(tx, card_id)
        if component_id is None:
            return False
        component = component_revision(tx, component_id)
        return (
            component is not None
            and component.public
            and not component.withdrawn
            and mapped_revision(tx, component_id, card_id, revision) is not None
        )


def current_card_projection(tx: Transaction, component_id: str) -> bool:
    matches = tx.fetch_all(
        "SELECT old_id FROM presentation.v2_component_map "
        "WHERE comp_id = %s AND kind IN ('component', 'slot') LIMIT 2",
        (component_id,),
    )
    return len(matches) == 1 and current_alias(tx, cast(str, matches[0]["old_id"])) == component_id


def reconcile_owners(presentation: DatasetStore, owners: Mapping[str, str | None]) -> Counter[str]:
    """Store the owner a website export gives each v1 share, and count shares by result.

    A `page_waits` page has another owner until the share is mapped again. An `edited` page's owner
    is decided on `/v2`.
    """
    counts: Counter[str] = Counter()
    for old_id, owner in sorted(owners.items()):
        with presentation.transaction() as tx:
            v2_components.lock_legacy(tx, [old_id])
            share = tx.fetch_one(
                """
                SELECT s.owner IS NOT DISTINCT FROM %s AS same,
                       EXISTS (SELECT 1 FROM presentation.v2_component_map m
                               WHERE m.authority = 'v2'
                                 AND (m.old_id = s.id OR starts_with(m.old_id, s.id || ':')))
                           AS edited,
                       EXISTS (SELECT 1 FROM presentation.v2_component_map m
                               WHERE m.old_id = s.id AND m.legacy_owner IS DISTINCT FROM %s)
                           AS page_waits,
                       EXISTS (SELECT 1 FROM presentation.component_subject a
                               WHERE a.owner_kind = 'user' AND a.owner = %s
                                 AND a.state <> 'active') AS account_closed
                FROM presentation.share s WHERE s.id = %s AND s.deleted_at IS NULL
                """,
                (owner, owner, owner, old_id),
            )
            if share is None:
                counts["absent"] += 1
            elif share["edited"]:
                counts["edited"] += 1
            elif share["account_closed"]:
                counts["account_closed"] += 1
            elif share["same"]:
                counts["page_waits" if share["page_waits"] else "kept"] += 1
            else:
                tx.execute(
                    "UPDATE presentation.share SET owner = %s WHERE id = %s", (owner, old_id)
                )
                counts["named"] += 1
    return counts


def _store_outage(exc: Exception) -> bool:
    """An unreachable store fails every id alike."""
    return (
        default_is_broken(exc)
        or isinstance(exc, PoolTimeoutError)
        or (extract_sqlstate(exc) or "").startswith(_OUTAGE_SQLSTATES)
    )


def _answers(store: DatasetStore) -> bool:
    try:
        with store.transaction() as tx:
            return tx.fetch_one("SELECT 1 AS up") is not None
    except Exception:
        return False


class _VersionWithdrawn(MappingDeferred):
    """A page stored with a card on a withdrawn version would show it closed for good, so its share
    waits.
    """

    def __init__(self, dataset_id: str, shown: str) -> None:
        super().__init__("version_withdrawn", f"a live card is shown on {shown}, now withdrawn")
        self.dataset_id = dataset_id


_DEFERRED = (
    MappingDeferred,
    EditConflict,
    IntentAbandoned,
    v2_components.LegacyOutOfDate,
    v2_components.SlotWithdrawn,
    v2_components.SubjectInactive,
    component_retention.ComponentWithdrawn,
    component_retention.ReservationCancelled,
    keeping.KeepUnfinished,
    keeping.VersionExpired,
    keeping.VersionUnknown,
    keeping.VersionWithdrawn,
)


def _deferral_code(exc: Exception) -> DeferralCode:
    if isinstance(exc, MappingDeferred):
        return exc.code
    if isinstance(exc, v2_components.SlotWithdrawn):
        return "version_withdrawn"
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
"""A `/v2` edit of the selection or source drops the legacy fields, so its revision never matches.
"""

NAMED = "legacy_named_dataset"
"""A share mapped again keeps this name."""

_REVISIONS_OF = """
    SELECT r.component_id, r.revision, true AS own
    FROM presentation.v2_component_map old
    JOIN presentation.v2_component_revision r ON r.component_id = old.comp_id
    WHERE (old.kind = 'component' AND old.old_id = %s)
       OR (old.kind = 'slot' AND old.old_id IN (
           SELECT share_id || ':' || slot FROM presentation.share_slot WHERE share_id = %s))
    UNION ALL
    SELECT i.item_id, i.item_revision, false
    FROM presentation.v2_component_map old
    JOIN presentation.v2_component page ON page.id = old.comp_id
    JOIN presentation.v2_page_item i
      ON i.page_id = page.id AND i.page_revision = page.current_revision
    WHERE old.kind = 'share' AND old.old_id = %s AND i.item_revision IS NOT NULL
"""
"""The id is given three times: its revisions, and those a saved page pins."""


def check_follow(
    presentation: DatasetStore, datasets: DatasetStore, follow: Mapping[str, str]
) -> None:
    """Raises:
    JobRefusal: `follow` names an unknown dataset, a slot no live share has, or a slot that
        already follows another dataset.
    """
    for slot, dataset_id in follow.items():
        with presentation.transaction() as tx:
            held = tx.fetch_one(
                "SELECT c.id, c.source_dataset FROM presentation.share_slot sl "
                "JOIN presentation.share s ON s.id = sl.share_id "
                "LEFT JOIN presentation.v2_component_map m "
                "ON m.kind = 'slot' AND m.old_id = s.id || ':' || sl.slot "
                "LEFT JOIN presentation.v2_component_revision r ON r.component_id = m.comp_id "
                "AND r.revision = (SELECT current_revision FROM presentation.v2_component "
                "WHERE id = m.comp_id) "
                # A slot edited on `/v2` is left alone. A second name would miss its stored
                # revision.
                "LEFT JOIN presentation.v2_component c ON c.id = m.comp_id "
                "AND c.withdrawn_at IS NULL AND (m.authority = 'v2' "
                "OR (r.editing_state->>'legacy_component_id' = sl.component_id "
                "AND r.editing_state->>'legacy_revision' = sl.component_revision::text)) "
                "WHERE s.id || ':' || sl.slot = %s AND s.mode = 'live' "
                "ORDER BY sl.revision DESC LIMIT 1",
                (slot,),
            )
        if held is None:
            raise JobRefusal(f"no live share has the slot of digest {key_digest('share', slot)}")
        if held["id"] is not None and held["source_dataset"] != dataset_id:
            raise JobRefusal(
                f"the slot of digest {key_digest('share', slot)} "
                f"follows {held['source_dataset'] or 'no dataset'} already"
            )
        with datasets.transaction() as tx:
            if v2_versions.get_dataset(tx, dataset_id) is None:
                raise JobRefusal(f"no /v2 dataset {dataset_id}")


def map_components(
    *,
    presentation: DatasetStore,
    datasets: DatasetStore,
    copies: NamedCopies,
    check: CardCheck,
    originals: Originals,
    limit: int = _MAP_BATCH,
    after: str = "",
    dry_run: bool = False,
    stop_at: float | None = None,
    follow: Mapping[str, str] = MappingProxyType({}),
) -> Mapped:
    """Map at most one batch of changed v1 ids and return its continuation.

    A card maps only where `check` finds `/v2` draws it as v1 does on every frame it is shown on. A
    share on a withdrawn version stays on v1. Each revision commits through the recoverable writer.
    A failing id is deferred; a store outage raises when a probe also fails, and the batch restarts
    next run. With `dry_run` nothing is written.
    """
    if limit < 1:
        raise ValueError("the mapping limit must be positive")
    with presentation.transaction() as tx:
        if (
            tx.fetch_one("SELECT 1 WHERE to_regclass('presentation.v2_component_map') IS NOT NULL")
            is None
        ):
            return Mapped(0, 0, None)
        candidates = _candidates(tx, after=after, limit=limit + 1)

    mapper = _Mapper(presentation, datasets, copies, check, originals, follow, dry_run=dry_run)
    outcomes: list[Outcome] = []
    old_id = after
    for row in candidates[:limit]:
        old_id = cast(str, row["old_id"])
        outcome = partial(
            Outcome,
            old_id,
            CARD_KINDS.get(cast(str, row["shape"]), cast(str, row["shape"])),
            cast(str | None, row["mode"]) or "card",
            slot=cast(int | None, row["slot"]),
            card_id=cast(str | None, row["slot_card_id"]),
        )
        holder = "component" if row["kind"] == "component" else "share"
        digest = key_digest(holder, old_id)
        unshown, repaired, undrawn, stated = "", None, None, ()
        mapper.named.clear()
        mapper.followed_slots.clear()
        mapper.stored_with.clear()
        try:
            if row["changed"]:
                if row["kind"] == "component":
                    mapper.card(old_id)
                else:
                    mapper.share(old_id)
            if row["kind"] == "share":
                unshown = mapper.unshown(old_id)
            if not unshown:
                repaired = mapper.repair(old_id)
                undrawn, stated = mapper.shown(old_id, cast(LegacyKind, row["kind"]))
        except _DEFERRED as exc:
            code = _deferral_code(exc)
            detail = str(exc) if isinstance(exc, MappingDeferred) else failure_text(exc)
            logger.info(
                "component_mapping_deferred kind=%s digest=%s code=%s reason=%s",
                holder,
                digest,
                code,
                detail,
            )
            outcomes.append(outcome(result="deferred", code=code, detail=detail))
        except Exception as exc:
            if _store_outage(exc) and not (_answers(presentation) and _answers(datasets)):
                # The cursor stays before this batch, so the next run starts it again.
                raise
            logger.exception("component_mapping_failed kind=%s digest=%s", holder, digest)
            outcomes.append(outcome(result="deferred", code="failed", detail=failure_text(exc)))
        else:
            result = "mapped" if row["changed"] else repaired
            if unshown:
                # Mapped by an earlier image. Its intents stay, since the website moves a link to
                # its component page once every item has one.
                outcomes.append(outcome(result="unchanged", code="slot_not_shown", detail=unshown))
            # An unchanged id is listed while its link stays on v1.
            elif result in {"mapped", "repaired"} or (result == "unchanged" and undrawn):
                layout = mapper.readings.get(old_id)
                outcomes.append(outcome(result=result, code=undrawn, stated=stated, layout=layout))
        if stop_at is not None and monotonic() >= stop_at:
            break
    more = bool(candidates) and old_id != candidates[-1]["old_id"]
    next_after = old_id if more else None
    results = Counter(outcome.result for outcome in outcomes)
    return Mapped(
        results["mapped"] + results["repaired"],
        results["deferred"],
        next_after,
        tuple(outcomes),
        frozenset(mapper.awaited),
    )


def map_scheduled_components(
    *,
    presentation: DatasetStore,
    datasets: DatasetStore,
    copies: NamedCopies,
    check: CardCheck,
    originals: Originals,
) -> Mapped:
    """Claim the periodic cursor without blocking an overlapping run."""
    lease = uuid4()
    with presentation.transaction() as tx:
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
            originals=originals,
            after=after,
            stop_at=monotonic() + _SCHEDULED_SECONDS,
        )
        after = result.next_after or ""
        return result
    finally:
        with presentation.transaction() as tx:
            tx.execute(
                "UPDATE presentation.component_mapping_cursor "
                "SET resume_after = %s, lease_id = NULL, lease_until = NULL "
                "WHERE singleton AND lease_id = %s",
                (after, lease),
            )


def _candidates(tx: Transaction, *, after: str, limit: int) -> list[Row]:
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
        ), live_slot AS (
            SELECT split_part(slot.old_id, ':', 1) AS share_id
            FROM presentation.v2_component_map slot
            JOIN presentation.v2_component c ON c.id = slot.comp_id
            WHERE slot.kind = 'slot' AND slot.authority = 'v1' AND c.withdrawn_at IS NULL
        ), lacking AS MATERIALIZED (
            SELECT r.component_id, r.revision FROM presentation.v2_component_revision r
            JOIN presentation.v2_component c ON c.id = r.component_id AND c.withdrawn_at IS NULL
            WHERE {_WITHOUT_INTENT}
        ), incomplete AS (
            SELECT CASE m.kind WHEN 'slot' THEN split_part(m.old_id, ':', 1) ELSE m.old_id END
                AS old_id
            FROM lacking l JOIN presentation.v2_component_map m ON m.comp_id = l.component_id
            WHERE m.kind IN ('component', 'slot')
            UNION ALL
            SELECT m.old_id FROM lacking l
            JOIN presentation.v2_page_item i
              ON i.item_id = l.component_id AND i.item_revision = l.revision
            JOIN presentation.v2_component page
              ON page.id = i.page_id AND page.current_revision = i.page_revision
            JOIN presentation.v2_component_map m ON m.comp_id = page.id AND m.kind = 'share'
            UNION ALL
            SELECT m.old_id FROM presentation.v2_component_map m
            JOIN presentation.v2_component page
              ON page.id = m.comp_id AND page.withdrawn_at IS NULL
            JOIN presentation.v2_component_revision r
              ON r.component_id = page.id AND r.revision = page.current_revision
            JOIN presentation.share s ON s.id = m.old_id AND s.deleted_at IS NULL
            WHERE m.kind = 'share' AND m.authority = 'v1'
              AND r.editing_state->'{_SLOTS_CHECKED}' IS NULL
        ), candidate AS (
            SELECT s.*, (m.old_id IS NULL OR (m.authority = 'v1' AND (
                m.legacy_revision < s.revision OR m.legacy_owner IS DISTINCT FROM s.owner
                OR m.legacy_deleted_at IS DISTINCT FROM s.deleted_at
                OR ((s.deleted_at IS NOT NULL OR s.mode = 'snapshot')
                    AND s.old_id IN (SELECT share_id FROM live_slot))
            ))) AS changed
            FROM source s LEFT JOIN presentation.v2_component_map m ON m.old_id = s.old_id
            WHERE s.old_id > %s
              -- A withdrawn card takes no later revision.
              AND NOT (s.kind = 'component' AND EXISTS (
                  SELECT 1 FROM presentation.v2_component c
                  WHERE c.id = m.comp_id AND c.withdrawn_at IS NOT NULL
              ))
        ), picked AS (
            SELECT s.old_id, s.kind, s.mode, s.changed, s.revision,
                COALESCE(card.stored_intent->>'type', 'canvas') AS shape
            FROM candidate s LEFT JOIN presentation.component_revision card
              ON card.component_id = s.card_id AND card.revision = s.card_revision
            WHERE s.changed OR s.old_id IN (SELECT old_id FROM incomplete)
            ORDER BY s.old_id LIMIT %s
        )
        SELECT p.old_id, p.kind, p.mode, p.changed, p.shape,
               shown.slot, shown.component_id AS slot_card_id
        FROM picked p LEFT JOIN LATERAL (
            SELECT slot, component_id FROM presentation.share_slot
            WHERE share_id = p.old_id AND revision = p.revision AND component_id IS NOT NULL
            ORDER BY slot LIMIT 1
        ) shown ON p.kind = 'share'
        ORDER BY p.old_id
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
    off_page: bool = False
    """V1 can have refreshed since such a component was stored, so it is compared and stored again.
    """
    replaces: str | None = None

    @property
    def mapped_revision(self) -> int:
        return cast(int, self.current["legacy_revision"]) if self.current else 0

    @property
    def mapped_id(self) -> str | None:
        return cast(str, self.current["id"]) if self.current else None

    def includes(self, revision: int) -> bool:
        return bool(
            self.current
            and not self.off_page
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
class _Calculation:
    """`withdrawn` means v1 refuses the frame's data. `named` is a dataset given by an operator."""

    dataset_id: str
    withdrawn: bool
    named: bool


@dataclass(frozen=True, slots=True)
class _Mapper:
    """A dry run takes the same path, and `commit` records rows in `planned` for `source` to read."""

    presentation: DatasetStore
    datasets: DatasetStore
    copies: NamedCopies
    check: CardCheck
    originals: Originals
    follow: Mapping[str, str] = MappingProxyType({})
    dry_run: bool = False
    planned: dict[str, Row] = field(default_factory=dict)
    # Keep codes and details, not exceptions, which would keep the decoded frame in memory. The key
    # includes the paired calculation frame, whose rows can differ within a version.
    checked: dict[
        tuple[str, int, str],
        dict[
            tuple[Frame | None, bool, bool], frozenset[StatedDifference] | tuple[DeferralCode, str]
        ],
    ] = field(default_factory=dict)
    awaited: set[str] = field(default_factory=set)
    named: dict[Frame, str] = field(default_factory=dict)
    followed_slots: dict[str, str] = field(default_factory=dict)
    # Read before this share's slots are written again.
    stored_with: dict[tuple[str, str, int], Row | None] = field(default_factory=dict)
    without_intent: set[tuple[str, int]] = field(default_factory=set)
    readings: dict[str, Reading | None] = field(default_factory=dict)

    def name_frames(self, source: _Source) -> None:
        """Raises:
        MappingDeferred: Two slots name one frame's dataset differently, or an unnamed slot shows
            a named frame.
        """
        if source.deleted_at is not None:
            return
        row, slots = self.read_share_revision(source.old_id, source.head)
        if row["mode"] != "live":
            return
        for slot in slots:
            if (card_id := cast(str | None, slot["component_id"])) is None:
                continue
            card_revision = cast(int, slot["component_revision"])
            old_slot = _slot_id(source, slot)
            kept = self.kept(old_slot, card_id, card_revision)
            dataset_id = self.follow.get(old_slot)
            if dataset_id is None and kept is not None:
                dataset_id = cast(str | None, kept["named"])
            if dataset_id is None:
                continue
            record, _ = self.saved_card(card_id, card_revision)
            shown = {_frame(slot), _frame(slot, prefix="served_"), _own_frame(record)}
            for frame in filter(None, shown):
                if (named := self.named.get(frame)) is None and not self.versioned(frame):
                    self.named[frame] = dataset_id
                elif named not in {None, dataset_id}:
                    raise MappingDeferred(
                        "frame_unmapped", f"two datasets are named for {'/'.join(frame)}"
                    )
            self.followed_slots[old_slot] = dataset_id
        for slot in slots if self.named else ():
            card_id = cast(str | None, slot["component_id"])
            if card_id is None or _slot_id(source, slot) in self.followed_slots:
                continue
            record, _ = self.saved_card(card_id, cast(int, slot["component_revision"]))
            shown = {_frame(slot), _frame(slot, prefix="served_"), _own_frame(record)}
            if shown & self.named.keys():
                raise MappingDeferred(
                    "frame_unmapped", f"slot {slot['slot']} shows a named frame and has no name"
                )

    def kept(self, old_slot: str, card_id: str, card_revision: int) -> Row | None:
        """A card taken from a share moves the later ones up a slot."""
        key = old_slot, card_id, card_revision
        if key in self.stored_with:
            return self.stored_with[key]
        share_id, _ = old_slot.split(":", 1)
        with self.presentation.transaction() as tx:
            self.stored_with[key] = tx.fetch_one(
                f"SELECT r.editing_state->>'{NAMED}' AS named, "
                f"r.editing_state->'{ORIGINAL_VALUES}' AS original_values "
                "FROM presentation.v2_component_map m "
                "JOIN presentation.v2_component_revision r ON r.component_id = m.comp_id "
                "WHERE m.kind = 'slot' AND starts_with(m.old_id, %s) "
                "AND r.editing_state->>'legacy_component_id' = %s "
                "AND r.editing_state->>'legacy_revision' = %s "
                "ORDER BY m.old_id = %s DESC, r.revision DESC LIMIT 1",
                (share_id + ":", card_id, str(card_revision), old_slot),
            )
        return self.stored_with[key]

    def versioned(self, frame: Frame) -> bool:
        with suppress(MappingDeferred):
            self.resolve(frame)
            return True
        return False

    def unversioned(self, frame: Frame | None) -> Frame | None:
        return frame if frame and (frame[0].startswith("ops_") or frame in self.named) else None

    def source(self, old_id: str, *, kind: LegacyKind) -> _Source:
        with self.presentation.transaction() as tx:
            stamp = v2_components.legacy_stamp(tx, old_id, kind=kind)
            current = self.planned.get(old_id) or _current(tx, old_id)
        if stamp is None:
            raise MappingDeferred("record_missing", "the source has no recorded revision")
        return _Source(old_id, kind, *stamp, current)

    def card(
        self, old_id: str, *, through: int | None = None, keep_calculations: bool = False
    ) -> tuple[str, int]:
        """Map the card and return its id with the revision a page can pin, which for a card
        withdrawn before `through` is its last mapped one.
        """
        source = self.source(old_id, kind="component")
        target = through if through is not None else source.head
        while not source.includes(target):
            revision = min(target, source.mapped_revision + 1)
            if source.mapped_revision >= revision:
                revision = source.mapped_revision
            self.card_revision(source, old_id, revision, keep_calculation=keep_calculations)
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
        """Map each new revision of the share to a revision of its page.

        A refusal leaves the page at its last mapped revision, but slots the head empties or refills
        are still withdrawn.
        """
        if not self.dry_run:
            with self.presentation.transaction() as tx:
                v2_components.record_legacy_snapshot_slots(tx, old_id)
        source = self.source(old_id, kind="share")
        self.withdraw_removed_cards(source, replaced=False)
        try:
            self.name_frames(source)
            return self.share_revisions(source)
        except Exception:
            self.withdraw_removed_cards(self.source(old_id, kind="share"), replaced=True)
            raise

    def share_revisions(self, source: _Source) -> str:
        old_id = source.old_id
        due = not source.includes(source.head)
        follows = due and self.follows_calculations(source)
        if due and (unshown := self.unshown(old_id)):
            raise MappingDeferred("slot_not_shown", unshown)
        if due and source.mapped_revision + 1 < source.head and source.deleted_at is None:
            # An earlier revision shows its saved cards. Stored before a refused head, it would
            # leave the page without its live slots.
            row, slots = self.read_share_revision(old_id, source.head)
            if row["mode"] == "live":
                self.saved_items(source, slots, live=True, follows=follows)
        while not source.includes(source.head):
            revision = min(source.head, source.mapped_revision + 1)
            row, slots = self.read_share_revision(old_id, revision)
            live = row["mode"] == "live" and revision == source.head and source.deleted_at is None
            saved_items, versions = self.saved_items(source, slots, live=live, follows=follows)
            items = self.live_items(source, slots) if live else saved_items
            state: dict[str, object] = {
                "kind": "page",
                "items": [item.id for item in items],
                "published": source.deleted_at is None,
                "legacy_share_id": old_id,
                "legacy_share_revision": revision,
            }
            if source.deleted_at is None:
                state[_SLOTS_CHECKED] = True
                # The share has the arrangement of its head alone.
                if revision == source.head and (cards := self.read_layout(old_id, row, slots)):
                    state["layout"] = page_layout([item.id for item in items], cards)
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
                # The index names every saved version, and the page keeps the available ones.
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

    def follows_calculations(self, source: _Source) -> bool:
        """A card stored without an intent is no use to a share that stays on v1, so all its head
        shows is compared first.

        Raises:
            MappingDeferred: `/v2` does not draw a card as v1 shows it now.
        """
        if source.deleted_at is not None:
            return False
        row, slots = self.read_share_revision(source.old_id, source.head)
        if row["mode"] != "live":
            return False
        shown = [
            (slot, frame, _frame(slot, prefix="served_") or frame)
            for slot in slots
            if slot["component_id"] is not None and (frame := _frame(slot))
        ]
        if not self.named and not any(
            self.unversioned(frame) for _, *frames in shown for frame in frames
        ):
            return True
        for slot, saved, served in shown:
            record, kind = self.saved_card(
                cast(str, slot["component_id"]), cast(int, slot["component_revision"])
            )
            old_slot = _slot_id(source, slot)
            own = _own_frame(record)
            # A card the page shows now needs a version, a proof or a name for each of its frames.
            for frame in filter(None, (saved, own if self.named else None)):
                if self.calculation(frame) is None:
                    self.resolve(frame)
            if version := self.saved_version(saved, keep_calculation=True):
                self.selection(record, kind, [(saved, version)], old_slot=old_slot)
            target = self.slot_source(old_slot, source.head, served)
            if not target.includes(source.head):
                self.slot_drawing(target, record, kind, served)
            if (
                kind in INTENT_FIELDS
                and own is not None
                and (calculation := self.calculation(own))
                and calculation.named
                and not self.values_of(old_slot, record)
            ):
                # A refresh onto a version that lacks a listed value reads them.
                raise MappingDeferred(
                    "frame_gone", "v1 no longer holds the rows the card was made on"
                )
        return True

    def values_of(
        self, old_slot: str | None, record: RevisionRecord
    ) -> Mapping[str, object] | None:
        """The slot keeps them once mapped, since v1's frame can be gone when it is mapped again."""
        if old_slot is not None:
            kept = self.kept(old_slot, record.component_id, record.revision)
            if kept is not None and kept["original_values"]:
                return cast(Mapping[str, object], kept["original_values"])
        return self.originals(record)

    def read_layout(
        self, old_id: str, share: Row, slots: Sequence[Row]
    ) -> list[dict[str, object]] | None:
        filled = [cast(int, slot["slot"]) for slot in slots if slot["component_id"] is not None]
        layout = share_layout(cast(str, share["kind"]), share["payload"], filled)
        if isinstance(layout, list):
            self.readings[old_id] = "stored"
            return layout
        self.readings[old_id] = layout
        return None

    def unshown(self, old_id: str) -> str:
        """The filled slots the website page never draws, or empty. Every revision counts, since
        earlier ones can be read. A deleted share has none, since its page must learn of the
        deletion.
        """
        with self.presentation.transaction() as tx:
            share = tx.fetch_one(
                "SELECT kind, payload, ARRAY(SELECT DISTINCT slot FROM presentation.share_slot "
                "WHERE share_id = s.id AND component_id IS NOT NULL) AS filled "
                "FROM presentation.share s WHERE id = %s AND deleted_at IS NULL",
                (old_id,),
            )
        if share is None:
            return ""
        filled = cast(list[int], share["filled"])
        slots = unshown_slots(cast(str, share["kind"]), share["payload"], filled)
        if not slots:
            return ""
        return f"the share's page shows no card from slot {', '.join(map(str, slots))}"

    def withdraw_share_slots(self, old_id: str) -> None:
        with self.presentation.transaction() as tx:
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
            )

    def saved_items(
        self, source: _Source, slots: Sequence[Row], *, live: bool, follows: bool
    ) -> tuple[tuple[PageItem, ...], set[str]]:
        """With `live`, live slot drawings are checked and not stored, so a page that stays on v1
        leaves none behind.

        Raises:
            MappingDeferred: The page cannot show a card.
        """
        saved_items = []
        versions = set()
        for slot in slots:
            card_id = cast(str | None, slot["component_id"])
            if card_id is None:
                continue
            card_revision = cast(int, slot["component_revision"])
            saved = _frame(slot)
            item_id, item_revision = self.card(
                card_id, through=card_revision, keep_calculations=follows
            )
            saved_items.append(
                PageItem(
                    id=item_id,
                    revision=item_revision,
                    frame_spec_id=saved[0] if saved else None,
                    frame_content_version=saved[1] if saved else None,
                )
            )
            if source.deleted_at is not None:
                continue
            record, kind = self.saved_card(card_id, card_revision)
            version = self.saved_version(saved, keep_calculation=follows) if saved else None
            if saved and version is None:
                # v1's reader draws the item, which needs a card revision without an intent.
                if self.draws_unchecked(item_id, item_revision, saved):
                    raise MappingDeferred(
                        "frame_unmapped", f"no equivalent v2 frame for {'/'.join(saved)}"
                    )
            elif saved and version is not None:
                versions.add(version.version_id)
                old_slot = _slot_id(source, slot) if live else None
                compared = (
                    self.selection(record, kind, [(saved, version)], old_slot=old_slot) is not None
                )
                own = _own_frame(record)
                if (
                    not compared
                    and (own is None or self.resolve(own).version_id != version.version_id)
                    and self.draws_unchecked(item_id, item_revision, saved)
                ):
                    raise MappingDeferred(
                        "frame_gone",
                        f"the card in slot {slot['slot']} has an intent, and its drawing on "
                        f"{version.version_id} cannot be compared",
                    )
            if live and (served := _frame(slot, prefix="served_") or saved):
                target = self.slot_source(_slot_id(source, slot), source.head, served)
                if not target.includes(source.head):
                    self.slot_drawing(target, record, kind, served)
        return tuple(saved_items), versions

    def live_items(self, source: _Source, slots: Sequence[Row]) -> tuple[PageItem, ...]:
        items = []
        for slot in slots:
            old_slot = _slot_id(source, slot)
            if (card_id := cast(str | None, slot["component_id"])) is None:
                if not self.dry_run:
                    self.withdraw_empty_slot(old_slot, revision=source.head)
                continue
            card_revision = cast(int, slot["component_revision"])
            items.append(
                PageItem(id=self.slot(old_slot, source.head, card_id, card_revision, slot))
            )
        return tuple(items)

    def draws_unchecked(self, component_id: str, revision: int, frame: Frame) -> bool:
        """Whether a read would draw the stored intent on a frame where it was never compared with
        v1.
        """
        with self.presentation.transaction() as tx:
            row = tx.fetch_one(
                "SELECT 1 FROM presentation.v2_component_revision r "
                "JOIN presentation.v2_component c ON c.id = r.component_id "
                "WHERE r.component_id = %s AND r.revision = %s AND c.withdrawn_at IS NULL "
                "AND r.editing_state->'select'->'intent' IS NOT NULL "
                "AND NOT EXISTS (SELECT 1 FROM presentation.v2_page_item i "
                "WHERE i.item_id = r.component_id AND i.item_revision = r.revision "
                "AND (i.frame_spec_id, i.frame_content_version) = (%s, %s))",
                (component_id, revision, *frame),
            )
        return row is not None

    def retained_page_versions(self, source: _Source) -> set[str]:
        if source.mapped_id is None or source.deleted_at is not None:
            return set()
        # Return the saved frames only, without the transitive inputs that Datasets retains.
        with self.presentation.transaction() as tx:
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
        with self.datasets.transaction() as tx:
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

    def slot_source(self, old_slot: str, revision: int, frame: Frame | None) -> _Source:
        """Raises:
        MappingDeferred: A slot that would be replaced cannot be followed.
        """
        source = self.source(old_slot, kind="slot")
        if (
            source.current is not None
            and source.current["authority"] == "v1"
            and v2_components.can_replace_withdrawn_slot(source.current["withdrawal_cause"])
            and (revision > source.mapped_revision or not self.page_has(old_slot, revision))
        ):
            if frame is not None:
                self.followed(frame)
            return replace(source, current=None, replaces=source.mapped_id)
        if (
            source.current is not None
            and source.current["authority"] == "v1"
            and source.current["withdrawn_at"] is None
            and (not self.on_page(source) or self.left_withdrawn(source, revision))
        ):
            return replace(source, off_page=True)
        return source

    def left_withdrawn(self, slot: _Source, revision: int) -> bool:
        """A takedown withdraws a version before it closes the slots that draw it."""
        drawn = cast(str | None, slot.current and slot.current.get("drawn_on"))
        return (
            drawn is not None
            and not self.page_has(slot.old_id, revision)
            and self.is_withdrawn(drawn)
        )

    def page_has(self, old_slot: str, revision: int) -> bool:
        with self.presentation.transaction() as tx:
            return v2_components.page_has_revision(tx, old_slot, revision)

    def on_page(self, slot: _Source) -> bool:
        """Slots and pages take the share's revision numbers. Between two live revisions the page
        shows the saved cards, and the slot stays on the earlier one.
        """
        with self.presentation.transaction() as tx:
            row = tx.fetch_one(
                """
                SELECT 1 FROM presentation.v2_component_map m
                JOIN presentation.v2_page_item i ON i.page_id = m.comp_id
                JOIN presentation.v2_component c ON c.id = i.item_id
                JOIN presentation.v2_component_revision held
                  ON held.component_id = c.id AND held.revision = c.current_revision
                JOIN presentation.v2_component_revision shown
                  ON shown.component_id = c.id AND shown.revision = (
                      SELECT max(r.revision) FROM presentation.v2_component_revision r
                      WHERE r.component_id = c.id AND r.revision <= i.page_revision)
                WHERE m.old_id = %s AND m.kind = 'share' AND i.item_id = %s
                  AND shown.editing_state->'legacy_component_id' = held.editing_state->'legacy_component_id'
                  AND shown.editing_state->'legacy_revision' = held.editing_state->'legacy_revision'
                  AND NOT EXISTS (
                      SELECT 1 FROM presentation.v2_component_revision other
                      WHERE other.component_id = c.id AND other.revision > shown.revision
                        AND (other.editing_state->'legacy_component_id',
                             other.editing_state->'legacy_revision')
                          IS DISTINCT FROM (held.editing_state->'legacy_component_id',
                                            held.editing_state->'legacy_revision'))
                LIMIT 1
                """,
                (slot.old_id.split(":", 1)[0], slot.mapped_id),
            )
        return row is not None

    def slot(self, old_slot: str, revision: int, card_id: str, card_revision: int, row: Row) -> str:
        frame = _frame(row, prefix="served_") or _frame(row)
        source = self.slot_source(old_slot, revision, frame)
        if not source.includes(revision):
            self.card_revision(source, card_id, card_revision, frame=frame, revision=revision)
            source = self.source(old_slot, kind="slot")
        assert source.mapped_id is not None
        return source.mapped_id

    def available(self, versions: Set[str]) -> set[str]:
        with self.datasets.transaction() as tx:
            return v2_versions.saved_frames(tx, sorted(versions)).keepable

    def is_withdrawn(self, version_id: str) -> bool:
        """Whether the version, or one in its input chain, is withdrawn."""
        with self.datasets.transaction() as tx:
            return version_id not in v2_versions.saved_frames(tx, [version_id]).chains

    def withdraw_removed_cards(self, source: _Source, *, replaced: bool) -> None:
        """With `replaced`, a slot whose head has another card counts too, since removing a middle
        card moves later ones up.
        """
        if self.dry_run or source.deleted_at is not None:
            return
        with self.presentation.transaction() as tx:
            slots = tx.fetch_all(
                """
                SELECT m.old_id FROM presentation.v2_component_map m
                JOIN presentation.v2_component c ON c.id = m.comp_id AND c.withdrawn_at IS NULL
                JOIN presentation.v2_component_revision r
                  ON r.component_id = c.id AND r.revision = c.current_revision
                LEFT JOIN presentation.share_slot head
                  ON head.share_id = %s AND head.revision = %s
                 AND m.old_id = head.share_id || ':' || head.slot
                WHERE m.kind = 'slot' AND m.authority = 'v1' AND starts_with(m.old_id, %s)
                  AND (head.component_id IS NULL OR (
                      %s AND head.component_id <> r.editing_state->>'legacy_component_id'))
                ORDER BY m.old_id
                """,
                (source.old_id, source.head, source.old_id + ":", replaced),
            )
        for slot in slots:
            self.withdraw_empty_slot(cast(str, slot["old_id"]), revision=source.head)

    def withdraw_empty_slot(self, old_slot: str, *, revision: int) -> None:
        """A later card of the slot gets a new component."""
        source = self.source(old_slot, kind="slot")
        if source.current and source.current["authority"] == "v1" and source.mapped_id:
            withdraw_component(
                presentation=self.presentation,
                datasets=self.datasets,
                component_id=source.mapped_id,
                cause="legacy_slot_empty",
                expected_empty_slot=(old_slot, revision),
                by="v1",
            )

    def read_share_revision(self, old_id: str, revision: int) -> tuple[Row, list[Row]]:
        with self.presentation.transaction() as tx:
            row = tx.fetch_one(
                "SELECT s.kind, s.mode, s.title, s.payload, r.created_at FROM presentation.share s "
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
        with self.presentation.transaction() as tx:
            record = read_revision_under(tx, component_id=card_id, revision=revision)
        if record is None:
            raise MappingDeferred("record_missing", "the saved component revision is missing")
        kind = CARD_KINDS.get(cast(str, record.stored_intent.get("type")))
        if kind is None:
            raise MappingDeferred(
                "kind_unsupported", "the legacy card kind has no v2 representation"
            )
        return record, kind

    def saved_frames(self, card_id: str, revision: int) -> list[Frame]:
        """Every share revision counts, since a page's earlier revisions can be read."""
        with self.presentation.transaction() as tx:
            rows = tx.fetch_all(
                "SELECT DISTINCT sl.frame_spec_id, sl.frame_content_version "
                "FROM presentation.share_slot sl JOIN presentation.share s ON s.id = sl.share_id "
                "WHERE sl.component_id = %s AND sl.component_revision = %s "
                "AND sl.frame_spec_id IS NOT NULL AND s.deleted_at IS NULL "
                "ORDER BY sl.frame_spec_id, sl.frame_content_version",
                (card_id, revision),
            )
        return [frame for row in rows if (frame := _frame(row))]

    def drawn_on(self, frames: Iterable[Frame]) -> list[tuple[Frame, v2_versions.Version]]:
        """Two names of one version count once, under the first."""
        found: dict[str, tuple[Frame, v2_versions.Version]] = {}
        for frame in dict.fromkeys(frames):
            version = self.resolve(frame)
            found.setdefault(version.version_id, (frame, version))
        return list(found.values())

    def selection(
        self,
        record: RevisionRecord,
        kind: str,
        drawn_on: Sequence[tuple[Frame, v2_versions.Version]],
        *,
        old_slot: str | None = None,
    ) -> dict[str, object] | None:
        """The card's intent once `/v2` draws it as v1 on every frame, or `None` for a kind with no
        rows or a frame that cannot be kept.

        Raises:
            MappingDeferred: `/v2` draws the card differently on a frame.
        """
        if kind not in INTENT_FIELDS:
            return None
        intent = mapped_intent(kind, record.stored_intent)
        versions = {version.version_id for _, version in drawn_on}
        if self.available(versions) != versions:
            return None
        own = self.unversioned(_own_frame(record))
        values = self.values_of(old_slot, record) if own else None
        for frame, version in drawn_on:
            # A card and the shares that show it repeat the same drawing.
            key = (record.component_id, record.revision, version.version_id)
            drawings = self.checked.setdefault(key, {})
            unversioned = self.unversioned(frame)
            live = old_slot is not None and unversioned is not None
            named = unversioned, values is not None, live
            if named not in drawings:
                try:
                    drawings[named] = self.check(
                        record,
                        kind=kind,
                        intent=intent,
                        frame=FrameRef(*frame),
                        version=version,
                        values=values,
                        live=live,
                    )
                except MappingDeferred as exc:
                    drawings[named] = exc.code, str(exc)
            found = drawings[named]
            if isinstance(found, tuple):
                raise MappingDeferred(*found)
        return intent

    def repair(self, old_id: str) -> Literal["repaired", "unchanged"] | None:
        """Record the intent of each mapped revision and live slot of `old_id` that has none.

        Every frame the revision is drawn on is checked. Cards a saved page pins are repaired under
        their ids, so the page is deferred with its card. `None` when none lacked an intent.
        """
        with self.presentation.transaction() as tx:
            rows = tx.fetch_all(
                f"""
                SELECT c.id, c.state_seq, r.revision, r.editing_state, mine.own, ARRAY(
                    SELECT DISTINCT ARRAY[i.frame_spec_id, i.frame_content_version]
                    FROM presentation.v2_page_item i
                    WHERE i.item_id = c.id AND i.item_revision = r.revision
                      AND i.frame_spec_id IS NOT NULL
                ) AS pinned, EXISTS (
                    SELECT 1 FROM presentation.v2_component_map m
                    WHERE m.comp_id = c.id AND m.kind = 'component'
                ) AS card,
                CASE WHEN r.revision = c.current_revision THEN c.drawn_on END AS drawn_on,
                r.drawn_version, r.editing_state->'source'->>'dataset' AS dataset
                FROM ({_REVISIONS_OF}) mine
                JOIN presentation.v2_component c ON c.id = mine.component_id AND c.withdrawn_at IS NULL
                JOIN presentation.v2_component_revision r
                  ON r.component_id = mine.component_id AND r.revision = mine.revision
                WHERE {_WITHOUT_INTENT}
                ORDER BY c.id, r.revision
                """,
                (old_id, old_id, old_id),
            )
        filled: dict[tuple[str, int], dict[int, Mapping[str, object]]] = {}
        for row in rows:
            state = cast(Mapping[str, object], row["editing_state"])
            card_id = cast(str, state["legacy_component_id"])
            card_revision = cast(int, state["legacy_revision"])
            record, kind = self.saved_card(card_id, card_revision)
            frames = [
                cast(Frame, (state["legacy_frame_spec_id"], state["legacy_frame_content_version"])),
                *(cast(Frame, tuple(pair)) for pair in cast(list[list[str]], row["pinned"])),
                *(self.saved_frames(card_id, card_revision) if row["card"] else ()),
                *(
                    cast(Frame, (row["dataset"], row[drawn]))
                    for drawn in ("drawn_on", "drawn_version")
                    if row["dataset"] and row[drawn]
                ),
            ]
            intent = self.selection(record, kind, self.drawn_on(frames))
            component_id, revision = cast(str, row["id"]), cast(int, row["revision"])
            if intent is None:
                self.without_intent.add((component_id, revision))
            elif row["own"]:
                component = component_id, cast(int, row["state_seq"])
                filled.setdefault(component, {})[revision] = intent
        if not self.dry_run:
            for (component_id, state_seq), intents in filled.items():
                self.fill_intents(component_id, state_seq, intents)
        if filled:
            return "repaired"
        return "unchanged" if rows else None

    def fill_intents(
        self, component_id: str, state_seq: int, intents: Mapping[int, Mapping[str, object]]
    ) -> None:
        """Advances the component's state, so an edit from the earlier state is refused and a read's
        `ETag` changes.

        Raises:
            MappingDeferred: The component left `state_seq`, whose drawings were compared.
        """
        with self.presentation.transaction() as tx:
            current = tx.fetch_one(
                "SELECT state_seq, withdrawn_at FROM presentation.v2_component "
                "WHERE id = %s FOR UPDATE",
                (component_id,),
            )
            if current != {"state_seq": state_seq, "withdrawn_at": None}:
                raise MappingDeferred(
                    "changed_during_map", "the component changed while its drawing was compared"
                )
            for revision, intent in intents.items():
                tx.fetch_one(
                    "SELECT presentation.fill_component_intent(%s, %s, %s::jsonb) AS filled",
                    (component_id, revision, json.dumps(intent)),
                )
            tx.execute(
                "UPDATE presentation.v2_component "
                "SET state_seq = state_seq + 1, updated_at = now() WHERE id = %s",
                (component_id,),
            )

    def shown(
        self, old_id: str, kind: LegacyKind
    ) -> tuple[Undrawn | None, tuple[StatedDifference, ...]]:
        """Only the revisions the id shows now count."""
        source = self.source(old_id, kind=kind)
        items: list[tuple[str, LegacyKind, str, int, Frame | None]] = []
        if kind == "component":
            items.append((old_id, "component", old_id, source.head, None))
        elif source.deleted_at is None:
            row, slots = self.read_share_revision(old_id, source.head)
            live = row["mode"] == "live"
            for slot in slots:
                if (card_id := cast(str | None, slot["component_id"])) is None:
                    continue
                frame = (_frame(slot, prefix="served_") if live else None) or _frame(slot)
                alias = _slot_id(source, slot) if live else card_id
                revision = cast(int, slot["component_revision"])
                items.append((alias, "slot" if live else "component", card_id, revision, frame))
        undrawn: set[Undrawn] = set()
        stated: set[StatedDifference] = set()
        for alias, alias_kind, card_id, revision, frame in items:
            record, card_kind = self.saved_card(card_id, revision)
            if card_kind not in INTENT_FIELDS:
                undrawn.add("no_figures")
                continue
            frame = frame or _own_frame(record)
            if frame is None or self.withdrawn(alias, alias_kind):
                undrawn.add("frame_gone")
                continue
            planned = self.planned.get(alias)
            stored = (
                planned
                if planned is not None and alias_kind == "slot"
                else self.stored_drawing(alias, alias_kind, card_id, revision)
            )
            if stored is not None and alias_kind == "slot" and stored["drawn_on"]:
                version_id = cast(str, stored["drawn_on"])
            else:
                resolve = self.followed if alias_kind == "slot" else self.resolve
                version_id = resolve(frame).version_id
            versions = {version_id}
            if stored is None and alias_kind == "component":
                # A dry run has no stored revision, whose intent needs every frame of the card.
                frames = self.drawn_on(self.card_frames(record))
                versions.update(version.version_id for _, version in frames)
            kept = (
                stored is not None
                and planned is None
                and (stored["id"], stored["revision"]) in self.without_intent
            )
            if kept or self.available(versions) != versions:
                undrawn.add("frame_gone")
            drawings = self.checked.get((card_id, revision, version_id), {})
            # A slot that stays where its calculation was withdrawn is compared on its version.
            named = self.unversioned(frame)
            keys = (
                (name, valued, alias_kind == "slot" and name is not None)
                for name in (named, None)
                for valued in (True, False)
            )
            found = next((drawings[key] for key in keys if key in drawings), None)
            if isinstance(found, frozenset):
                stated |= found
        return min(undrawn, default=None), tuple(sorted(stated))

    def withdrawn(self, old_id: str, kind: LegacyKind) -> bool:
        current = self.source(old_id, kind=kind).current
        return current is not None and current["withdrawn_at"] is not None

    def stored_drawing(
        self, old_id: str, kind: LegacyKind, card_id: str, revision: int
    ) -> Row | None:
        with self.presentation.transaction() as tx:
            return tx.fetch_one(
                "SELECT c.id, r.revision, c.drawn_on, r.drawn_version "
                "FROM presentation.v2_component_map m "
                "JOIN presentation.v2_component c ON c.id = m.comp_id "
                "JOIN presentation.v2_component_revision r ON r.component_id = c.id "
                "WHERE m.old_id = %s AND m.kind = %s "
                "AND r.editing_state->>'legacy_component_id' = %s "
                "AND r.editing_state->>'legacy_revision' = %s "
                "ORDER BY r.revision DESC LIMIT 1",
                (old_id, kind, card_id, str(revision)),
            )

    def card_frames(self, record: RevisionRecord) -> list[Frame]:
        own = _own_frame(record)
        saved = self.saved_frames(record.component_id, record.revision)
        return [own, *saved] if own else saved

    def card_revision(
        self,
        source: _Source,
        card_id: str,
        card_revision: int,
        *,
        frame: Frame | None = None,
        revision: int | None = None,
        keep_calculation: bool = False,
    ) -> None:
        """With `keep_calculation`, a revision made on a proven calculation is stored without source
        or intent, so v1's reader draws its figures.
        """
        record, kind = self.saved_card(card_id, card_revision)
        stored = record.stored_intent
        frame = frame or _own_frame(record)
        live = source.kind == "slot"
        resolved, intent = None, None
        if frame and live:
            resolved, intent = self.slot_drawing(source, record, kind, frame)
        elif frame:
            frames = self.card_frames(record)
            resolved = self.saved_version(frame, keep_calculation=keep_calculation)
            # A revision that some page shows on a calculation keeps v1's reader on every page.
            if all(self.saved_version(each, keep_calculation=keep_calculation) for each in frames):
                intent = self.selection(record, kind, self.drawn_on(frames))
        unavailable = resolved is not None and not self.available({resolved.version_id})
        # A takedown since `slot_drawing` would close the slot, which the page may show.
        if live and resolved and unavailable and self.is_withdrawn(resolved.version_id):
            raise _VersionWithdrawn(resolved.dataset_id, resolved.version_id)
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
        if (
            live
            and self.unversioned(_own_frame(record))
            and (values := self.values_of(source.old_id, record))
        ):
            state[ORIGINAL_VALUES] = values
        if live and (named := self.followed_slots.get(source.old_id)):
            state[NAMED] = named
        if resolved:
            state["source"] = (
                {"dataset": resolved.dataset_id}
                if live
                else {"dataset": resolved.dataset_id, "version": resolved.version_id}
            )

        # Settling a withdrawn version raises after the revision commits. A card maps all the same,
        # and its caller reads the result from the map.
        with suppress(keeping.VersionWithdrawn) if unavailable and not live else nullcontext():
            self.commit(
                source,
                state=state,
                revision=revision or card_revision,
                created_at=cast(datetime, record.created_at),
                source_dataset=resolved.dataset_id if resolved else None,
                source_version=resolved.version_id if resolved and not live else None,
                drawn=resolved.version_id if resolved else None,
                # A version built for the calculation isn't kept yet, and would expire.
                retain_existing=resolved is not None
                and (
                    resolved.kept_at is not None or (live and self.unversioned(frame) is not None)
                ),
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
        """Newest first, without those withdrawn by now."""
        share_id, slot = old_id.split(":", 1)
        with self.presentation.transaction() as tx:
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
        with self.datasets.transaction() as tx:
            withdrawn = pinned_map.withdrawn_references(tx, served)
        return tuple(entry for entry in history if entry["version"] not in withdrawn)

    def resolve(self, frame: Frame) -> v2_versions.Version:
        spec_id, version_id = frame
        with self.datasets.transaction() as tx:
            direct = v2_versions.get_version(tx, version_id)
            if direct is not None and direct.dataset_id == spec_id:
                return direct
            mapping = pinned_map.get_pinned_mapping(tx, spec_id, version_id)
            if mapping is not None and (target := v2_versions.get_version(tx, mapping.new_version)):
                return target
        raise MappingDeferred(
            "frame_unmapped", f"no equivalent v2 frame for {spec_id}/{version_id}"
        )

    def saved_version(self, frame: Frame, *, keep_calculation: bool) -> v2_versions.Version | None:
        """`None` for a proven calculation under `keep_calculation`, whose rows v1's reader draws.
        In a share with a `named` frame that applies to every frame without a version.
        """
        try:
            return self.resolve(frame)
        except MappingDeferred:
            if keep_calculation and self.calculation(frame) is not None:
                return None
            if keep_calculation and self.named:
                with self.datasets.transaction() as tx:
                    if saved_frames.drawing_refusal(tx, frame) in {None, "revoked"}:
                        return None
            raise

    def slot_drawing(
        self, slot: _Source, record: RevisionRecord, kind: str, frame: Frame
    ) -> tuple[v2_versions.Version, dict[str, object] | None]:
        """The version a live slot is drawn on, with the card's intent.

        A slot already following its calculation's dataset stays, since v1's frame and the dataset
        refresh apart and are compared once.

        Raises:
            MappingDeferred: `/v2` differs, and the calculation's dataset is then `awaited`.
        """
        calculation = self.calculation(frame)
        # A page a stopped run left unstored is compared again, unless v1 has no drawing left and
        # the slot draws the version it was compared on.
        if (
            calculation is not None
            and (calculation.withdrawn or not slot.off_page)
            and (moved := self.moved_to(slot, calculation.dataset_id))
            and (
                stored := self.stored_drawing(
                    slot.old_id, "slot", record.component_id, record.revision
                )
            )
            and (not slot.off_page or stored["drawn_version"] == moved.version_id)
        ):
            drawn = kind in INTENT_FIELDS
            return moved, mapped_intent(kind, record.stored_intent) if drawn else None
        try:
            version = self.followed(frame)
        except _VersionWithdrawn as exc:
            if (moved := self.moved_to(slot, exc.dataset_id)) is None:
                raise
            drawn_on = (moved.dataset_id, moved.version_id)
            return moved, self.selection(record, kind, [(drawn_on, moved)], old_slot=slot.old_id)
        try:
            return version, self.selection(record, kind, [(frame, version)], old_slot=slot.old_id)
        except MappingDeferred:
            if self.unversioned(frame):
                self.awaited.add(version.dataset_id)
            raise

    def moved_to(self, slot: _Source, dataset_id: str) -> v2_versions.Version | None:
        """`None` when the slot's version is withdrawn or cannot be kept."""
        current = slot.current
        if current is None or current["withdrawn_at"] is not None or not current.get("drawn_on"):
            return None
        with self.datasets.transaction() as tx:
            version = v2_versions.get_version(tx, cast(str, current["drawn_on"]))
        if (
            version is None
            or version.dataset_id != dataset_id
            or not self.available({version.version_id})
        ):
            return None
        return version

    def followed(self, frame: Frame) -> v2_versions.Version:
        """The frame's version, else the latest of the dataset its calculation is proven to compute.

        Raises:
            MappingDeferred: The version is withdrawn, the dataset is unbuilt, or the frame resolves
                to none.
        """
        try:
            version = self.resolve(frame)
        except MappingDeferred:
            if (calculation := self.calculation(frame)) is None:
                raise
        else:
            if self.is_withdrawn(version.version_id):
                raise _VersionWithdrawn(version.dataset_id, "/".join(frame))
            return version
        dataset_id = calculation.dataset_id
        if calculation.withdrawn:
            raise _VersionWithdrawn(dataset_id, "/".join(frame))
        with self.datasets.transaction() as tx:
            dataset = v2_versions.get_dataset(tx, dataset_id)
            latest = dataset.latest_version if dataset is not None else None
            version = v2_versions.get_version(tx, latest) if latest is not None else None
        if version is None or not self.available({version.version_id}):
            self.awaited.add(dataset_id)
            raise MappingDeferred(
                "calculation_unbuilt",
                f"{dataset_id}, which computes {'/'.join(frame)}, has no version to draw",
            )
        return version

    def calculation(self, frame: Frame) -> _Calculation | None:
        """A name comes first, since a proof can arrive after a slot has moved by it. `None` for an
        unproven, ineligible or quarantined calculation, or one with an unknown input.
        """
        from dfo_apis.datasets.analysis.builds.ops_proof import ineligible

        if self.unversioned(frame) is None:
            return None
        named = self.named.get(frame)
        if (dataset_id := named) is None:
            with self.datasets.transaction() as tx:
                dataset_id = saved_frames.proven_dataset(tx, frame)
                recipes = ops_proofs.recipes_of(tx, [frame[0]]) if dataset_id else []
            if any(ineligible(each) for each in recipes if each.content_version == frame[1]):
                return None
        if dataset_id is None:
            return None
        with self.datasets.transaction() as tx:
            refusal = saved_frames.drawing_refusal(tx, frame, mapped=dataset_id)
        if refusal not in {None, "revoked"}:
            return None
        return _Calculation(dataset_id, withdrawn=refusal is not None, named=named is not None)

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
        if (
            source.kind == "slot"
            and source.current
            and source.current.get("current_revision") == revision
            and source.current["source_dataset"] != source_dataset
        ):
            # The stored revision keeps its dataset, so the card would name one and draw another.
            raise MappingDeferred(
                "changed_during_map", "the slot holds this revision on another dataset"
            )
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
                    # A stopped run can leave a pending write that draws an earlier version.
                    drawn,
                    # A replacement can draw the version that the withdrawn component was made on.
                    *([source.replaces] if source.replaces else []),
                    # A slot can be replaced between two runs that store the same page revision.
                    *([[item.id for item in items]] if items else []),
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
        withdrawn = drawn is not None and self.is_withdrawn(drawn)
        gone = legacy.withdraws or (legacy.unavailable and withdrawn)
        return {
            **(source.current or {"id": f"planned:{source.old_id}", "authority": "v1"}),
            "legacy_revision": legacy.revision,
            "legacy_owner": legacy.legacy_owner,
            "legacy_deleted_at": legacy.deleted_at,
            "drawn_on": drawn,
            "withdrawn_at": datetime.now(UTC) if gone else None,
            "withdrawal_cause": None,
            "state_seq": 0,
        }


def _slot_id(share: _Source, slot: Row) -> str:
    return f"{share.old_id}:{slot['slot']}"


def _own_frame(record: RevisionRecord) -> Frame | None:
    frame = cast(Mapping[str, str] | None, record.stored_intent.get("frame_ref"))
    return (frame["spec_id"], frame["content_version"]) if frame else None


def _frame(row: Row, *, prefix: str = "") -> Frame | None:
    spec = cast(str | None, row[f"{prefix}frame_spec_id"])
    version = cast(str | None, row[f"{prefix}frame_content_version"])
    return (spec, version) if spec and version else None
