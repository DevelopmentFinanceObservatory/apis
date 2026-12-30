"""SQL-shaped presentation store fakes with rollback and failure controls.

The fake recognizes the statements issued by `LivePresentationStore` and snapshots state per transaction.
"""

from __future__ import annotations

import copy
import json
import threading
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import cast

from dfo_apis.stores.database.errors import DatasetStoreError


@dataclass
class FakePresentationState:
    components: dict[str, dict] = field(default_factory=dict)
    component_revisions: dict[str, list[dict]] = field(default_factory=dict)
    compositions: set[str] = field(default_factory=set)
    composition_write_token_digests: dict[str, bytes | None] = field(default_factory=dict)
    composition_revisions: dict[str, list[dict]] = field(default_factory=dict)
    # `presentation.share` rows by id, `share_revision` rows by share id, and `share_slot` rows
    # by (share id, revision). `share_slot_check` rows by (share id, slot, component id,
    # component revision), and `served_frame` rows in insertion order.
    shares: dict[str, dict] = field(default_factory=dict)
    share_revisions: dict[str, list[dict]] = field(default_factory=dict)
    share_slots: dict[tuple[str, int], list[dict]] = field(default_factory=dict)
    slot_checks: dict[tuple[str, int, str, int], dict] = field(default_factory=dict)
    served_frames: list[dict] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def snapshot(self) -> FakePresentationState:
        return FakePresentationState(
            components=copy.deepcopy(self.components),
            component_revisions=copy.deepcopy(self.component_revisions),
            compositions=set(self.compositions),
            composition_write_token_digests=dict(self.composition_write_token_digests),
            composition_revisions=copy.deepcopy(self.composition_revisions),
            shares=copy.deepcopy(self.shares),
            share_revisions=copy.deepcopy(self.share_revisions),
            share_slots=copy.deepcopy(self.share_slots),
            slot_checks=copy.deepcopy(self.slot_checks),
            served_frames=copy.deepcopy(self.served_frames),
        )

    def restore_from(self, other: FakePresentationState) -> None:
        self.components = other.components
        self.component_revisions = other.component_revisions
        self.compositions = other.compositions
        self.composition_write_token_digests = other.composition_write_token_digests
        self.composition_revisions = other.composition_revisions
        self.shares = other.shares
        self.share_revisions = other.share_revisions
        self.share_slots = other.share_slots
        self.slot_checks = other.slot_checks
        self.served_frames = other.served_frames


class FakeTransaction:
    """Dispatch the store's SQL by shape and record every attempted statement."""

    def __init__(
        self,
        state: FakePresentationState,
        *,
        record: Callable[[str], None],
        fail_before: Callable[[str, Sequence[object]], bool] | None = None,
    ) -> None:
        self._state = state
        self._record = record
        self._fail_before = fail_before

    def execute(self, sql: str, params: Sequence[object] = ()) -> None:
        self._dispatch(sql, params)

    def fetch_one(self, sql: str, params: Sequence[object] = ()) -> Mapping[str, object] | None:
        rows = self._dispatch(sql, params)
        if not rows:
            return None
        if len(rows) > 1:
            raise ValueError(f"fetch_one got {len(rows)} rows for {sql!r}")
        return rows[0]

    def fetch_all(self, sql: str, params: Sequence[object] = ()) -> list[Mapping[str, object]]:
        return self._dispatch(sql, params)

    def _dispatch(self, sql: str, params: Sequence[object]) -> list[dict]:
        self._record(sql)
        if sql in {
            "SELECT 1 WHERE to_regclass('presentation.v2_component_map') IS NOT NULL",
            "SELECT 1 WHERE to_regclass('presentation.v2_component_version') IS NOT NULL",
            "SELECT 1 WHERE to_regclass('presentation.v2_component_share_code') IS NOT NULL",
            "SELECT 1 WHERE to_regclass('presentation.component_withdrawal') IS NOT NULL",
        }:
            return []
        if self._fail_before is not None and self._fail_before(sql, params):
            raise RuntimeError("injected failure")
        s = self._state

        if sql.startswith("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ"):
            # Each fake transaction already reads the copy of the state it took at its start.
            return []

        if sql.startswith("INSERT INTO presentation.composition ("):
            composition_id, write_token_sha256 = params
            if composition_id in s.compositions:
                raise _unique_violation("composition_pkey")
            s.compositions.add(composition_id)
            s.composition_write_token_digests[composition_id] = write_token_sha256
            s.composition_revisions.setdefault(composition_id, [])
            return []

        if sql.startswith("SELECT write_token_sha256 FROM presentation.composition WHERE"):
            (composition_id,) = params
            if composition_id not in s.compositions:
                return []
            return [{"write_token_sha256": s.composition_write_token_digests.get(composition_id)}]

        if sql.startswith(
            "SELECT component_id, composition_id, create_request_sha256 "
            "FROM presentation.component WHERE write_token_sha256 = %s"
        ):
            (write_token_sha256,) = params
            return [
                {
                    "component_id": component_id,
                    "composition_id": component["composition_id"],
                    "create_request_sha256": component["create_request_sha256"],
                }
                for component_id, component in s.components.items()
                if component["write_token_sha256"] == write_token_sha256
            ]

        if sql.startswith("SELECT write_token_sha256 FROM presentation.component WHERE"):
            (component_id,) = params
            component = s.components.get(component_id)
            if component is None:
                return []
            return [{"write_token_sha256": component["write_token_sha256"]}]

        if "FROM presentation.composition WHERE" in sql:
            (composition_id,) = params
            return [{"composition_id": composition_id}] if composition_id in s.compositions else []

        if sql.startswith("SELECT composition_id FROM presentation.component WHERE"):
            (component_id,) = params
            component = s.components.get(component_id)
            return (
                [{"composition_id": component["composition_id"]}] if component is not None else []
            )

        if sql.startswith("INSERT INTO presentation.component ("):
            component_id, composition_id, write_token_sha256, create_request_sha256 = params
            if component_id in s.components:
                raise _unique_violation("component_pkey")
            if write_token_sha256 is not None and any(
                component["write_token_sha256"] == write_token_sha256
                for component in s.components.values()
            ):
                raise _unique_violation("component_write_token_sha256_key")
            s.components[component_id] = {
                "composition_id": composition_id,
                "write_token_sha256": write_token_sha256,
                "create_request_sha256": create_request_sha256,
            }
            s.component_revisions.setdefault(component_id, [])
            return []

        if sql.startswith("SELECT 1 FROM presentation.component WHERE component_id = %s"):
            (component_id,) = params
            return [{"1": 1}] if component_id in s.components else []

        if sql.startswith("SELECT c.composition_id, cr.revision FROM presentation.component c"):
            (component_id,) = params
            component = s.components.get(component_id)
            composition_id = component.get("composition_id") if component is not None else None
            if composition_id is None:
                return []
            revisions = s.composition_revisions.get(composition_id, [])
            if not revisions:
                return []
            latest = max(revisions, key=lambda row: row["revision"])
            return [{"composition_id": composition_id, "revision": latest["revision"]}]

        if sql.startswith(
            "SELECT revision, stored_intent, resolved_payload, catalog_version, schema_version, "
            "formatter_profile, series_coordinates, created_at, frame_rendering "
            "FROM presentation.component_revision"
        ):
            revisions = s.component_revisions.get(params[0], [])
            if "AND revision = %s" in sql:
                _component_id, revision = params
                return [row for row in revisions if row["revision"] == revision]
            if not revisions:
                return []
            return [max(revisions, key=lambda row: row["revision"])]

        if sql.startswith("INSERT INTO presentation.component_revision ("):
            (
                component_id,
                revision,
                stored_intent,
                resolved_payload,
                catalog_version,
                schema_version,
                formatter_profile,
                series_coordinates,
                frame_rendering,
            ) = params
            revisions = s.component_revisions.setdefault(component_id, [])
            if any(row["revision"] == revision for row in revisions):
                raise _unique_violation("component_revision_pkey")
            revisions.append(
                {
                    "revision": revision,
                    "stored_intent": stored_intent,
                    "resolved_payload": resolved_payload,
                    "catalog_version": catalog_version,
                    "schema_version": schema_version,
                    "formatter_profile": formatter_profile,
                    "series_coordinates": (
                        json.loads(series_coordinates) if series_coordinates is not None else None
                    ),
                    # The column default, `now()` at insert.
                    "created_at": datetime.now(UTC),
                    "frame_rendering": frame_rendering,
                }
            )
            return []

        if sql.startswith("SELECT (SELECT count(*) FROM presentation.component_revision "):
            # `dfo_apis.presentation.store.revisions.count_drawing_cards`.
            pair, _, _ = (json.loads(cast(str, param)) for param in params)
            drawing = [
                rows
                for rows in s.component_revisions.values()
                if any(row["stored_intent"].get("frame_ref") == pair for row in rows)
            ]
            heads = [max(rows, key=lambda row: row["revision"]) for rows in drawing]
            return [
                {
                    "revisions": sum(
                        row["stored_intent"].get("frame_ref") == pair
                        for rows in drawing
                        for row in rows
                    ),
                    "heads": sum(head["stored_intent"].get("frame_ref") == pair for head in heads),
                }
            ]

        if sql.startswith("SELECT DISTINCT ON (component_id) component_id, revision, "):
            # `dfo_apis.presentation.store.revisions.described_heads`.
            after, limit = params
            heads = []
            for component_id in sorted(s.component_revisions):
                rows = s.component_revisions[component_id]
                if component_id <= cast(str, after) or not rows:
                    continue
                head = max(rows, key=lambda row: row["revision"])
                heads.append(
                    {
                        "component_id": component_id,
                        "revision": head["revision"],
                        "frame_ref": head["stored_intent"].get("frame_ref"),
                        "created_at": head["created_at"],
                        "described": isinstance(head["resolved_payload"].get("description"), dict),
                    }
                )
            return heads[: cast(int, limit)]

        if sql.startswith("SELECT revision, blocks FROM presentation.composition_revision"):
            (composition_id,) = params
            revisions = s.composition_revisions.get(composition_id, [])
            if not revisions:
                return []
            return [max(revisions, key=lambda row: row["revision"])]

        if sql.startswith("INSERT INTO presentation.composition_revision ("):
            composition_id, revision, blocks, actor = params
            revisions = s.composition_revisions.setdefault(composition_id, [])
            revisions.append({"revision": revision, "blocks": json.loads(blocks), "actor": actor})
            return []

        if sql.startswith(
            "SELECT component_id FROM presentation.component WHERE component_id = ANY"
        ):
            (component_ids,) = params
            return [
                {"component_id": component_id}
                for component_id in component_ids
                if component_id in s.components
            ]

        if (shares := self._dispatch_share(sql, params)) is not None:
            return shares

        raise AssertionError(f"FakeTransaction has no handler for statement: {sql!r}")

    def _dispatch_share(self, sql: str, params: Sequence[object]) -> list[dict] | None:
        """The statements of `dfo_apis.presentation.store.shares.LiveShareStore`, or `None` for others."""
        s = self._state

        if sql.startswith("INSERT INTO presentation.share (id, "):
            assert "ON CONFLICT (id) DO NOTHING RETURNING id" in sql
            create_request_sha256 = None
            if "create_request_sha256" in sql:
                (
                    share_id,
                    kind,
                    mode,
                    title,
                    write_token_sha256,
                    create_request_sha256,
                    payload,
                ) = params
                owner, created_at = None, datetime.now(UTC)
            else:
                share_id, kind, mode, title, write_token_sha256, owner, payload, created_at = params
            share_id = cast(str, share_id)
            if share_id in s.shares:
                return []
            if write_token_sha256 is not None and any(
                row["write_token_sha256"] == write_token_sha256 for row in s.shares.values()
            ):
                raise _unique_violation("share_write_token_sha256_key")
            s.shares[share_id] = {
                "id": share_id,
                "kind": kind,
                "mode": mode,
                "title": title,
                "write_token_sha256": write_token_sha256,
                "create_request_sha256": create_request_sha256,
                "owner": owner,
                "payload": json.loads(cast(str, payload)) if payload is not None else None,
                "created_at": created_at,
                "deleted_at": None,
            }
            return [{"id": share_id}]

        if sql.startswith(
            "SELECT id, create_request_sha256 FROM presentation.share WHERE write_token_sha256 = %s"
        ):
            (write_token_sha256,) = params
            return [
                {"id": row["id"], "create_request_sha256": row["create_request_sha256"]}
                for row in s.shares.values()
                if row["write_token_sha256"] == write_token_sha256
            ]

        if sql.startswith(
            "SELECT kind, created_at, write_token_sha256 FROM presentation.share WHERE id = %s"
        ):
            (share_id,) = params
            row = s.shares.get(share_id)
            return (
                []
                if row is None
                else [
                    {
                        "kind": row["kind"],
                        "created_at": row["created_at"],
                        "write_token_sha256": row["write_token_sha256"],
                    }
                ]
            )

        if sql.startswith("SELECT s.id, s.kind, s.mode, s.created_at, (SELECT count(*)"):
            # In id order, not random, so a test reads which shares a limit keeps.
            assert "WHERE s.deleted_at IS NULL" in sql and "ORDER BY random() LIMIT %s" in sql
            bounds = list(params[:-1])
            after = bounds.pop(0) if "s.created_at >= %s" in sql else None
            before = bounds.pop(0) if "s.created_at < %s" in sql else None
            sampled = []
            for share_id in sorted(s.shares):
                row = s.shares[share_id]
                created_at = row["created_at"]
                if row["deleted_at"] is not None:
                    continue
                if after is not None and created_at < after:
                    continue
                if before is not None and created_at >= before:
                    continue
                revisions = s.share_revisions.get(share_id, [])
                latest = max((r["revision"] for r in revisions), default=None)
                shown = [
                    slot
                    for slot in s.share_slots.get((share_id, latest), [])
                    if slot["component_id"] is not None
                ]
                sampled.append(
                    {
                        "id": share_id,
                        "kind": row["kind"],
                        "mode": row["mode"],
                        "created_at": created_at,
                        "slots": len(shown),
                    }
                )
            return sampled[: cast(int, params[-1])]

        if sql.startswith("SELECT s.id, r.revision, sl.slot, sl.component_id, "):
            # `dfo_apis.presentation.store.shares.live_share_frames`.
            after, limit = params
            live = [
                share_id
                for share_id in sorted(s.shares)
                if share_id > cast(str, after)
                and s.shares[share_id]["mode"] == "live"
                and s.shares[share_id]["deleted_at"] is None
            ][: cast(int, limit)]
            rows = []
            for share_id in live:
                latest = max(
                    (r["revision"] for r in s.share_revisions.get(share_id, [])), default=None
                )
                slots = [
                    slot
                    for slot in sorted(
                        s.share_slots.get((share_id, latest), []), key=lambda row: row["slot"]
                    )
                    if slot["frame_spec_id"] is not None
                ]
                empty = {
                    "slot": None,
                    "component_id": None,
                    "component_revision": None,
                    "frame_spec_id": None,
                    "frame_content_version": None,
                }
                for slot in slots or [empty]:
                    check = s.slot_checks.get(
                        (share_id, slot["slot"], slot["component_id"], slot["component_revision"]),
                        {"frame_spec_id": None, "frame_content_version": None},
                    )
                    rows.append(
                        {
                            "id": share_id,
                            "revision": latest,
                            **slot,
                            "check_spec_id": check["frame_spec_id"],
                            "check_content_version": check["frame_content_version"],
                        }
                    )
            return rows

        if sql.startswith("UPDATE presentation.share SET kind = 'canvas' WHERE id = %s"):
            (share_id,) = params
            s.shares[cast(str, share_id)]["kind"] = "canvas"
            return []

        if sql.startswith("UPDATE presentation.share SET mode = 'snapshot' WHERE id = %s"):
            (share_id,) = params
            s.shares[share_id]["mode"] = "snapshot"
            return []

        if sql.startswith(
            "SELECT id, kind, mode, title, write_token_sha256, owner, payload, created_at "
            "FROM presentation.share WHERE id = %s AND deleted_at IS NULL"
        ):
            (share_id,) = params
            row = s.shares.get(share_id)
            if row is None or row["deleted_at"] is not None:
                return []
            return [
                {
                    key: value
                    for key, value in row.items()
                    if key not in ("deleted_at", "create_request_sha256")
                }
            ]

        if sql.startswith("UPDATE presentation.share SET deleted_at = now() WHERE id = %s"):
            (share_id,) = params
            row = s.shares.get(share_id)
            if row is None or row["deleted_at"] is not None:
                return []
            row["deleted_at"] = datetime.now(UTC)
            return [{"id": share_id}]

        if sql.startswith("INSERT INTO presentation.share_revision (share_id, revision"):
            share_id, revision, created_at = params
            share_id, revision = cast(str, share_id), cast(int, revision)
            created_at = created_at if created_at is not None else datetime.now(UTC)
            if share_id not in s.shares:
                raise _foreign_key_violation("share_revision_share_id_fkey")
            revisions = s.share_revisions.setdefault(share_id, [])
            if any(row["revision"] == revision for row in revisions):
                raise _unique_violation("share_revision_pkey")
            revisions.append({"revision": revision, "created_at": created_at})
            return [{"created_at": created_at}]

        if sql.startswith("SELECT revision, created_at FROM presentation.share_revision"):
            (share_id,) = params
            revisions = s.share_revisions.get(share_id, [])
            return [max(revisions, key=lambda row: row["revision"])] if revisions else []

        if sql.startswith("INSERT INTO presentation.share_slot ("):
            share_id, revision, slot, component_id, component_revision, spec_id, cv = params
            share_id, revision = cast(str, share_id), cast(int, revision)
            if not any(row["revision"] == revision for row in s.share_revisions.get(share_id, [])):
                raise _foreign_key_violation("share_slot_share_id_revision_fkey")
            slots = s.share_slots.setdefault((share_id, revision), [])
            if any(row["slot"] == slot for row in slots):
                raise _unique_violation("share_slot_pkey")
            slots.append(
                {
                    "slot": slot,
                    "component_id": component_id,
                    "component_revision": component_revision,
                    "frame_spec_id": spec_id,
                    "frame_content_version": cv,
                }
            )
            return []

        if sql.startswith(
            "SELECT slot, component_id, component_revision, frame_spec_id, "
            "frame_content_version FROM presentation.share_slot"
        ):
            share_id, revision = params
            return sorted(s.share_slots.get((share_id, revision), []), key=lambda row: row["slot"])

        if sql.startswith("SELECT frame_spec_id, frame_content_version, freshness, checked_at"):
            key = cast("tuple[str, int, str, int]", tuple(params))
            row = s.slot_checks.get(key)
            return [] if row is None else [dict(row)]

        if sql.startswith("INSERT INTO presentation.share_slot_check AS held ("):
            share_id, slot, component_id, revision, spec_id, cv, claim_until, now = params
            if share_id not in s.shares:
                raise _foreign_key_violation("share_slot_check_share_id_fkey")
            key = cast("tuple[str, int, str, int]", (share_id, slot, component_id, revision))
            row = s.slot_checks.get(key)
            if row is None:
                s.slot_checks[key] = {
                    "frame_spec_id": spec_id,
                    "frame_content_version": cv,
                    "freshness": "pending",
                    "checked_at": None,
                    "next_check_at": claim_until,
                }
            elif cast(datetime, row["next_check_at"]) <= cast(datetime, now):
                row["next_check_at"] = claim_until
            else:
                return []
            return [{"slot": slot}]

        if sql.startswith("INSERT INTO presentation.share_slot_check ("):
            (
                share_id,
                slot,
                component_id,
                revision,
                spec_id,
                cv,
                freshness,
                checked_at,
                next_at,
            ) = params
            if share_id not in s.shares:
                raise _foreign_key_violation("share_slot_check_share_id_fkey")
            key = cast("tuple[str, int, str, int]", (share_id, slot, component_id, revision))
            # `ON CONFLICT ... DO NOTHING RETURNING slot`.
            if key in s.slot_checks:
                return []
            s.slot_checks[key] = {
                "frame_spec_id": spec_id,
                "frame_content_version": cv,
                "freshness": freshness,
                "checked_at": checked_at,
                "next_check_at": next_at,
            }
            return [{"slot": slot}]

        if sql.startswith("UPDATE presentation.share_slot_check SET frame_spec_id = %s, "):
            (
                spec_id,
                cv,
                freshness,
                checked_at,
                next_at,
                share_id,
                slot,
                component_id,
                revision,
                read_spec_id,
                read_cv,
            ) = params
            key = cast("tuple[str, int, str, int]", (share_id, slot, component_id, revision))
            row = s.slot_checks.get(key)
            if row is None or (row["frame_spec_id"], row["frame_content_version"]) != (
                read_spec_id,
                read_cv,
            ):
                return []
            row.update(
                frame_spec_id=spec_id,
                frame_content_version=cv,
                freshness=freshness,
                checked_at=checked_at,
                next_check_at=next_at,
            )
            return [{"slot": slot}]

        if sql.startswith(
            "SELECT component_id, component_revision, frame_spec_id, frame_content_version "
            "FROM presentation.served_frame WHERE share_id = %s AND slot = %s"
        ):
            share_id, slot = params
            entries = [
                row for row in s.served_frames if (row["share_id"], row["slot"]) == (share_id, slot)
            ]
            # Rows are appended in time order, so the slot's newest entry is its last one.
            return [{name: entries[-1][name] for name in _SERVED_FRAME_SHOWN}] if entries else []

        if sql.startswith("SELECT DISTINCT share_id, slot, component_id, component_revision,"):
            return [
                {
                    "share_id": share,
                    "slot": row["slot"],
                    "component_id": row["component_id"],
                    "component_revision": row["component_revision"],
                    "dataset": row["frame_spec_id"],
                    "version": row["frame_content_version"],
                    "title": next(
                        (
                            card["stored_intent"].get("title")
                            for card in s.component_revisions.get(row["component_id"], [])
                            if card["revision"] == row["component_revision"]
                        ),
                        None,
                    ),
                }
                for (share, _), rows in s.share_slots.items()
                for row in rows
                if share in params[0] and row["component_id"] is not None
            ]

        if sql.startswith("SELECT card.id, card.revision, r.stored_intent -> 'frame_ref'"):
            drawn = []
            for component_id, revision in zip(*params, strict=True):
                for row in s.component_revisions.get(component_id, []):
                    frame = row["stored_intent"].get("frame_ref") or {}
                    if revision in (None, row["revision"]):
                        drawn.append(
                            {
                                "id": component_id,
                                "revision": revision,
                                "dataset": frame.get("spec_id"),
                                "version": frame.get("content_version"),
                            }
                        )
            return drawn

        if sql.startswith("WITH place AS (SELECT * FROM unnest("):
            places = set(zip(*params, strict=True))
            shown = [(row["share_id"], row) for row in s.served_frames]
            shown += [(share, row) for (share, _), rows in s.share_slots.items() for row in rows]
            return [
                {
                    "share_id": share,
                    "slot": row["slot"],
                    "dataset": row["frame_spec_id"],
                    "version": row["frame_content_version"],
                }
                for share, row in shown
                if (share, row["slot"]) in places
            ]

        if sql.startswith("SELECT f.id = (SELECT n.id FROM presentation.served_frame n"):
            share_id, slot, *shown_params = params[2:]
            assert tuple(params[:2]) == (share_id, slot)
            # Rows are appended in time order, so the slot's newest entry is its last one.
            entries = [
                row for row in s.served_frames if (row["share_id"], row["slot"]) == (share_id, slot)
            ]
            matching = [
                row
                for row in entries
                if tuple(row[name] for name in _SERVED_FRAME_SHOWN) == tuple(shown_params)
            ]
            return [{"newest": matching[-1] is entries[-1]}] if matching else []

        if sql.startswith("SELECT 1 FROM presentation.share WHERE id = %s FOR NO KEY UPDATE"):
            (share_id,) = params
            return [{"?column?": 1}] if share_id in s.shares else []

        if sql.startswith(
            "SELECT mode, deleted_at FROM presentation.share WHERE id = %s FOR NO KEY UPDATE"
        ):
            (share_id,) = params
            row = s.shares.get(share_id)
            return [] if row is None else [{"mode": row["mode"], "deleted_at": row["deleted_at"]}]

        if sql.startswith("INSERT INTO presentation.served_frame ("):
            share_id, slot, component_id, revision, spec_id, cv, rendering, at, *newest_of = params
            shown = (component_id, revision, spec_id, cv)
            assert newest_of == [share_id, slot, *shown]
            if share_id not in s.shares:
                raise _foreign_key_violation("served_frame_share_id_fkey")
            # Rows are appended in time order, so the slot's newest entry is its last one.
            newest = [
                row for row in s.served_frames if (row["share_id"], row["slot"]) == (share_id, slot)
            ]
            if newest and tuple(newest[-1][name] for name in _SERVED_FRAME_SHOWN) == shown:
                return []
            s.served_frames.append(
                {
                    "id": len(s.served_frames) + 1,
                    "share_id": share_id,
                    "slot": slot,
                    "component_id": component_id,
                    "component_revision": revision,
                    "frame_spec_id": spec_id,
                    "frame_content_version": cv,
                    "rendering": json.loads(cast(str, rendering))
                    if rendering is not None
                    else None,
                    "first_served_at": at if at is not None else datetime.now(UTC),
                }
            )
            return []

        if sql.startswith(
            "SELECT id, slot, component_id, component_revision, frame_spec_id, "
            "frame_content_version, rendering, first_served_at FROM presentation.served_frame"
        ):
            if "(first_served_at, id) < (%s, %s)" in sql:
                share_id, *before, limit = params
            else:
                (share_id, limit), before = params, None
            rows = [
                row
                for row in s.served_frames
                if row["share_id"] == share_id
                and (before is None or (row["first_served_at"], row["id"]) < tuple(before))
            ]
            rows.sort(key=lambda row: (row["first_served_at"], row["id"]), reverse=True)
            return [dict(row) for row in rows[:limit]]

        return None


_SERVED_FRAME_SHOWN = (
    "component_id",
    "component_revision",
    "frame_spec_id",
    "frame_content_version",
)


class _DriverError(Exception):
    """Driver-shaped error with PostgreSQL fields in `args[0]`."""


def _foreign_key_violation(constraint: str) -> _DriverError:
    return _DriverError(
        {"C": "23503", "M": f'violates foreign key constraint "{constraint}"', "n": constraint}
    )


def _unique_violation(constraint: str) -> _DriverError:
    return _DriverError(
        {
            "C": "23505",
            "M": f'duplicate key value violates unique constraint "{constraint}"',
            "n": constraint,
        }
    )


def none_withdrawn(*frames: object) -> None:
    """The check of a store whose every version stands."""


class FakePresentationStore:
    """A DatasetStore fake with shared state, serialized transactions, and failure injection."""

    def __init__(
        self,
        state: FakePresentationState | None = None,
        *,
        fail_before: Callable[[str, Sequence[object]], bool] | None = None,
    ) -> None:
        self.state = state if state is not None else FakePresentationState()
        self.fail_before = fail_before
        self.statement_log: list[str] = []
        # A thread-local guard lets separate stores share state like separate connections.
        self._local = threading.local()

    @contextmanager
    def transaction(
        self, *, deadline: float | None = None
    ) -> Generator[FakeTransaction, None, None]:
        if getattr(self._local, "in_transaction", False):
            raise DatasetStoreError(
                "transaction() called on this store while a transaction is already open "
                "on this thread"
            )
        self._local.in_transaction = True
        try:
            with self.state.lock:
                scratch = self.state.snapshot()
                tx = FakeTransaction(
                    scratch,
                    record=self.statement_log.append,
                    fail_before=self.fail_before,
                )
                yield tx
                self.state.restore_from(scratch)
        finally:
            self._local.in_transaction = False


class DriverExplodingFakePresentationStore:
    """A transaction that raises a driver-shaped error on its first statement."""

    def __init__(self, *, message: str) -> None:
        self._message = message

    @contextmanager
    def transaction(
        self, *, deadline: float | None = None
    ) -> Generator[_ExplodingTransaction, None, None]:
        yield _ExplodingTransaction(message=self._message)


class _ExplodingTransaction:
    def __init__(self, *, message: str) -> None:
        self._message = message

    def execute(self, sql: str, params: Sequence[object] = ()) -> None:
        raise RuntimeError(self._message)


class SqlstateExplodingFakePresentationStore:
    """A transaction that raises a driver error carrying the supplied SQLSTATE."""

    def __init__(self, *, sqlstate: str) -> None:
        self._sqlstate = sqlstate

    @contextmanager
    def transaction(
        self, *, deadline: float | None = None
    ) -> Generator[_SqlstateExplodingTransaction, None, None]:
        yield _SqlstateExplodingTransaction(sqlstate=self._sqlstate)


class _SqlstateExplodingTransaction:
    def __init__(self, *, sqlstate: str) -> None:
        self._sqlstate = sqlstate

    def _raise(self) -> None:
        raise _DriverError({"C": self._sqlstate, "M": "syntax error"})

    def execute(self, sql: str, params: Sequence[object] = ()) -> None:
        self._raise()

    def fetch_one(self, sql: str, params: Sequence[object] = ()) -> Mapping[str, object] | None:
        self._raise()

    def fetch_all(self, sql: str, params: Sequence[object] = ()) -> list[Mapping[str, object]]:
        self._raise()


class TransactionEntryExplodingFakePresentationStore:
    """A transaction context that fails before yielding, simulating a failed borrow."""

    def __init__(self, *, message: str) -> None:
        self._message = message

    @contextmanager
    def transaction(
        self, *, deadline: float | None = None
    ) -> Generator[FakeTransaction, None, None]:
        raise RuntimeError(self._message)
        yield  # pragma: no cover -- unreachable; keeps this a generator function


class CommitExplodingFakePresentationStore:
    """A working transaction fake that fails on clean exit, optionally with a SQLSTATE."""

    def __init__(self, *, message: str, sqlstate: str | None = None) -> None:
        self._message = message
        self._sqlstate = sqlstate
        self.state = FakePresentationState()

    def _raise(self) -> None:
        if self._sqlstate is not None:
            raise _DriverError({"C": self._sqlstate, "M": self._message})
        raise RuntimeError(self._message)

    @contextmanager
    def transaction(
        self, *, deadline: float | None = None
    ) -> Generator[FakeTransaction, None, None]:
        scratch = self.state.snapshot()
        tx = FakeTransaction(scratch, record=lambda sql: None)
        yield tx
        self.state.restore_from(scratch)
        self._raise()

    def fetch_one(self, sql: str, params: Sequence[object] = ()) -> Mapping[str, object] | None:
        self._raise()

    def fetch_all(self, sql: str, params: Sequence[object] = ()) -> list[Mapping[str, object]]:
        self._raise()
