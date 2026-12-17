"""The invariant checker: invariants 1 to 8, 11, 13 and 14 of the retention design, read by
SQL, bucket listing and the v1 snapshot read, after every commit, before every object call,
and once the schedule and `recover` have run.

Invariant 14 says every pending keep has an owner: after `recover` runs with its retry age
elapsed, no unkept version without a withdrawal has a live `hold` row older than that age.
`recover` finishes such a keep from its working objects, or ends its `hold` rows with a
refund when they have gone.

Each violation is a string that starts with its code, `inv<N>` and a qualifier where one
invariant has two readings, so a schedule's expected failures name the invariant they break.
Invariant 10 (slots) is read by `slot_violations` over the slot pass world, after each slot
schedule. Invariants 9 (charges) and 12 (gate soundness) are read by no schedule yet.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from dfo_apis.stores.database.pool import ConnectionPool
from dfo_apis.stores.database.store import LiveDatasetStore
from dfo_apis.stores.dataset_records.snapshot import NO_FACTS, LiveSnapshotReader
from tests.apis.datasets.serving.builds._support import DirectoryObjects
from tests.apis.presentation.shares.test_slot_pass_live import World as SlotWorld
from tests.apis.retention.stepping import Actor, Step
from tests.apis.retention.worlds import World
from tests.apis.stores.database import live_database as live

# Operations whose pinned writes are a keep in place that the pin migration proved.
_PROVED_KEEPS = ("migrate", "backfill")


class Checker:
    """Reads the invariants for one schedule over `world`, its buckets copied to `root`."""

    def __init__(self, world: World, root: Path) -> None:
        self.world = world
        self.working = DirectoryObjects(root / "bucket")
        self.pinned = DirectoryObjects(root / "pinned", tier="pinned")
        # One connection for every read, so a schedule opens one socket, not one per read.
        self._connection = live.connect_live()
        self._connection.autocommit = True
        self.violations: list[str] = []
        # Versions seen lineage-withdrawn with no withdrawal row of their own.
        self.pending_closure: set[str] = set()
        # The live hold ids of each withdrawn version when its withdrawal was first read.
        self.holds_at_withdrawal: dict[str, set[int]] = {}

    def close(self) -> None:
        self._connection.close()

    def rows(self, statement: str, *params: object) -> list[tuple]:
        """The rows `statement` reads from the schedule's database."""
        return self._sql(statement, *params)

    def _sql(self, statement: str, *params: object) -> list[tuple]:
        cursor = self._connection.cursor()
        cursor.execute(statement, params)
        return [tuple(row) for row in cursor.fetchall()] if cursor.description else []

    def _add(self, violation: str, where: str) -> None:
        if not any(entry.startswith(f"{violation} [") for entry in self.violations):
            self.violations.append(f"{violation} [{where}]")

    def codes(self) -> list[str]:
        """The distinct violation codes, `inv1-transient` and the like, sorted."""
        return sorted({violation.split(":", 1)[0] for violation in self.violations})

    def on_step(self, actor: Actor, kind: str, detail: str) -> None:
        where = f"{actor.name} step {actor.count} {kind}"
        if kind == "commit":
            self.after_commit(where)
        elif kind in ("create:done", "copy:done", "delete"):
            self.object_call(actor, kind.split(":")[0], detail, where)

    def after_commit(self, where: str) -> None:
        # 1, closure: a version whose input is withdrawn has a withdrawal row of its own.
        for (version_id,) in self._sql(
            "SELECT v.id FROM datasets.v2_version v WHERE NOT EXISTS (SELECT 1 FROM "
            "datasets.withdrawal w WHERE w.version_id = v.id) AND EXISTS (SELECT 1 FROM "
            "jsonb_each_text(v.inputs) i JOIN datasets.withdrawal w ON w.version_id = i.value)"
        ):
            self.pending_closure.add(version_id)
            self._add(f"inv1-transient: {version_id} has a withdrawn input and no row", where)
        # 2, edges: every input names a version row or a withdrawal row.
        for version_id, input_id in self._sql(
            "SELECT v.id, i.value FROM datasets.v2_version v, jsonb_each_text(v.inputs) i "
            "WHERE i.value LIKE 'cv\\_%%' AND NOT EXISTS (SELECT 1 FROM datasets.v2_version x "
            "WHERE x.id = i.value) AND NOT EXISTS (SELECT 1 FROM datasets.withdrawal w "
            "WHERE w.version_id = i.value)"
        ):
            self._add(f"inv2: {version_id} names {input_id}, which has no row", where)
        # 3, revocation: a map row naming a withdrawn version has the pair's revocation.
        for old_dataset, old_version, new_version in self._sql(
            "SELECT m.old_dataset, m.old_version, m.new_version FROM datasets.pinned_version_map m "
            "JOIN datasets.withdrawal w ON w.version_id = m.new_version WHERE NOT EXISTS "
            "(SELECT 1 FROM datasets.version_revocation r WHERE r.subject_id = m.old_dataset "
            "AND r.content_version = m.old_version)"
        ):
            self._add(
                f"inv3: {old_dataset}@{old_version} maps to withdrawn {new_version}, unrevoked",
                where,
            )
        # 7, no hold on the withdrawn: no unkept live hold, and no hold after the withdrawal.
        live: dict[str, set[int]] = {}
        for version_id, hold_id, kept in self._sql(
            "SELECT h.version_id, h.id, v.kept_at IS NOT NULL FROM datasets.hold h "
            "JOIN datasets.withdrawal w ON w.version_id = h.version_id "
            "JOIN datasets.v2_version v ON v.id = h.version_id WHERE h.released_at IS NULL"
        ):
            live.setdefault(version_id, set()).add(hold_id)
            if not kept:
                self._add(f"inv7-unkept: withdrawn {version_id} has live unkept hold", where)
        for (version_id,) in self._sql("SELECT version_id FROM datasets.withdrawal"):
            holds = live.get(version_id, set())
            seen = self.holds_at_withdrawal.setdefault(version_id, holds)
            for hold_id in sorted(holds - seen):
                self._add(f"inv7-late: hold {hold_id} on {version_id} after withdrawal", where)
        # 8, lifetime of a kept version that is not withdrawn.
        for version_id, held, expires, marked, cited in self._sql(
            "SELECT v.id, EXISTS (SELECT 1 FROM datasets.hold h WHERE h.version_id = v.id "
            "AND h.released_at IS NULL), v.expires_at IS NOT NULL, "
            "v.delete_marked_at IS NOT NULL, v.cited_at IS NOT NULL FROM datasets.v2_version v "
            "WHERE v.kept_at IS NOT NULL AND NOT EXISTS (SELECT 1 FROM datasets.withdrawal w "
            "WHERE w.version_id = v.id)"
        ):
            if held and (expires or marked):
                self._add(f"inv8: kept {version_id} is held and expiring or marked", where)
            if not held and not (expires or cited):
                self._add(f"inv8: kept {version_id} has no hold, expiry or citation", where)
        # 5, kept means present.
        for version_id, files in self._sql(
            "SELECT v.id, v.files FROM datasets.v2_version v WHERE v.kept_at IS NOT NULL "
            "AND NOT EXISTS (SELECT 1 FROM datasets.withdrawal w WHERE w.version_id = v.id)"
        ):
            for recorded in _files(files):
                if not self.pinned.exists(recorded):
                    self._add(f"inv5: kept {version_id} lacks pinned {recorded}", where)

    def object_call(self, actor: Actor, kind: str, detail: str, where: str) -> None:
        """Read 4 and 6 after a pinned write succeeded, and before a pinned delete."""
        tier, _, name = detail.partition(":")
        if tier != "pinned" or not name.startswith("cv_"):
            return
        version_id = name.split("/", 1)[0]
        live = self._sql(
            "SELECT count(*) FROM datasets.hold WHERE version_id = %s AND released_at IS NULL",
            version_id,
        )[0][0]
        # 6, claimed writes: a pinned write has a live hold, and a delete has none.
        if kind in ("create", "copy") and not live:
            self._add(f"inv6-write: {kind} of {name} with no live hold", where)
        if kind == "delete" and live:
            self._add(f"inv6-delete: delete of {name} under a live hold", where)
        # 4, intent: a keep the migration proved has its map row before any object.
        if (
            kind in ("create", "copy")
            and actor.name.split("#")[0] in _PROVED_KEEPS
            and version_id == self.world.target
        ):
            mapped = self._sql(
                "SELECT count(*) FROM datasets.pinned_version_map WHERE old_dataset = %s "
                "AND old_version = %s",
                *self.world.pair,
            )[0][0]
            if not mapped:
                self._add(f"inv4: {name} placed before the map row of its pair", where)

    def final(self, *, migrated: bool) -> None:
        """The checks after the schedule and `recover`: every commit check once more, closure
        completed, the v1 read of a mapped withdrawn pair, and purge proofs."""
        self.after_commit("final")
        withdrawn = {row[0] for row in self._sql("SELECT version_id FROM datasets.withdrawal")}
        # 1, read over time: each version once seen lineage-withdrawn has its own row.
        for version_id in sorted(self.pending_closure - withdrawn):
            self._add(f"inv1-lost: {version_id} never got its withdrawal row", "final")
        # 3, the v1 read: a pin the migration handled whose version is withdrawn is refused.
        if migrated and self.world.target in withdrawn:
            subject, content_version = self.world.pair
            if not _v1_refuses(subject, content_version):
                self._add(
                    f"inv3-read: v1 serves {subject}@{content_version}, whose version is withdrawn",
                    "final",
                )
        # 14, owned pending keeps: the harness's `recover` retries every keep (`older_than`
        # zero), and this runs after it, so no unkept, unwithdrawn version has a live hold.
        for version_id, holds in self._sql(
            "SELECT v.id, count(*) FROM datasets.v2_version v JOIN datasets.hold h "
            "ON h.version_id = v.id AND h.released_at IS NULL WHERE v.kept_at IS NULL "
            "AND NOT EXISTS (SELECT 1 FROM datasets.withdrawal w WHERE w.version_id = v.id) "
            "GROUP BY v.id"
        ):
            self._add(f"inv14: unkept {version_id} keeps {holds} live holds after recover", "final")
        # 11, purge: a purge row means every registered and listed name is a tombstone.
        for (version_id,) in self._sql("SELECT version_id FROM datasets.withdrawal_purge"):
            registered = self._sql(
                "SELECT tier, object_name FROM datasets.version_write WHERE version_id = %s",
                version_id,
            )
            for tier, bucket in (("working", self.working), ("pinned", self.pinned)):
                names = {name for t, name in registered if t == tier}
                names |= set(bucket.names(f"{version_id}/"))
                for name in sorted(names):
                    if (bucket.root / name).is_file() and not bucket.is_tombstone(name):
                        self._add(f"inv11: purged {version_id} has live {tier}:{name}", "final")


def _files(files: Any) -> list[str]:
    return sorted(recorded["object"] for recorded in (files or {}).values())


def _v1_refuses(subject: str, content_version: str) -> bool:
    """Whether the v1 snapshot read of the pair refuses it, by the revocation it reads."""
    pool = ConnectionPool(connect=live.connect_live, size=1)
    try:
        reader = LiveSnapshotReader(store=LiveDatasetStore(connections=pool), facts_stamp=NO_FACTS)
        state = reader.read_version_state(subject, content_version)
    finally:
        pool.close_all()
    return state is None or state.revocation is not None


def slot_violations(world: SlotWorld, holder: str, steps: list[Step]) -> list[str]:
    """Invariant 10 for the live slot `holder` of the slot pass world: its stored check (else
    its card's frame), its newest `served_frame` entry and its one live `hold` row name one
    version, and that version was not withdrawn before the entry or the check that put the
    slot on it. `steps` is the schedule's log, in commit order: a check written after the
    takedown's withdrawal commit is read from its place there, on no clock."""
    share_id, _, slot = holder.rpartition(":")
    card = world.shares.read_share(share_id=share_id).slots[int(slot) - 1].card
    assert card is not None and card.frame is not None
    check = world.check(holder)
    on = (check.frame if check is not None else card.frame).content_version
    with world.presentation.transaction() as tx:
        newest = tx.fetch_one(
            "SELECT frame_content_version, first_served_at FROM presentation.served_frame "
            "WHERE share_id = %s AND slot = %s ORDER BY first_served_at DESC, id DESC LIMIT 1",
            (share_id, int(slot)),
        )
    with world.store.transaction() as tx:
        withdrawal = tx.fetch_one(
            "SELECT withdrawn_at FROM datasets.withdrawal WHERE version_id = %s", (on,)
        )
    held = world.holds()[holder]
    violations = []
    if newest is None or newest["frame_content_version"] != on:
        shown = None if newest is None else newest["frame_content_version"]
        violations.append(f"inv10-history: {holder} checks {on}, newest entry shows {shown}")
    if held != [on]:
        violations.append(f"inv10-hold: {holder} checks {on}, holds {held}")
    if withdrawal is not None:
        # The entry's time and the withdrawal's are both read on the one Postgres server.
        if newest is not None and withdrawal["withdrawn_at"] < newest["first_served_at"]:
            violations.append(f"inv10-withdrawn: {holder} moved onto {on} after its withdrawal")
        # The takedown's first commit writes the withdrawal; without one in the log, the
        # version was withdrawn before the schedule began.
        withdrawn = next(
            (
                i
                for i, step in enumerate(steps)
                if step.actor.startswith("takedown")
                and step.kind == "commit"
                and "retention" in step.detail
            ),
            -1,
        )
        checked = [i for i, step in enumerate(steps) if step.kind == "check" and step.detail == on]
        if checked and checked[-1] > withdrawn:
            violations.append(f"inv10-withdrawn: {holder} checked {on} after its withdrawal")
    return violations
