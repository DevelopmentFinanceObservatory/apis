"""Protect component sources across the two-store write protocol.

The lock order is shared retention fence, component row, settlement row, version rows
in id order, then dependent rows. Release candidates join that same version lock set.
Copies run outside the locks. Immediately before writing a `hold` row, keep reacquires the
fence and checks the reserved attempt and active component in that transaction.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date
from functools import partial
from typing import Literal, cast

from dfo_apis.datasets.admission.allowance import AllowanceExhausted
from dfo_apis.datasets.admission.retention_admission import (
    OpenPinBudgetExhausted,
    PinBudgetExhausted,
    PinUnitHeld,
)
from dfo_apis.datasets.serving.builds import keeping, permanent_bytes
from dfo_apis.datasets.serving.operations.jobs import insert_pass_job, pass_fingerprint
from dfo_apis.stores.artifacts.named import NamedCopies
from dfo_apis.stores.database import (
    component_counts,
    component_live,
    takedown_causes,
    v2_versions,
)
from dfo_apis.stores.database.component_counts import Count
from dfo_apis.stores.database.component_counts import CountRefused as CountRefused
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_apis.stores.database.v2_versions import HoldCharge, Withdrawal
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline

type SettlementState = Literal["settled", "refunded", "withdrawn"]
type Spend = Callable[[Transaction], HoldCharge | None]

_PINS_SPENT = (PinBudgetExhausted, OpenPinBudgetExhausted, AllowanceExhausted, PinUnitHeld)


class ComponentWithdrawn(Exception):
    """The component has been withdrawn and cannot reserve versions or write `hold` rows."""

    def __init__(self, component_id: str) -> None:
        self.component_id = component_id
        super().__init__("the component has been withdrawn")


class ReservationCancelled(Exception):
    """A writer tried to continue after its attempt was cancelled."""

    def __init__(self, intent_key: str) -> None:
        self.intent_key = intent_key
        super().__init__(f"reservation {intent_key} is closed")


@dataclass(frozen=True, slots=True, kw_only=True)
class Write:
    """The Dataset effects of one Presentation intent.

    `versions` lists the drawn sources. Each citation refers to a fixed source among them.
    `saved` names the sources among them that the component or its page shows already. Such a
    source is kept by the rule of `v2_versions.SavedFrames`, so an expired input does not refuse
    it. Any other kept source, and every citation, needs each of its inputs unexpired.
    When `checked` is false, the write records no version, so it reads, keeps and refuses none,
    and `settle` with `checked` false leaves the component's `hold` rows and draw as they are.
    `counts` comes from the caller's policy at admission. A withdrawal has no
    sources or counts.
    """

    intent_key: str
    component_id: str
    state_seq: int
    versions: tuple[str, ...]
    keep: bool
    saved: tuple[str, ...] = ()
    keep_existing: bool = False
    checked: bool = True
    moving: bool = False
    # The sources are already withdrawn or expired. They are recorded without a `hold` row, and
    # a withdrawn one settles as `withdrawn`.
    unavailable: bool = False
    move_excluded_versions: tuple[str, ...] = ()
    cite: str | None = None
    counts: tuple[Count, ...] = ()
    withdraw: bool = False
    live_dataset_id: str | None = None
    live_drawn_on: str | None = None
    live_checked_on: str | None = None

    def __post_init__(self) -> None:
        if self.cite is not None and (not self.keep or self.cite not in self.versions):
            raise ValueError("a citation must name a kept source")
        if not set(self.saved) <= set(self.versions):
            raise ValueError("a saved source must be among the drawn sources")
        if self.unavailable and (self.keep or self.keep_existing or self.moving):
            raise ValueError("an unavailable source cannot be kept")
        if not self.checked and (self.cite is not None or self.moving or self.unavailable):
            raise ValueError("only a plain edit skips the retention check")
        if self.withdraw and (self.versions or self.counts or self.live_dataset_id):
            raise ValueError("a withdrawal has no sources or daily counts")


@dataclass(frozen=True, slots=True)
class Settlement:
    """The terminal result to record in Presentation."""

    state: SettlementState
    withdrawal: Withdrawal | None = None


def check_sources(store: DatasetStore, versions: Sequence[str]) -> None:
    """Check that sources exist and are available without writing a `hold` row."""
    with store.transaction(deadline=bounded_deadline(None)) as tx:
        v2_versions.lock_retention(tx)
        inputs = v2_versions.input_closure(tx, versions)
        v2_versions.lock_input_versions(tx, inputs)
        _check_sources(tx, inputs)


def reserve(
    store: DatasetStore,
    copies: NamedCopies,
    *,
    write: Write,
    spend: Spend | None = None,
    deadline: float | None = None,
) -> None:
    """Charge and record every planned `hold` row, then copy and keep its versions.

    Retry the same intent after an unfinished keep. After cancellation the same
    intent can neither charge nor write another `hold` row. Every connection borrow, the keeps'
    included, ends by `deadline`, a `time.monotonic` instant, when one is given.

    `spend` pays for each new pinned copy (`keeping.keep`). A version it refuses is left out,
    with the inputs that only that version needs, and the write goes on with the others. A
    version that is kept already costs nothing, so a refusal never lets one go. A
    `keep_existing` write of a component that keeps its drawing pays nothing, since the version
    it lets go paid.
    """
    with store.transaction(deadline=deadline) as tx:
        component = _lock_component(tx, write.component_id)
        row = _lock_settlement(tx, write.component_id, write.intent_key)
        if component["withdrawn_at"] is not None:
            raise ComponentWithdrawn(write.component_id)
        if row is None:
            keep = write.keep or (write.keep_existing and bool(component["drawn"]))
            if write.moving:
                versions, kept = _move_versions(tx, write)
            elif write.unavailable:
                versions, kept = v2_versions.input_closure(tx, write.versions), []
                v2_versions.lock_input_versions(tx, versions)
            elif not write.checked:
                versions, kept = [], []
            elif keep:
                versions, kept = _keep_versions(tx, write)
            else:
                versions, kept = list(write.versions), []
                v2_versions.lock_input_versions(tx, versions)
                _check_sources(tx, versions)
            cited = v2_versions.input_closure(tx, [write.cite]) if write.cite is not None else []
            _insert_reservation(tx, write, versions=versions, kept=kept, cited=cited)
        elif row["state"] == "reserved":
            kept = cast(list[str], row["kept_versions"])
            if write.live_dataset_id is not None and row.get("live_dataset_id") is None:
                _record_live_request(tx, write)
        elif row["state"] == "settled":
            return
        else:
            raise ReservationCancelled(write.intent_key)

    if write.keep_existing and component["drawn"]:
        spend = None
    if spend is not None:
        # The sources come first, so that no unit is spent on the inputs of a refused one.
        kept = sorted(kept, key=lambda version_id: version_id not in write.versions)
    left_out: set[str] = set()
    for version_id in kept:
        if version_id in left_out:
            continue
        try:
            keeping.keep(
                store,
                copies,
                version_id=version_id,
                holder=keeping.Holder("component_attempt", write.intent_key),
                spend=spend,
                before_hold=partial(_require_active_reservation, write=write),
                deadline=deadline,
            )
        except (keeping.VersionExpired, keeping.VersionUnknown):
            if not _is_spare_input(store, write=write, version_id=version_id, deadline=deadline):
                raise
            left_out |= _leave_out(store, write=write, version_id=version_id, deadline=deadline)
        except _PINS_SPENT:
            left_out |= _leave_out(store, write=write, version_id=version_id, deadline=deadline)


def settle(
    store: DatasetStore,
    *,
    intent_key: str,
    component_id: str,
    outcome: Literal["committed", "lost"],
    page_roots: tuple[str, ...] | None = None,
    checked: bool = True,
    release: bool = False,
    deadline: float | None = None,
) -> Settlement:
    """Record the Presentation outcome once and release superseded or provisional `hold` rows.

    A lost outcome creates a tombstone even if reserve has never run. A committed
    outcome checks for takedowns before updating the newest drawn state or citing.
    A page keeps the inputs reachable from its surviving frame references. An unchecked write
    (`Write.checked`) settles without reading its versions and leaves the draw, its `hold` rows
    and the live subscription as they are. With `release` it lets the `hold` rows go. The
    connection borrow ends by `deadline`, a `time.monotonic` instant, when one is given.
    """
    total = None
    with store.transaction(deadline=deadline) as tx:
        component = _lock_component(tx, component_id)
        row = _lock_settlement(tx, component_id, intent_key)
        holds = _hold_rows(tx, component_id)
        candidate_ids = {version for version, _ in holds}
        if row is not None and outcome == "committed" and row["state"] == "reserved":
            candidate_ids.update(cast(list[str], row["versions"]))
        v2_versions.lock_versions(tx, sorted(candidate_ids))
        live_dataset = cast(str | None, row.get("live_dataset_id")) if row else None
        if (
            row is not None
            and live_dataset is not None
            and outcome == "committed"
            and row["state"] == "reserved"
        ):
            _lock_live_datasets(tx, live_dataset, sorted(candidate_ids))
        if row is None:
            if outcome == "committed":
                raise LookupError(f"committed intent {intent_key} has no reservation")
            tx.execute(
                "INSERT INTO datasets.component_settlement (intent_key, component_id, state) "
                "VALUES (%s, %s, 'refunded')",
                (intent_key, component_id),
            )
            result = Settlement("refunded")
        elif row["state"] != "reserved":
            withdrawal_id = cast(str | None, row["withdrawn_version"])
            withdrawal = None
            if withdrawal_id:
                # A build can have issued the version again since, which leaves the settlement.
                withdrawal = v2_versions.get_withdrawal(
                    tx, withdrawal_id
                ) or takedown_causes.last_withdrawal(tx, withdrawal_id)
            result = Settlement(cast(SettlementState, row["state"]), withdrawal)
        else:
            result, total = _finish_reservation(
                tx,
                component,
                row,
                outcome=outcome,
                page_roots=page_roots,
                checked=checked,
                release=release,
            )
            tx.execute(
                "UPDATE datasets.component_settlement SET state = %s, withdrawn_version = %s "
                "WHERE intent_key = %s",
                (
                    result.state,
                    result.withdrawal.version_id if result.withdrawal else None,
                    intent_key,
                ),
            )
        _release_unneeded(tx, component_id, holds)

    if total is not None:
        permanent_bytes.report(total)
    return result


def reconcile_page_holds(
    store: DatasetStore, *, component_id: str, state_seq: int, page_roots: Sequence[str]
) -> None:
    """Release settled page inputs that only served a now-withdrawn frame."""
    with store.transaction(deadline=bounded_deadline(None)) as tx:
        component = _lock_component(tx, component_id)
        if component["withdrawn_at"] is not None or component["drawn_seq"] != state_seq:
            return
        kept = cast(list[str], component["drawn"])
        if not kept or not page_roots:
            return
        holds = _hold_rows(tx, component_id)
        v2_versions.lock_versions(tx, sorted({*kept, *(version for version, _ in holds)}))
        withdrawals = v2_versions.withdrawals_of(tx, kept)
        if not withdrawals:
            return
        drawn = _reachable_page_holds(tx, kept, page_roots, withdrawals)
        tx.execute(
            "UPDATE datasets.component_hold SET drawn = %s WHERE component_id = %s",
            (drawn, component_id),
        )
        _release_unneeded(tx, component_id, holds)


def release_withdrawn(
    store: DatasetStore, *, component_id: str, state_seq: int, deadline: float | None = None
) -> None:
    """Permanently stop new `hold` rows and release existing ones, including pending attempts,
    the connection borrow ending by `deadline` when one is given."""
    with store.transaction(deadline=deadline) as tx:
        _lock_component(tx, component_id)
        holds = _hold_rows(tx, component_id)
        v2_versions.lock_versions(tx, [version for version, _ in holds])
        _mark_withdrawn(tx, component_id, state_seq=state_seq)
        _release_unneeded(tx, component_id, holds)


def forget_caller(store: DatasetStore, caller_key: str) -> None:
    """Remove a deleted caller's daily counts and stored charge keys."""
    with store.transaction(deadline=bounded_deadline(None)) as tx:
        tx.execute(
            """
            WITH affected AS (
                SELECT intent_key FROM datasets.component_settlement
                WHERE counts ? %s ORDER BY intent_key FOR UPDATE
            )
            UPDATE datasets.component_settlement AS s SET counts = s.counts - %s::text
            FROM affected WHERE s.intent_key = affected.intent_key
            """,
            (caller_key, caller_key),
        )
        tx.execute("DELETE FROM datasets.daily_count WHERE caller_key = %s", (caller_key,))


def _lock_component(tx: Transaction, component_id: str) -> Mapping[str, object]:
    v2_versions.lock_retention(tx)
    tx.execute(
        "INSERT INTO datasets.component_hold (component_id) VALUES (%s) ON CONFLICT DO NOTHING",
        (component_id,),
    )
    row = tx.fetch_one(
        "SELECT * FROM datasets.component_hold WHERE component_id = %s FOR UPDATE",
        (component_id,),
    )
    assert row is not None
    return row


def _lock_settlement(
    tx: Transaction, component_id: str, intent_key: str
) -> Mapping[str, object] | None:
    row = tx.fetch_one(
        "SELECT * FROM datasets.component_settlement WHERE intent_key = %s FOR UPDATE",
        (intent_key,),
    )
    if row is not None and row["component_id"] != component_id:
        raise ValueError(f"intent {intent_key} belongs to another component")
    return row


def _require_active_reservation(tx: Transaction, *, write: Write) -> None:
    component = _lock_component(tx, write.component_id)
    row = _lock_settlement(tx, write.component_id, write.intent_key)
    if component["withdrawn_at"] is not None:
        raise ComponentWithdrawn(write.component_id)
    if row is None or row["state"] != "reserved":
        raise ReservationCancelled(write.intent_key)


def _required_versions(tx: Transaction, write: Write) -> set[str]:
    """The versions a keep cannot go without: every source, and the inputs of each new or cited
    one."""
    strict = set(write.versions).difference(write.saved)
    if write.cite is not None:
        strict.add(write.cite)
    return {*write.versions, *v2_versions.input_closure(tx, sorted(strict))}


def _keep_versions(tx: Transaction, write: Write) -> tuple[list[str], list[str]]:
    """Lock and check the sources of a create or an edit, and return their full chains with the
    versions to hold."""
    versions = v2_versions.input_closure(tx, write.versions)
    v2_versions.lock_input_versions(tx, versions)
    _check_withdrawals(tx, versions)
    _check_sources(tx, sorted(_required_versions(tx, write)))
    return versions, v2_versions.saved_frames(tx, write.versions).holds


def _is_spare_input(
    store: DatasetStore, *, write: Write, version_id: str, deadline: float | None
) -> bool:
    """Whether the write can go without a version that can no longer be copied, as it can without
    an input of a saved source."""
    if write.moving:
        # A guest move starts a new attempt that excludes the version.
        return False
    with store.transaction(deadline=deadline) as tx:
        _require_active_reservation(tx, write=write)
        return version_id not in _required_versions(tx, write)


def _leave_out(
    store: DatasetStore, *, write: Write, version_id: str, deadline: float | None
) -> set[str]:
    """Take `version_id` out of the versions the reservation keeps, and with a source the inputs
    that no other kept source needs. Return the versions left out."""
    with store.transaction(deadline=deadline) as tx:
        _require_active_reservation(tx, write=write)
        row = _lock_settlement(tx, write.component_id, write.intent_key)
        assert row is not None
        before = set(cast(list[str], row["kept_versions"]))
        rest = before - {version_id}
        kept = rest.intersection(
            v2_versions.input_closure(tx, sorted(rest.intersection(write.versions)))
        )
        tx.execute(
            "UPDATE datasets.component_settlement SET kept_versions = %s WHERE intent_key = %s",
            (sorted(kept), write.intent_key),
        )
    return before - kept


def _move_versions(tx: Transaction, write: Write) -> tuple[list[str], list[str]]:
    """Retain readable drawings and inputs when transferring an existing component."""
    if not write.versions:
        return [], []
    v2_versions.lock_input_versions(tx, v2_versions.input_closure(tx, write.versions))
    if write.live_drawn_on is not None:
        _check_withdrawals(tx, v2_versions.input_closure(tx, [write.live_drawn_on]))
    # A withdrawn saved item is unavailable even if its row has yet to
    # be marked. The page can still retain the drawings of its other items.
    frames = v2_versions.saved_frames(tx, write.versions, excluded=write.move_excluded_versions)
    # The settlement records the full ancestry, including what cannot be held.
    return sorted({version for chain in frames.chains.values() for version in chain}), frames.holds


def _check_withdrawals(tx: Transaction, versions: Sequence[str]) -> None:
    if withdrawals := v2_versions.withdrawals_of(tx, versions):
        withdrawal = withdrawals[0]
        raise keeping.VersionWithdrawn(
            withdrawal.version_id, withdrawal.replaced_by, reason=withdrawal.reason
        )


def _check_sources(tx: Transaction, versions: Sequence[str]) -> None:
    _check_withdrawals(tx, versions)
    now = v2_versions.database_now(tx)
    for version in versions:
        row = v2_versions.get_version(tx, version)
        if row is None:
            raise keeping.VersionUnknown(version)
        if row.expires_at is not None and row.expires_at <= now:
            raise keeping.VersionExpired(version, detail=f"it expired at {row.expires_at}")


def _insert_reservation(
    tx: Transaction, write: Write, *, versions: list[str], kept: list[str], cited: list[str]
) -> None:
    now = v2_versions.database_now(tx)
    day = now.astimezone(UTC).date()
    counts: dict[str, dict[str, int]] = {}
    for caller, metered_class, limit in write.counts:
        classes = counts.setdefault(caller, {})
        if metered_class in classes:
            raise ValueError("a daily count can be charged only once per write")
        classes[metered_class] = limit
    tx.execute(
        """
        INSERT INTO datasets.component_settlement
            (intent_key, component_id, state, state_seq, versions, kept_versions,
             cited_versions, withdraw, day, counts)
        VALUES (%s, %s, 'reserved', %s, %s, %s, %s, %s, %s, %s::jsonb)
        """,
        (
            write.intent_key,
            write.component_id,
            write.state_seq,
            versions,
            kept,
            cited,
            write.withdraw,
            day,
            json.dumps(counts),
        ),
    )
    if write.live_dataset_id is not None:
        _record_live_request(tx, write)
    component_counts.charge(tx, write.counts, day=day, now=now)


def _record_live_request(tx: Transaction, write: Write) -> None:
    if not component_live.present(tx):
        raise RuntimeError("live component subscriptions require Datasets migration 1021")
    tx.execute(
        "UPDATE datasets.component_settlement "
        "SET live_dataset_id = %s, live_drawn_on = %s, live_checked_on = %s WHERE intent_key = %s",
        (write.live_dataset_id, write.live_drawn_on, write.live_checked_on, write.intent_key),
    )


def _lock_live_datasets(tx: Transaction, live_dataset: str, version_ids: list[str]) -> None:
    # Publication locks its version rows before the dataset row. Take every dataset
    # row affected by this draw or release in id order before changing subscriptions.
    tx.execute(
        "SELECT dataset_id FROM datasets.v2_dataset WHERE dataset_id = %s OR dataset_id IN ("
        "  SELECT dataset_id FROM datasets.v2_version WHERE id = ANY(%s::text[])"
        ") ORDER BY dataset_id FOR NO KEY UPDATE",
        (live_dataset, version_ids),
    )


def _update_live_subscription(
    tx: Transaction, row: Mapping[str, object], component_id: str
) -> None:
    dataset_id = cast(str | None, row.get("live_dataset_id"))
    if dataset_id is None:
        component_live.remove(tx, component_id)
        return
    drawn_on = cast(str | None, row["live_drawn_on"])
    checked_on = cast(str | None, row["live_checked_on"])
    cursor = component_live.update(
        tx,
        component_id=component_id,
        dataset_id=dataset_id,
        drawn_on=drawn_on,
        checked_on=checked_on,
    )
    dataset = v2_versions.get_dataset(tx, dataset_id)
    latest = dataset.latest_version if dataset else None
    if component_live.scheduling_enabled() and latest and latest not in (drawn_on, checked_on):
        insert_pass_job(
            tx, dataset=dataset_id, version_id=latest, kind="component_pass", rewind_to=cursor - 1
        )


@dataclass(frozen=True, slots=True)
class SlotMoves:
    """The live slots a takedown need not withdraw. The component pass moves the `moving` ones.
    It could move the `unscheduled` ones too, but no pass is scheduled
    (`component_live.scheduling_enabled`), so a takedown withdraws them."""

    moving: frozenset[str] = frozenset()
    unscheduled: frozenset[str] = frozenset()


def moving_components(
    tx: Transaction,
    component_ids: Collection[str],
    *,
    versions: Collection[str],
    job: Literal["add", "plan", "live"],
) -> SlotMoves:
    """Which of the live `component_ids`, drawn on one of the `versions` a takedown withdraws, the
    component pass can move to their dataset's head. The head must stand and be none of
    `versions`, and the pass must not have tried it: neither fallen back on it (`checked_on`) nor
    completed a job for it since the withdrawal. A job that failed did not try every slot, so it
    is queued again.

    `add` adds the pass job of each head, or joins the live one. `plan` answers as `add` would and
    writes nothing, before the withdrawal too. With `live` only a component whose job is live is
    `moving`. No job is added while passes are not scheduled."""
    if not component_ids or not component_live.present(tx):
        return SlotMoves()
    scheduled = component_live.scheduling_enabled()
    rows = tx.fetch_all(
        "SELECT s.component_id, s.pass_id, s.dataset_id, s.drawn_on, "
        "d.latest_version AS head "
        "FROM datasets.component_live_subscription s "
        "JOIN datasets.v2_dataset d ON d.dataset_id = s.dataset_id "
        "WHERE s.component_id = ANY(%s) AND s.drawn_on = ANY(%s) "
        "AND d.latest_version <> ALL(%s) AND s.checked_on IS DISTINCT FROM d.latest_version "
        "ORDER BY s.dataset_id, s.pass_id",
        (list(component_ids), list(versions), list(versions)),
    )
    heads = [cast(str, row["head"]) for row in rows]
    withdrawn_at = {
        withdrawal.version_id: withdrawal.withdrawn_at
        for withdrawal in v2_versions.withdrawals_of(tx, [*heads, *versions])
    }
    movable: set[str] = set()
    added: set[tuple[str, str]] = set()
    for row in rows:
        dataset, head = cast(str, row["dataset_id"]), cast(str, row["head"])
        if head in withdrawn_at:
            continue
        if (dataset, head) not in added:
            # With no withdrawal yet, no job has completed since it.
            found = tx.fetch_one(
                "SELECT count(*) FILTER (WHERE state IN ('pending', 'running')) > 0 AS live, "
                "coalesce(max(updated_at) FILTER (WHERE state = 'done') "
                "> %s::timestamptz, false) AS tried "
                "FROM datasets.operation WHERE dataset = %s AND fingerprint = %s",
                (
                    withdrawn_at.get(cast(str, row["drawn_on"])),
                    dataset,
                    pass_fingerprint(head, kind="component_pass"),
                ),
            )
            assert found is not None
            if not found["live"] and (found["tried"] or (scheduled and job == "live")):
                continue
            if scheduled and job == "add":
                # The first row of a dataset has its lowest cursor, so the job visits them all.
                insert_pass_job(
                    tx,
                    dataset=dataset,
                    version_id=head,
                    kind="component_pass",
                    rewind_to=cast(int, row["pass_id"]) - 1,
                )
                added.add((dataset, head))
        movable.add(cast(str, row["component_id"]))
    found_slots = frozenset(movable)
    return SlotMoves(moving=found_slots) if scheduled else SlotMoves(unscheduled=found_slots)


def awaited_moves(
    tx: Transaction, component_ids: Collection[str], *, versions: Collection[str]
) -> set[str]:
    """Those of the live `component_ids`, drawn on one of the withdrawn `versions`, that the
    component pass can move (`moving_components`) and whose pass job has not failed since the
    withdrawal. The job may not be queued yet: a takedown queues it after it withdraws. Nothing is
    written."""
    moving = moving_components(tx, component_ids, versions=versions, job="plan").moving
    if not moving:
        return set()
    withdrawn_at = {
        each.version_id: each.withdrawn_at
        for each in v2_versions.withdrawals_of(tx, sorted(versions))
    }
    awaited: set[str] = set()
    for row in tx.fetch_all(
        "SELECT s.component_id, s.dataset_id, s.drawn_on, d.latest_version AS head "
        "FROM datasets.component_live_subscription s "
        "JOIN datasets.v2_dataset d ON d.dataset_id = s.dataset_id WHERE s.component_id = ANY(%s)",
        (sorted(moving),),
    ):
        failed = tx.fetch_one(
            "SELECT 1 FROM datasets.operation WHERE dataset = %s AND fingerprint = %s "
            "AND updated_at > %s::timestamptz GROUP BY dataset "
            "HAVING bool_or(state = 'failed') AND NOT bool_or(state IN ('pending', 'running'))",
            (
                row["dataset_id"],
                pass_fingerprint(cast(str, row["head"]), kind="component_pass"),
                withdrawn_at.get(cast(str, row["drawn_on"])),
            ),
        )
        if failed is None:
            awaited.add(cast(str, row["component_id"]))
    return awaited


def waiting_components(tx: Transaction, versions: Collection[str]) -> list[str]:
    """The live components drawn on a version withdrawn before, in a dataset whose head is one of
    the `versions` a takedown withdraws. The component pass cannot move them there any more, so
    they wait for the dataset's next build."""
    if not versions or not component_live.present(tx):
        return []
    rows = tx.fetch_all(
        "SELECT s.component_id, s.drawn_on FROM datasets.component_live_subscription s "
        "JOIN datasets.v2_dataset d ON d.dataset_id = s.dataset_id "
        "WHERE d.latest_version = ANY(%s) AND s.drawn_on <> ALL(%s) ORDER BY s.component_id",
        (list(versions), list(versions)),
    )
    drawn_on = {cast(str, row["drawn_on"]) for row in rows}
    withdrawn = {each.version_id for each in v2_versions.withdrawals_of(tx, sorted(drawn_on))}
    return [cast(str, row["component_id"]) for row in rows if row["drawn_on"] in withdrawn]


def _finish_reservation(
    tx: Transaction,
    component: Mapping[str, object],
    row: Mapping[str, object],
    *,
    outcome: Literal["committed", "lost"],
    page_roots: tuple[str, ...] | None,
    checked: bool,
    release: bool,
) -> tuple[Settlement, int | None]:
    if outcome == "lost":
        recorded = cast(dict[str, dict[str, int]], row["counts"])
        counts = [
            (caller, metered_class, limit)
            for caller, classes in recorded.items()
            for metered_class, limit in classes.items()
        ]
        component_counts.refund(tx, counts, day=cast(date, row["day"]))
        return Settlement("refunded"), None
    component_id = cast(str, row["component_id"])
    seq = cast(int, row["state_seq"])
    if not checked and not row["withdraw"]:
        # The draw is also the draw of this sequence, so `reconcile_page_holds` still finds it.
        # A gap means an earlier write has yet to settle. That write still records its draw, and
        # then moves past this one (`_settled_through`).
        if component["drawn_seq"] == seq - 1:
            tx.execute(
                "UPDATE datasets.component_hold SET drawn_seq = %s WHERE component_id = %s",
                (_settled_through(tx, component_id, seq), component_id),
            )
        if release:
            tx.execute(
                "UPDATE datasets.component_hold SET drawn = '{}' WHERE component_id = %s",
                (component_id,),
            )
        return Settlement("settled"), None

    versions = cast(list[str], row["versions"])
    withdrawals = v2_versions.withdrawals_of(tx, sorted(versions))
    cited = cast(list[str], row["cited_versions"])
    if withdrawals and (page_roots is None or cited or row.get("live_dataset_id")):
        return Settlement("withdrawn", withdrawals[0]), None

    total = permanent_bytes.add(tx, v2_versions.cite(tx, cited)) if cited else None
    if row["withdraw"]:
        _mark_withdrawn(tx, component_id, state_seq=seq)
    elif component["withdrawn_at"] is None and seq > cast(int, component["drawn_seq"]):
        kept = cast(list[str], row["kept_versions"])
        if withdrawals and page_roots is not None and kept:
            kept = _reachable_page_holds(tx, kept, page_roots, withdrawals)
        for version in kept:
            v2_versions.insert_hold(
                tx, version_id=version, holder_kind="component", holder_id=component_id
            )
        tx.execute(
            "UPDATE datasets.component_hold SET drawn_seq = %s, drawn = %s WHERE component_id = %s",
            (_settled_through(tx, component_id, seq), kept, component_id),
        )
        _update_live_subscription(tx, row, component_id)
    return Settlement("settled"), total


def _settled_through(tx: Transaction, component_id: str, seq: int) -> int:
    """The last sequence whose draw is the one `seq` records. A write settled after `seq` while
    the component's draw was still older than `seq` is an unchecked one, which keeps the draw
    before it. The run stops at the first sequence that has yet to settle."""
    later = tx.fetch_all(
        "SELECT state_seq FROM datasets.component_settlement "
        "WHERE component_id = %s AND state = 'settled' AND state_seq > %s ORDER BY state_seq",
        (component_id, seq),
    )
    for row in later:
        if row["state_seq"] != seq + 1:
            break
        seq += 1
    return seq


def _reachable_page_holds(
    tx: Transaction, kept: list[str], page_roots: Sequence[str], withdrawals: Sequence[Withdrawal]
) -> list[str]:
    withdrawn = {withdrawal.version_id for withdrawal in withdrawals}
    surviving = sorted(set(kept).intersection(page_roots).difference(withdrawn))
    reachable = set(v2_versions.input_closure(tx, surviving)) - withdrawn
    return [version for version in kept if version in reachable]


def _mark_withdrawn(tx: Transaction, component_id: str, *, state_seq: int) -> None:
    component_live.remove(tx, component_id)
    tx.execute(
        "UPDATE datasets.component_hold SET withdrawn_at = COALESCE(withdrawn_at, now()), "
        "drawn_seq = GREATEST(drawn_seq, %s), drawn = '{}' WHERE component_id = %s",
        (state_seq, component_id),
    )


def _hold_rows(tx: Transaction, component_id: str) -> list[tuple[str, keeping.Holder]]:
    rows = tx.fetch_all(
        """
        SELECT version_id, holder_kind, holder_id FROM datasets.hold
        WHERE holder_kind = 'component' AND holder_id = %s AND released_at IS NULL
        UNION ALL
        SELECT h.version_id, h.holder_kind, h.holder_id
        FROM datasets.component_settlement s JOIN datasets.hold h
          ON h.holder_kind = 'component_attempt' AND h.holder_id = s.intent_key
        WHERE s.component_id = %s AND h.released_at IS NULL
        ORDER BY version_id, holder_kind, holder_id
        """,
        (component_id, component_id),
    )
    return [
        (
            cast(str, row["version_id"]),
            keeping.Holder(
                cast(v2_versions.HolderKind, row["holder_kind"]), cast(str, row["holder_id"])
            ),
        )
        for row in rows
    ]


def _release_unneeded(
    tx: Transaction, component_id: str, holds: Sequence[tuple[str, keeping.Holder]]
) -> None:
    if not holds:
        return
    component = tx.fetch_one(
        "SELECT drawn, withdrawn_at FROM datasets.component_hold WHERE component_id = %s",
        (component_id,),
    )
    assert component is not None
    drawn: set[str] = set()
    reserved: set[str] = set()
    if component["withdrawn_at"] is None:
        drawn.update(cast(list[str], component["drawn"]))
        reserved.update(
            cast(str, row["intent_key"])
            for row in tx.fetch_all(
                "SELECT intent_key FROM datasets.component_settlement "
                "WHERE component_id = %s AND state = 'reserved'",
                (component_id,),
            )
        )

    released: set[str] = set()
    for version, holder in holds:
        keep = version in drawn if holder.kind == "component" else holder.id in reserved
        if keep:
            continue
        if v2_versions.release_hold(
            tx, version_id=version, holder_kind=holder.kind, holder_id=holder.id
        ):
            released.add(version)
    v2_versions.end_keeps(tx, sorted(released), lifetime=keeping.VERSION_LIFETIME)
