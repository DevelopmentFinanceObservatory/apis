"""The `hold` rows by which a live share slot keeps its v2 versions, read for the slot pass.

A live share slot over a v2 frame keeps the version it draws through one `datasets.hold` row of
kind `share`, whose holder id is the share id and the slot number (`slot_holder`). A slot has two
live `hold` rows only while a switch runs, or after one stopped part way.

Every writer of a slot's `hold` rows or check takes the slot's lock first (`lock_slot`): a
transaction advisory lock keyed on the holder id, taken in a dataset store transaction the writer
keeps open across its steps. A process that dies frees it with its connection.

`DFO_V2_LIVE_SLOT_PASS` (`live_slot_pass_enabled`, default off, read on each call) turns the slot
pass on, and counts as off unless `DFO_V2_KEEPING` is on (`v2_serving.keeping_enabled`). With it on,
a slot over a v2 frame (`slot_pass_keeps`) serves its stored check, and the pass moves it. With it
off, a pass job finishes without moving any slot, share writes place no `hold` row, and
`datasets-maintenance reconcile-slot-holds` ends every slot's `hold` rows.

The reads here are SQL alone: the `hold` rows a pass visits in id order (`pass_batch`), a
holder's live `hold` rows (`holder_holds`), the holders a stopped switch left two or more
(`holders_to_repair`), every holder with a live `hold` row (`share_holders`), and the datasets
those rows keep versions of (`held_datasets`).

A snapshot share of a v2 answer keeps every version its parts name through a `hold` row of kind
`pin` whose holder id is `share:` and the share id (`answer_holder`). `answer_holds` reads those
rows, for `reconcile-slot-holds` to end the ones whose share is gone.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from datetime import datetime, timedelta
from typing import NamedTuple, cast

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from dfo_apis.datasets.runtime.v2_serving import keeping_enabled
from dfo_apis.datasets.serving.builds.keeping import (
    VERSION_LIFETIME,
    Holder,
    is_v2_version,
)
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_data_tools.platform.runtime.flags import lenient_bool
from dfo_data_tools.platform.telemetry.job_output import key_digest

# The `hold` rows one batch of a pass reads.
PASS_BATCH = 100

# The start of the holder id of a snapshot answer share's keeps (`answer_holder`).
_ANSWER_HOLDER_PREFIX = "share:"


class ShareHold(NamedTuple):
    """A live `hold` row of kind `share`: its id, holder, version, the version's dataset, and
    when it was placed."""

    hold_id: int
    holder_id: str
    version_id: str
    dataset_id: str
    created_at: datetime


class _SlotPassSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DFO_")

    v2_live_slot_pass: bool = False

    @field_validator("v2_live_slot_pass", mode="before")
    @classmethod
    def _parse_flag(cls, value: object) -> object:
        return lenient_bool(truthy=frozenset({"1", "true"}), strip=True)(value)


def live_slot_pass_enabled() -> bool:
    """Whether `DFO_V2_LIVE_SLOT_PASS` and `DFO_V2_KEEPING` are both on, read on each call.
    Only `1` and `true` turn either on."""
    return _SlotPassSettings().v2_live_slot_pass and keeping_enabled()


def slot_pass_keeps(store: DatasetStore, *, dataset_id: str, version_id: str) -> bool:
    """Whether the slot pass keeps a live slot over the frame `version_id` of `dataset_id`:
    the setting is on (`live_slot_pass_enabled`) and the frame is a v2 version of the dataset,
    read by key. With the setting off this reads nothing, and with it on a v1 frame costs one
    read."""
    return live_slot_pass_enabled() and is_v2_version(
        store, dataset_id=dataset_id, version_id=version_id
    )


def slot_holder(share_id: str, slot: int) -> Holder:
    """The holder that keeps the versions slot `slot` of share `share_id` draws."""
    return Holder(kind="share", id=f"{share_id}:{slot}")


def holder_slot(holder_id: str) -> tuple[str, int] | None:
    """The share id and slot a `share` holder id names, or `None` for one `slot_holder` does
    not give."""
    share_id, _, slot = holder_id.rpartition(":")
    if not share_id or not slot.isdigit():
        return None
    return share_id, int(slot)


def slot_digest(holder_id: str) -> str:
    """How a log line names the `share` holder `holder_id`: the digest of its share's id and
    the slot, as `DIGEST slot N`, or a digest alone for an id that names no slot."""
    named = holder_slot(holder_id)
    if named is None:
        return key_digest("share", holder_id)
    share_id, slot = named
    return f"{key_digest('share', share_id)} slot {slot}"


def answer_holder(share_id: str) -> Holder:
    """The holder that keeps the versions a snapshot of a v2 answer, share `share_id`, names.
    Its kind is `pin`, which the slot pass does not settle, so the keep lasts as a pin's
    does."""
    return Holder(kind="pin", id=f"{_ANSWER_HOLDER_PREFIX}{share_id}")


def answer_holds(tx: Transaction, *, older_than: timedelta) -> list[tuple[str, str]]:
    """The share id and version of every live `hold` row an `answer_holder` placed more than
    `older_than` ago, in share id then version order."""
    rows = tx.fetch_all(
        "SELECT holder_id, version_id FROM datasets.hold "
        "WHERE holder_kind = 'pin' AND starts_with(holder_id, %s) AND released_at IS NULL "
        "AND created_at <= now() - make_interval(secs => %s) ORDER BY holder_id, version_id",
        (_ANSWER_HOLDER_PREFIX, older_than.total_seconds()),
    )
    return [
        (
            cast(str, row["holder_id"]).removeprefix(_ANSWER_HOLDER_PREFIX),
            cast(str, row["version_id"]),
        )
        for row in rows
    ]


def lock_slot(tx: Transaction, holder_id: str) -> None:
    """Take the slot's lock until `tx` ends."""
    tx.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", ("slot:" + holder_id,))


_SHARE_HOLDS = (
    "SELECT h.id, h.holder_id, h.version_id, v.dataset_id, h.created_at "
    "FROM datasets.hold h JOIN datasets.v2_version v ON v.id = h.version_id "
    "WHERE h.holder_kind = 'share' AND h.released_at IS NULL"
)


def _hold(values: Mapping[str, object]) -> ShareHold:
    return ShareHold(
        hold_id=cast(int, values["id"]),
        holder_id=cast(str, values["holder_id"]),
        version_id=cast(str, values["version_id"]),
        dataset_id=cast(str, values["dataset_id"]),
        created_at=cast(datetime, values["created_at"]),
    )


def pass_batch(
    tx: Transaction, *, dataset_id: str, target: str, after: int, limit: int = PASS_BATCH
) -> list[ShareHold]:
    """Up to `limit` live `hold` rows of kind `share` on a version of `dataset_id` other than
    `target`, with an id above `after`, in id order."""
    rows = tx.fetch_all(
        f"{_SHARE_HOLDS} AND v.dataset_id = %s AND h.version_id <> %s AND h.id > %s "
        "ORDER BY h.id LIMIT %s",
        (dataset_id, target, after, limit),
    )
    return [_hold(row) for row in rows]


def holder_holds(tx: Transaction, holder_id: str) -> list[ShareHold]:
    """The live `hold` rows of `holder_id`, in id order."""
    rows = tx.fetch_all(f"{_SHARE_HOLDS} AND h.holder_id = %s ORDER BY h.id", (holder_id,))
    return [_hold(row) for row in rows]


def release_share_slots(
    store: DatasetStore, *, share_id: str, max_slots: int, deadline: float | None = None
) -> None:
    """Release every slot's `hold` row after the share's deletion has committed, the
    connection borrow ending by `deadline` when one is given."""
    with store.transaction(deadline=deadline) as tx:
        # Fence a pass or replace even if it has not yet written its slot's `hold` row.
        for slot in range(1, max_slots + 1):
            lock_slot(tx, slot_holder(share_id, slot).id)
        holds = tx.fetch_all(
            f"{_SHARE_HOLDS} AND starts_with(h.holder_id, %s) ORDER BY h.version_id, h.id",
            (share_id + ":",),
        )
        versions = sorted({cast(str, hold["version_id"]) for hold in holds})
        v2_versions.lock_versions(tx, versions)
        for hold in holds:
            v2_versions.release_hold(
                tx,
                version_id=cast(str, hold["version_id"]),
                holder_kind="share",
                holder_id=cast(str, hold["holder_id"]),
            )
        v2_versions.end_keeps(tx, versions, lifetime=VERSION_LIFETIME)


def holders_to_repair(tx: Transaction, *, older_than: timedelta, limit: int) -> list[str]:
    """Up to `limit` holders with more than one live `hold` row of kind `share` on one
    dataset, the oldest placed more than `older_than` ago, where the dataset has no live pass
    job."""
    rows = tx.fetch_all(
        "SELECT h.holder_id FROM datasets.hold h "
        "JOIN datasets.v2_version v ON v.id = h.version_id "
        "WHERE h.holder_kind = 'share' AND h.released_at IS NULL "
        "AND NOT EXISTS (SELECT 1 FROM datasets.operation o WHERE o.kind = 'pass' "
        "AND o.dataset = v.dataset_id AND o.state IN ('pending', 'running')) "
        "GROUP BY h.holder_id, v.dataset_id "
        "HAVING count(*) > 1 AND min(h.created_at) <= now() - make_interval(secs => %s) "
        "ORDER BY h.holder_id LIMIT %s",
        (older_than.total_seconds(), limit),
    )
    return [cast(str, row["holder_id"]) for row in rows]


def share_holders(tx: Transaction, *, after: str, limit: int) -> list[str]:
    """Up to `limit` holders with a live `hold` row of kind `share`, in id order after
    `after`."""
    rows = tx.fetch_all(
        "SELECT DISTINCT holder_id FROM datasets.hold WHERE holder_kind = 'share' "
        "AND released_at IS NULL AND holder_id > %s ORDER BY holder_id LIMIT %s",
        (after, limit),
    )
    return [cast(str, row["holder_id"]) for row in rows]


def held_datasets(tx: Transaction) -> list[str]:
    """The datasets with a version that has a live `hold` row of kind `share`, in id
    order."""
    rows = tx.fetch_all(
        "SELECT DISTINCT v.dataset_id FROM datasets.hold h "
        "JOIN datasets.v2_version v ON v.id = h.version_id "
        "WHERE h.holder_kind = 'share' AND h.released_at IS NULL ORDER BY v.dataset_id"
    )
    return [cast(str, row["dataset_id"]) for row in rows]


def live_shares(tx: Transaction, dataset_ids: Collection[str]) -> dict[str, set[str]]:
    """The ids of the shares with a live `hold` row of kind `share` on a version of each of
    `dataset_ids` that has any."""
    rows = tx.fetch_all(
        "SELECT DISTINCT v.dataset_id, h.holder_id FROM datasets.hold h "
        "JOIN datasets.v2_version v ON v.id = h.version_id "
        "WHERE h.holder_kind = 'share' AND h.released_at IS NULL AND v.dataset_id = ANY(%s)",
        (sorted(dataset_ids),),
    )
    shares: dict[str, set[str]] = {}
    for row in rows:
        holder_id = cast(str, row["holder_id"])
        slot = holder_slot(holder_id)
        shares.setdefault(cast(str, row["dataset_id"]), set()).add(
            holder_id if slot is None else slot[0]
        )
    return shares


__all__ = [
    "PASS_BATCH",
    "ShareHold",
    "answer_holder",
    "answer_holds",
    "held_datasets",
    "holder_holds",
    "holder_slot",
    "holders_to_repair",
    "live_shares",
    "live_slot_pass_enabled",
    "lock_slot",
    "pass_batch",
    "share_holders",
    "slot_holder",
    "slot_pass_keeps",
]
