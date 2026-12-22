"""Rows of `datasets.dataset_block` (`1027_v2_dataset_block.sql`): the block a takedown puts on
the dataset of each version it withdraws, so no later build publishes the withdrawn figures
under another `cv_`.

A takedown writes one row per version it withdraws, in the transaction that writes the
withdrawal (`set_blocks`), with the retention lock held exclusive. A dataset is blocked while
one of its rows is not lifted. Only `lift` lifts one, and nothing deletes one, so a block
outlives the dataset, the version and their definitions.

`refusing_block` is the rule for builds. It reads every dataset the build's definition is
derived from, so a dataset is refused while one below it is blocked, and both ids of a dataset
the id map moved. `blocked_datasets` reads the block of many datasets at once and follows no
input: a takedown blocks the datasets of the derived versions it withdraws in rows of their own.

Every function runs inside a caller's `Transaction`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal, cast

from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.store import Transaction

type BlockReason = Literal["version_withdrawn", "version_replaced"]

SOURCE_CORRECTED = "the source was corrected before the takedown"
"""The `lift_reason` of a row a takedown writes lifted (`admin takedown --source-corrected`)."""


@dataclass(frozen=True)
class DatasetBlock:
    """The block the takedown of `version_id` put on `dataset_id`, and when it was lifted.
    `reason_code` is the code a read of the version answers. A build the block refuses answers
    `version_withdrawn` whichever it is, since `version_replaced` from a build says that the
    source dropped a period."""

    dataset_id: str
    version_id: str
    reason_code: BlockReason
    set_by: str
    set_at: datetime
    lifted_at: datetime | None = None
    lifted_by: str | None = None
    lift_reason: str | None = None


_COLUMNS = "dataset_id, version_id, reason_code, set_by, set_at, lifted_at, lifted_by, lift_reason"


def _block(row: Mapping[str, object]) -> DatasetBlock:
    return DatasetBlock(**cast("dict[str, Any]", dict(row)))


def set_blocks(
    tx: Transaction, version_ids: Sequence[str], *, set_by: str, source_corrected: bool = False
) -> list[DatasetBlock]:
    """Block the dataset of each of `version_ids`, all withdrawn, and return the blocks of all
    of them, by dataset and version. A version blocked before keeps its row, lifted or not, so a
    repeated takedown sets no lifted block again. A version with no row, and no block from
    before, names no dataset, so it is missing from the answer. With `source_corrected` a new
    row is written lifted: it refuses only the builds that began before it."""
    if not version_ids:
        return []
    named = sorted(set(version_ids))
    lifted_by, lift_reason = (set_by, SOURCE_CORRECTED) if source_corrected else (None, None)
    tx.execute(
        "INSERT INTO datasets.dataset_block "
        "(dataset_id, version_id, reason_code, set_by, lifted_at, lifted_by, lift_reason) "
        "SELECT v.dataset_id, v.id, CASE WHEN w.replaced_by IS NULL THEN 'version_withdrawn' "
        "ELSE 'version_replaced' END, %s, CASE WHEN %s::boolean THEN now() END, %s, %s "
        "FROM datasets.v2_version v JOIN datasets.withdrawal w ON w.version_id = v.id "
        "WHERE v.id = ANY(%s) ORDER BY v.dataset_id, v.id "
        "ON CONFLICT (dataset_id, version_id) DO NOTHING",
        (set_by, source_corrected, lifted_by, lift_reason, named),
    )
    rows = tx.fetch_all(
        f"SELECT {_COLUMNS} FROM datasets.dataset_block WHERE version_id = ANY(%s) "
        "ORDER BY dataset_id, version_id",
        (named,),
    )
    return [_block(row) for row in rows]


def would_block(tx: Transaction, version_ids: Sequence[str]) -> list[str]:
    """The datasets `set_blocks` would write a row for if `version_ids` were withdrawn now."""
    rows = tx.fetch_all(
        "SELECT DISTINCT v.dataset_id FROM datasets.v2_version v WHERE v.id = ANY(%s) "
        "AND NOT EXISTS (SELECT 1 FROM datasets.dataset_block b "
        "WHERE b.dataset_id = v.dataset_id AND b.version_id = v.id) ORDER BY v.dataset_id",
        (list(version_ids),),
    )
    return [cast(str, row["dataset_id"]) for row in rows]


def blocked_datasets(tx: Transaction, dataset_ids: Sequence[str]) -> frozenset[str]:
    """Those of `dataset_ids` that are blocked, in one statement by primary key. A dataset the id
    map moved is blocked under its new id while its old id is."""
    if not dataset_ids:
        return frozenset()
    rows = tx.fetch_all(
        "WITH named AS (SELECT unnest(%s::text[]) AS id) "
        "SELECT b.dataset_id FROM named JOIN datasets.dataset_block b ON b.dataset_id = named.id "
        "WHERE b.lifted_at IS NULL "
        "UNION SELECT m.new_id FROM named JOIN datasets.id_map m ON m.new_id = named.id "
        "JOIN datasets.dataset_block b ON b.dataset_id = m.old_id WHERE b.lifted_at IS NULL",
        (sorted(set(dataset_ids)),),
    )
    return frozenset(cast(str, row["dataset_id"]) for row in rows)


# The dataset, every dataset its stored definition is derived from, through others too, and
# the other id of each one the id map moved.
_TREE = """
    WITH RECURSIVE tree(dataset_id) AS (
        SELECT %s::text
        UNION
        SELECT below.dataset_id FROM tree CROSS JOIN LATERAL (
            SELECT CASE jsonb_typeof(i.value) WHEN 'string' THEN i.value #>> '{}'
                   ELSE i.value ->> 'dataset' END AS dataset_id
            FROM datasets.spec_definition s
            CROSS JOIN LATERAL jsonb_each(
                CASE jsonb_typeof(s.definition -> 'identity' -> 'inputs')
                WHEN 'object' THEN s.definition -> 'identity' -> 'inputs' END
            ) AS i(name, value)
            WHERE s.spec_id = tree.dataset_id
            UNION ALL
            SELECT m.old_id FROM datasets.id_map m WHERE m.new_id = tree.dataset_id
            UNION ALL
            SELECT m.new_id FROM datasets.id_map m WHERE m.old_id = tree.dataset_id
        ) AS below
        WHERE below.dataset_id IS NOT NULL
    )
"""


def refusing_block(
    tx: Transaction, dataset_id: str, *, read_at: datetime | None = None
) -> DatasetBlock | None:
    """The block that refuses a build of `dataset_id`, `None` when none does: the newest one not
    lifted on the dataset, else on one it is derived from. For a build that began reading at
    `read_at`, a block lifted at or after that moment refuses it too, since the build may have
    read the source before its correction. A publication calls it under the retention lock
    (`v2_versions.lock_retention`)."""
    row = tx.fetch_one(
        f"{_TREE} SELECT {', '.join(f'b.{name}' for name in _COLUMNS.split(', '))} "
        "FROM tree JOIN datasets.dataset_block b ON b.dataset_id = tree.dataset_id "
        "WHERE b.lifted_at IS NULL OR b.lifted_at >= %s::timestamptz "
        "ORDER BY b.dataset_id <> %s, b.set_at DESC, b.dataset_id, b.version_id LIMIT 1",
        (dataset_id, read_at, dataset_id),
    )
    return None if row is None else _block(row)


# The dataset's rows under both ids of an id map move.
_OWN = (
    "dataset_id IN (SELECT %s::text UNION SELECT old_id FROM datasets.id_map WHERE new_id = %s "
    "UNION SELECT new_id FROM datasets.id_map WHERE old_id = %s)"
)


def blocks_of(tx: Transaction, dataset_id: str) -> list[DatasetBlock]:
    """Every block of the dataset, lifted ones included, oldest first."""
    rows = tx.fetch_all(
        f"SELECT {_COLUMNS} FROM datasets.dataset_block WHERE {_OWN} ORDER BY set_at, version_id",
        (dataset_id,) * 3,
    )
    return [_block(row) for row in rows]


def lift(
    tx: Transaction, dataset_id: str, *, lifted_by: str, reason: str
) -> tuple[list[DatasetBlock], list[DatasetBlock]]:
    """Lift every block of the dataset, and every block a derived dataset got from the takedown
    of one of its versions (`Withdrawal.inherited_from`). Return the dataset's own lifted blocks
    and the derived ones, each oldest first."""
    returning = (
        f"UPDATE datasets.dataset_block SET lifted_at = clock_timestamp(), lifted_by = %s, "
        f"lift_reason = %s WHERE lifted_at IS NULL AND {{}} RETURNING {_COLUMNS}"
    )
    own = tx.fetch_all(returning.format(_OWN), (lifted_by, reason, *(dataset_id,) * 3))
    derived = tx.fetch_all(
        returning.format(
            "version_id IN (SELECT version_id FROM datasets.withdrawal WHERE withdrawn_by = ANY(%s))"
        ),
        (
            lifted_by,
            reason,
            [f"{v2_versions.LINEAGE_PREFIX}{row['version_id']}" for row in own],
        ),
    )

    def ordered(rows: Sequence[Mapping[str, object]]) -> list[DatasetBlock]:
        return sorted(
            (_block(row) for row in rows), key=lambda b: (b.set_at, b.dataset_id, b.version_id)
        )

    return ordered(own), ordered(derived)


__all__ = [
    "SOURCE_CORRECTED",
    "BlockReason",
    "DatasetBlock",
    "blocked_datasets",
    "blocks_of",
    "lift",
    "refusing_block",
    "set_blocks",
    "would_block",
]
