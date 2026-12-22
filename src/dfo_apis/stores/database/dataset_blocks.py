"""Rows of `datasets.dataset_block` (`1027_v2_dataset_block.sql`): the block a takedown puts on
the dataset of each version it withdraws, so no later build publishes the withdrawn figures
under another `cv_`.

A takedown writes one row per version it withdraws, in the transaction that writes the
withdrawal (`set_blocks`), with the retention lock held exclusive. A dataset is blocked while
one of its rows is not lifted. Only `lift` lifts one, and nothing deletes one, so a block
outlives the dataset, the version and their definitions.

`refusing_block` is the rule for builds. It reads every dataset the build's definition is
derived from, so a dataset is refused while one below it is blocked. Every function here takes
the ids that `datasets.id_map` and `datasets.spec_alias` bind to one another, in either direction,
as one dataset. `import_block` is the rule for an import of an old frame, which a lifted block
refuses too. `blocked_datasets` reads the block of many datasets at once and follows no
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


# The other ids of the dataset `{of}`: the one the id map moved it to or from, and those
# `spec_alias` binds it to, since a posted id and its canonical one build the same rows.
_OTHER_IDS = """
    SELECT m.old_id FROM datasets.id_map m WHERE m.new_id = {of}
    UNION ALL SELECT m.new_id FROM datasets.id_map m WHERE m.old_id = {of}
    UNION ALL SELECT a.served_spec_id FROM datasets.spec_alias a WHERE a.posted_spec_id = {of}
    UNION ALL SELECT a.posted_spec_id FROM datasets.spec_alias a WHERE a.served_spec_id = {of}
"""


def blocked_datasets(tx: Transaction, dataset_ids: Sequence[str]) -> frozenset[str]:
    """Those of `dataset_ids` that are blocked, in one statement by index. A dataset is blocked
    under each of its ids (`_OTHER_IDS`) while one of them is."""
    if not dataset_ids:
        return frozenset()
    rows = tx.fetch_all(
        "WITH RECURSIVE own(named, dataset_id) AS ("
        "SELECT id, id FROM unnest(%s::text[]) AS given(id) "
        "UNION SELECT own.named, other.id FROM own CROSS JOIN LATERAL "
        f"({_OTHER_IDS.format(of='own.dataset_id')}) AS other(id)) "
        "SELECT DISTINCT own.named FROM own "
        "JOIN datasets.dataset_block b ON b.dataset_id = own.dataset_id "
        "WHERE b.lifted_at IS NULL",
        (sorted(set(dataset_ids)),),
    )
    return frozenset(cast(str, row["named"]) for row in rows)


# The dataset, every dataset its stored definition is derived from, through others too, and
# every other id of each one.
_TREE = f"""
    WITH RECURSIVE tree(dataset_id) AS (
        SELECT %s::text
        UNION
        SELECT below.dataset_id FROM tree CROSS JOIN LATERAL (
            SELECT CASE jsonb_typeof(i.value) WHEN 'string' THEN i.value #>> '{{}}'
                   ELSE i.value ->> 'dataset' END AS dataset_id
            FROM datasets.spec_definition s
            CROSS JOIN LATERAL jsonb_each(
                CASE jsonb_typeof(s.definition -> 'identity' -> 'inputs')
                WHEN 'object' THEN s.definition -> 'identity' -> 'inputs' END
            ) AS i(name, value)
            WHERE s.spec_id = tree.dataset_id
            UNION ALL {_OTHER_IDS.format(of="tree.dataset_id")}
        ) AS below
        WHERE below.dataset_id IS NOT NULL
    )
    SELECT {", ".join(f"b.{name}" for name in _COLUMNS.split(", "))}
    FROM tree JOIN datasets.dataset_block b ON b.dataset_id = tree.dataset_id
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
        f"{_TREE} WHERE b.lifted_at IS NULL OR b.lifted_at >= %s::timestamptz "
        "ORDER BY b.dataset_id <> %s, b.set_at DESC, b.dataset_id, b.version_id LIMIT 1",
        (dataset_id, read_at, dataset_id),
    )
    return None if row is None else _block(row)


def import_block(tx: Transaction, dataset_id: str) -> DatasetBlock | None:
    """The block that refuses an import of an old frame into `dataset_id`, `None` when the dataset
    and those it is derived from have none: one that stands, else a lifted one, the dataset's own
    and the newest first. An import reads no source, so a corrected source says nothing of the
    frame's values and a lift does not admit them."""
    row = tx.fetch_one(
        f"{_TREE} ORDER BY b.lifted_at IS NOT NULL, b.dataset_id <> %s, b.set_at DESC, "
        "b.dataset_id, b.version_id LIMIT 1",
        (dataset_id, dataset_id),
    )
    return None if row is None else _block(row)


# The dataset's rows under every one of its ids.
_OWN = (
    "dataset_id IN (WITH RECURSIVE own(dataset_id) AS (SELECT %s::text UNION "
    "SELECT other.id FROM own CROSS JOIN LATERAL "
    f"({_OTHER_IDS.format(of='own.dataset_id')}) AS other(id)) SELECT dataset_id FROM own)"
)


def blocks_of(tx: Transaction, dataset_id: str) -> list[DatasetBlock]:
    """Every block of the dataset, lifted ones included, oldest first."""
    rows = tx.fetch_all(
        f"SELECT {_COLUMNS} FROM datasets.dataset_block WHERE {_OWN} ORDER BY set_at, version_id",
        (dataset_id,),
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
    own = tx.fetch_all(returning.format(_OWN), (lifted_by, reason, dataset_id))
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
    "import_block",
    "lift",
    "refusing_block",
    "set_blocks",
    "would_block",
]
