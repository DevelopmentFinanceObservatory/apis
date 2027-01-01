"""The block a takedown puts on the dataset of each version it withdraws.

It stops a later build publishing the withdrawn figures under another `cv_`. A row is keyed by
dataset and version, since two v1 datasets can share a `cv_`. Only `lift` lifts one and nothing
deletes one, so a block outlives its dataset. Ids that `id_map` and `spec_alias` bind count as one
dataset. Every function runs inside a caller's `Transaction`.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal, cast

from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.api_heads import OTHER_IDS
from dfo_apis.stores.database.store import Transaction

type BlockReason = Literal["version_withdrawn", "version_replaced"]

SOURCE_CORRECTED = "the source was corrected before the takedown"


@dataclass(frozen=True)
class DatasetBlock:
    """A build the block refuses always answers `version_withdrawn`, since `version_replaced` from a
    build says the source dropped a period.
    """

    dataset_id: str
    version_id: str
    reason_code: BlockReason
    set_by: str
    set_at: datetime
    lifted_at: datetime | None = None
    lifted_by: str | None = None
    lift_reason: str | None = None


type NamesOf = Callable[[Mapping[str, object]], frozenset[str]]


def _no_names(_trace: Mapping[str, object]) -> frozenset[str]:
    return frozenset()


@dataclass(frozen=True)
class DatasetIds:
    """The ids of one dataset; a block on any covers all.

    `own` includes ids no row binds. `uncovered` has each v1 id whose definition cannot be imported.
    `names` gives the content names that a dataset of the same content shares.
    """

    own: frozenset[str]
    imported: frozenset[str] = frozenset()
    uncovered: Mapping[str, str] = field(default_factory=dict)
    names: NamesOf = _no_names


_COLUMNS = "dataset_id, version_id, reason_code, set_by, set_at, lifted_at, lifted_by, lift_reason"


_NAMED = "unnest(%s::text[], %s::text[]) AS n(dataset_id, version_id)"


def _block(row: Mapping[str, object]) -> DatasetBlock:
    return DatasetBlock(**cast("dict[str, Any]", dict(row)))


def v2_pairs(tx: Transaction, version_ids: Sequence[str]) -> list[tuple[str, str]]:
    """The (dataset, version) pair of each v2 version, from its row, else from an earlier block,
    since the daily delete can remove the row. A version with neither is left out.
    """
    rows = tx.fetch_all(
        "SELECT dataset_id, id AS version_id FROM datasets.v2_version WHERE id = ANY(%s) "
        "UNION SELECT b.dataset_id, b.version_id FROM datasets.dataset_block b "
        "JOIN datasets.withdrawal w ON w.version_id = b.version_id WHERE b.version_id = ANY(%s) "
        "ORDER BY dataset_id, version_id",
        (list(version_ids),) * 2,
    )
    return [(cast(str, row["dataset_id"]), cast(str, row["version_id"])) for row in rows]


def _columns(versions: Iterable[tuple[str, str]]) -> tuple[list[str], list[str]]:
    named = sorted(set(versions))
    return [dataset_id for dataset_id, _ in named], [version_id for _, version_id in named]


def set_blocks(
    tx: Transaction,
    versions: Iterable[tuple[str, str]],
    *,
    set_by: str,
    source_corrected: bool = False,
    closed_now: Collection[str] = (),
    names: Mapping[str, Collection[str]],
) -> list[DatasetBlock]:
    """Block the dataset of each pair, after the caller wrote the withdrawals and revocations.

    A repeated takedown does not reset a lifted block unless this run closed its version. With
    `source_corrected` the row is written lifted at statement time, so call once the locks are held.
    `names` is stored because a definition can go before the block.
    """
    datasets, version_ids = _columns(versions)
    if not datasets:
        return []
    lifted_by, lift_reason = (set_by, SOURCE_CORRECTED) if source_corrected else (None, None)
    tx.execute(
        "INSERT INTO datasets.dataset_block "
        "(dataset_id, version_id, reason_code, set_by, lifted_at, lifted_by, lift_reason, "
        "content_names) "
        "SELECT n.dataset_id, n.version_id, CASE WHEN w.replaced_by IS NULL "
        "THEN 'version_withdrawn' ELSE 'version_replaced' END, "
        "%s, CASE WHEN %s::boolean THEN clock_timestamp() END, %s, %s, "
        "ARRAY(SELECT jsonb_array_elements_text(%s::jsonb -> n.dataset_id)) "
        f"FROM {_NAMED} "
        "LEFT JOIN datasets.withdrawal w ON w.version_id = n.version_id "
        "WHERE w.version_id IS NOT NULL OR EXISTS (SELECT 1 FROM datasets.version_revocation r "
        "WHERE r.content_version = n.version_id) "
        "ORDER BY n.dataset_id, n.version_id "
        "ON CONFLICT (dataset_id, version_id) DO UPDATE SET reason_code = excluded.reason_code, "
        "set_by = excluded.set_by, set_at = excluded.set_at, lifted_at = excluded.lifted_at, "
        "lifted_by = excluded.lifted_by, lift_reason = excluded.lift_reason, "
        "content_names = excluded.content_names "
        "WHERE dataset_block.lifted_at IS NOT NULL AND dataset_block.version_id = ANY(%s)",
        (
            set_by,
            source_corrected,
            lifted_by,
            lift_reason,
            json.dumps({each: sorted(names.get(each, ())) for each in set(datasets)}),
            datasets,
            version_ids,
            sorted(closed_now),
        ),
    )
    rows = tx.fetch_all(
        f"SELECT {_COLUMNS} FROM datasets.dataset_block JOIN {_NAMED} "
        "USING (dataset_id, version_id) ORDER BY dataset_id, version_id",
        (datasets, version_ids),
    )
    return [_block(row) for row in rows]


def add_names(
    tx: Transaction, versions: Iterable[tuple[str, str]], names: Mapping[str, Collection[str]]
) -> list[str]:
    """Add missing `names` to blocks; a takedown that could not read the graph release stored none."""
    datasets, version_ids = _columns(versions)
    rows = tx.fetch_all(
        "UPDATE datasets.dataset_block b SET content_names = ARRAY("
        "SELECT unnest(b.content_names) UNION SELECT unnest(given.names) ORDER BY 1) "
        "FROM (SELECT n.dataset_id, n.version_id, "
        "ARRAY(SELECT jsonb_array_elements_text(%s::jsonb -> n.dataset_id)) AS names "
        f"FROM {_NAMED}) given "
        "WHERE b.dataset_id = given.dataset_id AND b.version_id = given.version_id "
        "AND NOT given.names <@ COALESCE(b.content_names, ARRAY[]::text[]) "
        "RETURNING b.dataset_id",
        (
            json.dumps({each: sorted(names.get(each, ())) for each in set(datasets)}),
            datasets,
            version_ids,
        ),
    )
    return sorted({cast(str, row["dataset_id"]) for row in rows})


_EACH_ID = (
    "own(named, dataset_id) AS (SELECT id, id FROM unnest(%s::text[]) AS given(id) "
    "UNION SELECT own.named, other.id FROM own CROSS JOIN LATERAL "
    f"({OTHER_IDS.format(of='own.dataset_id')}) AS other(id))"
)


def ids_of(tx: Transaction, dataset_ids: Collection[str]) -> dict[str, set[str]]:
    found: dict[str, set[str]] = {each: {each} for each in dataset_ids}
    if found:
        for row in tx.fetch_all(
            f"WITH RECURSIVE {_EACH_ID} SELECT named, dataset_id FROM own", (sorted(found),)
        ):
            found[cast(str, row["named"])].add(cast(str, row["dataset_id"]))
    return found


def blocked_datasets(tx: Transaction, dataset_ids: Sequence[str]) -> frozenset[str]:
    if not dataset_ids:
        return frozenset()
    rows = tx.fetch_all(
        f"WITH RECURSIVE {_EACH_ID} SELECT DISTINCT own.named FROM own "
        "JOIN datasets.dataset_block b ON b.dataset_id = own.dataset_id "
        "WHERE b.lifted_at IS NULL",
        (sorted(set(dataset_ids)),),
    )
    return frozenset(cast(str, row["named"]) for row in rows)


_TREE = f"""
    WITH RECURSIVE tree(named, dataset_id) AS (
        SELECT id, id FROM unnest(%s::text[]) AS given(id)
        UNION
        SELECT tree.named, below.dataset_id FROM tree CROSS JOIN LATERAL (
            SELECT CASE jsonb_typeof(i.value) WHEN 'string' THEN i.value #>> '{{}}'
                   ELSE i.value ->> 'dataset' END AS dataset_id
            FROM datasets.spec_definition s
            CROSS JOIN LATERAL jsonb_each(
                CASE jsonb_typeof(s.definition -> 'identity' -> 'inputs')
                WHEN 'object' THEN s.definition -> 'identity' -> 'inputs' END
            ) AS i(name, value)
            WHERE s.spec_id = tree.dataset_id
            UNION ALL {OTHER_IDS.format(of="tree.dataset_id")}
        ) AS below
        WHERE below.dataset_id IS NOT NULL
    )
"""
_TREE_BLOCKS = f"""{_TREE}
    SELECT {", ".join(f"b.{name}" for name in _COLUMNS.split(", "))}
    FROM (SELECT DISTINCT dataset_id FROM tree) AS tree
    JOIN datasets.dataset_block b ON b.dataset_id = tree.dataset_id
"""


def refusing_block(
    tx: Transaction,
    dataset_id: str,
    *,
    read_at: datetime | None = None,
    also: Collection[str] = (),
) -> DatasetBlock | None:
    """The newest standing block on the dataset or anything it derives from, or None.

    With `read_at`, a block lifted since then refuses too, as the build may have read the source
    before its correction. A publication calls this under the retention lock.
    """
    row = tx.fetch_one(
        f"{_TREE_BLOCKS} WHERE b.lifted_at IS NULL OR b.lifted_at >= %s::timestamptz "
        "ORDER BY b.dataset_id <> %s, b.set_at DESC, b.dataset_id, b.version_id LIMIT 1",
        (sorted({dataset_id, *also}), read_at, dataset_id),
    )
    return None if row is None else _block(row)


def blocked_since(tx: Transaction, read_at: datetime | None) -> list[tuple[str, str]]:
    rows = tx.fetch_all(
        "SELECT dataset_id, version_id FROM datasets.dataset_block "
        "WHERE lifted_at IS NULL OR lifted_at >= %s::timestamptz ORDER BY dataset_id, version_id",
        (read_at,),
    )
    return [(cast(str, row["dataset_id"]), cast(str, row["version_id"])) for row in rows]


def built_from(tx: Transaction, *dataset_ids: str) -> set[str]:
    rows = tx.fetch_all(f"{_TREE}SELECT DISTINCT dataset_id FROM tree", (sorted(dataset_ids),))
    return {*dataset_ids, *(cast(str, row["dataset_id"]) for row in rows)}


def refused_among(tx: Transaction, dataset_ids: Collection[str]) -> frozenset[str]:
    rows = tx.fetch_all(
        f"{_TREE} SELECT DISTINCT tree.named FROM tree JOIN datasets.dataset_block b "
        "ON b.dataset_id = tree.dataset_id WHERE b.lifted_at IS NULL",
        (sorted(set(dataset_ids)),),
    )
    return frozenset(cast(str, row["named"]) for row in rows)


def blocks_of_version(tx: Transaction, version_id: str) -> list[DatasetBlock]:
    rows = tx.fetch_all(
        f"SELECT {_COLUMNS} FROM datasets.dataset_block WHERE version_id = %s ORDER BY dataset_id",
        (version_id,),
    )
    return [_block(row) for row in rows]


def import_blocks(
    tx: Transaction, dataset_id: str, *, also: Collection[str] = ()
) -> list[DatasetBlock]:
    """Every block that refuses importing an old frame, lifted ones too: an import reads no source,
    so a correction says nothing of its values.
    """
    rows = tx.fetch_all(
        f"{_TREE_BLOCKS} ORDER BY b.lifted_at IS NOT NULL, b.set_at DESC, b.dataset_id, b.version_id",
        (sorted({dataset_id, *also}),),
    )
    return [_block(row) for row in rows]


def standing(tx: Transaction) -> list[str]:
    rows = tx.fetch_all(
        "SELECT DISTINCT dataset_id FROM datasets.dataset_block WHERE lifted_at IS NULL "
        "ORDER BY dataset_id"
    )
    return [cast(str, row["dataset_id"]) for row in rows]


_OWN = f"dataset_id IN (WITH RECURSIVE {_EACH_ID} SELECT dataset_id FROM own)"


def blocks_of(
    tx: Transaction, dataset_id: str, *, also: Collection[str] = ()
) -> list[DatasetBlock]:
    rows = tx.fetch_all(
        f"SELECT {_COLUMNS} FROM datasets.dataset_block WHERE {_OWN} ORDER BY set_at, version_id",
        (sorted({dataset_id, *also}),),
    )
    return [_block(row) for row in rows]


def lift(
    tx: Transaction,
    dataset_id: str,
    *,
    lifted_by: str,
    reason: str,
    also: Collection[str] = (),
    reissue: Collection[str] = (),
) -> tuple[list[DatasetBlock], list[DatasetBlock]]:
    """Lift the dataset's blocks under every id, and those derived datasets inherited from its
    takedowns.

    A derived version an operator also named stays blocked unless `reissue` names it. Returns its
    lifted blocks and the derived ones.
    """
    returning = (
        f"UPDATE datasets.dataset_block SET lifted_at = clock_timestamp(), lifted_by = %s, "
        f"lift_reason = %s WHERE lifted_at IS NULL AND {{}} RETURNING {_COLUMNS}"
    )
    own = tx.fetch_all(returning.format(_OWN), (lifted_by, reason, sorted({dataset_id, *also})))
    derived = tx.fetch_all(
        returning.format(
            "version_id IN (SELECT version_id FROM datasets.withdrawal WHERE withdrawn_by = ANY(%s)) "
            "AND NOT EXISTS (SELECT 1 FROM datasets.withheld_rows w "
            "WHERE w.version_id = dataset_block.version_id) "
            "AND NOT EXISTS (SELECT 1 FROM datasets.takedown_cause c "
            "WHERE c.closed = dataset_block.version_id AND c.root = c.closed "
            "AND c.why = 'rows' AND c.freed_at IS NULL AND c.closed <> ALL(%s))"
        ),
        (
            lifted_by,
            reason,
            [f"{v2_versions.LINEAGE_PREFIX}{row['version_id']}" for row in own],
            sorted(reissue),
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
    "DatasetIds",
    "add_names",
    "blocked_datasets",
    "blocked_since",
    "blocks_of",
    "blocks_of_version",
    "built_from",
    "ids_of",
    "import_blocks",
    "lift",
    "refused_among",
    "refusing_block",
    "set_blocks",
    "standing",
    "v2_pairs",
]
