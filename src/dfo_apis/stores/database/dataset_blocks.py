"""Rows of `datasets.dataset_block` (`1029_v2_dataset_block.sql`): the block a takedown puts on
the dataset of each version it withdraws, so no later build publishes the withdrawn figures
under another `cv_`.

A takedown writes one row per version it withdraws, in the transaction that writes the
withdrawal of a v2 version or the revocation of a v1 one (`set_blocks`), with the retention lock
held exclusive. A row is keyed by the dataset and the version together, since two v1 datasets
can have the same `cv_`, the digest of their rows alone. A dataset is blocked while
one of its rows is not lifted. Only `lift` lifts one, only a takedown that withdraws the version
again ends the lift, and nothing deletes one, so a block outlives the dataset, the version and
their definitions.

A version 1 definition can have version 2 ids that no row binds to it. A caller above this layer
computes them (`datasets.identities.dataset_ids`) and passes them in as `DatasetIds`.

`refusing_block` is the rule for builds. It reads every dataset the build's definition is
derived from, so a dataset is refused while one below it is blocked. Every function here takes
the ids that `datasets.id_map` and `datasets.spec_alias` bind to one another, in either direction,
as one dataset. `import_blocks` is the rule for an import of an old frame, which a lifted block
refuses too. `blocked_datasets` reads the block of many datasets at once and follows no
input: a takedown blocks the datasets of the derived versions it withdraws in rows of their own.
The doors that build and import ask by content too (`build_block` and `import_blocks` of
`datasets.identities.dataset_ids`).

Every function runs inside a caller's `Transaction`.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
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


type NamesOf = Callable[[Mapping[str, object]], frozenset[str]]
"""The names of a content, as the version with the given `trace` read it."""


def _no_names(_trace: Mapping[str, object]) -> frozenset[str]:
    return frozenset()


@dataclass(frozen=True)
class DatasetIds:
    """The ids of one dataset. `own` are the ids that name it: those rows bind to one another
    (`ids_of`), and `imported`, those its version 1 definition imports to that no row binds. A
    block on one covers all. `possible` adds the ids its definition would have in another family,
    which can be datasets of another source with sound rows, so only the withdrawn rows are
    refused under them. `uncovered` has each version 1 id whose definition cannot be imported,
    with why. `names` gives those of its content (`search.families.dataset_content`) as the
    version with the given trace read it, which another dataset of the same content shares under an id
    that nothing here leads to."""

    own: frozenset[str]
    imported: frozenset[str] = frozenset()
    possible: frozenset[str] = frozenset()
    uncovered: Mapping[str, str] = field(default_factory=dict)
    names: NamesOf = _no_names


type IdsOf = Callable[[Transaction, Collection[str]], Mapping[str, DatasetIds]]
"""Reads the `DatasetIds` of each dataset it is given (`datasets.identities.dataset_ids`)."""


_COLUMNS = "dataset_id, version_id, reason_code, set_by, set_at, lifted_at, lifted_by, lift_reason"


# The pairs a statement is given, as two arrays of one length.
_NAMED = "unnest(%s::text[], %s::text[]) AS n(dataset_id, version_id)"


def _block(row: Mapping[str, object]) -> DatasetBlock:
    return DatasetBlock(**cast("dict[str, Any]", dict(row)))


def v2_pairs(tx: Transaction, version_ids: Sequence[str]) -> list[tuple[str, str]]:
    """The (dataset, version) pair of each v2 version of `version_ids`, from its row, else from
    the block an earlier takedown put on its dataset, since the daily delete can remove the row.
    A version with neither names no dataset, so it is missing from the answer."""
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
    """Block the dataset of each (dataset, version) pair of `versions`, and return the blocks of
    those pairs, by dataset and version. The caller wrote the withdrawal of each v2 version
    (`v2_pairs`) and the revocation of each v1 one before it. The version of a pair can be one that
    no build made, or one recorded under another id of the dataset. A version with neither gets no row. A
    pair blocked before keeps its row, lifted or not, so a repeated takedown sets no lifted block
    again, unless its version is one of `closed_now`, those the caller withdrew or revoked in this
    run: its lifted row is then written as a new one. With `source_corrected` a new row is written lifted at the time of the statement, which the
    caller runs once it holds its locks: it refuses only the builds that began before it. `names` are those
    of the content of each dataset, kept with the row since a definition can go
    before the block."""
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
    """Add to the block of each (dataset, version) pair of `versions` those of the `names` of its
    dataset that it lacks, and return the datasets that got one. A takedown that could not read the
    graph release stores none, so a repeated one completes its blocks, lifted ones too."""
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


def would_block(
    tx: Transaction, versions: Iterable[tuple[str, str]], *, closed_now: Collection[str] = ()
) -> list[str]:
    """The datasets `set_blocks` would write a row for if the (dataset, version) pairs of
    `versions` were taken down now, `closed_now` being those the run would withdraw or revoke."""
    rows = tx.fetch_all(
        f"SELECT DISTINCT n.dataset_id FROM {_NAMED} "
        "WHERE NOT EXISTS (SELECT 1 FROM datasets.dataset_block b "
        "WHERE b.dataset_id = n.dataset_id AND b.version_id = n.version_id "
        "AND (b.lifted_at IS NULL OR b.version_id <> ALL(%s))) ORDER BY n.dataset_id",
        (*_columns(versions), sorted(closed_now)),
    )
    return [cast(str, row["dataset_id"]) for row in rows]


def lifted_among(tx: Transaction, versions: Iterable[tuple[str, str]]) -> set[str]:
    """The versions of the (dataset, version) pairs `versions` whose block was lifted."""
    rows = tx.fetch_all(
        f"SELECT version_id FROM datasets.dataset_block JOIN {_NAMED} "
        "USING (dataset_id, version_id) WHERE lifted_at IS NOT NULL",
        _columns(versions),
    )
    return {cast(str, row["version_id"]) for row in rows}


# The other ids of the dataset `{of}`: the one the id map moved it to or from, and those
# `spec_alias` binds it to, since a posted id and its canonical one build the same rows.
_OTHER_IDS = """
    SELECT m.old_id FROM datasets.id_map m WHERE m.new_id = {of}
    UNION ALL SELECT m.new_id FROM datasets.id_map m WHERE m.old_id = {of}
    UNION ALL SELECT a.served_spec_id FROM datasets.spec_alias a WHERE a.posted_spec_id = {of}
    UNION ALL SELECT a.posted_spec_id FROM datasets.spec_alias a WHERE a.served_spec_id = {of}
"""


# Every id of each dataset an array names.
_EACH_ID = (
    "own(named, dataset_id) AS (SELECT id, id FROM unnest(%s::text[]) AS given(id) "
    "UNION SELECT own.named, other.id FROM own CROSS JOIN LATERAL "
    f"({_OTHER_IDS.format(of='own.dataset_id')}) AS other(id))"
)


def ids_of(tx: Transaction, dataset_ids: Collection[str]) -> dict[str, set[str]]:
    """Every id of each dataset of `dataset_ids`, itself among them."""
    found: dict[str, set[str]] = {each: {each} for each in dataset_ids}
    if found:
        for row in tx.fetch_all(
            f"WITH RECURSIVE {_EACH_ID} SELECT named, dataset_id FROM own", (sorted(found),)
        ):
            found[cast(str, row["named"])].add(cast(str, row["dataset_id"]))
    return found


def blocked_datasets(tx: Transaction, dataset_ids: Sequence[str]) -> frozenset[str]:
    """Those of `dataset_ids` that are blocked, in one statement by index. A dataset is blocked
    under each of its ids (`_OTHER_IDS`) while one of them is."""
    if not dataset_ids:
        return frozenset()
    rows = tx.fetch_all(
        f"WITH RECURSIVE {_EACH_ID} SELECT DISTINCT own.named FROM own "
        "JOIN datasets.dataset_block b ON b.dataset_id = own.dataset_id "
        "WHERE b.lifted_at IS NULL",
        (sorted(set(dataset_ids)),),
    )
    return frozenset(cast(str, row["named"]) for row in rows)


# For each dataset `named`, itself, every dataset its stored definition is derived from, through
# others too, and every other id of each one.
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
            UNION ALL {_OTHER_IDS.format(of="tree.dataset_id")}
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
    """The block that refuses a build of `dataset_id`, `None` when none does: the newest one not
    lifted on the dataset, else on one it is derived from. For a build that began reading at
    `read_at`, a block lifted at or after that moment refuses it too, since the build may have
    read the source before its correction. `also` are ids of the dataset that no row binds to it
    (`DatasetIds.own`). A publication calls it under the retention lock
    (`v2_versions.lock_retention`)."""
    row = tx.fetch_one(
        f"{_TREE_BLOCKS} WHERE b.lifted_at IS NULL OR b.lifted_at >= %s::timestamptz "
        "ORDER BY b.dataset_id <> %s, b.set_at DESC, b.dataset_id, b.version_id LIMIT 1",
        (sorted({dataset_id, *also}), read_at, dataset_id),
    )
    return None if row is None else _block(row)


def blocked_since(tx: Transaction, read_at: datetime | None) -> list[tuple[str, str]]:
    """The (dataset, version) pair of every block that refuses a build that began reading at
    `read_at` (`refusing_block`)."""
    rows = tx.fetch_all(
        "SELECT dataset_id, version_id FROM datasets.dataset_block "
        "WHERE lifted_at IS NULL OR lifted_at >= %s::timestamptz ORDER BY dataset_id, version_id",
        (read_at,),
    )
    return [(cast(str, row["dataset_id"]), cast(str, row["version_id"])) for row in rows]


def built_from(tx: Transaction, *dataset_ids: str) -> set[str]:
    """`dataset_ids`, every dataset they are derived from, through others too, and every other id
    of each: those whose block refuses their builds (`refusing_block`)."""
    rows = tx.fetch_all(f"{_TREE}SELECT DISTINCT dataset_id FROM tree", (sorted(dataset_ids),))
    return {*dataset_ids, *(cast(str, row["dataset_id"]) for row in rows)}


def refused_among(tx: Transaction, dataset_ids: Collection[str]) -> frozenset[str]:
    """Those of `dataset_ids` whose builds a block that stands refuses (`refusing_block`)."""
    rows = tx.fetch_all(
        f"{_TREE} SELECT DISTINCT tree.named FROM tree JOIN datasets.dataset_block b "
        "ON b.dataset_id = tree.dataset_id WHERE b.lifted_at IS NULL",
        (sorted(set(dataset_ids)),),
    )
    return frozenset(cast(str, row["named"]) for row in rows)


def takedown_reason(tx: Transaction, block: DatasetBlock) -> str | None:
    """The reason given for the takedown that set `block`, which `/api` quotes."""
    row = tx.fetch_one(
        "SELECT reason, 0 AS place FROM datasets.withdrawal WHERE version_id = %s "
        "UNION ALL SELECT reason, CASE WHEN subject_id = %s THEN 1 ELSE 2 END "
        "FROM datasets.version_revocation WHERE content_version = %s ORDER BY place LIMIT 1",
        (block.version_id, block.dataset_id, block.version_id),
    )
    return None if row is None else cast("str | None", row["reason"])


def block_of_version(tx: Transaction, version_id: str) -> DatasetBlock | None:
    """The block that the takedown of `version_id` set, one that stands before a lifted one."""
    row = tx.fetch_one(
        f"SELECT {_COLUMNS} FROM datasets.dataset_block WHERE version_id = %s "
        "ORDER BY lifted_at IS NOT NULL, set_at DESC, dataset_id LIMIT 1",
        (version_id,),
    )
    return None if row is None else _block(row)


def import_blocks(
    tx: Transaction, dataset_id: str, *, also: Collection[str] = ()
) -> list[DatasetBlock]:
    """Every block that refuses an import of an old frame into `dataset_id`: each one of the
    dataset and of those it is derived from, those that stand first, then the lifted ones, the
    newest first. `also` is as in `refusing_block`. An import reads no source, so a corrected source says nothing of the frame's
    values and a lift does not admit them."""
    rows = tx.fetch_all(
        f"{_TREE_BLOCKS} ORDER BY b.lifted_at IS NOT NULL, b.set_at DESC, b.dataset_id, b.version_id",
        (sorted({dataset_id, *also}),),
    )
    return [_block(row) for row in rows]


def standing(tx: Transaction) -> list[str]:
    """Every dataset with a block that is not lifted."""
    rows = tx.fetch_all(
        "SELECT DISTINCT dataset_id FROM datasets.dataset_block WHERE lifted_at IS NULL "
        "ORDER BY dataset_id"
    )
    return [cast(str, row["dataset_id"]) for row in rows]


# The dataset's rows under every one of its ids.
_OWN = f"dataset_id IN (WITH RECURSIVE {_EACH_ID} SELECT dataset_id FROM own)"


def blocks_of(
    tx: Transaction, dataset_id: str, *, also: Collection[str] = ()
) -> list[DatasetBlock]:
    """Every block of the dataset, under the ids `also` too, lifted ones included, oldest first."""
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
    """Lift every block of the dataset under each of its ids and the ids `also`, those of v1 versions that group or cut
    another included, since they have the dataset's id, and every block a derived dataset got from
    the takedown of one of its versions (`Withdrawal.inherited_from`). The block of a derived version
    that an operator named too stays, with the rows it was named for, unless `reissue` names it as
    right. Return the dataset's own lifted blocks and the derived ones, each oldest first."""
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
    "IdsOf",
    "add_names",
    "block_of_version",
    "blocked_datasets",
    "blocked_since",
    "blocks_of",
    "built_from",
    "ids_of",
    "import_blocks",
    "lift",
    "lifted_among",
    "refused_among",
    "refusing_block",
    "set_blocks",
    "standing",
    "takedown_reason",
    "v2_pairs",
    "would_block",
]
