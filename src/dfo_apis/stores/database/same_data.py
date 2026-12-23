"""The stored versions that may hold the same data as a version taken down.

A takedown withdraws one version and those derived from it. `find_same_data` reads which other
versions, neither withdrawn nor revoked, may hold the same values:

- every other version of the same dataset, v2 or v1. A v1 record can sit under the v2 dataset's
  own id, under a v1 id mapped to it, or under an id either was posted as or served under
- every version of any dataset with equal rows: a v2 version by the `rows_sha256` of its facts, a
  v1 version by the content version its rows digest mints, and an analysis frame by its
  `frame_sha256`
- every version derived from one of those, a v1 grouping or cut included
- the inputs of the version taken down, which a takedown leaves served

It compares what is recorded and reads no file. The searches by key run first, in one
transaction, and an error there is the caller's. Each search that can read a whole table is a
statement of its own (`SEARCHES`), stopped after a limit. One that fails loses its own
versions alone and is named in `SameData.incomplete`.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Mapping, Sequence, Set
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Literal, cast

from dfo_frame_grammar import mint_content_version

from dfo_apis.stores.database import pinned_map, takedown_closure, v2_versions
from dfo_apis.stores.database.dataset_blocks import IdsOf
from dfo_apis.stores.database.ops_proofs import trace_frames
from dfo_apis.stores.database.pinned_map import VersionReference
from dfo_apis.stores.database.store import LiveDatasetStore, Transaction
from dfo_data_tools.platform.wire.store_errors import extract_sqlstate

type Why = Literal["input", "same_dataset", "equal_rows", "derived", "named_by_share"]
type Search = Literal["equal_rows", "equal_frames", "derived"]
type Row = Mapping[str, object]

SEARCHES: tuple[Search, ...] = ("equal_rows", "equal_frames", "derived")
"""The searches that can read a whole table: v2 versions by rows digest, v1 records and analysis
frames by frame digest, and v2 versions by their inputs."""

SEARCH_LIMIT = timedelta(seconds=20)
"""How long each of `SEARCHES` runs before the server stops it, unless a caller gives a limit."""
_REPLY_MARGIN = 30.0
"""How many seconds after the limit the client still waits for the reply, so that the server ends a
search and no query outlives its run."""

_QUERY_CANCELED = "57014"


@dataclass(frozen=True)
class OtherVersion:
    """A version that may hold the same data, and `why`. `same_rows` is whether its rows digest
    equals one of the versions taken down, `None` where a digest is missing. An `input` of the
    version taken down has `still_served`, false once its row expired or is gone. A version
    `named_by_share` has no stored row: a share's payload or slot names it beside the dataset.
    `references` are the forms stored content names it by."""

    version: str
    dataset: str | None
    why: Why
    same_rows: bool | None = None
    references: Set[VersionReference] = field(default_factory=frozenset)
    still_served: bool | None = None


@dataclass(frozen=True)
class SameData:
    """`others`, v2 versions before v1 records. `datasets` are the ids, v2 and v1, of the
    datasets searched. `taken` are the references of the versions taken down. `unsearched` are
    those of them with no record of their dataset, and `without_digest` those with no rows
    digest, for which equal rows under another dataset cannot be found. `incomplete` has each of
    `SEARCHES` that did not run to its end, with the error."""

    others: list[OtherVersion]
    datasets: Set[str]
    taken: Set[VersionReference]
    unsearched: list[str]
    without_digest: list[str]
    incomplete: Mapping[str, str]


def find_same_data(
    store: LiveDatasetStore,
    root: str,
    versions: Sequence[str],
    *,
    linked: IdsOf,
    api: takedown_closure.ApiFamily | None = None,
    limit: timedelta | None = None,
) -> SameData:
    """The versions that may hold the data of the v2 `versions`, which a takedown of `root`
    reaches, or of `api`, which a takedown of a v1 version does, by the module docstring. `linked`
    is `takedown_closure.api_versions`'s. Each of `SEARCHES` runs for `limit`, `SEARCH_LIMIT` when
    not given.

    Raises:
        Exception: A search by key failed.
    """
    taken = list(versions)
    incomplete: dict[str, str] = {}
    seconds = (limit or SEARCH_LIMIT).total_seconds()

    def search(name: Search, run: Callable[[Transaction], list[Row]]) -> list[Row]:
        try:
            deadline = time.monotonic() + seconds + _REPLY_MARGIN
            with store.transaction(deadline=deadline, bound_io=True) as tx:
                tx.execute(
                    "SELECT set_config('statement_timeout', %s, true)",
                    (f"{int(seconds * 1000)}ms",),
                )
                return run(tx)
        except Exception as exc:
            canceled = extract_sqlstate(exc) == _QUERY_CANCELED
            incomplete[name] = "timed_out" if canceled else type(exc).__name__
            return []

    with store.transaction() as tx:
        rows_of, v2_datasets, placed = _taken(tx, taken)
        digests = {rows for rows in rows_of.values() if rows}
        if api is not None:
            v2_datasets |= api.reached.ids
            digests |= {api.reached.rows_sha256} if api.reached.rows_sha256 else set()
        minted = _minted(digests) | ({api.root[1]} if api is not None else set())
        datasets = v2_datasets | _v1_datasets(tx, v2_datasets)
        # A v1 version has none, and the closure of `root` holds `root`.
        inputs = _inputs(tx, root, excluded=taken) if api is None else []
        same_dataset = tx.fetch_all(
            f"SELECT {_VERSION} WHERE v.dataset_id = ANY(%s) AND v.id <> ALL(%s) AND {_STANDING} "
            "ORDER BY v.built_at DESC, v.id",
            (list(v2_datasets), taken),
        )
        records = _records(tx, datasets, minted)

    equal_rows = search("equal_rows", lambda tx: _equal_rows(tx, digests, excluded=taken))
    equal_frames = search("equal_frames", lambda tx: _equal_frames(tx, digests))
    found: dict[str, tuple[Why, Row]] = {}
    for why, rows in (
        ("input", inputs),
        ("same_dataset", same_dataset),
        ("equal_rows", equal_rows),
    ):
        for row in rows:
            found.setdefault(cast(str, row["id"]), (cast(Why, why), row))
    # A version derived from an input is no sibling: the version taken down is one of them.
    siblings = [cast(str, row["id"]) for row in (*same_dataset, *equal_rows)]
    derived = search("derived", lambda tx: _derived_from(tx, siblings, excluded=taken))
    for row in derived:
        found.setdefault(cast(str, row["id"]), ("derived", row))

    without_digest = [each for each in taken if not rows_of.get(each)]
    if api is not None and api.reached.rows_sha256 is None:
        without_digest.append("@".join(api.root))

    def same_rows(rows: object) -> bool | None:
        if rows in digests:
            return True
        return None if rows is None or without_digest else False

    with store.transaction() as tx:
        references = takedown_closure.references_by_version(tx, [*taken, *found], linked=linked)
        own = set().union(*(references[version] for version in taken))
        own |= api.reached.references() if api is not None else set()
        known = own.union(*references.values())
        v1_versions = _v1_versions(tx, [*records, *equal_frames], datasets, known=known, taken=own)
    others = [
        OtherVersion(
            version=version,
            dataset=cast("str | None", row["dataset_id"]),
            why=why,
            same_rows=same_rows(row["rows"]),
            references=references[version],
            still_served=cast(bool, row["served"]) if why == "input" else None,
        )
        for version, (why, row) in found.items()
    ]
    others += [
        OtherVersion(
            version=version,
            dataset=dataset,
            why=why,
            same_rows=version in minted or same_rows(rows),
            references=named,
        )
        for (dataset, version), (why, rows, named) in v1_versions.items()
    ]
    return SameData(
        others=others,
        datasets=datasets,
        taken=own,
        unsearched=[each for each in taken if each not in placed],
        without_digest=without_digest,
        incomplete=incomplete,
    )


_VERSION = "v.id, v.dataset_id, v.facts ->> 'rows_sha256' AS rows FROM datasets.v2_version v"
_STANDING = "NOT EXISTS (SELECT 1 FROM datasets.withdrawal w WHERE w.version_id = v.id)"
_RECORD = "r.subject_id, r.content_version, r.frame_sha256 AS rows FROM datasets.version_record r"


def _taken(
    tx: Transaction, versions: Sequence[str]
) -> tuple[dict[str, str | None], set[str], set[str]]:
    """The rows digest of each of `versions` with a row, their datasets, and those of them whose
    dataset is recorded."""
    rows = tx.fetch_all(f"SELECT {_VERSION} WHERE v.id = ANY(%s)", (list(versions),))
    # The map keeps the dataset of a mapped version whose row is gone.
    mapped = tx.fetch_all(
        "SELECT DISTINCT new_version AS id, dataset_id FROM datasets.pinned_version_map "
        "WHERE new_version = ANY(%s)",
        (list(versions),),
    )
    return (
        {cast(str, row["id"]): cast("str | None", row["rows"]) for row in rows},
        {cast(str, row["dataset_id"]) for row in (*rows, *mapped)},
        {cast(str, row["id"]) for row in (*rows, *mapped)},
    )


def _minted(digests: Iterable[str]) -> set[str]:
    """The content version v1 gives rows with each of `digests`. A record made before versions
    stored their digest has it too."""
    return {mint_content_version(frame_sha256=digest) for digest in digests}


def _v1_datasets(tx: Transaction, datasets: Set[str]) -> set[str]:
    """The ids v1 content of the v2 `datasets` can sit under or be named by: the v1 ids mapped to
    them, the ids any of these was served under, and every id posted for one of them."""
    rows = tx.fetch_all(
        """
        WITH own AS (
            SELECT unnest(%s::text[]) AS id
            UNION SELECT old_id FROM datasets.id_map WHERE kind = 'spec_v1' AND new_id = ANY(%s)
            UNION SELECT old_dataset FROM datasets.pinned_version_map WHERE dataset_id = ANY(%s)
        ), served AS (
            SELECT id FROM own
            UNION SELECT a.served_spec_id FROM own JOIN datasets.spec_alias a
                ON a.posted_spec_id = own.id
        )
        SELECT id FROM served
        UNION SELECT a.posted_spec_id FROM served JOIN datasets.spec_alias a
            ON a.served_spec_id = served.id
        """,
        (list(datasets), list(datasets), list(datasets)),
    )
    return {cast(str, row["id"]) for row in rows}


def _inputs(tx: Transaction, root: str, *, excluded: Sequence[str]) -> list[Row]:
    """The versions `root` was built from, at any depth, that are not withdrawn."""
    return tx.fetch_all(
        "SELECT i.id, v.dataset_id, v.facts ->> 'rows_sha256' AS rows, "
        "v.id IS NOT NULL AND (v.expires_at IS NULL OR v.expires_at > now()) AS served "
        "FROM unnest(%s::text[]) AS i(id) LEFT JOIN datasets.v2_version v ON v.id = i.id "
        "WHERE i.id <> ALL(%s) "
        "AND NOT EXISTS (SELECT 1 FROM datasets.withdrawal w WHERE w.version_id = i.id) "
        "ORDER BY i.id",
        (v2_versions.input_closure(tx, [root]), list(excluded)),
    )


def _equal_rows(tx: Transaction, digests: Set[str], *, excluded: Sequence[str]) -> list[Row]:
    if not digests:
        return []
    return tx.fetch_all(
        f"SELECT {_VERSION} WHERE v.facts ->> 'rows_sha256' = ANY(%s) AND v.id <> ALL(%s) "
        f"AND {_STANDING} ORDER BY v.built_at DESC, v.id",
        (list(digests), list(excluded)),
    )


def _derived_from(
    tx: Transaction, versions: Sequence[str], *, excluded: Sequence[str]
) -> list[Row]:
    """The versions derived from `versions` at any depth that are not withdrawn."""
    if not versions:
        return []
    return tx.fetch_all(
        f"""
        WITH RECURSIVE edge AS MATERIALIZED (
            SELECT v.id, i.value AS input
            FROM datasets.v2_version v CROSS JOIN LATERAL jsonb_each_text(v.inputs) i
        ), closure(id) AS (
            SELECT unnest(%s::text[])
            UNION SELECT edge.id FROM closure JOIN edge ON edge.input = closure.id
        )
        SELECT {_VERSION} JOIN closure ON closure.id = v.id
        WHERE v.id <> ALL(%s) AND {_STANDING}
        ORDER BY v.built_at DESC, v.id
        """,
        (list(versions), list(excluded)),
    )


def _records(tx: Transaction, datasets: Set[str], minted: Set[str]) -> list[Row]:
    """The v1 records under `datasets`, or at one of the content versions `minted`."""
    return tx.fetch_all(
        f"SELECT {_RECORD} WHERE r.subject_id = ANY(%s) OR r.content_version = ANY(%s) "
        "ORDER BY r.recorded_at DESC, r.subject_id, r.content_version",
        (list(datasets), list(minted)),
    )


def _equal_frames(tx: Transaction, digests: Set[str]) -> list[Row]:
    """The records with a frame digest in `digests`. Only an analysis frame needs it, whose id is
    not minted from its rows."""
    if not digests:
        return []
    return tx.fetch_all(
        f"SELECT {_RECORD} WHERE r.frame_sha256 = ANY(%s) "
        "ORDER BY r.recorded_at DESC, r.subject_id, r.content_version",
        (list(digests),),
    )


def _v1_versions(
    tx: Transaction,
    records: Sequence[Row],
    datasets: Set[str],
    *,
    known: Set[VersionReference],
    taken: Set[VersionReference],
) -> dict[tuple[str, str], tuple[Why, str | None, set[VersionReference]]]:
    """Each v1 pair of `records` and each grouping or cut of one, with why, its frame digest
    and the pairs that name it. It leaves out a revoked pair, one that names a version in `known`,
    and an analysis of one in `taken`, which a read refuses by its recipe."""
    found: dict[tuple[str, str], tuple[Why, str | None]] = {}

    def add(rows: Sequence[Row], other: Why) -> None:
        for row in rows:
            pair = cast(str, row["subject_id"]), cast(str, row["content_version"])
            why: Why = "same_dataset" if pair[0] in datasets else other
            found.setdefault(pair, (why, cast("str | None", row["rows"])))

    add(records, "equal_rows")
    if found:
        subjects, versions = zip(*found, strict=True)
        cuts = tx.fetch_all(
            f"SELECT {_RECORD} JOIN unnest(%s::text[], %s::text[]) AS base(subject, version) "
            "ON r.subject_id = base.subject AND r.base_content_version = base.version "
            "ORDER BY r.recorded_at DESC, r.subject_id, r.content_version",
            (list(subjects), list(versions)),
        )
        add(cuts, "derived")
    refused = set(pinned_map.withdrawn_references(tx, found.keys()))
    if frames := {pair for pair in found if pair[0].startswith("ops_")}:
        refused |= set(trace_frames(tx, frames, taken)[0])
    posted = _posted_ids(tx, {dataset for dataset, _ in found})
    return {
        pair: (why, rows, {(each, pair[1]) for each in (pair[0], *posted.get(pair[0], ()))})
        for pair, (why, rows) in found.items()
        if pair not in known and pair not in refused and pair[1] not in known
    }


def _posted_ids(tx: Transaction, datasets: Set[str]) -> dict[str, set[str]]:
    rows = tx.fetch_all(
        "SELECT posted_spec_id, served_spec_id FROM datasets.spec_alias "
        "WHERE served_spec_id = ANY(%s)",
        (list(datasets),),
    )
    posted: dict[str, set[str]] = {}
    for row in rows:
        posted.setdefault(cast(str, row["served_spec_id"]), set()).add(
            cast(str, row["posted_spec_id"])
        )
    return posted


__all__ = ["SEARCHES", "SEARCH_LIMIT", "OtherVersion", "SameData", "find_same_data"]
