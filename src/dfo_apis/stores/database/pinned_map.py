"""Rows of `datasets.pinned_version_map` (`1011_v2_pinned_version_map.sql`): legacy version
references, keyed by the v1 pair.

A v1 content version hashes the frame alone, so two v1 datasets with the same rows share one
old `cv_`. A v2 `cv_` hashes the dataset and the rows, so each of them maps to a kept
version of its dataset. Every read here takes the old `cv_` with a dataset: no redirect, release or
revocation joins on a bare old `cv_`. `datasets-maintenance admin migrate-pins` and
`admin backfill-cited-frames` write the rows (`pin_migration.map_pair`,
`keeping.store_in_place`).

Every function runs inside a caller's `Transaction`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence, Set
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any, Literal, NamedTuple, cast, get_args

from dfo_frame_grammar import mint_content_version

from dfo_apis.stores.database.dataset_blocks import DatasetIds, IdsOf
from dfo_apis.stores.database.store import Transaction
from dfo_apis.stores.database.v2_versions import MappingSupport
from dfo_apis.stores.database.version_id import (
    base_version_id,
    other_party_totals,
    party_totals,
)

type VersionReference = str | tuple[str, str]
"""How stored content names a version: a v2 `cv_`, or a dataset with a version, the form a v1
version needs."""

_COLUMNS = "old_dataset, old_version, dataset_id, new_version, support"


@dataclass(frozen=True)
class PinnedMapping:
    """The v1 pair (`old_dataset`, `old_version`) mapped to the kept version `new_version` of
    the v2 dataset `dataset_id`."""

    old_dataset: str
    old_version: str
    dataset_id: str
    new_version: str
    support: MappingSupport


def insert_pinned_mapping(tx: Transaction, mapping: PinnedMapping) -> bool:
    """Write the mapping. Return whether this call wrote it. A v1 pair maps to one version, and
    an existing row stays as it was."""
    row = tx.fetch_one(
        f"INSERT INTO datasets.pinned_version_map ({_COLUMNS}) VALUES (%s, %s, %s, %s, %s) "
        "ON CONFLICT (old_dataset, old_version) DO NOTHING RETURNING old_dataset",
        (
            mapping.old_dataset,
            mapping.old_version,
            mapping.dataset_id,
            mapping.new_version,
            mapping.support,
        ),
    )
    return row is not None


def get_pinned_mapping(tx: Transaction, old_dataset: str, old_version: str) -> PinnedMapping | None:
    """The mapping of the v1 pair, or `None`."""
    row = tx.fetch_one(
        f"SELECT {_COLUMNS} FROM datasets.pinned_version_map "
        "WHERE old_dataset = %s AND old_version = %s",
        (old_dataset, old_version),
    )
    return None if row is None else PinnedMapping(**cast("dict[str, Any]", row))


def pinned_version_under(
    tx: Transaction, dataset_id: str, old_version: str
) -> PinnedMapping | None:
    """The mapping a `/v2` path naming `old_version` under `dataset_id` follows: the row with
    `dataset_id` as its old dataset, else a row with it as the v2 dataset, since a moved
    dataset's path names the new dataset beside the old `cv_`. Every row of one v2 dataset and
    one old `cv_` names the same version, so the answer is one version or `None`."""
    row = tx.fetch_one(
        f"SELECT {_COLUMNS} FROM datasets.pinned_version_map "
        "WHERE old_version = %s AND (old_dataset = %s OR dataset_id = %s) "
        "ORDER BY old_dataset = %s DESC, old_dataset LIMIT 1",
        (old_version, dataset_id, dataset_id, dataset_id),
    )
    return None if row is None else PinnedMapping(**cast("dict[str, Any]", row))


def equivalent_frame_versions(
    tx: Transaction, frames: Sequence[tuple[str, str]]
) -> dict[tuple[str, str], tuple[str, str]]:
    """Resolve v1 or canonical frame pairs to the recorded v2 dataset and version, withdrawn
    versions included."""
    if not frames:
        return {}
    datasets, versions = zip(*frames, strict=True)
    rows = tx.fetch_all(
        """
        SELECT frame.dataset, frame.version, v.dataset_id, v.id AS version_id
        FROM unnest(%s::text[], %s::text[]) AS frame(dataset, version)
        LEFT JOIN datasets.pinned_version_map m
            ON m.old_dataset = frame.dataset AND m.old_version = frame.version
        JOIN datasets.v2_version v ON v.id = COALESCE(m.new_version, frame.version)
            AND v.dataset_id = COALESCE(m.dataset_id, frame.dataset)
        """,
        (list(datasets), list(versions)),
    )
    return {
        (cast(str, row["dataset"]), cast(str, row["version"])): (
            cast(str, row["dataset_id"]),
            cast(str, row["version_id"]),
        )
        for row in rows
    }


class PinnedPair(NamedTuple):
    """A v1 version record the map maps to the v2 version `version_id`."""

    subject_id: str
    content_version: str
    version_id: str


def revoke_pinned_pairs(tx: Transaction, version_id: str, *, reason: str) -> list[PinnedPair]:
    """Write the v1 revocation (`datasets.version_revocation`) of every v1 pair the map maps to
    `version_id`, and return the pairs this call revoked. A pair revoked before keeps its row.
    Another v1 dataset's record of the same old `cv_` stays unrevoked."""
    rows = tx.fetch_all(
        "INSERT INTO datasets.version_revocation (subject_id, content_version, reason, "
        "revoked_at) SELECT r.subject_id, r.content_version, %s, now() "
        "FROM datasets.version_record r JOIN datasets.pinned_version_map m "
        "ON m.old_dataset = r.subject_id AND m.old_version = r.content_version "
        "WHERE m.new_version = %s "
        "ON CONFLICT (subject_id, content_version) DO NOTHING "
        "RETURNING subject_id, content_version",
        (reason, version_id),
    )
    return sorted(
        PinnedPair(cast(str, row["subject_id"]), cast(str, row["content_version"]), version_id)
        for row in rows
    )


def revoke_api_versions(
    tx: Transaction, reasons: Mapping[str, str], *, found: Mapping[str, ApiVersions]
) -> list[PinnedPair]:
    """Write the v1 revocation of every pair of `found` (`api_versions`), with the reason
    `reasons` gives for the v2 version it belongs to, and return the pairs this call revoked. A pair
    revoked before keeps its row."""
    pairs = sorted(
        PinnedPair(dataset, version, withdrawn)
        for withdrawn, versions in found.items()
        for dataset, version in versions.pairs
    )
    new = revoke_pairs(tx, [(*pair[:2], reasons[pair.version_id]) for pair in pairs])
    return [pair for pair in pairs if pair[:2] in new]


def revoke_pairs(tx: Transaction, pairs: Sequence[tuple[str, str, str]]) -> set[tuple[str, str]]:
    """Write the v1 revocation of each (dataset, version, reason) of `pairs` that has a record,
    and return the pairs this call revoked. A pair revoked before keeps its row."""
    if not pairs:
        return set()
    datasets, versions, reasons = zip(*pairs, strict=True)
    rows = tx.fetch_all(
        "INSERT INTO datasets.version_revocation (subject_id, content_version, reason, "
        "revoked_at) SELECT DISTINCT ON (r.subject_id, r.content_version) "
        "r.subject_id, r.content_version, n.reason, now() "
        "FROM unnest(%s::text[], %s::text[], %s::text[]) AS n(dataset, version, reason) "
        "JOIN datasets.version_record r "
        "ON r.subject_id = n.dataset AND r.content_version = n.version "
        "ORDER BY r.subject_id, r.content_version, n.reason "
        "ON CONFLICT (subject_id, content_version) DO NOTHING "
        "RETURNING subject_id, content_version",
        (list(datasets), list(versions), list(reasons)),
    )
    return {(cast(str, row["subject_id"]), cast(str, row["content_version"])) for row in rows}


type Unjudged = Literal["digest", "base", "version"]
"""Why a v1 record was not compared with the rows withdrawn. `digest`: it has no digest of its rows,
and its id, which an older rule can have minted, does not settle it. `base`: the version it groups
or cuts has none, or no record. `version`: the digest of the rows withdrawn is not known."""


type Relation = Literal[
    "same_rows",
    "cut",
    "uncut_base",
    "other_source",
    "not_importable",
    "other_party_totals",
    "not_compared:digest",
    "not_compared:base",
    "not_compared:version",
    "not_compared:dataset",
    "not_searched:digest",
]
"""How a version that stands can hold the figures of one taken down. `same_rows`: it has its rows,
under an id of the dataset or of its twin, which differs in keeping or leaving out the party totals
alone and has equal rows when there is no total to leave out. `cut`: it has the rows of a recorded
cut or grouping of it. `uncut_base`: it is a version that a cut with its rows leaves the party
totals out of. `other_source`: it has the rows, or those of a recorded cut or of such an uncut
version, under the id of another dataset or under one the definition would have in another family.
`not_importable`: a v1 version with the rows, whose definition has no v2 form, so nothing says
whether it is the same dataset. `other_party_totals`: a version of the twin with other rows. It has
the same figures by country under another digest, so nothing recorded says whether they are those
taken down. `not_compared`: a version of the dataset that could not be compared, with why
(`Unjudged`). For a v2 one, `digest` says that the v1 version taken down has none. `dataset` stands
for the version taken down itself: no row names its dataset, so no v1 version was looked for.
`not_searched:digest` stands for it too: no digest of its rows is recorded, so equal rows of another
dataset could not be looked for."""

_RELATIONS: tuple[Relation, ...] = get_args(Relation.__value__)


class Standing(NamedTuple):
    """How a version that stands is related to one taken down, and its `dataset`, `None` when no
    row names it."""

    relation: Relation
    dataset: str | None


@dataclass(frozen=True)
class ApiVersions:
    """What a takedown of one version reaches behind `/api` (`_reach`). `dataset` is the version's
    own, `None` when no row names it, and `rows_sha256` the digest of its rows, `None` when no row
    has it. `ids` are the dataset's ids, under any of which stored content can name its versions,
    and `imported` and `possible` those of `DatasetIds`. `bases` are the v1 pairs of the dataset
    that hold the rows, and `pairs` these and each stored version that groups or cuts one, at any
    depth, those of the rows of a recorded cut included. `mapped` are those of the pairs that the
    map maps to the version, with what groups or cuts one. `uncut` has each v1 version that one of
    `pairs` leaves the party totals out of, with its digest. `digests` are those of the rows and of
    the recorded cuts of them, and `uncut_digests` those of the versions that a cut in any dataset
    leaves the party totals out of. Both are empty for a derived version, whose id the digest alone
    does not make. `unjudged` are the other records of
    the dataset that could not be compared with the version, each with why (`Unjudged`), and
    `elsewhere` those with the rows outside the dataset: `other_source`, or `not_importable` when
    the definition has no v2 form. A derived version has no `other_source`, since the same sum can
    come from sound inputs. `unbound` are the v1 datasets that import to the version's dataset and
    that no row binds to it."""

    dataset: str | None
    rows_sha256: str | None
    ids: Set[str]
    imported: Set[str]
    possible: Set[str]
    bases: Set[tuple[str, str]]
    pairs: Set[tuple[str, str]]
    mapped: Set[tuple[str, str]]
    uncut: Mapping[tuple[str, str], str | None]
    digests: Set[str]
    uncut_digests: Set[str]
    unjudged: Mapping[tuple[str, str], Unjudged]
    elsewhere: Mapping[tuple[str, str], Relation]
    unbound: Set[str]
    uncovered: Mapping[str, str]

    def references(self, pairs: Set[tuple[str, str]]) -> set[VersionReference]:
        """The forms stored content names `pairs` by, one under each id of the dataset."""
        return {(each, version) for each in self.ids for _, version in pairs} | set(pairs)

    @property
    def v2_versions(self) -> set[str]:
        """The ids a v2 build of the rows, or of a cut of them, gets under each possible id."""
        return {
            base_version_id(dataset_id=each, rows_sha256=rows)
            for each in self.possible
            for rows in self.digests
        }


@dataclass(frozen=True)
class ApiFamily:
    """What a takedown of one v1 version reaches (`api_family`): `root`, the pair named or the one
    it groups or cuts, what it `reached`, the ids `refused_in_v2`, and the versions `standing`, both
    as `standing_versions` gives them."""

    root: tuple[str, str]
    reached: ApiVersions
    refused_in_v2: Sequence[str]
    standing: Mapping[str, Standing]

    @property
    def references(self) -> set[VersionReference]:
        """The forms stored content names the pairs by, one under each id of the dataset."""
        return self.reached.references(self.reached.pairs)

    @property
    def blocked(self) -> set[tuple[str, str]]:
        """The (dataset, version) pairs a takedown blocks: the `bases`, and each id that the import
        alone gives (`DatasetIds.imported`)."""
        rows = self.reached.rows_sha256
        return {*self.reached.bases} | {
            (
                each,
                self.root[1]
                if rows is None
                else base_version_id(dataset_id=each, rows_sha256=rows),
            )
            for each in self.reached.imported
        }


type _Records = Mapping[str, Sequence[Mapping[str, object]]]


def _records(tx: Transaction, dataset_ids: Set[str]) -> _Records:
    """The v1 version records of each of `dataset_ids` that has one."""
    records: dict[str, list[Mapping[str, object]]] = {}
    for row in tx.fetch_all(
        "SELECT subject_id, content_version, frame_sha256, frame_summed, base_content_version, "
        "recorded_at "
        "FROM datasets.version_record WHERE subject_id = ANY(%s)",
        (sorted(dataset_ids),),
    ):
        records.setdefault(cast(str, row["subject_id"]), []).append(row)
    return records


def _with_cuts(records: _Records, held: Set[tuple[str, str]]) -> set[tuple[str, str]]:
    """The pairs `held` that have one of the `records`, and each record that groups or cuts one, at
    any depth."""
    found: set[tuple[str, str]] = set()
    for dataset, stored in records.items():
        mine = {version for owner, version in held if owner == dataset}
        while cuts := {
            cast(str, row["content_version"])
            for row in stored
            if row["base_content_version"] in mine and row["content_version"] not in mine
        }:
            mine |= cuts
        found |= {(dataset, version) for version in mine}
    return found


def _unjudged(
    records: _Records, pairs: Set[tuple[str, str]], *, rows_known: bool
) -> dict[tuple[str, str], Unjudged]:
    """The `records` outside `pairs` that were not compared with the rows withdrawn, whose digest
    is `rows_known` or not."""
    found: dict[tuple[str, str], Unjudged] = {}
    for dataset, stored in records.items():
        by_version = {cast(str, row["content_version"]): row for row in stored}
        for version, row in by_version.items():
            if (dataset, version) in pairs:
                continue
            top: Mapping[str, object] | None = row
            while top is not None and top["base_content_version"] is not None:
                top = by_version.get(cast(str, top["base_content_version"]))
            if not rows_known:
                found[dataset, version] = "version"
            elif top is None or top["frame_sha256"] is None:
                found[dataset, version] = "digest" if top is row else "base"
    return found


@dataclass(frozen=True)
class _Taken:
    """A version taken down, before its dataset is searched: its `dataset`, every id a row gives
    that (`named`), the digest of its `rows` when a row has it, and the v1 pairs known to hold them
    (`pairs`), which for a v2 version are those the map maps to it. `api` is the id of a v1 one."""

    dataset: str | None = None
    named: Set[str] = frozenset()
    rows: str | None = None
    pairs: Set[tuple[str, str]] = frozenset()
    api: str | None = None

    @property
    def v1_ids(self) -> set[str]:
        """The v1 ids that say a record holds the rows: v1 mints one from the rows alone, and a
        record made before records had a digest has no other sign."""
        minted = None if self.rows is None else mint_content_version(frame_sha256=self.rows)
        return {each for each in (self.api, minted) if each is not None}

    def rows_among(self, records: _Records, version: str) -> str | None:
        """The digest that makes the id of this `version`, from the `records` of its dataset."""
        for row in (row for stored in records.values() for row in stored):
            digest = cast("str | None", row["frame_sha256"])
            if digest is None:
                continue
            ids = {base_version_id(dataset_id=each, rows_sha256=digest) for each in records}
            if self.api is not None:
                ids = {mint_content_version(frame_sha256=digest)}
            if version in ids:
                return digest
        return None


@dataclass(frozen=True)
class _Search:
    """What says that a version has the figures of one taken down: the v1 ids and the digests of its
    rows and of the recorded cuts of them, which every version with one of them holds, and the
    digests of the versions one of these is a cut of (`uncut`)."""

    ids: Set[str]
    digests: Set[str]
    uncut: Set[str] = frozenset()

    def holds(self, row: Mapping[str, object]) -> bool:
        return row["content_version"] in self.ids or row["frame_sha256"] in self.digests

    def with_cuts_of(self, records: _Records) -> _Search:
        """This search with the digests that the cuts among `records`, of other datasets, tie to
        its own: equal rows have equal cuts, whichever dataset recorded one."""
        digests, uncut = set(self.digests), set(self.uncut)
        for stored in records.values():
            by_version = {row["content_version"]: row for row in stored}
            for row in stored:
                base = by_version.get(row["base_content_version"])
                if row["frame_summed"] is not False or base is None:
                    continue
                cut, whole = row["frame_sha256"], base["frame_sha256"]
                if cut is not None and self.holds(base):
                    digests.add(cast(str, cut))
                elif whole is not None and self.holds(row):
                    uncut.add(cast(str, whole))
        return replace(self, digests=digests, uncut=uncut)


def _reach(
    tx: Transaction, taken: Mapping[str, _Taken], *, linked: IdsOf
) -> dict[str, ApiVersions]:
    """The `ApiVersions` of each version of `taken`, by its id. A v1 record holds the rows when the
    map says so, when its digest is theirs, or when its id is one of `_Taken.v1_ids`. A digest that
    no row of the version has comes from a record of its dataset when it makes the version's id
    (`_Taken.rows_among`), which finds that of every version that is not derived.

    A record of a cut, in any dataset, gives the digest of rows that another dataset, or another
    definition of this one, can hold with no record of the uncut ones. So the search runs again
    with each digest it finds until it finds no other. For a derived version it runs once: the same
    sum can come from sound inputs.

    A v1 dataset that no row binds to the version's is found by its rows, and is the same dataset
    when `linked` gives both one id. For a v2 version a possible id of the v1 dataset is enough,
    since a v1 definition does not say its family."""
    ids = linked(tx, set().union(*(each.named for each in taken.values())))
    named = {key: [ids[each] for each in sorted(one.named)] for key, one in taken.items()}
    own = {key: set().union(*(each.own for each in named[key])) for key in taken}
    if unread := [key for key, one in taken.items() if one.rows is None]:
        kept = _records(tx, set().union(*(own[key] for key in unread)))
        taken = {**taken} | {
            key: replace(
                taken[key],
                rows=taken[key].rows_among({each: kept.get(each, ()) for each in own[key]}, key),
            )
            for key in unread
        }
    derived = {
        key
        for key, one in taken.items()
        if one.api is None
        and (
            one.rows is None
            or key
            not in {base_version_id(dataset_id=each, rows_sha256=one.rows) for each in own[key]}
        )
    }
    searches = {
        key: _Search(ids=one.v1_ids, digests=set() if one.rows is None else {one.rows})
        for key, one in taken.items()
    }
    bound = set().union(*own.values())
    others: dict[str, DatasetIds] = {}
    while True:
        stored = tx.fetch_all(
            "SELECT subject_id, content_version, frame_sha256 FROM datasets.version_record WHERE "
            "(content_version = ANY(%s) OR frame_sha256 = ANY(%s)) AND subject_id LIKE 'spec\\_%%'",
            (
                sorted(set().union(*(each.ids for each in searches.values()))),
                sorted(set().union(*(each.digests | each.uncut for each in searches.values()))),
            ),
        )
        others |= linked(
            tx, {cast(str, row["subject_id"]) for row in stored} - bound - others.keys()
        )
        joined = {
            key: _joined(taken[key], own[key], searches[key], stored, others) for key in taken
        }
        records = _records(
            tx,
            bound.union(
                *(each.own for its in joined.values() for each in its.same.values()),
                *({dataset for dataset, _ in its.elsewhere} for its in joined.values()),
            ),
        )
        found, wider = {}, {}
        for key, one in taken.items():
            found[key], wider[key] = _versions(
                one,
                [*named[key], *joined[key].same.values()],
                searches[key],
                records,
                joined[key].elsewhere,
                derived=key in derived,
            )
            found[key] = replace(
                found[key],
                unbound={each for each, its in joined[key].same.items() if own[key] & its.own},
            )
            if key not in derived:
                outside = {dataset for dataset, _ in joined[key].elsewhere}
                wider[key] = wider[key].with_cuts_of(
                    {each: records[each] for each in outside if each in records}
                )
        if wider == searches:
            return found
        searches = wider


class _Joined(NamedTuple):
    """The v1 datasets of the records a search found that no row binds to the version's: those that
    are the `same` dataset, with their ids, and the pairs of the others (`ApiVersions.elsewhere`)."""

    same: Mapping[str, DatasetIds]
    elsewhere: Mapping[tuple[str, str], Relation]


def _joined(
    one: _Taken,
    own: Set[str],
    search: _Search,
    stored: Sequence[Mapping[str, object]],
    others: Mapping[str, DatasetIds],
) -> _Joined:
    same: dict[str, DatasetIds] = {}
    elsewhere: dict[tuple[str, str], Relation] = {}
    for row in stored:
        dataset = cast(str, row["subject_id"])
        other = others.get(dataset)
        if other is None or not (search.holds(row) or row["frame_sha256"] in search.uncut):
            continue
        if own & (other.own if one.api is not None else other.possible):
            same[dataset] = other
        else:
            elsewhere[dataset, cast(str, row["content_version"])] = (
                "not_importable" if other.uncovered else "other_source"
            )
    return _Joined(same, elsewhere)


def _versions(
    one: _Taken,
    datasets: Sequence[DatasetIds],
    search: _Search,
    records: _Records,
    elsewhere: Mapping[tuple[str, str], Relation],
    *,
    derived: bool,
) -> tuple[ApiVersions, _Search]:
    """What `search` reaches in the `records` of `datasets`, the ids of the version's dataset, and
    the search that what it found gives."""
    own = set().union(*(each.own for each in datasets))
    mine = {each: records[each] for each in own if each in records}
    by_pair = {
        (dataset, cast(str, row["content_version"])): row
        for dataset, rows in mine.items()
        for row in rows
    }

    def digests(pairs: Iterable[tuple[str, str]]) -> set[str]:
        stored = (by_pair[each]["frame_sha256"] for each in pairs if each in by_pair)
        return {cast(str, each) for each in stored if each is not None}

    taken = _Search(ids=one.v1_ids, digests=set() if one.rows is None else {one.rows})
    held = {pair for pair, row in by_pair.items() if taken.holds(row)}
    bases = held | one.pairs
    holding = bases | {pair for pair, row in by_pair.items() if search.holds(row)}
    pairs = holding | _with_cuts(mine, holding)
    rows = one.rows or min(digests(held), default=None)
    # A cut has the rows of the base dataset that leaves the totals out, where a grouping has the
    # rows of a derived one.
    cuts = {each for each in pairs & by_pair.keys() if by_pair[each]["frame_summed"] is False}
    uncut = {
        base
        for each in cuts
        if (base := (each[0], cast(str, by_pair[each]["base_content_version"]))) not in pairs
        and base in by_pair
    }
    uncut |= {pair for pair, row in by_pair.items() if row["frame_sha256"] in search.uncut} - pairs
    known = set() if derived else search.digests | digests(held | cuts)
    wider = search
    if not derived:
        minted = {mint_content_version(frame_sha256=each) for each in known}
        wider = _Search(
            ids=search.ids | minted | {version for _, version in cuts},
            digests=known,
            uncut=search.uncut | digests(uncut),
        )
    reached = ApiVersions(
        dataset=one.dataset,
        rows_sha256=rows,
        ids=own,
        imported=set().union(*(each.imported for each in datasets)),
        possible=own.union(*(each.possible for each in datasets)),
        bases=bases,
        pairs=pairs,
        mapped=set() if one.api is not None else one.pairs | _with_cuts(mine, one.pairs),
        uncut={each: cast("str | None", by_pair[each]["frame_sha256"]) for each in uncut},
        digests=known,
        uncut_digests=set() if derived else wider.uncut,
        unjudged=_unjudged(mine, pairs, rows_known=rows is not None),
        elsewhere={
            pair: how for pair, how in elsewhere.items() if not derived or how == "not_importable"
        },
        unbound=set(),
        uncovered={spec: why for each in datasets for spec, why in each.uncovered.items()},
    )
    return reached, wider


def api_versions(
    tx: Transaction, version_ids: Sequence[str], *, linked: IdsOf
) -> dict[str, ApiVersions]:
    """What a takedown of each of the v2 `version_ids` reaches behind `/api` (`_reach`). An
    unbound v1 dataset is not found when all it holds is other rows, nor once the row of the version
    is gone and no record of its dataset gives the digest. A version of another dataset with equal rows is not among the pairs."""
    named = list(version_ids)
    if not named:
        return {}
    taken = dict.fromkeys(named, _Taken())
    for row in tx.fetch_all(
        "SELECT id AS version, dataset_id, facts ->> 'rows_sha256' AS rows "
        "FROM datasets.v2_version WHERE id = ANY(%s) "
        "UNION SELECT version_id, dataset_id, NULL FROM datasets.dataset_block "
        "WHERE version_id = ANY(%s) ORDER BY rows NULLS LAST, dataset_id",
        (named, named),
    ):
        version, dataset = cast(str, row["version"]), cast(str, row["dataset_id"])
        one = taken[version]
        taken[version] = replace(
            one,
            dataset=one.dataset or dataset,
            named={*one.named, dataset},
            rows=one.rows or cast("str | None", row["rows"]),
        )
    for row in tx.fetch_all(
        "SELECT new_version, old_dataset, old_version, dataset_id "
        "FROM datasets.pinned_version_map WHERE new_version = ANY(%s)",
        (named,),
    ):
        version, old = cast(str, row["new_version"]), cast(str, row["old_dataset"])
        one, dataset = taken[version], cast(str, row["dataset_id"])
        taken[version] = replace(
            one,
            dataset=one.dataset or dataset,
            named={*one.named, old, dataset},
            pairs={*one.pairs, (old, cast(str, row["old_version"]))},
        )
    return _reach(tx, taken, linked=linked)


def api_family(
    tx: Transaction, dataset_id: str, version: str, *, linked: IdsOf
) -> ApiFamily | None:
    """What a takedown of the v1 `version` of `dataset_id`, named by any of the dataset's ids
    (`linked`), reaches, or `None` when none of them has a record of it. It starts from the version
    that one groups or cuts."""
    stored = {
        (dataset, cast(str, row["content_version"])): row
        for dataset, rows in _records(tx, linked(tx, [dataset_id])[dataset_id].own).items()
        for row in rows
    }
    named = [pair for pair in stored if pair[1] == version]
    if not named:
        return None
    root = min(named, key=lambda pair: (pair[0] != dataset_id, pair))
    while (base := stored[root]["base_content_version"]) is not None:
        if (root[0], base) not in stored:
            break
        root = (root[0], cast(str, base))
    one = _Taken(
        dataset=root[0],
        named={dataset_id},
        rows=cast("str | None", stored[root]["frame_sha256"]),
        api=root[1],
    )
    found = _reach(tx, {root[1]: one}, linked=linked)
    refused, standing = standing_versions(tx, found, linked=linked)
    return ApiFamily(root=root, reached=found[root[1]], refused_in_v2=refused, standing=standing)


def standing_versions(
    tx: Transaction, found: Mapping[str, ApiVersions], *, linked: IdsOf
) -> tuple[list[str], dict[str, Standing]]:
    """What a takedown of the versions of `found` leaves for `/v2` to refuse and for a person to
    take down: the ids a v2 build of the rows would get, those of standing versions left out, and
    every version of either store that can hold the figures and stands outside the closure, each
    with its `Standing`: a v2 one by its `cv_`, a v1 one as `DATASET@VERSION`. A doubtful one, whose
    source was read after the block of the version taken down was lifted, is not among them, since
    the source was corrected by then.

    A v1 dataset that no row binds, and that has no record of the rows, is not found."""
    closed = set().union(*(api.pairs for api in found.values()))
    ids = set().union(*(api.possible for api in found.values()))
    definitions = {
        cast(str, row["spec_id"]): cast(bytes, row["identity_bytes"])
        for row in tx.fetch_all(
            "SELECT spec_id, identity_bytes FROM datasets.spec_registry "
            "WHERE spec_id = ANY(%s) AND identity_version = '2'",
            (sorted(ids),),
        )
    }
    other = {each: other_party_totals(text) for each, text in definitions.items()}
    others = {
        key: {twin for each in api.possible if (twin := other.get(each)) is not None}
        for key, api in found.items()
    }
    lifted = {
        (cast(str, row["version_id"]), cast(str, row["dataset_id"])): cast(
            datetime, row["lifted_at"]
        )
        for row in tx.fetch_all(
            "SELECT version_id, dataset_id, lifted_at FROM datasets.dataset_block "
            "WHERE version_id = ANY(%s) AND lifted_at IS NOT NULL",
            (sorted(found),),
        )
    }
    targets: dict[str, set[tuple[str, str]]] = {}
    pairs = sorted(closed.union(*(api.uncut for api in found.values())))
    for row in tx.fetch_all(
        "SELECT m.old_dataset, m.old_version, m.new_version FROM datasets.pinned_version_map m "
        "JOIN unnest(%s::text[], %s::text[]) AS n(dataset, version) "
        "ON m.old_dataset = n.dataset AND m.old_version = n.version",
        ([each for each, _ in pairs], [each for _, each in pairs]),
    ):
        targets.setdefault(cast(str, row["new_version"]), set()).add(
            (cast(str, row["old_dataset"]), cast(str, row["old_version"]))
        )
    versions = tx.fetch_all(
        "SELECT v.id, v.dataset_id, v.facts ->> 'rows_sha256' AS rows, v.read_at, r.identity_bytes "
        "FROM datasets.v2_version v LEFT JOIN datasets.spec_registry r "
        "ON r.spec_id = v.dataset_id AND r.identity_version = '2' "
        "WHERE (v.dataset_id = ANY(%s) OR v.id = ANY(%s) OR v.facts ->> 'rows_sha256' = ANY(%s)) "
        "AND v.id <> ALL(%s) "
        "AND NOT EXISTS (SELECT 1 FROM datasets.withdrawal w WHERE w.version_id = v.id)",
        (
            sorted(ids.union(*others.values())),
            sorted(targets),
            sorted(
                {digest for api in found.values() for digest in api.digests | api.uncut_digests}
            ),
            sorted(found),
        ),
    )
    left_out = {
        key
        for key, api in found.items()
        if party_totals(definitions.get(api.dataset or "", b"")) == "left_out"
    }
    # The v1 datasets a row binds to one of the same question. Their uncut versions keep the totals.
    asked = {key: found[key].possible | others[key] for key in left_out}
    bound: dict[str, set[str]] = {each: {each} for each in set().union(*asked.values())}
    for row in tx.fetch_all(
        "SELECT DISTINCT dataset_id, old_dataset FROM datasets.pinned_version_map "
        "WHERE dataset_id = ANY(%s)",
        (sorted(bound),),
    ):
        bound[cast(str, row["dataset_id"])].add(cast(str, row["old_dataset"]))
    bindings = linked(tx, set().union(*bound.values()))
    v1_ids = {
        key: set().union(*(bindings[each].own for id_ in asked[key] for each in bound[id_]))
        for key in left_out
    }
    unjudged = {dataset for api in found.values() for dataset, _ in api.unjudged}
    records = _records(tx, unjudged.union(*v1_ids.values()))
    recorded_at = {
        (dataset, row["content_version"]): row["recorded_at"]
        for dataset, stored in records.items()
        for row in stored
    }
    relations: list[tuple[str, Standing]] = []
    v1: list[tuple[tuple[str, str], Relation]] = []
    for key, api in found.items():
        # The dataset and its twin that differs in the party totals alone.
        same_question = api.ids | {other.get(each) for each in api.ids}
        ends = [at for (version, each), at in lifted.items() if version == key and each in api.ids]

        def corrected(read_at: object, ends: Sequence[datetime] = ends) -> bool:
            return any(at <= cast(datetime, read_at) for at in ends)

        for row in versions:
            version, dataset = cast(str, row["id"]), cast(str, row["dataset_id"])
            relation = _relation(
                api,
                dataset,
                cast("str | None", row["rows"]),
                targets.get(version, set()),
                key,
                same_question=dataset in same_question,
            )
            if (
                relation is None
                and dataset in api.possible | others[key]
                and not corrected(row["read_at"])
            ):
                totals = party_totals(cast("bytes | None", row["identity_bytes"]) or b"")
                if totals == ("kept" if key in left_out else "left_out"):
                    relation = "other_party_totals"
                elif (
                    dataset in api.ids
                    and api.rows_sha256 is None
                    and key in {each for _, each in api.bases}
                ):
                    relation = "not_compared:digest"
            if relation is not None:
                relations.append((version, Standing(relation, dataset)))
        v1 += [(pair, "uncut_base") for pair in api.uncut]
        v1 += api.elsewhere.items()
        v1 += [
            (pair, cast(Relation, f"not_compared:{why}"))
            for pair, why in api.unjudged.items()
            if not corrected(recorded_at[pair])
        ]
        if not api.ids:
            relations.append((key, Standing("not_compared:dataset", None)))
        elif api.rows_sha256 is None:
            name = f"{api.dataset}@{key}" if (api.dataset, key) in api.bases else key
            relations.append((name, Standing("not_searched:digest", api.dataset)))
        v1 += [
            ((dataset, cast(str, row["content_version"])), "other_party_totals")
            for dataset in v1_ids.get(key, ())
            for row in records.get(dataset, ())
            if row["base_content_version"] is None and not corrected(row["recorded_at"])
        ]
    gone = closed | revoked_pairs(tx, {pair for pair, _ in v1})
    relations += [
        ("@".join(pair), Standing(relation, pair[0])) for pair, relation in v1 if pair not in gone
    ]
    # The first relation of a version is the surest one.
    standing: dict[str, Standing] = {}
    for name, how in sorted(
        relations, key=lambda each: (_RELATIONS.index(each[1].relation), each[0])
    ):
        standing.setdefault(name, how)
    built = set().union(*(api.v2_versions for api in found.values()))
    return sorted(built - found.keys() - standing.keys()), standing


def _relation(
    api: ApiVersions,
    dataset: str,
    rows: str | None,
    mapped: Set[tuple[str, str]],
    version: str,
    *,
    same_question: bool,
) -> Relation | None:
    """What a recorded digest or a map row says of a v2 version of `dataset` with `rows`, to which
    the map maps the v1 pairs `mapped`, beside `version`, taken down with what `api` has.
    `same_question` says that `dataset` is that of `version` or its twin with the other party
    totals. Equal rows of a derived version say nothing: the same sum can come from sound inputs."""
    if mapped & api.bases:
        return "same_rows"
    if rows is not None:
        # The id of a v1 version with no digest can be the one its rows give.
        same = (rows == api.rows_sha256 and rows in api.digests) or (
            api.rows_sha256 is None and mint_content_version(frame_sha256=rows) == version
        )
        if not same_question and (same or rows in api.digests | api.uncut_digests):
            return "other_source"
        if same:
            return "same_rows"
        if rows in api.digests:
            return "cut"
        if rows in api.uncut_digests or rows in api.uncut.values():
            return "uncut_base"
    if mapped & api.pairs:
        return "cut"
    return "uncut_base" if mapped & api.uncut.keys() else None


def legacy_content_versions(
    tx: Transaction, version_ids: Sequence[str], *, linked: IdsOf
) -> list[str]:
    """The website cache tags of the v1 versions that hold the rows of the v2 `version_ids`
    (`api_versions`)."""
    found = api_versions(tx, version_ids, linked=linked)
    return sorted({version for each in found.values() for _, version in each.pairs})


def version_references(
    tx: Transaction, version_ids: Sequence[str], *, linked: IdsOf
) -> set[VersionReference]:
    """Every reference that names one of the v2 `version_ids`: the `cv_` itself, and each v1 pair
    that holds its rows (`api_versions`), under every id of its dataset."""
    return set().union(*references_by_version(tx, version_ids, linked=linked).values())


def references_by_version(
    tx: Transaction, version_ids: Sequence[str], *, linked: IdsOf
) -> dict[str, set[VersionReference]]:
    """The references of each of the v2 `version_ids`, as `version_references` reads them."""
    return {
        version: {version, *api.references(api.pairs)}
        for version, api in api_versions(tx, version_ids, linked=linked).items()
    }


def withdrawn_references(
    tx: Transaction, references: Set[VersionReference]
) -> set[VersionReference]:
    """The `references` that name a withdrawn version. A `cv_` is withdrawn when it has a
    `withdrawal` row. A v1 pair is when the pair, or the version it groups or cuts, is revoked
    (`datasets.version_revocation`) or is mapped to a withdrawn version. As for a v1 read, a
    pair under a posted id is also looked up under each served id bound to it."""
    versions = sorted(ref for ref in references if isinstance(ref, str))
    pairs = sorted(ref for ref in references if not isinstance(ref, str))
    found: set[VersionReference] = set()
    if versions:
        rows = tx.fetch_all(
            "SELECT version_id FROM datasets.withdrawal WHERE version_id = ANY(%s)", (versions,)
        )
        found.update(cast(str, row["version_id"]) for row in rows)
    if pairs:
        datasets, old_versions = zip(*pairs, strict=True)
        rows = tx.fetch_all(
            """
            WITH frame AS (
                SELECT dataset, version FROM unnest(%s::text[], %s::text[]) AS f(dataset, version)
            ), subject AS (
                SELECT dataset, version, dataset AS id FROM frame
                UNION SELECT f.dataset, f.version, a.served_spec_id
                FROM frame f JOIN datasets.spec_alias a ON a.posted_spec_id = f.dataset
            ), held AS (
                SELECT dataset, version, id, version AS held_version FROM subject
                UNION SELECT s.dataset, s.version, s.id, r.base_content_version
                FROM subject s JOIN subject o USING (dataset, version)
                JOIN datasets.version_record r
                    ON r.subject_id = o.id AND r.content_version = o.version
                WHERE r.base_content_version IS NOT NULL
            )
            SELECT DISTINCT dataset, version FROM held h
            WHERE EXISTS (
                SELECT 1 FROM datasets.version_revocation x
                WHERE x.subject_id = h.id AND x.content_version = h.held_version
            ) OR EXISTS (
                SELECT 1 FROM datasets.pinned_version_map m
                JOIN datasets.withdrawal w ON w.version_id = m.new_version
                WHERE m.old_version = h.held_version
                AND (m.old_dataset = h.id OR m.dataset_id = h.id)
            )
            """,
            (list(datasets), list(old_versions)),
        )
        found.update((cast(str, row["dataset"]), cast(str, row["version"])) for row in rows)
    return found


def revoked_pairs(tx: Transaction, pairs: Set[tuple[str, str]]) -> set[tuple[str, str]]:
    """Those of the v1 `pairs` that have a revocation of their own."""
    if not pairs:
        return set()
    datasets, versions = zip(*sorted(pairs), strict=True)
    rows = tx.fetch_all(
        "SELECT x.subject_id, x.content_version FROM datasets.version_revocation x "
        "JOIN unnest(%s::text[], %s::text[]) AS n(dataset, version) "
        "ON x.subject_id = n.dataset AND x.content_version = n.version",
        (list(datasets), list(versions)),
    )
    return {(cast(str, row["subject_id"]), cast(str, row["content_version"])) for row in rows}


def revoked_unwithdrawn(tx: Transaction) -> list[PinnedPair]:
    """Every revoked v1 pair the map maps to a v2 version with no withdrawal, by version: v1
    does not serve the pair, and v2 serves its kept version."""
    rows = tx.fetch_all(
        "SELECT r.subject_id, r.content_version, m.new_version FROM datasets.version_revocation r "
        "JOIN datasets.pinned_version_map m "
        "ON m.old_dataset = r.subject_id AND m.old_version = r.content_version "
        "WHERE NOT EXISTS (SELECT 1 FROM datasets.withdrawal w WHERE w.version_id = m.new_version) "
        "ORDER BY m.new_version, r.subject_id, r.content_version"
    )
    return [
        PinnedPair(
            cast(str, row["subject_id"]),
            cast(str, row["content_version"]),
            cast(str, row["new_version"]),
        )
        for row in rows
    ]


__all__ = [
    "ApiFamily",
    "ApiVersions",
    "PinnedMapping",
    "PinnedPair",
    "Relation",
    "Standing",
    "api_family",
    "api_versions",
    "get_pinned_mapping",
    "insert_pinned_mapping",
    "legacy_content_versions",
    "pinned_version_under",
    "revoke_api_versions",
    "revoke_pairs",
    "revoke_pinned_pairs",
    "revoked_pairs",
    "revoked_unwithdrawn",
    "standing_versions",
]
