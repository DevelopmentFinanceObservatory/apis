"""What a takedown closes, and what it only names.

Two rules decide the two. A takedown is not to close a sound version, so `_closed` takes a
version only on proof. `standing_versions` names every other version that a digest, a record or the
question ties to a closed one, for a person to read.

Both compare versions by the digest of their rows. The rows of a base version hold the variable,
the places, the year, the value, the unit, the measurement method and the provenance, so two base
versions with a row and equal digests hold the same figures of the same source. Every empty frame
with the same columns has one digest, and a sum comes from sound inputs too, so equal digests of
two empty versions or of two derived ones prove nothing. A cut of a base version, and a grouping
that selects one variable of it, hold some of its rows as they are. So a base version with the
digest of a recorded version that has a base holds rows of that base. `causes` says why each id is
closed, which decides what a lift frees (`takedown_causes`). Every function runs inside a caller's
`Transaction`."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence, Set
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Any, Literal, NamedTuple, cast, get_args

from dfo_frame_grammar import mint_content_version

from dfo_apis.stores.database.dataset_blocks import DatasetIds, IdsOf
from dfo_apis.stores.database.ops_proofs import trace_frames
from dfo_apis.stores.database.pinned_map import VersionReference
from dfo_apis.stores.database.store import Transaction
from dfo_apis.stores.database.takedown_causes import Cause, pair_name
from dfo_apis.stores.database.version_id import other_party_totals, party_totals
from dfo_apis.stores.database.withdrawals import base_version_ids, has_figures

type Pair = tuple[str, str]
"""A v1 version: its dataset and its content version."""

type Relation = Literal[
    "same_rows",
    "cut",
    "uncut_base",
    "equal_digest",
    "other_party_totals",
    "not_compared:digest",
    "not_compared:base",
    "not_compared:version",
    "not_compared:dataset",
    "not_searched:digest",
    "same_content",
    "some_rows",
    "not_compared:rows",
    "not_compared:record",
    "not_compared:sums",
]
"""How a version that stands is tied to one taken down.

- `same_rows`: it has the rows, whatever its dataset, since each row names its source.
- `cut`: it has the rows of a recorded cut, or of a grouping that selects some of the rows.
- `uncut_base`: a recorded cut of it has the rows.
- `equal_digest`: it shares a digest that proves nothing: that of a derived version, or one that no
  record says to have a row and a provenance (`withdrawals.has_figures`).
- `other_party_totals`: a version of the twin with other rows. It has the same figures by country,
  and nothing recorded says whether they are those taken down.
- `not_compared`: a version of the dataset that could not be compared. `digest`: it, or the v1
  version taken down, has no digest of its rows. `base`: the version it groups or cuts has none, or
  no record. `version`: the digest of the rows withdrawn is not known. `dataset` stands for the
  version taken down itself: no row names its dataset, so no v1 version was looked for.
- `not_searched:digest` stands for the versions of one dataset that are closed and have no digest of
  their rows on record, so equal rows of another dataset could not be looked for. It is named by one
  of them, the version taken down if that is one.
- `same_content`: its dataset is another one of the same content, such as the same table in another
  unit, and it read the same source (`same_data`). Its rows differ, so none of them clears it, and
  it can be sound when only a conversion was wrong.

The last four are given by the comparison of stored rows (`maintenance.overlaps`), and no digest
or record leads to them.

- `some_rows`: at least one of the withdrawn rows is among its own.
- `not_compared:rows`: its rows, or those withdrawn, could not be read to the end, or could not
  settle it: a row of it can be a withdrawn figure in another unit, say.
- `not_compared:record`: something public names it and no store has a record of it.
- `not_compared:sums`: it has none of the withdrawn rows, and that does not clear it, since a sum can
  hold a figure that no row shows. It is made of others, and a base version under it is not proved
  clean or, for a v1 one, was not looked at. Or the version taken down was made from it, or is itself
  made of others with none of its base versions taken down."""

_RELATIONS: tuple[Relation, ...] = get_args(Relation.__value__)

TO_BE_TAKEN_DOWN: frozenset[Relation] = frozenset({"same_rows", "cut", "uncut_base"})
"""The relations of a version that cannot be accepted. One of any other can be sound."""


class Standing(NamedTuple):
    """How a version that stands is related to one taken down, and its `dataset` when a row has it.
    `versions` is how many a `not_searched:digest` stands for."""

    relation: Relation
    dataset: str | None
    versions: int = 1


@dataclass(frozen=True)
class ApiVersions:
    """What a takedown of one version closes behind `/api` (`_closed`).

    `dataset` is the version's own, `None` when no row names it, and `rows_sha256` the digest of
    its rows, `None` when no row has it. `token` is the id v1 mints from that digest, or the id of a
    v1 version with none. `derived` says that the version is made of others, and `api` that it is a
    v1 one. `pairs` are the v1 pairs closed, `mapped` those the version map binds to the version,
    with what groups or cuts one, and `bases` those that no other closed pair is the base of.
    `tokens` has the token of the version and of each pair, with its digest, and `held` the token of
    each pair that has a record, with the pair it groups or cuts.

    `ids` are the dataset's ids, those of each closed v1 dataset that shares one among them, and
    `imported` those of them that a definition alone gives. `owners` are the ids of each closed v1
    dataset, and `possible` every id one of these can have. `refused_by` has, for the token of the
    rows and of each recorded part of them, the ids that a v2 build of those gets, under a `possible` id only when `figures`: a
    record says what the rows are (`has_figures`). `unbound` are the v1 datasets that import to the
    version's dataset and that no row binds to it, and `uncovered` the v1 ids whose v2 ids are not
    known, with why."""

    dataset: str | None
    rows_sha256: str | None
    token: str | None
    derived: bool
    api: bool
    pairs: Set[Pair]
    mapped: Set[Pair]
    bases: Set[Pair]
    tokens: Mapping[str, str | None]
    held: Mapping[Pair, tuple[str, Pair | None]]
    ids: Set[str]
    imported: Set[str]
    owners: Mapping[str, Set[str]]
    refused_by: Mapping[str, Set[str]]
    possible: Set[str]
    figures: bool
    unbound: Set[str]
    uncovered: Mapping[str, str]

    @property
    def refused(self) -> set[str]:
        """Every id of `refused_by`."""
        return set().union(*self.refused_by.values())

    @property
    def recorded(self) -> set[str]:
        """The names of the `pairs` that have a record. The version map alone knows any other, which
        `/api` has nothing to serve or to revoke for."""
        return set(map(pair_name, self.held))

    def references(self, pairs: Set[Pair] | None = None) -> set[VersionReference]:
        """The forms stored content names `pairs` by, or all it has, one under each id."""
        return {
            (each, version)
            for dataset, version in (self.pairs if pairs is None else pairs)
            for each in {dataset, *self.ids, *self.owners.get(dataset, ())}
        }


@dataclass(frozen=True)
class ApiFamily:
    """What a takedown of one v1 version reaches (`api_family`): `named`, the pair the operator gave,
    `root`, that pair or the one it groups or cuts, what it `reached`, the ids `refused_in_v2`, and the versions `standing`, both
    as `standing_versions` gives them. `left` are the ids that a repeated takedown leaves
    public (`takedown.left_public`), which `refused_in_v2` leaves out and `ids` has."""

    named: Pair
    root: Pair
    reached: ApiVersions
    refused_in_v2: Sequence[str]
    standing: Mapping[str, Standing]
    left: Set[str] = frozenset()

    @property
    def ids(self) -> set[str]:
        """Every id that the takedown closes, those of `left` among them."""
        pairs = {self.named, self.root, *self.reached.pairs}
        return {*map(pair_name, pairs), *self.refused_in_v2, *self.left}

    @property
    def causes(self) -> set[Cause]:
        """Why the takedown closes each version (`causes`)."""
        return causes(
            {self.root[1]: self.reached},
            self.root[1],
            name=pair_name(self.root),
            named={self.named},
        )

    @property
    def blocked(self) -> set[Pair]:
        """The (dataset, version) pairs a takedown blocks: the `bases` of the dataset, and each id
        that the import alone gives (`DatasetIds.imported`)."""
        rows = self.reached.rows_sha256
        blocked = {pair for pair in self.reached.bases if pair[0] in self.reached.ids}
        for each in self.reached.imported:
            minted = [] if rows is None else base_version_ids([each], rows)
            blocked |= {(each, version) for version in minted or [self.root[1]]}
        return blocked


@dataclass(frozen=True)
class _Row:
    """A stored version. `base` is the v1 version it groups or cuts, and `summed` whether it is a
    grouping, `None` when no record says, or for a v2 one whether it is made of others. `rows` is the
    number of its rows, `None` when no record says, and `figures` is `has_figures`. `trace` has
    what it records of the sources its rows were read from. `refused` says that it is revoked or
    withdrawn."""

    dataset: str
    version: str
    digest: str | None
    base: str | None
    summed: bool | None
    rows: int | None
    figures: bool
    v2: bool
    refused: bool
    trace: Mapping[str, object] = field(compare=False)

    @property
    def pair(self) -> Pair:
        return self.dataset, self.version

    @property
    def name(self) -> str:
        return self.version if self.v2 else "@".join(self.pair)

    @cached_property
    def token(self) -> str:
        """The id v1 mints from the rows. A v1 record without a digest has no other sign of them,
        and a v2 one without has its own id, which no v1 record has."""
        if self.digest is None:
            return self.version
        return mint_content_version(frame_sha256=self.digest)

    @cached_property
    def is_base(self) -> bool:
        """Whether it is a base version: a v1 one of a `spec_` dataset with no base, or a v2 one
        made of no other whose id its rows make."""
        if self.v2:
            made = [] if self.digest is None else base_version_ids([self.dataset], self.digest)
            return self.version in made and not self.summed
        return self.base is None and self.dataset.startswith("spec_")

    @property
    def mislabelled(self) -> bool:
        """Whether it is a v2 version made of no other whose recorded digest, if any, does not make
        its id. The id is the hash of its rows, so the digest is the one that is wrong."""
        return self.v2 and not self.summed and not self.is_base

    @property
    def is_part(self) -> bool:
        """Whether it can hold rows of a base version as they are: it is one, or has one."""
        return self.is_base or self.base is not None


class _Stored:
    """The versions of both stores read so far, by name, with the `ids` of each v1 dataset among
    them. `frames` are the tokens that a base version or a recorded cut of one has, `figures` those
    of a version that `has_figures`, and `empty` those of one recorded to have no row."""

    def __init__(self, tx: Transaction, linked: IdsOf) -> None:
        self._tx, self._linked = tx, linked
        self.api: dict[Pair, _Row] = {}
        self.v2: dict[str, _Row] = {}
        self.ids: dict[str, DatasetIds] = {}
        self.digests: dict[str, str] = {}
        self.frames: set[str] = set()
        self.figures: set[str] = set()
        self.empty: set[str] = set()
        self._asked: set[object] = set()

    def link(self, datasets: Iterable[str]) -> None:
        if missing := set(datasets) - self.ids.keys():
            self.ids |= self._linked(self._tx, missing)

    def load_versions(
        self, datasets: Iterable[str] = (), tokens: Iterable[str] = (), versions: Iterable[str] = ()
    ) -> bool:
        """Read every version of `datasets`, each v2 one of `versions`, and every one that has one
        of `tokens`, a v1 one with the rest of its dataset. A v2 one with no digest is read each
        time, since its id alone says what its rows are. Return whether there was one to look for."""
        looked_for = {(token, self.digests.get(token)) for token in tokens}
        asked = {*datasets, *versions, *looked_for} - self._asked
        self._asked |= asked
        minted = sorted({token for token, _ in looked_for & asked})
        digests = sorted({digest for _, digest in looked_for & asked if digest is not None})
        ids, named = sorted(asked.intersection(versions)), sorted(asked.intersection(datasets))
        if not asked:
            return False
        for fields in self._tx.fetch_all(
            f"""
            SELECT subject_id AS dataset, content_version AS version,
                COALESCE(frame_sha256, (SELECT v.facts ->> 'rows_sha256'
                    FROM datasets.pinned_version_map m JOIN datasets.v2_version v
                    ON v.id = m.new_version WHERE m.old_dataset = r.subject_id
                    AND m.old_version = r.content_version)) AS digest,
                base_content_version AS base, frame_summed AS summed,
                (r.coverage ->> 'rows')::numeric::bigint AS rows, {has_figures("r.coverage", "r.trace")} AS figures,
                false AS v2, EXISTS (SELECT 1 FROM datasets.version_revocation x
                    WHERE x.subject_id = r.subject_id AND x.content_version = r.content_version) AS refused,
                r.trace -> 'facets' AS facets, r.trace -> 'components' AS components
            FROM datasets.version_record r WHERE subject_id IN (SELECT unnest(%s::text[])
                UNION SELECT subject_id FROM datasets.version_record
                WHERE content_version = ANY(%s) OR frame_sha256 = ANY(%s)
                UNION SELECT m.old_dataset FROM datasets.pinned_version_map m
                JOIN datasets.v2_version v ON v.id = m.new_version
                WHERE v.facts ->> 'rows_sha256' = ANY(%s))
            UNION ALL SELECT dataset_id, id, facts ->> 'rows_sha256', NULL, inputs <> '{{}}'::jsonb,
                (facts #>> '{{coverage,rows}}')::numeric::bigint,
                {has_figures("v.facts -> 'coverage'", "v.manifest -> 'trace'")},
                true, EXISTS (SELECT 1 FROM datasets.withdrawal w WHERE w.version_id = v.id),
                v.manifest #> '{{trace,facets}}', v.manifest #> '{{trace,components}}'
            FROM datasets.v2_version v
            WHERE dataset_id = ANY(%s) OR id = ANY(%s) OR facts ->> 'rows_sha256' = ANY(%s)
                OR facts ->> 'rows_sha256' IS NULL
            """,
            (named, minted, digests, digests, named, ids, digests),
        ):
            told = cast("dict[str, Any]", dict(fields))
            trace = {"facets": told.pop("facets") or (), "components": told.pop("components") or ()}
            self._add(_Row(**told, trace=trace))
        self._read_ids()
        self.link(dataset for dataset, _ in self.api if dataset.startswith("spec_"))
        return True

    def _add(self, row: _Row) -> None:
        if row.v2:
            self.v2[row.version] = row
        else:
            self.api[row.pair] = row
        if row.digest is not None:
            self.digests[row.token] = row.digest
        if row.is_base or row.summed is False:
            self.frames.add(row.token)
        if row.figures:
            self.figures.add(row.token)
        if row.rows == 0:
            self.empty.add(row.token)

    def _read_ids(self) -> None:
        """Give each `mislabelled` version the known digest that makes its id, if one does."""
        for row in [each for each in self.v2.values() if each.mislabelled]:
            for digest in set(self.digests.values()):
                if row.version in base_version_ids([row.dataset], digest):
                    self._add(replace(row, digest=digest))

    def base_token(self, row: _Row) -> str | None:
        """The token of the version that `row` groups or cuts, its id when it has no record."""
        stored = self.api.get((row.dataset, row.base or ""))
        return row.base if stored is None else stored.token

    def ties(self) -> dict[str, list[tuple[str, Relation]]]:
        """The tokens tied to each one by a record that has a base: its own and that of the base,
        each with what it is to the other. A grouping ties the two when a base version has its
        digest, since it then holds rows of its base as they are. No tie leads to or from an empty
        frame, which every dataset can have."""
        found: dict[str, list[tuple[str, Relation]]] = {}
        for row in self.api.values():
            base = self.base_token(row)
            if base is None or (row.summed and row.token not in self.frames):
                continue
            if not {base, row.token} & self.empty:
                found.setdefault(base, []).append((row.token, "cut"))
                found.setdefault(row.token, []).append((base, "uncut_base"))
        return found


@dataclass(frozen=True)
class _Root:
    """A version taken down: its `dataset`, every id a row gives that (`named`), the v1 datasets of
    the pairs mapped to it (`mapped_from`), and the v1 `pairs` closed with it from the start: those
    the version map binds to a v2 one, or the `api` one itself. `ids` are all of the dataset's, and `names` those of its content as the version read it."""

    dataset: str | None = None
    named: Set[str] = frozenset()
    mapped_from: Set[str] = frozenset()
    pairs: Set[Pair] = frozenset()
    api: bool = False
    digest: str | None = None
    token: str | None = None
    derived: bool = False
    ids: Set[str] = frozenset()
    names: Set[str] = frozenset()


def _closed(stored: _Stored, root: _Root) -> set[Pair]:
    """The v1 versions a takedown of `root` closes for good. One is closed only when

    1. it is the version named, or one that the version map binds to exactly that;
    2. its record says that it groups or cuts a closed one;
    3. it is a base version or a cut of one, its digest is that of a closed base version or of a
       recorded part of one, and its definition can have the dataset of that
       (`DatasetIds.possible`) or has its content (`DatasetIds.names`), each as the version with
       the rows read it, since the latest one can have read another source. When no record
       says that the rows are figures of one source (`has_figures`), as for an empty frame, the
       dataset has to be its own (`DatasetIds.own`).

    What it closes closes others in the same way. A derived version is closed by the first two alone:
    the same sum can come from sound inputs. A v2 version is closed by its own takedown or by that
    of one of its inputs (`v2_versions.derived_from`)."""
    closed = set(root.pairs)
    owners: dict[str, set[str]] = {}
    if root.token is not None and not (root.api or root.derived):
        owners[root.token] = {*root.ids, *root.names}
    size = -1
    while size != (size := len(closed) + sum(map(len, owners.values()))):
        for row in stored.api.values():
            if (row.dataset, row.base) in closed:
                closed.add(row.pair)
            elif row.token in owners and row.is_part and not row.summed:
                its = stored.ids[row.dataset]
                names = its.names(row.trace)
                can_have = its.possible | names if row.token in stored.figures else its.own
                if row.token in stored.frames and can_have & owners[row.token]:
                    closed.add(row.pair)
            if row.pair in closed and row.is_part:
                its = stored.ids[row.dataset]
                owners.setdefault(row.token, set()).update(its.own | its.names(row.trace))
    return closed


def _reached(stored: _Stored, root: _Root) -> ApiVersions:
    """What `_closed` gives for `root`, with the ids that go with it."""
    pairs = _closed(stored, root)
    rows = [stored.api[pair] for pair in pairs if pair in stored.api]
    owners = {row.dataset: stored.ids[row.dataset] for row in rows if row.dataset in stored.ids}
    ids, group = set(root.ids), [stored.ids[each] for each in root.named if each in stored.ids]
    # A dataset found by its rows can lead to another one by an id of its own.
    while more := [its for its in owners.values() if its.own & ids and not its.own <= ids]:
        ids.update(*(its.own for its in more))
    group += [its for its in owners.values() if its.own & ids]
    possible = ids.union(*(its.possible for its in (*group, *owners.values())))
    tokens = {row.token: stored.digests.get(row.token) for row in rows}
    parts = {row.token for row in rows if row.is_part}
    if root.token is not None:
        tokens[root.token] = root.digest or stored.digests.get(root.token)
        parts |= set() if root.derived else {root.token}
    refused_by = {
        token: set(base_version_ids(possible if token in stored.figures else ids, digest))
        for token in parts
        if (digest := tokens[token]) is not None
    }
    mapped = set() if root.api else set(root.pairs)
    while cuts := {row.pair for row in rows if (row.dataset, row.base) in mapped} - mapped:
        mapped |= cuts
    return ApiVersions(
        dataset=root.dataset,
        rows_sha256=None if root.token is None else tokens[root.token],
        token=root.token,
        derived=root.derived,
        api=root.api,
        pairs=pairs,
        mapped=mapped,
        bases=pairs - {row.pair for row in rows if (row.dataset, row.base) in pairs},
        tokens=tokens,
        held={
            row.pair: (row.token, None if row.base is None else (row.dataset, row.base))
            for row in rows
        },
        ids=ids,
        imported=set().union(*(its.imported for its in group)),
        owners={dataset: its.own for dataset, its in owners.items()},
        refused_by=refused_by,
        possible=ids if root.derived else possible,
        figures=bool(parts & stored.figures),
        unbound={each for each, its in owners.items() if its.own & root.ids} - root.ids,
        uncovered={spec: why for its in group for spec, why in its.uncovered.items()},
    )


def _reach(tx: Transaction, stored: _Stored, roots: Mapping[str, _Root]) -> dict[str, ApiVersions]:
    """The `ApiVersions` of each of `roots`, by its id. Each closed version can have a digest that
    was not looked for, so the search ends when none is new."""
    stored.link(set().union(*(root.named | root.mapped_from for root in roots.values())))
    own = {
        key: set().union(*(stored.ids[each].own for each in root.named | root.mapped_from))
        for key, root in roots.items()
    }
    stored.load_versions(datasets=set().union(*own.values()), versions={*roots})
    ready: dict[str, _Root] = {}
    for key, root in roots.items():
        row = stored.api[cast(str, root.dataset), key] if root.api else stored.v2.get(key)
        derived = row is not None and row.v2 and not row.is_base
        digest = None if row is None else row.digest
        trace: Mapping[str, object] = {} if row is None else row.trace
        if digest is None and not root.api:
            # Once the row is gone, a record of the dataset has the digest that makes the id.
            held = {each.digest for each in stored.api.values() if each.dataset in own[key]}
            digest = next((d for d in held if d and key in base_version_ids(own[key], d)), None)
        token = key if digest is None else mint_content_version(frame_sha256=digest)
        # A grouping mapped to a derived version is of the dataset of its own base.
        named = root.named if derived else root.named | root.mapped_from
        ready[key] = replace(
            root,
            named=named,
            digest=digest,
            token=token if root.api or digest is not None else None,
            derived=derived,
            ids=set().union(*(stored.ids[each].own for each in named)),
            names=set().union(*(stored.ids[each].names(trace) for each in named)),
        )
        if digest is not None:
            stored.digests[token] = digest
    while True:
        found = {key: _reached(stored, root) for key, root in ready.items()}
        if not stored.load_versions(tokens=set().union(*(each.tokens for each in found.values()))):
            break
    rows = tx.fetch_all(
        "SELECT n.id FROM unnest(%s::text[]) AS n(id) WHERE NOT EXISTS "
        "(SELECT 1 FROM datasets.spec_definition d WHERE d.spec_id = n.id) AND NOT EXISTS "
        "(SELECT 1 FROM datasets.spec_registry r WHERE r.spec_id = n.id "
        "AND r.identity_version = '2')",
        (sorted(set().union(*(each.owners.keys() & each.ids for each in found.values()))),),
    )
    # The v2 ids of a v1 dataset are worked out from its definition.
    undefined = {cast(str, row["id"]): "no_definition" for row in rows}
    for key, each in found.items():
        unknown = {
            spec: why for spec, why in undefined.items() if spec in each.owners.keys() & each.ids
        }
        found[key] = replace(each, uncovered={**each.uncovered, **unknown})
    return found


def api_versions(
    tx: Transaction, version_ids: Sequence[str], *, linked: IdsOf
) -> dict[str, ApiVersions]:
    """What a takedown of each of the v2 `version_ids` closes behind `/api` (`_closed`). Once the row
    of a version is gone, its rows are found by the version map, or by a record of its dataset
    whose digest makes its id."""
    named = list(version_ids)
    if not named:
        return {}
    roots = dict.fromkeys(named, _Root())
    for row in tx.fetch_all(
        "SELECT id AS version, dataset_id, NULL AS old_dataset, NULL AS old_version "
        "FROM datasets.v2_version WHERE id = ANY(%s) UNION SELECT version_id, dataset_id, NULL, "
        "NULL FROM datasets.dataset_block WHERE version_id = ANY(%s) UNION SELECT new_version, "
        "dataset_id, old_dataset, old_version FROM datasets.pinned_version_map "
        "WHERE new_version = ANY(%s) ORDER BY old_dataset NULLS FIRST, dataset_id",
        (named, named, named),
    ):
        version, dataset = cast(str, row["version"]), cast(str, row["dataset_id"])
        old = cast("str | None", row["old_dataset"])
        root = roots[version]
        roots[version] = replace(
            root,
            dataset=root.dataset or dataset,
            named=root.named | {dataset},
            mapped_from=root.mapped_from | ({old} if old else set()),
            pairs=root.pairs | ({(old, cast(str, row["old_version"]))} if old else set()),
        )
    return _reach(tx, _Stored(tx, linked), roots)


def api_family(
    tx: Transaction, dataset_id: str, version: str, *, linked: IdsOf
) -> ApiFamily | None:
    """What a takedown of the v1 `version` of `dataset_id`, named by any of the dataset's ids
    (`linked`), reaches, or `None` when none of them has a record of it. It starts from the version
    that one groups or cuts."""
    stored = _Stored(tx, linked)
    stored.link([dataset_id])
    own = stored.ids[dataset_id].own
    stored.load_versions(datasets=own)
    named = [pair for pair in stored.api if pair[1] == version and pair[0] in own]
    if not named:
        return None
    root = asked = min(named, key=lambda pair: (pair[0] != dataset_id, pair))
    while (base := stored.api[root].base) is not None and (root[0], base) in stored.api:
        root = (root[0], base)
    one = _Root(dataset=root[0], named={dataset_id}, pairs={root}, api=True)
    found = _reach(tx, stored, {root[1]: one})
    refused, standing = standing_versions(tx, found, linked=linked)
    return ApiFamily(
        named=asked,
        root=root,
        reached=found[root[1]],
        refused_in_v2=refused,
        standing=standing,
    )


def causes(
    found: Mapping[str, ApiVersions], root: str, *, name: str, named: Set[Pair] = frozenset()
) -> set[Cause]:
    """Why the takedown of `root`, called `name`, closes each id it does: the versions of `found`,
    `root` and those derived from it, with the v1 pairs and the v2 ids each closes. `named` are the
    v1 pairs the operator gave.

    An id is closed for its `rows` when it is a version named, or has the rows of one or of any
    closed version that groups or cuts no closed one. It is closed as `made_from` the root when it
    is derived from it, or groups or cuts a closed version. A build of such an id knows the version
    it is made from, and is refused while that is withdrawn. Nothing but its own withdrawal refuses
    a build of `rows`, nor a v2 build of a cut whose uncut rows are not withdrawn under the same
    ids, as when their digest is not known: its id is closed for its `rows` too. One id can be
    closed for both."""
    held = {pair: how for api in found.values() for pair, how in api.held.items()}
    cuts = {pair for pair, (_, base) in held.items() if base in held}
    outright = {held[pair][0] for pair in held if pair not in cuts or pair in named}
    if (own := found[root].token) is not None:
        outright.add(own)
    cut_tokens = {held[pair][0] for pair in cuts}
    closed: set[Cause] = set()
    for version, api in found.items():
        derived = version != root
        if not api.api:
            closed.add(Cause(version, name, "made_from" if derived else "rows"))
        uncut = {token for pair, (token, _) in api.held.items() if pair not in cuts}
        if api.token is not None:
            uncut.add(api.token)
        # How many ids the uncut rows are withdrawn under in v2. Each version is refused under the
        # dataset's ids, or under all it can have, so a cut under more ids than its base is not
        # guarded under each.
        guarded = min((len(api.refused_by.get(token, ())) for token in uncut), default=0)
        ids = [
            (pair_name(pair), token in outright, pair in cuts)
            for pair, (token, _) in api.held.items()
        ]
        ids += [
            (each, token in outright or len(refused) > guarded, token in cut_tokens)
            for token, refused in api.refused_by.items()
            for each in refused
        ]
        for each, has_rows, cut in ids:
            if has_rows:
                closed.add(Cause(each, name, "rows"))
            if cut or derived:
                closed.add(Cause(each, name, "made_from"))
    return closed


def _tied(stored: _Stored, api: ApiVersions) -> dict[str, tuple[Relation, bool]]:
    """Every token that a closed version of `api` has, or that `_Stored.ties` leads to from one, with
    the relation of the versions that have it, and whether that holds in every dataset. The first
    pass follows the digests that prove equal figures. The second follows those whose rows no record
    describes, which prove them in one dataset alone, and what the last adds is an `equal_digest`."""
    ties, frames = stored.ties(), stored.frames - ({api.token} if api.derived else set())
    found: dict[str, tuple[Relation, bool]] = {}
    for allowed in (sure := frames & stored.figures, frames - stored.empty, None):
        for token in api.tokens.keys() - found.keys():
            if allowed is None:
                found[token] = "equal_digest", False
            elif token in allowed:
                found[token] = "same_rows" if token == api.token else "cut", allowed is sure
        reached = list(found)
        for token in reached:
            for other, relation in ties.get(token, ()):
                if other not in found and (allowed is None or other in allowed):
                    found[other] = "equal_digest" if allowed is None else relation, allowed is sure
                    reached.append(other)
    return found


@dataclass(frozen=True)
class _Question:
    """What asks the same as one version taken down, for the versions that can hold its figures
    under other rows. `twins` are the v2 datasets that differ from one of its `possible` ones in
    the party totals alone. `left_out` says that it leaves
    the party totals out, and `with_totals` are then the v1 datasets a row binds to one of these,
    whose uncut versions keep them."""

    twins: Set[str]
    left_out: bool
    with_totals: Set[str]


def _questions(
    tx: Transaction, stored: _Stored, found: Mapping[str, ApiVersions]
) -> tuple[dict[str, _Question], dict[str, bytes]]:
    """The `_Question` of each version of `found`, and the canonical v2 definitions read."""
    definitions = _definitions(tx, set().union(*(api.possible for api in found.values())))
    other = {each: other_party_totals(text) for each, text in definitions.items()}
    twins = {
        key: {twin for each in api.possible if (twin := other.get(each)) is not None}
        for key, api in found.items()
    }
    left_out = {
        key
        for key, api in found.items()
        if party_totals(definitions.get(api.dataset or "", b"")) == "left_out"
    }
    asked = {key: found[key].possible | twins[key] for key in left_out}
    bound: dict[str, set[str]] = {each: {each} for each in set().union(*asked.values())}
    for row in tx.fetch_all(
        "SELECT DISTINCT dataset_id, old_dataset FROM datasets.pinned_version_map "
        "WHERE dataset_id = ANY(%s)",
        (sorted(bound),),
    ):
        bound[cast(str, row["dataset_id"])].add(cast(str, row["old_dataset"]))
    stored.link(set().union(*bound.values()))
    questions = {
        key: _Question(
            twins=twins[key],
            left_out=key in left_out,
            with_totals=set().union(
                *(stored.ids[old].own for each in asked.get(key, ()) for old in bound[each])
            ),
        )
        for key, api in found.items()
    }
    return questions, definitions | _definitions(tx, set().union(*twins.values()))


def _definitions(tx: Transaction, datasets: Set[str]) -> dict[str, bytes]:
    return {
        cast(str, row["spec_id"]): cast(bytes, row["identity_bytes"])
        for row in tx.fetch_all(
            "SELECT spec_id, identity_bytes FROM datasets.spec_registry "
            "WHERE spec_id = ANY(%s) AND identity_version = '2'",
            (sorted(datasets),),
        )
    }


def standing_versions(
    tx: Transaction, found: Mapping[str, ApiVersions], *, linked: IdsOf
) -> tuple[list[str], dict[str, Standing]]:
    """The ids that `/v2` is to refuse after a takedown of the versions of `found`, and every version
    that stands and can hold the figures, each with its `Standing`: a v2 one by its `cv_`, a v1 one
    as `DATASET@VERSION`. The versions closed, revoked or withdrawn are left out, and of the others
    one is named when

    1. its digest is that of a closed version, a derived one included;
    2. records of cuts, in any dataset and in either direction, tie its digest to one of those
       (`_tied`);
    3. it belongs to the same question and could not be compared.

    An empty frame is named only when it shares an id with the dataset taken down. The `Relation`
    says whether a person can accept the version."""
    stored = _Stored(tx, linked)
    for api in found.values():
        stored.digests |= {token: digest for token, digest in api.tokens.items() if digest}
    questions, definitions = _questions(tx, stored, found)
    stored.load_versions(
        datasets=set().union(
            *(
                {*api.possible, *api.owners, *questions[key].twins, *questions[key].with_totals}
                for key, api in found.items()
            )
        ),
        versions={*found},
    )
    while True:
        tied = {key: _tied(stored, api) for key, api in found.items()}
        tokens = set().union(*tied.values())
        # A grouping ties its base only once a base version with its digest is read.
        parts = {row.token for row in stored.api.values() if stored.base_token(row) in tokens}
        if not stored.load_versions(tokens=tokens | parts):
            break
    closed = set().union(*(api.pairs for api in found.values()))
    relations: list[tuple[str, Standing]] = []
    without: dict[str, set[Pair]] = {}
    for key, api in found.items():
        for row in stored.api.values():
            if row.pair in closed or row.refused:
                continue
            relation = _by_digest(stored, api, tied[key], row) or _api_doubt(
                stored, api, row, questions[key]
            )
            if relation is not None:
                relations.append((row.name, Standing(relation, row.dataset)))
        for row in stored.v2.values():
            if row.version in found or row.refused:
                continue
            relation = _by_digest(stored, api, tied[key], row) or _v2_doubt(
                api, row, questions[key], definitions
            )
            if relation is not None:
                relations.append((row.name, Standing(relation, row.dataset)))
        if not api.ids:
            relations.append((key, Standing("not_compared:dataset", None)))
        elif api.rows_sha256 is None and api.api and api.dataset:
            without.setdefault(api.dataset, set()).add((api.dataset, key))
        elif api.rows_sha256 is None:
            relations.append((key, Standing("not_searched:digest", api.dataset)))
    for pair in closed:
        if (row := stored.api.get(pair)) is not None and row.token not in stored.digests:
            without.setdefault(row.dataset, set()).add(pair)
    for dataset, pairs in without.items():
        first = min(pairs, key=lambda pair: (pair[1] not in found, pair))
        relations.append(("@".join(first), Standing("not_searched:digest", dataset, len(pairs))))
    # The first relation of a version is the surest one.
    relations.sort(key=lambda each: (_RELATIONS.index(each[1].relation), each[0]))
    standing: dict[str, Standing] = {}
    for name, how in relations:
        standing.setdefault(name, how)
    # A read refuses an analysis computed from a closed version by its recipe.
    if frames := {pair for pair in stored.api if pair[0].startswith("ops_")}:
        references = {*found}.union(*(api.references() for api in found.values()))
        for pair in trace_frames(tx, frames, references)[0]:
            standing.pop("@".join(pair), None)
    stands = found.keys() | {row.version for row in stored.v2.values() if not row.refused}
    return sorted(set().union(*(api.refused for api in found.values())) - stands), standing


def _by_digest(
    stored: _Stored,
    api: ApiVersions,
    tied: Mapping[str, tuple[Relation, bool]],
    row: _Row,
) -> Relation | None:
    """What the digest of `row` says of it beside the versions of `api`."""
    if row.token not in tied:
        return None
    relation, proved = tied[row.token]
    its = None if row.v2 else stored.ids.get(row.dataset)
    own = row.dataset in api.ids if its is None else bool(its.own & api.ids)
    if row.token in stored.empty and not own:
        return None
    return relation if row.is_part and (proved or own) else "equal_digest"


def _api_doubt(stored: _Stored, api: ApiVersions, row: _Row, of: _Question) -> Relation | None:
    """Why the v1 version `row` of the same question could not be compared with the rows withdrawn,
    `None` when it was, or is of another question."""
    if row.dataset in of.with_totals and row.base is None:
        return "other_party_totals"
    if row.dataset not in api.ids:
        return None
    if api.rows_sha256 is None:
        return "not_compared:version"
    top: _Row | None = row
    while top is not None and top.base is not None:
        top = stored.api.get((top.dataset, top.base))
    if top is None or top.digest is None:
        return "not_compared:digest" if top is row else "not_compared:base"
    return None


def _v2_doubt(
    api: ApiVersions, row: _Row, of: _Question, definitions: Mapping[str, bytes]
) -> Relation | None:
    """The same for the v2 version `row`."""
    if row.dataset not in api.possible | of.twins:
        return None
    totals = party_totals(definitions.get(row.dataset, b""))
    if totals == ("kept" if of.left_out else "left_out"):
        return "other_party_totals"
    if row.dataset in api.ids and api.api and api.rows_sha256 is None:
        return "not_compared:digest"
    return None


def version_references(
    tx: Transaction, version_ids: Sequence[str], *, linked: IdsOf
) -> set[VersionReference]:
    """Every reference that names one of the v2 `version_ids` (`references_by_version`)."""
    return set().union(*references_by_version(tx, version_ids, linked=linked).values())


def references_by_version(
    tx: Transaction, version_ids: Sequence[str], *, linked: IdsOf
) -> dict[str, set[VersionReference]]:
    """The references that name each of the v2 `version_ids`: the `cv_` itself, and each v1 pair that
    closes with it (`api_versions`), under every id of its dataset."""
    return {
        version: {version, *api.references()}
        for version, api in api_versions(tx, version_ids, linked=linked).items()
    }
