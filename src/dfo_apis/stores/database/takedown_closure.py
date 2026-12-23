"""What a takedown closes for good, and what it only names.

Two rules decide the two. A withdrawal and a revocation cannot be undone, so `_closed` takes a
version only on proof. `standing_versions` names every other version that a digest, a record or the
question ties to a closed one, for a person to read.

Both compare versions by the digest of their rows. The rows of a base version hold the variable,
the places, the year, the value, the unit, the measurement method and the provenance, so two base
versions with at least one row and equal digests hold the same figures of the same source. Every
empty frame with the same columns has one digest, and the same sum comes from sound inputs too, so
equal digests of two empty versions or of two derived ones prove nothing. A cut of a base version
has the columns of one. A grouping has others, so a version with a base whose digest is that of a
base version is a cut, also when its record does not say so.

Every function runs inside a caller's `Transaction`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence, Set
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Literal, NamedTuple, cast, get_args

from dfo_frame_grammar import mint_content_version

from dfo_apis.stores.database.dataset_blocks import DatasetIds, IdsOf
from dfo_apis.stores.database.ops_proofs import trace_frames
from dfo_apis.stores.database.pinned_map import (
    PinnedPair,
    VersionReference,
    revoke_pairs,
    revoked_pairs,
)
from dfo_apis.stores.database.store import Transaction
from dfo_apis.stores.database.version_id import other_party_totals, party_totals
from dfo_apis.stores.database.withdrawals import base_version_ids

type Pair = tuple[str, str]
"""A v1 version: its dataset and its content version."""

type Relation = Literal[
    "same_rows",
    "cut",
    "uncut_base",
    "other_source",
    "not_importable",
    "equal_digest",
    "other_party_totals",
    "not_compared:digest",
    "not_compared:base",
    "not_compared:version",
    "not_compared:dataset",
    "not_searched:digest",
]
"""How a version that stands is tied to one taken down.

- `same_rows`: it has the rows, under an id of the dataset or of its twin, which differs in keeping
  or leaving out the party totals alone.
- `cut`: it has the rows of a recorded cut, or a map row ties it to a version the run closes.
- `uncut_base`: a recorded cut with its rows leaves the party totals out of it.
- `other_source`: it has the rows, or a recorded cut ties it to them, under the id of another
  dataset.
- `not_importable`: the same for a v1 version whose definition has no v2 form, so nothing says
  whether it is the same dataset.
- `equal_digest`: it shares the digest of a derived version, or of one with no row or no recorded
  number of rows, which proves nothing.
- `other_party_totals`: a version of the twin with other rows. It has the same figures by country,
  and nothing recorded says whether they are those taken down.
- `not_compared`: a version of the dataset that could not be compared. `digest`: it, or the v1
  version taken down, has no digest of its rows. `base`: the version it groups or cuts has none, or
  no record. `version`: the digest of the rows withdrawn is not known. `dataset` stands for the
  version taken down itself: no row names its dataset, so no v1 version was looked for.
- `not_searched:digest` stands for it too: no digest of its rows is recorded, so equal rows of
  another dataset could not be looked for."""

_RELATIONS: tuple[Relation, ...] = get_args(Relation.__value__)

TO_BE_TAKEN_DOWN: frozenset[Relation] = frozenset(
    {"same_rows", "cut", "uncut_base", "not_importable"}
)
"""The relations of a version that cannot be accepted. One of any other can be sound."""


class Standing(NamedTuple):
    """How a version that stands is related to one taken down, and its `dataset`, `None` when no
    row names it."""

    relation: Relation
    dataset: str | None


@dataclass(frozen=True)
class ApiVersions:
    """What a takedown of one version closes behind `/api` (`_closed`).

    `dataset` is the version's own, `None` when no row names it, and `rows_sha256` the digest of
    its rows, `None` when no row has it. `token` is the id v1 mints from that digest, or the id of a
    v1 version with none. `derived` says that the version is made of others, and `api` that it is a
    v1 one. `pairs` are the v1 pairs closed, `mapped` those the version map binds to the version,
    with what groups or cuts one, and `bases` those that no other closed pair is the base of.
    `tokens` has the token of the version and of each pair, with its digest, and `frames` those of
    them that a version made of no other has, or one recorded as a cut or as possibly one.

    `ids` are the dataset's ids, those of each closed v1 dataset that shares one among them, and
    `imported` those of them that a definition alone gives. `owners` are the ids of each closed v1
    dataset. `refused` are the ids a v2 build of the rows, or of a recorded cut of them, gets, and
    `possible` the datasets those are of. `unbound` are the v1 datasets that import to the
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
    frames: Set[str]
    ids: Set[str]
    imported: Set[str]
    owners: Mapping[str, Set[str]]
    refused: Set[str]
    possible: Set[str]
    unbound: Set[str]
    uncovered: Mapping[str, str]

    def references(self, pairs: Set[Pair]) -> set[VersionReference]:
        """The forms stored content names `pairs` by, one under each id of the dataset."""
        return {
            (each, version)
            for dataset, version in pairs
            for each in {dataset, *self.ids, *self.owners.get(dataset, ())}
        }


@dataclass(frozen=True)
class ApiFamily:
    """What a takedown of one v1 version reaches (`api_family`): `root`, the pair named or the one
    it groups or cuts, what it `reached`, the ids `refused_in_v2`, and the versions `standing`, both
    as `standing_versions` gives them."""

    root: Pair
    reached: ApiVersions
    refused_in_v2: Sequence[str]
    standing: Mapping[str, Standing]

    @property
    def references(self) -> set[VersionReference]:
        """The forms stored content names the pairs by, one under each id of the dataset."""
        return self.reached.references(self.reached.pairs)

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
    """A stored version of either store. `base` is the v1 version it groups or cuts. `frame` says
    whether it is a base frame, which a cut is too, and is `None` for one that groups or cuts a
    version without a record of which. `rows` is the number of its rows, `None` when no record
    says. `at` is when its source was read, for a v1 one when it was recorded."""

    dataset: str
    version: str
    digest: str | None
    base: str | None
    frame: bool | None
    rows: int | None
    at: datetime
    v2: bool = False
    withdrawn: bool = False

    @property
    def pair(self) -> Pair:
        return self.dataset, self.version

    @property
    def name(self) -> str:
        return self.version if self.v2 else "@".join(self.pair)

    @property
    def token(self) -> str | None:
        """The id v1 mints from the rows. A v1 record without a digest has no other sign of them."""
        if self.digest is not None:
            return mint_content_version(frame_sha256=self.digest)
        return None if self.v2 else self.version


def _count(column: str) -> str:
    return (
        f"CASE jsonb_typeof({column} -> 'rows') WHEN 'number' "
        f"THEN ({column} ->> 'rows')::numeric::bigint END AS rows"
    )


class _Stored:
    """The rows of both stores read so far, `api` by pair and `v2` by id, with the `ids` of each v1
    dataset among them. `frames` are the tokens some base frame has, and `counts` the most rows a
    version with the token is recorded to have."""

    def __init__(self, tx: Transaction, linked: IdsOf) -> None:
        self._tx, self._linked = tx, linked
        self.api: dict[Pair, _Row] = {}
        self.v2: dict[str, _Row] = {}
        self.ids: dict[str, DatasetIds] = {}
        self.digests: dict[str, str] = {}
        self.frames: set[str] = set()
        self.counts: dict[str, int] = {}
        self._asked: set[object] = set()

    def link(self, datasets: Iterable[str]) -> None:
        if missing := set(datasets) - self.ids.keys():
            self.ids |= self._linked(self._tx, missing)

    def same_figures(self, token: str | None) -> bool:
        """Whether every base version with this token holds the same figures of one source: a base
        frame with at least one row has it."""
        return token in self.frames and self.counts.get(token or "", 0) > 0

    def load_versions(
        self,
        datasets: Set[str] = frozenset(),
        tokens: Iterable[str] = (),
        versions: Set[str] = frozenset(),
    ) -> bool:
        """Read every version of `datasets`, each v2 one of `versions`, and every one that has one
        of `tokens`, a v1 one with the rest of its dataset. Return whether there was one to look
        for."""
        looked_for = {(token, self.digests.get(token)) for token in tokens}
        asked = {*datasets, *versions, *looked_for} - self._asked
        if not asked:
            return False
        self._asked |= asked
        by_token = [each for each in asked if isinstance(each, tuple)]
        minted = sorted({token for token, _ in by_token})
        digests = sorted({digest for _, digest in by_token if digest is not None})
        named = sorted(datasets & asked)
        for row in self._tx.fetch_all(
            "SELECT subject_id, content_version, frame_sha256, base_content_version, "
            f"frame_summed, recorded_at, {_count('coverage')} FROM datasets.version_record "
            "WHERE subject_id IN (SELECT unnest(%s::text[]) "
            "UNION SELECT subject_id FROM datasets.version_record "
            "WHERE content_version = ANY(%s) OR frame_sha256 = ANY(%s))",
            (named, minted, digests),
        ):
            dataset, base = cast(str, row["subject_id"]), row["base_content_version"]
            summed = cast("bool | None", row["frame_summed"])
            of_base = None if summed is None else not summed
            self._add(
                _Row(
                    dataset=dataset,
                    version=cast(str, row["content_version"]),
                    digest=cast("str | None", row["frame_sha256"]),
                    base=cast("str | None", base),
                    frame=dataset.startswith("spec_") and (True if base is None else of_base),
                    rows=cast("int | None", row["rows"]),
                    at=cast(datetime, row["recorded_at"]),
                )
            )
        for row in self._tx.fetch_all(
            "SELECT v.id, v.dataset_id, v.facts ->> 'rows_sha256' AS digest, v.read_at, "
            f"v.inputs = '{{}}'::jsonb AS frame, {_count("(v.facts -> 'coverage')")}, "
            "EXISTS (SELECT 1 FROM datasets.withdrawal w WHERE w.version_id = v.id) AS withdrawn "
            "FROM datasets.v2_version v WHERE v.dataset_id = ANY(%s) OR v.id = ANY(%s) "
            "OR v.facts ->> 'rows_sha256' = ANY(%s)",
            (named, sorted(versions & asked), digests),
        ):
            self._add(
                _Row(
                    dataset=cast(str, row["dataset_id"]),
                    version=cast(str, row["id"]),
                    digest=cast("str | None", row["digest"]),
                    base=None,
                    frame=cast(bool, row["frame"]),
                    rows=cast("int | None", row["rows"]),
                    at=cast(datetime, row["read_at"]),
                    v2=True,
                    withdrawn=cast(bool, row["withdrawn"]),
                )
            )
        self.link(dataset for dataset, _ in self.api if dataset.startswith("spec_"))
        return True

    def _add(self, row: _Row) -> None:
        if row.v2:
            self.v2[row.version] = row
        else:
            self.api[row.pair] = row
        self.know(row.token, row.digest, frame=row.frame is True, rows=row.rows)

    def know(
        self, token: str | None, digest: str | None, *, frame: bool = False, rows: int | None = None
    ) -> None:
        if token is None:
            return
        if digest is not None:
            self.digests[token] = digest
        if frame:
            self.frames.add(token)
        if rows is not None:
            self.counts[token] = max(rows, self.counts.get(token, 0))

    def ties(self) -> dict[str, list[tuple[str, Relation, bool]]]:
        """The tokens that the record of a cut ties to each token: the cut with its base, each with
        what it is to the other, and whether the record is of a cut for certain. One that may be a
        grouping is one when a base frame has its digest."""
        found: dict[str, list[tuple[str, Relation, bool]]] = {}
        for row in self.api.values():
            if row.base is None or row.frame is False or row.token is None:
                continue
            stored = self.api.get((row.dataset, row.base))
            base = row.base if stored is None or stored.token is None else stored.token
            certain = row.token in self.frames
            found.setdefault(base, []).append((row.token, "cut", certain))
            found.setdefault(row.token, []).append((base, "uncut_base", certain))
        return found


@dataclass(frozen=True)
class _Root:
    """A version taken down: its `dataset`, every id of that (`named`, then `ids`), and the v1
    `pairs` closed with it from the start, those the version map binds to a v2 one or the `api` one
    itself. `made_of_named` are the v1 datasets of the mapped pairs."""

    dataset: str | None = None
    named: Set[str] = frozenset()
    mapped_from: Set[str] = frozenset()
    pairs: Set[Pair] = frozenset()
    api: bool = False
    digest: str | None = None
    token: str | None = None
    derived: bool = False
    ids: Set[str] = field(default_factory=frozenset)


def _closed(stored: _Stored, root: _Root) -> set[Pair]:
    """The v1 versions a takedown of `root` closes for good. One is closed only when

    1. it is the version named, or one that the version map binds to exactly that;
    2. its record says that it groups or cuts a closed one;
    3. it is a base version with at least one row, its digest is that of a closed base version or of
       a recorded cut of one, and its definition can have the dataset of that
       (`DatasetIds.possible`). For one with no row, or whose number of rows no record says, the
       dataset has to be its own (`DatasetIds.own`).

    What it closes closes others in the same way. A derived version is closed by the first two alone:
    the same sum can come from sound inputs. A v2 version is closed by its own takedown or by that
    of one of its inputs (`v2_versions.derived_closure`)."""
    closed = set(root.pairs)
    owners: dict[str, set[str]] = {}
    if root.token is not None and not (root.api or root.derived):
        owners[root.token] = set(root.ids)
    size = -1
    while size != (size := len(closed) + sum(map(len, owners.values()))):
        for row in stored.api.values():
            token = cast(str, row.token)
            if row.pair not in closed:
                if row.base is not None and (row.dataset, row.base) in closed:
                    closed.add(row.pair)
                elif row.frame is not False and token in owners and token in stored.frames:
                    its = stored.ids[row.dataset]
                    can_have = its.possible if stored.same_figures(token) else its.own
                    if can_have & owners[token]:
                        closed.add(row.pair)
            if row.pair in closed and row.frame is not False:
                owners.setdefault(token, set()).update(stored.ids[row.dataset].own)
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
    tokens = {cast(str, row.token): row.digest for row in rows}
    if root.token is not None:
        tokens[root.token] = root.digest or tokens.get(root.token)
    tokens = {token: digest or stored.digests.get(token) for token, digest in tokens.items()}
    frames = {row.token for row in rows if row.frame is not False}
    frames |= set() if root.derived else {root.token}
    refused: set[str] = set()
    for token, digest in tokens.items():
        if token in frames and digest is not None:
            under = possible if stored.same_figures(token) else ids
            if token == root.token and not root.api:
                # The version taken down is the one of its own dataset with these rows.
                under = under - {root.dataset}
            refused.update(base_version_ids(under, digest))
    mapped = set() if root.api else set(root.pairs)
    while more := {
        row.pair for row in rows if row.pair not in mapped and (row.dataset, row.base) in mapped
    }:
        mapped |= more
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
        frames=tokens.keys() & frames,
        ids=ids,
        imported=set().union(*(its.imported for its in group)),
        owners={dataset: its.own for dataset, its in owners.items()},
        refused=refused,
        possible=possible
        if any(token in frames and stored.same_figures(token) for token in tokens)
        else ids,
        unbound={each for each, its in owners.items() if its.own & root.ids} - root.ids,
        uncovered={spec: why for its in group for spec, why in its.uncovered.items()},
    )


def _reach(tx: Transaction, stored: _Stored, roots: Mapping[str, _Root]) -> dict[str, ApiVersions]:
    """The `ApiVersions` of each of `roots`, by its id. Each closed version can have a digest that
    was not looked for, so the search ends when none is new."""
    stored.link(set().union(*(root.named | root.mapped_from for root in roots.values())))
    named = {
        key: set().union(*(stored.ids[each].own for each in root.named | root.mapped_from))
        for key, root in roots.items()
    }
    stored.load_versions(datasets=set().union(*named.values()), versions={*roots})
    ready: dict[str, _Root] = {}
    for key, root in roots.items():
        row = stored.api.get((cast(str, root.dataset), key)) if root.api else stored.v2.get(key)
        digest, derived = None if row is None else row.digest, False
        if not root.api:
            derived = row is not None and row.frame is False
            digest = digest or _digest_of(stored, key, named[key])
        token = key if digest is None else mint_content_version(frame_sha256=digest)
        ready[key] = replace(
            root,
            digest=digest,
            token=token if root.api or digest is not None else None,
            derived=derived,
            # A grouping mapped to a derived version is of the dataset of its own base.
            ids=set().union(*(stored.ids[each].own for each in root.named))
            if derived
            else named[key],
            named=root.named if derived else root.named | root.mapped_from,
        )
        stored.know(ready[key].token, digest, frame=not derived)
    while True:
        found = {key: _reached(stored, root) for key, root in ready.items()}
        if not stored.load_versions(tokens=set().union(*(each.tokens for each in found.values()))):
            break
    unknown = _without_definition(tx, {ds for each in found.values() for ds in each.owners})
    return {
        key: replace(
            each,
            uncovered={**each.uncovered}
            | dict.fromkeys(unknown & each.owners.keys() & each.ids, "no_definition"),
        )
        for key, each in found.items()
    }


def _digest_of(stored: _Stored, version: str, datasets: Set[str]) -> str | None:
    """The digest that makes the id of the base `version` of one of `datasets`, from their v1
    records, for a version whose own row is gone."""
    digests = {row.digest for row in stored.api.values() if row.dataset in datasets} - {None}
    return next(
        (each for each in digests if version in base_version_ids(datasets, cast(str, each))), None
    )


def _without_definition(tx: Transaction, datasets: Set[str]) -> set[str]:
    """Those of `datasets` that are no v2 one and have no stored definition, which their v2 ids are
    worked out from."""
    if not datasets:
        return set()
    rows = tx.fetch_all(
        "SELECT n.id FROM unnest(%s::text[]) AS n(id) WHERE NOT EXISTS "
        "(SELECT 1 FROM datasets.spec_definition d WHERE d.spec_id = n.id) AND NOT EXISTS "
        "(SELECT 1 FROM datasets.spec_registry r WHERE r.spec_id = n.id "
        "AND r.identity_version = '2')",
        (sorted(datasets),),
    )
    return {cast(str, row["id"]) for row in rows}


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
        "SELECT id AS version, dataset_id FROM datasets.v2_version WHERE id = ANY(%s) "
        "UNION SELECT version_id, dataset_id FROM datasets.dataset_block "
        "WHERE version_id = ANY(%s) ORDER BY dataset_id",
        (named, named),
    ):
        version, dataset = cast(str, row["version"]), cast(str, row["dataset_id"])
        root = roots[version]
        roots[version] = replace(
            root, dataset=root.dataset or dataset, named={*root.named, dataset}
        )
    for row in tx.fetch_all(
        "SELECT new_version, old_dataset, old_version, dataset_id "
        "FROM datasets.pinned_version_map WHERE new_version = ANY(%s)",
        (named,),
    ):
        version, old = cast(str, row["new_version"]), cast(str, row["old_dataset"])
        root, dataset = roots[version], cast(str, row["dataset_id"])
        roots[version] = replace(
            root,
            dataset=root.dataset or dataset,
            named={*root.named, dataset},
            mapped_from={*root.mapped_from, old},
            pairs={*root.pairs, (old, cast(str, row["old_version"]))},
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
    root = min(named, key=lambda pair: (pair[0] != dataset_id, pair))
    while (base := stored.api[root].base) is not None and (root[0], base) in stored.api:
        root = (root[0], base)
    one = _Root(dataset=root[0], named={dataset_id}, pairs={root}, api=True)
    found = _reach(tx, stored, {root[1]: one})
    refused, standing = standing_versions(tx, found, linked=linked)
    return ApiFamily(root=root, reached=found[root[1]], refused_in_v2=refused, standing=standing)


def _tied(stored: _Stored, api: ApiVersions) -> dict[str, Relation]:
    """Every token that a closed version of `api` has, or that recorded cuts tie to one, in either
    direction and at any depth, with the relation of the versions that have it. The relation is
    `equal_digest` unless equal digests prove equal figures (`_Stored.same_figures`) at each step.
    A version known to have no row ties its digest to nothing further."""
    ties = stored.ties()
    found: dict[str, Relation] = {
        token: "same_rows" if token == api.token else "cut"
        for token in api.frames
        if stored.same_figures(token)
    }
    reached = list(found)
    for token in reached:
        for other, relation, certain in ties.get(token, ()):
            if other not in found and certain and stored.same_figures(other):
                found[other] = relation
                reached.append(other)
    for token in api.tokens:
        if token not in found:
            found[token] = "equal_digest"
            reached.append(token)
    for token in reached:
        if stored.counts.get(token) == 0:
            continue
        for other, _, _ in ties.get(token, ()):
            if other not in found:
                found[other] = "equal_digest"
                reached.append(other)
    return found


@dataclass(frozen=True)
class _Question:
    """What asks the same as one version taken down, for the versions that can hold its figures
    under other rows. `twins` are the v2 datasets that differ from one of its `possible` ones in
    the party totals alone, and `own_twins` those of its own ids. `left_out` says that it leaves
    the party totals out, and `with_totals` are then the v1 datasets a row binds to one of these,
    whose uncut versions keep them. `lifted` is when each block of it was lifted."""

    twins: Set[str]
    own_twins: Set[str]
    left_out: bool
    with_totals: Set[str]
    lifted: Sequence[datetime]

    def corrected(self, row: _Row) -> bool:
        """Whether the source of `row` was read after a lift, when it was corrected by then."""
        return any(at <= row.at for at in self.lifted)


def _questions(
    tx: Transaction, stored: _Stored, found: Mapping[str, ApiVersions]
) -> tuple[dict[str, _Question], dict[str, bytes]]:
    """The `_Question` of each version of `found`, and the canonical v2 definitions read."""
    datasets = set().union(*(api.ids | api.possible for api in found.values()))
    definitions = _definitions(tx, datasets)
    other = {each: other_party_totals(text) for each, text in definitions.items()}
    twins = {
        key: {twin for each in api.possible | api.ids if (twin := other.get(each)) is not None}
        for key, api in found.items()
    }
    lifts = tx.fetch_all(
        "SELECT version_id, dataset_id, lifted_at FROM datasets.dataset_block "
        "WHERE version_id = ANY(%s) AND lifted_at IS NOT NULL",
        (sorted(found),),
    )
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
            own_twins={cast(str, other[each]) for each in api.ids if other.get(each)},
            left_out=key in left_out,
            with_totals=set().union(
                *(stored.ids[old].own for each in asked.get(key, ()) for old in bound[each])
            ),
            lifted=[
                cast(datetime, row["lifted_at"])
                for row in lifts
                if row["version_id"] == key and row["dataset_id"] in api.ids
            ],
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
    as `DATASET@VERSION`. Nothing is left out but the versions closed, revoked or withdrawn. One is
    named when

    1. its digest is that of a closed version, a derived one included;
    2. recorded cuts, in any dataset and in either direction, tie its digest to one of those
       (`_tied`), or the version map binds it to one;
    3. it belongs to the same question and could not be compared.

    The `Relation` says whether a person can accept it. One that only its digest or its question
    ties, and whose source was read after the block of the version taken down was lifted, is not
    named, since the source was corrected by then. A v1 dataset of the question that no row
    binds, and that shares no digest, is not found."""
    stored = _Stored(tx, linked)
    for api in found.values():
        for token, digest in api.tokens.items():
            stored.know(token, digest, frame=token == api.token and not api.derived)
    questions, definitions = _questions(tx, stored, found)
    stored.load_versions(
        datasets=set().union(
            *(
                api.ids | api.possible | questions[key].twins | questions[key].with_totals
                for key, api in found.items()
            )
        ),
        versions={*found},
    )
    while True:
        tied = {key: _tied(stored, api) for key, api in found.items()}
        if not stored.load_versions(tokens=set().union(*tied.values())):
            break
    closed = set().union(*(api.pairs for api in found.values()))
    relations: list[tuple[str, Standing]] = []
    kin: dict[str, dict[Pair, Relation]] = {}
    for key, api in found.items():
        kin[key] = {pair: _closed_as(stored, api, pair) for pair in api.pairs}
        for row in stored.api.values():
            if row.pair in closed:
                continue
            relation = _by_digest(stored, api, tied[key], row, questions[key])
            if relation in ("same_rows", "cut", "uncut_base"):
                kin[key][row.pair] = relation
            relation = relation or _api_doubt(stored, api, row, questions[key])
            if relation is not None:
                relations.append((row.name, Standing(relation, row.dataset)))
    targets = _mapped_to(tx, set().union(*(pairs.keys() for pairs in kin.values())))
    stored.load_versions(versions={*targets})
    for key, api in found.items():
        for row in stored.v2.values():
            if row.version in found or row.withdrawn:
                continue
            mapped = [kin[key][pair] for pair in targets.get(row.version, ()) if pair in kin[key]]
            relation = (
                min(mapped, key=_RELATIONS.index, default=None)
                or _by_digest(stored, api, tied[key], row, questions[key])
                or _v2_doubt(api, row, questions[key], definitions)
            )
            if relation is not None:
                relations.append((row.name, Standing(relation, row.dataset)))
        if not api.ids:
            relations.append((key, Standing("not_compared:dataset", None)))
        elif api.rows_sha256 is None:
            name = f"{api.dataset}@{key}" if api.api else key
            relations.append((name, Standing("not_searched:digest", api.dataset)))
    # The first relation of a version is the surest one.
    relations.sort(key=lambda each: (_RELATIONS.index(each[1].relation), each[0]))
    standing: dict[str, Standing] = {}
    for name, how in relations:
        standing.setdefault(name, how)
    for name in _refused_already(tx, found, stored, standing):
        del standing[name]
    refused = set().union(*(api.refused for api in found.values()))
    return sorted(
        refused - found.keys() - {row.version for row in stored.v2.values() if not row.withdrawn}
    ), standing


def _closed_as(stored: _Stored, api: ApiVersions, pair: Pair) -> Relation:
    row = stored.api.get(pair)
    return "same_rows" if row is not None and row.token == api.token else "cut"


def _by_digest(
    stored: _Stored, api: ApiVersions, tied: Mapping[str, Relation], row: _Row, of: _Question
) -> Relation | None:
    """What the digest of `row` says of it beside the versions of `api`."""
    relation = tied.get(row.token or "")
    if relation is None:
        return None
    if row.frame is False or relation == "equal_digest":
        if (
            row.v2
            and row.frame
            and not api.derived
            and row.token == api.token
            and row.dataset in api.ids
        ):
            return "same_rows"
        return None if of.corrected(row) else "equal_digest"
    if row.v2:
        return relation if row.dataset in api.ids | of.own_twins else "other_source"
    its = stored.ids[row.dataset]
    if its.possible & api.ids:
        return relation
    return "not_importable" if its.uncovered else "other_source"


def _api_doubt(stored: _Stored, api: ApiVersions, row: _Row, of: _Question) -> Relation | None:
    """Why the v1 version `row` of the same question could not be compared with the rows withdrawn,
    `None` when it was, or is of another question."""
    if of.corrected(row):
        return None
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
    if row.dataset not in api.ids | api.possible | of.twins or of.corrected(row):
        return None
    totals = party_totals(definitions.get(row.dataset, b""))
    if totals == ("kept" if of.left_out else "left_out"):
        return "other_party_totals"
    if row.dataset in api.ids and api.api and api.rows_sha256 is None:
        return "not_compared:digest"
    return None


def _mapped_to(tx: Transaction, pairs: Set[Pair]) -> dict[str, set[Pair]]:
    """The v2 versions the version map binds `pairs` to, each with those of them it is bound to."""
    targets: dict[str, set[Pair]] = {}
    named = sorted(pairs)
    for row in tx.fetch_all(
        "SELECT m.old_dataset, m.old_version, m.new_version FROM datasets.pinned_version_map m "
        "JOIN unnest(%s::text[], %s::text[]) AS n(dataset, version) "
        "ON m.old_dataset = n.dataset AND m.old_version = n.version",
        ([dataset for dataset, _ in named], [version for _, version in named]),
    ):
        targets.setdefault(cast(str, row["new_version"]), set()).add(
            (cast(str, row["old_dataset"]), cast(str, row["old_version"]))
        )
    return targets


def _refused_already(
    tx: Transaction,
    found: Mapping[str, ApiVersions],
    stored: _Stored,
    standing: Mapping[str, Standing],
) -> set[str]:
    """The names in `standing` of v1 versions with a revocation, and of analyses computed from a
    closed version, which a read refuses by their recipe."""
    pairs = {row.pair for row in stored.api.values() if row.name in standing}
    gone = revoked_pairs(tx, pairs)
    if frames := {pair for pair in pairs - gone if pair[0].startswith("ops_")}:
        references: set[VersionReference] = {*found}
        for api in found.values():
            references |= api.references(api.pairs)
        gone |= trace_frames(tx, frames, references)[0]
    return {"@".join(pair) for pair in gone}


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


def legacy_content_versions(
    tx: Transaction, version_ids: Sequence[str], *, linked: IdsOf
) -> list[str]:
    """The website cache tags of the v1 versions that a takedown of the v2 `version_ids` closes
    (`api_versions`)."""
    found = api_versions(tx, version_ids, linked=linked)
    return sorted({version for each in found.values() for _, version in each.pairs})


def version_references(
    tx: Transaction, version_ids: Sequence[str], *, linked: IdsOf
) -> set[VersionReference]:
    """Every reference that names one of the v2 `version_ids`: the `cv_` itself, and each v1 pair
    that closes with it (`api_versions`), under every id of its dataset."""
    return set().union(*references_by_version(tx, version_ids, linked=linked).values())


def references_by_version(
    tx: Transaction, version_ids: Sequence[str], *, linked: IdsOf
) -> dict[str, set[VersionReference]]:
    """The references of each of the v2 `version_ids`, as `version_references` reads them."""
    return {
        version: {version, *api.references(api.pairs)}
        for version, api in api_versions(tx, version_ids, linked=linked).items()
    }


__all__ = [
    "TO_BE_TAKEN_DOWN",
    "ApiFamily",
    "ApiVersions",
    "Relation",
    "Standing",
    "api_family",
    "api_versions",
    "legacy_content_versions",
    "references_by_version",
    "revoke_api_versions",
    "standing_versions",
    "version_references",
]
