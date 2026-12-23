# ruff: noqa: F811 (tests take the imported fixtures by name)
"""What a takedown leaves served, judged by the rows alone, against a migrated Postgres clone.

Each store has two datasets with one version or two, alone and beside a third dataset that records a
cut of the same rows. Every version in it is taken down in turn, and each time the test asks which
versions still answer with a country row of the frame taken down. It knows which rows each version
was filled with, and nothing of how the takedown looks for them.

A second set of stores adds what equal digests do not settle: a derived version over each base, two
bases with one sum, frames with no row, a cut that leaves none, a grouping that selects one variable, an analysis id mapped to a derived dataset, cuts whose
record does not say that they are cuts, and a repeat of the takedown after the daily delete.

Every version has the digest of its rows. Records with no digest or an older id and rows of the
version map are left to the other tests."""

from __future__ import annotations

import hashlib
import itertools
import json
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from unittest import mock

import pytest
from dfo_frame_grammar import mint_content_version

from dfo_apis.datasets.identities import import_v1
from dfo_apis.datasets.serving.builds import takedown
from dfo_apis.datasets.serving.builds.takedown import (
    HeldByV2,
    Reconciled,
    take_down,
    take_down_api,
)
from dfo_apis.maintenance.upkeep import _acceptable
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.store import Transaction
from dfo_apis.stores.database.version_id import (
    base_version_id,
    derived_version_id,
    party_totals,
)
from tests.apis.datasets.serving.builds.test_dataset_block_live import _TRACE
from tests.apis.datasets.serving.builds.test_takedown_live import (
    buckets,  # noqa: F401 (fixture)
    store,  # noqa: F401 (fixture)
)
from tests.apis.datasets.serving.builds.test_unmapped_takedown_live import (
    _OPEN,
    _OPEN_TWICE,
    _PINNED,
    _ids,
    _posted,
    _v2_dataset,
)
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    live_database,  # noqa: F401 (fixture)
)

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live tests"),
]

_COUNTRIES = {"KEN 1", "UGA 2"}
_FRAMES = {
    "R": _COUNTRIES | {"total 3"},
    "C": _COUNTRIES,
    # A second build, with another party total and the same countries.
    "R2": _COUNTRIES | {"total 4"},
    "U": {"KEN 5", "total 5"},
    # Corrected rows with the sum of `R` and `C`.
    "S": {"KEN 2", "UGA 1"},
    # The rows of one variable of `R`, which a grouping by code can select.
    "K": {"KEN 1"},
    # A total alone, whose cut has no row.
    "T": {"total 9"},
    "none": set[str](),
}
"""The rows of each frame. `C` is what `R` and `R2` are once their party totals are left out."""
_DIGESTS = {frame: str(place) * 64 for place, frame in enumerate(_FRAMES, 1)}


@dataclass(frozen=True)
class _Item:
    """A dataset and the frames of its versions. The second frame is a cut of the first, which its
    record says when `recorded`, and `says` is its `frame_summed`. `bound` says that
    a row binds the v1 dataset to the v2 one of its own family. `summed` adds a version that sums the
    countries of each: a grouping of a v1 one, and a derived version of a v2 one."""

    dataset: str
    frames: tuple[str, ...]
    bound: bool = False
    recorded: bool = True
    says: bool | None = False
    summed: bool = False

    @property
    def api(self) -> bool:
        return self.dataset in ("a", "b", "other")

    @property
    def question(self) -> str:
        """What it asks of which source, whether or not it keeps the party totals."""
        return "own" if self.dataset in ("a", "b") else self.dataset.split()[0]


_ITEMS = [
    *(
        _Item(dataset, frames, bound)
        for dataset in ("a", "b")
        for frames in (("R",), ("R", "C"), ("C",), ("R2", "C"), ("U",))
        for bound in (False, True)
    ),
    *(_Item(dataset, ("R", "C"), recorded=False) for dataset in ("a", "b")),
    *(_Item("other", frames) for frames in (("R",), ("R", "C"), ("C",))),
    *(_Item(f"{family} kept", ("R",)) for family in ("own", "second")),
    *(
        _Item(f"{family} left_out", (frame,))
        for family in ("own", "second")
        for frame in ("R", "C")
    ),
    *(_Item("foreign", (frame,)) for frame in ("R", "C")),
]
"""`a` and `b` are two v1 definitions of one dataset, and `other` one of another. The v2 datasets
are those `a` can be, in the family it imports to or a `second` one, and a `foreign` one. A `left_out`
one has `R` when its source has no party total to leave out."""


@dataclass(frozen=True)
class _Held:
    """A version in the store, by the name a run gives it. A sum has `of`, the name of the version
    it sums, whose `frame` it has here."""

    name: str
    item: _Item
    frame: str
    of: str | None = None

    @property
    def countries(self) -> set[str]:
        return {row for row in _FRAMES[self.frame] if not row.startswith("total")}

    @property
    def digest(self) -> str:
        return _DIGESTS[self.frame] if self.of is None else _sum_digest(self.frame)


def _sum_digest(frame: str) -> str:
    values = [int(row.split()[1]) for row in _FRAMES[frame] if not row.startswith("total")]
    return hashlib.sha256(f"sum {sum(values)} of {len(values) > 0}".encode()).hexdigest()


def _of_sums(dataset: str) -> str:
    """The dataset of the versions derived from those of the v2 `dataset`."""
    return "spec_" + hashlib.sha256(dataset.encode()).hexdigest()[:32]


def _datasets(store) -> dict[str, str]:
    """Store each definition, and return the id of each dataset of `_ITEMS`."""
    texts: list[bytes] = []
    canonicalize = import_v1.canonicalize

    def kept(*args, **kwargs):
        texts.append(canonicalize(*args, **kwargs))
        return texts[-1]

    with mock.patch.object(import_v1, "canonicalize", kept):
        ids = _ids(_OPEN)
    named = {"a": _posted(store, _OPEN), "b": _posted(store, _OPEN_TWICE)}
    named |= {"other": _posted(store, _PINNED), "foreign": "spec_" + "7" * 32}
    _v2_dataset(named["foreign"])
    for text in texts:
        dataset = import_v1.identity.mint_spec_id(text)
        family = "own" if dataset in ids.imported else "second"
        named[f"{family} {party_totals(text)}"] = dataset
        _v2_dataset(dataset, text)
    assert {each.dataset for each in _ITEMS} == named.keys()
    assert _ids(_OPEN_TWICE) == ids
    with store.transaction() as tx:
        for name, dataset in named.items():
            if name not in ("a", "b", "other"):
                v2_versions.insert_dataset(tx, dataset_id=dataset, identity_version="2")
                sums = _of_sums(dataset)
                tx.execute(
                    "INSERT INTO datasets.spec_registry (spec_id, identity_version, "
                    "identity_bytes, identity_digest) VALUES (%s, '2', '{}', '')",
                    (sums,),
                )
                v2_versions.insert_dataset(tx, dataset_id=sums, identity_version="2")
                tx.execute(
                    "INSERT INTO datasets.id_map (old_id, new_id, kind, support) "
                    "VALUES (%s, %s, 'ops', 'single')",
                    ("ops_" + sums.removeprefix("spec_"), sums),
                )
    return named


def _filled(tx: Transaction, items: tuple[_Item, ...], ids: Mapping[str, str]) -> list[_Held]:
    held: list[_Held] = []
    now = datetime.now(UTC)
    for item in items:
        dataset, base = ids[item.dataset], None
        for frame in item.frames:
            digest = _DIGESTS[frame]
            if not item.api:
                version = v2_versions.Version(
                    version_id=base_version_id(dataset_id=dataset, rows_sha256=digest),
                    dataset_id=dataset,
                    built_at=now,
                    read_at=now,
                    release=None,
                    release_read_at=now,
                    facts={"rows_sha256": digest, "coverage": {"rows": len(_FRAMES[frame])}},
                    files={},
                    inputs={},
                    manifest={"trace": _TRACE},
                )
                v2_versions.insert_version(tx, version)
                held.append(_Held(version.version_id, item, frame))
                if item.summed:
                    inputs, total = {"x": version.version_id}, _sum_digest(frame)
                    derived = replace(
                        version,
                        version_id=derived_version_id(
                            dataset_id=_of_sums(dataset),
                            rows_sha256=total,
                            inputs=inputs,
                            resolved_periods=None,
                        ),
                        dataset_id=_of_sums(dataset),
                        facts={"rows_sha256": total, "coverage": {"rows": 1}},
                        inputs=inputs,
                    )
                    v2_versions.insert_version(tx, derived)
                    held.append(_Held(derived.version_id, item, frame, of=version.version_id))
                continue
            version = mint_content_version(frame_sha256=digest)
            _record(tx, dataset, digest, base, None if base is None else item.says, frame)
            held.append(_Held(f"{dataset}@{version}", item, frame))
            total = _sum_digest(frame)
            grouping = f"{dataset}@{mint_content_version(frame_sha256=total)}"
            # The store keeps one record of a sum, with the first version it was made of.
            if item.summed and grouping not in {each.name for each in held}:
                _record(tx, dataset, total, version, True, frame)
                held.append(_Held(grouping, item, frame, of=f"{dataset}@{version}"))
            base = version if item.recorded else None
        if item.bound:
            tx.execute(
                "INSERT INTO datasets.id_map (old_id, new_id, kind, support) "
                "VALUES (%s, %s, 'spec_v1', 'single')",
                (dataset, ids["own kept"]),
            )
    return held


def _record(
    tx: Transaction, dataset: str, digest: str, base: str | None, summed: bool | None, frame: str
) -> None:
    tx.execute(
        "INSERT INTO datasets.version_record (subject_id, subject_kind, content_version, "
        "schema_version, immutable_body, recorded_at, frame_sha256, base_content_version, "
        "frame_summed) VALUES (%s, 'spec', %s, 1, %s::jsonb, now(), %s, %s, %s) "
        "ON CONFLICT DO NOTHING",
        (
            dataset,
            mint_content_version(frame_sha256=digest),
            # The store fills the coverage and trace columns from the body.
            json.dumps({"coverage": {"rows": len(_FRAMES[frame])}, "trace": _TRACE}),
            digest,
            base,
            summed,
        ),
    )


class _OneTransaction:
    """A store whose every transaction is the open one."""

    def __init__(self, tx: Transaction) -> None:
        self._tx = tx

    @contextmanager
    def transaction(self, **_: object) -> Iterator[Transaction]:
        yield self._tx


@contextmanager
def _undone(tx: Transaction) -> Iterator[None]:
    tx.execute("SAVEPOINT here")
    try:
        yield
    finally:
        tx.execute("ROLLBACK TO SAVEPOINT here")
        tx.execute("RELEASE SAVEPOINT here")


def _taken_down(tx: Transaction, buckets, down: _Held):
    """The versions a takedown of `down` names, with every version closed after it, or `None` when
    it refuses and names what to take down in its place."""
    store, why = _OneTransaction(tx), {"reason": "licence", "withdrawn_by": "ops"}
    try:
        if down.item.api:
            dataset, version = down.name.split("@")
            standing = take_down_api(store, buckets, (dataset, version), **why).family.standing
        else:
            standing = take_down(store, buckets, version_id=down.name, **why).standing
    except HeldByV2 as refused:
        assert refused.versions
        return None
    closed = {
        row["name"]
        for row in tx.fetch_all(
            "SELECT version_id AS name FROM datasets.withdrawal UNION ALL "
            "SELECT subject_id || '@' || content_version FROM datasets.version_revocation"
        )
    }
    assert down.name in closed
    return standing, closed


def _wrong(
    tx: Transaction, buckets, down: _Held, versions: list[_Held], items: tuple[_Item, ...]
) -> Iterator[str]:
    """What the takedown of `down` gets wrong: a version it closes that has other rows, one it
    leaves unnamed with a country row or the digest of a closed one, and one that it
    lets a person accept although it has the rows or a record ties them. A repeat after the daily delete
    has to give the same answer."""
    outcome = _taken_down(tx, buckets, down)
    if outcome is None:
        return
    standing, closed = outcome
    # The takedown of a v1 version takes down the one it is a cut of, with every cut of that.
    top = down.item.api and down.item.recorded
    whole = down.item.frames[0] if top else down.frame
    # The rows of a derived version withdrawn alone are its sums, and it has no country row.
    alone = down.of is not None and not down.item.api
    named = {
        each.item
        for each in versions
        if each.name in standing and each.item.api and each.item.recorded
    }
    digests = {each.digest for each in versions if each.name in closed}
    for each in versions:
        pair = f"{down.item} {down.frame} {down.of}, {each.item} {each.frame} {each.of}"
        if each.of is not None:
            # A sum goes with the version it sums, and with nothing else.
            if (each.name in closed) != (each.of in closed or each.name == down.name):
                yield f"a sum closed without its base, or left without it: {pair}"
        elif each.name in closed:
            same = _FRAMES[each.frame] if _FRAMES[each.frame] <= _FRAMES[whole] else None
            if alone or same is None or not (same or _own(down, each)):
                yield f"closed with other rows: {pair}"
        elif each.name in standing:
            if (
                not alone
                and each.countries
                and each.frame in _figures(items)
                and _tied(down.frame, each.frame, items)
                and _acceptable(standing[each.name].relation)
            ):
                yield f"can be accepted as {standing[each.name].relation}: {pair}"
        elif (
            not alone
            and each.countries & down.countries
            and each.item not in named
            and _cannot_be_found(down, each, items) is None
        ):
            yield f"left unnamed: {pair}"
        if (
            each.name not in closed | standing.keys()
            and each.digest in digests
            and (each.frame != "none" or (each.of is None and _one_dataset(down, each)))
        ):
            yield f"left unnamed with a digest withdrawn: {pair}"
    tx.execute("UPDATE datasets.v2_dataset SET last_used_at = now() - interval '2 years'")
    for row in tx.fetch_all(
        "SELECT DISTINCT dataset_id FROM datasets.v2_version WHERE id = ANY(%s)", (sorted(closed),)
    ):
        v2_versions.delete_definition(tx, str(row["dataset_id"]), unused_for="1 year")
    if _taken_down(tx, buckets, down) != outcome:
        yield f"a repeat after the daily delete says something else: {down}"


def _own(down: _Held, other: _Held) -> bool:
    """Whether a frame with no row is of the dataset of `down`: an empty one of another source has
    the same digest."""
    return other.item.question == down.item.question


def _one_dataset(down: _Held, other: _Held) -> bool:
    """Whether an id of the one is an id of the other."""
    return {down.item.dataset, other.item.dataset} <= {"a", "b", "own kept"}


def _figures(items: tuple[_Item, ...]) -> set[str]:
    """The frames that a base version or a recorded cut has. A digest that groupings alone have can
    be that of one sum of two frames."""
    return {
        frame
        for each in items
        for place, frame in enumerate(each.frames)
        if place == 0 or not each.recorded or each.says is False
    }


def _tied(frame: str, other: str, items: tuple[_Item, ...]) -> bool:
    """Whether the frames are one, or the cuts the store records lead from one to the other."""
    # A record that does not say that it is a cut has rows of its base when a base frame has the
    # same. No record ties a frame to an empty one, which every dataset can have.
    reached = {frame}
    cuts = [
        {*each.frames}
        for each in items
        if each.recorded
        and each.frames[-1] != "none"
        and (each.says is False or each.frames[-1] in _figures(items))
    ]
    while more := {each for cut in cuts if cut & reached for each in cut} - reached:
        reached |= more
    return other in reached


def _cannot_be_found(down: _Held, left: _Held, items: tuple[_Item, ...]) -> str | None:
    """Why the guide says that a run does not name `left`, or `None` when it has to."""
    if _tied(down.frame, left.frame, items):
        return None
    totals = {each.item.dataset.partition(" ")[2] or each.item.dataset for each in (down, left)}
    if "left_out" not in totals or not totals & {"a", "b", "kept"}:
        return "it has some of the rows, and no record ties them"
    # The same question with the party totals and without them.
    if down.item.api:
        return None
    if left.item.api:
        bound = left.item.bound and down.item.dataset.startswith("own")
        return None if bound else "no row binds the two"
    if down.item.dataset.split()[0] == left.item.dataset.split()[0]:
        return None
    return "a v2 definition does not lead to that of another family"


_RECORDER = _Item("other", ("R", "C"))
"""A dataset whose record ties the rows of two others."""


_DOUBTFUL = [
    *(
        _Item(dataset, frames, says=None, summed=True)
        for dataset in ("a", "b")
        for frames in (("R",), ("R", "C"), ("S",), ("none",))
    ),
    *(_Item(dataset, ("T", "none")) for dataset in ("a", "b", "other")),
    *(_Item(dataset, ("R", "K"), says=True) for dataset in ("a", "other")),
    *(_Item(dataset, ("K",)) for dataset in ("b", "own left_out", "foreign")),
    *(_Item("other", frames, says=None) for frames in (("R", "C"), ("none",))),
    *(
        _Item(dataset, (frame,), summed=True)
        for dataset in ("own kept", "second kept")
        for frame in ("R", "S", "none")
    ),
    *(_Item("own left_out", (frame,), summed=True) for frame in ("C", "none")),
]
"""Datasets whose versions share a digest that proves nothing, each with its sums. `R` and `S` have
one sum."""


def _stores(all_items: list[_Item], recorder: _Item | None = None) -> Iterator[tuple[_Item, ...]]:
    for items in itertools.combinations(all_items, 2):
        datasets = {each.dataset for each in items}
        if len(datasets) == len(items):
            yield items
            if recorder is not None and recorder.dataset not in datasets:
                yield (*items, recorder)


@pytest.mark.parametrize(
    ("items", "recorder", "least"),
    [(_ITEMS, _RECORDER, 500), (_DOUBTFUL, replace(_RECORDER, says=None), 300)],
    ids=["rows", "doubtful"],
)
def test_a_takedown_closes_only_the_rows_and_names_each_version_that_still_has_one(
    store, buckets, monkeypatch: pytest.MonkeyPatch, items, recorder, least
):
    # The versions have no files, and one transaction has one time, so no purge can follow in it.
    monkeypatch.setattr(takedown, "reconcile_withdrawn", lambda *_, **__: Reconciled())
    ids = _datasets(store)
    wrong: dict[str, None] = {}
    runs = 0
    with store.transaction() as tx:
        for held in _stores(items, recorder):
            with _undone(tx):
                versions = _filled(tx, held, ids)
                for down in versions:
                    with _undone(tx):
                        wrong |= dict.fromkeys(_wrong(tx, buckets, down, versions, held))
                    runs += 1
        tx.execute("ROLLBACK")
    assert runs > least
    assert not wrong, "\n".join(wrong)
