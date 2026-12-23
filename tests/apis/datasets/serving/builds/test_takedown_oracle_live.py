# ruff: noqa: F811 (tests take the imported fixtures by name)
"""What a takedown leaves served, judged by the rows alone, against a migrated Postgres clone.

Each store has two datasets with one version or two, alone and beside a third dataset that records a
cut of the same rows. Every version in it is taken down in turn, and each time the test asks which
versions still answer with a country row of the frame taken down. It knows which rows each version
was filled with, and nothing of how the takedown looks for them.

Every version has the digest of its rows. Groupings, derived versions, records with no digest or an
older id, rows of the version map and a second takedown are left to the other tests."""

from __future__ import annotations

import itertools
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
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
from dfo_apis.stores.database.version_id import base_version_id, party_totals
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
}
"""The rows of each frame. `C` is what `R` and `R2` are once their party totals are left out."""
_DIGESTS = {frame: str(place) * 64 for place, frame in enumerate(_FRAMES, 1)}


@dataclass(frozen=True)
class _Item:
    """A dataset and the frames of its versions. The second frame is a cut of the first, which its
    record says when `recorded`. `bound` says that a row binds the v1 dataset to the v2 one of its
    own family."""

    dataset: str
    frames: tuple[str, ...]
    bound: bool = False
    recorded: bool = True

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
    """A version in the store, by the name a run gives it."""

    name: str
    item: _Item
    frame: str

    @property
    def countries(self) -> set[str]:
        return {row for row in _FRAMES[self.frame] if not row.startswith("total")}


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
    return named


def _filled(tx: Transaction, items: tuple[_Item, ...], ids: Mapping[str, str]) -> list[_Held]:
    held: list[_Held] = []
    now = datetime.now(UTC)
    for item in items:
        dataset, base = ids[item.dataset], None
        for frame in item.frames:
            digest = _DIGESTS[frame]
            if not item.api:
                version = base_version_id(dataset_id=dataset, rows_sha256=digest)
                v2_versions.insert_version(
                    tx,
                    v2_versions.Version(
                        version_id=version,
                        dataset_id=dataset,
                        built_at=now,
                        read_at=now,
                        release=None,
                        release_read_at=now,
                        facts={"rows_sha256": digest},
                        files={},
                        inputs={},
                    ),
                )
                held.append(_Held(version, item, frame))
                continue
            version = mint_content_version(frame_sha256=digest)
            tx.execute(
                "INSERT INTO datasets.version_record (subject_id, subject_kind, content_version, "
                "schema_version, immutable_body, recorded_at, frame_sha256, base_content_version, "
                "frame_summed) VALUES (%s, 'spec', %s, 1, '{}', now(), %s, %s, %s)",
                (dataset, version, digest, base, None if base is None else False),
            )
            held.append(_Held(f"{dataset}@{version}", item, frame))
            base = version if item.recorded else None
        if item.bound:
            tx.execute(
                "INSERT INTO datasets.id_map (old_id, new_id, kind, support) "
                "VALUES (%s, %s, 'spec_v1', 'single')",
                (dataset, ids["own kept"]),
            )
    return held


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


def _wrong(
    tx: Transaction, buckets, down: _Held, versions: list[_Held], items: tuple[_Item, ...]
) -> Iterator[str]:
    """What the takedown of `down` gets wrong: a version it closes that has other rows, one it
    leaves unnamed with a country row of `down`, and one of the same question that it lets a person
    accept although a record ties the rows. A run that refuses names what to take down in its
    place."""
    store, why = _OneTransaction(tx), {"reason": "licence", "withdrawn_by": "ops"}
    try:
        if down.item.api:
            dataset, version = down.name.split("@")
            standing = take_down_api(store, buckets, (dataset, version), **why).family.standing
        else:
            standing = take_down(store, buckets, version_id=down.name, **why).standing
    except HeldByV2 as refused:
        assert refused.versions
        return
    closed = {
        row["name"]
        for row in tx.fetch_all(
            "SELECT version_id AS name FROM datasets.withdrawal UNION ALL "
            "SELECT subject_id || '@' || content_version FROM datasets.version_revocation"
        )
    }
    assert down.name in closed
    # The takedown of a v1 version takes down the one it is a cut of, with every cut of that.
    whole = down.item.frames[0] if down.item.api and down.item.recorded else down.frame
    named = {
        each.item
        for each in versions
        if each.name in standing and each.item.api and each.item.recorded
    }
    for each in versions:
        pair = f"{down.item} {down.frame}, {each.item} {each.frame}"
        if each.name in closed:
            if not _FRAMES[each.frame] <= _FRAMES[whole]:
                yield f"closed with other rows: {pair}"
        elif each.name in standing:
            if (
                each.item.question == down.item.question
                and _tied(down.frame, each.frame, items)
                and _acceptable(standing[each.name].relation)
            ):
                yield f"can be accepted as {standing[each.name].relation}: {pair}"
        elif (
            each.countries & down.countries
            and each.item not in named
            and _cannot_be_found(down, each, items) is None
        ):
            yield f"left unnamed: {pair}"


def _tied(frame: str, other: str, items: tuple[_Item, ...]) -> bool:
    """Whether the frames are one, or the cuts the store records lead from one to the other."""
    reached, cuts = {frame}, [{*each.frames} for each in items if each.recorded]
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


def _stores() -> Iterator[tuple[_Item, ...]]:
    for items in itertools.combinations(_ITEMS, 2):
        datasets = {each.dataset for each in items}
        if len(datasets) == len(items):
            yield items
            if _RECORDER.dataset not in datasets:
                yield (*items, _RECORDER)


def test_a_takedown_closes_only_the_rows_and_names_each_version_that_still_has_one(
    store, buckets, monkeypatch: pytest.MonkeyPatch
):
    # The versions have no files, and one transaction has one time, so no purge can follow in it.
    monkeypatch.setattr(takedown, "reconcile_withdrawn", lambda *_, **__: Reconciled())
    ids = _datasets(store)
    wrong: dict[str, None] = {}
    runs = 0
    with store.transaction() as tx:
        for items in _stores():
            with _undone(tx):
                versions = _filled(tx, items, ids)
                for down in versions:
                    with _undone(tx):
                        wrong |= dict.fromkeys(_wrong(tx, buckets, down, versions, items))
                    runs += 1
        tx.execute("ROLLBACK")
    assert runs > 500
    assert not wrong, "\n".join(wrong)
