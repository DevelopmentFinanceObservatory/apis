# ruff: noqa: F811 (tests take the imported fixtures by name)
"""Takedowns over generated stores of both APIs, against what each version really holds. The rows of
a version stand in its trace, so no file is read: `test_matching_versions_live` reads files."""

from __future__ import annotations

import json
import random
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from dfo_apis.datasets.serving.builds import takedown
from dfo_apis.datasets.serving.builds.takedown import (
    Reconciled,
    planned_matches,
    planned_takedown,
    take_down,
    withdraw_matches,
)
from dfo_apis.datasets.versions.storage import matching_versions
from dfo_apis.datasets.versions.storage.matching_versions import find_matches
from dfo_apis.stores.database import v2_versions, withheld_rows
from dfo_apis.stores.database.pinned_map import VersionReference
from dfo_apis.stores.database.store import Transaction
from dfo_apis.stores.database.withheld_rows import WithheldRows
from tests.apis.datasets.serving.builds.test_takedown_live import (
    buckets,  # noqa: F401 (fixture)
    store,  # noqa: F401 (fixture)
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

_WRONG = "Wrong"
_ENTRY = WithheldRows(version_id="", stat_var=_WRONG)
_ROWS = (("Wrong",), ("Wrong", "Sound"), ("Sound",), ("Sound", "Other"))
_NOW = datetime(2026, 1, 1, tzinfo=UTC)


@dataclass(frozen=True)
class _Version:
    """A version of a generated store. `rows` are the variables it has a figure of or was computed
    from, and `made_from` the versions it reads, groups or cuts. `lost` says that one of those has
    no row in the store any more, and `twin` is the v2 version the map binds a v1 pair to."""

    name: VersionReference
    rows: frozenset[str]
    made_from: tuple[VersionReference, ...] = ()
    lost: bool = False
    twin: str | None = None
    vague: bool = field(default=False)
    """Its record does not say which variables it has."""


def _generated(choose: random.Random) -> list[_Version]:
    made: list[_Version] = []

    def cv() -> str:
        return f"cv_{len(made) + 1:032x}"

    def base(name: VersionReference, **fields) -> None:
        rows = frozenset(choose.choice(_ROWS))
        made.append(_Version(name, rows, vague=choose.random() < 0.2, **fields))

    for _ in range(choose.randint(2, 3)):
        base(cv())
    for _ in range(choose.randint(1, 3)):
        v2 = [each for each in made if isinstance(each.name, str)]
        if choose.random() < 0.2:
            base(cv(), lost=True)
            continue
        read = choose.sample(v2, choose.randint(1, 2))
        rows = frozenset().union(*(each.rows for each in read))
        made.append(_Version(cv(), rows, made_from=tuple(each.name for each in read)))
    for number in range(choose.randint(1, 3)):
        dataset = f"spec_{number + 1:032x}"
        old = (dataset, cv())
        plain = [each for each in made if isinstance(each.name, str) and not each.made_from]
        if choose.random() < 0.4:
            twin = choose.choice(plain)
            made.append(_Version(old, twin.rows, twin=str(twin.name)))
        else:
            base(old, lost=choose.random() < 0.2)
        if choose.random() < 0.6:
            made.append(_Version((dataset, cv()), made[-1].rows, made_from=(old,)))
    return made


def _stored(tx: Transaction, versions: list[_Version]) -> None:
    for number, each in enumerate(versions):
        trace: dict[str, object] = {"rows": sorted(each.rows)}
        if not each.vague:
            trace["resolved_stat_vars"] = [{"ref": f"dcid:{row}"} for row in sorted(each.rows)]
        lost = f"cv_{'f' * 31}{number:x}"
        if isinstance(each.name, str):
            inputs = [lost] if each.lost else each.made_from
            dataset = f"spec_{number + 256:032x}"
            tx.execute(
                "INSERT INTO datasets.spec_registry (spec_id, identity_version, identity_bytes, "
                "identity_digest) VALUES (%s, '2', '', '')",
                (dataset,),
            )
            v2_versions.insert_dataset(tx, dataset_id=dataset, identity_version="2")
            v2_versions.insert_version(
                tx,
                v2_versions.Version(
                    version_id=each.name,
                    dataset_id=dataset,
                    built_at=_NOW,
                    read_at=_NOW,
                    release=None,
                    release_read_at=_NOW,
                    facts={"rows_sha256": f"{number:064x}"},
                    files={},
                    inputs={f"x{at}": str(it) for at, it in enumerate(inputs)},
                    manifest={"trace": trace, "output_profile": {"stat_vars_within_trace": True}},
                ),
            )
            continue
        dataset, version = each.name
        below = each.made_from[0][1] if each.made_from else lost if each.lost else None
        body = {"trace": trace, "output_profile": {"stat_vars_within_trace": True}}
        tx.execute(
            "INSERT INTO datasets.version_record (subject_id, subject_kind, content_version, "
            "schema_version, immutable_body, recorded_at, frame_sha256, base_content_version, "
            "frame_summed) VALUES (%s, 'spec', %s, 1, %s::jsonb, now(), %s, %s, %s)",
            (dataset, version, json.dumps(body), f"{number:064x}", below, True if below else None),
        )
        if each.twin is not None:
            tx.execute(
                "INSERT INTO datasets.pinned_version_map (old_dataset, old_version, dataset_id, "
                "new_version, support) SELECT %s, %s, dataset_id, id, 'single' "
                "FROM datasets.v2_version WHERE id = %s",
                (dataset, version, each.twin),
            )


def _tainted(versions: list[_Version], named: VersionReference) -> set[VersionReference]:
    """The versions that a takedown of `named` must close: it, those with the wrong row, and those
    made from, or bound to, one of either."""
    bad = {named} | {each.name for each in versions if _WRONG in each.rows}
    grown = True
    while grown:
        more = {each.name for each in versions if {*each.made_from, each.twin} & bad} | {
            each.twin for each in versions if each.twin is not None and each.name in bad
        }
        grown = not more <= bad
        bad |= more
    return bad


def _closed(tx: Transaction) -> set[VersionReference]:
    closed: set[VersionReference] = {
        row["version_id"] for row in tx.fetch_all("SELECT version_id FROM datasets.withdrawal")
    }
    return closed | {
        (row["subject_id"], row["content_version"])
        for row in tx.fetch_all(
            "SELECT subject_id, content_version FROM datasets.version_revocation"
        )
    }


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


@pytest.fixture
def rows_in_the_trace(monkeypatch) -> None:
    def matched(trace: Mapping[str, object], entries) -> WithheldRows | None:
        rows = trace["rows"]
        return next((each for each in entries if each.stat_var in rows), None)

    monkeypatch.setattr(
        matching_versions, "stored_row", lambda base, entries, **_: matched(base.trace, entries)
    )
    monkeypatch.setattr(matching_versions, "_v1_table", lambda stored, artifacts: None)
    monkeypatch.setattr(
        matching_versions,
        "refused_rows",
        lambda _, entries, *, trace, index: matched(trace, entries),
    )
    # The versions have no files, and one transaction has one time, so no purge can follow in it.
    monkeypatch.setattr(takedown, "reconcile_withdrawn", lambda *_, **__: Reconciled())


@pytest.mark.parametrize("part", range(4))
def test_a_takedown_closes_every_version_with_the_row_and_no_other(
    store, buckets, rows_in_the_trace, part
):
    """Whichever version with the row the operator names. The dry run says the same, and a repeat
    finds nothing."""
    run = {"reason": "licence", "withdrawn_by": "ops"}
    artifacts = SimpleNamespace(named_objects=buckets.__getitem__)
    takedowns = 0
    with store.transaction() as tx:
        one = _OneTransaction(tx)
        for seed in range(part, 240, 4):
            with _undone(tx):
                versions = _generated(random.Random(seed))
                _stored(tx, versions)
                for down in versions:
                    # The first run is refused for a version without the row.
                    if _WRONG not in down.rows:
                        continue
                    with _undone(tx):
                        root = down.name if isinstance(down.name, str) else "@".join(down.name)
                        plan = planned_takedown(one, root, rows=[_ENTRY])
                        planned = find_matches(
                            one, artifacts, plan.rows, index=None, without=plan.references
                        ).found
                        also = planned_matches(one, root, planned)

                        outcome = take_down(one, buckets, version_id=root, rows=[_ENTRY], **run)
                        assert {each.stat_var for each in withheld_rows.standing(tx)} == {_WRONG}
                        rows = {"index": None, "without": outcome.references}
                        matches = find_matches(one, artifacts, outcome.rows, **rows)
                        assert matches.found == planned
                        assert matches.unread.keys() == {
                            each.name
                            for each in versions
                            if each.lost and each.vague and _WRONG not in each.rows
                        }, (seed, down)
                        withdraw_matches(one, buckets, outcome, matches.found, **run)

                        expected = _tainted(versions, down.name)
                        assert _closed(tx) == expected, (seed, down)
                        assert plan.references | also.references == expected, (seed, down)
                        assert outcome.references == expected, (seed, down)
                        assert not find_matches(one, artifacts, outcome.rows, index=None).found
                    takedowns += 1
        tx.execute("ROLLBACK")
    assert takedowns > 150
