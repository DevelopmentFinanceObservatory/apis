# ruff: noqa: F811 (tests take the imported fixtures by name)
"""What a lift frees after a takedown (`stores.database.takedown_causes`), what ends the withdrawal
of a freed id, and what a later takedown does, against a migrated Postgres clone. A build is not
run here: `takedown_causes.end` stands for the one that issues an id again."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from functools import partial

import pg8000.exceptions
import pytest
from dfo_frame_grammar import mint_content_version

from dfo_apis.datasets.serving.builds.takedown import TakedownRefused, planned_takedown
from dfo_apis.datasets.versions.storage.matching_versions import Matches
from dfo_apis.datasets.versions.storage.version_store import LiveVersionRecordWriter
from dfo_apis.maintenance import takedown_command
from dfo_apis.stores.database import dataset_blocks, takedown_causes, v2_versions, withheld_rows
from dfo_apis.stores.database.version_id import base_version_id
from dfo_apis.stores.database.withheld_rows import WithheldRows
from tests.apis.datasets.serving.builds._support import build_deps, register_definition
from tests.apis.datasets.serving.builds.test_build_live import _sql
from tests.apis.datasets.serving.builds.test_dataset_block_live import (
    _count_rows,
    _v1_record,
    lift,  # noqa: F401 (fixture)
)
from tests.apis.datasets.serving.builds.test_takedown_live import (
    _DERIVED,
    _RUNTIME,
    _copy_version,
    _publish,
    _take_down,
    buckets,  # noqa: F401 (fixture)
    command,  # noqa: F401 (fixture)
    imports_to_no_other_id,  # noqa: F401 (fixture)
    jobs,  # noqa: F401 (fixture)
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

# The digest every version `_built` makes has, and that of its cut.
_ROWS, _CUT_ROWS = "0" * 64, "c" * 64
_OLD, _OLD_CUT = (mint_content_version(frame_sha256=each) for each in (_ROWS, _CUT_ROWS))


# Two versions of other datasets that have the withdrawn row: one with the rows of the version
# named, and one with others beside them.
_SAME, _OTHER = "cv_" + "5" * 32, "cv_" + "6" * 32


@dataclass(frozen=True)
class _Family:
    """One question: its `dataset`, the `posted` id an alias binds to it, and the `derived` dataset.
    `root` is the version with the rows, which v2 and version 1 both have, and `_OLD_CUT` a cut of
    it. The search finds the rest of `matches` by the rows."""

    dataset: str
    posted: str
    derived: str

    @property
    def root(self) -> str:
        return base_version_id(dataset_id=self.dataset, rows_sha256=_ROWS)

    def named(self, path: str) -> str:
        return self.root if path == "v2" else f"{self.dataset}@{_OLD}"

    @property
    def matches(self) -> dict:
        row = WithheldRows(version_id=self.root, stat_var="Aid")
        return dict.fromkeys(((self.posted, _OLD), _SAME, _OTHER), row)

    @property
    def same_rows(self) -> set[str]:
        """Every id that only its name frees."""
        return {f"{self.dataset}@{_OLD}", f"{self.posted}@{_OLD}", _SAME}

    @property
    def cut(self) -> str:
        return f"{self.dataset}@{_OLD_CUT}"


@pytest.fixture
def family(store, jobs, buckets) -> _Family:
    deps = build_deps(store)
    made = _Family(
        dataset=register_definition(deps),
        posted=register_definition(deps, window={"kind": "latest"}),
        derived=register_definition(deps, window={"kind": "range", "start_year": 2001}),
    )
    writer = LiveVersionRecordWriter(store=store)
    for record in (
        replace(_v1_record(made.dataset, _OLD), frame_sha256=_ROWS),
        replace(_v1_record(made.posted, _OLD), frame_sha256=_ROWS),
        replace(_v1_record(made.dataset, _OLD_CUT, base=_OLD), frame_sha256=_CUT_ROWS),
    ):
        writer.record_version(record)
    _count_rows()
    _publish(store, jobs, buckets, made.dataset, made.root)
    _publish(store, jobs, buckets, made.derived, _DERIVED, inputs={"x": made.root})
    _sql(
        "INSERT INTO datasets.pinned_version_map (old_dataset, old_version, new_version, "
        "dataset_id, support) VALUES (%s, %s, %s, %s, 'rows_equal')",
        made.dataset,
        _OLD,
        made.root,
        made.dataset,
    )
    for version, digest in ((_SAME, _ROWS), (_OTHER, "6" * 64)):
        _copy_version(version, of=made.root)
        _sql(
            "UPDATE datasets.v2_version SET facts = facts || jsonb_build_object('rows_sha256', "
            "%s::text) WHERE id = %s",
            digest,
            version,
        )
    return made


@pytest.fixture
def close(family, command, buckets, monkeypatch, store):
    """`command` with a search that finds the versions of the family that are not closed yet."""

    def find(store, artifacts, rows, *, without, **_):
        with store.transaction() as tx:
            closed = takedown_causes.closed(
                tx, [each if isinstance(each, str) else "@".join(each) for each in family.matches]
            )
            stored = {row["id"] for row in tx.fetch_all("SELECT id FROM datasets.v2_version")}
        found = {
            each: row
            for each, row in family.matches.items()
            if each not in without
            and (each if isinstance(each, str) else "@".join(each)) not in closed
            and (each in stored or not isinstance(each, str))
        }
        return Matches(found=found, unread={}, compared=9)

    monkeypatch.setattr(takedown_command, "find_matches", find)
    return partial(command, buckets)


def _leave_only_api_versions() -> None:
    _sql("DELETE FROM datasets.pinned_version_map")
    _sql("UPDATE datasets.v2_dataset SET latest_version = NULL")
    _sql("DELETE FROM datasets.operation WHERE kind IS NOT NULL")
    _sql("DELETE FROM datasets.version_source")
    _sql("DELETE FROM datasets.v2_version")


def _standing(store, *ids: str) -> dict[str, set[tuple[str, str]]]:
    with store.transaction() as tx:
        found = takedown_causes.standing(tx, ids)
    return {each: {(cause.root, cause.why) for cause in causes} for each, causes in found.items()}


def _end(store, *ids: str, read_at: datetime | None = None) -> set[str]:
    """Those of `ids` whose closing a build that began reading at `read_at` could end."""
    now = read_at or datetime.now(UTC) + timedelta(seconds=1)
    with store.transaction() as tx:
        v2_versions.lock_retention(tx)
        return {each for each in ids if takedown_causes.end(tx, each, read_at=now, job="job_1")}


def _closed(store, *ids: str) -> set[str]:
    with store.transaction() as tx:
        return takedown_causes.closed(tx, ids)


def _blocked(store, dataset: str) -> bool:
    with store.transaction() as tx:
        return bool(dataset_blocks.blocked_datasets(tx, [dataset]))


@pytest.mark.parametrize("path", ["v2", "api"])
@pytest.mark.parametrize("ended_by", ["lift", "source-corrected"])
def test_a_lift_alone_frees_no_id_that_has_the_rows_of_the_version(
    store, close, lift, family, path, ended_by
):
    """What was made from the version, and a match with other rows beside the withdrawn one, are free
    as soon as every block of the version is lifted, and only for a build that began after that."""
    if path == "api":
        _leave_only_api_versions()
    named = family.named(path)
    corrected = {"source_corrected": True} if ended_by == "source-corrected" else {}
    v2 = path == "v2"
    rows = {family.root, *family.same_rows} if v2 else family.same_rows - {_SAME}
    freed_by_lift = {family.cut, *([_DERIVED, _OTHER] if v2 else [])}

    close(named, matches=3 if v2 else 1, **corrected)

    assert _closed(store, *rows, *freed_by_lift) == rows | freed_by_lift
    if ended_by == "lift":
        assert _standing(store, *rows, *freed_by_lift) == {
            **{each: {(named, "rows")} for each in (*rows, *({_OTHER} & freed_by_lift))},
            **{each: {(named, "made_from")} for each in freed_by_lift - {_OTHER}},
        }
        assert _end(store, *rows, *freed_by_lift) == set()
        status, line = lift(family.dataset, "--apply")
        assert (status, line["freed"]) == (0, sorted(freed_by_lift))
        assert line["stays_closed"] == {each: [f"rows: {named}"] for each in sorted(rows)}
    with store.transaction() as tx:
        freed = takedown_causes.freed_at(tx, rows | freed_by_lift)
    assert freed.keys() == freed_by_lift
    assert _end(store, *rows, *freed_by_lift, read_at=min(freed.values())) == set()
    assert _end(store, *rows, *freed_by_lift) == freed_by_lift
    assert _closed(store, *rows, *freed_by_lift) == rows


def test_a_plain_build_may_issue_a_freed_match_again(store, close, lift, family):
    """A build that reads its source alone does not know what its rows were made from. Its rows are
    compared with the withdrawn ones, so the cause that names them is enough."""
    close(family.root, matches=3)
    plain = takedown_causes.Build(datetime.now(UTC) + timedelta(seconds=60), knows_source=False)
    for may in (False, True):
        with store.transaction() as tx:
            assert takedown_causes.may_end(tx, _OTHER, plain) is may
            assert not takedown_causes.may_end(tx, _SAME, plain)
            assert not takedown_causes.may_end(tx, _DERIVED, plain)
        if not may:
            lift(family.dataset, "--apply")


def test_a_match_closed_before_the_rows_were_kept_is_freed_only_by_name(store, close, lift, family):
    """An earlier release gave a version with the same rows a `rows` cause and the withdrawal of the
    operator, or that of a derived version."""
    close(family.root, matches=3)
    _sql(
        "UPDATE datasets.withdrawal SET withdrawn_by = 'lineage:' || %s WHERE version_id = %s",
        family.root,
        _OTHER,
    )
    assert _OTHER in lift(family.dataset, "--apply")[1]["stays_closed"]


@pytest.mark.parametrize("path", ["v2", "api"])
def test_a_named_id_is_freed_alone_and_moves_to_the_history(store, close, lift, family, path):
    """`--reissue` frees the ids it names, before or after the blocks are lifted, and its dry run
    writes nothing. A v1 version is served again at once, with its cut, since nothing builds one.
    The database moves the closing with its purge row, once."""
    close(family.root, matches=3)
    named = family.named(path)
    rows = {family.root, *family.same_rows}
    issued = set() if path == "v2" else {named, family.cut}

    status, planned = lift(family.dataset, "--reissue", named)

    assert (status, planned["event"]) == (0, "datasets_block_lift_planned")
    assert planned["freed"] == sorted({named, _DERIVED, _OTHER, family.cut} - issued)
    assert planned["issued_again"] == sorted(issued)
    assert set(planned["stays_closed"]) == rows - {named}
    assert named in _standing(store, named) and _blocked(store, family.dataset)

    lift(family.dataset, "--apply")
    assert lift(family.dataset, "--apply")[0] == 1
    unknown = "cv_" + "f" * 32
    assert lift(family.dataset, "--reissue", unknown, "--apply")[0] == 1
    assert named in _standing(store, named)
    status, freed = lift(family.dataset, "--reissue", named, "--apply")

    assert (status, freed["blocks"], freed["freed"]) == (0, [], planned["freed"])
    assert freed["issued_again"] == planned["issued_again"]
    assert _closed(store, named, family.cut) == {named, family.cut} - issued
    assert _end(store, *rows) == {named} - issued
    assert _end(store, named) == set()
    assert _closed(store, *rows) == rows - {named}
    history = _sql(
        "SELECT closed, reason, withdrawn_by, listed_at IS NOT NULL, ended_by "
        "FROM datasets.withdrawal_ended WHERE closed = %s",
        named,
    )
    ended = ("ops", True, "job_1") if path == "v2" else (None, False, "admin lift-block")
    assert history == [(named, "licence withdrawn", *ended)]
    assert _sql("SELECT 1 FROM datasets.withdrawal_purge WHERE version_id = %s", named) == []


# A lift that names a v1 version issues it again at once, so that path has no freed case.
@pytest.mark.parametrize(
    ("path", "issued"),
    [("v2", True), ("v2", False), ("api", True)],
    ids=["v2-issued", "v2-freed", "api-issued"],
)
def test_a_second_takedown_closes_and_blocks_as_the_first_did(
    store, close, lift, family, path, issued
):
    """A repeated command is refused, since it can be an old one, and writes nothing. With `again`
    the version is withdrawn or stays so, its dataset is blocked, and nothing of it is free. The
    rows it was taken down with are in force again without being named."""
    if path == "api":
        _leave_only_api_versions()
    named = family.named(path)
    count = 3 if path == "v2" else 1
    ids = {named, f"{family.dataset}@{_OLD}", family.cut}
    if path == "v2":
        ids.add(_DERIVED)
    close(named, matches=count)
    first = _standing(store, *ids)
    version = named.rpartition("@")[2]
    lift(family.dataset, "--reissue", named, "--apply")
    if issued and path == "v2":
        assert _end(store, *ids) == ids - {f"{family.dataset}@{_OLD}"}

    for dry_run in (True, False):
        status, lines = close(named, dry_run=dry_run, rows=())
        assert (status, lines[-1]["event"]) == (1, "datasets_maintenance_failed")
    assert (named in _closed(store, named)) is not issued
    assert not _blocked(store, family.dataset)

    _, lines = close(named, dry_run=True, again=True, rows=())
    planned = next(line for line in lines if line["event"] == "datasets_takedown_planned")
    assert "--again" in planned["command"]
    _, lines = close(named, again=True, components=False, rows=())
    done = next(line for line in lines if line["event"] == "datasets_version_taken_down")
    for line in (planned, done):
        assert [row["variable"] for row in line["rows"]] == ["Aid"]
    assert done["blocked_datasets"] == [family.dataset]
    with store.transaction() as tx:
        assert withheld_rows.standing(tx) == {WithheldRows(version_id=version, stat_var="Aid")}

    assert "--again" not in lines[-1]["command"]
    assert _closed(store, *ids) == ids
    assert _blocked(store, family.dataset)
    assert _standing(store, *ids) == first
    assert _end(store, *ids) == set()
    # A repeat of the second takedown finds it standing.
    close(named, rows=())
    assert _blocked(store, family.dataset)
    assert _standing(store, *ids) == first


def test_an_id_two_takedowns_closed_is_free_once_both_are_lifted(store, buckets, lift, family):
    """The second takedown names a version the first had closed as derived from its own."""
    _take_down(store, buckets, family.root)
    _take_down(store, buckets, _DERIVED)
    assert _standing(store, _DERIVED) == {
        _DERIVED: {(family.root, "made_from"), (_DERIVED, "rows")}
    }

    assert lift(family.dataset, "--apply")[1]["stays_closed"][_DERIVED] == [f"rows: {_DERIVED}"]
    assert _end(store, _DERIVED) == set()
    lift(family.derived, "--reissue", _DERIVED, "--apply")
    assert _end(store, _DERIVED) == {_DERIVED}


@pytest.fixture
def unrecorded(store, buckets, family) -> _Family:
    """A takedown by an image that records no cause."""
    _take_down(store, buckets, family.root)
    _sql("DELETE FROM datasets.takedown_cause")
    return family


def test_an_id_with_no_cause_is_freed_only_by_name(store, buckets, lift, unrecorded):
    """A later takedown that reaches it does not make it free after a lift either."""
    ids = {unrecorded.root, _DERIVED, f"{unrecorded.dataset}@{_OLD}", unrecorded.cut}
    _take_down(store, buckets, unrecorded.root)

    _, line = lift(unrecorded.dataset, "--reissue", _DERIVED, "--apply")

    assert line["freed"] == [_DERIVED]
    assert line["stays_closed"].keys() == ids - {_DERIVED}
    assert _end(store, *ids) == {_DERIVED}


def test_a_lift_finds_the_ids_with_no_cause_that_one_takedown_closed(store, lift, unrecorded):
    ids = {unrecorded.root, _DERIVED, f"{unrecorded.dataset}@{_OLD}", unrecorded.cut}
    _, line = lift(unrecorded.dataset, "--apply")
    assert (line["freed"], line["stays_closed"].keys()) == ([], ids)


@pytest.mark.skipif(not _RUNTIME, reason="set DATASET_STORE_RUNTIME_DB_USER to check its grants")
def test_the_runtime_role_cannot_delete_a_withdrawal_or_write_its_history(store, buckets, family):
    _take_down(store, buckets, family.root)
    for statement in (
        "DELETE FROM datasets.withdrawal",
        "DELETE FROM datasets.takedown_cause",
        "UPDATE datasets.takedown_cause SET why = 'made_from'",
        "INSERT INTO datasets.withdrawal_ended (closed, withdrawn_at, ended_by) "
        "VALUES ('cv_x', now(), 'ops')",
        "UPDATE datasets.dataset_block SET version_id = 'cv_" + "0" * 32 + "'",
    ):
        with pytest.raises(pg8000.exceptions.DatabaseError) as denied, store.transaction() as tx:
            tx.execute(statement)
        assert denied.value.args[0]["C"] == "42501"


def test_a_withdrawal_does_not_end_while_a_block_stands_on_a_dataset_it_concerns(
    store, buckets, lift, family
):
    """The cause names a version of another dataset for the derived one. A dataset of neither, or a
    takedown that ended before, stops nothing."""
    _take_down(store, buckets, family.root)
    lift(family.dataset, "--apply")
    pair = f"{family.dataset}@{_OLD_CUT}"
    unrelated = "spec_" + "7" * 32

    def block(dataset: str) -> None:
        _sql(
            "INSERT INTO datasets.dataset_block (dataset_id, version_id, reason_code, set_by) "
            "VALUES (%s, %s, 'version_withdrawn', 'ops')",
            dataset,
            "cv_" + "7" * 32,
        )

    build = takedown_causes.Build(datetime.now(UTC) + timedelta(seconds=1), knows_source=True)
    for dataset, closed in ((family.dataset, {_DERIVED, pair}), (family.derived, {_DERIVED})):
        block(dataset)
        for each in closed:
            assert _end(store, each) == set()
            with store.transaction() as tx:
                assert not takedown_causes.may_end(tx, each, build)
        # The lift that frees an id says whose block still keeps it closed.
        _, line = lift(family.derived, "--reissue", _DERIVED)
        other = [family.dataset] if dataset == family.dataset else []
        assert line["blocked_by"].get(_DERIVED, []) == other
        _sql("DELETE FROM datasets.dataset_block WHERE lifted_at IS NULL")
    block(unrelated)
    _sql(
        "INSERT INTO datasets.takedown_cause "
        "(closed, root, why, set_by, set_at, freed_at, freed_by, free_reason) "
        "VALUES (%s, %s, 'rows', 'ops', '2020-01-01', '2020-01-02', 'ops', 'r')",
        _DERIVED,
        f"{unrelated}@{_OLD}",
    )
    assert _end(store, _DERIVED, pair) == {_DERIVED, pair}


def test_a_planned_takedown_of_a_freed_version_needs_again(store, buckets, lift, family):
    _take_down(store, buckets, family.root)
    lift(family.dataset, "--reissue", family.root, "--apply")
    with pytest.raises(TakedownRefused):
        planned_takedown(store, family.root)
    assert planned_takedown(store, family.root, again=True).versions == [family.root, _DERIVED]
