# ruff: noqa: F811 (tests take the imported fixtures by name)
"""What a lift frees after a takedown (`stores.database.takedown_causes`), what ends the withdrawal
of a freed id, and what a later takedown does, against a migrated Postgres clone. A build is not
run here: `takedown_causes.end` stands for the one that issues an id again."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta

import pg8000.exceptions
import pytest
from dfo_frame_grammar import mint_content_version

from dfo_apis.datasets.serving.builds.takedown import (
    TakedownRefused,
    planned_closure,
    take_down_api,
)
from dfo_apis.datasets.versions.storage.version_store import LiveVersionRecordWriter
from dfo_apis.stores.database import dataset_blocks, takedown_causes, v2_versions
from dfo_apis.stores.database.version_id import base_version_id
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


@dataclass(frozen=True)
class _Family:
    """One question: its `dataset`, the `posted` id an alias binds to it, and the `derived` dataset.
    `root` is the version with the rows, which v2 and `/api` both hold, and `_OLD_CUT` a cut of it."""

    dataset: str
    posted: str
    derived: str

    @property
    def root(self) -> str:
        return base_version_id(dataset_id=self.dataset, rows_sha256=_ROWS)

    @property
    def same_rows(self) -> set[str]:
        """Every id but the root's that has the rows."""
        return {
            base_version_id(dataset_id=self.posted, rows_sha256=_ROWS),
            f"{self.dataset}@{_OLD}",
            f"{self.posted}@{_OLD}",
        }

    @property
    def cuts(self) -> set[str]:
        return {
            f"{self.dataset}@{_OLD_CUT}",
            *(
                base_version_id(dataset_id=each, rows_sha256=_CUT_ROWS)
                for each in (self.dataset, self.posted)
            ),
        }


@pytest.fixture
def family(store, jobs, buckets) -> _Family:
    deps = build_deps(store)
    made = _Family(
        dataset=register_definition(deps),
        posted=register_definition(deps, window={"kind": "latest"}),
        derived=register_definition(deps, window={"kind": "range", "start_year": 2001}),
    )
    _sql(
        "INSERT INTO datasets.spec_alias (posted_spec_id, served_spec_id) VALUES (%s, %s)",
        made.posted,
        made.dataset,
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
    return made


def _leave_only_api_versions() -> None:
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
def test_a_lift_alone_frees_no_id_that_has_the_withdrawn_rows(
    store, buckets, command, lift, family, path, ended_by
):
    """The rows cannot be issued again under any id of the dataset. The cuts are free as soon as
    every block of the version is lifted, and only for a build that began after that."""
    if path == "api":
        _leave_only_api_versions()
    named = family.root if path == "v2" else f"{family.dataset}@{_OLD}"
    corrected = {"source_corrected": True} if ended_by == "source-corrected" else {}
    rows = {family.root, *family.same_rows}
    made_from = family.cuts | ({_DERIVED} if path == "v2" else set())

    command(buckets, named, **corrected)

    assert _closed(store, *rows, *made_from) == rows | made_from
    if ended_by == "lift":
        assert _standing(store, *rows, *made_from) == {
            **{each: {(named, "rows")} for each in rows},
            **{each: {(named, "made_from")} for each in made_from},
        }
        assert _end(store, *rows, *made_from) == set()
        status, line = lift(family.dataset, "--apply")
        assert (status, line["freed"]) == (0, sorted(made_from))
        assert line["stays_closed"] == {each: [f"rows: {named}"] for each in sorted(rows)}
    with store.transaction() as tx:
        freed = takedown_causes.freed_at(tx, rows | made_from)
    assert freed.keys() == made_from
    assert _end(store, *rows, *made_from, read_at=min(freed.values())) == set()
    assert _end(store, *rows, *made_from) == made_from
    assert _closed(store, *rows, *made_from) == rows


@pytest.mark.parametrize("path", ["v2", "api"])
def test_a_named_id_is_freed_alone_and_moves_to_the_history(
    store, buckets, command, lift, family, path
):
    """`--reissue` frees the ids it names, before or after the blocks are lifted, and its dry run
    writes nothing. The database moves the closing with its purge row, once."""
    command(buckets, family.root)
    named = family.root if path == "v2" else f"{family.dataset}@{_OLD}"
    rows = {family.root, *family.same_rows}

    status, planned = lift(family.dataset, "--reissue", named)

    assert (status, planned["event"]) == (0, "datasets_block_lift_planned")
    assert planned["freed"] == sorted({named, _DERIVED, *family.cuts})
    assert set(planned["stays_closed"]) == rows - {named}
    assert named in _standing(store, named) and _blocked(store, family.dataset)

    lift(family.dataset, "--apply")
    assert lift(family.dataset, "--apply")[0] == 1
    unknown = "cv_" + "f" * 32
    assert lift(family.dataset, "--reissue", unknown, "--apply")[0] == 1
    assert named in _standing(store, named)
    status, freed = lift(family.dataset, "--reissue", named, "--apply")

    assert (status, freed["blocks"], freed["freed"]) == (0, [], planned["freed"])
    assert _closed(store, named) == {named}
    assert _end(store, *rows) == {named}
    assert _end(store, named) == set()
    assert _closed(store, *rows) == rows - {named}
    history = _sql(
        "SELECT closed, reason, withdrawn_by, listed_at IS NOT NULL, ended_by "
        "FROM datasets.withdrawal_ended"
    )
    by, purged = ("ops", True) if path == "v2" else (None, False)
    assert history == [(named, "licence withdrawn", by, purged, "job_1")]
    assert _sql("SELECT 1 FROM datasets.withdrawal_purge WHERE version_id = %s", named) == []


@pytest.mark.parametrize("path", ["v2", "api"])
@pytest.mark.parametrize("issued", [True, False], ids=["issued", "freed"])
def test_a_second_takedown_closes_and_blocks_as_the_first_did(
    store, buckets, command, lift, family, path, issued
):
    """A repeated command is refused, since it can be an old one, and writes nothing. With `again`
    the version is withdrawn or stays so, its dataset is blocked, and nothing of it is free."""
    named = family.root if path == "v2" else f"{family.dataset}@{_OLD}"
    if path == "api":
        _leave_only_api_versions()
    ids = {family.root, *family.same_rows, *family.cuts}
    command(buckets, named)
    first = _standing(store, *ids)
    lift(family.dataset, "--reissue", named, "--apply")
    if issued:
        assert _end(store, *ids) == {named, *family.cuts}

    for dry_run in (True, False):
        status, lines = command(buckets, named, dry_run=dry_run)
        assert (status, lines[-1]["event"]) == (1, "datasets_maintenance_failed")
    assert _closed(store, named) == (set() if issued else {named})
    assert not _blocked(store, family.dataset)

    _, lines = command(buckets, named, dry_run=True, again=True)
    planned = next(line for line in lines if line["event"] == "datasets_takedown_planned")
    assert planned["would_block"] == sorted(
        [family.dataset, family.posted if path == "api" else family.derived]
    )
    assert "--again" in planned["command"]
    _, lines = command(buckets, named, again=True, components=False)

    assert "--again" not in lines[-1]["command"]
    assert _closed(store, *ids) == ids
    assert _blocked(store, family.dataset)
    assert _standing(store, *ids) == first
    assert _end(store, *ids) == set()
    # A repeat of the second takedown finds it standing.
    command(buckets, named)
    assert _blocked(store, family.dataset)
    assert _standing(store, *ids) == first


@pytest.mark.parametrize("path", ["v2", "api"])
def test_a_repeated_takedown_leaves_what_was_freed_or_issued_again(
    store, buckets, command, lift, family, path
):
    """The version stays withdrawn, and its cuts came back sound once the source was corrected."""
    named = family.root if path == "v2" else f"{family.dataset}@{_OLD}"
    if path == "api":
        _leave_only_api_versions()
    command(buckets, named)
    lift(family.dataset, "--apply")
    back = f"{family.dataset}@{_OLD_CUT}"
    assert _end(store, back) == {back}

    _, lines = command(buckets, named, dry_run=True)
    planned = next(line for line in lines if line["event"] == "datasets_takedown_planned")
    _, lines = command(buckets, named)
    taken = next(line for line in lines if line["event"] == "datasets_version_taken_down")

    assert planned["issued_again"] == taken["issued_again"] == [back]
    assert (planned["would_revoke"], planned["would_block"], taken["revoked_pairs"]) == ([], [], [])
    assert _closed(store, back) == set()
    assert not _blocked(store, family.dataset)
    with store.transaction() as tx:
        assert takedown_causes.freed_at(tx, family.cuts).keys() == family.cuts - {back}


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
    ids = {unrecorded.root, _DERIVED, *unrecorded.same_rows, *unrecorded.cuts}
    _take_down(store, buckets, unrecorded.root)

    _, line = lift(unrecorded.dataset, "--reissue", _DERIVED, "--apply")

    assert line["freed"] == [_DERIVED]
    assert line["stays_closed"].keys() == ids - {_DERIVED}
    assert _end(store, *ids) == {_DERIVED}


def test_a_lift_finds_the_ids_with_no_cause_that_one_takedown_closed(store, lift, unrecorded):
    ids = {unrecorded.root, _DERIVED, *unrecorded.same_rows, *unrecorded.cuts}
    _, line = lift(unrecorded.dataset, "--apply")
    assert (line["freed"], line["stays_closed"].keys()) == ([], ids)


def test_a_cut_of_a_version_with_no_digest_is_closed_for_its_rows(store, buckets, lift, family):
    """v2 cannot tell that the uncut rows are withdrawn, so nothing else refuses its build."""
    _sql(
        "UPDATE datasets.version_record SET frame_sha256 = NULL WHERE base_content_version IS NULL"
    )
    _sql("UPDATE datasets.v2_version SET facts = facts - 'rows_sha256'")
    _sql("DELETE FROM datasets.version_record WHERE subject_id = %s", family.posted)
    old = "cv_" + "8" * 32
    writer = LiveVersionRecordWriter(store=store)
    writer.record_version(_v1_record(family.posted, old))
    cut = replace(_v1_record(family.posted, "cv_" + "7" * 32, base=old), frame_sha256="7" * 64)
    writer.record_version(cut)
    named = f"{family.posted}@{old}"
    take_down_api(store, buckets, (family.posted, old), reason="r", withdrawn_by="ops")
    in_v2 = base_version_id(dataset_id=family.posted, rows_sha256="7" * 64)

    assert _standing(store, in_v2) == {in_v2: {(named, "rows"), (named, "made_from")}}
    assert _standing(store, f"{family.posted}@{cut.content_version}") == {
        f"{family.posted}@{cut.content_version}": {(named, "made_from")}
    }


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
        planned_closure(store, version_id=family.root)
    assert planned_closure(store, version_id=family.root, again=True) == [family.root, _DERIVED]
