# ruff: noqa: F811 (tests take the imported fixtures by name)
"""A takedown that names wrong source rows, over versions whose files hold real frames: which stored
versions it finds and closes, and which builds are refused after it. The feed holds `_STAT_VAR` for
Kenya in 2015 and 2016, and the figure of 2016 is the wrong one."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import partial

import pytest

from dfo_apis.datasets.versions.storage import matching_versions
from dfo_apis.datasets.versions.storage.version_store import LiveVersionRecordWriter
from dfo_apis.maintenance import takedown_command
from dfo_apis.maintenance.takedown_command import named_rows
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import (
    dataset_blocks,
    pinned_map,
    takedown_causes,
    v2_versions,
    withheld_rows,
)
from dfo_apis.stores.database.store import Transaction
from dfo_apis.stores.dataset_records.snapshot import SnapshotRevoked
from tests.apis.datasets.serving.builds._support import (
    _STAT_VAR,
    build_deps,
    register_definition,
)
from tests.apis.datasets.serving.builds.test_build_live import (
    _build,
    _claimed,
    _sql,
)
from tests.apis.datasets.serving.builds.test_dataset_block_live import (
    _V1,
    _V1_GROUPED,
    _v1_record,
    lift,  # noqa: F401 (fixture)
)
from tests.apis.datasets.serving.builds.test_takedown_live import (
    _DERIVED,
    _publish,
    buckets,  # noqa: F401 (fixture)
    command,  # noqa: F401 (fixture)
    jobs,  # noqa: F401 (fixture)
    store,  # noqa: F401 (fixture)
)
from tests.apis.datasets.serving.builds.test_withheld_rows_live import _store_v1
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    live_database,  # noqa: F401 (fixture)
)

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(not SERVER_DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live tests"),
]

_IN_2016 = (named_rows(f"variable={_STAT_VAR};nodes=country/KEN;periods=2016"),)


def _window(first: int, last: int) -> dict[str, object]:
    return {"kind": "range", "start_year": first, "end_year": last}


@pytest.fixture
def build(store, jobs, buckets) -> Callable:
    """Builds the dataset of a window from the feed, and returns the finished job."""

    def run(window: dict[str, object] | None = None, *, dataset: str | None = None):
        dataset = dataset or register_definition(build_deps(store), window=window)
        return _build(store, jobs, buckets[Tier.working], _claimed(jobs, dataset))

    return run


@pytest.fixture
def take_down(command, buckets, monkeypatch) -> Callable:
    """`command` over the files, with the search `test_takedown_live` leaves out."""
    monkeypatch.setattr(takedown_command, "find_matches", matching_versions.find_matches)
    return partial(command, buckets, rows=_IN_2016)


def _lines(lines, event: str) -> list[dict]:
    return [line for line in lines if line["event"] == f"datasets_{event}"]


def _found(lines) -> set[str]:
    return {line["match"] for line in _lines(lines, "takedown_match")}


def _unread(lines) -> dict[str, str]:
    return {line["unread"]: line["why"] for line in _lines(lines, "takedown_unread")}


def _closed(store, *names: str) -> set[str]:
    with store.transaction() as tx:
        return takedown_causes.closed(tx, names)


def _dataset_of(version: str) -> str:
    [(dataset,)] = _sql("SELECT dataset_id FROM datasets.v2_version WHERE id = %s", version)
    return dataset


def test_a_wrong_row_is_withdrawn_wherever_it_is_stored_and_not_built_again(
    store, jobs, buckets, build, take_down
):
    """Another dataset with the same rows, one with other years, what is computed from that one,
    and a v1 version with its grouping. The version without the row stays."""
    root = build().result_version
    same = build(_window(2015, 2016)).result_version
    other_years = build(_window(2016, 2016)).result_version
    sound = build(_window(2015, 2015)).result_version
    assert len({root, same, other_years, sound}) == 4
    computed = register_definition(build_deps(store), window=_window(2001, 2001))
    _publish(store, jobs, buckets, computed, _DERIVED, inputs={"x": other_years})
    old = register_definition(build_deps(store), window=_window(1990, 2016))
    _store_v1(store, buckets[Tier.working], old)
    LiveVersionRecordWriter(store=store).record_version(_v1_record(old, _V1_GROUPED, base=_V1))
    matches = {same, other_years, f"{old}@{_V1}"}

    status, lines = take_down(root, dry_run=True)
    assert (status, _found(lines)) == (4, matches)
    assert _closed(store, root, *matches) == set()

    for wrong in (None, 2, 4):
        status, lines = take_down(root, matches=wrong)
        assert (status, _found(lines)) == (4, matches)
        assert _closed(store, root, *matches) == {root}

    status, lines = take_down(root, matches=3)

    everywhere = {root, *matches, _DERIVED, f"{old}@{_V1_GROUPED}"}
    assert status == 0, lines[-1]
    assert _closed(store, sound, *everywhere) == everywhere
    assert take_down(root, rows=())[0] == 0

    for dataset in map(_dataset_of, (root, same, other_years)):
        refused = build(dataset=dataset)
        assert refused.problem is not None and refused.problem["code"] == "version_withdrawn"
    # A dataset that nobody had asked for yet has the row too.
    unseen = build(_window(2014, 2016))
    assert unseen.problem is not None and unseen.problem["code"] == "version_withdrawn"
    assert build(_window(2014, 2015)).status == "succeeded"
    with pytest.raises(SnapshotRevoked):
        LiveVersionRecordWriter(store=store).record_version(
            _v1_record(old, "cv_" + "9" * 32, base=_V1)
        )


def test_a_build_that_runs_during_the_search_is_refused(build, take_down, monkeypatch):
    """The rows are in force before the search begins, so none can be stored behind it."""
    root = build().result_version
    built = []

    def search(*args, **kwargs):
        found = matching_versions.find_matches(*args, **kwargs)
        built.append(build(_window(2016, 2016)))
        return found

    monkeypatch.setattr(takedown_command, "find_matches", search)

    assert take_down(root)[0] == 0

    [late] = built
    assert late.problem is not None and late.problem["code"] == "version_withdrawn"


def test_a_search_that_fails_leaves_the_version_withdrawn_and_exits_1(
    store, build, take_down, monkeypatch
):
    root = build().result_version

    def broken(*args, **kwargs):
        raise ConnectionError("bucket")

    monkeypatch.setattr(takedown_command, "find_matches", broken)
    status, lines = take_down(root)
    assert (status, _closed(store, root)) == (1, {root})
    assert "ConnectionError" in lines[-1]["not_done"][0]


@pytest.mark.parametrize(
    ("trace", "variables", "status"),
    [("names no variable", None, 4), ("names another variable", '["Other"]', 0)],
)
def test_a_version_is_read_unless_its_record_leaves_the_variable_out(
    store, build, take_down, trace, variables, status
):
    root, other = build().result_version, build(_window(2016, 2016)).result_version
    _sql(
        "UPDATE datasets.v2_version SET manifest = jsonb_set(jsonb_set(manifest, "
        "'{trace,resolved_stat_vars}', COALESCE((SELECT jsonb_agg(jsonb_build_object('ref', v)) "
        "FROM jsonb_array_elements_text(%s::jsonb) v), '[]')), '{output_profile}', "
        "'{\"stat_vars_within_trace\": true}') WHERE id = %s",
        variables,
        other,
    )
    done, lines = take_down(root)
    assert (done, _found(lines)) == (status, {other} if status else set())


@pytest.mark.parametrize("damaged", [False, True], ids=["gone", "damaged"])
@pytest.mark.parametrize("path", ["v2", "v1"])
def test_a_version_that_cannot_be_read_waits_for_the_operator(
    store, buckets, build, take_down, path, damaged
):
    root = build().result_version
    if path == "v2":
        unread = build(_window(2016, 2016)).result_version
        kept = f"{unread}/"
    else:
        old = register_definition(build_deps(store), window=_window(1990, 2016))
        _store_v1(store, buckets[Tier.working], old)
        unread, kept = f"{old}@{_V1}", "sha256:"
    for name in buckets[Tier.working].names(kept):
        buckets[Tier.working].delete(name)
        if damaged:
            (buckets[Tier.working].root / name).write_bytes(b"PAR1 no frame PAR1")

    status, lines = take_down(root)
    assert (status, _closed(store, unread)) == (4, set())
    why = "its file cannot be read" if damaged else "its file is no longer stored"
    assert _unread(lines) == {unread: why}
    assert _found(lines) == set()

    assert take_down(root, unread="leave")[0] == 0
    assert _closed(store, unread) == set()
    assert take_down(root, unread="withdraw")[0] == 0
    assert _closed(store, unread) == {unread}


def test_a_cut_whose_base_has_no_record_is_read_by_itself(store, buckets, build, take_down):
    root = build().result_version
    old = register_definition(build_deps(store), window=_window(1990, 2016))
    _store_v1(store, buckets[Tier.working], old)
    _sql("UPDATE datasets.version_record SET base_content_version = %s", "cv_" + "8" * 32)
    assert _found(take_down(root)[1]) == {f"{old}@{_V1}"}


def test_a_sum_whose_base_has_no_record_and_that_shows_no_row_is_unread(
    store, buckets, build, take_down
):
    """The sum can have the figure inside a total, and nothing says from what it was made."""
    root = build(_window(2016, 2016)).result_version
    old = register_definition(build_deps(store), window=_window(1990, 2016))
    _store_v1(store, buckets[Tier.working], old)
    _sql("UPDATE datasets.version_record SET base_content_version = %s", "cv_" + "8" * 32)
    frame = matching_versions._v1_table
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(matching_versions, "_v1_table", lambda *args: frame(*args).slice(0, 1))
        status, lines = take_down(root)
    assert (status, _found(lines)) == (4, set())
    assert _unread(lines) == {f"{old}@{_V1}": "what it was made from is no longer stored"}


@pytest.mark.parametrize("record", ["expired", "gone"])
def test_a_version_that_only_a_share_still_shows_is_not_passed_over(
    store, build, take_down, monkeypatch, record
):
    root, shown = build().result_version, build(_window(2016, 2016)).result_version
    _sql(
        "UPDATE datasets.v2_version SET expires_at = now() - interval '1 day' WHERE id = %s", shown
    )
    if record == "gone":
        shown = "cv_" + "9" * 32
    assert take_down(root, dry_run=True)[0] == 0

    monkeypatch.setattr(takedown_command, "versions_shown", lambda store: {shown: {"aB3dE6gH"}})
    status, lines = take_down(root)

    assert status == 4
    if record == "expired":
        assert _found(lines) == {shown}
    else:
        assert _unread(lines) == {shown: "no record of it is stored, and aB3dE6gH shows it"}


def test_shares_that_cannot_be_read_leave_the_run_unfinished(build, take_down, monkeypatch):
    def broken(store):
        raise ConnectionError("presentation")

    monkeypatch.setattr(takedown_command, "versions_shown", broken)
    status, lines = take_down(build().result_version)
    assert (status, "no expired version was compared" in lines[-1]["not_done"][0]) == (1, True)


def test_a_v1_version_is_read_when_the_v2_one_it_is_bound_to_expired(
    store, buckets, build, take_down
):
    root, bound = build().result_version, build(_window(2016, 2016)).result_version
    old = register_definition(build_deps(store), window=_window(1990, 2016))
    _store_v1(store, buckets[Tier.working], old)
    with store.transaction() as tx:
        mapping = pinned_map.PinnedMapping(old, _V1, _dataset_of(bound), bound, "rows_equal")
        assert pinned_map.insert_pinned_mapping(tx, mapping)
    assert _found(take_down(root, dry_run=True)[1]) == {bound}

    _sql(
        "UPDATE datasets.v2_version SET expires_at = now() - interval '1 day' WHERE id = %s", bound
    )

    assert _found(take_down(root, dry_run=True)[1]) == {f"{old}@{_V1}"}


def test_the_replacement_is_no_match(store, build, take_down):
    root, better = build().result_version, build(_window(2015, 2016)).result_version
    assert take_down(root, better)[0] == 0
    assert _closed(store, root, better) == {root}


def test_a_replacement_made_from_a_match_is_refused(store, jobs, buckets, build, take_down):
    root, match = build().result_version, build(_window(2016, 2016)).result_version
    computed = register_definition(build_deps(store), window=_window(2001, 2001))
    _publish(store, jobs, buckets, computed, _DERIVED, inputs={"x": match})
    status, lines = take_down(root, _DERIVED, dry_run=True)
    assert (status, "is made from a version with these rows" in lines[-1]["error"]) == (1, True)


def test_a_repeat_after_the_source_was_corrected_leaves_what_was_built_since(
    store, build, take_down
):
    """The feed gives the same address again, as a corrected source does."""
    root, match = build().result_version, build(_window(2016, 2016)).result_version
    assert take_down(root, source_corrected=True)[0] == 4
    since = build(_window(2014, 2016)).result_version

    status, lines = take_down(root, rows=(), source_corrected=True, matches=1)

    assert (status, _found(lines)) == (0, {match}), lines[-1]["not_done"]
    assert _closed(store, root, match, since) == {root, match}


def test_a_repeat_after_a_lift_names_the_matches_that_were_never_closed(
    store, build, take_down, lift
):
    root, match = build().result_version, build(_window(2016, 2016)).result_version
    assert take_down(root)[0] == 4
    assert lift(_dataset_of(root), "--apply")[0] == 0
    since = build(_window(2014, 2016)).result_version

    status, lines = take_down(root, rows=(), matches=1)

    assert (status, _found(lines)) == (4, {match})
    assert _closed(store, match, since) == set()
    assert "the block is lifted" in lines[-1]["not_done"][0]


def test_a_repeat_names_what_a_lift_let_be_issued_again(
    store, jobs, buckets, build, take_down, lift
):
    root = build().result_version
    computed = register_definition(build_deps(store), window=_window(2001, 2001))
    _publish(store, jobs, buckets, computed, _DERIVED, inputs={"x": root})
    assert take_down(root)[0] == 0
    assert lift(_dataset_of(root), "--apply")[0] == 0

    status, lines = take_down(root, rows=())

    [done] = _lines(lines, "version_taken_down")
    assert (status, done["state"], done["not_closed"]) == (4, "unfinished", {_DERIVED: "freed"})


def test_a_derived_version_that_another_takedown_closed_once_is_closed(
    store, jobs, buckets, build, take_down
):
    """The takedown of its other input was undone, and the version was issued again."""
    root = build().result_version
    computed = register_definition(build_deps(store), window=_window(2001, 2001))
    _publish(store, jobs, buckets, computed, _DERIVED, inputs={"x": root})
    _sql(
        "INSERT INTO datasets.withdrawal_ended (closed, withdrawn_by, withdrawn_at, ended_by) "
        "VALUES (%s, 'lineage:cv_other', now(), 'job')",
        _DERIVED,
    )
    assert take_down(root)[0] == 0
    assert _closed(store, _DERIVED) == {_DERIVED}


def test_a_v1_version_with_the_rows_of_two_takedowns_waits_for_both_lifts(
    store, buckets, build, take_down, lift
):
    first, second = build(_window(2015, 2015)).result_version, build().result_version
    old = register_definition(build_deps(store), window=_window(1990, 2016))
    _store_v1(store, buckets[Tier.working], old)
    in_2015 = (named_rows(f"variable={_STAT_VAR};periods=2015"),)
    assert take_down(first, rows=in_2015, matches=2)[0] == 0
    assert _closed(store, second) == {second}
    assert take_down(second)[0] == 0

    name = f"{old}@{_V1}"
    _, line = lift(_dataset_of(first), "--apply", f"--reissue={name}")
    assert line["issued_again"] == []
    assert _closed(store, name) == {name}

    _, line = lift(_dataset_of(second), "--apply", f"--reissue={name}")
    assert line["issued_again"] == [name]


def test_a_takedown_that_named_no_rows_says_that_nothing_was_compared(store, build, take_down):
    """As one from before a takedown took rows."""
    root = build().result_version
    build(_window(2016, 2016))
    assert take_down(root)[0] == 4
    _sql("DELETE FROM datasets.withheld_rows")
    status, lines = take_down(root, rows=())
    assert (status, _found(lines)) == (4, set())
    assert lines[-1]["not_done"] == ["no source row is named, so no other version was compared"]


def test_the_rows_of_two_datasets_with_one_version_stay_apart(store, buckets, take_down):
    one = register_definition(build_deps(store), window=_window(1990, 2016))
    other = register_definition(build_deps(store), window=_window(1991, 2016))
    _store_v1(store, buckets[Tier.working], one)
    LiveVersionRecordWriter(store=store).record_version(_v1_record(other, _V1))
    in_2015 = named_rows(f"variable={_STAT_VAR};periods=2015")

    take_down(f"{one}@{_V1}", rows=(in_2015,), unread="withdraw", matches=0)
    take_down(f"{other}@{_V1}", again=True)

    with store.transaction() as tx:
        rows = withheld_rows.of_version(tx, _V1)
        assert set(dataset_blocks.standing(tx)) == {one, other}
    assert {each.first_period for each in rows} == {"2015", "2016"}


def test_a_mistyped_variable_is_refused_when_the_rows_cannot_be_read(
    store, buckets, build, take_down
):
    root = build().result_version
    for name in buckets[Tier.working].names(f"{root}/"):
        buckets[Tier.working].delete(name)
    status, lines = take_down(root, rows=(named_rows("variable=Mistyped"),))
    assert (status, "no row of" in lines[-1]["error"]) == (1, True)
    assert take_down(root)[0] == 0


@pytest.mark.parametrize(
    ("rows", "said"),
    [
        ((), "needs the wrong source rows"),
        (("variable=Mistyped",), "no row of"),
        ((f"variable={_STAT_VAR};periods=2017",), "no row of"),
        ((f"variable={_STAT_VAR};nodes=country/UGA",), "no row of"),
        ((f"variable={_STAT_VAR};source=misspelt",), "no row of"),
    ],
    ids=["none", "variable", "period", "place", "source"],
)
def test_a_first_run_whose_rows_say_nothing_of_the_version_writes_nothing(
    store, build, take_down, rows, said
):
    root = build().result_version
    status, lines = take_down(root, rows=tuple(map(named_rows, rows)))
    assert (status, lines[-1]["event"]) == (1, "datasets_maintenance_failed")
    assert said in lines[-1]["error"]
    assert _closed(store, root) == set()


def test_rows_of_a_source_need_the_graph_release(store, build, take_down, monkeypatch):
    """The release says which tables a source stands for."""
    root = build().result_version
    rows = (named_rows(f"variable={_STAT_VAR};periods=2016;source=OECD_DAC2A"),)
    with monkeypatch.context() as patch:
        patch.setattr(takedown_command, "get_release_service", None)
        status, lines = take_down(root, rows=rows)
    assert (status, _closed(store, root)) == (1, set())
    assert "leave the source out" in lines[-1]["error"]

    assert take_down(root, rows=rows)[0] == 0
    assert _closed(store, root) == {root}

    # A repeat takes the rows that are stored, and they need it too.
    monkeypatch.setattr(takedown_command, "get_release_service", None)
    status, lines = take_down(root, rows=())
    assert (status, "leave the source out" in lines[-1]["error"]) == (1, True)


def test_a_repeat_adds_rows_and_again_replaces_them(store, build, take_down, monkeypatch):
    root = build().result_version
    take_down(root)
    in_2015 = named_rows(f"variable={_STAT_VAR};periods=2015")

    def standing(tx: Transaction) -> set[str | None]:
        return {each.first_period for each in withheld_rows.of_version(tx, root)}

    # A publication that has not ended holds the lock.
    holder = connect_live()
    try:
        holder.cursor().execute(
            f"SELECT pg_advisory_xact_lock_shared({v2_versions._RETENTION_KEY})"
        )
        status, lines = take_down(root, rows=(in_2015,), time_limit=1)
    finally:
        holder.rollback()
        holder.close()
    assert (status, lines[-1]["waited_on"]) == (1, "the retention lock")
    with store.transaction() as tx:
        assert standing(tx) == {"2016"}

    assert take_down(root, rows=(in_2015,))[0] == 0
    with store.transaction() as tx:
        assert standing(tx) == {"2015", "2016"}
    assert take_down(root, rows=(in_2015,), again=True)[0] == 0
    with store.transaction() as tx:
        assert standing(tx) == {"2015"}
    assert build(_window(2016, 2016)).status == "succeeded"
    assert take_down(root, rows=(in_2015, replace(in_2015, first_period="2010")))[0] == 0
