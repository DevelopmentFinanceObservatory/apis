# ruff: noqa: F811 (tests take the imported fixtures by name)
"""A takedown that names wrong source rows, over versions whose files hold real frames: which stored
versions it finds and closes, and which builds are refused after it. The feed holds `_STAT_VAR` for
Kenya in 2015 and 2016, and the figure of 2016 is the wrong one."""

from __future__ import annotations

import io
import json
import shlex
from collections.abc import Callable
from dataclasses import replace
from datetime import timedelta
from functools import partial

import pytest
from dfo_frame_grammar import Frame

from dfo_apis.datasets.versions.storage import matching_versions
from dfo_apis.datasets.versions.storage.version_store import LiveVersionRecordWriter
from dfo_apis.maintenance import takedown_command, upkeep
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
from dfo_data_tools.materialise.output.formats import (
    FRAME1_MEDIA_TYPE,
    write_frame1,
)
from tests.apis.datasets.serving.builds import _support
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
    _copy_version,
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
    monkeypatch.setattr(takedown_command, "rows_checked", matching_versions.rows_checked)
    return partial(command, buckets, rows=_IN_2016)


def _accepting(take_down, root: str, **options):
    """`take_down` with the approval of its rows, which a closed version has no file to compare with."""
    status, lines = take_down(root, dry_run=True, **options)
    assert status == 1
    return take_down(root, accept_unchecked=lines[-1]["approvals"]["unchecked"], **options)


def _lines(lines, event: str) -> list[dict]:
    return [line for line in lines if line["event"] == f"datasets_{event}"]


def _found(lines) -> set[str]:
    return {line["match"] for line in _lines(lines, "takedown_match")}


def _unread(lines) -> dict[str, str]:
    return {line["unread"]: line["why"] for line in _lines(lines, "takedown_unread")}


def _closed(store, *names: str) -> set[str]:
    with store.transaction() as tx:
        return takedown_causes.closed(tx, names)


def _unfinished(store) -> list[str]:
    return [each.version for each in upkeep.unfinished_searches(store)]


def _caused_by(store, root: str) -> set[str]:
    rows = _sql(
        "SELECT closed FROM datasets.takedown_cause WHERE root = %s AND freed_at IS NULL", root
    )
    return {closed for (closed,) in rows}


def _bind(store, buckets, version: str | None, *, revoked: bool) -> str:
    """Store a v1 version, bound to the v2 `version` when one is given. Return its dataset."""
    old = register_definition(build_deps(store), window=_window(1990, 2016))
    _store_v1(store, buckets[Tier.working], old)
    with store.transaction() as tx:
        if version is not None:
            mapping = pinned_map.PinnedMapping(
                old, _V1, _dataset_of(version), version, "rows_equal"
            )
            assert pinned_map.insert_pinned_mapping(tx, mapping)
        if revoked:
            pinned_map.revoke_pairs(tx, [(old, _V1, "earlier")])
    return old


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
    frames = matching_versions._v1_tables
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            matching_versions,
            "_v1_tables",
            lambda *args: (table.slice(0, 1) for table in frames(*args)),
        )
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


def test_a_replacement_that_has_the_wrong_row_is_refused_before_anything_is_written(
    store, build, take_down
):
    """Readers of the version withdrawn would be sent to the same wrong figure."""
    root, better = build().result_version, build(_window(2016, 2016)).result_version

    for options in ({"dry_run": True}, {}, {"matches": 1}):
        status, lines = take_down(root, better, **options)
        assert (status, lines[-1]["event"]) == (1, "datasets_maintenance_failed")
        assert f"the replacement {better} has a row that this takedown withdraws" in str(
            lines[-1]["error"]
        )
    assert _closed(store, root, better) == set()
    assert _unfinished(store) == []


def _feed_gives(monkeypatch, value: str) -> None:
    row = _support._csv_row
    monkeypatch.setattr(_support, "_csv_row", lambda **cells: row(**cells | {"value": value}))


@pytest.mark.parametrize(
    ("value", "accepted"), [("2500", True), ("2000.000000001", False)], ids=["corrected", "rounded"]
)
def test_a_replacement_is_judged_by_its_values(
    store, build, take_down, monkeypatch, value, accepted
):
    root = build().result_version
    _feed_gives(monkeypatch, value)
    better = build(_window(2016, 2016)).result_version

    status, lines = take_down(root, better, dry_run=True)
    if not accepted:
        assert (status, lines[-1]["event"]) == (1, "datasets_maintenance_failed")
        return
    assert (status, lines[-1]["left_public_for_replacement"]) == (4, [better])
    code = lines[-1]["approvals"]["left_public"]
    status, lines = take_down(root, better, accept_public=code)
    assert (status, _closed(store, root, better)) == (0, {root}), lines[-1]
    # A repeat finds a tombstone in place of the rows, and compares no value again.
    assert take_down(root, better, rows=(), accept_public=code)[0] == 0


def test_a_corrected_replacement_is_approved_after_a_lift_too(
    store, build, take_down, lift, monkeypatch
):
    root = build().result_version
    _feed_gives(monkeypatch, "2500")
    better = build(_window(2016, 2016)).result_version
    code = takedown_command.approval_of([better])
    assert take_down(root, better, accept_public=code)[0] == 0
    assert lift(_dataset_of(root), "--apply")[0] == 0

    for given in (None, "1-00000000"):
        status, lines = take_down(root, better, rows=(), accept_public=given)
        assert (status, lines[-2]["left_public_for_replacement"]) == (4, [better])
        assert f"--accept-public={code}" in lines[-1]["next"][0]
    status, lines = take_down(root, better, rows=(), accept_public=code)
    assert (status, _closed(store, better)) == (0, set())
    # What shares show is read as in a first run.
    monkeypatch.setattr(takedown_command, "versions_shown", None)
    status, lines = take_down(root, better, rows=(), accept_public=code)
    assert (status, f"--accept-public={code}" in lines[-1]["command"]) == (1, True)


def test_a_replacement_whose_values_cannot_be_compared_needs_an_approval_of_its_own(
    store, build, take_down
):
    """The version withdrawn has no figure for the year of the replacement."""
    root, better = (build(_window(year, year)).result_version for year in (2015, 2016))
    other = build(_window(2015, 2016)).result_version
    rows = (named_rows(f"variable={_STAT_VAR}"),)
    for given in (None, "1-00000000"):
        status, lines = take_down(root, better, rows=rows, accept_replacement=given)
        assert (status, _closed(store, root)) == (1, set())
    code = lines[-1]["approvals"]["replacement"]
    assert f"--accept-replacement={code}" in lines[-1]["command"]
    status, lines = take_down(root, better, rows=rows, accept_replacement=code, dry_run=True)
    assert (status, lines[-1]["left_public_for_replacement"]) == (4, [better])
    status, lines = take_down(other, better, rows=rows, accept_replacement=code)
    assert (status, _closed(store, other)) == (1, set()), "the figures are the same"


def test_a_repeat_whose_added_row_is_in_the_replacement_is_refused(store, build, take_down):
    root, better = build().result_version, build(_window(2015, 2015)).result_version
    assert take_down(root, better)[0] == 0

    status, lines = take_down(root, better, rows=(named_rows(f"variable={_STAT_VAR}"),))
    assert (status, lines[-1]["event"]) == (1, "datasets_maintenance_failed")
    # The row was not added, and a repeat goes on as before.
    assert take_down(root, better, rows=())[0] == 0


def _computed_from(store, jobs, buckets, version: str, name: str, year: int) -> str:
    computed = register_definition(build_deps(store), window=_window(year, year))
    _publish(store, jobs, buckets, computed, name, inputs={"x": version})
    return name


def test_what_stays_public_for_the_replacement_waits_for_its_own_approval(
    store, jobs, buckets, build, take_down
):
    """The replacement and another version are computed from a match. The three stay public, and no
    other option settles them."""
    root, match = build().result_version, build(_window(2016, 2016)).result_version
    other = build(_window(2015, 2016)).result_version
    better = _computed_from(store, jobs, buckets, match, _DERIVED, 2001)
    sibling = _computed_from(store, jobs, buckets, match, "cv_" + "e" * 32, 2002)
    everything = (root, match, other, better, sibling)
    kept = sorted([match, better, sibling])

    status, lines = take_down(root, better, dry_run=True)
    noted = {each["match"] for each in _lines(lines, "takedown_match") if "left_public" in each}
    plan = lines[-1]
    assert (status, _found(lines), noted) == (4, {match, other}, {match})
    assert plan["left_public_for_replacement"] == kept
    assert plan["versions_with_matches"] == [other]
    codes = plan["approvals"]
    assert codes["left_public"].startswith("3-") and codes["matches"].startswith("1-")
    assert "--accept-public" not in plan["command"]
    assert any(f"--accept-public={codes['left_public']}" in each for each in plan["next"])

    # The match that has nothing to do with the replacement closes, and the search stays open.
    for given in (None, "3-00000000"):
        status, lines = take_down(root, better, matches=codes["matches"], accept_public=given)
        assert (status, _closed(store, *everything)) == (4, {root, other})
        assert lines[-2]["left_public_for_replacement"] == kept
        assert lines[-2]["state"] == "unfinished"
        assert "--accept-public" not in lines[-1]["command"]
        assert "--matches" not in lines[-1]["command"]
        assert _unfinished(store) == [root]

    status, lines = take_down(root, better, accept_public=codes["left_public"])
    assert (status, lines[-1]["left_public_for_replacement"]) == (0, kept)
    assert _unfinished(store) == []
    # The approval is of one run, and a repeat asks again.
    assert take_down(root, better)[0] == 4

    # Once the match is taken down by its name, a repeat finds nothing.
    assert take_down(match)[0] == 0
    assert _closed(store, *everything) == set(everything)
    status, lines = take_down(root, better)
    assert (status, _found(lines), _unfinished(store)) == (0, set(), [])


def test_an_approval_of_what_stays_public_covers_no_version_made_since(
    store, jobs, buckets, build, take_down
):
    root, match = build().result_version, build(_window(2016, 2016)).result_version
    better = _computed_from(store, jobs, buckets, match, _DERIVED, 2001)
    code = take_down(root, better, dry_run=True)[1][-1]["approvals"]["left_public"]
    since = _computed_from(store, jobs, buckets, match, "cv_" + "e" * 32, 2002)

    status, lines = take_down(root, better, accept_public=code)
    assert status == 4
    assert since in lines[-2]["left_public_for_replacement"]
    assert "--accept-public approves another list" in " ".join(lines[-1]["not_done"])


@pytest.mark.parametrize("given", [None, "withdraw", "leave"])
def test_a_replacement_that_cannot_be_compared_waits_for_its_own_approval(
    store, buckets, build, take_down, given
):
    root, better = build().result_version, build(_window(2015, 2015)).result_version
    for name in buckets[Tier.working].names(f"{better}/"):
        buckets[Tier.working].delete(name)

    status, lines = take_down(root, better, unread=given)
    assert (status, set(_unread(lines))) == (4, {better})
    [line] = _lines(lines, "version_taken_down")
    assert line["left_public_for_replacement"] == [better]
    assert line["approvals"]["unread"] is None
    assert (_closed(store, root, better), _unfinished(store)) == ({root}, [root])

    code = line["approvals"]["left_public"]
    assert take_down(root, better, accept_public=code)[0] == 0
    assert (_closed(store, better), _unfinished(store)) == (set(), [])


def test_a_revoked_pair_brings_no_public_version(store, buckets, build, take_down, lift):
    """A v2 version was issued again and the v1 one that has its rows was not. The v2 one is closed
    only when the operator approves it."""
    root, public = build().result_version, build(_window(2016, 2016)).result_version
    old = _bind(store, buckets, public, revoked=True)

    for options in ({"dry_run": True}, {}):
        status, lines = take_down(root, **options)
        assert (status, _found(lines), _unread(lines)) == (4, {public}, {})
    assert _closed(store, public) == set()

    assert take_down(root, matches=1)[0] == 0
    assert _closed(store, public) == {public}
    assert f"{old}@{_V1}" in _caused_by(store, root)


def test_a_revoked_pair_whose_file_is_gone_closes_no_sound_version(
    store, buckets, build, take_down
):
    root, sound = build().result_version, build(_window(2015, 2015)).result_version
    _bind(store, buckets, sound, revoked=True)
    for name in buckets[Tier.working].names("sha256:"):
        buckets[Tier.working].delete(name)

    assert take_down(root)[0] == 0
    assert _closed(store, sound) == set()


@pytest.mark.parametrize("stored", [True, False])
def test_a_pair_revoked_before_gets_the_cause_alone(store, buckets, build, take_down, stored):
    """One whose rows cannot be read is `unread`, and the operator says whether it gets it."""
    root = build().result_version
    old = _bind(store, buckets, None, revoked=True)
    name = f"{old}@{_V1}"
    if not stored:
        for each in buckets[Tier.working].names("sha256:"):
            buckets[Tier.working].delete(each)

    status, lines = take_down(root, dry_run=True)
    assert lines[-1]["matches_revoked_before"] == ([name] if stored else [])
    assert (status, set(_unread(lines))) == ((0, set()) if stored else (4, {name}))

    assert take_down(root, unread=None if stored else "withdraw")[0] == 0
    assert name in _caused_by(store, root)
    # Settled, so a repeat asks nothing.
    status, lines = take_down(root)
    assert (status, _unread(lines)) == (0, {})


@pytest.mark.parametrize("named", ["base", "grouping", "v2"])
def test_a_v1_version_closes_whole_whichever_of_its_ids_is_named(
    store, buckets, build, take_down, named
):
    """Its rows, a grouping of them and the v2 version bound to it. Naming the grouping finds the
    rows it was made from by the search."""
    bound = build(_window(2016, 2016)).result_version
    old = _bind(store, buckets, bound, revoked=False)
    LiveVersionRecordWriter(store=store).record_version(_v1_record(old, _V1_GROUPED, base=_V1))
    base, grouping = f"{old}@{_V1}", f"{old}@{_V1_GROUPED}"
    root = {"base": base, "grouping": grouping, "v2": bound}[named]

    status, lines = take_down(root, dry_run=True)
    assert (status, _found(lines)) == ((4, {bound}) if named == "grouping" else (0, set()))
    assert take_down(root, matches=1 if named == "grouping" else None)[0] == 0
    assert _closed(store, bound, base, grouping) == {bound, base, grouping}


def test_a_v1_version_named_under_another_id_of_its_dataset_is_refused(store, buckets, take_down):
    old = _bind(store, buckets, None, revoked=False)
    posted = register_definition(build_deps(store), window=_window(1980, 2016))
    _sql(
        "INSERT INTO datasets.spec_alias (posted_spec_id, served_spec_id) VALUES (%s, %s)",
        posted,
        old,
    )
    status, lines = take_down(f"{posted}@{_V1}")
    assert (status, "no version behind /api is recorded" in lines[-1]["error"]) == (1, True)


def test_an_approval_covers_the_versions_shown_and_no_other(store, build, take_down):
    """One match goes and another comes, so the count is the same."""
    root, seen = build().result_version, build(_window(2016, 2016)).result_version
    _, lines = take_down(root, dry_run=True)
    code = lines[-1]["approvals"]["matches"]
    other = build(_window(2015, 2016)).result_version
    _sql("UPDATE datasets.v2_version SET expires_at = now() - interval '1 day' WHERE id = %s", seen)

    status, lines = take_down(root, matches=code)

    assert (status, _found(lines)) == (4, {other})
    assert _closed(store, other) == set()
    assert "approves another list" in lines[-1]["not_done"][0]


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
    assert _accepting(take_down, second)[0] == 0

    name = f"{old}@{_V1}"
    _, line = lift(_dataset_of(first), "--apply", f"--reissue={name}")
    assert line["issued_again"] == []
    assert _closed(store, name) == {name}

    _, line = lift(_dataset_of(second), "--apply", f"--reissue={name}")
    assert line["issued_again"] == [name]


def test_a_version_imported_after_a_lift_is_compared(store, buckets, build, take_down, lift):
    """Its frame is an old one, though its row is new. A build of today is left out."""
    root = build().result_version
    assert take_down(root)[0] == 0
    assert lift(_dataset_of(root), "--apply")[0] == 0
    since = build(_window(2015, 2016)).result_version
    imported = build(_window(2016, 2016)).result_version
    _sql(
        "UPDATE datasets.v2_version SET read_at = now() - interval '1 year' WHERE id = %s", imported
    )
    old = _bind(store, buckets, imported, revoked=False)

    status, lines = take_down(root, rows=())

    assert (status, _found(lines)) == (4, {imported})
    assert _closed(store, since, imported, f"{old}@{_V1}") == set()


def test_a_dry_run_with_again_finds_what_the_run_finds(store, build, take_down, lift):
    root, match = build().result_version, build(_window(2016, 2016)).result_version
    assert take_down(root)[0] == 4
    assert lift(_dataset_of(root), "--apply")[0] == 0
    since = build(_window(2014, 2016)).result_version

    status, planned = take_down(root, rows=(), dry_run=True, again=True)
    assert (status, _found(planned)) == (4, {match, since})
    status, lines = take_down(root, rows=(), again=True, matches=2)
    assert (status, _found(lines)) == (0, {match, since})
    assert _closed(store, root, match, since) == {root, match, since}


def test_again_after_a_lift_that_freed_a_match_ends(store, build, take_down, lift):
    """The match is withdrawn still, and no build can issue it while the block stands."""
    root, match = build().result_version, build(_window(2016, 2016)).result_version
    dataset = _dataset_of(match)
    assert take_down(root, matches=1)[0] == 0
    _, line = lift(_dataset_of(root), "--apply")
    assert match in line["freed"]
    assert take_down(root, rows=(), dry_run=True, again=True)[0] == 0
    assert take_down(root, rows=(), again=True)[0] == 0
    assert take_down(root, rows=())[0] == 0
    refused = build(dataset=dataset)
    assert refused.problem is not None and refused.problem["code"] == "version_withdrawn"
    assert _closed(store, match) == {match}


def test_a_lift_leaves_the_block_of_a_derived_version_named_itself(
    store, jobs, buckets, build, take_down, lift
):
    root = build().result_version
    computed = register_definition(build_deps(store), window=_window(2001, 2001))
    _publish(store, jobs, buckets, computed, _DERIVED, inputs={"x": root})
    assert take_down(root)[0] == 0
    in_2015 = (named_rows(f"variable={_STAT_VAR};periods=2015"),)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(takedown_command, "rows_checked", lambda *args, **options: {})
        take_down(_DERIVED, rows=in_2015)
    with store.transaction() as tx:
        assert set(dataset_blocks.standing(tx)) == {_dataset_of(root), computed}

    assert lift(_dataset_of(root), "--apply")[0] == 0

    with store.transaction() as tx:
        assert dataset_blocks.standing(tx) == [computed]
    refused = build(_window(2015, 2015))
    assert refused.problem is not None and refused.problem["code"] == "version_withdrawn"


@pytest.mark.parametrize("killed", ["before the matches close", "after they close"])
def test_a_run_that_is_killed_is_named_until_a_repeat_ends_it(
    store, build, take_down, lift, monkeypatch, killed
):
    root, match = build().result_version, build(_window(2016, 2016)).result_version
    name = "withdraw_matches" if killed == "before the matches close" else "finish_search"
    _, lines = take_down(root, dry_run=True)
    code = lines[-1]["approvals"]["matches"]

    def kill(*args, **options):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(takedown_command, name, kill)
        with pytest.raises(KeyboardInterrupt):
            take_down(root, matches=code)
    assert _closed(store, root, match) == ({root} if name == "withdraw_matches" else {root, match})

    [left] = upkeep.unfinished_searches(store)
    assert (left.version, left.overdue) == (root, False)
    assert f"takedown {root}" in left.command and "--serving=COMMIT" in left.command
    _, line = lift(_dataset_of(root))
    assert (line["search_unfinished"], line["severity"]) == ([root], "WARNING")

    # The command that `recover` gives has no rows and no approval.
    status, lines = take_down(root, rows=())
    if name == "withdraw_matches":
        assert (status, _found(lines), _unfinished(store)) == (4, {match}, [root])
        assert take_down(root, rows=(), matches=1)[0] == 0
    else:
        assert status == 0
    assert _closed(store, root, match) == {root, match}
    assert _unfinished(store) == []


def test_matches_that_nobody_approved_keep_the_search_open(store, build, take_down, lift):
    root = build().result_version
    build(_window(2016, 2016))
    assert take_down(root)[0] == 4
    _sql("UPDATE datasets.takedown_search SET since = now() - interval '2 days'")
    [left] = upkeep.unfinished_searches(store)
    assert left.overdue
    # The lift warns, and `recover` is quiet from then on.
    _, line = lift(_dataset_of(root), "--apply")
    assert line["search_unfinished"] == [root]
    assert _unfinished(store) == []


def test_a_lift_ends_the_search_of_a_takedown_whose_source_was_corrected(
    store, build, take_down, lift
):
    """Its blocks were lifted at once. Issued again, the version cannot be taken down by a repeat, so
    `recover` would name a command that is always refused."""
    root = build().result_version
    build(_window(2016, 2016))
    assert take_down(root, source_corrected=True)[0] == 4
    assert _unfinished(store) == [root]

    dataset, reissue = _dataset_of(root), f"--reissue={root}"
    _, line = lift(dataset, reissue)
    assert (line["search_unfinished"], line["severity"]) == ([root], "WARNING")
    assert _unfinished(store) == [root]

    assert lift(dataset, "--apply", reissue)[1]["search_unfinished"] == [root]
    assert build(dataset=dataset).result_version == root
    assert _unfinished(store) == []


def test_a_lift_with_nothing_else_to_do_ends_a_search(store, build, take_down, lift):
    """This closes a search whose matches the operator found sound."""
    root = build().result_version
    build(_window(2016, 2016))
    assert take_down(root, source_corrected=True)[0] == 4

    status, line = lift(_dataset_of(root), "--apply")
    assert (status, line["search_unfinished"], _unfinished(store)) == (0, [root], [])
    assert _closed(store, root) == {root}
    assert lift(_dataset_of(root), "--apply")[0] == 1


def test_a_lift_ends_a_search_that_a_repeat_called_corrected(store, build, take_down, lift):
    root = build().result_version
    build(_window(2016, 2016))
    take_down(root)
    take_down(root, rows=(), source_corrected=True)
    assert _unfinished(store) == [root]

    assert lift(_dataset_of(root), "--apply")[1]["search_unfinished"] == [root]
    assert _unfinished(store) == []


def test_a_takedown_that_begins_again_is_not_overdue_at_once(store, build, take_down):
    root = build().result_version
    build(_window(2016, 2016))
    take_down(root)
    _sql("UPDATE datasets.takedown_search SET since = now() - interval '40 days'")

    take_down(root, rows=())
    assert [each.overdue for each in upkeep.unfinished_searches(store)] == [True]
    take_down(root, rows=(), again=True)
    assert [each.overdue for each in upkeep.unfinished_searches(store)] == [False]


def test_the_command_after_a_failure_approves_the_pairs_not_yet_recorded(
    store, buckets, build, take_down, monkeypatch
):
    """A public version and a revoked pair cannot be compared, and closing them fails."""
    root, unread = build().result_version, build(_window(2016, 2016)).result_version
    old = _bind(store, buckets, None, revoked=True)
    for prefix in (f"{unread}/", "sha256:"):
        for name in buckets[Tier.working].names(prefix):
            buckets[Tier.working].delete(name)

    def broken(*args, **options):
        raise ConnectionError

    with monkeypatch.context() as patch:
        patch.setattr(takedown_command, "withdraw_matches", broken)
        status, lines = take_down(root, unread="withdraw")
    assert (status, set(_unread(lines))) == (1, {unread, f"{old}@{_V1}"})

    command = shlex.split(lines[-1]["command"])
    [code] = [each.removeprefix("--unread=") for each in command if each.startswith("--unread=")]
    assert take_down(root, unread=takedown_command.on_unread(code))[0] == 0
    assert {unread, f"{old}@{_V1}"} <= _caused_by(store, root)


def test_a_dry_run_repeats_no_outdated_approval(store, buckets, build, take_down):
    root, unread = build().result_version, build(_window(2016, 2016)).result_version
    for name in buckets[Tier.working].names(f"{unread}/"):
        buckets[Tier.working].delete(name)

    old = takedown_command.on_unread("leave:5-00000000")
    _, lines = take_down(root, dry_run=True, unread=old, accept_public="5-00000000")
    assert "--unread" not in lines[-1]["command"]
    assert "--accept-public" not in lines[-1]["command"]
    current = old._replace(approval=lines[-1]["approvals"]["unread"])
    _, lines = take_down(root, dry_run=True, unread=current)
    assert f"--unread={current}" in lines[-1]["command"]


def test_a_refused_analysis_closes_the_shared_pool(take_down, monkeypatch):
    closed: list[bool] = []
    monkeypatch.setattr(takedown_command, "close_shared_pool", lambda: closed.append(True))
    assert take_down(f"ops_{'a' * 16}@ocv_{'b' * 16}")[0] == 1
    assert closed


def test_an_analysis_shown_brings_the_expired_version_it_was_computed_from(
    store, build, take_down, monkeypatch
):
    root, expired = build().result_version, build(_window(2016, 2016)).result_version
    analysis = ("ops_" + "a" * 16, "ocv_" + "b" * 16)
    _sql(
        "ALTER TABLE datasets.frame_recipe "
        "DROP CONSTRAINT frame_recipe_subject_id_content_version_fkey"
    )
    _sql(
        "INSERT INTO datasets.frame_recipe (subject_id, content_version, normal_form_hash, "
        "replay_key, recipe, recorded_at) VALUES (%s, %s, 'h', 'k', %s::jsonb, now())",
        *analysis,
        json.dumps(
            {"roots": [{"dataset": {"spec_id": _dataset_of(expired), "content_version": expired}}]}
        ),
    )
    _sql(
        "UPDATE datasets.v2_version SET expires_at = now() - interval '1 day' WHERE id = %s",
        expired,
    )
    assert take_down(root, dry_run=True)[0] == 0
    monkeypatch.setattr(
        takedown_command, "versions_shown", lambda store: {analysis[1]: {"aB3dE6gH"}}
    )
    status, lines = take_down(root, dry_run=True)
    assert (status, _found(lines)) == (4, {expired})


def test_a_version_with_no_trace_is_not_passed_over(store, build, take_down):
    """Its record says that it lists every variable, and lists none."""
    root, other = build().result_version, build(_window(2016, 2016)).result_version
    _sql(
        "UPDATE datasets.v2_version SET manifest = (manifest - 'trace') || "
        '\'{"output_profile": {"stat_vars_within_trace": true}}\' WHERE id = %s',
        other,
    )
    assert _found(take_down(root)[1]) == {other}


def test_an_error_after_the_withdrawal_is_not_said_to_have_written_nothing(
    store, build, take_down, monkeypatch
):
    root = build().result_version

    def broken(*args, **options):
        raise ValueError("a manifest that does not parse")

    monkeypatch.setattr(takedown_command, "_report", broken)
    with pytest.raises(ValueError, match="does not parse"):
        take_down(root)
    assert _closed(store, root) == {root}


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


@pytest.mark.parametrize("run", ["first", "again"])
def test_rows_that_cannot_be_compared_with_the_version_wait_for_an_approval(
    store, buckets, build, take_down, run
):
    """The file is gone, or is a tombstone of the first run. A mistyped place matches nothing, and the
    run that replaced the right rows with it would end as `purged`."""
    root, match = build().result_version, build(_window(2016, 2016)).result_version
    if run == "first":
        for name in buckets[Tier.working].names(f"{root}/"):
            buckets[Tier.working].delete(name)
        before: set[str | None] = set()
    else:
        assert take_down(root)[0] == 4
        before = {"2016"}
    options = {"again": run == "again"}
    mistyped = named_rows(f"variable={_STAT_VAR};nodes=country/KNE;periods=2016")

    for given in (None, "1-00000000"):
        for dry_run in (True, False):
            status, lines = take_down(
                root, rows=(mistyped,), accept_unchecked=given, dry_run=dry_run, **options
            )
            [line] = lines
            assert (status, line["event"]) == (1, "datasets_maintenance_failed")
            assert f"--accept-unchecked={line['approvals']['unchecked']}" in line["command"]
            assert ("--dry-run" in line["command"]) == dry_run
    with store.transaction() as tx:
        rows = withheld_rows.of_version(tx, root)
    assert {each.first_period for each in rows} == before
    assert _closed(store, root) == ({root} if before else set())

    # The code is of these rows alone.
    wrong_code = line["approvals"]["unchecked"]
    right = _IN_2016 if run == "first" else (replace(_IN_2016[0], nodes=frozenset()),)
    status, lines = take_down(root, rows=right, accept_unchecked=wrong_code, **options)
    code = lines[-1]["approvals"]["unchecked"]
    assert (status, code != wrong_code) == (1, True)
    status, lines = take_down(root, rows=right, accept_unchecked=code, **options)
    [done] = _lines(lines, "version_taken_down")
    assert (status, len(done["rows_not_checked"]), _found(lines)) == (4, 1, {match})
    # The rows are in force, so a repeat asks nothing of them.
    assert "--accept-unchecked" not in lines[-1]["command"]
    assert take_down(root, rows=right, matches=1)[0] == 0


def test_a_search_reads_a_page_at_a_time(store, buckets, build, take_down, monkeypatch):
    root = build().result_version
    matches = {
        build(_window(first, last)).result_version
        for first, last in ((2016, 2016), (2015, 2016), (2014, 2016))
    }
    for name in ("cv_" + "0" * 32, "cv_" + "f" * 32):
        # Left out by their record, at both ends of the ids.
        _copy_version(name, of=root, inputs=json.dumps({"x": root}))
    for first in (1990, 1991, 1992):
        old = register_definition(build_deps(store), window=_window(first, 2016))
        if first == 1990:
            _store_v1(store, buckets[Tier.working], old)
        else:
            LiveVersionRecordWriter(store=store).record_version(_v1_record(old, _V1))
        matches.add(f"{old}@{_V1}")
    read: list[int] = []
    fetch_all = v2_versions.TimeLimited.fetch_all

    def counted(self, sql, params=()):
        rows = fetch_all(self, sql, params)
        read.append(len(rows))
        return rows

    monkeypatch.setattr(matching_versions, "PAGE", 2)
    monkeypatch.setattr(v2_versions.TimeLimited, "fetch_all", counted)
    status, lines = take_down(root, dry_run=True)

    assert (status, _found(lines) | set(_unread(lines))) == (4, matches)
    assert max(read) == 2


@pytest.mark.parametrize("bound", ["search", "page"])
def test_a_search_cut_short_is_reported_and_a_repeat_finds_the_rest(
    store, build, take_down, monkeypatch, bound
):
    root, match = build().result_version, build(_window(2016, 2016)).result_version
    # The time that publication may wait says nothing of the search.
    options = {"time_limit": 5000} | ({"search_time_limit": 0} if bound == "search" else {})
    with monkeypatch.context() as patch:
        if bound == "page":
            patch.setattr(matching_versions, "_PAGE_TIME_LIMIT", timedelta(0))
        status, lines = take_down(root, dry_run=True, **options)
        assert (status, lines[-1]["event"]) == (1, "datasets_maintenance_failed")
        status, lines = take_down(root, **options)
    assert (status, lines[-2]["state"], _closed(store, root, match)) == (1, "unfinished", {root})
    assert "--search-time-limit" in lines[-1]["next"][0]
    assert _unfinished(store) == [root]

    assert take_down(root, matches=1)[0] == 0
    assert _closed(store, match) == {match}


def test_a_repeat_after_a_lift_names_the_versions_that_could_not_be_read(
    store, buckets, build, take_down, lift
):
    root, unread = build().result_version, build(_window(2016, 2016)).result_version
    for name in buckets[Tier.working].names(f"{unread}/"):
        buckets[Tier.working].delete(name)
    assert take_down(root)[0] == 4
    assert lift(_dataset_of(root), "--apply")[0] == 0

    for given in (None, "withdraw"):
        status, lines = take_down(root, rows=(), unread=given)
        assert (status, set(_unread(lines)), _closed(store, unread)) == (4, {unread}, set())
        assert "the block is lifted" in lines[-1]["not_done"][0]
    assert take_down(root, rows=(), unread="leave")[0] == 0


def test_an_expired_version_that_a_hold_can_keep_is_searched(store, build, take_down):
    root, held = build().result_version, build(_window(2016, 2016)).result_version
    _sql("UPDATE datasets.v2_version SET expires_at = now() - interval '1 day' WHERE id = %s", held)
    with store.transaction() as tx:
        v2_versions.insert_hold(tx, version_id=held, holder_kind="component", holder_id="cmp_a")
    assert _found(take_down(root, dry_run=True)[1]) == {held}
    _sql("UPDATE datasets.hold SET released_at = now()")
    assert take_down(root, dry_run=True)[0] == 0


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


def test_a_repeat_with_again_narrows_the_rows(store, build, take_down):
    """A sound version that the wide rows found is no match of the narrow ones."""
    root, wrong = build().result_version, build(_window(2016, 2016)).result_version
    sound = build(_window(2015, 2015)).result_version
    status, lines = take_down(root, rows=(named_rows(f"variable={_STAT_VAR}"),))
    assert (status, _found(lines)) == (4, {wrong, sound})
    assert any("add --again to --rows" in each for each in lines[-1]["next"])

    status, lines = _accepting(take_down, root, rows=_IN_2016, again=True)
    assert (status, _found(lines)) == (4, {wrong})
    assert take_down(root, rows=_IN_2016, matches=1)[0] == 0
    assert _closed(store, root, wrong, sound) == {root, wrong}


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
        status, lines = _accepting(take_down, root, rows=(in_2015,), time_limit=1)
    finally:
        holder.rollback()
        holder.close()
    assert (status, lines[-1]["waited_on"]) == (1, "the retention lock")
    with store.transaction() as tx:
        assert standing(tx) == {"2016"}

    assert _accepting(take_down, root, rows=(in_2015,))[0] == 0
    with store.transaction() as tx:
        assert standing(tx) == {"2015", "2016"}
    assert take_down(root, rows=(in_2015,), again=True)[0] == 0
    with store.transaction() as tx:
        assert standing(tx) == {"2015"}
    assert build(_window(2016, 2016)).status == "succeeded"
    more = (in_2015, replace(in_2015, first_period="2010"))
    assert _accepting(take_down, root, rows=more)[0] == 0


_IN_2017 = (named_rows(f"variable={_STAT_VAR};nodes=country/KEN;periods=2017"),)


def test_rows_refused_in_advance_cannot_be_built_until_the_lift(
    store, jobs, buckets, build, take_down, lift
):
    root = build().result_version
    of_2017 = register_definition(build_deps(store), window=_window(2017, 2017))

    def build_2017():
        job = _claimed(jobs, of_2017)
        return _build(store, jobs, buckets[Tier.working], job, years=(2016, 2017))

    options = {"rows_in_advance": _IN_2017}
    status, lines = take_down(root, dry_run=True, **options)
    code = lines[-1]["approvals"]["unchecked"]
    assert (status, code.startswith("1-")) == (1, True)
    # Rows that --rows names have to be in the version all the same.
    refused = take_down(root, rows=(*_IN_2016, *_IN_2017), accept_unchecked=code)
    assert (refused[0], _closed(store, root)) == (1, set())

    status, lines = take_down(root, accept_unchecked=code, **options)
    assert (status, lines[-1]["rows_not_checked"][0]["periods"]) == (0, ["2017", "2017"])
    refused = build_2017()
    assert refused.problem is not None and refused.problem["code"] == "version_withdrawn"
    # A repeat keeps them, whether or not it names them.
    for repeated in (options, {}):
        assert take_down(root, **repeated)[0] == 0
    with store.transaction() as tx:
        assert {each.first_period for each in withheld_rows.standing(tx)} == {"2016", "2017"}

    _, planned = lift(_dataset_of(root))
    assert {each["periods"][0] for each in planned["rows_allowed"][root]} == {"2016", "2017"}
    # The lift frees no version, and the rows alone need the approval.
    assert (planned["freed"], planned["approvals"]["frees"][:2]) == ([], "2-")
    status, refused = lift(_dataset_of(root), "--apply", "--frees=2-00000000")
    assert (status, refused["rows_allowed"]) == (1, planned["rows_allowed"])
    assert refused["command"] == planned["command"]
    assert lift(_dataset_of(root), "--apply")[0] == 0
    assert build_2017().status == "succeeded"


@pytest.mark.parametrize("options", [{"rows": ()}, {"source_corrected": True}, {"again": True}])
def test_rows_in_advance_never_stand_alone(store, build, take_down, options):
    """The search would find none, and the run would end as `purged` with the wrong row public. With
    a corrected source no row is refused."""
    root = build().result_version
    if "again" in options:
        assert take_down(root)[0] == 0
        options = options | {"rows": ()}
    code = takedown_command.approval_of([takedown_command._rows_option(_IN_2017[0])])
    status, lines = take_down(root, rows_in_advance=_IN_2017, accept_unchecked=code, **options)
    assert (status, lines[-1]["event"]) == (1, "datasets_maintenance_failed")
    with store.transaction() as tx:
        rows = withheld_rows.of_version(tx, root)
    assert {each.first_period for each in rows} == ({"2016"} if "again" in options else set())


def test_a_lift_frees_nothing_that_the_operator_has_not_seen(
    store, jobs, buckets, build, take_down, lift
):
    root, match = build().result_version, build(_window(2016, 2016)).result_version
    made = _computed_from(store, jobs, buckets, root, _DERIVED, 2001)
    matches = sorted([match, made])
    assert take_down(root, matches=1)[0] == 0
    dataset = _dataset_of(root)

    _, planned = lift(dataset)
    assert planned["freed"] == matches
    assert planned["closed_for"] == {match: [f"rows: {root}"], made: [f"made_from: {root}"]}
    code = planned["approvals"]["frees"]
    assert f"--frees={code}" in planned["command"] and "--apply" in planned["command"]

    given = [f"--reissue={root}", f"--frees={code}"]
    for flags in (["--frees=2-00000000"], given):
        status, refused = lift(dataset, "--apply", *flags)
        assert (status, refused["event"]) == (1, "datasets_maintenance_failed")
        assert set(matches) <= {*refused["freed"]}
        with store.transaction() as tx:
            assert dataset_blocks.standing(tx) == [dataset]
            assert takedown_causes.freed_at(tx, [root, *matches]) == {}

    status, lifted = lift(dataset, "--apply", f"--frees={code}")
    assert (status, lifted["freed"]) == (0, matches)


@pytest.mark.parametrize("during", ["copied to v2", "expires"])
def test_a_v1_version_that_v2_takes_or_loses_during_the_search_is_found(
    store, buckets, build, take_down, monkeypatch, during
):
    """Each table is read once, and the version is in one of them whichever is read first."""
    root = build().result_version
    first = "cv_" + "0" * 32
    if during == "expires":
        first = build(_window(2016, 2016)).result_version
    old = _bind(store, buckets, first if during == "expires" else None, revoked=False)
    read: list[str] = []

    def then(name: str, page: Callable) -> Callable:
        def run(*args):
            if read and name not in read:
                if during == "expires":
                    _sql("UPDATE datasets.v2_version SET expires_at = now() WHERE id = %s", first)
                else:
                    _copy_version(first, of=root)
                    _sql(
                        "INSERT INTO datasets.pinned_version_map (old_dataset, old_version, "
                        "new_version, dataset_id, support) VALUES (%s, %s, %s, %s, 'rows_equal')",
                        *(old, _V1, first, _dataset_of(root)),
                    )
            read.append(name)
            return page(*args)

        return run

    for name in ("_v1_page", "_v2_page"):
        monkeypatch.setattr(matching_versions, name, then(name, getattr(matching_versions, name)))
    _, lines = take_down(root, dry_run=True)
    assert _found(lines) == {first if during == "expires" else f"{old}@{_V1}"}


def _delete_version(version: str) -> None:
    _sql("UPDATE datasets.v2_dataset SET latest_version = NULL")
    _sql("DELETE FROM datasets.operation")
    _sql("DELETE FROM datasets.version_source WHERE version_id = %s", version)
    _sql("DELETE FROM datasets.v2_version WHERE id = %s", version)


@pytest.mark.parametrize("goes", ["shown", "its input", "its input, made from a match"])
def test_a_version_whose_record_or_input_goes_during_the_search_is_named(
    store, jobs, buckets, build, take_down, monkeypatch, goes
):
    root, match = build().result_version, build(_window(2016, 2016)).result_version
    shown = gone = match
    if goes != "shown":
        # By id, the one computed is the first of all and its input is the last.
        shown, gone = "cv_" + "0" * 32, "cv_" + "f" * 32
        chain = goes == "its input, made from a match"
        _copy_version(gone, of=root, inputs=json.dumps({"x": match} if chain else {}))
        _computed_from(store, jobs, buckets, gone, shown, 2001)
    _sql("UPDATE datasets.v2_version SET expires_at = now() WHERE id = ANY(%s)", [gone, shown])
    page = matching_versions._v2_page

    def with_a_deletion(*args):
        if goes == "shown":
            _delete_version(gone)
        read = page(*args)
        if read.after == (shown,):
            _delete_version(gone)
        return read

    monkeypatch.setattr(takedown_command, "versions_shown", lambda store: {shown: {"aB3dE6gH"}})
    monkeypatch.setattr(matching_versions, "PAGE", 1)
    monkeypatch.setattr(matching_versions, "_v2_page", with_a_deletion)
    status, lines = take_down(root, dry_run=True)
    assert (status, set(_unread(lines))) == (4, {shown})


def test_a_takedown_is_unfinished_when_an_input_goes_before_the_matches_are_closed(
    store, jobs, buckets, build, take_down, monkeypatch
):
    root, match = build().result_version, build(_window(2016, 2016)).result_version
    middle, last = "cv_" + "f" * 32, "cv_" + "0" * 32
    _copy_version(middle, of=root, inputs=json.dumps({"x": match}))
    _computed_from(store, jobs, buckets, middle, last, 2001)
    withdraw = takedown_command.withdraw_matches

    def after_a_deletion(*args, **options):
        _delete_version(middle)
        withdraw(*args, **options)

    with monkeypatch.context() as patch:
        patch.setattr(takedown_command, "withdraw_matches", after_a_deletion)
        status, lines = take_down(root, matches=1)
    assert (status, lines[-2]["state"], _unfinished(store)) == (1, "unfinished", [root])
    assert _closed(store, match, last) == {match}

    status, lines = take_down(root)
    assert (status, set(_unread(lines))) == (4, {last})


@pytest.mark.parametrize("goes", ["with the version made from it", "after both are withdrawn"])
def test_a_takedown_is_finished_when_no_public_version_has_lost_an_input(
    store, jobs, buckets, build, take_down, monkeypatch, goes
):
    root, match = build().result_version, build(_window(2016, 2016)).result_version
    middle, last = "cv_" + "f" * 32, "cv_" + "0" * 32
    _copy_version(middle, of=root, inputs=json.dumps({"x": match}))
    _computed_from(store, jobs, buckets, middle, last, 2001)
    withdraw = takedown_command.withdraw_matches

    def with_a_deletion(*args, **options):
        if goes == "with the version made from it":
            _delete_version(last)
            _delete_version(middle)
        withdraw(*args, **options)
        if goes == "after both are withdrawn":
            _delete_version(middle)

    monkeypatch.setattr(takedown_command, "withdraw_matches", with_a_deletion)
    status, _ = take_down(root, matches=1)
    assert (status, _unfinished(store)) == (0, [])


@pytest.mark.parametrize("stored", ["frame1", "second copy", "large", "cut of no record"])
def test_a_v1_version_named_is_read_as_the_search_reads_it(
    store, buckets, take_down, monkeypatch, stored
):
    old = _bind(store, buckets, None, revoked=False)
    root = f"{old}@{_V1}"
    [name] = buckets[Tier.working].names("sha256:")
    path = buckets[Tier.working].root / name
    match stored:
        case "frame1":
            row = {
                "stat_var": f"dcid:{_STAT_VAR}",
                "recipient": "dcid:country/KEN",
                "time_period": "2016",
                "value": 1.0,
            }
            sink = io.BytesIO()
            write_frame1((Frame.build(role_keys=["recipient"], rows=[row]),), sink=sink)
            path.write_bytes(sink.getvalue())
            _sql(
                "UPDATE datasets.version_artifact SET media_type = %s, rendering = '{}'",
                FRAME1_MEDIA_TYPE,
            )
        case "second copy":
            _sql(
                "INSERT INTO datasets.artifact_location (artifact_digest, tier, bucket, "
                "object_name) VALUES (%s, 'pinned', 'p', %s)",
                *(name, name),
            )
        case "large":
            monkeypatch.setattr(matching_versions, "FILE_BYTES", 0)
        case _:
            _sql("UPDATE datasets.version_record SET base_content_version = %s", "cv_" + "8" * 32)

    assert take_down(root, dry_run=True)[0] == 0
    if stored != "cut of no record":
        mistyped = (named_rows(f"variable={_STAT_VAR};nodes=country/KNE;periods=2016"),)
        status, lines = take_down(root, rows=mistyped, dry_run=True)
        assert (status, "approvals" in lines[-1]) == (1, False)
