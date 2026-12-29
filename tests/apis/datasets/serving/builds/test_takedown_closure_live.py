# ruff: noqa: F811 (tests take the imported fixtures by name)
"""What a takedown closes and what it names where a digest settles nothing: an empty frame, a sum,
an analysis, a cut whose record does not say that it is one, and a repeat after the daily delete."""

from __future__ import annotations

import io
import json
import shlex
from collections.abc import Callable
from dataclasses import replace
from datetime import timedelta
from typing import Any

import pytest
from dfo_frame_grammar import Frame, mint_content_version

from dfo_apis.datasets.serving.builds.expiry import delete_unused_definitions
from dfo_apis.datasets.versions.storage.version_store import LiveVersionRecordWriter
from dfo_apis.maintenance import cli, overlaps, upkeep
from dfo_apis.presentation.shares.withdrawn_cards import PublicVersions
from dfo_apis.stores.database import dataset_blocks, same_data, v2_versions
from dfo_apis.stores.dataset_records.snapshot import FrameLineage
from dfo_data_tools.materialise.output.formats import (
    CANONICAL_FRAME_MEDIA_TYPE,
    write_canonical_frame,
)
from tests.apis.datasets.serving.builds._support import _built_facts
from tests.apis.datasets.serving.builds.test_build_live import _sql
from tests.apis.datasets.serving.builds.test_dataset_block_live import (
    _count_rows,
    _describe,
    _v1_record,
)
from tests.apis.datasets.serving.builds.test_takedown_live import (
    _COMMIT,
    _publish,
    buckets,  # noqa: F401 (fixture)
    command,  # noqa: F401 (fixture)
    jobs,  # noqa: F401 (fixture)
    store,  # noqa: F401 (fixture)
)
from tests.apis.datasets.serving.builds.test_unmapped_takedown_live import (
    _CORRECTED,
    _CUT,
    _CUT_ROWS,
    _NOT_IMPORTED,
    _OPEN,
    _OPEN_TWICE,
    _PINNED,
    _ROWS,
    _V1,
    _api_build,
    _both_totals,
    _cv,
    _ids,
    _line,
    _posted,
    _recorded,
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

_SUM = "e" * 64
_GROUPING = mint_content_version(frame_sha256=_SUM)
_SOUND = mint_content_version(frame_sha256=_CORRECTED)
_SUMS, _FIRST, _SECOND = "spec_" + "5" * 32, "cv_" + "5" * 32, "cv_" + "6" * 32
_ANALYSIS = "ops_" + "a" * 32


@pytest.fixture
def publish(store, jobs, buckets) -> Callable[..., str]:
    """Publish the version of a v2 dataset with some rows, derived from `of` when given."""

    def run(
        dataset: str, rows: str, *, count: int = 1, version: str = "", of: str | None = None
    ) -> str:
        version = version or _cv(dataset, rows)
        _v2_dataset(dataset)
        facts = _built_facts()
        facts |= {"rows_sha256": rows, "coverage": {**facts["coverage"], "rows": count}}
        _publish(store, jobs, buckets, dataset, version, facts=facts)
        _describe(version)
        if of is not None:
            _sql(
                "UPDATE datasets.v2_version SET inputs = %s::jsonb WHERE id = %s",
                json.dumps({"base": of}),
                version,
            )
        return version

    return run


def _record(store, dataset: str, rows: str, **fields: Any) -> str:
    """Record a v1 version of `dataset` with `rows`, and return the name a takedown gives it."""
    version = mint_content_version(frame_sha256=rows)
    base = fields.pop("base", None)
    LiveVersionRecordWriter(store=store).record_version(
        replace(_v1_record(dataset, version, base=base), frame_sha256=rows, **fields)
    )
    _count_rows()
    return f"{dataset}@{version}"


def _analysis(store, version: str, of: tuple[str, str]) -> str:
    """Record a frame of `_ANALYSIS` with the digest `_SUM`, computed from the v1 version `of`."""
    LiveVersionRecordWriter(store=store).record_version(
        replace(
            _v1_record(_ANALYSIS, version),
            frame_sha256=_SUM,
            facts=FrameLineage(input_content_versions=[of[1]]),
            recipe_roots=(of,),
        )
    )
    _sql(
        "INSERT INTO datasets.frame_recipe (subject_id, content_version, normal_form_hash, "
        "replay_key, recipe, recorded_at) VALUES (%s, %s, 'n', substr(%s, 5, 3), %s::jsonb, now())",
        _ANALYSIS,
        version,
        version,
        json.dumps({"roots": [{"dataset": {"spec_id": of[0], "content_version": of[1]}}]}),
    )
    return f"{_ANALYSIS}@{version}"


def _bind(old: str, new: str, *, kind: str = "spec_v1") -> None:
    _sql(
        "INSERT INTO datasets.id_map (old_id, new_id, kind, support) VALUES (%s, %s, %s, 'single')",
        old,
        new,
        kind,
    )


def _pin(old: str, dataset: str, version: str) -> None:
    """Bind the v1 version named `old` to `version` of the v2 `dataset`."""
    _sql(
        "INSERT INTO datasets.pinned_version_map "
        "(old_dataset, old_version, dataset_id, new_version, support) "
        "VALUES (%s, %s, %s, %s, 'single')",
        *old.split("@"),
        dataset,
        version,
    )


def _revoked() -> set[str]:
    return {
        f"{dataset}@{version}"
        for dataset, version in _sql(
            "SELECT subject_id, content_version FROM datasets.version_revocation"
        )
    }


def _withdrawn(version: str) -> bool:
    return bool(_sql("SELECT 1 FROM datasets.withdrawal WHERE version_id = %s", version))


@pytest.mark.parametrize("rows", [0, 1])
def test_an_empty_frame_closes_no_version_of_another_source(
    store,
    buckets,
    command,
    publish,
    rows,
):
    """The v1 definition can have the dataset taken down if it reads another source. Equal rows say
    that it did, and an empty frame says nothing."""
    ids, dataset = _ids(_OPEN), _posted(store, _OPEN)
    other = min(ids.possible - ids.imported)
    _recorded(store, dataset, rows=rows)
    version = publish(other, _ROWS, count=rows)
    name = f"{dataset}@{_V1}"

    status, lines = command(buckets, version)

    taken = _line(lines, "datasets_version_taken_down")
    if rows:
        assert (status, taken["standing_versions"], _revoked()) == (0, {}, {name})
    else:
        assert (status, taken["standing_versions"], _revoked()) == (0, {}, set())
    # A build after the takedown is judged in the same way.
    later = _api_build(store, _posted(store, _OPEN_TWICE), _ROWS)
    assert (later.state.revocation is not None) == bool(rows)


def test_a_derived_dataset_an_analysis_maps_to_is_taken_down(
    store,
    buckets,
    command,
    publish,
):
    datasets = _both_totals(_OPEN)
    root = publish(datasets["kept"], _ROWS)
    sound = publish(datasets["kept"], _CORRECTED)
    publish(_SUMS, _SUM, version=_FIRST, of=root)
    publish(_SUMS, "f" * 64, version=_SECOND, of=sound)
    _bind(_ANALYSIS, _SUMS, kind="ops")

    for dry_run in (True, False):
        status, lines = command(buckets, root, dry_run=dry_run)
        assert status == 0
        assert not [line for line in lines if "other_versions_unread" in line]

    assert (_withdrawn(root), _withdrawn(_FIRST), _withdrawn(_SECOND)) == (True, True, False)


@pytest.mark.parametrize("mapped", [False, True])
def test_a_grouping_mapped_to_a_derived_version_hides_no_other_version(
    store,
    buckets,
    command,
    publish,
    mapped,
):
    """The base of the cut has the withdrawn rows, whether or not a row of the version map binds the
    grouping of the cut to a version derived from the one taken down."""
    datasets, dataset = _both_totals(_OPEN), _posted(store, _OPEN)
    _bind(dataset, datasets["kept"])
    base = _record(store, dataset, _ROWS)
    cut = _record(store, dataset, _CUT_ROWS, base=_V1)
    grouping = _record(store, dataset, _SUM, base=_CUT, frame_summed=True)
    root = publish(datasets["left_out"], _CUT_ROWS)
    publish(_SUMS, _SUM, version=_FIRST, of=root)
    if mapped:
        _pin(grouping, _SUMS, _FIRST)

    for _ in range(2):
        status, lines = command(buckets, root, accept_standing=[dataset])

        taken = _line(lines, "datasets_version_taken_down")
        assert (status, taken["standing_versions"]) == (4, {base: "uncut_base"})
        assert _revoked() == {cut, grouping}
        assert _sql("SELECT 1 FROM datasets.dataset_block WHERE dataset_id = %s", dataset)


@pytest.mark.parametrize("named", ["base", "derived"])
@pytest.mark.parametrize("mapped", [False, True])
def test_an_equal_sum_closes_nothing_and_is_named(
    store,
    buckets,
    command,
    publish,
    named,
    mapped,
):
    """A grouping, a derived version and an analysis of sound rows have the digest of those of the
    rows taken down."""
    datasets = _both_totals(_OPEN)
    bad, good = _posted(store, _OPEN), _posted(store, _OPEN_TWICE)
    root, sound = (publish(datasets["kept"], rows) for rows in (_ROWS, _CORRECTED))
    publish(_SUMS, _SUM, version=_FIRST, of=root)
    publish(_SUMS, _SUM, version=_SECOND, of=sound)
    bad_base, good_base = _record(store, bad, _ROWS), _record(store, good, _CORRECTED)
    bad_sum = _record(store, bad, _SUM, base=_V1, frame_summed=True)
    good_sum = _record(store, good, _SUM, base=_SOUND, frame_summed=True)
    _analysis(store, "ocv_" + "1" * 32, (bad, _V1))
    analysis = _analysis(store, "ocv_" + "2" * 32, (good, _SOUND))
    _bind(_ANALYSIS, _SUMS, kind="ops")
    if mapped:
        for old, dataset, version in (
            (bad_base, datasets["kept"], root),
            (bad_sum, _SUMS, _FIRST),
            (good_base, datasets["kept"], sound),
            (good_sum, _SUMS, _SECOND),
        ):
            _pin(old, dataset, version)
    down = root if named == "base" else _FIRST

    status, lines = command(buckets, down)

    taken = _line(lines, "datasets_version_taken_down")
    closed = {bad_base, bad_sum} if named == "base" else {bad_sum} if mapped else set()
    assert (status, _revoked(), _withdrawn(_SECOND)) == (4, closed, False)
    standing = taken["standing_versions"]
    assert {standing.get(each) for each in (_SECOND, good_sum, analysis)} == {"equal_digest"}
    assert good_base not in standing and sound not in standing
    [step] = [
        step
        for step in _line(lines, "datasets_takedown_unfinished")["next"]
        if step.startswith(analysis)
    ]
    assert f"It was computed from {good_base}." in step
    [line] = [line for line in lines if line.get("other_version") == analysis.partition("@")[2]]
    assert (line["computed_from"], line["computed_from_in_full"]) == ([good_base], True)
    assert command(buckets, down, accept_standing=sorted(standing))[0] == 0


def test_a_repeat_after_the_daily_delete_names_what_the_first_run_named(
    store,
    buckets,
    command,
    publish,
):
    """The row of a derived version alone has the digest that ties the v1 grouping to it."""
    root = publish(_both_totals(_OPEN)["kept"], _ROWS)
    publish(_SUMS, _SUM, version=_FIRST, of=root)
    grouping = _record(store, _posted(store, _NOT_IMPORTED), _SUM)
    first = command(buckets, root)[0]
    _sql("DELETE FROM datasets.operation")
    _sql("UPDATE datasets.v2_dataset SET last_used_at = now() - interval '14 months'")

    delete_unused_definitions(store)

    status, lines = command(buckets, root)
    taken = _line(lines, "datasets_version_taken_down")
    assert (first, status, taken["standing_versions"]) == (4, 4, {grouping: "equal_digest"})


# The `command` fixture replaces it.
_REFUSES_LIVE_SLOTS = upkeep._refuses_live_slots


def _one_old_card(store, versions) -> list[str]:
    return ["cmp_1"]


@pytest.mark.parametrize(
    ("path", "left", "planned", "exit_status", "said"),
    [
        (path, *case)
        for path in ("v2", "api")
        for case in (
            ("nothing", 0, 0, None),
            ("old-card", 4, 4, "old cards (cmp_)"),
            ("components-off", 4, 4, "copies cached at the edge"),
            ("files-unread", 1, 1, "files left in the buckets"),
            # A dry run cannot know what a write will leave.
            ("write-failed", 0, 1, "files could not be listed or overwritten"),
            ("slots-unscheduled", 1, 1, "withdraw these live share slots for good"),
        )
        # No component draws on a version behind /api.
        if (path, case[0]) != ("api", "slots-unscheduled")
    ],
)
def test_a_run_that_says_it_is_unfinished_never_exits_0(
    store,
    buckets,
    command,
    publish,
    monkeypatch: pytest.MonkeyPatch,
    path,
    left,
    planned,
    exit_status,
    said,
):
    dataset = _posted(store, _OPEN)
    down = (
        _record(store, dataset, _ROWS)
        if path == "api"
        else publish(min(_ids(_PINNED).imported), _ROWS)
    )
    if left == "old-card":
        monkeypatch.setattr(upkeep, "old_cards_on", _one_old_card)
    elif left == "files-unread":
        monkeypatch.setattr(upkeep, "_report_api_files", lambda *_: ({}, False))
    elif left == "components-off":
        monkeypatch.setattr(upkeep, "drawn_components", lambda store, versions: 1)
    elif left == "slots-unscheduled":
        monkeypatch.setenv("DFO_V2_COMPONENT_WRITES", "false")
        monkeypatch.setattr(upkeep, "_refuses_live_slots", _REFUSES_LIVE_SLOTS)
        slots = {"live_slots_unscheduled": 1, "live_slots_lost": 0}
        monkeypatch.setattr(upkeep, "_planned_slots", lambda store, versions: slots)
    elif left == "write-failed":
        name = "take_down_api" if path == "api" else "take_down"
        take_down = getattr(upkeep, name)

        def failing(*args, **kwargs):
            outcome = take_down(*args, **kwargs)
            return replace(outcome, failed=["working:cv/data.csv"])

        monkeypatch.setattr(upkeep, name, failing)

    components = left != "components-off"
    status, lines = command(buckets, down, dry_run=True, components=components)
    foretold = _line(lines, "datasets_takedown_planned")["not_done"]
    assert (status, bool(foretold)) == (planned, planned != 0)

    status, lines = command(buckets, down, components=components)

    refused = left == "slots-unscheduled"
    key = "error" if refused else "not_done"
    not_done = [lines[-1][key]] if refused else lines[-1].get(key, [])
    count = 0 if said is None else 2 if (path, left) == ("v2", "components-off") else 1
    assert (status, len(not_done)) == (exit_status, count)
    ends = "datasets_maintenance_failed" if refused else "datasets_takedown_unfinished"
    assert (lines[-1]["event"] == ends) is (said is not None)
    assert said is None or said in not_done[-1]
    if planned:
        assert [each.removeprefix("nothing was written: ") for each in not_done] == foretold


@pytest.mark.parametrize("digest", [None, "f" * 64], ids=["missing", "wrong"])
def test_a_version_is_known_by_its_id_when_its_digest_is_missing_or_wrong(
    store, buckets, command, publish, digest
):
    """The id is the hash of the dataset and the rows, so it says that a version has those
    withdrawn. One of an unrelated dataset is looked for when it has no digest."""
    ids, dataset = _ids(_OPEN), _posted(store, _OPEN)
    down = _record(store, dataset, _ROWS)
    standing = {publish(min(ids.possible - ids.imported), _ROWS): "same_rows"}
    if digest is None:
        standing[publish("spec_" + "7" * 32, _ROWS)] = "same_rows"
    _sql(
        "UPDATE datasets.v2_version SET facts = facts - 'rows_sha256' || jsonb_strip_nulls("
        "jsonb_build_object('rows_sha256', %s::text))",
        digest,
    )

    for dry_run, event in (
        (True, "datasets_takedown_planned"),
        (False, "datasets_version_taken_down"),
    ):
        status, lines = command(buckets, down, dry_run=dry_run)
        assert (status, _line(lines, event)["standing_versions"]) == (4, standing)


@pytest.mark.parametrize("summed", [False, None])
def test_a_cut_whose_record_does_not_say_so_ties_the_versions_with_its_rows(
    store,
    buckets,
    command,
    publish,
    summed,
):
    datasets, dataset = _both_totals(_OPEN), _posted(store, _OPEN)
    _record(store, dataset, _ROWS)
    _record(store, dataset, _CUT_ROWS, base=_V1, frame_summed=False)
    _sql("UPDATE datasets.version_record SET frame_summed = %s WHERE frame_summed = false", summed)
    other = _record(store, _posted(store, _PINNED), _CUT_ROWS)
    root = publish(datasets["kept"], _ROWS)
    twin = publish(datasets["left_out"], _CUT_ROWS)

    status, lines = command(buckets, root, accept_standing=[twin, other])

    taken = _line(lines, "datasets_version_taken_down")
    assert (status, taken["standing_versions"]) == (4, {twin: "cut", other: "cut"})
    assert taken["standing_accepted"] == []


@pytest.mark.parametrize("known", [True, False])
def test_rows_that_no_record_describes_close_nothing_by_their_digest(
    store, buckets, command, publish, known
):
    """A record keeps the tie between a cut and its base, and equal rows elsewhere can be accepted."""
    datasets, dataset = _both_totals(_OPEN), _posted(store, _OPEN)
    _bind(dataset, datasets["kept"])
    base = _record(store, dataset, _ROWS)
    _record(store, dataset, _CUT_ROWS, base=_V1, frame_summed=False)
    other = _record(store, _posted(store, _PINNED), _CUT_ROWS)
    down = publish(datasets["left_out"], _CUT_ROWS)
    if not known:
        _sql("UPDATE datasets.version_record SET coverage = NULL, trace = NULL")
        _sql("UPDATE datasets.v2_version SET manifest = NULL")

    status, lines = command(buckets, down, accept_standing=[base, other])

    taken = _line(lines, "datasets_version_taken_down")
    assert (status, taken["standing_versions"]) == (
        4,
        {base: "uncut_base", other: "same_rows" if known else "equal_digest"},
    )
    assert taken["standing_accepted"] == ([] if known else [other])


def test_a_closed_version_with_no_digest_says_what_was_not_searched(
    store, buckets, command, publish
):
    datasets, dataset = _both_totals(_OPEN), _posted(store, _OPEN)
    _record(store, dataset, _ROWS)
    cut = _record(store, dataset, _CUT_ROWS, base=_V1, frame_summed=False)
    _sql(
        "UPDATE datasets.version_record SET frame_sha256 = NULL WHERE base_content_version = %s",
        _V1,
    )
    hidden = publish("spec_" + "7" * 32, _CUT_ROWS)

    status, lines = command(buckets, publish(datasets["kept"], _ROWS))

    taken = _line(lines, "datasets_version_taken_down")
    assert (status, taken["standing_versions"]) == (4, {cut: "not_searched:digest"})
    assert (cut in _revoked(), _withdrawn(hidden)) == (True, False)


def test_a_grouping_that_selects_one_variable_ties_the_version_it_was_made_of(
    store, buckets, command, publish
):
    """It keeps the rows of its base as they are, which shows once a base version has its digest."""
    wide = _posted(store, _PINNED)
    base = _record(store, wide, _ROWS)
    selected = _record(store, wide, _CUT_ROWS, base=_V1, frame_summed=True)
    down = publish("spec_" + "7" * 32, _CUT_ROWS)

    status, lines = command(buckets, down, accept_standing=[wide])

    taken = _line(lines, "datasets_version_taken_down")
    assert (status, taken["standing_versions"][base]) == (4, "uncut_base")
    assert selected in taken["standing_versions"]
    assert base not in taken["standing_accepted"]


def test_a_pair_that_two_versions_close_is_listed_once(store, buckets, command, publish):
    datasets, dataset = _both_totals(_OPEN), _posted(store, _OPEN)
    base = _record(store, dataset, _ROWS)
    root = publish(datasets["kept"], _ROWS)
    derived = publish(_SUMS, _SUM, version=_FIRST, of=root)
    _pin(base, _SUMS, derived)

    status, lines = command(buckets, root)

    taken = _line(lines, "datasets_version_taken_down")
    assert (status, taken["revoked_pairs"]) == (0, [base])


def test_a_derived_version_adds_none_of_another_question(
    store,
    buckets,
    command,
    publish,
):
    """A v1 grouping mapped to the derived version is of a dataset with both forms of the party
    totals, and neither is that of the derived version."""
    datasets, dataset = _both_totals(_OPEN), _posted(store, _OPEN)
    _record(store, dataset, _ROWS)
    _record(store, dataset, _CUT_ROWS, base=_V1)
    root = publish(datasets["left_out"], _CUT_ROWS)
    publish(datasets["left_out"], _CORRECTED)
    planned = "datasets_takedown_planned"
    before = _line(command(buckets, root, dry_run=True)[1], planned)["standing_versions"]
    publish(_SUMS, _SUM, version=_FIRST, of=root)
    grouping = _record(store, dataset, _SUM, base=_CUT, frame_summed=True)
    _pin(grouping, _SUMS, _FIRST)

    after = _line(command(buckets, root, dry_run=True)[1], planned)["standing_versions"]

    assert after == before == {f"{dataset}@{_V1}": "uncut_base"}


@pytest.mark.parametrize("reason", ["no_definition", "placement_error"])
def test_an_id_that_no_block_covers_is_accepted_by_name(store, buckets, command, reason):
    dataset = _posted(store, _NOT_IMPORTED) if reason == "placement_error" else "spec_" + "8" * 32
    _recorded(store, dataset)

    status, lines = command(buckets, f"{dataset}@{_V1}")

    taken = _line(lines, "datasets_version_taken_down")
    assert (status, taken["uncovered_in_v2"]) == (4, {dataset: reason})
    unfinished = _line(lines, "datasets_takedown_unfinished")
    [step] = [step for step in unfinished["next"] if "--accept-uncovered" in step]
    assert _line(lines, "datasets_takedown_not_covered")["next"] == step
    # The version that answers is only the latest one, and with no definition stored nobody can tell
    # the question from the id.
    assert "`/v2/datasets/DATASET/versions`" in step
    assert ("incident record" in step) is (reason == "no_definition")
    named = step.split("`")[-2].split()
    assert named == [f"--accept-uncovered={dataset}"]
    assert _run(shlex.split(unfinished["command"]) + named) == 0


def test_a_block_written_lifted_is_lifted_when_it_is_written(store, publish):
    """A build that read the source while the takedown waited for its locks began before the lift."""
    version = publish(_SUMS, _ROWS, version=_FIRST)
    with store.transaction() as tx:
        v2_versions.insert_withdrawal(tx, version_id=version, withdrawn_by="ops", reason="licence")
        tx.execute("SELECT pg_sleep(0.05)")
        dataset_blocks.set_blocks(
            tx, [(_SUMS, version)], set_by="ops", source_corrected=True, names={}
        )
        row = tx.fetch_one("SELECT lifted_at > now() AS later FROM datasets.dataset_block")
    assert row == {"later": True}


def _figures(*rows: str) -> tuple[bytes, str, str]:
    """The stored frame of `rows`, each a place and its value."""
    built = [
        {
            "stat_var": "dcid:Count_Person",
            "destination": f"dcid:{place}",
            "time_period": "2020",
            "unit": "dcid:Person",
            "measurementMethod": "dcid:Census",
            "provenance": "dcid:Source",
            "value": float(value),
        }
        for place, value in map(str.split, rows)
    ]
    sink = io.BytesIO()
    write_canonical_frame((Frame.build(role_keys=["destination"], rows=built),), sink=sink)
    return sink.getvalue(), CANONICAL_FRAME_MEDIA_TYPE, "sha256:0"


@pytest.fixture
def stored_rows(monkeypatch) -> dict[str, tuple[str, ...]]:
    """The rows of each version by the name a run gives it. One that is missing has no file."""
    rows: dict[str, tuple[str, ...]] = {}

    def read(store, artifacts, *name: str) -> tuple[bytes, str, str]:
        if (found := rows.get("@".join(name))) is None:
            raise overlaps._Unread("no_file")
        return _figures(*found)

    monkeypatch.setattr(overlaps, "compare", _COMPARE)
    monkeypatch.setattr(upkeep, "_sharing_rows", _SHARING_ROWS)
    monkeypatch.setattr(overlaps, "_v2_frame", read)
    monkeypatch.setattr(overlaps, "_v1_frame", read)
    return rows


_COMPARE, _SHARING_ROWS = overlaps.compare, upkeep._sharing_rows


def _old_builds(store, dataset: str, *builds: str) -> dict[str, str]:
    """Record a version with no digest of its rows for each of `builds`, by the build. `1c` is a cut
    of `1`, and `1g` a grouping of it."""
    writer, named = LiveVersionRecordWriter(store=store), {}
    for build in builds:
        version = "cv_" + build.replace("c", "a").replace("g", "b").rjust(32, "0")
        base = None if build.isdigit() else "cv_" + build[:-1].rjust(32, "0")
        record = _v1_record(dataset, version, base=base)
        if build.endswith("g"):
            record = replace(record, frame_summed=True)
        writer.record_version(record)
        named[build] = f"{dataset}@{version}"
    return named


def test_a_version_leaves_the_list_only_when_its_own_figures_are_others(
    store, buckets, command, stored_rows
):
    dataset = _posted(store, _OPEN)
    old = _old_builds(
        store, dataset, *["1", "1c", "2", "2c", "2g", "3", "3c", "3g", "4", "4g", "5"]
    )
    figures = {
        "1": ("KEN 1", "UGA 2"),
        "2": ("KEN 1", "UGA 3"),
        "2c": ("UGA 3",),
        "2g": ("AFR 4",),
        "3": ("TZA 5", "RWA 3"),
        "3c": ("TZA 5",),
        "3g": ("AFR 8",),
        # Build 4 has no file.
        "4g": ("AFR 9",),
        # A corrected build, or the withdrawn figures converted: the rows do not say which.
        "5": ("KEN 5", "UGA 3", "TZA 5"),
    }
    stored_rows |= {old[build]: rows for build, rows in figures.items()}
    others = {
        old["2"]: "some_rows",
        **{old[build]: "not_compared:sums" for build in ("2c", "2g", "3c", "3g", "4g")},
        **{old[build]: "not_compared:version" for build in ("4", "5")},
    }

    for dry_run in (True, False):
        status, lines = command(buckets, old["1"], dry_run=dry_run)
        [taken] = [line for line in lines if "standing_versions" in line]
        standing = {old["1"]: "not_searched:digest", **others}
        assert (status, taken["standing_versions"]) == (4, standing)
        assert (taken["versions_compared_clean"], taken["versions_cleared"]) == (1, [old["3"]])
        others_in = {old["2"]: 1, old["2c"]: 1, old["5"]: 2}
        assert taken["versions_with_other_values"] == others_in
        # One entry stands for every version closed.
        assert taken["versions_not_searched"] == {old["1"]: 2}

    unfinished = _line(lines, "datasets_takedown_unfinished")
    assert _accepted(unfinished) == {old["3"]}
    [step] = [step for step in unfinished["next"] if f"--accept-standing={dataset}`" in step]
    assert "the 8 versions" in step and "1 that nobody compared" in step
    assert "3 of them have rows for the variable" in step
    # The dataset id accepts versions, and not the search that nobody could make. The next command
    # has the versions in its place, so it accepts none that a later run finds.
    status, lines = command(buckets, old["1"], accept_standing=[dataset])
    unfinished = _line(lines, "datasets_takedown_unfinished")
    assert (status, _accepted(unfinished)) == (4, {old["3"], *others})
    printed = shlex.split(unfinished["command"])
    assert _run(printed) == 4
    assert _run([*printed, "--accept-standing", old["1"]]) == 0


def _run(printed: list[str]) -> int:
    """The exit code of a command as a run prints it, over the stores of the last `command`."""
    assert printed[0] == "datasets-maintenance"
    return cli.main(printed[1:])


def _accepted(unfinished: dict[str, Any]) -> set[str]:
    """The versions that the printed command accepts. `gcloud` takes no word of one twice."""
    words = shlex.split(unfinished["command"])
    assert len(words) == len({*words})
    option = "--accept-standing="
    return {word.removeprefix(option) for word in words if word.startswith(option)}


@pytest.mark.parametrize("shares", [False, True])
def test_a_tie_on_record_stands_unless_a_row_says_more(
    store, buckets, command, publish, stored_rows, monkeypatch: pytest.MonkeyPatch, shares
):
    """The twin leaves the party totals out, so no row of it says whether its source had them wrong.
    The other version has the digest of a sum of the withdrawn rows."""
    datasets = _both_totals(_OPEN)
    down = publish(datasets["kept"], _ROWS)
    twin = publish(datasets["left_out"], _CORRECTED)
    summed = publish(_SUMS, _SUM, version=_FIRST, of=down)
    other = publish("spec_" + "6" * 32, _SUM, version=_SECOND)
    stored_rows |= {down: ("KEN 1", "total 9"), twin: ("KEN 1" if shares else "KEN 5",)}
    stored_rows |= {summed: ("AFR 1",), other: ("UGA 7",)}
    monkeypatch.setattr(upkeep, "public_now", lambda: PublicVersions(shares={twin: {"share"}}))

    status, lines = command(buckets, down)

    taken = _line(lines, "datasets_version_taken_down")
    standing = {twin: "some_rows" if shares else "other_party_totals", other: "equal_digest"}
    assert (status, taken["standing_versions"]) == (4, standing)
    assert "--accept-standing" not in _line(lines, "datasets_takedown_unfinished")["command"]


def test_a_public_version_of_another_dataset_is_cleared_only_on_its_own_figures(
    store, buckets, command, publish, stored_rows, monkeypatch: pytest.MonkeyPatch
):
    """A sum is cleared by the versions under it, also those that nothing public shows, and stands
    while one of them has no record or proves nothing. No run looks under a v1 one."""
    unlisted, part = ("spec_" + "7" * 32, "cv_" + "7" * 32), "cv_" + "8" * 32
    down = publish(_both_totals(_OPEN)["kept"], _ROWS)
    writer = LiveVersionRecordWriter(store=store)
    writer.record_version(_v1_record(*unlisted))
    grouping = "cv_" + "9" * 32
    writer.record_version(
        replace(_v1_record(unlisted[0], grouping, base=unlisted[1]), frame_summed=True)
    )
    analysis = _analysis(store, "ocv_" + "a" * 32, unlisted)
    derived = publish(_SUMS, "1" * 64, version=_FIRST, of=part)
    # A version made from the one taken down and from `beside` is taken down too.
    beside = publish("spec_" + "8" * 32, "2" * 64, version="cv_" + "b" * 32)
    mixed = publish("spec_" + "9" * 32, "3" * 64, version="cv_" + "c" * 32, of=down)
    _sql(
        "UPDATE datasets.v2_version SET inputs = inputs || %s::jsonb WHERE id = %s",
        json.dumps({"beside": beside}),
        mixed,
    )
    revised, sound = (
        publish("spec_" + each * 32, each * 64, version="cv_" + each * 32) for each in "de"
    )
    # `apart` is made of `hidden` at two removes, and `both` of that and of a version made of
    # `revised`.
    hidden = publish("spec_" + "1" * 32, "4" * 64, version="cv_" + "1" * 32)
    middle = publish("spec_" + "2" * 32, "5" * 64, version="cv_" + "2" * 32, of=hidden)
    apart = publish("spec_" + "3" * 32, "6" * 64, version="cv_" + "3" * 32, of=middle)
    other = publish("spec_" + "4" * 32, "7" * 64, version="cv_" + "4" * 32, of=revised)
    both = publish("spec_" + "b" * 32, "8" * 64, version="cv_" + "0" * 32, of=middle)
    _sql(
        "UPDATE datasets.v2_version SET inputs = inputs || %s::jsonb WHERE id = %s",
        json.dumps({"other": other}),
        both,
    )
    expired = publish("spec_" + "a" * 32, "9" * 64, version="cv_" + "a" * 32)
    _sql("UPDATE datasets.v2_version SET expires_at = now() WHERE id = %s", expired)
    late = publish("spec_" + "c" * 32, "a" * 64, version="cv_" + "f" * 32, of=expired)
    gone = "ocv_" + "f" * 32
    figures = {
        late: ("AFR 9",),
        apart: ("AFR 7",),
        both: ("AFR 8",),
        down: ("KEN 1",),
        mixed: ("AFR 3",),
        f"{unlisted[0]}@{grouping}": ("AFR 4",),
        analysis: ("AFR 5",),
        derived: ("AFR 6",),
        beside: ("KEN 2",),
        revised: ("KEN 9",),
        sound: ("UGA 1",),
    }
    stored_rows |= {**figures, hidden: ("TZA 1",), expired: ("TZA 1",)}
    public = [name.rpartition("@")[2] for name in (*figures, gone) if name not in (down, mixed)]
    monkeypatch.setattr(
        upkeep, "public_now", lambda: PublicVersions(shares={each: {"share"} for each in public})
    )
    standing = {
        **dict.fromkeys((f"{unlisted[0]}@{grouping}", analysis, derived), "not_compared:sums"),
        **dict.fromkeys((beside, both, late), "not_compared:sums"),
        revised: "not_compared:rows",
        gone: "not_compared:record",
    }

    for dry_run in (True, False):
        status, lines = command(buckets, down, dry_run=dry_run)
        [taken] = [line for line in lines if "standing_versions" in line]
        assert (status, taken["standing_versions"]) == (4, standing)
        assert taken["versions_cleared"] == sorted((sound, apart))
        why = {
            line["other_version"]: line["input_not_cleared"]
            for line in lines
            if line["event"] == "datasets_takedown_overlap"
        }
        assert why[derived] == {"version": part, "reason": "no_record"}
        assert why[late] == {"version": expired, "reason": "expired"}
        assert why[both] == {"version": revised, "reason": "same_series_and_period"}
        inputs = {
            line["other_version"]: (line["computed_from"], line["computed_from_in_full"])
            for line in lines
            if "computed_from" in line
        }
        assert inputs == {analysis.partition("@")[2]: (["@".join(unlisted)], True)}

    # The command it prints runs as printed, whatever kind of version it names.
    assert _accepted(_line(lines, "datasets_takedown_unfinished")) == {sound, apart}
    assert command(buckets, down, accept_standing=[sound, apart, *standing])[0] == 0
    monkeypatch.setattr(upkeep, "old_cards_on", _one_old_card)
    status, lines = command(buckets, down, accept_standing=[sound, apart, *standing])
    unfinished = _line(lines, "datasets_takedown_unfinished")
    assert (status, _accepted(unfinished)) == (4, {sound, apart, *standing})
    monkeypatch.setattr(upkeep, "old_cards_on", lambda store, versions: [])
    assert _run(shlex.split(unfinished["command"])) == 0


@pytest.mark.parametrize("dry_run", [True, False])
def test_the_takedown_of_an_analysis_names_the_versions_it_was_computed_from(
    store, buckets, command, publish, monkeypatch: pytest.MonkeyPatch, dry_run
):
    """One is computed from a v2 version made of another, and from the analysis of a sum behind
    `/api`. Another is computed from an analysis that the store has no record of, and the last from
    one stored without a recipe, whose version record can leave an input out."""
    base = _record(store, _posted(store, _OPEN), _ROWS)
    dataset = base.partition("@")[0]
    summed = _record(store, dataset, _SUM, base=_V1, frame_summed=True)
    part = publish("spec_" + "8" * 32, "8" * 64, version="cv_" + "8" * 32)
    current = publish("spec_" + "7" * 32, "7" * 64, version="cv_" + "7" * 32)
    made_of = "UPDATE datasets.v2_version SET inputs = %s::jsonb WHERE id = %s"
    _sql(made_of, json.dumps({"aid": part}), current)
    inner = _analysis(store, "ocv_" + "1" * 32, tuple(summed.split("@")))
    outer = _analysis(store, "ocv_" + "2" * 32, tuple(inner.split("@")))
    _sql(
        "UPDATE datasets.frame_recipe SET recipe = jsonb_insert(recipe, '{roots,0}', %s::jsonb) "
        "WHERE content_version = %s",
        json.dumps({"dataset": {"spec_id": "spec_" + "7" * 32, "content_version": current}}),
        outer.partition("@")[2],
    )
    lost = _analysis(store, "ocv_" + "3" * 32, (_ANALYSIS, "ocv_" + "4" * 32))
    bare = _analysis(store, "ocv_" + "5" * 32, tuple(base.split("@")))
    over_bare = _analysis(store, "ocv_" + "6" * 32, tuple(bare.split("@")))
    _sql("DELETE FROM datasets.frame_recipe WHERE content_version = %s", bare.partition("@")[2])
    # Set the command's stores up with a run that is refused, then ask through the parser.
    assert command(buckets, "cv_" + "0" * 32, dry_run=True)[0] == 1
    before = (_revoked(), _sql("SELECT version_id FROM datasets.withdrawal"))
    said: list[dict[str, Any]] = []
    monkeypatch.setattr(upkeep, "emit", lambda event, **line: said.append(line | {"event": event}))

    for name, expected, in_full in (
        (outer, [current, part, base], True),
        (lost, [], False),
        (bare, [base], False),
        (over_bare, [base], False),
    ):
        printed = upkeep._command_line(
            "admin", "takedown", name, reason="r", by="ops", serving=_COMMIT, dry_run=dry_run
        )
        said.clear()
        assert _run(shlex.split(printed)) == 1
        [line] = said
        assert line["event"] == "datasets_maintenance_failed"
        assert (line["computed_from"], line["computed_from_in_full"]) == (expected, in_full)
        assert [shlex.split(each)[3] for each in line["next"]] == expected
        assert all("--dry-run" in each for each in line["next"])

    said.clear()
    assert _run(shlex.split(printed.replace(over_bare, f"{_ANALYSIS}@ocv_{'9' * 32}"))) == 1
    assert "computed_from" not in said[0]
    assert (_revoked(), _sql("SELECT version_id FROM datasets.withdrawal")) == before


def test_a_derived_version_taken_down_without_its_base_clears_nothing(
    store, buckets, command, publish, stored_rows, monkeypatch: pytest.MonkeyPatch
):
    datasets = _both_totals(_OPEN)
    base = publish(datasets["kept"], _ROWS)
    summed = publish(_SUMS, _SUM, version=_FIRST, of=base)
    later = publish(_SUMS, "f" * 64, version=_SECOND, of=base)
    public = publish("spec_" + "7" * 32, "7" * 64, version="cv_" + "7" * 32)
    stored_rows |= {base: ("KEN 1",), summed: ("AFR 1",), later: ("AFR 2",), public: ("KEN 1",)}
    monkeypatch.setattr(upkeep, "public_now", lambda: PublicVersions(shares={public: {"share"}}))

    status, lines = command(buckets, summed)

    taken = _line(lines, "datasets_version_taken_down")
    standing = dict.fromkeys((base, later, public), "not_compared:sums")
    assert (status, taken["standing_versions"]) == (4, standing)


def test_a_repeat_compares_the_versions_past_the_limit(
    store, buckets, command, stored_rows, monkeypatch: pytest.MonkeyPatch
):
    dataset = _posted(store, _OPEN)
    old = _old_builds(store, dataset, *"1234")
    places = dict(zip("1234", ("KEN", "UGA", "TZA", "RWA"), strict=True))
    stored_rows |= {name: (f"{places[build]} 1",) for build, name in old.items()}
    monkeypatch.setattr(overlaps, "COMPARED", 1)
    accepted: set[str] = set()

    for count in (1, 2, 3):
        _, lines = command(buckets, old["1"], accept_standing=sorted(accepted))
        accepted = _accepted(_line(lines, "datasets_takedown_unfinished"))
        assert len(accepted) == count

    assert accepted == {old[build] for build in "234"}


def test_dry_runs_reach_every_version_before_a_run_overwrites_the_files(
    store, buckets, command, publish, stored_rows, monkeypatch: pytest.MonkeyPatch
):
    dataset = _both_totals(_OPEN)["kept"]
    down, *others = (publish(dataset, each * 64) for each in "1234")
    revised, *cleared = others
    stored_rows |= {down: ("KEN 1",), revised: ("KEN 2",)}
    stored_rows |= {
        name: (f"{place} 1",) for name, place in zip(cleared, ("UGA", "TZA"), strict=True)
    }
    monkeypatch.setattr(overlaps, "COMPARED", 1)
    accepted: set[str] = set()

    for left in (2, 1, 0):
        _, lines = command(buckets, down, dry_run=True, accept_standing=sorted(accepted))
        planned = _line(lines, "datasets_takedown_planned")
        assert planned["versions_not_reached"] == left
        assert ("--dry-run" in planned["command"]) is (left > 0)
        accepted = _accepted(planned) | planned["versions_with_other_values"].keys()

    assert accepted == {*others}
    del stored_rows[down]
    assert _run([*shlex.split(planned["command"]), "--accept-standing", revised]) == 0


@pytest.mark.parametrize("api", [False, True], ids=["v2", "api"])
def test_a_search_cut_short_ends_in_exit_4(
    store, buckets, command, publish, monkeypatch: pytest.MonkeyPatch, api
):
    down = _record(store, _posted(store, _PINNED), _ROWS) if api else publish(_SUMS, _ROWS)

    def fail(*_: object, **__: object) -> list[object]:
        raise TimeoutError

    for cut_short in (False, True):
        if cut_short:
            monkeypatch.setattr(same_data, "_equal_rows", fail)
        for dry_run in (True, False):
            status, lines = command(buckets, down, dry_run=dry_run)
            [line] = [line for line in lines if "standing_versions" in line]
            assert (status, line["standing_versions"]) == (4 if cut_short else 0, {})
            assert ("other_versions_incomplete" in line) is cut_short
            # Every run says what it cannot find, one with exit 0 too.
            assert "no share, chart or page" in line["other_versions_result"]
    unfinished = _line(lines, "datasets_takedown_unfinished")
    assert any("--search-limit" in each for each in unfinished["not_done"])


def test_an_operator_can_give_a_search_more_time(
    store, buckets, command, publish, monkeypatch: pytest.MonkeyPatch
):
    down = publish(_SUMS, _ROWS)
    waits: list[float] = []

    def slow(tx: Any, *_: object, **__: object) -> list[object]:
        waits.append(tx._conn._usock.gettimeout())
        return tx.fetch_all("SELECT 1 FROM (SELECT pg_sleep(0.3)::text AS t) AS s WHERE t = 'x'")

    monkeypatch.setattr(same_data, "SEARCH_LIMIT", timedelta(milliseconds=100))
    monkeypatch.setattr(same_data, "_equal_rows", slow)
    assert command(buckets, down)[0] == 4
    monkeypatch.setattr(upkeep, "old_cards_on", _one_old_card)
    status, lines = command(buckets, down, search_limit=60)
    unfinished = _line(lines, "datasets_takedown_unfinished")
    assert (status, len(unfinished["not_done"])) == (4, 1)
    # The client waits longer than the server lets the search run.
    assert waits[-1] > 60
    printed = shlex.split(unfinished["command"])
    monkeypatch.setattr(upkeep, "old_cards_on", lambda store, versions: [])
    assert _run(printed) == 0
    assert "--search-limit=60" in printed
