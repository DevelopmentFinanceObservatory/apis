# ruff: noqa: F811 (tests take the imported fixtures by name)
"""What a takedown closes beside the version named, how it exits when something is left, and what it
answers for an analysis. `test_takedown_oracle_live` tries the closing over generated stores."""

from __future__ import annotations

import json
import shlex
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import pytest
from dfo_frame_grammar import mint_content_version

from dfo_apis.datasets.versions.storage.version_store import LiveVersionRecordWriter
from dfo_apis.maintenance import cli, takedown_command, takedown_reports
from dfo_apis.maintenance.takedown_reports import command_line
from dfo_apis.stores.database import dataset_blocks, v2_versions
from dfo_apis.stores.dataset_records.snapshot import FrameLineage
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
    _CUT_ROWS,
    _OPEN,
    _PINNED,
    _ROWS,
    _V1,
    _both_totals,
    _cv,
    _ids,
    _line,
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

_SUM = "e" * 64
_SUMS, _FIRST = "spec_" + "5" * 32, "cv_" + "5" * 32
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


def _revoked() -> set[str]:
    return {
        f"{dataset}@{version}"
        for dataset, version in _sql(
            "SELECT subject_id, content_version FROM datasets.version_revocation"
        )
    }


def test_a_grouping_that_the_map_binds_to_a_derived_version_closes_with_it(
    store, buckets, command, publish
):
    """Its v1 base stays, since nothing binds that to the version taken down. The search finds it by
    its rows."""
    dataset = _posted(store, _OPEN)
    base = _record(store, dataset, _ROWS)
    grouping = _record(store, dataset, _SUM, base=_V1, frame_summed=True)
    root = publish(_both_totals(_OPEN)["left_out"], _CUT_ROWS)
    summed = publish(_SUMS, _SUM, version=_FIRST, of=root)
    _sql(
        "INSERT INTO datasets.pinned_version_map "
        "(old_dataset, old_version, dataset_id, new_version, support) "
        "VALUES (%s, %s, %s, %s, 'single')",
        *grouping.split("@"),
        _SUMS,
        summed,
    )

    for already in (False, True):
        status, lines = command(buckets, root)
        taken = _line(lines, "datasets_version_taken_down")
        assert (status, taken["already_withdrawn"]) == (0, [summed, root] if already else [])
        assert _revoked() == {grouping} and base not in _revoked()


_SLOTS_REFUSAL = takedown_command._slots_refusal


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
        monkeypatch.setattr(takedown_reports, "old_cards_on", _one_old_card)
    elif left == "files-unread":
        monkeypatch.setattr(takedown_command, "report_api_files", lambda *_: ({}, False))
    elif left == "components-off":
        monkeypatch.setattr(takedown_command, "drawn_components", lambda store, versions: 1)
    elif left == "slots-unscheduled":
        monkeypatch.setenv("DFO_V2_COMPONENT_WRITES", "false")
        monkeypatch.setattr(takedown_command, "_slots_refusal", _SLOTS_REFUSAL)
        slots = {"live_slots_unscheduled": 1, "live_slots_lost": 0}
        monkeypatch.setattr(takedown_command, "planned_slots", lambda store, versions: slots)
    elif left == "write-failed":
        take_down = takedown_command.take_down

        def failing(*args, **kwargs):
            outcome = take_down(*args, **kwargs)
            return replace(outcome, failed=["working:cv/data.csv"])

        monkeypatch.setattr(takedown_command, "take_down", failing)

    components = left != "components-off"
    status, lines = command(buckets, down, dry_run=True, components=components)
    foretold = _line(lines, "datasets_takedown_planned")["not_done"]
    assert (status, bool(foretold)) == (planned, planned != 0)

    status, lines = command(buckets, down, components=components)

    refused = left == "slots-unscheduled"
    key = "error" if refused else "not_done"
    not_done = [lines[-1][key]] if refused else lines[-1].get(key, [])
    count = 0 if said is None else 2 if left == "components-off" else 1
    assert (status, len(not_done)) == (exit_status, count)
    ends = "datasets_maintenance_failed" if refused else "datasets_takedown_unfinished"
    assert (lines[-1]["event"] == ends) is (said is not None)
    assert said is None or said in not_done[-1]
    if planned:
        assert [each.removeprefix("nothing was written: ") for each in not_done] == foretold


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


def _run(printed: list[str]) -> int:
    """The exit code of a command as a run prints it, over the stores of the last `command`."""
    assert printed[0] == "datasets-maintenance"
    return cli.main(printed[1:])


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
    monkeypatch.setattr(
        takedown_command, "emit", lambda event, **line: said.append(line | {"event": event})
    )

    for name, expected, in_full in (
        (outer, [current, part, base], True),
        (lost, [], False),
        (bare, [base], False),
        (over_bare, [base], False),
    ):
        printed = command_line(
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
