"""The exit status of `age-operations` and `recover` when a step fails, and the steps that
still run after it, and of `map-components` when it leaves work (`dfo_apis.maintenance.upkeep`),
with every store and client replaced. The command also starts without Search's settings."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import Counter
from types import SimpleNamespace

import pytest

from dfo_apis.maintenance import conversation_export, upkeep
from dfo_apis.presentation.components.mapping import Mapped, Outcome
from dfo_data_tools.platform.telemetry.job_output import JobRefusal, key_digest
from tests.apis.stores.artifacts.conftest import FakeGCSClient


def _lines(capsys: pytest.CaptureFixture[str]) -> list[dict[str, object]]:
    return [json.loads(line) for line in capsys.readouterr().out.splitlines()]


def _raise(*_: object, **__: object) -> int:
    raise RuntimeError("the step lost its connection")


def test_the_command_starts_without_the_settings_of_search() -> None:
    """The maintenance job has no `SEARCH_GRAPH_BASE`, which `search.runtime.config` requires as it
    loads."""
    env = {name: value for name, value in os.environ.items() if not name.startswith("SEARCH_")}
    result = subprocess.run(
        [sys.executable, "-c", "import dfo_apis.maintenance.cli, dfo_apis.maintenance.upkeep"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def _age_operations_steps(monkeypatch) -> list[str]:
    """Replace every store and step of `age-operations`; return the list each step appends its
    name to as it runs."""
    ran: list[str] = []

    def step(name: str, result: object = 0):
        def run(*_: object, **__: object) -> object:
            ran.append(name)
            return result

        return run

    monkeypatch.setattr(
        upkeep, "OperationAgeingSettings", lambda: SimpleNamespace(operation_deadline_seconds=60)
    )
    monkeypatch.setattr(upkeep, "shared_pool", lambda: None)
    monkeypatch.setattr(upkeep, "close_shared_pool", lambda: None)
    monkeypatch.setattr(upkeep, "LiveDatasetStore", lambda connections: object())
    monkeypatch.setattr(upkeep, "presentation_shared_pool", lambda: None)
    monkeypatch.setattr(upkeep, "close_presentation_pool", lambda: None)
    for name in (
        "fail_abandoned_operations",
        "delete_terminal_operations",
        "delete_aged_sum_refusals",
        "delete_aged_file_reads",
        "delete_expired_memos",
        "delete_aged_daily_counts",
        "age_component_writes",
        "run_v2_retention",
        "run_recheck_place_lists",
    ):
        monkeypatch.setattr(upkeep, name, step(name))
    return ran


@pytest.mark.parametrize(
    ("failing", "event"),
    [
        (None, None),
        ("run_v2_retention", None),
        ("run_age_operations", "datasets_maintenance_failed"),
        ("run_recheck_place_lists", "datasets_maintenance_failed"),
        ("fail_abandoned_operations", "datasets_maintenance_failed"),
        ("delete_expired_memos", "datasets_memo_cleanup_failed"),
        ("delete_aged_daily_counts", "datasets_daily_count_cleanup_failed"),
        ("age_component_writes", "datasets_component_write_cleanup_failed"),
    ],
    ids=[
        "clean",
        "v2-retention",
        "operation-ageing",
        "place-list-recheck",
        "first-operation-step",
        "memo-cleanup",
        "daily-count-cleanup",
        "component-write-cleanup",
    ],
)
def test_age_operations_exits_1_when_any_step_fails_and_runs_the_rest(
    monkeypatch, capsys, failing, event
):
    monkeypatch.setenv("PRESENTATION_STORE_RUNTIME_DB_USER", "presentation-runtime")
    ran = _age_operations_steps(monkeypatch)
    if failing == "run_v2_retention":
        monkeypatch.setattr(upkeep, "run_v2_retention", lambda *, store: ran.append(failing) or 1)
    elif failing is not None:
        monkeypatch.setattr(upkeep, failing, _raise)

    assert upkeep.age_operations() == (0 if failing is None else 1)

    lines = _lines(capsys)
    if event is not None:
        assert event in [line["event"] for line in lines]
    if event == "datasets_maintenance_failed":
        [failed] = [line for line in lines if line["event"] == event]
        assert (failed["task"], failed["step"]) == ("age-operations", failing)
    later = ["delete_expired_memos", "delete_aged_daily_counts", "age_component_writes"]
    assert [name for name in ran if name in later] == [name for name in later if name != failing]
    if failing == "fail_abandoned_operations":
        assert ran[:3] == [
            "delete_terminal_operations",
            "delete_aged_sum_refusals",
            "delete_aged_file_reads",
        ]
    assert "run_v2_retention" in ran


class _Artifacts:
    def named_copies(self, *, source: object, target: object) -> None:
        return None

    def named_objects(self, tier: object) -> None:
        return None


_RECOVER_STEPS = (
    "recover_keeps",
    "recover_jobs",
    "repair_slots",
    "finish_account_deletions",
    "_repair_component_writes",
    "_map_legacy_period",
    "reconcile_withdrawn",
    "_overdue",
    "unwithdrawn_revocations",
    "unfinished_takedowns",
    "queue_live_builds",
    "queue_pinned_checks",
)
"""The names `upkeep.run_recover` calls its steps by, in order. `_overdue` is the
`withdrawn_before` step."""


def _recover_steps(monkeypatch) -> list[str]:
    """Replace every step of `recover` with one that records its name, with one withdrawal
    left unpurged so the overdue check runs; return the list."""
    ran: list[str] = []
    results = {
        "recover_keeps": SimpleNamespace(finished=0, expired=0, failed=0),
        "recover_jobs": upkeep.RecoveredJobs(dispatched=0, failed=0, undispatched=0),
        "repair_slots": upkeep.SlotRepairs(repaired=0, ended=0, failed=0),
        "finish_account_deletions": upkeep.FinishedDeletions(),
        "_repair_component_writes": upkeep.Recovery(),
        "_map_legacy_period": upkeep.Mapped(0, 0, None),
        "reconcile_withdrawn": upkeep.Reconciled(unpurged=["cv_" + "1" * 32]),
        "_overdue": [],
        "unwithdrawn_revocations": [],
        "unfinished_takedowns": [],
        "queue_live_builds": (0, 0),
        "queue_pinned_checks": (0, 0),
    }

    def recorded(name: str):
        def run(*_: object, **__: object) -> object:
            ran.append(name)
            return results[name]

        return run

    monkeypatch.setattr(upkeep, "LiveArtifactStore", _Artifacts)
    monkeypatch.setattr(upkeep, "live_slot_pass_enabled", lambda: True)
    monkeypatch.setattr(upkeep, "mapping_enabled", lambda: True)
    for name in _RECOVER_STEPS:
        monkeypatch.setattr(upkeep, name, recorded(name))
    return ran


@pytest.mark.parametrize(
    "failing", [name for name in _RECOVER_STEPS if name != "_repair_component_writes"]
)
def test_recover_counts_a_failed_step_and_still_runs_the_rest(monkeypatch, capsys, failing):
    """A step raises: the run writes its failure line, runs every later step, writes its counts
    line last, and counts the failure. The component-write repair catches its own failures."""
    ran = _recover_steps(monkeypatch)
    monkeypatch.setattr(upkeep, failing, _raise)

    failures = upkeep.run_recover(store=object(), artifact_store=_Artifacts(), task_client=None)

    assert failures == 1
    lines = _lines(capsys)
    recovered = lines[-1]
    assert recovered["event"] == "datasets_recovered"
    if failing == "_map_legacy_period":
        assert "datasets_component_mapping_failed" in [line["event"] for line in lines]
        assert (recovered["failed_legacy_mapping"], recovered["failed_steps"]) == (1, [])
    else:
        step = "withdrawn_before" if failing == "_overdue" else failing
        [failed] = [line for line in lines if line["event"] == "datasets_maintenance_failed"]
        assert (failed["task"], failed["step"]) == ("recover", step)
        assert recovered["failed_steps"] == [step]
    # A failed object check leaves no unpurged withdrawal for the overdue check to read.
    skipped = {failing, "_overdue"} if failing == "reconcile_withdrawn" else {failing}
    assert ran == [name for name in _RECOVER_STEPS if name not in skipped]


@pytest.mark.parametrize(
    ("drain", "batches", "status"),
    [
        (False, [(0, "old_2")], 1),
        (False, [(0, None)], 0),
        (True, [(0, "old_2"), (0, None)], 0),
        (True, [(0, "old_2"), (1, None)], 1),
    ],
    ids=["batch-with-pages-left", "last-batch", "drained", "drained-with-a-deferral"],
)
@pytest.mark.parametrize("dry_run", [False, True])
def test_map_components_exits_1_while_it_leaves_work(
    monkeypatch, tmp_path, drain, batches, status, dry_run
):
    applied = []

    class Artifacts:
        def named_copies(self, **_: object) -> object:
            return None

    share = {"slot": 2, "card_id": "cmp_shown"}
    stays = [Outcome("old_0", "bar", "snapshot", "deferred", "values_differ", "at /rows", **share)]
    results = iter(
        Mapped(
            1,
            deferred,
            next_after,
            (
                Outcome("old_1", "line", "live", "mapped", stated=("warnings_differ",)),
                Outcome("old_2", "canvas", "live", "mapped", layout="stored"),
                Outcome("old_3", "canvas", "live", "mapped", layout="item_order"),
                *stays[:deferred],
            ),
        )
        for deferred, next_after in batches
    )
    monkeypatch.setattr(upkeep, "LiveArtifactStore", Artifacts)
    monkeypatch.setattr(upkeep, "LiveDatasetStore", lambda connections: object())
    monkeypatch.setattr(upkeep, "presentation_shared_pool", lambda: None)
    monkeypatch.setattr(upkeep, "close_presentation_pool", lambda: None)
    monkeypatch.setattr(
        upkeep,
        "reconcile_owners",
        lambda presentation, owners: applied.append(owners) or Counter(named=1),
    )
    monkeypatch.setattr(upkeep, "map_components", lambda **_: next(results))
    monkeypatch.setattr(
        upkeep,
        "run_over_artifacts",
        lambda task, run: 1 if run(store=None, artifact_store=Artifacts()) else 0,
    )

    lines: list[dict] = []
    monkeypatch.setattr(
        upkeep, "emit", lambda event, **line: lines.append({"event": event, **line})
    )
    owners = tmp_path / "owners.json"
    owners.write_text('{"old_1": "user-ana"}')

    assert (
        upkeep.map_components_command(
            after="", limit=1, owner_export=str(owners), drain=drain, dry_run=dry_run
        )
        == status
    )
    assert next(results, None) is None
    assert applied == ([] if dry_run else [{"old_1": "user-ana"}])
    assert {line["dry_run"] for line in lines} == {dry_run}
    deferred = sum(count for count, _ in batches)
    named = [line for line in lines if line["event"] == "legacy_component_stays_on_v1"]
    assert [(line["digest"], line["code"], line["severity"]) for line in named] == [
        (key_digest("share", "old_0"), "values_differ", "WARNING")
    ] * deferred
    assert {(line["slot"], line["card_digest"]) for line in named} == (
        {(2, key_digest("component", "cmp_shown"))} if deferred else set()
    )
    assert lines[-1]["event"] == "legacy_component_mapping_counts"
    assert sum(entry["count"] for entry in lines[-1]["counts"]) == deferred + 3 * len(batches)
    assert lines[-1]["layouts"] == [
        {"layout": layout, "kind": "canvas", "mode": "live", "count": len(batches)}
        for layout in ("item_order", "stored")
    ]
    unarranged = [line for line in lines if line["event"] == "legacy_component_without_layout"]
    assert [(line["digest"], line["layout"]) for line in unarranged] == [
        (key_digest("share", "old_3"), "item_order")
    ] * len(batches)
    assert lines[-1]["stated_differences"] == [
        {"difference": "warnings_differ", "kind": "line", "mode": "live", "count": len(batches)}
    ]
    stated = [line for line in lines if line["event"] == "legacy_component_states_differently"]
    assert [line["digest"] for line in stated] == [key_digest("share", "old_1")] * len(batches)
    batch_lines = [line for line in lines if line["event"] == "legacy_component_mapping"]
    assert [line["ids_left"] for line in batch_lines] == [after is not None for _, after in batches]
    # An id opens its page, so no line gives one.
    assert not any(old_id in json.dumps(lines) for old_id in ("old_", "cmp_shown"))


def test_share_owners_come_from_a_file_or_an_object(monkeypatch, tmp_path):
    """The export links people to shares, so a refusal quotes no id of it."""
    gcs = FakeGCSClient()
    monkeypatch.setattr(gcs, "close", lambda: None, raising=False)
    held = gcs.bucket("working-bucket").objects
    held["parts/owners.json"] = b'{"share_a": "user-ana", "share_b": null}'
    held["torn.json"] = b'{"share_a": 7}'
    monkeypatch.setattr(conversation_export.storage, "Client", lambda: gcs)
    (tmp_path / "owners.json").write_bytes(held["parts/owners.json"])

    owners = {"share_a": "user-ana", "share_b": None}
    assert upkeep.share_owners("gs://working-bucket/parts/owners.json") == owners
    assert upkeep.share_owners(str(tmp_path / "owners.json")) == owners
    with pytest.raises(conversation_export.ExportRefused):
        upkeep.share_owners("gs://working-bucket/absent.json")
    with pytest.raises(JobRefusal) as refused:
        upkeep.share_owners("gs://working-bucket/torn.json")
    assert "share_a" not in str(refused.value)


def test_a_followed_dataset_is_named_by_its_v1_frame(tmp_path):
    named = tmp_path / "follow.json"
    named.write_text('{"ops_1/ocv_2": "spec_3"}')
    assert upkeep._followed(str(named)) == {("ops_1", "ocv_2"): "spec_3"}
    named.write_text('{"ops_1": "spec_3"}')
    with pytest.raises(JobRefusal):
        upkeep._followed(str(named))
