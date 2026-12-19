"""The exit rule of a one-shot maintenance run (`dfo_apis.maintenance.run_outcome.RunOutcome`),
the list of codes `--accept-shortfall` takes, and the commands that end with one,
`admin migrate-pins`, `admin backfill-cited-frames` and `admin cited-frames-gate`, judged from
their results with no database."""

from __future__ import annotations

import json

import pytest

from dfo_apis.maintenance import cli, pin_migration
from dfo_apis.maintenance.cited_frames import (
    Action,
    BackfilledPair,
    CitedFrameBackfill,
    backfill_cited_frames,
    report_backfill,
)
from dfo_apis.maintenance.cited_gate import (
    CitedGate,
    GateClass,
    Judged,
    cited_frames_gate,
    report_gate,
)
from dfo_apis.maintenance.pin_migration import Outcome, PinMigration, report_migration
from dfo_apis.maintenance.run_outcome import RunOutcome


def _lines(capsys: pytest.CaptureFixture[str]) -> list[dict[str, object]]:
    return [json.loads(line) for line in capsys.readouterr().out.splitlines()]


_OFF_THE_LIST = (
    "objects_missing",
    "rows_unproven",
    "no_manifest_facts",
    "frame1_only",
    "inventory_empty",
    "id_map_empty",
    "no_pins",
)
"""Codes no `--accept-shortfall` takes: the classes of lost or unverifiable data and every
refusal."""


@pytest.mark.parametrize(
    ("completed", "left", "refusals", "accepted", "exit_code", "refused"),
    [
        (3, {}, (), frozenset(), 0, []),
        (3, {"revoked": 2}, (), frozenset(), 0, []),
        (3, {"dataset_unmapped": 1}, (), frozenset(), 1, []),
        (3, {"dataset_unmapped": 1}, (), frozenset({"dataset_unmapped"}), 0, []),
        (3, {}, ("inventory_empty",), frozenset(), 1, ["inventory_empty"]),
        (0, {"dataset_unmapped": 2}, (), frozenset({"dataset_unmapped"}), 1, ["nothing_proven"]),
        (0, {"revoked": 2}, (), frozenset({"dataset_unmapped"}), 0, []),
        (0, {"derived_frame": 2}, (), frozenset({"derived_frame"}), 0, []),
    ],
    ids=[
        "nothing-left",
        "out-of-scope-left",
        "left-in-scope",
        "left-accepted",
        "refused",
        "accepted-with-nothing-completed",
        "accepted-code-covering-nothing",
        "accepted-code-out-of-scope",
    ],
)
def test_a_run_exits_0_only_with_nothing_blocking_and_no_refusal(
    completed, left, refusals, accepted, exit_code, refused
):
    outcome = RunOutcome(
        task="t",
        found=completed + sum(left.values()),
        completed=completed,
        left=left,
        out_of_scope=frozenset({"revoked", "derived_frame"}),
        refusals=refusals,
        accepted=accepted,
    )

    assert (outcome.exit_code, list(outcome.refused)) == (exit_code, refused)
    assert outcome.summary_fields()["exit_code"] == exit_code
    if "derived_frame" in accepted:
        assert (outcome.covered, outcome.summary_fields()["shortfall_accepted"]) == (
            0,
            {"derived_frame": 0},
        )


def test_counts_that_do_not_add_up_are_refused():
    with pytest.raises(ValueError, match="found 3"):
        RunOutcome(task="t", found=3, completed=1, left={"a": 1})


@pytest.mark.parametrize("code", _OFF_THE_LIST)
def test_a_run_refuses_to_accept_a_code_off_the_shared_list(code):
    with pytest.raises(ValueError, match=code):
        RunOutcome(task="t", found=1, completed=0, left={code: 1}, accepted=frozenset({code}))


def test_accepted_codes_and_refusals_each_write_a_line(capsys):
    outcome = RunOutcome(
        task="t",
        found=3,
        completed=1,
        left={"dataset_unmapped": 2},
        refusals=("inventory_empty", "accept_unmatched"),
        accepted=frozenset({"dataset_unmapped", "derived_frame"}),
    )

    outcome.emit_shortfalls()

    assert [
        (line["event"], line["severity"], line["code"], line.get("covered"))
        for line in _lines(capsys)
    ] == [
        ("datasets_maintenance_shortfall_accepted", "WARNING", "dataset_unmapped", 2),
        ("datasets_maintenance_shortfall_accepted", "WARNING", "derived_frame", 0),
        ("datasets_maintenance_refused", "ERROR", "inventory_empty", None),
        ("datasets_maintenance_refused", "ERROR", "accept_unmatched", None),
    ]


_COMMANDS = {
    "migrate-pins": ["admin", "migrate-pins"],
    "backfill-cited-frames": [
        "admin",
        "backfill-cited-frames",
        "--ai-bucket",
        "ai",
        "--conversation-export",
        "e.jsonl",
        "--sha256",
        "0" * 64,
    ],
    "cited-frames-gate": [
        "admin",
        "cited-frames-gate",
        "--ai-bucket",
        "ai",
        "--conversation-export",
        "e.jsonl",
        "--sha256",
        "0" * 64,
    ],
}


@pytest.mark.parametrize("code", _OFF_THE_LIST)
@pytest.mark.parametrize("command", sorted(_COMMANDS))
def test_no_command_takes_a_code_off_the_shared_list(capsys, command, code):
    """argparse refuses the flag before the command runs."""
    with pytest.raises(SystemExit) as exited:
        cli.main([*_COMMANDS[command], "--accept-shortfall", code])

    assert exited.value.code == 2
    assert "--accept-shortfall" in capsys.readouterr().err


@pytest.mark.parametrize("code", _OFF_THE_LIST)
@pytest.mark.parametrize("entry", ["migrate-pins", "backfill-cited-frames", "cited-frames-gate"])
def test_no_entry_point_takes_a_code_off_the_shared_list(entry, code):
    """Each command's function refuses the code before it reads anything: the stores and
    buckets passed are `None`."""
    calls = {
        "migrate-pins": lambda: report_migration(
            _migration(migrated=1), dry_run=False, accepted=(code,)
        ),
        "backfill-cited-frames": lambda: backfill_cited_frames(
            None,
            snapshots=None,
            pinned=None,
            ai_frames=None,
            copies=None,
            working=None,
            working_writes=None,
            missing_components=None,
            accept_shortfalls=(code,),
        ),
        "cited-frames-gate": lambda: cited_frames_gate(
            None,
            snapshots=None,
            pinned=None,
            working=None,
            ai_frames=None,
            missing_components=None,
            references=(),
            export=None,
            accept_shortfalls=(code,),
        ),
    }
    with pytest.raises(ValueError, match=code):
        calls[entry]()


@pytest.mark.parametrize("code", _OFF_THE_LIST)
def test_migrate_pins_refuses_a_code_off_the_shared_list_before_it_opens_a_store(
    monkeypatch, capsys, code
):
    def no_store():
        raise AssertionError("the run opened the store")

    monkeypatch.setattr(pin_migration, "MaintenanceSettings", lambda: object())
    monkeypatch.setattr(pin_migration, "mint_version", lambda: 2)
    monkeypatch.setattr(pin_migration, "shared_pool", no_store)

    assert pin_migration.migrate_pins_command(dry_run=True, accept_shortfalls=(code,)) == 1

    [failed] = _lines(capsys)
    assert (failed["event"], failed["task"]) == ("datasets_maintenance_failed", "migrate-pins")
    assert code in failed["error"]


def _migration(**counts: int) -> PinMigration:
    migration = PinMigration(spec_v1_mappings=1)
    for outcome, count in counts.items():
        migration.outcomes[Outcome(outcome)] = count
    return migration


@pytest.mark.parametrize(
    ("counts", "mappings", "accepted", "exit_code", "refused"),
    [
        ({"migrated": 2, "revoked": 1, "withdrawn": 1, "holder_gone": 1}, 1, (), 0, []),
        ({"migrated": 1, "derived_rendering": 1}, 1, (), 1, []),
        ({"migrated": 1, "derived_frame": 1}, 1, (), 1, []),
        ({"migrated": 1, "derived_rendering": 1}, 1, ("derived_rendering",), 0, []),
        ({"dataset_unmapped": 2}, 0, (), 1, ["id_map_empty"]),
        (
            {"dataset_unmapped": 2},
            0,
            ("dataset_unmapped",),
            1,
            ["id_map_empty", "nothing_proven"],
        ),
        ({}, 1, (), 1, ["no_pins"]),
        ({"derived_rendering": 1}, 1, ("derived_rendering",), 1, ["nothing_proven"]),
        ({"migrated": 1, "keep_failed": 1}, 1, (), 1, []),
    ],
    ids=[
        "out-of-scope-skips",
        "derived-rendering",
        "derived-frame",
        "derived-rendering-accepted",
        "empty-id-map",
        "unmapped-accepted-id-map-still-empty",
        "no-pins",
        "accepted-with-nothing-migrated",
        "a-failure",
    ],
)
def test_migrate_pins_exits_1_while_a_pin_has_no_v2_home_or_a_baseline_is_missing(
    capsys, counts, mappings, accepted, exit_code, refused
):
    migration = _migration(**counts)
    migration.spec_v1_mappings = mappings

    assert report_migration(migration, dry_run=False, accepted=accepted) == exit_code

    lines = _lines(capsys)
    summary = lines[-1]
    assert summary["event"] == "datasets_pins_migrated"
    assert (summary["exit_code"], summary["refused"]) == (exit_code, refused)
    assert summary["found"] == sum(counts.values())
    assert summary["severity"] == (
        "ERROR" if exit_code else "INFO" if summary["completed"] == summary["found"] else "WARNING"
    )
    shortfall = [
        line["code"] for line in lines if line["event"] == "datasets_maintenance_shortfall_accepted"
    ]
    assert shortfall == sorted(accepted)


def _judged(gate_class: GateClass, n: int = 0) -> Judged:
    return Judged("spec_" + str(n) * 32, "cv_" + str(n) * 32, gate_class, "evidence")


@pytest.mark.parametrize(
    ("gate", "exit_code", "refused"),
    [
        (CitedGate(judged=[_judged(GateClass.KEPT), _judged(GateClass.HOLDER_GONE, 1)]), 0, []),
        (CitedGate(judged=[_judged(GateClass.UNRESOLVED)]), 1, []),
        (CitedGate(judged=[], refusals=("inventory_empty",)), 1, ["inventory_empty"]),
        (
            CitedGate(judged=[_judged(GateClass.DATASET_UNMAPPED)], refusals=("id_map_empty",)),
            1,
            ["id_map_empty"],
        ),
        (
            CitedGate(
                judged=[_judged(GateClass.KEPT)],
                accepts={("spec_" + "7" * 32, "cv_" + "7" * 32): "stale"},
            ),
            1,
            ["accept_unmatched"],
        ),
        (CitedGate(judged=[_judged(GateClass.DATASET_UNMAPPED)]), 1, []),
        (
            CitedGate(
                judged=[_judged(GateClass.KEPT), _judged(GateClass.DATASET_UNMAPPED, 1)],
                accepted_shortfalls=frozenset({"dataset_unmapped"}),
            ),
            0,
            [],
        ),
        (
            CitedGate(
                judged=[_judged(GateClass.DATASET_UNMAPPED)],
                accepted_shortfalls=frozenset({"dataset_unmapped"}),
            ),
            1,
            ["nothing_proven"],
        ),
        (CitedGate(judged=[_judged(GateClass.ROWS_UNPROVEN)]), 1, []),
        (
            CitedGate(
                judged=[_judged(GateClass.V2_EXPIRED)],
                accepts={("spec_" + "0" * 32, "cv_" + "0" * 32): "route 8 builds it again"},
            ),
            0,
            [],
        ),
    ],
    ids=[
        "kept-and-excluded",
        "failing-pair",
        "empty-inventory",
        "empty-id-map",
        "unmatched-accept",
        "unmapped-dataset",
        "unmapped-dataset-accepted",
        "unmapped-dataset-accepted-with-nothing-kept",
        "rows-unproven",
        "accepted-v2-expired",
    ],
)
def test_the_gate_refuses_a_missing_baseline_and_passes_only_with_nothing_blocking(
    capsys, gate, exit_code, refused
):
    assert gate.passes is (exit_code == 0)

    assert report_gate(gate, conversation_export="export.jsonl") == exit_code

    summary = _lines(capsys)[-1]
    assert summary["event"] == "datasets_cited_frames_gate"
    assert (summary["exit_code"], summary["refused"]) == (exit_code, refused)
    covered = summary["shortfall_accepted"]
    assert summary["severity"] == ("ERROR" if exit_code else "WARNING" if covered else "INFO")
    if covered and not exit_code:
        assert covered == {"dataset_unmapped": 1}


@pytest.mark.parametrize(
    ("pairs", "refusals", "accepted", "exit_code", "severity"),
    [
        ([(GateClass.KEPT, Action.KEPT)], (), (), 0, "INFO"),
        ([(GateClass.KEPT, Action.ERROR)], (), (), 1, "ERROR"),
        ([(GateClass.DATASET_UNMAPPED, Action.NONE)], (), (), 1, "ERROR"),
        (
            [(GateClass.KEPT, Action.KEPT), (GateClass.DATASET_UNMAPPED, Action.NONE)],
            (),
            ("dataset_unmapped",),
            0,
            "WARNING",
        ),
        ([], ("inventory_empty",), (), 1, "ERROR"),
        ([(GateClass.DATASET_UNMAPPED, Action.NONE)], ("id_map_empty",), (), 1, "ERROR"),
    ],
    ids=[
        "kept",
        "action-raised",
        "unmapped-dataset",
        "unmapped-dataset-accepted",
        "empty-inventory",
        "empty-id-map",
    ],
)
def test_the_backfill_exits_by_the_gate_rule_and_fails_a_raised_action(
    capsys, pairs, refusals, accepted, exit_code, severity
):
    backfill = CitedFrameBackfill(
        pairs=[
            BackfilledPair(_judged(gate_class, n), action, "")
            for n, (gate_class, action) in enumerate(pairs)
        ],
        refusals=refusals,
        accepted_shortfalls=frozenset(accepted),
    )

    assert (
        report_backfill(backfill, dry_run=False, ai_bucket="ai", conversation_export="e.jsonl")
        == exit_code
    )

    summary = _lines(capsys)[-1]
    assert summary["event"] == "datasets_cited_frames_backfilled"
    assert (summary["exit_code"], summary["refused"], summary["severity"]) == (
        exit_code,
        list(refusals),
        severity,
    )
