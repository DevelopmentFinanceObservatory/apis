"""The exit rule of a one-shot maintenance run (`dfo_apis.maintenance.run_outcome.RunOutcome`)
and of the two commands that end with one, `admin migrate-pins` and `admin cited-frames-gate`,
judged from their results with no database."""

from __future__ import annotations

import json

import pytest

from dfo_apis.maintenance.cited_frames import (
    Action,
    BackfilledPair,
    CitedFrameBackfill,
    report_backfill,
)
from dfo_apis.maintenance.cited_gate import CitedGate, GateClass, Judged, report_gate
from dfo_apis.maintenance.pin_migration import Outcome, PinMigration, report_migration
from dfo_apis.maintenance.run_outcome import RunOutcome


def _lines(capsys: pytest.CaptureFixture[str]) -> list[dict[str, object]]:
    return [json.loads(line) for line in capsys.readouterr().out.splitlines()]


@pytest.mark.parametrize(
    ("left", "refusals", "accepted", "exit_code"),
    [
        ({}, (), frozenset(), 0),
        ({"gone": 2}, (), frozenset(), 0),
        ({"unmapped": 1}, (), frozenset(), 1),
        ({"unmapped": 1}, (), frozenset({"unmapped"}), 0),
        ({}, ("empty",), frozenset(), 1),
        ({}, ("empty",), frozenset({"empty"}), 0),
        ({"gone": 1, "unmapped": 1}, ("empty",), frozenset({"empty"}), 1),
    ],
    ids=[
        "nothing-left",
        "out-of-scope-left",
        "left-in-scope",
        "left-accepted",
        "refused",
        "refusal-accepted",
        "refusal-accepted-but-left-in-scope",
    ],
)
def test_a_run_exits_0_only_with_nothing_blocking_and_no_standing_refusal(
    left, refusals, accepted, exit_code
):
    found = 3 + sum(left.values())
    outcome = RunOutcome(
        task="t",
        found=found,
        completed=3,
        left=left,
        out_of_scope=frozenset({"gone"}),
        refusals=refusals,
        accepted=accepted,
    )

    assert outcome.exit_code == exit_code
    assert outcome.summary_fields()["exit_code"] == exit_code


def test_counts_that_do_not_add_up_are_refused():
    with pytest.raises(ValueError, match="found 3"):
        RunOutcome(task="t", found=3, completed=1, left={"a": 1})


def test_accepted_codes_and_standing_refusals_each_write_a_line(capsys):
    outcome = RunOutcome(
        task="t",
        found=2,
        completed=0,
        left={"unmapped": 2},
        refusals=("empty", "stale"),
        accepted=frozenset({"unmapped", "empty", "unused"}),
    )

    outcome.emit_shortfalls()

    assert [
        (line["event"], line["severity"], line["code"], line.get("covered"))
        for line in _lines(capsys)
    ] == [
        ("datasets_maintenance_shortfall_accepted", "WARNING", "empty", "refusal"),
        ("datasets_maintenance_shortfall_accepted", "WARNING", "unmapped", 2),
        ("datasets_maintenance_shortfall_accepted", "WARNING", "unused", 0),
        ("datasets_maintenance_refused", "ERROR", "stale", None),
    ]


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
        ({"dataset_unmapped": 2}, 0, ("dataset_unmapped",), 1, ["id_map_empty"]),
        ({"dataset_unmapped": 2}, 0, ("dataset_unmapped", "id_map_empty"), 0, []),
        ({}, 1, (), 1, ["no_pins"]),
        ({}, 1, ("no_pins",), 0, []),
        ({"migrated": 1, "keep_failed": 1}, 1, ("keep_failed",), 1, []),
    ],
    ids=[
        "out-of-scope-skips",
        "derived-rendering",
        "derived-frame",
        "derived-rendering-accepted",
        "empty-id-map",
        "unmapped-accepted-id-map-still-empty",
        "empty-id-map-accepted",
        "no-pins",
        "no-pins-accepted",
        "a-failure-cannot-be-accepted",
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
        "ERROR"
        if exit_code
        else "INFO"
        if summary["completed"] == summary["found"] and not accepted
        else "WARNING"
    )
    shortfall = [
        line["code"] for line in lines if line["event"] == "datasets_maintenance_shortfall_accepted"
    ]
    assert shortfall == sorted(set(accepted) - {"keep_failed"})


def _judged(gate_class: GateClass, n: int = 0) -> Judged:
    return Judged("spec_" + str(n) * 32, "cv_" + str(n) * 32, gate_class, "evidence")


@pytest.mark.parametrize(
    ("gate", "exit_code", "refused"),
    [
        (CitedGate(judged=[_judged(GateClass.KEPT), _judged(GateClass.HOLDER_GONE, 1)]), 0, []),
        (CitedGate(judged=[_judged(GateClass.UNRESOLVED)]), 1, []),
        (CitedGate(judged=[], refusals=("inventory_empty",)), 1, ["inventory_empty"]),
        (
            CitedGate(
                judged=[],
                refusals=("inventory_empty",),
                accepted_shortfalls=frozenset({"inventory_empty"}),
            ),
            0,
            [],
        ),
        (
            CitedGate(judged=[_judged(GateClass.DATASET_UNMAPPED)], refusals=("id_map_empty",)),
            1,
            ["id_map_empty"],
        ),
        (
            CitedGate(
                judged=[_judged(GateClass.UNRESOLVED)],
                refusals=("inventory_empty",),
                accepted_shortfalls=frozenset({"inventory_empty", "unresolved"}),
            ),
            1,
            [],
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
                judged=[_judged(GateClass.DATASET_UNMAPPED)],
                accepted_shortfalls=frozenset({"dataset_unmapped"}),
            ),
            0,
            [],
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
        "empty-inventory-accepted",
        "empty-id-map",
        "a-failing-class-cannot-be-accepted-as-a-shortfall",
        "unmatched-accept",
        "unmapped-dataset",
        "unmapped-dataset-accepted",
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
    assert summary["severity"] == ("ERROR" if exit_code else "INFO")


@pytest.mark.parametrize(
    ("pairs", "refusals", "exit_code"),
    [
        ([(GateClass.KEPT, Action.KEPT)], (), 0),
        ([(GateClass.KEPT, Action.ERROR)], (), 1),
        ([(GateClass.DATASET_UNMAPPED, Action.NONE)], (), 1),
        ([], ("inventory_empty",), 1),
        ([(GateClass.DATASET_UNMAPPED, Action.NONE)], ("id_map_empty",), 1),
    ],
    ids=["kept", "action-raised", "unmapped-dataset", "empty-inventory", "empty-id-map"],
)
def test_the_backfill_exits_by_the_gate_rule_and_fails_a_raised_action(
    capsys, pairs, refusals, exit_code
):
    backfill = CitedFrameBackfill(
        pairs=[BackfilledPair(_judged(gate_class), action, "") for gate_class, action in pairs],
        refusals=refusals,
    )

    assert (
        report_backfill(backfill, dry_run=False, ai_bucket="ai", conversation_export="e.jsonl")
        == exit_code
    )

    summary = _lines(capsys)[-1]
    assert summary["event"] == "datasets_cited_frames_backfilled"
    assert (summary["exit_code"], summary["refused"]) == (exit_code, list(refusals))
