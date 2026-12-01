"""`scripts/measure_fold_rss.py` measures two folds alone and together and prints one JSON line,
each fold's grant beside its peak and the pair's summed grant beside their joint peak."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "measure_fold_rss.py"


@pytest.mark.slow(
    reason="three fresh interpreters each import the Datasets API and fold a 20,000-row frame"
)
def test_the_fold_measurement_reports_each_fold_and_the_pair() -> None:
    completed = subprocess.run(
        [sys.executable, str(_SCRIPT), "--rows", "20000", "--rows", "10000"],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr[-4000:]
    lines = completed.stdout.strip().splitlines()
    assert len(lines) == 1
    result = json.loads(lines[0])
    folds, pair = result["folds"], result["pair"]
    assert [fold["rows"] for fold in folds] == [20_000, 10_000]
    assert folds[0]["grant_bytes"] > folds[1]["grant_bytes"] > 0
    assert all(fold["peak_above_idle_bytes"] > 0 for fold in folds)
    assert pair["rows"] == 30_000
    assert pair["grant_bytes"] == sum(fold["grant_bytes"] for fold in folds)
    assert pair["peak_above_idle_bytes"] > max(fold["peak_above_idle_bytes"] for fold in folds)


@pytest.mark.slow(reason="two fresh interpreters each import the Datasets API and fold a frame")
def test_the_fold_measurement_folds_to_the_groups_asked() -> None:
    """With `--groups`, the render writes the groups asked, here 101 for 100 asked of 20,001
    rows, whose remainder takes a group of its own, and `--alone` measures no pair."""
    completed = subprocess.run(
        [sys.executable, str(_SCRIPT), "--rows", "20001", "--groups", "100", "--alone"],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr[-4000:]
    result = json.loads(completed.stdout.strip().splitlines()[-1])
    [fold] = result["folds"]
    assert (fold["rows"], fold["groups"]) == (20_001, 101)
    assert fold["peak_above_idle_bytes"] > 0
    assert result["pair"] is None
