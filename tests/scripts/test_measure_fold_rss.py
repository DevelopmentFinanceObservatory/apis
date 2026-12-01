"""`scripts/measure_fold_rss.py` measures two folds alone and together and prints one JSON line,
each fold's grant beside its peak and the pair's summed grant beside their joint peak, and each
frame of `--path python` sends the fold to the row fold by the cause its `--fallback` names."""

from __future__ import annotations

import contextvars
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "measure_fold_rss.py"


def _script(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """The script as a module, registered for the test alone, as its dataclasses need."""
    spec = importlib.util.spec_from_file_location("measure_fold_rss", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("fallback", [None, "facet", "absent", "order", "nulls"])
def test_each_measured_frame_takes_the_fold_its_path_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fallback: str | None
) -> None:
    """A frame of the Arrow path folds without the row fold, and each fallback's frame sends
    its fold to the row fold and ends as that cause does: the measurement refuses a frame
    whose fold takes another path (`_fold`), so a figure always stands for its path."""
    script = _script(monkeypatch)
    shape = script.frame_shape(400, groups=None, fallback=fallback)
    path = tmp_path / "frame.parquet"
    path.write_bytes(script.build_frame_bytes(shape))
    warm_up = script.frame_shape(200, groups=None)
    warm_up_path = tmp_path / "warm-up.parquet"
    warm_up_path.write_bytes(script.build_frame_bytes(warm_up))

    # The measurement binds a graph release, which stays in its own context.
    measured = contextvars.copy_context().run(
        script._measure_child, [(shape, path)], (warm_up, warm_up_path)
    )

    assert measured["grants"][0] > 0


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
