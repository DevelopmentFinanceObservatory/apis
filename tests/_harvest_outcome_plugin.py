"""Writes pytest outcome details for the LLM fixture harvest, which refuses an empty exception type
(a collection failure or crashed worker) and a run that reported fewer tests than it collected.

Under xdist each worker attaches its failure record to the report and only the controller writes the
summary. Each worker logs to a separate file, so appends never interleave.

Pytest imports this `-p` plugin before `tests/conftest.py` sets the offline `SEARCH_GRAPH_BASE`, so
it sits outside `tests.fixtures` and imports no engine code.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

from tests.llm_miss_guard import HARVEST_MISS_PATH_ENV

OUTCOME_PATH_ENV = "SEARCH_LLM_HARVEST_OUTCOME_PATH"
SCHEMA_VERSION = 4
"""Change it when summary fields or phases change."""

_COUNT_KEYS = ("passed", "failed", "errored", "teardown_errored")


def worker_harvest_path(harvest_path: Path, worker: str) -> Path:
    return harvest_path.with_name(f"{harvest_path.name}.{worker}")


def worker_harvest_paths(harvest_path: Path) -> list[Path]:
    pattern = re.compile(rf"{re.escape(harvest_path.name)}\.gw\d+")
    return sorted(
        path
        for path in harvest_path.parent.glob(f"{harvest_path.name}.gw*")
        if pattern.fullmatch(path.name)
    )


def _harvest_file_size() -> int | None:
    path = os.environ.get(HARVEST_MISS_PATH_ENV)
    if not path:
        return None
    try:
        return Path(path).stat().st_size
    except OSError:
        return 0


def _misses_since(offset: int | None) -> int:
    path = os.environ.get(HARVEST_MISS_PATH_ENV)
    if offset is None or not path:
        return 0
    try:
        with open(path, "rb") as f:
            f.seek(offset)
            tail = f.read().decode("utf-8", errors="replace")
    except FileNotFoundError:
        # A worker's harvest file appears on its first logged call.
        return 0
    return sum(1 for line in tail.splitlines() if '"outcome": "miss"' in line)


def _unclassified_failure(nodeid: str, when: str) -> dict:
    return {
        "nodeid": nodeid,
        "when": when,
        "exception_type": "",
        "fixture_key": None,
        "misses_during": 0,
    }


class _Summary:
    def __init__(self, outcome_path: str) -> None:
        self._outcome_path = outcome_path
        self._counts = dict.fromkeys(_COUNT_KEYS, 0)
        self._failures: list[dict] = []
        self._reported: set[str] = set()

    def pytest_collectreport(self, report: pytest.CollectReport) -> None:
        if not report.failed:
            return
        self._counts["errored"] += 1
        self._failures.append(_unclassified_failure(report.nodeid, "collect"))

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        # xdist's report for a test whose worker crashed has phase "???".
        if report.when in ("call", "???") or (report.when == "setup" and not report.passed):
            self._reported.add(report.nodeid)
        if report.passed:
            if report.when == "call":
                self._counts["passed"] += 1
            return
        if not report.failed:
            # Skips and xfails do not count as failures.
            return
        if report.when == "teardown":
            self._counts["teardown_errored"] += 1
        else:
            self._counts["failed" if report.when == "call" else "errored"] += 1
        self._failures.append(
            getattr(report, "harvest_failure", None)
            or _unclassified_failure(report.nodeid, report.when)
        )

    def pytest_sessionfinish(self, session: pytest.Session) -> None:
        summary = {
            "schema_version": SCHEMA_VERSION,
            "counts": self._counts,
            "collected": session.testscollected,
            "reported": len(self._reported),
            "failures": self._failures,
        }
        Path(self._outcome_path).write_text(json.dumps(summary, indent=2) + "\n")


def pytest_configure(config: pytest.Config) -> None:
    if hasattr(config, "workerinput"):
        worker = os.environ.get("PYTEST_XDIST_WORKER")
        path = os.environ.get(HARVEST_MISS_PATH_ENV)
        if worker and path:
            os.environ[HARVEST_MISS_PATH_ENV] = str(worker_harvest_path(Path(path), worker))
        return
    outcome_path = os.environ.get(OUTCOME_PATH_ENV)
    if outcome_path:
        config.pluginmanager.register(_Summary(outcome_path), "harvest_outcome_summary")


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item: pytest.Item) -> None:
    item._harvest_offset = _harvest_file_size()


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[None]):
    report = yield
    if report.failed:
        excinfo = call.excinfo
        report.harvest_failure = {
            "nodeid": report.nodeid,
            "when": report.when,
            "exception_type": excinfo.type.__name__ if excinfo is not None else "",
            "fixture_key": getattr(excinfo.value, "fixture_key", None)
            if excinfo is not None
            else None,
            "misses_during": _misses_since(getattr(item, "_harvest_offset", None)),
        }
    return report
