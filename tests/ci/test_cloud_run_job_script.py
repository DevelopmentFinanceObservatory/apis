"""Run cloud_run_job.sh against a gcloud whose execution is given by environment variables."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / ".github" / "scripts" / "cloud_run_job.sh"

# `DESCRIBED` holds what each describe prints, one line a read, the last one repeating.
# `fail` is a read that fails.
_GCLOUD = """#!/bin/bash
echo "$*" >> "$GCLOUD_LOG"
case "$*" in
  *"jobs execute"*) echo "$STARTED"; exit "$START_STATUS" ;;
  *"executions describe"*)
    n=$(grep -c "executions describe" "$GCLOUD_LOG")
    line=$(printf '%s\\n' "$DESCRIBED" | sed -n "${n}p")
    [ -n "$line" ] || line=$(printf '%s\\n' "$DESCRIBED" | tail -1)
    [ "$line" != fail ] || exit 1
    echo "$line" ;;
  *"tasks list"*) echo "$CODE" ;;
esac
"""
_DONE = "2026-01-01T00:00:00Z"


def _run(tmp_path: Path, *args: str, **env: str) -> tuple[subprocess.CompletedProcess, list[str]]:
    gcloud = tmp_path / "gcloud"
    gcloud.write_text(_GCLOUD)
    gcloud.chmod(0o755)
    log = tmp_path / "gcloud.log"
    log.touch()
    ran = subprocess.run(
        ["bash", str(_SCRIPT), *args],
        env={
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "GCLOUD_LOG": str(log),
            "REGION": "r",
            "PROJECT_ID": "p",
            "POLL_SECONDS": "0",
            "START_STATUS": "0",
            **env,
        },
        capture_output=True,
        text=True,
        check=False,
    )
    return ran, log.read_text().splitlines()


@pytest.mark.parametrize(
    ("described", "code", "printed"),
    [
        (f"{_DONE},1", "", "0"),
        *((f"{_DONE},", code, code) for code in ("1", "3", "4", "5")),
        (f",\nfail\n,1\n{_DONE},1", "", "0"),
        (f"{_DONE},", "", None),
        (f"{_DONE},", "0", None),
    ],
    ids=["success", "1", "3", "4", "5", "polls", "no-exit-code", "failed-with-code-0"],
)
def test_wait_prints_the_tasks_exit_code_or_fails(
    tmp_path: Path, described: str, code: str, printed: str | None
):
    """A failed execution never prints 0, and one without a readable code prints nothing."""
    ran, _ = _run(tmp_path, "wait", "exec-1", DESCRIBED=described, CODE=code)

    assert (ran.returncode == 0) is (printed is not None), ran.stderr
    assert ran.stdout.strip() == (printed or "")


def test_wait_fails_on_an_empty_name_without_a_read(tmp_path: Path):
    ran, calls = _run(tmp_path, "wait", "")

    assert ran.returncode == 1
    assert ran.stdout == ""
    assert calls == []


@pytest.mark.parametrize("described", [",", "fail"], ids=["running", "unreadable"])
def test_wait_fails_when_the_execution_does_not_finish(tmp_path: Path, described: str):
    ran, calls = _run(tmp_path, "wait", "exec-1", DESCRIBED=described, WAIT_SECONDS="0")

    assert ran.returncode == 1
    assert ran.stdout == ""
    assert not any("tasks list" in call for call in calls)


@pytest.mark.parametrize(
    ("name", "status", "exit_code"),
    [("exec-1", "0", 0), ("", "0", 1), ("exec-1", "1", 1)],
    ids=["started", "no-name", "refused"],
)
def test_start_prints_the_execution_or_fails(
    tmp_path: Path, name: str, status: str, exit_code: int
):
    ran, calls = _run(tmp_path, "start", "job", "-m,a.b", STARTED=name, START_STATUS=status)

    assert ran.returncode == exit_code
    assert ran.stdout.strip() == (name if exit_code == 0 else "")
    assert "--async" in calls[0]
    assert "--args=-m,a.b" in calls[0]


def test_start_without_args_keeps_the_jobs_own(tmp_path: Path):
    _, calls = _run(tmp_path, "start", "job", STARTED="exec-1")

    assert "--args" not in calls[0]
