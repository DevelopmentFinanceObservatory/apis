"""Check the eval-nightly run record steps without running an evaluation.

The nightly writes its run record under ``$RUNNER_TEMP/eval-records`` and uploads it
to the private eval runs bucket as the eval runs writer, whatever the run's exit
code. The upload step's shell runs here under bash, with ``uv`` stubbed; the upload itself
is ``dfo_apis.search.eval.record_upload``, tested in ``tests/apis/search/eval/test_record_upload.py``.

A scheduled run skips the eval when its fingerprint matches the last judged run's. The
decide step runs here under bash in a scratch git repository, with ``uv`` stubbed to print
the fingerprint readings.
"""

import json
import os
import re
import subprocess
import time
from pathlib import Path

import pytest
import yaml

_WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"
_WORKFLOW = yaml.safe_load((_WORKFLOWS / "eval-nightly.yml").read_text())
_SYNC_WORKFLOW = yaml.safe_load((_WORKFLOWS / "eval-sync.yml").read_text())
_STEPS = _WORKFLOW["jobs"]["nightly"]["steps"]
_RECORDS = '--records "$RUNNER_TEMP/eval-records"'


def _step(name: str) -> dict:
    """The nightly job's step whose name holds ``name``."""
    return next(step for step in _STEPS if name in step.get("name", ""))


def test_the_nightly_writes_its_record_and_names_its_langfuse_project():
    run = _step("Run the nightly eval")

    assert _RECORDS in run["run"]
    assert run["env"]["LANGFUSE_PROJECT_ID"] == "${{ vars.LANGFUSE_PROJECT_ID }}"


_NOT_SKIPPED = "steps.decide.outputs.skip != 'true'"
_ON_DEV = f"${{{{ !cancelled() && {_NOT_SKIPPED} && github.ref == 'refs/heads/dev' }}}}"


def test_the_record_is_uploaded_privately_as_the_writer_whatever_the_run_s_code():
    names = [step.get("name", "") for step in _STEPS]
    skip = _step("Skip the upload off dev")
    auth = _step("eval runs writer")
    upload = _step("Upload the run record")

    order = [names.index(step["name"]) for step in (skip, auth, upload)]
    assert order == sorted(order)
    assert order[0] == names.index("Run the nightly eval") + 1
    assert not any(
        "eval-records" in step.get("with", {}).get("path", "")
        for step in _STEPS
        if step.get("uses", "").startswith("actions/upload-artifact@")
    )
    # The writer's binding admits this workflow on dev alone.
    assert auth["if"] == upload["if"] == _ON_DEV
    assert skip["if"] == (
        f"${{{{ !cancelled() && {_NOT_SKIPPED} && github.ref != 'refs/heads/dev' }}}}"
    )
    assert auth["uses"].startswith("google-github-actions/auth@")
    assert auth["with"] == {
        "workload_identity_provider": "${{ secrets.EVAL_WIF_PROVIDER }}",
        "service_account": "${{ secrets.EVAL_RUNS_WRITER_SA }}",
    }
    assert upload["env"]["BUCKET"] == "${{ vars.EVAL_RUNS_BUCKET }}"


def test_the_corpus_sync_needs_no_google_cloud_credentials():
    job = _SYNC_WORKFLOW["jobs"]["sync"]

    assert "id-token" not in job["permissions"]
    assert not [step for step in job["steps"] if "auth" in step.get("uses", "")]


def _upload(tmp_path: Path, run_ids: list[str]) -> tuple[subprocess.CompletedProcess, list[str]]:
    """Run the upload step on a records root holding ``run_ids``; return the result and
    each ``uv`` call's arguments."""
    runner_temp = tmp_path / "runner"
    for run_id in run_ids:
        run_dir = runner_temp / "eval-records" / "apis-search" / run_id
        run_dir.mkdir(parents=True)
        (run_dir / "results.jsonl").write_text("{}\n")
        (run_dir / "manifest.json").write_text("{}\n")
    runner_temp.mkdir(exist_ok=True)
    calls = tmp_path / "calls"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    uv = bin_dir / "uv"
    uv.write_text(f'#!/bin/sh\necho "$*" >> "{calls}"\n')
    uv.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "RUNNER_TEMP": str(runner_temp),
        "BUCKET": "eval-runs",
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md"),
    }
    done = subprocess.run(
        ["bash", "-c", _step("Upload the run record")["run"]],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return done, calls.read_text().splitlines() if calls.exists() else []


def test_the_upload_hands_the_records_root_to_the_create_only_uploader(tmp_path):
    done, calls = _upload(tmp_path, ["nightly-20261125T041700Z"])
    root = tmp_path / "runner" / "eval-records"

    assert done.returncode == 0, done.stderr
    assert calls == [f"run python -m dfo_apis.search.eval.record_upload --bucket eval-runs {root}"]
    summary = (tmp_path / "summary.md").read_text()
    assert "gs://eval-runs/apis-search/nightly-20261125T041700Z/" in summary
    assert "gcloud" not in _step("Upload the run record")["run"]


def test_the_upload_skips_with_a_notice_when_no_record_was_written(tmp_path):
    done, calls = _upload(tmp_path, [])

    assert done.returncode == 0, done.stderr
    assert calls == []
    assert "::notice::The nightly wrote no run record" in done.stdout


def test_the_nightly_and_the_corpus_sync_never_run_at_once():
    """Both write the Langfuse datasets, and a sync during the nightly would change the
    item inputs its push checks."""
    assert _WORKFLOW["concurrency"] == _SYNC_WORKFLOW["concurrency"]
    assert _WORKFLOW["concurrency"]["cancel-in-progress"] is False
    # Without a queue a group keeps one pending run, and a newer one cancels it.
    assert _WORKFLOW["concurrency"]["queue"] == "max"


_DAY = 86400
_RELEASE = "release-1"
_CATALOGUE = "build-1"


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout.strip()


def _commit(repo: Path, path: str) -> str:
    """Commit a change to ``path`` in ``repo``; return the commit."""
    file = repo / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(f"{file.read_text() if file.exists() else ''}x\n")
    _git(repo, "add", path)
    _git(repo, "commit", "-q", "-m", path)
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path) -> Path:
    """A repository whose first commit is the one the last judged run saw."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "dev")
    _commit(repo, "src/app.py")
    return repo


def _decide(
    tmp_path: Path,
    repo: Path,
    *,
    event: str = "schedule",
    deployed: str | None = None,
    release: str = _RELEASE,
    saved_days_ago: float = 1,
    previous: bool = True,
) -> tuple[subprocess.CompletedProcess, dict[str, str]]:
    """Run the decide step at ``repo``'s HEAD against a fingerprint the last judged run
    saved at its first commit; return the result and the step's outputs."""
    first = _git(repo, "rev-list", "--max-parents=0", "HEAD")
    head = _git(repo, "rev-parse", "HEAD")
    runner_temp = tmp_path / "runner"
    runner_temp.mkdir()
    if previous:
        (runner_temp / "nightly-fingerprint.json").write_text(
            json.dumps(
                {
                    "deployed": first,
                    "release": _RELEASE,
                    "catalogue": _CATALOGUE,
                    "eval": first,
                    "saved_at": int(time.time() - saved_days_ago * _DAY),
                    "run": "https://github.com/o/r/actions/runs/1",
                }
            )
        )
    readings = {"deployed": deployed or head, "release": release, "catalogue": _CATALOGUE}
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "uv").write_text(f"#!/bin/sh\necho '{json.dumps(readings)}'\n")
    (bin_dir / "uv").chmod(0o755)
    output = tmp_path / "output"
    env = {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "RUNNER_TEMP": str(runner_temp),
        "GITHUB_OUTPUT": str(output),
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md"),
        "SEARCH_API_URL": "https://apis.invalid",
        "EVENT": event,
        "EVAL_COMMIT": head,
        "RUN_URL": "https://github.com/o/r/actions/runs/2",
        "GIT_TERMINAL_PROMPT": "0",
    }
    done = subprocess.run(
        ["bash", "-c", _step("anything changed")["run"]],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    outputs = dict(line.split("=", 1) for line in output.read_text().splitlines())
    return done, outputs


def test_a_scheduled_run_skips_when_nothing_it_reads_has_changed(tmp_path, repo):
    _commit(repo, "docs/notes.md")

    _, outputs = _decide(tmp_path, repo)

    assert outputs == {"written": "true", "skip": "true"}
    summary = (tmp_path / "summary.md").read_text()
    assert "https://github.com/o/r/actions/runs/1" in summary
    saved = json.loads((tmp_path / "runner" / "nightly-fingerprint.json").read_text())
    assert saved["run"] == "https://github.com/o/r/actions/runs/2"
    assert saved["eval"] == _git(repo, "rev-parse", "HEAD")


@pytest.mark.parametrize(
    ("change", "kwargs"),
    [
        ("docs/notes.md", {"event": "workflow_dispatch"}),
        ("docs/notes.md", {"release": "release-2"}),
        ("docs/notes.md", {"saved_days_ago": 7}),
        ("docs/notes.md", {"previous": False}),
        ("src/app.py", {}),
        ("Dockerfile", {}),
        ("docs/notes.md", {"deployed": "0" * 40}),
    ],
    ids=[
        "dispatch",
        "new release",
        "7 days old",
        "no fingerprint",
        "eval-relevant change",
        "image change",
        "deployed commit not in history",
    ],
)
def test_the_nightly_runs_when_anything_it_reads_may_have_changed(tmp_path, repo, change, kwargs):
    _commit(repo, change)

    done, outputs = _decide(tmp_path, repo, **kwargs)

    assert outputs == {"written": "true", "skip": "false"}, done.stdout
    assert not (tmp_path / "summary.md").exists()


def test_a_reading_the_script_cannot_take_runs_the_eval_and_saves_nothing(tmp_path, repo):
    _, outputs = _decide(tmp_path, repo, release="")

    assert outputs == {"written": "true", "skip": "false"}

    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "bin").mkdir()
    step = _step("anything changed")
    runner_temp = bad / "runner"
    runner_temp.mkdir()
    (bad / "bin" / "uv").write_text("#!/bin/sh\nexit 1\n")
    (bad / "bin" / "uv").chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{bad / 'bin'}{os.pathsep}{os.environ['PATH']}",
        "RUNNER_TEMP": str(runner_temp),
        "GITHUB_OUTPUT": str(bad / "output"),
        "GITHUB_STEP_SUMMARY": str(bad / "summary.md"),
        "SEARCH_API_URL": "https://apis.invalid",
        "EVENT": "schedule",
        "EVAL_COMMIT": "abc",
        "RUN_URL": "https://github.com/o/r/actions/runs/2",
    }
    done = subprocess.run(
        ["bash", "-c", step["run"]], cwd=repo, env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    assert (bad / "output").read_text() == "skip=false\n"
    assert not (runner_temp / "nightly-fingerprint.json").exists()


def test_every_eval_step_waits_on_the_decision_and_the_trend_keeps_first_attempts():
    names = [step.get("name", "") for step in _STEPS]
    decide = _step("anything changed")
    restore = _step("Restore the last judged fingerprint")

    assert decide["id"] == "decide" and decide["continue-on-error"] is True
    assert names.index(restore["name"]) + 1 == names.index(decide["name"])
    assert names.index(decide["name"]) < names.index("Run the nightly eval")
    assert restore["if"] == "${{ github.event_name == 'schedule' }}"
    assert restore["with"]["restore-keys"] == "nightly-fingerprint-v1-"
    assert _step("Run the nightly eval")["if"] == f"${{{{ {_NOT_SKIPPED} }}}}"
    later = _STEPS[names.index("Run the nightly eval") + 1 :]
    for step in later:
        if "fingerprint" in step["name"] or "Save recent" in step["name"]:
            continue
        assert _NOT_SKIPPED in step["if"], step["name"]
    for name in ("Restore recent nightly verdicts", "Compare nightly pass rates"):
        assert "github.run_attempt == 1" in _step(name)["if"]


def test_only_a_judged_run_on_dev_saves_its_fingerprint():
    save = _step("Save the fingerprint")
    run = _step("Run the nightly eval")

    assert run["id"] == "eval"
    assert 'echo "code=$rc" >> "$GITHUB_OUTPUT"' in run["run"]
    assert save["if"] == (
        "${{ !cancelled() && github.ref == 'refs/heads/dev' && "
        "steps.decide.outputs.written == 'true' && "
        "(steps.eval.outputs.code == '0' || steps.eval.outputs.code == '1') }}"
    )
    assert save["uses"].startswith("actions/cache/save@")
    assert save["with"]["path"] == _step("Restore the last judged fingerprint")["with"]["path"]
    assert save["with"]["key"].startswith("nightly-fingerprint-v1-${{ github.run_id }}")


def test_the_skip_counts_every_path_the_gate_counts():
    gate = yaml.safe_load((_WORKFLOWS / "eval-gate.yml").read_text())
    gate_filter = next(s for s in gate["jobs"]["changes"]["steps"] if s.get("id") == "filter")
    pattern = re.compile(r"pattern='\^\((.*)\)'")
    gate_paths = set(pattern.search(gate_filter["run"])[1].split("|"))
    nightly_paths = set(pattern.search(_step("anything changed")["run"])[1].split("|"))

    assert gate_paths <= nightly_paths
    assert nightly_paths - gate_paths == {"Dockerfile$"}
