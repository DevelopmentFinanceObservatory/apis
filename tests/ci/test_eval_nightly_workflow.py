"""Check the eval-nightly run record steps without running an evaluation.

The nightly writes its run record under ``$RUNNER_TEMP/eval-records`` and uploads it
to the private eval runs bucket as the eval runs writer, whatever the run's exit
code. The upload step's shell runs here under bash, with ``uv`` stubbed; the upload itself
is ``search.eval.record_upload``, tested in ``tests/eval/test_record_upload.py``.
"""

import os
import subprocess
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


def test_the_run_authenticates_as_the_nightly_account_on_dev_and_the_reader_elsewhere():
    """Only the nightly account, which admits this workflow on dev alone, is on the
    service's skip_cache allowlist; any apis workflow can impersonate the eval reader."""
    names = [step.get("name", "") for step in _STEPS]
    nightly = _step("as the nightly account")
    reader = _step("as the eval reader")
    provider = "${{ secrets.EVAL_WIF_PROVIDER }}"

    assert nightly["if"] == "${{ github.ref == 'refs/heads/dev' }}"
    assert reader["if"] == "${{ github.ref != 'refs/heads/dev' }}"
    assert nightly["uses"] == reader["uses"]
    assert nightly["uses"].startswith("google-github-actions/auth@")
    assert nightly["with"] == {
        "workload_identity_provider": provider,
        "service_account": "${{ secrets.EVAL_NIGHTLY_SA }}",
    }
    assert reader["with"] == {
        "workload_identity_provider": provider,
        "service_account": "${{ secrets.EVAL_WIF_SA }}",
    }
    run = names.index("Run the nightly eval")
    assert {names.index(nightly["name"]), names.index(reader["name"])} == {run - 2, run - 1}


def test_the_nightly_account_secret_is_checked_before_it_is_used():
    """auth@v3 treats an empty service_account as direct workload identity federation and
    fails later with a 403, so an unset secret must fail on dev with its own message."""
    names = [step.get("name", "") for step in _STEPS]
    guard = _step("secret is set")
    nightly = _step("as the nightly account")

    assert names.index(guard["name"]) == names.index(nightly["name"]) - 1
    assert guard["if"] == nightly["if"] == "${{ github.ref == 'refs/heads/dev' }}"
    # The secret reaches the script through env, never interpolated into it.
    assert guard["env"] == {"EVAL_NIGHTLY_SA": "${{ secrets.EVAL_NIGHTLY_SA }}"}
    assert "${{" not in guard["run"]
    assert "::error::EVAL_NIGHTLY_SA is unset" in guard["run"]


@pytest.mark.parametrize(("secret", "code"), [("", 1), ("sa@p.iam.gserviceaccount.com", 0)])
def test_the_guard_fails_on_an_empty_secret_alone(secret, code):
    done = subprocess.run(
        ["bash", "-c", _step("secret is set")["run"]],
        env={**os.environ, "EVAL_NIGHTLY_SA": secret},
        capture_output=True,
        text=True,
        check=False,
    )

    assert done.returncode == code
    assert ("::error::EVAL_NIGHTLY_SA is unset" in done.stdout) is (code == 1)


def _run_nightly_step(tmp_path: Path, ref: str) -> list[str]:
    """Run the nightly step's shell on ``ref`` with ``uv`` stubbed to exit 0; return each
    ``uv`` call's arguments."""
    runner_temp = tmp_path / "runner"
    runner_temp.mkdir()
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
        "GITHUB_REF": ref,
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md"),
        "SEARCH_API_URL": "http://app",
    }
    done = subprocess.run(
        ["bash", "-c", _step("Run the nightly eval")["run"]],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return calls.read_text().splitlines()


@pytest.mark.parametrize(
    ("ref", "flags"),
    [("refs/heads/dev", ""), ("refs/heads/feat/x", " --no-skip-cache")],
    ids=["dev", "off-dev"],
)
def test_the_run_skips_the_service_s_caches_on_dev_alone(tmp_path, ref, flags):
    """Off dev the run is the eval reader, which the service refuses skip_cache."""
    calls = _run_nightly_step(tmp_path, ref)

    runner = tmp_path / "runner"
    summary = runner / "nightly.md"
    records = runner / "eval-records"
    assert calls == [
        f"run python -m search.eval.sync --nightly http://app --summary {summary} "
        f"--records {records}{flags}"
    ]


_ON_DEV = "${{ !cancelled() && github.ref == 'refs/heads/dev' }}"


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
    assert skip["if"] == "${{ !cancelled() && github.ref != 'refs/heads/dev' }}"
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
    assert calls == [f"run python -m search.eval.record_upload --bucket eval-runs {root}"]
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
