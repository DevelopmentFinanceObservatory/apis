"""Check the eval-nightly run record steps without running an evaluation.

The nightly writes its run record under ``$RUNNER_TEMP/eval-records`` and uploads it
to the private eval runs bucket as the eval runs writer, whatever the run's exit
code. The upload step's shell runs here under bash, with ``uv`` stubbed; the upload itself
is ``search.eval.record_upload``, tested in ``tests/eval/test_record_upload.py``.

A scheduled core run skips the eval unless the release or catalogue the service serves
moved since the last judged run; the Sunday full run and a dispatch never skip. The release
and catalogue it compares and saves are the ones the service serves.
The tier and decide steps run here under bash, with ``uv`` stubbed to print the
fingerprint readings.
"""

import json
import os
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


def test_native_nightly_is_opt_in_and_requires_the_records_credential():
    native = _WORKFLOW[True]["workflow_dispatch"]["inputs"]["native_v2"]
    assert native["default"] is False
    run = _step("Run the nightly eval")
    assert run["env"]["RECORDS_PRINCIPAL"] == (
        "${{ env.EVAL_API_VERSION == '2' && secrets.RECORDS_PRINCIPAL || '' }}"
    )
    assert run["env"]["DATASETS_FIRST_PARTY_PRINCIPAL"] == (
        "${{ env.EVAL_API_VERSION == '2' && secrets.DATASETS_FIRST_PARTY_PRINCIPAL || '' }}"
    )
    job = _WORKFLOW["jobs"]["nightly"]
    assert job["env"]["EVAL_API_VERSION"] == "${{ inputs.native_v2 && '2' || '1' }}"
    assert '--api-version "$EVAL_API_VERSION"' in _step("anything changed")["run"]
    assert '--api-version "$EVAL_API_VERSION"' in run["run"]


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
    assert calls == [f"run python -m search.eval.record_upload --bucket eval-runs {root}"]
    summary = (tmp_path / "summary.md").read_text()
    assert "gs://eval-runs/apis-search/nightly-20261125T041700Z/" in summary
    assert "gcloud" not in _step("Upload the run record")["run"]


def test_the_upload_skips_with_a_notice_when_no_record_was_written(tmp_path):
    done, calls = _upload(tmp_path, [])

    assert done.returncode == 0, done.stderr
    assert calls == []
    assert "::notice::The nightly wrote no run record" in done.stdout


@pytest.mark.parametrize("alert", ["", "true"])
@pytest.mark.parametrize(
    ("code", "recorded", "quiet_exit"),
    [
        (0, True, 0),
        (1, True, 0),
        (3, True, 0),
        (1, False, 1),
        (3, False, 1),
        (2, False, 2),
    ],
)
def test_a_nightly_that_judged_no_case_fails_without_alerting_too(
    tmp_path, alert, code, recorded, quiet_exit
):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    record = tmp_path / "eval-records/apis-search/nightly-1"
    write = f'mkdir -p "{record}" && echo "{{}}" > "{record}/manifest.json"\n' if recorded else ""
    for name, body in (("uv", f"{write}exit {code}\n"), ("gh", "exit 0\n")):
        (bin_dir / name).write_text(f"#!/bin/sh\n{body}")
        (bin_dir / name).chmod(0o755)
    output = tmp_path / "output"
    result = subprocess.run(
        ["bash", "-c", _step("Run the nightly eval")["run"]],
        capture_output=True,
        text=True,
        env={
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "RUNNER_TEMP": str(tmp_path),
            "GITHUB_OUTPUT": str(output),
            "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
            "SEARCH_API_URL": "https://dev.invalid",
            "EVAL_API_VERSION": "2",
            "TIER": "full",
            "ALERT": alert,
            "ISSUE_TITLE": "title",
            "RUN_URL": "https://ci.invalid/run",
        },
    )
    alerted = 1 if alert and code in (1, 3) else quiet_exit
    assert result.returncode == alerted, result.stdout + result.stderr
    judged = output.exists() and "judged=true" in output.read_text()
    assert judged is (recorded and code in (0, 1))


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
# A served reading equal to its pointer's.
_AS_NAMED = object()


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
    api_version: str = "1",
    tier: str = "core",
    deployed: str | None = None,
    release: str = _RELEASE,
    catalogue: str = _CATALOGUE,
    served_release: object = _AS_NAMED,
    served_catalogue: object = _AS_NAMED,
    saved_days_ago: float = 1,
    previous: bool = True,
    prev_text: str | None = None,
) -> tuple[subprocess.CompletedProcess, dict[str, str]]:
    """Run the decide step at ``repo``'s HEAD against a fingerprint the last judged run
    saved at its first commit; return the result and the step's outputs. A served
    reading is the list of ids the service answered with, or None when it could not be
    read; left at ``_AS_NAMED`` it is the pointer's id alone. ``prev_text``, when given,
    is the saved fingerprint's text instead."""
    first = _git(repo, "rev-list", "--max-parents=0", "HEAD")
    head = _git(repo, "rev-parse", "HEAD")
    runner_temp = tmp_path / "runner"
    runner_temp.mkdir()
    if prev_text is not None:
        (runner_temp / "nightly-fingerprint.json").write_text(prev_text)
    elif previous:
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
    readings = {
        "deployed": deployed or head,
        "release": release,
        "catalogue": catalogue,
        "served_release": [release] if served_release is _AS_NAMED else served_release,
        "served_catalogue": [catalogue] if served_catalogue is _AS_NAMED else served_catalogue,
    }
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
        "EVAL_API_VERSION": api_version,
        "TIER": tier,
        "EVAL_COMMIT": head,
        "RUN_URL": "https://github.com/o/r/actions/runs/2",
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
    "kwargs",
    [
        {"event": "workflow_dispatch"},
        {"event": "workflow_dispatch", "tier": "core"},
        {"tier": "full"},
        {"release": "release-2"},
        {"catalogue": "build-2"},
        {"previous": False},
    ],
    ids=[
        "dispatch",
        "core dispatch",
        "scheduled full run",
        "new release",
        "new catalogue",
        "no fingerprint",
    ],
)
def test_the_eval_runs_on_new_data_a_full_run_or_a_dispatch(tmp_path, repo, kwargs):
    _commit(repo, "docs/notes.md")

    done, outputs = _decide(tmp_path, repo, **kwargs)

    assert outputs == {"written": "true", "skip": "false"}, done.stdout
    assert not (tmp_path / "summary.md").exists()


@pytest.mark.parametrize(
    ("change", "kwargs"),
    [
        ("src/app.py", {}),
        ("Dockerfile", {}),
        ("corpus/ids.yaml", {}),
        ("docs/notes.md", {"deployed": "0" * 40}),
        ("docs/notes.md", {"saved_days_ago": 9}),
    ],
    ids=["service code", "image", "corpus", "deployed commit not in history", "9 days old"],
)
def test_a_code_change_or_age_alone_does_not_start_the_core_run(tmp_path, repo, change, kwargs):
    # Nearly every day changes code the service imports; the Sunday full run judges it.
    _commit(repo, change)

    done, outputs = _decide(tmp_path, repo, **kwargs)

    assert outputs == {"written": "true", "skip": "true"}, done.stdout
    assert "judged by the weekly full run" in (tmp_path / "summary.md").read_text()


def _saved(tmp_path: Path) -> dict | None:
    """The fingerprint the decide step left for the save step, or None."""
    path = tmp_path / "runner" / "nightly-fingerprint.json"
    return json.loads(path.read_text()) if path.exists() else None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"release": "release-2", "served_release": [_RELEASE]},
        {"catalogue": "build-2", "served_catalogue": [_CATALOGUE]},
    ],
    ids=["release", "catalogue"],
)
def test_a_pointer_dev_does_not_serve_yet_changes_nothing(tmp_path, repo, kwargs):
    _commit(repo, "docs/notes.md")

    done, outputs = _decide(tmp_path, repo, **kwargs)

    assert outputs == {"written": "true", "skip": "true"}, done.stdout
    assert "The change counts once dev serves it." in done.stdout
    saved = _saved(tmp_path)
    assert (saved["release"], saved["catalogue"]) == (_RELEASE, _CATALOGUE)


@pytest.mark.parametrize(
    "kwargs",
    [{"release": "release-2"}, {"catalogue": "build-2"}],
    ids=["release", "catalogue"],
)
def test_a_new_build_is_judged_once_dev_serves_it(tmp_path, repo, kwargs):
    done, outputs = _decide(tmp_path, repo, **kwargs)

    assert outputs == {"written": "true", "skip": "false"}, done.stdout
    assert "::warning::" not in done.stdout


@pytest.mark.parametrize(
    ("served_release", "warning"),
    [
        (None, "Could not read the release the service serves."),
        (
            ["release-2", _RELEASE],
            f"Instances disagree on the release they serve: release-2,{_RELEASE}.",
        ),
    ],
    ids=["unreadable", "instances disagree"],
)
def test_a_served_build_it_cannot_pin_carries_the_last_judged_one(
    tmp_path, repo, served_release, warning
):
    _commit(repo, "docs/notes.md")

    done, outputs = _decide(tmp_path, repo, release="release-2", served_release=served_release)

    # Nothing it can show the service serves has changed, so the run skips.
    assert outputs == {"written": "true", "skip": "true"}, done.stdout
    assert f"::warning::{warning}" in done.stdout
    assert _saved(tmp_path)["release"] == _RELEASE


def test_with_nothing_saved_an_unpinned_served_build_falls_back_to_the_pointer(tmp_path, repo):
    done, outputs = _decide(tmp_path, repo, served_release=None, previous=False)

    assert outputs == {"written": "true", "skip": "false"}, done.stdout
    assert _saved(tmp_path)["release"] == _RELEASE


def test_a_dispatch_saves_the_build_dev_serves_as_the_one_judged(tmp_path, repo):
    done, outputs = _decide(
        tmp_path, repo, event="workflow_dispatch", release="release-2", served_release=[_RELEASE]
    )

    assert outputs == {"written": "true", "skip": "false"}, done.stdout
    assert _saved(tmp_path)["release"] == _RELEASE


def test_the_full_run_judges_what_dev_serves_past_a_refused_release(tmp_path, repo):
    # A release the service refuses stays named by the pointer and never served.
    done, outputs = _decide(
        tmp_path, repo, tier="full", release="release-2", served_release=[_RELEASE]
    )

    assert outputs == {"written": "true", "skip": "false"}, done.stdout
    assert _saved(tmp_path)["release"] == _RELEASE


def test_a_saved_fingerprint_that_is_not_an_object_counts_as_none(tmp_path, repo):
    done, outputs = _decide(tmp_path, repo, prev_text="[]")

    assert outputs == {"written": "true", "skip": "false"}, done.stdout
    assert "no fingerprint from an earlier judged run" in done.stdout


def _days(
    tmp_path: Path,
    repo: Path,
    days: list[tuple[str, list[str] | None]],
    *,
    full_days: frozenset[int] = frozenset(),
) -> list[str]:
    """Run the decide step once per day over ``days`` of (pointer, what dev serves), as the
    full run on ``full_days`` and the core run on the others; return each day's ``skip``.
    As in the workflow, only a day whose eval ran saves its fingerprint, and the cache
    keeps the last judged one through skipped days."""
    head = _git(repo, "rev-parse", "HEAD")
    now = int(time.time())
    saved = {
        "deployed": head,
        "release": _RELEASE,
        "catalogue": _CATALOGUE,
        "eval": head,
        "saved_at": now,
        "run": "https://github.com/o/r/actions/runs/1",
    }
    saved_day = 0
    skips = []
    for day, (pointer, served) in enumerate(days, start=1):
        root = tmp_path / f"day{day}"
        root.mkdir()
        prev = {**saved, "saved_at": now - (day - saved_day) * _DAY}
        done, outputs = _decide(
            root,
            repo,
            tier="full" if day in full_days else "core",
            release=pointer,
            served_release=served,
            prev_text=json.dumps(prev),
        )
        skips.append(outputs["skip"])
        if outputs["skip"] == "false":
            assert outputs["written"] == "true", done.stdout
            saved, saved_day = _saved(root), day
    return skips


def test_a_release_is_judged_once_across_the_days_dev_takes_to_serve_it(tmp_path, repo):
    skips = _days(
        tmp_path,
        repo,
        [
            ("release-2", [_RELEASE]),
            ("release-2", None),
            ("release-2", ["release-2", _RELEASE]),
            ("release-2", ["release-2"]),
            ("release-2", ["release-2"]),
        ],
    )

    assert skips == ["true", "true", "true", "false", "true"]


def test_a_release_dev_never_serves_is_judged_on_what_dev_serves_each_sunday(tmp_path, repo):
    skips = _days(tmp_path, repo, [("release-2", [_RELEASE])] * 15, full_days=frozenset({7, 14}))

    # Only the full runs go ahead, each judging what dev serves.
    assert [day for day, skip in enumerate(skips, start=1) if skip == "false"] == [7, 14]


def test_a_dispatch_carries_the_last_judged_build_when_it_cannot_pin_the_served_one(tmp_path, repo):
    done, outputs = _decide(
        tmp_path, repo, event="workflow_dispatch", release="release-2", served_release=None
    )

    assert outputs == {"written": "true", "skip": "false"}, done.stdout
    assert _saved(tmp_path)["release"] == _RELEASE


def test_a_reading_the_script_cannot_take_runs_the_eval_and_saves_nothing(tmp_path, repo):
    # Neither the pointer nor the service names a release, and none was saved.
    _, outputs = _decide(tmp_path, repo, release="", served_release=None, previous=False)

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
        "EVAL_API_VERSION": "1",
        "TIER": "core",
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
    # Only the tier, which reads the restored fingerprint, comes between them.
    assert names.index(restore["name"]) + 2 == names.index(decide["name"])
    assert names.index(decide["name"]) < names.index("Run the nightly eval")
    # Every event restores it: a dispatch carries the last judged ids forward.
    assert "if" not in restore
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
    assert 'echo "judged=true" >> "$GITHUB_OUTPUT"' in run["run"]
    assert save["if"] == (
        "${{ !cancelled() && github.ref == 'refs/heads/dev' && "
        "steps.decide.outputs.written == 'true' && "
        "steps.eval.outputs.judged == 'true' }}"
    )
    assert save["uses"].startswith("actions/cache/save@")
    assert save["with"]["path"] == _step("Restore the last judged fingerprint")["with"]["path"]


_TIER_NOW = 20_000 * _DAY
"""The clock the tier step reads, the first second of a UTC day."""
_RECENT_FULL = json.dumps({"full_at": _TIER_NOW - _DAY})


def _tier(
    tmp_path: Path, schedule: str, choice: str = "", *, saved: str | None = _RECENT_FULL
) -> tuple[subprocess.CompletedProcess, str]:
    """Run the tier step for ``schedule`` (a cron string, or empty for a dispatch of
    ``choice``) at ``_TIER_NOW`` with ``saved`` as the restored fingerprint's text, or none; return
    the result and the tier it chose, or "" when it chose none."""
    output = tmp_path / "tier-output"
    output.write_text("")
    fingerprint = tmp_path / "nightly-fingerprint.json"
    fingerprint.unlink(missing_ok=True)
    if saved is not None:
        fingerprint.write_text(saved)
    env = {
        **os.environ,
        "SCHEDULE": schedule,
        "INPUT": choice,
        "RUNNER_TEMP": str(tmp_path),
        "FULL_EVERY_DAYS": _step("Pick the tier")["env"]["FULL_EVERY_DAYS"],
        "GITHUB_OUTPUT": str(output),
        "GITHUB_STEP_SUMMARY": os.devnull,
    }
    clock = f"date() {{ echo {_TIER_NOW}; }}\n"
    done = subprocess.run(
        ["bash", "-c", clock + _step("Pick the tier")["run"]],
        env=env,
        capture_output=True,
        text=True,
    )
    chosen = dict(line.split("=", 1) for line in output.read_text().splitlines())
    return done, chosen.get("tier", "")


def test_each_schedule_runs_one_tier_and_a_dispatch_the_one_it_names(tmp_path):
    crons = [entry["cron"] for entry in _WORKFLOW[True]["schedule"]]

    assert [_tier(tmp_path, cron)[1] for cron in crons] == ["core", "full"]
    # The core days and the full day never fall on the same day.
    assert [cron.split()[-1] for cron in crons] == ["1-6", "0"]
    assert _tier(tmp_path, "", "core")[1] == "core"
    assert _tier(tmp_path, "", "full")[1] == "full"
    assert _WORKFLOW[True]["workflow_dispatch"]["inputs"]["tier"]["default"] == "full"


@pytest.mark.parametrize(
    ("saved", "tier"),
    [
        (json.dumps({"full_at": _TIER_NOW - 6 * _DAY}), "core"),
        (json.dumps({"full_at": _TIER_NOW - 7 * _DAY}), "full"),
        (json.dumps({"full_at": None}), "full"),
        ("[]", "full"),
        (None, "full"),
    ],
    ids=[
        "full run 6 days ago",
        "full run 7 days ago",
        "no full run recorded",
        "not an object",
        "nothing saved",
    ],
)
def test_a_core_day_runs_the_full_tier_when_no_full_run_judged_in_7_days(tmp_path, saved, tier):
    done, chosen = _tier(tmp_path, "17 4 * * 1-6", saved=saved)

    assert done.returncode == 0, done.stderr
    assert chosen == tier


def test_a_core_dispatch_runs_core_whenever_the_last_full_run_was(tmp_path):
    assert _tier(tmp_path, "", "core", saved=None)[1] == "core"


@pytest.mark.parametrize(
    ("tier", "prev_full_at", "saved_full_at"),
    [("full", None, "now"), ("core", 1000, 1000), ("core", None, None)],
    ids=["a full run records itself", "a core run carries it", "none to carry"],
)
def test_the_fingerprint_records_when_a_full_run_last_judged(
    tmp_path, repo, tier, prev_full_at, saved_full_at
):
    prev = {"release": "r0", "catalogue": _CATALOGUE, "full_at": prev_full_at}
    before = int(time.time())

    _decide(tmp_path, repo, tier=tier, prev_text=json.dumps(prev))

    full_at = _saved(tmp_path)["full_at"]
    if saved_full_at == "now":
        assert full_at >= before
    else:
        assert full_at == saved_full_at


@pytest.mark.parametrize(("schedule", "choice"), [("0 0 * * *", ""), ("", "everything")])
def test_a_schedule_or_choice_with_no_tier_fails_before_the_eval(tmp_path, schedule, choice):
    done, chosen = _tier(tmp_path, schedule, choice)

    assert done.returncode == 1 and chosen == ""
    names = [step.get("name", "") for step in _STEPS]
    # The tier reads the restored fingerprint, and the decision reads the tier.
    assert (
        names.index("Restore the last judged fingerprint")
        < names.index("Pick the tier")
        < names.index(_step("anything changed")["name"])
        < names.index("Run the nightly eval")
    )


def test_the_eval_and_its_trend_take_the_tier_the_run_picked():
    tier = "${{ steps.tier.outputs.tier }}"

    assert _step("anything changed")["env"]["TIER"] == tier
    assert _step("Run the nightly eval")["env"]["TIER"] == tier
    assert '--tier "$TIER"' in _step("Run the nightly eval")["run"]
    # One alert issue per tier, so a core run never overwrites a full run's failures.
    assert f"({tier} run)" in _step("Run the nightly eval")["env"]["ISSUE_TITLE"]
    compare = _step("Compare nightly pass rates")
    assert compare["env"]["TIER"] == tier
    assert '--schedule "$TIER"' in compare["run"]
    # One trend history per tier: the two take different cases.
    restore, save = _step("Restore recent nightly verdicts"), _step("Save recent nightly verdicts")
    prefix = f"nightly-trend-{tier}-${{{{ env.NIGHTLY_TREND_FORMAT }}}}-"
    assert _WORKFLOW["jobs"]["nightly"]["env"]["NIGHTLY_TREND_FORMAT"] == (
        "${{ inputs.native_v2 && 'native-v2' || 'v1' }}"
    )
    assert restore["with"]["restore-keys"] == prefix
    assert save["with"]["key"] == restore["with"]["key"]
    assert save["with"]["key"].startswith(prefix)


@pytest.mark.parametrize(
    "served_catalogue",
    [None, [], ["build-2", _CATALOGUE]],
    ids=["failed read", "unknown", "disagree"],
)
@pytest.mark.parametrize(
    ("api_version", "skip"), [("1", "true"), ("2", "false")], ids=["legacy", "native"]
)
def test_only_legacy_can_skip_with_the_last_judged_catalogue(
    tmp_path, repo, api_version, skip, served_catalogue
):
    _commit(repo, "docs/notes.md")
    done, outputs = _decide(
        tmp_path, repo, api_version=api_version, served_catalogue=served_catalogue
    )
    assert outputs == {"written": "true", "skip": skip}, done.stdout
    if api_version == "2":
        assert "the served origin catalogue is unknown" in done.stdout


def test_native_fingerprints_and_weekly_full_dates_do_not_share_the_legacy_cache():
    prefix = "${{ env.NIGHTLY_FINGERPRINT_PREFIX }}"
    job = _WORKFLOW["jobs"]["nightly"]
    assert job["env"]["NIGHTLY_FINGERPRINT_PREFIX"] == (
        "${{ inputs.native_v2 && 'nightly-fingerprint-native-v2-' || 'nightly-fingerprint-v2-' }}"
    )
    restore = _step("Restore the last judged fingerprint")["with"]
    save = _step("Save the fingerprint")["with"]
    assert restore["restore-keys"] == prefix
    assert (
        restore["key"] == save["key"] == prefix + "${{ github.run_id }}-${{ github.run_attempt }}"
    )
    assert restore["path"] == save["path"] == "${{ runner.temp }}/nightly-fingerprint.json"
    assert 'last="$RUNNER_TEMP/nightly-fingerprint.json"' in _step("Pick the tier")["run"]
