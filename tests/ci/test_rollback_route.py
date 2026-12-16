"""The dispatched rollback route: target resolution, the scripts' commit, the database state,
the maintenance schedules' pause and resume, and the preflight, run with stand-ins for gh and
gcloud."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from tests.ci.test_deploy_workflows import _named, _step, _steps, _triggers, _workflow

_SCRIPTS = Path(__file__).resolve().parents[2] / ".github" / "scripts"
_TIP = "a" * 40
_FLOOR = "0" * 40

_GH = """
gh() {
  echo "$*" >> "$GH_LOG"
  [[ "$1 $2" == "api repos/org/apis/compare/$TARGET_SHA...$GITHUB_SHA" && "$3" == --jq ]] || return 91
  echo "$COMPARE"
}
"""


def _resolve(tmp_path: Path, *, target: str, rollback: str, compare: str = "ahead"):
    script = _step("target")["run"]
    script = script.replace(
        "${{ inputs.environment == 'v2' && github.event_name == 'push' }}", "false"
    )
    script = script.replace("${{ github.event_name }}", "workflow_dispatch")
    output, log = tmp_path / "output", tmp_path / "gh.log"
    output.touch()
    log.touch()
    ran = subprocess.run(
        ["bash", "-c", _GH + script],
        env={
            "PATH": os.environ["PATH"],
            "GITHUB_REPOSITORY": "org/apis",
            "GITHUB_SHA": _TIP,
            "GITHUB_OUTPUT": str(output),
            "GH_LOG": str(log),
            "TARGET_SHA": target,
            "ROLLBACK": rollback,
            "COMPARE": compare,
        },
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    return ran, output.read_text(), log.read_text()


@pytest.mark.parametrize("compare", ["ahead", "identical"])
def test_a_rollback_dispatch_deploys_the_named_ancestor(tmp_path: Path, compare: str):
    """A dry run of the target step with `target_sha` resolves that commit, after asking GitHub
    that it is an ancestor of the dispatched tip."""
    target = _TIP if compare == "identical" else _FLOOR
    ran, output, calls = _resolve(tmp_path, target=target, rollback="true", compare=compare)

    assert ran.returncode == 0, ran.stdout + ran.stderr
    assert output == f"sha={target}\n"
    assert calls.splitlines() == [f"api repos/org/apis/compare/{target}...{_TIP} --jq .status"]


@pytest.mark.parametrize(
    ("target", "rollback", "compare", "named"),
    [
        pytest.param(_FLOOR, "true", "diverged", "not an ancestor", id="not-an-ancestor"),
        pytest.param(_FLOOR, "true", "behind", "not an ancestor", id="newer-than-the-tip"),
        pytest.param(_FLOOR, "false", "ahead", "only with rollback", id="without-rollback"),
        pytest.param("088ef3576", "true", "ahead", "40-character", id="short-sha"),
    ],
)
def test_a_target_that_is_not_a_reviewed_rollback_deploys_nothing(
    tmp_path: Path, target: str, rollback: str, compare: str, named: str
):
    ran, output, _ = _resolve(tmp_path, target=target, rollback=rollback, compare=compare)

    assert ran.returncode == 1
    assert named in ran.stdout
    assert output == ""


def test_v2_dispatches_a_rollback_from_its_own_tip():
    workflow = _workflow("deploy-v2.yml")
    inputs = _triggers(workflow)["workflow_dispatch"]["inputs"]

    assert inputs["target_sha"]["required"] is True
    assert inputs["rollback"]["type"] == "boolean"
    assert "github.ref == 'refs/heads/v2'" in workflow["jobs"]["ci"]["if"]
    call = _triggers(_workflow("deploy.yml"))["workflow_call"]["inputs"]
    assert call["rollback"]["default"] is False
    assert call["target_sha"]["default"] == ""


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


def test_every_script_comes_from_the_workflows_commit_when_the_target_is_older(tmp_path: Path):
    """The checkout is the rollback target. The scripts step takes `.github/scripts` from
    `GITHUB_SHA`, and every later step runs them from there."""
    repo = tmp_path / "repo"
    (repo / ".github" / "scripts").mkdir(parents=True)
    _git(repo, "init", "-q")
    for config in (("user.email", "ci@example.invalid"), ("user.name", "ci")):
        _git(repo, "config", *config)
    script = repo / ".github" / "scripts" / "deploy_decide.sh"
    script.write_text("#!/bin/bash\necho floor\n")
    script.chmod(0o755)
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "floor")
    floor = _git(repo, "rev-parse", "HEAD")
    script.write_text("#!/bin/bash\necho tip\n")
    _git(repo, "commit", "-q", "-am", "tip")
    tip = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", floor)
    runner, env_file = tmp_path / "runner", tmp_path / "env"
    runner.mkdir()
    env_file.touch()

    ran = subprocess.run(
        ["bash", "-c", _named("Take the deploy scripts from the workflow's commit")["run"]],
        cwd=repo,
        env={
            "PATH": os.environ["PATH"],
            "GITHUB_SHA": tip,
            "RUNNER_TEMP": str(runner),
            "GITHUB_ENV": str(env_file),
        },
        capture_output=True,
        text=True,
        check=False,
    )

    assert ran.returncode == 0, ran.stderr
    scripts = env_file.read_text().strip().removeprefix("DEPLOY_SCRIPTS=")
    assert subprocess.run(
        [f"{scripts}/deploy_decide.sh"], capture_output=True, text=True, check=True
    ).stdout == ("tip\n")
    assert script.read_text() == "#!/bin/bash\necho floor\n"
    for step in _steps():
        assert ".github/scripts/" not in step.get("run", ""), step.get("name")


def test_the_checks_run_before_the_build_and_the_migration_jobs():
    """The database state, the pause and, on a rollback, the preflight come before the build,
    and the preflight runs on the migration job before the deploy points it at the target."""
    names = [step.get("name") for step in _steps()]
    build = next(i for i, step in enumerate(_steps()) if step.get("id") == "build")
    order = [
        names.index("Point the scheduled jobs at the serving image"),
        names.index("Check the databases run"),
        names.index("Pause the maintenance schedules and wait for their executions"),
        names.index("Refuse a rollback the store cannot take"),
        build,
        names.index("Point the datasets migration job at the new image"),
    ]
    assert order == sorted(order)
    assert order[1:4] == [order[0] + 1, order[0] + 2, order[0] + 3]
    preflight = _named("Refuse a rollback the store cannot take")["run"]
    assert 'gcloud run jobs execute "${{ vars.JOB_DATASETS_MIGRATE }}"' in preflight
    assert "--wait" in preflight
    assert "--args=-m,dfo_apis.stores.database.rollback_preflight" in preflight


def test_the_schedules_resume_only_once_nothing_old_runs_across_the_migrations():
    resume = _named("Resume the maintenance schedules")
    assert resume["if"] == (
        "always() && steps.quiesce.outputs.paused != '' &&"
        " (steps.migrate_datasets.outcome == 'skipped' ||"
        " (inputs.rollback && steps.maintenance.outcome == 'skipped'"
        " && steps.worker.outcome == 'skipped') ||"
        " (!inputs.rollback && steps.worker.outcome == 'success'))"
    )
    assert resume["env"]["PAUSED"] == "${{ steps.quiesce.outputs.paused }}"
    left = _named("Name the maintenance schedules left paused")
    assert left["if"] == (
        "always() && steps.quiesce.outputs.paused != '' && steps.resume.outcome != 'success'"
    )


_GCLOUD = """#!/bin/bash
echo "$*" >> "$GCLOUD_LOG"
case "$*" in
  "scheduler jobs list"*) cat "$SCHEDULES" ;;
  "run jobs executions list"*)
    n=$(wc -l < "$GCLOUD_LOG")
    if [ -n "${RUNNING_FOREVER:-}" ] || [ "$n" -le "${RUNNING_UNTIL:-0}" ]; then
      echo '[{"metadata":{"name":"maint-x"},"status":{}}]'
    else
      echo '[{"metadata":{"name":"maint-y"},"status":{"completionTime":"2026-12-16T00:00:00Z"}}]'
    fi ;;
  "run jobs describe"*) cat "$JOB_JSON" ;;
  "sql instances describe"*) printf '%s\\t%s\\n' "$STATE" "$POLICY" ;;
esac
"""


def _gcloud(tmp_path: Path) -> tuple[dict[str, str], Path]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "gcloud").write_text(_GCLOUD)
    (bin_dir / "gcloud").chmod(0o755)
    log = tmp_path / "gcloud.log"
    log.touch()
    env = {
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "GCLOUD_LOG": str(log),
        "JOB": "maint",
        "REGION": "r",
        "PROJECT_ID": "p",
    }
    return env, log


def _schedule(name: str, job: str, state: str) -> dict:
    return {
        "name": f"projects/p/locations/r/jobs/{name}",
        "state": state,
        "httpTarget": {
            "uri": f"https://r-run.googleapis.com/apis/run.googleapis.com/v1/namespaces/p/jobs/{job}:run"
        },
    }


@pytest.mark.parametrize("forever", [False, True])
def test_the_pause_names_only_the_schedules_it_paused_and_waits_for_executions(
    tmp_path: Path, forever: bool
):
    env, log = _gcloud(tmp_path)
    schedules = tmp_path / "schedules.json"
    schedules.write_text(
        json.dumps(
            [
                _schedule("maint-sweep", "maint", "ENABLED"),
                _schedule("maint-render", "maint", "PAUSED"),
                _schedule("graph-release", "graph", "ENABLED"),
                _schedule("maint-age", "maint", "ENABLED"),
            ]
        )
    )
    output = tmp_path / "output"
    output.touch()
    ran = subprocess.run(
        ["bash", str(_SCRIPTS / "deploy_quiesce.sh")],
        env={
            **env,
            "SCHEDULES": str(schedules),
            "GITHUB_OUTPUT": str(output),
            "POLL_SECONDS": "0",
            "WAIT_SECONDS": "0" if forever else "60",
            "RUNNING_UNTIL": "4",
            **({"RUNNING_FOREVER": "1"} if forever else {}),
        },
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    calls = [line.split(" --")[0] for line in log.read_text().splitlines()]
    assert calls[:3] == [
        "scheduler jobs list",
        "scheduler jobs pause maint-sweep",
        "scheduler jobs pause maint-age",
    ]
    assert output.read_text() == "paused=maint-sweep maint-age\n"
    if forever:
        assert ran.returncode == 1
        assert "maint-x" in ran.stdout
    else:
        assert ran.returncode == 0, ran.stdout + ran.stderr
        # One read finds maint-x running, then two in a row find none.
        assert calls[3:] == ["run jobs executions list"] * 3


@pytest.mark.parametrize(
    ("state", "policy", "exit_code"),
    [("RUNNABLE", "ALWAYS", 0), ("STOPPED", "NEVER", 1), ("MAINTENANCE", "ALWAYS", 1)],
)
def test_the_database_check_names_an_instance_that_does_not_run(
    tmp_path: Path, state: str, policy: str, exit_code: int
):
    env, log = _gcloud(tmp_path)
    job = tmp_path / "job.json"
    connection = "proj-v2:r:platform-postgres"
    job.write_text(
        json.dumps(
            {
                "spec": {
                    "template": {
                        "spec": {
                            "template": {
                                "spec": {
                                    "containers": [
                                        {
                                            "env": [
                                                {
                                                    "name": "DATASET_STORE_INSTANCE_CONNECTION_NAME",
                                                    "value": connection,
                                                },
                                                {
                                                    "name": "PRESENTATION_STORE_INSTANCE_CONNECTION_NAME",
                                                    "value": connection,
                                                },
                                            ]
                                        }
                                    ]
                                }
                            }
                        }
                    }
                }
            }
        )
    )
    ran = subprocess.run(
        ["bash", str(_SCRIPTS / "deploy_database_state.sh")],
        env={**env, "JOB_JSON": str(job), "STATE": state, "POLICY": policy},
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )

    assert ran.returncode == exit_code, ran.stdout + ran.stderr
    sql = [line for line in log.read_text().splitlines() if line.startswith("sql")]
    assert sql == [
        "sql instances describe platform-postgres --project=proj-v2"
        " --format=value(state,settings.activationPolicy)"
    ]
    if exit_code:
        assert f"is {state} (activation policy {policy})" in ran.stdout


def test_the_database_check_refuses_a_job_that_names_no_instance(tmp_path: Path):
    env, _ = _gcloud(tmp_path)
    job = tmp_path / "job.json"
    job.write_text("{}")
    ran = subprocess.run(
        ["bash", str(_SCRIPTS / "deploy_database_state.sh")],
        env={**env, "JOB_JSON": str(job)},
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert ran.returncode == 1
    assert "sets no DATASET_STORE_INSTANCE_CONNECTION_NAME" in ran.stdout
