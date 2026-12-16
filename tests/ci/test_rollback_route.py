"""The dispatched rollback route: target resolution, the scripts' commit, the rollback kind,
the database state, the maintenance schedules' pause, and the floor preflight, run with
stand-ins for gh and gcloud."""

from __future__ import annotations

import json
import os
import re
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
  if [[ "$2 $3" == "repos/org/apis/git/ref/heads/v2 --jq" ]]; then
    echo "$V2_TIP"
    return 0
  fi
  [[ "$1 $2" == "api repos/org/apis/compare/$TARGET_SHA...$GITHUB_SHA" && "$3" == --jq ]] || return 91
  echo "$COMPARE"
}
"""


def _resolve(
    tmp_path: Path,
    *,
    target: str,
    rollback: str,
    compare: str = "ahead",
    v2: bool = False,
    v2_tip: str = _TIP,
):
    script = _step("target")["run"]
    script = script.replace(
        "${{ inputs.environment == 'v2' && github.event_name == 'push' }}", "false"
    )
    script = script.replace("${{ inputs.environment == 'v2' }}", str(v2).lower())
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
            "V2_TIP": v2_tip,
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


def test_a_v2_rollback_fails_when_the_tip_moved_while_it_waited(tmp_path: Path):
    ran, output, _ = _resolve(tmp_path, target=_FLOOR, rollback="true", v2=True, v2_tip="b" * 40)

    assert ran.returncode == 1
    assert f"moved from {_TIP} to {'b' * 40}" in ran.stdout
    assert output == ""
    ran, output, _ = _resolve(tmp_path, target=_FLOOR, rollback="true", v2=True)
    assert (ran.returncode, output) == (0, f"sha={_FLOOR}\n")


def test_v2_dispatches_a_rollback_from_its_own_tip():
    workflow = _workflow("deploy-v2.yml")
    inputs = _triggers(workflow)["workflow_dispatch"]["inputs"]

    assert inputs["target_sha"]["required"] is True
    assert inputs["rollback"]["type"] == "boolean"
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


@pytest.mark.parametrize("ref", ["refs/heads/dev", "refs/heads/feat/x"])
def test_a_v2_dispatch_from_another_ref_fails(tmp_path: Path, ref: str):
    """A dispatch from another ref runs the gate, which fails, so it cannot end green."""
    ci = _workflow("deploy-v2.yml")["jobs"]["ci"]
    assert "github.event_name == 'workflow_dispatch'" in ci["if"]
    output = tmp_path / "output"
    output.touch()
    ran = subprocess.run(
        ["bash", "-c", "gh() { return 91; }\n" + ci["steps"][0]["run"]],
        env={
            "PATH": os.environ["PATH"],
            "GITHUB_REF": ref,
            "GITHUB_REPOSITORY": "org/apis",
            "GITHUB_SHA": _TIP,
            "GITHUB_RUN_ATTEMPT": "1",
            "GITHUB_OUTPUT": str(output),
            "ROLLBACK": "true",
        },
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    assert ran.returncode == 1
    assert f"from v2, not {ref}" in ran.stdout
    assert output.read_text() == ""


def test_the_checks_run_before_the_build_and_the_migration_jobs():
    """The database state, the read-only preflight and then the pause come before the build,
    and the preflight runs again after the probe, before the worker and traffic move. The
    checkout keeps full history, which the rollback kind needs."""
    names = [step.get("name") for step in _steps()]
    build = next(i for i, step in enumerate(_steps()) if step.get("id") == "build")
    order = [
        names.index("Take the deploy scripts from the workflow's commit"),
        names.index("Decide the rollback kind"),
        names.index("Point the scheduled jobs at the serving image"),
        names.index("Check the databases run"),
        names.index("Refuse a floor rollback the store cannot take"),
        names.index("Pause the maintenance schedules and wait for their executions"),
        build,
        names.index("Point the datasets migration job at the new image"),
        names.index("Refuse a floor rollback the store can no longer take"),
        names.index("Point the datasets worker at the new image"),
        names.index("Move traffic to the candidate revision"),
    ]
    assert order == sorted(order)
    assert order[3:6] == [order[2] + 1, order[2] + 2, order[2] + 3]
    assert order[8:] == [order[8], order[8] + 1, order[8] + 2]
    first, again = _step("preflight"), _step("preflight_again")
    assert first["run"] == again["run"] == '"$DEPLOY_SCRIPTS/deploy_rollback_preflight.sh"'
    assert again["env"]["SERVING_IMAGE"] == "${{ steps.preflight.outputs.serving }}"
    assert again["env"]["RESTORE_IMAGE"] == "${{ steps.image.outputs.image }}"
    checkout = next(s for s in _steps() if str(s.get("uses", "")).startswith("actions/checkout"))
    assert checkout["with"]["fetch-depth"] == 0


def _evaluate(condition: str, context: dict[str, object]) -> bool:
    """A GitHub expression over `context`'s names, for the operators the deploy's guards use."""
    python = re.sub(r"\balways\(\)", "True", condition)
    python = python.replace("&&", " and ").replace("||", " or ").replace("!=", " != ")
    python = re.sub(r"!(?!=)", " not ", python)
    names = sorted(context, key=len, reverse=True)
    for i, name in enumerate(names):
        python = python.replace(name, f"_{i}")
    return bool(eval(python, {f"_{i}": context[name] for i, name in enumerate(names)}))


_FLOOR_ONLY = (
    "database",
    "quiesce",
    "preflight",
    "preflight_again",
)


@pytest.mark.parametrize(
    ("event", "rollback", "kind", "stopped_at", "runs"),
    [
        pytest.param("push", False, "", None, set(), id="push"),
        pytest.param("workflow_run", False, "", None, set(), id="workflow-run"),
        pytest.param("workflow_dispatch", False, "", None, set(), id="forward-dispatch"),
        pytest.param(
            "workflow_dispatch", True, "ordinary", None, {"verify"}, id="ordinary-rollback"
        ),
        pytest.param(
            "workflow_dispatch",
            True,
            "floor",
            None,
            {*_FLOOR_ONLY, "verify", "left"},
            id="floor-completed",
        ),
        pytest.param(
            "workflow_dispatch",
            True,
            "floor",
            "preflight_again",
            {*_FLOOR_ONLY, "resume"},
            id="floor-refused-before-traffic",
        ),
        pytest.param(
            "workflow_dispatch",
            True,
            "floor",
            "quiesce",
            {"database", "preflight", "quiesce", "resume"},
            id="floor-stopped-in-the-wait",
        ),
    ],
)
@pytest.mark.parametrize("environment", ["v2", "production"])
def test_only_a_floor_rollback_pauses_and_only_a_completed_one_leaves_schedules_paused(
    event: str,
    rollback: bool,
    kind: str,
    stopped_at: str | None,
    runs: set[str],
    environment: str,
):
    """Pushes and ordinary rollbacks run none of the floor's steps. A floor rollback that
    stops before traffic moves resumes what it paused; only a completed one leaves them
    paused for the last step to name."""
    steps = {step.get("id"): step for step in _steps()}
    steps["verify"] = _named("Verify the datasets rollback again after the switch")
    steps["left"] = _named("Name the maintenance schedules left paused")
    kind_runs = _evaluate(
        _step("kind")["if"],
        {
            "steps.target.outputs.sha": _TIP,
            "github.event_name": event,
            "inputs.rollback": rollback,
            "'workflow_dispatch'": "workflow_dispatch",
            "''": "",
        },
    )
    order = ["database", "preflight", "quiesce", "preflight_again", "worker", "move", "verify"]
    reached = order if stopped_at is None else order[: order.index(stopped_at) + 1]
    context = {
        "steps.decide.outputs.deploy": "true",
        "steps.kind.outputs.kind": kind if kind_runs else "",
        "steps.quiesce.outputs.paused": "maint-sweep" if kind == "floor" else "",
        "steps.move.outcome": "success" if "move" in reached else "skipped",
        "steps.worker.outcome": "success" if "worker" in reached else "skipped",
        "inputs.environment": environment,
        "github.event_name": event,
        "inputs.rollback": rollback,
        "'workflow_dispatch'": "workflow_dispatch",
        "'floor'": "floor",
        "'true'": "true",
        "'skipped'": "skipped",
        "'success'": "success",
        "'v2'": "v2",
        "''": "",
    }

    ran = {
        step_id
        for step_id in (*_FLOOR_ONLY, "verify")
        if step_id in reached and _evaluate(steps[step_id]["if"], context)
    }
    if _evaluate(steps["resume"]["if"], context):
        ran.add("resume")
    context["steps.resume.outcome"] = "success" if "resume" in ran else "skipped"
    if _evaluate(steps["left"]["if"], context):
        ran.add("left")

    assert ran == runs


def _repo(tmp_path: Path) -> tuple[Path, list[str]]:
    """A history `before`, `floor`, `after`, `tip`, whose rollback_preflight.py names the floor
    from `after` on."""
    repo = tmp_path / "repo"
    module = repo / "src" / "dfo_apis" / "stores" / "database" / "rollback_preflight.py"
    module.parent.mkdir(parents=True)
    _git(repo, "init", "-q")
    for config in (("user.email", "ci@example.invalid"), ("user.name", "ci")):
        _git(repo, "config", *config)
    commits = []
    for name in ("before", "floor", "after", "tip"):
        floor = commits[1] if len(commits) > 1 else "0" * 40
        module.write_text(f'FLOOR_COMMIT = "{floor}"\n# {name}\n')
        _git(repo, "add", ".")
        _git(repo, "commit", "-q", "-m", name)
        commits.append(_git(repo, "rev-parse", "HEAD"))
    return repo, commits


def _kind(repo: Path, tmp_path: Path, *, target: str, rollback: bool, workflow_sha: str):
    output = tmp_path / "kind-output"
    output.write_text("")
    ran = subprocess.run(
        ["python3", str(_SCRIPTS / "rollback_kind.py")],
        cwd=repo,
        env={
            "PATH": os.environ["PATH"],
            "TARGET": target,
            "ROLLBACK": "true" if rollback else "false",
            "WORKFLOW_SHA": workflow_sha,
            "GITHUB_OUTPUT": str(output),
        },
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    return ran, output.read_text()


@pytest.mark.parametrize(
    ("target", "rollback", "kind"),
    [
        pytest.param(1, True, "floor", id="floor"),
        pytest.param(2, True, "ordinary", id="after-the-floor"),
        pytest.param(3, False, "deploy", id="push"),
        pytest.param(0, True, None, id="below-the-floor"),
    ],
)
def test_the_rollback_kind_comes_from_ancestry_against_the_named_floor(
    tmp_path: Path, target: int, rollback: bool, kind: str | None
):
    repo, commits = _repo(tmp_path)

    ran, output = _kind(
        repo, tmp_path, target=commits[target], rollback=rollback, workflow_sha=commits[3]
    )

    if kind is None:
        assert ran.returncode == 1
        assert f"older than the rollback floor {commits[1]}" in ran.stdout
        assert output == ""
    else:
        assert ran.returncode == 0, ran.stdout + ran.stderr
        assert output == f"kind={kind}\nfloor={commits[1]}\n"


def test_a_known_floor_off_the_branch_rolls_back_as_ordinary(tmp_path: Path):
    repo, commits = _repo(tmp_path)
    _git(repo, "checkout", "-q", "-b", "other", commits[0])
    module = repo / "src" / "dfo_apis" / "stores" / "database" / "rollback_preflight.py"
    module.write_text(f'FLOOR_COMMIT = "{commits[1]}"\n')
    _git(repo, "commit", "-q", "-am", "names a floor on another branch")
    other = _git(repo, "rev-parse", "HEAD")

    ran, output = _kind(repo, tmp_path, target=commits[0], rollback=True, workflow_sha=other)

    assert ran.returncode == 0, ran.stdout
    assert output == f"kind=ordinary\nfloor={commits[1]}\n"


def test_a_shallow_checkout_refuses_to_decide_a_rollback(tmp_path: Path):
    repo, commits = _repo(tmp_path)
    shallow = tmp_path / "shallow"
    _git(tmp_path, "clone", "-q", "--depth=2", f"file://{repo}", str(shallow))

    ran, output = _kind(
        shallow, tmp_path, target=commits[2], rollback=True, workflow_sha=commits[3]
    )

    assert ran.returncode == 1
    assert "shallow" in ran.stdout
    assert output == ""


def test_a_branch_without_the_floor_in_its_history_rolls_back_as_ordinary(tmp_path: Path):
    """Dev and production before the datasets v2 train reaches them: the floor commit is
    unknown or off the branch, so every rollback is ordinary."""
    repo, commits = _repo(tmp_path)
    _git(repo, "checkout", "-q", "-b", "other", commits[0])
    module = repo / "src" / "dfo_apis" / "stores" / "database" / "rollback_preflight.py"
    module.write_text(f'FLOOR_COMMIT = "{"e" * 40}"\n')
    _git(repo, "commit", "-q", "-am", "unknown floor")
    unknown = _git(repo, "rev-parse", "HEAD")

    ran, output = _kind(repo, tmp_path, target=commits[0], rollback=True, workflow_sha=unknown)

    assert ran.returncode == 0, ran.stdout
    assert output.startswith("kind=ordinary\n")


_GCLOUD = """#!/bin/bash
echo "$*" >> "$GCLOUD_LOG"
case "$*" in
  "scheduler jobs list"*) cat "$SCHEDULES" ;;
  "run jobs executions describe"*"completionTime"*) echo "2026-12-16T00:00:00Z" ;;
  "run jobs executions describe"*"succeededCount"*) echo "$SUCCEEDED" ;;
  "run jobs executions list"*)
    n=$(wc -l < "$GCLOUD_LOG")
    if [ -n "${RUNNING_FOREVER:-}" ] || [ "$n" -le "${RUNNING_UNTIL:-0}" ]; then
      echo '[{"metadata":{"name":"maint-x"},"status":{}}]'
    else
      echo '[{"metadata":{"name":"maint-y"},"status":{"completionTime":"2026-12-16T00:00:00Z"}}]'
    fi ;;
  "run jobs describe"*) cat "$JOB_JSON" ;;
  "run jobs execute"*) echo "migrate-x" ;;
  "run jobs executions tasks list"*) echo "$TASK_EXIT" ;;
  "run services describe"*) echo '{"status":{"traffic":[{"revisionName":"apis-1","percent":100}]}}' ;;
  "run revisions describe"*) echo "host/repo/dfo-apis@sha256:serving" ;;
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


_SERVING = "host/repo/dfo-apis@sha256:serving"


@pytest.mark.parametrize(
    ("succeeded", "task_exit", "named"),
    [
        pytest.param("1", "", None, id="pass"),
        pytest.param("0", "3", "refused the rollback", id="refused"),
        pytest.param("0", "4", "could not run its checks", id="unchecked"),
        pytest.param(
            "0", "1", "without dfo_apis.stores.database.rollback_preflight", id="no-module"
        ),
    ],
)
@pytest.mark.parametrize("again", [False, True])
def test_the_floor_preflight_runs_on_the_serving_image_and_names_each_failure(
    tmp_path: Path, succeeded: str, task_exit: str, named: str | None, again: bool
):
    """The first run reads the serving image and points the migration job at it; the run
    before traffic moves reuses that image and, after a pass, points the job back at the
    floor image. The execution starts with `--async` and each failure reads that execution's
    own task exit status for its own error."""
    env, log = _gcloud(tmp_path)
    output = tmp_path / "output"
    output.touch()
    floor = "f" * 40
    ran = subprocess.run(
        ["bash", str(_SCRIPTS / "deploy_rollback_preflight.sh")],
        env={
            **env,
            "SERVICE": "apis",
            "JOB": "migrate",
            "FLOOR": floor,
            "GITHUB_OUTPUT": str(output),
            "SUCCEEDED": succeeded,
            "TASK_EXIT": task_exit,
            **(
                {"SERVING_IMAGE": _SERVING, "RESTORE_IMAGE": "host/repo/dfo-apis:floor"}
                if again
                else {}
            ),
        },
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )

    calls = [line for line in log.read_text().splitlines() if line.startswith("run jobs")]
    assert calls[:2] == [
        f"run jobs update migrate --image={_SERVING}"
        " --args=-m,dfo_apis.stores.database.migrate,up --region=r --project=p --quiet",
        "run jobs execute migrate --region=r --project=p --async"
        f" --args=-m,dfo_apis.stores.database.rollback_preflight,--floor,{floor}"
        " --format=value(metadata.name)",
    ]
    reads = [call for call in calls if "executions" in call]
    assert all("migrate-x" in call for call in reads), "only the started execution is read"
    assert output.read_text() == f"serving={_SERVING}\n"
    if named is None:
        assert ran.returncode == 0, ran.stdout + ran.stderr
        assert [call.split(" --")[0:2] for call in calls[2:] if "executions" not in call] == (
            [["run jobs update migrate", "image=host/repo/dfo-apis:floor"]] if again else []
        )
    else:
        assert ran.returncode == 1
        assert named in ran.stdout
        updates = [call for call in calls if call.startswith("run jobs update")]
        assert len(updates) == 1, "a failure leaves the job on the serving image"


def test_the_landing_leg_and_the_runbook_name_the_floor_the_preflight_names():
    """The floor is named once, in rollback_preflight.py; the landing job's matrix cannot read
    a file, so this test holds its ref and the runbook's commands to that constant."""
    from dfo_apis.stores.database.rollback_preflight import FLOOR_COMMIT

    landing = _workflow("migrations.yml")["jobs"]["landing"]["strategy"]["matrix"]["include"]
    readme = (_SCRIPTS.parents[1] / "deploy" / "README.md").read_text()

    assert {"name": "rollback floor", "ref": FLOOR_COMMIT} in landing
    assert set(re.findall(r"\b[0-9a-f]{40}\b", readme)) == {FLOOR_COMMIT}
