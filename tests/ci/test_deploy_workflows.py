"""Check deploy triggers, guards, permissions, target selection, and step gates without a deploy.

deploy.yml holds the steps. deploy-dev.yml and deploy-prod.yml call it and choose only the
triggers and the GitHub Environment.
"""

import json
import os
import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import pytest
import yaml

from tests.ci import cloud_run_fake

_WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"
_SCRIPT = Path(__file__).resolve().parents[2] / ".github" / "scripts" / "deploy_decide.sh"

_CALLER_PERMISSIONS = {"contents": "read", "id-token": "write", "actions": "read"}


def _workflow(name: str) -> dict:
    return yaml.safe_load((_WORKFLOWS / name).read_text())


def _triggers(workflow: dict) -> dict:
    """The `on:` mapping. PyYAML resolves the unquoted `on` key to True."""
    return workflow.get("on") or workflow[True]


def _steps() -> list[dict]:
    return _workflow("deploy.yml")["jobs"]["deploy"]["steps"]


def _step(step_id: str) -> dict:
    return next(step for step in _steps() if step.get("id") == step_id)


def _named(name: str) -> dict:
    return next(step for step in _steps() if step.get("name") == name)


def test_dev_deploys_after_a_successful_ci_run_on_dev():
    """Wait for successful CI so an older run cannot deploy after a newer commit."""
    workflow = _workflow("deploy-dev.yml")
    triggers = _triggers(workflow)

    assert "push" not in triggers, "a push trigger races CI for the same commit"
    workflow_run = triggers["workflow_run"]
    assert workflow_run["workflows"] == ["CI"]
    assert workflow_run["types"] == ["completed"]
    assert workflow_run["branches"] == ["dev"]
    assert "workflow_dispatch" in triggers

    job = workflow["jobs"]["deploy"]
    assert "success" in job["if"]
    assert "workflow_dispatch" in job["if"]
    assert "workflow_run.event == 'push'" in job["if"], "a fork PR from dev must not deploy"


def test_prod_deploys_on_a_push_to_main_or_a_dispatch():
    triggers = _triggers(_workflow("deploy-prod.yml"))

    assert triggers["push"] == {"branches": ["main"]}
    assert "workflow_dispatch" in triggers
    assert set(triggers) == {"push", "workflow_dispatch"}


@pytest.mark.parametrize(
    ("caller", "environment"),
    [("deploy-dev.yml", "dev"), ("deploy-prod.yml", "production")],
)
def test_each_caller_names_its_environment(caller: str, environment: str):
    """The branch and the trigger pick the environment."""
    job = _workflow(caller)["jobs"]["deploy"]

    assert job["uses"] == "./.github/workflows/deploy.yml"
    assert job["with"] == {
        "environment": environment,
        "rollback": "${{ github.event_name == 'workflow_dispatch' && inputs.rollback }}",
        "target_sha": "${{ inputs.target_sha || '' }}",
        "override_compatibility": "${{ inputs.override_compatibility || '' }}",
    }
    assert job["permissions"] == _CALLER_PERMISSIONS
    assert job["secrets"] == "inherit"


def test_prod_deploy_has_no_condition_beyond_its_triggers():
    """A push to main or a dispatch deploys, and no other condition gates the job."""
    assert "if" not in _workflow("deploy-prod.yml")["jobs"]["deploy"]


@pytest.mark.parametrize("path", sorted(_WORKFLOWS.glob("*.yml")), ids=lambda path: path.name)
def test_no_workflow_chooses_its_behaviour_by_repository_owner(path: Path):
    """The repository lives in one organisation, so events and branches decide what runs."""
    assert "repository_owner" not in path.read_text()


@pytest.mark.parametrize(
    ("caller", "group"),
    [("deploy-dev.yml", "deploy-dev"), ("deploy-prod.yml", "deploy-production")],
)
def test_deploys_serialise_and_every_pending_run_executes_in_order(caller: str, group: str):
    """A branch-wide group prevents overlapping migrations and service updates. `queue: max`
    keeps pending runs, so a queued dispatch is never cancelled by the next one.
    """
    concurrency = _workflow(caller)["concurrency"]

    assert concurrency["group"] == group
    assert concurrency["cancel-in-progress"] is False
    assert concurrency["queue"] == "max"


def test_reusable_job_runs_in_the_callers_environment_with_the_permissions_it_needs():
    """Tip CI queries need `actions: read`; WIF uses `id-token: write` for Cloud Run access."""
    workflow = _workflow("deploy.yml")
    call = _triggers(workflow)["workflow_call"]
    job = workflow["jobs"]["deploy"]

    assert call["inputs"]["environment"]["required"] is True
    assert job["environment"] == "${{ inputs.environment }}"
    assert job["permissions"] == _CALLER_PERMISSIONS


def test_target_resolution_checks_the_tip_when_it_differs_from_the_trigger():
    """A workflow_run targets the CI-tested commit only when it matches the branch's queried tip."""
    target = _step("target")
    run = target["run"]

    assert target["env"]["BRANCH"] == "${{ github.event.workflow_run.head_branch }}"
    assert 'gh api "repos/${{ github.repository }}/git/ref/heads/$BRANCH"' in run
    assert "--jq '.object.sha // empty'" in run
    assert target["env"]["HEAD_SHA"] == "${{ github.event.workflow_run.head_sha }}"
    assert 'head_sha="$HEAD_SHA"' in run
    assert "ci.yml/runs" in run
    assert "head_sha=$tip" in run
    assert "branch=$BRANCH" in run
    assert "event=push" in run
    assert "completed" in run
    assert "success" in run
    assert "::notice::" in run


def test_a_push_or_dispatch_deploys_the_commit_it_ran_for():
    """Anything but a workflow_run targets github.sha, skipping the tip/CI query."""
    run = _step("target")["run"]

    assert 'if [ "${{ github.event_name }}" != "workflow_run" ]; then' in run
    assert 'echo "sha=${{ github.sha }}"' in run


def test_every_step_names_the_resolved_target():
    """Checkout and build steps use the resolved target commit."""
    checkout_refs = [
        step["with"]["ref"]
        for step in _steps()
        if step.get("uses", "").startswith("actions/checkout")
    ]
    assert checkout_refs == ["${{ steps.target.outputs.sha }}"]

    assert "steps.target.outputs.sha" in _step("image")["run"]

    build = next(
        step for step in _steps() if step.get("uses", "").startswith("docker/build-push-action")
    )
    assert "DFO_BUILD_COMMIT=${{ steps.target.outputs.sha }}" in build["with"]["build-args"]
    assert build["with"]["tags"] == "${{ steps.image.outputs.image }}"
    assert "secrets" not in build["with"]


def test_every_name_comes_from_the_environment_variables():
    """No literal project, service, or job name survives, so prod never touches dev's resources."""
    text = (_WORKFLOWS / "deploy.yml").read_text()
    assert "dfo-dev" not in text
    assert "dev-fin-observatory" not in text

    image = _step("image")
    for name in (
        "PROJECT_ID",
        "REGION",
        "AR_REPO",
        "SERVICE_APIS",
        "SERVICE_WORKER",
        "JOB_DATASETS_MIGRATE",
        "JOB_PRESENTATION_MIGRATE",
        "JOB_ORIGIN_CATALOGUE",
        "JOB_ORIGIN_CATALOGUE_CANDIDATE",
        "JOB_SEARCH_CATALOGUE",
        "JOB_DATASETS_MAINTENANCE",
        "JOB_GRAPH_RELEASE",
    ):
        assert image["env"][name] == f"${{{{ vars.{name} }}}}"
        assert name in image["run"]

    targets = [
        target
        for step in _steps()
        for target in re.findall(
            r"gcloud run (?:jobs|services) [\w-]+ (\S+ \S+ \S+)", step.get("run", "")
        )
    ]
    # Only one of the two maintenance updates runs per deployment. The compatibility check's
    # updates and executions run in deploy_compatibility.sh, and the artefact checks and the
    # search catalogue build in cloud_run_job.sh.
    # Eleven job update sites, eleven job executions, two service updates, two reads of the apis
    # service and four traffic updates.
    assert Counter(targets) == {
        **{
            f'"${{{{ vars.{name} }}}}"': count
            for name, count in {
                "JOB_DATASETS_MIGRATE": 2,
                "JOB_PRESENTATION_MIGRATE": 2,
                "JOB_DATASETS_MAINTENANCE": 7,
                "JOB_DATASETS_REFERENCE_GATE": 1,
                "JOB_ORIGIN_CATALOGUE": 1,
                "JOB_ORIGIN_CATALOGUE_CANDIDATE": 3,
                "JOB_GRAPH_RELEASE": 4,
                "JOB_SEARCH_CATALOGUE": 2,
                "SERVICE_WORKER": 1,
                "SERVICE_APIS": 7,
            }.items()
        },
    }


@pytest.mark.parametrize(
    ("update", "execute"),
    [
        ("Point the datasets migration job at the new image", "Run the datasets migration job"),
        (
            "Point the presentation migration job at the new image",
            "Run the presentation migration job",
        ),
        (
            "Point the origin catalogue candidate job at the new image",
            "Ensure a compatible origin catalogue is published",
        ),
        (
            "Point the graph release job at the new image",
            "Ensure a compatible graph release is published",
        ),
    ],
)
def test_each_job_moves_to_the_new_image_before_it_executes(update: str, execute: str):
    """A fresh project's jobs start on a placeholder image, so an execute before the update
    would run the placeholder and report success."""
    names = [step.get("name") for step in _steps()]
    update_step = _named(update)
    match = re.search(r"gcloud run jobs update (\S+ \S+ \S+)", update_step["run"])
    assert match is not None
    job = match.group(1)

    assert "--image=" in update_step["run"]
    assert f"gcloud run jobs execute {job}" in _named(execute)["run"]
    assert names.index(update) < names.index(execute)


def test_the_build_fetches_the_public_spec_kit_without_a_credential():
    """The deploy mints no App token and passes the build no secret."""
    workflow = _workflow("deploy.yml")
    assert set(_triggers(workflow)["workflow_call"]) == {"inputs"}
    assert not any(step.get("uses", "").startswith("./.github/actions") for step in _steps())
    assert "secrets" not in _step("image").get("env", {})


_ORIGIN_CHECK = "Check the held ids and the origin catalogue"
_RELEASE_CHECKS = "Check the graph release and the search catalogue"
_ORIGIN = "Ensure a compatible origin catalogue is published"
_GRAPH = "Ensure a compatible graph release is published"
_START_SEARCH = "Start the search catalogue build on the new image"
_WAIT_SEARCH = "Wait for the search catalogue build and verify it"


def test_checks_then_builds_run_before_the_stage_and_the_search_verify_before_traffic():
    """Every job a check or build runs on holds the new image first, both migrations have
    applied before the held id check, the graph release and search catalogue jobs move only once
    the origin catalogue they read is published, and the search catalogue is verified before the
    worker and traffic move."""
    names = [step.get("name") for step in _steps()]
    order = [
        "Run the datasets migration job",
        "Run the presentation migration job",
        "Point the origin catalogue candidate job at the new image",
        _ORIGIN_CHECK,
        _ORIGIN,
        "Point the graph release job at the new image",
        "Point the search catalogue job at the new image",
        _RELEASE_CHECKS,
        _GRAPH,
        _START_SEARCH,
        "Stage the new revision with no traffic",
        "Fail on errors the candidate revision answered while warming",
        _WAIT_SEARCH,
        "Point the datasets worker at the new image",
        "Move traffic to the candidate revision",
    ]
    assert [name for name in names if name in order] == order
    assert _named(_WAIT_SEARCH)["env"]["BUILD"] == "${{ steps.search_build.outputs.execution }}"
    assert _named(_START_SEARCH)["env"]["CHECKS"] == (
        "${{ steps.origin_check.outputs.origin }} ${{ steps.release_checks.outputs.graph }}"
        " ${{ steps.release_checks.outputs.search }}"
    )


# Executions of jobs named by their module, or `build` without one. Each start takes the next
# code of `CODE_<name>` (the last one again when they run out). `nostart` starts nothing, and
# `none` fails with no exit code.
_EXECUTIONS_GCLOUD = """#!/bin/bash
args="$*"
last="${args##*--execution=}"; [ "$last" != "$args" ] || last="${args#*describe }"
case "$args" in
  *"jobs execute"*)
    case "$args" in
      *held_digests*) name=held ;;
      *origin_catalogue.build.verify*) name=origin ;;
      *release.jobs.verify*) name=graph ;;
      *search.catalogue.verify*) name=search ;;
      *) name=build ;;
    esac
    n=$(grep -c "^start $name$" "$GCLOUD_LOG")
    echo "start $name" >> "$GCLOUD_LOG"
    var="CODE_$name"; read -r -a codes <<< "${!var:-0}"
    code="${codes[$n]:-${codes[${#codes[@]}-1]}}"
    [ "$code" != nostart ] || exit 1
    echo "$name-$n-$code" ;;
  *"executions describe"*)
    last="${last%% *}"
    echo "wait $last" >> "$GCLOUD_LOG"
    [ "${last##*-}" = 0 ] && echo 2026-01-01T00:00:00Z,1 || echo 2026-01-01T00:00:00Z, ;;
  *"tasks list"*)
    last="${last%% *}"
    [ "${last##*-}" = none ] || echo "${last##*-}" ;;
esac
"""


def _run_executions(name: str, tmp_path: Path, **env: str):
    """Runs a step's script with the deploy's cloud_run_job.sh and returns the run, the
    executions it started and waited for in order, and its outputs."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "gcloud").write_text(_EXECUTIONS_GCLOUD)
    (bin_dir / "gcloud").chmod(0o755)
    log, output, summary = (tmp_path / part for part in ("gcloud.log", "output", "summary"))
    for file in (log, output, summary):
        file.touch()
    ran = subprocess.run(
        ["bash", "-c", _named(name)["run"]],
        env={
            **dict.fromkeys(_named(name)["env"], "x"),
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "DEPLOY_SCRIPTS": str(_SCRIPT.parent),
            "GCLOUD_LOG": str(log),
            "GITHUB_OUTPUT": str(output),
            "GITHUB_STEP_SUMMARY": str(summary),
            **env,
        },
        capture_output=True,
        text=True,
        check=False,
    )
    outputs = dict(line.split("=", 1) for line in output.read_text().splitlines())
    return ran, log.read_text().splitlines(), outputs


@pytest.mark.parametrize(
    ("held", "origin", "exit_code", "output"),
    [
        ("0", "0", 0, "0"),
        ("3", "0", 0, "0"),
        ("4", "0", 1, "0"),
        ("5", "0", 1, "0"),
        ("none", "0", 1, "0"),
        ("nostart", "0", 1, "0"),
        ("0", "1", 0, "1"),
        ("0", "none", 0, "unread"),
        ("0", "nostart", 0, "unread"),
        (None, "0", 0, "0"),
    ],
    ids=[
        "clean",
        "held-stale",
        "held-unchecked",
        "held-alias-key",
        "held-no-code",
        "held-not-started",
        "origin-unpublished",
        "origin-no-code",
        "origin-not-started",
        "rollback",
    ],
)
def test_the_held_id_and_origin_checks_start_together_and_keep_their_own_verdicts(
    tmp_path: Path, held: str | None, origin: str, exit_code: int, output: str
):
    """Both checks start before the first wait, and both are waited for before the held id check
    can stop the deploy. Stale held ids warn; a check that reports nothing is never a pass. A
    rollback, `held` None, starts no held id check."""
    ran, calls, written = _run_executions(
        _ORIGIN_CHECK,
        tmp_path,
        ROLLBACK="true" if held is None else "false",
        CODE_held=held or "5",
        CODE_origin=origin,
    )

    assert ran.returncode == exit_code, ran.stdout + ran.stderr
    assert written == {"origin": output}
    started = ["start origin"] if held is None else ["start held", "start origin"]
    assert [call for call in calls if call.startswith("start")] == started
    assert calls[: len(started)] == started
    assert bool((tmp_path / "summary").read_text()) is (held == "3")


@pytest.mark.parametrize(
    ("graph", "search", "outputs"),
    [
        ("0", "0", {"graph": "0", "search": "0"}),
        ("4", "3", {"graph": "4", "search": "3"}),
        ("none", "nostart", {"graph": "unread", "search": "unread"}),
    ],
    ids=["published", "unpublished", "unread"],
)
def test_the_graph_and_search_checks_start_together_and_leave_the_verdict_to_later_steps(
    tmp_path: Path, graph: str, search: str, outputs: dict[str, str]
):
    ran, calls, written = _run_executions(
        _RELEASE_CHECKS, tmp_path, CODE_graph=graph, CODE_search=search
    )

    assert ran.returncode == 0, ran.stdout + ran.stderr
    assert written == outputs
    assert calls[:2] == ["start graph", "start search"]


@pytest.mark.parametrize(
    ("checks", "codes", "exit_code", "overlaps"),
    [
        ("0 0 0", {}, 0, True),
        ("0 0 0", {"build": "nostart"}, 0, True),
        ("0 0 4", {"search": "4"}, 0, False),
        ("0 4 0", {}, 0, False),
        ("1 0 0", {}, 0, False),
        ("0 0 unread", {}, 0, False),
        ("  ", {}, 0, False),
        ("0 0 3", {"build": "1", "search": "3"}, 1, False),
        ("0 0 3", {"build": "nostart"}, 0, False),
        ("0 0 3", {"search": "none"}, 1, False),
    ],
    ids=[
        "all-published",
        "build-not-started",
        "other-release",
        "graph-rebuilt",
        "origin-rebuilt",
        "search-unread",
        "no-outputs",
        "nothing-loadable",
        "another-run-published",
        "verify-unread",
    ],
)
def test_the_search_build_overlaps_the_stage_only_over_a_published_catalogue(
    tmp_path: Path, checks: str, codes: dict[str, str], exit_code: int, overlaps: bool
):
    """A candidate staged over an empty root answers 503 on the catalogue route, so without
    three clean checks the step waits for the build and a loadable catalogue."""
    ran, calls, outputs = _run_executions(
        _START_SEARCH,
        tmp_path,
        CHECKS=checks,
        **{f"CODE_{name}": code for name, code in codes.items()},
    )

    assert ran.returncode == exit_code, ran.stdout + ran.stderr
    assert (calls == ["start build"]) is overlaps
    assert ("start search" in calls) is not overlaps
    started = codes.get("build") != "nostart"
    assert outputs["execution"] == (f"build-0-{codes.get('build', '0')}" if started else "")


@pytest.mark.parametrize(
    ("build", "codes", "exit_code", "reruns"),
    [
        ("first-0", "0", 0, 0),
        ("first-1", "0", 0, 0),
        ("", "0", 0, 0),
        ("first-0", "4 0", 0, 1),
        ("first-0", "4 4 0", 0, 2),
        ("first-0", "4 4 4", 1, 2),
        ("first-0", "1", 1, 0),
        ("first-0", "4 5", 1, 1),
        ("first-0", "none", 1, 0),
        ("first-0", "nostart", 1, 0),
    ],
    ids=[
        "clean",
        "build-failed",
        "build-not-started",
        "one-retry",
        "two-retries",
        "mismatch-persists",
        "refused",
        "other-after-retry",
        "no-exit-code",
        "verify-not-started",
    ],
)
def test_the_search_catalogue_step_runs_the_job_again_only_when_verify_exits_4(
    tmp_path: Path, build: str, codes: str, exit_code: int, reruns: int
):
    """The step waits for the build the earlier step started, and verify decides whatever that
    build's status. A release published after the build makes verify exit 4
    (`release_mismatch`), and a later run builds it, so the step runs the job and verify again,
    two more times at most. Another exit stops it at once."""
    ran, calls, _ = _run_executions(_WAIT_SEARCH, tmp_path, BUILD=build, CODE_search=codes)

    assert ran.returncode == exit_code, ran.stdout + ran.stderr
    assert calls[0] == (f"wait {build}" if build else "start search")
    assert calls.count("start build") == reruns
    assert calls.count("start search") == reruns + 1


def test_the_scheduled_origin_catalogue_job_moves_to_the_new_image_right_after_traffic():
    """A job writes only its own image's format root, so the candidate job checks and builds
    the new root before traffic moves, and the scheduled job, which keeps the root the serving
    image reads fresh, moves only once traffic has."""
    names = [step.get("name") for step in _steps()]
    candidate = 'gcloud run jobs {} "${{{{ vars.JOB_ORIGIN_CATALOGUE_CANDIDATE }}}}"'
    point_candidate = "Point the origin catalogue candidate job at the new image"
    ensure = _ORIGIN
    point_scheduled = "Point the scheduled jobs at the staged revision's image"
    move = "Move traffic to the candidate revision"

    assert candidate.format("update") in _named(point_candidate)["run"]
    assert candidate.format("execute") in _named(ensure)["run"]
    assert [
        step.get("name")
        for step in _steps()
        if '"${{ vars.JOB_ORIGIN_CATALOGUE }}"' in step.get("run", "")
    ] == [point_scheduled]
    assert '"${{ vars.JOB_ORIGIN_CATALOGUE }}"' in _named(point_scheduled)["run"]
    # The staged revision's image by digest, the string the decide and reconcile steps compare
    # with the serving revision's image.
    assert "--image=${{ steps.stage.outputs.image }}" in _named(point_scheduled)["run"].replace(
        '"', ""
    )
    assert names.index(point_candidate) < names.index(ensure) < names.index(move)
    assert names.index(point_scheduled) == names.index(move) + 1


_FAKE_GCLOUD = """#!/bin/bash
echo "$*" >> "$GCLOUD_LOG"
case "$*" in
  *verify*) exit "$VERIFY_STATUS" ;;
  *) exit "$BUILD_STATUS" ;;
esac
"""


@pytest.mark.parametrize(
    ("name", "build_status", "verify_status", "status", "executions"),
    [
        (_ORIGIN, 0, 0, 0, ["build", "verify"]),
        (_ORIGIN, 1, 0, 1, ["build"]),
        (_ORIGIN, 0, 1, 1, ["build", "verify"]),
        (_GRAPH, 0, 0, 0, ["build", "verify"]),
        (_GRAPH, 1, 0, 1, ["build"]),
        (_GRAPH, 0, 1, 1, ["build", "verify"]),
    ],
)
def test_a_build_step_builds_once_then_verifies(
    tmp_path: Path,
    name: str,
    build_status: int,
    verify_status: int,
    status: int,
    executions: list[str],
):
    """A failed build, or a failed verify of what it published, stops the deploy."""
    gcloud = tmp_path / "bin" / "gcloud"
    gcloud.parent.mkdir()
    gcloud.write_text(_FAKE_GCLOUD)
    gcloud.chmod(0o755)
    log = tmp_path / "gcloud.log"
    log.touch()
    # The step, with workflow expressions filled in as Actions would.
    step = re.sub(r"\$\{\{[^}]*\}\}", "dev", _named(name)["run"])

    ran = subprocess.run(
        ["bash", "-c", step],
        env={
            "PATH": f"{gcloud.parent}:/usr/bin:/bin",
            "GCLOUD_LOG": str(log),
            "BUILD_STATUS": str(build_status),
            "VERIFY_STATUS": str(verify_status),
        },
        capture_output=True,
        text=True,
        check=False,
    )

    assert ran.returncode == status, ran.stderr
    calls = log.read_text().splitlines()
    assert ["verify" if "verify" in call else "build" for call in calls] == executions
    assert all(call.startswith("run jobs execute") and "--wait" in call for call in calls)


def test_maintenance_job_moves_to_the_new_image_after_both_migrations():
    """Its next run, scheduled or the settle below, finds the schema the new image expects."""
    names = [step.get("name") for step in _steps()]
    update = "Point the datasets maintenance job at the new image"
    run = _named(update)["run"]

    assert 'gcloud run jobs update "${{ vars.JOB_DATASETS_MAINTENANCE }}"' in run
    assert "--image=" in run
    assert names.index("Run the datasets migration job") < names.index(update)
    assert names.index("Run the presentation migration job") < names.index(update)
    worker = names.index("Point the datasets worker at the new image")
    probe = names.index("Fail on errors the candidate revision answered while warming")
    assert names.index(update) < probe < worker


@pytest.mark.parametrize("rollback", ["false", "true"])
@pytest.mark.parametrize("environment", ["dev", "production", "v2"])
def test_v2_and_every_rollback_defer_maintenance_until_the_worker_step(
    tmp_path, environment, rollback
):
    """On v2 and on a rollback the maintenance job moves with the worker, after the probe and
    the second rollback check; elsewhere it moved after the migrations."""
    step = "Point the datasets worker at the new image"
    assert _named(step)["env"]["DEPLOY_ENVIRONMENT"] == "${{ inputs.environment }}"
    assert _named(step)["env"]["ROLLBACK"] == (
        "${{ github.event_name == 'workflow_dispatch' && inputs.rollback }}"
    )
    ran, calls = _run_step(step, tmp_path, DEPLOY_ENVIRONMENT=environment, ROLLBACK=rollback)
    assert ran.returncode == 0, ran.stderr
    expected = ["run services update svc --image=svc"]
    if environment == "v2" or rollback == "true":
        expected.insert(0, "run jobs update svc --image=svc")
    assert calls == expected


def test_the_maintenance_job_settles_then_backfills_once_both_services_run_the_new_image():
    """The previous image writes rows in the old shape, and versions without a description
    record, until both services move, so the settle, the warning rewrite, the warning backfill
    and then the description backfill run after the apis service moves, and they are the
    deploy's only maintenance executions. The settle runs first, so its pin repair waits on
    none of the others."""
    names = [step.get("name") for step in _steps()]
    settle = "Settle rows the previous image wrote"
    rewrite = "Rewrite warnings in an old format"
    warnings = "Backfill warning counts"
    families = "Check every source has a family"
    backfill = "Backfill description records"
    executions = [
        step.get("name")
        for step in _steps()
        if 'jobs execute "${{ vars.JOB_DATASETS_MAINTENANCE }}"' in step.get("run", "")
    ]

    assert executions == [settle, rewrite, warnings, families, backfill]
    assert "--args=settle" in _named(settle)["run"]
    assert "--args=rewrite-warnings" in _named(rewrite)["run"]
    assert "--args=backfill-warnings" in _named(warnings)["run"]
    assert "--args=check-families" in _named(families)["run"]
    assert "--args=backfill-descriptions" in _named(backfill)["run"]
    for name in executions:
        assert "--wait" in _named(name)["run"]
    assert names.index("Move traffic to the candidate revision") < names.index(settle)


@pytest.mark.parametrize(
    ("name", "steps"),
    [
        (
            "JOB_DATASETS_MAINTENANCE",
            [
                "Point the datasets maintenance job at the new image",
                "Settle rows the previous image wrote",
                "Rewrite warnings in an old format",
                "Backfill warning counts",
                "Check every source has a family",
                "Backfill description records",
            ],
        ),
        (
            "JOB_ORIGIN_CATALOGUE_CANDIDATE",
            ["Point the origin catalogue candidate job at the new image"],
        ),
    ],
)
def test_the_upfront_check_refuses_a_deploy_without_a_job_the_steps_need(
    name: str, steps: list[str]
):
    """An environment that does not name the maintenance job or the origin catalogue candidate
    job fails the check before the build, and the steps that use the job carry no guard of
    their own."""
    image = _step("image")
    # The check, with workflow expressions filled in as Actions would.
    check = re.sub(r"\$\{\{[^}]*\}\}", "dev", image["run"])
    assert image["env"]["DEPLOY_ENVIRONMENT"] == "${{ inputs.environment }}"
    env = dict.fromkeys(image["env"], "set") | {"DEPLOY_ENVIRONMENT": "dev", name: ""}
    unset = subprocess.run(
        ["bash", "-c", check],
        env=env | {"PATH": "/usr/bin:/bin", "GITHUB_OUTPUT": "/dev/null"},
        capture_output=True,
        text=True,
        check=False,
    )

    assert unset.returncode == 1
    assert unset.stdout.splitlines() == [
        f"::error::Missing vars.{name} in the 'dev' GitHub Environment."
    ]
    for step in steps:
        assert _named(step)["run"].lstrip().startswith("set -euo pipefail\ngcloud run jobs")


_REVISION = "${{ steps.stage.outputs.revision }}"
_PUSHED = "host/repo/dfo-apis@sha256:aaa"
_INDEX = json.dumps(
    {
        "manifests": [
            {"digest": "sha256:aaa", "platform": {"architecture": "amd64", "os": "linux"}},
            {"digest": "sha256:bbb", "platform": {"architecture": "unknown", "os": "unknown"}},
        ]
    }
)


def test_one_named_revision_is_staged_probed_given_traffic_and_checked():
    """Every deploy runs one order, and each step after the stage acts on the revision it
    named: probe the tag URL, move traffic to it by name, settle and backfill, follow the
    latest revision again without the tag, then check the released image serves."""
    names = [step.get("name") for step in _steps()]

    assert names[-19:] == [
        "Check the store can still take the rollback target",
        "Stage the new revision with no traffic",
        "Warm the candidate revision",
        "Fail on errors the candidate revision answered while warming",
        _WAIT_SEARCH,
        "Check the store can take the rollback target before traffic moves",
        "Point the datasets worker at the new image",
        "Move traffic to the candidate revision",
        "Point the scheduled jobs at the staged revision's image",
        "Settle rows the previous image wrote",
        "Rewrite warnings in an old format",
        "Backfill warning counts",
        "Check every source has a family",
        "Backfill description records",
        "Follow the latest revision again",
        "Check the released image serves",
        "Fail on a failed warning step",
        "Follow the latest revision after a failure",
        "Return every job and the worker to the serving image",
    ]
    for name in ("Warm the candidate revision", "Move traffic to the candidate revision"):
        assert _named(name)["env"]["REVISION"] == _REVISION
    assert _named("Check the released image serves")["env"]["IMAGE"] == (
        "${{ steps.stage.outputs.image }}"
    )


_RECORDING_GCLOUD = """#!/bin/bash
echo "$*" >> "$GCLOUD_LOG"
case "$*" in
  *"revisions describe"*) echo "$REVISION_IMAGE" ;;
  *"traffic[].tag"*) echo "$TAGS" ;;
  *--format=json*) echo "$DESCRIBED" ;;
  *latestCreatedRevisionName*) echo "$LATEST" ;;
esac
"""

# `docker buildx imagetools inspect --raw` prints the pushed image index.
_DOCKER = """#!/bin/bash
echo "$INDEX"
"""


def _run_step(
    name: str, tmp_path: Path, expressions: dict[str, str] | None = None, **env: str
) -> tuple[subprocess.CompletedProcess, list]:
    """Runs a step's script with workflow expressions filled in as Actions would, from
    `expressions` or else as `svc`, against a gcloud that records each call and a docker that
    prints `INDEX`, and returns the gcloud calls without their region and project."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for tool, body in (("gcloud", _RECORDING_GCLOUD), ("docker", _DOCKER)):
        (bin_dir / tool).write_text(body)
        (bin_dir / tool).chmod(0o755)
    log = tmp_path / "gcloud.log"
    log.touch()
    script = _named(name)["run"]
    for expression, value in (expressions or {}).items():
        script = script.replace(f"${{{{ {expression} }}}}", value)
    script = re.sub(r"\$\{\{[^}]*\}\}", "svc", script)
    ran = subprocess.run(
        ["bash", "-c", script],
        env={"PATH": f"{bin_dir}:{os.environ['PATH']}", "GCLOUD_LOG": str(log), **env},
        capture_output=True,
        text=True,
        check=False,
    )
    return ran, [call.split(" --region")[0] for call in log.read_text().splitlines()]


def test_the_digest_step_reads_the_index_and_its_linux_amd64_manifest(tmp_path: Path):
    """It runs right after the build, while the registry login is fresh."""
    output_file = tmp_path / "github_output"
    output_file.touch()
    names = [step.get("name") for step in _steps()]

    ran, _ = _run_step(
        "Read the pushed image's digests",
        tmp_path,
        {"steps.build.outputs.digest": "sha256:index"},
        INDEX=_INDEX,
        IMAGE="host/repo/dfo-apis:abc",
        GITHUB_OUTPUT=str(output_file),
    )

    assert ran.returncode == 0, ran.stderr
    # Cloud Run records the linux/amd64 manifest's digest, so `image` names that one.
    assert output_file.read_text() == (f"digests=sha256:index sha256:aaa\nimage={_PUSHED}\n")
    assert _named("Read the pushed image's digests")["env"] == {
        "IMAGE": "${{ steps.image.outputs.image }}"
    }
    build = next(i for i, step in enumerate(_steps()) if step.get("id") == "build")
    assert names[build + 1] == "Read the pushed image's digests"


@pytest.mark.parametrize(
    ("latest", "image", "exit_code"),
    [
        ("svc-00002-bbb", _PUSHED, 0),
        # An `infra` apply during the update created the latest revision from the previous
        # image, so it is not probed.
        ("svc-00002-bbb", "host/repo/dfo-apis@sha256:old", 1),
        ("", _PUSHED, 1),
    ],
    ids=["pushed-image", "previous-image", "unreadable"],
)
def test_the_stage_step_tags_and_outputs_the_created_revision_only_when_it_runs_the_pushed_image(
    tmp_path: Path, latest: str, image: str, exit_code: int
):
    """The update leaves the template revision unnamed, since `--tag` would name it, and the
    tag goes on the revision the update created once its digest is one the digest step read
    after the build. The stage step reads no registry itself."""
    output_file = tmp_path / "github_output"
    output_file.touch()
    assert "imagetools" not in _named("Stage the new revision with no traffic")["run"]

    ran, calls = _run_step(
        "Stage the new revision with no traffic",
        tmp_path,
        {"steps.pushed.outputs.digests": "sha256:index sha256:aaa"},
        LATEST=latest,
        REVISION_IMAGE=image,
        GITHUB_OUTPUT=str(output_file),
    )

    assert ran.returncode == exit_code, ran.stderr
    released = exit_code == 0
    assert output_file.read_text() == (
        f"revision=svc-00002-bbb\nimage={image}\n" if released else ""
    )
    assert calls == [
        "run services update svc --image=svc --no-traffic",
        "run services describe svc",
        *(["run revisions describe svc-00002-bbb"] if latest else []),
        *(
            ["run services update-traffic svc --update-tags=candidate=svc-00002-bbb"]
            if released
            else []
        ),
    ]


@pytest.mark.parametrize(
    ("step", "call"),
    [
        (
            "Move traffic to the candidate revision",
            "run services update-traffic svc --to-revisions=svc-00002-bbb=100",
        ),
        (
            "Follow the latest revision again",
            "run services update-traffic svc --to-latest --remove-tags=candidate",
        ),
        # The tag stays, so the next run deploys.
        (
            "Follow the latest revision after a failure",
            "run services update-traffic svc --to-latest",
        ),
    ],
)
def test_traffic_moves_by_name_then_follows_the_latest_revision(
    tmp_path: Path, step: str, call: str
):
    ran, calls = _run_step(step, tmp_path, REVISION="svc-00002-bbb")

    assert ran.returncode == 0, ran.stderr
    assert calls == [call]


def test_a_failure_after_the_move_makes_traffic_follow_the_latest_revision():
    """Settle or backfill can fail after traffic is pinned by name, and an `infra` revision
    must still take traffic until the next deploy. A cancelled run leaves traffic as it is,
    since the move may not have reached Cloud Run."""
    step = _named("Follow the latest revision after a failure")

    assert step["if"] == (
        "failure() && steps.move.outcome == 'success' && steps.follow.outcome != 'success'"
    )
    assert _named("Move traffic to the candidate revision")["id"] == "move"
    assert _named("Follow the latest revision again")["id"] == "follow"


_SCHEDULED_JOB = "Point the scheduled jobs at the staged revision's image"


@pytest.mark.parametrize(
    ("scheduled", "rewrite", "backfill", "families", "named"),
    [
        ("success", "success", "success", "success", []),
        ("success", "failure", "success", "success", ["Rewrite warnings in an old format"]),
        ("success", "success", "failure", "success", ["Backfill warning counts"]),
        (
            "success",
            "failure",
            "failure",
            "success",
            ["Rewrite warnings in an old format", "Backfill warning counts"],
        ),
        ("failure", "success", "success", "success", [_SCHEDULED_JOB]),
        ("success", "success", "success", "failure", ["Check every source has a family"]),
    ],
)
def test_a_failed_warning_step_fails_the_run_once_the_release_is_checked(
    scheduled: str, rewrite: str, backfill: str, families: str, named: list[str]
):
    """A warning step that fails leaves the description backfill, the follow step and the
    release check to run, and the step after the release check fails the run naming it. The
    follow step has succeeded by then, so the recovery step after a failure stays idle."""
    rewrite_step = _step("rewrite_warnings")
    backfill_step = _step("backfill_warnings")
    assert rewrite_step["name"] == "Rewrite warnings in an old format"
    assert backfill_step["name"] == "Backfill warning counts"
    scheduled_step = _step("scheduled_job")
    assert scheduled_step["name"] == _SCHEDULED_JOB
    families_step = _step("check_families")
    assert families_step["name"] == "Check every source has a family"
    for step in (scheduled_step, rewrite_step, backfill_step, families_step):
        assert step["continue-on-error"] is True
    names = [step.get("name") for step in _steps()]
    last = _named("Fail on a failed warning step")
    assert names.index("Check the released image serves") + 1 == names.index(last["name"])
    assert last["env"] == {
        "REWRITE_WARNINGS": "${{ steps.rewrite_warnings.outcome }}",
        "BACKFILL_WARNINGS": "${{ steps.backfill_warnings.outcome }}",
        "CHECK_FAMILIES": "${{ steps.check_families.outcome }}",
        "SCHEDULED_JOB": "${{ steps.scheduled_job.outcome }}",
    }

    check = subprocess.run(
        ["bash", "-c", last["run"]],
        env={
            "PATH": "/usr/bin:/bin",
            "SCHEDULED_JOB": scheduled,
            "REWRITE_WARNINGS": rewrite,
            "BACKFILL_WARNINGS": backfill,
            "CHECK_FAMILIES": families,
        },
        capture_output=True,
        text=True,
        check=False,
    )

    assert check.returncode == (1 if named else 0)
    errors = [line for line in check.stdout.splitlines() if line.startswith("::error::")]
    assert [name for name in named if any(f"'{name}'" in line for line in errors)] == named
    assert len(errors) == len(named)


@pytest.mark.parametrize(
    ("entry", "image", "exit_code"),
    [
        ({"percent": 100, "latestRevision": True, "revisionName": "svc-00002-bbb"}, _PUSHED, 0),
        # Traffic follows the latest revision, which `infra` created after the move from the
        # released image.
        ({"percent": 100, "latestRevision": True, "revisionName": "svc-00003-ccc"}, _PUSHED, 0),
        # An `infra` apply that overlapped the deploy put the previous image back.
        (
            {"percent": 100, "latestRevision": True, "revisionName": "svc-00001-aaa"},
            "host/repo/dfo-apis@sha256:old",
            1,
        ),
        # An `infra` apply that refreshed during settle pinned traffic by name again.
        ({"percent": 100, "revisionName": "svc-00002-bbb"}, _PUSHED, 1),
        ({"percent": 50, "latestRevision": True, "revisionName": "svc-00002-bbb"}, _PUSHED, 1),
    ],
    ids=["released", "infra-revision", "previous-image", "pinned", "split"],
)
def test_the_run_fails_unless_the_released_image_serves(
    tmp_path: Path, entry: dict, image: str, exit_code: int
):
    ran, calls = _run_step(
        "Check the released image serves",
        tmp_path,
        IMAGE=_PUSHED,
        REVISION_IMAGE=image,
        DESCRIBED=json.dumps({"status": {"traffic": [entry]}}),
    )

    assert ran.returncode == exit_code, ran.stderr
    assert calls[0] == "run services describe svc"


@pytest.mark.parametrize(
    ("status", "required", "exit_code"),
    [
        ("error", "false", 1),
        ("warm", "true", 0),
        ("forbidden", "false", 0),
        ("slow", "false", 0),
        # Both v2 and production move traffic only on a successful probe.
        ("slow", "true", 1),
        ("unavailable", "true", 1),
        ("error", "true", 1),
        ("", "true", 1),
        ("forbidden", "true", 1),
        # A missing status is not a pass.
        ("", "false", 1),
    ],
)
def test_the_deploy_fails_on_a_warm_error_before_traffic_moves(
    status: str, required: str, exit_code: int
):
    """The warm step calls the candidate revision as the deployer and records its outcome
    without failing; the next step fails the deploy unless the outcome lets traffic move,
    ahead of the traffic step."""
    warm = _step("warm")
    assert warm["run"].strip() == '"$DEPLOY_SCRIPTS/deploy_warm.sh"'
    assert warm["env"]["SERVICE"] == "${{ vars.SERVICE_APIS }}"
    assert warm["env"]["DEPLOYER"] == "${{ secrets.WIF_SA }}"
    assert warm["env"]["PROBE_TAG"] == "candidate"
    assert (
        warm["env"]["ROLLBACK"]
        == "${{ github.event_name == 'workflow_dispatch' && inputs.rollback }}"
    )
    assert (
        warm["env"]["REQUIRE_PROBE"]
        == "${{ inputs.environment == 'production' || inputs.environment == 'v2' }}"
    )
    assert "continue-on-error" not in warm

    last = _named("Fail on errors the candidate revision answered while warming")
    assert last["env"]["WARM_STATUS"] == "${{ steps.warm.outputs.status }}"
    assert last["env"]["REQUIRE_PROBE"] == warm["env"]["REQUIRE_PROBE"]
    check = subprocess.run(
        ["bash", "-c", last["run"]],
        env={"PATH": "/usr/bin:/bin", "WARM_STATUS": status, "REQUIRE_PROBE": required},
        capture_output=True,
        text=True,
        check=False,
    )
    assert check.returncode == exit_code


def test_decide_step_runs_gcloud_describe_and_git_diff_and_gates_every_later_step():
    """The decide step reads the service and gates every later step on `deploy=true`, so a
    run that deploys runs every step in order and a run that stopped part-way is recovered by
    the next one from the start. Only the recovery step after a failure runs on another
    condition."""
    decide = _step("decide")
    assert decide["run"].strip() == '"$DEPLOY_SCRIPTS/deploy_decide.sh"'
    assert decide["env"]["TARGET"] == "${{ steps.target.outputs.sha }}"

    script = _SCRIPT.read_text()
    assert "gcloud run services describe" in script
    assert "git diff --quiet" in script
    assert "exit 1" in script, "an empty or failed describe call is a hard failure"

    steps = _steps()
    later = steps[steps.index(decide) + 1 :]
    assert len(later) == 40
    rollback = " && github.event_name == 'workflow_dispatch' && inputs.rollback"
    forward = " && !(github.event_name == 'workflow_dispatch' && inputs.rollback)"
    for step in later:
        if step.get("name") not in (
            "Follow the latest revision after a failure",
            _RETURN_JOBS,
        ):
            guard = "steps.decide.outputs.deploy == 'true'" + {
                "Point the datasets maintenance job at the new image": (
                    " && inputs.environment != 'v2'" + forward
                ),
                "Check the store can take the rollback target": rollback,
                "Check the store can still take the rollback target": rollback,
                "Check the store can take the rollback target before traffic moves": rollback,
                "Check the serving image can run beside the new migrations": forward,
                "Point the datasets migration job at the new image": forward,
                "Run the datasets migration job": forward,
                "Point the presentation migration job at the new image": forward,
                _ORIGIN: " && steps.origin_check.outputs.origin != '0'",
                _GRAPH: " && steps.release_checks.outputs.graph != '0'",
                "Run the presentation migration job": forward,
            }.get(step.get("name"), "")
            assert step["if"] == guard, step


_SCHEDULED_JOBS = "${{ vars.JOB_ORIGIN_CATALOGUE }} ${{ vars.JOB_GRAPH_RELEASE }} ${{ vars.JOB_SEARCH_CATALOGUE }}"


def test_the_scheduled_jobs_follow_the_serving_image_before_anything_moves():
    """A run that stopped or failed after the traffic move leaves the origin catalogue job
    behind, and a run whose runner was lost before it leaves the graph release and search
    catalogue jobs on the new image, so the step after the decide step points each at the
    serving image before the build, and the decide step reads the same jobs, and the reference
    gate job, which moves only after traffic, to tell a finished deploy from one that left a job
    behind."""
    steps = _steps()
    decide = _step("decide")
    reconcile = _step("reconcile")

    assert steps.index(reconcile) == steps.index(decide) + 1
    assert reconcile["run"].strip() == '"$DEPLOY_SCRIPTS/deploy_reconcile.sh"'
    assert reconcile["env"] == {
        "SERVICE": "${{ vars.SERVICE_APIS }}",
        "JOBS": _SCHEDULED_JOBS,
        "REGION": "${{ vars.REGION }}",
        "PROJECT_ID": "${{ vars.PROJECT_ID }}",
    }
    assert "continue-on-error" not in reconcile
    assert decide["env"]["JOBS"] == _SCHEDULED_JOBS + " ${{ vars.JOB_DATASETS_REFERENCE_GATE }}"


_RETURN_JOBS = "Return every job and the worker to the serving image"
_MOVE = "Move traffic to the candidate revision"


@pytest.mark.parametrize(
    ("update", "execute"),
    [
        (
            "Point the graph release job at the new image",
            "Ensure a compatible graph release is published",
        ),
        (
            "Point the search catalogue job at the new image",
            _RELEASE_CHECKS,
        ),
    ],
)
def test_the_graph_release_and_search_catalogue_jobs_move_before_their_runs_and_traffic(
    update: str, execute: str
):
    """Both scheduled jobs move to the pushed image by its linux/amd64 manifest digest before
    their verify and build run on them, and before traffic moves."""
    names = [step.get("name") for step in _steps()]
    run = _named(update)["run"]

    assert "--image=${{ steps.pushed.outputs.image }}" in run.replace('"', "")
    assert names.index(update) < names.index(execute) < names.index(_MOVE)


@pytest.mark.parametrize("gate", [True, False], ids=["gate-named", "gate-unset"])
@pytest.mark.parametrize(
    "recorded",
    [_PUSHED, "host/repo/dfo-apis@sha256:index"],
    ids=["manifest-digest", "index-digest"],
)
def test_a_finished_deploy_leaves_every_scheduled_job_on_the_revisions_own_image(
    tmp_path: Path, recorded: str, gate: bool
):
    """The decide step compares each scheduled job's image with the string the serving
    revision records. The step after the traffic move points all three scheduled jobs at
    the staged revision's image, so whichever digest Cloud Run recorded, the graph release
    and search catalogue jobs, which took the manifest digest earlier, end on that string.
    The reference gate job, from the placeholder image a fresh project starts with, ends on
    it too, and an environment that names no gate job updates none and says so."""
    step = _named("Point the scheduled jobs at the staged revision's image")
    names = [s.get("name") for s in _steps()]
    assert names.index(step["name"]) == names.index(_MOVE) + 1

    jobs = {
        "origin-catalogue": "host/repo/dfo-apis@sha256:old",
        "graph-release": _PUSHED,
        "search-catalogue": _PUSHED,
    }
    if gate:
        jobs["datasets-reference-gate"] = "gcr.io/cloudrun/hello"
    state = cloud_run_fake.install(tmp_path / "bin", service={}, revisions={}, jobs=jobs)
    run = step["run"]
    if not gate:
        run = run.replace("${{ vars.JOB_DATASETS_REFERENCE_GATE }}", "")
    run = re.sub(
        r"\$\{\{ vars\.JOB_(\w+) \}\}",
        lambda m: m.group(1).lower().replace("_", "-"),
        run,
    ).replace("${{ steps.stage.outputs.image }}", recorded)
    run = re.sub(r"\$\{\{ vars\.\w+ \}\}", "x", run)
    ran = subprocess.run(
        ["bash", "-c", run],
        env={**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        check=False,
    )

    assert ran.returncode == 0, ran.stdout + ran.stderr
    assert cloud_run_fake.read(state)["jobs"] == dict.fromkeys(jobs, recorded)
    skipped = "::notice::vars.JOB_DATASETS_REFERENCE_GATE is unset"
    assert (skipped in ran.stdout) is not gate


def _repointed_before_the_move(rollback: bool) -> set[str]:
    """Every job and service a deploy or a rollback points at the new image before traffic
    moves: the update sites in the steps that run on that route, and the migration jobs the
    compatibility check of a deploy points at its image, without the apis service."""
    names = [step.get("name") for step in _steps()]
    moved: set[str] = set()
    for step in _steps()[: names.index(_MOVE)]:
        guard = step.get("if", "")
        on_rollback = "!(github.event_name == 'workflow_dispatch' && inputs.rollback)" not in guard
        on_forward = " && inputs.rollback" not in guard.replace(
            "!(github.event_name == 'workflow_dispatch' && inputs.rollback)", ""
        )
        if not (on_rollback if rollback else on_forward):
            continue
        if step.get("id") == "reconcile":
            continue  # points the scheduled jobs at the serving image
        moved |= set(
            re.findall(
                r'gcloud run (?:jobs|services) update "\$\{\{ vars\.(\w+) \}\}"',
                step.get("run", ""),
            )
        )
        if step.get("run") == '"$DEPLOY_SCRIPTS/deploy_compatibility.sh"' and not rollback:
            moved |= {
                re.fullmatch(r"\$\{\{ vars\.(\w+) \}\}", step["env"][key]).group(1)
                for key in ("JOB_DATASETS", "JOB_PRESENTATION")
            }
    # The stage step creates a revision that takes no traffic until the move.
    return moved - {"SERVICE_APIS"}


@pytest.mark.parametrize("rollback", [False, True], ids=["deploy", "rollback"])
def test_a_run_that_stops_before_traffic_moves_returns_everything_it_moved(rollback: bool):
    """A run that fails or is cancelled before the move returns every job and service it
    pointed at the new image, so the image that serves runs everything again. The two migration
    jobs stay, since a rollback's check runs in the newest image deployed. On a rollback
    only the three artefact jobs, which hold no store credential, move to the target before
    the second check; the staged revision, whose startup writes to the store, comes after it."""
    restore = _named(_RETURN_JOBS)
    names = [step.get("name") for step in _steps()]
    assert restore["if"] == (
        "(failure() || cancelled()) && steps.decide.outputs.deploy == 'true'"
        " && steps.move.outcome != 'success'"
    )
    assert names.index(_RETURN_JOBS) > names.index(_MOVE)
    returned = set(re.findall(r"vars\.(\w+)", restore["env"]["JOBS"]))
    returned.add(re.fullmatch(r"\$\{\{ vars\.(\w+) \}\}", restore["env"]["WORKER"]).group(1))

    kept = {"JOB_DATASETS_MIGRATE", "JOB_PRESENTATION_MIGRATE"}
    assert _repointed_before_the_move(rollback) - kept <= returned
    assert _repointed_before_the_move(rollback) & kept == (set() if rollback else kept)
    assert returned == (_repointed_before_the_move(False) | _repointed_before_the_move(True)) - kept
    if rollback:
        second = names.index("Check the store can still take the rollback target")
        early = set()
        for step in _steps()[:second]:
            if "!(github.event_name == 'workflow_dispatch' && inputs.rollback)" in step.get(
                "if", ""
            ):
                continue
            early |= set(
                re.findall(
                    r'gcloud run (?:jobs|services) update "\$\{\{ vars\.(\w+) \}\}"',
                    step.get("run", ""),
                )
            )
        assert early == {
            "JOB_ORIGIN_CATALOGUE_CANDIDATE",
            "JOB_GRAPH_RELEASE",
            "JOB_SEARCH_CATALOGUE",
        }
        assert early <= returned


@pytest.mark.parametrize("reconcile", [0, 1], ids=["jobs-returned", "a-job-failed"])
@pytest.mark.parametrize("worker_step", ["skipped", "success", "failure"])
def test_the_return_step_returns_the_jobs_and_a_moved_worker(
    tmp_path: Path, worker_step: str, reconcile: int
):
    """The worker goes back even when a job could not, and the step then fails."""
    restore = _named(_RETURN_JOBS)
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "deploy_reconcile.sh").write_text(
        f'#!/bin/bash\necho "reconcile $JOBS" >> "$GCLOUD_LOG"\nexit {reconcile}\n'
    )
    (scripts / "serving_image.sh").write_text("#!/bin/bash\necho host/repo/dfo-apis@sha256:old\n")
    for script in scripts.iterdir():
        script.chmod(0o755)
    env = {
        name: re.sub(r"\$\{\{ vars\.(\w+) \}\}", lambda m: m.group(1).lower(), value)
        for name, value in restore["env"].items()
        if not value.startswith("${{ steps.")
    }
    ran, calls = _run_step(
        _RETURN_JOBS,
        tmp_path,
        DEPLOY_SCRIPTS=str(scripts),
        WORKER_STEP=worker_step,
        STAGE_STEP="skipped",
        **env,
    )

    assert ran.returncode == reconcile, ran.stdout + ran.stderr
    assert calls[0] == (
        "reconcile job_graph_release job_search_catalogue job_origin_catalogue_candidate"
        " job_datasets_maintenance"
    )
    worker = ["run services update service_worker --image=host/repo/dfo-apis@sha256:old"]
    assert calls[1:] == ([] if worker_step == "skipped" else worker)


@pytest.mark.parametrize(
    ("stage_step", "tags", "removed"),
    [
        pytest.param("failure", "candidate;", True, id="tagged"),
        pytest.param("success", ";prod,candidate", True, id="tagged-among-others"),
        pytest.param("success", ";", False, id="untagged"),
        pytest.param("skipped", "candidate;", False, id="not-staged"),
    ],
)
def test_the_return_step_removes_the_candidate_tag_a_stopped_run_left(
    tmp_path: Path, stage_step: str, tags: str, removed: bool
):
    """A refused or failed run leaves its staged revision without a URL of its own."""
    restore = _named(_RETURN_JOBS)
    assert restore["env"]["STAGE_STEP"] == "${{ steps.stage.outcome }}"
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "deploy_reconcile.sh").write_text("#!/bin/bash\n")
    (scripts / "deploy_reconcile.sh").chmod(0o755)
    env = {
        name: re.sub(r"\$\{\{ vars\.(\w+) \}\}", lambda m: m.group(1).lower(), value)
        for name, value in restore["env"].items()
        if not value.startswith("${{ steps.")
    }
    ran, calls = _run_step(
        _RETURN_JOBS,
        tmp_path,
        DEPLOY_SCRIPTS=str(scripts),
        WORKER_STEP="skipped",
        STAGE_STEP=stage_step,
        TAGS=tags,
        **env,
    )

    assert ran.returncode == 0, ran.stdout + ran.stderr
    removal = "run services update-traffic service_apis --remove-tags=candidate"
    assert (removal in calls) is removed


def test_a_deploy_that_stops_before_traffic_moves_returns_each_job_as_it_was(tmp_path: Path):
    """The serving image may name a job's module otherwise, so the args go back with the image."""
    restore = _named(_RETURN_JOBS)
    serving = "host/repo/dfo-apis@sha256:old"
    names = re.findall(r"vars\.JOB_(\w+)", restore["env"]["JOBS"])
    jobs = {name.lower().replace("_", "-"): serving for name in [*names, "ORIGIN_CATALOGUE"]}
    args = {
        "graph-release": ["-m", "graph_release.job"],
        "origin-catalogue-candidate": ["-m", "origin_catalogue.job"],
    }
    state = cloud_run_fake.install(
        tmp_path / "bin",
        service={
            "spec": {"traffic": [{"percent": 100, "revisionName": "svc-00001-aaa"}]},
            "status": {"traffic": [{"percent": 100, "revisionName": "svc-00001-aaa"}]},
        },
        revisions={"svc-00001-aaa": serving, "svc-00002-bbb": _PUSHED},
        jobs=jobs,
        args=args,
    )

    def filled(text: str) -> str:
        text = re.sub(
            r"\$\{\{ vars\.JOB_(\w+) \}\}",
            lambda m: m.group(1).lower().replace("_", "-"),
            text,
        ).replace("${{ runner.temp }}", str(tmp_path))
        return re.sub(r"\$\{\{ steps\.\w+\.outputs\.image \}\}", _PUSHED, text)

    def run(script: str, step: dict) -> None:
        ran = subprocess.run(
            ["bash", "-c", re.sub(r"\$\{\{ vars\.\w+ \}\}", "x", filled(script))],
            env={
                **os.environ,
                **{name: filled(value) for name, value in step.get("env", {}).items()},
                "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}",
                "RUNNER_TEMP": str(tmp_path),
                "DEPLOY_SCRIPTS": str(_SCRIPT.parent),
            },
            capture_output=True,
            text=True,
            check=False,
        )
        assert ran.returncode == 0, ran.stdout + ran.stderr

    order = [step.get("name") for step in _steps()]
    record = order.index("Record the args of the jobs")
    assert order.index("Point the scheduled jobs at the serving image") < record
    first = min(
        i for i, step in enumerate(_steps()) if "gcloud run jobs update" in step.get("run", "")
    )
    assert record < first
    run(_named("Record the args of the jobs")["run"], _named("Record the args of the jobs"))
    for name in (
        "Point the origin catalogue candidate job at the new image",
        "Point the graph release job at the new image",
        "Point the search catalogue job at the new image",
    ):
        run(_named(name)["run"], {})
    moved = cloud_run_fake.read(state)
    assert moved["jobs"]["graph-release"] == _PUSHED
    assert moved["args"]["graph-release"] != args["graph-release"]

    run('"$DEPLOY_SCRIPTS/deploy_reconcile.sh"', restore)

    after = cloud_run_fake.read(state)
    assert after["jobs"] == jobs
    assert {job: given for job, given in after["args"].items() if given} == args


def test_a_job_whose_args_cannot_be_read_leaves_no_record(tmp_path: Path):
    """An empty record would reset the job's args when the run returns it."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "gcloud").write_text("#!/bin/bash\nexit 1\n")
    (bin_dir / "gcloud").chmod(0o755)
    ran = subprocess.run(
        ["bash", "-c", _named("Record the args of the jobs")["run"]],
        env={
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "RUNNER_TEMP": str(tmp_path),
            "DEPLOY_SCRIPTS": str(_SCRIPT.parent),
            "JOBS": "graph-release",
            "REGION": "r",
            "PROJECT_ID": "p",
        },
        capture_output=True,
        check=False,
    )

    assert ran.returncode != 0
    assert list((tmp_path / "job-args").iterdir()) == []


def test_the_datasets_worker_moves_after_the_probe_and_before_traffic():
    """The probe calls no route that reaches the worker, so a failed probe leaves the worker on
    the serving image."""
    names = [step.get("name") for step in _steps()]

    assert (
        names.index("Fail on errors the candidate revision answered while warming") + 3
        == names.index("Point the datasets worker at the new image")
        == names.index("Move traffic to the candidate revision") - 1
    )


def test_decide_step_forces_deploy_on_workflow_dispatch():
    """Without FORCE, the decide step's live-vs-target comparison can decide a dispatched commit
    needs no deploy, which defeats dispatch's purpose of forcing a redeploy."""
    assert _step("decide")["env"]["FORCE"] == "${{ github.event_name == 'workflow_dispatch' }}"


def test_no_paths_filter_or_parent_resolution_remain():
    """Deployment decisions compare the target with the commit Cloud Run serves."""
    for step in _steps():
        assert not step.get("uses", "").startswith("dorny/paths-filter")

    step_ids = {step.get("id") for step in _steps()}
    assert not step_ids & {"parent", "tip", "filter", "commit"}


def test_docker_context_only_allows_named_data_files():
    rules = (_WORKFLOWS.parents[1] / ".dockerignore").read_text().splitlines()
    active = [rule.strip() for rule in rules if rule.strip() and not rule.startswith("#")]
    assert active[0] == "**"
    for rule in active[1:]:
        assert rule.startswith("!")
        if rule in {
            "!src/**/*.py",
            "!src/**/*.sql",
            "!src/**/*.md",
            "!packages/dfo-analysis-engine/src/**/*.py",
            "!packages/dfo-data-tools/src/**/*.py",
            # Every v2 client scenario the generator writes, so a new one needs no edit here.
            "!packages/client-contract/src/dfo_client_contract/scenarios-v2/*.json",
        }:
            continue
        path = rule[1:]
        assert not set("*?[]") & set(path)
        assert (_WORKFLOWS.parents[1] / path).is_file()
        assert "gha-creds-" not in path and "application_default_credentials" not in path


@pytest.mark.skipif(not shutil.which("docker"), reason="requires Docker BuildKit")
def test_deploy_auth_files_stay_out_of_the_docker_context(tmp_path: Path):
    """Build only empty stand-ins. Compare Docker's actual output with the package inputs."""
    root = _WORKFLOWS.parents[1]
    context = tmp_path / "context"
    context.mkdir()
    shutil.copyfile(root / ".dockerignore", context / ".dockerignore")
    (context / "Dockerfile").write_text("FROM scratch\nCOPY . /\n")
    required = set(
        subprocess.check_output(
            [
                "git",
                "ls-files",
                "src",
                "contract/identity-v2/definition.schema.json",
                "packages/*/src/*",
                "packages/*/pyproject.toml",
                "packages/*/README.md",
                "README.md",
                "LICENSE",
                ".python-version",
                "pyproject.toml",
                "uv.lock",
                "log-config.json",
                "scripts/warm_resolvekit_cache.py",
            ],
            cwd=root,
            text=True,
        ).splitlines()
    )
    font_inputs = {
        "src/dfo_apis/v2/fonts/DejaVuSans.ttf",
        "src/dfo_apis/v2/fonts/LICENSE-DejaVuSans.md",
    }
    assert all((root / path).is_file() for path in font_inputs)
    required.update(font_inputs)
    excluded = {
        f"{folder}{name}"
        for folder in ("", "nested/", "src/dfo_apis/", "packages/dfo-data-tools/src/")
        for name in (
            "gha-creds-0123456789abcdef.json",
            "application_default_credentials.json",
            "other.json",
            ".env",
            "private.pem",
        )
    }
    for path in required | excluded:
        file = context / path
        file.parent.mkdir(parents=True, exist_ok=True)
        if path == "src/dfo_apis/stores/specs/definition.schema.json":
            file.symlink_to((root / path).readlink())
        else:
            file.touch()
    output = tmp_path / "output"
    subprocess.run(
        ["docker", "build", "--network=none", "--output", f"type=local,dest={output}", "."],
        cwd=context,
        check=True,
    )
    assert {str(p.relative_to(output)) for p in output.rglob("*") if p.is_file()} == required
