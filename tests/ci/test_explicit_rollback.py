"""The dispatch inputs and the one compatibility check every forward deploy and rollback runs."""

import re
from pathlib import Path

import pytest
import yaml

_ROOT = Path(__file__).resolve().parents[2]
_WORKFLOWS = _ROOT / ".github" / "workflows"
_CHECK = '"$DEPLOY_SCRIPTS/deploy_compatibility.sh"'


def _load(name: str) -> dict:
    return yaml.safe_load((_WORKFLOWS / name).read_text())


def _steps() -> list[dict]:
    return _load("deploy.yml")["jobs"]["deploy"]["steps"]


@pytest.mark.parametrize("caller", ["deploy-dev.yml", "deploy-prod.yml", "deploy-v2.yml"])
def test_every_caller_offers_one_typed_override_and_passes_it_on(caller):
    workflow = _load(caller)
    inputs = workflow[True]["workflow_dispatch"]["inputs"]
    assert inputs["rollback"]["type"] == "boolean"
    assert inputs["rollback"]["default"] is (caller == "deploy-v2.yml")
    assert inputs["target_sha"]["type"] == "string"
    override = inputs["override_compatibility"]
    assert (override["type"], override["default"]) == ("string", "")
    assert not {name for name in inputs if "skip" in name}
    called = workflow["jobs"]["deploy"]["with"]
    assert called["override_compatibility"] == "${{ inputs.override_compatibility || '' }}"
    shared = _load("deploy.yml")[True]["workflow_call"]["inputs"]["override_compatibility"]
    assert (shared["type"], shared["default"]) == ("string", "")


def test_the_check_runs_in_the_newer_image_on_every_path():
    """A forward deploy checks in the incoming image before either migration runs; a rollback
    names no image, so the script takes the newest one deployed, three times. No check continues on error, so exits 3, 4 and 5
    all stop the job."""
    steps = _steps()
    checks = [step for step in steps if step.get("run") == _CHECK]
    assert [step["id"] for step in checks] == [
        "rollback_check",
        "forward_check",
        "rollback_check_again",
        "rollback_check_last",
    ]
    forward = checks[1]
    assert forward["env"]["MODE"] == "forward"
    assert forward["env"]["CHECKER"] == "${{ steps.image.outputs.image }}"
    assert forward["if"] == (
        "steps.decide.outputs.deploy == 'true'"
        " && !(github.event_name == 'workflow_dispatch' && inputs.rollback)"
    )
    names = [step.get("name") for step in steps]
    pushed = next(i for i, step in enumerate(steps) if step.get("id") == "pushed")
    assert pushed < steps.index(forward) < names.index("Run the datasets migration job")
    assert names.index("Run the datasets migration job") < names.index(
        "Run the presentation migration job"
    )
    for step in checks:
        assert "continue-on-error" not in step
        for var in ("JOB_DATASETS_MIGRATE", "JOB_PRESENTATION_MIGRATE", "SERVICE_APIS"):
            assert "${{ vars." + var + " }}" in step["env"].values()


def test_no_step_runs_the_older_images_migrate_cli():
    """The target's migrate CLI never runs: no step or script names the commands only an older
    image's check answered, and the migration jobs execute only on a forward deploy. The held id
    check is the one step that starts a migration job through cloud_run_job.sh. The step
    starts no migration job on a rollback (test_deploy_workflows.py runs it)."""
    texts = [(_WORKFLOWS / "deploy.yml").read_text()]
    scripts = (_ROOT / ".github" / "scripts").iterdir()
    texts += [p.read_text() for p in scripts if p.is_file() and p.suffix in {".sh", ".py"}]
    for text in texts:
        assert not re.search(r"verify-rollback|verify-forward|rollback_preflight|FLOOR_", text)
    executes = 0
    starters = []
    for step in _steps():
        run = step.get("run", "")
        if re.search(r"jobs execute \"\$\{\{ vars\.JOB_(DATASETS|PRESENTATION)_MIGRATE", run):
            executes += 1
            assert "!(github.event_name == 'workflow_dispatch' && inputs.rollback)" in step["if"]
        if "cloud_run_job.sh" in run and re.search(
            r"JOB_(DATASETS|PRESENTATION)_MIGRATE", f"{run} {step.get('env')}"
        ):
            starters.append(step)
    assert executes == 2
    assert [step["id"] for step in starters] == ["origin_check"]
    assert starters[0]["env"]["ROLLBACK"] == (
        "${{ github.event_name == 'workflow_dispatch' && inputs.rollback }}"
    )


def test_the_first_deploy_over_a_pre_v2_serving_image_needs_no_override():
    """A push deploys with an empty override. test_rollback_route.py runs the forward check
    over a pre-v2 serving commit."""
    forward = next(step for step in _steps() if step.get("id") == "forward_check")
    assert forward["env"]["OVERRIDE"] == (
        "${{ github.event_name == 'workflow_dispatch' && inputs.override_compatibility || '' }}"
    )
