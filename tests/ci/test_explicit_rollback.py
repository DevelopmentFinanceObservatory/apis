"""Exercise both migration steps with a local stand-in for gcloud."""

import subprocess
from pathlib import Path

import pytest
import yaml

_WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"


@pytest.mark.parametrize("environment", ["dev", "prod"])
def test_dispatch_defaults_to_strict_migrations(environment):
    workflow = yaml.safe_load((_WORKFLOWS / f"deploy-{environment}.yml").read_text())
    option = workflow[True]["workflow_dispatch"]["inputs"]["rollback"]
    assert option["type"] == "boolean"
    assert option["default"] is False
    target = workflow[True]["workflow_dispatch"]["inputs"]["target_sha"]
    assert (target["type"], target["default"]) == ("string", "")


@pytest.mark.parametrize(
    ("store", "module"), [("datasets", "stores.database"), ("presentation", "presentation.store")]
)
@pytest.mark.parametrize("rollback", ["true", "false"])
def test_execution_override_is_explicit_and_ephemeral(store, module, rollback):
    workflow = yaml.safe_load((_WORKFLOWS / "deploy.yml").read_text())
    step = next(
        step
        for job in workflow["jobs"].values()
        for step in job.get("steps", [])
        if step.get("name") == f"Run the {store} migration job"
    )
    assert (
        step["env"]["ROLLBACK"]
        == "${{ github.event_name == 'workflow_dispatch' && inputs.rollback }}"
    )
    script = step["run"]
    for var in (f"JOB_{store.upper()}_MIGRATE", "REGION", "PROJECT_ID"):
        script = script.replace("${{ vars." + var + " }}", var)
    result = subprocess.run(
        ["bash", "-c", 'gcloud() { echo "$@"; }\n' + script],
        env={"ROLLBACK": rollback},
        check=True,
        capture_output=True,
        text=True,
    )
    args = result.stdout.split()
    assert args[:4] == ["run", "jobs", "execute", f"JOB_{store.upper()}_MIGRATE"]
    assert "--wait" in args
    assert [a for a in args if a.startswith("--args")] == (
        [f"--args=-m,dfo_apis.{module}.migrate,verify-rollback"] if rollback == "true" else []
    )


@pytest.mark.parametrize("refusal", ["", "JOB_DATASETS_MIGRATE", "JOB_PRESENTATION_MIGRATE"])
def test_both_stores_are_rechecked_after_the_switch_only_on_rollback(refusal):
    workflow = yaml.safe_load((_WORKFLOWS / "deploy.yml").read_text())
    steps = [step for job in workflow["jobs"].values() for step in job.get("steps", [])]
    names = [step.get("name") for step in steps]
    again = steps[names.index("Verify both stores again after the rollback switch")]
    assert (
        again["if"]
        == "steps.decide.outputs.deploy == 'true' && github.event_name == 'workflow_dispatch'"
        " && inputs.rollback"
    )
    for moved in (
        "Point the datasets worker at the new image",
        "Move traffic to the candidate revision",
        "Point the scheduled jobs at the staged revision's image",
    ):
        assert names.index(moved) < names.index(again["name"])
    script = again["run"]
    for var in ("JOB_DATASETS_MIGRATE", "JOB_PRESENTATION_MIGRATE", "REGION", "PROJECT_ID"):
        script = script.replace("${{ vars." + var + " }}", var)
    result = subprocess.run(
        ["bash", "-c", 'gcloud() { echo "$@"; [[ "$4" != "$REFUSE" ]]; }\n' + script],
        env={"REFUSE": refusal},
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == (1 if refusal else 0)
    expected = [("JOB_DATASETS_MIGRATE", "stores.database")]
    if refusal != "JOB_DATASETS_MIGRATE":
        expected.append(("JOB_PRESENTATION_MIGRATE", "presentation.store"))
    for line, (job, module) in zip(result.stdout.splitlines(), expected, strict=True):
        args = line.split()
        assert args[:4] == ["run", "jobs", "execute", job]
        assert "--wait" in args
        assert f"--args=-m,dfo_apis.{module}.migrate,verify-rollback" in args
