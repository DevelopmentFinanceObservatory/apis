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
        == "${{ github.event_name == 'workflow_dispatch' && github.event.inputs.rollback == 'true' }}"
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
