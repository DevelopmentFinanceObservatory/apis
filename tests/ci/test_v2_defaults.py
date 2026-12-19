import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest

from dfo_apis.datasets.serving.builds.keeping import keeping_enabled
from dfo_apis.datasets.serving.builds.permanent_bytes import PermanentBytesSettings
from dfo_apis.presentation.shares.door import answer_shares_enabled
from dfo_apis.search.runtime.response_cache import reduced_cache_layers
from dfo_apis.stores.database.component_live import ComponentWriteSettings, scheduling_enabled
from dfo_apis.stores.specs.runtime import IdentitySettings
from dfo_data_tools.platform.memo import memo_enabled
from scripts.check_migration_numbers import check
from search.engine.definition_rows import definition_rows_enabled


@pytest.mark.parametrize(
    ("setting", "enabled", "on"),
    [
        pytest.param("DFO_V2_ANSWER_MEMO", memo_enabled, "true", id="answer-memo"),
        pytest.param("DFO_V2_KEEPING", keeping_enabled, "true", id="keeping"),
        pytest.param("DFO_SEARCH_CACHE_LAYERS", reduced_cache_layers, "reduced", id="cache-layers"),
        pytest.param(
            "DFO_V2_IDENTITY", lambda: IdentitySettings().v2_identity, "true", id="identity"
        ),
        pytest.param(
            "DFO_V2_DEFINITION_ROWS", definition_rows_enabled, "true", id="definition-rows"
        ),
        pytest.param("DFO_V2_ANSWER_SHARES", answer_shares_enabled, "true", id="answer-shares"),
        pytest.param("DFO_V2_COMPONENT_WRITES", scheduling_enabled, "true", id="component-writes"),
    ],
)
def test_v2_production_defaults(
    monkeypatch: pytest.MonkeyPatch, setting: str, enabled: Callable[[], bool], on: str
) -> None:
    monkeypatch.delenv(setting, raising=False)
    assert enabled() is False
    monkeypatch.setenv(setting, on)
    assert enabled() is True


def test_permanent_bytes_budget_defaults_to_500_gb(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATASETS_PERMANENT_BYTES_BUDGET", raising=False)
    assert PermanentBytesSettings().permanent_bytes_budget == 500_000_000_000
    monkeypatch.setenv("DATASETS_PERMANENT_BYTES_BUDGET", "100")
    assert PermanentBytesSettings().permanent_bytes_budget == 100


_V2_MOUNTS = {
    "DFO_V2_MOUNT_SERVICE": "service",
    "DFO_V2_MOUNT_DATASETS": "datasets",
    "DFO_V2_MOUNT_JOBS": "jobs",
    "DFO_V2_MOUNT_SEARCH": "search",
    "DFO_V2_MOUNT_GRAPH": "graph",
    "DFO_V2_MOUNT_COMPONENTS": "components",
}


@pytest.mark.parametrize(("setting", "group"), sorted(_V2_MOUNTS.items()))
def test_v2_route_groups_mount_only_when_set(
    monkeypatch: pytest.MonkeyPatch, setting: str, group: str
) -> None:
    from dfo_apis.app import v2_route_groups

    for name in _V2_MOUNTS:
        monkeypatch.delenv(name, raising=False)
    assert v2_route_groups() == ()
    monkeypatch.setenv(setting, "true")
    assert v2_route_groups() == (group,)


def test_visitor_token_verification_defaults_to_no_trusted_issuer_or_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dfo_apis.v2.access import TokenSettings

    for name in ("ISSUER", "AUDIENCE", "KEYS_FILE"):
        monkeypatch.delenv(f"DFO_TOKEN_{name}", raising=False)
    settings = TokenSettings()
    assert settings.issuer == settings.keys_file == ""
    assert settings.audience == "api.developmentfinance.org"


def test_service_account_principals_default_to_secret_mode_with_shadow_logging_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dfo_apis.datasets.runtime.config import DatasetsBuildSettings, Grant

    for name in ("PRINCIPAL_SOURCE", "PRINCIPAL_ACCOUNTS", "SERVICE_TOKEN_AUDIENCE"):
        monkeypatch.delenv(f"DATASETS_{name}", raising=False)
    settings = DatasetsBuildSettings.from_env()
    assert settings.principal_source == "secret"
    assert settings.principal_accounts == {}
    assert settings.service_token_audience == ""

    monkeypatch.setenv("DATASETS_PRINCIPAL_SOURCE", "account")
    monkeypatch.setenv(
        "DATASETS_PRINCIPAL_ACCOUNTS", '{"refresh": ["site@project.iam.gserviceaccount.com"]}'
    )
    monkeypatch.setenv("DATASETS_SERVICE_TOKEN_AUDIENCE", "https://api.step6.test")
    settings = DatasetsBuildSettings.from_env()
    assert settings.principal_source == "account"
    assert settings.principal_accounts == {Grant.refresh: {"site@project.iam.gserviceaccount.com"}}
    assert settings.service_token_audience == "https://api.step6.test"


def test_admission_defaults_to_separate_module_capacity(monkeypatch: pytest.MonkeyPatch) -> None:
    from dfo_apis.datasets.admission.classes import AdmissionSettings, build_class_executors

    monkeypatch.delenv("DFO_ADMISSION", raising=False)
    settings = AdmissionSettings()
    assert settings.admission == "modules"
    assert not build_class_executors(settings)


def test_component_writes_are_disabled_independently_of_the_reader_mount(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dfo_apis.app import _SurfaceFlags

    monkeypatch.setenv("DFO_V2_MOUNT_COMPONENTS", "true")
    monkeypatch.delenv("DFO_V2_COMPONENT_WRITES", raising=False)
    assert _SurfaceFlags().v2_mount_components
    assert not ComponentWriteSettings().v2_component_writes
    monkeypatch.setenv("DFO_V2_COMPONENT_WRITES", "true")
    assert ComponentWriteSettings().v2_component_writes


def test_migration_numbers_advance_in_separate_blocks() -> None:
    base = {"0065_existing.sql", "1001_existing.sql"}
    check(base, base | {"0066_dev.sql", "1002_v2.sql"})
    for bad in ("0064_older.sql", "1000_older.sql", "1001_duplicate.sql"):
        with pytest.raises(ValueError):
            check(base, base | {bad})


def test_v2_deploy_requires_successful_integration_push() -> None:
    from tests.ci.test_deploy_workflows import _CALLER_PERMISSIONS, _triggers, _workflow

    workflow = _workflow("deploy-v2.yml")
    triggers = _triggers(workflow)
    assert triggers["push"] == {"branches": ["v2"]}
    assert set(triggers) == {"push", "workflow_dispatch"}
    assert workflow["concurrency"] == {
        "group": "deploy-v2",
        "cancel-in-progress": False,
        "queue": "max",
    }
    check = workflow["jobs"]["ci"]
    assert check["permissions"] == {"contents": "read", "actions": "read"}
    assert "!github.event.deleted" in check["if"]
    assert "!github.event.repository.fork" in check["if"]
    assert check["outputs"]["deploy_attempt"] == "${{ steps.check.outputs.deploy_attempt }}"
    job = workflow["jobs"]["deploy"]
    assert job["uses"] == "./.github/workflows/deploy.yml"
    assert job["permissions"] == _CALLER_PERMISSIONS
    assert job["with"] == {
        "environment": "v2",
        "rollback": "${{ github.event_name == 'workflow_dispatch' && inputs.rollback }}",
        "target_sha": "${{ inputs.target_sha || '' }}",
        "override_compatibility": "${{ inputs.override_compatibility || '' }}",
    }
    assert job["needs"] == "ci"
    assert job["if"] == "needs.ci.outputs.deploy_attempt == github.run_attempt"
    for name in ("ci", "migrations"):
        assert "v2" in _triggers(_workflow(name + ".yml"))["pull_request"]["branches"]
    assert "v2" in _triggers(_workflow("ci.yml"))["push"]["branches"]


@pytest.mark.parametrize("workflow", ["ci.yml", "migrations.yml"])
def test_stacked_pull_requests_run_when_ready(workflow: str) -> None:
    from tests.ci.test_deploy_workflows import _triggers, _workflow

    request = _triggers(_workflow(workflow))["pull_request"]
    assert "codex/**" in request["branches"]
    assert "ready_for_review" in request["types"]


def test_v2_live_eval_is_on_demand_like_dev() -> None:
    from tests.ci.test_deploy_workflows import _triggers, _workflow

    request = _triggers(_workflow("eval-request.yml"))["pull_request"]
    assert set(request["branches"]) == {"dev", "v2", "main"}
    assert request["types"] == ["labeled"]
    gate = _triggers(_workflow("eval-gate.yml"))
    branches = gate["pull_request"]["branches"]
    assert ("v2" in branches) == ("dev" in branches)
    assert "workflow_dispatch" in gate


@pytest.mark.parametrize(
    ("tip", "conclusion", "exit_code", "deploy"),
    [
        ("abc", "success", 0, True),
        ("abc", "failure", 1, False),
        ("abc", "cancelled", 1, False),
        ("newer", "success", 0, False),
    ],
)
def test_v2_waits_for_the_push_run_and_checks_the_tip_again(
    tmp_path: Path, tip: str, conclusion: str, exit_code: int, deploy: bool
) -> None:
    from tests.ci.test_deploy_workflows import _workflow

    check = _workflow("deploy-v2.yml")["jobs"]["ci"]["steps"][0]
    assert check["id"] == "check"
    # Run the workflow's shell and jq against an absent, a running and a
    # completed CI run. A second push can advance the tip during that wait.
    api = """
    gh() {
      [[ "$1" == api && "$3" == --jq ]] || return 91
      case "$2" in
        'repos/org/apis/actions/workflows/ci.yml/runs?branch=v2&event=push&head_sha=abc&per_page=1')
          if [[ ! -e first ]]; then
            touch first
            echo '{"workflow_runs":[]}'
          elif [[ ! -e second ]]; then
            touch second
            echo '{"workflow_runs":[{"status":"in_progress"}]}'
          else
            touch completed
            printf '{"workflow_runs":[{"status":"completed","conclusion":"%s"}]}' "$CONCLUSION"
          fi ;;
        'repos/org/apis/git/ref/heads/v2')
          if [[ -e completed ]]; then
            printf '{"object":{"sha":"%s"}}' "$TIP"
          else
            echo '{"object":{"sha":"abc"}}'
          fi ;;
        *) return 92 ;;
      esac | jq -r "$4"
    }
    sleep() { echo wait >> waits; }
    """
    output = tmp_path / "output"
    output.touch()
    result = subprocess.run(
        ["bash", "-c", api + check["run"]],
        env={
            "GITHUB_REF": "refs/heads/v2",
            "GITHUB_REPOSITORY": "org/apis",
            "GITHUB_SHA": "abc",
            "GITHUB_RUN_ATTEMPT": "2",
            "GITHUB_OUTPUT": str(output),
            "TIP": tip,
            "CONCLUSION": conclusion,
            "ROLLBACK": "false",
        },
        cwd=tmp_path,
        timeout=5,
    )
    assert result.returncode == exit_code
    assert (tmp_path / "waits").read_text().splitlines() == ["wait", "wait"]
    assert output.read_text() == ("deploy_attempt=2\n" if deploy else "")


@pytest.mark.parametrize(("tip", "exit_code", "deploy"), [("abc", 0, True), ("newer", 1, False)])
def test_a_v2_rollback_dispatch_skips_the_ci_wait_and_fails_when_the_tip_moved(
    tmp_path: Path, tip: str, exit_code: int, deploy: bool
) -> None:
    """A rollback deploys an older commit, so the tip's CI does not gate it; a moved tip
    fails the run, since a later push would deploy over the rollback."""
    from tests.ci.test_deploy_workflows import _workflow

    check = _workflow("deploy-v2.yml")["jobs"]["ci"]["steps"][0]
    api = """
    gh() {
      [[ "$1 $2 $3" == "api repos/org/apis/git/ref/heads/v2 --jq" ]] || return 91
      echo "$TIP"
    }
    sleep() { echo wait >> waits; }
    """
    output = tmp_path / "output"
    output.touch()
    result = subprocess.run(
        ["bash", "-c", api + check["run"]],
        env={
            "GITHUB_REF": "refs/heads/v2",
            "GITHUB_REPOSITORY": "org/apis",
            "GITHUB_SHA": "abc",
            "GITHUB_RUN_ATTEMPT": "2",
            "GITHUB_OUTPUT": str(output),
            "TIP": tip,
            "ROLLBACK": "true",
        },
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert result.returncode == exit_code
    assert not (tmp_path / "waits").exists()
    assert output.read_text() == ("deploy_attempt=2\n" if deploy else "")
    if not deploy:
        assert "moved from abc to newer" in result.stdout


@pytest.mark.parametrize("tip", ["abc", "newer"])
def test_deploy_rechecks_tip_after_environment_approval(tmp_path, tip):
    from tests.ci.test_deploy_workflows import _step

    script = _step("target")["run"]
    script = script.replace(
        "${{ inputs.environment == 'v2' && github.event_name == 'push' }}", "true"
    )
    script = script.replace("${{ inputs.environment == 'v2' }}", "true")
    script = script.replace("${{ github.event_name }}", "push").replace("${{ github.sha }}", "abc")
    output = tmp_path / "output"
    subprocess.run(
        ["bash", "-c", 'gh() { echo "$TIP"; }\n' + script],
        env={
            "GITHUB_REPOSITORY": "org/apis",
            "GITHUB_SHA": "abc",
            "TIP": tip,
            "TARGET_SHA": "",
            "ROLLBACK": "false",
            "GITHUB_OUTPUT": str(output),
        },
        check=True,
        timeout=5,
    )
    assert output.read_text() == ("sha=abc\n" if tip == "abc" else "sha=\n")


def test_the_first_party_stated_scope_read_mounts_only_when_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dfo_apis.app import _SurfaceFlags

    monkeypatch.delenv("DFO_V2_MOUNT_SEARCH", raising=False)
    assert _SurfaceFlags().v2_mount_search is False
    monkeypatch.setenv("DFO_V2_MOUNT_SEARCH", "true")
    assert _SurfaceFlags().v2_mount_search is True
