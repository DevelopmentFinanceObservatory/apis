import pytest

from dfo_data_tools.platform.memo import memo_enabled
from scripts.check_migration_numbers import check


def test_v2_production_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DFO_V2_ANSWER_MEMO", raising=False)
    assert memo_enabled() is False
    monkeypatch.setenv("DFO_V2_ANSWER_MEMO", "true")
    assert memo_enabled() is True


def test_migration_numbers_advance_in_separate_blocks() -> None:
    base = {"0065_existing.sql", "1001_existing.sql"}
    check(base, base | {"0066_dev.sql", "1002_v2.sql"})
    for bad in ("0064_older.sql", "1000_older.sql", "1001_duplicate.sql"):
        with pytest.raises(ValueError):
            check(base, base | {bad})


def test_v2_deploy_requires_successful_integration_push() -> None:
    from tests.ci.test_deploy_workflows import _CALLER_PERMISSIONS, _triggers, _workflow

    workflow = _workflow("deploy-v2.yml")
    assert _triggers(workflow) == {
        "workflow_run": {"workflows": ["CI"], "types": ["completed"], "branches": ["v2"]}
    }
    job = workflow["jobs"]["deploy"]
    assert job["uses"] == "./.github/workflows/deploy.yml"
    assert job["permissions"] == _CALLER_PERMISSIONS
    assert job["with"] == {"environment": "v2"}
    assert "workflow_run.event == 'push'" in job["if"]
    assert "workflow_run.conclusion == 'success'" in job["if"]
    for name in ("ci", "migrations", "eval-request", "eval-gate"):
        assert "v2" in _triggers(_workflow(name + ".yml"))["pull_request"]["branches"]
    assert "v2" in _triggers(_workflow("ci.yml"))["push"]["branches"]
