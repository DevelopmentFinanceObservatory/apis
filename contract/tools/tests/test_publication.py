"""Exercise the published spec-kit layout and the registry baseline before the fold."""

import json
import subprocess
import sys
import tomllib
from pathlib import Path

import mirror
import pytest
import validate_registry

ROOT = mirror.ROOT
PYTHON = Path("python/client-contract/src/dfo_client_contract")


def git(path: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", path, *args], text=True).strip()


def commit(path: Path) -> str:
    git(path, "init", "-q")
    git(path, "add", ".")
    git(path, "-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qm", "base")
    return git(path, "rev-parse", "HEAD")


def test_pre_fold_baseline_without_shared_history(tmp_path, monkeypatch):
    kit = tmp_path / "kit"
    (kit / "registries").mkdir(parents=True)
    (kit / "registries/codes.json").write_text('{"entries":["published"]}')
    pin = commit(kit)
    api = tmp_path / "apis"
    api.mkdir()
    (api / "pyproject.toml").write_text(
        f'[tool.uv.sources]\ndfo-spec-kit = {{ git = "{kit.as_uri()}", rev = "{pin}" }}\n'
    )
    base = commit(api)
    monkeypatch.setattr(validate_registry, "SPEC_KIT_URL", kit.as_uri())
    monkeypatch.setattr(validate_registry, "REPO_ROOT", api)
    assert validate_registry.registry_at_ref(base) == {"entries": ["published"]}
    (api / "contract/registries").mkdir(parents=True)
    (api / "contract/registries/codes.json").write_text('{"entries":["integrated"]}')
    assert validate_registry.registry_at_ref(commit(api)) == {"entries": ["integrated"]}


def test_mirror_replaces_managed_files_and_validates_actual_distribution(tmp_path):
    mirror.stage(tmp_path)
    stale = tmp_path / "vectors/identity/removed-upstream.json"
    stale.touch()
    obsolete = tmp_path / "tools/validate_registry.py"
    obsolete.write_text("obsolete")
    old_test = tmp_path / "tools/tests/test_stale.py"
    old_test.parent.mkdir(exist_ok=True)
    old_test.touch()
    workflow = tmp_path / ".github/workflows/ci.yml"
    workflow.parent.mkdir(parents=True)
    workflow.write_text("run: uv run tools/validate_registry.py\n")
    with pytest.raises(ValueError, match="Retire references"):
        mirror.stage(tmp_path)
    assert obsolete.exists()
    workflow.write_text("run: uv run tools/validate_client_contract.py\n")
    removed = tmp_path / PYTHON / "retired.py"
    removed.touch()
    (tmp_path / "LICENSE").write_text("keep")
    mirror.stage(tmp_path)
    assert not stale.exists() and not removed.exists()
    assert not obsolete.exists() and not old_test.exists()
    assert (tmp_path / "LICENSE").read_text() == "keep"
    for package in mirror.DISTRIBUTIONS:
        path = tmp_path / "python" / package
        for file in git(ROOT, "ls-files", f"packages/{package}/src").splitlines():
            assert (path / Path(file).relative_to(Path("packages") / package)).read_bytes() == (
                ROOT / file
            ).read_bytes()
        manifest = tomllib.loads((path / "pyproject.toml").read_text())
        if package in mirror.SIBLINGS:
            dep, sibling = mirror.SIBLINGS[package]
            assert manifest["tool"]["uv"]["sources"][dep]["path"] == f"../{sibling}"
    validator = [sys.executable, "-B", "tools/validate_client_contract.py"]
    subprocess.run(validator, cwd=tmp_path, check=True)
    actions = tmp_path / PYTHON / "actions.json"
    document = json.loads(actions.read_bytes())
    document["codes"] = [row for row in document["codes"] if row["code"] != "dataset_unknown"]
    actions.write_text(json.dumps(document))
    result = subprocess.run(validator, cwd=tmp_path, text=True, capture_output=True)
    assert result.returncode and "'dataset_unknown' has no row" in result.stderr


def test_mirror_rejects_an_unrelated_previous_publication(tmp_path):
    (tmp_path / "APIS_REVISION").write_text("0" * 40)
    with pytest.raises(ValueError, match="does not descend"):
        mirror.check_order(tmp_path)
