"""Exercise the API checkout, generated package data and published spec-kit layout."""

import json
import subprocess
import sys
import tomllib
from pathlib import Path

import capture_client_contract as capture
import check_package_data as data
import mirror
import pytest
import served_openapi
import validate_registry

ROOT = data.CONTRACT.parent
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


def test_package_generation_copies_removes_and_preserves_code(tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    source.mkdir()
    target.mkdir()
    (source / "new.json").write_text("[]")
    (target / "old.json").touch()
    (target / "py.typed").touch()
    (target / "module.py").touch()
    with pytest.raises(SystemExit, match="stale"):
        data.sync(source, target, write=False)
    data.sync(source, target, write=True)
    data.sync(source, target, write=False)
    assert sorted(p.name for p in target.iterdir()) == ["module.py", "new.json", "py.typed"]


def test_relative_capture_updates_schema_metadata_and_package(tmp_path, monkeypatch):
    root = tmp_path / "contract"
    client = root / "client"
    client.mkdir(parents=True)
    (client / "README.md").touch()
    (client / "scenario-source.json").write_text('{"commit":"original"}')
    generated = tmp_path / PYTHON
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(capture, "REPO_ROOT", root)
    monkeypatch.setattr(data, "CONTRACT", root)
    monkeypatch.setattr(data, "CLIENT", generated)
    monkeypatch.setattr(data, "VECTORS", {})
    monkeypatch.setattr(capture, "capture_openapi", lambda _: ({"paths": {}}, "1" * 40))
    monkeypatch.setattr(capture, "validate_main", lambda: 0)
    assert capture.main(["--package-dir", "contract/client", "openapi", "--dfo-apis", "."]) == 0
    assert not (client / "served/openapi.json").exists()
    assert (root / "openapi.json").read_bytes() == (generated / "served/openapi.json").read_bytes()
    assert json.loads((generated / "served/SOURCE.json").read_bytes())["commit"] == "1" * 40
    assert json.loads((generated / "scenario-source.json").read_bytes())["commit"] == "original"
    (root / "openapi.json").write_text("{}")
    with pytest.raises(SystemExit, match="stale"):
        data.run()


def test_served_check_detects_drift(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["served_openapi.py", "--check"])
    monkeypatch.setattr(served_openapi, "DOCUMENT", tmp_path / "openapi.json")
    served_openapi.DOCUMENT.write_text("{}")
    script = (
        f"import sys,shutil; shutil.copyfile({str(data.CONTRACT / 'openapi.json')!r},sys.argv[1])"
    )
    monkeypatch.setattr(served_openapi, "_CAPTURE_SCRIPT", script)
    with pytest.raises(SystemExit, match="differs from the app"):
        served_openapi.main()
    served_openapi.DOCUMENT.write_bytes((data.CONTRACT / "openapi.json").read_bytes() + b" ")
    with pytest.raises(SystemExit, match="differs from the app"):
        served_openapi.main()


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
    served = tmp_path / PYTHON / "served"
    source = json.loads((served / "SOURCE.json").read_bytes())
    document = json.loads((served / "openapi.json").read_bytes())
    assert document == json.loads((data.CONTRACT / "openapi.json").read_bytes())
    validator = [sys.executable, "-B", "tools/validate_client_contract.py"]
    (served / "SOURCE.json").write_text(json.dumps({**source, "commit": "0" * 40}))
    result = subprocess.run(validator, cwd=tmp_path, text=True, capture_output=True)
    assert result.returncode and "capture digest" in result.stderr
    # Simulate regeneration after an incompatible app change, including a fresh digest.
    del document["components"]["schemas"]["Resolution"]["properties"]["parts"]
    capture.write_served(tmp_path / PYTHON, document, source["commit"], source["captured_from"])
    result = subprocess.run(validator, cwd=tmp_path, text=True, capture_output=True)
    assert result.returncode and "/components/schemas/Resolution/properties/parts" in result.stderr
    assert "contract_violation" in result.stderr


def test_mirror_rejects_an_unrelated_previous_publication(tmp_path):
    (tmp_path / "APIS_REVISION").write_text("0" * 40)
    with pytest.raises(ValueError, match="does not descend"):
        mirror.check_order(tmp_path)


def test_mock_failure_cannot_pass_as_a_documented_problem(monkeypatch):
    monkeypatch.syspath_prepend(str(data.CONTRACT / "v2"))
    from validate_mock import check_http

    errors = check_http(
        {
            "method": "GET",
            "path": "/v2",
            "status": 500,
            "body": {"code": "internal_error", "detail": "The mock failed"},
        }
    )
    assert errors and "mock server failure" in errors[0]


def test_surface_flags_and_captured_routes_agree():
    actual = {
        f"DFO_{name}_SURFACE": "true" for name in ("DATASETS", "GRAPH", "PRESENTATION", "SKILLS")
    }
    served_openapi.check_surfaces(actual)
    with pytest.raises(SystemExit, match="DFO_SKILLS_SURFACE"):
        served_openapi.check_surfaces({**actual, "DFO_SKILLS_SURFACE": "0"})
    document = json.loads(served_openapi.DOCUMENT.read_bytes())
    document["paths"] = {
        k: v for k, v in document["paths"].items() if not k.startswith("/api/skills")
    }
    assert any(
        "no route under /api/skills" in error for error in served_openapi.surface_problems(document)
    )
