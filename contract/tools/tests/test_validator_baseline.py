"""Exercise registry comparisons on both the full and cached CI paths."""

import gzip
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import validate_registry

ROOT = Path(__file__).resolve().parents[3]


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


@pytest.fixture
def checkout(tmp_path, monkeypatch, small_taxonomy):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.delenv("GITHUB_EVENT_NAME", raising=False)
    monkeypatch.delenv("GITHUB_BASE_REF", raising=False)
    monkeypatch.delenv("CONTRACT_BASE", raising=False)
    git("init", "-q")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.org")
    git("config", "commit.gpgsign", "false")
    # Keep both the old spec-kit tree and its apis pin in the local test history.
    shutil.copytree(ROOT / "contract/registries", "registries")
    git("add", "registries")
    git("commit", "-qm", "spec-kit")
    revision = git("rev-parse", "HEAD")
    Path("pyproject.toml").write_text(
        f'[tool.uv.sources]\ndfo-spec-kit = {{ git = "{validate_registry.SPEC_KIT_URL}", rev = "{revision}" }}\n'
    )
    git("add", "pyproject.toml")
    git("commit", "-qm", "before fold")
    git("update-ref", "refs/remotes/origin/main", "HEAD")
    for folder in ("registries", "schemas/registry"):
        shutil.copytree(ROOT / "contract" / folder, Path("contract") / folder)
    Path("contract/SOURCE").write_text(revision)
    tools = Path("contract/tools")
    tools.mkdir()
    for filename in (
        "validate_registry.py",
        "validate_invariant_register.py",
        "validate_identity_rules.py",
        "validate_all.sh",
    ):
        shutil.copy(ROOT / tools / filename, tools)
    Path("tests").mkdir()
    Path("tests/test_rule.py").write_text("def test_rule(): pass")
    register = Path("contract/registries/invariants.json")
    rows = json.loads(register.read_text())
    for row in rows:
        row["tests"] = ["tests/test_rule.py::test_rule"]
    register.write_text(json.dumps(rows))
    mirror = Path(validate_registry.MIRROR_RELATIVE_PATH)
    mirror.parent.mkdir(parents=True)
    shutil.copy("registries/codes.json", mirror)
    v2_document = Path(validate_registry.V2_DOCUMENT_RELATIVE_PATH)
    v2_document.parent.mkdir(parents=True)
    shutil.copy(ROOT / v2_document, v2_document)
    taxonomy = Path("src/dfo_apis/stores/specs/taxonomy")
    taxonomy.mkdir(parents=True)
    (taxonomy / "aliases.json").write_text("{}\n")
    for name in ("cutover.json.gz", "working.json.gz"):
        (taxonomy / name).write_bytes(gzip.compress(json.dumps(small_taxonomy).encode()))
    git("add", "contract", "packages", "src", "tests")
    git("commit", "-qm", "fold")
    # Exercise the registry-only invocation without downloading uv dependencies.
    uv = tmp_path / "uv"
    # `uv run [options] [python] <script>` runs the script under this interpreter.
    uv.write_text(
        '#!/bin/sh\n[ "$1" = run ] || exit 2\nshift\n'
        'while [ "${1#-}" != "$1" ]; do shift; done\n'
        '[ "$1" = python ] && shift\nexec python "$@"\n'
    )
    uv.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{Path(sys.executable).parent}:/usr/bin:/bin")
    monkeypatch.setattr(validate_registry, "REPO_ROOT", tmp_path / "contract")
    return revision


def run(*args):
    return subprocess.run(
        ["bash", "contract/tools/validate_all.sh", *args], text=True, capture_output=True
    )


def _redefine_first_code():
    path = Path("contract/registries/codes.json")
    data = json.loads(path.read_text())
    data["entries"][0]["definition"] = "Another meaning."
    path.write_text(json.dumps(data))
    shutil.copy(path, validate_registry.MIRROR_RELATIVE_PATH)


@pytest.mark.parametrize("mode", [[], ["--registry-only"]])
def test_multicommit_push_catches_an_earlier_change_of_meaning(checkout, mode):
    base = git("rev-parse", "HEAD")
    _redefine_first_code()
    git("commit", "-qam", "change a published definition")
    git("commit", "--allow-empty", "-qm", "later change")
    result = run(base, *mode)
    assert result.returncode == 1
    assert "field(s) ['definition'] changed since baseline" in result.stderr


def test_a_baseline_of_an_older_format_is_not_compared(checkout):
    path = Path("contract/registries/codes.json")
    current = path.read_text()
    path.write_text(json.dumps({**json.loads(current), "format_version": 2}))
    git("commit", "-qam", "older format")
    base = git("rev-parse", "HEAD")
    path.write_text(current)
    _redefine_first_code()
    git("commit", "-qam", "new format")
    # The commit before the fold holds a spec-kit pin and no registry.
    for older in (base, "0" * 40):
        result = run(older, "--registry-only")
        assert result.returncode == 0, result.stderr
        assert "it is not compared" in result.stdout


def test_missing_previous_tip_refuses_even_when_parent_exists(checkout):
    result = run("b" * 40, "--registry-only")
    assert result.returncode == 1 and "Missing baseline" in result.stderr
    git("update-ref", "-d", "refs/remotes/origin/main")
    assert run("0" * 40).returncode == 1
    assert run().returncode == 1


def test_local_checks_use_fork_point_and_explicit_base(checkout, monkeypatch):
    fork = git("rev-parse", "HEAD")
    git("commit", "--allow-empty", "-qm", "unmerged update")
    git("update-ref", "refs/remotes/origin/v2", "HEAD")
    git("checkout", "-q", "--detach", fork)
    result = run()
    assert result.returncode == 0 and fork in result.stdout
    monkeypatch.setenv("CONTRACT_BASE", "origin/main")
    assert "origin/main" in run().stdout


def test_first_fold_into_v2_requires_the_imported_client_pin(checkout, monkeypatch):
    imported = git("rev-parse", "HEAD")
    git("checkout", "-q", "--detach", "origin/main")
    project = Path("pyproject.toml").read_text()
    for revision in (checkout, imported):
        Path("pyproject.toml").write_text(
            project
            + f'dfo-spec-kit-client-contract = {{ git = "{validate_registry.SPEC_KIT_URL}", rev = "{revision}" }}\n'
        )
        git("commit", "-qam", "pin client contract")
    git("branch", "updated")
    git("checkout", "-q", "--detach", imported)
    Path("contract/SOURCE").write_text(imported)
    validate_registry.check_history("updated^")
    monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")
    monkeypatch.setenv("GITHUB_BASE_REF", "v2")
    with pytest.raises(validate_registry.ValidationError, match="v1 client contract pin"):
        validate_registry.check_history("updated^")
    validate_registry.check_history("updated")
    validate_registry.check_history("HEAD")


def test_history_requires_both_ancestry_links(checkout):
    validate_registry.check_history("origin/main")
    Path("contract/SOURCE").write_text("f" * 40)
    with pytest.raises(validate_registry.ValidationError, match="ancestor of HEAD"):
        validate_registry.check_history("origin/main")
    Path("contract/SOURCE").write_text(checkout)
    Path("pyproject.toml").write_text(
        Path("pyproject.toml").read_text().replace(checkout, git("rev-parse", "HEAD"))
    )
    git("rm", "-q", "contract/SOURCE")
    git("commit", "-qam", "newer pin")
    Path("contract/SOURCE").write_text(checkout)
    with pytest.raises(validate_registry.ValidationError, match="ancestor"):
        validate_registry.check_history("HEAD")
    git("update-ref", "refs/remotes/origin/dev", "HEAD")
    with pytest.raises(validate_registry.ValidationError, match="ancestor"):
        validate_registry.check_history("HEAD^")


def test_all_validators_run_even_when_one_fails(checkout):
    Path("contract/tools/validate_a.py").write_text("raise SystemExit(1)")
    result = run("HEAD")
    assert result.returncode == 1 and "registry entries validated" in result.stdout


@pytest.mark.parametrize("mode", [[], ["--registry-only"]])
def test_invariant_change_uses_event_base(checkout, mode):
    base = git("rev-parse", "HEAD")
    register = Path("contract/registries/invariants.json")
    rows = json.loads(register.read_text())
    rows[0]["tests"] = []
    register.write_text(json.dumps(rows))
    git("commit", "-qam", "drop a reference")
    git("commit", "--allow-empty", "-qm", "later change")
    result = run(base, *mode)
    assert result.returncode == 1
    assert "I-01 needs a test id" in result.stderr
