"""Check the workflow entry point with new branches and missing push history."""

import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("before", ["0" * 40, "b" * 40, "HEAD"])
def test_push_baseline(tmp_path, before, monkeypatch):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=tmp_path, text=True).strip()

    git("init", "-q")
    for message in ("previous", "new"):
        git(
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.org",
            "commit",
            "--allow-empty",
            "-qm",
            message,
        )
    tools = tmp_path / "contract/tools"
    tools.mkdir(parents=True)
    (tools / "validate_registry.py").write_text("import sys; print(*sys.argv[1:])")
    monkeypatch.setenv("PATH", f"{Path(sys.executable).parent}:/usr/bin:/bin")
    command = Path(__file__).resolve().parents[1] / "validate_all.sh"
    result = subprocess.check_output(["bash", command, before], cwd=tmp_path, text=True)
    expected = before if before == "HEAD" else git("rev-parse", "HEAD^")
    assert result.strip() == f"--baseline {expected}"
