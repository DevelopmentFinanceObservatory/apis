"""Test `deploy_migration_preflight.sh` with a `docker` shim that runs this tree's migrate CLIs.

The serving image runs the real `verify-forward` or, as an image built before it, the argparse
refusal. The incoming image prints a manifest the test writes, so one test can add a migration
the serving image has not approved.
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from dfo_apis.presentation.store import migrate as presentation_migrate
from dfo_apis.stores.database import migrate as datasets_migrate
from tests.ci import cloud_run_fake
from tests.ci.test_deploy_decide_script import _SERVING, _SERVING_DIGEST, _STAGED, _STAGED_DIGEST

_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = _ROOT / ".github" / "scripts" / "deploy_migration_preflight.sh"
_INCOMING = "host/repo/dfo-apis:target"
_MODULES = {
    "dfo_apis.stores.database.migrate": datasets_migrate,
    "dfo_apis.presentation.store.migrate": presentation_migrate,
}
_UNREVIEWED = "9999_unreviewed.sql"

# `docker run --rm [-i] IMAGE python ARGS...`. The incoming image answers `manifest` from the
# state; every other call runs this interpreter, unless the serving image is `old`.
_DOCKER = """#!/usr/bin/env python3
import json, subprocess, sys
from pathlib import Path

state = json.loads(Path({state!r}).read_text())
args = [a for a in sys.argv[2:] if a not in ("--rm", "-i")]
image, argv = args[0], args[2:]
stdin = sys.stdin.read() if "-i" in sys.argv else ""
log = Path({log!r})
log.write_text(log.read_text() + json.dumps([image, argv, stdin]) + "\\n")
if image == state["incoming"] and argv[-1] == "manifest":
    print(json.dumps(state["manifests"][argv[1]]))
    sys.exit(0)
if state["old"] and argv[-1] == "verify-forward":
    print("migrate: error: argument command: invalid choice: 'verify-forward'", file=sys.stderr)
    sys.exit(2)
sys.exit(subprocess.run([{python!r}, *argv], input=stdin, text=True, cwd={root!r}).returncode)
"""


def _manifest(module: str, *, extra: bool) -> dict:
    owner = _MODULES[module]
    migrations = datasets_migrate.migration_manifest(owner.MIGRATIONS_DIR)
    if extra:
        migrations[_UNREVIEWED] = "0" * 64
    return {"bookkeeping_table": owner._BOOKKEEPING_TABLE, "migrations": migrations}


def _run(
    tmp_path: Path, *, extra: bool = False, old: bool = False, split: bool = False, **env: str
) -> tuple[subprocess.CompletedProcess, list]:
    bin_dir = tmp_path / "bin"
    serving = [{"percent": 100, "revisionName": _SERVING}]
    if split:
        serving = [
            {"percent": 50, "revisionName": _SERVING},
            {"percent": 50, "revisionName": _STAGED},
        ]
    cloud_run_fake.install(
        bin_dir,
        service={"spec": {}, "status": {"traffic": serving}},
        revisions={_SERVING: _SERVING_DIGEST, _STAGED: _STAGED_DIGEST},
        jobs={},
    )
    state = tmp_path / "docker.json"
    state.write_text(
        json.dumps(
            {
                "incoming": _INCOMING,
                "old": old,
                "manifests": {module: _manifest(module, extra=extra) for module in _MODULES},
            }
        )
    )
    log = tmp_path / "docker.log"
    log.write_text("")
    shim = bin_dir / "docker"
    shim.write_text(
        _DOCKER.format(state=str(state), log=str(log), python=sys.executable, root=str(_ROOT))
    )
    shim.chmod(shim.stat().st_mode | stat.S_IEXEC)
    ran = subprocess.run(
        ["bash", str(_SCRIPT)],
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "INCOMING": _INCOMING,
            "SERVICE": "dfo-dev-apis",
            "REGION": "northamerica-northeast1",
            "PROJECT_ID": "dev-fin-observatory",
            **env,
        },
    )
    return ran, [json.loads(line) for line in log.read_text().splitlines()]


def test_the_serving_image_checks_each_store_s_incoming_manifest(tmp_path):
    ran, calls = _run(tmp_path)

    assert ran.returncode == 0, ran.stdout + ran.stderr
    checks = [(image, argv[1], json.loads(stdin)) for image, argv, stdin in calls if stdin]
    assert checks == [
        (_SERVING_DIGEST, module, _manifest(module, extra=False)) for module in _MODULES
    ]


@pytest.mark.parametrize("old", [False, True], ids=["verifier", "pre-verifier-image"])
def test_an_unapproved_incoming_migration_refuses_the_deploy(tmp_path, old):
    ran, _ = _run(tmp_path, extra=True, old=old)

    assert ran.returncode == 1
    assert _UNREVIEWED in ran.stdout + ran.stderr
    assert "::error::The migration preflight refused 2 time(s)" in ran.stdout


def test_an_image_before_the_verifier_passes_when_no_migration_is_added(tmp_path):
    ran, _ = _run(tmp_path, old=True)

    assert ran.returncode == 0, ran.stdout + ran.stderr
    assert "adds no dfo_apis.stores.database.migrate migration" in ran.stdout


def test_split_traffic_has_no_rollback_target_and_refuses(tmp_path):
    ran, calls = _run(tmp_path, split=True)

    assert ran.returncode == 1
    assert calls == []


def test_the_override_turns_refusals_into_warnings(tmp_path):
    ran, _ = _run(tmp_path, extra=True, OVERRIDE="true")

    assert ran.returncode == 0, ran.stdout + ran.stderr
    assert "::warning::Migration preflight overridden" in ran.stdout
