"""Generate or check the OpenAPI document served by the deployed v1 composition."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from capture_client_contract import _CAPTURE_SCRIPT, REPO_ROOT, capture_env, dump_json, run_openapi
from validate_client_contract import surface_problems

DOCUMENT = REPO_ROOT / "openapi.json"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if the served document differs")
    args = parser.parse_args()
    if not args.check:
        return run_openapi(
            argparse.Namespace(dfo_apis=REPO_ROOT.parent, package_dir=REPO_ROOT / "client")
        )
    with tempfile.TemporaryDirectory() as temporary:
        captured = Path(temporary) / "openapi.json"
        subprocess.run(
            [sys.executable, "-c", _CAPTURE_SCRIPT, str(captured)],
            env=capture_env({}),
            cwd=REPO_ROOT.parent,
            check=True,
        )
        document = json.loads(captured.read_text(encoding="utf-8"))
    if problems := surface_problems(document):
        raise SystemExit("\n".join(problems))
    if dump_json(document).encode("utf-8") != DOCUMENT.read_bytes():
        raise SystemExit(
            "contract/openapi.json differs from the app. Regenerate it with served_openapi.py."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
