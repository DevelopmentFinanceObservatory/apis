from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]


def test_the_banks_v2_app_answers_route_4_with_checks_over_the_engines_graph():
    """Slow (about 20 s): a fresh interpreter imports the app and publishes the fixture release."""
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(_ROOT), os.environ.get("PYTHONPATH", "")]),
        "SEARCH_GRAPH_BASE": "https://graph.offline.invalid",
        "DFO_PUBLIC_SITE_URL": "https://site.example",
        "DFO_FREEZE_HEAP": "false",
    }
    done = subprocess.run(
        [sys.executable, "-m", "tests.eval.native_app_probe"],
        cwd=_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-4000:]
    probe = json.loads(done.stdout.splitlines()[-1])

    assert probe["status"] == 200
    assert probe["checks"]
    assert set(probe["checks"]) == {"engine"}
