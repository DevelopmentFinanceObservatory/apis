"""The bank's `/v2` app (`search.eval.native_replay.native_app`) in a fresh process: no pytest
fixture binds edit checks or anything else the bank does not bind itself."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]


def test_the_banks_v2_app_answers_route_4_with_checks_over_the_engines_graph():
    """Route 4 answers the recorded question without a 500, and the edit checks it built read
    the graph the engine's deps hold. Slow: a fresh interpreter imports the app and publishes
    the fixture release, about 20 s."""
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(_ROOT), os.environ.get("PYTHONPATH", "")]),
        "SEARCH_GRAPH_BASE": "https://graph.offline.invalid",
        "DFO_PUBLIC_SITE_URL": "https://site.example",
        "DFO_FREEZE_HEAP": "false",
        "DFO_V2_IDENTITY": "true",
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
