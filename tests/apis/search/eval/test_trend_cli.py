"""The reporting step has no service configuration or credentials."""

import subprocess
import sys


def test_trend_can_start_without_search_settings(tmp_path):
    result = subprocess.run(
        [sys.executable, "-B", "-m", "scripts.nightly_trend", "--help"],
        env={"HOME": str(tmp_path)},
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--history" in result.stdout
