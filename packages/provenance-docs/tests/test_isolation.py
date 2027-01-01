"""Checked in a fresh interpreter, so modules the test process already imported do not count."""

from __future__ import annotations

import subprocess
import sys

_SCRIPT = """
import sys
before = frozenset(sys.modules)
import dfo_provenance_docs
allowed = {"dfo_provenance_docs", "markdown_it", "mdurl"}
leaked = sorted(
    {name.split(".")[0] for name in sys.modules if name not in before}
    - allowed
    - set(sys.stdlib_module_names)
)
if leaked:
    raise SystemExit("leaked modules: " + ", ".join(leaked))
print("isolation-ok")
"""


def test_import_stays_within_its_dependency_budget() -> None:
    result = subprocess.run(
        [sys.executable, "-c", _SCRIPT],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "isolation-ok" in result.stdout
