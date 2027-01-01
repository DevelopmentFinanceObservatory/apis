"""A fresh interpreter preloads the declared dependencies and then imports the package, which
catches unexpected transitive imports.
"""

from __future__ import annotations

import subprocess
import sys

# The package root imports the Arrow builders, so the Arrow submodules they use count as declared.
_DECLARED_DEPENDENCIES = (
    "import pyarrow\nimport pyarrow.compute\nimport pyarrow.csv\n"
    "import dfo_spec_kit.identity\nimport rfc8785\n"
)
_ALLOWED_TOP_LEVEL_MODULES = frozenset({"dfo_frame_grammar"})

_SCRIPT = (
    "import sys\n"
    + _DECLARED_DEPENDENCIES
    + "before = frozenset(sys.modules)\n"
    + "import dfo_frame_grammar\n"
    "allowed = " + repr(_ALLOWED_TOP_LEVEL_MODULES) + "\n"
    "stdlib = sys.stdlib_module_names\n"
    "leaked = sorted(\n"
    "    {\n"
    "        name.split('.')[0]\n"
    "        for name in sys.modules\n"
    "        if name not in before\n"
    "    }\n"
    "    - allowed\n"
    "    - set(stdlib)\n"
    ")\n"
    "if leaked:\n"
    "    raise SystemExit('leaked modules: ' + ', '.join(leaked))\n"
    "print('isolation-ok')\n"
)


def test_importing_dfo_frame_grammar_stays_within_its_dependency_budget() -> None:
    result = subprocess.run(
        [sys.executable, "-c", _SCRIPT],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "isolation-ok" in result.stdout
