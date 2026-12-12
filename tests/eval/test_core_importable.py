"""Importing the Search core does not import `search.eval`, even with the eval extra installed.

The `search` and `search.models` packages re-export nothing, so importing them loads nothing.
The child imports, one by one, the modules those two packages imported when they re-exported.
"""

import subprocess
import sys

# The modules the `search` and `search.models` packages imported when they re-exported.
_CORE_MODULES = (
    "search.models",
    "search.render.no_data",
    "search.render.plan",
    "search.render.tokens",
    "search.models.asked",
    "search.models.assumption",
    "search.models.coverage",
    "search.models.departure",
    "search.models.entity",
    "search.models.envelope",
    "search.models.grammar",
    "search.models.identity",
    "search.models.observations",
    "search.models.options",
    "search.models.options_door",
    "search.models.outcomes",
    "search.models.request",
    "search.models.response",
    "search.models.scope",
    "search.models.spec",
    "search.models.stated_scope_door",
    "search.models.statvar",
    "search.models.trace",
    "search.models.vocab",
    "dfo_data_tools.platform.wire.diagnostics",
)


def test_core_import_does_not_pull_in_eval():
    code = (
        "import importlib, sys\n"
        "for name in sys.argv[1:]:\n"
        "    importlib.import_module(name)\n"
        "assert 'search.eval' not in sys.modules, "
        "'search.eval was imported transitively from search'\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, *_CORE_MODULES],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        f"Core import isolation check failed.\nstdout: {result.stdout}\nstderr: {result.stderr}"
    )
