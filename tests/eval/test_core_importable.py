"""Importing the Search core does not import `search.eval`, even with the eval extra installed.

The `search` and `dfo_apis.search.models` packages re-export nothing, so importing them loads nothing.
The child imports, one by one, the modules those two packages imported when they re-exported.
"""

import subprocess
import sys

# The modules the `search` and `dfo_apis.search.models` packages imported when they re-exported.
_CORE_MODULES = (
    "dfo_apis.search.models",
    "search.render.no_data",
    "search.render.plan",
    "search.render.tokens",
    "dfo_apis.search.models.asked",
    "dfo_apis.search.models.assumption",
    "dfo_apis.search.models.coverage",
    "dfo_apis.search.models.departure",
    "dfo_apis.search.models.entity",
    "dfo_apis.search.models.envelope",
    "dfo_apis.search.models.grammar",
    "dfo_apis.search.models.identity",
    "dfo_apis.search.models.observations",
    "dfo_apis.search.models.options",
    "dfo_apis.search.models.options_door",
    "dfo_apis.search.models.outcomes",
    "dfo_apis.search.models.request",
    "dfo_apis.search.models.response",
    "dfo_apis.search.models.scope",
    "dfo_apis.search.models.spec",
    "dfo_apis.search.models.stated_scope_door",
    "dfo_apis.search.models.statvar",
    "dfo_apis.search.models.trace",
    "dfo_apis.search.models.vocab",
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
