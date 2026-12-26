"""Importing the Search core does not import `search.eval`, even with the eval extra installed.

The `search` and `dfo_apis.search.models` packages re-export nothing, so importing them loads nothing.
The child imports, one by one, the modules those two packages imported when they re-exported.
"""

import subprocess
import sys

# The modules the `search` and `dfo_apis.search.models` packages imported when they re-exported.
_CORE_MODULES = (
    "dfo_apis.search.models",
    "dfo_apis.search.render.parts.no_data",
    "dfo_apis.search.render.plan",
    "dfo_apis.search.render.tokens",
    "dfo_apis.search.models.parts.asked",
    "dfo_apis.search.models.parts.assumption",
    "dfo_apis.search.models.spec.coverage",
    "dfo_apis.search.models.parts.departure",
    "dfo_apis.search.models.terms.entity",
    "dfo_apis.search.models.parts.envelope",
    "dfo_apis.search.models.terms.grammar",
    "dfo_apis.search.models.terms.identity",
    "dfo_apis.search.models.spec.observations",
    "dfo_apis.search.models.spec.options",
    "dfo_apis.search.models.options",
    "dfo_apis.search.models.outcomes",
    "dfo_apis.search.models.request",
    "dfo_apis.search.models.response",
    "dfo_apis.search.models.spec.scope",
    "dfo_apis.search.models.spec.spec",
    "dfo_apis.search.models.stated_scope",
    "dfo_apis.search.models.terms.statvar",
    "dfo_apis.search.models.spec.trace",
    "dfo_apis.search.models.terms.vocab",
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


def test_shared_search_models_do_not_import_v1_doors():
    code = (
        "import importlib, sys\n"
        "for name in sys.argv[1:]:\n"
        "    importlib.import_module(name)\n"
        "doors = [name for name in sys.modules "
        "if name.startswith('dfo_apis.search.models.doors')]\n"
        "assert not doors, doors\n"
    )
    modules = (
        "dfo_apis.search.models.request",
        "dfo_apis.search.models.response",
        "dfo_apis.search.models.outcomes",
        "dfo_apis.search.models.options",
        "dfo_apis.search.models.stated_scope",
    )
    result = subprocess.run([sys.executable, "-c", code, *modules], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
