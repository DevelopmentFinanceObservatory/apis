"""Checks that the renderer imports in a fresh interpreter without the Search engine."""

from __future__ import annotations

import subprocess
import sys

# The Search modules (package `__init__`s aside, which count with their children) that importing
# `dfo_apis.search.render.plan` may load: what it loads once the Search hubs re-export nothing, each named
# where it now lives.
_ALLOWED_SEARCH_MODULES = frozenset(
    {
        "dfo_apis.search.models.parts.departure",
        "dfo_apis.search.models.spec.coverage",
        "dfo_apis.search.models.spec.observations",
        "dfo_apis.search.models.spec.options",
        "dfo_apis.search.models.spec.resolved_facts",
        "dfo_apis.search.models.spec.scope",
        "dfo_apis.search.models.spec.spec",
        "dfo_apis.search.models.spec.trace",
        "dfo_apis.search.models.terms.base",
        "dfo_apis.search.models.terms.dataset_ref",
        "dfo_apis.search.models.terms.definition",
        "dfo_apis.search.models.terms.entity",
        "dfo_apis.search.models.terms.grammar",
        "dfo_apis.search.models.terms.identity",
        "dfo_apis.search.models.terms.statvar",
        "dfo_apis.search.models.terms.vocab",
        "dfo_apis.search.render.facts.measure_noun",
        "dfo_apis.search.render.facts.pins",
        "dfo_apis.search.render.facts.words",
        "dfo_apis.search.render.heading",
        "dfo_apis.search.render.phrases.how",
        "dfo_apis.search.render.phrases.labels",
        "dfo_apis.search.render.phrases.what",
        "dfo_apis.search.render.phrases.window",
        "dfo_apis.search.render.plan",
        "dfo_apis.search.render.tokens",
    }
)


def test_render_plan_imports_without_the_engine():
    """`dfo_apis.search.render.plan` and the heading facts it reads load first and alone: none of
    them imports `search.engine`, whose package import loads the engine that imports the
    renderer back."""
    script = (
        "import sys\n"
        "import dfo_apis.search.render.plan\n"
        "leaked = sorted(m for m in sys.modules if m == 'search.engine' "
        "or m.startswith('search.engine.'))\n"
        "assert not leaked, f'render import pulled in: {leaked}'\n"
        f"allowed = {sorted(_ALLOWED_SEARCH_MODULES)!r}\n"
        "loaded = sorted(\n"
        "    m for m, module in list(sys.modules.items())\n"
        "    if (m in ('search', 'dfo_apis.search') or m.startswith(('search.', 'dfo_apis.search.')))\n"
        "    and getattr(module, '__path__', None) is None\n"
        ")\n"
        "outside = [m for m in loaded if m not in allowed]\n"
        "assert not outside, f'render import loaded Search modules outside the allowed set: {outside}'\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
