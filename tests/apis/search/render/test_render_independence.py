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

# What the probe forbade as `search.engine` and everything under it, named where each module
# now lives, with each piece split from one, less what the allowed set permits: the packages
# whose every module is one of them (the package and everything under it), and the rest by name.
_ENGINE_PACKAGES = (
    "dfo_apis.search.binding",
    "dfo_apis.search.families",
    "dfo_apis.search.reading",
    "dfo_apis.search.resolve.answer",
    "dfo_apis.search.resolve.election",
    "dfo_apis.search.resolve.facets",
    "dfo_apis.search.resolve.grounding",
    "dfo_apis.search.resolve.options",
    "dfo_apis.search.resolve.parts",
    "dfo_apis.search.resolve.readings",
    "dfo_apis.search.resolve.records",
    "dfo_apis.search.resolve.resubmit",
    "dfo_apis.search.retrieval",
    "dfo_apis.search.runtime.budgets",
    "dfo_apis.search.runtime.clients",
    "dfo_apis.search.service.cache_flow",
    "dfo_apis.search.service.entry",
    "dfo_apis.search.service.surface",
    "dfo_apis.search.service.traces",
)
_ENGINE_MODULES = frozenset(
    {
        "dfo_apis.search.models.doors.openapi_examples",
        "dfo_apis.search.models.doors.schema",
        "dfo_apis.search.models.parts.warning_codes",
        "dfo_apis.search.models.spec.spec_id",
        "dfo_apis.search.render.parts.role_scope_warning",
        "dfo_apis.search.resolve",
        "dfo_apis.search.resolve.places.decisions",
        "dfo_apis.search.resolve.places.place_assignment",
        "dfo_apis.search.resolve.places.place_context",
        "dfo_apis.search.resolve.places.place_roles",
        "dfo_apis.search.resolve.places.place_set",
        "dfo_apis.search.resolve.places.wholes.coverage_series",
        "dfo_apis.search.resolve.places.wholes.whole_totals",
        "dfo_apis.search.runtime.config",
        "dfo_apis.search.runtime.degraded_reads",
        "dfo_apis.search.runtime.errors",
        "dfo_apis.search.runtime.extraction_store",
        "dfo_apis.search.runtime.response_cache",
        "dfo_apis.search.scope.sources",
        "dfo_apis.search.service.codes",
        "dfo_apis.search.service.core",
        "dfo_apis.search.service.fanout",
    }
)


def test_render_plan_imports_without_the_engine():
    """`dfo_apis.search.render.plan` and the heading facts it reads load first and alone: none of
    them imports a module that was under `search.engine`, the engine that imports the renderer
    back."""
    script = (
        "import sys\n"
        "import dfo_apis.search.render.plan\n"
        f"engine_packages = {_ENGINE_PACKAGES!r}\n"
        f"engine_modules = {sorted(_ENGINE_MODULES)!r}\n"
        "leaked = sorted(\n"
        "    m for m in sys.modules\n"
        "    if m in engine_modules or m in engine_packages\n"
        "    or m.startswith(tuple(p + '.' for p in engine_packages))\n"
        ")\n"
        "assert not leaked, f'render import pulled in: {leaked}'\n"
        f"allowed = {sorted(_ALLOWED_SEARCH_MODULES)!r}\n"
        "loaded = sorted(\n"
        "    m for m, module in list(sys.modules.items())\n"
        "    if (m == 'dfo_apis.search' or m.startswith('dfo_apis.search.'))\n"
        "    and getattr(module, '__path__', None) is None\n"
        ")\n"
        "outside = [m for m in loaded if m not in allowed]\n"
        "assert not outside, f'render import loaded Search modules outside the allowed set: {outside}'\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
