"""Checks that `dfo_apis.datasets` runs without the `engine` extra's own packages.

A fresh subprocess blocks the packages only `engine` installs (google-genai), so the check holds
in a test environment that carries every extra. Resolvekit is not one of them: a role-bearing
mint classes its entities by the membership policy (`dfo_apis.search.models.terms.role_kinds`), which is built from
resolvekit's stores, so the `datasets` extra installs dfo-data-tools's `resolve` extra. CI's
`datasets_only_install` job runs this file on the `datasets` extra alone, where the role check
fails if `datasets` stops declaring a package it needs. Importing `dfo_apis.datasets.doors.surface` still loads no
resolvekit.
"""

from __future__ import annotations

import subprocess
import sys

_ENGINE_ONLY_PACKAGES = ("google.genai",)

# The Search modules (package `__init__`s aside, which count with their children) that importing
# the Datasets surface may load: what it loads once the Search hubs re-export nothing, each
# named where it now lives.
_ALLOWED_SEARCH_MODULES = frozenset(
    {
        "dfo_apis.search.models.parts.departure",
        "dfo_apis.search.models.spec.coverage",
        "dfo_apis.search.models.spec.observations",
        "dfo_apis.search.models.terms.base",
        "dfo_apis.search.models.terms.entity",
        "dfo_apis.search.models.terms.grammar",
        "dfo_apis.search.models.terms.identity",
        "dfo_apis.search.models.terms.role_kinds",
        "dfo_apis.search.models.terms.scope_window",
        "dfo_apis.search.models.terms.vocab",
        "dfo_apis.search.render.observations",
        "dfo_apis.search.render.phrases.labels",
        "dfo_apis.search.runtime.observation_settings",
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

_BLOCK = (
    "import sys\n"
    "from importlib.abc import MetaPathFinder\n"
    "class Block(MetaPathFinder):\n"
    "    def find_spec(self, name, path, target=None):\n"
    f"        if name.startswith({_ENGINE_ONLY_PACKAGES!r}):\n"
    "            raise ImportError(f'{name} is installed only by the engine extra')\n"
    "sys.meta_path.insert(0, Block())\n"
)


def _run_blocked(script: str) -> None:
    result = subprocess.run(
        [sys.executable, "-c", _BLOCK + script],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_import_does_not_need_engine_only_packages():
    _run_blocked(
        "import dfo_apis.datasets.doors.surface\n"
        f"engine_packages = {_ENGINE_PACKAGES!r}\n"
        f"engine_modules = {sorted(_ENGINE_MODULES)!r}\n"
        "leaked = sorted(\n"
        "    m for m in sys.modules\n"
        "    if m in engine_modules or m in engine_packages\n"
        "    or m.startswith(tuple(p + '.' for p in engine_packages))\n"
        ")\n"
        "assert not leaked, f'dfo_apis.datasets.doors.surface import pulled in: {leaked}'\n"
        "assert 'resolvekit' not in sys.modules, 'dfo_apis.datasets.doors.surface import loaded resolvekit'\n"
        f"allowed = {sorted(_ALLOWED_SEARCH_MODULES)!r}\n"
        "loaded = sorted(\n"
        "    m for m, module in list(sys.modules.items())\n"
        "    if (m == 'dfo_apis.search' or m.startswith('dfo_apis.search.'))\n"
        "    and getattr(module, '__path__', None) is None\n"
        ")\n"
        "outside = [m for m in loaded if m not in allowed]\n"
        "assert not outside, f'dfo_apis.datasets.doors.surface import loaded Search modules outside the allowed set: {outside}'\n"
    )


def test_a_role_bearing_mint_checks_its_entities_without_engine_only_packages():
    """The role check a mint binding Kenya as recipient runs, in the session release the
    subprocess inherits (`tests/conftest.py`)."""
    _run_blocked(
        "from dfo_data_tools.indexes.code_index.model.shared import get_index\n"
        "from dfo_data_tools.indexes.binding.release import bound_served_release\n"
        "from dfo_data_tools.release.serving.service import get_release_service\n"
        "from dfo_apis.search.models.terms.role_kinds import check_role_kinds\n"
        "with bound_served_release(get_release_service()):\n"
        "    check_role_kinds(\n"
        "        {'destination': ['country/KEN']},\n"
        "        read_types=lambda dcids: {dcid: ('Country',) for dcid in dcids},\n"
        "        code_index=get_index(),\n"
        "        family=None,\n"
        "    )\n"
    )
