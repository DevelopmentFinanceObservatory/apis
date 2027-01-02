"""`dfo_apis.datasets` runs without the packages only the `engine` extra installs. Resolvekit is not
one: a role-bearing mint classes its entities by a membership policy built from it. CI's
`datasets_only_install` job runs this file on the `datasets` extra alone.
"""

from __future__ import annotations

import subprocess
import sys

_ENGINE_ONLY_PACKAGES = ("google.genai",)

# The Search modules that importing the Datasets surface may load. Neither loads Search's settings,
# which the maintenance job has none of.
_ALLOWED_SEARCH_MODULES = frozenset(
    {
        "dfo_apis.search.families.dataset_content",
        "dfo_apis.search.models.parts.departure",
        "dfo_apis.search.models.spec.coverage",
        "dfo_apis.search.models.spec.observations",
        "dfo_apis.search.models.spec.spec_id",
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
        "leaked = sorted(m for m in sys.modules if m.startswith('search.engine'))\n"
        "assert not leaked, f'dfo_apis.datasets.doors.surface import pulled in: {leaked}'\n"
        "assert 'resolvekit' not in sys.modules, 'dfo_apis.datasets.doors.surface import loaded resolvekit'\n"
        f"allowed = {sorted(_ALLOWED_SEARCH_MODULES)!r}\n"
        "loaded = sorted(\n"
        "    m for m, module in list(sys.modules.items())\n"
        "    if (m in ('search', 'dfo_apis.search') or m.startswith(('search.', 'dfo_apis.search.')))\n"
        "    and getattr(module, '__path__', None) is None\n"
        ")\n"
        "outside = [m for m in loaded if m not in allowed]\n"
        "assert not outside, f'dfo_apis.datasets.doors.surface import loaded Search modules outside the allowed set: {outside}'\n"
    )


def test_a_role_bearing_mint_checks_its_entities_without_engine_only_packages():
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
