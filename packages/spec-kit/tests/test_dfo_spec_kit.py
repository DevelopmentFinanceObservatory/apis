import subprocess
import sys
from importlib.metadata import version

import dfo_spec_kit
from dfo_spec_kit import identity


def test_version() -> None:
    assert dfo_spec_kit.__version__ == version("dfo-spec-kit")


def test_identity_version_constant() -> None:
    assert identity.IDENTITY_VERSION == "spec1"


def test_top_level_exports_only_version() -> None:
    """Each name is public from one path only."""
    assert dfo_spec_kit.__all__ == ["__version__"]


def test_identity_import_loads_no_unit_registry() -> None:
    """So a bad units.json cannot break identity. A fresh interpreter, since this one has imported
    `dfo_spec_kit.units`.
    """
    probe = (
        "import sys, dfo_spec_kit.identity; "
        "assert 'dfo_spec_kit.units' not in sys.modules, sorted(sys.modules)"
    )
    subprocess.run([sys.executable, "-c", probe], check=True)
