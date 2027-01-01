"""The presentation contract bundle (`catalogue/`), shipped as package data."""

from __future__ import annotations

from importlib import resources
from pathlib import Path

__all__ = ["bundle_dir"]


def bundle_dir() -> Path:
    """The installed `catalogue/` directory, from a checkout or a wheel."""
    return Path(str(resources.files("dfo_spec_kit_components").joinpath("catalogue")))
