"""Storage and publication shared by the jobs that publish versioned artefacts.

Under a format root, `POINTER_FILE` names one immutable build directory under `VERSIONS_PREFIX`.
"""

from __future__ import annotations

from typing import Final

POINTER_FILE: Final[str] = "current.json"
"""A publish writes it last, so it is the commit point."""

VERSIONS_PREFIX: Final[str] = "versions"
"""Each `versions/<build_id>/` is written once, by the run that created it."""

__all__ = ["POINTER_FILE", "VERSIONS_PREFIX"]
