"""Pointer versions shared by the two readers and their publication jobs."""

import json
import os
from typing import Final

RELEASE_FORMAT: Final[int] = 6
CATALOGUE_FORMAT: Final[int] = 8


def check_reader_formats() -> None:
    """Reject a deployment targeting different pointers before any read or write."""
    pins = os.environ.get("DFO_GRAPH_READER_FORMATS")
    if pins is None:
        return
    versions = {"release": RELEASE_FORMAT, "catalogue": CATALOGUE_FORMAT}
    if json.loads(pins) != versions:
        raise ValueError(f"Update graph_reader_formats for this image to {versions}")
