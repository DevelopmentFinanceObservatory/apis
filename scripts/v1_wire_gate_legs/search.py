"""Search leg: Search requests answered with the Graph and Skills surfaces mounted, their
graph, SDMX and model reads served from `v1_wire_gate_data/recordings/search.json.gz`, and
`GET /api/search/catalogue` served from the published sample catalogue under
`recordings/search-catalogue`."""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch

from v1_wire_gate_legs._recorded import recorded_inputs

SURFACES = frozenset({"GRAPH", "SKILLS"})


@contextlib.contextmanager
def inputs(data: Path, work: Path, *, recording: bool) -> Iterator[None]:
    catalogue = (data / "recordings" / "search-catalogue").resolve().as_uri()
    with (
        patch.dict(os.environ, {"SEARCH_CATALOGUE_URI": catalogue}),
        recorded_inputs(data, "search", recording=recording),
    ):
        yield
