"""Graph leg: Graph requests answered with the Graph and Skills surfaces mounted, their DCP
reads served from `v1_wire_gate_data/recordings/graph.json.gz`."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from pathlib import Path

from v1_wire_gate_legs._recorded import recorded_inputs

SURFACES = frozenset({"GRAPH", "SKILLS"})


@contextlib.contextmanager
def inputs(data: Path, work: Path, *, recording: bool) -> Iterator[None]:
    with recorded_inputs(data, "graph", recording=recording):
        yield
