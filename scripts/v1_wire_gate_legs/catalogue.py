"""Catalogue leg: the Graph requests that read a loaded origin catalogue, which the gate's
fake catalogue is not. It binds the tree's own sample build, `tests/fixtures/origin_catalogue`,
whose format is the one the tree's code reads. Its DCP reads come from
`v1_wire_gate_data/recordings/graph.json.gz`, which it shares with the Graph leg
(`transport.SHARED_RECORDINGS`). Recording this leg adds the reads that file lacks."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from pathlib import Path

from v1_wire_gate_legs._recorded import recorded_inputs

SURFACES = frozenset({"GRAPH"})


@contextlib.contextmanager
def inputs(data: Path, work: Path, *, recording: bool) -> Iterator[None]:
    from dfo_data_tools.indexes.origin_catalogue.serving import service
    from dfo_data_tools.indexes.origin_catalogue.tables.schema import FORMAT_ROOT
    from tests.data_tools.indexes.origin_catalogue import fake_catalogue

    sample = Path(fake_catalogue.__file__).resolve().parents[3] / "fixtures" / "origin_catalogue"
    root = work.resolve() / "origin-catalogue"
    root.mkdir(parents=True)
    (root / FORMAT_ROOT).symlink_to(sample, target_is_directory=True)
    catalogue = service.CatalogueService(artifact_uri=root.as_uri(), recheck_seconds=0)
    with (
        service.singleton.poisoned_for_test(catalogue),
        recorded_inputs(data, "catalogue", recording=recording),
    ):
        yield
