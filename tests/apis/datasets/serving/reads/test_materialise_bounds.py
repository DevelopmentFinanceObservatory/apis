"""Materialisation ceilings report the unit used to measure the overage."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import pytest

from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.datacommons.sdmx.errors import SdmxCapExceededError
from dfo_data_tools.materialise.facets.candidates import FacetBinding
from dfo_data_tools.materialise.run.pipeline import materialise_spec
from dfo_data_tools.materialise.run.request import MaterialisationRequest
from dfo_data_tools.materialise.vocabulary.errors import OverCeilingError
from dfo_data_tools.materialise.vocabulary.window import RequestedWindow
from tests.apis.datasets._bounds_doubles import (
    _RECIPIENT,
    _coverage_index,
)
from tests.data_tools.materialise.conftest import FakeGraphReader


class _AlwaysCapExceededSdmxClient:
    """A minimal SDMX client double whose `stream_data_batches()` raises a chosen cap error.

    Coverage supplies facet candidates, so tests call only the fetch method.
    """

    def __init__(self, *, cap_kind: str, cap: int, observed: int) -> None:
        self._cap_kind = cap_kind
        self._cap = cap
        self._observed = observed

    @contextmanager
    def stream_data_batches(self, **_kwargs: object) -> Iterator[object]:
        raise SdmxCapExceededError(
            f"SDMX /data read exceeded the {self._cap_kind} cap of {self._cap}",
            cap_kind=self._cap_kind,
            cap=self._cap,
            observed=self._observed,
        )
        yield  # pragma: no cover, unreachable; makes this a generator function


def test_byte_cap_exceeded_labels_the_detail_in_bytes_not_rows():
    """A byte-cap refusal labels `observed` in bytes."""
    stat_var = "dcid:BoundsTestByteCap"
    facet = Facet(
        facet_id="facet1",
        provenance_id="OECD_DAC2A",
        measurement_method="GrantEquivalent",
        unit="USD",
        obs_count=1,
        earliest_date="2000",
        latest_date="2099",
    )
    # The graph facet probe keys on the bare dcid.
    graph = FakeGraphReader(facets={(stat_var.removeprefix("dcid:"), _RECIPIENT): [facet]})
    request = MaterialisationRequest(
        stat_var=stat_var,
        role_bindings={"recipient": [_RECIPIENT]},
        declared_roles=("recipient",),
        facet_bindings={
            "provenance": FacetBinding(state="bound", ref="OECD_DAC2A"),
            "measurementMethod": FacetBinding(state="bound", ref="GrantEquivalent"),
            "unit": FacetBinding(state="bound", ref="USD"),
        },
        window=RequestedWindow(kind="all"),
    )
    sdmx = _AlwaysCapExceededSdmxClient(cap_kind="bytes", cap=1_000_000, observed=1_048_576)

    with pytest.raises(OverCeilingError) as excinfo:
        materialise_spec(
            request,
            sdmx=sdmx,
            graph=graph,
            parties={},
            ceiling=5,
            materialiser_build="test-build",
            capability_version="cap-v1",
            coverage=_coverage_index([(stat_var, _RECIPIENT)]),
        )

    assert excinfo.value.code == "too_many_rows"
    assert excinfo.value.detail is not None
    assert "1048576 bytes" in excinfo.value.detail
    assert "1048576 rows" not in excinfo.value.detail
