"""Tests for graphref and graphrefs grounding functions."""

from __future__ import annotations

import pytest

from dfo_apis.search.models.terms.grammar import GraphRef
from dfo_apis.search.retrieval.graph_reads.ground import graphref, graphrefs
from dfo_apis.search.runtime.errors import EngineInfraError, GroundingMiss
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


class TestGraphref:
    def test_existing_node_returns_graphref(self):
        graph = FakeGraph()
        ref = graphref("country/ETH", graph=graph)
        assert isinstance(ref, GraphRef)
        assert ref.ref == "country/ETH"
        assert ref.label == "Ethiopia"

    def test_absent_node_raises_grounding_miss(self):
        graph = FakeGraph()
        with pytest.raises(GroundingMiss) as exc_info:
            graphref("country/DOESNOTEXIST", graph=graph)
        assert exc_info.value.dcid == "country/DOESNOTEXIST"

    def test_transport_error_raises_engine_infra_error(self):
        graph = FakeGraph(raise_on_call=True)
        with pytest.raises(EngineInfraError):
            graphref("country/ETH", graph=graph)

    def test_well_known_nodes(self):
        graph = FakeGraph()
        for dcid, expected_label in [
            ("Person", "Person"),
            ("GrossDomesticProduction", "GrossDomesticProduction"),
            (
                "Amount_EconomicActivity_GrossDomesticProduction_Nominal",
                "Nominal gross domestic product",
            ),
        ]:
            ref = graphref(dcid, graph=graph)
            assert ref.ref == dcid
            assert ref.label == expected_label


class TestGraphrefs:
    def test_all_confirmed(self):
        graph = FakeGraph()
        refs = graphrefs(["country/ETH", "country/KEN"], graph=graph)
        assert len(refs) == 2
        dcids = {r.ref for r in refs}
        assert dcids == {"country/ETH", "country/KEN"}

    def test_absent_node_dropped(self):
        graph = FakeGraph()
        refs = graphrefs(["country/ETH", "country/MISSING", "country/KEN"], graph=graph)
        assert len(refs) == 2
        assert all(r.ref != "country/MISSING" for r in refs)

    def test_all_absent(self):
        graph = FakeGraph()
        refs = graphrefs(["MISSING_1", "MISSING_2"], graph=graph)
        assert refs == []

    def test_transport_error_propagates(self):
        graph = FakeGraph(raise_on_call=True)
        with pytest.raises(EngineInfraError):
            graphrefs(["country/ETH"], graph=graph)
