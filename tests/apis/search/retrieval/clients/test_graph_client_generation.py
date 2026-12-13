"""Checks that graph-generation changes invalidate LiveGraphClient caches."""

from __future__ import annotations

import pytest

from dfo_apis.search.retrieval.clients.graph_client import LiveGraphClient
from dfo_data_tools.datacommons.graph import transport
from dfo_data_tools.platform.generation.fake import FakeGeneration
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import FakeCatalogue

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def test_obs_cache_hit_under_same_token_miss_after_advance(monkeypatch) -> None:
    calls: list[dict] = []

    def fake_post(self, path, payload, *, deadline=None):
        calls.append(payload)
        return {
            "facets": {},
            "byVariable": {"sv1": {"byEntity": {"e1": {"orderedFacets": []}}}},
        }

    monkeypatch.setattr(transport.GraphTransport, "post", fake_post)
    generation = FakeGeneration(token="gen-a")
    client = LiveGraphClient(base="http://fake", generation=generation)

    client.observation_facets(stat_var="sv1", entity="e1")
    client.observation_facets(stat_var="sv1", entity="e1")
    assert len(calls) == 1

    generation.advance("gen-b")
    client.observation_facets(stat_var="sv1", entity="e1")
    assert len(calls) == 2


def test_detect_cache_hit_under_same_token_miss_after_advance(monkeypatch, bind_catalogue) -> None:
    bind_catalogue(FakeCatalogue(un_system_enabled=False))
    calls: list[dict] = []

    def fake_post(self, path, payload, *, deadline=None):
        calls.append(payload)
        return {"entities": []}

    monkeypatch.setattr(transport.GraphTransport, "post", fake_post)
    generation = FakeGeneration(token="gen-a")
    client = LiveGraphClient(base="http://fake", generation=generation)

    client.detect_svs("total population")
    client.detect_svs("total population")
    assert len(calls) == 1

    generation.advance("gen-b")
    client.detect_svs("total population")
    assert len(calls) == 2
