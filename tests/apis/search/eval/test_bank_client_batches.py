"""Clients above the Graph and SDMX transports must preserve overlapping batches."""

import asyncio

from dfo_apis.search.eval.run.bank import Bank, data_reads
from dfo_apis.search.retrieval.clients.sdmx_cache import CachingSdmxClient
from dfo_data_tools.indexes.entity_resolution.admission import Admission
from dfo_data_tools.indexes.entity_resolution.resolver import EntityResolver
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.data_tools.indexes.entity_resolution.conftest import FakeGraphLookup


def test_overlapping_role_series_and_parent_batches(tmp_path):
    path = tmp_path / "reads.gz"
    parents = {"a": ("x", "y"), "b": ("y", "z")}
    nodes = {key: {"subClassOf": values} for key, values in parents.items()}
    nodes["role"] = {"rangeIncludes": ("target",)}
    for recording, order in [(True, "ab"), (False, "ba")]:
        bank = Bank(path, recording=recording)
        with data_reads(bank):
            graph = FakeGraphLookup(nodes=nodes)
            admission = Admission(graph=graph)
            inner = FakeSdmxClient(observations={}, availability={})
            client = CachingSdmxClient(inner)
            for name in order:
                assert not asyncio.run(admission.admits("role", name))
                client.role_series(
                    variables=parents[name],
                    entities={"recipient": ["country/KEN"]},
                    facet_ids={"f1"},
                    max_rows=100,
                    max_bytes=100000,
                )
            expected = [parents[name] for name in order]
            assert [tuple(c["variables"]) for c in inner.series_calls] == expected
            assert [ids for ids, _ in graph.node_arcs_many_calls if len(ids) > 1] == expected
        if recording:
            bank.save()


def test_resolver_confirms_shared_candidates_again(tmp_path, _shared_resolvekit_pack):
    graph = FakeGraphLookup()
    with data_reads(Bank(tmp_path / "reads.gz", recording=True)):
        resolver = EntityResolver(graph=graph, shared=_shared_resolvekit_pack)
        for texts in [["Kenya", "France"], ["France", "India"]]:
            asyncio.run(resolver.resolve(texts))
            assert "country/FRA" in graph.node_arcs_many_calls[-1][0]
        assert len(graph.node_arcs_many_calls) == 2
