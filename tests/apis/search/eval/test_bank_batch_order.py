"""A complete HTTP batch remains addressable regardless of overlap and caller order."""

import json
from unittest.mock import patch

import httpx

from dfo_apis.search.eval.bank_cli import offline
from dfo_apis.search.eval.run.bank import Bank, data_reads
from dfo_data_tools.datacommons.graph.client import GraphClient


def test_overlapping_property_batches_replay_in_reverse_order(tmp_path):
    path = tmp_path / "reads.gz"
    recording = Bank(path, recording=True)
    batches = [["a", "b"], ["b", "c"]]

    def respond(_transport, request):
        nodes = json.loads(request.read())["nodes"]
        return httpx.Response(200, json={"data": {key: {} for key in nodes}})

    with (
        patch.object(httpx.HTTPTransport, "handle_request", side_effect=respond),
        data_reads(recording),
        GraphClient(base_url="https://graph.invalid") as client,
    ):
        for batch in batches:
            assert client.node_observation_properties_batch(batch) == dict.fromkeys(batch, ())
    recording.save()
    replay = Bank(path, recording=False)
    with (
        offline(replay),
        data_reads(replay),
        GraphClient(base_url="https://graph.invalid") as client,
    ):
        for batch in reversed(batches):
            assert client.node_observation_properties_batch(batch) == dict.fromkeys(batch, ())
    replay.check()


def test_overlapping_subject_batches_replay_in_reverse_order(tmp_path):
    from dfo_apis.search.retrieval.clients.graph_client import LiveGraphClient

    path = tmp_path / "subjects.gz"
    recording = Bank(path, recording=True)
    batches = [["a", "b"], ["b", "c"]]

    def respond(_transport, request):
        nodes = json.loads(request.read())["nodes"]
        arcs = {"memberOf": {"nodes": [{"dcid": "child"}]}}
        return httpx.Response(200, json={"data": {key: {"arcs": arcs} for key in nodes}})

    def check_batch(client, batch):
        pages = client.node_subjects_many(batch, property="memberOf", max_results=10)
        assert {key: page.dcids for key, page in pages.items()} == dict.fromkeys(batch, ("child",))

    with (
        patch.object(httpx.HTTPTransport, "handle_request", side_effect=respond),
        data_reads(recording),
        LiveGraphClient(base="https://graph.invalid") as client,
    ):
        for batch in batches:
            check_batch(client, batch)
    recording.save()
    replay = Bank(path, recording=False)
    with (
        offline(replay),
        data_reads(replay),
        LiveGraphClient(base="https://graph.invalid") as client,
    ):
        for batch in reversed(batches):
            check_batch(client, batch)
    replay.check()
