"""A complete HTTP batch remains addressable regardless of overlap and caller order."""

import json
from unittest.mock import patch

import httpx

from dfo_data_tools.datacommons.graph.client import GraphClient
from search.eval.bank import Bank, data_reads
from search.eval.bank_cli import offline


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
