"""Overlapping place probes must replay even when callers change order."""

import json
from time import monotonic
from unittest.mock import patch

import httpx

from dfo_apis.search.eval.bank_cli import offline
from dfo_apis.search.eval.run.bank import Bank, data_reads
from dfo_data_tools.datacommons.graph.client import GraphClient
from dfo_data_tools.materialise.reads.place_scope import ChecksKey, graph_places


def test_overlapping_place_checks_replay_in_reverse_order(tmp_path):
    path = tmp_path / "places.gz"
    recording = Bank(path, recording=True)
    batches = [["a", "b"], ["b", "c"]]
    seen = []

    def respond(_transport, request):
        nodes = json.loads(request.read())["nodes"]
        seen.append(nodes)
        arcs = {"typeOf": {"nodes": [{"dcid": "Country"}]}}
        return httpx.Response(200, json={"data": {key: {"arcs": arcs} for key in nodes}})

    def check(client, batch, run):
        assert graph_places(
            {"var": batch},
            graph=client,
            key=ChecksKey("stamp", run),
            deadline=None,
            window=monotonic() + 10,
            consulted=True,
        ) == frozenset(batch)

    with (
        patch.object(httpx.HTTPTransport, "handle_request", side_effect=respond),
        data_reads(recording),
        GraphClient(base_url="https://graph.invalid") as client,
    ):
        for batch in batches:
            check(client, batch, "record")
    assert seen == batches
    recording.save()
    replay = Bank(path, recording=False)
    with (
        offline(replay),
        data_reads(replay),
        GraphClient(base_url="https://graph.invalid") as client,
    ):
        for batch in reversed(batches):
            check(client, batch, "replay")
    replay.check()
