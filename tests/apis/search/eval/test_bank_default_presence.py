"""Settled variables must not change the Graph batches for another case."""

import json
from unittest.mock import patch

import httpx

from dfo_apis.search.eval.bank_cli import offline
from dfo_apis.search.eval.run.bank import Bank, data_reads
from dfo_data_tools.datacommons.graph.client import GraphClient
from dfo_data_tools.materialise.reads.default_presence import read_default_presence
from dfo_data_tools.platform.generation.fake import FakeGeneration
from tests.data_tools.materialise._scope_availability import ScopeAvailability


def test_replay_overlapping_scopes_in_reverse_order(tmp_path):
    path = tmp_path / "scopes.gz"
    recording = Bank(path, recording=True)
    places = {"A": ("a", "b"), "B": tuple(f"x{i:03}" for i in range(121))}
    availability = ScopeAvailability(data=[(sv, p) for sv, ids in places.items() for p in ids])

    def respond(_transport, request):
        nodes = json.loads(request.read())["nodes"]
        arcs = {"typeOf": {"nodes": [{"dcid": "Country"}]}}
        return httpx.Response(200, json={"data": {key: {"arcs": arcs} for key in nodes}})

    def check(client, variables):
        result = read_default_presence(
            graph=client,
            availability=availability,
            stat_vars=variables,
            consulted=variables,
            settle=True,
        )
        for sv in variables:
            assert result.scope(sv).places == places[sv]

    with (
        patch.object(httpx.HTTPTransport, "handle_request", side_effect=respond),
        data_reads(recording),
        GraphClient(
            base_url="https://graph.invalid", generation=FakeGeneration(token="record")
        ) as client,
    ):
        check(client, ["A"])
        check(client, ["A", "B"])
    recording.save()
    replay = Bank(path, recording=False)
    with (
        offline(replay),
        data_reads(replay),
        GraphClient(
            base_url="https://graph.invalid", generation=FakeGeneration(token="replay")
        ) as client,
    ):
        check(client, ["A", "B"])
        check(client, ["A"])
    replay.check()
