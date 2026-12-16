"""A slow place listing must form the same Graph batches during capture and replay."""

import json
from concurrent.futures import wait
from time import monotonic
from unittest.mock import patch

import httpx

from dfo_apis.search.eval.bank_cli import offline
from dfo_apis.search.eval.run.bank import Bank, data_reads
from dfo_data_tools.datacommons.graph.client import GraphClient
from dfo_data_tools.materialise.reads import default_presence, place_scope
from dfo_data_tools.platform.generation.fake import FakeGeneration
from tests.data_tools.materialise._scope_availability import ScopeAvailability


def test_slow_place_reads_keep_the_full_batch(tmp_path):
    path = tmp_path / "scopes.gz"
    places = [("A", "a"), ("B", "b")]
    availability = ScopeAvailability(data=places)
    live_windows = default_presence.EVERY_PLACE_SECONDS, place_scope.PLACE_CHECK_SECONDS

    def respond(_transport, request):
        nodes = json.loads(request.read())["nodes"]
        assert nodes == ["a", "b"]
        arcs = {"typeOf": {"nodes": [{"dcid": "Country"}]}}
        return httpx.Response(200, json={"data": {key: {"arcs": arcs} for key in nodes}})

    def check(bank):
        # Model reads that finish after the interactive windows without sleeping.
        def slow_listing(futures, *, timeout):
            assert timeout >= 600
            return wait(futures, timeout=5)

        check_places = place_scope._check_places

        def slow_check(*args, **kwargs):
            assert kwargs["bound"] - monotonic() >= 600
            return check_places(*args, **kwargs)

        with (
            data_reads(bank),
            patch.object(default_presence, "wait", slow_listing),
            patch.object(place_scope, "_check_places", slow_check),
            GraphClient(
                base_url="https://graph.invalid", generation=FakeGeneration(token="test")
            ) as client,
        ):
            result = default_presence.read_default_presence(
                graph=client, availability=availability, stat_vars=["A", "B"], consulted=[]
            )
            for sv, place in places:
                assert result.scope(sv).places == (place,)
        assert live_windows == (
            default_presence.EVERY_PLACE_SECONDS,
            place_scope.PLACE_CHECK_SECONDS,
        )

    recording = Bank(path, recording=True)
    with patch.object(httpx.HTTPTransport, "handle_request", side_effect=respond):
        check(recording)
    recording.save()
    replay = Bank(path, recording=False)
    with offline(replay):
        check(replay)
    replay.check()
