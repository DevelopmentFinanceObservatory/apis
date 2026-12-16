"""The bank passes recognised batch refusals through to Graph."""

import json
from unittest.mock import patch

import httpx
import pytest

from dfo_apis.search.eval.bank_cli import offline
from dfo_apis.search.eval.run.bank import Bank, BankError, data_reads
from dfo_data_tools.datacommons.graph.client import GraphClient

_PAGE = "<title>403</title>403 Forbidden"
_BASE = "https://graph.invalid/core/api"


def _refusal():
    return httpx.Response(403, headers={"content-type": "text/html"}, text=_PAGE)


def test_refused_node_batch_splits_during_record_and_replay(tmp_path):
    path = tmp_path / "reads.gz"
    recording = Bank(path, recording=True)
    names = {"a": "Alpha", "b": "Beta"}
    batches = []

    def respond(_transport, request):
        nodes = set(json.loads(request.read())["nodes"])
        batches.append(nodes)
        if len(nodes) > 1:
            return _refusal()
        node = next(iter(nodes))
        arcs = {"name": {"nodes": [{"value": names[node]}]}}
        return httpx.Response(200, json={"data": {node: {"arcs": arcs}}})

    with (
        patch.object(httpx.HTTPTransport, "handle_request", side_effect=respond),
        data_reads(recording),
        GraphClient(base_url=_BASE) as client,
    ):
        assert client.node_labels_batch(list(names)) == names
    assert batches[0] == set(names)
    assert {"a"} in batches and {"b"} in batches
    recording.save()
    replay = Bank(path, recording=False)
    with offline(replay), data_reads(replay), GraphClient(base_url=_BASE) as client:
        assert client.node_labels_batch(list(names)) == names
    replay.check()


def test_observation_get_keeps_the_refusal(tmp_path):
    path = tmp_path / "reads.gz"
    recording = Bank(path, recording=True)
    request = httpx.Request("GET", _BASE + "/v2/observation")
    assert recording.upstream(request, _refusal).status_code == 403
    recording.save()
    replay = Bank(path, recording=False)
    response = replay.upstream(request, lambda: pytest.fail("unexpected fetch"))
    assert response.read() == _PAGE.encode()
    assert response.status_code == 403


@pytest.mark.parametrize(
    ("status", "path", "body"),
    [
        (401, "/v2/node", _PAGE),
        (403, "/v2/node", "denied"),
        (403, "/data", _PAGE),
        (403, "/v2/observation", _PAGE),
        (429, "/v2/node", _PAGE),
    ],
)
def test_recording_stops_for_other_refusals(tmp_path, status, path, body):
    bank = Bank(tmp_path / "reads.gz", recording=True)
    request = httpx.Request("POST", _BASE + path)
    response = httpx.Response(status, headers={"content-type": "text/html"}, text=body)
    with pytest.raises(BankError, match=f"HTTP {status}"):
        bank.upstream(request, lambda: response)
