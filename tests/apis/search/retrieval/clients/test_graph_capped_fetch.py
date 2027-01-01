from __future__ import annotations

import json

import pytest

from dfo_apis.search.retrieval.clients.graph_client import LiveGraphClient
from dfo_apis.search.runtime.errors import GraphCapExceededError, GraphInfraError
from dfo_data_tools.platform.generation.stamp import UNKNOWN_KEY

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


class _FakeStreamResponse:
    def __init__(self, chunks: list[bytes], *, status_code: int = 200):
        self._chunks = chunks
        self.status_code = status_code
        self.pulled: list[bytes] = []

    def __enter__(self) -> _FakeStreamResponse:
        return self

    def __exit__(self, *exc_info: object) -> bool:
        return False

    def iter_bytes(self):
        for chunk in self._chunks:
            self.pulled.append(chunk)
            yield chunk

    def read(self) -> None:
        pass


def test_observation_facets_batch_byte_cap_aborts_the_stream_before_full_read(monkeypatch):
    fake_response = _FakeStreamResponse([b"a" * 500, b"b" * 500, b"c" * 500])

    def fake_stream(method, url, *, json=None, headers=None, timeout=None):
        assert method == "POST"
        return fake_response

    client = LiveGraphClient(base="http://fake")
    monkeypatch.setattr(client._client._ours._transport._client, "stream", fake_stream)

    with pytest.raises(GraphCapExceededError) as exc_info:
        client.observation_facets_batch(["sv1"], ["e1"], needs_dates=True, max_bytes=800)

    assert exc_info.value.cap_kind == "bytes"
    assert exc_info.value.cap == 800
    assert exc_info.value.observed == 1000
    assert len(fake_response.pulled) == 2, "the third chunk must never be pulled off the wire"
    assert client._client._ours._observations._obs_cache == {}


def test_observation_facets_batch_byte_cap_not_tripped_returns_normally(monkeypatch):
    body = {
        "facets": {},
        "byVariable": {"sv1": {"byEntity": {"e1": {"orderedFacets": []}}}},
    }
    fake_response = _FakeStreamResponse([json.dumps(body).encode()])

    def fake_stream(method, url, *, json=None, headers=None, timeout=None):
        return fake_response

    client = LiveGraphClient(base="http://fake")
    monkeypatch.setattr(client._client._ours._transport._client, "stream", fake_stream)

    result = client.observation_facets_batch(["sv1"], ["e1"], max_bytes=1_000_000)

    assert result == {"sv1": {"e1": []}}


def test_observation_facets_batch_uncapped_never_streams(monkeypatch):
    def fail_if_streamed(*args, **kwargs):
        raise AssertionError("stream() must not be called when max_bytes is None")

    def fake_post(url, json=None, headers=None):
        class _Resp:
            status_code = 200
            is_success = True

            def json(self_) -> dict:
                return {"facets": {}, "byVariable": {"sv1": {"byEntity": {"e1": {}}}}}

        return _Resp()

    client = LiveGraphClient(base="http://fake")
    monkeypatch.setattr(client._client._ours._transport._client, "stream", fail_if_streamed)
    monkeypatch.setattr(client._client._ours._transport._client, "post", fake_post)

    result = client.observation_facets_batch(["sv1"], ["e1"])

    assert result == {"sv1": {"e1": []}}


def test_post_capped_bytes_non_200_drains_only_a_bounded_snippet(monkeypatch):
    fake_response = _FakeStreamResponse([b"e" * 4096 for _ in range(50)], status_code=502)

    def fake_stream(method, url, *, json=None, headers=None, timeout=None):
        return fake_response

    client = LiveGraphClient(base="http://fake")
    monkeypatch.setattr(client._client._ours._transport._client, "stream", fake_stream)

    with pytest.raises(GraphInfraError) as exc_info:
        client.observation_facets_batch(["sv1"], ["e1"], max_bytes=1_000_000)

    assert exc_info.value.upstream_status == 502
    assert len(fake_response.pulled) < 50, (
        "the full oversized error body must never be drained off the wire"
    )


def test_warm_cache_hit_never_reaches_the_byte_cap(monkeypatch):
    body = {
        "facets": {"f1": {"provenanceId": "dc/base/TestProvenance"}},
        "byVariable": {
            "sv1": {
                "byEntity": {
                    "e1": {
                        "orderedFacets": [
                            {
                                "facetId": "f1",
                                "earliestDate": "P00000",
                                "latestDate": "P00004",
                                "obsCount": 5,
                                "observations": [
                                    {"date": f"P{i:05d}", "value": float(i)} for i in range(5)
                                ],
                            }
                        ]
                    }
                }
            }
        },
    }

    def fake_post(url, json=None, headers=None):
        class _Resp:
            status_code = 200
            is_success = True

            def json(self_) -> dict:
                return body

        return _Resp()

    client = LiveGraphClient(base="http://fake")
    monkeypatch.setattr(client._client._ours._transport._client, "post", fake_post)

    client.observation_facets_batch(["sv1"], ["e1"], needs_dates=True)
    assert (UNKNOWN_KEY, "sv1", "e1", True, None) in client._client._ours._observations._obs_cache

    def fail_if_streamed(*args, **kwargs):
        raise AssertionError("a cache hit must never stream over the wire")

    monkeypatch.setattr(client._client._ours._transport._client, "stream", fail_if_streamed)

    result = client.observation_facets_batch(["sv1"], ["e1"], needs_dates=True, max_bytes=1)
    assert len(result["sv1"]["e1"]) == 1
    assert len(result["sv1"]["e1"][0].dates) == 5
