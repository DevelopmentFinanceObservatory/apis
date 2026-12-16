"""Private journey measurements use only in-process HTTP doubles."""

import asyncio
import json

import httpx
import pytest

from scripts import step_zero_journeys as journeys


def _measure(handler, *, questions=(), datasets=()):
    async def run():
        async with (
            httpx.AsyncClient(
                base_url="http://localhost:8000",
                headers={"X-Serverless-Authorization": "Bearer secret"},
                transport=httpx.MockTransport(handler),
            ) as api,
            httpx.AsyncClient(transport=httpx.MockTransport(handler)) as storage,
        ):
            return await journeys.measure(
                api, storage, {"questions": questions, "datasets": datasets}, "inline"
            )

    report = asyncio.run(run())
    assert "secret" not in json.dumps(report)
    return report


def test_sse_keeps_empty_and_truncated_streams_and_accepts_zero():
    def handler(request):
        assert request.url.path == "/api/search/resolve"
        assert request.headers["accept"] == "text/event-stream"
        body = json.loads(request.content)
        assert body["response_options"]["include_observations"]
        question = body["input"]["query"]
        events = [
            ("accepted", {}),
            ("interpretation", {}),
            ("response", {"response": {"parts": [{"status": question}]}}),
        ]
        if question == "definite":
            events.append(
                ("observations", {"observations": {"series": [{"points": [{"value": 0}]}]}})
            )
        if question != "secret":
            events.append(("done", {}))
        return httpx.Response(
            200,
            text="".join(f"event: {event}\ndata: {json.dumps(data)}\n\n" for event, data in events),
        )

    report = _measure(handler, questions=["definite", "no_data", "secret"])
    answer, empty, truncated = report["search"]
    assert answer["accepted_ms"] <= answer["interpretation_ms"] <= answer["first_definite_ms"]
    assert answer["answer_ms"] <= answer["preview_ms"] <= answer["complete_ms"]
    assert empty["empty"] and "preview_ms" not in empty and "first_definite_ms" not in empty
    assert truncated["error"] == "ValueError"
    assert report["search_ms"]["preview_ms"]["missing"] == 2
    assert report["search_ms"]["complete_ms"]["n"] == 2


@pytest.mark.parametrize("status", [200, 202, 303])
def test_csv_redirects_and_storage_isolation(status):
    file = "/api/datasets/secret/files/secret"
    poll = "/api/datasets/operations/secret"
    target = "https://storage.googleapis.com/bucket/file?signature=secret"
    manifest = {
        "coverage": {"rows": 0},
        "artifacts": [{"url": file, "rendering": {"format": "csv", "bundle": False}}],
    }

    def handler(request):
        if str(request.url) == target:
            assert "x-serverless-authorization" not in request.headers
            return httpx.Response(200, content=b"header\n")
        assert request.headers["x-serverless-authorization"] == "Bearer secret"
        if request.url.path == file:
            return httpx.Response(302, headers={"location": target})
        if request.url.path == poll:
            return httpx.Response(200, json={"operation": {"status": "done"}, "manifest": manifest})
        assert request.method == "POST" and request.url.path == "/api/datasets"
        assert json.loads(request.content)["options"] == {"format": "csv", "bundle": False}
        if status == 202:
            return httpx.Response(
                202,
                headers={"location": poll},
                json={"operation": {"status": "pending", "retry_after_ms": 0}},
            )
        if status == 303:
            return httpx.Response(303, headers={"location": file})
        return httpx.Response(200, json=manifest)

    (sample,) = _measure(handler, datasets=[{"kind": "spec_id", "spec_id": "secret"}])["csv"]
    assert sample["post_status"] == status
    assert ("redirect_303_ms" in sample) == (status == 303)
    if status != 303:
        assert sample["empty"] and sample["post_ms"] <= sample["manifest_ms"]
    assert sample["redirect_302_ms"] <= sample["first_byte_ms"] <= sample["last_byte_ms"]
    assert sample["bytes"] == 7


@pytest.mark.parametrize("status", [302, 303])
def test_rejects_external_redirects_without_disclosing_urls(status):
    def handler(request):
        assert request.url.host == "localhost"
        if status == 302 and request.method == "POST":
            return httpx.Response(303, headers={"location": "/api/datasets/file"})
        return httpx.Response(status, headers={"location": "https://external.invalid/secret"})

    (sample,) = _measure(handler, datasets=[{}])["csv"]
    assert sample["error"] == "ValueError"


@pytest.mark.parametrize(
    "origin", ["https://prod.invalid", "http://secret@localhost", "http://localhost/path"]
)
def test_origin_rejects_other_services(origin):
    with pytest.raises(ValueError):
        journeys._origin(origin)
