"""Private journey measurements use only in-process HTTP doubles."""

import asyncio
import json

import httpx
import pytest

from scripts import step_zero_journeys as journeys
from search.eval.apis_auth import ApisAuth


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
    "origin",
    [
        "https://prod.invalid",
        "https://dfo-v2-apis-oc5c3mx6ya-nn.a.run.app.invalid",
        "http://secret@localhost",
        "http://localhost/path",
    ],
)
def test_origin_rejects_other_services(origin):
    with pytest.raises(ValueError):
        journeys._origin(origin)


def test_origin_takes_the_v2_service():
    origin = "https://dfo-v2-apis-oc5c3mx6ya-nn.a.run.app"
    assert journeys._origin(f"{origin}/") == origin


_STORAGE = "https://storage.googleapis.com/bucket/file?signature=secret"


@pytest.fixture(autouse=True)
def waits(monkeypatch):
    """Comparisons pause on a clock that only pacing moves, so a wait inside a measure shows."""
    kinds, clock = [], [0.0]

    async def pause(kind):
        kinds.append(kind)
        clock[0] += 100

    real = journeys.monotonic
    monkeypatch.setattr(journeys, "_pause", pause)
    monkeypatch.setattr(journeys, "monotonic", lambda: clock[0] or real())
    return kinds


def _service(
    log, *, commits=("abc", "abc"), v2_search_status=200, statuses=None, rows=None, new=("b",)
):
    """A stub of both APIs on one deployment. Datasets named in ``new`` build, others are stored.

    ``statuses`` maps (api, question) to an answer status, and ``rows`` (api, name) to a count.
    """
    served = iter(commits)
    statuses, rows = statuses or {}, rows or {}

    def facts(api, name):
        return {"coverage": {"rows": rows.get((api, name), 1)}}

    def handler(request):
        url, path = str(request.url), request.url.path
        if url == _STORAGE:
            return httpx.Response(200, content=b"header\n")
        log.append(f"{request.method} {path}")
        if path == "/v2":
            return httpx.Response(200, headers={"x-dfo-commit": next(served)}, json={})
        if path == "/v2/search/resolve":
            body = json.loads(request.content)
            assert list(body) == ["question"]
            status = statuses.get(("v2", body["question"]), "definite")
            parts = [] if status == "declined" else [{"status": status}]
            if status == "timed_out":
                parts = [{"status": "definite", "partial": True}]
                status = "definite"
            return httpx.Response(v2_search_status, json={"status": status, "parts": parts})
        if path == "/api/search/resolve":
            question = json.loads(request.content)["input"]["query"]
            status = statuses.get(("v1", question), "definite")
            done = {"timed_out": status == "timed_out"}
            parts = [{"status": "definite" if status == "timed_out" else status}]
            frames = [("response", {"response": {"parts": parts}}), ("done", done)]
            return httpx.Response(
                200, text="".join(f"event: {e}\ndata: {json.dumps(d)}\n\n" for e, d in frames)
            )
        if path == "/api/datasets":
            name = json.loads(request.content)["input"]["name"]
            timing = "materialise;dur=5" if name in new else ""
            return httpx.Response(
                200,
                headers={"server-timing": f"total;dur=9,{timing}"},
                json=facts("v1", name)
                | {
                    "artifacts": [
                        {"url": "/api/file", "rendering": {"format": "csv", "bundle": False}}
                    ]
                },
            )
        if path.endswith("/versions"):
            name = path.split("/")[-2][-1]
            assert request.headers["prefer"] == "wait=60"
            assert request.headers["content-type"] == "application/json"
            assert json.loads(request.content) == {}
            if name not in new:
                return httpx.Response(
                    200,
                    headers={"content-location": f"/v2/version/{name}"},
                    json=facts("v2", name),
                )
            return httpx.Response(
                202,
                headers={"location": f"/v2/jobs/{name}", "retry-after": "0"},
                json={"done": False},
            )
        if path.startswith("/v2/jobs/"):
            href = f"/v2/version/{path[-1]}"
            job = {"done": True, "status": "succeeded", "result": {"href": href}}
            return httpx.Response(200, json=job)
        if path.startswith("/v2/version/") and not path.endswith("/data"):
            return httpx.Response(200, json=facts("v2", path[-1]))
        assert path == "/api/file" or path.endswith("/data")
        return httpx.Response(302, headers={"location": _STORAGE})

    return handler


def _compare(
    handler,
    *,
    legs=("v1", "v2"),
    repeat=1,
    questions=("q0", "q1"),
    names="ab",
    origin="http://localhost:8000",
    auth=None,
):
    workload = {
        "questions": list(questions),
        "datasets": [{"name": name} for name in names],
        "v2_datasets": [f"spec_{'0' * 31}{name}" for name in names],
    }

    async def run():
        async with (
            httpx.AsyncClient(
                base_url=origin, auth=auth, transport=httpx.MockTransport(handler)
            ) as api,
            httpx.AsyncClient(transport=httpx.MockTransport(handler)) as storage,
        ):
            return await journeys.compare(api, storage, workload, "idle", legs=legs, repeat=repeat)

    report = asyncio.run(run())
    assert "secret" not in json.dumps(report)
    return report


def test_compare_times_both_legs_and_separates_new_builds(waits):
    log = []
    report = _compare(_service(log), repeat=2)
    assert report["valid"] and journeys.passed(report)
    for leg, requests in (("v1", (3, 3)), ("v2", (4, 5))):
        table = report["legs"][leg]
        assert table["answer_first"]["n"] == 2 and table["answer_repeat"]["n"] == 2
        assert table["answer_first"]["p95"] == "not enough samples"
        assert table["answer_first"]["max"] == 0 and table["rows"]["max"] == 0
        assert table["rows"]["n"] == 4
        assert table["build_stored"]["n"] == 2 and table["build_new"]["n"] == 2
        assert (
            table["build_stored_requests"]["max"],
            table["build_new_requests"]["max"],
        ) == requests
        assert table["build_new"]["failures"] == 0
    # Three warm-up questions a leg, then every timed case, each after its pause.
    assert waits.count("answer") == 6 + 8 and waits.count("build") == 8
    assert sum("search" in line for line in log) == 14
    assert "notes" in report
    assert [(row["repeat"], row["case"], row["leg"]) for row in report["search"]] == [
        (r, c, leg)
        for r in (0, 1)
        for c in (0, 1)
        for leg in (("v1", "v2") if (r + c) % 2 == 0 else ("v2", "v1"))
    ]


def test_compare_counts_failures_and_fails_an_unanswered_question():
    report = _compare(_service([], v2_search_status=429))
    answer = report["legs"]["v2"]["answer_first"]
    assert (answer["n"], answer["failures"]) == (0, 2) and "p95" not in answer
    assert report["warmup_failures"] == 3
    assert report["search"][1]["error_status"] == 429
    assert not journeys.passed(report)

    def down(request):
        if request.url.path == "/v2":
            return httpx.Response(200, headers={"x-dfo-commit": "abc"})
        if request.url.path.endswith("/versions"):
            return httpx.Response(503, json={"code": "service_unavailable"})
        return _service([])(request)

    report = _compare(down)
    assert report["valid"] and not report["questions_not_answered_by_every_leg"]
    assert not journeys.passed(report)
    assert report["legs"]["v2"]["build_unclassified"]["failures"] == 2
    assert report["legs"]["v2"]["errors"] == {"service_unavailable": 2}


def test_a_comparison_that_reached_a_limit_does_not_pass():
    report = _compare(_service([]))
    assert journeys.passed(report)
    report["legs"]["v2"]["errors"] = {"allowance_exhausted": 1}
    assert not journeys.passed(report)


@pytest.mark.parametrize(
    ("leg", "status"),
    [
        ("v2", "declined"),
        ("v2", "unsupported"),
        ("v2", "no_data"),
        ("v2", "timed_out"),
        ("v1", "timed_out"),
        ("v1", "no_data"),
    ],
)
def test_compare_times_only_questions_both_legs_answered(leg, status):
    report = _compare(_service([], statuses={(leg, "q0"): status}))
    other = "v1" if leg == "v2" else "v2"
    assert report["questions_not_answered_by_every_leg"] == [{"case": 0, "answered_by": [other]}]
    for name in ("v1", "v2"):
        assert report["legs"][name]["answer_first"]["n"] == 1
    assert report["legs"][leg]["answer_status"] == {status: 1, "definite": 1}
    assert not journeys.passed(report)


def test_compare_leaves_out_datasets_whose_row_counts_differ():
    report = _compare(_service([], rows={("v2", "a"): 2}), repeat=2)
    assert report["datasets_not_compared"] == [{"case": 0, "row_counts": {"v1": [1], "v2": [2]}}]
    for leg in ("v1", "v2"):
        table = report["legs"][leg]
        # Only dataset "b", which the stub builds on every ask, is left.
        assert table["rows"]["n"] == 2 and table["build_new"]["n"] == 2
        assert table["build_stored"]["n"] == 0


@pytest.mark.parametrize(("names", "new", "leads"), [("abcd", "bd", 1), ("abc", "abc", None)])
def test_each_leg_leads_as_many_new_builds(names, new, leads):
    report = _compare(_service([], new=tuple(new)), names=names, questions=())
    counts = report["new_build_leads"]
    if leads:
        assert counts == {"v1": leads, "v2": leads}
    else:
        assert counts == {"v1": 2, "v2": 1}


def test_a_build_over_the_anonymous_limit_keeps_its_code():
    def handler(request):
        if request.url.path.endswith("/versions"):
            problem = {
                "code": "unauthenticated",
                "cause": "build_over_anonymous_cap",
                "params": {"rows_estimated": 200_000, "cap": 100_000},
            }
            return httpx.Response(401, json=problem)
        return _service([])(request)

    report = _compare(
        handler,
        origin="https://dfo-v2-apis-oc5c3mx6ya-nn.a.run.app",
        auth=ApisAuth(static_token="secret"),
    )
    sample = next(row for row in report["csv"] if row["leg"] == "v2")
    assert sample["error"] == "BuildOverAnonymousLimit"
    assert (sample["rows_estimated"], sample["cap"], sample["error_status"]) == (
        200_000,
        100_000,
        401,
    )
    assert report["legs"]["v2"]["errors"] == {"unauthenticated": 2}


def test_compare_is_invalid_when_the_commit_changes():
    report = _compare(_service([], commits=("abc", "def")))
    assert report["commit"] == {"start": "abc", "end": "def"}
    assert not report["valid"] and not journeys.passed(report)


def test_p95_needs_twenty_samples():
    rows: list[journeys.Sample] = [{"ms": value} for value in range(1, 21)]
    assert journeys._spread(rows, "ms")["p95"] == 19
    assert journeys._spread(rows[:19], "ms")["p95"] == "not enough samples"


@pytest.mark.parametrize(
    "change",
    [
        {"v2_datasets": []},
        {"v2_datasets": ["spec_x"]},
        {"questions": [" what is the GDP of Ghana? "]},
        {"datasets": [{}] * 101, "v2_datasets": [f"spec_{'0' * 32}"] * 101},
        {"questions": ["q"] * 499},
    ],
)
def test_compare_refuses_a_workload_it_cannot_time(change):
    workload = {"questions": ["q"], "datasets": [{}], "v2_datasets": [f"spec_{'0' * 32}"]}
    journeys._check_compare(workload, ("v2",), 2)
    with pytest.raises(ValueError):
        journeys._check_compare(workload | change, ("v2",), 2)


def test_a_run_that_names_no_api_measures_v2(monkeypatch, tmp_path, capsys):
    workload = tmp_path / "workload.json"
    workload.write_text(json.dumps({"questions": ["q"], "datasets": []}))
    workload.chmod(0o600)
    legs = []

    async def compare(*_args, **options):
        legs.append(options["legs"])
        return {}

    monkeypatch.setattr(journeys, "compare", compare)
    monkeypatch.setattr(journeys, "passed", lambda _report: True)
    monkeypatch.setattr(journeys, "apis_auth", lambda: None)
    monkeypatch.setattr(journeys.logging, "disable", lambda _level: None)
    monkeypatch.setattr(
        "sys.argv",
        ["", "--origin=http://127.0.0.1:8000", "--scenario=idle", f"--workload={workload}"],
    )

    assert asyncio.run(journeys.main()) == 0
    assert legs == [("v2",)]
