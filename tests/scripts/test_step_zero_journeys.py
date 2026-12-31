"""Private journey measurements use only in-process HTTP doubles."""

import asyncio
import json

import httpx
import pytest

from scripts import step_zero_journeys as journeys
from search.eval.apis_auth import ApisAuth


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
    """Runs pause on a clock that only pacing moves, so a wait inside a measure shows."""
    kinds, clock = [], [0.0]

    async def pause(kind):
        kinds.append(kind)
        clock[0] += 100

    real = journeys.monotonic
    monkeypatch.setattr(journeys, "_pause", pause)
    monkeypatch.setattr(journeys, "monotonic", lambda: clock[0] or real())
    return kinds


def _service(log, *, commits=("abc", "abc"), search_status=200, statuses=None, new=("b",)):
    """A stub of /v2. Datasets named in ``new`` build, others are stored.

    ``statuses`` maps a question to its answer status.
    """
    served = iter(commits)
    statuses = statuses or {}
    facts = {"coverage": {"rows": 1}}

    def handler(request):
        url, path = str(request.url), request.url.path
        if url == _STORAGE:
            assert "x-serverless-authorization" not in request.headers
            return httpx.Response(200, content=b"header\n")
        assert request.headers["x-serverless-authorization"] == "Bearer secret"
        log.append(f"{request.method} {path}")
        if path == "/v2":
            return httpx.Response(200, headers={"x-dfo-commit": next(served)}, json={})
        if path == "/v2/search/resolve":
            body = json.loads(request.content)
            assert list(body) == ["question"]
            status = statuses.get(body["question"], "definite")
            parts = [] if status == "declined" else [{"status": status}]
            if status == "timed_out":
                parts = [{"status": "definite", "partial": True}]
                status = "definite"
            return httpx.Response(search_status, json={"status": status, "parts": parts})
        if path.endswith("/versions"):
            name = path.split("/")[-2][-1]
            assert request.headers["prefer"] == "wait=60"
            assert request.headers["content-type"] == "application/json"
            assert json.loads(request.content) == {}
            if name not in new:
                return httpx.Response(
                    200, headers={"content-location": f"/v2/version/{name}"}, json=facts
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
            return httpx.Response(200, json=facts)
        assert path.endswith("/data")
        return httpx.Response(302, headers={"location": _STORAGE})

    return handler


def _measure(
    handler, *, repeat=1, questions=("q0", "q1"), names="ab", origin="http://localhost:8000"
):
    workload = {
        "questions": list(questions),
        "v2_datasets": [f"spec_{'0' * 31}{name}" for name in names],
    }

    async def run():
        async with (
            httpx.AsyncClient(
                base_url=origin,
                headers={"X-Serverless-Authorization": "Bearer secret"},
                auth=ApisAuth(static_token="secret") if origin.startswith("https") else None,
                transport=httpx.MockTransport(handler),
            ) as api,
            httpx.AsyncClient(transport=httpx.MockTransport(handler)) as storage,
        ):
            return await journeys.measure(api, storage, workload, "idle", repeat=repeat)

    report = asyncio.run(run())
    assert "secret" not in json.dumps(report)
    return report


def test_measure_separates_new_builds_and_paces_every_request(waits):
    log = []
    report = _measure(_service(log), repeat=2)
    assert report["valid"] and journeys.passed(report)
    assert report["answer_first"]["n"] == 2 and report["answer_repeat"]["n"] == 2
    assert report["answer_first"]["p95"] == "not enough samples"
    assert report["answer_first"]["max"] == 0 and report["rows"]["max"] == 0
    assert report["rows"]["n"] == 4
    assert report["build_stored"]["n"] == 2 and report["build_new"]["n"] == 2
    assert report["build_stored_requests"]["max"] == 4
    assert report["build_new_requests"]["max"] == 5
    assert report["build_new"]["failures"] == 0
    assert all(row["bytes"] == 7 and row["row_count"] == 1 for row in report["csv"])
    # Three warm-up questions, then every timed case, each after its pause.
    assert waits.count("answer") == 3 + 4 and waits.count("build") == 4
    assert sum("search" in line for line in log) == 7
    assert "notes" in report
    assert [(row["repeat"], row["case"]) for row in report["search"]] == [
        (0, 0),
        (0, 1),
        (1, 0),
        (1, 1),
    ]


def test_measure_counts_failures_and_fails_an_unanswered_question():
    report = _measure(_service([], search_status=429))
    answer = report["answer_first"]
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

    report = _measure(down)
    assert report["valid"] and not report["questions_not_answered"]
    assert not journeys.passed(report)
    assert report["build_unclassified"]["failures"] == 2
    assert report["errors"] == {"service_unavailable": 2}


def test_a_run_that_reached_a_limit_does_not_pass():
    report = _measure(_service([]))
    assert journeys.passed(report)
    report["errors"] = {"allowance_exhausted": 1}
    assert not journeys.passed(report)


@pytest.mark.parametrize("status", ["declined", "unsupported", "no_data", "timed_out"])
def test_measure_times_only_the_questions_answered(status):
    report = _measure(_service([], statuses={"q0": status}))
    assert report["questions_not_answered"] == [0]
    assert report["answer_first"]["n"] == 1
    assert report["answer_status"] == {status: 1, "definite": 1}
    assert not journeys.passed(report)


@pytest.mark.parametrize("header", ["location", "content-location"])
def test_rejects_external_redirects_without_disclosing_urls(header):
    """A build's job link and a file's storage link both stay on their named hosts."""

    def handler(request):
        assert request.url.host == "localhost"
        path = request.url.path
        if header == "location" and path.endswith("/versions"):
            return httpx.Response(202, headers={header: "https://external.invalid/secret"}, json={})
        if path.endswith("/data"):
            return httpx.Response(302, headers={"location": "https://external.invalid/secret"})
        return _service([], new=())(request)

    report = _measure(handler, questions=(), names="a")
    assert report["csv"][0]["error"] == "ValueError"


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

    report = _measure(handler, origin="https://dfo-v2-apis-oc5c3mx6ya-nn.a.run.app")
    sample = report["csv"][0]
    assert sample["error"] == "BuildOverAnonymousLimit"
    assert (sample["rows_estimated"], sample["cap"], sample["error_status"]) == (
        200_000,
        100_000,
        401,
    )
    assert report["errors"] == {"unauthenticated": 2}


def test_a_run_is_invalid_when_the_commit_changes():
    report = _measure(_service([], commits=("abc", "def")))
    assert report["commit"] == {"start": "abc", "end": "def"}
    assert not report["valid"] and not journeys.passed(report)


def test_p95_needs_twenty_samples():
    rows: list[journeys.Sample] = [{"ms": value} for value in range(1, 21)]
    assert journeys._spread(rows, "ms")["p95"] == 19
    assert journeys._spread(rows[:19], "ms")["p95"] == "not enough samples"


@pytest.mark.parametrize(
    "change",
    [
        {"v2_datasets": ["spec_x"]},
        {"questions": [" what is the GDP of Ghana? "]},
        {"v2_datasets": [f"spec_{'0' * 32}"] * 101},
        {"questions": ["q"] * 499},
    ],
)
def test_a_workload_it_cannot_time_is_refused(change):
    workload = {"questions": ["q"], "v2_datasets": [f"spec_{'0' * 32}"]}
    journeys._check_workload(workload, 2)
    with pytest.raises(ValueError):
        journeys._check_workload(workload | change, 2)


def test_the_command_measures_the_workload_once_by_default(monkeypatch, tmp_path):
    workload = tmp_path / "workload.json"
    workload.write_text(json.dumps({"questions": ["q"], "v2_datasets": []}))
    workload.chmod(0o600)
    repeats = []

    async def measure(*_args, **options):
        repeats.append(options["repeat"])
        return {}

    monkeypatch.setattr(journeys, "measure", measure)
    monkeypatch.setattr(journeys, "passed", lambda _report: True)
    monkeypatch.setattr(journeys, "apis_auth", lambda: None)
    monkeypatch.setattr(journeys.logging, "disable", lambda _level: None)
    monkeypatch.setattr(
        "sys.argv",
        ["", "--origin=http://127.0.0.1:8000", "--scenario=idle", f"--workload={workload}"],
    )

    assert asyncio.run(journeys.main()) == 0
    assert repeats == [1]
