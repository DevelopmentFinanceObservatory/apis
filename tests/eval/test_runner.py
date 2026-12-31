"""The HTTP eval runner: request building, retries, degraded and rejected samples, the vote."""

from __future__ import annotations

import asyncio
import json
from collections import Counter

import httpx
import pytest

from dfo_apis.datasets.admission.principals import Grant
from search.eval import runner
from search.eval.apis_auth import SERVICE_TOKEN_HEADER, ApisAuth, apis_auth, auth_error
from search.eval.cases import Case, validate_case
from search.eval.runner import (
    CaseRun,
    Sample,
    build_request,
    extend_run,
    fetch_schema,
    modal_sample,
    run_cases,
)
from tests.service_accounts import accepting_test_tokens, principal_environment, service_headers

_RESUBMIT = {
    "variable_text": "debt disbursements from the IMF, 2015 to 2024",
    "shape": {
        "kind": "statvar_schema",
        "population_type": "FinancialFlow",
        "measured_property": "amount",
        "stat_type": "measuredValue",
        "measurement_qualifier": "Nominal",
    },
    "slots": [
        {
            "key": {
                "axis": "how",
                "property": {"ref": "financialFlowType", "label": "financial flow type"},
                "label": "financial flow type",
            },
            "binding": {
                "kind": "value",
                "value": {
                    "ref": {"ref": "Disbursement", "label": "disbursement"},
                    "value_kind": "enum_value",
                    "time_window": None,
                    "literal": None,
                },
            },
        }
    ],
    "entity_dcids": ["country/TZA"],
    "origin_dcids": ["InternationalMonetaryFund"],
}


def _case(case_id: str = "case-1", **fields) -> Case:
    raw = {
        "id": case_id,
        "query": "population of Kenya",
        "why": "Count_Person answers.",
        "expect": {"definite": {}},
    } | fields
    return validate_case(raw, families={})


def _definite(
    dataset: str = "spec_a",
    *,
    count: int = 1,
    digest: str = "sha256:a",
    entity: str = "country/KEN",
    kind: str = "recipient",
    steps: list[dict] | None = None,
    partial: bool = False,
) -> dict:
    part: dict = {
        "index": 0,
        "status": "definite",
        "dataset": {"id": dataset, "href": "/v2/datasets/" + dataset},
        "members": {"count": count, "served": count, "digest": digest},
        "names": [{"kind": kind, "node": entity, "label": "Kenya", "origin": "asked"}],
    }
    if steps is not None:
        part["steps"] = steps
    if partial:
        part["partial"] = True
    return {"status": "definite", "parts": [part]}


def _sample(body: dict, status: int = 200) -> Sample:
    return Sample(
        body=body, status=status, degraded=False, request_rejected=False, attempts=1, elapsed_s=0
    )


class _Script:
    """Replay one scripted reply per post and record each posted body."""

    def __init__(self, *replies: httpx.Response | Exception) -> None:
        self.replies = list(replies)
        self.posted: list[dict] = []

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        self.posted.append(json.loads(request.content))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def _run(
    cases: list[Case],
    handler,
    *,
    samples: int = 1,
    concurrency: int = 4,
    honour_repeat: bool = True,
):
    async def go() -> dict[str, CaseRun]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await run_cases(
                cases,
                url="http://app/",
                samples=samples,
                concurrency=concurrency,
                client=client,
                backoff_s=0,
                honour_repeat=honour_repeat,
            )

    return asyncio.run(go())


# Requests


@pytest.mark.parametrize(
    ("fields", "expected_input", "expected_options"),
    [
        (
            {},
            {"kind": "raw_text", "query": "population of Kenya"},
            {"include_skills": True},
        ),
        (
            {"include_observations": True},
            {"kind": "raw_text", "query": "population of Kenya"},
            {"include_skills": True, "include_observations": True},
        ),
        (
            {"studio_routing": True},
            {"kind": "raw_text", "query": "population of Kenya", "studio_routing": True},
            {"include_skills": True},
        ),
        (
            {
                "door": "parsed",
                "parsed": [{"variable_text": "population", "entities": [{"text": "Kenya"}]}],
            },
            {
                "kind": "parsed",
                "parts": [{"variable_text": "population", "entities": [{"text": "Kenya"}]}],
                "raw_query": "population of Kenya",
            },
            {"include_skills": True},
        ),
    ],
    ids=["raw_text", "observations", "studio_routing", "parsed"],
)
def test_the_request_holds_only_the_fields_the_case_sets(fields, expected_input, expected_options):
    assert build_request(_case(**fields)) == {
        "input": expected_input,
        "response_options": expected_options,
    }


def test_a_resubmit_request_carries_one_identity_entry_without_null_fields():
    request = build_request(_case(door="dataset_resubmit", resubmit=_RESUBMIT))

    (entry,) = request["input"]["entries"]
    assert request["input"]["kind"] == "dataset_resubmit"
    assert entry["entry_kind"] == "identity"
    assert entry["variable_text"] == _RESUBMIT["variable_text"]
    assert set(entry) == {"entry_kind", "variable_text", "identity"}
    assert None not in entry.values()
    assert "schema_version" not in request


def test_the_runner_posts_the_cases_question_to_the_resolve_route():
    case = _case()
    seen: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=_definite())

    _run([case], handler)

    assert [str(r.url) for r in seen] == ["http://app/v2/search/resolve"]
    assert json.loads(seen[0].content) == {"question": "population of Kenya"}


# Retries and sample flags


@pytest.mark.parametrize(
    "failure",
    [
        httpx.Response(503, json={"code": "service_unavailable"}),
        httpx.Response(500, json={"code": "internal_error"}),
        httpx.Response(504, text="<html>gateway timeout</html>"),
        httpx.Response(504, json={"code": "upstream_timeout"}),
        httpx.Response(200, text="<html>proxy</html>"),
        httpx.ConnectError("refused"),
        httpx.ReadTimeout("slow"),
    ],
    ids=["503", "500", "504-gateway", "504-other-code", "non-json", "connect", "timeout"],
)
def test_an_infra_failure_is_retried_and_the_answer_scored(failure):
    script = _Script(failure, httpx.Response(200, json=_definite()))

    run = _run([_case()], script)["case-1"]

    assert run.infra_error is None
    assert run.modal is not None
    assert (run.modal.attempts, run.modal.degraded, run.modal.status) == (2, False, 200)
    assert len(script.posted) == 2


@pytest.mark.parametrize(
    ("failure", "error"),
    [
        (httpx.Response(503, json={"code": "service_unavailable"}), "HTTP 503"),
        (httpx.Response(504, text="<html>gateway timeout</html>"), "HTTP 504"),
        (httpx.Response(504, json={"code": "upstream_timeout"}), "HTTP 504"),
    ],
    ids=["503", "504-gateway", "504-other-code"],
)
def test_a_sample_failing_three_times_marks_the_case_infra(failure, error):
    script = _Script(*[failure] * 3)

    run = _run([_case()], script)["case-1"]

    assert run.infra_error == error
    assert run.modal is None
    assert run.samples == ()
    assert len(script.posted) == 3


def test_a_rate_limit_is_waited_out_without_using_a_retry(monkeypatch):
    waits = []

    async def sleep(seconds):
        waits.append(seconds)

    monkeypatch.setattr(runner.asyncio, "sleep", sleep)

    def limited(seconds):
        body = {"code": "rate_limited"}
        return httpx.Response(429, json=body, headers={"Retry-After": seconds})

    script = _Script(*[limited("7")] * 4, httpx.Response(200, json=_definite()))
    run = _run([_case()], script)["case-1"]
    assert waits == [7.0] * 4
    assert run.modal is not None
    assert (run.modal.status, run.modal.attempts) == (200, 1)

    waits.clear()
    script = _Script(limited("86400"))
    run = _run([_case()], script)["case-1"]
    assert (waits, run.infra_error, run.samples) == ([], "HTTP 429", ())


def test_the_apps_own_request_timeout_is_infra_and_is_not_retried():
    script = _Script(
        httpx.Response(504, json={"code": "timeout", "status": 504}),
        httpx.Response(200, json=_definite()),
    )

    run = _run([_case()], script)["case-1"]

    assert run.infra_error == "HTTP 504"
    assert (run.modal, run.samples) == (None, ())
    assert len(script.posted) == 1


def test_an_app_error_after_its_retries_is_kept_as_the_sample():
    """A 500 is the app's own crash, so the checks score it; 502, 503 and 504 are infra."""
    script = _Script(*[httpx.Response(500, json={"code": "internal_error", "status": 500})] * 3)

    run = _run([_case()], script)["case-1"]

    assert run.infra_error is None
    assert run.modal is not None
    assert (run.modal.status, run.modal.attempts, run.modal.degraded) == (500, 3, False)
    assert run.modal.body["code"] == "internal_error"


def test_an_infra_failure_after_an_app_error_marks_the_case_infra():
    script = _Script(
        httpx.Response(500, json={"code": "internal_error", "status": 500}),
        httpx.Response(500, json={"code": "internal_error", "status": 500}),
        httpx.Response(503, json={"code": "service_unavailable"}),
    )

    run = _run([_case()], script)["case-1"]

    assert (run.infra_error, run.modal) == ("HTTP 503", None)


def test_a_degraded_answer_is_retried_twice_then_kept_and_marked(caplog):
    body = _definite(partial=True)
    last = {**body, "marker": "third"}
    script = _Script(
        httpx.Response(200, json=body),
        httpx.Response(200, json=body),
        httpx.Response(200, json=last),
    )

    with caplog.at_level("WARNING", logger="search.eval.runner"):
        run = _run([_case()], script)["case-1"]

    assert run.modal is not None
    assert (run.modal.degraded, run.modal.attempts) == (True, 3)
    assert run.modal.body["marker"] == "third"
    assert len(script.posted) == 3
    cause = "partial answer in parts [0]"
    retries = [r.getMessage() for r in caplog.records if "eval retry" in r.getMessage()]
    assert retries == [f"eval retry: case=case-1 attempt={n} cause={cause}" for n in (1, 2, 3)]


def test_a_sample_keeps_the_trace_id_of_its_response():
    reply = httpx.Response(200, json=_definite(), headers={"x-dfo-trace-id": "t-1"})

    run = _run([_case()], _Script(reply))["case-1"]

    assert run.modal is not None
    assert run.modal.trace_id == "t-1"


def test_a_degraded_answer_followed_by_a_clean_one_is_not_degraded():
    script = _Script(
        httpx.Response(200, json=_definite(partial=True)),
        httpx.Response(200, json=_definite()),
    )

    run = _run([_case()], script)["case-1"]

    assert run.modal is not None
    assert (run.modal.degraded, run.modal.attempts) == (False, 2)


@pytest.mark.parametrize(
    ("status", "code", "rejected"),
    [
        (400, "request_invalid", True),
        (422, "unsupported_schema_version", True),
        (422, "query_too_long", False),
        (422, "facet_not_available", False),
        (501, "capability_unavailable", False),
    ],
)
def test_a_problem_answer_is_scored_once_and_flags_a_rejected_request(status, code, rejected):
    script = _Script(httpx.Response(status, json={"code": code, "status": status}))

    run = _run([_case()], script)["case-1"]

    assert run.modal is not None
    assert (run.modal.status, run.modal.request_rejected) == (status, rejected)
    assert run.modal.body["code"] == code
    assert len(script.posted) == 1


def test_posts_in_flight_never_exceed_the_concurrency_bound():
    in_flight = 0
    peak = 0
    posts = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal in_flight, peak, posts
        in_flight += 1
        posts += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.01)
        in_flight -= 1
        return httpx.Response(200, json=_definite())

    cases = [_case(f"case-{i}") for i in range(5)]
    runs = _run(cases, handler, samples=3, concurrency=2)

    assert (peak, posts) == (2, 15)
    assert list(runs) == [case.id for case in cases]
    assert all(len(run.samples) == 3 and run.n_agreeing == 3 for run in runs.values())


@pytest.mark.parametrize(("samples", "posted"), [(1, 4), (6, 12)])
def test_a_repeated_case_takes_at_least_its_repeat_in_samples(samples: int, posted: int):
    """A case that sets `repeat` runs that many times where the run asks fewer samples, and
    the asked samples where it asks more; a case without `repeat` runs the asked samples."""

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_definite())

    runs = _run([_case("once"), _case("repeated", repeat=3)], handler, samples=samples)

    assert len(runs["once"].samples) + len(runs["repeated"].samples) == posted


def test_a_run_that_does_not_honour_repeat_posts_exactly_the_asked_samples():
    """An extension asks for the samples a run still needs, so `repeat` does not raise it."""

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_definite())

    runs = _run([_case("repeated", repeat=3)], handler, samples=1, honour_repeat=False)

    assert len(runs["repeated"].samples) == 1


def test_samples_below_one_are_refused():
    with pytest.raises(ValueError, match="samples"):
        _run([_case()], _Script(), samples=0)


# The modal vote


def test_extending_a_run_votes_again_over_every_sample():
    first = _run([_case()], _Script(httpx.Response(200, json=_definite())))["case-1"]
    nodata = {"status": "no_data", "parts": [{"status": "no_data"}]}
    more = _run(
        [_case()],
        _Script(httpx.Response(200, json=nodata), httpx.Response(200, json=nodata)),
        samples=2,
    )["case-1"]

    run = extend_run(first, more)

    assert len(run.samples) == 3
    assert (run.modal, run.n_agreeing) == (run.samples[1], 2)


def test_the_majority_answer_wins_over_an_earlier_minority():
    samples = [_sample(_definite(dataset)) for dataset in ("a", "b", "b")]
    assert modal_sample(samples) == (1, 2)


def test_a_three_way_tie_picks_the_first_sample():
    samples = [_sample(_definite(s)) for s in ("a", "b", "c")]
    assert modal_sample(samples) == (0, 1)


@pytest.mark.parametrize(
    ("first", "second", "same"),
    [
        (_definite(), _definite(), True),
        (_definite(), _definite("spec_b"), False),
        (_definite(), _definite(entity="country/UGA"), False),
        (_definite(), _definite(kind="provider"), False),
        (_definite(count=2), _definite(count=3), False),
        (_definite(digest="sha256:a"), _definite(digest="sha256:b"), False),
        (
            _definite(steps=[{"verb": "rank", "over": "place", "phrase": "top 5"}]),
            _definite(
                steps=[{"verb": "rank", "over": "place", "phrase": "top 5 donors", "period": None}]
            ),
            True,
        ),
        (
            _definite(steps=[{"verb": "rank", "over": "place"}]),
            _definite(steps=[{"verb": "rank", "over": "year"}]),
            False,
        ),
        (
            {"status": "declined", "parts": [], "refusal": {"code": "out_of_scope"}},
            {"status": "declined", "parts": [], "refusal": {"code": "requires_analysis"}},
            False,
        ),
    ],
    ids=[
        "equal",
        "dataset",
        "entity",
        "entity-kind",
        "served-count",
        "member-digest",
        "step-phrase",
        "step-axis",
        "declined-reason",
    ],
)
def test_the_vote_groups_answers_by_what_a_client_reads(first, second, same):
    _, n_agreeing = modal_sample([_sample(first), _sample(second)])
    assert n_agreeing == (2 if same else 1)


def test_the_http_status_separates_otherwise_equal_bodies():
    problem = {"code": "facet_not_available"}
    assert modal_sample([_sample(problem, 422), _sample(problem, 400)]) == (0, 1)


def test_the_vote_refuses_no_samples():
    with pytest.raises(ValueError, match="at least one"):
        modal_sample([])


# Schema


def test_fetch_schema_returns_the_app_document():
    document = {"components": {"schemas": {"Answer": {"type": "object"}}}}

    async def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "http://app/v2/openapi.json"
        return httpx.Response(200, json=document)

    async def go() -> dict:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await fetch_schema("http://app/", client=client)

    assert asyncio.run(go()) == document


def _observed(answer, *cases: str, forwards: bool = True) -> tuple[dict, int]:
    """The v2 runs of `cases` on an app that parses each post once, and the most posts it
    had in flight. `answer` gives the status and body of the nth post, and an app that does
    not forward the request id leaves its parser calls unattributed."""
    calls: Counter[str | None] = Counter()
    posts = in_flight = most = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal posts, in_flight, most
        path = request.url.path
        if path.startswith("/eval/reads/"):
            count = calls[path.removeprefix("/eval/reads/")]
            return httpx.Response(200, json={"count": count, "unattributed": calls[None]})
        posts, in_flight = posts + 1, in_flight + 1
        most, post = max(most, in_flight), posts
        await asyncio.sleep(0.01)
        calls[request.headers["x-eval-request"] if forwards else None] += 1
        in_flight -= 1
        status, body = answer(post)
        return httpx.Response(status, json=body)

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await run_cases(
                [_case(case) for case in cases],
                url="http://app",
                samples=1,
                concurrency=len(cases),
                client=client,
                backoff_s=0,
                observer_url="http://127.0.0.1:1234",
                observer_client=client,
            )

    return asyncio.run(go()), most


_V2_BODY = {"status": "definite", "parts": [{"status": "definite"}]}


def test_native_runner_counts_parser_calls_of_posts_in_flight_together():
    runs, most = _observed(lambda _post: (200, _V2_BODY), "one", "two")
    assert most == 2
    assert [run.samples[0].parser_calls for run in runs.values()] == [1, 1]


def test_native_runner_keeps_the_parser_count_of_a_retried_sample():
    runs, _ = _observed(lambda post: (500 if post == 1 else 200, _V2_BODY), "one")
    (sample,) = runs["one"].samples
    assert (sample.attempts, sample.parser_calls) == (2, 1)


def test_native_runner_has_no_count_when_the_app_sends_no_request_id():
    runs, _ = _observed(lambda _post: (200, _V2_BODY), "one", forwards=False)
    assert runs["one"].samples[0].parser_calls is None


def test_a_partial_native_part_is_degraded_and_retried_with_its_cause(caplog):
    partial = {"status": "definite", "parts": [{"status": "definite", "partial": True}]}
    runs, _ = _observed(lambda post: (200, partial if post == 1 else _V2_BODY), "one")
    (sample,) = runs["one"].samples
    assert (sample.attempts, sample.degraded) == (2, False)
    assert "partial answer in parts [0]" in caplog.text
    runs, _ = _observed(lambda _post: (200, partial), "one")
    assert runs["one"].samples[0].degraded


def test_native_runner_never_observes_a_nonloopback_service():

    async def go():
        with pytest.raises(ValueError, match="loopback"):
            await run_cases(
                [_case()],
                url="http://app",
                samples=1,
                concurrency=1,
                observer_url="http://example.test",
            )

    asyncio.run(go())


def test_fetch_schema_raises_when_the_app_fails():
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503)

    async def go() -> dict:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await fetch_schema("http://app", client=client)

    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(go())


def test_the_runner_names_the_eval_and_sends_the_apis_token():
    """Request logs and analytics tell eval traffic apart by its User-Agent, and every
    client the runner owns shares the process's one ID token source."""

    async def identity() -> tuple[str, httpx.Auth]:
        async with runner._client_scope(None) as client:
            return client.headers["user-agent"], client.auth

    assert asyncio.run(identity()) == ("dfo-search-eval", apis_auth())


@pytest.mark.parametrize("status", [401, 403])
@pytest.mark.parametrize(
    ("url", "refusal", "proof"),
    [
        ("https://apis.example", {"text": "<html>Forbidden</html>"}, "token"),
        ("http://localhost:8080", {"json": {"code": "service_token_invalid"}}, None),
    ],
    ids=["cloud-run", "proxied"],
)
def test_a_service_refusing_the_caller_stops_the_run_unscored(url, refusal, proof, status):
    """The runner would otherwise score Cloud Run's HTML page as an infrastructure failure, and
    the problem document of a service behind the local proxy as a wrong answer."""
    proofs = []

    def refuse(request: httpx.Request) -> httpx.Response:
        proofs.append(request.headers.get(SERVICE_TOKEN_HEADER))
        return httpx.Response(status, **refusal)

    async def go() -> None:
        auth = ApisAuth(static_token="token")
        transport = httpx.MockTransport(refuse)
        async with httpx.AsyncClient(transport=transport, auth=auth) as client:
            await run_cases(
                [_case()],
                url=url,
                samples=1,
                concurrency=1,
                client=client,
                backoff_s=0,
            )

    with pytest.raises(ExceptionGroup) as raised:
        asyncio.run(go())
    assert auth_error(raised.value) is not None
    assert proofs == [proof]


def test_the_vote_distinguishes_candidate_sets_refusals_and_steps():
    candidates = {
        "status": "candidates",
        "parts": [
            {
                "status": "candidates",
                "candidates": [{"dataset": {"id": "spec_a"}}],
                "candidates_total": 1,
            }
        ],
    }
    other = {
        "status": "candidates",
        "parts": [
            {
                "status": "candidates",
                "candidates": [{"dataset": {"id": "spec_b"}}],
                "candidates_total": 1,
            }
        ],
    }
    assert modal_sample([_sample(candidates), _sample(other)]) == (0, 1)
    first = {"status": "no_data", "parts": [{"status": "no_data", "refusal": {"code": "no_data"}}]}
    second = {
        "status": "no_data",
        "parts": [{"status": "no_data", "refusal": {"code": "source_unavailable"}}],
    }
    assert modal_sample([_sample(first), _sample(second)]) == (0, 1)


@pytest.mark.parametrize(("grant", "tier"), [("publish", "first-party"), ("records", "anonymous")])
def test_the_app_under_measure_counts_the_question_at_the_credentials_rate(
    grant, tier, monkeypatch
):
    """The credential the gate gives its apps is one they read as a first-party caller's."""
    from starlette.requests import Request

    from dfo_apis.v2.answer.route import AnswerCallers

    for name, value in principal_environment({"caller": Grant(grant)}).items():
        monkeypatch.setenv(name, value)
    callers = AnswerCallers.from_env()
    tiers = []

    async def handler(request):
        scope = {"type": "http", "headers": request.headers.raw, "client": ("127.0.0.1", 1)}
        tiers.append(callers.caller_of(Request(scope)).tier.value)
        return httpx.Response(200, json=_definite())

    async def exercise():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            await run_cases(
                [_case()],
                url="http://app",
                samples=1,
                concurrency=1,
                headers=service_headers("caller"),
                client=client,
            )

    with accepting_test_tokens():
        asyncio.run(exercise())
    assert tiers == [tier]


def test_v2_runner_posts_the_public_question_and_reads_its_actual_answer():
    seen = []

    async def handler(request):
        seen.append(request)
        return httpx.Response(200, json=_definite())

    async def exercise():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await run_cases(
                [_case()],
                url="http://app",
                samples=1,
                concurrency=1,
                headers={"x-dfo-service-token": "test-first-party"},
                client=client,
            )

    runs = asyncio.run(exercise())
    assert [str(request.url) for request in seen] == ["http://app/v2/search/resolve"]
    assert seen[0].headers["x-dfo-service-token"] == "test-first-party"
    assert json.loads(seen[0].content) == {"question": "population of Kenya"}
    assert runs["case-1"].modal.body == _definite()


def test_v2_runner_rejects_an_unrepresentable_edit_before_any_post(monkeypatch):
    def cannot_state(_request):
        return None

    monkeypatch.setattr("search.eval.v2_requests.route_4_body", cannot_state)

    async def exercise():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: pytest.fail("posted"))
        ) as client:
            return await run_cases(
                [_case()],
                url="http://app",
                samples=1,
                concurrency=1,
                client=client,
            )

    with pytest.raises(ValueError, match=r"case case-1.*dataset edit"):
        asyncio.run(exercise())


def test_v2_runner_posts_parsed_fields_without_changing_their_meaning():
    seen = []
    case = _case(
        door="parsed", parsed=[{"variable_text": "population", "entities": [{"text": "Kenya"}]}]
    )

    async def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=_definite())

    async def exercise():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await run_cases(
                [case],
                url="http://app",
                samples=1,
                concurrency=1,
                client=client,
            )

    asyncio.run(exercise())
    assert seen == [{"parts": [{"text": "population", "entities": [{"text": "Kenya"}]}]}]
