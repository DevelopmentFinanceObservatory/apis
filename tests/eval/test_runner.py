"""The HTTP eval runner: request building, retries, degraded and rejected samples, the vote."""

from __future__ import annotations

import asyncio
import json
from collections import Counter

import httpx
import pytest

from dfo_apis.datasets.admission.principals import Grant
from search.eval import runner
from search.eval.apis_auth import ApisAuth, ApisAuthError, apis_auth
from search.eval.cases import Case, validate_case
from search.eval.checks.base import MembersRefused
from search.eval.runner import (
    DEGRADED_LEG_HEADER,
    CaseRun,
    Sample,
    build_request,
    extend_run,
    fetch_schema,
    members_door_reader,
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
    *,
    spec_id: str = "s1",
    served_count: int = 1,
    member_digest: str | None = None,
    entities: tuple[tuple[str, str], ...] = (("country/KEN", "observationAbout"),),
    operations: list[dict] | None = None,
    twins: list[str] | None = None,
    timed_out: bool = False,
) -> dict:
    resolved: dict = {
        "shape": {"member_digest": member_digest},
        "stat_vars": {"served_count": served_count},
        "entities": [{"ref": ref, "role": role} for ref, role in entities],
    }
    if twins is not None:
        resolved["equivalent_readings"] = [{"spec_id": twin} for twin in twins]
    part: dict = {"status": "definite", "spec": {"spec_id": spec_id, "resolved": resolved}}
    if operations is not None:
        part["operations"] = operations
    return {"kind": "resolution", "diagnostics": {"timed_out": timed_out}, "parts": [part]}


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


def test_the_runner_posts_the_built_request_to_the_resolve_route():
    case = _case()
    seen: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=_definite())

    _run([case], handler)

    assert [str(r.url) for r in seen] == ["http://app/api/search/resolve"]
    assert json.loads(seen[0].content) == build_request(case)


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


@pytest.mark.parametrize(
    ("body", "headers"),
    [
        (_definite(timed_out=True), {}),
        (_definite(), {DEGRADED_LEG_HEADER: "1"}),
    ],
    ids=["timed_out", "header"],
)
def test_a_degraded_answer_is_retried_twice_then_kept_and_marked(body, headers, caplog):
    last = {**body, "marker": "third"}
    script = _Script(
        httpx.Response(200, json=body, headers=headers),
        httpx.Response(200, json=body, headers=headers),
        httpx.Response(200, json=last, headers=headers),
    )

    with caplog.at_level("WARNING", logger="search.eval.runner"):
        run = _run([_case()], script)["case-1"]

    assert run.modal is not None
    assert (run.modal.degraded, run.modal.attempts) == (True, 3)
    assert run.modal.body["marker"] == "third"
    assert len(script.posted) == 3
    cause = "timed_out" if headers == {} else f"{DEGRADED_LEG_HEADER} header"
    retries = [r.getMessage() for r in caplog.records if "eval retry" in r.getMessage()]
    assert retries == [f"eval retry: case=case-1 attempt={n} cause={cause}" for n in (1, 2, 3)]


def test_a_degraded_answer_followed_by_a_clean_one_is_not_degraded():
    script = _Script(
        httpx.Response(200, json=_definite(), headers={DEGRADED_LEG_HEADER: "1"}),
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
        (501, "door_not_implemented", False),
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
    nodata = {"kind": "resolution", "parts": [{"status": "no_data"}]}
    more = _run(
        [_case()],
        _Script(httpx.Response(200, json=nodata), httpx.Response(200, json=nodata)),
        samples=2,
    )["case-1"]

    run = extend_run(first, more)

    assert len(run.samples) == 3
    assert (run.modal, run.n_agreeing) == (run.samples[1], 2)


def test_the_majority_answer_wins_over_an_earlier_minority():
    samples = [_sample(_definite(spec_id=spec_id)) for spec_id in ("a", "b", "b")]
    assert modal_sample(samples) == (1, 2)


def test_a_three_way_tie_picks_the_first_sample():
    samples = [_sample(_definite(spec_id=s)) for s in ("a", "b", "c")]
    assert modal_sample(samples) == (0, 1)


@pytest.mark.parametrize(
    ("first", "second", "same"),
    [
        (_definite(), _definite(entities=(("country/KEN", "destination"),)), False),
        (_definite(served_count=2), _definite(served_count=3), False),
        (_definite(member_digest="a"), _definite(member_digest="b"), False),
        (
            _definite(operations=[{"verb": "rank", "over": "entity", "phrase": "top 5"}]),
            _definite(
                operations=[
                    {
                        "verb": "rank",
                        "over": "entity",
                        "phrase": "top 5 donors",
                        "target_year": None,
                    }
                ]
            ),
            True,
        ),
        (
            _definite(operations=[{"verb": "rank", "over": "entity"}]),
            _definite(operations=[{"verb": "rank", "over": "time"}]),
            False,
        ),
        (
            {"kind": "declined", "reason": "out_of_scope"},
            {"kind": "declined", "reason": "requires_analysis"},
            False,
        ),
        (
            {"kind": "catalogue", "scope": {"place": {"dcid": "country/KEN"}}},
            {"kind": "catalogue", "scope": {"place": {"dcid": "country/KEN"}}},
            True,
        ),
        (_definite(twins=["X"]), _definite(twins=["Y"]), True),
    ],
    ids=[
        "entity-role",
        "served-count",
        "member-digest",
        "operation-phrase",
        "operation-axis",
        "declined-reason",
        "catalogue-place",
        "twins-outside-key",
    ],
)
def test_the_vote_groups_answers_by_what_a_client_reads(first, second, same):
    _, n_agreeing = modal_sample([_sample(first), _sample(second)])
    assert n_agreeing == (2 if same else 1)


def test_the_http_status_separates_otherwise_equal_bodies():
    problem = {"code": "facet_not_available"}
    assert modal_sample([_sample(problem, 422), _sample(problem, 400)]) == (0, 1)


def test_the_modal_twin_set_picks_the_representative_within_the_winning_group():
    samples = [
        _sample(_definite(twins=["X"])),
        _sample(_definite(twins=["Y"])),
        _sample(_definite(twins=["Y"])),
    ]
    assert modal_sample(samples) == (1, 3)


def test_the_vote_refuses_no_samples():
    with pytest.raises(ValueError, match="at least one"):
        modal_sample([])


# Schema


def test_fetch_schema_returns_the_app_document():
    document = {"schema_version": 1, "request": {}, "response": {"type": "object"}}

    async def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "http://app/api/search/json-schema"
        return httpx.Response(200, json=document)

    async def go() -> dict:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await fetch_schema("http://app/", client=client)

    assert asyncio.run(go()) == document


def test_fetch_native_schema_uses_public_openapi():
    document = {"components": {"schemas": {"Answer": {"type": "object"}}}}

    async def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "http://app/v2/openapi.json"
        return httpx.Response(200, json=document)

    async def go() -> dict:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await fetch_schema("http://app/", client=client, api_version=2)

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
            return await runner.run_v2_cases(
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
    from search.eval import runner

    async def go():
        with pytest.raises(ValueError, match="loopback"):
            await runner.run_v2_cases(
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
def test_a_service_refusing_the_token_fails_the_run_rather_than_counting_as_infra(status):
    """Cloud Run's refusal is an HTML page, which the runner would otherwise score as an
    infrastructure failure. It has to stop the run."""

    def refuse(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, text="<html>Forbidden</html>")

    async def go() -> None:
        auth = ApisAuth(static_token="token")
        transport = httpx.MockTransport(refuse)
        async with httpx.AsyncClient(transport=transport, auth=auth) as client:
            await run_cases(
                [_case()],
                url="https://apis.example",
                samples=1,
                concurrency=1,
                client=client,
                backoff_s=0,
            )

    with pytest.raises(ExceptionGroup) as raised:
        asyncio.run(go())
    assert raised.group_contains(ApisAuthError)


# Members door


def test_the_members_door_reader_posts_each_definition_once():
    """A Spec's served StatVars come from the app's members door, read once per spec id
    with the Spec's definition, as bare dcids."""
    posts = []

    def post(url, *, json, headers, timeout, auth):
        assert auth is apis_auth()
        posts.append((url, json))
        body = {"members": [{"ref": "dcid:Count_Person"}, {"ref": "dcid:Count_Person_Female"}]}
        return httpx.Response(200, json=body, request=httpx.Request("POST", url))

    read = members_door_reader("http://app/")
    definition = {"schema_version": 1, "spec_id": "spec_1", "identity": {}}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(runner.httpx, "post", post)
        first, again = read("spec_1", definition), read("spec_1", definition)

    assert first == again == ["Count_Person", "Count_Person_Female"]
    assert posts == [("http://app/api/datasets/spec_1/members", {"definition": definition})]


def _problem(status: int, code: str, *, retryable: bool = False) -> tuple[int, dict]:
    return status, {"code": code, "detail": f"{code} detail", "retryable": retryable}


@pytest.mark.parametrize(
    ("status", "problem"),
    [
        (404, {}),
        _problem(400, "request_invalid"),
        _problem(422, "unsupported_schema_version"),
        _problem(503, "service_unavailable", retryable=True),
        _problem(422, "member_not_resolvable", retryable=True),
    ],
    ids=["no_door", "request_invalid", "schema_version", "unavailable", "unsettled_member"],
)
def test_a_failed_members_read_raises_for_the_check_to_score_as_infrastructure(
    status: int, problem: dict
):
    """A read that does not refuse the definition itself is infrastructure, among them a
    member refusal the app marks retryable, and its error names the problem's code and
    detail."""

    def post(url, *, json, headers, timeout, auth):
        return httpx.Response(status, json=problem, request=httpx.Request("POST", url))

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(runner.httpx, "post", post)
        with pytest.raises(httpx.HTTPStatusError) as raised:
            members_door_reader("http://app")("spec_1", {})

    assert f"code={problem.get('code')!r}" in str(raised.value)
    assert f"detail={problem.get('detail')!r}" in str(raised.value)


@pytest.mark.parametrize(
    ("status", "problem"),
    [_problem(422, "member_not_resolvable"), _problem(409, "spec_not_exportable")],
    ids=["member_not_resolvable", "spec_not_exportable"],
)
def test_a_refused_definition_raises_its_problem_once_per_spec(status: int, problem: dict):
    """The door refusing the definition the answer carries is a verdict on the answer: the
    reader raises ``MembersRefused`` with the problem's code and detail, and reads the Spec
    once."""
    posts = []

    def post(url, *, json, headers, timeout, auth):
        posts.append(url)
        return httpx.Response(status, json=problem, request=httpx.Request("POST", url))

    read = members_door_reader("http://app")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(runner.httpx, "post", post)
        for _ in range(2):
            with pytest.raises(MembersRefused) as raised:
                read("spec_1", {})
            assert (raised.value.code, raised.value.detail) == (
                problem["code"],
                problem["detail"],
            )

    assert len(posts) == 1


def _v2_answer(dataset="spec_a", *, count=1, digest="sha256:a", entity="country/KEN"):
    return {
        "status": "definite",
        "parts": [
            {
                "index": 0,
                "status": "definite",
                "dataset": {"id": dataset, "href": "/v2/datasets/" + dataset},
                "members": {"count": count, "served": count, "digest": digest},
                "names": [
                    {"kind": "recipient", "node": entity, "label": "Kenya", "origin": "asked"}
                ],
            }
        ],
    }


@pytest.mark.parametrize(
    "other",
    [
        _v2_answer("spec_b"),
        _v2_answer(count=2),
        _v2_answer(digest="sha256:b"),
        _v2_answer(entity="country/UGA"),
    ],
)
def test_v2_modal_vote_distinguishes_the_actual_answer(other):
    assert modal_sample([_sample(_v2_answer()), _sample(other)]) == (0, 1)


def test_v2_modal_vote_keeps_equal_answers_together():
    assert modal_sample([_sample(_v2_answer()), _sample(_v2_answer())]) == (0, 2)


def test_v2_modal_vote_distinguishes_candidate_sets_refusals_and_steps():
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
    first, second = _v2_answer(), _v2_answer()
    first["parts"][0]["steps"] = [{"verb": "rank", "over": "place", "phrase": "top"}]
    second["parts"][0]["steps"] = [{"verb": "rank", "over": "year", "phrase": "top"}]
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
        return httpx.Response(200, json=_v2_answer())

    async def exercise():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            await runner.run_v2_cases(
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
        return httpx.Response(200, json=_v2_answer())

    async def exercise():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await runner.run_v2_cases(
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
    assert runs["case-1"].modal.body == _v2_answer()


def test_v2_runner_rejects_an_unrepresentable_edit_before_any_post(monkeypatch):
    def cannot_state(_request):
        return None

    monkeypatch.setattr("search.eval.v2_requests.route_4_body", cannot_state)

    async def exercise():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: pytest.fail("posted"))
        ) as client:
            return await runner.run_v2_cases(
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
        return httpx.Response(200, json=_v2_answer())

    async def exercise():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await runner.run_v2_cases(
                [case],
                url="http://app",
                samples=1,
                concurrency=1,
                client=client,
            )

    asyncio.run(exercise())
    assert seen == [{"parts": [{"text": "population", "entities": [{"text": "Kenya"}]}]}]
