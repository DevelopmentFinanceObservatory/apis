"""Run eval cases against a Search app over HTTP, retrying failures and voting for a modal sample.

Responses are read as plain dicts, so an app built from another revision can be scored.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import Counter
from collections.abc import AsyncGenerator, Hashable, Iterable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from uuid import uuid4

import httpx

from dfo_apis.search.models.request import ResolveRequest
from dfo_apis.v2.answer.request_map import metered_class
from dfo_apis.v2.callers import Tier
from dfo_apis.v2.limits.ledger import tier_limits
from dfo_data_tools.platform.telemetry.trace import TRACE_ID_HEADER
from search.eval.apis_auth import FIRST_PARTY, apis_auth
from search.eval.cases import Case
from search.eval.dataset import resubmit_identity

logger = logging.getLogger(__name__)

RESOLVE_PATH = "/v2/search/resolve"
SCHEMA_PATH = "/v2/openapi.json"
# Names the eval, so that request logs and analytics can leave it out.
EVAL_HEADERS = {"User-Agent": "dfo-search-eval"}

_RETRIES = 2

# The app maps its upstream failures to 502 and 503, and 504 is a gateway timeout.
_INFRA_STATUSES = frozenset({502, 503, 504})

_APP_TIMEOUT_STATUS = 504
_APP_TIMEOUT_CODE = "timeout"

# Waiting out a rate limit uses no retry. The budget ends a wait for a day's limit at once.
_RATE_LIMITED_STATUS = 429
_RATE_WAIT_BUDGET_S = 600.0

# A 500 that survives the retries is scored. 501 refuses every time, so it is scored like any
# refusal.
_APP_ERROR_STATUS = 500

_REQUEST_REJECTED_CODES = frozenset({"request_invalid", "unsupported_schema_version"})

# Above the engine's 45-second request deadline, so the app answers first.
_DEFAULT_TIMEOUT_S = 90.0


@dataclass(frozen=True, slots=True)
class Sample:
    """One scored answer. `degraded` marks one still degraded after every retry."""

    body: dict
    status: int
    degraded: bool
    request_rejected: bool
    attempts: int
    elapsed_s: float
    parser_calls: int | None = None
    trace_id: str | None = None
    rate_limit: int | None = None


def native_release_mismatch(sample: Sample, expected: str) -> bool:
    return 200 <= sample.status < 300 and (not expected or sample.body.get("release") != expected)


def refused_as_first_party(request: Mapping[str, object], sample: Sample) -> bool:
    """Whether the app counted the request below the first-party rate. An error stating no rate says
    nothing.
    """
    if sample.rate_limit is None and not 200 <= sample.status < 300:
        return False
    return sample.rate_limit != tier_limits()[Tier.FIRST_PARTY][metered_class(request)]["minute"]


@dataclass(frozen=True, slots=True)
class CaseRun:
    """`modal` is None and `infra_error` set when a sample failed on infrastructure after its
    retries.
    """

    case_id: str
    request: dict
    samples: tuple[Sample, ...]
    modal: Sample | None
    n_agreeing: int
    infra_error: str | None


class _InfraFailure(Exception):
    """`retryable` is False for the app's request timeout, which a retry would only repeat."""

    def __init__(
        self, message: str, *, retryable: bool = True, wait_s: float | None = None
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.wait_s = wait_s


def build_request(case: Case) -> dict:
    """Only set fields are sent, so that an older request model accepts them.

    Raises:
        ValueError: a resubmit case's slots have a value no identity includes.
    """
    match case.door:
        case "raw_text":
            request_input: dict = {"kind": "raw_text", "query": case.query}
            if case.studio_routing:
                request_input["studio_routing"] = True
        case "parsed":
            assert case.parsed is not None
            request_input = {
                "kind": "parsed",
                "parts": [part.model_dump(mode="json", exclude_unset=True) for part in case.parsed],
                "raw_query": case.query,
            }
        case "dataset_resubmit":
            assert case.resubmit is not None
            identity = resubmit_identity(case.resubmit)
            entry: dict = {
                "entry_kind": "identity",
                "variable_text": case.resubmit.variable_text,
                "identity": identity.model_dump(mode="json", exclude_unset=True),
            }
            return {
                "input": {"kind": "dataset_resubmit", "entries": [entry]},
                "response_options": _options(case),
            }
    request = ResolveRequest.model_validate(
        {"input": request_input, "response_options": _options(case)}
    )
    return request.model_dump(mode="json", exclude_unset=True)


def _options(case: Case) -> dict[str, bool]:
    options = {"include_skills": True}
    if case.include_observations:
        options["include_observations"] = True
    return options


async def fetch_schema(url: str, *, client: httpx.AsyncClient | None = None) -> dict:
    """Raises:
    httpx.HTTPError: the app does not answer with 2xx.
    """
    async with _client_scope(client) as http:
        response = await http.get(f"{url.rstrip('/')}{SCHEMA_PATH}")
        response.raise_for_status()
        return response.json()


async def run_cases(
    cases: Sequence[Case],
    *,
    url: str,
    samples: int,
    concurrency: int,
    headers: Mapping[str, str] | None = None,
    client: httpx.AsyncClient | None = None,
    backoff_s: float = 2.0,
    gate: asyncio.Semaphore | None = None,
    honour_repeat: bool = True,
    observer_url: str | None = None,
    observer_client: httpx.AsyncClient | None = None,
) -> dict[str, CaseRun]:
    """Post every case `samples` times and vote.

    Requests are built before any post, so a bad case raises before traffic starts. A 401 or 403
    raises `ApisAuthError`.
    """
    from search.eval.v2_requests import route_4_body

    if samples < 1:
        raise ValueError(f"samples must be at least 1, got {samples}")
    requests = {}
    for case in cases:
        body = route_4_body(build_request(case))
        if body is None:
            raise ValueError(f"case {case.id}: needs a dataset edit before resolution")
        requests[case.id] = body
    return await _run_requests(
        cases,
        requests=requests,
        endpoint=f"{url.rstrip('/')}{RESOLVE_PATH}",
        samples=samples,
        concurrency=concurrency,
        client=client,
        backoff_s=backoff_s,
        gate=gate,
        honour_repeat=honour_repeat,
        headers=headers,
        observer_url=observer_url,
        observer_client=observer_client,
    )


_REQUEST_ID_HEADER = "x-eval-request"
"""The app under measure copies this id onto its parser calls."""


@dataclass(frozen=True)
class _ParserObserver:
    url: str
    client: httpx.AsyncClient

    async def count(self, request_id: str) -> int | None:
        """None when a call had no id and none had this one, since that call may be this request's."""
        try:
            response = await self.client.get(f"{self.url}/eval/reads/{request_id}")
            response.raise_for_status()
            body = response.json()
            count, unattributed = body["count"], body["unattributed"]
            if any(type(n) is not int or n < 0 for n in (count, unattributed)):
                raise ValueError("invalid parser count")
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            raise _InfraFailure("parser observation unavailable", retryable=False) from exc
        return count if count or not unattributed else None


@asynccontextmanager
async def _observer_scope(url: str | None, client: httpx.AsyncClient | None):
    if url is None:
        yield None
        return
    parsed = httpx.URL(url)
    if (
        parsed.scheme != "http"
        or parsed.host != "127.0.0.1"
        or parsed.path not in ("", "/")
        or parsed.query
        or parsed.fragment
        or parsed.userinfo
    ):
        raise ValueError("parser observer must be a loopback HTTP origin")
    origin = str(parsed).rstrip("/")
    if client is not None:
        yield _ParserObserver(origin, client)
    else:
        async with httpx.AsyncClient(timeout=5, trust_env=False) as owned:
            yield _ParserObserver(origin, owned)


async def _run_requests(
    cases: Sequence[Case],
    *,
    requests: dict[str, dict],
    endpoint: str,
    samples: int,
    concurrency: int,
    client: httpx.AsyncClient | None,
    backoff_s: float,
    gate: asyncio.Semaphore | None,
    honour_repeat: bool,
    headers: Mapping[str, str] | None = None,
    observer_url: str | None = None,
    observer_client: httpx.AsyncClient | None = None,
) -> dict[str, CaseRun]:
    gate = gate or asyncio.Semaphore(concurrency)
    async with (
        _client_scope(client) as http,
        _observer_scope(observer_url, observer_client) as observer,
        asyncio.TaskGroup() as tasks,
    ):
        runs = {
            case.id: tasks.create_task(
                _run_case(
                    http,
                    endpoint,
                    case.id,
                    requests[case.id],
                    samples=max(samples, case.repeat or 1) if honour_repeat else samples,
                    gate=gate,
                    backoff_s=backoff_s,
                    headers=headers,
                    observer=observer,
                )
            )
            for case in cases
        }
    return {case_id: run.result() for case_id, run in runs.items()}


def modal_sample(samples: Sequence[Sample]) -> tuple[int, int]:
    """Raises:
    ValueError: `samples` is empty.
    """
    if not samples:
        raise ValueError("modal_sample needs at least one sample")
    answers = [(sample.status, _answer_key(sample.body)) for sample in samples]
    winner = _first_modal(answers)
    return winner, answers.count(answers[winner])


async def _run_case(
    http: httpx.AsyncClient,
    endpoint: str,
    case_id: str,
    request: dict,
    *,
    samples: int,
    gate: asyncio.Semaphore,
    backoff_s: float,
    headers: Mapping[str, str] | None = None,
    observer: _ParserObserver | None = None,
) -> CaseRun:
    results = await asyncio.gather(
        *(
            _run_sample(
                http,
                endpoint,
                case_id,
                request,
                gate=gate,
                backoff_s=backoff_s,
                headers=headers,
                observer=observer,
            )
            for _ in range(samples)
        )
    )
    done = tuple(r for r in results if isinstance(r, Sample))
    infra_error = next((r for r in results if isinstance(r, str)), None)
    return _voted(case_id, request, done, infra_error)


def extend_run(run: CaseRun, more: CaseRun) -> CaseRun:
    """An infrastructure error in either run is kept."""
    if more.case_id != run.case_id:
        raise ValueError(f"cannot extend {run.case_id} with {more.case_id}")
    return _voted(
        run.case_id,
        run.request,
        run.samples + more.samples,
        run.infra_error or more.infra_error,
    )


def _voted(
    case_id: str, request: dict, done: tuple[Sample, ...], infra_error: str | None
) -> CaseRun:
    if infra_error is not None:
        return CaseRun(case_id, request, done, None, 0, infra_error)
    index, n_agreeing = modal_sample(done)
    if n_agreeing < len(done):
        logger.warning(
            "eval samples disagree: case=%s agreeing=%d/%d", case_id, n_agreeing, len(done)
        )
    return CaseRun(case_id, request, done, done[index], n_agreeing, None)


async def _run_sample(
    http: httpx.AsyncClient,
    endpoint: str,
    case_id: str,
    request: dict,
    *,
    gate: asyncio.Semaphore,
    backoff_s: float,
    headers: Mapping[str, str] | None = None,
    observer: _ParserObserver | None = None,
) -> Sample | str:
    """A degraded answer or 500 on the last attempt is returned as the sample."""
    last: Sample | str = ""
    attempt = 1
    waitable_s = _RATE_WAIT_BUDGET_S
    while attempt <= _RETRIES + 1:
        try:
            request_id = None if observer is None else uuid4().hex
            async with gate:
                last = await _post(
                    http,
                    endpoint,
                    request,
                    attempts=attempt,
                    headers=headers,
                    request_id=request_id,
                )
            if observer is not None and request_id is not None:
                last = replace(last, parser_calls=await observer.count(request_id))
        except _InfraFailure as exc:
            last = str(exc)
            if exc.wait_s is not None:
                waitable_s -= exc.wait_s
                if waitable_s < 0:
                    return last
                await asyncio.sleep(exc.wait_s)
                continue
            if not exc.retryable:
                return last
            cause = last
        else:
            cause = _retry_cause(last)
            if cause is None:
                return last
        logger.warning("eval retry: case=%s attempt=%d cause=%s", case_id, attempt, cause)
        attempt += 1
        if attempt <= _RETRIES + 1:
            await asyncio.sleep(backoff_s)
    return last


def _retry_cause(sample: Sample) -> str | None:
    if sample.status == _APP_ERROR_STATUS:
        return f"HTTP {_APP_ERROR_STATUS}"
    partial = _partial_parts(sample.body)
    return f"partial answer in parts {partial}" if partial else None


def _partial_parts(body: Mapping) -> list[int]:
    """Parts marked `partial`: a deadline or unfinished read left something out."""
    if not isinstance(body.get("parts"), list):
        return []
    return [
        index
        for index, part in enumerate(body["parts"])
        if isinstance(part, dict) and part.get("partial") is True
    ]


async def _post(
    http: httpx.AsyncClient,
    endpoint: str,
    request: dict,
    *,
    attempts: int,
    headers: Mapping[str, str] | None = None,
    request_id: str | None = None,
) -> Sample:
    headers = dict(headers or {})
    if request_id is not None:
        headers[_REQUEST_ID_HEADER] = request_id
    started = time.perf_counter()
    try:
        response = await http.post(
            endpoint, json=request, headers=headers, extensions=dict(FIRST_PARTY)
        )
    except httpx.TransportError as exc:
        raise _InfraFailure(f"{type(exc).__name__}: {exc}") from exc
    elapsed_s = time.perf_counter() - started
    if response.status_code == _RATE_LIMITED_STATUS:
        named = response.headers.get("Retry-After", "")
        wait_s = max(float(named), 1.0) if named.isdecimal() else 1.0
        raise _InfraFailure(f"HTTP {_RATE_LIMITED_STATUS}", wait_s=wait_s)
    if response.status_code in _INFRA_STATUSES:
        raise _InfraFailure(f"HTTP {response.status_code}", retryable=not _is_app_timeout(response))
    try:
        body = response.json()
    except ValueError as exc:
        raise _InfraFailure(f"HTTP {response.status_code} with a non-JSON body") from exc
    if not isinstance(body, dict):
        raise _InfraFailure(f"HTTP {response.status_code} with a non-object body")
    limit = response.headers.get("X-RateLimit-Limit", "")
    return Sample(
        body=body,
        status=response.status_code,
        degraded=bool(_partial_parts(body)),
        request_rejected=(response.is_client_error and body.get("code") in _REQUEST_REJECTED_CODES),
        attempts=attempts,
        elapsed_s=elapsed_s,
        trace_id=response.headers.get(TRACE_ID_HEADER),
        rate_limit=int(limit) if limit.isdecimal() else None,
    )


def _is_app_timeout(response: httpx.Response) -> bool:
    if response.status_code != _APP_TIMEOUT_STATUS:
        return False
    try:
        body = response.json()
    except ValueError:
        return False
    return isinstance(body, dict) and body.get("code") == _APP_TIMEOUT_CODE


@asynccontextmanager
async def _client_scope(client: httpx.AsyncClient | None) -> AsyncGenerator[httpx.AsyncClient]:
    if client is not None:
        yield client
        return
    async with httpx.AsyncClient(
        timeout=_DEFAULT_TIMEOUT_S, headers=EVAL_HEADERS, auth=apis_auth()
    ) as owned:
        yield owned


def _first_modal(values: Sequence[Hashable]) -> int:
    counts = Counter(values)
    return max(range(len(values)), key=lambda i: counts[values[i]])


def _answer_key(body: Mapping) -> tuple:
    if not isinstance(body.get("status"), str):
        return (body.get("code"),)
    return (
        body["status"],
        _get(body, "refusal", "code"),
        tuple(_part_key(part) for part in _items(body.get("parts"))),
    )


def _part_key(part: Mapping) -> tuple:
    status = part.get("status")
    candidates = _sorted(
        _get(candidate, "dataset", "id") for candidate in _items(part.get("candidates"))
    )
    names = _sorted(
        (name.get("kind"), name.get("node"), name.get("origin"))
        for name in _items(part.get("names"))
        if name.get("kind") in {"provider", "recipient", "place"} and name.get("node")
    )
    steps = tuple(
        (step.get("verb"), step.get("over"), step.get("period"))
        for step in _items(part.get("steps"))
    )
    return (
        status,
        _get(part, "dataset", "id"),
        candidates,
        part.get("candidates_total"),
        _get(part, "members", "served"),
        _get(part, "members", "digest"),
        _get(part, "refusal", "code"),
        names,
        steps,
    )


def _get(value: object, *path: str) -> object:
    for key in path:
        if not isinstance(value, Mapping):
            return None
        value = value.get(key)
    return value


def _items(value: object) -> Iterable[Mapping]:
    if not isinstance(value, list):
        return ()
    return (item for item in value if isinstance(item, Mapping))


def _sorted(values: Iterable[object]) -> tuple:
    # Sorting by repr handles mixed None and str values.
    return tuple(sorted(values, key=repr))
