"""Run eval cases against a Search app over HTTP.

``run_cases`` posts each case once per sample to ``/v2/search/resolve``, retries
infrastructure failures, app errors and degraded answers, and picks the modal sample by a
vote over the raw response bodies. The app's request timeout, a 504 with problem code
``timeout``, is an infrastructure failure that is not retried: a retry waits out the same
deadline. ``extend_run`` adds samples to a run and votes again. ``fetch_schema`` reads the
app's OpenAPI document.
The runner reads responses as plain dicts, so it can score an app built from another
revision of the response models.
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
# Every request the eval sends names it, so request logs and analytics can leave it out.
EVAL_HEADERS = {"User-Agent": "dfo-search-eval"}

# Retries one sample gets after an infrastructure failure or a degraded answer.
_RETRIES = 2

# Statuses a retry can change and the app does not control: the app maps its upstream failures
# to 502 and 503, and 504 is a gateway timeout.
_INFRA_STATUSES = frozenset({502, 503, 504})

# The app answers its request deadline with this status and problem code. A retry waits
# out the same deadline, so the runner does not retry it.
_APP_TIMEOUT_STATUS = 504
_APP_TIMEOUT_CODE = "timeout"

# A caller past its rate says nothing about the question asked, so the runner waits the
# seconds the app names and asks again, without using a retry. A sample waits this long in
# all, so a wait for a day's limit ends it at once.
_RATE_LIMITED_STATUS = 429
_RATE_WAIT_BUDGET_S = 600.0

# The app's unhandled error. It is retried, and a 500 that survives the retries is
# scored as the answer. 501 refuses an unimplemented door or capability every time, so it
# is scored like any other refusal.
_APP_ERROR_STATUS = 500

# Problem codes the app returns when its request model refuses the posted request.
_REQUEST_REJECTED_CODES = frozenset({"request_invalid", "unsupported_schema_version"})

# Above the engine's 45-second request deadline, so the app answers before the client gives up.
_DEFAULT_TIMEOUT_S = 90.0


@dataclass(frozen=True, slots=True)
class Sample:
    """One scored answer to a case's request.

    ``body`` is the JSON body as the app returned it: a response for 2xx, a problem document
    otherwise, including a 500 that survived its retries. ``degraded`` marks an answer that
    stayed degraded after every retry. ``request_rejected`` marks a problem document refusing the request's shape.
    ``attempts`` counts posts for this sample, retries included; ``elapsed_s`` times the
    last one. ``trace_id`` is the response's ``x-dfo-trace-id``. ``rate_limit`` is the caller's
    limit by the minute, its ``X-RateLimit-Limit``, which tells the tier the app counted the
    question in.
    """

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
    """Successful native answers must identify the release the scorer is using."""
    return 200 <= sample.status < 300 and (not expected or sample.body.get("release") != expected)


def refused_as_first_party(request: Mapping[str, object], sample: Sample) -> bool:
    """Whether the app counted `request` at another rate than a first party's for its metered
    class, whatever proof it was sent with. An answer states its rate, and an error that states none says nothing."""
    if sample.rate_limit is None and not 200 <= sample.status < 300:
        return False
    return sample.rate_limit != tier_limits()[Tier.FIRST_PARTY][metered_class(request)]["minute"]


@dataclass(frozen=True, slots=True)
class CaseRun:
    """Every sample of one case, plus the modal one.

    ``modal`` is the sample the vote picked and ``n_agreeing`` the size of its answer
    group. ``infra_error`` is set, and ``modal`` is None, when a sample failed on
    infrastructure after its retries. ``samples`` then has only the samples that
    completed.
    """

    case_id: str
    request: dict
    samples: tuple[Sample, ...]
    modal: Sample | None
    n_agreeing: int
    infra_error: str | None


class _InfraFailure(Exception):
    """A post that is not a scorable answer: transport error, timeout, 429, 502, 503 or 504,
    or an unreadable body.

    ``retryable`` is False for the app's request timeout, which a retry would only
    repeat, and True for every other failure. ``wait_s`` is the time a rate limit asks the
    caller to wait, and None for every other failure.
    """

    def __init__(
        self, message: str, *, retryable: bool = True, wait_s: float | None = None
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.wait_s = wait_s


def build_request(case: Case) -> dict:
    """Build the minimal resolve request body for a case.

    The body has only the fields the case sets, so an app built from an older revision
    of the request models accepts it. Every request includes skills, and a case that opts
    into observations requests them. Raises ``ValueError`` when a resubmit case's slots
    have a value no identity includes.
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
            # The app of an older revision answers it as posted, and `route_4_body` asks for
            # the same dataset by id.
            return {
                "input": {"kind": "dataset_resubmit", "entries": [entry]},
                "response_options": _options(case),
            }
    request = ResolveRequest.model_validate(
        {"input": request_input, "response_options": _options(case)}
    )
    return request.model_dump(mode="json", exclude_unset=True)


def _options(case: Case) -> dict[str, bool]:
    """The response options every request of `case` states."""
    options = {"include_skills": True}
    if case.include_observations:
        options["include_observations"] = True
    return options


async def fetch_schema(url: str, *, client: httpx.AsyncClient | None = None) -> dict:
    """Return the OpenAPI document of the app at ``url``.

    Raises ``httpx.HTTPError`` when the app does not answer with 2xx.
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
    """Post every case ``samples`` times to ``<url>/v2/search/resolve``, and a case that
    sets ``repeat`` at least that many times unless ``honour_repeat`` is False, as when
    extending a run that already took its ``repeat``.

    At most ``concurrency`` posts are in flight at once. A post that fails on transport,
    times out, returns 502, 503 or 504, or returns an unreadable body is retried, as is a
    500 and an answer with a partial part. Each sample gets two
    retries, ``backoff_s`` apart. A 429 is asked again after the wait it names, up to
    ``_RATE_WAIT_BUDGET_S`` a sample, and uses no retry. The app's request timeout, a 504
    with problem code ``timeout``, is not retried: the sample is infrastructure at once. A
    sample degraded after the retries is kept and marked degraded, and a 500 after them is
    kept as the sample.
    Requests are built before any post, so a case that cannot build one, or whose request
    needs a dataset edit before resolution, raises before traffic starts. Returns one
    ``CaseRun`` per case id, in case order. ``client`` defaults to a fresh client closed on
    return. ``gate``, when given, bounds posts in flight in place of ``concurrency``, so
    calls running side by side share one bound.

    Every post proves the run's service account to a deployed app (``apis_auth.FIRST_PARTY``),
    and ``headers`` prove one to a test app. A 401 or 403 stops the run with ``ApisAuthError``,
    raised by the client's auth in the task group's error. An account with the ``publish`` grant
    is answered at the first-party rate, and any other caller is counted as a guest.
    ``observer_url`` is the loopback parser server that counts each request's parser calls
    (``_ParserObserver``).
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
"""The app under measure copies this id onto its parser calls (``scripts/eval_v2_app.py``)."""


@dataclass(frozen=True)
class _ParserObserver:
    """The parser server that counts calls by request id (``scripts/eval_reader_server.py``)."""

    url: str
    client: httpx.AsyncClient

    async def count(self, request_id: str) -> int | None:
        """How many parser calls the request made, or None when some call had no id and none
        had this one, so that the unnamed call may be this request's."""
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
    """Return the modal sample's index and the size of its answer group.

    Samples group by HTTP status and answer: per part, the status, dataset, served members,
    named entities, candidates, refusal code and steps in order. A tie breaks by sample
    order. Raises ``ValueError`` on an empty list.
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
    """``run`` with the samples of ``more``, a later run of the same case, and the modal
    sample voted again over all of them. An infrastructure error in either is kept."""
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
    """Return the sample, or the last infrastructure error once retries run out.

    A degraded answer or a 500 on the last attempt is returned as the sample. An
    infrastructure failure on the last attempt returns the error, even after an earlier
    degraded answer or 500. A failure that is not retryable returns at once. A rate limit is
    waited out and is not an attempt, and one the sample's budget cannot wait out returns.
    """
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
    """Why a retry might change ``sample``, or None when it is final."""
    if sample.status == _APP_ERROR_STATUS:
        return f"HTTP {_APP_ERROR_STATUS}"
    partial = _partial_parts(sample.body)
    return f"partial answer in parts {partial}" if partial else None


def _partial_parts(body: Mapping) -> list[int]:
    """The positions of an answer's parts marked ``partial``: a deadline or an unfinished
    read left part of the reading out."""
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
    """Whether ``response`` is the app answering its request deadline."""
    if response.status_code != _APP_TIMEOUT_STATUS:
        return False
    try:
        body = response.json()
    except ValueError:
        return False
    return isinstance(body, dict) and body.get("code") == _APP_TIMEOUT_CODE


@asynccontextmanager
async def _client_scope(client: httpx.AsyncClient | None) -> AsyncGenerator[httpx.AsyncClient]:
    """Yield the caller's client unchanged, or a fresh one closed on exit."""
    if client is not None:
        yield client
        return
    async with httpx.AsyncClient(
        timeout=_DEFAULT_TIMEOUT_S, headers=EVAL_HEADERS, auth=apis_auth()
    ) as owned:
        yield owned


def _first_modal(values: Sequence[Hashable]) -> int:
    """Index of the earliest value among the most frequent ones."""
    counts = Counter(values)
    return max(range(len(values)), key=lambda i: counts[values[i]])


def _answer_key(body: Mapping) -> tuple:
    """An answer's status, refusal and parts, or a problem document's code."""
    if not isinstance(body.get("status"), str):
        return (body.get("code"),)
    return (
        body["status"],
        _get(body, "refusal", "code"),
        tuple(_part_key(part) for part in _items(body.get("parts"))),
    )


def _part_key(part: Mapping) -> tuple:
    """The part's dataset, members, named entities and computation."""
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
    """Follow ``path`` through nested mappings. A missing or non-mapping step reads None."""
    for key in path:
        if not isinstance(value, Mapping):
            return None
        value = value.get(key)
    return value


def _items(value: object) -> Iterable[Mapping]:
    """The mappings in a list. Anything else reads as empty."""
    if not isinstance(value, list):
        return ()
    return (item for item in value if isinstance(item, Mapping))


def _sorted(values: Iterable[object]) -> tuple:
    # Ordering by repr sorts mixed None and str values, which plain sorting refuses.
    return tuple(sorted(values, key=repr))
