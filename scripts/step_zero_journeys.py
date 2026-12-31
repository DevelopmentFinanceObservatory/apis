"""Measure Search answers and dataset builds through /v2 on private dev, the v2 service or a
loopback test service.

Run with --origin, --scenario and a mode-0600 --workload JSON file containing "questions"
(strings, none of the fixed warm-up set) and "v2_datasets" (v2 dataset ids). Each list runs in
order, concurrently with the other, paced to the anonymous limits of /v2. Requesting a version
writes to the selected service. Scenarios label conditions set up separately.

Times are cumulative from each POST. Output names cases by position and omits payloads,
identifiers, redirect URLs and exception messages.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import re
import stat
from collections import Counter
from collections.abc import Callable, Coroutine
from contextvars import ContextVar
from pathlib import Path
from time import monotonic
from typing import Any

import httpx

from search.eval.apis_auth import ApisAuthError, apis_auth

_DEV = "https://dfo-dev-apis-zms5lj4zhq-nn.a.run.app"
_V2 = "https://dfo-v2-apis-oc5c3mx6ya-nn.a.run.app"
_LOOPBACK = {"localhost", "127.0.0.1", "::1"}
_SCENARIOS = ("idle", "warm-worker", "inline", "cold-build", "release-swap")
_TARGETS_MS = {"build_stored_p95": 1500, "build_new_small_p95": 15000}
_V2_WAIT = {"Prefer": "wait=60"}
# The anonymous limits of /v2 (contract/v2/policy.md).
_PER_MINUTE = {"answer": 20, "build": 10}
_BUILDS_PER_DAY = 200
_ANSWERS_PER_DAY = 1000
_ANSWERED = {"definite", "candidates"}
# The codes of a refusal for asking too often or too much in a day.
_LIMITS = {"allowance_exhausted", "rate_limited"}
_OVER_CAP = "build_over_anonymous_cap"
_MIN_P95_SAMPLES = 20
_WARMUP = (
    "How much aid did Japan give to Vietnam in 2019?",
    "What was the population of Peru in 2021?",
    "What is the GDP of Ghana?",
)
_NOTES = (
    "answer_first is the first ask of a question in this run. An earlier run or caller may "
    "have stored its answer.",
)
type Sample = dict[str, int | float | str | bool]
_FAILURES = (
    httpx.HTTPError,
    httpx.InvalidURL,
    ApisAuthError,
    ValueError,
    KeyError,
    TypeError,
    TimeoutError,
    RuntimeError,
)
# The sample the running request counts against, one per lane task.
_CURRENT: ContextVar[Sample | None] = ContextVar("sample", default=None)


def _origin(value: str) -> str:
    url = httpx.URL(value)
    if value.rstrip("/") in {_DEV, _V2} or (
        url.scheme == "http"
        and url.host in _LOOPBACK
        and not url.userinfo
        and url.raw_path == b"/"
        and not url.fragment
    ):
        return value.rstrip("/")
    raise ValueError("Use the dev service, the v2 service or a loopback test origin")


def _link(api: httpx.AsyncClient, value: str) -> httpx.URL:
    url = api.base_url.join(value)
    base = api.base_url
    if url.userinfo or (url.scheme, url.host, url.port) != (base.scheme, base.host, base.port):
        raise ValueError("Refusing an external API link")
    return url


async def _download(
    api: httpx.AsyncClient,
    storage: httpx.AsyncClient,
    link: str,
    sample: Sample,
    elapsed: Callable[[], float],
) -> None:
    """Follow the data link's redirect and read the file without API credentials."""
    response = await api.get(_link(api, link))
    if response.status_code != 302:
        raise ValueError("Missing storage redirect")
    sample["redirect_302_ms"] = elapsed()
    target = httpx.URL(response.headers["location"])
    if target.scheme != "https" or target.host != "storage.googleapis.com" or target.userinfo:
        raise ValueError("Unexpected storage host")
    size = 0
    async with storage.stream("GET", target) as download:
        download.raise_for_status()
        async for chunk in download.aiter_bytes():
            sample.setdefault("first_byte_ms", elapsed())
            size += len(chunk)
    sample["last_byte_ms"] = elapsed()
    sample["bytes"] = size


async def v2_search(
    api: httpx.AsyncClient, question: str, sample: Sample, elapsed: Callable[[], float]
) -> None:
    """Time a buffered v2 answer."""
    response = await api.post("/v2/search/resolve", json={"question": question})
    body = response.raise_for_status().json()
    at = elapsed()
    parts = body["parts"]
    # A run that hits its deadline marks each part it has as partial, and refuses the rest.
    cut = any(p.get("partial") or p.get("refusal", {}).get("code") == "timed_out" for p in parts)
    statuses = {p["status"] for p in parts}
    sample["status"] = "timed_out" if cut else body["status"]
    sample["answered"] = not cut and bool(statuses) and statuses <= _ANSWERED
    sample["complete_ms"] = at


async def v2_rows(
    api: httpx.AsyncClient,
    storage: httpx.AsyncClient,
    dataset_id: str,
    sample: Sample,
    elapsed: Callable[[], float],
) -> None:
    """Request a dataset's latest version, follow its job, read the version and its CSV.

    A ``200`` is a stored version. A ``201``, or a ``202`` and its job, is a new build.
    """
    response = await api.post(f"/v2/datasets/{dataset_id}/versions", json={}, headers=_V2_WAIT)
    if response.status_code == 308:
        link = _link(api, response.headers["location"])
        response = await api.post(link, json={}, headers=_V2_WAIT)
    if response.status_code not in {200, 201, 202}:
        response.raise_for_status()
        raise ValueError("Unexpected version status")
    sample["kind"] = "build_stored" if response.status_code == 200 else "build_new"
    if response.status_code == 202:
        poll = _link(api, response.headers["location"])
        job = response.json()
        while not job["done"]:
            # A read the server held has already waited.
            if "preference-applied" not in response.headers:
                await asyncio.sleep(float(response.headers.get("retry-after", 1)))
            response = (await api.get(poll, headers=_V2_WAIT)).raise_for_status()
            job = response.json()
        if job["status"] != "succeeded":
            if code := job.get("problem", {}).get("code"):
                sample["error_code"] = code
            raise ValueError("Build failed")
        version = job["result"]["href"]
    else:
        header = "content-location" if response.status_code == 200 else "location"
        version = response.headers[header]
        sample["built_ms"] = elapsed()
    facts = (await api.get(_link(api, version))).raise_for_status().json()
    sample.setdefault("built_ms", elapsed())
    sample["row_count"] = facts["coverage"]["rows"]
    await _download(api, storage, f"{version}/data", sample, elapsed)


async def _count(_request: httpx.Request) -> None:
    if (sample := _CURRENT.get()) is not None:
        sample["requests"] = int(sample.get("requests", 0)) + 1


async def _record(response: httpx.Response) -> None:
    """Keep a refusal's own code.

    This hook runs before ``ApisAuth`` turns a 401 into an error without the body.
    """
    sample = _CURRENT.get()
    if sample is None or response.status_code < 400:
        return
    await response.aread()
    sample["error_status"] = response.status_code
    try:
        problem = response.json()
    except ValueError:
        return
    if not isinstance(problem, dict):
        return
    for name in ("code", "cause"):
        if isinstance(problem.get(name), str):
            sample[f"error_{name}"] = problem[name]
    if sample.get("error_cause") == _OVER_CAP:
        for name, value in problem.get("params", {}).items():
            if name in {
                "rows_estimated",
                "cap",
                "requests_estimated",
                "requests_cap",
            } and isinstance(value, int):
                sample[name] = value


async def _commit(api: httpx.AsyncClient) -> str | None:
    try:
        return (await api.get("/v2")).raise_for_status().headers.get("x-dfo-commit")
    except _FAILURES:
        return None


async def _attempt(call: Coroutine[Any, Any, None], sample: Sample) -> None:
    token = _CURRENT.set(sample)
    try:
        async with asyncio.timeout(300):
            await call
    except _FAILURES as exc:
        over_cap = sample.get("error_cause") == _OVER_CAP
        sample["error"] = "BuildOverAnonymousLimit" if over_cap else type(exc).__name__
    finally:
        _CURRENT.reset(token)


def _spread(rows: list[Sample], key: str) -> dict:
    """Nearest-rank summary of ``key``. A row without it failed before reaching it."""
    values = sorted(float(row[key]) for row in rows if key in row)
    result: dict[str, int | float | str] = {"n": len(values), "failures": len(rows) - len(values)}
    if values:
        result["p50"] = values[math.ceil(len(values) / 2) - 1]
        result["p95"] = (
            values[math.ceil(95 * len(values) / 100) - 1]
            if len(values) >= _MIN_P95_SAMPLES
            else "not enough samples"
        )
        result["max"] = values[-1]
    return result


def _tables(answers: list[Sample], builds: list[Sample]) -> dict:
    """The report's tables. Failures stay in every table. An answer enters only when its
    question was answered."""

    def counted(rows: list[Sample]) -> list[Sample]:
        """A failed case has no request count, so it counts as a failure."""
        return [
            {k: v for k, v in row.items() if k != "requests" or "error" not in row} for row in rows
        ]

    statuses = Counter(str(row.get("status", "error")) for row in answers)
    errors = Counter(
        str(row.get("error_code", row["error"])) for row in answers + builds if "error" in row
    )
    timed = [r for r in answers if "error" in r or r.get("answered")]
    report = {
        "answer_status": dict(statuses),
        "errors": dict(errors),
        "answer_first": _spread([r for r in timed if r["repeat"] == 0], "complete_ms"),
        "answer_repeat": _spread([r for r in timed if r["repeat"] != 0], "complete_ms"),
        "rows": _spread(builds, "last_byte_ms"),
        "answer_requests": _spread(counted(timed), "requests"),
    }
    for kind in ("build_new", "build_stored"):
        rows = [row for row in builds if row.get("kind") == kind]
        report[kind] = _spread(rows, "built_ms")
        report[f"{kind}_requests"] = _spread(counted(rows), "requests")
    # Requests that failed before the service said whether the version was stored.
    report["build_unclassified"] = {"failures": sum("kind" not in row for row in builds)}
    return report


def _check_workload(workload: dict, repeat: int) -> None:
    """Refuse a workload that ``measure`` cannot time.

    Raises:
        ValueError: ``v2_datasets`` holds something other than v2 ids, a question is in the
            warm-up set, or the builds or answers pass a daily limit.
    """
    ids = workload["v2_datasets"]
    if not all(isinstance(i, str) and re.fullmatch(r"(spec|ops)_[0-9a-f]{32}", i) for i in ids):
        raise ValueError("v2_datasets must hold spec_ or ops_ ids")
    warmup = {question.casefold() for question in _WARMUP}
    if any(question.strip().casefold() in warmup for question in workload["questions"]):
        raise ValueError("The workload repeats a warm-up question")
    if len(ids) * repeat > _BUILDS_PER_DAY:
        raise ValueError(f"Datasets times repeats passes {_BUILDS_PER_DAY} builds a day")
    if len(_WARMUP) + len(workload["questions"]) * repeat > _ANSWERS_PER_DAY:
        raise ValueError(f"Questions times repeats passes {_ANSWERS_PER_DAY} answers a day")


async def _pause(kind: str) -> None:
    """Wait outside every measure, so requests of ``kind`` stay inside the per-minute limit."""
    await asyncio.sleep(60 / _PER_MINUTE[kind])


async def measure(
    api: httpx.AsyncClient,
    storage: httpx.AsyncClient,
    workload: dict,
    scenario: str,
    *,
    repeat: int,
) -> dict:
    """Time the workload ``repeat`` times, after an untimed warm-up.

    The warm-up asks ``_WARMUP`` alone, so the first ask of each workload question is not
    answered from its own earlier answer, and no dataset is built before it is timed. Every
    request follows the pause of its kind. The report is invalid unless the service names one
    commit before and after.
    """
    storage.event_hooks = {"request": [_count]}
    api.event_hooks = {"request": [_count], "response": [_record]}
    started = await _commit(api)
    warmup_failures = 0
    for question in _WARMUP:
        await _pause("answer")
        sample: Sample = {}
        began = monotonic()
        await _attempt(
            v2_search(api, question, sample, lambda began=began: monotonic() - began), sample
        )
        warmup_failures += "error" in sample

    async def lane(kind: str, items: list, call: Callable[..., Coroutine]) -> list[Sample]:
        rows: list[Sample] = []
        for round_ in range(repeat):
            for index, item in enumerate(items):
                await _pause(kind)
                sample: Sample = {"case": index, "repeat": round_}
                sent = monotonic()

                def elapsed(sent: float = sent) -> float:
                    return round((monotonic() - sent) * 1000, 2)

                await _attempt(call(item, sample, elapsed), sample)
                rows.append(sample)
        return rows

    answers, builds = await asyncio.gather(
        lane("answer", workload["questions"], lambda *args: v2_search(api, *args)),
        lane("build", workload["v2_datasets"], lambda *args: v2_rows(api, storage, *args)),
    )
    ended = await _commit(api)
    answered = {row["case"] for row in answers if row.get("answered")}
    return {
        "scenario": scenario,
        "repeat": repeat,
        "commit": {"start": started, "end": ended},
        "valid": started is not None and started == ended,
        "targets_ms": _TARGETS_MS,
        "warmup_failures": warmup_failures,
        "notes": _NOTES,
        "questions_not_answered": sorted({int(row["case"]) for row in answers} - answered),
        **_tables(answers, builds),
        "search": answers,
        "csv": builds,
    }


def passed(report: dict) -> bool:
    """A run passes when its commit held, it reached no rate or daily limit, every question was
    answered, and at least one of its datasets was served."""
    builds = report["csv"]
    return (
        report["valid"]
        and not _LIMITS & report["errors"].keys()
        and not report["questions_not_answered"]
        and (not builds or any("error" not in row for row in builds))
    )


async def main() -> int:
    """Send only an explicitly selected private workload to a named API or local proxy."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origin", required=True)
    parser.add_argument("--workload", required=True, type=Path)
    parser.add_argument("--scenario", required=True, choices=_SCENARIOS)
    parser.add_argument("--repeat", type=int, default=1, help="timed runs of each case")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat takes a positive count")
    try:
        origin = _origin(args.origin)
        if args.workload.stat().st_mode & (stat.S_IRWXG | stat.S_IRWXO):
            raise ValueError
        workload = json.loads(args.workload.read_text(encoding="utf-8"))
        if not (
            isinstance(workload["questions"], list)
            and isinstance(workload["v2_datasets"], list)
            and all(isinstance(q, str) and q.strip() for q in workload["questions"])
            and (workload["questions"] or workload["v2_datasets"])
        ):
            raise ValueError
    except (OSError, ValueError, KeyError, TypeError, httpx.InvalidURL):
        parser.error(
            "Use a dev, v2 or loopback origin and a private workload file as described above"
        )
    try:
        _check_workload(workload, args.repeat)
    except ValueError as exc:
        parser.error(str(exc))
    # HTTP client logs include full signed URLs. The driver prints only our measured fields.
    logging.disable(logging.CRITICAL)
    async with (
        httpx.AsyncClient(base_url=origin, auth=apis_auth(), timeout=150, trust_env=False) as api,
        httpx.AsyncClient(timeout=150, trust_env=False) as storage,
    ):
        report = await measure(api, storage, workload, args.scenario, repeat=args.repeat)
    print(json.dumps(report))
    return int(not passed(report))


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
