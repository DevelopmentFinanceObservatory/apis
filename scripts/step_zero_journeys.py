"""Measure Search and bare CSV journeys on private dev, the v2 service or a loopback test service.

Run with --origin, --scenario and a mode-0600 --workload JSON file containing
"questions" (strings) and "datasets" (v1 mint *input* objects). Each list runs
in order, concurrently with the other. Use 20 questions and five datasets for
the benchmark. Minting writes to the selected service. Scenarios label conditions
set up separately. Preview timing measures usable points, not browser paint.

Times are cumulative from each POST. V1 normally answers a manifest or an
operation, so a 303 is measured only if actually returned. Output names cases by
position and omits payloads, identifiers, redirect URLs and exception messages.

``--api v2`` and ``--api both`` report one table per API (``compare``). The workload then
also holds "v2_datasets", the v2 dataset id of each entry in "datasets", in the same order,
and no question of the fixed warm-up set. Those runs pace their requests to the anonymous
limits of /v2.
``--api v2`` is the default. ``v1`` is the report described above, and it and ``both`` need a
service that serves ``/api``.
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
from collections.abc import AsyncIterator, Callable, Coroutine
from contextvars import ContextVar
from functools import partial
from pathlib import Path
from time import monotonic
from typing import Any

import httpx

from search.eval.apis_auth import ApisAuthError, apis_auth

_DEV = "https://dfo-dev-apis-zms5lj4zhq-nn.a.run.app"
_V2 = "https://dfo-v2-apis-oc5c3mx6ya-nn.a.run.app"
_LOOPBACK = {"localhost", "127.0.0.1", "::1"}
_SCENARIOS = ("idle", "warm-worker", "inline", "cold-build", "release-swap")
_APIS = {"v1": ("v1",), "v2": ("v2",), "both": ("v1", "v2")}
_TARGETS_MS = {"build_stored_p95": 1500, "build_new_small_p95": 15000}
_V2_WAIT = {"Prefer": "wait=60"}
# The anonymous limits of /v2 (contract/v2/policy.md). Both APIs are paced by them.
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
    "A v1 build counts as new when the mint answers 202 or its Server-Timing names "
    "materialise or store_frame, and as stored otherwise. v1 does not state which.",
    "answer_first is the first ask of a question through this API. The other API may have "
    "asked it just before, and an earlier run or caller may have stored its answer.",
    "v2 reads the version facts before the data link on every dataset, one request that v1 "
    "does not make. v1 sleeps between job polls and v2 holds each poll open.",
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


async def _frames(response: httpx.Response) -> AsyncIterator[tuple[str, dict[str, Any]]]:
    event = ""
    data = []
    async for line in response.aiter_lines():
        if line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].lstrip())
        elif not line:
            if data:
                yield event, json.loads("\n".join(data))
            event, data = "", []


def _status(statuses: list[str]) -> str:
    """One status for an answer's parts."""
    if not statuses:
        return "no_data"
    return statuses[0] if len(set(statuses)) == 1 else "mixed"


async def search(
    api: httpx.AsyncClient,
    question: str,
    sample: Sample,
    elapsed: Callable[[], float],
    *,
    record_status: bool = False,
) -> None:
    """Time the first occurrence of each meaningful SSE frame, including empty results."""
    body = {
        "input": {"kind": "raw_text", "query": question},
        "response_options": {"include_observations": True},
    }
    statuses: list[str] = []
    async with api.stream(
        "POST", "/api/search/resolve", json=body, headers={"Accept": "text/event-stream"}
    ) as response:
        response.raise_for_status()
        async for event, data in _frames(response):
            at = elapsed()
            sample.setdefault("first_event_ms", at)
            if event in {"accepted", "interpretation"}:
                sample.setdefault(f"{event}_ms", at)
            elif event == "response":
                sample["answer_ms"] = at
                parts = data["response"].get("parts", [])
                sample["empty"] = not parts or all(p["status"] == "no_data" for p in parts)
                statuses = [p["status"] for p in parts]
                if any(p["status"] == "definite" for p in parts):
                    sample["first_definite_ms"] = at
            elif event == "observations":
                preview = data["observations"]
                if not preview.get("omitted") and any(
                    point.get("value") is not None
                    for series in preview["series"]
                    for point in series["points"]
                ):
                    sample.setdefault("preview_ms", at)
            elif event == "done" and "answer_ms" in sample:
                sample["complete_ms"] = at
                sample["timed_out"] = bool(data.get("timed_out"))
                if record_status:
                    sample["status"] = "timed_out" if sample["timed_out"] else _status(statuses)
                    sample["answered"] = (
                        not sample["timed_out"] and bool(statuses) and set(statuses) <= _ANSWERED
                    )
                return
            elif event == "error":
                break
    raise ValueError("Incomplete stream")


async def csv(
    api: httpx.AsyncClient,
    storage: httpx.AsyncClient,
    dataset: dict,
    sample: Sample,
    elapsed: Callable[[], float],
) -> None:
    """Poll v1 operations to completion and isolate the signed read from API credentials."""
    body = {"schema_version": 1, "input": dataset, "options": {"format": "csv", "bundle": False}}
    response = await api.post("/api/datasets", json=body)
    sample["post_ms"] = elapsed()
    sample["post_status"] = response.status_code
    if response.status_code == 303:
        sample["redirect_303_ms"] = sample["post_ms"]
        link = response.headers["location"]
    else:
        response.raise_for_status()
        manifest = response.json()
        if response.status_code == 202:
            poll = _link(api, response.headers["location"])
            while manifest["operation"]["status"] in {"pending", "running"}:
                await asyncio.sleep(manifest["operation"]["retry_after_ms"] / 1000)
                manifest = (await api.get(poll)).raise_for_status().json()
            manifest = manifest["manifest"]
        sample["manifest_ms"] = elapsed()
        sample["empty"] = manifest["coverage"]["rows"] == 0
        link = next(
            (
                item["url"]
                for item in manifest["artifacts"]
                if item["rendering"].get("format") == "csv" and not item["rendering"].get("bundle")
            ),
            None,
        )
        if not link:
            raise ValueError("Missing CSV artifact")
    await _download(api, storage, link, sample, elapsed)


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


async def measure(
    api: httpx.AsyncClient, storage: httpx.AsyncClient, workload: dict, scenario: str
) -> dict:
    """Run a single search lane beside one CSV lane and retain failures in the denominator."""
    start = monotonic()

    async def lane(items: list, call: Callable[..., Coroutine[Any, Any, None]]) -> list[Sample]:
        rows = []
        for index, item in enumerate(items):
            sent = monotonic()
            sample: Sample = {"case": index, "offset_ms": round((sent - start) * 1000)}

            def elapsed(sent: float = sent) -> float:
                return round((monotonic() - sent) * 1000, 2)

            try:
                async with asyncio.timeout(300):
                    await call(item, sample, elapsed)
            except _FAILURES as exc:
                sample["error"] = type(exc).__name__
            sample["wall_ms"] = elapsed()
            rows.append(sample)
        return rows

    searches, downloads = await asyncio.gather(
        lane(workload["questions"], lambda *args: search(api, *args)),
        lane(workload["datasets"], lambda *args: csv(api, storage, *args)),
    )
    return {
        "scenario": scenario,
        "search": searches,
        "csv": downloads,
        "search_ms": percentiles(searches),
        "csv_ms": percentiles(downloads),
    }


def percentiles(rows: list[Sample]) -> dict:
    """Nearest-rank percentiles. Missing milestones count separately from observed values."""
    result = {}
    for key in sorted({k for row in rows for k in row if k.endswith("_ms") and k != "offset_ms"}):
        values = sorted(float(row[key]) for row in rows if key in row)
        result[key] = {
            "n": len(values),
            "missing": len(rows) - len(values),
            **{f"p{p}": values[math.ceil(p * len(values) / 100) - 1] for p in (50, 95, 99)},
        }
    return result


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


async def _classify_v1(response: httpx.Response) -> None:
    """A v1 mint built a version when it answers 202 or its timings name a build phase."""
    sample = _CURRENT.get()
    request = response.request
    if sample is None or request.method != "POST" or request.url.path != "/api/datasets":
        return
    if response.status_code in {200, 202, 303}:
        timing = response.headers.get("server-timing", "")
        phases = {entry.split(";")[0].strip() for entry in timing.split(",")}
        built = response.status_code == 202 or phases & {"materialise", "store_frame"}
        sample["kind"] = "build_new" if built else "build_stored"


async def _record(response: httpx.Response) -> None:
    """Keep a refusal's own code, and the row count of a v1 manifest.

    This hook runs before ``ApisAuth`` turns a 401 into an error without the body.
    """
    sample = _CURRENT.get()
    path = response.request.url.path
    manifest = path == "/api/datasets" or path.startswith("/api/datasets/operations/")
    if sample is None or not (response.status_code >= 400 or manifest):
        return
    await response.aread()
    try:
        body = response.json()
    except ValueError:
        body = None
    if response.status_code >= 400:
        sample["error_status"] = response.status_code
    if not isinstance(body, dict):
        return
    if response.status_code >= 400:
        problem = body.get("error") if isinstance(body.get("error"), dict) else body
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
        return
    coverage = body.get("manifest", body).get("coverage")
    if coverage and "rows" in coverage:
        sample["row_count"] = coverage["rows"]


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


def _leg_report(
    answers: list[Sample],
    builds: list[Sample],
    *,
    answered_by_all: set[tuple],
    compared: set,
) -> dict:
    """One leg's tables. Failures stay in every table. A successful sample enters only when
    its question was answered, or its dataset compared, on every leg."""

    def counted(rows: list[Sample]) -> list[Sample]:
        """A failed case has no request count, so it counts as a failure."""
        return [
            {k: v for k, v in row.items() if k != "requests" or "error" not in row} for row in rows
        ]

    statuses = Counter(str(row.get("status", "error")) for row in answers)
    errors = Counter(
        str(row.get("error_code", row["error"])) for row in answers + builds if "error" in row
    )
    timed = [
        r
        for r in answers
        if "error" in r or (r.get("answered") and (r["case"], r["repeat"] == 0) in answered_by_all)
    ]
    matched = [r for r in builds if "error" in r or r["case"] in compared]
    report = {
        "answer_status": dict(statuses),
        "errors": dict(errors),
        "answer_first": _spread([r for r in timed if r["repeat"] == 0], "complete_ms"),
        "answer_repeat": _spread([r for r in timed if r["repeat"] != 0], "complete_ms"),
        "rows": _spread(matched, "last_byte_ms"),
        "answer_requests": _spread(counted(timed), "requests"),
    }
    for kind in ("build_new", "build_stored"):
        rows = [row for row in matched if row.get("kind") == kind]
        report[kind] = _spread(rows, "built_ms")
        report[f"{kind}_requests"] = _spread(counted(rows), "requests")
    # Requests that failed before the service said whether the version was stored.
    report["build_unclassified"] = {"failures": sum("kind" not in row for row in builds)}
    return report


def _compare_answers(answers: list[Sample], legs: tuple[str, ...]) -> tuple[set[tuple], list]:
    """The ``(case, first ask)`` pairs every leg answered, and the questions that some leg
    never answered, each with the legs that did."""
    by: dict[str, set[tuple]] = {leg: set() for leg in legs}
    for row in answers:
        if row.get("answered"):
            by[str(row["leg"])].add((row["case"], row["repeat"] == 0))
    every = set.intersection(*by.values())
    missing = []
    for case in sorted({int(row["case"]) for row in answers}):
        answered_by = [leg for leg in legs if any(found == case for found, _ in by[leg])]
        if len(answered_by) < len(legs):
            missing.append({"case": case, "answered_by": answered_by})
    return every, missing


def _compare_datasets(builds: list[Sample], legs: tuple[str, ...]) -> tuple[set, list]:
    """The datasets every leg served with one row count, and the others with their counts."""
    compared, excluded = set(), []
    for case in sorted({int(row["case"]) for row in builds}):
        counts = {
            leg: sorted(
                {
                    row.get("row_count", -1)
                    for row in builds
                    if row["case"] == case and row["leg"] == leg and "error" not in row
                }
            )
            for leg in legs
        }
        found = list(counts.values())
        same = all(len(c) == 1 and c == found[0] and c != [-1] for c in found)
        if len(legs) == 1 or same:
            compared.add(case)
        else:
            shown = {leg: [None if n == -1 else n for n in c] for leg, c in counts.items()}
            excluded.append({"case": case, "row_counts": shown})
    return compared, excluded


def _check_compare(workload: dict, legs: tuple[str, ...], repeat: int) -> None:
    """Refuse a workload that ``compare`` cannot time.

    Raises:
        ValueError: the dataset lists differ in length or hold something other than v2 ids,
            a question is in the warm-up set, or the v2 builds or answers pass a daily limit.
    """
    ids = workload.get("v2_datasets", [])
    if len(ids) != len(workload["datasets"]):
        raise ValueError("v2_datasets must have one id for each entry in datasets")
    if not all(isinstance(i, str) and re.fullmatch(r"(spec|ops)_[0-9a-f]{32}", i) for i in ids):
        raise ValueError("v2_datasets must hold spec_ or ops_ ids")
    warmup = {question.casefold() for question in _WARMUP}
    if any(question.strip().casefold() in warmup for question in workload["questions"]):
        raise ValueError("The workload repeats a warm-up question")
    if "v2" in legs and len(ids) * repeat > _BUILDS_PER_DAY:
        raise ValueError(f"Datasets times repeats passes {_BUILDS_PER_DAY} builds a day")
    asked = len(_WARMUP) + len(workload["questions"]) * repeat
    if "v2" in legs and asked > _ANSWERS_PER_DAY:
        raise ValueError(f"Questions times repeats passes {_ANSWERS_PER_DAY} answers a day")


async def _pause(kind: str) -> None:
    """Wait outside every measure, so requests of ``kind`` stay inside the per-minute limit."""
    await asyncio.sleep(60 / _PER_MINUTE[kind])


async def compare(
    api: httpx.AsyncClient,
    storage: httpx.AsyncClient,
    workload: dict,
    scenario: str,
    *,
    legs: tuple[str, ...],
    repeat: int,
) -> dict:
    """Time the workload through each of ``legs``, after an untimed warm-up.

    The warm-up asks ``_WARMUP`` alone, so the first ask of each workload question is not
    answered from its own earlier answer, and no dataset is built before it is timed. Every
    request follows the same pause whichever API it goes to. The order of the legs reverses
    from one case to the next and from one repeat to the next. In the first round of datasets,
    where the new builds are, the leg that has led fewer new builds goes first.
    The report is invalid unless the service names one commit before and after.
    """
    storage.event_hooks = {"request": [_count]}
    api.event_hooks = {"request": [_count], "response": [_classify_v1, _record]}
    searches = {"v1": partial(search, record_status=True), "v2": v2_search}
    leads = dict.fromkeys(legs, 0)
    started = await _commit(api)
    warmup_failures = 0
    for leg in legs:
        for question in _WARMUP:
            await _pause("answer")
            sample: Sample = {}
            began = monotonic()
            await _attempt(
                searches[leg](api, question, sample, lambda began=began: monotonic() - began),
                sample,
            )
            warmup_failures += "error" in sample

    async def lane(
        kind: str, items: dict[str, list], call: Callable[..., Coroutine]
    ) -> list[Sample]:
        rows: list[Sample] = []
        for round_ in range(repeat):
            for index in range(len(items[legs[0]])):
                order = legs if (index + round_) % 2 == 0 else legs[::-1]
                if kind == "build" and round_ == 0:
                    order = tuple(sorted(legs, key=leads.__getitem__))
                for leg in order:
                    await _pause(kind)
                    sample: Sample = {"leg": leg, "case": index, "repeat": round_}
                    sent = monotonic()

                    def elapsed(sent: float = sent) -> float:
                        return round((monotonic() - sent) * 1000, 2)

                    await _attempt(call(leg, items[leg][index], sample, elapsed), sample)
                    # The v1 journey records its built version as a manifest or a redirect.
                    for key in ("manifest_ms", "redirect_303_ms"):
                        if leg == "v1" and key in sample:
                            sample.setdefault("built_ms", sample[key])
                    rows.append(sample)
                if kind == "build" and any(
                    r.get("kind") == "build_new" for r in rows[-len(legs) :]
                ):
                    leads[order[0]] += 1
        return rows

    def ask(leg, question, sample, elapsed):
        return searches[leg](api, question, sample, elapsed)

    def fetch(leg, item, sample, elapsed):
        journey = csv if leg == "v1" else v2_rows
        return journey(api, storage, item, sample, elapsed)

    answers, builds = await asyncio.gather(
        lane("answer", dict.fromkeys(legs, workload["questions"]), ask),
        lane("build", {"v1": workload["datasets"], "v2": workload.get("v2_datasets", [])}, fetch),
    )
    ended = await _commit(api)
    answered_by_all, unanswered = _compare_answers(answers, legs)
    compared, excluded = _compare_datasets(builds, legs)
    return {
        "scenario": scenario,
        "repeat": repeat,
        "commit": {"start": started, "end": ended},
        "valid": started is not None and started == ended,
        "targets_ms": _TARGETS_MS,
        "warmup_failures": warmup_failures,
        "notes": _NOTES,
        "new_build_leads": leads,
        "questions_not_answered_by_every_leg": unanswered,
        "datasets_not_compared": excluded,
        "legs": {
            leg: _leg_report(
                [row for row in answers if row["leg"] == leg],
                [row for row in builds if row["leg"] == leg],
                answered_by_all=answered_by_all,
                compared=compared,
            )
            for leg in legs
        },
        "search": answers,
        "csv": builds,
    }


def passed(report: dict) -> bool:
    """A comparison passes when its commit held, no leg reached a rate or daily limit, every leg
    answered every question, and every leg with datasets served at least one."""
    builds = report["csv"]
    return (
        report["valid"]
        and not any(_LIMITS & leg["errors"].keys() for leg in report["legs"].values())
        and not report["questions_not_answered_by_every_leg"]
        and all(
            not builds or any(row["leg"] == leg and "error" not in row for row in builds)
            for leg in report["legs"]
        )
    )


async def main() -> int:
    """Send only an explicitly selected private workload to a named API or local proxy."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origin", required=True)
    parser.add_argument("--workload", required=True, type=Path)
    parser.add_argument("--scenario", required=True, choices=_SCENARIOS)
    parser.add_argument("--api", default="v2", choices=_APIS)
    parser.add_argument("--repeat", type=int, help="timed runs of each case, with v2 or both")
    args = parser.parse_args()
    if args.repeat is not None and (args.api == "v1" or args.repeat < 1):
        parser.error("--repeat takes a positive count, with --api v2 or both")
    try:
        origin = _origin(args.origin)
        if args.workload.stat().st_mode & (stat.S_IRWXG | stat.S_IRWXO):
            raise ValueError
        workload = json.loads(args.workload.read_text(encoding="utf-8"))
        if not (
            isinstance(workload["questions"], list)
            and isinstance(workload["datasets"], list)
            and all(isinstance(q, str) and q.strip() for q in workload["questions"])
            and all(
                isinstance(d, dict) and d.get("kind") in {"spec_id", "statvar_set"}
                for d in workload["datasets"]
            )
            and (workload["questions"] or workload["datasets"])
        ):
            raise ValueError
    except (OSError, ValueError, KeyError, TypeError, httpx.InvalidURL):
        parser.error(
            "Use a dev, v2 or loopback origin and a private workload file as described above"
        )
    if args.api != "v1":
        try:
            _check_compare(workload, _APIS[args.api], args.repeat or 1)
        except ValueError as exc:
            parser.error(str(exc))
    # HTTP client logs include full signed URLs. The driver prints only our measured fields.
    logging.disable(logging.CRITICAL)
    async with (
        httpx.AsyncClient(base_url=origin, auth=apis_auth(), timeout=150, trust_env=False) as api,
        httpx.AsyncClient(timeout=150, trust_env=False) as storage,
    ):
        if args.api == "v1":
            report = await measure(api, storage, workload, args.scenario)
        else:
            report = await compare(
                api,
                storage,
                workload,
                args.scenario,
                legs=_APIS[args.api],
                repeat=args.repeat or 1,
            )
    print(json.dumps(report))
    if args.api == "v1":
        return int(any("error" in row for row in report["search"] + report["csv"]))
    return int(not passed(report))


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
