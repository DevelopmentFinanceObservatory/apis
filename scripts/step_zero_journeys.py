"""Measure Search and bare CSV journeys on private dev or a loopback test service.

Run with --origin, --scenario and a mode-0600 --workload JSON file containing
"questions" (strings) and "datasets" (v1 mint *input* objects). Each list runs
in order, concurrently with the other. Use 20 questions and five datasets for
the benchmark. Minting writes to the selected service. Scenarios label conditions
set up separately. Preview timing measures usable points, not browser paint.

Times are cumulative from each POST. V1 normally answers a manifest or an
operation, so a 303 is measured only if actually returned. Output names cases by
position and omits payloads, identifiers, redirect URLs and exception messages.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import stat
from collections.abc import AsyncIterator, Callable, Coroutine
from pathlib import Path
from time import monotonic
from typing import Any

import httpx

from dfo_apis.search.eval.run.apis_auth import ApisAuthError, apis_auth

_DEV = "https://dfo-dev-apis-zms5lj4zhq-nn.a.run.app"
_LOOPBACK = {"localhost", "127.0.0.1", "::1"}
_SCENARIOS = ("idle", "warm-worker", "inline", "cold-build", "release-swap")
type Sample = dict[str, int | float | str | bool]


def _origin(value: str) -> str:
    url = httpx.URL(value)
    if value.rstrip("/") == _DEV or (
        url.scheme == "http"
        and url.host in _LOOPBACK
        and not url.userinfo
        and url.raw_path == b"/"
        and not url.fragment
    ):
        return value.rstrip("/")
    raise ValueError("Use the dev service or a loopback test origin")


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


async def search(
    api: httpx.AsyncClient, question: str, sample: Sample, elapsed: Callable[[], float]
) -> None:
    """Time the first occurrence of each meaningful SSE frame, including empty results."""
    body = {
        "input": {"kind": "raw_text", "query": question},
        "response_options": {"include_observations": True},
    }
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
            except (
                httpx.HTTPError,
                httpx.InvalidURL,
                ApisAuthError,
                ValueError,
                KeyError,
                TypeError,
                TimeoutError,
                RuntimeError,
            ) as exc:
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


async def main() -> int:
    """Send only an explicitly selected private workload to the dev API or local proxy."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origin", required=True)
    parser.add_argument("--workload", required=True, type=Path)
    parser.add_argument("--scenario", required=True, choices=_SCENARIOS)
    args = parser.parse_args()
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
        parser.error("Use a dev or loopback origin and a private workload file as described above")
    # HTTP client logs include full signed URLs. The driver prints only our measured fields.
    logging.disable(logging.CRITICAL)
    async with (
        httpx.AsyncClient(base_url=origin, auth=apis_auth(), timeout=150, trust_env=False) as api,
        httpx.AsyncClient(timeout=150, trust_env=False) as storage,
    ):
        report = await measure(api, storage, workload, args.scenario)
    print(json.dumps(report))
    return int(any("error" in row for row in report["search"] + report["csv"]))


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
