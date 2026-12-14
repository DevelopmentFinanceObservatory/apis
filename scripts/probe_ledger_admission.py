"""Probe how a deployed Datasets API admits six outside mints and one Studio mint at once.

Six mints of definitions the deployment holds no head for are posted together as outside
callers, and a Studio mint of another such definition follows `--studio-delay` seconds later as
a vouched `conversation:` caller. Each definition is `bench_datasets`' q3 shape (`crs-033`, CRS
disbursements from Japan to Viet Nam) with its window narrowed to a range picked from the run's
seed, so each has its own `spec_id` and no head serves it.

On a service with the byte ledger and its work seats at their defaults, four outside mints take
the outside seats and two are refused 503, two of the seated build at once and two wait for
ledger bytes, and the Studio mint takes the seat and the build Studio keeps, so it builds
without waiting: its `permit_wait_ms` is near 0. Against a deployment that predates the ledger,
the Studio mint queues with the rest, so that run is the control.

The report gives, per mint, its caller class, status, `constraint_id` on a refusal,
`trace.served_from`, wall-clock latency, and the `Server-Timing` counts
(`permit_wait_ms`, `sdmx_requests`, and on a ledger service `sdmx_rows` and `build_rows_kept`).
A mint that answers 202 ran as an operation and took no inline build, so the summary counts
those apart.

The Studio mint needs the secret that vouches for `x-dfo-caller`, read from
`DFO_CALLER_PRINCIPAL`. The Cloud Run ID token comes from `dfo_apis.search.eval.run.apis_auth`
(`DFO_APIS_ID_TOKEN`), or point `--base-url` at `gcloud run services proxy` on localhost. The
probe refuses any base URL other than a dev service (`dfo-dev-` in the host) or localhost, so
it never runs against production. Every run mints seven new versions on the target.

Usage:
    DFO_CALLER_PRINCIPAL=... uv run --extra datasets python scripts/probe_ledger_admission.py \\
        --out probe-ledger.json
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import httpx
from bench_datasets import DEFAULT_BASE_URL, recorded_shapes, server_timing

from dfo_apis.search.eval.run.apis_auth import apis_auth

_OUTSIDE_MINTS = 6
_SHAPE = "q3"
_OPTIONS = {"format": "csv", "bundle": False}
# A mint may run to the service's 120-second deadline.
_TIMEOUT_SECONDS = 150.0
_PRINCIPAL_ENV = "DFO_CALLER_PRINCIPAL"


def dev_only(base_url: str) -> str:
    """`base_url` when it names a dev service or localhost, else exit."""
    host = httpx.URL(base_url).host
    if host in {"localhost", "127.0.0.1"} or host.startswith("dfo-dev-"):
        return base_url
    raise SystemExit(f"refusing {base_url}: the probe runs only against dev or localhost")


def _mint_body(definition: Mapping[str, object]) -> dict[str, object]:
    return {
        "schema_version": 1,
        "input": {"kind": "spec_id", "spec_id": definition["spec_id"], "definition": definition},
        "options": _OPTIONS,
    }


def _record(caller: str, started: float, response: httpx.Response) -> dict[str, object]:
    latency_ms = (time.perf_counter() - started) * 1000
    total, counts = server_timing(response.headers.get("server-timing", ""))
    body = response.json() if response.headers.get("content-type", "").endswith("json") else {}
    trace = body.get("trace") if isinstance(body, dict) else None
    return {
        "caller": caller,
        "status": response.status_code,
        "constraint_id": body.get("constraint_id") if isinstance(body, dict) else None,
        "served_from": trace.get("served_from") if isinstance(trace, dict) else None,
        "latency_ms": round(latency_ms, 1),
        "server_total_ms": total,
        "counts": counts,
    }


def run_probe(
    client: httpx.Client, *, principal: str, seed: int, studio_delay: float
) -> dict[str, object]:
    """Post the outside mints together and the Studio mint after `studio_delay` seconds, and
    report each response."""
    [shape] = [shape for shape in recorded_shapes(seed=seed) if shape.name == _SHAPE]
    definitions = [shape.variants() for _ in range(_OUTSIDE_MINTS + 1)]
    studio_headers = {
        "x-dfo-caller-principal": principal,
        "x-dfo-caller": f"conversation:{secrets.token_hex(16)}",
    }
    results: list[dict[str, object] | None] = [None] * len(definitions)

    def mint(index: int, headers: Mapping[str, str] | None) -> None:
        caller = "outside" if headers is None else "studio"
        started = time.perf_counter()
        try:
            response = client.post(
                "/api/datasets", json=_mint_body(definitions[index]), headers=headers
            )
            results[index] = _record(caller, started, response)
        except Exception as exc:
            results[index] = {"caller": caller, "status": None, "error": repr(exc)}

    threads = [threading.Thread(target=mint, args=(index, None)) for index in range(_OUTSIDE_MINTS)]
    for thread in threads:
        thread.start()
    time.sleep(studio_delay)
    studio = threading.Thread(target=mint, args=(_OUTSIDE_MINTS, studio_headers))
    studio.start()
    for thread in [*threads, studio]:
        thread.join()

    mints = [result for result in results if result is not None]
    outside = [result for result in mints if result["caller"] == "outside"]
    return {
        "base_url": str(client.base_url),
        "seed": seed,
        "studio_delay_s": studio_delay,
        "summary": {
            "outside_statuses": sorted(str(result["status"]) for result in outside),
            "outside_inline_builds": sum(
                result["status"] == 200 and result["served_from"] == "materialise"
                for result in outside
            ),
            "studio": next(result for result in mints if result["caller"] == "studio"),
        },
        "mints": mints,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--seed", type=int, default=None, help="window-variant seed")
    parser.add_argument(
        "--studio-delay",
        type=float,
        default=1.0,
        help="seconds between the outside mints and the Studio mint",
    )
    parser.add_argument("--out", type=Path, default=Path("probe-ledger.json"))
    args = parser.parse_args(argv)
    base_url = dev_only(args.base_url)
    principal = _principal()
    seed = args.seed if args.seed is not None else time.time_ns() % 1_000_000
    with httpx.Client(base_url=base_url, timeout=_TIMEOUT_SECONDS, auth=apis_auth()) as client:
        report = run_probe(client, principal=principal, seed=seed, studio_delay=args.studio_delay)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"], indent=2))
    print(f"wrote {args.out}", file=sys.stderr)
    return 0


def _principal() -> str:
    principal = os.environ.get(_PRINCIPAL_ENV, "")
    if not principal:
        raise SystemExit(f"set {_PRINCIPAL_ENV} to vouch for the Studio mint's caller")
    return principal


if __name__ == "__main__":
    raise SystemExit(main())
