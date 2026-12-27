"""Start one checkout's v2 replay app and check its required reads."""

from __future__ import annotations

import sys

if __name__ == "__main__":
    # The driver is in head even when the app is in base. Never import from head's scripts.
    sys.path.pop(0)

import argparse
import os
from dataclasses import asdict
from pathlib import Path

import httpx
from fastapi.responses import JSONResponse
from starlette.requests import Request


def install_guide_proof(app):
    from dfo_data_tools.release.serving.service import get_release_service
    from search.engine.deps import SEARCH_DEPS_SLOT, SearchDepsNotSet
    from search.eval.bank import digest

    release = get_release_service()

    @app.get("/internal/eval/guide-index", include_in_schema=False)
    async def guide_index(request: Request) -> JSONResponse:
        try:
            shared = SEARCH_DEPS_SLOT(request).skills_index
        except SearchDepsNotSet:
            shared = None
        index = await shared.ready(timeout_s=30) if shared is not None else None
        if index is None or index.failed_reads or index.may_omit_published_skills:
            return JSONResponse({"complete": False}, status_code=503)
        return JSONResponse(
            {
                "complete": True,
                "digest": digest(asdict(index)),
                "release": release.snapshot().release_id,
            }
        )


def check_launch() -> None:
    from dfo_apis.app import v2_route_groups
    from dfo_apis.stores.specs.runtime import opens_new_definitions

    missing = {"service", "datasets", "search"} - set(v2_route_groups())
    if missing:
        raise RuntimeError(f"Native eval requires the v2 route groups {', '.join(sorted(missing))}")
    if not opens_new_definitions():
        raise RuntimeError("Native eval requires DFO_V2_IDENTITY for new questions and parts")


def check_reads(port: int, *, principal: str, client: httpx.Client) -> None:
    from dfo_data_tools.indexes.binding.release import bound_served_release
    from dfo_data_tools.release.serving.service import get_release_service
    from search.eval.bank_cli import case_requests
    from search.eval.v2_members import members_reader
    from search.eval.v2_requests import check_native_routes, unchanged_base

    url = f"http://127.0.0.1:{port}"
    response = client.get(f"{url}/v2/openapi.json")
    response.raise_for_status()
    document = response.json()
    check_native_routes(document)

    # The fixture writer seeds this unchanged resubmit into both evaluation databases.
    control = "spec-std-01"
    with bound_served_release(get_release_service()):
        dataset = unchanged_base(case_requests((control,))[control])
    if dataset is None:
        raise RuntimeError(f"Member control {control} no longer names a seeded dataset")
    if not members_reader(url, principal=principal, client=client)(dataset, {}):
        raise RuntimeError(f"Member control {control} returned no members")


def replay_v2_app():
    from functools import partial
    from unittest.mock import patch

    from dfo_apis.app import create_v2_app
    from dfo_apis.datasets.doors import surface
    from dfo_apis.datasets.serving.operations.task_client import NullTaskClient
    from search.eval import reader_bank

    check_launch()
    store = Path(os.environ[reader_bank.STORE_ENV])
    misses = Path(os.environ[reader_bank.MISSES_ENV])
    reader_bank.fallback_reads(store, misses=misses).__enter__()
    # Supplying the task client also disables the release sweep at startup.
    # Refuse an incompatible checkout before its lifespan can open live clients.
    local = partial(surface.datasets_surface, task_client=NullTaskClient())
    with patch.object(surface, "datasets_surface", wraps=local) as build:
        app = create_v2_app()
    if build.call_count != 1:
        raise RuntimeError("The evaluation could not isolate the Datasets task client")
    install_guide_proof(app)
    return app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int)
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument("--check-source", action="store_true")
    checks.add_argument("--check-reads", action="store_true")
    args = parser.parse_args()
    import uvicorn

    import dfo_apis.app as entrypoint
    import dfo_apis.stores.specs.runtime as identity
    import dfo_data_tools
    import search.engine.deps as deps
    import search.eval.reader_bank as reader_bank

    root = Path(os.environ["EVAL_SELECTED_CHECKOUT"]).resolve()
    for module in (entrypoint, identity, dfo_data_tools, deps, reader_bank):
        if not Path(module.__file__).resolve().is_relative_to(root):
            raise RuntimeError(f"{module.__name__} was not loaded from the selected checkout")
    if args.check_source:
        return
    if args.port is None:
        parser.error("--port is required")
    if args.check_reads:
        with httpx.Client(timeout=90, trust_env=False) as client:
            check_reads(args.port, principal=os.environ["RECORDS_PRINCIPAL"], client=client)
        return
    uvicorn.run(replay_v2_app(), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
