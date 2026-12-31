"""Start one checkout's v2 replay app and check its required reads."""

from __future__ import annotations

import sys

if __name__ == "__main__":
    # The driver is in head even when the app is in base. Never import from head's scripts.
    sys.path.pop(0)

import argparse
import importlib.util
import os
from dataclasses import asdict
from pathlib import Path
from types import ModuleType

import httpx
from fastapi.responses import JSONResponse
from starlette.requests import Request


def service_accounts() -> ModuleType:
    """Head's test accounts, by path, since a base checkout can lack them. The module's own
    imports come from the selected checkout."""
    path = Path(__file__).resolve().parents[1] / "tests" / "service_accounts.py"
    spec = importlib.util.spec_from_file_location("eval_service_accounts", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"{path} does not load")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def records_proof() -> dict[str, str]:
    """The headers that prove the `records` grant to either app: the test account's token, and
    the shared secret of a base build that reads one."""
    secret = os.environ.get("RECORDS_PRINCIPAL")
    return {
        **service_accounts().service_headers("records"),
        **({"x-dfo-principal": secret} if secret else {}),
    }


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


def forward_request_ids(app):
    """Send each question's `x-eval-request` id on to the parser replay, which counts reads
    by it."""
    from contextvars import ContextVar

    from dfo_apis.search.runtime.clients import parser_service

    header = "x-eval-request"
    current: ContextVar[str | None] = ContextVar("eval_request", default=None)
    shared_client = parser_service._client

    async def attach(request: httpx.Request) -> None:
        if (value := current.get()) is not None:
            request.headers[header] = value

    def client() -> httpx.AsyncClient:
        found = shared_client()
        hooks = found.event_hooks
        if attach not in hooks["request"]:
            found.event_hooks = {**hooks, "request": [*hooks["request"], attach]}
        return found

    def bind(inner):
        async def serve(scope, receive, send):
            sent = dict(scope.get("headers") or ()).get(header.encode())
            token = current.set(sent.decode() if sent else None)
            try:
                await inner(scope, receive, send)
            finally:
                current.reset(token)

        return serve

    parser_service._client = client
    app.add_middleware(bind)


def check_launch() -> None:
    from dfo_apis.app import v2_route_groups

    missing = {"service", "datasets", "search"} - set(v2_route_groups())
    if missing:
        raise RuntimeError(f"Native eval requires the v2 route groups {', '.join(sorted(missing))}")


def check_reads(port: int, *, headers: dict[str, str], client: httpx.Client) -> None:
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
    if not members_reader(url, headers=headers, client=client)(dataset, {}):
        raise RuntimeError(f"Member control {control} returned no members")


def replay_v2_app():
    from dfo_apis.app import create_v2_app
    from dfo_apis.datasets.serving.operations.task_client import NullTaskClient
    from search.eval import reader_bank

    check_launch()
    service_accounts().serve_local_accounts()
    store = Path(os.environ[reader_bank.STORE_ENV])
    misses = Path(os.environ[reader_bank.MISSES_ENV])
    reader_bank.fallback_reads(store, misses=misses).__enter__()
    # It refuses every task, and a given client also disables the release sweep at startup.
    app = create_v2_app(task_client=NullTaskClient())
    install_guide_proof(app)
    forward_request_ids(app)
    return app


def check_source(root: Path) -> None:
    """Refuse to run unless the service modules were imported from the checkout at `root`."""
    import dfo_apis.app as entrypoint
    import dfo_apis.stores.specs.runtime as identity
    import dfo_data_tools
    import search.engine.deps as deps
    import search.eval.reader_bank as reader_bank

    for module in (entrypoint, identity, dfo_data_tools, deps, reader_bank):
        if not Path(module.__file__).resolve().is_relative_to(root.resolve()):
            raise RuntimeError(f"{module.__name__} was not loaded from the selected checkout")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--check-reads", action="store_true")
    args = parser.parse_args()
    import uvicorn

    check_source(Path(os.environ["EVAL_SELECTED_CHECKOUT"]))
    if args.check_reads:
        with httpx.Client(timeout=90, trust_env=False) as client:
            check_reads(args.port, headers=records_proof(), client=client)
        return
    uvicorn.run(replay_v2_app(), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
