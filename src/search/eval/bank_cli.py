"""Record or replay all gate-eligible Search requests against a staged local release."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import socket
import sys
from collections.abc import AsyncGenerator, Callable, Generator, Mapping
from contextlib import AsyncExitStack, ExitStack, asynccontextmanager, contextmanager, nullcontext
from dataclasses import asdict, replace
from datetime import UTC, date, datetime, time, tzinfo
from pathlib import Path
from typing import TYPE_CHECKING, Any, override
from unittest.mock import patch

import httpx

from search.eval.bank import (
    CASE_SECONDS,
    READ_SECONDS,
    Bank,
    BankError,
    canonical,
    data_reads,
    digest,
    neutral,
)
from search.eval.bank_memo import ReplayStore

if TYPE_CHECKING:
    from fastapi import FastAPI

    from search.engine.deps import SearchDepsCell

_DATA = {"GRAPH_RELEASE_URI": "graph-release-head", "ORIGIN_CATALOGUE_URI": "origin-catalogue"}
# The Search settings, in seconds, that join auxiliary reads within the run's external
# watchdog, so a busy runner records and replays the same reads. Ordinary transport
# timeouts keep their values.
JOINED_READS: dict[str, int] = {
    "request_timeout_s": READ_SECONDS,
    "resubmit_full_read_timeout_s": READ_SECONDS,
    "related_measures_timeout_s": 86400,
    "un_resolve_timeout_s": 86400,
    "un_first_pass_wait_s": 86400,
    "fail_open_read_budget_s": 86400,
    "nearest_real_budget_s": 86400,
}


def reads_path(root: Path, metadata: Mapping[str, Any]) -> Path:
    """The reads file of the bank in `root`: the file its manifest names under `reads`, which
    a top-up writes under a new name, or `reads.json.gz`, the file a recording writes."""
    return root / metadata.get("reads", "reads.json.gz")


def staged_inputs(root: Path) -> dict[str, str]:
    """Fail before opening the app if any local snapshot file differs."""
    inputs = {}
    for directory in _DATA.values():
        folder = root / directory
        paths = [path for path in folder.rglob("*") if path.is_file()]
        if not paths:
            raise BankError(f"missing staged {directory}")
        for path in paths:
            with path.open("rb") as stream:
                inputs[path.relative_to(root).as_posix()] = hashlib.file_digest(
                    stream, "sha256"
                ).hexdigest()
    return inputs


@contextmanager
def fixed_day(day: date) -> Generator[None]:
    """Pin only the domain clock. Keep asyncio and transport clocks advancing."""

    class FixedDate(date):
        @classmethod
        def today(cls) -> FixedDate:
            return cls(day.year, day.month, day.day)

    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz: tzinfo | None = None) -> FixedDatetime:
            return cls.combine(day, time(), tzinfo=tz)

    with ExitStack() as stack:
        for module in (
            "dfo_data_tools.materialise.vocabulary.window",
            "dfo_data_tools.indexes.entity_resolution.pack.membership",
        ):
            stack.enter_context(patch(f"{module}.date", FixedDate))
        for module in (
            "search.engine.core",
            "dfo_apis.search.runtime.durable_memo",
            "dfo_data_tools.indexes.origin_catalogue.serving.graph_reads",
            "dfo_data_tools.indexes.origin_catalogue.serving.catalogue",
        ):
            stack.enter_context(patch(f"{module}.datetime", FixedDatetime))
        yield


@contextmanager
def offline(bank: Bank) -> Generator[None]:
    """Block unexpected network paths and skip Cloud Run credential minting."""
    from dfo_data_tools.platform.cloud_run_auth import CloudRunIdTokenAuth

    def denied(*args: object, **kwargs: object) -> None:
        bank.fail("unexpected network operation during replay")

    with (
        patch.object(CloudRunIdTokenAuth, "auth_flow", httpx.Auth.auth_flow),
        patch.object(socket.socket, "connect", denied),
        patch.object(socket.socket, "connect_ex", denied),
        patch.object(socket, "getaddrinfo", denied),
    ):
        yield


def case_requests(case_ids: tuple[str, ...]) -> dict[str, dict[str, Any]]:
    """Use corpus order for both a pilot and a full gate."""
    from search.eval.cases import ineligibility, load_cases
    from search.eval.checks.base import CHECKS
    from search.eval.runner import build_request

    wanted = set(case_ids)
    if len(wanted) != len(case_ids):
        raise BankError("duplicate pilot case id")
    requests = {
        case.id: build_request(case)
        for case in load_cases()
        if (not wanted or case.id in wanted) and not ineligibility(case, implemented_checks=CHECKS)
    }
    missing = wanted - requests.keys()
    if missing:
        raise BankError(f"unknown or ineligible cases: {', '.join(sorted(missing))}")
    if not requests:
        raise BankError("no eligible cases")
    return requests


def check_version(metadata: Mapping[str, Any], api_version: int) -> None:
    """The original bank predates version stamps and contains v1 answers only."""
    recorded = metadata.get("api_version", 1)
    if type(recorded) is not int or recorded != api_version or api_version not in (1, 2):
        raise BankError(f"bank API version {recorded!r} does not match v{api_version}")


def native_requests(requests: Mapping[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Translate the whole corpus before opening a case or making any model call."""
    from search.eval.v2_requests import route_4_body

    result = {}
    for case_id, request in requests.items():
        body = route_4_body(request)
        if body is None:
            raise BankError(f"{case_id}: v2 needs a dataset edit before resolution")
        result[case_id] = body
    return result


async def post_cases(
    bank: Bank,
    client: httpx.AsyncClient,
    requests: dict[str, dict[str, Any]],
    *,
    concurrency: int,
    memo: ReplayStore | None = None,
    api_version: int = 1,
) -> dict[str, dict[str, Any]]:
    from search.eval.native_replay import HEADERS, replay_case
    from search.eval.runner import DEGRADED_LEG_HEADER, RESOLVE_PATH, V2_RESOLVE_PATH

    if not 1 <= concurrency <= 8:
        raise BankError("concurrency must be between 1 and 8")
    native = api_version == 2
    bodies = native_requests(requests) if native else requests
    endpoint = V2_RESOLVE_PATH if native else RESOLVE_PATH
    pending = iter(requests.items())
    answers = {}

    async def post(case_id: str) -> dict[str, Any]:
        async with asyncio.timeout(CASE_SECONDS):
            response = await client.post(
                endpoint, json=bodies[case_id], headers=HEADERS if native else None
            )
        bank.check()
        if response.status_code not in {200, 400, 409, 422, 501}:
            raise BankError(f"{case_id}: HTTP {response.status_code}")
        return {
            "status": response.status_code,
            "degraded": response.headers.get(DEGRADED_LEG_HEADER) == "1",
            "answer": neutral(response.json()),
        }

    async def worker() -> None:
        for case_id, request in pending:
            with replay_case(request) if native else nullcontext():
                if memo is not None:
                    memo.begin()
                answers[case_id] = await post(case_id)
                if memo is not None and memo.stored():
                    warm = await post(case_id)
                    memo.verify(case_id, answers[case_id], warm, api_version=api_version)
                print(
                    f"[{len(answers)}/{len(requests)}] {case_id} HTTP {answers[case_id]['status']}",
                    file=sys.stderr,
                    flush=True,
                )

    async with asyncio.TaskGroup() as group:
        for _ in range(min(concurrency, len(requests))):
            group.create_task(worker())
    return answers


@contextmanager
def recorded_skills(bank: Bank) -> Generator[None]:
    """The builder batches subjects differently across hash seeds. Use its frozen output."""
    saved = bank.lookup("skills")
    if saved is None:
        yield
        return
    from pydantic import TypeAdapter

    from dfo_data_tools.indexes.skills_index.types import SkillsIndex

    index = TypeAdapter(SkillsIndex).validate_json(canonical(saved))
    with patch("dfo_data_tools.indexes.skills_index.shared.build_index", return_value=index):
        yield


@asynccontextmanager
async def serving_app(
    bank: Bank,
    *,
    deps_cell: SearchDepsCell | None = None,
    mount: Callable[[FastAPI], None] | None = None,
) -> AsyncGenerator[tuple[Any, httpx.AsyncClient, Any]]:
    """Search's app on the bank, with its lifespan entered and its skills index built from
    the bank: the app, a client posting to it, and its `SearchDeps`. `deps_cell` receives the
    `SearchDeps` the lifespan publishes, and `mount` composes other routes onto the app before
    its lifespan is entered."""
    from fastapi import Request

    from dfo_data_tools.materialise.rates.rate_tables import RateTable, RateTableCache
    from dfo_data_tools.platform.generation.provider import UNKNOWN_GENERATION
    from search.engine.app import create_app
    from search.engine.deps import SEARCH_DEPS_SLOT
    from search.eval.bank_model import BankModel

    class Rates(RateTableCache):
        @override
        def admit(self, table: RateTable) -> RateTable:
            admitted = super().admit(table)
            key = digest([admitted.stat_var, admitted.provenance_id, admitted.refresh_date])
            # The content version covers all rows. Their raw SDMX replies are
            # already in the transport bank.
            bank.snapshot(f"rate-{key}", admitted.version)
            return admitted

    app = create_app(
        llm=BankModel(bank), generation=UNKNOWN_GENERATION, rate_cache=Rates(), deps_cell=deps_cell
    )
    if mount is not None:
        mount(app)
    async with AsyncExitStack() as stack:
        stack.enter_context(recorded_skills(bank))
        await stack.enter_async_context(app.router.lifespan_context(app))
        client = await stack.enter_async_context(
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://eval")
        )

        deps = SEARCH_DEPS_SLOT(Request({"type": "http", "app": app}))
        if deps.skills_index is None:
            raise BankError("missing skills index")
        await deps.skills_index.wait_for_first_build_attempt()
        bank.check()
        if deps.skills_index.index is None or deps.skills_index.index.failed_reads:
            raise BankError("skills build failed")
        bank.snapshot("skills", asdict(deps.skills_index.index))
        yield app, client, deps


async def run_cases(
    bank: Bank,
    *,
    requests: dict[str, dict[str, Any]] | None = None,
    concurrency: int = 3,
    api_version: int = 1,
) -> dict[str, dict[str, Any]]:
    from search.engine.deps import SEARCH_DEPS_SLOT

    if requests is None:
        requests = case_requests(())
    from dfo_data_tools.platform.memo import memo_enabled

    use_memo = memo_enabled() and not bank.recording
    if api_version == 2:
        from dfo_apis.v2.mount import mount_v2
        from search.engine.deps import SearchDepsCell
        from search.eval.native_replay import native_app

        class BankCell(SearchDepsCell):
            @override
            def set(self, deps: Any, *, request_scope: Any) -> None:
                cache = deps.response_cache if use_memo else None
                super().set(
                    replace(deps, response_cache=cache, part_memo=None), request_scope=request_scope
                )

        cell = BankCell()
        serving = serving_app(
            bank, deps_cell=cell, mount=lambda app: mount_v2(app, native_app(cell))
        )
    else:
        serving = serving_app(bank)
    async with serving as (app, client, deps):
        memo = None
        cache = None
        if use_memo:
            memo = ReplayStore()
            cache = deps.response_cache
            if cache is None or cache.durable is None:
                raise BankError("Search started without the requested memo")
            cache.durable.store = memo
            cache.durable.offline = True
            # As for model and graph work, let the offline watchdog bound the pass.
            cache.durable.timeout = 600
        SEARCH_DEPS_SLOT.set(app, replace(deps, response_cache=cache, part_memo=None))
        answers = await post_cases(
            bank, client, requests, concurrency=concurrency, memo=memo, api_version=api_version
        )
        if memo is not None:
            assert cache is not None and cache.durable is not None
            if cache.durable.failures:
                raise BankError(f"{cache.durable.failures} memo faults during replay")
            if not memo.hits:
                raise BankError("no complete answers replayed from the memo")
            print(f"{memo.hits} warm memo hits verified")
        return answers


def configure(root: Path, metadata: Mapping[str, Any], *, recording: bool) -> None:
    """Point Search at the staged inputs, the recorded graph base and the recorded parser,
    before it reads its settings. A fresh recording, whose `metadata` names no parser, keeps
    the caller's parser settings."""
    for key, directory in _DATA.items():
        os.environ[key] = (root / directory).resolve().as_uri()
    resolver_cache = root / ".resolvekit"
    resolver_cache.mkdir(exist_ok=True)
    os.environ["RESOLVEKIT_CACHE_DIR"] = str(resolver_cache.resolve())
    os.environ["SEARCH_GRAPH_BASE"] = metadata["base"]
    if not recording:
        os.environ.pop("SEARCH_PARSER_SERVICE_URL", None)
    if (parser := metadata.get("parser")) is not None:
        # The bank serves the recorded model's replies. This URL only turns the parser path
        # on, and a top-up that has to fetch a reply needs the caller's.
        os.environ.setdefault("SEARCH_PARSER_SERVICE_URL", "http://parser.invalid")
        os.environ["SEARCH_PARSER_SERVICE_MODEL"] = parser
    elif "parser" in metadata:
        os.environ.pop("SEARCH_PARSER_SERVICE_URL", None)
    os.environ["SEARCH_BINDER"] = "gemini"
    os.environ["SEARCH_RESPONSE_CACHE_ENABLED"] = "false"
    os.environ["SEARCH_LLM_MEMO_MAX_BYTES"] = "0"
    for setting, seconds in JOINED_READS.items():
        os.environ["SEARCH_" + setting.upper()] = str(seconds)


@contextmanager
def replay_inputs(bank: Bank, metadata: Mapping[str, Any], *, recording: bool) -> Generator[None]:
    """Serve every read and model sample from `bank` on the recorded day, with the staged
    release bound. Refuses a bank recorded against other model stages."""
    with ExitStack() as stack:
        if not recording:
            stack.enter_context(offline(bank))
        stack.enter_context(data_reads(bank))
        stack.enter_context(fixed_day(date.fromisoformat(metadata["day"])))
        from dfo_apis.search.retrieval.units.conversion_catalogue import ConversionCatalogueService
        from dfo_data_tools.indexes.binding.release import (
            bound_release_or_none,
            bound_served_release,
        )
        from dfo_data_tools.release.serving.service import (
            get_release_service,
            release_release_service,
        )
        from search.eval.bank_model import decision_reads, parser_reads, stage_versions

        async def wait_for_rates(service: ConversionCatalogueService) -> None:
            if not await asyncio.to_thread(service.wait_first_load, 600):
                raise BankError("conversion catalogue unavailable")

        stack.enter_context(
            patch("search.engine.app._wait_for_conversion_catalogue", wait_for_rates)
        )
        stack.enter_context(decision_reads(bank))
        stack.enter_context(parser_reads(bank))

        versions = stage_versions()
        if not recording and metadata["stages"] != versions:
            raise BankError("model contract changed, re-record the bank")
        # A dataset resubmission builds its identity against the code index
        # before the request enters the app. Reuse that release during lifespan.
        if bound_release_or_none() is None:
            service = get_release_service()
            stack.callback(release_release_service, service)
            stack.enter_context(bound_served_release(service))
        yield


def run(
    root: Path,
    *,
    recording: bool,
    case_ids: tuple[str, ...] = (),
    pilot: bool = False,
    concurrency: int | None = None,
    api_version: int = 1,
) -> None:
    """Run in a fresh process. Set endpoints before Search reads its settings."""
    if (recording and pilot) or (not recording and case_ids):
        raise BankError("use --case-id to record a pilot and --pilot to replay it")
    manifest = root / "manifest.json"
    files = staged_inputs(root)
    metadata: dict[str, Any]
    if recording:
        if manifest.exists() or (root / "reads.json.gz").exists():
            raise BankError("record into a fresh staging directory")
        base = httpx.URL(os.environ["SEARCH_GRAPH_BASE"])
        if base.userinfo or base.query or base.fragment:
            raise BankError("expected a bare graph base")
        metadata = {
            "api_version": api_version,
            "files": files,
            "day": datetime.now(UTC).date().isoformat(),
            "base": str(base),
        }
    else:
        metadata = json.loads(manifest.read_text())
        check_version(metadata, api_version)
        if metadata["scope"] != ("pilot" if pilot else "full"):
            raise BankError("bank scope mismatch: replay a pilot with --pilot only")
        if pilot:
            case_ids = tuple(metadata["answers"])
            if not case_ids:
                raise BankError("empty pilot")
        if metadata["files"] != files:
            raise BankError("staged release or catalogue changed")

    if concurrency is None:
        concurrency = 3 if recording else metadata["concurrency"]
    if not 1 <= concurrency <= 8:
        raise BankError("concurrency must be between 1 and 8")
    if api_version == 2:
        os.environ["DFO_V2_IDENTITY"] = "true"
    configure(root, metadata, recording=recording)
    reads = reads_path(root, metadata)
    if not recording and hashlib.sha256(reads.read_bytes()).hexdigest() != metadata["reads_sha256"]:
        raise BankError("recorded reads changed")
    bank = Bank(reads, recording=recording)
    with ExitStack() as stack:
        stack.enter_context(replay_inputs(bank, metadata, recording=recording))
        from dfo_apis.search.runtime.config import settings
        from search.eval.bank_model import stage_versions

        versions = stage_versions()
        if recording:
            # A recording with a parser service reads raw_text through it, as the app does.
            config = settings()
            metadata["parser"] = config.parser_service_model if config.parser_service_url else None
        requests = case_requests(case_ids)
        signature = (
            digest({"original": requests, "native": native_requests(requests)})
            if api_version == 2
            else digest(requests)
        )
        if not recording and (
            requests.keys() != metadata["answers"].keys()
            or signature != metadata["requests_sha256"]
        ):
            raise BankError("eligible corpus or request changed")
        if recording:
            bank.resume_recording({**metadata, "requests": signature, "stages": versions})
        answers = asyncio.run(
            run_cases(bank, requests=requests, concurrency=concurrency, api_version=api_version)
        )
        bank.check()
    if recording:
        bank.save()
        metadata.update(
            stages=versions,
            scope="pilot" if case_ids else "full",
            concurrency=concurrency,
            requests_sha256=signature,
            answers=answers,
            reads_sha256=hashlib.sha256(reads.read_bytes()).hexdigest(),
        )
        with manifest.open("x", encoding="utf-8") as stream:
            stream.write(canonical(metadata) + "\n")
    else:
        expected = metadata["answers"]
        changes = sorted(
            key
            for key in answers.keys() | expected.keys()
            if canonical(answers.get(key)) != canonical(expected.get(key))
        )
        if changes:
            raise BankError(f"answer differences: {', '.join(changes)}")
    print(
        f"{metadata['scope']}: {len(answers)} eligible answers, {sum(answer['degraded'] for answer in answers.values())} degraded"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["record", "replay"])
    parser.add_argument("staged", type=Path)
    parser.add_argument("--api-version", type=int, choices=(1, 2), default=1)
    parser.add_argument(
        "--case-id",
        action="append",
        default=[],
        help="record one eligible pilot case, repeat for more",
    )
    parser.add_argument(
        "--pilot", action="store_true", help="replay only the pilot cases in the manifest"
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        choices=range(1, 9),
        help="maximum posts in flight (default 3 or recorded value)",
    )
    args = parser.parse_args()
    run(
        args.staged,
        recording=args.mode == "record",
        case_ids=tuple(args.case_id),
        pilot=args.pilot,
        concurrency=args.concurrency,
        api_version=args.api_version,
    )


if __name__ == "__main__":
    main()
