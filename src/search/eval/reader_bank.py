"""The committed bank of raw_text readings: record it, check it, and replay it in the gate.

``corpus/readers.jsonl`` has one line per recorded reading of an eligible raw_text case's
query: the parser service's `/parse` reply (stage ``parser``) and, for each query the app
reads through the Gemini fallback (`needs_fallback`), the fallback's raw sample (stage
``fallback``). A parser line has the query as the app sends it (`parser_query`). Each line is ``{"key", "stage", "reader", "query", "year", "value"}``:
``reader`` is the parser model id or the fallback reader id, and ``key`` the key the
replay looks the reading up by (`bank_model.parser_key`, `bank_model.fallback_key`), which
digests the query and the year with the model, prompt and sampling, so a new parser model
id, fallback prompt, fallback model or year is a miss. Lines are sorted by key, so a
recording's diff lists what it added.

``python -m search.eval.reader_bank record`` fills the misses of the year (``--year``,
default the current one): the parser stage from the service at
``SEARCH_PARSER_SERVICE_URL``, refusing a reply from a model other than
``SEARCH_PARSER_SERVICE_MODEL``, then the fallback stage from Gemini for the queries whose
parser reading the app would not use. ``--stage`` keeps to one stage and ``--case-id`` to
some cases. A 422 is recorded, since the app answers it through the fallback. Any other
failure records nothing for that query and exits 1 after writing what did record.

``python -m search.eval.reader_bank coverage`` exits 1 when the bank lacks a reading the app
would ask for: a parser reply for each query, on the configured parser model and year, and
a fallback sample for each query that needs one. ``queries`` prints the eligible raw_text
queries, one JSON string per line, and ``--queries PATH`` reads that list in place of the
tree's corpus, so a base tree checks the queries head's driver posts.

``record``, ``coverage`` and ``serve`` judge a parser reply as the app does, against the code
index of the graph release at ``GRAPH_RELEASE_URI``, and fail when it is unset.

``python -m search.eval.reader_bank serve --port N --misses PATH`` checks coverage first and
refuses to start on any gap, unless ``--allow-gaps`` is given. It then answers
``POST /parse`` from the bank, with no parser service and no network, for the configured
parser model, and ``GET /health`` as the service does. The gate starts each app with its fallback reads
answered from the bank at ``READER_BANK_STORE``. A miss in either answers as the live
reader fails (503, or a failed Gemini call) and appends ``{"stage", "query", "year",
"model"}`` to its misses file (``--misses``, ``READER_BANK_MISSES``), so the caller fails
loudly once the run ends (eval-gate.yml).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sys
from collections.abc import Collection, Iterable, Mapping
from contextlib import AbstractContextManager, suppress
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any, Literal, override
from unittest.mock import patch

from dfo_data_tools.indexes.binding.release import bound_served_release
from dfo_data_tools.release.serving.service import get_release_service
from search.eval.bank import Bank, BankError, canonical
from search.eval.cases import DEFAULT_CORPUS_DIR

if TYPE_CHECKING:
    from fastapi import FastAPI

    from dfo_apis.search.runtime.clients.llm_clients import SupportsLLM
    from dfo_apis.search.runtime.clients.parser_fallback import FallbackRead

type Stage = Literal["parser", "fallback"]

STAGES: tuple[Stage, ...] = ("parser", "fallback")
DEFAULT_STORE = DEFAULT_CORPUS_DIR / "readers.jsonl"
# Each replay process reads its bank and misses file from the environment.
STORE_ENV = "READER_BANK_STORE"
MISSES_ENV = "READER_BANK_MISSES"

# Readings in flight while recording.
_RECORD_CONCURRENCY = 4
# Gaps a refused coverage check lists before counting the rest.
_GAPS_SHOWN = 10


def load(store: Path) -> dict[str, dict[str, Any]]:
    """The bank's lines by key, empty when `store` does not exist."""
    if not store.exists():
        return {}
    lines = {}
    for number, text in enumerate(store.read_text(encoding="utf-8").splitlines(), start=1):
        line = json.loads(text)
        if line["key"] in lines:
            raise BankError(f"{store.name}:{number}: repeated key {line['key']}")
        lines[line["key"]] = line
    return lines


def write(store: Path, lines: Iterable[dict[str, Any]]) -> None:
    """Write `lines` to `store`, sorted by key, one canonical JSON object each."""
    ordered = sorted(lines, key=lambda line: line["key"])
    store.write_text("".join(canonical(line) + "\n" for line in ordered), encoding="utf-8")


def raw_text_queries(case_ids: Collection[str] = ()) -> list[str]:
    """The distinct queries of the eligible raw_text cases, in corpus order, or of the
    cases `case_ids` names.

    Raises:
        BankError: A named case is unknown, ineligible or not a raw_text case.
    """
    from search.eval.cases import ineligibility, load_cases
    from search.eval.checks.base import CHECKS

    wanted = set(case_ids)
    queries: dict[str, None] = {}
    found = set()
    for case in load_cases():
        if wanted and case.id not in wanted:
            continue
        if case.door != "raw_text" or ineligibility(case, implemented_checks=CHECKS):
            continue
        found.add(case.id)
        queries[case.query] = None
    missing = wanted - found
    if missing:
        raise BankError(f"unknown, ineligible or not raw_text: {', '.join(sorted(missing))}")
    return list(queries)


def read_queries(path: Path) -> list[str]:
    """The queries `path` lists, one JSON string per line, as `queries` prints them."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def parser_query(query: str) -> str:
    """`query` as the app sends it to the parser service (`parser_read.read_query`), which a
    parser line is keyed by."""
    from search.engine.entry.entity_guard import with_english_names

    return with_english_names(query)


def needs_fallback(query: str, saved: Mapping[str, Any]) -> bool:
    """Whether the app reads `query` through the Gemini fallback when the parser service
    answers `saved`, a banked reply: a 422, a target the contract refuses, a reading that
    names a country or region the query does not (`entity_guard.unsupported_entities`) or has no place
    though the query has one (`entity_guard.drops_every_place`), a reading the parsed door
    refuses before any read (`parser_read.read_query`), or one that lost a place or a clause
    (`parser_read.misreading`)."""
    from pydantic import ValidationError

    from dfo_apis.search.runtime.clients.parser_contract import Target
    from dfo_apis.search.runtime.errors import EngineInputError
    from search.engine.entry import entity_guard, parser_read

    if saved["status"] != 200:
        return True
    try:
        target = Target.model_validate(saved["target"])
        if entity_guard.unsupported_entities(target, query) or entity_guard.drops_every_place(
            target, query
        ):
            return True
        request, _ = parser_read._request(  # noqa: SLF001
            target, query=query, routing=False, route_record=None
        )
    except (ValidationError, EngineInputError):
        return True
    return parser_read.misreading(request, query=query) is not None


def fallback_sampling() -> dict[str, object]:
    """The sampling the app's fallback reads with: the engine's `LLM` defaults on
    `Settings.parser_fallback_model`, as `with_model` copies the app's client onto it."""
    from dfo_apis.search.runtime.clients.llm import LLM
    from dfo_apis.search.runtime.config import settings

    return LLM(model=settings().parser_fallback_model).sampling_identity()


def coverage_gaps(
    lines: Mapping[str, Mapping[str, Any]], *, queries: Iterable[str], year: int
) -> list[str]:
    """One line per reading of `queries` in `year` that `lines` lacks and the app would
    ask for: the parser reply on `Settings.parser_service_model`, and the fallback sample
    of each query whose reply sends it to the fallback (`needs_fallback`). Empty when the
    bank covers every query."""
    from dfo_apis.search.runtime.clients.parser_contract import fallback_message
    from dfo_apis.search.runtime.config import settings
    from search.eval.bank_model import fallback_key, parser_key

    model = settings().parser_service_model
    sampling = fallback_sampling()
    gaps = []
    for query in queries:
        line = lines.get(parser_key(model=model, query=parser_query(query), year=year))
        if line is None:
            gaps.append(f"parser {model} {query!r}")
            continue
        if not needs_fallback(query, line["value"]):
            continue
        key = fallback_key(message=fallback_message(query, year=year), sampling=sampling)
        if key not in lines:
            gaps.append(f"fallback {sampling['model']} {query!r}")
    return gaps


def report_gaps(gaps: list[str], *, store: Path, year: int) -> str:
    """The message a refused coverage check prints."""
    shown = "".join(f"\n  {gap}" for gap in gaps[:_GAPS_SHOWN])
    more = f"\n  and {len(gaps) - _GAPS_SHOWN} more" if len(gaps) > _GAPS_SHOWN else ""
    return (
        f"{store} lacks {len(gaps)} readings for {year}:{shown}{more}\n"
        "Run python -m search.eval.reader_bank record against a parser service and "
        "commit the bank."
    )


async def record(
    store: Path, *, queries: list[str], year: int, stages: Collection[Stage] = STAGES
) -> list[str]:
    """Record every reading of `queries` in `year` that `store` lacks, and write `store`:
    the parser replies first, then the fallback samples of the queries those replies send
    to the fallback (`needs_fallback`).

    Returns:
        One line per query whose reading could not be recorded, empty when all were.
    """
    from dfo_apis.search.runtime.clients.llm import with_model
    from dfo_apis.search.runtime.clients.parser_contract import fallback_message
    from dfo_apis.search.runtime.clients.parser_fallback import fallback_reader, read_with_gemini
    from dfo_apis.search.runtime.clients.spend import unmetered
    from dfo_apis.search.runtime.config import settings
    from dfo_apis.search.runtime.errors import LLMInfraError
    from search.eval.bank_model import BankModel, fallback_key, fetch_parser_reply, parser_key

    lines = load(store)
    bank = Bank(store, recording=True)
    for key, line in lines.items():
        bank.remember(key, line["value"])
    config = settings()
    model = config.parser_service_model
    llm = BankModel(bank)
    reader_llm = with_model(llm, config.parser_fallback_model)
    assert isinstance(reader_llm, BankModel)
    slots = asyncio.Semaphore(_RECORD_CONCURRENCY)
    failures: list[str] = []

    def keep(key: str, stage: Stage, reader: str, query: str, value: object) -> None:
        line = {"key": key, "stage": stage, "reader": reader, "query": query, "year": year}
        lines[key] = {**line, "value": value}

    async def parser(query: str) -> None:
        query = parser_query(query)
        key = parser_key(model=model, query=query, year=year)
        if key in lines:
            return
        async with slots:
            try:
                value = await bank.sample(
                    key, lambda: fetch_parser_reply(query, year=year, model=model)
                )
            except BankError as exc:
                failures.append(f"parser {query!r}: {exc}")
                return
        keep(key, "parser", model, query, value)

    async def fallback(query: str) -> None:
        reply = lines.get(parser_key(model=model, query=parser_query(query), year=year))
        if reply is None:
            failures.append(f"fallback {query!r}: no parser reply to judge it by")
            return
        if not needs_fallback(query, reply["value"]):
            return
        message = fallback_message(query, year=year)
        key = fallback_key(message=message, sampling=reader_llm.sampling_identity())
        if key in lines:
            return
        # The bank keeps the sample before validation, so a refused answer is recorded
        # as the app would replay it. A failed call keeps nothing.
        async with slots:
            # A recording is a dev run's call, metered by no request.
            with suppress(LLMInfraError), unmetered():
                await read_with_gemini(query, year=year, llm=llm)
        value = bank.lookup(key)
        if value is None:
            failures.append(f"fallback {query!r}: Gemini returned no sample")
            return
        keep(key, "fallback", fallback_reader(config.parser_fallback_model), query, value)

    try:
        for stage, read in (("parser", parser), ("fallback", fallback)):
            if stage not in stages:
                continue
            async with asyncio.TaskGroup() as group:
                for query in queries:
                    group.create_task(read(query))
    finally:
        write(store, lines.values())
    return failures


def _append(misses: Path, lock: Lock, miss: Mapping[str, object]) -> None:
    with lock, misses.open("a", encoding="utf-8") as stream:
        stream.write(canonical(miss) + "\n")


def replay_server(
    store: Path, *, port: int, misses: Path, reads: Path | None = None
) -> ThreadingHTTPServer:
    """A server bound to `port` on the loopback (0 picks a free one) that answers the
    parser service's `/parse` and `/health` from `store`, appending each miss to `misses`.
    The caller runs and closes it."""
    from dfo_apis.search.runtime.clients.parser_service import PARSE_PATH
    from dfo_apis.search.runtime.config import settings
    from search.eval.bank_model import parser_key

    model = settings().parser_service_model
    replies = {key: line["value"] for key, line in load(store).items() if line["stage"] == "parser"}
    lock = Lock()
    calls = [0]

    class Replay(BaseHTTPRequestHandler):
        def _send(self, status: int, body: dict[str, object]) -> None:
            payload = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self) -> None:
            if self.path == "/eval/reads":
                with lock:
                    count = calls[0]
                self._send(200, {"count": count})
                return
            if self.path != "/health":
                self._send(404, {"detail": "not found"})
                return
            self._send(200, {"status": "ok", "model": model})

        def do_POST(self) -> None:
            if self.path != PARSE_PATH:
                self._send(404, {"detail": "not found"})
                return
            with lock:
                calls[0] += 1
            request = json.loads(self.rfile.read(int(self.headers["content-length"])))
            query, year = request["query"], request["year"]
            key = parser_key(model=model, query=query, year=year)
            saved = replies.get(key)
            if reads is not None:
                _append(
                    reads,
                    lock,
                    {
                        "stage": "parser",
                        "key": hashlib.sha256(key.encode()).hexdigest(),
                        "hit": saved is not None,
                    },
                )
            if saved is None:
                miss = {"stage": "parser", "query": query, "year": year, "model": model}
                _append(misses, lock, miss)
                self._send(503, {"detail": "not in the reader bank"})
                return
            if saved["status"] == 422:
                self._send(422, {"detail": "unparsable"})
                return
            body = {key: saved[key] for key in ("target", "route", "model")}
            self._send(200, {**body, "ms": {"total": 0.0}})

        @override
        def log_message(self, format: str, *args: Any) -> None:
            """Keep the replay quiet. The app logs each read."""

    server = ThreadingHTTPServer(("127.0.0.1", port), Replay)
    print(f"replaying {len(replies)} parser replies for {model} on :{port}", flush=True)
    return server


def fallback_reads(store: Path, *, misses: Path) -> AbstractContextManager[object]:
    """A patch, unstarted, that answers the app's Gemini fallback
    (`parser_read.read_with_gemini`) from the fallback samples in `store`. A query the bank
    lacks, under the sampling of the client the app passes, appends its miss to `misses`
    and fails as a failed Gemini call does."""
    from dfo_apis.search.runtime.clients.llm import LLM, with_model
    from dfo_apis.search.runtime.clients.parser_contract import fallback_message
    from dfo_apis.search.runtime.clients.parser_fallback import read_with_gemini
    from dfo_apis.search.runtime.config import settings
    from dfo_apis.search.runtime.errors import LLMInfraError
    from search.engine.entry import parser_read
    from search.eval.bank_model import fallback_key

    samples = {
        key: line["value"] for key, line in load(store).items() if line["stage"] == "fallback"
    }
    lock = Lock()

    class Banked(LLM):
        """Answers the one call it is made for with its banked sample."""

        def __init__(self, sample: list[Any], *, model: str) -> None:
            super().__init__(model=model)
            self.sample = sample

        @override
        async def _fetch_text(self, *, prompt: str, config: Any) -> tuple[str, dict | None]:
            return self.sample[0], self.sample[1]

    async def read(query: str, *, year: int, llm: SupportsLLM) -> FallbackRead:
        model = settings().parser_fallback_model
        reader = with_model(llm, model)
        if not isinstance(reader, LLM):
            raise LLMInfraError("the fallback replay reads an engine LLM's sampling")
        key = fallback_key(
            message=fallback_message(query, year=year), sampling=reader.sampling_identity()
        )
        saved = samples.get(key)
        if saved is None:
            miss = {"stage": "fallback", "query": query, "year": year, "model": model}
            _append(misses, lock, miss)
            raise LLMInfraError("the fallback's reading is not in the reader bank")
        return await read_with_gemini(query, year=year, llm=Banked(saved, model=model))

    print(f"replaying {len(samples)} fallback samples", flush=True)
    return patch.object(parser_read, "read_with_gemini", read)


def replay_app() -> FastAPI:
    """The apis app (`dfo_apis.app.create_app`) with the parser fallback replayed from the
    bank at ``READER_BANK_STORE`` for the life of the process, appending misses to
    ``READER_BANK_MISSES`` (`fallback_reads`). For ``uvicorn --factory``."""
    from dfo_apis.app import create_app

    store, misses = Path(os.environ[STORE_ENV]), Path(os.environ[MISSES_ENV])
    fallback_reads(store, misses=misses).__enter__()
    return create_app()


def _check(store: Path, *, queries: list[str], year: int) -> list[str]:
    if not store.exists():
        return [f"no reader bank at {store}"]
    return coverage_gaps(load(store), queries=queries, year=year)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, default=DEFAULT_STORE)
    commands = parser.add_subparsers(dest="command", required=True)
    recording = commands.add_parser("record", help="fill the bank's misses from live readers")
    recording.add_argument("--stage", action="append", choices=STAGES, default=[])
    recording.add_argument("--case-id", action="append", default=[])
    commands.add_parser("queries", help="print the eligible raw_text queries")
    checking = commands.add_parser("coverage", help="exit 1 when the bank lacks a reading")
    replaying = commands.add_parser("serve", help="answer /parse from the bank")
    replaying.add_argument("--port", type=int, required=True)
    replaying.add_argument("--misses", type=Path, required=True)
    replaying.add_argument("--reads", type=Path, help="record hashed parser reads for validation")
    replaying.add_argument(
        "--allow-gaps", action="store_true", help="serve even when the bank lacks readings"
    )
    for command in (recording, checking, replaying):
        command.add_argument("--year", type=int, default=datetime.now(UTC).year)
    for command in (checking, replaying):
        command.add_argument("--queries", type=Path, help="the queries to check, from `queries`")
    args = parser.parse_args()

    if args.command == "queries":
        for query in raw_text_queries():
            print(json.dumps(query, ensure_ascii=False))
        return
    with bound_served_release(get_release_service()):
        _run(args)


def _run(args: argparse.Namespace) -> None:
    """The `record`, `coverage` or `serve` command `args` names, under the bound release."""
    if args.command in {"coverage", "serve"}:
        queries = read_queries(args.queries) if args.queries else raw_text_queries()
        gaps = _check(args.store, queries=queries, year=args.year)
        if gaps and not (args.command == "serve" and args.allow_gaps):
            print(report_gaps(gaps, store=args.store, year=args.year), file=sys.stderr)
            sys.exit(1)
        if gaps:
            print(f"serving with {len(gaps)} gaps (--allow-gaps)", file=sys.stderr)
        if args.command == "coverage":
            print(f"{args.store} covers {len(queries)} queries for {args.year}")
            return
        with replay_server(
            args.store, port=args.port, misses=args.misses, reads=args.reads
        ) as server:
            server.serve_forever()
        return
    queries = raw_text_queries(args.case_id)
    failures = asyncio.run(
        record(args.store, queries=queries, year=args.year, stages=args.stage or STAGES)
    )
    for failure in failures:
        print(failure, file=sys.stderr)
    print(f"{len(queries)} queries, {len(failures)} readings not recorded")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
