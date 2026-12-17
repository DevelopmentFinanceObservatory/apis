"""The committed bank of raw_text readings: record it, and replay the parser from it.

``corpus/readers.jsonl`` holds one line per recorded reading of an eligible raw_text case's
query: the parser service's `/parse` reply (stage ``parser``) and the Gemini fallback's raw
sample (stage ``fallback``). Each line is ``{"key", "stage", "reader", "query", "year",
"value"}``, keyed as `bank_model.parser_key` and `bank_model.fallback_key` key the stage,
so a new parser model id, fallback prompt, fallback model or year is a miss. Lines are
sorted by key, so a recording's diff lists what it added.

``python -m search.eval.reader_bank record`` fills the misses of the year (``--year``,
default the current one): the parser stage from the service at
``SEARCH_PARSER_SERVICE_URL``, refusing a reply from a model other than
``SEARCH_PARSER_SERVICE_MODEL``, and the fallback stage from Gemini. ``--stage`` keeps to
one stage and ``--case-id`` to some cases. A 422 is recorded, since the app answers it
through the fallback. Any other failure records nothing for that query and exits 1 after
writing what did record.

``python -m search.eval.reader_bank serve --port N --misses PATH`` answers ``POST /parse``
from the bank, with no parser service and no network, for the configured parser model, and
``GET /health`` as the service does. A miss answers 503 and appends ``{"query", "year",
"model"}`` to ``PATH``, so the caller can fail loudly once the run ends (eval-gate.yml).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Collection, Iterable
from contextlib import suppress
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from typing import Any, Literal, override

from search.eval.bank import Bank, BankError, canonical
from search.eval.cases import DEFAULT_CORPUS_DIR

type Stage = Literal["parser", "fallback"]

STAGES: tuple[Stage, ...] = ("parser", "fallback")
DEFAULT_STORE = DEFAULT_CORPUS_DIR / "readers.jsonl"

# Readings in flight while recording.
_RECORD_CONCURRENCY = 4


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


async def record(
    store: Path, *, queries: list[str], year: int, stages: Collection[Stage] = STAGES
) -> list[str]:
    """Record every reading of `queries` in `year` that `store` lacks, and write `store`.

    Returns:
        One line per query whose reading could not be recorded, empty when all were.
    """
    from dfo_apis.search.runtime.clients.llm import with_model
    from dfo_apis.search.runtime.clients.parser_contract import fallback_message
    from dfo_apis.search.runtime.clients.parser_fallback import fallback_reader, read_with_gemini
    from dfo_apis.search.runtime.config import settings
    from dfo_apis.search.runtime.errors import LLMInfraError
    from search.eval.bank_model import BankModel, fallback_key, fetch_parser_reply, parser_key

    lines = load(store)
    bank = Bank(store, recording=True)
    for key, line in lines.items():
        bank.remember(key, line["value"])
    config = settings()
    llm = BankModel(bank)
    reader_llm = with_model(llm, config.parser_fallback_model)
    assert isinstance(reader_llm, BankModel)
    slots = asyncio.Semaphore(_RECORD_CONCURRENCY)
    failures: list[str] = []

    def keep(key: str, stage: Stage, reader: str, query: str, value: object) -> None:
        line = {"key": key, "stage": stage, "reader": reader, "query": query, "year": year}
        lines[key] = {**line, "value": value}

    async def parser(query: str) -> None:
        model = config.parser_service_model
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
        message = fallback_message(query, year=year)
        key = fallback_key(message=message, sampling=reader_llm.sampling_identity())
        if key in lines:
            return
        # The bank keeps the sample before validation, so a refused answer is recorded
        # as the app would replay it. A failed call keeps nothing.
        async with slots:
            with suppress(LLMInfraError):
                await read_with_gemini(query, year=year, llm=llm)
        value = bank.lookup(key)
        if value is None:
            failures.append(f"fallback {query!r}: Gemini returned no sample")
            return
        keep(key, "fallback", fallback_reader(config.parser_fallback_model), query, value)

    try:
        async with asyncio.TaskGroup() as group:
            for query in queries:
                if "parser" in stages:
                    group.create_task(parser(query))
                if "fallback" in stages:
                    group.create_task(fallback(query))
    finally:
        write(store, lines.values())
    return failures


def replay_server(store: Path, *, port: int, misses: Path) -> ThreadingHTTPServer:
    """A server bound to `port` on the loopback (0 picks a free one) that answers the
    parser service's `/parse` and `/health` from `store`, appending each miss to `misses`.
    The caller runs and closes it."""
    from dfo_apis.search.runtime.clients.parser_service import PARSE_PATH
    from dfo_apis.search.runtime.config import settings
    from search.eval.bank_model import parser_key

    model = settings().parser_service_model
    replies = {key: line["value"] for key, line in load(store).items() if line["stage"] == "parser"}
    lock = Lock()

    class Replay(BaseHTTPRequestHandler):
        def _send(self, status: int, body: dict[str, object]) -> None:
            payload = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self) -> None:
            if self.path != "/health":
                self._send(404, {"detail": "not found"})
                return
            self._send(200, {"status": "ok", "model": model})

        def do_POST(self) -> None:
            if self.path != PARSE_PATH:
                self._send(404, {"detail": "not found"})
                return
            request = json.loads(self.rfile.read(int(self.headers["content-length"])))
            query, year = request["query"], request["year"]
            saved = replies.get(parser_key(model=model, query=query, year=year))
            if saved is None:
                with lock, misses.open("a", encoding="utf-8") as stream:
                    stream.write(canonical({"query": query, "year": year, "model": model}) + "\n")
                self._send(503, {"detail": "not in the reader bank"})
                return
            if saved["status"] == 422:
                self._send(422, {"detail": "unparsable"})
                return
            body = {key: saved[key] for key in ("parsed", "route", "model")}
            self._send(200, {**body, "ms": {"total": 0.0}})

        @override
        def log_message(self, format: str, *args: Any) -> None:
            """Keep the replay quiet. The app logs each read."""

    server = ThreadingHTTPServer(("127.0.0.1", port), Replay)
    print(f"replaying {len(replies)} parser replies for {model} on :{port}", flush=True)
    return server


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, default=DEFAULT_STORE)
    commands = parser.add_subparsers(dest="command", required=True)
    recording = commands.add_parser("record", help="fill the bank's misses from live readers")
    recording.add_argument("--stage", action="append", choices=STAGES, default=[])
    recording.add_argument("--case-id", action="append", default=[])
    recording.add_argument("--year", type=int, default=datetime.now(UTC).year)
    replaying = commands.add_parser("serve", help="answer /parse from the bank")
    replaying.add_argument("--port", type=int, required=True)
    replaying.add_argument("--misses", type=Path, required=True)
    args = parser.parse_args()

    if args.command == "serve":
        with replay_server(args.store, port=args.port, misses=args.misses) as server:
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
