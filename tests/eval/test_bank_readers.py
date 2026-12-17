"""The parser and fallback stages record once and replay without the network, and a reading
the bank lacks fails loudly, in the bank and in the gate's parser replay."""

from __future__ import annotations

import asyncio
import http.client
import json
import threading
from collections.abc import Iterator
from contextlib import suppress
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from dfo_apis.search.runtime import config
from dfo_apis.search.runtime.clients import parser_service
from dfo_apis.search.runtime.clients.llm import LLM
from dfo_apis.search.runtime.clients.parser_contract import PROMPT_DIGEST, Target
from dfo_apis.search.runtime.clients.parser_fallback import read_with_gemini
from search.eval.bank import Bank, BankError
from search.eval.bank_cli import offline
from search.eval.bank_model import BankModel, fetch_parser_reply, parser_reads
from search.eval.reader_bank import load, record, replay_server

MODEL = "parser-test"
QUERY = "aid to Chad in 2020"
TARGET = {
    "kind": "resolution",
    "parts": [{"measure": "aid"}],
    "entities": [{"text": "Chad", "role": "destination"}],
    "dates": [{"kind": "point", "start": "2020", "end": "2020"}],
}
REPLY = {"status": 200, "model": MODEL, "route": "fast", "target": TARGET}


def _settings(monkeypatch: pytest.MonkeyPatch, **update: object) -> None:
    base = {
        "parser_service_url": "http://parser.test",
        "parser_service_model": MODEL,
        "parser_fallback_model": "gemini-fallback-test",
    }
    settings = config.settings().model_copy(update=base | update)
    monkeypatch.setattr(config, "SETTINGS", settings)


@pytest.fixture(autouse=True)
def _parser(monkeypatch: pytest.MonkeyPatch) -> None:
    _settings(monkeypatch)


def _parse(bank: Bank, query: str = QUERY, year: int = 2026) -> parser_service.ParserReply:
    async def read() -> parser_service.ParserReply:
        with parser_reads(bank):
            return await parser_service.parse(query, year=year)

    return asyncio.run(read())


def _recorded(path: Path, value: dict) -> AsyncMock:
    recording = Bank(path, recording=True)
    with (
        patch("search.eval.bank_model.fetch_parser_reply", AsyncMock(return_value=value)) as fetch,
        suppress(parser_service.ParserUnavailable),
    ):
        _parse(recording)
    recording.save()
    return fetch


def test_a_parser_reply_replays_without_the_service(tmp_path: Path) -> None:
    path = tmp_path / "reads.gz"
    fetch = _recorded(path, REPLY)
    replay = Bank(path, recording=False)
    with offline(replay):
        reply = _parse(replay)
    assert (reply.target, reply.model, reply.route) == (
        Target.model_validate(TARGET),
        MODEL,
        "fast",
    )
    fetch.assert_awaited_once_with(QUERY, year=2026, model=MODEL)
    replay.check()


def test_an_unparsable_reply_replays_as_the_client_raises_it(tmp_path: Path) -> None:
    path = tmp_path / "reads.gz"
    _recorded(path, {"status": 422})
    with pytest.raises(parser_service.ParserUnavailable) as raised:
        _parse(Bank(path, recording=False))
    assert (raised.value.kind, raised.value.status) == ("unparsable", 422)


@pytest.mark.parametrize(
    ("query", "year", "model"),
    [("aid to Mali in 2020", 2026, MODEL), (QUERY, 2027, MODEL), (QUERY, 2026, "parser-next")],
    ids=["query", "year", "model"],
)
def test_a_parser_replay_miss_fails_loudly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, query: str, year: int, model: str
) -> None:
    path = tmp_path / "reads.gz"
    _recorded(path, REPLY)
    _settings(monkeypatch, parser_service_model=model)
    replay = Bank(path, recording=False)
    with pytest.raises(BankError, match="bank miss parser-"):
        _parse(replay, query, year)
    with pytest.raises(BankError, match="bank miss"):
        replay.check()


def _fallback(bank: Bank, year: int = 2026) -> tuple[Target, str]:
    read = asyncio.run(read_with_gemini(QUERY, year=year, llm=BankModel(bank)))
    return read.target, read.reader


def test_a_fallback_sample_replays_under_its_reader(tmp_path: Path) -> None:
    path = tmp_path / "reads.gz"
    recording = Bank(path, recording=True)
    sample = (json.dumps(TARGET), {"input_tokens": 4})
    with patch.object(LLM, "_fetch_text", AsyncMock(return_value=sample)) as fetch:
        recorded = _fallback(recording)
        recording.save()
        replay = Bank(path, recording=False)
        assert (
            _fallback(replay)
            == recorded
            == (
                Target.model_validate(TARGET),
                f"gemini-fallback-test@{PROMPT_DIGEST}",
            )
        )
        fetch.assert_awaited_once()
    (key,) = replay._reads  # the one recorded key
    assert key.startswith(f"fallback-gemini-fallback-test@{PROMPT_DIGEST}-")
    with pytest.raises(BankError, match="bank miss fallback-"):
        _fallback(replay, year=2027)
    with pytest.raises(BankError, match="bank miss fallback-"):
        replay.check()


@pytest.mark.parametrize(
    ("response", "outcome"),
    [
        (httpx.Response(200, json={**REPLY, "ms": {"total": 9.0}}), REPLY),
        (httpx.Response(422, json={"detail": "unparsable"}), {"status": 422}),
        (httpx.Response(200, json={**REPLY, "model": "parser-old"}), "serves 'parser-old'"),
        (httpx.Response(200, json={**REPLY, "target": None}), "has no target"),
        (httpx.Response(503), "HTTP 503"),
    ],
    ids=["reply", "unparsable", "other-model", "no-target", "unavailable"],
)
def test_recording_keeps_only_the_configured_models_replies(
    response: httpx.Response, outcome: dict | str
) -> None:
    with patch.object(httpx.AsyncClient, "post", AsyncMock(return_value=response)):
        if isinstance(outcome, str):
            with pytest.raises(BankError, match=outcome):
                asyncio.run(fetch_parser_reply(QUERY, year=2026, model=MODEL))
        else:
            assert asyncio.run(fetch_parser_reply(QUERY, year=2026, model=MODEL)) == outcome


@pytest.fixture
def replay(tmp_path: Path) -> Iterator[tuple[Path, Path, int]]:
    """The committed bank recorded for QUERY, with a query whose service failed left out,
    served on a free loopback port."""
    store, misses = tmp_path / "readers.jsonl", tmp_path / "misses.jsonl"

    async def fetch(query: str, *, year: int, model: str) -> dict:
        if query != QUERY:
            raise BankError("parser service HTTP 500")
        return REPLY

    with patch("search.eval.bank_model.fetch_parser_reply", fetch):
        failures = asyncio.run(
            record(store, queries=[QUERY, "broken"], year=2026, stages=("parser",))
        )
    assert len(failures) == 1 and "broken" in failures[0]
    server = replay_server(store, port=0, misses=misses)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield store, misses, server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()


def _post(port: int, query: str) -> httpx.Response:
    """POST /parse to the replay on the loopback, outside the suite's httpx guard, and
    hand back what the parser client would read."""
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        body = json.dumps({"query": query, "year": 2026})
        connection.request("POST", "/parse", body, {"content-type": "application/json"})
        response = connection.getresponse()
        return httpx.Response(response.status, content=response.read())
    finally:
        connection.close()


def test_the_gate_replay_serves_the_recorded_reply(replay: tuple[Path, Path, int]) -> None:
    store, misses, port = replay
    (line,) = load(store).values()
    assert (line["stage"], line["reader"], line["query"], line["year"]) == (
        "parser",
        MODEL,
        QUERY,
        2026,
    )
    reply = parser_service._reply(_post(port, QUERY))
    assert (reply.target, reply.model, reply.route) == (
        Target.model_validate(TARGET),
        MODEL,
        "fast",
    )
    assert not misses.exists()


def test_the_gate_replay_records_a_miss(replay: tuple[Path, Path, int]) -> None:
    _, misses, port = replay
    assert _post(port, "broken").status_code == 503
    assert [json.loads(line) for line in misses.read_text().splitlines()] == [
        {"query": "broken", "year": 2026, "model": MODEL}
    ]
