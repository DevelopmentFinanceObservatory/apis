"""The parser and fallback stages record once and replay without the network, and a reading
the bank lacks fails loudly, in the bank and in the gate's parser replay."""

from __future__ import annotations

import asyncio
import contextvars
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
from dfo_apis.search.runtime.clients.parser_contract import Target
from dfo_apis.search.runtime.clients.parser_fallback import FALLBACK_DIGEST, read_with_gemini
from dfo_apis.search.runtime.clients.spend import unmetered
from dfo_apis.search.runtime.errors import LLMInfraError
from search.engine.entry import parser_read
from search.eval.bank import Bank, BankError
from search.eval.bank_cli import offline
from search.eval.bank_model import BankModel, fetch_parser_reply, parser_reads
from search.eval.reader_bank import fallback_reads, load, main, record, replay_server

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
    with unmetered():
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
                f"gemini-fallback-test@{FALLBACK_DIGEST}",
            )
        )
        fetch.assert_awaited_once()
    (key,) = replay._reads  # the one recorded key
    assert key.startswith(f"fallback-gemini-fallback-test@{FALLBACK_DIGEST}-")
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
        {"stage": "parser", "query": "broken", "year": 2026, "model": MODEL}
    ]


def test_parser_counter_records_both_hits_and_misses(replay: tuple[Path, Path, int]) -> None:
    _, _, port = replay

    def count():
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            connection.request("GET", "/eval/reads")
            response = connection.getresponse()
            assert response.status == 200
            return json.loads(response.read())["count"]
        finally:
            connection.close()

    assert count() == 0
    assert _post(port, QUERY).status_code == 200
    assert _post(port, "broken").status_code == 503
    assert count() == 2


def test_head_instrumentation_counts_the_actual_revision_parser(replay, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from scripts import eval_reader_control
    from scripts.eval_reader_server import instrument

    store, _, _ = replay
    server = replay_server(store, port=0, misses=tmp_path / "instrumented-misses")
    instrument(server)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    try:
        monkeypatch.setattr(
            eval_reader_control,
            "datetime",
            SimpleNamespace(now=lambda _: SimpleNamespace(year=2026)),
        )
        eval_reader_control.control(store, port)
        assert _post(port, QUERY).status_code == 200
        assert _post(port, "broken").status_code == 503
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        connection.request("GET", "/eval/reads")
        response = connection.getresponse()
        assert response.status == 200 and json.loads(response.read())["count"] == 3
        connection.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_native_runner_observes_the_real_replay_server(replay: tuple[Path, Path, int]) -> None:
    from search.eval.runner import run_v2_cases
    from tests.eval.test_runner import _case

    _, _, port = replay
    calls = 0

    async def serve(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            assert _post(port, QUERY).status_code == 200
        return httpx.Response(200, json={"status": "definite", "parts": []})

    async def run():
        async def observe(request: httpx.Request) -> httpx.Response:
            connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            try:
                connection.request("GET", request.url.path)
                response = connection.getresponse()
                return httpx.Response(response.status, content=response.read())
            finally:
                connection.close()

        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(serve)) as client,
            httpx.AsyncClient(transport=httpx.MockTransport(observe)) as observer,
        ):
            return await run_v2_cases(
                [_case("one"), _case("two")],
                url="http://app",
                samples=1,
                concurrency=2,
                client=client,
                observer_url=f"http://127.0.0.1:{port}",
                observer_client=observer,
            )

    runs = asyncio.run(run())
    assert sorted(run.samples[0].parser_calls for run in runs.values()) == [0, 1]


def test_v2_eval_guide_proof_requires_a_complete_loaded_index():
    from dataclasses import dataclass
    from types import SimpleNamespace

    from fastapi import FastAPI

    from scripts.eval_v2_app import install_guide_proof
    from search.engine.deps import SEARCH_DEPS_SLOT

    @dataclass
    class Index:
        failed_reads: int
        may_omit_published_skills: bool = False

    class IndexService:
        index = Index(failed_reads=0)

        async def ready(self, *, timeout_s):
            return self.index

    service = IndexService()
    app = FastAPI()
    SEARCH_DEPS_SLOT.set(app, SimpleNamespace(skills_index=service))
    install_guide_proof(app)

    async def run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://eval"
        ) as client:
            good = await client.get("/internal/eval/guide-index")
            service.index = Index(failed_reads=1)
            bad = await client.get("/internal/eval/guide-index")
            service.index = Index(failed_reads=0, may_omit_published_skills=True)
            incomplete = await client.get("/internal/eval/guide-index")
            return good, bad, incomplete

    good, bad, incomplete = asyncio.run(run())
    assert good.status_code == 200 and good.json()["complete"] is True
    assert len(good.json()["digest"]) == 64
    assert bad.status_code == 503
    assert incomplete.status_code == 503


def test_parser_usage_records_success_and_miss_without_the_question(replay, tmp_path):
    store, _, _ = replay
    reads = tmp_path / "reads.jsonl"
    server = replay_server(store, port=0, misses=tmp_path / "other-misses", reads=reads)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        assert _post(port, QUERY).status_code == 200
        assert _post(port, "broken").status_code == 503
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    text = reads.read_text()
    assert QUERY not in text and "broken" not in text
    rows = [json.loads(line) for line in text.splitlines()]
    assert len(rows) == 2
    assert [row["hit"] for row in rows] == [True, False]
    assert all(row["stage"] == "parser" and len(row["key"]) == 64 for row in rows)


# A part with no measure is a target the contract refuses, so the app reads its query
# through the fallback.
REFUSED = {"status": 200, "model": MODEL, "route": "fast", "target": {**TARGET, "parts": [{}]}}
# A reading that names a country the query does not, which the entity guard sends to the
# fallback.
SWAPPED = {
    "status": 200,
    "model": MODEL,
    "route": "fast",
    "target": {**TARGET, "entities": [{"text": "Canada", "role": "destination"}]},
}


def _bank(store: Path, replies: dict[str, dict]) -> AsyncMock:
    """Record `replies` by query into `store`, and a fallback sample for each query they
    send to the fallback. Returns the Gemini call."""

    async def fetch(query: str, *, year: int, model: str) -> dict:
        return replies[query]

    sample = (json.dumps(TARGET), {"input_tokens": 4})
    with (
        patch("search.eval.bank_model.fetch_parser_reply", fetch),
        patch.object(LLM, "_fetch_text", AsyncMock(return_value=sample)) as gemini,
    ):
        assert asyncio.run(record(store, queries=list(replies), year=2026)) == []
    return gemini


@pytest.mark.parametrize(
    ("reply", "stages"),
    [
        (REPLY, ["parser"]),
        ({"status": 422}, ["parser", "fallback"]),
        (REFUSED, ["parser", "fallback"]),
        (SWAPPED, ["parser", "fallback"]),
    ],
    ids=["read", "unparsable", "refused", "swapped-country"],
)
def test_recording_samples_the_fallback_only_where_the_app_falls_back(
    tmp_path: Path, reply: dict, stages: list[str]
) -> None:
    store = tmp_path / "readers.jsonl"
    gemini = _bank(store, {QUERY: reply})
    assert sorted(line["stage"] for line in load(store).values()) == sorted(stages)
    assert gemini.await_count == stages.count("fallback")


def _serve(store: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *extra: str) -> None:
    queries = tmp_path / "queries.jsonl"
    queries.write_text(json.dumps(QUERY) + "\n")
    argv = ["reader_bank", "--store", str(store), "serve", "--port", "0", "--year", "2026"]
    argv += ["--misses", str(tmp_path / "misses.jsonl"), "--queries", str(queries), *extra]
    monkeypatch.setattr("sys.argv", argv)
    main()


@pytest.mark.parametrize(
    "bank",
    ["missing", "no-parser-reply", "no-fallback-sample"],
)
def test_the_gate_replay_refuses_to_start_on_a_gap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, bank: str
) -> None:
    store = tmp_path / "readers.jsonl"
    if bank != "missing":
        _bank(store, {QUERY: {"status": 422}, "aid to Mali": REPLY})
        lines = load(store)
        dropped = "parser" if bank == "no-parser-reply" else "fallback"
        store.write_text(
            "".join(json.dumps(line) + "\n" for line in lines.values() if line["stage"] != dropped)
        )
    with (
        patch("search.eval.reader_bank.replay_server") as server,
        pytest.raises(SystemExit) as exited,
    ):
        _serve(store, tmp_path, monkeypatch)
    assert exited.value.code == 1
    server.assert_not_called()
    assert "lacks 1 readings" in capsys.readouterr().err


def test_the_gate_replay_serves_a_covered_bank_or_an_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = tmp_path / "readers.jsonl"
    _bank(store, {QUERY: {"status": 422}})
    with patch("search.eval.reader_bank.replay_server") as server:
        _serve(store, tmp_path, monkeypatch)
        _serve(tmp_path / "absent.jsonl", tmp_path, monkeypatch, "--allow-gaps")
    assert server.call_count == 2


def test_coverage_judges_a_reply_under_a_release_it_binds_itself(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The command runs in a process that has no release bound, as an empty context here."""
    store, queries = tmp_path / "readers.jsonl", tmp_path / "queries.jsonl"
    _bank(store, {QUERY: REPLY})
    queries.write_text(json.dumps(QUERY) + "\n")
    argv = ["reader_bank", "--store", str(store), "coverage", "--year", "2026"]
    monkeypatch.setattr("sys.argv", [*argv, "--queries", str(queries)])
    contextvars.Context().run(main)


def test_the_app_fallback_replays_from_the_bank_and_records_a_miss(tmp_path: Path) -> None:
    store, misses = tmp_path / "readers.jsonl", tmp_path / "misses.jsonl"
    _bank(store, {QUERY: {"status": 422}})
    with (
        fallback_reads(store, misses=misses),
        patch.object(LLM, "_fetch_text", AsyncMock(side_effect=AssertionError("live"))),
    ):
        read = asyncio.run(parser_read.read_with_gemini(QUERY, year=2026, llm=LLM()))
        assert read.target == Target.model_validate(TARGET)
        with pytest.raises(LLMInfraError, match="not in the reader bank"):
            asyncio.run(parser_read.read_with_gemini(QUERY, year=2027, llm=LLM()))
    assert parser_read.read_with_gemini is read_with_gemini
    assert [json.loads(line) for line in misses.read_text().splitlines()] == [
        {"stage": "fallback", "query": QUERY, "year": 2027, "model": "gemini-fallback-test"}
    ]


def test_v2_replay_factory_installs_the_fallback_on_the_v2_only_app(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from contextlib import contextmanager

    from fastapi import FastAPI

    from dfo_apis import app
    from search.eval import reader_bank

    calls = []
    sentinel = FastAPI()

    @contextmanager
    def fallback(store, *, misses):
        calls.append((store, misses))
        yield

    monkeypatch.setenv(reader_bank.STORE_ENV, str(tmp_path / "bank.jsonl"))
    monkeypatch.setenv(reader_bank.MISSES_ENV, str(tmp_path / "misses.jsonl"))
    monkeypatch.setattr(reader_bank, "fallback_reads", fallback)
    monkeypatch.setattr(app, "create_v2_app", lambda: sentinel)
    monkeypatch.setattr(app, "create_app", lambda **kwargs: pytest.fail("v1 factory called"))
    from dfo_apis.stores.specs.runtime import opens_new_definitions
    from scripts.eval_v2_app import replay_v2_app

    for group in ("SERVICE", "DATASETS", "SEARCH"):
        monkeypatch.setenv(f"DFO_V2_MOUNT_{group}", "true")
    monkeypatch.setenv("DFO_V2_IDENTITY", "true")
    opens_new_definitions.cache_clear()
    try:
        assert replay_v2_app() is sentinel
    finally:
        opens_new_definitions.cache_clear()
    assert calls == [(tmp_path / "bank.jsonl", tmp_path / "misses.jsonl")]
