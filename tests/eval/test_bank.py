"""The credential-free replay must reject gaps even on fail-open paths."""

import asyncio
import gzip
import json
from datetime import date
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from dfo_apis.search.reading.model_reads.extract import (
    EXTRACT_VERSION,
    Extraction,
    _extraction_system,
)
from dfo_apis.search.reading.model_reads.quantity_read import (
    _QUANTITY_SYSTEM_PROMPT,
    QuantityOutput,
)
from dfo_apis.search.runtime.clients import spend
from dfo_apis.search.runtime.clients.llm import LLM
from search.eval.bank import Bank, BankError, data_reads, neutral, read_key
from search.eval.bank_cli import JOINED_READS, fixed_day, offline, staged_inputs
from search.eval.bank_model import BankModel, model_key, stage_versions


def test_prompt_and_schema_versions_match_reviewed_stages() -> None:
    lock = Path(__file__).resolve().parents[2] / "baselines/eval-stages.json"
    assert stage_versions() == json.loads(lock.read_text()), (
        "Re-record the bank after changing a stage"
    )
    assert stage_versions()["extract"] == EXTRACT_VERSION


def test_year_normalisation_preserves_the_query_and_seed() -> None:
    def key(year: int, prompt: str = "2025", seed: int = 1) -> str:
        return model_key(
            system=_extraction_system(year),
            prompt=prompt,
            schema=Extraction,
            sampling={"seed": seed},
        )

    assert key(2025) == key(2027)
    assert key(2025) != key(2025, "2027")
    assert key(2025) != key(2025, seed=2)


def test_model_raw_sample_is_parsed_again_on_replay(tmp_path: Path) -> None:
    def read(bank: Bank) -> tuple[QuantityOutput, dict | None]:
        # The test calls the model client directly, so it is the entry that states the scope.
        with spend.unmetered():
            return asyncio.run(
                BankModel(bank).generate_structured(
                    system=_QUANTITY_SYSTEM_PROMPT, prompt="amount", schema=QuantityOutput
                )
            )

    path = tmp_path / "reads.gz"
    recording = Bank(path, recording=True)
    with patch.object(LLM, "_fetch_text", return_value=("{}", {"input_tokens": 4})) as fetch:
        sample = read(recording)
        recording.save()
        assert read(Bank(path, recording=False)) == sample
        fetch.assert_awaited_once()


def test_upstream_key_sorts_nested_lists_without_losing_items() -> None:
    def key(items: list[str]) -> str:
        return read_key(
            httpx.Request("POST", "https://example.invalid", json={"body": [{"items": items}]})
        )

    assert key(["b", "a"]) == key(["a", "b"])
    assert key(["b", "a"]) != key(["b", "b", "a"])


def test_streamed_data_replay_and_sticky_miss(tmp_path: Path) -> None:
    path = tmp_path / "bank.gz"
    bank = Bank(path, recording=True)
    headers = {"set-cookie": "secret", "content-type": "text/csv"}
    with (
        patch.object(
            httpx.HTTPTransport,
            "handle_request",
            return_value=httpx.Response(200, headers=headers, content=b"1,2"),
        ) as fetch,
        data_reads(bank),
    ):
        assert (
            httpx.get("https://example.invalid/data", headers={"authorization": "secret"}).content
            == b"1,2"
        )
        fetch.assert_called_once()
    bank.save()
    assert b"secret" not in gzip.decompress(path.read_bytes())
    replay = Bank(path, recording=False)
    with offline(replay), data_reads(replay), httpx.Client() as client:
        with client.stream("GET", "https://example.invalid/data") as response:
            assert response.headers["content-type"] == "text/csv"
            assert list(response.iter_bytes()) == [b"1,2"]
        with pytest.raises(BankError, match="bank miss"):
            client.get("https://example.invalid/missing")
    with pytest.raises(BankError, match="bank miss"):
        replay.check()


def test_clock_is_pinned_across_domains() -> None:
    from dfo_apis.search.runtime import durable_memo
    from dfo_data_tools.materialise.vocabulary.window import current_year
    from search.engine import core

    day = date(2035, 5, 6)
    with fixed_day(day):
        assert core.datetime.now().date() == durable_memo.today() == day
        assert current_year() == day.year


def test_neutral_answer_retains_part_order_and_meaning() -> None:
    assert neutral({"trace_id": "id", "parts": [{"timing_ms": 5, "status": "ok"}, {"id": 2}]}) == {
        "parts": [{"status": "ok"}, {"id": 2}]
    }


def test_staged_inputs_include_the_dfo_layer(tmp_path: Path) -> None:
    for folder in ("graph-release-head", "origin-catalogue"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "data").write_text("a")
    files = staged_inputs(tmp_path)
    (tmp_path / "graph-release-head" / "data").write_text("b")
    assert staged_inputs(tmp_path) != files


def test_app_round_trip_without_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, search_settings
) -> None:
    """An existing corpus request through Search's route and actual model parser, under
    the bank's joined read budgets (`JOINED_READS`), so a slow read on a loaded runner
    records the read the replay serves."""
    from contextlib import nullcontext
    from unittest.mock import AsyncMock, Mock

    from dfo_data_tools.indexes.skills_index.shared import SharedSkillsIndex
    from dfo_data_tools.indexes.skills_index.types import SkillsIndex
    from search.eval.bank_cli import run_cases
    from search.eval.cases import load_cases
    from tests.apis.search.support._fake_sdmx import FakeSdmxClient
    from tests.apis.search.support._search_app import search_app
    from tests.fixtures import FakeGraph, FakeLLM, make_resolver

    case = next(case for case in load_cases() if case.id == "std-01")
    fake = FakeLLM()

    async def sample(self, *, config, prompt):
        result, usage = await fake.generate_structured(
            system=config.system_instruction, prompt=prompt, schema=config.response_schema
        )
        return result.model_dump_json(), usage

    def app(*, llm, generation, rate_cache, deps_cell=None):
        graph = FakeGraph()
        skills = Mock(spec=SharedSkillsIndex)
        skills.index = SkillsIndex(
            skills={}, node_to_skills={}, issues=(), may_omit_published_skills=False
        )
        skills.ready = AsyncMock(return_value=skills.index)
        application = search_app(
            graph=graph,
            resolver=make_resolver(graph),
            sdmx=FakeSdmxClient(),
            llm=llm,
            skills_index=skills,
            rate_cache=rate_cache,
            generation=generation,
        )
        application.router.lifespan_context = lambda _: nullcontext()
        return application

    search_settings(**JOINED_READS)
    monkeypatch.setattr("search.eval.cases.load_cases", lambda: [case])
    monkeypatch.setattr("search.engine.app.create_app", app)
    bank = Bank(tmp_path / "reads.gz", recording=True)
    with patch.object(LLM, "_fetch_text", sample):
        expected = asyncio.run(run_cases(bank))
    assert expected[case.id]["status"] == 200
    bank.save()
    replay = Bank(bank.path, recording=False)
    with offline(replay):
        assert asyncio.run(run_cases(replay)) == expected


def test_sdmx_filter_order_does_not_change_the_key() -> None:
    def key(variables: str) -> str:
        return read_key(
            httpx.Request(
                "GET", "https://example.invalid/data", params={"c[variableMeasured]": variables}
            )
        )

    assert key("b,a") == key("a,b")
    assert key("b,a") != key("a,c")


def test_rebuilt_inputs_must_match_the_recording(tmp_path: Path) -> None:
    bank = Bank(tmp_path / "bank.gz", recording=True)
    bank.snapshot("skills", {"labels": ("aid", "debt")})
    bank.save()
    replay = Bank(bank.path, recording=False)
    replay.snapshot("skills", {"labels": ("aid", "debt")})
    with pytest.raises(BankError, match="derived input changed"):
        replay.snapshot("skills", {"labels": ("aid",)})


def test_concurrent_reads_share_one_fetch(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier, Event

    bank = Bank(tmp_path / "bank.gz", recording=True)
    ready = Barrier(4)
    release = Event()
    calls = []

    def fetch():
        calls.append(1)
        assert release.wait(5)
        return httpx.Response(200, content=b"ok")

    def worker():
        ready.wait(timeout=5)
        return bank.upstream(httpx.Request("GET", "https://example.invalid/data"), fetch).read()

    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(worker) for _ in range(3)]
        ready.wait(timeout=5)
        release.set()
        assert [f.result() for f in futures] == [b"ok"] * 3
    assert len(calls) == 1


def test_concurrent_samples_share_a_call_and_waiter_cancellation_is_local(tmp_path: Path) -> None:
    async def exercise() -> None:
        bank = Bank(tmp_path / "bank.gz", recording=True)
        started = asyncio.Event()
        finish = asyncio.Event()
        calls = []

        async def sample():
            calls.append(1)
            started.set()
            await finish.wait()
            return "answer"

        first = asyncio.create_task(bank.sample("key", sample))
        await started.wait()
        cancelled = asyncio.create_task(bank.sample("key", sample))
        other = asyncio.create_task(bank.sample("key", sample))
        await asyncio.sleep(0)
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        finish.set()
        assert await first == await other == "answer"
        assert len(calls) == 1

    asyncio.run(exercise())


def test_recording_limits_posts(tmp_path: Path) -> None:
    from search.eval.bank_cli import post_cases

    async def exercise():
        active = peak = 0

        async def respond(request):
            nonlocal active, peak
            active += 1
            peak = max(active, peak)
            await asyncio.sleep(0)
            active -= 1
            return httpx.Response(200, json=json.loads(request.content))

        requests = {str(i): {"id": i} for i in range(9)}
        bank = Bank(tmp_path / "bank.gz", recording=True)
        async with httpx.AsyncClient(
            base_url="http://eval", transport=httpx.MockTransport(respond)
        ) as client:
            answers = await post_cases(bank, client, requests, concurrency=2)
            assert peak == 2
            assert {key: item["answer"] for key, item in answers.items()} == requests
            with pytest.raises(BankError, match="concurrency"):
                await post_cases(bank, client, requests, concurrency=0)

    asyncio.run(exercise())


def test_pilot_replay_requires_opt_in_and_matching_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    from search.eval import bank_cli

    for folder in ("graph-release-head", "origin-catalogue"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "data").write_text("test")
    groups = []

    async def run_cases(bank, *, requests, concurrency):
        groups.append((bank.recording, list(requests), concurrency))
        return {key: {"answer": {}, "status": 200, "degraded": False} for key in requests}

    monkeypatch.setattr(bank_cli, "run_cases", run_cases)
    with patch.dict(os.environ, SEARCH_GRAPH_BASE="https://graph.invalid"):
        bank_cli.run(tmp_path, recording=True, case_ids=("std-01",), concurrency=2)
    with patch.dict(os.environ, clear=True):
        with pytest.raises(BankError, match="scope mismatch"):
            bank_cli.run(tmp_path, recording=False)
        bank_cli.run(tmp_path, recording=False, pilot=True)
        path = tmp_path / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["scope"] = "full"
        path.write_text(json.dumps(manifest))
        with pytest.raises(BankError, match="eligible corpus"):
            bank_cli.run(tmp_path, recording=False)
    assert groups == [(True, ["std-01"], 2), (False, ["std-01"], 2)]


def test_pilot_refuses_missing_and_duplicate_cases() -> None:
    from search.eval.bank_cli import case_requests

    with pytest.raises(BankError, match="unknown or ineligible"):
        case_requests(("nonexistent",))
    with pytest.raises(BankError, match="duplicate"):
        case_requests(("std-01", "std-01"))


def test_interrupted_recording_reuses_inputs_only_on_same_snapshot(tmp_path: Path) -> None:
    target = tmp_path / "reads.json.gz"
    bank = Bank(target, recording=True)
    bank.resume_recording({"release": "one"})
    bank.remember("model-key", ["reply", None])
    resumed = Bank(target, recording=True)
    resumed.resume_recording({"release": "one"})
    assert resumed.lookup("model-key") == ["reply", None]
    with pytest.raises(BankError, match="inputs changed"):
        Bank(target, recording=True).resume_recording({"release": "two"})
    assert not target.exists()


def test_top_up_records_only_missing_reads_and_keeps_every_recording(tmp_path: Path) -> None:
    path = tmp_path / "reads.json.gz"
    bank = Bank(path, recording=True)
    bank.remember("model-key", ["recorded", None])
    with (
        patch.object(
            httpx.HTTPTransport,
            "handle_request",
            return_value=httpx.Response(200, content=b"recorded"),
        ),
        data_reads(bank),
    ):
        httpx.get("https://example.invalid/held")
    bank.save()
    before = json.loads(gzip.decompress(path.read_bytes()))

    top_up = Bank(path, recording=True, top_up=True)
    with (
        patch.object(
            httpx.HTTPTransport,
            "handle_request",
            return_value=httpx.Response(200, content=b"live"),
        ) as fetch,
        data_reads(top_up),
    ):
        assert httpx.get("https://example.invalid/held").content == b"recorded"
        fetch.assert_not_called()
        assert httpx.get("https://example.invalid/missing").content == b"live"
        fetch.assert_called_once()
    assert asyncio.run(top_up.sample("model-key", _never)) == ["recorded", None]
    assert top_up.remember("model-key", ["overwrite", None]) == ["recorded", None]
    top_up.save()

    after = json.loads(gzip.decompress(path.read_bytes()))
    assert top_up.added == sorted(after.keys() - before.keys())
    assert len(top_up.added) == 1
    assert {key: after[key] for key in before} == before
    replay = Bank(path, recording=False)
    with offline(replay), data_reads(replay):
        assert httpx.get("https://example.invalid/missing").content == b"live"


async def _never() -> object:
    raise AssertionError("a recorded sample is fetched again")
