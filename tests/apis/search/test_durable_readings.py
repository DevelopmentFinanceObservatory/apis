"""Both reads pass through the real agreement judges before reaching shared storage."""

import asyncio
import time
from types import SimpleNamespace

import pytest

from dfo_apis.search.reading.model_reads.exclusion_read import ExclusionRead
from dfo_apis.search.reading.model_reads.extract import ExtractedDate, Extraction, extract
from dfo_apis.search.runtime import durable_memo
from dfo_apis.search.runtime.clients import llm, llm_clients
from search.engine.entry.raw_text import _read_and_extract

# Exercise both real agreement judges. The suite otherwise bypasses exclusion reads.
pytestmark = pytest.mark.reads_exclusions


class _Rows:
    def __init__(self) -> None:
        self.rows: dict[str, bytes] = {}

        self.versions = {}

    async def observe(self, versions, *, expected):
        self.versions.update(versions)
        return True

    async def candidates(self, keys, *, models=()):
        return [self.rows[k] for k in keys if k in self.rows], 1, self.versions.copy()

    async def put(
        self,
        key: str,
        payload: bytes,
        *,
        question,
        datasets,
        kind="answer",
        versions_hash="",
        generation=None,
        versions=None,
    ) -> None:
        assert kind == "extraction"
        assert versions_hash and versions_hash != key
        self.rows[key] = payload


class _Model:
    def __init__(self, *, dated: bool = False, disagree: bool = False) -> None:
        self.calls: list[str] = []
        self.dated = dated
        self.disagree = disagree
        self.version = "revision-1"

    async def generate_content(self, *, model, contents, config):
        await asyncio.sleep(0)
        schema = config.response_schema
        self.calls.append(schema.__name__)
        if schema is ExclusionRead:
            value = ExclusionRead(exclusions=[])
        else:
            assert schema is Extraction
            value = Extraction(
                kind="resolution",
                variables=["population" if self.disagree and config.seed == 2 else "GDP"],
                dates=[ExtractedDate(kind="latest")] if self.dated else [],
            )
        return SimpleNamespace(text=value.model_dump_json(), model_version=self.version)


def _install(monkeypatch, provider: _Model) -> None:
    client = SimpleNamespace(aio=SimpleNamespace(models=provider))
    monkeypatch.setattr(llm, "get_client", lambda: client)


async def _run(rows: _Rows, *, day: str, seed: int = 1):
    app = durable_memo.Memo(rows)
    request = durable_memo.MemoRequest(app, {}, "GDP", day)
    token = durable_memo.active_request.set(request)
    holder = llm.SecondSamples()
    try:
        result = await _read_and_extract(
            "GDP",
            llm=holder.bind(llm.LLM(model="alias", seed=seed)),
            deadline=time.monotonic() + 10,
        )
        agreed = await llm_clients.settle(result.agreed)
        await request.publish(None)
        assert request.versions == {"alias": "revision-1"}
        return agreed, result.extract_result.extraction
    finally:
        await holder.aclose()
        durable_memo.active_request.reset(token)


@pytest.mark.parametrize("dated", [True, False])
def test_shared_readings_survive_a_seed_change_and_only_dates_expire_at_midnight(
    monkeypatch, dated
):
    provider = _Model(dated=dated)
    _install(monkeypatch, provider)
    rows = _Rows()
    first = asyncio.run(_run(rows, day="2026-03-01"))
    assert first[0] is True and len(rows.rows) == 2
    assert asyncio.run(_run(rows, day="2026-03-01", seed=12)) == first
    assert len(provider.calls) == 4
    assert asyncio.run(_run(rows, day="2026-03-02")) == first
    assert len(provider.calls) == (8 if dated else 4)


def test_disagreement_saves_only_the_exclusion_read(monkeypatch):
    provider = _Model(disagree=True)
    _install(monkeypatch, provider)
    rows = _Rows()
    for _ in range(2):
        agreed, answer = asyncio.run(_run(rows, day="2026-03-01"))
        assert agreed is False and answer.variables == ["GDP"]
        assert len(rows.rows) == 1
    assert provider.calls.count("ExclusionRead") == 2
    assert provider.calls.count("Extraction") == 4


def test_local_model_memo_propagates_versions_and_separates_revisions(monkeypatch):
    provider = _Model()
    _install(monkeypatch, provider)
    local = llm.LLMMemo(max_bytes=100000, max_entry_bytes=10000, ttl_s=60)

    async def run(version: str) -> str:
        app = durable_memo.Memo(_Rows(), versions={"alias": version})
        request = durable_memo.MemoRequest(app, {}, "GDP", "2026-03-01")
        token = durable_memo.active_request.set(request)
        try:
            await extract("GDP", llm=llm.LLM(model="alias", memo=local))
            assert not request.failed
            return request.versions["alias"]
        finally:
            durable_memo.active_request.reset(token)

    for version in ("revision-1", "revision-1", "revision-2"):
        provider.version = version
        assert asyncio.run(run(version)) == version
    assert provider.calls == ["Extraction"] * 4
