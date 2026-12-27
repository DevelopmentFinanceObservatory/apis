"""Recorded v1 Search bank round trip retained for rollback."""

import asyncio
from pathlib import Path
from unittest.mock import patch

import pytest

from search.eval.bank import Bank
from search.eval.bank_cli import JOINED_READS, offline
from search.eval.bank_model import LLM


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
