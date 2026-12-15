"""`scripts/replay_v1_v2.py`: the verdict on a pair, the approved list, and a two-case slice
replayed through both routes from a bank recorded over the offline fakes."""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
from datetime import date
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import pytest

from scripts.replay_v1_v2 import (
    APPROVED,
    CHECKS,
    CaseBank,
    Entry,
    judge,
    load_approved,
    replay,
    v2_beside_v1,
)
from search.eval.bank import Bank
from tests.apis.search.support._search_app import search_app

_ENTRY = Entry(
    id="example",
    decision="1",
    kind="row",
    names=frozenset({"NoData.message"}),
    v1_part="no_data",
    v2_part="no_data",
    v1_only="*",
    v2_only="*",
    check="contained",
    reason="",
)


def _pair(message: str, detail: str, status: str = "no_data") -> tuple[dict, dict]:
    v1 = {"kind": "resolution", "parts": [{"status": status, "no_data": {"message": message}}]}
    v2 = {
        "status": status,
        "parts": [{"index": 0, "status": status, "refusal": {"detail": detail}}],
    }
    return v1, v2


@pytest.mark.parametrize(
    ("pair", "verdict", "entries"),
    [
        (_pair("No data.", "No data."), "identical", []),
        (_pair("No data.", "No data. Try another."), "approved", ["example"]),
        (_pair("No data.", "No data. Try another.", "definite"), "unapproved", []),
        (_pair("No data.", "Nothing here."), "unapproved", []),
    ],
    ids=["identical", "approved", "outside-its-parts", "failing-its-check"],
)
def test_a_difference_is_approved_only_by_an_entry_naming_its_member_and_parts(
    pair, verdict, entries
):
    judged = judge(*pair, [_ENTRY])
    assert (judged.verdict, judged.entries) == (verdict, entries)
    if verdict == "unapproved":
        assert [d["name"] for d in judged.unapproved] == ["NoData.message"]


def _gate(gate: str | None, code: str) -> tuple[dict, dict]:
    nd = {"reason": "no_observations"} | ({"gate": gate} if gate else {})
    return {"parts": [{"no_data": nd}]}, {"parts": [{"refusal": {"code": code}}]}


def _units(currency: object, alternative: dict, *, flagged: bool = True) -> tuple[dict, dict]:
    nd = {"unit_alternatives": [{"currency": currency, "label": "recipient"}]}
    if flagged:
        nd["flagged_match"] = {"spec_id": "s"}
    alternative = {"relation": "edit", "label": "recipient's currency"} | alternative
    return {"parts": [{"no_data": nd}]}, {"parts": [{"refusal": {"alternatives": [alternative]}}]}


def _years(start: str, end: str, first: int, last: int) -> tuple[dict, dict]:
    dates = {"data_date_range": {"start": start, "end": end}}
    v1 = {"parts": [{"spec": {"resolved": {"stat_vars": dates}}}]}
    return v1, {"parts": [{"coverage": {"from": first, "to": last}}]}


_ISO_EDIT = {"edit": {"base": "s", "set": {"unit": {"currency": "EUR"}}}}


@pytest.mark.parametrize(
    ("check", "pair", "passes"),
    [
        ("gate_code", _gate("no_member_has_data_at_place", "no_member_has_data_at_place"), True),
        ("gate_code", _gate("no_member_has_data_at_place", "no_observations"), False),
        ("gate_code", _gate(None, "no_observations"), False),
        ("unit_choices", _units({"role": "destination"}, {"ask": {"question": "q"}}), True),
        ("unit_choices", _units({"role": "destination"}, _ISO_EDIT), False),
        ("unit_choices", _units("EUR", _ISO_EDIT), True),
        ("unit_choices", _units("EUR", {"ask": {"question": "q"}}), False),
        ("unit_choices", _units("EUR", {"ask": {"question": "q"}}, flagged=False), True),
        ("years", _years("2012-03", "2025-03", 2012, 2025), True),
        ("years", _years("2012-03", "2025-03", 2012, 2024), False),
    ],
    ids=[
        "gate-is-code",
        "gate-not-code",
        "no-gate",
        "role-ask",
        "role-edit",
        "iso-edit",
        "iso-ask-with-reading",
        "iso-ask-without-reading",
        "same-years",
        "wrong-year",
    ],
)
def test_a_named_check_passes_only_the_difference_its_entry_states(check, pair, passes):
    assert CHECKS[check]({}, *pair) is passes


def test_the_list_opens_with_the_ambiguous_name_and_every_entry_names_its_decision():
    entries = load_approved()
    first = entries[0]
    assert (first.v1_part, first.v2_part) == ("no_data:entity_ambiguous", "candidates")
    assert all(e.decision and e.reason for e in entries)
    assert all(e.kind in {"row", "surface", "*"} for e in entries)
    assert len({e.id for e in entries}) == len(entries)
    assert APPROVED.exists()


def _offline_app(*, llm, generation, rate_cache):
    from dfo_data_tools.indexes.skills_index.shared import SharedSkillsIndex
    from dfo_data_tools.indexes.skills_index.types import SkillsIndex
    from tests.apis.search.support._fake_sdmx import FakeSdmxClient
    from tests.fixtures import FakeGraph, make_resolver

    graph = FakeGraph()
    skills = Mock(spec=SharedSkillsIndex)
    skills.index = SkillsIndex(
        skills={}, node_to_skills={}, issues=(), may_omit_published_skills=False
    )
    skills.ready = AsyncMock(return_value=skills.index)
    skills.wait_for_first_build_attempt = AsyncMock()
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


def test_a_slice_replays_through_both_routes_and_a_missed_read_fails_only_its_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """`std-02` is recorded and replays to a v1 body and its v2 answer; `std-03`, never
    recorded, misses its model samples and is unreplayable without failing the run."""
    from dfo_apis.search.runtime.clients.llm import LLM
    from search.eval.bank_cli import run_cases
    from search.eval.cases import load_cases
    from search.eval.runner import build_request
    from tests.fixtures import FakeLLM

    cases = {c.id: c for c in load_cases() if c.id in {"std-02", "std-03"}}
    fake = FakeLLM()

    async def sample(self, *, config, prompt):
        result, usage = await fake.generate_structured(
            system=config.system_instruction, prompt=prompt, schema=config.response_schema
        )
        return result.model_dump_json(), usage

    monkeypatch.setattr("search.engine.app.create_app", _offline_app)
    monkeypatch.setattr("search.eval.cases.load_cases", lambda: [cases["std-02"]])
    recording = Bank(tmp_path / "reads.gz", recording=True)
    with patch.object(LLM, "_fetch_text", sample):
        asyncio.run(run_cases(recording))
    recording.save()

    bank = CaseBank(recording.path)
    requests = {case_id: build_request(case) for case_id, case in sorted(cases.items())}
    with v2_beside_v1():
        pairs = asyncio.run(
            replay(bank, requests, release="ab" * 32, as_of=date(2026, 12, 14), observations=False)
        )
    replayed = pairs["std-02"]
    assert replayed["status"] == 200
    assert replayed["v2"]["question"] == cases["std-02"].query
    assert len(replayed["v2"]["parts"]) == len(replayed["v1"]["parts"])
    assert pairs["std-03"]["status"] == "unreplayable"
    assert pairs["std-03"]["misses"]
    bank.check()
