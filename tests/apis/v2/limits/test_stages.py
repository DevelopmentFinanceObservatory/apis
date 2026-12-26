"""The stages a route 4 answer reserves for (`dfo_apis.v2.limits.stages`): the reservation of
each configuration, and the call sites that keep the stage table whole."""

from __future__ import annotations

import ast
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pytest
from google.genai.types import GenerateContentConfig

from dfo_apis.search.runtime.clients.llm import _input_bound
from dfo_apis.search.runtime.clients.llm_clients import STAGE_OUTPUT_TOKENS
from dfo_apis.search.runtime.clients.parser_contract import Target, fallback_message
from dfo_apis.search.runtime.clients.parser_fallback import SYSTEM_PROMPT
from dfo_apis.search.runtime.config import SearchSettings
from dfo_apis.v2.limits.prices import SpendSettings
from dfo_apis.v2.limits.stages import (
    QUERY_BYTES,
    StageCalls,
    _gemini_part,
    _micros,
    _query_read,
    answer_reserve_micros,
    answer_stages,
    part_stages,
    query_read_input_tokens,
)

_SRC = Path(__file__).resolve().parents[4] / "src"
_HOUR = SpendSettings().anonymous_hourly_micros


@pytest.mark.parametrize(
    ("parser_service_url", "binder", "one_part", "six_parts", "in_flight"),
    [
        ("", "jev", 53_419, 94_707, (12, 7)),
        ("", "gemini", 111_210, 441_450, (5, 1)),
        ("http://parser.invalid", "jev", 8_258, 49_546, (80, 13)),
        ("http://parser.invalid", "gemini", 66_049, 396_289, (10, 1)),
    ],
    ids=["fallback-jev", "fallback-gemini", "service-jev", "service-gemini"],
)
def test_each_configuration_reserves_its_stages(
    parser_service_url, binder, one_part, six_parts, in_flight
):
    """The reservations in micro-USD, and the anonymous answers of one and six parts that fit
    in flight on the default anonymous hour of 666,666."""
    settings = SearchSettings(
        parser_service_url=parser_service_url, binder=binder, jev_traffic_pct=100
    )
    reserved = (
        answer_reserve_micros(settings, parts=1),
        answer_reserve_micros(settings, parts=6),
    )
    assert reserved == (one_part, six_parts)
    assert (_HOUR // one_part, _HOUR // six_parts) == in_flight


def test_a_partial_jev_rollout_reserves_for_the_costlier_route():
    partial = SearchSettings(binder="jev", jev_traffic_pct=50)
    gemini = SearchSettings(binder="gemini")
    assert answer_reserve_micros(partial, parts=2) == answer_reserve_micros(gemini, parts=2)


def test_the_query_read_reserves_its_prompt_and_a_query_of_its_allowance():
    config = GenerateContentConfig(system_instruction=SYSTEM_PROMPT, response_schema=Target)
    query = "x" * (QUERY_BYTES - len('""'))
    assert _input_bound(fallback_message(query, year=2026), config) <= query_read_input_tokens()


def _calls(path: Path) -> list[ast.Call]:
    return [node for node in ast.walk(ast.parse(path.read_text())) if isinstance(node, ast.Call)]


def _name(func: ast.expr) -> str:
    return func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")


_SERVED = [
    path
    for path in sorted(_SRC.rglob("*.py"))
    if "search/eval" not in path.as_posix() and "v2/limits" not in path.as_posix()
]


def test_every_gemini_stage_call_names_a_stage_the_answer_reserves_for():
    """Each served `generate_structured_async` call wraps its client in `for_stage` with a
    stage of `STAGE_OUTPUT_TOKENS`, and each such stage is one `answer_stages` prices."""
    stages: dict[str, str] = {}
    for path in _SERVED:
        for call in _calls(path):
            if _name(call.func) != "generate_structured_async":
                continue
            client = call.args[0]
            assert isinstance(client, ast.Call), (path, call.lineno)
            assert _name(client.func) == "for_stage", (path, call.lineno)
            stage = client.args[1]
            assert isinstance(stage, ast.Constant), (path, call.lineno)
            stages[stage.value] = path.relative_to(_SRC).as_posix()
    assert set(stages) == set(STAGE_OUTPUT_TOKENS), stages
    priced = {
        stage.stage
        for settings in (SearchSettings(binder="gemini"), SearchSettings(binder="jev"))
        for stage in answer_stages(settings, parts=1)
    }
    assert set(stages) <= priced


def test_every_metered_call_site_is_a_stage_the_answer_reserves_for():
    """The clients that reserve spend before a call are the Gemini stages' client, Jev's and
    the decision model's. A new one fails here until `stages.answer_stages` prices it."""
    sites = {
        path.relative_to(_SRC).as_posix()
        for path in _SERVED
        for call in _calls(path)
        if _name(call.func) == "reserve" and any(kw.arg == "model" for kw in call.keywords)
    }
    assert sites == {
        "dfo_apis/search/runtime/clients/llm.py",
        "dfo_apis/search/runtime/clients/jev_client.py",
        "dfo_apis/search/binding/binders/gemini/decision.py",
    }


@dataclass(frozen=True, slots=True, kw_only=True)
class AnswerPath:
    """One way an answer reaches a model: the `sites` calls `origin` (`module:function`) makes
    to `calls`, reserved at admission or topped up before they are sent, and what one
    occurrence costs at most under the settings (`micros`). A path `parser_service_top_up`
    is reserved at admission with no parser service configured and topped up under one."""

    name: str
    origin: str
    calls: str
    reserved: Literal["admission", "top_up"]
    stages: Callable[[SearchSettings], tuple[StageCalls, ...]]
    sites: int = 1
    parser_service_top_up: bool = False

    def micros(self, settings: SearchSettings) -> int:
        """The most one occurrence of the path costs under `settings`, for one part."""
        return _micros(self.stages(settings))


ANSWER_PATHS: tuple[AnswerPath, ...] = (
    AnswerPath(
        name="the answer's run",
        origin="dfo_apis.v2.answer.route:_engine_answer",
        calls="resolve_async",
        reserved="admission",
        stages=lambda settings: answer_stages(settings, parts=1),
    ),
    AnswerPath(
        name="the query read, or the parser service's Gemini fallback",
        origin="search.engine.entry.parser_read:read_query",
        calls="read_with_gemini",
        reserved="admission",
        parser_service_top_up=True,
        stages=lambda settings: (_query_read(settings),),
    ),
    AnswerPath(
        name="the query read's second sample, where the first does not fit the contract",
        origin="search.engine.entry.parser_read:_read_again",
        calls="read_with_gemini",
        reserved="top_up",
        stages=lambda settings: (_query_read(settings),),
    ),
    AnswerPath(
        name="a part's pass",
        origin="search.engine.fanout:_stream_one_variable._run",
        calls="resolve_variable",
        reserved="admission",
        stages=part_stages,
    ),
    AnswerPath(
        name="a part's first reading, with or without party words",
        origin="search.engine.region.pipeline:resolve_variable",
        calls="attempt",
        reserved="admission",
        sites=2,
        stages=part_stages,
    ),
    AnswerPath(
        name="our pass",
        origin="search.engine.region.pipeline:resolve_variable.attempt",
        calls="_run_phases",
        reserved="admission",
        stages=part_stages,
    ),
    AnswerPath(
        name="parts the read finds past those asked",
        origin="dfo_apis.v2.limits.spend:RequestSpend.reserve",
        calls="parts_found",
        reserved="top_up",
        sites=0,
        stages=part_stages,
    ),
    AnswerPath(
        name="a party reading's second attempt",
        origin="search.engine.region.pipeline:resolve_variable",
        calls="attempt",
        reserved="top_up",
        stages=part_stages,
    ),
    AnswerPath(
        name="the UN gap-fill pass",
        origin="search.engine.region.pipeline:_fill_gap",
        calls="_run_phases",
        reserved="top_up",
        stages=part_stages,
    ),
    AnswerPath(
        name="the default-after-others pass",
        origin="search.engine.region.pipeline:_default_after_others",
        calls="_run_phases",
        reserved="top_up",
        stages=part_stages,
    ),
    AnswerPath(
        name="the saved edits of a restored search",
        origin="dfo_apis.v2.answer.route:_engine_answer",
        calls="resolve_async",
        reserved="top_up",
        stages=part_stages,
    ),
    AnswerPath(
        name="an ambiguous entity's candidate readings",
        origin="dfo_apis.v2.answer.route:_engine_answer.run",
        calls="resolve_async",
        reserved="top_up",
        stages=part_stages,
    ),
    AnswerPath(
        name="the Jev binder's Gemini fallback for a part's bind",
        origin="dfo_apis.search.binding.binders.fallback:FallbackBinder.bind",
        calls="fallback.bind",
        reserved="top_up",
        stages=lambda settings: _gemini_part(settings, parts=1)[:2],
    ),
    AnswerPath(
        name="the Jev binder's Gemini fallback for a part's words stated",
        origin="dfo_apis.search.binding.binders.fallback:FallbackBinder.rate_words_stated",
        calls="fallback.rate_words_stated",
        reserved="top_up",
        stages=lambda settings: _gemini_part(settings, parts=1)[2:],
    ),
)
"""Every way a route 4 answer reaches a model. The parts found past those
asked are a top-up with no call site of their own (`sites` 0). A part whose Jev bind fell
back asks the decision model its move (`phase_rank_bind._judge_move`), priced on the bind
row's fallback."""


# The calls that send an answer's model calls: the engine's run, a part's pass and its
# readings, the query read and the Jev binder's Gemini fallback.
_PATH_CALLS = {"_run_phases", "attempt", "read_with_gemini", "resolve_async", "resolve_variable"}
_ANSWER_TREES = ("search/", "dfo_apis/search/", "dfo_apis/v2/answer/")
# Sites in those trees that send no model call of a route 4 answer, each with why. A new site
# fails until it is an `ANSWER_PATHS` row or listed here.
_OFF_THE_ANSWER = {
    # The v1 resolve door, which serves no route 4 answer.
    ("search.engine.v1.routes:_resolve", "resolve_async"): 1,
    # Startup's own search, once per server start on Cloud Run. It answers no caller, so there
    # is no one to reserve spend for, and it runs unmetered.
    ("search.engine.app:_run_first_search", "resolve_async"): 1,
    # The engine's synchronous entry, for scripts and the catalogue job's threads.
    ("search.engine.core:resolve", "resolve_async"): 2,
    # The catalogue build job, offline.
    ("search.catalogue.job:_live_engine.resolve", "resolve_async"): 1,
    # On route 4, without a model call: a stored dataset's part (`describe` module docstring).
    ("dfo_apis.v2.answer.describe:describe_resolution", "resolve_async"): 1,
}


def _path_calls(path: Path) -> Counter[tuple[str, str]]:
    """How many times each `module:function` in `path` calls a `_PATH_CALLS` function or a
    method of `self.fallback`."""
    module = ".".join(path.relative_to(_SRC).with_suffix("").parts)
    found: Counter[tuple[str, str]] = Counter()

    def walk(node: ast.AST, scope: tuple[str, ...]) -> None:
        for child in ast.iter_child_nodes(node):
            inner = scope
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                inner = (*scope, child.name)
            if isinstance(child, ast.Call):
                func = child.func
                name = _name(func)
                if (
                    isinstance(func, ast.Attribute)
                    and isinstance(func.value, ast.Attribute)
                    and func.value.attr == "fallback"
                ):
                    name = f"fallback.{name}"
                if name in _PATH_CALLS or name.startswith("fallback."):
                    found[(f"{module}:{'.'.join(scope)}", name)] += 1
            walk(child, inner)

    walk(ast.parse(path.read_text()), ())
    return found


def test_every_way_an_answer_reaches_a_model_is_reserved_at_admission_or_topped_up():
    """Each served call site that runs the engine, a part's pass or reading, the query read or
    a Jev part's Gemini fallback is counted by an `ANSWER_PATHS` row or is off the answer, and
    each row's sites are in the source. A new, moved or deleted site or row fails here."""
    sites: Counter[tuple[str, str]] = Counter()
    for path in _SERVED:
        if path.relative_to(_SRC).as_posix().startswith(_ANSWER_TREES):
            sites.update(_path_calls(path))
    listed: Counter[tuple[str, str]] = Counter(_OFF_THE_ANSWER)
    for row in ANSWER_PATHS:
        listed[(row.origin, row.calls)] += row.sites
    assert +sites == +listed


def test_the_query_read_is_reserved_at_admission_only_without_a_parser_service():
    (read,) = [row for row in ANSWER_PATHS if row.parser_service_top_up]
    for url, admitted in [("", True), ("http://p", False)]:
        stages = answer_stages(SearchSettings(parser_service_url=url), parts=1)
        assert (read.stages(SearchSettings())[0] in stages) is admitted


def test_a_part_the_read_finds_tops_up_the_primary_route_and_fallbacks_their_stages():
    settings = SearchSettings(binder="jev", jev_traffic_pct=100)
    by_name = {row.name: row.micros(settings) for row in ANSWER_PATHS}
    assert by_name["parts the read finds past those asked"] == answer_reserve_micros(
        SearchSettings(binder="jev", jev_traffic_pct=100, parser_service_url="http://p"), parts=1
    )
    gemini = answer_reserve_micros(
        SearchSettings(binder="gemini", parser_service_url="http://p"), parts=1
    )
    assert (
        by_name["the Jev binder's Gemini fallback for a part's bind"]
        + by_name["the Jev binder's Gemini fallback for a part's words stated"]
        == gemini
    )
