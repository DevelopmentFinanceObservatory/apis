"""The readings of an ambiguous name, run as separate questions and offered as candidates.

`run` is a fake over recorded answers: the offline answer to "aid to Congo" and its re-asks,
and one-part definite answers from the sentence panel standing for the readings that answer.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable, Mapping, Sequence
from functools import cache
from typing import Any

import pytest

from dfo_apis.search.models.outcomes import NoDataOption
from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.request import ParsedInput, ParsedPart, ResolveRequest
from dfo_apis.search.models.response import (
    DefinitePart,
    NoDataPart,
    Resolution,
    ResolveResponse,
)
from dfo_apis.v2.answer.expand import expand_candidates
from dfo_apis.v2.answer.projection import MAX_CANDIDATES, MAX_CANDIDATES_ALONE, project
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from search.engine.events import ResponseEvent
from search.eval.cases import load_cases
from search.eval.runner import build_request
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import build_materialise_double, offline_events
from tests.apis.v2.answer.conftest import CONTEXT, schema_errors
from tests.apis.v2.answer.test_projection import PANEL, _fell_back, _offline, _resolved

pytestmark = pytest.mark.usefixtures("unchecked_edits")

CONGO = "ent-congo-ambiguous"


def _congo() -> Resolution:
    response = _offline(CONGO)
    assert isinstance(response, Resolution)
    return response


@cache
def _definites() -> tuple[Resolution, ...]:
    """One-part definite panel answers, one per dataset id."""
    seen: set[str] = set()
    out = []
    for _, response in PANEL:
        (part, *more) = response.parts
        if more or not isinstance(part, DefinitePart) or part.spec.spec_id in seen:
            continue
        seen.add(part.spec.spec_id)
        out.append(response)
    assert len(out) >= 16
    return tuple(out)


def _option(template: NoDataOption, key: str, choice: int) -> NoDataOption:
    """A copy of `template` whose request is told apart by `key`, settling name `choice`."""
    (part,) = template.data_query.parts
    query = ParsedInput(parts=[part.model_copy(update={"variable_text": key})])
    return template.model_copy(update={"label": key, "data_query": query, "entity_choice": choice})


def _ambiguous(keys: Sequence[Sequence[str]]) -> Resolution:
    """The Congo answer with one re-ask per key, the keys of name `i` in `keys[i]`."""
    response = _congo()
    (part,) = response.parts
    assert isinstance(part, NoDataPart)
    template = part.no_data.options[0]
    options = [_option(template, key, i) for i, group in enumerate(keys) for key in group]
    no_data = part.no_data.model_copy(update={"options": options})
    return response.model_copy(update={"parts": [part.model_copy(update={"no_data": no_data})]})


def _key(query: ParsedInput) -> str:
    (part,) = query.parts
    assert part.variable_text is not None
    return part.variable_text


def _fake(answers: dict[str, ResolveResponse], *, calls: list[str] | None = None) -> Callable:
    async def run(query: ParsedInput) -> ResolveResponse:
        key = _key(query)
        if calls is not None:
            calls.append(key)
        await asyncio.sleep(0)
        return answers[key]

    return run


def _expand(response: ResolveResponse, run: Callable, *, seconds: float = 30.0) -> dict[str, Any]:
    async def go() -> dict[str, Any]:
        deadline = time.monotonic() + seconds
        expanded = await expand_candidates(response, run=run, deadline=deadline)
        return project(expanded, context=CONTEXT)

    answer = asyncio.run(go())
    assert schema_errors(answer) == []
    return answer


def _ids(part: dict[str, Any]) -> list[str]:
    return [c["dataset"]["id"] for c in part.get("candidates") or []]


def _spec_id(response: Resolution) -> str:
    (part,) = response.parts
    assert isinstance(part, DefinitePart)
    return part.spec.spec_id


# ---------------------------------------------------------------- caps and total


@pytest.mark.parametrize(("alone", "cap"), [(True, MAX_CANDIDATES_ALONE), (False, MAX_CANDIDATES)])
def test_readings_run_in_resolver_order_up_to_the_cap(alone: bool, cap: int) -> None:
    keys = [f"r{i}" for i in range(12)]
    definites = _definites()
    answers: dict[str, ResolveResponse] = {k: definites[i] for i, k in enumerate(keys)}
    response = _ambiguous([keys])
    if not alone:
        response = response.model_copy(update={"parts": [*response.parts, definites[-1].parts[0]]})
    calls: list[str] = []
    answer = _expand(response, _fake(answers, calls=calls))
    part = answer["parts"][0]
    assert part["status"] == "candidates"
    assert _ids(part) == [_spec_id(definites[i]) for i in range(cap)]
    assert part["candidates_total"] == 12
    assert sorted(calls) == sorted(keys[:cap])
    assert all(c["reason"] == "name_ambiguous" for c in part["candidates"])
    assert "partial" not in part


def test_refused_readings_are_dropped_and_still_counted() -> None:
    definites = _definites()
    refused = _congo()
    answers: dict[str, ResolveResponse] = {"a": definites[0], "b": refused, "c": definites[1]}
    (part,) = _expand(_ambiguous([["a", "b", "c"]]), _fake(answers))["parts"]
    assert _ids(part) == [_spec_id(definites[0]), _spec_id(definites[1])]
    assert part["candidates_total"] == 3


def test_one_definite_reading_is_one_candidate() -> None:
    answers: dict[str, ResolveResponse] = {"a": _definites()[0], "b": _congo()}
    (part,) = _expand(_ambiguous([["a", "b"]]), _fake(answers))["parts"]
    assert (part["status"], len(part["candidates"]), part["candidates_total"]) == (
        "candidates",
        1,
        2,
    )


def test_a_reading_states_the_choice_the_question_asked_for_and_it_cannot_count() -> None:
    """The part of an ambiguous name has no departures, so its candidate's warning is the one
    statement of the choice left out."""
    (reading, other, *_) = _definites()
    params = {
        "axis": "provider",
        "stated": "provider:multilateral",
        "served": "provider:all",
        "cause": "provider_not_offered",
        "why": "dataset",
    }
    (part,) = reading.parts
    warning = Warning(
        code="stated_choice_not_applied",
        severity="info",
        message="The question asks for multilateral providers, but this answer counts all.",
        spec_id=_spec_id(reading),
        params=params,
    )
    stated = part.model_copy(update={"warnings": [warning]})
    answers: dict[str, ResolveResponse] = {
        "a": reading.model_copy(update={"parts": [stated]}),
        "b": other,
    }
    (out,) = _expand(_ambiguous([["a", "b"]]), _fake(answers))["parts"]
    assert "departures" not in out
    first, second = ({w["code"]: w for w in c.get("warnings") or []} for c in out["candidates"])
    assert first["stated_choice_not_applied"]["params"] == params | {
        "axis": "flow_scope",
        "stated": "flow_scope:multilateral",
        "served": "flow_scope:all",
    }
    assert first["stated_choice_not_applied"]["detail"] == warning.message
    assert "stated_choice_not_applied" not in second


# ---------------------------------------------------------------- refusals


@cache
def _congo_readings() -> dict[str, ResolveResponse]:
    """The offline answers to the Congo answer's own re-asks, keyed by variable text and
    label."""
    (case,) = [c for c in load_cases() if c.id == CONGO]
    body = build_request(case)
    (part,) = _congo().parts
    assert isinstance(part, NoDataPart)
    out = {}
    for option in part.no_data.options:
        request = ResolveRequest.model_validate(
            body | {"input": option.data_query.model_dump(mode="json", exclude_none=True)}
        )
        materialise_graph, materialise_sdmx, _ = build_materialise_double({})
        events = offline_events(
            request,
            sdmx=FakeSdmxClient(),
            materialise_graph=materialise_graph,
            materialise_sdmx=materialise_sdmx,
            rate_cache=RateTableCache(),
        )
        (response,) = [e.response for e in events if isinstance(e, ResponseEvent)]
        out[option.label] = response
    return out


def test_with_every_reading_refused_the_part_stays_no_data_with_its_re_asks() -> None:
    readings = _congo_readings()
    assert len(readings) >= 2
    assert all(r.parts[0].status == "no_data" for r in readings if isinstance(r, Resolution))
    response = _congo()
    (part_v1,) = response.parts
    assert isinstance(part_v1, NoDataPart)
    by_query = {o.data_query.model_dump_json(): readings[o.label] for o in part_v1.no_data.options}

    async def run(query: ParsedInput) -> ResolveResponse:
        return by_query[query.model_dump_json()]

    expanded = _expand(response, run)
    assert expanded == project(response, context=CONTEXT)
    (part,) = expanded["parts"]
    assert part["status"] == "no_data"
    asks = [a for a in part["refusal"]["alternatives"] if a["relation"] == "edit"]
    assert len(asks) == len(readings)
    assert all("ask" in a for a in asks)


def test_a_failed_run_drops_its_reading_and_marks_the_part_partial() -> None:
    definites = _definites()

    async def run(query: ParsedInput) -> ResolveResponse:
        if _key(query) == "b":
            raise RuntimeError("upstream down")
        return definites[0]

    (part,) = _expand(_ambiguous([["a", "b"]]), run)["parts"]
    assert _ids(part) == [_spec_id(definites[0])]
    assert part["partial"] is True


# ---------------------------------------------------------------- deadline


def test_a_reading_whose_place_check_did_not_settle_marks_the_part_partial() -> None:
    settled, other = _definites()[:2]
    (part,) = other.parts
    assert isinstance(part, DefinitePart)
    cut = other.model_copy(
        update={"parts": [part.model_copy(update={"spec": _fell_back(part.spec)})]}
    )

    response = _ambiguous([["a", "b"]])
    whole = _expand(response, _fake({"a": settled, "b": other}))
    partial = _expand(response, _fake({"a": settled, "b": cut}))

    assert "partial" not in whole["parts"][0]
    assert partial["parts"][0].pop("partial") is True
    assert partial == whole


def test_the_deadline_cancels_slow_readings_and_keeps_what_finished() -> None:
    definites = _definites()
    cancelled_after: list[float] = []

    async def run(query: ParsedInput) -> ResolveResponse:
        key = _key(query)
        if key == "slow":
            started = time.monotonic()
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                cancelled_after.append(time.monotonic() - started)
                raise
        return definites[0] if key == "fast" else definites[1]

    (part,) = _expand(_ambiguous([["slow", "fast"]]), run, seconds=0.3)["parts"]
    # The clock covers the reading alone: a process's first projection loads the identity rules.
    (waited,) = cancelled_after
    assert waited < 5
    assert _ids(part) == [_spec_id(definites[0])]
    assert part["partial"] is True
    assert part["candidates_total"] == 2


def test_a_deadline_with_nothing_finished_leaves_a_partial_refusal() -> None:
    async def run(query: ParsedInput) -> ResolveResponse:
        await asyncio.sleep(30)
        raise AssertionError("unreachable")

    (part,) = _expand(_ambiguous([["a", "b"]]), run, seconds=0.05)["parts"]
    assert part["status"] == "no_data"
    assert part["partial"] is True
    assert part["refusal"]["alternatives"]


def test_the_deadline_marks_partial_only_the_part_it_cut() -> None:
    definites = _definites()
    (fast,) = _ambiguous([["a", "b"]]).parts
    (slow,) = _ambiguous([["slow", "c"]]).parts
    response = _congo().model_copy(update={"parts": [fast, slow]})

    async def run(query: ParsedInput) -> ResolveResponse:
        if _key(query) == "slow":
            await asyncio.sleep(30)
        return definites[0]

    first, second = _expand(response, run, seconds=0.3)["parts"]
    assert first["status"] == "candidates"
    assert "partial" not in first
    assert second["partial"] is True


# ---------------------------------------------------------------- two names


def test_two_names_in_one_part_read_the_product_under_one_cap() -> None:
    """Each first-name choice asks the second name again; its re-asks read the pairs."""
    definites = _definites()
    firsts = [f"a{i}" for i in range(4)]
    answers: dict[str, ResolveResponse] = {}
    for i, first in enumerate(firsts):
        pairs = [f"{first}b{j}" for j in range(4)]
        answers[first] = _ambiguous([pairs])
        for j, pair in enumerate(pairs):
            answers[pair] = definites[i * 4 + j]
    top = _ambiguous([firsts, [f"b{j}" for j in range(4)]])
    calls: list[str] = []
    (part,) = _expand(top, _fake(answers, calls=calls))["parts"]
    assert part["candidates_total"] == 16
    assert _ids(part) == [_spec_id(definites[k]) for k in range(MAX_CANDIDATES_ALONE)]
    assert "a3" not in calls
    assert [c for c in calls if c.startswith("a2b")] == ["a2b0", "a2b1"]


# ---------------------------------------------------------------- sentences


def test_two_readings_with_one_sentence_read_apart() -> None:
    first, second = (
        r.model_copy(
            update={"parts": [r.parts[0].model_copy(update={"rendered_sentence": "Aid."})]}
        )
        for r in _definites()[:2]
    )
    answers: dict[str, ResolveResponse] = {"a": first, "b": second}
    (part,) = _expand(_ambiguous([["a", "b"]]), _fake(answers))["parts"]
    sentences = [c["sentence"] for c in part["candidates"]]
    assert len(sentences) == 2
    assert len(set(sentences)) == 2


def test_no_two_candidates_of_an_expanded_part_share_a_sentence() -> None:
    definites = _definites()
    keys = [f"r{i}" for i in range(len(definites))]
    answers: dict[str, ResolveResponse] = dict(zip(keys, definites, strict=True))
    for start in range(0, len(keys), MAX_CANDIDATES_ALONE):
        group = keys[start : start + MAX_CANDIDATES_ALONE]
        (part,) = _expand(_ambiguous([group]), _fake(answers))["parts"]
        sentences = [c.get("sentence") for c in part.get("candidates") or []]
        assert len(set(sentences)) == len(sentences)


def test_an_answer_with_no_ambiguous_part_projects_as_before() -> None:
    _, response = PANEL[0]

    async def run(query: ParsedInput) -> ResolveResponse:
        raise AssertionError("no reading to run")

    assert _expand(response, run) == project(response, context=CONTEXT)


# ---------------------------------------------------------------- names of several sectors


def _sectors(codes: Mapping[str, ResolveResponse | None]) -> dict[str, Any]:
    """The part of "democracy aid" whose readings answer as `codes` says, refused by the engine.
    The reading of a code with None fails."""
    query = ParsedInput(parts=[ParsedPart(variable_text="democracy aid")])
    response = _resolved(ResolveRequest(input=query))
    assert isinstance(response, Resolution)
    assert response.parts[0].status == "no_data"

    async def run(asked: ParsedInput) -> ResolveResponse:
        if (response := codes[asked.parts[0].purpose_codes[0]]) is None:
            raise RuntimeError("upstream down")
        return response

    (part,) = _expand(response, run)["parts"]
    return part


def test_a_name_of_several_sectors_offers_the_readings_that_answer() -> None:
    first, second, *_ = _definites()
    part = _sectors({"15150": first, "151": second, "150": _congo()})
    assert (part["status"], part["candidates_total"]) == ("candidates", 3)
    assert _ids(part) == [_spec_id(first), _spec_id(second)]
    assert "departures" not in part


@pytest.mark.parametrize(("codes", "refused"), [([], True), (["15150"], False)])
def test_a_posted_code_says_which_sector_a_name_means(codes: list[str], refused: bool) -> None:
    query = ParsedInput(parts=[ParsedPart(variable_text="democracy aid", purpose_codes=codes)])
    response = _resolved(ResolveRequest(input=query))
    assert isinstance(response, Resolution)
    (part,) = response.parts
    reason = part.no_data.reason if isinstance(part, NoDataPart) else None
    assert (reason == "qualifier_not_bound") is refused


def test_a_name_whose_readings_did_not_finish_still_offers_its_sectors() -> None:
    part = _sectors({"15150": None, "151": _congo(), "150": None})
    assert (part["status"], part["partial"]) == ("no_data", True)
    asks = [a["ask"]["parts"][0] for a in part["refusal"]["alternatives"] if "ask" in a]
    assert [ask["purpose_codes"] for ask in asks] == [["15150"], ["151"], ["150"]]


def _refused(reason: str) -> Resolution:
    (part,) = (response := _congo()).parts
    assert isinstance(part, NoDataPart)
    no_data = part.no_data.model_copy(update={"reason": reason, "options": []})
    return response.model_copy(update={"parts": [part.model_copy(update={"no_data": no_data})]})


def _unfinished(response: Resolution) -> Resolution:
    (part,) = response.parts
    if isinstance(part, NoDataPart):
        no_data = part.no_data.model_copy(update={"search_unfinished": True})
        return response.model_copy(update={"parts": [part.model_copy(update={"no_data": no_data})]})
    return response.model_copy(
        update={"parts": [part.model_copy(update={"search_unfinished": True})]}
    )


@pytest.mark.parametrize("kind", ["timed-out", "refused", "answered"])
def test_a_reading_whose_search_did_not_finish_marks_the_part_partial(kind: str) -> None:
    first, second, *_ = _definites()
    reading = {
        "timed-out": _refused("timed_out"),
        "refused": _unfinished(_refused("no_observations")),
        "answered": _unfinished(second),
    }[kind]
    (part,) = _expand(_ambiguous([["a", "b"]]), _fake({"a": first, "b": reading}))["parts"]
    assert part["partial"] is True

    sectors = _sectors({"15150": _refused("no_observations"), "151": first, "150": reading})
    assert sectors["partial"] is True


@pytest.mark.parametrize(
    ("reason", "status"),
    [
        ("no_observations", "definite"),
        ("variable_not_resolved", "definite"),
        ("denominator_not_available", "candidates"),
    ],
)
def test_the_one_sector_with_figures_is_the_answer_and_names_the_others(
    reason: str, status: str
) -> None:
    answer = _definites()[0]
    none = _refused("no_observations")
    part = _sectors({"15150": none, "151": answer, "150": _refused(reason)})
    assert part["status"] == status
    if status == "candidates":
        assert _ids(part) == [_spec_id(answer)]
        return
    assert part["dataset"]["id"] == _spec_id(answer)
    (departure,) = [d for d in part["departures"] if d.get("asked") == "democracy"]
    assert departure["served"] == "general government and civil society support"
    assert departure["detail"] in part["sentence"]


def test_a_name_no_sector_of_which_answers_is_refused_as_its_first_reading() -> None:
    part = _sectors(dict.fromkeys(("15150", "151", "150"), _congo()))
    assert (part["status"], part["refusal"]["code"]) == ("no_data", "entity_ambiguous")
    assert "government and civil society" in part["sentence"]
