"""Route 4's `{"base", "text"}` body: one model read of the change, applied to the stored
dataset as an edit, over the offline engine, a fake dataset store and a model double that
answers a canned `EditRead`."""

# The tests take route 7's `rig` fixture by name, which F811 reads as a redefinition.
# ruff: noqa: F811

from __future__ import annotations

import asyncio
import dataclasses
import json
import re
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import pytest

import dfo_apis.v2.answer as answer_module
from dfo_apis.datasets.identities.edit import apply_edit
from dfo_apis.search.reading.model_reads.edit_read import EditRead
from dfo_apis.search.runtime.clients.spend import active_scope
from dfo_apis.v2.answer.describe import describe_resolution
from dfo_apis.v2.answer.identity_entry import base_definition
from dfo_apis.v2.contract import document
from dfo_apis.v2.limits.ledger import Share, SpendExhausted, Window
from dfo_apis.v2.mount import RouteGroup, build_v2_app
from dfo_apis.v2.search import bound_search_deps
from tests.apis.search.test_v2_dataset_options import (
    _FRA,
    _GTM,
    ANY_DONOR_TO_GUATEMALA,
    GERMANY_TO_GUATEMALA,
    OPEN_DONOR_TO_GUATEMALA,
    VERSION_2,
    Rig,
    _no_kept_parts,  # noqa: F401  (autouse fixture: clears the shared described parts)
    identity_version_2,  # noqa: F401  (fixture)
    rig,  # noqa: F401  (fixture)
)
from tests.apis.v2.answer.test_route import (
    SPEC_ID,
    Definitions,
    Ledger,
    _assert_contract,
    _assert_stream_equals_buffer,
    _both,
    _services,
    call,
)

_EMPTY = {"roles": [], "window": None, "unit": None, "source": None, "other": []}


class EditLLM:
    """A model that reserves as `LLM._fetch_text` does under a spend scope, then answers
    `read` to the edit read and fails any other call. `order` records each reservation and
    each call."""

    def __init__(self, read: dict[str, Any], order: list[str]) -> None:
        self.read = read
        self.order = order
        self.calls: list[str] = []

    async def generate_structured(self, *, prompt: str, system: str, schema: type) -> Any:
        scope = active_scope()
        if scope is not None:
            await scope.reserve(model="gemini-3.5-flash-lite", input_tokens=len(prompt))
            self.order.append("reserved")
        self.calls.append(schema.__name__)
        self.order.append("called")
        assert schema is EditRead, f"route 4 called the model for {schema.__name__}"
        return EditRead.model_validate(_EMPTY | self.read), None


class OrderedLedger(Ledger):
    def __init__(self, order: list[str], refusal: Exception | None = None) -> None:
        super().__init__(refusal)
        self.order = order

    def reserve(self, caller, max_cost_micros: int, **kwargs: object):
        self.order.append("reserve")
        return super().reserve(caller, max_cost_micros, **kwargs)


def _with_llm(rig: Rig, read: dict[str, Any]) -> tuple[EditLLM, list[str]]:
    order: list[str] = []
    llm = EditLLM(read, order)
    rig.cell.set(dataclasses.replace(rig.cell.get(), llm=llm), request_scope=nullcontext)
    return llm, order


def _app(rig: Rig, definitions: Definitions, ledger: Ledger):
    return build_v2_app(
        [RouteGroup.SEARCH],
        datasets=rig.datasets.runtime(),
        search_deps=rig.cell,
        search_answers=_services(definitions, ledger),
    )


def _body(text: str, base: str = GERMANY_TO_GUATEMALA.spec_id) -> dict[str, Any]:
    return {"base": base, "text": text}


def _only_france() -> dict[str, Any]:
    return {"roles": [{"role": "provider", "change": "only", "names": ["France"]}]}


def test_a_text_edit_is_one_part_with_its_edit_on_both_transports(rig: Rig):
    llm, order = _with_llm(rig, _only_france())
    definitions = Definitions()
    ledger = OrderedLedger(order)
    buffered, streamed = _both(_app(rig, definitions, ledger), _body("only France"))

    assert (buffered.status, streamed.status) == (200, 200), buffered.body
    _assert_stream_equals_buffer(buffered, streamed)
    _assert_contract(streamed)
    # One read a request, its reservation taken before the call.
    assert llm.calls == ["EditRead", "EditRead"]
    assert order == ["reserve", "reserved", "called"] * 2
    assert ledger.counted == [1, 1]
    (part,) = buffered.json()["parts"]
    edit = part["edit"]
    assert edit == {"base": GERMANY_TO_GUATEMALA.spec_id, "set": {"roles": {"provider": [_FRA]}}}
    assert buffered.json()["question"] == "only France"
    edited_id = part["dataset"]["id"]
    assert edited_id != GERMANY_TO_GUATEMALA.spec_id
    # The edited id's definition row is written with the part that names it.
    assert edited_id in definitions.calls[0]
    assert definitions.written == set(SPEC_ID.findall(json.dumps(buffered.json()))) - {
        GERMANY_TO_GUATEMALA.spec_id
    }

    # The returned edit replays without a model: apply it and describe the result.
    rig.cell.set(dataclasses.replace(rig.cell.get(), llm=rig.llm), request_scope=nullcontext)
    edited = apply_edit(base_definition(GERMANY_TO_GUATEMALA), set=edit["set"])
    assert edited["roles"] == {"provider": [_FRA], "recipient": [_GTM]}

    async def replay():
        async with bound_search_deps(rig.cell) as deps:
            return await describe_resolution(edited, context=deps)

    (replayed,) = asyncio.run(replay()).parts
    assert replayed.spec.spec_id == edited_id  # type: ignore[union-attr]
    assert rig.llm.calls == []


def test_a_refused_reservation_answers_the_ledgers_problem_and_calls_no_model(rig: Rig):
    llm, order = _with_llm(rig, _only_france())
    refusal = SpendExhausted(
        share=Share.ANONYMOUS, hourly=False, window=Window(limit=1, used=1, reset_seconds=60)
    )
    reply = asyncio.run(
        call(_app(rig, Definitions(), OrderedLedger(order, refusal)), _body("only France"))
    )

    assert (reply.status, reply.json()["code"]) == (503, "model_unavailable")
    assert llm.calls == []


def test_a_text_stating_no_change_answers_400_at_text(rig: Rig):
    _with_llm(rig, {})
    reply = asyncio.run(call(_app(rig, Definitions(), Ledger()), _body("hello")))

    problem = reply.json()
    assert (reply.status, problem["code"], problem["pointer"]) == (400, "request_invalid", "/text")


def test_a_text_longer_than_200_characters_answers_400_before_any_read(rig: Rig):
    llm, _ = _with_llm(rig, _only_france())
    reply = asyncio.run(call(_app(rig, Definitions(), Ledger()), _body("x" * 201)))

    assert (reply.status, reply.json()["code"]) == (400, "request_invalid")
    assert llm.calls == []


@pytest.mark.parametrize(
    ("change", "base"),
    [
        pytest.param("only", GERMANY_TO_GUATEMALA, id="only-the-bound-member"),
        pytest.param("add", ANY_DONOR_TO_GUATEMALA, id="add-on-every-provider"),
        pytest.param("add", OPEN_DONOR_TO_GUATEMALA, id="add-on-an-open-provider"),
    ],
)
def test_a_change_the_base_has_answers_the_base_part_with_no_edit(rig: Rig, change, base):
    _with_llm(rig, {"roles": [{"role": "provider", "change": change, "names": ["Germany"]}]})
    reply = asyncio.run(
        call(_app(rig, Definitions(), Ledger()), _body(f"{change} Germany", base.spec_id))
    )

    assert reply.status == 200, reply.body
    (part,) = reply.json()["parts"]
    assert part["dataset"]["id"] == base.spec_id
    assert "edit" not in part


@pytest.mark.parametrize(
    ("read", "code"),
    [
        pytest.param(
            _only_france() | {"other": ["net disbursements"]},
            "edit_changes_shape",
            id="measure-change",
        ),
        pytest.param(
            {"roles": [{"role": "recipient", "change": "only", "names": ["Atlantis"]}]},
            "requested_option_unavailable",
            id="name-not-found",
        ),
        pytest.param({"source": "dc/s/NotListed"}, "requested_option_unavailable", id="source"),
    ],
)
def test_a_text_no_edit_serves_is_a_refusal_inside_the_answer(rig: Rig, read, code):
    _with_llm(rig, read)
    definitions = Definitions()
    buffered, streamed = _both(_app(rig, definitions, Ledger()), _body("some change"))

    assert buffered.status == 200, buffered.body
    _assert_stream_equals_buffer(buffered, streamed)
    _assert_contract(streamed)
    answer = buffered.json()
    assert answer["status"] == "unsupported"
    (part,) = answer["parts"]
    assert (part["status"], part["refusal"]["code"]) == ("unsupported", code)
    assert "edit" not in part
    # Only the base was described: nothing was applied.
    assert rig.describes == [False]


@pytest.mark.parametrize("text", [None, "only France"], ids=["base-alone", "with-text"])
def test_a_base_that_cannot_be_described_is_refused_before_any_read(
    rig: Rig, identity_version_2, text
):
    llm, order = _with_llm(rig, _only_france())
    body: dict[str, Any] = {"base": VERSION_2.spec_id}
    if text is not None:
        body["text"] = text
    ledger = OrderedLedger(order)
    definitions = Definitions()
    buffered, streamed = _both(_app(rig, definitions, ledger), body)

    assert buffered.status == 200, buffered.body
    _assert_stream_equals_buffer(buffered, streamed)
    _assert_contract(streamed)
    (part,) = buffered.json()["parts"]
    refusal = part["refusal"]
    assert (part["status"], refusal["code"], refusal["action"]) == (
        "unsupported",
        "description_unavailable",
        "stop",
    )
    assert [n["href"] for n in refusal["next"]] == [
        f"/v2/datasets/{VERSION_2.spec_id}",
        f"/v2/datasets/{VERSION_2.spec_id}/versions",
    ]
    assert llm.calls == []
    assert order == []
    assert definitions.written == set()


_BASE_MODULES = ("base.py", "text_edit.py", "described.py", "route.py")


def test_every_problem_route_4_raises_is_one_it_lists():
    """A static sweep of the modules a route 4 answer runs through: each code a
    `ProblemError` there names is in the route's `x-problem-codes`."""
    source = "\n".join(
        (Path(answer_module.__file__).parent / name).read_text() for name in _BASE_MODULES
    )
    raised = set(re.findall(r'ProblemError\(\s*"([a-z_]+)"', source)) | {"dataset_unknown"}
    assert {"request_invalid", "model_unavailable", "identity_quarantined"} <= raised
    listed = set(document()["paths"]["/v2/search/resolve"]["post"]["x-problem-codes"])
    assert raised - listed == set()
