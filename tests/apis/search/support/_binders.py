from __future__ import annotations

import asyncio
from collections.abc import Collection, Mapping, Sequence

from dfo_apis.search.binding.bind import (
    ShapeRating,
    _UniversalBindOutput,
    bind_universal,
)
from dfo_apis.search.binding.binders.base import (
    Binder,
    BindRequest,
    BindResult,
    StatedWordsRequest,
)
from dfo_apis.search.binding.binders.gemini.binder import GeminiBinder
from dfo_apis.search.binding.binders.house_policy import PolicyChoice, PolicyPool
from dfo_apis.search.binding.binders.jev.request import UNREAD_PREFIX
from dfo_apis.search.families.values.slot_drafts import (
    SlotBindingDraft,
)
from dfo_apis.search.runtime.clients.jev_client import JevResponse, JevUsage
from search.engine.region.state import ResolveState
from tests.fixtures import FakeLLM

# The lowest rating a nomination stands at beside a pick rated 1 (`gemini.nominated_near_best`).
NOMINEE_RATING = 0.9


def nominee_ratings(
    also_plausible: Sequence[int] | None, *, rated: Collection[int] = ()
) -> list[ShapeRating]:
    return [
        ShapeRating(index=index, rating=NOMINEE_RATING)
        for index in dict.fromkeys(also_plausible or ())
        if index not in rated
    ]


def as_bound(state: ResolveState) -> ResolveState:
    if state.bind_decision is None:
        state.bind_decision = BindResult(
            output=state.bind_result,
            binder="as-bound",
            policy_pool=PolicyPool(measuring=tuple(range(len(state.capped_shapes)))),
            policy_choice=PolicyChoice(
                survivor=state.bind_result.chosen_shape_index,
                fired=(),
                dropped=frozenset(),
                facts=(),
            ),
        )
    return state


def elected_reply(
    chosen_shape_index: int,
    *,
    bindings: Sequence[SlotBindingDraft] = (),
    also_plausible: Sequence[int] | None = None,
    unplaced: Sequence[str] = (),
    rating: float | None = 1.0,
) -> _UniversalBindOutput:
    """A bind reply that rates its pick at `rating`. The Gemini binder reads an unrated pick as a
    decline, so a test pinning that decline passes `rating=None`.
    """
    return _UniversalBindOutput(
        chosen_shape_index=chosen_shape_index,
        bindings=list(bindings),
        also_plausible=None if also_plausible is None else list(also_plausible),
        unplaced=list(unplaced),
        measuring=[
            *([] if rating is None else [ShapeRating(index=chosen_shape_index, rating=rating)]),
            *nominee_ratings(also_plausible, rated=() if rating is None else (chosen_shape_index,)),
        ],
    )


def keep_the_pick(
    pool: PolicyPool,
    *,
    ratings: Mapping[int, float] | None = None,
    holds: Mapping[int, bool] | None = None,
    drafts: Sequence[SlotBindingDraft] | None = None,
) -> PolicyChoice:
    return PolicyChoice(survivor=pool.measuring[0], fired=(), dropped=frozenset(), facts=())


class MenuRecordingBinder(GeminiBinder):
    def __init__(self) -> None:
        self.menus: list[list[tuple[str, ...]]] = []

    async def bind(self, request: BindRequest, *, llm) -> tuple[BindResult, dict | None]:
        self.menus.append([tuple(shape.sv_arc_facts or ()) for shape in request.shapes])
        return await super().bind(request, llm=llm)


class FixedBinder(GeminiBinder):
    def __init__(
        self, output: _UniversalBindOutput, *, usage: dict | None = None, name: str = "fixed"
    ) -> None:
        self._output = output
        self._usage = usage
        self._name = name
        self.requests: list[BindRequest] = []

    @property
    def name(self) -> str:
        return self._name

    async def bind(self, request: BindRequest, *, llm) -> tuple[BindResult, dict | None]:
        self.requests.append(request)
        output = self._output
        if output.ask or not 0 <= output.chosen_shape_index < len(request.shapes):
            return BindResult(output=output, binder=self.name), self._usage
        pool = PolicyPool(measuring=(output.chosen_shape_index,))
        choice = request.apply_policies(pool)
        result = BindResult(output=output, binder=self.name, policy_pool=pool, policy_choice=choice)
        return result, self._usage


class ReplyBinder(GeminiBinder):
    @property
    def name(self) -> str:
        return "reply"

    async def bind(self, request: BindRequest, *, llm) -> tuple[BindResult, dict | None]:
        output, usage = await bind_universal(
            request.variable,
            request.shapes,
            admitted_qualifiers=request.admitted_qualifiers,
            admitted_ties=request.admitted_ties,
            withheld_measure_axes=request.withheld_measure_axes,
            dropped_qualifier_phrases=request.dropped_qualifier_phrases,
            candidate_menus=request.candidate_menus,
            frame=request.frame,
            refused=request.refused,
            availability=request.availability,
            llm=llm,
        )
        if output.ask or not 0 <= output.chosen_shape_index < len(request.shapes):
            return BindResult(output=output, binder=self.name), usage
        pool = PolicyPool(measuring=(output.chosen_shape_index,))
        choice = request.apply_policies(pool)
        result = BindResult(output=output, binder=self.name, policy_pool=pool, policy_choice=choice)
        return result, usage


class FixedBindReplyLLM:
    def __init__(self, reply: _UniversalBindOutput) -> None:
        self._reply = reply
        self._delegate = FakeLLM()
        self.bind_prompts: list[str] = []

    async def generate_structured(self, *, prompt, system, schema):
        if schema.__name__ == "_UniversalBindOutput":
            self.bind_prompts.append(prompt)
            return self._reply, None
        return await self._delegate.generate_structured(prompt=prompt, system=system, schema=schema)


class KeyedBindReplyLLM:
    def __init__(
        self,
        replies: Mapping[str, _UniversalBindOutput],
        *,
        delegate: FakeLLM | None = None,
    ) -> None:
        self._replies = replies
        self._delegate = delegate if delegate is not None else FakeLLM()

    async def generate_structured(self, *, prompt, system, schema):
        variable = prompt.partition("\n")[0].removeprefix("Variable phrase: ")
        if schema.__name__ == "_UniversalBindOutput" and variable in self._replies:
            return self._replies[variable], None
        return await self._delegate.generate_structured(prompt=prompt, system=system, schema=schema)


BIRTH_RATE_CANDIDATES = {
    "birth rate": elected_reply(
        0,
        bindings=[SlotBindingDraft(axis="how", property_dcid="medicalStatus", kind="unbound")],
        also_plausible=[1],
    )
}


# The sampled replies in the bank rate the SDG duplicate 0.8 to 0.85, under the 0.9 of the pick that
# keeps a nominee (`gemini.binder.near_best`), and answer definite. This reply is built by hand to
# test the candidates path.
REMITTANCES_CANDIDATES = {
    "remittances as percentage of GDP": elected_reply(
        0,
        bindings=[
            SlotBindingDraft(
                axis="how",
                property_dcid="transferType",
                kind="value",
                value_dcids=["InwardRemittance"],
            )
        ],
        also_plausible=[1],
    ).model_copy(
        update={"measuring": [ShapeRating(index=0, rating=1.0), ShapeRating(index=1, rating=0.95)]}
    )
}


class KeyedBinder(GeminiBinder):
    def __init__(
        self, *, name: str = "gemini", model: str = "model-a", reads_query_text: bool = False
    ) -> None:
        self._name = name
        self._model = model
        self._reads_query_text = reads_query_text

    @property
    def name(self) -> str:
        return self._name

    @property
    def model(self) -> str:
        return self._model

    @property
    def reads_query_text(self) -> bool:
        return self._reads_query_text


class RatingBinder:
    def __init__(self, binder: Binder, stated: Mapping[str, float] | None = None) -> None:
        self.binder = binder
        self.stated = stated or {}
        self.requests: list[StatedWordsRequest] = []

    @property
    def name(self) -> str:
        return self.binder.name

    @property
    def model(self) -> str:
        return self.binder.model

    @property
    def reads_query_text(self) -> bool:
        return self.binder.reads_query_text

    async def bind(self, request: BindRequest, *, llm) -> tuple[BindResult, dict | None]:
        return await self.binder.bind(request, llm=llm)

    async def rate_words_stated(
        self, request: StatedWordsRequest, *, llm
    ) -> tuple[Mapping[str, float], dict | None]:
        self.requests.append(request)
        return {word: self.stated.get(word, 1.0) for word in request.words}, None


class FakeAsk:
    """`jev_client.ask` without the network. A `gate` holds every answer until set. An `unread|i|k`
    noul answers `stated`'s probability for the word its question quotes, where it has one.
    """

    def __init__(
        self,
        answers: Mapping[str, dict] | None = None,
        *,
        fail: Exception | None = None,
        gate: asyncio.Event | None = None,
        stated: Mapping[str, float] | None = None,
    ) -> None:
        self.answers = answers
        self.fail = fail
        self.gate = gate
        self.stated = stated or {}
        self.requests: list[tuple[object, dict]] = []

    async def __call__(self, state, questions, *, settings, ceiling=None) -> JevResponse:
        self.requests.append((state, dict(questions)))
        if self.gate is not None:
            await self.gate.wait()
        if self.fail is not None:
            raise self.fail
        stored = self.answers if self.answers is not None else answer_all(questions)
        asked = {qid: stored[qid] for qid in questions if qid in stored}
        for qid, question in questions.items():
            if qid.startswith(UNREAD_PREFIX):
                for word, probability in self.stated.items():
                    if f"'{word}'" in question["instructions"]:
                        asked[qid] = {"type": "noul", "noul": probability}
        return JevResponse(
            nouls={k: float(v["noul"]) for k, v in asked.items() if v["type"] == "noul"},
            choices={
                k: {o: float(p) for o, p in v["probabilities"].items()}
                for k, v in asked.items()
                if v["type"] == "choice"
            },
            model="jev-1.13.0",
            usage=JevUsage(input_tokens=120, output_tokens=4),
            seconds=0.2,
            chunks=1,
        )


def answer_all(questions: Mapping[str, dict]) -> dict[str, dict]:
    answers: dict[str, dict] = {}
    for qid, question in questions.items():
        if question["type"] == "noul":
            answers[qid] = {"type": "noul", "noul": 0.9}
        else:
            first, *rest = question["criteria"]
            probabilities = {first: 0.9} | dict.fromkeys(rest, 0.1 / max(len(rest), 1))
            answers[qid] = {"type": "choice", "probabilities": probabilities}
    return answers
