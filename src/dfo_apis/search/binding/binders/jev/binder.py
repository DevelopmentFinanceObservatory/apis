"""The Jev binder: the bind call as Jev requests.

Every failed request, and a span rule past its budget, leaves as one `JevFailure` before the house
policies run, so a fallback runs them at most once per call.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal, Protocol

from typesafe_sdk import JSONContent

from dfo_apis.search.binding.binders.base import (
    BindRequest,
    BindResult,
    StatedWordsRequest,
)
from dfo_apis.search.binding.binders.jev.assemble import (
    JevAnswers,
    Population,
    SpanSearchExhausted,
    bind_result,
    frame_stated_form,
    span_round,
)
from dfo_apis.search.binding.binders.jev.menu import jev_menu
from dfo_apis.search.binding.binders.jev.request import (
    bind_request,
    restated_request,
    unread_id,
)
from dfo_apis.search.binding.stated_words_read import (
    implied_values,
    restricting,
    serves_beyond_label,
)
from dfo_apis.search.families.series.facts import read_constraints
from dfo_apis.search.families.shape import ShapeDraft
from dfo_apis.search.families.values.bound_values import (
    held_family_arcs,
)
from dfo_apis.search.families.values.measure_election import (
    shape_query,
)
from dfo_apis.search.families.values.walked_members import (
    held_family_exact,
    index_member_rows,
)
from dfo_apis.search.runtime.budgets.deadline import call_ceiling
from dfo_apis.search.runtime.clients.jev_client import JevError, JevQuestion, JevResponse, ask
from dfo_apis.search.runtime.clients.jev_split import RequestTooLarge
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.errors import LLMInfraError
from dfo_data_tools.indexes.code_index.model.shared import get_index

if TYPE_CHECKING:
    from dfo_apis.search.runtime.clients.llm_clients import SupportsLLM
    from dfo_apis.search.runtime.config import SearchSettings

type FallbackCause = Literal[
    "timeout", "429", "5xx", "402", "breaker_open", "too_large", "span_budget", "error"
]


class Ask(Protocol):
    def __call__(
        self,
        state: JSONContent,
        questions: Mapping[str, JevQuestion],
        *,
        settings: SearchSettings,
        ceiling: float | None = None,
    ) -> Awaitable[JevResponse]: ...


_REASONS: dict[str, FallbackCause] = {
    "timeout": "timeout",
    "slot_wait": "timeout",
    "queued_timeout": "timeout",
    "request_timeout": "timeout",
    "rate_limited": "429",
    "server": "5xx",
    "payment_required": "402",
    "breaker_open": "breaker_open",
    "deadline_cut": "timeout",
}


@dataclass(frozen=True, slots=True, kw_only=True)
class JevCall:
    """A bind's two rounds report as one call (`plus`). A failed request has no tokens."""

    ms: int
    questions: int | None = None
    chunks: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    span_questions: int | None = None
    inferred: tuple[str, ...] = ()

    def plus(self, other: JevCall) -> JevCall:
        def total(a: int | None, b: int | None) -> int | None:
            return b if a is None else a if b is None else a + b

        return JevCall(
            ms=self.ms + other.ms,
            questions=total(self.questions, other.questions),
            chunks=total(self.chunks, other.chunks),
            input_tokens=total(self.input_tokens, other.input_tokens),
            output_tokens=total(self.output_tokens, other.output_tokens),
            span_questions=other.questions,
        )

    @property
    def usage(self) -> dict[str, int]:
        """Tagged as Jev's so it stays out of the Gemini counts."""
        return {
            "input_tokens": 0,
            "output_tokens": 0,
            "cached_tokens": 0,
            "jev_input_tokens": self.input_tokens or 0,
            "jev_output_tokens": self.output_tokens or 0,
        }


class JevFailure(Exception):
    """A Jev request with no answer, or a span rule past its search budget."""

    def __init__(self, reason: FallbackCause, kind: str, call: JevCall) -> None:
        super().__init__(f"jev {kind}")
        self.reason: FallbackCause = reason
        self.kind = kind
        self.call = call

    @property
    def may_answer_later(self) -> bool:
        return self.kind == "connection" or self.reason in {"timeout", "429", "5xx", "breaker_open"}


class JevBinder:
    """Elects and binds through Jev. The protocol's LLM client is unused."""

    def __init__(self, *, ask: Ask = ask) -> None:
        self._ask = ask

    @property
    def name(self) -> str:
        return "jev"

    @property
    def model(self) -> str:
        return settings().jev_model

    @property
    def reads_query_text(self) -> bool:
        return True

    async def bind(
        self, request: BindRequest, *, llm: SupportsLLM
    ) -> tuple[BindResult, dict | None]:
        result, call = await self.elect(request)
        return result, call.usage

    async def rate_words_stated(
        self, request: StatedWordsRequest, *, llm: SupportsLLM
    ) -> tuple[Mapping[str, float], dict | None]:
        """Raises `LLMInfraError` when the request gives no answer."""
        try:
            ratings, call = await self.restated(request)
        except JevFailure as exc:
            raise LLMInfraError(f"jev stated words read: {exc.kind}") from exc
        return ratings, None if call is None else call.usage

    async def restated(
        self, request: StatedWordsRequest
    ) -> tuple[dict[str, float], JevCall | None]:
        """The bind's word ratings, with some asked again in one request.

        The bind asked before any value was bound, so words below the bar are asked again once the
        bindings restrict the shape ("girls" reads unread until `Sex=Female` is bound). Every rated
        word is asked again when the bindings override a definition's value or the answer serves
        readings the label does not name. A shape off the bind's menu has all words asked.

        Raises `JevFailure`.
        """
        ratings = self.stated_words(request)
        decision, index = request.decision, request.shape_index
        if decision is None or index is None:
            return ratings, None
        bar = settings().stated_word_bar
        overrides = implied_values(request.shape, request.bindings) != implied_values(
            request.shape, ()
        )
        if not request.on_bind_menu:
            again = request.words
        elif overrides or serves_beyond_label(request.shape, request.served):
            again = tuple(word for word in request.words if word in ratings)
        elif restricting(request.bindings):
            again = tuple(word for word in request.words if ratings.get(word, bar) < bar)
        else:
            again = ()
        if not again:
            return ratings, None
        state, questions = restated_request(
            request.variable,
            request.shape,
            index,
            again,
            bindings=request.bindings,
            served=request.served,
        )
        answers, call = await self._request(state, questions)
        for k, word in enumerate(again):
            ratings.pop(word, None)
            if (qid := unread_id(index, k)) in answers.nouls:
                ratings[word] = float(answers.nouls[qid])
        return ratings, call

    def stated_words(self, request: StatedWordsRequest) -> dict[str, float]:
        """None on a shape outside the menu."""
        decision, index = request.decision, request.shape_index
        if decision is None or index is None:
            return {}
        return {
            word: decision.stated_words[(index, word)]
            for word in request.words
            if (index, word) in decision.stated_words
        }

    async def elect(self, request: BindRequest) -> tuple[BindResult, JevCall]:
        """Raises `JevFailure` before the house policies run. A failed second round or passed budget
        counts both requests' time and questions.
        """
        menu = jev_menu(request)
        form = frame_stated_form(request.frame)
        state, questions = bind_request(menu)
        answers, call = await self._request(state, questions)
        spans = span_round(menu, answers, stated_form=form)
        populations: dict[int, Population] = {}
        if spans.questions:
            try:
                more, second = await self._request(state, spans.questions)
            except JevFailure as exc:
                raise JevFailure(exc.reason, exc.kind, call.plus(exc.call)) from exc
            answers, call = answers.merged(more), call.plus(second)
            populations = await asyncio.to_thread(member_populations, request.shapes, spans.shapes)
        try:
            result, confidence = bind_result(
                menu, answers, stated_form=form, populations=populations
            )
        except SpanSearchExhausted as exc:
            raise JevFailure("span_budget", "span_budget", call) from exc
        inferred = tuple(
            f"{prop.partition(':')[2]}={value}"
            for prop, values in confidence.inferred.items()
            for value in values
        )
        return replace(result, jev_ms=call.ms), replace(call, inferred=inferred)

    async def judge(
        self,
        state: Mapping[str, str],
        questions: Mapping[str, JevQuestion],
        *,
        deadline: float | None = None,
    ) -> tuple[dict[str, float], JevCall]:
        """Jev's yes probabilities for noul `questions`.

        A call cut short by `deadline` fails as `deadline_cut`, which the breaker does not count.

        Raises `JevFailure`, also when too little time is left to send.
        """
        ceiling = call_ceiling(settings().jev_ceiling_s, deadline)
        if ceiling is None:
            raise JevFailure("timeout", "deadline", JevCall(ms=0, questions=len(questions)))
        answers, call = await self._request(dict(state), questions, ceiling=ceiling)
        return dict(answers.nouls), call

    async def _request(
        self,
        state: dict[str, JSONContent],
        questions: Mapping[str, JevQuestion],
        *,
        ceiling: float | None = None,
    ) -> tuple[JevAnswers, JevCall]:
        started = time.perf_counter()

        def failed(reason: FallbackCause, kind: str) -> JevFailure:
            ms = round((time.perf_counter() - started) * 1000)
            return JevFailure(reason, kind, JevCall(ms=ms, questions=len(questions)))

        try:
            if ceiling is None:
                response = await self._ask(state, questions, settings=settings())
            else:
                response = await self._ask(state, questions, settings=settings(), ceiling=ceiling)
        except JevError as exc:
            raise failed(_REASONS.get(exc.kind, "error"), exc.kind) from exc
        except RequestTooLarge as exc:
            raise failed("too_large", "too_large") from exc
        call = JevCall(
            ms=round(response.seconds * 1000),
            questions=len(questions),
            chunks=response.chunks,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )
        return JevAnswers(nouls=response.nouls, choices=response.choices), call


def member_populations(
    shapes: Sequence[ShapeDraft], indices: Sequence[int]
) -> dict[int, Population]:
    return {
        i: population for i in indices if (population := member_population(shapes[i])) is not None
    }


def member_population(shape: ShapeDraft) -> Population | None:
    """The constraints of every member a binding could elect, or `None` when no source lists them
    all.

    It is the whole family, before dataset or role election, since a later source facet or role can
    elect members outside the subset an unbound query elects. A sample or extendable catalogue
    family is incomplete. A superset errs towards keeping a value, which the engine refuses loudly.
    """
    if shape.sv_arc_facts_complete:
        return tuple(read_constraints(arcs) for arcs in (shape.sv_arc_facts or {}).values())
    index = get_index()
    rows = index_member_rows(shape, index)
    if listed := index.listed_by_five_tuple.get(shape_query(shape, (), ()).five_tuple):
        rows = tuple({row.dcid: row for row in (*rows, *listed)}.values())
    if rows:
        return tuple(dict(row.constraint_properties) for row in rows)
    if held_family_exact(shape):
        return tuple(read_constraints(arcs) for arcs in held_family_arcs(shape).values())
    return None
