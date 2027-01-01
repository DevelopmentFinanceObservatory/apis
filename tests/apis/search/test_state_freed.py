"""Whether what a search or a resubmit built is freed as soon as it has answered."""

from __future__ import annotations

import gc
import logging
import weakref
from collections.abc import Callable, Iterator
from types import SimpleNamespace
from typing import Any, NoReturn, cast

import pytest

from dfo_apis.search.binding.binders.base import Binder, BindRequest
from dfo_apis.search.binding.binders.fallback import FallbackBinder
from dfo_apis.search.binding.binders.gemini.binder import GeminiBinder
from dfo_apis.search.binding.binders.jev.binder import JevBinder
from dfo_apis.search.models.request import (
    DatasetResubmitInput,
    ResolveRequest,
    ResubmitCandidate,
    ResubmitCandidatesEntry,
)
from dfo_apis.search.models.terms.identity import IdentityBindingValue
from dfo_apis.search.runtime.clients.jev_client import JevError, JevResponse
from dfo_apis.search.runtime.clients.llm_clients import SupportsLLM
from dfo_apis.search.runtime.degraded_reads import fail_open_reads, recording_degraded_reads
from dfo_apis.search.runtime.errors import (
    EngineInputError,
    GraphInfraError,
    LLMOutputRefused,
    classify_refusal,
)
from dfo_data_tools.platform.wire.problem import Alternative, Cause, ProblemSpec
from search.engine.core import resolve_async
from search.engine.region import phase_shared, pipeline, resubmit_promote
from search.engine.region.promote_state import _PromoteState
from search.engine.region.state import ResolveState
from tests.apis.search.support import _harness
from tests.apis.search.support._binders import FakeAsk
from tests.apis.search.support._harness import make_request, offline_resolve
from tests.apis.search.test_dataset_resubmit import _INDIA, gdp_entry

type _States = list[weakref.ref[ResolveState | _PromoteState]]


@pytest.fixture
def states(monkeypatch: pytest.MonkeyPatch) -> Iterator[_States]:
    """A weak reference to each state the test's requests build, their copies included,
    with the garbage collector off."""
    built: _States = []

    class WatchedResolveState(ResolveState):
        __slots__ = ("__weakref__",)

        def __new__(cls, *_args: object, **_kwargs: object) -> WatchedResolveState:
            state = object.__new__(cls)
            built.append(weakref.ref(state))
            return state

    class WatchedPromoteState(_PromoteState):
        __slots__ = ("__weakref__",)

        def __new__(cls, *_args: object, **_kwargs: object) -> WatchedPromoteState:
            state = object.__new__(cls)
            built.append(weakref.ref(state))
            return state

    monkeypatch.setattr(pipeline, "ResolveState", WatchedResolveState)
    monkeypatch.setattr(resubmit_promote, "_PromoteState", WatchedPromoteState)
    collecting = gc.isenabled()
    gc.disable()
    try:
        yield built
    finally:
        if collecting:
            gc.enable()


def _left(states: _States) -> list[str]:
    """The class of each state still alive."""
    return [type(state()).__name__ for state in states if state() is not None]


class _FailingAsk(FakeAsk):
    """A `FakeAsk` raising a new error on each call. One it kept would hold, by its
    traceback, the frames of the search."""

    def __init__(self, error: Callable[[], Exception]) -> None:
        super().__init__()
        self._error = error

    async def __call__(self, state, questions, *, settings, ceiling=None) -> JevResponse:
        raise self._error()


def _jev(ask: FakeAsk) -> Binder:
    return FallbackBinder(primary=JevBinder(ask=ask), fallback=GeminiBinder())


class _RefusedBinder(GeminiBinder):
    """A binder whose every reply the bind schema refuses."""

    async def bind(self, request: BindRequest, *, llm: SupportsLLM) -> NoReturn:
        raise LLMOutputRefused("a binding names no value", usage=None)


@pytest.mark.parametrize(
    ("binder", "statuses"),
    [
        (_jev(FakeAsk()), ["no_data", "definite"]),
        (_jev(_FailingAsk(lambda: JevError(None, "timeout"))), ["definite", "definite"]),
        (_jev(_FailingAsk(lambda: RuntimeError("defect"))), ["definite", "definite"]),
        (GeminiBinder(), ["definite", "definite"]),
        (_RefusedBinder(), ["no_data", "no_data"]),
    ],
    ids=["jev", "jev-failed", "jev-defect", "gemini", "reply-refused"],
)
def test_a_search_frees_its_states(
    states: _States, caplog: pytest.LogCaptureFixture, binder: Binder, statuses: list[str]
) -> None:
    # The log capture would keep the logged defect, whose traceback holds the bind's frames.
    caplog.set_level(logging.CRITICAL, logger="dfo_apis.search.binding.binders.fallback")
    response = offline_resolve(make_request("population and birth rate in Ethiopia"), binder=binder)
    assert [part.status for part in response.parts] == statuses
    assert states
    assert _left(states) == []


def test_a_resubmit_frees_its_state(states: _States) -> None:
    entry = gdp_entry(_INDIA, "GDP")
    response = offline_resolve(ResolveRequest(input=DatasetResubmitInput(entries=[entry])))
    assert response.status == "definite"
    assert states
    assert _left(states) == []


async def _error_text(*args: Any, **kwargs: Any) -> str | None:
    """The code of the refusal `resolve_async` raises, or the text of its error. Caught inside
    the event loop, as the route catches it: the frame of `asyncio.run` keeps the task it ran,
    and a task that ended in an error keeps the error's frames."""
    try:
        await resolve_async(*args, **kwargs)
    except EngineInputError as exc:
        return exc.code
    except GraphInfraError as exc:
        return str(exc)
    return None


@pytest.mark.parametrize(
    ("place", "facets", "code"),
    [
        ("country/NOWHERE", None, "invalid_role_ref"),
        (
            _INDIA,
            {"measurementMethod": IdentityBindingValue(ref="NoSuchMethod")},
            "facet_not_available",
        ),
    ],
    ids=["raised-in-a-phase", "handed-to-a-phase"],
)
def test_a_refused_resubmit_frees_its_state(
    states: _States,
    monkeypatch: pytest.MonkeyPatch,
    place: str,
    facets: dict[str, IdentityBindingValue] | None,
    code: str,
) -> None:
    entry = gdp_entry(place, "GDP")
    identity = entry.identity.model_copy(update={"facets": facets})
    refused = entry.model_copy(update={"identity": identity})
    monkeypatch.setattr(_harness, "resolve_async", _error_text)
    request = ResolveRequest(input=DatasetResubmitInput(entries=[refused]))
    assert offline_resolve(request) == code
    assert states
    assert _left(states) == []


async def _served_refusal(*args: Any, **kwargs: Any) -> ProblemSpec | None:
    """The problem the route serves for the refusal `resolve_async` raises, caught inside the
    event loop as `_error_text` catches it."""
    try:
        await resolve_async(*args, **kwargs)
    except EngineInputError as exc:
        return classify_refusal(exc)
    return None


@pytest.mark.parametrize(
    ("candidates", "pointer", "served"),
    [
        (False, None, None),
        (True, None, None),
        (False, "/input/entity_groups", "/input/entries/0/entity_groups"),
        (True, "/input/entity_groups", "/input/entries/0/candidates/0/entity_groups"),
        (False, "/input/facets/unit", "/input/entries/0/identity/facets/unit"),
    ],
    ids=["identity", "candidates", "identity-field", "candidates-field", "nested-field"],
)
def test_a_refusal_keeps_its_fields_and_frees_its_state(
    states: _States,
    monkeypatch: pytest.MonkeyPatch,
    candidates: bool,
    pointer: str | None,
    served: str | None,
) -> None:
    """One naming a field is served at the entry's own pointer, and one naming none leaves
    each entry as it was raised. Everything else it states is served as raised."""
    stated = {
        "code": "request_invalid",
        "status": 422,
        "alternatives": [Alternative(ref="USDollar", label="US dollars")],
        "cause": Cause(code="rate_missing"),
        "retryable": True,
    }

    def _phase_refused(state: _PromoteState) -> NoReturn:
        raise EngineInputError("the members share no shape", pointer=pointer, **stated)

    monkeypatch.setattr(resubmit_promote, "_PROMOTE_PHASES", (_phase_refused,))
    monkeypatch.setattr(_harness, "resolve_async", _served_refusal)
    entry = gdp_entry(_INDIA, "GDP")
    if candidates:
        others = [gdp_entry(place, "GDP").identity for place in (_INDIA, "country/KEN")]
        entry = ResubmitCandidatesEntry(
            variable_text="GDP",
            ordering="intent_rank",
            truncated=False,
            candidates=[ResubmitCandidate(identity=identity) for identity in others],
        )
    request = ResolveRequest(input=DatasetResubmitInput(entries=[entry]))
    assert offline_resolve(request) == ProblemSpec(
        detail="the members share no shape", pointer=served, **stated
    )
    assert states
    assert _left(states) == []


def test_a_search_that_fails_frees_its_states(
    states: _States, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FailingBinder(GeminiBinder):
        async def bind(self, request: BindRequest, *, llm: SupportsLLM) -> NoReturn:
            raise GraphInfraError("lost")

    monkeypatch.setattr(_harness, "resolve_async", _error_text)
    request = make_request("population and birth rate in Ethiopia")
    assert offline_resolve(request, binder=FailingBinder()) == "lost"
    assert states
    assert _left(states) == []


def test_a_bound_unit_does_not_hold_the_state(
    states: _States, monkeypatch: pytest.MonkeyPatch
) -> None:
    class State(SimpleNamespace):
        pass

    monkeypatch.setattr(phase_shared, "unit_request_of", lambda outcome: outcome)
    state: Any = State(graph=None, deadline=None)
    phase_shared.bind_unit_request(state, cast(Any, SimpleNamespace(request_basis={})))
    held = weakref.ref(state)
    assert state.unit_facet_filter
    del state
    assert held() is None


def test_a_lost_read_frees_the_frames_that_made_it(
    states: _States, caplog: pytest.LogCaptureFixture
) -> None:
    # The log capture would keep the logged error.
    caplog.set_level(logging.CRITICAL, logger="dfo_apis.search.runtime.degraded_reads")

    class Held:
        pass

    def read() -> weakref.ref[Held]:
        held = Held()
        with fail_open_reads("a read", budget_s=5.0):
            raise GraphInfraError("lost")
        return weakref.ref(held)

    with recording_degraded_reads() as lost:
        held = read()
    assert lost.reads == ["a read"]
    assert held() is None
