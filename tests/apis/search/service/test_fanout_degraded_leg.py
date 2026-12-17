"""Checks when fan-out records a degraded leg, timeout, or request failure."""

from __future__ import annotations

import asyncio
import dataclasses
import time
from collections.abc import AsyncIterator
from typing import Any, cast
from unittest.mock import patch

import pytest

from dfo_apis.search.binding.binders.gemini.binder import GeminiBinder
from dfo_apis.search.families.places.place import ConsultedPresence, read_default_presence
from dfo_apis.search.families.shape import ShapeDraft
from dfo_apis.search.families.values.measure_election import RoleKeys
from dfo_apis.search.resolve.answer.candidates.phase_place_materialise import _carry_readings
from dfo_apis.search.resolve.grounding.state import presence_covering
from dfo_apis.search.resolve.grounding.state_records import TakerStatVars
from dfo_apis.search.resolve.records.events import FrameEvent, StepEvent
from dfo_apis.search.resolve.records.result import RegionResult, any_degraded
from dfo_apis.search.runtime.degraded_reads import DegradedReads, recording_degraded_reads
from dfo_apis.search.runtime.errors import GraphInfraError
from dfo_apis.search.service.fanout import _FanOutResult, _run_variables_streaming
from dfo_data_tools.indexes.entity_resolution.admission import Admission
from dfo_data_tools.materialise.reads.place_scope import DefaultPlaceScope, DefaultPresence
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.fixtures import FakeGraph, FakeLLM, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_SERVED = "Count_Served"
_READ_ONLY = "Count_Read_Only"
_BOTH = (_SERVED, _READ_ONLY)


async def _drain(agen: AsyncIterator[object]) -> None:
    async for _ev in agen:
        pass


def _fanout_kwargs(**overrides: Any) -> dict[str, Any]:
    """Shared plumbing for a two-leg `_run_variables_streaming` run: fresh
    fakes, an unbounded deadline, and no semaphore, overridden per test
    where a case needs something else (a short deadline, for instance).
    """
    graph = FakeGraph()
    resolver = make_resolver(graph)
    admission = Admission(graph=graph)
    sdmx = FakeSdmxClient(observations={}, availability={})
    llm = FakeLLM(responses={})
    kwargs: dict[str, Any] = {
        "entities": [],
        "date_request": None,
        "query": "",
        "pac": False,
        "graph": graph,
        "resolver": resolver,
        "admission": admission,
        "llm": llm,
        "binder": GeminiBinder(),
        "sdmx": sdmx,
        "base_timing": {},
        "pre_resolved": None,
        "deadline": time.monotonic() + 3600,
        "use_semaphore": False,
        "coverage": empty_coverage_snapshot(),
    }
    kwargs.update(overrides)
    return kwargs


def _no_data_region(variable: str) -> RegionResult:
    return RegionResult(
        variable_text=variable,
        status="no_data",
        specs=(),
        no_data_reason="variable_not_resolved",
        warnings=(),
        timing_by_step={},
    )


def test_non_infra_exception_under_degrade_sets_degraded_leg():
    """A swallowed application error yields a no-data part and sets `degraded_leg`."""

    async def _stub_resolve_variable(variable: str, **kwargs: object) -> RegionResult:
        if kwargs["variable_index"] == 0:
            raise ValueError("simulated leg failure")
        return _no_data_region(variable)

    async def _scenario() -> _FanOutResult:
        out = _FanOutResult()
        with patch("dfo_apis.search.service.fanout.resolve_variable", new=_stub_resolve_variable):
            await _drain(
                _run_variables_streaming(
                    ["v0", "v1"],
                    degrade_on_error=True,
                    out=out,
                    **_fanout_kwargs(),
                )
            )
        return out

    out = asyncio.run(_scenario())
    assert any_degraded(out.regions) is True
    assert out.regions[0].status == "no_data"
    assert out.regions[0].no_data_reason == "variable_not_resolved"
    assert [region.degraded for region in out.regions] == [True, False]


def test_clean_multi_variable_run_leaves_degraded_leg_false():
    """No leg raises: degraded_leg stays at its default False."""

    async def _stub_resolve_variable(variable: str, **_kwargs: object) -> RegionResult:
        return _no_data_region(variable)

    async def _scenario() -> _FanOutResult:
        out = _FanOutResult()
        with patch("dfo_apis.search.service.fanout.resolve_variable", new=_stub_resolve_variable):
            await _drain(
                _run_variables_streaming(
                    ["v0", "v1"],
                    degrade_on_error=True,
                    out=out,
                    **_fanout_kwargs(),
                )
            )
        return out

    out = asyncio.run(_scenario())
    assert any_degraded(out.regions) is False
    assert out.timed_out is False


def test_a_leg_whose_region_stands_on_less_than_it_read_sets_degraded_leg():
    """A leg that swallowed a member walk's failed read (`RegionResult.degraded`) is degraded,
    so the response is not cached."""

    async def _stub_resolve_variable(variable: str, **kwargs: object) -> RegionResult:
        region = _no_data_region(variable)
        return dataclasses.replace(region, degraded=kwargs["variable_index"] == 1)

    async def _scenario() -> _FanOutResult:
        out = _FanOutResult()
        with patch("dfo_apis.search.service.fanout.resolve_variable", new=_stub_resolve_variable):
            await _drain(
                _run_variables_streaming(
                    ["v0", "v1"],
                    degrade_on_error=True,
                    out=out,
                    **_fanout_kwargs(),
                )
            )
        return out

    out = asyncio.run(_scenario())
    assert any_degraded(out.regions) is True
    assert out.timed_out is False


def test_an_unsettled_presence_read_no_answer_uses_notes_nothing() -> None:
    presence = DefaultPresence(countries=(), scopes={}, unsettled=frozenset({_SERVED}))
    with (
        patch(
            "dfo_apis.search.families.places.place.default_presence.read_default_presence",
            return_value=presence,
        ),
        recording_degraded_reads() as lost,
    ):
        read_default_presence(graph=FakeGraph(), sdmx=FakeSdmxClient(), stat_vars=[], consulted=[])

    assert lost.degraded is False


@pytest.mark.parametrize(
    ("known_unsettled", "degraded"),
    [
        pytest.param({_SERVED}, True, id="consulted-unsettled"),
        pytest.param({_READ_ONLY}, False, id="unconsulted-unsettled"),
        pytest.param(set(), False, id="settled"),
    ],
)
def test_a_decision_consulting_an_unsettled_scope_is_a_lost_read(
    known_unsettled: set[str], degraded: bool
) -> None:
    scopes = {sv: DefaultPlaceScope(places=("country/KEN",), every_place=False) for sv in _BOTH}
    presence = DefaultPresence(
        countries=("country/KEN",), scopes=scopes, unsettled=frozenset(known_unsettled)
    )

    with recording_degraded_reads() as lost:
        ConsultedPresence(presence).consulted_union([_SERVED])

    assert lost.degraded is degraded


@pytest.mark.parametrize("settled_first", [True, False], ids=["settled-merges", "settled-merged"])
def test_a_read_that_settled_a_stat_var_leaves_the_answer_cacheable(settled_first: bool) -> None:
    """A settled scope wins over an unsettled one for the same StatVar, whichever presence
    holds it."""
    scope = DefaultPlaceScope(places=("country/KEN",), every_place=False)
    settled = ConsultedPresence(
        DefaultPresence(countries=("country/KEN",), scopes={_SERVED: scope})
    )
    unsettled = ConsultedPresence(
        DefaultPresence(
            countries=("country/KEN",), scopes={_SERVED: scope}, unsettled=frozenset({_SERVED})
        )
    )
    merged = settled.merged(unsettled) if settled_first else unsettled.merged(settled)

    with recording_degraded_reads() as lost:
        merged.consulted_scope(_SERVED)

    assert lost.degraded is False


@pytest.mark.parametrize("order", [_BOTH, _BOTH[::-1]], ids=["served-first", "read-only-first"])
@pytest.mark.parametrize(
    ("served_places", "has_places", "degraded"),
    [
        pytest.param(("country/KEN",), True, False, id="a-settled-scope-answers"),
        pytest.param((), True, True, id="the-unsettled-scope-answers"),
    ],
)
def test_whether_any_scope_holds_a_place_reads_settled_scopes_first(
    order: tuple[str, str], served_places: tuple[str, ...], has_places: bool, degraded: bool
) -> None:
    """`_SERVED` is settled, `_READ_ONLY` an unsettled countries fallback holding Kenya."""
    kenya = DefaultPlaceScope(places=("country/KEN",), every_place=False)
    presence = DefaultPresence(
        countries=("country/KEN",),
        scopes={
            _SERVED: DefaultPlaceScope(places=served_places, every_place=False),
            _READ_ONLY: kenya,
        },
        unsettled=frozenset({_READ_ONLY}),
    )

    with recording_degraded_reads() as lost:
        answer = ConsultedPresence(presence).consulted_any_places(order)

    assert (answer, lost.degraded) == (has_places, degraded)


@pytest.mark.parametrize(
    ("unsettled", "read"),
    [
        pytest.param(_SERVED, ([_SERVED], [_SERVED]), id="consulted-unsettled-reads-again"),
        pytest.param(_READ_ONLY, None, id="probe-unsettled-reads-nothing"),
    ],
)
def test_an_unbinding_top_up_reads_a_consulted_stat_var_held_unsettled(
    unsettled: str, read: tuple[list[str], list[str]] | None
) -> None:
    """The presence holds both StatVars, one unsettled. The top-up reads `_SERVED` again,
    consulting it, when the unsettled one is `_SERVED`, which the resolve serves."""
    scope = DefaultPlaceScope(places=("country/KEN",), every_place=False)
    presence = ConsultedPresence(
        DefaultPresence(
            countries=("country/KEN",),
            scopes=dict.fromkeys(_BOTH, scope),
            unsettled=frozenset({unsettled}),
        )
    )
    taken = TakerStatVars(served=(_SERVED,), covered=_BOTH)
    with (
        patch("dfo_apis.search.resolve.grounding.state.taker_stat_vars", return_value=taken),
        patch("dfo_apis.search.resolve.grounding.state.read_default_presence") as top_up,
    ):
        answer = presence_covering(
            presence,
            cast("ShapeDraft", None),
            (),
            cast("RoleKeys", None),
            graph=FakeGraph(),
            sdmx=FakeSdmxClient(),
            deadline=None,
        )

    if read is None:
        assert answer is presence
        top_up.assert_not_called()
    else:
        assert answer is top_up.return_value
        call = top_up.call_args.kwargs
        assert (call["stat_vars"], call["consulted"]) == read


def test_a_cache_warm_over_an_unsettled_scope_notes_nothing() -> None:
    scope = DefaultPlaceScope(places=("country/KEN",), every_place=False)
    presence = DefaultPresence(
        countries=("country/KEN",), scopes={_SERVED: scope}, unsettled=frozenset({_SERVED})
    )

    with recording_degraded_reads() as lost:
        places = ConsultedPresence(presence).warming_places(_BOTH, own={_SERVED})

    assert places == {_SERVED: ("country/KEN",)}
    assert lost.degraded is False


def test_a_stand_in_s_scopes_count_only_where_it_decided_the_answer() -> None:
    standing, passed_over = (
        DegradedReads(reads=["walk"], unsettled={_SERVED}),
        DegradedReads(reads=["dates"], unsettled={_READ_ONLY}),
    )

    with recording_degraded_reads() as lost:
        _carry_readings({0: standing, 1: passed_over}, compared=[0])

    assert (lost.reads, lost.unsettled) == (["walk", "dates"], {_SERVED})


def test_a_record_given_as_into_cannot_merge_into_the_outer_record() -> None:
    with pytest.raises(TypeError), recording_degraded_reads(into=DegradedReads(), detached=False):
        pass


def test_infra_error_fails_the_request_and_never_sets_degraded_leg():
    """An infrastructure error fails the request and leaves `degraded_leg` false."""

    async def _stub_resolve_variable(variable: str, **kwargs: object) -> RegionResult:
        if kwargs["variable_index"] == 0:
            raise GraphInfraError("simulated graph transport failure")
        return _no_data_region(variable)

    async def _scenario() -> tuple[_FanOutResult, BaseException | None]:
        out = _FanOutResult()
        raised: BaseException | None = None
        try:
            with patch(
                "dfo_apis.search.service.fanout.resolve_variable", new=_stub_resolve_variable
            ):
                await _drain(
                    _run_variables_streaming(
                        ["v0", "v1"],
                        degrade_on_error=True,
                        out=out,
                        **_fanout_kwargs(),
                    )
                )
        except GraphInfraError as exc:
            raised = exc
        return out, raised

    out, raised = asyncio.run(_scenario())
    assert raised is not None, "expected the injected infra error to surface"
    assert any_degraded(out.regions) is False
    assert out.regions == []


def test_deadline_backfill_sets_timed_out_and_leaves_degraded_leg_false():
    """Deadline backfill sets `timed_out` without marking an exception as degraded."""

    async def _stub_resolve_variable(variable: str, **kwargs: object) -> RegionResult:
        if kwargs["variable_index"] == 0:
            return _no_data_region(variable)
        await asyncio.Event().wait()  # leg 1 never finishes
        raise AssertionError("unreachable")

    async def _scenario() -> _FanOutResult:
        out = _FanOutResult()
        kwargs = _fanout_kwargs(deadline=time.monotonic() + 0.05)
        with patch("dfo_apis.search.service.fanout.resolve_variable", new=_stub_resolve_variable):
            await _drain(
                _run_variables_streaming(
                    ["v0", "v1"],
                    degrade_on_error=True,
                    out=out,
                    **kwargs,
                )
            )
        return out

    out = asyncio.run(_scenario())
    assert out.timed_out is True
    assert any_degraded(out.regions) is False


def test_a_leg_cut_at_the_deadline_hands_on_the_events_it_held():
    """On a text naming sources alone each leg holds its `frame` event and every event
    after it (`HeldEvents`). A leg still running at the deadline is cancelled, and what it
    held lands on `out.withheld` in the order it sent it, as a finished leg's does, so the
    door can send it."""
    frame = FrameEvent.model_construct(kind="frame", variable_index=1)
    step = StepEvent(variable_index=1, step="shape", ran=True, ms=1)

    async def _stub_resolve_variable(variable: str, **kwargs: Any) -> RegionResult:
        if kwargs["variable_index"] == 0:
            return _no_data_region(variable)
        await kwargs["emit"](frame)
        await kwargs["emit"](step)
        await asyncio.Event().wait()  # leg 1 never finishes
        raise AssertionError("unreachable")

    async def _scenario() -> _FanOutResult:
        out = _FanOutResult()
        # Set the deadline after building the fakes. Building them can take over a second
        # on a loaded runner, and a deadline set before them could cut the leg before it
        # sends anything. The leg needs about a millisecond to reach `resolve_variable`.
        kwargs = _fanout_kwargs()
        kwargs["deadline"] = time.monotonic() + 1.0
        with patch("dfo_apis.search.service.fanout.resolve_variable", new=_stub_resolve_variable):
            await _drain(
                _run_variables_streaming(
                    ["v0", "v1"],
                    degrade_on_error=True,
                    out=out,
                    per_variable_table_words=["", ""],
                    **kwargs,
                )
            )
        return out

    out = asyncio.run(_scenario())
    assert out.timed_out is True
    assert out.withheld == [frame, step]
