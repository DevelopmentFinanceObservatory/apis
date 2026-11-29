"""The replay with the election switched: an alternate's identity is the one a question
electing it mints.

`assert_alternates_replay` runs a question once and, for each alternate it offers that
settles the reply on its own shape (`phase_place_materialise._walk_plan`: neither a
registry twin, a breakdown of the elected shape nor a direction rival), runs it again with
the same reply, its election switched to the alternate's capped-shape index
(`bind.ground_bind_output`) and the part kept to the one shape it elects
(`ResolveState.force_single_shape_path`). Each switched run's answer binds the codes the
alternate's Spec binds on every slot, under the same `spec_id`. `assert_stand_in_replays`
does the same for a stand-in that answers in place of an elected shape with no data, and
asserts that both runs read the same members. Neither
run drafts anything the other lacks: both read one reply. A stand-in's answer also states
what the switched run's states: the same declared defaults, warnings and departures, save
the warning that the elected shape had no data (`stated`).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pytest

from search.engine import bind as bind_module
from search.engine.region import candidate_admission, candidate_collapse, phase_election
from search.engine.region.codes import ELECTED_SHAPE_NO_DATA
from search.engine.region.result import RegionResult
from search.engine.region.state import ResolveState
from search.engine.retrieval.retrieve import Materialised
from search.models import DefinitePart, ResolveResponse, Spec

type Answer = ResolveResponse | RegionResult
"""What a question's run returns: a response of one part, or the part's region result."""


def bound_slots(spec: Spec) -> dict[str | None, dict[str, Any]]:
    """Each slot of `spec`'s identity, by its property, as its binding states it."""
    return {
        slot.property: slot.binding.model_dump(mode="json")
        for slot in spec.definition.identity.slots
    }


def read_members(state: ResolveState) -> list[str]:
    """The StatVars the answering read of a run read (`Materialised.sv_dcids`), sorted."""
    assert isinstance(state.mat_result, Materialised), state.mat_result
    return sorted(state.mat_result.sv_dcids)


def _answered(answer: Answer) -> Spec:
    """The Spec a run answering with one shape states."""
    if isinstance(answer, RegionResult):
        assert answer.status == "definite", answer.status
        (spec,) = answer.specs
        return spec
    (part,) = answer.parts
    assert isinstance(part, DefinitePart), part
    return part.spec


def stated(answer: Answer, state: ResolveState) -> dict[str, list[str]]:
    """What a run answering with one shape states beside its identity: the properties its
    declared defaults bind (`ResolveState.slot_defaults`), its warning codes, save the one
    a stand-in adds for the elected shape's missing data, and its departure codes."""
    if isinstance(answer, RegionResult):
        warnings = [warning.code for warning in answer.warnings]
        departures: list[str] = []
    else:
        (part,) = answer.parts
        warnings = [warning.code for warning in part.warnings]
        departures = [departure.code for departure in part.departures]
    return {
        "slot_defaults": sorted(state.slot_defaults),
        "warnings": sorted(code for code in warnings if code != ELECTED_SHAPE_NO_DATA),
        "departures": sorted(departures),
    }


@dataclass
class _Run:
    """What one run of the question shows: its state, the capped-shape index it elected
    before any stand-in replaced the elected shape, and each alternate it materialised with
    data by capped-shape index, with the Spec its candidate grounds to."""

    state: ResolveState | None = None
    elected: int | None = None
    specs: dict[int, Spec] = field(default_factory=dict)


def _observed(
    monkeypatch: pytest.MonkeyPatch,
    resolve: Callable[[], Answer],
    *,
    chosen: int | None = None,
) -> tuple[_Run, Answer]:
    """Run `resolve` once, recording its state and each alternate's Spec; with `chosen`,
    the reply elects the capped shape at that index and the part offers no alternate."""
    run = _Run()
    materialised: dict[int, Any] = {}
    with monkeypatch.context() as patch:
        elect = phase_election._elect

        def recording_elect(state: ResolveState) -> None:
            elect(state)
            run.state = state
            run.elected = state.elected_index
            if chosen is not None:
                state.force_single_shape_path = True

        patch.setattr(phase_election, "_elect", recording_elect)

        materialise = candidate_admission._materialise_candidates

        async def recording_materialise(state: ResolveState, *args: Any, **kwargs: Any) -> Any:
            read = await materialise(state, *args, **kwargs)
            materialised.update(read[0])
            return read

        patch.setattr(candidate_admission, "_materialise_candidates", recording_materialise)

        ground = candidate_collapse.ground_candidates

        def recording_ground(state: ResolveState, candidates: Any) -> Any:
            grounded = ground(state, candidates)
            for entry in grounded.entries.values():
                run.specs.update(
                    (index, entry.spec)
                    for index, candidate in materialised.items()
                    if candidate.mat is entry.candidate.mat
                )
            return grounded

        patch.setattr(candidate_collapse, "ground_candidates", recording_ground)

        if chosen is not None:
            ground_output = bind_module.ground_bind_output

            def switched(output: Any, shapes: Any) -> Any:
                return ground_output(
                    output.model_copy(update={"chosen_shape_index": chosen}), shapes
                )

            patch.setattr(bind_module, "ground_bind_output", switched)

        response = resolve()
    return run, response


def assert_alternates_replay(
    monkeypatch: pytest.MonkeyPatch, resolve: Callable[[], Answer]
) -> dict[int, Spec]:
    """Assert that each alternate `resolve` offers that settles the reply on its own shape
    mints the identity the same question electing it mints, and return each such
    alternate's Spec by capped-shape index. `resolve` runs the question with a fresh model
    double each call. The question must offer at least one such alternate."""
    first, _response = _observed(monkeypatch, resolve)
    state = first.state
    assert state is not None, "the question elects no shape"
    derived = sorted(
        index
        for index in first.specs
        if index != state.elected_index
        and index not in state.status_plan.twins
        and index not in state.breakdown_rivals
        and index not in state.direction_rivals
    )
    assert derived, "the question offers no alternate that settles the reply on its own shape"
    for index in derived:
        switched, response = _observed(monkeypatch, resolve, chosen=index)
        assert switched.state is not None and switched.state.elected_index == index
        elected = _answered(response)
        alternate = first.specs[index]
        assert bound_slots(elected) == bound_slots(alternate), index
        assert elected.spec_id == alternate.spec_id, index
    return {index: first.specs[index] for index in derived}


def assert_stand_in_replays(monkeypatch: pytest.MonkeyPatch, resolve: Callable[[], Answer]) -> Spec:
    """Assert that the stand-in answering in place of the shape `resolve` elects (status
    rule 1, `phase_place_materialise._reelect_zero_observation_sibling`) mints the identity
    the same question electing the stand-in mints, reads the same members and states
    what its answer states (`stated`), and return its Spec. `resolve` runs the
    question with a fresh model double each call. The question must answer through a
    stand-in."""
    first, response = _observed(monkeypatch, resolve)
    state = first.state
    assert state is not None, "the question elects no shape"
    assert state.elected_index != first.elected, "no stand-in answers the question"
    answered = _answered(response)
    states = stated(response, state)
    switched, response = _observed(monkeypatch, resolve, chosen=state.elected_index)
    assert switched.state is not None and switched.elected == state.elected_index
    elected = _answered(response)
    assert bound_slots(elected) == bound_slots(answered)
    assert elected.spec_id == answered.spec_id
    assert read_members(switched.state) == read_members(state)
    assert stated(response, switched.state) == states
    return answered
