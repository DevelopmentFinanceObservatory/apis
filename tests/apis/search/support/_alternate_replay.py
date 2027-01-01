"""The replay with the election switched: an alternate's identity is the one a question electing it
mints. Both runs read one reply, so neither drafts anything the other lacks.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pytest

from dfo_apis.search.binding import bind as bind_module
from dfo_apis.search.models.parts.warning_codes import ELECTED_SHAPE_NO_DATA
from dfo_apis.search.models.response import DefinitePart, ResolveResponse
from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.search.retrieval.materialise.results import Materialised
from search.engine.region import (
    candidate_admission,
    candidate_collapse,
    phase_election,
    phase_place_materialise,
)
from search.engine.region.result import RegionResult
from search.engine.region.state import ResolveState

type Answer = ResolveResponse | RegionResult


def bound_slots(spec: Spec) -> dict[str | None, dict[str, Any]]:
    return {
        slot.property: slot.binding.model_dump(mode="json")
        for slot in spec.definition.identity.slots
    }


def stated_slots(spec: Spec) -> dict[str | None, str]:
    return {
        filt.key.property.ref if filt.key.property is not None else None: filt.provenance
        for filt in spec.resolved.trace.slot_filters
    }


def read_members(state: ResolveState) -> list[str]:
    assert isinstance(state.mat_result, Materialised), state.mat_result
    return sorted(state.mat_result.sv_dcids)


def _answered(answer: Answer) -> Spec:
    if isinstance(answer, RegionResult):
        assert answer.status == "definite", answer.status
        (spec,) = answer.specs
        return spec
    (part,) = answer.parts
    assert isinstance(part, DefinitePart), part
    return part.spec


def whole_part(answer: Answer, state: ResolveState) -> dict[str, Any]:
    if isinstance(answer, RegionResult):
        served: dict[str, Any] = {
            "status": answer.status,
            "spec_ids": [spec.spec_id for spec in answer.specs],
            "warnings": [
                warning.model_dump(mode="json")
                for warning in answer.warnings
                if warning.code != ELECTED_SHAPE_NO_DATA
            ],
        }
    else:
        (part,) = answer.parts
        served = part.model_dump(mode="json", exclude={"timing_ms"})
        served["warnings"] = [
            warning for warning in served["warnings"] if warning["code"] != ELECTED_SHAPE_NO_DATA
        ]
    return {
        "served": served,
        "scope_records": {
            str(axis): repr(record) for axis, record in state.scope_selection.records.items()
        },
        "requirements": sorted(map(repr, state.requirements)),
        "inferred_facts": sorted(map(repr, state.inferred_facts)),
        "breakdown": repr(state.breakdown),
        "breakdown_shape": None if state.breakdown_shape is None else state.breakdown_shape.label,
        "slot_defaults": sorted(state.slot_defaults),
        "text_recognized": sorted(state.text_recognized_properties),
        "grouped": sorted(state.grouped_properties),
        "defaulted": sorted(state.defaulted_properties),
        "measure_elected": sorted(state.measure_elected_properties),
        "measure_dropped_axes": sorted(state.measure_dropped_axes),
        "measure_elected_partition": repr(state.measure_elected_partition),
    }


@dataclass
class _Run:
    state: ResolveState | None = None
    elected: int | None = None
    specs: dict[int, Spec] = field(default_factory=dict)
    dropped: dict[int, str] = field(default_factory=dict)


def _planned_alternates(state: ResolveState, alt_indices: list[int]) -> set[int]:
    plan = state.status_plan
    named = {
        *(alternative.index for alternative in plan.rivals),
        *plan.equivalents,
        *plan.stand_ins,
        *plan.riders,
        *alt_indices,
    }
    return {
        index
        for index in named
        if index != state.elected_index
        and index not in plan.twins
        and index not in state.breakdown_rivals
    }


def observed(
    monkeypatch: pytest.MonkeyPatch,
    resolve: Callable[[], Answer],
    *,
    chosen: int | None = None,
    single_shape: bool = True,
) -> tuple[_Run, Answer]:
    run = _Run()
    materialised: dict[int, Any] = {}
    with monkeypatch.context() as patch:
        elect = phase_election._elect

        def recording_elect(state: ResolveState) -> None:
            elect(state)
            # A stand-in is elected on a fork of the part, so the part's first election is the one
            # recorded.
            if run.state is not None:
                return
            run.state = state
            run.elected = state.elected_index
            if chosen is not None and single_shape:
                state.force_single_shape_path = True

        patch.setattr(phase_election, "_elect", recording_elect)

        admission = phase_place_materialise._plan_admission

        def recording_admission(state: ResolveState) -> Any:
            plan = admission(state)
            for index in _planned_alternates(state, plan.alt_indices):
                planned = phase_place_materialise.alternate_plan(state, index)
                if isinstance(planned, phase_place_materialise.Drop):
                    run.dropped[index] = planned.reason
            return plan

        patch.setattr(phase_place_materialise, "_plan_admission", recording_admission)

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
    first, _response = observed(monkeypatch, resolve)
    state = first.state
    assert state is not None, "the question elects no shape"
    assert not first.dropped, first.dropped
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
        switched, response = observed(monkeypatch, resolve, chosen=index)
        assert switched.state is not None and switched.state.elected_index == index
        elected = _answered(response)
        alternate = first.specs[index]
        assert bound_slots(elected) == bound_slots(alternate), index
        assert stated_slots(elected) == stated_slots(alternate), index
        assert elected.spec_id == alternate.spec_id, index
    return {index: first.specs[index] for index in derived}


def assert_stand_in_replays(monkeypatch: pytest.MonkeyPatch, resolve: Callable[[], Answer]) -> Spec:
    first, response = observed(monkeypatch, resolve)
    state = first.state
    assert state is not None, "the question elects no shape"
    assert not first.dropped, first.dropped
    assert state.elected_index != first.elected, "no stand-in answers the question"
    answered = _answered(response)
    states = whole_part(response, state)
    # The switched run keeps alternates and breakdown candidates, so a family with no total drops a
    # breakdown without data and states `family_total_absent`, as the stand-in's answer must.
    switched, response = observed(
        monkeypatch, resolve, chosen=state.elected_index, single_shape=False
    )
    assert switched.state is not None and switched.elected == state.elected_index
    elected = _answered(response)
    assert bound_slots(elected) == bound_slots(answered)
    assert elected.spec_id == answered.spec_id
    assert read_members(switched.state) == read_members(state)
    assert whole_part(response, switched.state) == states
    return answered
