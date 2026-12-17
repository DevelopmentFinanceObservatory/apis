"""The replay with the election switched: an alternate's identity is the one a question
electing it mints.

`assert_alternates_replay` runs a question once and, for each alternate it offers that
settles the reply on its own shape (`alternate_plans._walk_plan`: neither a
registry twin, a breakdown of the elected shape nor a direction rival), runs it again with
the same reply, its election switched to the alternate's capped-shape index
(`bind.ground_bind_output`) and the part kept to the one shape it elects
(`ResolveState.force_single_shape_path`). Each switched run's answer binds the codes the
alternate's Spec binds on every slot, states each slot as coming from where the switched
run's does (`stated_slots`), under the same `spec_id`. `assert_stand_in_replays`
does the same for a stand-in that answers in place of an elected shape with no data, with
the switched run offering what a question electing the stand-in offers, and asserts that
both runs read the same members. Neither run drafts anything the other
lacks: both read one reply. In both, no alternate the status plan names or the candidate
budget admits has a plan that drops it (`alternate_plans.alternate_plan`). A stand-in's answer also states the whole part the switched
run's states, save its timings and the warning that the elected shape had no data
(`whole_part`).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pytest

from dfo_apis.search.binding import bind as bind_module
from dfo_apis.search.models.doors.response import DefinitePart, ResolveResponse
from dfo_apis.search.models.parts.warning_codes import ELECTED_SHAPE_NO_DATA
from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.search.resolve.answer.candidates import (
    admission as candidate_admission,
)
from dfo_apis.search.resolve.answer.candidates import (
    alternate_plans,
    phase_place_materialise,
    place_bindings,
)
from dfo_apis.search.resolve.answer.candidates import (
    collapse as candidate_collapse,
)
from dfo_apis.search.resolve.election import phase_election, vetted_reply
from dfo_apis.search.resolve.grounding.state import ResolveState
from dfo_apis.search.resolve.records.result import RegionResult
from dfo_apis.search.retrieval.materialise.results import Materialised

type Answer = ResolveResponse | RegionResult
"""What a question's run returns: a response of one part, or the part's region result."""


def bound_slots(spec: Spec) -> dict[str | None, dict[str, Any]]:
    """Each slot of `spec`'s identity, by its property, as its binding states it."""
    return {
        slot.property: slot.binding.model_dump(mode="json")
        for slot in spec.definition.identity.slots
    }


def stated_slots(spec: Spec) -> dict[str | None, str]:
    """Where each slot of `spec` came from, by its property, as its trace states it
    (`ResolvedFilter.provenance`): the binder, the query's text, a grouping, the measure
    election or a declared default."""
    return {
        filt.key.property.ref if filt.key.property is not None else None: filt.provenance
        for filt in spec.resolved.trace.slot_filters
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


def whole_part(answer: Answer, state: ResolveState) -> dict[str, Any]:
    """What a run answering with one shape states, save its timings and the warning a
    stand-in adds for the elected shape's missing data: the part as the response serves it,
    with its spec_ids, candidate set, warnings, departures and assumptions, and beside it
    the part's scope selection records, requirements, inferred departures, breakdown and
    the marks that say where each slot came from (`ResolveState.slot_defaults`,
    `text_recognized_properties`, `grouped_properties`, `defaulted_properties`,
    `measure_elected_properties` and the measure election's dropped axes and partition)."""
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
    """What one run of the question shows: its state, the capped-shape index it elected
    before any stand-in replaced the elected shape, and each alternate it materialised with
    data by capped-shape index, with the Spec its candidate grounds to."""

    state: ResolveState | None = None
    elected: int | None = None
    specs: dict[int, Spec] = field(default_factory=dict)
    # Each alternate the status plan names or the candidate budget admits that settles on
    # its own reading and whose plan drops it (`alternate_plans.alternate_plan`),
    # with the reason, over every admission plan the run made.
    dropped: dict[int, str] = field(default_factory=dict)


def _planned_alternates(state: ResolveState, alt_indices: list[int]) -> set[int]:
    """The indices the status plan names and the candidate budget admits that settle on
    their own reading: no registry twin, breakdown of the elected shape or the elected
    shape itself."""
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
    """Run `resolve` once, recording its state and each alternate's Spec; with `chosen`,
    the reply elects the capped shape at that index, and with `single_shape` as well the
    part offers no alternate (`ResolveState.force_single_shape_path`)."""
    run = _Run()
    materialised: dict[int, Any] = {}
    with monkeypatch.context() as patch:
        elect = vetted_reply._elect

        def recording_elect(state: ResolveState) -> None:
            elect(state)
            # A stand-in is elected afresh on a fork of the part, which elects again
            # (`phase_place_materialise._replayed_election`), and adopted onto the part, so
            # the part's own first election is the one recorded.
            if run.state is not None:
                return
            run.state = state
            run.elected = state.elected_index
            if chosen is not None and single_shape:
                state.force_single_shape_path = True

        patch.setattr(phase_election, "_elect", recording_elect)

        admission = alternate_plans._plan_admission

        def recording_admission(state: ResolveState) -> Any:
            plan = admission(state)
            for index in _planned_alternates(state, plan.alt_indices):
                planned = alternate_plans.alternate_plan(state, index)
                if isinstance(planned, alternate_plans.Drop):
                    run.dropped[index] = planned.reason
            return plan

        patch.setattr(phase_place_materialise, "_plan_admission", recording_admission)
        patch.setattr(place_bindings, "_plan_admission", recording_admission)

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
    """Assert that the stand-in answering in place of the shape `resolve` elects (status
    rule 1, `phase_place_materialise._reelect_zero_observation_sibling`) mints the identity
    the same question electing the stand-in mints, reads the same members and states
    the whole part its answer states (`whole_part`), and return its Spec. `resolve` runs
    the question with a fresh model double each call. The question must answer through a
    stand-in."""
    first, response = observed(monkeypatch, resolve)
    state = first.state
    assert state is not None, "the question elects no shape"
    assert not first.dropped, first.dropped
    assert state.elected_index != first.elected, "no stand-in answers the question"
    answered = _answered(response)
    states = whole_part(response, state)
    # The switched run is the question electing the stand-in as it stands, alternates and
    # breakdown candidates included, so a family with no total drops a breakdown without
    # data and states `family_total_absent` as the stand-in's answer must.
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
