"""Materialise the alternates the status rule offers beside the elected shape."""

from __future__ import annotations

import asyncio
import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass, field

from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.parts.warning_codes import ALTERNATES_UNEVALUATED
from dfo_apis.search.retrieval.materialise.results import Materialised
from dfo_apis.search.runtime.degraded_reads import carry
from search.engine.region.availability import reading_key
from search.engine.region.candidates import (
    _Alternate,
    _Candidate,
    _materialise_alt_shapes,
)
from search.engine.region.phase_place_materialise import (
    _plan_admission,
    _plan_status,
    _read_alternates_presence,
    _unsettled_places,
    _walked_alternates,
    ready_alternate_plans,
)
from search.engine.region.state import AlternateUnevaluatedReason, ResolveState

_UNEVALUATED_MESSAGES: dict[AlternateUnevaluatedReason, str] = {
    "no_capacity": (
        "Another reading of this question could not be checked because the service was at "
        "capacity, so this answer may not be the only one."
    ),
    "upstream_error": (
        "Another reading of this question could not be checked because a data source "
        "failed, so this answer may not be the only one."
    ),
    "timed_out": (
        "Another reading of this question could not be checked because a data source timed "
        "out, so this answer may not be the only one."
    ),
}


@dataclass(frozen=True)
class _AlternatesAdmission:
    """Each attempted alternate is admitted (has data), rejected (no data) or unevaluated. Unread
    data is no evidence against an unevaluated one: it is not offered and the answer states it.
    """

    admitted: list[_Candidate] = field(default_factory=list)
    rejected: list[int] = field(default_factory=list)
    unevaluated: dict[int, AlternateUnevaluatedReason] = field(default_factory=dict)
    candidate_budget_truncated: bool = False
    # A capped alternate blocks the candidate path, and `state.mat_result` has its refusal.
    blocked: bool = False

    @property
    def evaluated(self) -> bool:
        return bool(self.admitted or self.rejected)


async def _materialise_candidates(
    state: ResolveState, indices: list[int], *, group: Sequence[int]
) -> tuple[dict[int, _Candidate], dict[int, AlternateUnevaluatedReason], frozenset[int], bool]:
    """Materialise the capped shapes at `indices`: those with data, those unevaluated with reasons,
    those over the place bound, and whether a capped shape blocked the fan-out.

    A stand-in is taken as re-election materialised it. The rest elect their role class first, so
    the presence read and place context belong to the shape each is answered through. A shape over
    the bound on a Spec's places is dropped unread.
    """
    candidates = {i: state.sibling_candidates[i] for i in indices if i in state.sibling_candidates}
    walked = await _walked_alternates(
        state,
        {i: state.capped_shapes[i] for i in indices if i not in candidates},
        elected_has_data=state.elected_has_data,
    )
    shapes = {
        i: (alternate.shape, alternate.alternate.bindings, alternate.roles)
        for i, alternate in walked.items()
    }
    unevaluated = await _read_alternates_presence(state, shapes, group=group)
    unread = [i for i in walked if i not in unevaluated]
    over_bound: frozenset[int] = frozenset()
    if unread:
        places = await _unsettled_places(
            state,
            [(walked[i].shape, walked[i].alternate.bindings, walked[i].roles) for i in unread],
            state.default_presence,
        )
        refused: list[_Alternate] = []
        read = await asyncio.to_thread(
            _materialise_alt_shapes,
            [walked[i].alternate for i in unread],
            identity_version=state.identity_version,
            places=places,
            over_bound=refused,
            presence=state.default_presence,
            named_place_dcids=state.standard_place_dcids,
            graph=state.graph,
            sdmx=state.sdmx,
            date_request=state.date_request,
            deadline=state.deadline,
            coverage=state.coverage,
            selection=state.scope_selection,
            operations=state.operations,
            excluded=state.excluded_sources,
        )
        for record in read.consulted:
            carry(record)
        over_bound = frozenset(
            i for i in unread if any(walked[i].alternate is alternate for alternate in refused)
        )
        if read.blocking is not None:
            # Keeps the ambiguous refusal intact whatever the candidate order.
            state.mat_result = read.blocking
            return {}, unevaluated, over_bound, True
        # The role-class election can replace a shape, so a result maps back by its reading.
        index_of = {reading_key(walked[i].shape, walked[i].alternate.bindings): i for i in unread}
        candidates.update(
            {index_of[reading_key(cand.shape, cand.bindings)]: cand for cand in read.candidates}
        )
    return (
        {
            i: dataclasses.replace(candidates[i], basis=state.offer_bases.get(i))
            for i in indices
            if i in candidates
        },
        unevaluated,
        over_bound,
        False,
    )


def alternates_unevaluated_warning(reason: AlternateUnevaluatedReason) -> Warning:
    return Warning(
        code=ALTERNATES_UNEVALUATED, severity="info", message=_UNEVALUATED_MESSAGES[reason]
    )


async def admit_alternates(state: ResolveState) -> _AlternatesAdmission:
    """Materialise the alternates the status rule offers, and set `state.elected_has_data` for
    collapse.

    The status rule is planned again first, and the guards and budget apply before any read, so a
    rejected alternate's failed read cannot reach the answer. When a presence read does not
    complete, its alternates are unevaluated and the elected answer is served with
    `alternates_unevaluated`.
    """
    state.elected_has_data = (
        isinstance(state.mat_result, Materialised) and state.mat_result.has_data
    )
    await ready_alternate_plans(state)
    state.status_plan = await _plan_status(state)
    plan = _plan_admission(state)
    alt_indices = plan.alt_indices
    # Recorded so `CandidateSet.truncated` reflects it even if assembly keeps fewer.
    candidate_budget_truncated = len(plan.eligible) > len(alt_indices)

    admitted: dict[int, _Candidate] = {}
    unevaluated: dict[int, AlternateUnevaluatedReason] = {}
    evaluated: list[int] = []
    if alt_indices:
        admitted, unevaluated, over_bound, blocked = await _materialise_candidates(
            state, alt_indices, group=alt_indices
        )
        if blocked:
            return _AlternatesAdmission(unevaluated=unevaluated, blocked=True)
        evaluated = [i for i in alt_indices if i not in unevaluated and i not in over_bound]
    return _AlternatesAdmission(
        admitted=list(admitted.values()),
        rejected=[i for i in evaluated if i not in admitted],
        unevaluated=unevaluated,
        candidate_budget_truncated=candidate_budget_truncated,
    )
