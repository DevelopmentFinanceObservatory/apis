"""Resolve a resubmitted identity through the standard promote path.

Elect the identity's members as the Datasets mint does, re-read their arcs, and
promote them. `_PROMOTE_PHASES` fixes the execution order.
"""

from __future__ import annotations

import contextlib
import dataclasses
from collections.abc import Callable
from typing import TYPE_CHECKING

from dfo_spec_kit.identity import IdentityError

from dfo_apis.search.families.values.bound_values import RoleClassWalks
from dfo_apis.search.families.values.walked_members import ResubmitWalk
from dfo_apis.search.models.doors.request import ResubmitIdentityPayload
from dfo_apis.search.models.spec.spec_id import identity_spec_id
from dfo_apis.search.resolve.election.requirements import with_requirement_departures
from dfo_apis.search.resolve.grounding.related_read import settle_pending_related
from dfo_apis.search.resolve.grounding.resubmit_request import (
    emptied_unit_refusal,
    identity_unit_held_reads,
)
from dfo_apis.search.resolve.places.place_roles import place_order
from dfo_apis.search.resolve.records.envelope import now_ms
from dfo_apis.search.resolve.records.phase_timing import book_unbooked_time, booked_ms
from dfo_apis.search.resolve.records.result import RegionResult, with_departure_facts
from dfo_apis.search.resolve.resubmit.finalize import _phase_finalize
from dfo_apis.search.resolve.resubmit.ground import _phase_ground_build
from dfo_apis.search.resolve.resubmit.materialise import _phase_materialise
from dfo_apis.search.resolve.resubmit.steps.bindings import _phase_build_bindings
from dfo_apis.search.resolve.resubmit.steps.edits import _phase_detect_edits
from dfo_apis.search.resolve.resubmit.steps.places import _phase_where_places
from dfo_apis.search.resolve.resubmit.steps.reread import _phase_reread_arcs
from dfo_apis.search.resolve.resubmit.steps.shape import _phase_build_shape
from dfo_apis.search.resolve.resubmit.steps.state import _PromoteState
from dfo_apis.search.resolve.resubmit.steps.survivors import _phase_resolve_survivors
from dfo_apis.search.resolve.resubmit.steps.validate import _phase_validate
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient
from dfo_apis.search.runtime.config import settings
from dfo_data_tools.indexes.binding.catalogue import UnitEmptied
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot

if TYPE_CHECKING:
    # These imports stay type-only to avoid the options/population/validation cycle.
    from dfo_apis.search.models.terms.identity import BaseIdentity
    from dfo_apis.search.resolve.options.place_options import PlaceOptionsPool
    from dfo_apis.search.resolve.options.population_memo import OptionsPopulationMemo
    from dfo_apis.search.scope.composite import CompositeMint
    from dfo_data_tools.datacommons.sdmx.client import SdmxClient as MaterialiseSdmxClient
    from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
    from dfo_data_tools.materialise.reads.graph import GraphReader


def _resolve_standard_promote(
    inp: ResubmitIdentityPayload,
    graph: EngineGraphClient,
    *,
    sdmx: EngineSdmxClient,
    include_option_coverage: bool = False,
    stream_slot_options: bool = False,
    include_observations: bool = False,
    stream_observations: bool = False,
    materialise_graph: GraphReader | None = None,
    materialise_sdmx: MaterialiseSdmxClient | None = None,
    deadline: float | None = None,
    full_read_deadline: float | None = None,
    rate_cache: RateTableCache | None = None,
    population_memo: OptionsPopulationMemo | None = None,
    place_options_pool: PlaceOptionsPool | None = None,
    coverage: CoverageSnapshot,
    composite: CompositeMint | None = None,
    preview_years: frozenset[int] | None = None,
) -> RegionResult:
    """Resolve a resubmit from the identity alone, its Spec minted as `composite` where one
    is given (`spec_build.build_spec`), its preview reading rows in `preview_years` where set
    (`fetch._build_observations`) and every phase before it electing under the identity's
    window.

    The identity's members are elected as the Datasets mint elects them
    (`promote_reread._elected_members`): the release's code index for a named measure family or
    an identity it decides, else the mint's graph walk, with its first page under
    `deadline` and its full read of a deep-root family under `full_read_deadline`, which
    defaults to `deadline`. A walk that ran the full read moves every later phase to
    `full_read_deadline`. An election that settles no member returns `no_data`. A family
    too broad to settle returns the `scope_too_broad` part. A walk past its deadline or a
    failed graph read raises. Multiple five-tuples raise `request_invalid`. Shape
    mismatches raise `shape_mismatch`. Provider refs on standard shapes raise
    `role_incompatible` (422). Absent observationAbout or provider refs raise
    `invalid_role_ref` (422).

    The result's `timing_by_step` books each phase's time that its steps left out
    under `phase_<name>` (`phase_timing.book_unbooked_time`), so its steps sum to the
    pass's wall time. The result's `reads_deadline` is the bound its later phases ran to. A
    read a phase swallows is noted as lost (`degraded_reads.note_degraded_read`), and
    `resolve_spec_resubmit` marks the region `degraded`.
    """
    state = _PromoteState(
        inp=inp,
        graph=graph,
        sdmx=sdmx,
        deadline=deadline,
        include_option_coverage=include_option_coverage,
        stream_slot_options=stream_slot_options,
        include_observations=include_observations,
        stream_observations=stream_observations,
        materialise_graph=materialise_graph,
        materialise_sdmx=materialise_sdmx,
        rate_cache=rate_cache,
        population_memo=population_memo,
        place_options_pool=place_options_pool,
        coverage=coverage,
        composite=composite,
        preview_years=preview_years,
        role_class_walks=(
            RoleClassWalks(
                materialise_graph,
                resubmit=ResubmitWalk(
                    subject_ceiling=settings().resubmit_subject_ceiling,
                    full_read_deadline=(
                        full_read_deadline if full_read_deadline is not None else deadline
                    ),
                    spec_id=_walk_spec_id(inp.identity),
                ),
            )
            if materialise_graph is not None
            else None
        ),
    )

    unbooked: dict[str, int] = {}
    held_reads = contextlib.ExitStack()
    holding = False
    emptied: UnitEmptied | None = None
    try:
        for phase in _PROMOTE_PHASES:
            # Every phase after the member election reads under the identity's unit constraint
            # over the members it elected (`identity_unit_held_reads`).
            if state.stat_var_dcids and not holding:
                holding = True
                emptied = held_reads.enter_context(
                    identity_unit_held_reads(
                        state.inp.identity.facets, members=state.stat_var_dcids
                    )
                )
            t0, booked_before = now_ms(), booked_ms(state)
            try:
                result = phase(state)
            finally:
                # Every `_PROMOTE_PHASES` entry is a plain function, but `Callable` hides
                # its `__name__`.
                name = phase.__name__.removeprefix("_phase_")  # ty: ignore[missing-attribute]
                book_unbooked_time(
                    state,
                    unbooked,
                    f"phase_{name}",
                    elapsed=now_ms() - t0,
                    booked=booked_ms(state) - booked_before,
                )
            if result is not None:
                if result.status == "no_data" and result.no_data_reason == "no_observations":
                    refusal = emptied_unit_refusal(
                        _read_places(state), state.stat_var_dcids, emptied
                    )
                    if refusal is not None:
                        raise refusal
                # Include timings from phases that returned early, the departures of the
                # posted values the answer leaves unapplied (`with_requirement_departures`),
                # and the departures raised beside the warnings the result keeps. A resubmit posts no words for any
                # entity, so its departures quote none (`RegionResult.entity_words`) and it
                # states no reading of them (`RegionResult.entity_readings`).
                return with_departure_facts(
                    with_requirement_departures(
                        dataclasses.replace(
                            result,
                            timing_by_step=dict(state.timing),
                            entity_words=None,
                            entity_readings={},
                            reads_deadline=state.deadline,
                        ),
                        state.requirements,
                        state.judgement,
                    ),
                    state.departure_facts,
                )
        raise AssertionError("_phase_finalize is terminal")
    finally:
        # Grounding starts the related-measures reads and only finalisation takes them, so
        # however the pass ends it waits for them here, and none outlives the answer.
        try:
            settle_pending_related(state.related_read)
        finally:
            held_reads.close()


def _read_places(state: _PromoteState) -> list[str]:
    """The places the resubmit's read resolved (`PlaceContext.roles`), none before the place
    phase ran."""
    if state.place is None:
        return []
    return place_order(dcid for dcid, _role in state.place.roles.roles)


def _walk_spec_id(definition: BaseIdentity) -> str | None:
    """The posted identity's spec id, which names its member walk in the walk's log line.
    None when the identity does not hash. The resubmit refuses it later, and the log line
    names no id."""
    with contextlib.suppress(IdentityError):
        return identity_spec_id(definition)
    return None


# Phases run in tuple order and stop at the first RegionResult. Validation,
# binding, and place phases raise `EngineInputError` on refusal. Reread returns
# the election's refusal: `variable_not_resolved`, `no_matching_slice`,
# `role_signature_incompatible`, or the `scope_too_broad` part. Shape building can
# return `role_signature_incompatible`, `variable_not_resolved` or `scope_too_broad`.
# Binding reads no graph data. The place phase returns `role_incompatible`.
# Materialisation returns the draft's no-data reason or `variable_not_resolved`, and
# raises `open_role_unavailable` for an open role of the identity its answer does not serve.
# Grounding returns
# `qualifier_not_bound` for a posted value the answer unbound, `no_observations`
# (`NO_MEMBER_HAS_DATA_AT_PLACE`) or `no_matching_slice`
# (`NO_MEMBER_ASSERTS_BOUND_PROPERTIES`). It can refuse facet/unit bindings with
# `facet_not_available`, `facet_binding_unsupported`, `recipe_not_declared`,
# `rate_coverage_gap`, or `request_invalid`. Missing required clients raise
# `EngineInfraError`. Finalize returns `no_observations` for empty windows.
_PROMOTE_PHASES: tuple[Callable[[_PromoteState], RegionResult | None], ...] = (
    _phase_validate,
    _phase_reread_arcs,
    _phase_detect_edits,
    _phase_resolve_survivors,
    _phase_build_shape,
    _phase_build_bindings,
    _phase_where_places,
    _phase_materialise,
    _phase_ground_build,
    _phase_finalize,
)
