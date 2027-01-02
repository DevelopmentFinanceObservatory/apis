"""Read a stored definition through its phases, in `_DEFINITION_PHASES` order."""

from __future__ import annotations

import contextlib
import dataclasses
from collections.abc import Callable
from typing import TYPE_CHECKING

from dfo_spec_kit.identity import IdentityError

from dfo_apis.search.families.values.bound_values import RoleClassWalks
from dfo_apis.search.families.values.walked_members import ResubmitWalk
from dfo_apis.search.models.spec.spec_id import identity_spec_id
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.errors import raise_if
from dfo_apis.stores.specs.issued import IdentityVersion
from dfo_data_tools.indexes.binding.catalogue import UnitEmptied
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from search.engine.envelope import now_ms
from search.engine.region.definition_bindings import _phase_build_bindings
from search.engine.region.definition_edits import _phase_detect_edits
from search.engine.region.definition_finalize import _phase_finalize
from search.engine.region.definition_ground import _phase_ground_build
from search.engine.region.definition_materialise import _phase_materialise
from search.engine.region.definition_places import _phase_where_places
from search.engine.region.definition_request import (
    DefinitionPayload,
    emptied_unit_refusal,
    identity_unit_held_reads,
)
from search.engine.region.definition_reread import _phase_reread_arcs
from search.engine.region.definition_shape import _phase_build_shape
from search.engine.region.definition_state import _DefinitionState
from search.engine.region.definition_survivors import _phase_resolve_survivors
from search.engine.region.definition_validate import _phase_validate
from search.engine.region.phase_timing import book_unbooked_time, booked_ms
from search.engine.region.place_roles import place_order
from search.engine.region.related_read import settle_pending_related
from search.engine.region.requirements import with_requirement_departures
from search.engine.region.result import RegionResult, with_departure_facts

if TYPE_CHECKING:
    # Type-only to avoid the options, population and validation cycle.
    from dfo_apis.search.models.terms.identity import BaseIdentity
    from dfo_apis.search.scope.composite import CompositeMint
    from dfo_apis.stores.specs.definition_plan import DefinitionPlan
    from dfo_data_tools.datacommons.sdmx.client import SdmxClient as MaterialiseSdmxClient
    from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
    from dfo_data_tools.materialise.reads.graph import GraphReader


def _read_by_phases(
    inp: DefinitionPayload,
    graph: EngineGraphClient,
    *,
    identity_version: IdentityVersion,
    sdmx: EngineSdmxClient,
    include_option_coverage: bool = False,
    include_observations: bool = False,
    materialise_graph: GraphReader | None = None,
    materialise_sdmx: MaterialiseSdmxClient | None = None,
    deadline: float | None = None,
    full_read_deadline: float | None = None,
    rate_cache: RateTableCache | None = None,
    coverage: CoverageSnapshot,
    composite: CompositeMint | None = None,
    definition_plan: DefinitionPlan | None = None,
    preview_years: frozenset[int] | None = None,
) -> RegionResult:
    """Resolve a resubmit from the identity alone.

    Members are elected as the Datasets mint elects them. A walk that ran the full read moves every
    later phase to `full_read_deadline`, which the result's `reads_deadline` states. A swallowed
    read is noted as lost.

    Raises:
        EngineInputError: the identity does not fit its members, or names refs or roles they do not
            take.
    """
    state = _DefinitionState(
        identity_version=identity_version,
        inp=inp,
        graph=graph,
        sdmx=sdmx,
        deadline=deadline,
        include_option_coverage=include_option_coverage,
        include_observations=include_observations,
        materialise_graph=materialise_graph,
        materialise_sdmx=materialise_sdmx,
        rate_cache=rate_cache,
        coverage=coverage,
        composite=composite,
        definition_plan=definition_plan,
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
        for phase in _DEFINITION_PHASES:
            # Every phase after member election reads under the identity's unit constraint.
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
                # `Callable` hides `__name__`.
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
                    raise_if(
                        emptied_unit_refusal(_read_places(state), state.stat_var_dcids, emptied)
                    )
                # Departures quote no words, since no question gave any.
                return with_departure_facts(
                    with_requirement_departures(
                        dataclasses.replace(
                            result,
                            timing_by_step=dict(state.timing),
                            entity_words=None,
                            reads_deadline=state.deadline,
                        ),
                        state.requirements,
                        state.judgement,
                    ),
                    state.departure_facts,
                )
        raise AssertionError("_phase_finalize is terminal")
    finally:
        # Only finalisation takes the related-measures reads, so wait for them here.
        try:
            settle_pending_related(state.related_read)
        finally:
            held_reads.close()


def _read_places(state: _DefinitionState) -> list[str]:
    if state.place is None:
        return []
    return place_order(dcid for dcid, _role in state.place.roles.roles)


def _walk_spec_id(definition: BaseIdentity) -> str | None:
    """The posted identity's spec id for the walk's log line, None when it does not hash."""
    with contextlib.suppress(IdentityError):
        return identity_spec_id(definition)
    return None


# Phases run in order and stop at the first `RegionResult`. Validation, binding and place phases
# raise `EngineInputError` on refusal.
_DEFINITION_PHASES: tuple[Callable[[_DefinitionState], RegionResult | None], ...] = (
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
