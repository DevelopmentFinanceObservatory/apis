"""Elect and memoise each candidate's bound unit for the also-plausible fan-out.

Each candidate decides through `convertibility.decide_spec_unit`, as a resubmit of it does. The memo
saves repeated probes across candidates.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from dfo_apis.search.models.terms.identity import IdentityUnitRequest
from dfo_apis.search.retrieval.plans.elected_dataset import NO_DATASETS, ElectedDatasets
from dfo_apis.search.retrieval.plans.plan_series import PlanYears, plan_window
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.datacommons.sdmx.client import SdmxClient as MaterialiseSdmxClient
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.materialise.facets.candidates import (
    BreadthUnread,
    CoverageAdmission,
    ElectedDataset,
    MemberProbe,
    PendingBreadth,
    PlaceAdmission,
)
from dfo_data_tools.materialise.facets.candidates import UnitRequest as MaterialiseUnitRequest
from dfo_data_tools.materialise.facets.selection import (
    FacetSelection,
)
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.materialise.vocabulary.errors import (
    DefaultFacetUndefinedError,
    FacetNotAvailableError,
    MaterialisationError,
)
from dfo_data_tools.materialise.vocabulary.window import RequestedWindow
from search.engine.region.convertibility import decide_spec_unit, unit_request_for_materialise
from search.engine.region.phase_shared import UNIT_CONVERSION_REFUSALS

# A candidate refused for one of these cannot serve the unit. Every other `MaterialisationError`
# propagates, as on the elected shape.
_DEFINITE_UNIT_REFUSALS = (
    FacetNotAvailableError,
    DefaultFacetUndefinedError,
    *UNIT_CONVERSION_REFUSALS,
)

# The key has everything one candidate's election reads.
type _ProbeKey = tuple[
    tuple[Facet, ...],
    frozenset[tuple[str, frozenset[str]]] | CoverageAdmission,
    tuple[str, ...],
    bool,
    frozenset[tuple[str, int]] | None,
    frozenset[tuple[str, int]] | BreadthUnread | PendingBreadth | None,
]
_CandidateUnitElectionKey = tuple[
    tuple[str, ...],
    frozenset[tuple[str, tuple[str, ...]]],
    tuple[str, ...],
    RequestedWindow,
    MaterialiseUnitRequest,
    tuple[ElectedDataset | None, ...],
    tuple[_ProbeKey | None, ...],
]
_CandidateUnitElectionMemo = dict[
    _CandidateUnitElectionKey,
    Mapping[str, tuple[Mapping[str, FacetSelection], ...]] | MaterialisationError,
]


@dataclass(frozen=True)
class CandidateUnitElections:
    elected: dict[str, tuple[Mapping[str, FacetSelection], ...]]
    refusals: dict[str, MaterialisationError]


def _candidate_unit_elections(
    sv_dcids: Sequence[str],
    *,
    unit_request: IdentityUnitRequest,
    role_bindings: Mapping[str, Sequence[str]],
    declared_roles: tuple[str, ...],
    probes: Mapping[str, MemberProbe] | None,
    years: PlanYears,
    graph: GraphReader,
    sdmx: MaterialiseSdmxClient,
    coverage: CoverageIndex,
    memo: _CandidateUnitElectionMemo,
    deadline: float | None,
    datasets: ElectedDatasets = NO_DATASETS,
) -> CandidateUnitElections:
    """Elect one group across `sv_dcids`: the selections for the members it serves, or a refusal
    under every member.

    A definite refusal is memoised. Any other `MaterialisationError` propagates and memoises
    nothing. A member the group leaves out appears in neither, and the candidate serves the rest.
    """
    if not role_bindings or not sv_dcids:
        return CandidateUnitElections(elected={}, refusals={})
    window = plan_window(years)
    key: _CandidateUnitElectionKey = (
        tuple(sv_dcids),
        frozenset((role, tuple(dcids)) for role, dcids in role_bindings.items()),
        declared_roles,
        window,
        unit_request_for_materialise(unit_request),
        tuple(datasets.get(sv) for sv in sv_dcids),
        tuple(
            _probe_key(probes.get(sv) if probes is not None else None, window) for sv in sv_dcids
        ),
    )
    if key not in memo:
        try:
            memo[key] = decide_spec_unit(
                sv_dcids,
                unit_request=unit_request,
                role_bindings=role_bindings,
                declared_roles=declared_roles,
                years=years,
                graph=graph,
                sdmx=sdmx,
                coverage=coverage,
                probes=probes,
                datasets=datasets,
                deadline=deadline,
            )
        except _DEFINITE_UNIT_REFUSALS as exc:
            memo[key] = exc
    decided = memo[key]
    if isinstance(decided, MaterialisationError):
        return CandidateUnitElections(elected={}, refusals=dict.fromkeys(sv_dcids, decided))
    return CandidateUnitElections(elected=dict(decided), refusals={})


def _probe_key(probe: MemberProbe | None, window: RequestedWindow) -> _ProbeKey | None:
    """`probe` as the election reads it, hashable. A `PendingBreadth` keys without reading."""
    if probe is None:
        return None
    admission = probe.admission
    breadth = probe.breadth_in(window)
    return (
        probe.candidates,
        frozenset(admission.places_by_facet.items())
        if isinstance(admission, PlaceAdmission)
        else admission,
        probe.places,
        probe.every_place,
        frozenset(breadth.items()) if breadth is not None else None,
        probe.variable_breadth
        if probe.variable_breadth is None
        or isinstance(probe.variable_breadth, BreadthUnread | PendingBreadth)
        else frozenset(probe.variable_breadth.items()),
    )
