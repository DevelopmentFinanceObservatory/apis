"""Elect and memoise each candidate's bound unit for the also-plausible fan-out.

Every candidate is one Spec and decides through `convertibility.decide_spec_unit`, the
decision a resubmit of it runs: one group across its members, over its read plan's
probes. The fan-out can include ``max_candidates - 1``
alternates, so shared decisions avoid repeating probes. ``state.unit_elected_selections`` is
not filled yet when the fan-out runs, so this module keeps its memo. ``bound_facets``
stays empty, as in the elected-shape path.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from dfo_apis.search.models.terms.identity import IdentityUnitRequest
from dfo_apis.search.resolve.answer.phase_shared import UNIT_CONVERSION_REFUSALS
from dfo_apis.search.resolve.facets.convertibility import (
    decide_spec_unit,
    unit_request_for_materialise,
)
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

# A candidate refused for one of these reasons cannot serve the unit, so the
# fan-out omits its members and keeps the refusal for the no-survivor answer. Every other
# `MaterialisationError` (an upstream version change, a ceiling that stops the member count,
# members the deployment does not contain, a dataset disagreement) propagates, as it does on the
# elected shape's `decide_spec_unit`. The caller drops an alternate whose election raises a
# dataset disagreement (`candidate_grounding._prepare_candidate_context`).
_DEFINITE_UNIT_REFUSALS = (
    FacetNotAvailableError,
    DefaultFacetUndefinedError,
    *UNIT_CONVERSION_REFUSALS,
)

# Key by what one candidate's election reads: its members, their role/DCID bindings, declared
# roles, the window its years read (`plan_window`), unit request, each member's elected
# dataset, and each member's probe with the probe's observation group counts under that window
# (`_probe_key`). The value is the election or the refusal that ended it. Role/DCID pairs
# distinguish candidates that share entities on different axes. The probes distinguish
# candidates whose read plans give a member different facets.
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
    """One candidate's elections, keyed by the members its group serves, and its refusal,
    keyed by every member, each in member order."""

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
    """Elect one group across the candidate's members, `sv_dcids`: one selection tuple for
    each member the group serves, and, when the election proves the candidate cannot serve
    the unit, its refusal under each member.

    Empty ``role_bindings`` elects nothing. A memo hit skips the decision. The candidate
    decides through ``decide_spec_unit`` over ``probes``, the candidate's read plan probes,
    each member within its elected dataset in ``datasets``. A member the group leaves out is
    absent from ``elected`` and from ``refusals``: the candidate stays, serving the rest. A
    definite refusal (``_DEFINITE_UNIT_REFUSALS``) elects nothing, records the refusal under
    every member and memoises it. Any other ``MaterialisationError`` propagates and memoises
    nothing. The caller passes the request's single coverage index unchanged to every
    decision.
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
    """`probe` as the election reads it, hashable: its candidates, admission, places, observation group
    counts under `window`, and places across the whole variable, or the `PendingBreadth` that
    reads them, which keys without reading and is one object per variable per request."""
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
