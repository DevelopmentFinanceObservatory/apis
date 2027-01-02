"""Read observation previews and attach them, their warnings and coverage evidence to Specs.

A preview reads the plan resolve recorded. Under `latest` every route serves one period for every
`StatVar`, as a mint of the same Spec does, and coverage dates each route the same way. A
scope-defaulted bulk preview serves each variable the places with data in its period.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.parts.warning_codes import DEFLATOR_PROJECTED
from dfo_apis.search.models.spec.coverage import (
    CoverageExact,
)
from dfo_apis.search.models.spec.observations import (
    SpecObservations,
)
from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_apis.search.models.terms.grammar import (
    in_window,
)
from dfo_apis.search.models.terms.identity import (
    IdentityUnitRequest,
)
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient
from dfo_apis.search.retrieval.plans.plan_kinds import ReadPlan
from dfo_data_tools.datacommons.sdmx.client import SdmxClient as MaterialiseSdmxClient
from dfo_data_tools.materialise.facets.selection import FacetSelection
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.materialise.run.finish import (
    deflator_projected_examples,
    deflator_projected_warning,
)
from search.engine.region.observations.bulk_scope import BulkScope
from search.engine.region.observations.fetch import (
    _build_observations,
)
from search.engine.region.observations.party_totals import LeftOutTotals
from search.engine.region.result import FacetAxisFilter

if TYPE_CHECKING:
    from dfo_apis.search.families.series.member_facts import MemberFacts
    from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True, kw_only=True)
class PreviewRead:
    """Everything one answer's observation preview reads, apart from the request's clients.

    Every field is required, so a path that builds one cannot leave an input out. `bulk_places` is
    None for a read that is not scope-defaulted, `years` None for the plan's years, and
    `party_totals` None for an answer that keeps party totals.
    """

    sv_dcids: tuple[str, ...]
    obs_entities: Mapping[str, Sequence[str]]
    plan: ReadPlan | None
    facet_filter: Mapping[str, FacetAxisFilter] | None
    bulk_places: tuple[str, ...] | None
    member_facts: Mapping[str, MemberFacts] | None
    unit_request: IdentityUnitRequest | None
    elected: Mapping[str, tuple[Mapping[str, FacetSelection], ...]] | None
    years: frozenset[int] | None
    party_totals: LeftOutTotals | None


class PreviewBindings(Protocol):
    graph: EngineGraphClient
    sdmx: EngineSdmxClient
    materialise_graph: GraphReader | None
    materialise_sdmx: MaterialiseSdmxClient | None
    rate_cache: RateTableCache | None
    deadline: float | None
    coverage: CoverageSnapshot


def bind_preview_reader(state: PreviewBindings, read: PreviewRead) -> PreviewReader:
    return PreviewReader(
        read=read,
        graph=state.graph,
        sdmx=state.sdmx,
        materialise_graph=state.materialise_graph,
        materialise_sdmx=state.materialise_sdmx,
        rate_cache=state.rate_cache,
        deadline=state.deadline,
        coverage=state.coverage,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class PreviewReader:
    """`read` bound to one request's clients. An answer reads it in a worker thread."""

    read: PreviewRead
    graph: EngineGraphClient
    sdmx: EngineSdmxClient | None
    materialise_graph: GraphReader | None
    materialise_sdmx: MaterialiseSdmxClient | None
    rate_cache: RateTableCache | None
    deadline: float | None
    coverage: CoverageSnapshot

    def observations(self) -> tuple[SpecObservations, Warning | None]:
        read = self.read
        return _build_observations(
            read.plan,
            list(read.sv_dcids),
            read.obs_entities,
            graph=self.graph,
            materialise_graph=self.materialise_graph,
            materialise_sdmx=self.materialise_sdmx,
            facet_filter=read.facet_filter,
            scope=self._scope(),
            sdmx=self.sdmx,
            deadline=self.deadline,
            member_facts=read.member_facts,
            rate_cache=self.rate_cache,
            unit_request=read.unit_request,
            elected=read.elected,
            coverage=self.coverage,
            years=read.years,
            party_totals=read.party_totals,
        )

    def _scope(self) -> BulkScope | None:
        if self.read.bulk_places is None:
            return None
        assert self.sdmx is not None, "a scope-defaulted bulk preview reads through SDMX"
        return BulkScope(places=self.read.bulk_places, sdmx=self.sdmx)


def _deflator_projected_warning(spec_id: str, observations: SpecObservations) -> Warning | None:
    projected = [
        series.conversion
        for series in observations.series
        if series.conversion is not None and series.conversion.projected_count > 0
    ]
    if not projected:
        return None
    rows = sum(record.projected_count for record in projected)
    built = deflator_projected_warning(rows)
    return Warning(
        code=DEFLATOR_PROJECTED,
        severity=built["severity"],
        message=built["message"],
        spec_id=spec_id,
        params={"count": rows, "examples": deflator_projected_examples(projected)},
    )


def _served_outside_planned_years(spec: Spec, observations: SpecObservations) -> int:
    """How many delivered points fall outside the years coverage states.

    Coverage dates come from the index while the preview reads SDMX, and the two can differ.
    """
    window = spec.resolved.coverage.window
    if window is None:
        return 0
    return sum(
        1
        for series in observations.series
        for point in series.points
        if not in_window(point.date, window)
    )


def _attach_observations(
    spec: Spec,
    result: tuple[SpecObservations, Warning | None],
    warnings: list[Warning],
) -> Spec:
    """Attach observations and warnings to a Spec.

    `resolved.facets` stays as grounding built it. Coverage is restamped `observed` only when a
    group was delivered. A `latest` preview that fell back restates the headline at the period
    served.
    """
    observations, warn = result
    if warn is not None:
        warnings.append(warn.model_copy(update={"spec_id": spec.spec_id}))
    if outside := _served_outside_planned_years(spec, observations):
        logger.warning(
            "spec %s delivered %d point(s) outside its coverage window %r: the coverage "
            "index and the observations read disagree",
            spec.spec_id,
            outside,
            spec.resolved.coverage.window,
        )
    extra = _deflator_projected_warning(spec.spec_id, observations)
    if extra is not None:
        warnings.append(extra)
    # `model_copy(update=...)` does not validate field names.
    update: dict[str, object] = {"observations": observations}
    planned, restated = spec.resolved.headline, observations.headline
    if restated is not None and planned is not None:
        # The preview fell back from the planned year, so the headline states the period served.
        # Other year counts stand unless the read contradicts them.
        beside = {
            year: counts
            for year, counts in (planned.recent_parties or {}).items()
            if year not in (planned.year, restated.year)
            and (year < restated.year or restated.year == planned.year)
        }
        update["headline"] = restated.model_copy(update={"recent_parties": beside or None})
    if observations.series and isinstance(spec.resolved.coverage, CoverageExact):
        update["coverage"] = spec.resolved.coverage.model_copy(update={"evidence": "observed"})
    spec = spec.model_copy(update={"resolved": spec.resolved.model_copy(update=update)})
    return spec
