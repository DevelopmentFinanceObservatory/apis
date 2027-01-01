"""Materialise result types."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import TYPE_CHECKING

from dfo_apis.search.models.spec.coverage import Coverage, Headline
from dfo_apis.search.models.terms.vocab import NoDataReason
from dfo_apis.search.retrieval.plans.read_plan import preview_years
from dfo_data_tools.datacommons.graph.wire.facets import Facet

if TYPE_CHECKING:
    from dfo_apis.search.families.series.member_facts import MemberFacts
    from dfo_apis.search.models.terms.identity import IdentityFacetBinding
    from dfo_apis.search.retrieval.clients.sdmx import RoleFacetCandidate
    from dfo_apis.search.retrieval.materialise.role_scope import DiscoveredScope
    from dfo_apis.search.retrieval.plans.coverage import CoverageForm
    from dfo_apis.search.retrieval.plans.plan_kinds import ReadPlan
    from dfo_apis.search.retrieval.plans.plan_series import PlanYears
    from dfo_apis.search.retrieval.plans.read_plan import WindowGap
    from dfo_data_tools.materialise.reads.place_scope import DefaultPlaceScope
    from dfo_data_tools.platform.vocabulary.roles import RoleAxis

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MemberPopulation:
    """The population behind a resolve's `sv_dcids`.

    `admitted` counts members the bindings allow before observation probes, and `confirmed` those
    with observations, equal to `admitted` when no probe runs. `exact` False makes `admitted` a
    lower bound, and a member digest requires it True. `confirmed_exact` is False when the probe
    stopped early, so `confirmed` counts only the members read.
    """

    admitted: int
    admitted_dcids: tuple[str, ...]
    confirmed: int
    exact: bool
    confirmed_exact: bool = True

    @property
    def member_count_exact(self) -> bool:
        return self.exact and self.confirmed_exact


@dataclass(frozen=True)
class FamilyTotalAbsent:
    """A named member that is not its family's total, or a family with no total shown by one
    breakdown.

    `total` is None when the family has none. `places` is empty when no probe ran. `in_years_asked`
    means the plan read a year range, so the total can have data in other years. `breakdown` is
    empty when the result names one member.
    """

    total: str | None
    shown: str
    places: tuple[str, ...]
    in_years_asked: bool = False
    breakdown: tuple[str, ...] = ()


@dataclass
class Materialised:
    sv_dcids: list[str]
    has_data: bool
    coverage: Coverage
    # Confirmed facets per `StatVar`, served or not, for unit elections and refusals. No answer
    # states sources or dates from them, only from the facets its plan serves.
    facets_by_sv: dict[str, list[Facet]] | None = None
    # Built once at resolve time and read by coverage, headline, preview and cited sources.
    read_plan: ReadPlan | None = None
    # Lets a filtered answer state coverage the same way.
    coverage_form: CoverageForm | None = None
    # None if unassessed.
    destination_confirmed: set[str] | None = None
    # None means unassessed.
    available_at_place: bool | None = None
    family_total_absent: FamilyTotalAbsent | None = None
    # Data at the place outside the requested years, which answers `no_observations`.
    window_gap: WindowGap | None = None
    # The live role refresh failed or exceeded its cap.
    role_declaration_unverified: bool = False
    # Role path: the members are recalled ones the mint's member walk did not settle.
    membership_unverified: bool = False
    # Before facet filters.
    facets_by_entity: dict[str, list[Facet]] | None = None
    # A filtered answer lists the filtered plan's. None when no scope was defaulted.
    scope_member_dcids: list[str] | None = None
    # Unsettled when any member's scope is, so a resubmit derives the same one.
    default_scope: DefaultPlaceScope | None = None
    discovered_scope: DiscoveredScope | None = None
    # Empty lists mean no coverage row.
    role_index_by_sv: dict[str, list[RoleFacetCandidate]] | None = None
    also_defaulted_axis: RoleAxis | None = None
    open_origin_dcids: frozenset[str] | None = None
    # The newest year of any member ahead of the elected one. A trailing answer's range starts after
    # it, so a resubmit of the range elects the same member.
    passed_over_newest_year: int | None = None
    # Each confirmed member's facets, so a trailing answer counts members as a resubmit would.
    confirmed_facets: Mapping[str, list[Facet]] | None = None
    # Open axes the elected members declare, which the identity states as open roles.
    open_axes: frozenset[RoleAxis] = frozenset()
    # None on values built outside a resolver.
    member_facts: dict[str, MemberFacts] | None = None
    # None on caller-built results.
    population: MemberPopulation | None = None
    headline: Headline | None = None
    coverage_stamp: str | None = None

    @property
    def preview_years(self) -> PlanYears:
        return preview_years(self.read_plan)

    @property
    def served_members(self) -> Sequence[str]:
        return self.population.admitted_dcids if self.population is not None else self.sv_dcids


@dataclass
class UnsupportedDraft:
    """Refusal for a valid request whose discovered scope exceeds a bound."""

    code: str  # "scope_too_broad"
    pointer: str
    detail: str
    # Tied to the refusal so its pointer resolves in the response.
    facets: dict[str, IdentityFacetBinding] | None = None


@dataclass
class NoDataDraft:
    """Named no-data outcome from the materialise stage."""

    reason: NoDataReason
    sv_dcids: list[str] | None = None
    # Set when confirmation finds no data, so a refusal can state them as open roles.
    open_axes: frozenset[RoleAxis] = frozenset()


@dataclass(frozen=True)
class MemberConflict:
    """The bound properties that keep one member out, and whether it asserts every bound property."""

    properties: frozenset[str]
    fully_bound: bool


@dataclass
class BoundValuesUnrealisable(NoDataDraft):
    """The bound values match no member together (`binding_mismatch`), and unbinding some admits
    one.

    Every set in `conflicts` is non-empty.
    """

    reason: NoDataReason = "binding_mismatch"
    conflicts: tuple[MemberConflict, ...] = ()

    def relaxation(
        self,
        *,
        engine_chosen: AbstractSet[str] = frozenset(),
        unnamed: AbstractSet[str] = frozenset(),
    ) -> frozenset[str]:
        """The bound properties to unbind next: one member's conflict set, preferring to keep what
        the request named.

        Engine-chosen values alone go first, then every `unnamed` value at once, since a conflict
        refutes the claim that every member asserts it. The next resolve may still refuse, so
        callers loop. Raises `ValueError` when there is nothing to unbind.
        """
        if not self.conflicts:
            raise ValueError("binding_mismatch names no member conflict")
        unnamed = unnamed - engine_chosen
        _, chosen = min(
            enumerate(self.conflicts),
            key=lambda ranked: (
                len(ranked[1].properties - engine_chosen - unnamed),
                len(ranked[1].properties & unnamed),
                len(ranked[1].properties & engine_chosen),
                not ranked[1].fully_bound,
                ranked[0],
            ),
        )
        if not chosen.properties:
            raise ValueError("binding_mismatch names a member no bound value contradicts")
        if chosen.properties <= engine_chosen:
            return chosen.properties
        refuted = frozenset().union(*(conflict.properties & unnamed for conflict in self.conflicts))
        return refuted or chosen.properties


@dataclass
class MaterialisedCandidates:
    candidates: list[Materialised]
