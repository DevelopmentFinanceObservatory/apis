"""Build the option set for a resolved identity population: places for `observationAbout`, coverage
grouped by axis for `origin` and `destination`.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from dfo_apis.search.families.places.place import REGION_MEMBER_TYPE, expand_places
from dfo_apis.search.models.options import (
    OptionsRequest,
    OptionsSet,
)
from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.spec.coverage import CoverageBare
from dfo_apis.search.models.spec.options import (
    SlotOption,
)
from dfo_apis.search.models.terms.entity import (
    ResolvedEntity,
)
from dfo_apis.search.models.terms.grammar import (
    GraphRef,
    RequestedWindow,
    SlotValue,
    TimeWindow,
)
from dfo_apis.search.models.terms.identity import (
    IdentityFacetBinding,
    IdentityFacetValueNationalCurrency,
    IdentityFacetValueRequest,
)
from dfo_apis.search.reading.words.dates import DateRequest
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.clients.materialise_bridge import observation_facets_via_materialise
from dfo_apis.search.retrieval.plans.coverage import CoverageForm, answer_coverage, bound_facet_ids
from dfo_apis.search.retrieval.plans.elected_dataset import published
from dfo_apis.search.retrieval.plans.facet_policy import (
    NO_DECLARED_POLICIES,
    DeclaredPolicies,
    read_declared_policies,
)
from dfo_apis.search.retrieval.plans.read_plan import (
    confirming_years,
    plan_standard,
    plan_years,
    reads_dates,
)
from dfo_apis.search.retrieval.units.conversion_catalogue import current_conversion_catalogue
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.errors import (
    EngineInfraError,
    EngineInputError,
    GraphCapExceededError,
    GraphInfraError,
)
from dfo_data_tools.datacommons.sdmx.client import SdmxClient as MaterialiseSdmxClient
from dfo_data_tools.indexes.binding.catalogue import (
    current_catalogue,
    recording_un_blocked_places,
    unit_lifted_reads,
)
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.entity_resolution.shared import shared_membership_policy
from dfo_data_tools.indexes.series_coverage.kernels.year_masks import year_bounds
from dfo_data_tools.indexes.series_coverage.reads.series_years import FacetYears
from dfo_data_tools.indexes.series_coverage.schema import (
    DONOR_COLUMN,
    RECIPIENT_COLUMN,
    VARIABLE_COLUMN,
    RoleNames,
)
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from dfo_data_tools.materialise.facets.facets import currency_native_matches
from dfo_data_tools.materialise.rates.recipes import (
    NonCurrencyUnitError,
    RateCoverageGapError,
    RecipeNotDeclaredError,
    RoleAxisConflictError,
    RoleAxisNotDeclaredError,
    cause_from_recipe_error,
)
from dfo_data_tools.materialise.reads.enrichment import read_party_kinds
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.materialise.vocabulary.errors import (
    DefaultFacetUndefinedError,
    FacetNotAvailableError,
)
from dfo_data_tools.platform.vocabulary.roles import (
    RoleAxis,
)
from search.engine.facet_refusals import (
    RELEVANT_FACET_AXES,
    facet_satisfies_bindings,
    facets_satisfy_bindings,
)
from search.engine.region.convertibility import (
    BoundFacetCombinationsCeilingExceededError,
    bound_facet_refs,
    decide_option_units,
    elected_unit_refs,
)
from search.engine.region.definition_request import (
    _source_dcids_from_facets_provenance,
    pinned_provenance_scope,
    plan_scoped_reads,
)
from search.engine.region.observations.party_totals import (
    LeftOutTotals,
    coverage_cut,
    plan_party_totals,
)
from search.engine.region.probe_results import lost_probe
from search.engine.region.un_system import NO_LABELS, un_unavailable_warning

from .resolve import ResolvedOptionsTarget

if TYPE_CHECKING:
    from dfo_apis.stores.specs.definition_plan import DefinitionPlan
    from dfo_data_tools.indexes.series_coverage.coverage_types import BoundRoles
    from dfo_data_tools.indexes.series_coverage.coverage_types import Role as CoverageRole
    from dfo_data_tools.indexes.series_coverage.index import CoverageIndex

logger = logging.getLogger(__name__)

_OTHER_FLOW_AXIS: dict[RoleAxis, RoleAxis] = {"origin": "destination", "destination": "origin"}


# "peers" lists the anchor's type under Earth. A sub-country type has no single root its peers sit
# under, so other types are refused rather than returned empty.
_PEERS_ROOT = "Earth"
_PEER_TYPES: frozenset[str] = frozenset({"Country", "Continent"})

# The peers type when no anchor is bound.
_DEFAULT_PEER_TYPE = "Country"

# "children" scope: anchor type to child type, one level deep.
_CHILD_TYPES: dict[str, str] = {
    "Planet": "Continent",
    "Continent": "Country",
    "Country": "AdministrativeArea1",
}


def _date_request_from_window(window: RequestedWindow | None) -> DateRequest | None:
    if window is None:
        return None
    if isinstance(window, str):  # the "latest" sentinel
        return DateRequest(window=None, latest=True)
    if isinstance(window, TimeWindow):
        return DateRequest(window=window, latest=False)
    raise ValueError(f"unknown RequestedWindow kind: {window!r}")  # pragma: no cover


def _entities_with_role(entities: list[ResolvedEntity], role: str) -> list[ResolvedEntity]:
    return [e for e in entities if e.role == role]


def _resolve_scope_target(req: OptionsRequest, target: ResolvedOptionsTarget) -> tuple[str, str]:
    """The (`parent_dcid`, `child_type`) of an `observationAbout` request's `peers` or `children`
    scope.

    "peers" falls back to `Country` with no anchor. "children" needs exactly one anchor. A continent
    or subregion has countries as children whatever its graph type.

    Raises:
        EngineInputError: the anchors are a shape the scope does not support.
    """
    anchors = _entities_with_role(list(target.anchors), "observationAbout")
    scope = req.for_.scope or "peers"

    if scope == "peers":
        if not anchors:
            return _PEERS_ROOT, _DEFAULT_PEER_TYPE
        anchor_types = {a.entity_type for a in anchors}
        if len(anchor_types) > 1:
            raise EngineInputError(
                "peers scope requires every bound observationAbout anchor to "
                "share one entity type; the bound anchors have types "
                f"{', '.join(sorted(t or 'unknown' for t in anchor_types))}",
                code="mixed_peers_anchor_types",
                pointer="/identity/entities/observationAbout",
            )
        (child_type,) = anchor_types
        if child_type not in _PEER_TYPES:
            raise EngineInputError(
                f"peers scope not supported for anchor type {child_type!r}",
                code="unsupported_peers_anchor_type",
                pointer="/for/scope",
            )
        return _PEERS_ROOT, child_type

    if not anchors:
        raise EngineInputError(
            "children scope requires a bound observationAbout entity",
            code="children_anchor_required",
            pointer="/for/scope",
        )
    # Over the set of dcids, so posting one anchor twice does not refuse.
    anchor_dcids = {a.ref for a in anchors}
    if len(anchor_dcids) > 1:
        raise EngineInputError(
            "children scope requires exactly one bound observationAbout anchor; "
            f"{len(anchor_dcids)} distinct anchors are bound",
            code="children_anchor_ambiguous",
            pointer="/identity/entities/observationAbout",
        )
    anchor = anchors[0]
    if shared_membership_policy().holds_region(anchor.ref):
        return anchor.ref, REGION_MEMBER_TYPE
    resolved_child_type = _CHILD_TYPES.get(anchor.entity_type or "")
    if resolved_child_type is None:
        raise EngineInputError(
            f"children scope not supported for anchor type {anchor.entity_type!r}",
            code="unsupported_children_anchor_type",
            pointer="/for/scope",
        )
    return anchor.ref, resolved_child_type


def _fetch_candidates(
    graph: EngineGraphClient, parent_dcid: str, child_type: str
) -> tuple[list[str], bool]:
    """`(candidates, truncated)`, capped to `settings().max_options`. A region the membership policy
    holds lists its member places, as an answer binds them.
    """
    membership = shared_membership_policy()
    if membership.holds_region(parent_dcid):
        expansion = expand_places([parent_dcid], membership=membership)
        found = expansion[parent_dcid]
        candidates = [] if found is None else found.children
    else:
        candidates = graph.child_places_batch([parent_dcid], child_type).get(parent_dcid, [])
    candidates_truncated = len(candidates) > settings().max_options
    if candidates_truncated:
        candidates = candidates[: settings().max_options]
    return candidates, candidates_truncated


def _presence_filter(
    graph: EngineGraphClient, sv_dcids: list[str], candidates: list[str]
) -> list[str]:
    """The candidates with data for any of `sv_dcids`. Raises `scope_too_broad` when the presence
    check's byte cap trips.
    """
    try:
        return graph.entities_with_data(sv_dcids, candidates, max_bytes=settings().sdmx_max_bytes)
    except GraphCapExceededError as exc:
        raise EngineInputError(
            f"the candidate presence check against {len(candidates)} candidates "
            f"exceeded its {exc.cap}-{exc.cap_kind} response cap ({exc.observed} "
            "observed); bind an additional slot to narrow the population",
            code="scope_too_broad",
            status=422,
            pointer="/for/role",
        ) from exc


def _decide_elected_units(
    facet_bindings: dict[str, IdentityFacetBinding],
    sv_dcids: list[str],
    present: list[str],
    target: ResolvedOptionsTarget,
    *,
    materialise_graph: GraphReader | None,
    materialise_sdmx: MaterialiseSdmxClient | None,
    coverage_snapshot: CoverageSnapshot,
    deadline: float | None,
) -> Mapping[str, frozenset[str]] | None:
    """The units a mint would elect for each `StatVar` alone under a request-form unit binding,
    since options are alternatives and not members of one Spec. None with no unit binding.

    Raises:
        EngineInfraError: the materialise clients are not initialised.
        EngineInputError: every refusal of `decide_option_units`.
    """
    unit_binding = facet_bindings.get("unit")
    if not isinstance(unit_binding, IdentityFacetValueRequest):
        return None
    if materialise_graph is None or materialise_sdmx is None:
        raise EngineInfraError(
            "materialise graph/sdmx client not initialised; cannot decide this "
            "bound unit request's own convertibility"
        )
    bound_facets = bound_facet_refs(
        facet_bindings, _source_dcids_from_facets_provenance(facet_bindings)
    )
    try:
        elected = decide_option_units(
            sv_dcids,
            unit_request=unit_binding.request,
            role_bindings={"observationAbout": present},
            declared_roles=("observationAbout",),
            bound_facets=bound_facets,
            years=plan_years(_date_request_from_window(target.requested_window)),
            graph=materialise_graph,
            sdmx=materialise_sdmx,
            coverage=coverage_snapshot.index,
            datasets=target.population.datasets,
            deadline=deadline,
        )
    except NonCurrencyUnitError as exc:
        detail = str(exc)
        raise EngineInputError(
            detail,
            code=exc.code,
            status=exc.status,
            pointer="/identity/facets/unit",
        ) from exc
    except (RoleAxisNotDeclaredError, RoleAxisConflictError) as exc:
        # Either way the axis cannot give one role.
        detail = str(exc)
        raise EngineInputError(
            detail,
            code="request_invalid",
            status=422,
            pointer="/identity/facets/unit",
        ) from exc
    except BoundFacetCombinationsCeilingExceededError as exc:
        # The bound facet product is over `_BOUND_FACET_COMBINATIONS_MAX`, refused before any probe.
        detail = str(exc)
        raise EngineInputError(
            detail,
            code="facet_probe_ceiling",
            status=422,
            pointer="/identity/facets/unit",
        ) from exc
    except (RecipeNotDeclaredError, RateCoverageGapError) as exc:
        detail = exc.detail or str(exc)
        raise EngineInputError(
            detail,
            code=exc.code,
            status=exc.status,
            pointer="/identity/facets/unit",
            cause=cause_from_recipe_error(exc),
        ) from exc
    except (FacetNotAvailableError, DefaultFacetUndefinedError) as exc:
        detail = exc.detail or str(exc)
        raise EngineInputError(
            detail,
            code="facet_not_available",
            status=422,
            pointer="/identity/facets/unit",
        ) from exc
    return elected_unit_refs(elected)


def _fetch_facets_batch(
    facet_bindings: dict[str, IdentityFacetBinding],
    *,
    include_coverage: bool,
    sv_dcids: list[str],
    present: list[str],
    materialise_graph: GraphReader | None,
    needs_dates: bool,
    deadline: float | None,
) -> tuple[dict | None, Warning | None]:
    """Every candidate's observation facets, when a facet binding or `include_coverage` needs them.

    With a facet binding the read decides membership, so every error propagates. For coverage alone
    it fails open on `GraphInfraError` and returns a warning.
    """
    if facet_bindings:
        if materialise_graph is None:
            raise EngineInfraError(
                "materialise graph client not initialised; cannot confirm "
                "facet-bound option membership"
            )
        facets_batch = observation_facets_via_materialise(
            stat_vars=sv_dcids,
            entities=present,
            materialise_graph=materialise_graph,
            needs_dates=needs_dates,
            deadline=deadline,
        )
        return facets_batch, None

    if include_coverage and materialise_graph is not None:
        try:
            facets_batch = observation_facets_via_materialise(
                stat_vars=sv_dcids,
                entities=present,
                materialise_graph=materialise_graph,
                needs_dates=needs_dates,
                deadline=deadline,
            )
        except GraphInfraError as exc:
            logger.warning(
                "observation_facets_via_materialise coverage probe failed for the "
                "options door's observationAbout role; returning uncovered options",
                exc_info=True,
            )
            return None, _lost_coverage(exc)
        return facets_batch, None

    return None, None


def _lost_coverage(exc: GraphInfraError) -> Warning:
    return lost_probe(exc, "observation coverage probe", "; options returned without coverage.")


def _in_national_currency(facets_batch: dict, unit: IdentityFacetBinding | None) -> dict:
    """`facets_batch` kept to each place's national currency when `unit` binds it, by the rule the
    answer serves. A place with no nominal amounts in it (Panama's WEO GDP) is left out.

    Raises:
        EngineInfraError: retryable, no conversion catalogue is loaded.
    """
    if not isinstance(unit, IdentityFacetValueNationalCurrency):
        return facets_batch
    catalogue = current_conversion_catalogue()
    if catalogue is None:
        raise EngineInfraError(
            "no conversion catalogue is loaded, so each place's national currency is unread"
        )
    own = catalogue.national_currencies
    return {
        sv: {
            place: (
                []
                if (code := own.get(place)) is None
                else currency_native_matches(facets, "unit", code)
            )
            for place, facets in by_place.items()
        }
        for sv, by_place in facets_batch.items()
    }


def _filter_present_by_facets(
    graph: EngineGraphClient,
    present: list[str],
    sv_dcids: list[str],
    facet_bindings: dict[str, IdentityFacetBinding],
    facets_batch: dict | None,
    elected_units: Mapping[str, frozenset[str]] | None,
    *,
    deadline: float | None,
) -> list[str]:
    """The candidates where at least one `StatVar`'s facets satisfy every bound axis.

    Any `StatVar` is enough because membership is union presence. Facets are never pooled across
    `StatVar`s. `present` is unchanged with no relevant binding or no facets.
    """
    if not facet_bindings or facets_batch is None:
        return present
    return [
        dcid
        for dcid in present
        if any(
            facets_satisfy_bindings(
                graph,
                facets_batch.get(sv, {}).get(dcid, []),
                facet_bindings,
                sv=sv,
                elected_units=elected_units,
                deadline=deadline,
            )
            for sv in sv_dcids
        )
    ]


def _build_observation_about_options(
    graph: EngineGraphClient,
    present: list[str],
    *,
    include_coverage: bool,
    facets_batch: dict | None,
    sv_dcids: list[str],
    facet_bindings: dict[str, IdentityFacetBinding],
    elected_units: Mapping[str, frozenset[str]] | None,
    date_request: DateRequest | None,
    declared: DeclaredPolicies,
    deadline: float | None,
) -> list[SlotOption]:
    labels = graph.node_labels_batch(present)
    items: list[SlotOption] = []
    for dcid in present:
        label = labels.get(dcid)
        if label is None:
            continue
        coverage = None
        if include_coverage and facets_batch is not None:
            series = {
                (sv, dcid): [
                    f
                    for f in facets_batch.get(sv, {}).get(dcid, [])
                    if not facet_bindings
                    or facet_satisfies_bindings(
                        graph,
                        f,
                        facet_bindings,
                        sv=sv,
                        elected_units=elected_units,
                        deadline=deadline,
                    )
                ]
                for sv in sv_dcids
            }
            coverage = answer_coverage(
                plan_standard(
                    series,
                    share_latest_year=False,
                    members=sv_dcids,
                    years=confirming_years(date_request),
                    places=(dcid,),
                    deadline=deadline,
                    declared=declared,
                ),
                CoverageForm(facet_label="sources", obs_label="years"),
            )
        items.append(
            SlotOption(
                value=SlotValue(ref=GraphRef(ref=dcid, label=label), value_kind="entity"),
                coverage=coverage,
            )
        )
    return items


def _observation_about_options_set(
    req: OptionsRequest,
    target: ResolvedOptionsTarget,
    *,
    graph: EngineGraphClient,
    materialise_graph: GraphReader | None,
    materialise_sdmx: MaterialiseSdmxClient | None,
    include_coverage: bool,
    coverage_snapshot: CoverageSnapshot,
    deadline: float | None = None,
) -> tuple[OptionsSet, Warning | None]:
    """Enumerate places, keep those with data for any population member, and label them."""
    parent_dcid, child_type = _resolve_scope_target(req, target)
    candidates, truncated = _fetch_candidates(graph, parent_dcid, child_type)

    sv_dcids = list(target.population.stat_var_dcids)
    if not candidates or not sv_dcids:
        return OptionsSet(items=[], truncated=truncated), None

    # Presence over all dates, as `has_data` means everywhere else in the API. The window reaches
    # the caller through each item's `coverage`.
    present = _presence_filter(graph, sv_dcids, candidates)
    if not present:
        return OptionsSet(items=[], truncated=truncated), None

    facet_bindings: dict[str, IdentityFacetBinding] = {
        axis: binding
        for axis, binding in (target.facets or {}).items()
        if axis in RELEVANT_FACET_AXES
    }
    elected_units = _decide_elected_units(
        facet_bindings,
        sv_dcids,
        present,
        target,
        materialise_graph=materialise_graph,
        materialise_sdmx=materialise_sdmx,
        coverage_snapshot=coverage_snapshot,
        deadline=deadline,
    )

    # Only a range coverage read needs each facet's dates. Membership judges facets by their axes.
    date_request = _date_request_from_window(target.requested_window)
    # The unit menu lists every currency the scope admits, so the read lifts a variable code's unit
    # filter and narrows by the identity's unit.
    with unit_lifted_reads():
        facets_batch, warning = _fetch_facets_batch(
            facet_bindings,
            include_coverage=include_coverage,
            sv_dcids=sv_dcids,
            present=present,
            materialise_graph=materialise_graph,
            needs_dates=include_coverage and reads_dates(date_request, share_latest_year=False),
            deadline=deadline,
        )
    if facets_batch is not None:
        facets_batch = {
            sv: {
                entity: published(target.population.datasets, sv, facets)
                for entity, facets in by_entity.items()
            }
            for sv, by_entity in facets_batch.items()
        }

    if facets_batch is not None:
        facets_batch = _in_national_currency(facets_batch, facet_bindings.get("unit"))
    present = _filter_present_by_facets(
        graph, present, sv_dcids, facet_bindings, facets_batch, elected_units, deadline=deadline
    )
    if not present:
        return OptionsSet(items=[], truncated=truncated), warning

    declared = NO_DECLARED_POLICIES
    if include_coverage and facets_batch is not None:
        # Coverage counts rows under the method a mint would serve, so unread declarations give no
        # coverage rather than a wrong count.
        try:
            declared = read_declared_policies(graph, sv_dcids, deadline=deadline)
        except GraphInfraError as exc:
            logger.warning(
                "declared default facets unread for the options door's %d StatVars; "
                "returning uncovered options",
                len(sv_dcids),
                exc_info=True,
            )
            facets_batch = None
            warning = _lost_coverage(exc)

    items = _build_observation_about_options(
        graph,
        present,
        include_coverage=include_coverage,
        facets_batch=facets_batch,
        sv_dcids=sv_dcids,
        facet_bindings=facet_bindings,
        elected_units=elected_units,
        date_request=date_request,
        declared=declared,
        deadline=deadline,
    )
    return OptionsSet(items=items, truncated=truncated), warning


# Must match the mappings in `retrieval.role_scope` and `retrieval.role_resolve`.
_COVERAGE_ROLE_FOR_AXIS: dict[RoleAxis, CoverageRole] = {
    "destination": "recipient",
    "origin": "donor",
}


def _directional_opposite_bound(target: ResolvedOptionsTarget, *, axis: RoleAxis) -> BoundRoles:
    """The opposite flow axis's bound entities as a coverage `BoundRoles`, empty with none bound."""
    other_axis = _OTHER_FLOW_AXIS[axis]
    other_dcids = [e.ref for e in _entities_with_role(list(target.anchors), other_axis)]
    if not other_dcids:
        return {}
    return {_COVERAGE_ROLE_FOR_AXIS[other_axis]: frozenset(other_dcids)}


def _directional_bound(target: ResolvedOptionsTarget, *, axis: RoleAxis) -> BoundRoles:
    """The coverage roles a read of `axis` lists under.

    Beside the opposite axis's bound entities, a composite adds the members it is open within and,
    where it reads `axis` on one side alone, that side's destinations, so it offers no provider or
    destination it cannot serve.
    """
    bound = dict(_directional_opposite_bound(target, axis=axis))
    other_axis = _OTHER_FLOW_AXIS[axis]
    other_role = _COVERAGE_ROLE_FOR_AXIS[other_axis]
    if other_role not in bound and (members := target.within.get(other_axis)) is not None:
        bound[other_role] = members
    if (side := target.sides.get(axis)) is not None:
        bound[_COVERAGE_ROLE_FOR_AXIS[axis]] = side.named
    return bound


def _directional_window_years(window: RequestedWindow | None) -> tuple[int | None, int | None]:
    """`window` as the `first_year` and `last_year` of `CoverageIndex.open_axis`. No window or
    `latest` narrows nothing.
    """
    if window is None or isinstance(window, str):
        return None, None
    return window.start_year, window.end_year


def _directional_options_set(
    target: ResolvedOptionsTarget,
    *,
    graph: EngineGraphClient,
    axis: RoleAxis,
    coverage_snapshot: CoverageSnapshot,
    with_years: bool = False,
    party_totals: LeftOutTotals | None = None,
) -> OptionsSet:
    """Group coverage by `axis`, filtered by opposite-axis entities and the requested window.

    With `with_years` each item's coverage counts only the facets and years the edit keeps, so an
    option is one whose edit has data. Dcids without labels are omitted.
    """
    sv_dcids = list(target.population.stat_var_dcids)
    coverage_index = coverage_snapshot.index
    first_year, last_year = _directional_window_years(target.requested_window)
    years = coverage_index.axis_years(
        variables=sv_dcids,
        axis=_COVERAGE_ROLE_FOR_AXIS[axis],
        bound=_directional_bound(target, axis=axis),
        first_year=first_year,
        last_year=last_year,
        facets=bound_facet_ids(target.facets, coverage_snapshot.index) if with_years else None,
        include=_held_back_include(target.requested_window) if with_years else None,
    )
    if with_years and party_totals is not None and years:
        years = _cut_axis_years(
            coverage_index,
            years,
            variables=sv_dcids,
            axis=axis,
            bound=_directional_bound(target, axis=axis),
            first_year=first_year,
            last_year=last_year,
            facets=bound_facet_ids(target.facets, coverage_snapshot.index),
            include=_held_back_include(target.requested_window),
            party_totals=party_totals,
        )
    members = sorted(years)
    if not members:
        return OptionsSet(items=[], truncated=False)

    labels = graph.node_labels_batch(members)
    index = get_index()
    kinds = read_party_kinds(
        ((axis, dcid) for dcid in members if dcid in labels),
        parties=index.parties,
        datasets=index.statvar_provenances(sv_dcids),
    )
    items = [
        SlotOption(
            value=SlotValue(ref=GraphRef(ref=dcid, label=label), value_kind="entity"),
            party_kind=kinds.get((axis, dcid)),
            coverage=_years_coverage(years[dcid]) if with_years else None,
        )
        for dcid in members
        if (label := labels.get(dcid)) is not None
    ]
    return OptionsSet(items=items, truncated=False)


def _cut_axis_years(
    coverage_index: CoverageIndex,
    years: Mapping[str, tuple[int, int]],
    *,
    variables: Sequence[str],
    axis: RoleAxis,
    bound: BoundRoles,
    first_year: int | None,
    last_year: int | None,
    facets: frozenset[str] | None,
    include: frozenset[str] = frozenset(),
    party_totals: LeftOutTotals,
) -> dict[str, tuple[int, int]]:
    """`years` narrowed to those an edit binding `axis` keeps once it cuts the party totals the
    definition leaves open.

    The rows read can span more datasets than the edit's build, so a group can lose years the build
    would keep.
    """
    found = coverage_index.axis_facet_years(
        variables=variables,
        bound=bound,
        first_year=first_year,
        last_year=last_year,
        facets=facets,
        include=include,
    )
    if found is None:
        return dict(years)
    edit = LeftOutTotals(open_axes=party_totals.open_axes - {axis})
    column = RECIPIENT_COLUMN if _COVERAGE_ROLE_FOR_AXIS[axis] == "recipient" else DONOR_COLUMN
    variable_at = pc.cast(found.rows.column(VARIABLE_COLUMN), pa.string()).to_pylist()
    masks = found.masks.copy()
    by_names: dict[RoleNames, list[int]] = {}
    for at, sv in enumerate(variable_at):
        if (names := coverage_index.role_names.get(sv)) is not None:
            by_names.setdefault(names, []).append(at)
    for names, rows in by_names.items():
        role_columns: dict[CoverageRole, str] = {
            role: name
            for role, name in (("recipient", names.recipient), ("donor", names.donor))
            if name is not None
        }
        cut = edit.cut([tuple((name, "") for name in role_columns.values())])
        if cut is None:
            continue
        taken = np.array(rows, dtype=np.int64)
        kept, _refused = coverage_cut(
            FacetYears(rows=found.rows.take(taken), masks=found.masks[taken]),
            role_columns=role_columns,
            cut=cut,
            facet_metadata=coverage_index.facet_metadata,
            horizon=coverage_index.horizon,
        )
        masks[taken] = kept
    narrowed: dict[str, tuple[int, int]] = {}
    keeps = masks.any(axis=1)
    options = pc.cast(found.rows.column(column).filter(pa.array(keeps)), pa.string()).to_pylist()
    bounds = (at.tolist() for at in year_bounds(masks[keeps], coverage_index.horizon))
    for dcid, first, last in zip(options, *bounds, strict=True):
        if dcid not in years:
            continue
        found_first, found_last = narrowed.get(dcid, (first, last))
        narrowed[dcid] = (min(first, found_first), max(last, found_last))
    return narrowed


def _held_back_include(window: RequestedWindow | None) -> frozenset[str]:
    """The withheld periods an edit's build serves under `window`."""
    return frozenset(window.opt_in) if isinstance(window, TimeWindow) else frozenset()


def _years_coverage(years: tuple[int, int]) -> CoverageBare:
    start, end = years
    return CoverageBare(has_data=True, window=TimeWindow(start_year=start, end_year=end))


@dataclass(frozen=True)
class ComputedOptions:
    """The options `compute_options` built and its warnings.

    `transient` marks a result built from a failed read, and `degraded`, set by the caller, one that
    did without a read. `is_cacheable` reads both.
    """

    options: OptionsSet
    warnings: tuple[Warning, ...]
    transient: bool = False
    degraded: bool = False


def compute_options(
    req: OptionsRequest,
    target: ResolvedOptionsTarget,
    *,
    graph: EngineGraphClient,
    deadline: float,
    materialise_graph: GraphReader | None = None,
    materialise_sdmx: MaterialiseSdmxClient | None = None,
    coverage: CoverageSnapshot,
    plan: DefinitionPlan | None,
    directional_coverage: bool = False,
) -> ComputedOptions:
    """Build the requested role's options, their warnings and whether a read failed.

    `deadline` is the absolute monotonic deadline of the `observationAbout` reads.
    `directional_coverage` gives flow-axis options their years, and only route 7 sets it. `plan` is
    None for a spec1 identity. The caller must key the response cache on the same plan.
    """
    # A provenance pin scopes every read before DFO precedence, as resubmit does.
    with (
        recording_un_blocked_places() as un_blocked,
        pinned_provenance_scope(target.facets, code_index=get_index()),
        plan_scoped_reads(plan),
    ):
        if req.for_.role == "observationAbout":
            options, probe_warning = _observation_about_options_set(
                req,
                target,
                graph=graph,
                materialise_graph=materialise_graph,
                materialise_sdmx=materialise_sdmx,
                include_coverage=bool(req.include_coverage),
                deadline=deadline,
                coverage_snapshot=coverage,
            )
        else:
            options = _directional_options_set(
                target,
                graph=graph,
                axis=cast(RoleAxis, req.for_.role),
                coverage_snapshot=coverage,
                with_years=directional_coverage,
                party_totals=None if plan is None else plan_party_totals(plan),
            )
            probe_warning = None

    # The door has no member names, so the warning names its variables "".
    warnings = tuple(
        w
        for w in (probe_warning, un_unavailable_warning(un_blocked, labels=NO_LABELS))
        if w is not None
    )
    return ComputedOptions(
        options=options,
        warnings=warnings,
        transient=probe_warning is not None
        or bool(un_blocked.failures())
        or _refused_while_serving(un_blocked.places()),
    )


def _refused_while_serving(places: tuple[str, ...]) -> bool:
    """A refusal of a place outside the catalogue build's refused set may be a stray one, so the
    result is transient.
    """
    return bool(places) and not set(places) <= current_catalogue().un_blocked_places
