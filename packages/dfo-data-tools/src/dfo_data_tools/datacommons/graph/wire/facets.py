from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Final

from dfo_data_tools.datacommons.graph.wire.arcs import parse_arcs
from dfo_data_tools.platform.runtime.lru_memo import LruMemo

logger = logging.getLogger(__name__)


DEFAULT_FACET_ARCS: Final[Mapping[str, str]] = MappingProxyType(
    {"measurementMethod": "defaultMeasurementMethod"}
)
"""The StatVar arc that declares each facet axis's default (`declared_facet_policy`). An axis
absent here has no graph-declared default."""


_GRAPH_DECLARED_POLICY_VERSION: Final[str] = "1"
"""`FacetDefaultPolicy.policy_version` of every arc-declared default."""


_GRAPH_DECLARED_SELECTION_REASON: Final[str] = "graph_declared"
"""`FacetDefaultPolicy.selection_reason` of every arc-declared default."""


CONFLICTING_DECLARATIONS_LOGGED: Final[LruMemo[tuple[str, str], bool]] = LruMemo(4_096)
"""The `(stat_var, arc)` pairs `declared_facet_policy` has logged as declaring several values,
the most recent kept, so each logs once per process however often it is read."""


@dataclass(frozen=True)
class Facet:
    """One facet for a `(stat_var, entity)` pair. Reads by this client report `obs_count` as the
    mixer's `obsCount`, or 0 when it is absent.

    `dates` and `values` are index-aligned and have one entry per dated observation. Both are
    empty unless the read selected dates. `dates_complete` is `False` only when a dated read
    returned fewer dated observations than `obs_count`.

    `reads_annual` is whether the facet's dates are evidence that it is annual. A facet as
    read judges its dates (`_reads_annual`). Merging facets of one id
    (`_merge_facets_by_id`, `dfo_data_tools.materialise.facets.candidates.merge_facets`) stores the AND of the merged
    facets' evidence in `annual_evidence`, never a judgement of the widened bounds, so one
    place dated by month keeps the merged facet from reading as annual. A coverage facet
    states no evidence, so a merge reads the other facets' alone. `annual_evidence` is
    `None` on a facet no merge built, and on a merge of coverage facets alone
    (`dfo_data_tools.materialise.facets.candidates.merge_facets`).

    `first_series_end` is the earliest of the observation groups' end dates.
    A merge across places or statistical variables retains the earliest of
    the input facets' group ends (`dfo_data_tools.materialise.facets.candidates.merge_facets`). A coverage
    facet uses the earliest group end in its rows. The field is `None` when
    every group ends at `latest_date`, including a facet for a single group
    (`earliest_series_end`).

    `dataset_id` is the id of the declared dataset the facet's provenance is a member of
    (`dfo_data_tools.indexes.code_index.model.query.CodeIndex.dataset_of`), set where a mint reads the facet
    (`dfo_data_tools.materialise.facets.candidates.read_as_datasets`), and the value the facet continues the
    provenance axis (`dfo_data_tools.materialise.facets.facets.facet_axis_value`). `None` on a facet as read, and
    on a plain table's, whose provenance is its dataset.
    """

    obs_count: int
    earliest_date: str | None
    latest_date: str | None
    facet_id: str | None = None
    provenance_id: str | None = None
    measurement_method: str | None = None
    unit: str | None = None
    scaling_factor: str | None = None
    observation_period: str | None = None
    dates: tuple[str, ...] = ()
    values: tuple[float | None, ...] = ()
    dates_complete: bool = True
    # True when the dates are coverage's years rather than the graph's dates: they are bare
    # years whatever the facet's cadence (`dfo_data_tools.materialise.facets.candidates.facet_from_coverage_candidate`,
    # `dfo_apis.search.retrieval.materialise.role_scope.facet_from_coverage`).
    dates_coarsened: bool = False
    annual_evidence: bool | None = None
    first_series_end: str | None = None
    dataset_id: str | None = None

    @property
    def earliest_series_end(self) -> str | None:
        """The latest date of the indicator that ends first (`first_series_end`), or
        `latest_date` on a facet of one indicator."""
        return self.first_series_end if self.first_series_end is not None else self.latest_date

    @property
    def reads_annual(self) -> bool:
        """The merged evidence, or this facet's dates' (`_reads_annual`)."""
        return self.annual_evidence if self.annual_evidence is not None else _reads_annual(self)


def _reads_annual(facet: Facet) -> bool:
    """Whether `facet`'s dates are evidence that it is annual. With a complete date list
    (`dates_complete`), every listed date and each known bound must be a bare year, so a
    month inside bare-year bounds is caught. Without one, both bounds, as the graph reports
    them, must be bare years. A coverage facet's years are coverage's whatever its cadence
    (`dates_coarsened`), so they are no evidence."""
    if facet.dates_coarsened:
        return False
    bounds = tuple(date for date in (facet.earliest_date, facet.latest_date) if date is not None)
    if facet.dates and facet.dates_complete:
        dates = (*bounds, *facet.dates)
    elif len(bounds) == 2:
        dates = bounds
    else:
        return False
    return all(len(date) == 4 and date.isdigit() for date in dates)


@dataclass(frozen=True)
class FacetDefaultPolicy:
    """Declared default-facet policy and resolved value for one axis."""

    resolved_ref: str
    policy_node: str
    policy_version: str
    selection_reason: str


def declared_facet_policy(
    stat_var: str, *, arc: str, refs: Sequence[str]
) -> FacetDefaultPolicy | None:
    """The default facet policy `stat_var` declares through `refs`, the distinct targets of its
    `arc` (`DEFAULT_FACET_ARCS`). The policy names `arc` as its `policy_node`, so a trace
    records which declaration chose the facet. `None` when the `StatVar` has no target, and
    `None` with an error log, once per process for each `StatVar` and arc, when it includes
    several, since two defaults decide nothing and the unbound axis takes the deployment
    ranking, as it does without a declaration."""
    if not refs:
        return None
    if len(refs) > 1:
        if CONFLICTING_DECLARATIONS_LOGGED.get((stat_var, arc)) is None:
            CONFLICTING_DECLARATIONS_LOGGED.put((stat_var, arc), True)
            logger.error(
                "%s declares %d values on %s, so no default applies: %s",
                stat_var,
                len(refs),
                arc,
                list(refs),
            )
        return None
    return FacetDefaultPolicy(
        resolved_ref=refs[0],
        policy_node=arc,
        policy_version=_GRAPH_DECLARED_POLICY_VERSION,
        selection_reason=_GRAPH_DECLARED_SELECTION_REASON,
    )


def declared_facet_policies(
    arcs_by_dcid: Mapping[str, dict | None],
) -> dict[str, dict[str, FacetDefaultPolicy]]:
    """The default each `StatVar` of `arcs_by_dcid`, its `->*` arcs, declares on each facet
    axis (`DEFAULT_FACET_ARCS`, `declared_facet_policy`), by `StatVar` and then by axis. Omit
    a `StatVar` or axis without a declaration."""
    declared: dict[str, dict[str, FacetDefaultPolicy]] = {}
    for dcid, arcs in arcs_by_dcid.items():
        axes = {
            axis: policy
            for axis, arc in DEFAULT_FACET_ARCS.items()
            if (
                policy := declared_facet_policy(
                    dcid, arc=arc, refs=parse_arcs(arcs or {}, [arc])[arc]
                )
            )
            is not None
        }
        if axes:
            declared[dcid] = axes
    return declared


def parse_ordered_facets(
    ordered_facets: list[dict], top_facets_map: dict, *, with_dates: bool
) -> list[Facet]:
    """Build one pair's `orderedFacets` blocks and merge those sharing a `facet_id`.
    `with_dates` says whether the read selected dates.
    """
    return _merge_facets_by_id(
        [build_facet(raw, top_facets_map, with_dates=with_dates) for raw in ordered_facets]
    )


def build_facet(raw: dict, top_facets_map: dict, *, with_dates: bool) -> Facet:
    """Build one `orderedFacets` block, joining its metadata from the top-level `facets` map.
    Observations without a date are left out of `dates` and `values`.
    """
    facet_id = raw.get("facetId")
    facet_meta = top_facets_map.get(facet_id, {}) if facet_id else {}
    obs_count = raw.get("obsCount", 0)
    dated = [(o["date"], o.get("value")) for o in raw.get("observations", []) if o.get("date")]
    return Facet(
        facet_id=facet_id,
        provenance_id=facet_meta.get("provenanceId"),
        measurement_method=facet_meta.get("measurementMethod"),
        unit=facet_meta.get("unit"),
        scaling_factor=facet_meta.get("scalingFactor"),
        obs_count=obs_count,
        earliest_date=raw.get("earliestDate"),
        latest_date=raw.get("latestDate"),
        observation_period=facet_meta.get("observationPeriod"),
        dates=tuple(date for date, _ in dated),
        values=tuple(value for _, value in dated),
        dates_complete=not with_dates or len(dated) >= obs_count,
    )


def described_as(facet: Facet, first: Facet) -> Facet:
    """`facet` with the metadata of `first`, a facet of the same id from another reply. A reply
    describes an id once for all its entities, and two replies can describe one differently, since
    the id leaves the provenance out of its hash."""
    return replace(
        facet,
        provenance_id=first.provenance_id,
        measurement_method=first.measurement_method,
        unit=first.unit,
        scaling_factor=first.scaling_factor,
        observation_period=first.observation_period,
    )


def _merge_facets_by_id(facets: list[Facet]) -> list[Facet]:
    """Merge blocks by `facet_id` in first-seen order, summing counts, widening date bounds and
    concatenating dated observations. Keep id-less blocks separate.
    """
    result: list[Facet] = []
    index_by_id: dict[str, int] = {}
    for facet in facets:
        if facet.facet_id is None:
            result.append(facet)
            continue
        existing_index = index_by_id.get(facet.facet_id)
        if existing_index is None:
            index_by_id[facet.facet_id] = len(result)
            result.append(facet)
        else:
            existing = result[existing_index]
            result[existing_index] = replace(
                existing,
                obs_count=existing.obs_count + facet.obs_count,
                earliest_date=earliest_date(existing.earliest_date, facet.earliest_date),
                latest_date=latest_date(existing.latest_date, facet.latest_date),
                dates=existing.dates + facet.dates,
                values=existing.values + facet.values,
                dates_complete=existing.dates_complete and facet.dates_complete,
                annual_evidence=existing.reads_annual and facet.reads_annual,
            )
    return result


def earliest_date(a: str | None, b: str | None) -> str | None:
    """The merge rule for two facets sharing one identity's `earliest_date`."""
    if a is None:
        return b
    if b is None:
        return a
    return min(a, b)


def latest_date(a: str | None, b: str | None) -> str | None:
    """The merge rule for two facets sharing one identity's `latest_date`."""
    if a is None:
        return b
    if b is None:
        return a
    return max(a, b)
