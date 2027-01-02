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
"""The StatVar arc declaring each facet axis's default. An absent axis has none."""


_GRAPH_DECLARED_POLICY_VERSION: Final[str] = "1"

_GRAPH_DECLARED_SELECTION_REASON: Final[str] = "graph_declared"

CONFLICTING_DECLARATIONS_LOGGED: Final[LruMemo[tuple[str, str], bool]] = LruMemo(4_096)
"""Pairs logged as declaring several values, so each logs once per process."""


@dataclass(frozen=True)
class Facet:
    """One facet for a `(stat_var, entity)` pair.

    `dates` and `values` are index-aligned and empty unless dates were selected. Merges AND the
    `annual_evidence` of their inputs, never judging widened bounds, so one monthly place keeps the
    merge from reading as annual. `first_series_end` is the earliest series end, `None` when all end
    at `latest_date`. `dataset_id` is set only where a mint reads the facet.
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
    # True when the dates are coverage's bare years, whatever the facet's cadence.
    dates_coarsened: bool = False
    annual_evidence: bool | None = None
    first_series_end: str | None = None
    dataset_id: str | None = None

    @property
    def earliest_series_end(self) -> str | None:
        return self.first_series_end if self.first_series_end is not None else self.latest_date

    @property
    def reads_annual(self) -> bool:
        return self.annual_evidence if self.annual_evidence is not None else _reads_annual(self)


def _reads_annual(facet: Facet) -> bool:
    """Whether `facet`'s dates show it is annual: every date and known bound a bare year.

    Coverage's years are no evidence.
    """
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
    resolved_ref: str
    policy_node: str
    policy_version: str
    selection_reason: str


def declared_facet_policy(
    stat_var: str, *, arc: str, refs: Sequence[str]
) -> FacetDefaultPolicy | None:
    """The default `stat_var` declares through `refs`.

    `None` with no target, and with an error log for several, since two defaults decide nothing.
    """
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
    return _merge_facets_by_id(
        [build_facet(raw, top_facets_map, with_dates=with_dates) for raw in ordered_facets]
    )


def build_facet(raw: dict, top_facets_map: dict, *, with_dates: bool) -> Facet:
    """Build one `orderedFacets` block. Observations without a date are left out."""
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


def _merge_facets_by_id(facets: list[Facet]) -> list[Facet]:
    """Merge blocks by `facet_id` in first-seen order. Blocks without an id stay separate."""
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
    if a is None:
        return b
    if b is None:
        return a
    return min(a, b)


def latest_date(a: str | None, b: str | None) -> str | None:
    if a is None:
        return b
    if b is None:
        return a
    return max(a, b)
