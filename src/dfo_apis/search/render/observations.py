"""Observation preview caps, mode selection and assembly into `SpecObservations`.

The live preview and the observations door share it. It imports nothing from `search.engine`, so a
process without the engine extra loads it. Call `observation_settings()` at the point of use so a
test fixture can replace the settings.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Protocol

from dfo_apis.search.models.spec.observations import (
    ObservationPoint,
    ObservationSeries,
    ObservationSeriesConversion,
    SeriesAxisRef,
    SeriesConversionFallbackExample,
    SeriesEntityRef,
    SeriesFacetRef,
    SeriesStatVarRef,
    SpecObservations,
    omitted_observations,
)
from dfo_apis.search.models.terms.grammar import (
    DataCommonsRef,
    ProvenanceRef,
    SourceRef,
)
from dfo_apis.search.models.terms.vocab import (
    EntityRoleKey,
    PreviewOrder,
)
from dfo_apis.search.render.phrases.labels import humanize_ref, join_labels
from dfo_apis.search.runtime.observation_settings import observation_settings
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.description.text.blocks import documentation_link
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.code_index.model.composites import DECLARED_COMPOSITES
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.model.types import CompositeDeclaration
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import ProvenanceRow
from dfo_data_tools.indexes.source_facts.member_folds import dataset_origin
from dfo_data_tools.materialise.conversion.series_conversion import SeriesConversion, SeriesKey
from dfo_data_tools.materialise.download.bundle_sources import composite_bundle_label
from dfo_data_tools.materialise.reads.enrichment import read_party_kinds
from dfo_data_tools.materialise.reads.provenance_doc import ProvenanceNameReader, provenance_names
from dfo_data_tools.platform.vocabulary.roles import axis_for_role

logger = logging.getLogger(__name__)

CURRENCY_DCID_PREFIX = "Currency"


def _source_and_origin(row: ProvenanceRow) -> tuple[SourceRef, DataCommonsRef]:
    return (
        SourceRef(ref=row.source.ref, label=row.source.label),
        DataCommonsRef(id=row.data_commons.id, label=row.data_commons.label),
    )


def _dataset_citation(
    dcid: str, labels: Mapping[str, str]
) -> tuple[str | None, SourceRef | None, DataCommonsRef | None] | None:
    """The name, source and Data Commons of a declared dataset with member provenances, else None.
    Source and Data Commons are None where the members' rows differ or are missing.
    """
    index = get_index()
    members = index.provenances_of(dcid)
    if members == (dcid,):
        return None
    declared = index.datasets.get(dcid)
    label = labels.get(dcid) or (declared.label if declared is not None else None)
    shared = dataset_origin(dcid, catalogue=current_catalogue())
    if shared is None:
        return label, None, None
    source, origin = shared
    return (
        label,
        SourceRef(ref=source.ref, label=source.label),
        DataCommonsRef(id=origin.id, label=origin.label),
    )


def provenance_ref(dcid: str, labels: Mapping[str, str]) -> ProvenanceRef | None:
    """The provenance ref for `dcid`, or None when neither the catalogue nor `labels` names it."""
    row = current_catalogue().provenance(dcid)
    if row is not None:
        source, origin = _source_and_origin(row)
        return ProvenanceRef(ref=dcid, label=row.name, source=source, data_commons=origin)
    if (dataset := _dataset_citation(dcid, labels)) is not None:
        label, source, origin = dataset
        if label is None:
            return None
        return ProvenanceRef(ref=dcid, label=label, source=source, data_commons=origin)
    label = labels.get(dcid)
    return None if label is None else ProvenanceRef(ref=dcid, label=label)


def provenance_refs(dcids: Sequence[str], labels: Mapping[str, str]) -> list[ProvenanceRef]:
    return [
        ref for dcid in dict.fromkeys(dcids) if (ref := provenance_ref(dcid, labels)) is not None
    ]


def provenance_facet_ref(dcid: str, labels: Mapping[str, str]) -> SeriesFacetRef:
    composite = DECLARED_COMPOSITES.get(dcid)
    if composite is not None:
        return composite_facet_ref(composite, index=get_index())
    row = current_catalogue().provenance(dcid)
    documentation = documentation_link(dcid)
    if row is not None:
        source, origin = _source_and_origin(row)
        return SeriesFacetRef(
            ref=dcid,
            label=row.name,
            source=source,
            data_commons=origin,
            documentation=documentation,
        )
    if (dataset := _dataset_citation(dcid, labels)) is not None:
        label, source, origin = dataset
        return SeriesFacetRef(
            ref=dcid, label=label, source=source, data_commons=origin, documentation=documentation
        )
    return SeriesFacetRef(ref=dcid, label=labels.get(dcid), documentation=documentation)


def composite_facet_ref(composite: CompositeDeclaration, *, index: CodeIndex) -> SeriesFacetRef:
    """The facet ref of a declared composite, which neither the graph nor the catalogue lists.

    A source or Data Commons is set only when every component table's row gives the same one. It has
    no document route, since the Graph API documents no composite.
    """
    label = composite_bundle_label(index, composite)
    rows = [current_catalogue().provenance(recipe.dataset) for recipe in composite.components]
    listed = [row for row in rows if row is not None]
    if len(listed) < len(rows):
        return SeriesFacetRef(ref=composite.provenance, label=label)
    sources = {(row.source.ref, row.source.label) for row in listed}
    origins = {(row.data_commons.id, row.data_commons.label) for row in listed}
    source, origin = _source_and_origin(listed[0])
    return SeriesFacetRef(
        ref=composite.provenance,
        label=label,
        source=source if len(sources) == 1 else None,
        data_commons=origin if len(origins) == 1 else None,
    )


type SeriesRank = tuple[bool, int, bool, float, SeriesKey]


def series_rank(key: SeriesKey, latest: tuple[str, float | None] | None) -> SeriesRank:
    """The preview sort key: newest latest year, then largest latest value, then `key`. A missing
    value sorts after values of its year, and a group without points last.
    """
    if latest is None:
        return (True, 0, True, 0.0, key)
    date, value = latest
    return (False, -int(date[:4]), value is None, -(value or 0.0), key)


def role_bulk_order(*, rows: int, converts_to_role_currency: bool) -> PreviewOrder:
    """A conversion into each entity's currency is always `fixed`, since its values do not compare."""
    if converts_to_role_currency or rows > observation_settings().role_bulk_rank_max_rows:
        return "fixed"
    return "ranked"


def member_year_order(years: Mapping[str, int | None]) -> list[str]:
    return sorted(years, key=lambda sv: (years[sv] is None, -(years[sv] or 0), sv))


def fixed_selection[T](columns: Sequence[Sequence[T]], limit: int) -> list[T]:
    """The first `limit` items taken round-robin across columns, so several statistical variables
    appear before any one fills the preview.
    """
    picked: list[T] = []
    depth = 0
    while len(picked) < limit and any(depth < len(column) for column in columns):
        picked.extend(column[depth] for column in columns if depth < len(column))
        depth += 1
    return picked[:limit]


def member_row_label(
    sv: str, constraints: Mapping[str, str], labels: Mapping[str, str]
) -> str | None:
    if not constraints:
        return labels.get(sv)
    value_labels = [
        humanize_ref(value_dcid, labels.get(value_dcid))
        for _prop, value_dcid in sorted(constraints.items())
    ]
    return join_labels(value_labels)


def as_entity_role_key(role: str) -> EntityRoleKey | None:
    """Map a declared role to its wire key, or None (logged) when it has no axis. Shape role names
    are open while `EntityRoleKey` is fixed by the wire contract.
    """
    if role == "observationAbout":
        return "observationAbout"
    axis = axis_for_role(role)
    if axis is not None:
        return axis
    logger.warning(
        "role %r has no flow axis to derive a wire role key from; its entity "
        "is omitted from the observation series",
        role,
    )
    return None


def _is_iso_currency(currency: str) -> bool:
    """Mirrors `dfo_data_tools.materialise.facets.facets.is_iso_currency`."""
    return len(currency) == 3 and currency.isalpha() and currency.isupper()


def currency_unit_ref(currency: str | None) -> str | None:
    """None for a role currency, which can differ between observation groups."""
    if currency is None or not _is_iso_currency(currency):
        return None
    return f"{CURRENCY_DCID_PREFIX}{currency}"


class PreviewMode(StrEnum):
    """The shape an observation preview takes."""

    PER_SERIES = "per_series"
    ROLE_BULK = "role_bulk"
    SCOPE_BULK = "scope_bulk"
    TOO_LARGE = "too_large"


def preview_mode(
    *,
    role_bearing: bool,
    places_defaulted: bool,
    bound_pairs: int,
    series_count: Callable[[], int],
) -> PreviewMode:
    """The preview mode of an answer against `obs_preview_max_pairs`.

    `bound_pairs` is the statistical variables times every combination of bound role entities.
    `series_count` is costly, so it is called at most once and only when the flags and `bound_pairs`
    leave the mode open.
    """
    if not role_bearing and places_defaulted:
        return PreviewMode.SCOPE_BULK
    cap = observation_settings().obs_preview_max_pairs
    if role_bearing and bound_pairs > cap:
        return PreviewMode.ROLE_BULK
    if series_count() > cap:
        return PreviewMode.ROLE_BULK if role_bearing else PreviewMode.TOO_LARGE
    return PreviewMode.PER_SERIES


# Dispatch-item caps apply before any fetch.
OBSERVATIONS_PREVIEW_TOO_LARGE = "observations_preview_too_large"
# A scope-defaulted bulk preview returns one latest point per place, so it cannot honour a requested
# window.
OBSERVATIONS_WINDOWED_SCOPE_UNSUPPORTED = "observations_windowed_scope_unsupported"
# The observations door omits the bulk preview of a converted version. The live preview uses this
# code only for the statistical variables its conversion left out.
OBSERVATIONS_CONVERTED_SCOPE_UNSUPPORTED = "observations_converted_scope_unsupported"

_TOO_LARGE_MESSAGE = (
    "observations fetch skipped: the requested member x entity combination is too large to preview."
)


def observations_too_large(count: int) -> SpecObservations:
    return omitted_observations(
        OBSERVATIONS_PREVIEW_TOO_LARGE,
        _TOO_LARGE_MESSAGE,
        pairs=count,
        cap=observation_settings().obs_preview_max_pairs,
    )


def observations_windowed_scope() -> SpecObservations:
    return omitted_observations(
        OBSERVATIONS_WINDOWED_SCOPE_UNSUPPORTED,
        "the observation preview was not fetched: a scope-wide "
        "preview can only show one latest point per place, which "
        "cannot honour the requested date range. Drop the date "
        "range or query a specific place to see observations.",
    )


class LabelSource(ProvenanceNameReader, Protocol):
    """A graph client that labels nodes and names provenances. Absent dcids are left out."""

    def node_labels_batch(self, dcids: list[str]) -> dict[str, str]: ...


@dataclass(frozen=True)
class SeriesRead:
    """One read of a series.

    `total_rows` counts rows before any limit, so fewer `points` means the read was cut. After
    `conversion`, `facets` still records the native `unit`. `reporting_organisation` is None for a
    plain table or a group reported by several members.
    """

    points: Sequence[tuple[str, float | None]]
    total_rows: int
    facets: Mapping[str, str] = field(default_factory=dict)
    conversion: SeriesConversion | None = None
    holds_estimates: bool = False
    reporting_organisation: str | None = None


def shared_reporter(cells: Iterable[object]) -> str | None:
    reporters = set(cells)
    if len(reporters) != 1:
        return None
    (reporter,) = reporters
    return reporter if isinstance(reporter, str) else None


def facet_value_label(axis: str, label: str) -> str:
    """A measurementMethod label drops one trailing full stop, since the graph names some methods as
    sentences and they are stated mid-sentence.
    """
    return label.removesuffix(".") if axis == "measurementMethod" else label


def series_facet_map(
    facets: Mapping[str, str], labels: Mapping[str, str]
) -> dict[str, SeriesFacetRef]:
    return {
        axis: provenance_facet_ref(ref, labels)
        if axis == "provenance"
        else SeriesFacetRef(
            ref=ref,
            label=None if (label := labels.get(ref)) is None else facet_value_label(axis, label),
        )
        for axis, ref in facets.items()
    }


def _wire_conversion(
    conversion: SeriesConversion, labels: Mapping[str, str]
) -> ObservationSeriesConversion:
    return ObservationSeriesConversion(
        recipe_id=conversion.recipe_id,
        table_provenance=provenance_facet_ref(conversion.table_provenance_id, labels),
        exchange_rate_table_version=conversion.exchange_rate_table_version,
        deflator_table_version=conversion.deflator_table_version,
        fallback_count=conversion.fallback_count,
        fallback_examples=[
            SeriesConversionFallbackExample(entity=entity, fallback_entity=fallback_entity)
            for entity, fallback_entity in conversion.fallback_examples
        ],
        projected_count=conversion.projected_count,
        projected_examples=list(conversion.projected_examples),
    )


def _with_stated_units(
    reads: Mapping[SeriesKey, SeriesRead], *, stated_units: Mapping[str, str]
) -> dict[SeriesKey, SeriesRead]:
    """Give each unconverted read with no stated unit the unit `stated_units` names for its
    `StatVar`.

    A bulk read's facets may come from a coverage index built without `statType`. A stored version
    passes an empty map, since its frame has the unit its mint stated.
    """
    stated: dict[SeriesKey, SeriesRead] = {}
    for key, read in reads.items():
        unit = (
            stated_units.get(key[0].removeprefix("dcid:"))
            if "unit" not in read.facets and read.conversion is None
            else None
        )
        stated[key] = read if unit is None else replace(read, facets={**read.facets, "unit": unit})
    return stated


def _read_labels(
    reads: Mapping[SeriesKey, SeriesRead],
    *,
    label_source: LabelSource,
    on_names_unread: Callable[[Exception], None],
    member_constraints: Mapping[str, Mapping[str, str]],
    target_currency_ref: str | None = None,
) -> dict[str, str]:
    """Every label `reads` show, in one batch.

    The figures are already read, so a lost read costs names alone: `on_names_unread` gets the error
    as each read ends. The observations door refuses there, before the next read.
    """
    provenance_dcids = [
        *(ref for read in reads.values() if (ref := read.facets.get("provenance")) is not None),
        *(
            read.reporting_organisation
            for read in reads.values()
            if read.reporting_organisation is not None
        ),
        *(
            read.conversion.table_provenance_id
            for read in reads.values()
            if read.conversion is not None
        ),
    ]
    label_dcids = list(
        dict.fromkeys(
            [
                *(dcid for _sv, role_tuple in reads for _role, dcid in role_tuple),
                *(sv for sv, _role_tuple in reads),
                *(
                    ref
                    for read in reads.values()
                    for axis in ("measurementMethod", "unit")
                    if (ref := read.facets.get(axis)) is not None
                ),
                *(
                    value
                    for sv, _role_tuple in reads
                    for value in member_constraints.get(sv, {}).values()
                ),
                *([target_currency_ref] if target_currency_ref is not None else []),
            ]
        )
    )
    labels: Mapping[str, str] = {}
    try:
        if label_dcids:
            labels = label_source.node_labels_batch(label_dcids)
    except (TimeoutError, GraphReadError) as exc:
        logger.warning(
            "Label read failed for %d nodes of an observation preview; showing their dcids",
            len(label_dcids),
            exc_info=True,
        )
        on_names_unread(exc)
    names, lost = provenance_names(
        label_source, provenance_dcids, catalogue=current_catalogue(), deadline=None
    )
    if lost is not None:
        on_names_unread(lost)
    return {**labels, **names}


def _series(
    key: SeriesKey,
    read: SeriesRead,
    points: Sequence[tuple[str, float | None]],
    *,
    labels: Mapping[str, str],
    index: CodeIndex,
    member_constraints: Mapping[str, Mapping[str, str]],
    target_currency_ref: str | None = None,
) -> ObservationSeries:
    sv, role_tuple = key
    constraints = member_constraints.get(sv, {})
    provenance = read.facets.get("provenance")
    party_kinds = read_party_kinds(
        role_tuple, parties=index.parties, datasets=() if provenance is None else (provenance,)
    )
    facet_map = series_facet_map(read.facets, labels)
    if read.reporting_organisation is not None and "provenance" in facet_map:
        facet_map["provenance"] = facet_map["provenance"].model_copy(
            update={
                "reporting_organisation": provenance_facet_ref(read.reporting_organisation, labels)
            }
        )
    conversion = None
    if read.conversion is not None:
        if target_currency_ref is not None:
            facet_map["unit"] = SeriesFacetRef(
                ref=target_currency_ref, label=labels.get(target_currency_ref)
            )
        else:
            facet_map.pop("unit", None)
        conversion = _wire_conversion(read.conversion, labels)
    return ObservationSeries(
        stat_var=SeriesStatVarRef(ref=sv, label=member_row_label(sv, constraints, labels)),
        entities=[
            SeriesEntityRef(
                role=role_key,
                ref=dcid,
                label=labels.get(dcid),
                party_kind=party_kinds.get((role, dcid)),
            )
            for role, dcid in role_tuple
            if (role_key := as_entity_role_key(role)) is not None
        ],
        axes=[
            SeriesAxisRef(property=prop, ref=value, label=humanize_ref(value, labels.get(value)))
            for prop, value in sorted(constraints.items())
        ],
        points=[ObservationPoint(date=date, value=value) for date, value in points],
        total_obs=read.total_rows,
        source_refs=provenance_refs([provenance] if provenance is not None else [], labels),
        facet=facet_map,
        conversion=conversion,
    ).stating_estimates(read.holds_estimates)


def _latest_point(points: Sequence[tuple[str, float | None]]) -> tuple[str, float | None] | None:
    return points[-1] if points else None


def wire_series_key(series: ObservationSeries) -> SeriesKey:
    return series.stat_var.ref, tuple((entity.role, entity.ref) for entity in series.entities)


def ranked_series(series: Sequence[ObservationSeries]) -> list[ObservationSeries]:
    """`series` ranked by `series_rank` and grouped by unit, so values are compared only within a
    unit.
    """

    def rank(row: ObservationSeries) -> SeriesRank:
        latest = (row.points[-1].date, row.points[-1].value) if row.points else None
        return series_rank(wire_series_key(row), latest)

    by_unit: dict[str | None, list[ObservationSeries]] = {}
    for row in sorted(series, key=rank):
        unit = row.facet.get("unit")
        by_unit.setdefault(unit.ref if unit is not None else None, []).append(row)
    return [row for rows in by_unit.values() for row in rows]


def assemble_per_series(
    reads: Mapping[SeriesKey, SeriesRead],
    *,
    label_source: LabelSource,
    on_names_unread: Callable[[Exception], None],
    index: CodeIndex,
    member_constraints: Mapping[str, Mapping[str, str]],
    target_currency_ref: str | None,
) -> SpecObservations:
    """The `PreviewMode.PER_SERIES` preview. Above `obs_inline_max` points, each series keeps only
    its latest `obs_preview_points`.
    """
    labels = _read_labels(
        reads,
        label_source=label_source,
        on_names_unread=on_names_unread,
        member_constraints=member_constraints,
        target_currency_ref=target_currency_ref,
    )
    settings = observation_settings()
    total_obs = sum(read.total_rows for read in reads.values())
    over_inline = total_obs > settings.obs_inline_max
    row_limited = any(len(read.points) < read.total_rows for read in reads.values())
    series = ranked_series(
        [
            _series(
                key,
                read,
                read.points[-settings.obs_preview_points :] if over_inline else read.points,
                labels=labels,
                index=index,
                member_constraints=member_constraints,
                target_currency_ref=target_currency_ref,
            )
            for key, read in reads.items()
        ]
    )
    return SpecObservations(
        series=series, total_obs=total_obs, truncated=over_inline or row_limited
    )


def role_bulk_selection(
    latest: Mapping[SeriesKey, tuple[str, float | None] | None], *, order: PreviewOrder
) -> list[SeriesKey]:
    """The keys a role-bearing bulk preview shows, at most `role_bulk_series_max`. `ranked` compares
    latest values and `fixed` compares none.
    """
    limit = observation_settings().role_bulk_series_max

    def rank(key: SeriesKey) -> SeriesRank:
        return series_rank(key, latest[key])

    if order == "ranked":
        return sorted(latest, key=rank)[:limit]
    by_sv: dict[str, list[SeriesKey]] = {}
    for key in sorted(latest):
        by_sv.setdefault(key[0], []).append(key)
    years = {
        sv: max(
            (int(point[0][:4]) for key in keys if (point := latest[key]) is not None),
            default=None,
        )
        for sv, keys in by_sv.items()
    }
    picked = fixed_selection([by_sv[sv] for sv in member_year_order(years)], limit)
    return sorted(picked, key=rank)


def role_bulk_shown(
    reads: Mapping[SeriesKey, SeriesRead], *, order: PreviewOrder
) -> list[SeriesKey]:
    """The keys `assemble_role_bulk` shows. A live fixed read already has only the selected groups,
    while the observations door selects from the full set.
    """
    return role_bulk_selection(
        {key: _latest_point(read.points) for key, read in reads.items()}, order=order
    )


def assemble_role_bulk(
    reads: Mapping[SeriesKey, SeriesRead],
    *,
    label_source: LabelSource,
    on_names_unread: Callable[[Exception], None],
    index: CodeIndex,
    member_constraints: Mapping[str, Mapping[str, str]],
    stated_units: Mapping[str, str],
    order: PreviewOrder,
    unread_obs: int = 0,
    total_series: int | None = None,
    target_currency_ref: str | None = None,
) -> SpecObservations:
    """The `PreviewMode.ROLE_BULK` preview.

    `total_obs` counts every read's `total_rows`, shown or not, plus `unread_obs`, which the caller
    counted without reading.
    """
    settings = observation_settings()
    reads = _with_stated_units(reads, stated_units=stated_units)
    shown = {key: reads[key] for key in role_bulk_shown(reads, order=order)}
    labels = _read_labels(
        shown,
        label_source=label_source,
        on_names_unread=on_names_unread,
        member_constraints=member_constraints,
        target_currency_ref=target_currency_ref,
    )
    truncated = sum(len(read.points) for read in shown.values()) > settings.obs_inline_max
    series = [
        _series(
            key,
            read,
            read.points[-settings.obs_preview_points :] if truncated else read.points,
            labels=labels,
            index=index,
            member_constraints=member_constraints,
            target_currency_ref=target_currency_ref,
        )
        for key, read in shown.items()
    ]
    total_obs = sum(read.total_rows for read in reads.values()) + unread_obs
    cut = len(shown) < (len(reads) if total_series is None else total_series)
    return SpecObservations(
        series=series, total_obs=total_obs, truncated=truncated, order=order if cut else None
    )


def assemble_scope_bulk(
    reads: Mapping[SeriesKey, SeriesRead],
    *,
    label_source: LabelSource,
    on_names_unread: Callable[[Exception], None],
    index: CodeIndex,
    member_constraints: Mapping[str, Mapping[str, str]],
    stated_units: Mapping[str, str],
    target_currency_ref: str | None = None,
) -> SpecObservations:
    """The `PreviewMode.SCOPE_BULK` preview: the latest point of each place's group."""
    reads = _with_stated_units(reads, stated_units=stated_units)
    labels = _read_labels(
        reads,
        label_source=label_source,
        on_names_unread=on_names_unread,
        member_constraints=member_constraints,
        target_currency_ref=target_currency_ref,
    )
    series = ranked_series(
        [
            _series(
                key,
                read,
                read.points[-1:],
                labels=labels,
                index=index,
                member_constraints=member_constraints,
                target_currency_ref=target_currency_ref,
            )
            for key, read in reads.items()
        ]
    )
    total_obs = sum(read.total_rows for read in reads.values())
    return SpecObservations(series=series, total_obs=total_obs, truncated=total_obs > len(series))
