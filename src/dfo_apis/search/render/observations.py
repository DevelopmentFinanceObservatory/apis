"""Observation preview caps, mode selection, and assembly into `SpecObservations`.

The live preview (`search.engine`) and the frozen observations door (`datasets_api`) build the
same `SpecObservations` shape. This module is the base-package home for what they share. It
imports nothing from `search.engine`, so a process without the engine extra loads it.

`ObservationSettings` owns the preview caps, read from `SEARCH_*` environment variables.
Consumers call `observation_settings()` at the point of use, so a test fixture can replace the
object and every reader sees the replacement.

A caller selects a mode with `preview_mode`, then builds the preview from its reads
(`SeriesRead`, keyed by `SeriesKey`) with the matching assembly: `assemble_per_series`,
`assemble_role_bulk` or `assemble_scope_bulk`, or `observations_too_large` for an omitted
preview. Every assembly reads its labels in one `LabelSource.node_labels_batch` call and lets
the label source's errors propagate. Its flow entities' party kinds come from the code index
alone (`dfo_data_tools.materialise.reads.enrichment.read_party_kinds`), with no read.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Protocol

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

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
from dfo_apis.search.render.phrases.labels import _humanize_ref, join_labels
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

# CurrencyUnit dcids use the `Currency{iso_code}` convention.
CURRENCY_DCID_PREFIX = "Currency"


class ObservationSettings(BaseSettings):
    """Observation preview caps, read from `SEARCH_*` environment variables.

    Field names are the `SEARCH_` env var name lowercased with that prefix stripped.
    """

    model_config = SettingsConfigDict(env_prefix="SEARCH_", extra="forbid")

    # Caps (stat_var, role_tuple) preview pairs.
    # Overflow omits the whole preview as observations_preview_too_large.
    # Partial subsets would misstate which members have data.
    obs_preview_max_pairs: int = 120

    # Latest points kept per observation group once `obs_inline_max` is exceeded.
    obs_preview_points: int = 20

    # Maximum points shown in full before each group is cut to `obs_preview_points`.
    obs_inline_max: int = 2000

    # Display cap on role-bearing groups (`StatVar`, role tuple). SDMX row and byte caps
    # separately bound the fetch.
    role_bulk_series_max: int = 20

    # Rows a role-bearing bulk read may return and still be read whole and ranked
    # (`role_bulk_order`). Above it the preview reads a fixed selection. About 300 bytes a
    # row on the wire, so the default reads about 3 MB.
    role_bulk_rank_max_rows: int = 10_000

    @model_validator(mode="after")
    def _validate_bounds(self) -> ObservationSettings:
        """Raises ValueError when the settings are built."""
        if self.obs_preview_max_pairs < 1:
            raise ValueError(
                f"SEARCH_OBS_PREVIEW_MAX_PAIRS must be >= 1; got {self.obs_preview_max_pairs!r}"
            )
        if self.obs_preview_points < 1:
            raise ValueError(
                f"SEARCH_OBS_PREVIEW_POINTS must be >= 1; got {self.obs_preview_points!r}"
            )
        if self.obs_inline_max < 1:
            raise ValueError(f"SEARCH_OBS_INLINE_MAX must be >= 1; got {self.obs_inline_max!r}")
        if self.role_bulk_series_max < 1:
            raise ValueError(
                f"SEARCH_ROLE_BULK_SERIES_MAX must be >= 1; got {self.role_bulk_series_max!r}"
            )
        if self.role_bulk_rank_max_rows < 0:
            raise ValueError(
                f"SEARCH_ROLE_BULK_RANK_MAX_ROWS must be >= 0; got {self.role_bulk_rank_max_rows!r}"
            )
        return self


# Built on first read, after `dfo_apis.search.runtime.config` has loaded `.env` into the environment. A
# test fixture installs a different instance with
# `monkeypatch.setattr(dfo_apis.search.render.observations, "_SETTINGS", ObservationSettings(...))`.
_SETTINGS: ObservationSettings | None = None


def observation_settings() -> ObservationSettings:
    """Return the process-wide `ObservationSettings` object, building it on first use."""
    global _SETTINGS
    if _SETTINGS is None:
        _SETTINGS = ObservationSettings()
    return _SETTINGS


def _source_and_origin(row: ProvenanceRow) -> tuple[SourceRef, DataCommonsRef]:
    return (
        SourceRef(ref=row.source.ref, label=row.source.label),
        DataCommonsRef(id=row.data_commons.id, label=row.data_commons.label),
    )


def _dataset_citation(
    dcid: str, labels: Mapping[str, str]
) -> tuple[str | None, SourceRef | None, DataCommonsRef | None] | None:
    """The name, source and Data Commons of `dcid` when it is a declared dataset with member
    provenances (`CodeIndex.provenances_of` differs from `(dcid,)`), else None. The name is
    `labels`', else the declared label. The source and Data Commons are those every member's
    catalogue row shares (`dfo_data_tools.indexes.source_facts.member_folds.dataset_origin`, which the mint's
    citation reads too), and None where the members name different ones or none has a row."""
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
    """The provenance ref for `dcid`, with the catalogue row's name, source and Data Commons.
    A declared dataset with member provenances, which an answer cites by its id, takes the
    name, source and Data Commons `_dataset_citation` gives it, whatever its member count. A provenance absent from the catalogue takes its name from `labels`, which supplies
    what `dfo_data_tools.materialise.reads.provenance_doc.provenance_names` gives it, and has no source or Data
    Commons. `None` when neither names it."""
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
    """`provenance_ref` for each distinct dcid in first-seen order, omitting unnamed ones."""
    return [
        ref for dcid in dict.fromkeys(dcids) if (ref := provenance_ref(dcid, labels)) is not None
    ]


def provenance_facet_ref(dcid: str, labels: Mapping[str, str]) -> SeriesFacetRef:
    """The provenance-axis facet ref for `dcid`, with the catalogue row's members and the
    route of its document. A declared dataset with member provenances takes the name, source
    and Data Commons `_dataset_citation` gives it, as its `provenance_ref` does. A provenance absent from the catalogue takes its name from `labels`, if any. A declared composite
    (`dfo_data_tools.indexes.code_index.model.composites`), which neither the graph nor the catalogue contains, takes its
    bundle name (`composite_facet_ref`) and no document route."""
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
    """The provenance-axis facet ref of a declared composite, which neither the graph nor the
    catalogue lists: its bundle name in `index` (`composite_bundle_label`), which reads apart
    from a component table of the same label, and the source and Data Commons its component tables'
    catalogue rows give when every row identifies the same one. A component table the catalogue
    does not list, or rows that name different sources or Data Commons, leave that field out.
    It has no document route, since the Graph API documents each component table and no
    composite."""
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
    """The preview sort key for an observation group, based on `key` and its latest
    `(date, value)` point.

    The newest latest year comes first, then the largest latest value, then `key`. A latest
    point without a value follows points with values from its year. A group without points
    comes last.
    """
    if latest is None:
        return (True, 0, True, 0.0, key)
    date, value = latest
    return (False, -int(date[:4]), value is None, -(value or 0.0), key)


def role_bulk_order(*, rows: int, converts_to_role_currency: bool) -> PreviewOrder:
    """`ranked` when a role-bearing bulk read of `rows` rows fits `role_bulk_rank_max_rows`,
    else `fixed`. A conversion into each entity's currency is always `fixed`, since its
    values are in different currencies and do not compare."""
    if converts_to_role_currency or rows > observation_settings().role_bulk_rank_max_rows:
        return "fixed"
    return "ranked"


def member_year_order(years: Mapping[str, int | None]) -> list[str]:
    """The statistical variables of `years` newest year first, undated last, then by dcid."""
    return sorted(years, key=lambda sv: (years[sv] is None, -(years[sv] or 0), sv))


def fixed_selection[T](columns: Sequence[Sequence[T]], limit: int) -> list[T]:
    """The first `limit` items of `columns` taken round-robin (the first item of each
    column in column order, then the second of each, and so on). Columns are statistical variables in
    `member_year_order`, with each column sorted by observation identity. This lets several
    statistical variables appear before any one fills the preview."""
    picked: list[T] = []
    depth = 0
    while len(picked) < limit and any(depth < len(column) for column in columns):
        picked.extend(column[depth] for column in columns if depth < len(column))
        depth += 1
    return picked[:limit]


def member_row_label(
    sv: str, constraints: Mapping[str, str], labels: Mapping[str, str]
) -> str | None:
    """Label a row from its member constraint values, sorted by property dcid.

    Use graph labels when available. Members without constraints keep their resolved
    `StatVar` label. No graph read occurs here.
    """
    if not constraints:
        return labels.get(sv)
    value_labels = [
        _humanize_ref(value_dcid, labels.get(value_dcid))
        for _prop, value_dcid in sorted(constraints.items())
    ]
    return join_labels(value_labels)


def as_entity_role_key(role: str) -> EntityRoleKey | None:
    """Map a declared role to its closed observation wire key, or None if it has no axis.

    Derive the key from `axis_for_role`, since shape role names are open while `EntityRoleKey`
    is fixed to the wire contract. An unmapped role is logged and omitted.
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
    """Whether `currency` is an upper-case ISO 4217 alpha code (`"USD"`), as
    opposed to a spec role key (`"observationAbout"`, `"origin"`,
    `"destination"`). Mirrors `dfo_data_tools.materialise.facets.facets.is_iso_currency`."""
    return len(currency) == 3 and currency.isalpha() and currency.isupper()


def currency_unit_ref(currency: str | None) -> str | None:
    """The `CurrencyUnit` dcid a unit request for `currency` converts to, or None for a role
    currency, which can differ between observation groups."""
    if currency is None or not _is_iso_currency(currency):
        return None
    return f"{CURRENCY_DCID_PREFIX}{currency}"


# ---------------------------------------------------------------------------
# Preview mode
# ---------------------------------------------------------------------------


class PreviewMode(StrEnum):
    """The shape an observation preview takes."""

    PER_SERIES = "per_series"
    """Every series in full, or its latest points above the inline cap (`assemble_per_series`)."""
    ROLE_BULK = "role_bulk"
    """A role-bearing answer's ranked or fixed selection of series (`assemble_role_bulk`)."""
    SCOPE_BULK = "scope_bulk"
    """One latest point per place of a defaulted place scope (`assemble_scope_bulk`)."""
    TOO_LARGE = "too_large"
    """No series. The preview is omitted (`observations_too_large`)."""


def preview_mode(
    *,
    role_bearing: bool,
    places_defaulted: bool,
    bound_pairs: int,
    series_count: Callable[[], int],
) -> PreviewMode:
    """The preview mode of an answer, against `obs_preview_max_pairs` (the cap).

    Args:
        role_bearing: the answer binds no `observationAbout` place and reads its entities on
            flow roles.
        places_defaulted: the answer names no place and reads a defaulted place set of more
            than one place, which is never the worldwide total alone. Read only for a standard
            answer.
        bound_pairs: the answer's statistical variables times every combination of the entities it binds
            on its roles. Read only for a role-bearing answer.
        series_count: the number of observation groups in the years the answer reads. Called at most once,
            and only when the flags and `bound_pairs` leave the mode open, so a costly count is
            skipped when they decide.

    Returns:
        `SCOPE_BULK` for a standard answer over defaulted places, whatever its size.
        `ROLE_BULK` for a role-bearing answer whose bound-pair or observation-group count exceeds the cap.
        `TOO_LARGE` for any other answer whose observation-group count exceeds the cap. `PER_SERIES` otherwise.
    """
    if not role_bearing and places_defaulted:
        return PreviewMode.SCOPE_BULK
    cap = observation_settings().obs_preview_max_pairs
    if role_bearing and bound_pairs > cap:
        return PreviewMode.ROLE_BULK
    if series_count() > cap:
        return PreviewMode.ROLE_BULK if role_bearing else PreviewMode.TOO_LARGE
    return PreviewMode.PER_SERIES


# Pair-count and elected-mode dispatch-item caps apply before any fetch. The omission includes
# the crossed count and limit.
OBSERVATIONS_PREVIEW_TOO_LARGE = "observations_preview_too_large"
# A scope-defaulted bulk preview cannot honour a requested window because it returns one
# latest point per place. This fires before any read, regardless of scope size.
OBSERVATIONS_WINDOWED_SCOPE_UNSUPPORTED = "observations_windowed_scope_unsupported"
# The Datasets observations door omits the bulk preview of a converted version. The live
# preview converts its bulk reads (`region.observations.bulk_conversion`) and uses this code
# only for statistical variables that conversion left out: a warning naming them, or an omission when none
# converted. Windowed scope-defaulted previews use OBSERVATIONS_WINDOWED_SCOPE_UNSUPPORTED
# first.
OBSERVATIONS_CONVERTED_SCOPE_UNSUPPORTED = "observations_converted_scope_unsupported"

PREVIEW_OMISSION_REASONS: frozenset[str] = frozenset(
    {
        OBSERVATIONS_PREVIEW_TOO_LARGE,
        OBSERVATIONS_WINDOWED_SCOPE_UNSUPPORTED,
        OBSERVATIONS_CONVERTED_SCOPE_UNSUPPORTED,
    }
)
"""The omission reasons `observations_too_large`, `observations_windowed_scope` and
`observations_converted_bulk` return. The Datasets observations door puts all three on the
wire. The live preview puts the first two, and the third when a bulk conversion leaves
StatVars out (`bulk_conversion.left_out_omission`). Registry-binding tests use this served-code set."""

_TOO_LARGE_MESSAGE = (
    "observations fetch skipped: the requested member x entity combination is too large to preview."
)
"""The omission message of a preview with more series than the cap."""


def observations_too_large(count: int) -> SpecObservations:
    """The omitted preview for `count` observation groups above `obs_preview_max_pairs`.
    The reason is `observations_preview_too_large` and includes `count` and the cap."""
    return omitted_observations(
        OBSERVATIONS_PREVIEW_TOO_LARGE,
        _TOO_LARGE_MESSAGE,
        pairs=count,
        cap=observation_settings().obs_preview_max_pairs,
    )


def observations_windowed_scope() -> SpecObservations:
    """The omitted `SCOPE_BULK` preview of an answer reading a date range: one latest point
    per place cannot honour the range. Reason `observations_windowed_scope_unsupported`."""
    return omitted_observations(
        OBSERVATIONS_WINDOWED_SCOPE_UNSUPPORTED,
        "the observation preview was not fetched: a scope-wide "
        "preview can only show one latest point per place, which "
        "cannot honour the requested date range. Drop the date "
        "range or query a specific place to see observations.",
    )


_CONVERTED_BULK_MESSAGES = {
    PreviewMode.SCOPE_BULK: (
        "the observation preview was not fetched: a scope-wide "
        "preview merges facets across every place and cannot "
        "apply the requested unit conversion. Query a specific "
        "place to see converted observations."
    ),
    PreviewMode.ROLE_BULK: (
        "the observation preview was not fetched: a "
        "role-bearing bulk preview merges facets across "
        "every series and cannot apply the requested unit "
        "conversion. Name a specific entity on the open "
        "role to see converted observations."
    ),
}


def observations_converted_bulk(mode: PreviewMode) -> SpecObservations:
    """The Datasets observations door's omitted bulk preview (`SCOPE_BULK` or `ROLE_BULK`) of
    a version whose unit request converts. The live preview converts the same bulk reads
    (`region.observations.bulk_conversion`). Reason `observations_converted_scope_unsupported`.
    Raises `KeyError` for any other mode."""
    return omitted_observations(
        OBSERVATIONS_CONVERTED_SCOPE_UNSUPPORTED, _CONVERTED_BULK_MESSAGES[mode]
    )


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------


class LabelSource(ProvenanceNameReader, Protocol):
    """A graph client that labels nodes and names provenances (`provenance_names`). Absent
    dcids are left out of the result."""

    def node_labels_batch(self, dcids: list[str]) -> dict[str, str]: ...


@dataclass(frozen=True)
class SeriesRead:
    """One read keyed elsewhere by its `SeriesKey`.

    `points` are `(date, value)` pairs in date order. `total_rows` counts rows before any
    limit. Fewer points means the read was cut. `facets` maps each declared axis of the
    elected facet (`provenance`, `measurementMethod`, `unit`) to its ref. After `conversion`,
    that facet still records the native `unit`. `holds_estimates` is true if any point uses an
    estimated method (`dfo_data_tools.indexes.source_facts.member_folds.status_of`), including continuation points.
    `reporting_organisation` is the member provenance that reported every point in a
    declared dataset (`shared_reporter`). It is `None` for a plain table.
    """

    points: Sequence[tuple[str, float | None]]
    total_rows: int
    facets: Mapping[str, str] = field(default_factory=dict)
    conversion: SeriesConversion | None = None
    holds_estimates: bool = False
    reporting_organisation: str | None = None


def shared_reporter(cells: Iterable[object]) -> str | None:
    """The member provenance when every row has the same `reporting_organisation`
    (`dfo_data_tools.materialise.frames.columnar.dataset_cells`). A plain table or a group reported by
    several members returns `None`."""
    reporters = set(cells)
    if len(reporters) != 1:
        return None
    (reporter,) = reporters
    return reporter if isinstance(reporter, str) else None


def facet_value_label(axis: str, label: str) -> str:
    """A facet value's display label on `axis`. A measurementMethod label drops one trailing
    full stop, since the graph names some methods as sentences ("World Bank Subnational
    Population Estimates.") and the byline and option lists state them mid-sentence."""
    return label.removesuffix(".") if axis == "measurementMethod" else label


def series_facet_map(
    facets: Mapping[str, str], labels: Mapping[str, str]
) -> dict[str, SeriesFacetRef]:
    """The wire facet map from its axis refs. The provenance axis takes its label, source
    and Data Commons from the origin catalogue, else its label from `labels`; other axes take
    `labels` (`facet_value_label`). An unlabelled ref keeps `label=None`."""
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
    """`conversion` on the wire, its table provenance described by the origin catalogue."""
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
    """`reads`, each unconverted read whose facet states no unit given the unit
    `stated_units` names for its bare `StatVar` dcid. A bulk read's facets are its plan's
    candidates, which a coverage index may have built with no `statType` in hand, so the
    caller resolves the map: a live preview from each member's `statType`, as a mint of it
    would state (`search.engine.region.observations.fetch._stated_units`), and a stored
    version's read passes an empty map, since its frame has the unit its mint stated. A
    read per indicator needs none: its facets and rows state the unit as they are read
    (`dfo_data_tools.materialise.frames.stated_unit`)."""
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
    on_names_unread: Callable[[], None],
    member_constraints: Mapping[str, Mapping[str, str]],
    target_currency_ref: str | None = None,
) -> dict[str, str]:
    """Every label `reads` show: role entities, statistical variables, method and unit refs, member
    constraint values and the target currency in one batch, no batch when nothing needs a
    label, and each provenance's name (`dfo_data_tools.materialise.reads.provenance_doc.provenance_names`). A
    failed provenance name read, which that function logs, leaves the provenances the
    catalogue does not list unnamed and calls `on_names_unread`: Search notes a degraded read,
    and the Datasets observations door refuses."""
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
    labels = label_source.node_labels_batch(label_dcids) if label_dcids else {}
    names, read_ok = provenance_names(
        label_source, provenance_dcids, catalogue=current_catalogue(), deadline=None
    )
    if not read_ok:
        on_names_unread()
    return labels | names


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
    """One `ObservationSeries` for `read`, showing `points`. Each flow entity includes its
    party kind from `index` for the facet provenance, or from all datasets when no facet
    provenance is given (`dfo_data_tools.materialise.reads.enrichment.read_party_kinds`).
    Its axes are its `StatVar`'s `member_constraints`, each value labelled from `labels`, else by
    its humanised dcid (`_humanize_ref`), as the `StatVar`'s row label names it. For a converted
    read, replace the `unit` facet with `target_currency_ref` if supplied, or remove it otherwise.
    `ObservationSeries.holds_estimates` follows `read`, and its
    provenance facet identifies the member that reported it when `read` does
    (`SeriesFacetRef.reporting_organisation`)."""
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
            SeriesAxisRef(property=prop, ref=value, label=_humanize_ref(value, labels.get(value)))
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
    """The identity of wire `series`: its `StatVar` and its `(role, dcid)` entities in order."""
    return series.stat_var.ref, tuple((entity.role, entity.ref) for entity in series.entities)


def ranked_series(series: Sequence[ObservationSeries]) -> list[ObservationSeries]:
    """`series` in `series_rank` order over each one's identity (`wire_series_key`) and
    latest point, grouped by unit. Each unit's group appears at the rank of its first
    item, so values are compared only within a unit."""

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
    on_names_unread: Callable[[], None],
    index: CodeIndex,
    member_constraints: Mapping[str, Mapping[str, str]],
    target_currency_ref: str | None,
) -> SpecObservations:
    """The `PreviewMode.PER_SERIES` preview of `reads`.

    Each read becomes one `ObservationSeries`, labelled from one `label_source` batch: its `StatVar` by
    `member_row_label` over `member_constraints[stat_var]`, its role entities, and its facet
    and source refs. Each origin and destination entity includes the party kind `index` lists
    for it (`_series`). A converted read shows `target_currency_ref` (the `CurrencyUnit` a
    currency request converts to, `currency_unit_ref`) as its unit, or no unit for a role
    currency. A read of a `StatVar` whose `statType` fixes a unit shows it where its source
    states none, as the read's facets and rows already state it (`dfo_data_tools.materialise.frames.stated_unit`).
    Sort by `series_rank` within each unit group (`ranked_series`).

    `total_obs` sums every read's `total_rows`. Above `obs_inline_max`, keep the last
    `obs_preview_points` points from each read. Set `truncated` if that cap applies or any
    read has fewer points than its `total_rows`.

    Raises whatever `label_source.node_labels_batch` raises.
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
    """The keys of `latest`, each mapped to its latest `(date, value)` point, that a
    role-bearing bulk preview shows under `order`: at most `role_bulk_series_max`, in
    `series_rank` order.

    `ranked` shows the first keys by `series_rank`. `fixed` shows `fixed_selection` over
    each `StatVar`'s keys in identity order, statistical variables in `member_year_order` by the year of
    their newest point, and compares no values. One answer selects its reads by it
    (`role_bulk_shown`).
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
    """The keys `assemble_role_bulk` shows, which are `role_bulk_selection` over each read's
    latest point. A live fixed read already contains only the selected groups. The
    Datasets observations door selects from the full set.
    """
    return role_bulk_selection(
        {key: _latest_point(read.points) for key, read in reads.items()}, order=order
    )


def assemble_role_bulk(
    reads: Mapping[SeriesKey, SeriesRead],
    *,
    label_source: LabelSource,
    on_names_unread: Callable[[], None],
    index: CodeIndex,
    member_constraints: Mapping[str, Mapping[str, str]],
    stated_units: Mapping[str, str],
    order: PreviewOrder,
    unread_obs: int = 0,
    total_series: int | None = None,
    target_currency_ref: str | None = None,
) -> SpecObservations:
    """The role-bearing bulk preview (`PreviewMode.ROLE_BULK`) of `reads`.

    Show the groups `role_bulk_shown` picks under `order`, in `series_rank` order.
    One `label_source` batch labels the selected groups. Apply the same unit rules as
    `assemble_per_series`: a converted read shows `target_currency_ref`, or no unit
    for a role currency. Include `order` only when the preview shows fewer groups than
    `total_series`. When `total_series` is None, compare with the number of reads.

    `total_obs` sums every read's `total_rows`, shown or not, plus `unread_obs`, the
    observations the caller counted without reading. If the displayed point count exceeds
    `obs_inline_max`, keep the last `obs_preview_points` points per group and set `truncated`.

    Raises whatever `label_source.node_labels_batch` raises.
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
    on_names_unread: Callable[[], None],
    index: CodeIndex,
    member_constraints: Mapping[str, Mapping[str, str]],
    stated_units: Mapping[str, str],
    target_currency_ref: str | None = None,
) -> SpecObservations:
    """The defaulted-scope bulk preview (`PreviewMode.SCOPE_BULK`) of `reads`, each keyed at
    one `observationAbout` place.

    Show the latest point in each group. Label the points from one `label_source` batch
    and order them by `series_rank` within each unit (`ranked_series`). Use the same
    conversion unit rules as `assemble_per_series`: `target_currency_ref` or no unit
    for a role currency. `total_obs` sums all `total_rows`. Set `truncated` when that
    count exceeds the number of groups shown.

    Raises whatever `label_source.node_labels_batch` raises.
    """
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
