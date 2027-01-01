"""Joins a frame's `OutputProfile`, computed at materialisation, with the deployment's current
capabilities at each read.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Collection, Mapping, Sequence

from dfo_apis.datasets.models.manifest import (
    BundleOptionModel,
    ColumnOptionModel,
    EnrichmentCoverageCountsModel,
    EnrichmentOptionModel,
    FormatOptionModel,
    GroupbyOptionsModel,
    MissingEntityModel,
    OutputOptionsModel,
    PivotOptionModel,
    UnavailableFormatModel,
    VaryingColumnModel,
)
from dfo_apis.datasets.wire.capabilities import DatasetsCapabilities
from dfo_data_tools.indexes.code_index.model.types import ANY_DATASET, PartyRow
from dfo_data_tools.materialise.output.formats import FORMAT_COLUMN_CAPS
from dfo_data_tools.materialise.output.pivot import enrichment_qualifies
from dfo_data_tools.materialise.output.profile import (
    EnrichmentCoverage,
    OutputProfile,
    PivotFeasibility,
)
from dfo_data_tools.materialise.output.projection import (
    long_layout_default_enrichments,
    long_layout_written_tokens,
    totals_axes,
    totals_roles,
)
from dfo_data_tools.materialise.reads.enrichment import PARTY_FIELDS, PARTY_KIND_FIELD
from dfo_data_tools.platform.vocabulary.roles import RoleAxis, role_key_axis

_FORMAT_COLUMN_CAP_KEYS: dict[str, str] = {"csv": "csv", "xlsx": "excel", "parquet": "parquet"}

_CAPABILITY_UNAVAILABLE_REASON = "capability_unavailable"
_ENRICHMENT_PARTIAL_REASON = "enrichment_unavailable"
_PIVOT_NOT_UNIQUE_REASON = "pivot_not_unique"
_PIVOT_NOT_HOMOGENEOUS_REASON = "pivot_not_homogeneous"
_PIVOT_OVER_COLUMN_CAP_REASON = "pivot_over_column_cap"
_PIVOT_OVER_CELL_CAP_REASON = "pivot_over_cell_cap"


def derive_output_options(
    profile: OutputProfile,
    *,
    identity: Mapping[str, object],
    capabilities: DatasetsCapabilities,
    parties: Mapping[str, PartyRow],
    datasets: Collection[str],
    code_systems: Collection[str] | None,
) -> OutputOptionsModel:
    """`output_options` from the profile, identity and capabilities. `code_systems` of `None`, for a
    trace recording no known statistical variables, lists every summable axis.
    """
    role_columns = [column.name for column in profile.columns if column.kind == "role"]
    long_layout_tokens = long_layout_written_tokens(
        role_columns, table_columns={column.name for column in profile.columns}
    )
    return OutputOptionsModel(
        capability_version=capabilities.capability_version,
        columns=[
            ColumnOptionModel(
                name=column.name,
                kind=column.kind,
                droppable=column.droppable,
                distinct=column.distinct,
            )
            for column in profile.columns
        ],
        formats=[_format_option(name=fmt.name, live=fmt.live) for fmt in capabilities.formats],
        bundle=_bundle_option(capabilities.bundle_active),
        enrichments=[
            option
            for stored in profile.enrichments
            for coverage in _party_field_coverages(stored)
            if (
                option := _enrichment_option(
                    coverage, capabilities=capabilities, long_layout_tokens=long_layout_tokens
                )
            )
            is not None
        ],
        long_layout_defaults=list(long_layout_default_enrichments(role_columns)),
        long_layout_totals=list(
            movable_totals_roles(identity, role_columns, parties=parties, datasets=datasets)
        ),
        pivots=[_pivot_option(analysis, capabilities=capabilities) for analysis in profile.pivots],
        groupby=_groupby_options(capabilities=capabilities, code_systems=code_systems),
    )


def movable_totals_roles(
    identity: Mapping[str, object],
    role_columns: Sequence[str],
    *,
    parties: Mapping[str, PartyRow],
    datasets: Collection[str],
) -> tuple[str, ...]:
    """The roles whose total rows a long CSV or XLSX moves out of its main table. The options
    document and the render's split both read this, so a render drops rows only on a role the
    document names.

    It must agree with the party kind cell, and with no `datasets` any total on the axis counts.
    """
    axes = totals_axes(identity)
    read = set(datasets)
    publishing = read or ANY_DATASET

    def holds_total(party: PartyRow | None, axis: RoleAxis) -> bool:
        return party is not None and "total" in party.kinds_over(axis, read)

    def movable(role: str) -> bool:
        axis = role_key_axis(role)
        if axis is None:
            return False
        if bound := axes[axis]:
            return any(holds_total(parties.get(entity), axis) for entity in bound)
        return any(
            party.publishes(axis, publishing) and holds_total(party, axis)
            for party in parties.values()
        )

    return tuple(role for role in totals_roles(identity, role_columns) if movable(role))


def _format_option(*, name: str, live: bool) -> FormatOptionModel:
    if live:
        return FormatOptionModel(name=name, state="available")
    return FormatOptionModel(name=name, state="unavailable", reason=_CAPABILITY_UNAVAILABLE_REASON)


def _bundle_option(bundle_active: bool) -> BundleOptionModel:
    if bundle_active:
        return BundleOptionModel(state="available")
    return BundleOptionModel(state="unavailable", reason=_CAPABILITY_UNAVAILABLE_REASON)


def _party_field_coverages(coverage: EnrichmentCoverage) -> tuple[EnrichmentCoverage, ...]:
    """One code-index row gives all the party cells, so coverage of the kind is coverage of the
    others, including for profiles stored with the kind alone.
    """
    if coverage.field != PARTY_KIND_FIELD:
        return (coverage,)
    return tuple(dataclasses.replace(coverage, field=field) for field in PARTY_FIELDS)


def _enrichment_option(
    coverage: EnrichmentCoverage,
    *,
    capabilities: DatasetsCapabilities,
    long_layout_tokens: Collection[str],
) -> EnrichmentOptionModel | None:
    # A stored profile can list a subject column's kind, which the columns option refuses.
    if coverage.field not in capabilities.enrichment_fields or not enrichment_qualifies(
        coverage.column, coverage.field
    ):
        return None
    available = coverage.covered == coverage.entities
    token = f"{coverage.column}_{coverage.field}"
    return EnrichmentOptionModel(
        column=coverage.column,
        field=coverage.field,
        token=token,
        state="available" if available else "partial",
        reason=None if available else _ENRICHMENT_PARTIAL_REASON,
        coverage=EnrichmentCoverageCountsModel(
            entities=coverage.entities, covered=coverage.covered
        ),
        missing=[MissingEntityModel(ref=ref, label=label) for ref, label in coverage.missing],
        truncated=coverage.truncated,
        in_long_layout=token in long_layout_tokens,
    )


def _pivot_option(
    analysis: PivotFeasibility, *, capabilities: DatasetsCapabilities
) -> PivotOptionModel:
    """A collision of stringified `columns` values has no `varying`, since there is no duplicate key
    group.
    """
    if analysis.duplicate_keys:
        return PivotOptionModel(
            index=analysis.index,
            columns=analysis.columns,
            state="unavailable",
            reason=_PIVOT_NOT_UNIQUE_REASON,
            varying=[
                VaryingColumnModel(column=column, distinct=distinct)
                for column, distinct in analysis.varying
            ],
        )
    if not analysis.homogeneous:
        return PivotOptionModel(
            index=analysis.index,
            columns=analysis.columns,
            state="unavailable",
            reason=_PIVOT_NOT_HOMOGENEOUS_REASON,
        )

    if not analysis.unique:
        return PivotOptionModel(
            index=analysis.index,
            columns=analysis.columns,
            state="unavailable",
            reason=_PIVOT_NOT_UNIQUE_REASON,
        )

    unavailable_formats = [
        UnavailableFormatModel(format=format_name, reason=reason)
        for format_name in _FORMAT_COLUMN_CAP_KEYS
        if (reason := _pivot_format_refusal(analysis, format_name, capabilities=capabilities))
        is not None
    ]

    return PivotOptionModel(
        index=analysis.index,
        columns=analysis.columns,
        state="partial" if unavailable_formats else "available",
        width=analysis.width,
        cells=analysis.cells,
        unavailable_formats=unavailable_formats or None,
    )


def _pivot_format_refusal(
    analysis: PivotFeasibility, format_name: str, *, capabilities: DatasetsCapabilities
) -> str | None:
    column_cap = FORMAT_COLUMN_CAPS[_FORMAT_COLUMN_CAP_KEYS[format_name]]
    if column_cap is not None and analysis.width > column_cap:
        return _PIVOT_OVER_COLUMN_CAP_REASON
    if analysis.cells > capabilities.caps.pivot_max_output_cells:
        return _PIVOT_OVER_CELL_CAP_REASON
    return None


def _groupby_options(
    *, capabilities: DatasetsCapabilities, code_systems: Collection[str] | None
) -> GroupbyOptionsModel:
    if capabilities.summability_declarations_live:
        axes = [
            {"name": axis}
            for axis in capabilities.summable_axes
            if code_systems is None or axis in code_systems
        ]
        return GroupbyOptionsModel(state="available", axes=axes)
    return GroupbyOptionsModel(state="unavailable", reason=_CAPABILITY_UNAVAILABLE_REASON, axes=[])
