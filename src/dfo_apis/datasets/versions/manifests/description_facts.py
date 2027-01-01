from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping, Sequence
from typing import Literal, NamedTuple, cast

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from dfo_frame_grammar import TIME_PERIOD_COLUMN, Frame, collation_sort_keys
from pydantic import MISSING

from dfo_data_tools.description.records.facts import (
    DimensionFacts,
    DimensionValue,
    FixedValue,
    RoleCount,
    SeriesFacts,
    SourceUnitCount,
    Span,
    StatusCounts,
    VariableFacts,
)
from dfo_data_tools.description.records.steps import ComposedUnit, SimpleUnit, Unit, VariableSide
from dfo_data_tools.description.records.stored import TEXT_MAX_LENGTH, clipped
from dfo_data_tools.description.words.vocabulary import MEASUREMENT_DENOMINATOR
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import StatVarRow
from dfo_data_tools.indexes.code_index.views.flow_family import flow_family
from dfo_data_tools.materialise.frames.statistics import (
    RoleFigure,
    SeriesCounts,
    SeriesFigures,
    SeriesSummary,
    compute_series_statistics_table,
    fold_series_figures,
    summarise_series,
)
from dfo_data_tools.materialise.vocabulary.continued_series import (
    ContinuedSeries,
)
from dfo_data_tools.materialise.vocabulary.trace import stated_five_tuples
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR
from dfo_data_tools.platform.vocabulary.roles import FlowFamily, declared_role_for

logger = logging.getLogger(__name__)


FIGURES_UNORDERED_EVENT = "datasets_figures_frame_unordered"
"""Logged when `series_figures` must fold a long frame in one pass."""


WarningDestination = Literal["gap", "diagnostics", "step", "caveat", "warning", "retired"]


class WarningRoute(NamedTuple):
    """A warning code's destination and the wire member that includes it there."""

    destination: WarningDestination
    member: str | None


WARNING_DESTINATIONS: Mapping[str, WarningRoute] = {
    "revision_unavailable": WarningRoute("gap", "freshness.source_release"),
    "processing_level_undeclared": WarningRoute("diagnostics", "diagnostics"),
    "origin_catalogue_stale": WarningRoute("diagnostics", "diagnostics"),
    "stat_vars_summed": WarningRoute("step", "steps.summed"),
    "facet_default_selected": WarningRoute("step", "steps.choice"),
    "deflator_projected": WarningRoute("caveat", "caveats.estimated"),
    "currency_unmapped_omitted": WarningRoute("step", "steps.left_out"),
    "deflator_missing_omitted": WarningRoute("step", "steps.left_out"),
    "withheld_by_registry": WarningRoute("caveat", "caveats.coverage_gap"),
    "un_system_unavailable": WarningRoute("caveat", "caveats.coverage_gap"),
    "reporters_summed": WarningRoute("caveat", "caveats.reporters_summed"),
    "reporters_combined": WarningRoute("caveat", "caveats.reporters_combined"),
    "coverage_below_scope": WarningRoute("warning", "warnings"),
    "date_coverage_partial": WarningRoute("warning", "warnings"),
    "empty_result": WarningRoute("warning", "warnings"),
    "enrichment_unavailable": WarningRoute("warning", "warnings"),
    "official_donors_read": WarningRoute("warning", "warnings"),
    "places_or_donors_overlap": WarningRoute("warning", "warnings"),
    "amounts_overlap": WarningRoute("warning", "warnings"),
    "unit_not_as_stated": WarningRoute("warning", "warnings"),
    "currency_not_yet_shared": WarningRoute("warning", "warnings"),
    "figures_differ_from_source": WarningRoute("warning", "warnings"),
    "years_not_final": WarningRoute("warning", "warnings"),
    "observation_attributes_in_notes": WarningRoute("warning", "warnings"),
    "members_deduplicated": WarningRoute("retired", None),
}
"""A code moves into the description when it states a fact every request yielding the same
`content_version` shares; one that depends on the request, rendering or instance stays a warning
or a diagnostic.
"""


def reader_warnings(facts: Mapping[str, object]) -> list[dict[str, object]]:
    """The warnings a reader of the figures gets: all but those about how DFO prepared the version,
    unlisted codes included.
    """
    left_out = {
        code
        for code, route in WARNING_DESTINATIONS.items()
        if route.destination in {"gap", "diagnostics", "retired"}
    }
    warnings = cast("Sequence[dict[str, object]]", facts.get("warnings", ()))
    return [warning for warning in warnings if warning["code"] not in left_out]


CHOICE_RANKING = ("places_covered", "years_covered", "observation_count")

CHOOSE_SOURCE_OP = "choose_source"


CHOOSE_SOURCE_POLICY = "facet_default_by_coverage"


SUM_VARIABLES_OP = "sum_variables"


SUM_VARIABLES_POLICY = "sum_family_members"


CONVERT_OP = "convert"


CONVERT_POLICY = "convert_by_rate_and_deflator"


CONTINUE_SERIES_POLICY = "continue_with_source_estimates"


RETRIEVE_OP = "retrieve"


COMBINED = "reporters_combined"


# Must match the reason `dfo_data_tools.materialise.facets.facets` names. An unopposed fallback is
# no choice.
CHOSEN_OVER_DISAGREEMENT = "most_observations_over_disagreement"


# A trace from before conversions counted what they left out names them only in its warnings.
CONVERSION_GAP_CODES = ("currency_unmapped_omitted", "deflator_missing_omitted")


MAX_SUMMED_NAMED = 64


MAX_CHOICE_OTHERS = 32


_DCID_PREFIX = "dcid:"


YEARS_DIMENSION = "years"


_SHAPE_PROPERTIES = {
    "population_type": "populationType",
    "measured_property": "measuredProperty",
    "stat_type": "statType",
    "measurement_qualifier": "measurementQualifier",
}


METHOD_STATUS_PACKAGE = "dfo_data_tools.indexes.source_facts"


METHOD_STATUS_FILE = "method_status.json"


ROLE_VALUES_MAX = 500
"""A role with more keeps those held by the most `StatVar`s and is `partial`."""


def variable_facts(
    *,
    definition: Mapping[str, object],
    trace: Mapping[str, object],
    code_index: CodeIndex,
    roles: Sequence[RoleFigure] | None,
) -> VariableFacts:
    """A `spec_` version's population. `roles` is `None` where nothing recorded the entities filling
    each role, whose values are then unknown.
    """
    identity = cast("Mapping[str, object]", definition["identity"])
    resolved = resolved_variables(trace)
    counts = [count for _, count in resolved]
    with_data = None if None in counts else sum(1 for count in counts if count)
    member_count = trace.get("family_member_count")
    admitted, admitted_from = (
        (member_count, "family_member_count")
        if isinstance(member_count, int)
        else (len(resolved), "resolved_variables")
    )
    counted = [ref for ref, count in resolved if count or with_data is None]
    rows = [row for ref in counted if (row := code_index.statvar_by_dcid(ref)) is not None]
    declared = _declared_roles(trace, roles or ())
    fixed, open_slots = _bindings(identity, code_index, declared=declared)
    role_dims = (
        role_dimensions(identity, roles)
        if roles is not None
        else _unread_role_dimensions(identity, declared)
    )
    dimensions = [*role_dims, *_unread_narrowed(open_slots)] or None
    if any(code_index.statvar_by_dcid(ref) is not None for ref, _ in resolved):
        dimensions = [
            *role_dims,
            *_dimensions(
                rows,
                open_slots=open_slots,
                fixed={item.property for item in fixed},
                partial=len(rows) < len(counted),
            ),
        ]
    shape = cast("Mapping[str, object]", identity.get("shape", {}))
    denominator = bounded_text(measurement_denominator(identity, trace))
    return VariableFacts(
        shape=[
            *(
                FixedValue(property=prop, value=value)
                for member, prop in _SHAPE_PROPERTIES.items()
                if (value := bounded_text(shape.get(member))) is not None
            ),
            *(
                [FixedValue(property=MEASUREMENT_DENOMINATOR, value=denominator)]
                if denominator is not None
                else []
            ),
        ],
        variable=bounded_text(resolved[0][0]) if len(resolved) == 1 else None,
        fixed=fixed,
        dimensions=dimensions,
        admitted_at_mint=admitted,
        admitted_from=admitted_from,
        with_data=with_data,
        family=minted_flow_family(identity, trace, code_index=code_index),
    )


def measurement_denominator(
    identity: Mapping[str, object], trace: Mapping[str, object]
) -> str | None:
    """The shape's denominator, else the one the trace read for every `StatVar`, as for a shape
    whose denominator search left it unresolved.
    """
    shape = cast("Mapping[str, object]", identity.get("shape") or {})
    named = shape.get("measurement_denominator")
    if isinstance(named, Mapping) and isinstance(ref := named.get("ref"), str):
        return ref
    entries = cast("Sequence[Mapping[str, object]]", trace.get("resolved_stat_vars", ()))
    stated = stated_five_tuples(entries)
    if not entries or len(stated) < len(entries):
        return None
    denominators = {five_tuple.measurement_denominator for five_tuple in stated.values()}
    return denominators.pop() if len(denominators) == 1 else None


def minted_flow_family(
    identity: Mapping[str, object], trace: Mapping[str, object], *, code_index: CodeIndex
) -> FlowFamily | None:
    resolved = resolved_variables(trace)
    counts_known = all(count is not None for _, count in resolved)
    counted = [ref for ref, count in resolved if count or not counts_known]
    rows = [row for ref in counted if (row := code_index.statvar_by_dcid(ref)) is not None]
    shape = cast("Mapping[str, object]", identity.get("shape", {}))
    return flow_family(
        index=code_index,
        population_type=bounded_text(shape.get("population_type")),
        stat_vars=counted,
        members=[row.constraint_properties for row in rows],
    )


def _declared_roles(trace: Mapping[str, object], roles: Sequence[RoleFigure]) -> tuple[str, ...]:
    if roles:
        return tuple(figure.role for figure in roles)
    entries = cast("Sequence[Mapping[str, object]]", trace.get("resolved_stat_vars", ()))
    declared = (cast("Sequence[str]", entry.get("roles", ())) for entry in entries)
    return tuple(dict.fromkeys(role for named in declared for role in named))


def _bindings(
    identity: Mapping[str, object], code_index: CodeIndex, *, declared: tuple[str, ...]
) -> tuple[list[FixedValue], dict[str, list[str]]]:
    """The fixed values of the identity and each open slot's narrowing codes. A set of one code
    reads as that code bound alone.
    """
    fixed = [
        FixedValue(property=prop, value=value)
        for key, refs in cast("Mapping[str, Sequence[str]]", identity.get("entities", {})).items()
        if isinstance(refs, list)
        and len(refs) == 1
        and (prop := bounded_text(declared_role_for(key, declared) or key)) is not None
        and (value := bounded_text(refs[0])) is not None
    ]
    open_slots: dict[str, list[str]] = {}
    for slot in cast("Sequence[Mapping[str, object]]", identity.get("slots", ())):
        if (prop := bounded_text(slot["property"])) is None:
            continue
        binding = cast("Mapping[str, object]", slot.get("binding", {}))
        state = binding.get("state")
        ref = bounded_text(binding.get("ref"))
        refs = sorted(
            {
                bounded
                for member in cast("Sequence[object]", binding.get("refs", ()))
                if (bounded := bounded_text(member)) is not None
            }
        )
        if state == "set" and len(refs) == 1:
            state, ref = "value", refs[0]
        if state == "exact" and ref is not None:
            fixed.append(FixedValue(property=prop, value=ref))
        elif state == "value" and ref is not None:
            if len(code_index.expansion(ref)) > 1:
                open_slots[prop] = [ref]
            else:
                fixed.append(FixedValue(property=prop, value=ref))
        elif state == "set":
            open_slots[prop] = refs
        else:
            open_slots[prop] = []
    return fixed, open_slots


def role_dimensions(
    identity: Mapping[str, object], roles: Sequence[RoleFigure]
) -> list[DimensionFacts]:
    """Each role the identity does not bind to one entity. A role whose name `bounded_text` would
    change is left out, as the record cannot name it.
    """
    held = {figure.role: figure for figure in roles}
    return [
        _narrowed(role_dimension(held[role]), refs)
        for role, refs in _open_roles(identity, tuple(held)).items()
    ]


def _unread_role_dimensions(
    identity: Mapping[str, object], declared: Sequence[str]
) -> list[DimensionFacts]:
    return [
        _narrowed(
            DimensionFacts(
                property=role, within=None, values=None, undeclared_variables=0, partial=False
            ),
            refs,
        )
        for role, refs in _open_roles(identity, tuple(declared)).items()
    ]


def _narrowed(dimension: DimensionFacts, refs: list[str]) -> DimensionFacts:
    return dimension.model_copy(update={"within_set": refs}) if refs else dimension


def _open_roles(identity: Mapping[str, object], roles: tuple[str, ...]) -> dict[str, list[str]]:
    held = tuple(role for role in roles if bounded_text(role) == role)
    bound: dict[str, list[str]] = {}
    entities = cast("Mapping[str, object]", identity.get("entities", {}))
    for key, refs in entities.items():
        if (role := declared_role_for(key, held)) is not None:
            named = {bounded_text(ref) for ref in refs} if isinstance(refs, list) else set()
            bound[role] = sorted(ref for ref in named if ref is not None)
    ordered = dict.fromkeys([*bound, *held])
    return {role: bound.get(role, []) for role in ordered if len(bound.get(role, [])) != 1}


def role_dimension(figure: RoleFigure) -> DimensionFacts:
    ranked = sorted(figure.values, key=lambda value: (-value.variables, value.ref))
    kept = {
        ref: value.variables
        for value in ranked[:ROLE_VALUES_MAX]
        if (ref := bounded_text(bare(value.ref))) is not None
    }
    return DimensionFacts(
        property=figure.role,
        within=None,
        values=[DimensionValue(value=ref, variables=kept[ref]) for ref in sorted(kept)],
        undeclared_variables=0,
        partial=len(figure.values) > ROLE_VALUES_MAX,
    )


def _dimensions(
    rows: Sequence[StatVarRow],
    *,
    open_slots: Mapping[str, list[str]],
    fixed: set[str],
    partial: bool,
) -> list[DimensionFacts]:
    declared = {prop for row in rows for prop in row.constraint_properties}
    unnamed = sorted(declared - fixed - set(open_slots))
    dimensions = []
    for prop in [*open_slots, *unnamed]:
        held: dict[str, int] = {}
        for row in rows:
            if (value := row.constraint_properties.get(prop)) is not None:
                held[value] = held.get(value, 0) + 1
        narrowed = open_slots.get(prop, [])
        dimensions.append(
            DimensionFacts(
                property=prop,
                within=narrowed[0] if len(narrowed) == 1 else None,
                within_set=narrowed if len(narrowed) > 1 else MISSING,
                values=[
                    DimensionValue(value=value, variables=count)
                    for value, count in sorted(held.items())
                ],
                undeclared_variables=sum(
                    1 for row in rows if prop not in row.constraint_properties
                ),
                partial=partial,
            )
        )
    return dimensions


def _unread_narrowed(open_slots: Mapping[str, list[str]]) -> list[DimensionFacts]:
    return [
        DimensionFacts(
            property=prop,
            within=refs[0] if len(refs) == 1 else None,
            within_set=refs if len(refs) > 1 else MISSING,
            values=None,
            undeclared_variables=0,
            partial=False,
        )
        for prop, refs in open_slots.items()
        if refs
    ]


def resolved_variables(trace: Mapping[str, object]) -> list[tuple[str, int | None]]:
    entries = cast("Sequence[Mapping[str, object]]", trace.get("resolved_stat_vars", ()))
    resolved = []
    for entry in entries:
        count = entry.get("observation_count")
        resolved.append((bare(cast(str, entry["ref"])), count if isinstance(count, int) else None))
    return resolved


def series_facts(
    figures: SeriesFigures | SeriesCounts, *, rows: int | None, periods: int | None
) -> SeriesFacts:
    """Text passes through `bounded_text`, as a published frame's cells can be longer than a record
    allows.
    """
    return SeriesFacts(
        series=figures.series,
        rows=rows,
        periods=periods,
        span=None if figures.span is None else Span(start=figures.span[0], end=figures.span[1]),
        grain=figures.grain,
        latest_period=figures.latest_period,
        series_reaching_latest=figures.series_reaching_latest,
        entities_by_role=[
            RoleCount(role=role, entities=count.entities)
            for count in figures.entities_by_role
            if (role := bounded_text(count.role)) is not None
        ],
        by_source_unit=[
            SourceUnitCount(
                source=None if count.source is None else bounded_text(bare(count.source)),
                unit=unit_from_cell(count.unit),
                series=count.series,
            )
            for count in figures.by_source_unit
        ],
        status=StatusCounts(
            estimated=figures.status.estimated, provisional=figures.status.provisional
        ),
    )


FIGURES_SLICE_ROWS = 5_000
"""A smaller slice lowers peak memory and costs time per slice. A single group longer than this is
one slice.
"""


def series_figures(frame: Frame, *, continuing: Sequence[ContinuedSeries]) -> SeriesFigures:
    """The statistics by observation group, equal to one pass over the whole frame, counting an
    estimate continuation with the group it continues.
    """
    return fold_series_figures(
        (
            compute_series_statistics_table(part)
            for part in series_slices(frame, rows=FIGURES_SLICE_ROWS)
        ),
        continuing=continuing,
    )


def frame_summary(frame: Frame) -> SeriesSummary:
    """`frame_summary(frame).counted(continuing)` must give the numbers `series_figures` gives."""
    return summarise_series(
        compute_series_statistics_table(part)
        for part in series_slices(frame, rows=FIGURES_SLICE_ROWS)
    )


def series_slices(frame: Frame, *, rows: int) -> Iterator[Frame]:
    """`frame` in consecutive slices cut only where the `(stat_var, role cells)` group changes, so
    that no observation group or continuation spans two. A frame with a group in more than one
    run is one slice.
    """
    table = frame.table
    count = table.num_rows
    if count <= rows:
        yield frame
        return
    starts = _group_starts(frame)
    if starts is None:
        logger.warning(
            "description record: a frame group appears in more than one run, "
            "computing figures in one pass rows=%d",
            count,
            extra={JSON_FIELDS_ATTR: {"event": FIGURES_UNORDERED_EVENT, "rows": count}},
        )
        yield frame
        return
    cut = 0
    while cut < count:
        end = int(starts[np.searchsorted(starts, cut + rows, side="right") - 1])
        if end <= cut:
            end = int(starts[np.searchsorted(starts, cut, side="right")])
        yield Frame(columns=frame.columns, table=table.slice(cut, end - cut))
        cut = end


def _group_starts(frame: Frame) -> np.ndarray | None:
    """`None` when a group appears in more than one run, where slicing would split it."""
    table = frame.table
    count = table.num_rows
    group_columns = frame.columns[: frame.columns.index(TIME_PERIOD_COLUMN)]
    keys = collation_sort_keys(table, group_columns)
    same = pa.repeat(pa.scalar(True), count - 1)
    for column in keys.columns:
        values = column.chunk(0) if column.num_chunks == 1 else column.combine_chunks()
        same = pc.and_(pc.equal(values.slice(1), values.slice(0, count - 1)), same)
    starts = np.concatenate(([0], pc.add(pc.indices_nonzero(pc.invert(same)), 1).to_numpy()))
    if keys.take(starts).group_by(keys.column_names).aggregate([]).num_rows < len(starts):
        return None
    return np.concatenate((starts, [count]))


def period_count(table: pa.Table) -> int:
    return pc.count_distinct(table.column(TIME_PERIOD_COLUMN), mode="all").as_py()


def unit_from_cell(cell: str | Mapping[str, object] | None) -> Unit:
    """A frame `unit` cell's JSON form as a stored unit."""
    if cell is None:
        return None
    if isinstance(cell, str):
        ref = bounded_text(bare(cell))
        return None if ref is None else SimpleUnit(ref=ref)
    if "numerator" in cell:
        return ComposedUnit(
            numerator=_unit_side(cell["numerator"]), denominator=_unit_side(cell["denominator"])
        )
    return SimpleUnit.model_validate(dict(cell))


def _unit_side(side: object) -> SimpleUnit | VariableSide:
    if isinstance(side, str):
        return SimpleUnit(ref=bounded_text(bare(side)) or bare(side))
    side = cast("Mapping[str, object]", side)
    if "stat_var" in side:
        return VariableSide(stat_var=bare(cast(str, side["stat_var"])))
    return SimpleUnit.model_validate(dict(side))


def bounded_text(value: object, *, limit: int = TEXT_MAX_LENGTH) -> str | None:
    """`value` as a record stores it, without U+0000 and clipped. All copied text passes through
    here, as a failed record insert would roll back the version row.
    """
    if not isinstance(value, str) or not (text := value.replace("\x00", "")):
        return None
    return clipped(text, limit=limit)


def bare(ref: str) -> str:
    return ref.removeprefix(_DCID_PREFIX)
