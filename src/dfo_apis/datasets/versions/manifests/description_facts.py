from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping, Sequence
from typing import Literal, NamedTuple, cast

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from dfo_frame_grammar import TIME_PERIOD_COLUMN, Frame, collation_sort_keys
from pydantic import MISSING

from dfo_apis.stores.dataset_records.version_facts import FrameLineage
from dfo_data_tools.description.records.facts import (
    DescriptionRecord,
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
    continued_series_of_entries,
)
from dfo_data_tools.materialise.vocabulary.trace import stated_five_tuples
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR
from dfo_data_tools.platform.vocabulary.roles import FlowFamily, declared_role_for

logger = logging.getLogger(__name__)


FIGURES_UNORDERED_EVENT = "datasets_figures_frame_unordered"
"""The `event` of the line logged when `frame_figures` folds a frame in which a group
appears in more than one run in one pass; it carries the frame's `rows`. It fires only for
frames longer than `FIGURES_SLICE_ROWS`: a shorter frame folds in one pass before group
detection runs."""


WarningDestination = Literal["gap", "diagnostics", "step", "caveat", "warning", "retired"]
"""Where a warning code's fact goes: a description gap, the manifest's diagnostics, a step, a
caveat, the manifest's warnings, or nowhere for a retired code."""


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
"""Each Datasets warning code's destination. A code moves into the description when it states a
fact of the version, one every request yielding the same `content_version` shares; a code that
depends on the request, the rendering or the serving instance stays a warning or moves to
diagnostics. `origin_catalogue_stale` also leaves a `sources` gap when a name or licence is
unknown, and the two conversion gaps add a `coverage_gap` caveat pointing at the conversion."""


def reader_warnings(facts: Mapping[str, object]) -> list[dict[str, object]]:
    """The warnings in a version's `facts` that a reader of its figures gets, on a chart or in a
    download: all but those about how DFO prepared the version. A code `WARNING_DESTINATIONS`
    does not list is among them."""
    left_out = {
        code
        for code, route in WARNING_DESTINATIONS.items()
        if route.destination in {"gap", "diagnostics", "retired"}
    }
    warnings = cast("Sequence[dict[str, object]]", facts.get("warnings", ()))
    return [warning for warning in warnings if warning["code"] not in left_out]


CHOICE_RANKING = ("places_covered", "years_covered", "observation_count")
"""The ranking a deployment's default facet policy applies, in order."""


CHOOSE_SOURCE_OP = "choose_source"


CHOOSE_SOURCE_POLICY = "facet_default_by_coverage"


SUM_VARIABLES_OP = "sum_variables"


SUM_VARIABLES_POLICY = "sum_family_members"


CONVERT_OP = "convert"


CONVERT_POLICY = "convert_by_rate_and_deflator"


CONTINUE_SERIES_POLICY = "continue_with_source_estimates"


RETRIEVE_OP = "retrieve"


COMBINED = "reporters_combined"


# `dfo_data_tools.materialise.facets.facets` names this reason when a deployment's default policy picks one of
# several candidates that disagree. An unopposed fallback is no choice.
CHOSEN_OVER_DISAGREEMENT = "most_observations_over_disagreement"


# Conversion gaps a trace minted before conversions counted what they left out names only in
# its warnings: a caveat points at the conversion, with no count.
CONVERSION_GAP_CODES = ("currency_unmapped_omitted", "deflator_missing_omitted")


MAX_SUMMED_NAMED = 64


MAX_CHOICE_OTHERS = 32


_DCID_PREFIX = "dcid:"


YEARS_DIMENSION = "years"


# A collapse's frame names each code axis its groupby keeps `stat_var_<property>`.
AXIS_COLUMN_PREFIX = "stat_var_"


# Each identity `shape` member a record keeps, and the graph property it names.
_SHAPE_PROPERTIES = {
    "population_type": "populationType",
    "measured_property": "measuredProperty",
    "stat_type": "statType",
    "measurement_qualifier": "measurementQualifier",
}


METHOD_STATUS_PACKAGE = "dfo_data_tools.indexes.source_facts"


METHOD_STATUS_FILE = "method_status.json"


ROLE_VALUES_MAX = 500
"""The most values a role dimension stores, each about 50 bytes in the record. A role holding
more keeps those held by the most variables and is `partial`."""


def variable_facts(
    *,
    definition: Mapping[str, object],
    trace: Mapping[str, object],
    code_index: CodeIndex,
    roles: Sequence[RoleFigure] | None,
) -> VariableFacts:
    """A `spec_` version's population, from its definition, its trace, the code index and the
    entities filling each role in its observation groups, `None` where nothing recorded them.

    `shape` keeps each member the identity's shape names, by its graph property, and
    `variable` the one variable the trace resolved, when it resolved one. The definition fixes each role it binds to one entity and each constraint its slots bind
    to one code. A role, fixed or open, is named by its graph property, which an identity's
    `entities` key resolves to through `declared_role_for`, as at mint. Every other role in `roles` is an open dimension, and so is every other
    constraint the variables declare. Roles come first, those the definition's entities name
    in its order and then the rest in `roles` order. Then the slots that leave their
    constraint open, in slot order; then the other constraints by name. A role's values
    count the variables with data that have each entity (`role_dimensions`). A slot bound to a
    code with descendants narrows its dimension `within` that code, and a slot bound to a set
    of two or more codes narrows it to that set (`within_set`). With `roles` `None`, each
    role the trace indicates the mint declared and the definition leaves open is a dimension whose
    values are unknown. A constraint's values count
    the variables with data that have each, or every resolved variable where the trace records
    no observation counts. When the index has none of the variables, `dimensions` has the
    role dimensions and those that the definition narrows, whose values are unknown, and is `None`
    when there are none. A constraint dimension is
    `partial` when a variable with data is missing from the index.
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
    """The `measurementDenominator` the identity's shape names, as `{"ref": id}`, else the one every variable
    the trace resolved states (`dfo_data_tools.materialise.vocabulary.trace.stated_five_tuples`), else `None`. A shape
    whose denominator search left unresolved names none, and the trace's graph read of the
    variable states it (`PerCapita` for base Data Commons' per capita GDP)."""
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
    """The flow family of a `spec_` version with `identity` and `trace` (`flow_family`), over
    the variables the trace resolved with data, or every resolved variable where it records
    no observation counts. `None` reads as `GENERIC_ROLE_WORDING`."""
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
    """The roles in the version's observation groups, else the roles its trace indicates the mint declared."""
    if roles:
        return tuple(figure.role for figure in roles)
    entries = cast("Sequence[Mapping[str, object]]", trace.get("resolved_stat_vars", ()))
    declared = (cast("Sequence[str]", entry.get("roles", ())) for entry in entries)
    return tuple(dict.fromkeys(role for named in declared for role in named))


def _bindings(
    identity: Mapping[str, object], code_index: CodeIndex, *, declared: tuple[str, ...]
) -> tuple[list[FixedValue], dict[str, list[str]]]:
    """The values the identity fixes, in its order, and each slot it leaves open with the
    codes it narrows that slot to: one code with descendants, the two or more codes of a set,
    sorted, else none. A set of one code reads as that code bound alone. A role is named by
    the declared role its key resolves to, else by the key. Each property and ref passes
    through `bounded_text`, and one it leaves empty is left out."""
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


class UnrecordedSets(NamedTuple):
    """The sets a `spec_` record written before sets were recorded leaves out
    (`unrecorded_sets`)."""

    fills: dict[int, list[str]]
    """Each dimension the record holds without its set, by its position in
    `variables.dimensions`, with the set a fresh record narrows it to."""
    dropped: list[str]
    """Each property the definition narrows to a set that the record holds no dimension for,
    as a summed collapse made before sets were recorded sums the set's dimension away."""


def unrecorded_sets(
    record: DescriptionRecord, *, definition: Mapping[str, object], code_index: CodeIndex
) -> UnrecordedSets:
    """The sets `definition`, the `spec_` version's stored definition, narrows a dimension of
    `record` to that `record` does not have.

    A slot bound to a set of two or more codes narrows its dimension to that set, read as
    `variable_facts` reads it (`_bindings`). A dimension of that property with neither
    `within` nor `within_set` was recorded before sets were, and is in `fills`. A
    property with no dimension in a record with dimensions is in `dropped`. A record
    whose dimensions are unknown, or a computed one, leaves out none."""
    variables = record.variables
    if variables is None or variables.dimensions is None or record.computed is not None:
        return UnrecordedSets(fills={}, dropped=[])
    identity = cast("Mapping[str, object]", definition["identity"])
    _, open_slots = _bindings(identity, code_index, declared=())
    sets = {prop: refs for prop, refs in open_slots.items() if len(refs) > 1}
    fills = {
        position: sets[dimension.property]
        for position, dimension in enumerate(variables.dimensions)
        if dimension.property in sets
        and dimension.within is None
        and dimension.within_set is MISSING
    }
    held = {dimension.property for dimension in variables.dimensions}
    return UnrecordedSets(fills=fills, dropped=[prop for prop in sets if prop not in held])


def role_dimensions(
    identity: Mapping[str, object], roles: Sequence[RoleFigure]
) -> list[DimensionFacts]:
    """Each role in `roles` the identity does not bind to one entity, as an open dimension.

    An identity's `entities` key resolves to a role through `declared_role_for`, as at mint. A
    role it binds to several is narrowed to them (`within_set`).
    The roles it names come first, in its order, then the rest in `roles` order. A role
    with more than `ROLE_VALUES_MAX` entities keeps those shared by the most variables, ties by
    ref, and is `partial`; each kept value's count is whole. A role whose name `bounded_text`
    would change is left out, as the record cannot name it.
    """
    held = {figure.role: figure for figure in roles}
    return [
        _narrowed(role_dimension(held[role]), refs)
        for role, refs in _open_roles(identity, tuple(held)).items()
    ]


def _unread_role_dimensions(
    identity: Mapping[str, object], declared: Sequence[str]
) -> list[DimensionFacts]:
    """Each role in `declared` the identity does not bind to one entity, ordered as
    `role_dimensions` orders them, as an open dimension whose values are unknown."""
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
    """`dimension` narrowed to `refs`, two or more, or as it is for none."""
    return dimension.model_copy(update={"within_set": refs}) if refs else dimension


def _open_roles(identity: Mapping[str, object], roles: tuple[str, ...]) -> dict[str, list[str]]:
    """The roles of `roles` the identity does not bind to one entity, each with the several it
    binds, sorted: those its `entities` name, in its order, then the rest in `roles` order. A role
    whose name `bounded_text` would change is left out."""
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
    """Each of `open_slots` that the definition narrows to some codes, as a dimension whose values
    are unknown."""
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
    """Each resolved variable's bare dcid and observation count, `None` where the trace
    records none."""
    entries = cast("Sequence[Mapping[str, object]]", trace.get("resolved_stat_vars", ()))
    resolved = []
    for entry in entries:
        count = entry.get("observation_count")
        resolved.append((bare(cast(str, entry["ref"])), count if isinstance(count, int) else None))
    return resolved


def series_facts(
    figures: SeriesFigures | SeriesCounts, *, rows: int | None, periods: int | None
) -> SeriesFacts:
    """A version's observation-group facts, from its statistics by observation group, or the counts from its group summary
    under its continuations (`SeriesSummary.counted`), and its row and period counts. Role
    names and source refs pass through `bounded_text`, since a published frame's cells have
    longer text than a record does."""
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
"""The rows `frame_figures` computes statistics over at once: a slice holds at most this many
unless one `(stat_var, role cells)` group alone holds more, and a short slice may precede a
group longer than the bound. Two cases defeat the bound: a frame in which a group appears in
more than one run is folded in one pass, and group detection reads the `stat_var` and role
columns of the whole frame. Smaller slices lower the peak memory of the record build and add
per-slice time."""


def frame_figures(frame: Frame, *, lineage: FrameLineage) -> SeriesFigures:
    """The statistics by observation group for an `ops_` version's frame, folded as a mint folds its statistics
    tables, an observation group and the estimates continuing it counting once under the continuations its
    `lineage` stores (`FrameLineage.continuations`), as Presentation groups them.

    The statistics are computed over `series_slices` of the frame and folded with no
    Parquet file, so one pass has at most one slice's rows in working memory; the numbers
    equal one pass over the whole frame. Two cases defeat the slicing: a frame in which a
    group appears in more than one run is folded in one pass (logged as
    `FIGURES_UNORDERED_EVENT`, only for a frame longer than `FIGURES_SLICE_ROWS`; a shorter
    frame folds in one pass before group detection runs), and group detection reads the
    `stat_var` and role columns of the whole frame."""
    return series_figures(frame, continuing=continued_series_of_entries(lineage.continuations))


def series_figures(frame: Frame, *, continuing: Sequence[ContinuedSeries]) -> SeriesFigures:
    """`frame_figures` of any version's frame, under the continuations `continuing`."""
    return fold_series_figures(
        (
            compute_series_statistics_table(part)
            for part in series_slices(frame, rows=FIGURES_SLICE_ROWS)
        ),
        continuing=continuing,
    )


def frame_summary(frame: Frame) -> SeriesSummary:
    """The summary by observation group for an `ops_` version's frame (`dfo_data_tools.materialise.frames.statistics.SeriesSummary`),
    computed over the slices `frame_figures` folds, so `frame_summary(frame).counted(continuing)`
    gives the numbers `frame_figures` gives under the lineage storing those continuations."""
    return summarise_series(
        compute_series_statistics_table(part)
        for part in series_slices(frame, rows=FIGURES_SLICE_ROWS)
    )


def series_slices(frame: Frame, *, rows: int) -> Iterator[Frame]:
    """`frame` in consecutive slices of at most `rows` rows, each cut where the
    `(stat_var, role cells)` group changes, so a group longer than `rows` is one slice.

    An observation group also uses unit, method and provenance to identify its rows, and a continuing row pairs
    with a row of the same group (`continued_series.continuation_leads`), so no observation groups and no
    continuation spans two slices. Slices keep the frame's row order, so the statistics rows of
    the slices, in order, are the rows of the whole frame in its order, and the fold
    (`fold_series_figures`) gives the same numbers.

    A canonical frame orders its rows by `collation_sort_keys` over `stat_var`, the role
    columns, then the rest of its grain (`grammar.derive_columns`), so each group's rows are
    contiguous. A publish checks that order when it hashes the frame (`frame_sha256`). Groups
    contiguous in any order slice alike, and the numbers stay in first-appearance order. A
    frame in which a group appears in more than one run is one slice."""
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
    """The row positions where each `(stat_var, role cells)` group of `frame` starts, then
    its row count, or `None` when a group appears in more than one run (more runs than
    distinct group keys), the one case in which slicing would split a group. The whole-frame
    comparison arrays are freed on return, before the first slice is cut."""
    table = frame.table
    count = table.num_rows
    group_columns = frame.columns[: frame.columns.index(TIME_PERIOD_COLUMN)]
    keys = collation_sort_keys(table, group_columns)
    # Each row against the one before it: `same` where its group key is equal, compared
    # column by column.
    same = pa.repeat(pa.scalar(True), count - 1)
    for column in keys.columns:
        values = column.chunk(0) if column.num_chunks == 1 else column.combine_chunks()
        same = pc.and_(pc.equal(values.slice(1), values.slice(0, count - 1)), same)
    starts = np.concatenate(([0], pc.add(pc.indices_nonzero(pc.invert(same)), 1).to_numpy()))
    if keys.take(starts).group_by(keys.column_names).aggregate([]).num_rows < len(starts):
        return None
    return np.concatenate((starts, [count]))


def period_count(table: pa.Table) -> int:
    """How many distinct `time_period` cells `table` has, a null counting as one."""
    return pc.count_distinct(table.column(TIME_PERIOD_COLUMN), mode="all").as_py()


def unit_from_cell(cell: str | Mapping[str, object] | None) -> Unit:
    """A frame `unit` cell's JSON form as a stored unit: a ref, a converted unit
    `{currency, prices, base_year, deflation_basis}`, or a composed unit whose sides may count
    a variable. A ref passes through `bounded_text`."""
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
    """`value` as a record stores text read at mint: without its U+0000 characters, clipped
    to `limit` characters ending in "…" when longer, and `None` when it is not text or contains
    nothing else. Every text the builders copy in passes through here, so text read from the
    graph or a source's document can never fail the record, whose insert would roll back
    the version row."""
    if not isinstance(value, str) or not (text := value.replace("\x00", "")):
        return None
    return clipped(text, limit=limit)


def bare(ref: str) -> str:
    return ref.removeprefix(_DCID_PREFIX)
