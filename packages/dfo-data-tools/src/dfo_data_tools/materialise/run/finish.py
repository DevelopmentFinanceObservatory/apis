"""Builds versions, warnings, statistics, profiles and traces once generation returns."""

from __future__ import annotations

import time
from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import Protocol

from dfo_frame_grammar import FRAME_GRAMMAR_VERSION, frame_sha256

from dfo_data_tools.datacommons.sdmx.query import Among, ContainedIn, EntityFilter
from dfo_data_tools.indexes.code_index.model.types import PartyRow
from dfo_data_tools.materialise.conversion.convert import ConversionRecord
from dfo_data_tools.materialise.facets.candidates import (
    binds_no_place,
)
from dfo_data_tools.materialise.facets.selection import (
    FacetSelection,
    selected_continued_series,
)
from dfo_data_tools.materialise.frames.content_version import mint_version_from_digest
from dfo_data_tools.materialise.frames.frame_build import fold_method_periods
from dfo_data_tools.materialise.frames.statistics import (
    SeriesStatisticsSink,
    compute_series_statistics_table,
)
from dfo_data_tools.materialise.output.profile import measure_output_profile_from_chunks
from dfo_data_tools.materialise.run.dependencies import Dependencies
from dfo_data_tools.materialise.run.preview_generation import (
    PreviewOutcome,
)
from dfo_data_tools.materialise.run.request import MaterialisationRequest, MaterialisationResult

# `generation` imports `MaterialisationRequest` only under `TYPE_CHECKING`, so there is no cycle.
from dfo_data_tools.materialise.run.served_rows import (
    GroupOutcome,
    MemberOutcome,
    bare_stat_var_ref,
)
from dfo_data_tools.materialise.vocabulary.codes import (
    MATERIALISE_CODE_CATALOGUE,
    CountedEntityYears,
    CountedRefs,
    MaterialisationWarning,
    MemberFields,
    YearRange,
)
from dfo_data_tools.materialise.vocabulary.errors import MaterialisationUsageError
from dfo_data_tools.materialise.vocabulary.trace import ManifestTrace, ResolvedStatVar
from dfo_data_tools.materialise.vocabulary.window import (
    AppliedWindow,
    RequestedWindow,
    coverage_below_scope,
    unserved_entities,
)

_MAX_TRACE_EXAMPLES = 10


def _capped_distinct_examples[ExampleT: (str, tuple[str, str])](
    examples: Iterable[ExampleT],
) -> tuple[list[ExampleT], bool]:
    """Truncation counts distinct examples, not affected rows."""
    distinct = sorted(set(examples))
    return distinct[:_MAX_TRACE_EXAMPLES], len(distinct) > _MAX_TRACE_EXAMPLES


type _ConversionTables = tuple[str, str, str | None]


def _conversion_tables(record: ConversionRecord) -> _ConversionTables:
    return (record.recipe_id, record.exchange_rate_table_version, record.deflator_table_version)


def _conversion_trace_entry(
    tables: _ConversionTables, members: Sequence[tuple[str, ConversionRecord]]
) -> dict[str, object]:
    """Fallback and projected counts sum over every record, as each counts its definition's rows."""
    recipe_id, rate_table_version, deflator_table_version = tables
    entry: dict[str, object] = {"recipe": recipe_id, "rate_table_version": rate_table_version}
    if deflator_table_version is not None:
        entry["deflator_table_version"] = deflator_table_version
    entry["members"] = [
        {"stat_var": stat_var, "native_unit": native_unit}
        for stat_var, native_unit in sorted(
            {(bare_stat_var_ref(stat_var), record.native_unit_ref) for stat_var, record in members}
        )
    ]

    capped_fallback, fallback_truncated = _capped_distinct_examples(
        pair for _, record in members for pair in record.fallback_examples
    )
    entry["fallback"] = {
        "count": sum(record.fallback_count for _, record in members),
        "examples": [list(pair) for pair in capped_fallback],
        "truncated": fallback_truncated,
    }

    capped_projected, projected_truncated = _capped_distinct_examples(
        example for _, record in members for example in record.projected_examples
    )
    entry["projected"] = {
        "count": sum(record.projected_count for _, record in members),
        "examples": list(capped_projected),
        "truncated": projected_truncated,
    }
    if left_out := _left_out(record for _, record in members):
        entry["left_out"] = left_out
    return entry


def _left_out(records: Iterable[ConversionRecord]) -> list[dict[str, object]]:
    unmapped: set[str] = set()
    deflated: set[tuple[str, int]] = set()
    for record in records:
        unmapped.update(record.omitted_entities)
        deflated.update(
            (entity, year) for entity, years in record.deflator_omitted for year in years
        )
    left_out: list[dict[str, object]] = []
    if unmapped:
        left_out.append({"reason": "currency_unmapped", "count": len(unmapped), "of": "entities"})
    if deflated:
        left_out.append(
            {
                "reason": "deflator_missing",
                "count": len({entity for entity, _ in deflated}),
                "of": "entities",
            }
        )
        left_out.append(
            {"reason": "deflator_missing", "count": len(deflated), "of": "entity_periods"}
        )
    return left_out


def conversion_trace(
    converted: Iterable[tuple[str, ConversionRecord]],
) -> tuple[dict[str, object], ...] | None:
    """Sorted, so the trace is the same whatever order members arrive in."""
    by_tables: dict[_ConversionTables, list[tuple[str, ConversionRecord]]] = {}
    for stat_var, record in sorted(converted, key=lambda pair: pair[0]):
        by_tables.setdefault(_conversion_tables(record), []).append((stat_var, record))
    if not by_tables:
        return None
    return tuple(
        _conversion_trace_entry(tables, by_tables[tables])
        for tables in sorted(
            by_tables,
            key=lambda t: (t[0], t[1], t[2] is not None, t[2] or ""),
        )
    )


def _choices(selections: Iterable[FacetSelection]) -> tuple[dict[str, object], ...]:
    return tuple(entry for selection in selections if (entry := selection.choice_entry()))


def _continuations(
    selections: Iterable[FacetSelection], method_periods: Mapping[str, tuple[str, str]]
) -> tuple[dict[str, object], ...]:
    """A continuing method that supplies no served row is left out."""
    return tuple(
        {"axis": selection.axis, "method": method, "periods": list(method_periods[method])}
        for selection in selections
        if (method := selection.continued_by) is not None and method in method_periods
    )


def _source_revisions(dependencies: Dependencies) -> tuple[dict[str, object], ...]:
    """A source whose refresh token could not be read is left out."""
    tokens = dict(dependencies.sources) | dict(dependencies.conversion_sources)
    return tuple(
        {"source": source, "revision": token}
        for source, token in sorted(tokens.items())
        if token is not None
    )


def finish_member(
    request: MaterialisationRequest,
    outcome: MemberOutcome,
    *,
    materialiser_build: str,
    capability_version: str,
    parties: Mapping[str, PartyRow],
    dependencies: Dependencies,
    graph_revision: str | None,
) -> MaterialisationResult:
    """The output profile's graph fields are left to the caller, so finishing reads no graph."""
    frame_digest = frame_sha256(outcome.frame)
    content_version = mint_version_from_digest(frame_digest)
    statistics_sink = SeriesStatisticsSink(continuing=selected_continued_series(outcome.selections))
    statistics_sink.write(compute_series_statistics_table(outcome.frame))
    series_statistics = statistics_sink.finish()
    profile_start = time.perf_counter()
    output_profile = measure_output_profile_from_chunks(
        lambda: iter((outcome.frame,)), role_columns=request.declared_roles, parties=parties
    )
    output_profile_seconds = time.perf_counter() - profile_start
    method_periods: dict[str, tuple[str, str]] = {}
    fold_method_periods(method_periods, outcome.frame)

    trace = ManifestTrace(
        applied_window=(
            outcome.applied_window.as_trace_entry() if outcome.applied_window is not None else None
        ),
        graph_revision=graph_revision,
        source_revisions=_source_revisions(dependencies),
        resolved_stat_vars=(
            ResolvedStatVar(
                ref=request.stat_var,
                roles=request.declared_roles,
                observation_count=outcome.coverage.rows,
                stat_type=request.stat_type,
                measurement_denominator=request.measurement_denominator,
            ).as_trace_entry(),
        ),
        facets=tuple(selection.as_trace_entry() for selection in outcome.selections.values()),
        normalisations=(),
        choices=_choices(outcome.selections.values()),
        continuations=_continuations(outcome.selections.values(), method_periods),
        conversion=(
            conversion_trace(((request.stat_var, outcome.conversion_record),))
            if outcome.conversion_record is not None
            else None
        ),
        frame_grammar_version=FRAME_GRAMMAR_VERSION,
        materialiser_build=materialiser_build,
        capability_version=capability_version,
        family=request.family,
        stub_candidates=request.stub_candidates,
        multi_valued_candidates=request.multi_valued_candidates,
        coverage_gaps=tuple(gap.as_trace_entry() for gap in outcome.coverage_gaps),
        stated_units=outcome.stated_units,
    )

    return MaterialisationResult(
        frame_chunks=lambda: iter((outcome.frame,)),
        frame_sha256=frame_digest,
        content_version=content_version,
        trace=trace,
        coverage=outcome.coverage,
        warnings=build_warnings(request, outcome),
        series_statistics=series_statistics,
        output_profile=output_profile,
        conversion_record=outcome.conversion_record,
        member_conversion_records={request.stat_var: outcome.conversion_record},
        dependencies=dependencies,
        output_profile_seconds=output_profile_seconds,
        default_scope=outcome.default_scope.places,
        series_conversions=outcome.series_conversions,
        year_totals=outcome.year_totals,
        held_runs=outcome.held_runs,
        probe_empty=outcome.probe_empty,
        latest_years=outcome.latest_years,
        latest_served=outcome.latest_served,
        read_series=outcome.read_series,
        countries_fallback=_countries_fallback(outcome.coverage.rows, outcome),
    )


def _countries_fallback(row_count: int, outcome: MemberOutcome | GroupOutcome) -> bool:
    return row_count > 0 and not outcome.default_scope.every_place


def sorted_converted_members(
    member_conversion_records: Mapping[str, ConversionRecord | None],
) -> list[tuple[str, ConversionRecord]]:
    """Raises `MaterialisationUsageError` unless converted members share a recipe and table
    versions.
    """
    converted = sorted(
        (
            (stat_var, record)
            for stat_var, record in member_conversion_records.items()
            if record is not None
        ),
        key=lambda pair: pair[0],
    )
    if not converted:
        return []
    recipe_ids = {record.recipe_id for _, record in converted}
    table_versions = {
        (record.exchange_rate_table_version, record.deflator_table_version)
        for _, record in converted
    }
    if len(recipe_ids) != 1 or len(table_versions) != 1:
        raise MaterialisationUsageError(
            "a group's converted members must share one conversion recipe and one pair "
            f"of table versions; found recipes {sorted(recipe_ids)!r} and table versions "
            f"{sorted(table_versions)!r}"
        )
    return converted


def finish_group(
    requests: Sequence[MaterialisationRequest],
    outcome: GroupOutcome,
    *,
    materialiser_build: str,
    capability_version: str,
    parties: Mapping[str, PartyRow],
    dependencies: Dependencies,
    graph_revision: str | None,
    zero_absent_members: Collection[str] = frozenset(),
) -> MaterialisationResult:
    """Mints from `outcome.frame_sha256`, so hashing rereads no rows.

    Looks counts up by `StatVar`, so a member with no row stays in the trace.
    """
    content_version = mint_version_from_digest(outcome.frame_sha256)
    converted = sorted_converted_members(outcome.member_conversion_records)
    series_statistics = outcome.series_statistics
    profile_start = time.perf_counter()
    output_profile = measure_output_profile_from_chunks(
        outcome.frame_chunks, role_columns=requests[0].declared_roles, parties=parties
    )
    output_profile_seconds = time.perf_counter() - profile_start

    resolved_stat_vars = tuple(
        ResolvedStatVar(
            ref=request.stat_var,
            roles=request.declared_roles,
            observation_count=outcome.member_observation_counts[request.stat_var],
            stat_type=request.stat_type,
            measurement_denominator=request.measurement_denominator,
        ).as_trace_entry()
        for request in sorted(requests, key=lambda r: r.stat_var)
    )

    trace = ManifestTrace(
        applied_window=(
            outcome.applied_window.as_trace_entry() if outcome.applied_window is not None else None
        ),
        graph_revision=graph_revision,
        source_revisions=_source_revisions(dependencies),
        resolved_stat_vars=resolved_stat_vars,
        facets=tuple(selection.as_trace_entry() for selection in outcome.selections.values()),
        normalisations=(),
        choices=_choices(outcome.selections.values()),
        continuations=_continuations(outcome.selections.values(), outcome.method_periods),
        conversion=conversion_trace(converted),
        frame_grammar_version=FRAME_GRAMMAR_VERSION,
        materialiser_build=materialiser_build,
        capability_version=capability_version,
        family=requests[0].family,
        stub_candidates=requests[0].stub_candidates,
        multi_valued_candidates=requests[0].multi_valued_candidates,
        stated_units=outcome.stated_units,
    )

    return MaterialisationResult(
        frame_chunks=outcome.frame_chunks,
        frame_sha256=outcome.frame_sha256,
        content_version=content_version,
        trace=trace,
        coverage=outcome.coverage,
        warnings=build_warnings(requests[0], outcome, zero_absent_members=zero_absent_members),
        series_statistics=series_statistics,
        output_profile=output_profile,
        conversion_record=None,
        member_conversion_records=outcome.member_conversion_records,
        dependencies=dependencies,
        output_profile_seconds=output_profile_seconds,
        default_scope=outcome.default_scope.places,
        series_conversions=outcome.series_conversions,
        year_totals=outcome.year_totals,
        held_runs=outcome.held_runs,
        probe_empty=outcome.probe_empty,
        latest_years=outcome.latest_years,
        latest_served=outcome.latest_served,
        read_series=outcome.read_series,
        countries_fallback=_countries_fallback(outcome.row_count, outcome),
        unserved_members=outcome.unserved_members,
    )


def build_warnings(
    request: MaterialisationRequest,
    outcome: MemberOutcome | GroupOutcome | PreviewOutcome,
    *,
    zero_absent_members: Collection[str] = frozenset(),
) -> tuple[MaterialisationWarning, ...]:
    """The warnings of a result.

    `empty_result` suppresses `coverage_below_scope`, which is stated once for every cause. Members
    in `zero_absent_members` are not counted as out of the window, as they add zero there. An entity
    that currency conversion omitted counts as reported. Projected rates or deflators raise no
    warning: the trace counts them.
    """
    warnings: list[MaterialisationWarning] = []
    probe_empty = False
    if isinstance(outcome, MemberOutcome):
        row_count = outcome.coverage.rows
        probe_empty = outcome.probe_empty
        converted_records = (
            (outcome.conversion_record,) if outcome.conversion_record is not None else ()
        )
    elif isinstance(outcome, GroupOutcome):
        row_count = outcome.row_count
        probe_empty = outcome.probe_empty
        converted_records = tuple(
            record for record in outcome.member_conversion_records.values() if record is not None
        )
    else:
        row_count = outcome.total_rows
        converted_records = (
            (outcome.conversion_record,) if outcome.conversion_record is not None else ()
        )
    served = outcome.served_entities_by_role

    if row_count == 0:
        warnings.append(
            _empty_result_warning(request, group=isinstance(outcome, GroupOutcome))
            if probe_empty
            else code_warning("empty_result")
        )

    omitted = frozenset(
        entity for record in converted_records for entity in record.omitted_entities
    )
    unserved = [
        entity
        for entity in unserved_entities(plain_role_bindings(request.role_bindings), served)
        if entity not in omitted
    ]
    countries_fallback = (
        row_count > 0 and not outcome.default_scope.every_place
        if isinstance(outcome, PreviewOutcome)
        else _countries_fallback(row_count, outcome)
    )
    off_cadence: Sequence[str] = ()
    out_of_window: Sequence[str] = ()
    unserved_members: Sequence[str] = ()
    member_count = 0
    if isinstance(outcome, GroupOutcome) and row_count:
        off_cadence = outcome.off_cadence_members
        out_of_window = tuple(
            member for member in outcome.out_of_window_members if member not in zero_absent_members
        )
        unserved_members = outcome.unserved_members
        member_count = len(outcome.member_observation_counts)
    if writes_coverage_below_scope(
        below_scope=coverage_below_scope(
            outcome.coverage, applied_window=outcome.applied_window, unserved=unserved
        ),
        countries_fallback=countries_fallback,
        off_cadence=off_cadence,
        out_of_window=out_of_window,
        unserved_members=unserved_members,
    ):
        warnings.append(
            coverage_below_scope_warning(
                unserved,
                countries_fallback=countries_fallback,
                off_cadence=off_cadence,
                out_of_window=out_of_window,
                unserved_members=unserved_members,
                member_count=member_count,
                years=clamped_years(request.window, outcome.applied_window),
            )
        )

    if omitted:
        warnings.append(currency_unmapped_omitted_warning(omitted))

    deflated = [
        (entity, year)
        for record in converted_records
        for entity, years in record.deflator_omitted
        for year in years
    ]
    if deflated:
        warnings.append(deflator_missing_omitted_warning(deflated))

    return tuple(warnings)


def writes_coverage_below_scope(
    *,
    below_scope: bool,
    countries_fallback: bool,
    off_cadence: Sequence[str],
    out_of_window: Sequence[str],
    unserved_members: Sequence[str],
) -> bool:
    return (
        below_scope or countries_fallback or bool(off_cadence or out_of_window or unserved_members)
    )


# No shared warning model exists; refusal issues use the shared pydantic model.
def code_warning(code: str) -> MaterialisationWarning:
    _title, detail = MATERIALISE_CODE_CATALOGUE[code]
    return {"code": code, "severity": "warn", "message": detail}


def _empty_result_warning(
    request: MaterialisationRequest, *, group: bool
) -> MaterialisationWarning:
    warning = code_warning("empty_result")
    variables = "the definition's variables" if group else "the variable"
    where = (
        f"No place holds observations of {variables}."
        if binds_no_place(request.role_bindings, request.declared_roles)
        else f"The bound places hold no observations of {variables}."
    )
    return {**warning, "message": f"{warning['message']} {where}"}


MAX_COUNTED_REFS = 5

_DCID_REF_PREFIX = "dcid:"


COUNTRIES_FALLBACK_SENTENCE = (
    "No place was named, so the answer covers the countries with data, because the full list "
    "of places with data was too large or unavailable."
)


def clamped_years(
    requested: RequestedWindow, applied: AppliedWindow | None
) -> tuple[YearRange, YearRange] | None:
    """`None` unless the data covers fewer years than asked. An unstated end reads as open."""
    if applied is None or applied.origin != "coverage_clamp":
        return None
    asked: YearRange = {}
    if requested.start_year is not None:
        asked["start"] = requested.start_year
    if requested.end_year is not None and not requested.end_unstated:
        asked["end"] = requested.end_year
    served: YearRange = {}
    if applied.start_year is not None:
        served["start"] = applied.start_year
    if applied.end_year is not None:
        served["end"] = applied.end_year
    return asked, served


def _year_range_text(years: YearRange) -> str:
    start, end = years.get("start"), years.get("end")
    if start is None:
        return f"up to {end}"
    if end is None:
        return f"{start} onward"
    return f"{start} to {end}"


def coverage_below_scope_warning(
    unserved: Sequence[str],
    *,
    countries_fallback: bool,
    off_cadence: Sequence[str],
    out_of_window: Sequence[str],
    unserved_members: Sequence[str],
    member_count: int,
    years: tuple[YearRange, YearRange] | None = None,
) -> MaterialisationWarning:
    """The message names no entity or member, so a stored version has no name that can go stale.

    The structured fields name the first `MAX_COUNTED_REFS` of each kind for a reader to label.
    """
    _title, detail = MATERIALISE_CODE_CATALOGUE["coverage_below_scope"]
    message = detail
    if years is not None:
        requested, served = years
        message = (
            f"{message} Requested {_year_range_text(requested)}; "
            f"the data covers {_year_range_text(served)}."
        )
    if unserved:
        message = (
            f"{message} No observations were served for {len(unserved)} requested "
            f"{_entities(len(unserved))}."
        )
    for sentence in member_sentences(
        off_cadence=off_cadence,
        out_of_window=out_of_window,
        unserved_members=unserved_members,
        member_count=member_count,
    ):
        message = f"{message} {sentence}"
    if countries_fallback:
        message = f"{message} {COUNTRIES_FALLBACK_SENTENCE}"
    warning: MaterialisationWarning = {
        "code": "coverage_below_scope",
        "severity": "warn",
        "message": message,
    }
    if years is not None:
        warning["requested_years"], warning["served_years"] = years
    if unserved:
        warning["unserved_entities"] = _counted_entities(unserved)
    return {
        **warning,
        **member_fields(
            off_cadence=off_cadence,
            out_of_window=out_of_window,
            unserved_members=unserved_members,
            member_count=member_count,
        ),
    }


def member_sentences(
    *,
    off_cadence: Sequence[str],
    out_of_window: Sequence[str],
    unserved_members: Sequence[str],
    member_count: int,
) -> tuple[str, ...]:
    sentences: list[str] = []
    if off_cadence:
        sentences.append(
            f"{len(off_cadence)} of {member_count} series report at a different "
            "frequency and are left out of the figures."
        )
    if out_of_window:
        sentences.append(
            f"{len(out_of_window)} of {member_count} series hold no observations "
            "in the requested years."
        )
    if unserved_members:
        sentences.append(
            f"{len(unserved_members)} of {member_count} series hold no observations "
            "under the source, unit and method the figures use and are left out."
        )
    return tuple(sentences)


def member_fields(
    *,
    off_cadence: Sequence[str],
    out_of_window: Sequence[str],
    unserved_members: Sequence[str],
    member_count: int,
) -> MemberFields:
    fields: MemberFields = {}
    if off_cadence or out_of_window or unserved_members:
        fields["member_count"] = member_count
    if off_cadence:
        fields["off_cadence_members"] = _counted(off_cadence)
    if out_of_window:
        fields["out_of_window_members"] = _counted(out_of_window)
    if unserved_members:
        fields["unserved_members"] = _counted(unserved_members)
    return fields


def _counted(refs: Sequence[str], *, limit: int = MAX_COUNTED_REFS) -> CountedRefs:
    return {"count": len(refs), "refs": list(refs[:limit])}


def _counted_entities(entities: Iterable[str], *, limit: int = MAX_COUNTED_REFS) -> CountedRefs:
    return _counted(
        [f"{_DCID_REF_PREFIX}{entity}" for entity in sorted(set(entities))], limit=limit
    )


def _counted_entity_years(omitted: Iterable[tuple[str, int]]) -> CountedEntityYears:
    by_entity: dict[str, set[int]] = {}
    for entity, year in omitted:
        by_entity.setdefault(entity, set()).add(year)
    return {
        "count": len(by_entity),
        "entities": [
            {"ref": f"{_DCID_REF_PREFIX}{entity}", "years": _year_spans(by_entity[entity])}
            for entity in sorted(by_entity)[:_MAX_TRACE_EXAMPLES]
        ],
    }


def _year_spans(years: Iterable[int]) -> list[str]:
    runs: list[list[int]] = []
    for year in sorted(set(years)):
        if runs and year == runs[-1][1] + 1:
            runs[-1][1] = year
        else:
            runs.append([year, year])
    return [str(first) if first == last else f"{first}-{last}" for first, last in runs]


def _entities(count: int) -> str:
    return "entity" if count == 1 else "entities"


class _ProjectedConversion(Protocol):
    @property
    def projected_count(self) -> int: ...
    @property
    def projected_examples(self) -> Sequence[str]: ...


def deflator_projected_warning(rows: int) -> MaterialisationWarning:
    """Search's observation answers raise this; materialisation does not."""
    _title, detail = MATERIALISE_CODE_CATALOGUE["deflator_projected"]
    return {
        "code": "deflator_projected",
        "severity": "warn",
        "message": f"{detail} It applies to {rows} {'row' if rows == 1 else 'rows'}.",
    }


def deflator_projected_examples(records: Sequence[_ProjectedConversion]) -> list[str]:
    """Each record has at most ten examples, so the list may leave keys out."""
    examples, _truncated = _capped_distinct_examples(
        example for record in records for example in record.projected_examples
    )
    return examples


def currency_unmapped_omitted_warning(entities: Iterable[str]) -> MaterialisationWarning:
    _title, detail = MATERIALISE_CODE_CATALOGUE["currency_unmapped_omitted"]
    counted = _counted_entities(entities, limit=_MAX_TRACE_EXAMPLES)
    return {
        "code": "currency_unmapped_omitted",
        "severity": "warn",
        "message": f"{detail} It left out {counted['count']} {_entities(counted['count'])}.",
        "omitted_entities": counted,
    }


def deflator_missing_omitted_warning(omitted: Iterable[tuple[str, int]]) -> MaterialisationWarning:
    _title, detail = MATERIALISE_CODE_CATALOGUE["deflator_missing_omitted"]
    counted = _counted_entity_years(omitted)
    return {
        "code": "deflator_missing_omitted",
        "severity": "warn",
        "message": (
            f"{detail} It left out rows of {counted['count']} {_entities(counted['count'])}."
        ),
        "omitted_entity_years": counted,
    }


def plain_role_bindings(role_bindings: Mapping[str, EntityFilter]) -> dict[str, Sequence[str]]:
    """Only caller-named DCID lists: `ContainedIn` needs graph expansion, and `Among` binds an open
    role, which can leave no named entity unserved.
    """
    return {
        role: filt
        for role, filt in role_bindings.items()
        if not isinstance(filt, ContainedIn | Among)
    }
