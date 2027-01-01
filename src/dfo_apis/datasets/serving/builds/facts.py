"""The facts of a v2 version, computed in its build before publication and frozen with it.

Labels and units are read once, in the build, so the facts never change afterwards. The trace and a
derived version's inputs are left out, as route 10 renders them from the row.
"""

from __future__ import annotations

import io
import json
import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from types import MappingProxyType
from typing import Any, cast

import pyarrow as pa
import pyarrow.parquet as pq
from dfo_frame_grammar import Frame, parse_time_period, unit_cell_from_json
from dfo_frame_grammar.columnar import unit_cells, unit_codes
from dfo_frame_grammar.grammar import ComposedUnit, StatVarPart, UnitCell

from dfo_apis.datasets.frames.party_totals import TRACE_KEY
from dfo_apis.datasets.models.manifest import (
    Manifest,
    PartyTotalsLeftOutModel,
    WarningModel,
)
from dfo_apis.datasets.serving.builds.dataset_sentence import (
    NO_NAME,
    DatasetWords,
    dataset_sentence,
    plain_title,
)
from dfo_apis.datasets.serving.builds.left_out_series import NONE_LEFT_OUT, LeftOut
from dfo_apis.datasets.serving.builds.native_units import NativeBasis
from dfo_apis.datasets.serving.builds.price_basis import NativePrices, stored_amounts
from dfo_apis.datasets.serving.builds.publisher_names import PublisherNames, with_publisher_names
from dfo_apis.datasets.serving.builds.unit_composer import (
    native_label,
    quotient_sides,
    quotient_words,
)
from dfo_apis.datasets.serving.builds.version_units import VersionUnits
from dfo_apis.datasets.serving.builds.years_not_final import (
    run_entry,
    stated_missing,
    stated_run,
)
from dfo_apis.datasets.serving.reads.other_amounts import names_read
from dfo_apis.datasets.serving.reads.persisted_responses import (
    ServeDeps,
    refs_from_resolved_stat_vars,
)
from dfo_apis.datasets.serving.reads.serve import (
    MaterialisedDefinition,
    component_findings,
    labelled_profile,
    origin_findings,
    prepared_now,
)
from dfo_apis.datasets.versions.manifests.coverage import judged_record, year_coverage
from dfo_apis.datasets.versions.manifests.description_facts import bare, unit_from_cell
from dfo_apis.datasets.versions.manifests.manifest import (
    assemble_manifest,
    coverage_facts_of,
    definition_version_record,
)
from dfo_apis.datasets.versions.manifests.version_descriptions import (
    mint_describer,
    release_vocabulary,
)
from dfo_apis.datasets.wire.records.versions import log_description_build_failure
from dfo_apis.stores.database.build_record import BuildRecord
from dfo_apis.stores.database.stored_facts import BUILD_RULES, BuildFacts, stored_facts
from dfo_apis.stores.database.v2_versions import (
    FileFormat,
    RecordedFile,
    VersionSource,
    covered_years,
)
from dfo_apis.stores.database.version_facts import ManifestFacts
from dfo_apis.stores.dataset_records.trace_sources import source_refs_of
from dfo_apis.stores.specs.definition import ROLES
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_apis.stores.specs.runtime import registry_projection
from dfo_data_tools.datacommons.graph.errors import GraphCapExceededError, GraphReadError
from dfo_data_tools.description.records.card_facts import UnitWords
from dfo_data_tools.description.records.facts import DescriptionRecord
from dfo_data_tools.description.records.steps import Unit
from dfo_data_tools.description.text.blocks import Words, held_sources, shared_unit
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.code_index.views.labels import family_label
from dfo_data_tools.indexes.origin_catalogue.tables.series_prices import declared_digest
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.materialise.conversion.series_conversion import SeriesConversion, SeriesKey
from dfo_data_tools.materialise.facets.held_runs import HeldRun
from dfo_data_tools.materialise.frames.reported_share import YearTotals
from dfo_data_tools.materialise.frames.statistics import (
    FIXED_COLUMNS,
    SeriesStatisticsFile,
    compute_change,
    series_identity,
)
from dfo_data_tools.materialise.output.profile import OutputProfile
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup
from dfo_data_tools.materialise.reads.provenance_doc import (
    SourceCitation,
    listed_names,
    read_source_citations,
)
from dfo_data_tools.materialise.run.dependencies import Dependencies
from dfo_data_tools.materialise.run.request import MaterialisationRequest
from dfo_data_tools.materialise.vocabulary.codes import MaterialisationWarning
from dfo_data_tools.materialise.vocabulary.continued_series import (
    ContinuedSeries,
    continuation_leads,
)
from dfo_data_tools.materialise.vocabulary.trace import ManifestTrace
from dfo_data_tools.materialise.vocabulary.window import Coverage, LatestYear, ReadSeries
from dfo_data_tools.platform.vocabulary.roles import axis_for_role

PREVIEW_ROWS = 50

COUNTRIES_WITH_DATA = "countries_with_data"
YEARS_WITHOUT_DATA = "years_without_data"
PLACES_WITHOUT_DATA = "places_without_data"
SERIES_WITHOUT_DATA = "series_without_data"
CODES_WITHOUT_DATA = "codes_without_data"
FIGURES_KNOWN_WRONG = "figures_known_wrong"
"""The `reasons` a stored `coverage_below_scope` states."""

# Every other v1 severity reads as `warn`.
_SEVERITIES = {"info": "info", "warn": "warn", "degraded": "degraded"}

# The graph stores the bare dcid.
_STAT_VAR_PREFIX = "dcid:"

type EntityFields = Mapping[str, Mapping[str, str]]


def role_columns(columns: Sequence[str]) -> tuple[str, ...]:
    return tuple(column for column in columns if column not in FIXED_COLUMNS)


def frame_refs(frame_chunks: Callable[[], Iterator[Frame]]) -> list[str]:
    """Every node a frame names that a label is read for, once each, in first-seen order."""
    refs: dict[str, None] = {}
    for chunk in frame_chunks():
        table = chunk.table
        names = [*role_columns(chunk.columns), "stat_var", "provenance", "measurementMethod"]
        for name in names:
            if name not in table.column_names:
                continue
            for cell in table.column(name).unique().to_pylist():
                if isinstance(cell, str) and cell:
                    refs[cell.removeprefix(_STAT_VAR_PREFIX)] = None
        if "unit" in table.column_names:
            refs |= dict.fromkeys(unit_refs(_unit_cells(table.column("unit"))))
    return list(refs)


def _unit_cells(unit: pa.ChunkedArray) -> Iterable[object]:
    if pa.types.is_struct(unit.type):
        struct = cast("pa.StructType", unit.type)
        return () if struct.get_field_index("ref") < 0 else unit_cells(unit, unit_codes(unit))
    return unit.unique().to_pylist()


def frame_units(frame_chunks: Callable[[], Iterator[Frame]]) -> list[tuple[str, UnitCell | None]]:
    """Each distinct unit of each `stat_var` of a frame, an empty cell included, in first-seen
    order.
    """
    units: dict[tuple[str, UnitCell | None], None] = {}
    for chunk in frame_chunks():
        table = chunk.table
        if "unit" not in table.column_names:
            continue
        codes = unit_codes(table.column("unit"))
        cells = unit_cells(table.column("unit"), codes)
        pairs = pa.table({"stat_var": table.column("stat_var"), "code": codes.codes})
        for pair in (
            pairs.group_by(["stat_var", "code"], use_threads=False).aggregate([]).to_pylist()
        ):
            units[pair["stat_var"], cells[pair["code"]]] = None
    return list(units)


def unit_refs(cells: Iterable[object]) -> Iterator[str]:
    """The nodes that `unit` cells name. A converted unit names none."""
    for cell in cells:
        sides = (cell.numerator, cell.denominator) if isinstance(cell, ComposedUnit) else (cell,)
        for side in sides:
            ref = side.stat_var if isinstance(side, StatVarPart) else side
            if isinstance(ref, str) and ref:
                yield ref.removeprefix(_STAT_VAR_PREFIX)


def read_entity_fields(
    enrichment: EnrichmentLookup, refs: Iterable[str], *, deadline: float | None
) -> EntityFields:
    """The graph fields of `refs`, with corrected publisher and source names.

    Raises:
        GraphReadError: the read failed, so the build's attempt fails retryable and no version
            labels codes with themselves.
    """
    requested = list(dict.fromkeys(refs))
    if not requested:
        return {}
    try:
        fields = with_publisher_names(enrichment.lookup(requested, deadline=deadline))
    except GraphCapExceededError as exc:
        raise GraphReadError(f"the label read of {len(requested)} refs: {exc}") from exc
    cited = listed_names(requested, catalogue=current_catalogue())
    return {
        **fields,
        **{ref: {**fields.get(ref, {}), "label": name} for ref, name in cited.items()},
    }


def read_place_types(
    enrichment: EnrichmentLookup, refs: Iterable[str], *, deadline: float | None
) -> Mapping[str, str]:
    """The types of `refs`, comma-joined. A ref the graph gives none has no entry.

    Raises:
        GraphReadError: the read failed.
    """
    requested = list(refs)
    try:
        return enrichment.types(requested, deadline=deadline)
    except GraphCapExceededError as exc:
        raise GraphReadError(f"the type read of {len(requested)} refs: {exc}") from exc


def read_build_fields(
    enrichment: EnrichmentLookup, refs: Iterable[str], *, deadline: float | None
) -> EntityFields:
    """The graph fields a build stores with its version. A ref left without a label is asked for
    again by name alone, and one still unnamed is built without a `label`.

    Raises:
        GraphReadError: either read failed.
    """
    fields = read_entity_fields(enrichment, refs, deadline=deadline)
    unnamed = [ref for ref, read in fields.items() if not read.get("label")]
    if not unnamed:
        return fields
    try:
        names = enrichment.names(unnamed, deadline=deadline)
    except GraphCapExceededError as exc:
        raise GraphReadError(f"the name read of {len(unnamed)} refs: {exc}") from exc
    return {**fields, **{ref: {**fields[ref], "label": name} for ref, name in names.items()}}


def preview_rows(
    frame_chunks: Callable[[], Iterator[Frame]], *, limit: int = PREVIEW_ROWS
) -> tuple[tuple[str, ...], list[dict[str, object]]]:
    rows: list[dict[str, object]] = []
    roles: tuple[str, ...] = ()
    for chunk in frame_chunks():
        roles = role_columns(chunk.columns)
        if len(rows) >= limit:
            break
        wanted = [*roles, "stat_var", "time_period", "value"]
        rows.extend(chunk.table.slice(0, limit - len(rows)).select(wanted).to_pylist())
    return roles, rows


@dataclass(frozen=True)
class LabelledResult:
    """A build's materialisation with its output profile labelled, without the frame."""

    content_version: str
    frame_sha256: str
    trace: ManifestTrace
    coverage: Coverage
    warnings: tuple[MaterialisationWarning, ...]
    series_statistics: SeriesStatisticsFile
    output_profile: OutputProfile
    series_conversions: Mapping[SeriesKey, SeriesConversion]
    default_scope: tuple[str, ...]
    latest_years: Mapping[str, LatestYear]
    read_series: Mapping[str, ReadSeries]
    year_totals: Mapping[tuple[str | None, str], YearTotals]
    held_runs: tuple[HeldRun, ...]


@dataclass(frozen=True)
class Described:
    """What v1's describe stage gives a version not on record.

    `manifest` has no artefacts. `title` is `None` when the composer could not word it, and `record`
    when the description record could not be made. The record names the version by v1's
    `content_version`.
    """

    manifest: Manifest
    facts: ManifestFacts
    judged: bool
    title: str | None
    countries_fallback: bool
    record: DescriptionRecord | None


def describe_build(
    materialised: MaterialisedDefinition,
    *,
    stored: StoredDefinition,
    requests: Sequence[MaterialisationRequest],
    deps: ServeDeps,
    coverage_index: CoverageIndex | None,
    year_members: Mapping[str, object],
    party_totals_left_out: Sequence[PartyTotalsLeftOutModel] = (),
) -> Described:
    """Describe a v2 build's materialisation. The source documentation is not read, as the facts
    cite no documentation member.
    """
    result = materialised.result
    profile, labels_incomplete = labelled_profile(
        result.output_profile,
        enrichment=deps.enrichment,
        deadline=deps.deadline,
        subject_id=stored.spec_id,
        content_version=result.content_version,
        resolved_stat_vars=refs_from_resolved_stat_vars(result.trace.resolved_stat_vars),
    )
    labelled = LabelledResult(
        content_version=result.content_version,
        frame_sha256=result.frame_sha256,
        trace=result.trace,
        coverage=result.coverage,
        warnings=result.warnings,
        series_statistics=result.series_statistics,
        output_profile=profile,
        series_conversions=result.series_conversions,
        default_scope=result.default_scope,
        latest_years=result.latest_years,
        read_series=result.read_series,
        year_totals=result.year_totals,
        held_runs=result.held_runs,
    )
    citation_refs = source_refs_of(labelled.trace)
    source_citations = _read_documented_citations(
        citation_refs, deps=deps, coverage_index=coverage_index
    )
    if materialised.component_runs is not None:
        origin = component_findings(
            materialised.component_runs,
            graph=deps.graph,
            code_index=deps.code_index,
            deadline=deps.deadline,
            coverage_index=coverage_index,
        )
    else:
        assert materialised.un_blocked is not None
        origin = origin_findings(
            requests,
            probe_empty=result.probe_empty,
            coverage=result.coverage,
            default_scope=result.default_scope,
            un_blocked=materialised.un_blocked,
            graph=deps.graph,
            deadline=deps.deadline,
            coverage_index=coverage_index,
            code_index=deps.code_index,
        )
    labelled = replace(
        labelled,
        trace=replace(
            labelled.trace, origin_gaps=tuple(gap.as_trace_entry() for gap in origin.gaps)
        ),
    )
    judged = judged_record(labelled, requests=requests)
    years = year_coverage(labelled, requests=requests, members=year_members, judged=judged)
    manifest = assemble_manifest(
        stored=stored,
        materialisation=labelled,
        provenance_refs=citation_refs,
        source_citations=source_citations,
        prepared_at=prepared_now(),
        capability_version=deps.capability_version,
        materialiser_build=deps.materialiser_build,
        code_index=deps.code_index,
        settings=deps.settings,
        extra_warnings=origin.warnings,
        year_coverage=years,
    )
    if party_totals_left_out:
        manifest = manifest.model_copy(
            update={"trace": {**manifest.trace, TRACE_KEY: list(party_totals_left_out)}}
        )
    record = definition_version_record(
        manifest=manifest,
        stored=stored,
        materialisation=labelled,
        incomplete_after=None if judged is None else judged.entries,
        incomplete_after_built_at=None if judged is None else judged.built_at,
        labels_incomplete=labels_incomplete,
    )
    describer = mint_describer(
        record,
        figures=result.series_statistics.figures,
        code_index=deps.code_index,
        enrichment=cast("EnrichmentLookup", PublisherNames(deps.enrichment)),
        deadline=deps.deadline,
    )
    title = None
    description = None
    if describer is not None:
        title = describer.title
        try:
            description = describer.describe(record)
        except Exception:
            # A defect in the record leaves the version without one and never fails its build.
            log_description_build_failure(record)
    facts = record.facts
    assert isinstance(facts, ManifestFacts)
    return Described(
        manifest=manifest,
        facts=facts,
        judged=judged is not None,
        title=title,
        countries_fallback=result.countries_fallback,
        record=description,
    )


def _read_documented_citations(
    refs: Sequence[str], *, deps: ServeDeps, coverage_index: CoverageIndex | None
) -> dict[str, SourceCitation]:
    """The citation of each of `refs` with its documentation.

    Raises:
        GraphReadError: a read failed, so no version leaves out the text a publisher asks to be
            cited by.
    """
    try:
        citations = read_source_citations(
            deps.graph,
            refs,
            catalogue=current_catalogue(),
            deadline=deps.deadline,
            documented=True,
            coverage_facts_of=coverage_facts_of(coverage_index),
        )
    except GraphCapExceededError as exc:
        raise GraphReadError(f"the documentation read of {len(refs)} sources: {exc}") from exc
    if failed := [ref for ref, cited in citations.items() if cited.documentation_read_failed]:
        raise GraphReadError(f"the documentation of {', '.join(failed)} was not read")
    return citations


def change_facts(*, first: float, change_value: float | None) -> dict[str, float]:
    """`change_value` and `change`, its ratio to `first`. Both are left out when `change_value` is
    `None`, and `change` when `first` is zero or below or the ratio is no finite float.
    """
    if change_value is None:
        return {}
    facts = {"change_value": change_value}
    if first > 0:
        change = _change(Decimal(str(first)), Decimal(str(change_value)))
        if change is not None:
            facts["change"] = change
    return facts


# Digits worked out past the third decimal place, so that half-even rounding sees the quotient's
# digits.
_GUARD_DIGITS = 20


def _change(first: Decimal, change_value: Decimal) -> float | None:
    """The context precision is sized from the operands' exponents to cover every integer digit of
    the quotient, so the quantise never exceeds it.
    """
    if not (first.is_finite() and change_value.is_finite()):
        return None
    integer_digits = max(change_value.adjusted() - first.adjusted() + 2, 1)
    with localcontext() as context:
        context.prec = integer_digits + 3 + _GUARD_DIGITS
        ratio = (change_value / first).quantize(Decimal("0.001"), rounding=ROUND_HALF_EVEN)
    change = float(ratio)
    return change if math.isfinite(change) else None


def _label(fields: EntityFields, ref: str) -> str:
    return fields.get(ref, {}).get("label") or ref


def unit_text(
    unit: object,
    fields: EntityFields,
    *,
    basis: NativeBasis | None,
) -> str | None:
    """A unit's label, as v1's long download names it."""
    if unit is None or isinstance(unit, str):
        name = None if unit is None else fields.get(unit, {}).get("label")
        return native_label(unit, basis, name) or name or unit
    if isinstance(unit, Mapping):
        cell = unit_cell_from_json(unit)
        if isinstance(cell, ComposedUnit):

            def name_of(ref: str) -> str | None:
                return fields.get(ref, {}).get("label")

            return (
                quotient_words(cell, basis, name_of) or quotient_sides(cell, basis, name_of)
            ).label
        return native_label(cell, basis, None)
    return None


def series_entries(
    statistics: bytes,
    *,
    fields: EntityFields,
    price_basis: Callable[[object], NativeBasis | None],
    continuing: Sequence[ContinuedSeries] = (),
) -> list[dict[str, object]]:
    """One entry per observation group of v1's `series-statistics/1` table, in frame order, with an
    estimate continuation folded into the group it continues.
    """
    table = pq.read_table(io.BytesIO(statistics)) if statistics else None
    if table is None or table.num_rows == 0:
        return []
    rows = folded_series(table.to_pylist(), continuing=continuing)
    several = len({row["stat_var"] for row in rows}) > 1
    entries: list[dict[str, object]] = []
    for row in rows:
        names = [_label(fields, item["ref"]) for item in row["entities"]]
        variable = _label(fields, str(row["stat_var"]).removeprefix(_STAT_VAR_PREFIX))
        label = ", ".join([variable, *names] if several or not names else names)
        entry: dict[str, object] = {"label": label}
        unit = unit_text(
            json.loads(row["facet"]).get("unit"),
            fields,
            basis=price_basis(row["stat_var"]),
        )
        if unit is not None:
            entry["unit"] = unit
        entry["first"] = {"period": row["first_period"], "value": row["first_value"]}
        entry["latest"] = {"period": row["latest_period"], "value": row["latest_value"]}
        entry["lowest"] = {"period": row["minimum_period"], "value": row["minimum_value"]}
        entry["highest"] = {"period": row["maximum_period"], "value": row["maximum_value"]}
        entry |= change_facts(first=row["first_value"], change_value=row["change_absolute"])
        entries.append(entry)
    return entries


def unit_facts(
    statistics: bytes,
    *,
    fields: EntityFields,
    units: VersionUnits,
) -> dict[str, Any] | None:
    """The one unit of a version's rows, `None` where they are in several or name none."""
    if not statistics:
        return None
    table = pq.read_table(io.BytesIO(statistics), columns=["stat_var", "facet"])
    pairs = table.group_by(["stat_var", "facet"]).aggregate([]).to_pylist()
    return unit_of_cells(
        [(pair["stat_var"], json.loads(pair["facet"]).get("unit")) for pair in pairs],
        fields=fields,
        units=units,
    )


def unit_of_cells(
    cells: Iterable[tuple[str, Any]],
    *,
    fields: EntityFields,
    units: VersionUnits,
) -> dict[str, Any] | None:
    names = {ref: name for ref, each in fields.items() if (name := each.get("label"))}
    stated: list[Unit] = []
    said: set[UnitWords | None] = set()
    for stat_var, cell in cells:
        stated.append(unit_from_cell(cell))
        said.add(
            units.words(
                stat_var,
                bare(cell) if isinstance(cell, str) else unit_cell_from_json(cell),
                lambda ref: None if names.get(ref) == ref else names.get(ref),
            )
        )
    return shared_unit(stated, Words(release_vocabulary(names), evidence={}), said)


def folded_series(
    rows: Sequence[dict[str, Any]], *, continuing: Sequence[ContinuedSeries]
) -> list[dict[str, Any]]:
    """The statistics `rows` with each continuation folded into the row it continues, matched as
    `FiguresFold` matches. One with no row to continue stays apart.
    """
    if not continuing:
        return list(rows)
    facets = [cast("dict[str, object]", json.loads(str(row["facet"]))) for row in rows]
    leads = continuation_leads(
        continuing,
        identities=[
            series_identity(
                str(row["stat_var"]), cast("list[dict[str, str]]", row["entities"]), facet
            )
            for row, facet in zip(rows, facets, strict=True)
        ],
        methods=[facet.get("measurementMethod") for facet in facets],
        provenances=[facet.get("provenance") for facet in facets],
    )
    folded: dict[int, dict[str, Any]] = {}
    for position, (row, lead) in enumerate(zip(rows, leads, strict=True)):
        if lead is None:
            folded.setdefault(position, dict(row))
        else:
            into = folded.setdefault(lead, dict(rows[lead]))
            folded[lead] = _fold(into, row)
    return [folded[position] for position in sorted(folded)]


def _fold(into: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    def start(period: object) -> str:
        return parse_time_period(str(period)).start

    def end(period: object) -> str:
        return parse_time_period(str(period)).end

    folded = dict(into)
    if start(row["first_period"]) < start(into["first_period"]):
        folded["first_period"], folded["first_value"] = row["first_period"], row["first_value"]
    if end(row["latest_period"]) > end(into["latest_period"]):
        folded["latest_period"], folded["latest_value"] = row["latest_period"], row["latest_value"]
    if cast("float", row["minimum_value"]) < cast("float", into["minimum_value"]):
        folded["minimum_period"] = row["minimum_period"]
        folded["minimum_value"] = row["minimum_value"]
    if cast("float", row["maximum_value"]) > cast("float", into["maximum_value"]):
        folded["maximum_period"] = row["maximum_period"]
        folded["maximum_value"] = row["maximum_value"]
    folded["observations"] = cast("int", into["observations"]) + cast("int", row["observations"])
    folded["change_absolute"], folded["change_percent"] = compute_change(
        first_value=cast("float", folded["first_value"]),
        latest_value=cast("float", folded["latest_value"]),
    )
    return folded


def _year(period: str | None) -> int | None:
    try:
        return int(period[:4]) if period else None
    except ValueError:
        return None


def coverage_facts(
    manifest: Manifest,
    *,
    series: int,
    judged: bool,
    span: tuple[str, str] | None,
    left_out: LeftOut = NONE_LEFT_OUT,
) -> dict[str, object]:
    """The version's `coverage`. `places` counts the first role on no origin axis and is absent
    where the rows have no such role. `gaps_known` says the catalogue judged the rows.
    """
    coverage = manifest.coverage
    places = next(
        (
            dimension.count
            for dimension in coverage.dimensions
            if dimension.label != "years" and dimension.axis != "origin"
        ),
        None,
    )
    runs = [run.model_dump(mode="json") for run in coverage.held_back or ()]
    facts: dict[str, object] = {} if places is None else {"places": places}
    facts |= {
        "from": _year(span[0]) if span else None,
        "to": _year(span[1]) if span else None,
        "series": series,
        "rows": coverage.rows,
    }
    held = [stated_run(run) for run in runs]
    if left_out.counted is not None:
        held.append(stated_missing(**asdict(left_out.counted)))
    if held:
        facts["held_back"] = held
    if runs:
        facts["held_back_runs"] = [run_entry(run) for run in runs]
    facts["gaps_known"] = judged
    return facts


def citation_facts(manifest: Manifest) -> list[dict[str, object]]:
    cited: list[dict[str, object]] = []
    for source in manifest.citation.sources:
        entry: dict[str, object] = {"source": source.label, "ref": source.ref}
        if source.processing_level:
            entry["level"] = source.processing_level
        documented = source.documentation
        publisher = documented.publisher if documented is not None else None
        if publisher := publisher or (source.source.label if source.source is not None else None):
            entry["publisher"] = publisher
        if documented is not None and documented.attribution:
            entry["attribution"] = documented.attribution
        if source.license:
            entry["licence"] = source.license
        if source.license_url:
            entry["licence_url"] = source.license_url
        if source.url:
            entry["url"] = source.url
        cited.append(entry)
    return cited


def dimension_facts(manifest: Manifest) -> list[dict[str, object]]:
    return [
        {"name": dimension.label}
        | dimension.model_dump(mode="json", exclude_none=True, exclude={"label"})
        for dimension in manifest.coverage.dimensions
    ]


def trace_facts(
    manifest_trace: Mapping[str, object],
    *,
    release: str,
    sources: Sequence[VersionSource],
    window: object,
) -> dict[str, object]:
    """The trace route 10 renders at read. `window` is the clock window the build read under, `None`
    for none.
    """
    trace = manifest_trace
    facts: dict[str, object] = {
        "release": release,
        "sources": [
            {"source": source.source, "revision": source.revision, "known_by": source.known_by}
            for source in sources
        ],
    }
    if window is not None:
        facts["window_end"] = {"window": window, "origin": "clock"}
    elif trace.get("applied_window") is not None:
        applied = cast("Mapping[str, object]", trace["applied_window"])
        facts["window_end"] = {"window": applied, "origin": applied.get("origin", "definition")}
    facts["facets"] = list(cast("Sequence[object]", trace.get("facets") or []))
    conversion = trace.get("conversion")
    if conversion:
        facts["conversions"] = list(cast("Sequence[object]", conversion))
    return facts


def resolved_period_facts(
    dependencies: Dependencies, *, fields: EntityFields, left_out: LeftOut = NONE_LEFT_OUT
) -> dict[str, object] | None:
    """What a `latest` read resolved. `None` for every other window, and when the `StatVar`s served
    no one period.
    """
    served = {
        stat_var: year.served_period or (str(year.served) if year.served is not None else None)
        for stat_var, year in dependencies.latest_years
    }
    periods = {period for period in served.values() if period is not None}
    if len(periods) != 1:
        return None
    unserved = [
        stat_var.removeprefix(_STAT_VAR_PREFIX)
        for stat_var, period in served.items()
        if period is None
    ]
    return {
        "period": periods.pop(),
        "rule": "latest",
        "left_out": [
            *({"label": _label(fields, variable)} for variable in unserved),
            *(
                {
                    "label": ", ".join(_label(fields, ref) for ref in series.refs),
                    "last_year": series.last_year,
                }
                for series in left_out.listed
            ),
        ],
    }


def preview_facts(
    roles: Sequence[str], rows: Sequence[Mapping[str, object]], *, fields: EntityFields
) -> list[dict[str, object]]:
    several = len({row["stat_var"] for row in rows}) > 1
    preview: list[dict[str, object]] = []
    for row in rows:
        entry: dict[str, object] = {"period": row["time_period"]}
        for role in roles:
            cell = row[role]
            entry[role] = _label(fields, cell) if isinstance(cell, str) else cell
        if several:
            entry["variable"] = _label(fields, str(row["stat_var"]).removeprefix(_STAT_VAR_PREFIX))
        entry["value"] = row["value"]
        preview.append(entry)
    return preview


def warning_facts(
    manifest: Manifest,
    *,
    countries_fallback: bool | None = None,
    fields: EntityFields | None = None,
) -> list[dict[str, object]]:
    """v1's warnings with the contract's severity. `coverage_below_scope` states its `reasons` only
    where `countries_fallback` is given, which no v1 warning has a field for.
    """

    def params(warning: WarningModel) -> dict[str, object]:
        if warning.code != "coverage_below_scope" or countries_fallback is None:
            return {}
        reasons = below_scope_reasons(warning, countries_fallback=countries_fallback)
        if not reasons:
            return {}
        if (unserved := warning.unserved_entities) is None:
            return {"params": {"reasons": reasons}}
        places = [
            {"id": ref, "label": _label(fields or {}, ref)}
            for ref in unserved_places([warning.model_dump()])
        ]
        return {"params": {"reasons": reasons, "places": places, "count": unserved.count}}

    return [
        {
            "code": warning.code,
            "severity": _SEVERITIES.get(warning.severity, "warn"),
            "detail": warning.message,
            **params(warning),
        }
        for warning in manifest.warnings
    ]


def unserved_places(warnings: Iterable[Mapping[str, Any]]) -> list[str]:
    """The places without data that v1's `warnings` list. No row names them, so a build reads their
    labels by these.
    """
    return [
        ref.removeprefix(_STAT_VAR_PREFIX)
        for warning in warnings
        if warning["code"] == "coverage_below_scope"
        for ref in (warning.get("unserved_entities") or {}).get("refs", ())
    ]


def below_scope_reasons(warning: WarningModel, *, countries_fallback: bool) -> list[str]:
    series = (warning.off_cadence_members, warning.out_of_window_members, warning.unserved_members)
    held = {
        COUNTRIES_WITH_DATA: countries_fallback,
        YEARS_WITHOUT_DATA: warning.requested_years is not None,
        PLACES_WITHOUT_DATA: warning.unserved_entities is not None,
        SERIES_WITHOUT_DATA: any(members is not None for members in series),
    }
    return [reason for reason, stated in held.items() if stated]


STORED_FILE_FORMATS: tuple[FileFormat, ...] = ("csv", "parquet")
"""A build's other files, such as a derived version's codes file, are recorded on the row alone."""


def files_facts(files: Mapping[FileFormat, RecordedFile]) -> dict[str, object]:
    """The size and SHA-256 of each stored file, without a link, which routes render at read.

    Raises:
        KeyError: `files` lacks one of `STORED_FILE_FORMATS`.
    """
    return {
        file_format: {"bytes": files[file_format].bytes, "sha256": files[file_format].sha256}
        for file_format in STORED_FILE_FORMATS
    }


def _lead(described: Described, definition: Mapping[str, Any], *, fields: EntityFields) -> str:
    views = current_release().views
    family = family_label(
        registry_projection(dict(definition), str(definition["identity_version"])),
        index=views.code_index,
        measure_index=views.measure_index,
    )
    if family:
        return family
    refs = refs_from_resolved_stat_vars(
        cast("list[Mapping[str, object]]", described.manifest.trace.get("resolved_stat_vars") or [])
    )
    # UN table variables differ only after the name, in brackets.
    names = list(dict.fromkeys(_label(fields, bare(ref)).partition(" [")[0] for ref in refs or ()))
    more = f" and {len(names) - 3} other series" if len(names) > 3 else ""
    return f"{', '.join(names[:3])}{more}" or NO_NAME


def sentence_words(
    described: Described,
    *,
    unit: Mapping[str, Any] | None,
    several_units: bool,
    coverage: Mapping[str, Any],
    citation: Sequence[Mapping[str, Any]],
    fields: EntityFields,
    roles: Sequence[str],
    definition: Mapping[str, Any],
    members_left_out: Mapping[str, Sequence[str]],
) -> DatasetWords:
    vocabulary = release_vocabulary(
        {ref: name for ref, each in fields.items() if (name := each.get("label"))}
    )
    record = described.record
    variables = None if record is None else record.variables
    bound = definition.get("roles") or {}
    listed = dict.fromkeys(
        public
        for role in roles
        if (public := ROLES.get(axis_for_role(role) or role, role)) not in bound
    )
    words = DatasetWords(
        title=described.title or "",
        unit=None if unit is None else unit.get("label"),
        several_units=several_units,
        sources=[str(entry["source"]) for entry in citation],
        datasets=() if record is None else held_sources(record),
        years=covered_years(coverage),
        listed=tuple(listed),
        vocabulary=vocabulary,
        wording=vocabulary.roles(None if variables is None else variables.family),
        countries_only=described.countries_fallback,
        left_out=members_left_out,
    )
    if words.title:
        return words
    lead = _lead(described, definition, fields=fields)
    return replace(words, title=plain_title(lead, definition, words))


def version_facts(
    *,
    described: Described,
    rows_sha256: str,
    statistics: bytes,
    series_count: int,
    span: tuple[str, str] | None,
    preview: tuple[Sequence[str], Sequence[Mapping[str, object]]],
    fields: EntityFields,
    files: Mapping[FileFormat, RecordedFile],
    release: str,
    prices: NativePrices,
    units: VersionUnits,
    definition: Mapping[str, Any],
    members_left_out: Mapping[str, Sequence[str]] = MappingProxyType({}),
    continuing: Sequence[ContinuedSeries] = (),
    party_totals_left_out: Sequence[str] | None = None,
    left_out: LeftOut = NONE_LEFT_OUT,
) -> dict[str, object]:
    """The facts a base version stores: every member route 10 serves but `id`, `dataset`, `built_at`
    and `trace`.

    `continuing` must be the continuations the statistics sink counted by, so that `series_total`
    and `coverage.series` count the same entries. `party_totals_left_out` is `None` unless the
    definition leaves party totals out.
    """
    manifest = described.manifest
    series = series_entries(
        statistics, fields=fields, price_basis=prices.named_basis(), continuing=continuing
    )
    warnings: Sequence[Mapping[str, object]] = ()
    if manifest.warnings:
        warnings = warning_facts(
            manifest, countries_fallback=described.countries_fallback, fields=fields
        )
    coverage = coverage_facts(
        manifest, series=series_count, judged=described.judged, span=span, left_out=left_out
    )
    unit = unit_facts(statistics, fields=fields, units=units)
    citation = citation_facts(manifest)
    words = sentence_words(
        described,
        unit=unit,
        several_units=len({entry.get("unit") for entry in series}) > 1,
        coverage=coverage,
        citation=citation,
        fields=fields,
        roles=preview[0],
        definition=definition,
        members_left_out=members_left_out,
    )
    return stored_facts(
        release=release,
        title=words.title,
        sentence=dataset_sentence(definition, words),
        rows_sha256=rows_sha256,
        coverage=coverage,
        series=series,
        unit=unit,
        preview=preview_facts(*preview, fields=fields),
        citation=citation,
        files=files_facts(files),
        dimensions=dimension_facts(manifest),
        warnings=warnings,
        party_totals_left_out=None
        if party_totals_left_out is None
        else [{"id": ref, "label": _label(fields, ref)} for ref in party_totals_left_out],
        build=BuildFacts(
            rules=BUILD_RULES,
            declared=declared_digest(names_read(BuildRecord.of(described.facts))),
            amounts=stored_amounts(prices),
            units=tuple(units.stored.values()),
        ),
    )


__all__ = [
    "CODES_WITHOUT_DATA",
    "COUNTRIES_WITH_DATA",
    "PLACES_WITHOUT_DATA",
    "PREVIEW_ROWS",
    "SERIES_WITHOUT_DATA",
    "YEARS_WITHOUT_DATA",
    "Described",
    "EntityFields",
    "change_facts",
    "citation_facts",
    "coverage_facts",
    "describe_build",
    "dimension_facts",
    "folded_series",
    "frame_refs",
    "frame_units",
    "preview_rows",
    "read_build_fields",
    "read_entity_fields",
    "resolved_period_facts",
    "role_columns",
    "series_entries",
    "trace_facts",
    "unit_facts",
    "unit_of_cells",
    "unit_refs",
    "unit_text",
    "unserved_places",
    "version_facts",
    "warning_facts",
]
