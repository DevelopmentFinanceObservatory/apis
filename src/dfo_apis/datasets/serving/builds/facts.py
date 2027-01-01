"""The facts of a v2 version, computed in its build before publication and frozen with it.

`stored_facts.stored_facts` gives them their stored form. They leave out the trace and a derived
version's inputs. Route 10 renders the trace at read (`trace_facts`) from the version row's
manifest, window end and recorded sources, and the inputs from the row's `inputs`.

The build hands over its materialisation, and `version_facts` describes it with labels
read once (`describe_build`):

- `sentence` says what the version is of (`dataset_sentence`), and starts with the title that its
  description record composes (`version_descriptions.mint_describers`).
- `coverage.held_back` and `gaps_known` come from v1's judged record (`coverage.judged_record`,
  `coverage.year_coverage`), `places` from the coverage dimension of the first role on no
  origin axis.
- `series` has one entry per observation group of v1's `series-statistics/1` table
  (`statistics.compute_series_statistics_table`), with an estimate continuation folded into
  the group it continues (`folded_series`), whose first, latest, lowest and highest
  values are row values. `change_value` is that table's `change_absolute`
  (`statistics.compute_change`, decimal arithmetic on the row values) and `change` is
  `change_value` over `first`, in decimal arithmetic, rounded half-even to three places.
  A group of one observation has neither, and `change` is left out for a first value of zero
  or below.
- `citation` lists every cited source of v1's citation (`manifest.build_citation`) with its
  processing level, publisher, the text the publisher asks to be cited by, licence and page.
- `dimensions` lists v1's coverage dimensions (`coverage.coverage_model`).
- `preview` has the first 50 rows, each role as its label (its node id where none was read).
- `party_totals_left_out`, on a version of a definition that leaves party totals out, names each
  party the build's cut left out of some rows, with its label, empty when it left none out.

`resolved_period_facts` gives the period a `latest` read served and the variables it left out, which
the build stores in the row's `resolved_periods` (`stored_facts.served_periods`).

Labels and units are read once, by `read_build_fields`, in the build, and stored with the
facts, so the facts never change after the build. The named files' enrichment columns read the
same fields (`files.enriched_chunks`).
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
    mint_describers,
    release_vocabulary,
)
from dfo_apis.datasets.wire.records.versions import log_description_build_failure
from dfo_apis.stores.database.stored_facts import BUILD_RULES, BuildFacts, stored_facts
from dfo_apis.stores.database.v2_versions import (
    FileFormat,
    RecordedFile,
    VersionSource,
    covered_years,
)
from dfo_apis.stores.dataset_records.snapshot import ManifestFacts, manifest_facts_document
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
"""The `reasons` a stored `coverage_below_scope` states: the definition names no place and the rows
are of the countries with data alone, or the rows lack years, places or series it asks for, or a
sum over codes lacks one for some of its parties, or a build left out figures that are known to be
wrong (`wrong_figures`)."""

# v1's warning severities the contract keeps. Every other one, `warning` and `error`, reads as
# `warn`.
_SEVERITIES = {"info": "info", "warn": "warn", "degraded": "degraded"}

# The `dcid:` prefix of a frame's `stat_var` cells. The graph stores the bare dcid.
_STAT_VAR_PREFIX = "dcid:"

# The graph fields of each node a build names, by node id (`read_entity_fields`).
type EntityFields = Mapping[str, Mapping[str, str]]


def role_columns(columns: Sequence[str]) -> tuple[str, ...]:
    """The entity role columns of a canonical frame with `columns`, in column order."""
    return tuple(column for column in columns if column not in FIXED_COLUMNS)


def frame_refs(frame_chunks: Callable[[], Iterator[Frame]]) -> list[str]:
    """Every node a frame names that a label is read for: each role cell, each `StatVar`
    (bare), each measurement method, each node its units name (`unit_refs`) and each provenance,
    once each, in first-seen order."""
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
    """The distinct cells of a `unit` column that can name a node."""
    if pa.types.is_struct(unit.type):
        struct = cast("pa.StructType", unit.type)
        return () if struct.get_field_index("ref") < 0 else unit_cells(unit, unit_codes(unit))
    return unit.unique().to_pylist()


def frame_units(frame_chunks: Callable[[], Iterator[Frame]]) -> list[tuple[str, UnitCell | None]]:
    """Each distinct unit of the rows of each `stat_var` of a frame, an empty cell included, with
    that `stat_var`, in first-seen order."""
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
    """The nodes that `unit` cells name: a native unit, and each native side of a composed one,
    with a side's `StatVar` bare. A converted unit names none."""
    for cell in cells:
        sides = (cell.numerator, cell.denominator) if isinstance(cell, ComposedUnit) else (cell,)
        for side in sides:
            ref = side.stat_var if isinstance(side, StatVarPart) else side
            if isinstance(ref, str) and ref:
                yield ref.removeprefix(_STAT_VAR_PREFIX)


def read_entity_fields(
    enrichment: EnrichmentLookup, refs: Iterable[str], *, deadline: float | None
) -> EntityFields:
    """The graph fields (`label`, `iso3` and the rest `EnrichmentLookup` reads) of `refs`, in
    one batched read bounded by `deadline`, with the publisher's name of a series the graph
    misnames (`with_publisher_names`), and the name a citation gives a source (`listed_names`).

    Raises:
        GraphReadError: the read failed, one past its byte cap included, so the build's attempt
            fails retryable (`upstream_error`) and no version labels codes with themselves.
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
    """The types of each of `refs`, comma-joined, from a read of them alone
    (`EnrichmentLookup.types`). A ref the graph gives none has no entry.

    Raises:
        GraphReadError: the read failed, as `read_entity_fields` raises it.
    """
    requested = list(refs)
    try:
        return enrichment.types(requested, deadline=deadline)
    except GraphCapExceededError as exc:
        raise GraphReadError(f"the type read of {len(requested)} refs: {exc}") from exc


def read_build_fields(
    enrichment: EnrichmentLookup, refs: Iterable[str], *, deadline: float | None
) -> EntityFields:
    """The graph fields a build stores with its version, which the named files, the codebook and
    the facts read: those of `read_entity_fields`, with the label of each ref that read left
    without one asked for a second time by name alone (`EnrichmentLookup.names`). A ref neither
    read names has no `label`, and its version is built without one.

    Raises:
        GraphReadError: either read failed, as `read_entity_fields` raises it."""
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
    """The role columns of the frame and its first `limit` rows, as frame cells."""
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
    """A build's materialisation with its output profile labelled (`serve.labelled_profile`):
    the `coverage.MintFacts` v1's manifest, judged record and version record read, without
    the frame."""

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

    `manifest` has no artefacts. `facts` are those v1's version record stores for the version
    (`manifest.definition_version_record`). `judged` says whether its rows were judged against the
    catalogue. `title` is the one its description record composes, `None` when the composer could
    not word it. `countries_fallback` says whether a definition that names no place was served the
    countries with data alone. `record` is that description record, `None` when it could not be
    made. It names the version by v1's `content_version`."""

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
    """Describe a v2 build's materialisation: label the output profile, read the citation and the origin findings,
    judge the rows, count the year coverage, assemble the manifest and compose the title.
    The source documentation is not read: the facts cite no documentation member.
    `party_totals_left_out` are the trace entries of a party-totals cut of the frame, which the
    manifest's trace lists under `party_totals.TRACE_KEY`, as a v1 cut version's does
    (`manifest.collapsed_head_manifest`)."""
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
        artifacts=[],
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
        artifacts=[],
        incomplete_after=None if judged is None else judged.entries,
        incomplete_after_built_at=None if judged is None else judged.built_at,
        labels_incomplete=labels_incomplete,
    )
    describers = mint_describers(
        record,
        figures=result.series_statistics.figures,
        collapsed=None,
        code_index=deps.code_index,
        enrichment=cast("EnrichmentLookup", PublisherNames(deps.enrichment)),
        deadline=deps.deadline,
    )
    title = None
    description = None
    if describers.version is not None:
        title = describers.version.title
        try:
            description = describers.version.describe(record, base=None)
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
        GraphReadError: a read failed, as `read_entity_fields` raises it, so no version leaves out
            the text a publisher asks to be cited by.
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
    """`change_value`, and `change`, `change_value` over `first` in decimal arithmetic on the
    row values, rounded half-even to three places. Both are left out when `change_value` is
    `None`, and `change` when `first` is zero or below or the rounded ratio is no finite
    float."""
    if change_value is None:
        return {}
    facts = {"change_value": change_value}
    if first > 0:
        change = _change(Decimal(str(first)), Decimal(str(change_value)))
        if change is not None:
            facts["change"] = change
    return facts


# Digits the division works out past the third decimal place, so the half-even rounding to three
# places reads the quotient's digits.
_GUARD_DIGITS = 20


def _change(first: Decimal, change_value: Decimal) -> float | None:
    """`change_value / first` rounded half-even to three places, or `None` when it is no
    finite float. The context's precision covers every integer digit of the quotient, sized
    from the operands' exponents, plus three places and the guard digits, so the quantise
    never exceeds it."""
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
    """A unit's label: a native unit node's as v1's long download names it (`native_label`), with
    what the row's `basis` says of it, a converted unit's in the same words, and a quotient in those
    of `quotient_words`, else both its sides by name."""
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
    """One entry per observation group of v1's `series-statistics/1` table, in frame order.
    A row `continuing` admits folds into the row it continues, by the rule the statistics
    sink counts by (`folded_series`), so a group and its estimate continuation are one entry.
    The label names the group's entities by role order, after its variable when the version
    has two or more variables. `price_basis` says what is known of a native unit
    from the group's `stat_var` (`price_basis.version_price_basis`)."""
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
    """The one unit that the rows of a version are in, as the description of a card on it states
    it (`blocks.shared_unit`), from v1's `series-statistics/1` table. `None` where the rows are in
    several units or name none. `fields` has the names of the units, and `units` the words that its
    rows have for them."""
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
    """The one unit of `cells`, each a `stat_var` with a `unit` cell of it in its JSON form, as
    `unit_facts` states that of the rows of a version."""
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
    """The `series-statistics/1` `rows` with each row `continuing` admits folded into the row
    it continues (`continued_series.continuation_leads`, matched as `FiguresFold` matches,
    by `statistics.series_identity`), in order of the rows they fold into. A folded row's first
    point is the earlier first, its latest the later latest, its lowest and highest the
    extremes of both, and its change the latest value less the first
    (`statistics.compute_change`). A continuing row with no row to continue stays apart."""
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
    """`into` with the points of `row`, a continuation of its observation group, folded in."""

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
    """The version's `coverage`. `places` counts the first role on no origin axis, so a
    flow's recipients and a subject's places, and is absent where the rows have no such role,
    as those of providers alone. `held_back` names each run of partial or projected years, served or
    left out, and `held_back_runs` has the same runs. After them `held_back` counts the series
    `left_out` of a latest year. `gaps_known` says the catalogue judged the
    rows."""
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
    """Every source v1's citation names, with its ref, and where known its processing level,
    publisher, the text the publisher asks to be cited by, licence and pages."""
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
    """v1's coverage dimensions: each `name`, its member `count`, flow `axis` and `noun`."""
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
    """The trace route 10 renders at read: the release, every source with its revision and
    how it was known, the window end and its origin, the elected facet per axis and the
    conversions. `manifest_trace` is the trace of the version row's manifest, `window` the
    clock window the build read under (the row's `window_end["window"]`), `None` for none."""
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
    """What a `latest` read resolved: the period it served, by the rule `latest`, the variables that
    served nothing, and the series listed of those the others `left_out`. `None` for every other
    window, and when the variables served no one period."""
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
    """The preview rows: the period, each role as its label, the variable when the rows
    have two or more, and the value."""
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
    """v1's warnings, each with its code, the contract's severity and its message as `detail`.

    A `coverage_below_scope` states its `reasons` where `countries_fallback` is given. That says
    whether the rows are of the countries with data alone, which no v1 warning has a field for.
    With the reasons go the `places` the warning asks for and has no data of, by their labels in
    `fields`, as far as v1 lists them, and their `count`."""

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
    """The places a `coverage_below_scope` of v1's `warnings` says have no data, as far as it lists
    them. No row names them, so a build reads their labels by these."""
    return [
        ref.removeprefix(_STAT_VAR_PREFIX)
        for warning in warnings
        if warning["code"] == "coverage_below_scope"
        for ref in (warning.get("unserved_entities") or {}).get("refs", ())
    ]


def below_scope_reasons(warning: WarningModel, *, countries_fallback: bool) -> list[str]:
    """Why the rows have less than the definition asks for, from the fields of a
    `coverage_below_scope`."""
    series = (warning.off_cadence_members, warning.out_of_window_members, warning.unserved_members)
    held = {
        COUNTRIES_WITH_DATA: countries_fallback,
        YEARS_WITHOUT_DATA: warning.requested_years is not None,
        PLACES_WITHOUT_DATA: warning.unserved_entities is not None,
        SERIES_WITHOUT_DATA: any(members is not None for members in series),
    }
    return [reason for reason, stated in held.items() if stated]


STORED_FILE_FORMATS: tuple[FileFormat, ...] = ("csv", "parquet")
"""The files whose size and SHA-256 stored facts record. A build's other files, such as a
derived version's codes file, are the row's alone."""


def files_facts(files: Mapping[FileFormat, RecordedFile]) -> dict[str, object]:
    """The size and SHA-256 of each of `files` in `STORED_FILE_FORMATS`, without a link: a
    route renders `files` from the row at read time.

    Raises:
        KeyError: `files` lacks one of `STORED_FILE_FORMATS`.
    """
    return {
        file_format: {"bytes": files[file_format].bytes, "sha256": files[file_format].sha256}
        for file_format in STORED_FILE_FORMATS
    }


def _lead(described: Described, definition: Mapping[str, Any], *, fields: EntityFields) -> str:
    """What a version without a composed title measures: the name of its family, else the names of
    its variables, each once."""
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
    # The variables of a table of the United Nations differ in what follows its name in brackets.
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
    """What the `sentence` of a version is made of, from the other facts of it. `roles` are the
    columns of its rows that name a party or a place."""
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
    """The facts a base version stores (`stored_facts`): every member route 10 serves but `id`,
    `dataset`, `built_at` and `trace`, which route 10 renders from the version row.
    `release` is the graph release the build bound, and `prices` what is known of the native units
    of the rows (`price_basis.native_prices`), and `units` the words for their units.
    `continuing` are the continuations the statistics sink counted by, so `series_total` and
    `coverage.series` count the same entries. `party_totals_left_out` are the parties a
    definition that leaves party totals out left out of the frame, `None` for any other
    definition, which states no such member. `definition` is the public one of the dataset, and
    `members_left_out` what its rows lack of the total of a group (`group_members`)."""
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
            declared=declared_digest(names_read(manifest_facts_document(described.facts))),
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
