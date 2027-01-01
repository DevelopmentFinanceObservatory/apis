from __future__ import annotations

import functools
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Protocol, cast

import pyarrow as pa
from dfo_frame_grammar.rolling import ANCHOR_SHARE

from dfo_apis.datasets.admission.admission import bound_roles
from dfo_apis.datasets.models.manifest import (
    CitationModel,
    CoverageDimension,
    CoverageModel,
    DatasetsHeldBack,
    DatasetsReportedShare,
    DiagnosticModel,
    DimensionNoun,
    IncompleteAfter,
    MissingYearCoverage,
    WarningModel,
    YearCoverage,
)
from dfo_apis.datasets.versions.manifests.origin import stale_warnings
from dfo_apis.datasets.wire.warnings import DATASETS_WARNING_CATALOGUE, REPORTER_CODES
from dfo_data_tools.indexes.binding.catalogue import CatalogueNotBound, current_catalogue
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Catalogue
from dfo_data_tools.indexes.series_coverage.coverage_types import (
    MissingYear,
    Role,
    SeriesSelection,
    YearCount,
)
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.indexes.series_coverage.reads.latest import (
    LatestRead,
    MissingGroups,
    series_keys,
)
from dfo_data_tools.indexes.series_coverage.schema import (
    ABSENT_ENTITY,
    DONOR_COLUMN,
    RECIPIENT_COLUMN,
    VARIABLE_COLUMN,
)
from dfo_data_tools.indexes.source_facts.held_back import (
    HeldKind,
    HeldRun,
    Judgement,
    judge,
    last_year_before,
    source_of,
)
from dfo_data_tools.indexes.source_facts.member_folds import dataset_name
from dfo_data_tools.indexes.source_facts.partial_period import reaches, start_of
from dfo_data_tools.materialise.conversion.series_conversion import SeriesConversion, SeriesKey
from dfo_data_tools.materialise.download.bundle import BUNDLE_CODE_CATALOGUE
from dfo_data_tools.materialise.frames.reported_share import (
    ReportedShareFigure,
    YearTotals,
    reported_share,
)
from dfo_data_tools.materialise.frames.statistics import SeriesFigures
from dfo_data_tools.materialise.output.profile import OutputProfile
from dfo_data_tools.materialise.run.request import MaterialisationRequest
from dfo_data_tools.materialise.run.served_rows import bare_stat_var_ref
from dfo_data_tools.materialise.vocabulary.codes import MaterialisationWarning
from dfo_data_tools.materialise.vocabulary.trace import ManifestTrace
from dfo_data_tools.materialise.vocabulary.window import (
    Coverage,
    LatestYear,
    ReadSeries,
    RequestedWindow,
)
from dfo_data_tools.platform.vocabulary.roles import FlowFamily, axis_for_role, role_wording

logger = logging.getLogger(__name__)


class StatisticsFacts(Protocol):
    """What a manifest reads of a version's observation-group statistics: their count and the numbers
    folded from them, not the file's bytes (`dfo_data_tools.materialise.frames.statistics.SeriesStatisticsFile`)."""

    @property
    def series_count(self) -> int: ...

    @property
    def figures(self) -> SeriesFigures: ...


class LatestServedFacts(Protocol):
    """What `year_members` reads of a materialisation: its coverage, its read and latest
    years, and the observation groups its `latest` read served (`MaterialisationResult.latest_served`),
    an Arrow table per `StatVar`, which only the materialisation has."""

    @property
    def coverage(self) -> Coverage: ...

    @property
    def read_series(self) -> Mapping[str, ReadSeries]: ...

    @property
    def latest_years(self) -> Mapping[str, LatestYear]: ...

    @property
    def latest_served(self) -> Mapping[str, pa.Table]: ...


class MintFacts(Protocol):
    """What a manifest, a version record and a judged record read of a materialisation: the
    members of `dfo_data_tools.materialise.run.request.MaterialisationResult` other than its frame and its statistics
    file's bytes. A `MaterialisationResult` is one, and so is `serve.BuiltVersion`, which a
    mint retains once its frame is stored and freed."""

    @property
    def content_version(self) -> str: ...

    @property
    def frame_sha256(self) -> str: ...

    @property
    def trace(self) -> ManifestTrace: ...

    @property
    def coverage(self) -> Coverage: ...

    @property
    def warnings(self) -> tuple[MaterialisationWarning, ...]: ...

    @property
    def series_statistics(self) -> StatisticsFacts: ...

    @property
    def output_profile(self) -> OutputProfile: ...

    @property
    def series_conversions(self) -> Mapping[SeriesKey, SeriesConversion]: ...

    @property
    def default_scope(self) -> tuple[str, ...]: ...

    @property
    def latest_years(self) -> Mapping[str, LatestYear]: ...

    @property
    def read_series(self) -> Mapping[str, ReadSeries]: ...

    @property
    def year_totals(self) -> Mapping[tuple[str | None, str], YearTotals]: ...

    @property
    def held_runs(self) -> tuple[HeldRun, ...]: ...


_PROCESSING_LEVEL_UNDECLARED_TITLE, _PROCESSING_LEVEL_UNDECLARED_DETAIL = BUNDLE_CODE_CATALOGUE[
    "processing_level_undeclared"
]


def warning_model(warning: Mapping[str, object]) -> WarningModel:
    """Converts a complete `{code, severity, message}` warning mapping, with any structured
    fields it includes (`dfo_data_tools.materialise.vocabulary.codes.MaterialisationWarning`), without reformatting it."""
    return WarningModel.model_validate(warning)


def merged_warnings(
    warnings: Sequence[WarningModel], extra: Sequence[WarningModel]
) -> list[WarningModel]:
    """`warnings`, a version's, then `extra`, a rendering's, with one verdict on reporting
    organisations: a reporter warning of `extra`, which a collapse counts from its rows
    (`groupby.ReporterCheck`), replaces the version's."""
    if any(warning.code in REPORTER_CODES for warning in extra):
        warnings = [warning for warning in warnings if warning.code not in REPORTER_CODES]
    return [*warnings, *extra]


def with_reporter_verdict(
    warnings: Sequence[WarningModel], verdict: Sequence[WarningModel]
) -> list[WarningModel]:
    """`warnings` with their reporter warnings, `reporters_summed` or `reporters_combined`,
    replaced by `verdict`, at most one warning for the version, counted over the version's rows."""
    return [
        *(warning for warning in warnings if warning.code not in REPORTER_CODES),
        *verdict,
    ]


def reshape_warning_models(warnings: Sequence[Mapping[str, object]]) -> tuple[WarningModel, ...]:
    """Formats reshape warnings from this surface's catalogue.

    `enrichment_unavailable` adds its column and empty-cell count to the message, and
    `reporters_summed` and `reporters_combined` keep their corresponding messages (`warnings.reporters_summed_message`,
    `warnings.reporters_combined_message`) with their `reporting_organisation_count`.
    """
    models: list[WarningModel] = []
    for warning in warnings:
        code = cast(str, warning["code"])
        _title, detail, severity = DATASETS_WARNING_CATALOGUE[code]
        message = detail
        if code in REPORTER_CODES:
            models.append(
                WarningModel(
                    code=code,
                    severity=severity,
                    message=cast(str, warning["message"]),
                    reporting_organisation_count=cast(
                        "int | None", warning.get("reporting_organisation_count")
                    ),
                )
            )
            continue
        if code == "enrichment_unavailable":
            column = cast(str, warning["column"])
            count = cast(int, warning["count"])
            plural = "" if count == 1 else "s"
            message = f"{detail} Column {column!r} left {count} cell{plural} empty."
        models.append(WarningModel(code=code, severity=severity, message=message))
    return tuple(models)


def citation_diagnostics(citation: CitationModel) -> tuple[DiagnosticModel, ...]:
    """`processing_level_undeclared` when a cited source declares no processing level, which
    every source does, since the graph has no processing-level convention."""
    if not any(source.processing_level is None for source in citation.sources):
        return ()
    return (
        DiagnosticModel(
            code="processing_level_undeclared",
            severity="info",
            message=_PROCESSING_LEVEL_UNDECLARED_DETAIL,
        ),
    )


def stale_diagnostics() -> tuple[DiagnosticModel, ...]:
    """`origin_catalogue_stale` when the catalogue bound to this request is past its staleness
    limit (`dfo_apis.datasets.versions.manifests.origin.stale_warnings`)."""
    return tuple(
        DiagnosticModel(
            code="origin_catalogue_stale", severity=warning.severity, message=warning.message
        )
        for warning in stale_warnings()
    )


def coverage_model(coverage: Coverage, *, family: FlowFamily | None) -> CoverageModel:
    """Converts materialisation coverage to the wire model. A dimension on a flow axis is
    named by the wording of `family` (`role_wording`), the generic one for `None`."""
    wording = role_wording(family)

    def _noun(label: str) -> DimensionNoun | None:
        axis = axis_for_role(label)
        if axis is None:
            return None
        noun = wording.noun(axis)
        return DimensionNoun(singular=noun.singular, plural=noun.plural)

    return CoverageModel(
        rows=coverage.rows,
        dimensions=[
            CoverageDimension(
                label=cast(str, dim["label"]),
                count=cast(int, dim["count"]),
                noun=_noun(cast(str, dim["label"])),
            )
            for dim in coverage.dimensions
        ],
        window=coverage.window,
    )


@dataclass(frozen=True)
class JudgedIncompleteAfter:
    """An `incomplete_after` record, `entries`, the `held_back` runs judged with it, and the
    `built_at` of the origin catalogue build that judged them, which orders the judgements of
    one version (`version_store._refresh_judged_record`). A dataset version's runs are its
    `coverage.held_back` (`judged_record`), and `None` states none, as a computed version's
    record does. A computed version's record includes the newest build among the judgements it
    derives from, `None` when one names none (`lineage_incomplete.derived_incomplete_after`)."""

    entries: list[dict[str, object]]
    built_at: datetime | None
    held_back: list[dict[str, object]] | None = None


def incomplete_after(result: MintFacts) -> JudgedIncompleteAfter | None:
    """How complete the rows of the frame `result` has are, judged per source against the
    origin catalogue bound to the mint, which joins the graph release the rows were read from
    (`IncompleteAfter`), with that catalogue's `built_at`. Every judgement is
    `dfo_data_tools.indexes.source_facts.held_back.judge`'s, the one the mint's cut makes, so a frame records only
    what its window opted in to. The source of a `(provenance, stat_var)` pair is the
    composite component serving the variable (`trace.components`), else the provenance itself
    (`held_back.source_of`).

    A pair with projected rows is `projected` from the earliest period they start
    (`SeriesFigures.projected_by_source`). Its other rows are judged at the latest period they
    reach (`SeriesFigures.actual_by_source`): `partial` when it reaches the period its source's
    import has only part of, `unknown` when the catalogue does not document its source
    (`Undocumented`), its rows name no provenance, or the frame grammar cannot read the mark or
    the period. Its actual rows are complete when its source's documentation states no
    `partialObservationDate`, whatever the source's origin, a UN System agency included. A
    complete pair is left out, so an empty list is judged and complete.

    A `partial` entry states how much of the year its mark starts in its source has reported,
    against the year before (`reported_share.reported_share`), from the year sums the read
    folded over the entry's variables before its window cut them
    (`MaterialisationResult.year_totals`). It states none when the read had no observation groups in the
    year before.

    `None`, unknown as a whole, with no catalogue bound or when the catalogue judged no pair, so
    a stale catalogue's mint leaves a stored record standing (`version_store`)."""
    try:
        catalogue = current_catalogue()
    except CatalogueNotBound:
        return None
    component_of = {
        bare_stat_var_ref(cast(str, ref)): cast(str, component["provenance"])
        for component in result.trace.components
        if component.get("provenance") is not None
        for ref in cast("list[object]", component.get("stat_vars") or [])
    }
    figures = result.series_statistics.figures

    def judged(provenance: str | None, stat_var: str, _period: str) -> list[_Group | None]:
        source = (
            None
            if provenance is None
            else source_of(provenance, stat_var, component_of=component_of)
        )
        groups: list[_Group | None] = []
        if (start := figures.projected_by_source.get((provenance, stat_var))) is not None:
            groups.append((provenance, source, "projected", start))
        if (actual := figures.actual_by_source.get((provenance, stat_var))) is not None:
            groups.append(_judged(provenance, source, actual, catalogue=catalogue))
        return groups

    grouped = _grouped(figures, judged)
    known = any(key is None or key[2] in ("partial", "projected") for key in grouped)
    entries = _entries(grouped, shares=_reported_shares(grouped, result.year_totals))
    if entries and not known:
        return None
    return JudgedIncompleteAfter(entries=entries, built_at=catalogue.built_at)


def collapsed_incomplete_after(
    raw: Sequence[Mapping[str, object]] | None, figures: SeriesFigures
) -> list[dict[str, object]] | None:
    """The `incomplete_after` of a collapse, whose observation groups reach the periods `figures` gives,
    of a version whose record is `raw` (a groupby or party-totals cut, `serve` and
    `current`). A collapse keeps each row's `provenance` cell and period. A party-totals
    cut keeps its `stat_var` cell too, and a sum names its rows by the definition's spec id. A
    pair whose variable `raw` names under its provenance takes those entries. Any other pair is
    the sum of its provenance's raw cells, so it is partial from the earliest partial period
    among its provenance's raw entries that its rows reach (by start, ties broken by source),
    else unknown when its provenance has an unknown cell, else complete, and projected as
    well from the earliest projected period among its provenance's raw entries that its rows
    reach. `None` when `raw` is.

    An entry keeps the `reported_share` of the raw entry it takes when its basis is `value`:
    the summed values of the collapse's rows are the raw rows' sums. A `series` share is left
    out, since a collapse has different observation groups from its base, and its stored rows need not include
    the year the share is counted against.
    """
    if raw is None:
        return None
    by_provenance: dict[object, list[Mapping[str, object]]] = {}
    for entry in raw:
        by_provenance.setdefault(entry.get("provenance"), []).append(entry)
    shares: dict[_Group, Mapping[str, object] | None] = {}

    def judged(provenance: str | None, stat_var: str, period: str) -> list[_Group | None]:
        held = by_provenance.get(provenance, [])
        named = [
            entry
            for entry in held
            if bare_stat_var_ref(stat_var)
            in {bare_stat_var_ref(one) for one in cast("list[str]", entry["stat_vars"])}
        ]
        taken = named or _summed_entries(held, period=period)
        groups: list[_Group | None] = []
        for entry in taken:
            group = (
                provenance,
                cast("str | None", entry.get("source")),
                cast(str, entry["status"]),
                cast("str | None", entry.get("partial_period")),
            )
            shares.setdefault(group, _value_share(entry))
            groups.append(group)
        return groups or [None]

    grouped = _grouped(figures, judged)
    return _entries(grouped, shares=shares)


def _summed_entries(
    held: Sequence[Mapping[str, object]], *, period: str
) -> list[Mapping[str, object]]:
    """The entries of `held` (one provenance's raw `incomplete_after` entries) that a pair
    summing every cell takes when its rows reach `period` (`collapsed_incomplete_after`).
    It takes the earliest partial entry `period` reaches, or else an unknown one, plus the
    earliest projected entry `period` reaches."""
    marked = [entry for entry in held if entry.get("status") == "partial"]
    reached = [reaches(period, cast(str, entry["partial_period"])) for entry in marked]
    partial = [entry for entry, hit in zip(marked, reached, strict=True) if hit]
    unknown = [entry for entry in held if entry.get("status") == "unknown"] + [
        {**entry, "status": "unknown", "partial_period": None}
        for entry, hit in zip(marked, reached, strict=True)
        if hit is None
    ]
    projected = [
        entry
        for entry in held
        if entry.get("status") == "projected"
        and reaches(period, cast(str, entry["partial_period"]))
    ]
    taken: list[Mapping[str, object]] = []
    if partial:
        taken.append(min(partial, key=_by_period_and_source))
    elif unknown:
        taken.append(unknown[0])
    if projected:
        taken.append(min(projected, key=_by_period_and_source))
    return taken


def _by_period_and_source(entry: Mapping[str, object]) -> tuple[str, str]:
    return start_of(cast(str, entry["partial_period"])), cast("str | None", entry["source"]) or ""


def _value_share(entry: Mapping[str, object]) -> Mapping[str, object] | None:
    """`entry`'s `reported_share` when its basis is `value`, which a collapse keeps."""
    share = entry.get("reported_share")
    if not isinstance(share, Mapping):
        return None
    held = cast("Mapping[str, object]", share)
    return held if held.get("basis") == "value" else None


type _Group = tuple[str | None, str | None, str, str | None]
"""An `incomplete_after` entry's provenance, source, status and partial period."""


def _grouped(
    figures: SeriesFigures,
    judge: Callable[[str | None, str, str], Sequence[_Group | None]],
) -> dict[_Group | None, list[str]]:
    """The variables of the `(provenance, stat_var)` pairs of `figures` under each group `judge`
    gives them from their latest period (`SeriesFigures.latest_by_source`), `None` for a
    complete part of a pair."""
    grouped: dict[_Group | None, list[str]] = {}
    for (provenance, stat_var), period in sorted(
        figures.latest_by_source.items(),
        key=lambda item: (item[0][0] or "", item[0][1]),
    ):
        for group in judge(provenance, stat_var, period):
            stat_vars = grouped.setdefault(group, [])
            if stat_var not in stat_vars:
                stat_vars.append(stat_var)
    return grouped


def _entries(
    grouped: Mapping[_Group | None, list[str]],
    *,
    shares: Mapping[_Group, Mapping[str, object] | None] | None = None,
) -> list[dict[str, object]]:
    """The `IncompleteAfter` entries of `grouped`'s partial, projected and unknown groups,
    each with its `reported_share` from `shares` where it has one."""
    fields = ("provenance", "source", "status", "partial_period")
    shares = shares or {}
    return [
        IncompleteAfter.model_validate(
            {
                **dict(zip(fields, group, strict=True)),
                "stat_vars": stat_vars,
                "reported_share": shares.get(group),
            }
        ).model_dump()
        for group, stat_vars in grouped.items()
        if group is not None
    ]


def _reported_shares(
    grouped: Mapping[_Group | None, list[str]],
    year_totals: Mapping[tuple[str | None, str], YearTotals],
) -> dict[_Group, Mapping[str, object] | None]:
    """Each partial group's `reported_share`, read over its variables' year sums at the year
    its mark starts in. A mark the frame grammar cannot read states none."""
    shares: dict[_Group, Mapping[str, object] | None] = {}
    for group, stat_vars in grouped.items():
        if group is None or group[2] != "partial":
            continue
        against = last_year_before(Judgement(status="partial", partial_period=group[3]))
        if against is None:
            continue
        totals = [held for stat_var in stat_vars if (held := year_totals.get((group[0], stat_var)))]
        shares[group] = _share_entry(reported_share(totals, year=against + 1))
    return shares


def _share_entry(figure: ReportedShareFigure | None) -> Mapping[str, object] | None:
    if figure is None:
        return None
    return {"basis": figure.basis, "share": figure.share, "against": figure.against}


def _judged(
    provenance: str | None, source: str | None, period: str, *, catalogue: Catalogue
) -> _Group | None:
    """The `(provenance, source, status, partial period)` group of the actual rows of one pair
    of `incomplete_after`, whose latest is `period` (`held_back.judge`), `None` when complete."""
    if provenance is None:
        return None, None, "unknown", None
    judgement = judge(source=source, method=None, period=period, catalogue=catalogue)
    if judgement is None:
        return None
    return provenance, source, judgement.status, judgement.partial_period


# The calendar years `coverage.fullest_year` is the fullest of, the frame's newest included.
_FULLEST_YEAR_SPAN = 10


def held_back_coverage(
    result: MintFacts, *, requests: Sequence[MaterialisationRequest]
) -> list[dict[str, object]]:
    """The `held_back` runs of the frame `result` has (`manifest_models.HeldBack`): every run
    of partial and projected years the mint's read found in the sources beyond their served
    actual years, whatever the requests' window (`MaterialisationResult.held_runs`), by the
    rules Search states them by (`dfo_data_tools.materialise.facets.held_runs`). A run is `served` when the window's
    `include` names its kind and the window has a year of it.

    A partial run states the share of its first year its source has reported against the year
    before, from the year sums the mint folded over the source's rows of the two years before
    its window and cuts that exclude data (`MaterialisationResult.year_totals`,
    `reported_share.reported_share`), whatever the window opts in to. It states none where the
    read had no observation groups of the year before.

    Empty with no catalogue bound, which a mint refuses before it gets here."""
    if not requests or not result.held_runs:
        return []
    try:
        catalogue = current_catalogue()
    except CatalogueNotBound:
        return []
    window = requests[0].window
    bounds = window if window.kind == "range" else None
    return [
        _stated_run(
            result,
            run=run,
            served=run.served(bounds, include=window.include),
            catalogue=catalogue,
        )
        for run in result.held_runs
    ]


def _stated_run(
    result: MintFacts,
    *,
    run: HeldRun,
    served: bool,
    catalogue: Catalogue | None = None,
) -> dict[str, object]:
    """`run` as the frame `result` has states it (`manifest_models.HeldBack`): `catalogue`,
    by default the one bound, names its source (`dfo_data_tools.indexes.source_facts.member_folds.dataset_name`, the
    name a declared dataset's members share, else its declared label), and a partial run
    includes its reported share (`_reported_share`)."""
    catalogue = catalogue or current_catalogue()
    share = (
        _reported_share(result, run=run, component_of=_component_of(result))
        if run.kind == "partial"
        else None
    )
    return DatasetsHeldBack(
        kind=run.kind,
        served=served,
        source=run.source,
        source_name=dataset_name(run.source, catalogue=catalogue),
        start_year=run.start_year,
        end_year=run.end_year,
        reported_share=None if share is None else DatasetsReportedShare.model_validate(share),
    ).model_dump(mode="json")


def window_holds(window: RequestedWindow, run: HeldRun) -> bool:
    """Whether the read window and run share a year."""
    return run.overlaps(window if window.kind == "range" else None)


def _component_of(result: MintFacts) -> dict[str, str]:
    """Each member variable of a composite's frame, bare, mapped to the provenance of the
    component serving it (`trace.components`). Empty for any other frame."""
    return {
        bare_stat_var_ref(cast(str, ref)): cast(str, component["provenance"])
        for component in result.trace.components
        if component.get("provenance") is not None
        for ref in cast("list[object]", component.get("stat_vars") or [])
    }


def _reported_share(
    result: MintFacts,
    *,
    run: HeldRun,
    component_of: Mapping[str, str],
) -> Mapping[str, object] | None:
    """The share of a partial `run`'s first year reported against the year before, from the
    year sums the mint folded over the rows of `run`'s source (`held_back_coverage`)."""
    totals = [
        held
        for (provenance, stat_var), held in result.year_totals.items()
        if provenance is not None
        and source_of(provenance, stat_var, component_of=component_of) == run.source
    ]
    return _share_entry(reported_share(totals, year=run.start_year)) if totals else None


def judged_record(
    result: MintFacts, *, requests: Sequence[MaterialisationRequest]
) -> JudgedIncompleteAfter | None:
    """The judged record of the frame `result` has: its `incomplete_after`
    (`incomplete_after`) with its `held_back` runs (`held_back_coverage`), judged under one
    catalogue build and stored together (`version_store._refresh_judged_record`). Every
    partial or projected entry lies in a served run of its kind and source
    (`_reconciled_runs`), so a reader of the runs alone finds every served year in the excluded runs
    back. `None` when `incomplete_after` judged nothing, so a stale catalogue's mint leaves
    both stored members standing."""
    judged = incomplete_after(result)
    if judged is None:
        return None
    runs = _reconciled_runs(
        held_back_coverage(result, requests=requests), judged.entries, result=result
    )
    return replace(judged, held_back=runs)


def _reconciled_runs(
    runs: Sequence[Mapping[str, object]],
    entries: Sequence[Mapping[str, object]],
    *,
    result: MintFacts,
) -> list[dict[str, object]]:
    """`runs`, the frame's `held_back`, with every partial or projected entry of `entries`,
    its `incomplete_after`, inside a served run of the entry's kind and source. An entry
    names rows the frame serves, so its run is served: a run of its kind and source is marked
    served and widened to the year its `partial_period` starts in, and a missing one is added
    from that year to the newest year the entry's rows reach
    (`SeriesFigures.latest_by_source`), a partial one with its reported share
    (`_reported_share`). Partial runs come first, then by source, as `merged_runs` orders
    them."""
    by_key = {(run["kind"], run["source"]): dict(run) for run in runs}
    latest = result.series_statistics.figures.latest_by_source
    for entry in entries:
        kind, source = entry.get("status"), entry.get("source")
        year = _year_of(entry.get("partial_period"))
        if kind not in ("partial", "projected") or not isinstance(source, str) or year is None:
            continue
        known = by_key.get((kind, source))
        if known is None:
            provenance = cast("str | None", entry.get("provenance"))
            reached = [
                _year_of(latest.get((provenance, cast(str, stat_var))))
                for stat_var in cast("list[object]", entry.get("stat_vars") or [])
            ]
            start, end = year, max([year, *(one for one in reached if one is not None)])
        else:
            start = min(cast(int, known["start_year"]), year)
            end = max(cast(int, known["end_year"]), year)
            if known["served"] and (start, end) == (known["start_year"], known["end_year"]):
                continue
        run = HeldRun(kind=cast("HeldKind", kind), source=source, start_year=start, end_year=end)
        by_key[(kind, source)] = _stated_run(result, run=run, served=True)
    return [by_key[key] for key in sorted(by_key, key=lambda k: (k[0] != "partial", str(k[1])))]


def _year_of(period: object) -> int | None:
    """The calendar year a `time_period` cell or mark starts in, `None` when the frame
    grammar cannot read it."""
    if not isinstance(period, str):
        return None
    try:
        return int(start_of(period)[:4])
    except ValueError:
        return None


def year_coverage(
    result: MintFacts,
    *,
    requests: Sequence[MaterialisationRequest],
    members: Mapping[str, object],
    judged: JudgedIncompleteAfter | None,
) -> dict[str, object]:
    """The members of the `coverage` of the frame `result` has that its mint counts once
    and stores with the version: the year members `members`, counted by `year_members` while
    the materialisation was in hand, and the `held_back` runs of `judged`, its judged record
    (`judged_record`), each absent when not stated. A mint whose catalogue judged nothing
    (`judged` None) states the runs its read found (`held_back_coverage`), projected runs
    included, which do not need any catalogue. A version already on record keeps its stored runs over
    these (`serve._base_record`)."""
    members = dict(members)
    runs = held_back_coverage(result, requests=requests) if judged is None else judged.held_back
    if runs:
        members["held_back"] = [dict(run) for run in runs]
    return members


def with_held_back(
    coverage: Mapping[str, object], held: Sequence[Mapping[str, object]] | None
) -> Mapping[str, object]:
    """`coverage`, a version's stored `coverage`, stating the `held_back` runs `held` in place
    for that member: without it when `held` is empty, and as it stands when `held` is None,
    a write that stated no runs."""
    if held is None:
        return coverage
    refreshed = {key: value for key, value in coverage.items() if key != "held_back"}
    if held:
        refreshed["held_back"] = [dict(run) for run in held]
    return refreshed


def _served_keys(
    latest_served: Mapping[str, pa.Table], *, recipient: str | None, donor: str | None
) -> pa.Table:
    """The key table for observation groups (`dfo_data_tools.indexes.series_coverage.reads.latest.series_keys`) of each `StatVar`'s served
    role rows in `latest_served`, whose `recipient` and `donor` columns are the coverage
    index's recipient and provider roles, `ABSENT_ENTITY` for one a row does not include."""

    def column(table: pa.Table, name: str | None) -> pa.Array:
        if name is not None and name in table.column_names:
            return table[name].combine_chunks().cast(pa.string())
        return pa.nulls(table.num_rows, pa.string()).fill_null(ABSENT_ENTITY)

    tables = [
        pa.table(
            {
                VARIABLE_COLUMN: pa.nulls(served.num_rows, pa.string()).fill_null(
                    bare_stat_var_ref(stat_var)
                ),
                RECIPIENT_COLUMN: column(served, recipient),
                DONOR_COLUMN: column(served, donor),
            }
        )
        for stat_var, served in latest_served.items()
    ]
    return pa.concat_tables(tables) if tables else series_keys(())


type _Read = tuple[SeriesSelection, LatestRead, dict[Role, str | None]]
"""The observation groups that runs read, those they served, and the graph name of each role."""


def _reads_of(
    result: LatestServedFacts, *, requests: Sequence[MaterialisationRequest], index: CoverageIndex
) -> list[_Read]:
    """The reads of `requests`, one for the statistical variables of each pair of role names. There
    are none where the index has a variable under other roles than its rows, or not at all, or where
    the result does not say which observation groups its run read, as a composite's does not: the
    others alone would pass for the whole."""
    read = result.read_series
    alike: dict[object, list[tuple[str, MaterialisationRequest]]] = {}
    for request in requests:
        variable = bare_stat_var_ref(request.stat_var)
        names = index.role_names.get(variable)
        if (
            names is None
            or set(names.declared) != set(request.declared_roles)
            or request.stat_var not in read
        ):
            return []
        bound = frozenset(bound_roles(request, index=index).items())
        alike.setdefault((names, bound), []).append((variable, request))
    reads: list[_Read] = []
    for members in alike.values():
        first, request = members[0]
        names = index.role_names[first]
        labels: dict[Role, str | None] = {"donor": names.donor, "recipient": names.recipient}
        coverage_role = {label: role for role, label in labels.items()}
        selection = SeriesSelection(
            variables=[variable for variable, _ in members],
            bound=bound_roles(request, index=index),
            served=[
                (variable, facet_id, None, None)
                for variable, request in members
                for facet_id in read[request.stat_var].facet_ids
            ],
            excluded=[
                (variable, coverage_role[role], entity)
                for variable, request in members
                for role, entity in read[request.stat_var].omitted
                if role in coverage_role
            ],
        )
        served = {
            request.stat_var: result.latest_served[request.stat_var]
            for _, request in members
            if request.stat_var in result.latest_served
        }
        # A mint reads every observation group it selects, so an observation group it did not serve is absent.
        latest_read = LatestRead(
            served=_served_keys(served, recipient=labels["recipient"], donor=labels["donor"])
        )
        reads.append((selection, latest_read, labels))
    return reads


def groups_left_out(
    result: LatestServedFacts,
    *,
    requests: Sequence[MaterialisationRequest],
    index: CoverageIndex | None,
) -> list[tuple[MissingGroups, SeriesSelection, dict[Role, str | None]]]:
    """The observation groups that a `latest` read left out of its one year, those the runs read, and
    the graph name of each role, for each of `_reads_of` that left any out. None for other reads."""
    window = result.coverage.window or {}
    year = window.get("start_year")
    if (
        index is None
        or requests[0].window.kind != "latest"
        or not isinstance(year, int)
        or window.get("end_year") != year
    ):
        return []
    return [
        (found, selection, labels)
        for selection, latest_read, labels in _reads_of(result, requests=requests, index=index)
        if (
            found := index.missing_groups_at(
                selection=selection,
                latest_read=latest_read,
                year=year,
                include=requests[0].window.include,
            )
        )
        is not None
    ]


def year_members(
    result: LatestServedFacts,
    *,
    requests: Sequence[MaterialisationRequest],
    index: CoverageIndex | None,
) -> dict[str, object]:
    """The `recent_years`, `elected_year` and `fullest_year` of the `coverage` of the frame
    `result` has, as `index`, the one its run elected over, counts them over the observation groups
    `requests` read. They are the members that set the frame's one year beside the years
    around it, counted once at the mint and stored with the version. Empty when they are
    not stated.

    They are stated for a frame of one year whose requests ask for `latest` or for one
    named year, and whose statistical variables the index has under one pair of role names. The counts
    cover the observation groups each request's run read (`MaterialisationResult.read_series`): those of
    its `StatVar`'s selected facets, less the entities a conversion omitted.

    Under `latest` the statistical variables must have elected one year between them, the family's
    (`MaterialisationResult.latest_years`), and each must have served it or nothing, since
    the index's counts otherwise describe other rows than the frame's. A `StatVar` with no row
    in that year serves nothing, and the counts of `recent_years` include the observation groups it drops. A
    named year states the members a `latest` frame of the requests would: the family must
    elect one year over the observation groups read (`CoverageIndex.elected_family_year`), at or before
    the named year, which the index's build year must not precede. An earlier named year
    states nothing, and neither do statistical variables the index elects no year for, as those of a
    facet finer than a year.

    Under `latest`, `missing_year` counts the observation groups read that the frame's cross-section
    leaves out of the year it serves (`MaterialisationResult.latest_served`), each at its
    newest indexed year before that year (`dfo_data_tools.indexes.series_coverage.reads.latest.missing_year`), and is
    `None` when none is left out. A frame that served another year than it elected, or
    elected none, states it alone. A named year states none.

    `recent_years` is `CoverageIndex.headline`'s three calendar years, newest first, up to
    the index's build year, and `elected_year` the newest year a request's `StatVar` elected.
    `fullest_year` counts the year with the most observation groups out of the ten years ending at the newest
    of `recent_years`, the newest of them on a tie, and is `None` unless that year is
    earlier than the three and the frame's year has less than `ANCHOR_SHARE` of its count. When one
    of the three is the fullest, `elected_year` already names a year with at least that
    share.

    Every count leaves out the years the requests' window excludes unless it opts in to
    them (`RequestedWindow.include`), as the read's election does, so a `latest` frame's
    `elected_year` is the year it serves.

    Each `role_counts` is keyed by the role's graph name, the `label` of the role's entry in
    `coverage.dimensions`.
    """
    window = result.coverage.window or {}
    year = window.get("start_year")
    asked = requests[0].window
    include = asked.include
    latest = asked.kind == "latest"
    named = asked.kind == "range" and asked.start_year == asked.end_year and not asked.end_unstated
    if (
        index is None
        or not isinstance(year, int)
        or window.get("end_year") != year
        or not (latest or named)
    ):
        return {}
    reads = _reads_of(result, requests=requests, index=index)
    if len(reads) != 1:
        return {}
    selection, latest_read, labels = reads[0]
    variables, bound = selection.variables, selection.bound
    served, excluded = selection.served, selection.excluded
    elected: dict[str, int] = {}
    if latest:
        for variable, request in zip(variables, requests, strict=True):
            recorded = result.latest_years.get(request.stat_var)
            if recorded is None:
                return {}
            if recorded.fell_back or recorded.elected is None:
                # The read served another year than it elected, or elected none, so no
                # headline of an elected year counts it. The other observation groups are still available.
                missing = _missing_year(
                    index.missing_at(
                        selection=selection, latest_read=latest_read, year=year, include=include
                    )
                )
                return {"missing_year": missing} if missing is not None else {}
            elected[variable] = recorded.elected
        if len(set(elected.values())) > 1:
            return {}
    else:
        family = index.elected_family_year(selections=[selection], include=include)
        if (
            family is None
            or year < family
            or (index.build_year is not None and year > index.build_year)
        ):
            return {}
        elected = dict.fromkeys(variables, family)
    counted = functools.partial(
        index.headline,
        variables=variables,
        bound=bound,
        served=served,
        excluded=excluded,
        include=include,
    )
    headline = counted(elected=elected, latest_read=latest_read if latest else None)
    recent = headline.recent_years if headline is not None else ()
    held = next((entry for entry in recent if entry.year == year), None)
    if held is None:
        return {}

    def _entry(count: YearCount) -> YearCoverage:
        return YearCoverage(
            year=count.year,
            series=count.series,
            role_counts={
                label: count.role_counts[role]
                for role, label in labels.items()
                if label is not None and role in count.role_counts
            },
        )

    fullest: YearCount | None = None
    newest = recent[0].year
    holding = index.series_by_year(
        variables=variables,
        bound=bound,
        served=served,
        excluded=excluded,
        first_year=newest - _FULLEST_YEAR_SPAN + 1,
        last_year=newest,
        include=include,
    )
    fullest_year = max(holding, key=lambda year: (holding[year], year))
    if fullest_year < recent[-1].year and held.series < ANCHOR_SHARE * holding[fullest_year]:
        at_fullest = counted(first_year=fullest_year, last_year=fullest_year)
        fullest = at_fullest.recent_years[0] if at_fullest is not None else None
    return {
        "recent_years": [_entry(count) for count in recent],
        "elected_year": max(elected.values()),
        "fullest_year": _entry(fullest) if fullest is not None else None,
        "missing_year": _missing_year(None if headline is None else headline.missing)
        if latest
        else None,
    }


def _missing_year(found: MissingYear | None) -> MissingYearCoverage | None:
    """The `coverage.missing_year` of the observation groups a `latest` read left out of the year it
    serves (`dfo_data_tools.indexes.series_coverage.reads.latest.missing_year`). None when no observation group is missing it."""
    if found is None:
        return None
    return MissingYearCoverage(
        series=found.series, start_year=found.start_year, end_year=found.end_year
    )
