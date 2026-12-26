"""The functions that build a resolved analysis root from a rendering (`resolved_root`) and
report what it summed (`summed_count`, `root_reporters_summed`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, cast

from dfo_analysis_engine.run.calls import CarriedFacts
from dfo_analysis_engine.spec.frame_ref import FrameRef
from dfo_apis.datasets.admission import pricing
from dfo_apis.datasets.analysis.derived import root_rendering
from dfo_apis.datasets.analysis.roots.frame_refs import frame_ref_for, requests_kinds
from dfo_apis.datasets.analysis.roots.plans import FrameLayoutFile, logger
from dfo_apis.datasets.analysis.runner.requests import ResolvedRoot, RootPin, role_scope_of
from dfo_apis.datasets.frames.groupby import recorded_stat_var_bound
from dfo_apis.datasets.models.manifest import (
    ArtifactEntryModel,
    Manifest,
    MoveFactsModel,
    WarningModel,
)
from dfo_apis.datasets.serving.reads.move_facts_refill import refill_due
from dfo_apis.datasets.versions.manifests.description_facts import resolved_variables
from dfo_apis.datasets.wire.warnings import REPORTERS_SUMMED
from dfo_apis.stores.dataset_records.snapshot import StoredVersion
from dfo_apis.stores.dataset_records.trace_sources import provenance_refs_of, source_refs_of
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import CompositeDeclaration
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.materialise.output.profile import OutputProfile
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR


def log_rendered_anew(root: ResolvedRoot, rendered: ResolvedRoot) -> None:
    """Log one `datasets_analysis_root_rendered_anew` line: a root resolved from records
    rendered another frame than the one it was keyed on."""
    logger.warning(
        "analysis root rendered another frame spec_id=%s content_version=%s",
        root.dataset.spec_id,
        root.dataset.content_version,
        extra={
            JSON_FIELDS_ATTR: {
                "event": "datasets_analysis_root_rendered_anew",
                "spec_id": root.dataset.spec_id,
                "content_version": root.dataset.content_version,
                "keyed": root.frame.content_version,
                "rendered": rendered.frame.content_version,
            }
        },
    )


def summed_count(
    version: StoredVersion | None, *, rendered: int | None, contributors: int, adds: bool = True
) -> int:
    """How many statistical variables a groupby rendering summed into its version, whose record is
    `version`: the count a stored `stat_vars_summed` warning states (`rendered`), else
    `contributors`, the statistical variables with rows in the dataset version it renders that its
    `groupby.codes` selection keeps, the ones the renderer sums
    (`GroupbyCollapseRendering.contributing_member_count`). 0 under two. 0 too
    when the record indicates the frame summed nothing, as for a version with no base version or a
    derived one whose `frame_summed` is false, and when the groupby `adds` nothing, a re-key
    keeping each `StatVar` in a separate tuple (`groupby.adds_stat_vars`). A missing record or
    an unrecorded `frame_summed` is unknown and reads as summed."""
    if not adds or (
        version is not None
        and (version.base_content_version is None or version.frame_summed is False)
    ):
        return 0
    count = rendered if rendered is not None else contributors
    return count if count > 1 else 0


def trace_composite(index: CodeIndex, trace: Mapping[str, Any]) -> CompositeDeclaration | None:
    """The declared composite a version's `trace` names as its one provenance selection
    (`dfo_data_tools.materialise.run.composite`), else `None`."""
    refs = {
        facet.get("ref")
        for facet in trace.get("facets") or ()
        if isinstance(facet, Mapping) and facet.get("axis") == "provenance"
    }
    ref = refs.pop() if len(refs) == 1 else None
    return index.composite(ref) if isinstance(ref, str) else None


def listed_base(options: Mapping[str, Any], base: str) -> str | None:
    """The dataset version a root read with `options` names as its rendering's base: `base`,
    the version a groupby sums, for a sum of every `StatVar`, which keeps the dataset's periods
    and entities. A party-totals cut, and a sum whose groupby selects `codes`, can each leave a
    period or an entity out, so a rendering that cuts or selects names no base and is matched
    to no dataset version (conformance C121f)."""
    groupby = options.get("groupby")
    if groupby is None or options.get("without_party_totals") is True or groupby.get("codes"):
        return None
    return base


def with_summed(root: ResolvedRoot, count: int, named: Sequence[str]) -> ResolvedRoot:
    """`root` with the `count` statistical variables its groupby summed, `named` as far as its trace names
    them."""
    if not count:
        return root
    return replace(root, summed_count=count, stat_vars_summed=tuple(named))


def rendered_count(manifest: Manifest) -> int | None:
    """The count of statistical variables with rows the renderer summed into a groupby rendering, as the
    `stat_vars_summed` warning a version stored while collapses raised one includes, `None`
    when it includes none."""
    return next(
        (
            warning.contributing_member_count
            for warning in manifest.warnings
            if warning.code == _SUMMED_WARNING
        ),
        None,
    )


_SUMMED_WARNING = "stat_vars_summed"


def root_reporters_summed(warnings: Sequence[WarningModel]) -> bool:
    """Whether a root version's `warnings` have `reporters_summed`: its groupby sum added the
    rows of two or more reporting organisations of a dataset declaring
    `members_report_overlapping_accounts` (`groupby.ReporterCheck`). The code determines, so a
    warning stored under any wording of its message reads alike."""
    return any(warning.code == REPORTERS_SUMMED for warning in warnings)


def pinned_handle(root: ResolvedRoot, pin: RootPin | None) -> ResolvedRoot:
    """`root` with its file stamped with `pin`, where it reads the frame-layout file its pin
    names (`RootPlan.pin_linked`), so `LiveRootSource.read` fetches no other file under the
    pin."""
    if pin is None or not isinstance(root.source, FrameLayoutFile):
        return root
    return replace(root, source=replace(root.source, pin=pin.artifact_digest))


def carried_facts(facts: MoveFactsModel | None) -> CarriedFacts | None:
    """What a root's move facts `facts` state about its measure and periods, `None` when it
    has none."""
    if facts is None:
        return None
    return CarriedFacts(
        additive_across_entities=facts.additive_across_entities,
        dimensionless=facts.dimensionless,
        complete_through=facts.periods.complete_through,
    )


def resolved_root(
    *,
    spec_id: str,
    content_version: str,
    options: Mapping[str, Any],
    artifact: ArtifactEntryModel | None,
    rows: int,
    source: object,
    base_content_version: str | None = None,
    stamp: str | None = None,
    move_facts: MoveFactsModel | None = None,
    facts_unread: bool = False,
    groups: int | None = None,
    reporters_summed: bool = False,
    trace: Mapping[str, Any] | None = None,
    identity: Mapping[str, object] | None = None,
) -> ResolvedRoot:
    """The root read at `{spec_id, content_version}` with `options`, its frame named by
    `frame_ref_for` and `artifact`'s enrichment stamp, else `stamp` for a file not yet read
    (`LiveRootSource._deferred`), read through `source`, rendered from the dataset version
    `base_content_version`. It includes the move facts of `artifact`, else `move_facts`, the
    version's (`carried_facts`). Including none, its facts are unread when `artifact`'s link may
    yet be refilled (`refill_due`), else as `facts_unread` says of the links `move_facts` came
    from (`ResolvedRoot.facts_unread`). It bounds `groups` groups (`recorded_groups`). It
    includes `reporters_summed` when its version warns that its sum added the rows of several
    reporting organisations (`root_reporters_summed`), and its rows come from the datasets the
    version's `trace` names (`trace_datasets`), over the parties its `identity` covers
    (`role_scope_of`)."""
    carried = carried_facts(
        artifact.move_facts if artifact is not None and artifact.move_facts else move_facts
    )
    columns = tuple(options.get("columns") or ())
    if artifact is not None:
        stamp = artifact.enrichment_stamp
    frame = frame_ref_for(
        spec_id=spec_id,
        content_version=content_version,
        columns=columns,
        groupby=options.get("groupby"),
        without_party_totals=options.get("without_party_totals") is True,
        enrichment_stamp=stamp,
    )
    dataset = FrameRef(spec_id=spec_id, content_version=content_version)
    record: dict[str, Any] = {
        "schema_version": 1,
        "frame": frame.model_dump(),
        "dataset": dataset.model_dump(),
        "options": dict(options),
        "scope": {},
    }
    if stamp is not None and requests_kinds(columns):
        record["enrichment_stamp"] = stamp
    return ResolvedRoot(
        frame=frame,
        dataset=dataset,
        record=record,
        rendering=root_rendering(options),
        rows=rows,
        source=source,
        base_content_version=base_content_version,
        carried=carried,
        facts_unread=carried is None
        and (refill_due(artifact) if artifact is not None else facts_unread),
        groups=groups,
        reporters_summed=reporters_summed,
        datasets=None if trace is None else trace_datasets(trace),
        role_scope=None if identity is None else role_scope_of(identity),
    )


def recorded_groups(manifest: Manifest, *, profile: OutputProfile | None) -> int | None:
    """The most groups `manifest`'s version records (`pricing.recorded_groups`): its coverage
    dimensions and the statistical variables its frame has as its stored output `profile` and trace bound
    them (`groupby.recorded_stat_var_bound`), the trace's count only where the profile records
    every `StatVar` of the frame among them."""
    resolved = manifest.trace.get("resolved_stat_vars")
    return pricing.recorded_groups(
        ((dimension.label, dimension.count) for dimension in manifest.coverage.dimensions),
        stat_vars=recorded_stat_var_bound(
            profile, traced=lambda: len(resolved) if isinstance(resolved, list) else None
        ),
    )


def trace_datasets(trace: Mapping[str, Any]) -> tuple[str, ...]:
    """The datasets a version with `trace` reads rows from: the provenance refs its rows include
    (`trace_sources.provenance_refs_of`) and those of its components (`trace_sources.source_refs_of`),
    each once, in first-seen order."""
    facets = cast("Sequence[Mapping[str, object]]", trace.get("facets") or ())
    return tuple(dict.fromkeys((*provenance_refs_of(facets), *source_refs_of(trace))))


def reported_through(coverage: CoverageIndex, trace: Mapping[str, Any]) -> int | None:
    """The newest year the datasets of a version with `trace` report for the variables it holds,
    whatever years its window asked for (`CoverageIndex.reported_through`). `None` where the trace
    names no dataset or variable, or `coverage` lacks one of its variables."""
    return coverage.reported_through(
        variables=[ref for ref, count in resolved_variables(trace) if count != 0],
        provenances=trace_datasets(trace),
    )
