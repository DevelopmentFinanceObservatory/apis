"""Builds a resolved analysis root from a rendering and reports what it summed."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any

from dfo_analysis_engine.run.calls import CarriedFacts
from dfo_analysis_engine.spec.frame_ref import FrameRef
from dfo_apis.datasets.admission import pricing
from dfo_apis.datasets.analysis.derived import root_rendering
from dfo_apis.datasets.analysis.roots.frame_refs import frame_ref_for, requests_kinds
from dfo_apis.datasets.analysis.roots.plans import FrameLayoutFile
from dfo_apis.datasets.analysis.runner.requests import ResolvedRoot, RootPin, role_scope_of
from dfo_apis.datasets.frames.groupby import recorded_stat_var_bound
from dfo_apis.datasets.models.manifest import (
    ArtifactEntryModel,
    Manifest,
    MoveFactsModel,
    WarningModel,
)
from dfo_apis.datasets.versions.manifests.description_facts import resolved_variables
from dfo_apis.datasets.wire.warnings import REPORTERS_SUMMED
from dfo_apis.stores.dataset_records.snapshot import StoredVersion
from dfo_apis.stores.dataset_records.trace_sources import trace_datasets
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import CompositeDeclaration
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.materialise.output.profile import OutputProfile


def summed_count(
    version: StoredVersion | None, *, rendered: int | None, contributors: int, adds: bool = True
) -> int:
    """How many statistical variables a groupby rendering summed, 0 when under two or nothing was
    added. A missing record or an unrecorded `frame_summed` reads as summed.
    """
    if not adds or (
        version is not None
        and (version.base_content_version is None or version.frame_summed is False)
    ):
        return 0
    count = rendered if rendered is not None else contributors
    return count if count > 1 else 0


def trace_composite(index: CodeIndex, trace: Mapping[str, Any]) -> CompositeDeclaration | None:
    refs = {
        facet.get("ref")
        for facet in trace.get("facets") or ()
        if isinstance(facet, Mapping) and facet.get("axis") == "provenance"
    }
    ref = refs.pop() if len(refs) == 1 else None
    return index.composite(ref) if isinstance(ref, str) else None


def listed_base(options: Mapping[str, Any], base: str) -> str | None:
    """The dataset version a rendering may name as its base. A cut, or a sum selecting `codes`, can
    drop a period or entity, so it names none and matches no dataset version.
    """
    groupby = options.get("groupby")
    if groupby is None or options.get("without_party_totals") is True or groupby.get("codes"):
        return None
    return base


def with_summed(root: ResolvedRoot, count: int, named: Sequence[str]) -> ResolvedRoot:
    if not count:
        return root
    return replace(root, summed_count=count, stat_vars_summed=tuple(named))


def rendered_count(manifest: Manifest) -> int | None:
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
    """Read from the warning code, so the message wording does not matter."""
    return any(warning.code == REPORTERS_SUMMED for warning in warnings)


def pinned_handle(root: ResolvedRoot, pin: RootPin | None) -> ResolvedRoot:
    """Stamps the pin on the file handle, so `read` fetches no other file under it."""
    if pin is None or not isinstance(root.source, FrameLayoutFile):
        return root
    return replace(root, source=replace(root.source, pin=pin.artifact_digest))


def carried_facts(facts: MoveFactsModel | None) -> CarriedFacts | None:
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
    move_facts: MoveFactsModel | None = None,
    groups: int | None = None,
    reporters_summed: bool = False,
    trace: Mapping[str, Any] | None = None,
    identity: Mapping[str, object] | None = None,
) -> ResolvedRoot:
    carried = carried_facts(
        artifact.move_facts if artifact is not None and artifact.move_facts else move_facts
    )
    columns = tuple(options.get("columns") or ())
    stamp = artifact.enrichment_stamp if artifact is not None else None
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
        groups=groups,
        reporters_summed=reporters_summed,
        datasets=None if trace is None else trace_datasets(trace),
        role_scope=None if identity is None else role_scope_of(identity),
    )


def recorded_groups(manifest: Manifest, *, profile: OutputProfile | None) -> int | None:
    """The most groups the version records. The trace's `StatVar` count bounds them only where the
    profile records every `StatVar` of the frame among them.
    """
    resolved = manifest.trace.get("resolved_stat_vars")
    return pricing.recorded_groups(
        ((dimension.label, dimension.count) for dimension in manifest.coverage.dimensions),
        stat_vars=recorded_stat_var_bound(
            profile, traced=lambda: len(resolved) if isinstance(resolved, list) else None
        ),
    )


def reported_through(
    coverage: CoverageIndex,
    trace: Mapping[str, Any],
    *,
    of: Callable[[Sequence[str]], Sequence[str]] = tuple,
) -> int | None:
    """The newest year the trace's datasets report for the variables read, whatever window was asked
    for, or `None` where coverage cannot say.
    """
    return coverage.reported_through(
        variables=of([ref for ref, count in resolved_variables(trace) if count != 0]),
        provenances=trace_datasets(trace),
    )
