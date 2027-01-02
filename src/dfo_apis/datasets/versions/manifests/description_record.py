"""Build a version's `DescriptionRecord`, fixed when the version is made.

A builder states every field: a fact nothing recorded is `None` and a count of nothing is 0. Every
copied text passes through `bounded_text`, so a record never fails the mint whose transaction it is
inserted in.
"""

from __future__ import annotations

import datetime
from collections.abc import Callable, Mapping, Sequence
from typing import NamedTuple, cast

from pydantic import MISSING

from dfo_apis.datasets.versions.manifests.description_facts import (
    CHOOSE_SOURCE_OP,
    COMBINED,
    CONVERT_OP,
    MAX_SUMMED_NAMED,
    SUM_VARIABLES_OP,
    SUM_VARIABLES_POLICY,
    WARNING_DESTINATIONS,
    YEARS_DIMENSION,
    bare,
    bounded_text,
    resolved_variables,
    series_facts,
    variable_facts,
)
from dfo_apis.datasets.versions.manifests.description_steps import (
    coverage_rows,
    coverage_years,
    index_stamp,
    manifest_facts,
    method_status_build,
    mint_caveats,
    mint_steps,
    named_refs,
    next_step_id,
    origin_gaps,
    shared_deflation_basis,
    source_evidence,
    trace_index_stamp,
    with_labels,
)
from dfo_apis.datasets.wire.records.versions import VersionRecord
from dfo_apis.datasets.wire.warnings import REPORTERS_COMBINED, REPORTERS_SUMMED
from dfo_apis.stores.database.version_facts import FrameLineage, ManifestFacts
from dfo_apis.stores.dataset_records.snapshot import StoredVersion
from dfo_data_tools.description.records.facts import (
    Builds,
    CaveatFact,
    DescriptionRecord,
    Evidence,
    RoleCount,
    SeriesFacts,
    StatusCounts,
    lowest_schema_version,
)
from dfo_data_tools.description.records.steps import (
    Step,
    StepRef,
    Summed,
)
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.materialise.frames.statistics import (
    SeriesFigures,
)


def mint_record(
    version: VersionRecord, *, figures: SeriesFigures, code_index: CodeIndex, title: str | None
) -> DescriptionRecord:
    """The record of a minted `spec_` version. Where the version was already recorded, pass its
    stored facts, so that the record cites and dates as the stored row.

    Raises:
        ValueError: `version` has a published frame's lineage.
    """
    facts = manifest_facts(version)
    trace = facts.trace
    variables = variable_facts(
        definition=facts.definition,
        trace=trace,
        code_index=code_index,
        roles=figures.entities_by_role,
    )
    series = series_facts(
        figures,
        rows=coverage_rows(facts.coverage),
        periods=coverage_years(facts.coverage) if figures.grain == "year" else None,
    )
    steps = mint_steps(
        trace=trace, definition=facts.definition, deflation_basis=shared_deflation_basis(series)
    )
    caveats = mint_caveats(facts, steps)
    return DescriptionRecord(
        id=version.subject_id,
        content_version=version.content_version,
        schema_version=lowest_schema_version(
            variables=variables, series=series, steps=steps, caveats=caveats
        ),
        basis="mint",
        index_stamp=index_stamp(code_index) if variables.dimensions is not None else None,
        variables=variables,
        computed=None,
        series=series,
        steps=steps,
        caveats=caveats,
        evidence=Evidence(
            prepared=facts.prepared_at.date(),
            title=bounded_text(title),
            sources=source_evidence(facts.citation),
            source_release=None,
            labels=[],
            membership=None,
            builds=Builds(
                origin_catalogue=bounded_text(trace.get("origin_catalogue_build_id")),
                code_index=trace_index_stamp(trace),
                coverage=bounded_text(facts.series_coverage_stamp),
                method_status=method_status_build(),
            ),
        ),
        late_fields=[],
    )


def summed_refs(trace: Mapping[str, object]) -> list[str]:
    return [ref for ref, count in resolved_variables(trace) if count]


class BackfilledRecord(NamedTuple):
    record: DescriptionRecord
    unstated_warnings: list[str]


def backfill_record(
    version: StoredVersion,
    *,
    statistics: SeriesFigures | None,
    code_index: CodeIndex,
    backfilled_at: datetime.datetime,
) -> BackfilledRecord:
    """The record of a `spec_` version that stores none, through today's code index. A fact that
    cannot be stated is left out and listed.

    Raises:
        ValueError: a published frame's lineage, or no observation-group count in the facts and
            no `statistics`.
    """
    facts = version.facts
    if isinstance(facts, FrameLineage):
        raise ValueError(f"{version.subject_id} has a published frame's lineage")
    record, unstated = _backfilled_dataset_record(
        version, facts, statistics=statistics, code_index=code_index
    )
    labels = {ref: row.label for ref in named_refs(record) if (row := code_index.code_by_dcid(ref))}
    return BackfilledRecord(with_labels(record, labels, read=backfilled_at.date()), unstated)


def _backfilled_dataset_record(
    version: StoredVersion,
    facts: ManifestFacts,
    *,
    statistics: SeriesFigures | None,
    code_index: CodeIndex,
) -> tuple[DescriptionRecord, list[str]]:
    trace = facts.trace
    variables = variable_facts(
        definition=facts.definition,
        trace=trace,
        code_index=code_index,
        roles=None if statistics is None else statistics.entities_by_role,
    )
    series = _stored_series_facts(facts, statistics)
    steps, caveats, unstated = stored_warning_facts(
        facts,
        steps=mint_steps(
            trace=trace,
            definition=facts.definition,
            deflation_basis=shared_deflation_basis(series),
        ),
    )
    record = DescriptionRecord(
        id=version.subject_id,
        content_version=version.content_version,
        schema_version=lowest_schema_version(
            variables=variables, series=series, steps=steps or (), caveats=caveats
        ),
        basis="backfill",
        index_stamp=index_stamp(code_index) if variables.dimensions is not None else None,
        variables=variables,
        computed=None,
        series=series,
        steps=steps,
        caveats=caveats,
        evidence=Evidence(
            prepared=facts.prepared_at.date(),
            title=None,
            sources=source_evidence(facts.citation),
            source_release=None,
            labels=[],
            membership=None,
            builds=Builds(
                origin_catalogue=bounded_text(trace.get("origin_catalogue_build_id")),
                code_index=trace_index_stamp(trace),
                coverage=bounded_text(facts.series_coverage_stamp),
                method_status=None if statistics is None else method_status_build(),
            ),
        ),
        late_fields=[],
    )
    return record, unstated


_UNKNOWN_SERIES = SeriesFacts(
    series=None,
    rows=None,
    periods=None,
    span=None,
    grain=None,
    latest_period=None,
    series_reaching_latest=None,
    entities_by_role=None,
    by_source_unit=None,
    status=StatusCounts(estimated=None, provisional=None),
)


def _stored_series_facts(facts: ManifestFacts, statistics: SeriesFigures | None) -> SeriesFacts:
    series = facts.series_count
    if series is None and statistics is not None:
        series = statistics.series
    if series is None:
        raise ValueError("the stored facts state no series count and no statistics are held")
    grain = None if statistics is None else statistics.grain
    roles = [
        RoleCount(role=cast(str, dimension["label"]), entities=cast(int, dimension["count"]))
        for dimension in cast(
            "Sequence[Mapping[str, object]]", facts.coverage.get("dimensions", ())
        )
        if dimension.get("label") != YEARS_DIMENSION
    ]
    if statistics is None:
        return _UNKNOWN_SERIES.model_copy(
            update={
                "series": series,
                "rows": coverage_rows(facts.coverage),
                "entities_by_role": roles,
            }
        )
    figured = series_facts(
        statistics,
        rows=coverage_rows(facts.coverage),
        periods=coverage_years(facts.coverage) if grain == "year" else None,
    )
    return figured.model_copy(update={"series": series, "entities_by_role": roles})


# Stored warnings


def stored_warning_facts(
    facts: ManifestFacts, *, steps: Sequence[Step]
) -> tuple[list[Step] | None, list[CaveatFact], list[str]]:
    """The steps and caveats of stored warning codes, added to the trace's steps, and the codes
    whose fact cannot be stated. Step codes are read first, as caveats point at their steps. A
    step that cannot be stated makes the steps incomplete, so they are `None`.
    """
    steps = list(steps)
    caveats = mint_caveats(facts, steps)
    unstated: list[str] = []
    steps_incomplete = False
    for warning in sorted(facts.warnings, key=_caveat_route):
        code = warning.get("code")
        route = WARNING_DESTINATIONS.get(code) if isinstance(code, str) else None
        if route is None or route.destination not in ("step", "caveat"):
            continue
        try:
            _STORED_WARNING_TRANSLATIONS[cast(str, code)](warning, facts, steps, caveats)
        except _Unstated:
            unstated.append(cast(str, code))
            steps_incomplete |= route.destination == "step"
    if steps_incomplete:
        return None, [caveat for caveat in caveats if caveat.step is None], unstated
    return steps, caveats, unstated


def _caveat_route(warning: Mapping[str, object]) -> bool:
    code = warning.get("code")
    route = WARNING_DESTINATIONS.get(code) if isinstance(code, str) else None
    return route is None or route.destination != "step"


class _Unstated(Exception):
    """A stored warning's fact cannot be stated."""


type _Translation = Callable[
    [Mapping[str, object], ManifestFacts, list[Step], list[CaveatFact]], None
]


def _summed_step(
    warning: Mapping[str, object], facts: ManifestFacts, steps: list[Step], _: list[CaveatFact]
) -> None:
    if any(step.op == SUM_VARIABLES_OP for step in steps):
        return
    summed = summed_refs(facts.trace)
    count = warning.get("contributing_member_count")
    steps.append(
        Step(
            id=next_step_id(steps),
            op=SUM_VARIABLES_OP,
            policy=SUM_VARIABLES_POLICY,
            summed=Summed(
                count=count if isinstance(count, int) else len(summed),
                variables=[StepRef(ref=ref) for ref in summed[:MAX_SUMMED_NAMED]],
            ),
        )
    )


def _chosen_step(
    _warning: Mapping[str, object], _facts: ManifestFacts, steps: list[Step], _: list[CaveatFact]
) -> None:
    if not any(step.op == CHOOSE_SOURCE_OP for step in steps):
        raise _Unstated


def _conversion_gap(
    _warning: Mapping[str, object], _facts: ManifestFacts, steps: list[Step], _: list[CaveatFact]
) -> None:
    if not any(step.op == CONVERT_OP for step in steps):
        raise _Unstated


def _projected_caveat(
    _warning: Mapping[str, object],
    _facts: ManifestFacts,
    steps: list[Step],
    caveats: list[CaveatFact],
) -> None:
    conversions = [step.id for step in steps if step.op == CONVERT_OP]
    if not conversions:
        raise _Unstated
    estimated = {caveat.step for caveat in caveats if caveat.kind == "estimated"}
    caveats.extend(
        CaveatFact(kind="estimated", step=step_id)
        for step_id in conversions
        if step_id not in estimated
    )


def _withheld_caveat(
    warning: Mapping[str, object],
    facts: ManifestFacts,
    _steps: list[Step],
    caveats: list[CaveatFact],
) -> None:
    if any(gap.get("code") == "withheld_by_registry" for gap in origin_gaps(facts)):
        return
    series, _count = _counted_refs(warning, "withheld_members")
    entities, count = _counted_refs(warning, "unserved_entities")
    caveats.append(CaveatFact(kind="coverage_gap", series=series, entities=entities, count=count))


def _un_unread_caveat(
    warning: Mapping[str, object],
    facts: ManifestFacts,
    _steps: list[Step],
    caveats: list[CaveatFact],
) -> None:
    if any(gap.get("code") == "un_system_unavailable" for gap in origin_gaps(facts)):
        return
    entities, count = _counted_refs(warning, "unserved_entities")
    caveats.append(CaveatFact(kind="coverage_gap", entities=entities, count=count))


def _reporters_caveat(
    _warning: Mapping[str, object],
    _facts: ManifestFacts,
    steps: list[Step],
    caveats: list[CaveatFact],
) -> None:
    summed = [index for index, step in enumerate(steps) if step.op == SUM_VARIABLES_OP]
    if not summed:
        raise _Unstated
    step = steps[summed[-1]].model_copy(update={"reporters_summed": True})
    steps[summed[-1]] = step
    caveat = CaveatFact(kind="reporters_summed", step=step.id)
    if caveat not in caveats:
        caveats.append(caveat)


def served_record(
    record: DescriptionRecord, *, warnings: Sequence[Mapping[str, object]]
) -> DescriptionRecord:
    """`record` with the reporter verdict that the served `warnings` give, so that the description
    and the manifest agree whoever wrote the record. Unknown caveats stay unknown.
    """
    summed = any(warning.get("code") == REPORTERS_SUMMED for warning in warnings)
    combined = [] if summed else _combined_caveats(warnings)
    steps = [
        step.model_copy(
            update={
                "reporters_combined": MISSING,
                **({} if summed else {"reporters_summed": MISSING}),
            }
        )
        if step.reporters_combined is not MISSING
        or (not summed and step.reporters_summed is not MISSING)
        else step
        for step in record.steps or ()
    ]
    stated: list[CaveatFact] = []
    if summed:
        flagged = [
            index for index, step in enumerate(steps) if step.reporters_summed is not MISSING
        ]
        if not flagged:
            if record.computed is None:
                flagged = [i for i, step in enumerate(steps) if step.op == SUM_VARIABLES_OP][-1:]
            elif steps:
                flagged = [len(steps) - 1]
            for index in flagged:
                steps[index] = steps[index].model_copy(update={"reporters_summed": True})
        stated = (
            [CaveatFact(kind="reporters_summed", step=steps[index].id) for index in flagged]
            if flagged
            else [c for c in record.caveats or () if c.kind == "reporters_summed"]
        )
    if combined:
        stated = combined
        if record.computed is not None and steps:
            steps[-1] = steps[-1].model_copy(update={"reporters_combined": combined[0].count})
    caveats = None if record.caveats is None else _in_stored_places(record.caveats, stated)
    served_steps = steps if record.steps is not None else None
    if caveats == record.caveats and served_steps == record.steps:
        return record
    version = lowest_schema_version(
        variables=record.variables,
        series=record.series,
        steps=served_steps or [],
        caveats=caveats or [],
    )
    return record.model_copy(
        update={
            "caveats": caveats,
            "steps": served_steps,
            "schema_version": max(record.schema_version, version),
        }
    )


def _in_stored_places(
    stored: Sequence[CaveatFact], stated: Sequence[CaveatFact]
) -> list[CaveatFact]:
    pending = iter(stated)
    served: list[CaveatFact] = []
    for caveat in stored:
        if caveat.kind not in (COMBINED, "reporters_summed"):
            served.append(caveat)
        elif (replacement := next(pending, None)) is not None:
            served.append(replacement)
    served.extend(pending)
    return served


def _combined_caveat(
    _warning: Mapping[str, object],
    _facts: ManifestFacts,
    _steps: list[Step],
    _caveats: list[CaveatFact],
) -> None:
    """States nothing, as a read states this caveat from the stored warnings (`served_record`)."""


def _combined_caveats(warnings: Sequence[Mapping[str, object]]) -> list[CaveatFact]:
    """A warning without a count of two or more gives no caveat."""
    for warning in warnings:
        count = warning.get("reporting_organisation_count")
        if warning.get("code") == REPORTERS_COMBINED and isinstance(count, int) and count >= 2:
            return [CaveatFact(kind=COMBINED, count=count)]
    return []


def _counted_refs(warning: Mapping[str, object], field: str) -> tuple[list[str], int | None]:
    """Raises:
    _Unstated: the warning has no such field.
    """
    counted = cast("Mapping[str, object] | None", warning.get(field))
    if not counted or not counted.get("refs"):
        raise _Unstated
    refs = [bare(ref) for ref in cast("Sequence[str]", counted["refs"])]
    total = cast(int, counted["count"])
    return refs, total if total > len(refs) else None


_STORED_WARNING_TRANSLATIONS: Mapping[str, _Translation] = {
    "stat_vars_summed": _summed_step,
    "facet_default_selected": _chosen_step,
    "currency_unmapped_omitted": _conversion_gap,
    "deflator_missing_omitted": _conversion_gap,
    "deflator_projected": _projected_caveat,
    "withheld_by_registry": _withheld_caveat,
    "un_system_unavailable": _un_unread_caveat,
    "reporters_summed": _reporters_caveat,
    "reporters_combined": _combined_caveat,
}

# Variable facts


# Observation-group facts


# Steps and caveats at mint


# Computed facts


# Evidence
