"""Analysis runs stored as version 1 stored them, for tests of what this build reads of them.

`run_analysis` computes a request through the live functions and stores its frame, version row,
description record and recipe. `store_frame`, `store_recipe` and `store_run_warnings` each write
one of those rows for a frame, recipe body or warnings that a test states.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any, Protocol

from dfo_frame_grammar import Frame, frame_sha256

from dfo_analysis_engine.run.evaluate import Evaluation
from dfo_apis.datasets.analysis.recipes.forms import RECIPE_SCHEMA_VERSION, recipe_hashes
from dfo_apis.datasets.analysis.recipes.store import RunWarnings, warnings_digest
from dfo_apis.datasets.analysis.runner.computing import (
    DEFAULT_BOUNDS,
    Computed,
    Permit,
    compute_analysis,
)
from dfo_apis.datasets.analysis.runner.planning import described_steps, recipe_body
from dfo_apis.datasets.analysis.runner.requests import (
    AnalysisBounds,
    AnalysisRequest,
    ResolvedRoot,
    RootSource,
)
from dfo_apis.datasets.render.render_and_store import (
    render_and_store,
    render_and_store_canonical_frame,
)
from dfo_apis.datasets.render.renditions import FRAME_FILE_OPTIONS
from dfo_apis.datasets.versions.manifests.description_facts import (
    period_count,
    series_facts,
    series_figures,
)
from dfo_apis.datasets.versions.manifests.description_steps import (
    computed_inputs,
    method_status_build,
    step_caveats,
    with_labels,
)
from dfo_apis.datasets.versions.storage.version_store import LiveVersionRecordWriter
from dfo_apis.datasets.wire.records.versions import (
    ArtifactRecord,
    LateFields,
    VersionRecord,
    link_digest,
)
from dfo_apis.stores.artifacts.store import ArtifactStore
from dfo_apis.stores.database.store import DatasetStore
from dfo_apis.stores.dataset_records.snapshot import FrameLineage
from dfo_data_tools.description.records.facts import (
    Builds,
    ComputedFacts,
    DescriptionRecord,
    Evidence,
    InputVersion,
    lowest_schema_version,
)
from dfo_data_tools.description.records.steps import Step
from dfo_data_tools.materialise.output.formats import frame_entity_columns
from dfo_data_tools.materialise.vocabulary.continued_series import continued_series_of_entries
from tests.apis.datasets._render_inputs import SITE

_RECORDED_AT = datetime(2026, 10, 4, 9, 0, tzinfo=UTC)


class RunStores(Protocol):
    """Where a run is stored, at the instant `now`."""

    store: Any
    artifact_store: Any
    now: datetime


@dataclass(frozen=True, kw_only=True)
class V1Run:
    """A run as it was stored: its evaluation and roots, and the names of its frame, its frame
    file and its recipe."""

    evaluation: Evaluation
    roots: tuple[ResolvedRoot, ...]
    frame_content_version: str
    output_digest: str
    artifact_digest: str
    recipe: Mapping[str, str]

    @property
    def names(self) -> tuple[object, ...]:
        """What names the stored frame, equal for two runs of one computation."""
        ref = self.evaluation.ref
        return (ref, self.output_digest, self.artifact_digest, dict(self.recipe))


def run_analysis(
    request: AnalysisRequest,
    *,
    source: RootSource,
    stores: RunStores,
    bounds: AnalysisBounds = DEFAULT_BOUNDS,
    permit: Permit = nullcontext,
) -> V1Run:
    """Compute `request`'s tree and store it in `stores`."""
    computed = compute_analysis(request, source=source, bounds=bounds, permit=permit)
    evaluation = computed.evaluation
    pair = evaluation.ref.model_dump()
    artifact_digest = store_frame(
        evaluation.frame,
        **pair,
        inputs=list(dict.fromkeys(root.dataset.content_version for root in computed.roots)),
        steps=described_steps(evaluation, computed.roots),
        artifact_store=stores.artifact_store,
        store=stores.store,
        recorded_at=stores.now,
    )
    recipe = run_recipe(computed)
    store_recipe(stores.store, recipe, **pair, recorded_at=stores.now)
    return V1Run(
        evaluation=evaluation,
        roots=computed.roots,
        frame_content_version=evaluation.shape.frame_content_version,
        output_digest=computed.output_digest,
        artifact_digest=artifact_digest,
        recipe={name: recipe[name] for name in ("normal_form_hash", "replay_key")},
    )


def run_recipe(computed: Computed) -> dict[str, Any]:
    """The recipe body version 1 stored for `computed`."""
    evaluation = computed.evaluation
    body = recipe_body(evaluation, computed.roots)
    normal_form_hash, replay_key = recipe_hashes(body)
    periods = evaluation.resolved_periods
    return {
        "schema_version": RECIPE_SCHEMA_VERSION,
        "normal_form_hash": normal_form_hash,
        "replay_key": replay_key,
        **body,
        "anchor": None if periods is None else periods.as_json(),
    }


@dataclass(frozen=True)
class _Described:
    """Writes `record` as the description of the version it is handed to."""

    record: DescriptionRecord

    def describe(
        self, version: VersionRecord, *, base: DescriptionRecord | None
    ) -> DescriptionRecord:
        return self.record

    def settle(self, stored: DescriptionRecord, *, version: VersionRecord) -> LateFields | None:
        return None


def store_frame(
    frame: Frame,
    *,
    spec_id: str,
    content_version: str,
    inputs: Sequence[str],
    artifact_store: ArtifactStore,
    store: DatasetStore,
    steps: Sequence[Step] | None = None,
    continuations: Sequence[Mapping[str, object]] = (),
    recorded_at: datetime = _RECORDED_AT,
) -> str:
    """Store `frame` as the canonical frame and frame file of the pair, computed from the
    versions `inputs`, with its version row and description record, and return the digest of
    its frame file."""
    canonical = render_and_store_canonical_frame(
        frame_chunks=(frame,),
        subject_id=spec_id,
        content_version=content_version,
        artifact_store=artifact_store,
    )
    file = render_and_store(
        frame_chunks=lambda: iter((frame,)),
        options=FRAME_FILE_OPTIONS,
        spec={"spec_id": spec_id},
        provenance_refs=[],
        citations={},
        content_version=content_version,
        site=SITE,
        artifact_store=artifact_store,
        entity_columns=frame_entity_columns(frame.columns),
        enrichment=None,
        pivot_max_output_cells=0,
        groupby_fold_max_rows=0,
        resolved_stat_var_refs=(),
        facts_stamp=None,
    ).artifact
    record = computed_description(
        frame,
        spec_id=spec_id,
        content_version=content_version,
        inputs=inputs,
        steps=steps,
        continuations=continuations,
        prepared=recorded_at.date(),
    )
    LiveVersionRecordWriter(store=store, now=lambda: recorded_at).record_version(
        VersionRecord(
            subject_id=spec_id,
            subject_kind="spec",
            content_version=content_version,
            schema_version=1,
            facts=FrameLineage(
                input_content_versions=list(inputs), continuations=list(continuations)
            ),
            artifacts=(
                canonical,
                ArtifactRecord(
                    artifact_digest=file.artifact_digest,
                    rendering=file.rendering,
                    media_type=file.media_type,
                    enrichment_digest=link_digest(file.rendering, stamp=file.enrichment_stamp),
                ),
            ),
            frame_sha256=frame_sha256(frame),
            describer=_Described(record),
        )
    )
    return file.artifact_digest


def computed_description(
    frame: Frame,
    *,
    spec_id: str,
    content_version: str,
    inputs: Sequence[str],
    steps: Sequence[Step] | None,
    continuations: Sequence[Mapping[str, object]] = (),
    prepared: date = date(2026, 10, 4),
) -> DescriptionRecord:
    """The description record version 1 wrote for a computed frame. Without `steps` its inputs
    have no id and its caveats and labels are unknown."""
    series = series_facts(
        series_figures(frame, continuing=continued_series_of_entries(continuations)),
        rows=frame.num_rows,
        periods=period_count(frame.table),
    )
    caveats = None if steps is None else step_caveats(steps)
    record = DescriptionRecord(
        id=spec_id,
        content_version=content_version,
        schema_version=lowest_schema_version(
            variables=None, series=series, steps=steps or (), caveats=caveats
        ),
        basis="publish",
        index_stamp=None,
        variables=None,
        computed=ComputedFacts(
            inputs=[InputVersion(id=None, content_version=version) for version in inputs]
            if steps is None
            else computed_inputs(steps),
            composed=None,
        ),
        series=series,
        steps=None if steps is None else list(steps),
        caveats=caveats,
        evidence=Evidence(
            prepared=prepared,
            title=None,
            sources=[],
            source_release=None,
            labels=None if steps is None else [],
            membership=None,
            builds=Builds(
                origin_catalogue=None,
                code_index=None,
                coverage=None,
                method_status=method_status_build(),
            ),
        ),
        late_fields=[],
    )
    return with_labels(record, {}, read=prepared)


def store_recipe(
    store: DatasetStore,
    recipe: Mapping[str, Any],
    *,
    spec_id: str,
    content_version: str,
    recorded_at: datetime = _RECORDED_AT,
) -> None:
    """Hold `recipe` as the pair's recipe, under the hashes it states, unless it has one. Another
    pair's row at its replay key is retired, since one live row holds a key."""
    with store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.frame_recipe SET superseded_at = %s WHERE replay_key = %s "
            "AND superseded_at IS NULL AND NOT (subject_id = %s AND content_version = %s)",
            (recorded_at, recipe["replay_key"], spec_id, content_version),
        )
        tx.execute(
            "INSERT INTO datasets.frame_recipe (subject_id, content_version, normal_form_hash, "
            "replay_key, recipe, recorded_at, superseded_at) VALUES (%s, %s, %s, %s, %s, %s, %s) "
            "ON CONFLICT (subject_id, content_version) DO NOTHING",
            (
                spec_id,
                content_version,
                recipe["normal_form_hash"],
                recipe["replay_key"],
                dict(recipe),
                recorded_at,
                None,
            ),
        )


def store_run_warnings(
    store: DatasetStore,
    warnings: RunWarnings,
    *,
    spec_id: str,
    content_version: str,
    recorded_at: datetime = _RECORDED_AT,
) -> None:
    """Hold `warnings` as what a run under their overlap policy raised of the pair's frame, the
    count of reporting organisations in its own column."""
    stated = [dict(warning) for warning in warnings.warnings]
    counts = [warning.pop("reporting_organisation_count", None) for warning in stated]
    count = next((count for count in counts if count is not None), None)
    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.frame_run_warning "
            "(subject_id, content_version, policy_key, overlapping_reporters, summed_reporters, "
            "warnings, reporting_organisation_count, reporting_organisation_count_of, "
            "recorded_at) "
            "VALUES (%s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb, %s, %s, %s)",
            (
                spec_id,
                content_version,
                warnings.policy_key,
                json.dumps(sorted(warnings.overlapping_reporters)),
                json.dumps(sorted(sorted(each) for each in warnings.summed_reporters)),
                json.dumps(stated),
                count,
                None if count is None else warnings_digest(stated),
                recorded_at,
            ),
        )
