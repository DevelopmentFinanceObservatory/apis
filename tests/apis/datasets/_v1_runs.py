"""Definition mints and analysis runs stored as version 1 stored them, for tests of what this
build reads of them.

`mint_version` builds and describes a definition through the live functions and stores its frame,
version row and description record.
`run_analysis` computes a tree through the live functions and stores its frame, version row,
description record and recipe. `store_frame`, `store_recipe` and `store_run_warnings` each write
one of those rows for a frame, recipe body or warnings that a test states.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime
from typing import Any, Protocol

import pyarrow as pa
from dfo_frame_grammar import Frame, frame_sha256

from dfo_analysis_engine.kernel.columnar import named_reporters
from dfo_analysis_engine.run.evaluate import Evaluation
from dfo_apis.datasets.analysis.recipes.forms import (
    RECIPE_SCHEMA_VERSION,
    canonical_recipe,
    recipe_hashes,
)
from dfo_apis.datasets.analysis.recipes.store import RunWarnings, warnings_digest
from dfo_apis.datasets.analysis.runner.computing import (
    Computed,
)
from dfo_apis.datasets.analysis.runner.planning import described_steps
from dfo_apis.datasets.analysis.runner.requests import (
    ResolvedRoot,
    RootSource,
)
from dfo_apis.datasets.models.manifest import Manifest
from dfo_apis.datasets.render.collapse import reporter_warnings
from dfo_apis.datasets.render.render_and_store import (
    render_and_store,
    render_and_store_canonical_frame,
)
from dfo_apis.datasets.render.renditions import FRAME_FILE_OPTIONS
from dfo_apis.datasets.render.reporter_counts import overlap_policy_key, overlapping_reporters
from dfo_apis.datasets.serving.builds.facts import Described, describe_build
from dfo_apis.datasets.serving.reads.definition_deps import DefinitionDeps, serve_deps
from dfo_apis.datasets.serving.reads.serve import MaterialisedDefinition, materialise_definition
from dfo_apis.datasets.serving.reads.served_definition import rehydrate_stored
from dfo_apis.datasets.versions.manifests.coverage import year_members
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
from dfo_apis.datasets.versions.manifests.manifest import version_document
from dfo_apis.datasets.wire.records.versions import (
    ArtifactRecord,
)
from dfo_apis.stores.artifacts.store import ArtifactStore
from dfo_apis.stores.database.store import DatasetStore
from dfo_apis.stores.database.version_facts import FrameLineage
from dfo_apis.stores.dataset_records.snapshot import StoredVersion
from dfo_apis.stores.specs.identity import recompute_identity
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.description.records.facts import (
    Builds,
    ComputedFacts,
    DescriptionRecord,
    Evidence,
    InputVersion,
    lowest_schema_version,
)
from dfo_data_tools.description.records.steps import Step
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.statvar_members.cache import MemberEnumerator
from dfo_data_tools.materialise.output.formats import frame_entity_columns
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.materialise.run.request import MaterialisationRequest
from dfo_data_tools.materialise.vocabulary.codes import MaterialisationWarning
from dfo_data_tools.materialise.vocabulary.continued_series import continued_series_of_entries
from dfo_data_tools.platform.vocabulary.columns import REPORTING_ORGANISATION_COLUMN
from tests.apis.datasets._release_doubles import bound_index
from tests.apis.datasets._render_inputs import SITE
from tests.apis.datasets._step_plans import computed as compute
from tests.apis.datasets._v1_rows import V1Version, link_digest, store_version

_RECORDED_AT = datetime(2026, 10, 4, 9, 0, tzinfo=UTC)


class RunStores(Protocol):
    """Where a run is stored, at the instant `now`."""

    store: Any
    artifact_store: Any
    now: datetime


def stored_definition(identity: Mapping[str, object]) -> StoredDefinition:
    """The registry's row of `identity`."""
    recomputed = recompute_identity(identity)
    return StoredDefinition(
        spec_id=recomputed.spec_id,
        schema_version=1,
        identity=recomputed.identity,
        identity_bytes=recomputed.identity_bytes,
        identity_digest=recomputed.identity_digest,
    )


def definition_deps(
    *, graph: Any, sdmx: SdmxClient, artifact_store: Any, coverage: Any, **fields: Any
) -> DefinitionDeps:
    """`DefinitionDeps` over the doubles given, with the shared code index and no stores of
    definitions, which `mint_version` does not read."""
    defaults: dict[str, Any] = {
        "registry": None,
        "spec_reader": None,
        "materialiser_build": "test-build",
        "capability_version": "dset_test",
        "ceiling": 1_000_000,
        "member_concurrency": 1,
        "enumerator": MemberEnumerator(),
        "enrichment": EnrichmentLookup(graph),
        "code_index": get_index(),
        "rate_cache": RateTableCache(),
    }
    return DefinitionDeps(
        **{**defaults, **fields},
        graph=graph,
        sdmx=sdmx,
        artifact_store=artifact_store,
        coverage=coverage,
    )


def build_definition(
    stored: StoredDefinition,
    *,
    deps: DefinitionDeps,
    requests: Sequence[MaterialisationRequest] | None = None,
) -> tuple[MaterialisedDefinition, Described]:
    """Build `stored` over `requests`, those of its members unless given, and describe the
    build."""
    members = rehydrate_stored(stored, deps=deps) if requests is None else requests
    index = None if deps.coverage is None else deps.coverage.snapshot().index
    serve = serve_deps(deps)
    materialised = materialise_definition(
        stored=stored, requests=members, deps=serve, ceiling=deps.ceiling, coverage_index=index
    )
    described = describe_build(
        materialised,
        stored=stored,
        requests=members,
        deps=serve,
        coverage_index=index,
        year_members=year_members(materialised.result, requests=members, index=index),
    )
    return materialised, described


@dataclass(frozen=True)
class Built:
    """A build of requests alone: whether its facet probe was empty, and its manifest."""

    probe_empty: bool
    manifest: Manifest


def build_requests(
    requests: Sequence[MaterialisationRequest], *, graph: GraphReader, sdmx: SdmxClient
) -> Built:
    """Build and describe `requests` under a fixture definition, storing nothing."""
    stored = StoredDefinition(
        spec_id="spec_fixture",
        schema_version=1,
        identity={},
        identity_bytes=b"{}",
        identity_digest="sha256:fixture",
    )
    deps = definition_deps(graph=graph, sdmx=sdmx, artifact_store=None, coverage=None)
    materialised, described = build_definition(stored, deps=deps, requests=requests)
    return Built(materialised.result.probe_empty, described.manifest)


@dataclass(frozen=True, kw_only=True)
class Minted:
    """A stored version, the manifest its build described it with and the dependencies its build
    read."""

    version: StoredVersion
    manifest: Manifest
    dependencies: Mapping[str, Any]


def _combined(
    chunks: Iterable[Frame], overlapping: frozenset[str]
) -> Sequence[MaterialisationWarning]:
    """The warning of rows that set reporters of `overlapping` side by side."""
    tables = [chunk.table for chunk in chunks]
    if any(REPORTING_ORGANISATION_COLUMN not in table.column_names for table in tables):
        return []
    cells = {cell for t in tables for cell in t[REPORTING_ORGANISATION_COLUMN].to_pylist()}
    framed = len(named_reporters(pa.array(cells, pa.string()), overlapping))
    return reporter_warnings(summed=0, framed=framed)


def mint_version(
    identity: Mapping[str, object],
    *,
    deps: DefinitionDeps,
    store: DatasetStore,
    requests: Sequence[MaterialisationRequest] | None = None,
) -> Minted:
    """Build `identity` and store it in `store` and `deps.artifact_store`. Its row states
    the count of reporters the build's rows set side by side, and its `immutable_body` repeats
    its facts."""
    stored = stored_definition(identity)
    with bound_index(deps.code_index):
        materialised, described = build_definition(stored, deps=deps, requests=requests)
    result = materialised.result
    overlapping = overlapping_reporters(deps.code_index)
    canonical = render_and_store_canonical_frame(
        frame_chunks=result.frame_chunks(),
        subject_id=stored.spec_id,
        content_version=result.content_version,
        artifact_store=deps.artifact_store,
    )
    facts = replace(
        described.facts,
        warnings=[
            *described.facts.warnings,
            *map(dict, _combined(result.frame_chunks(), overlapping)),
        ],
    )
    version = StoredVersion(
        subject_id=stored.spec_id,
        subject_kind="spec",
        content_version=result.content_version,
        schema_version=1,
        facts=facts,
        base_content_version=None,
    )
    store_version(
        store,
        V1Version(
            subject_id=stored.spec_id,
            content_version=result.content_version,
            facts=facts,
            artifacts=(canonical,),
            frame_sha256=result.frame_sha256,
            reporter_policy_key=overlap_policy_key(overlapping),
            description=described.record,
            immutable_body={
                name: value
                for name, value in version_document(version).items()
                if name != "incomplete_after"
            },
        ),
    )
    return Minted(
        version=version,
        manifest=described.manifest,
        dependencies=result.dependencies.as_json(),
    )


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
    tree: Mapping[str, Any], *, source: RootSource, stores: RunStores, **options: Any
) -> V1Run:
    """Compute `tree` (`_step_plans.computed`) and store it in `stores`."""
    computed = compute(tree, source=source, **options)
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


def recipe_body(computed: Computed) -> Mapping[str, Any]:
    """The tree, roots and execution identity of the recipe of `computed`, in canonical form."""
    return canonical_recipe(
        {
            "tree": computed.evaluation.tree,
            "roots": [dict(root.record) for root in computed.roots],
            "execution_identity": computed.evaluation.execution_identity.canonical_string(),
        }
    )


def run_recipe(computed: Computed) -> dict[str, Any]:
    """The recipe body version 1 stored for `computed`."""
    evaluation = computed.evaluation
    body = recipe_body(computed)
    normal_form_hash, replay_key = recipe_hashes(body)
    periods = evaluation.resolved_periods
    return {
        "schema_version": RECIPE_SCHEMA_VERSION,
        "normal_form_hash": normal_form_hash,
        "replay_key": replay_key,
        **body,
        "anchor": None if periods is None else periods.as_json(),
    }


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
    its frame file. A pair stored before keeps its rows."""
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
    if _is_stored(store, spec_id, content_version):
        return file.artifact_digest
    record = computed_description(
        frame,
        spec_id=spec_id,
        content_version=content_version,
        inputs=inputs,
        steps=steps,
        continuations=continuations,
        prepared=recorded_at.date(),
    )
    store_version(
        store,
        V1Version(
            subject_id=spec_id,
            content_version=content_version,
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
            description=record,
        ),
        recorded_at=recorded_at,
    )
    return file.artifact_digest


def _is_stored(store: DatasetStore, subject_id: str, content_version: str) -> bool:
    with store.transaction() as tx:
        row = tx.fetch_one(
            "SELECT 1 AS stored FROM datasets.version_record "
            "WHERE subject_id = %s AND content_version = %s",
            (subject_id, content_version),
        )
    return row is not None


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
