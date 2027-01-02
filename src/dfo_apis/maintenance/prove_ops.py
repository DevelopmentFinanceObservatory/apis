"""`admin prove-ops`: prove the legacy `ops_` recipes that an identity rehearsal's snapshot
references, and with `--map` write the `ops` redirect of each proven id in the same run.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sys
import tempfile
from collections import Counter
from collections.abc import Generator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from dfo_apis.datasets.analysis.builds.ops_decompile import classify
from dfo_apis.datasets.analysis.builds.ops_proof import (
    PROOF_CHECKS,
    REFUSED,
    OpsOutcome,
    OpsProver,
    Redirect,
    parents,
    rehearsal_outcome,
    stored_bodies,
    write_redirects,
)
from dfo_apis.datasets.analysis.builds.stored_inputs import StoredInputs
from dfo_apis.datasets.analysis.builds.stored_versions import StoredVersions
from dfo_apis.datasets.analysis.recipes.replay_verdict import replay_verdict
from dfo_apis.datasets.identities.id_map import reduce_outcomes
from dfo_apis.datasets.identities.import_v1 import Reference
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings, DatasetsSettings
from dfo_apis.datasets.serving.builds.staleness import ServingRelease
from dfo_apis.maintenance import conversation_export
from dfo_apis.maintenance.references import GcsObject, references_out, upload_references
from dfo_apis.maintenance.run_outcome import RunOutcome
from dfo_apis.maintenance.upkeep import MaintenanceSettings
from dfo_apis.maintenance.way_back import stating_the_way_back
from dfo_apis.stores.artifacts.inventory import LiveArtifactInventory
from dfo_apis.stores.artifacts.store import LiveArtifactStore, Tier
from dfo_apis.stores.database.provider import close_shared_pool, shared_pool
from dfo_apis.stores.database.store import DatasetStore, LiveDatasetStore
from dfo_apis.stores.database.v2_versions import get_id_mapping
from dfo_apis.stores.specs.runtime import enabled_rules
from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
from dfo_data_tools.indexes.binding.release import bound_served_release, current_release
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.origin_catalogue.serving.graph_options import build_graph_client
from dfo_data_tools.indexes.origin_catalogue.serving.service import get_catalogue_service
from dfo_data_tools.indexes.series_coverage.shared import get_coverage_service
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup
from dfo_data_tools.platform.publication.jobs import emit
from dfo_data_tools.platform.telemetry.job_output import JobRefusal, failure_text
from dfo_data_tools.release.serving.service import get_release_service

logger = logging.getLogger(__name__)

_REFERENCES = TypeAdapter(list[Reference])


def ops_references(snapshot: bytes) -> tuple[str, list[Reference]]:
    """Only references made with no rendering option are bare ids that a run proves.

    Raises:
        ValueError: The snapshot does not have the rehearsal's form.
    """
    try:
        document = json.loads(snapshot)
        release = document["release"]
        references = _REFERENCES.validate_python(document["references"])
        if not isinstance(release, str):
            raise TypeError("the release is not a string")
    except (KeyError, TypeError, ValidationError, json.JSONDecodeError) as exc:
        raise JobRefusal(f"unreadable snapshot: {failure_text(exc)}") from exc
    return release, [reference for reference in references if reference.spec_id.startswith("ops_")]


_UNPROVEN_OPTIONS = {"status": "held", "reason": "options_unproven"}
"""A run proves only the bare id, so the rehearsal marks as held a reference made with an option."""


def redirectable(
    references: Sequence[Reference], outcomes: Mapping[str, Mapping[str, str]]
) -> frozenset[str]:
    """A reference with an option that is no rendering leaves its id unmapped, as in the rehearsal."""
    reduction = reduce_outcomes(
        references,
        {reference.key: outcomes.get(reference.key, _UNPROVEN_OPTIONS) for reference in references},
    )
    return frozenset(reduction.mapped)


def held_redirects(store: DatasetStore, ops_ids: Sequence[str]) -> dict[str, str]:
    targets: dict[str, str] = {}
    with store.transaction() as tx:
        for ops_id in ops_ids:
            mapping = get_id_mapping(tx, ops_id)
            if mapping is not None and mapping.kind == "ops":
                targets[ops_id] = mapping.new_id
    return targets


def count_ops(store: DatasetStore, references: Sequence[Reference]) -> dict[str, object]:
    ids = list(dict.fromkeys(reference.spec_id for reference in references))
    bodies = stored_bodies(store, ids)
    counts = classify(bodies, [replay_verdict(body) for body in bodies])
    return {
        "referenced": counts.referenced,
        "replayable": counts.replayable,
        "decompiles": counts.decompiles,
        "held": {str(reason): count for reason, count in sorted(counts.held.items())},
    }


def prove_ops(prover: OpsProver, references: Sequence[Reference]) -> dict[str, dict[str, str]]:
    return by_reference(references, prover.prove(reference.spec_id for reference in references))


def by_reference(
    references: Sequence[Reference], outcomes: Sequence[OpsOutcome]
) -> dict[str, dict[str, str]]:
    by_id = {outcome.ops_id: rehearsal_outcome(outcome) for outcome in outcomes}
    return {reference.key: by_id[reference.spec_id] for reference in references}


def stopped_at(references: Sequence[Reference], outcomes: Sequence[OpsOutcome]) -> dict[str, str]:
    places = {each.ops_id: each.unproven.at for each in outcomes if each.unproven is not None}
    return {ref.key: places[ref.spec_id] for ref in references if ref.spec_id in places}


@contextmanager
def _live_prover(store: DatasetStore, settings: MaintenanceSettings) -> Generator[OpsProver]:
    """The source reads a ranked place's type from the graph and counts years without a row as zero,
    as the derived build does, so a run needs the settings a build reads.
    """
    artifacts = LiveArtifactStore(
        buckets={
            Tier.working: settings.artifact_bucket_working,
            Tier.pinned: settings.artifact_bucket_pinned,
        },
        inventory=LiveArtifactInventory(store=store),
    )
    build = DatasetsBuildSettings.from_env()
    datasets = DatasetsSettings.from_env()
    with ExitStack() as stack:
        stack.enter_context(bound_served_release(get_release_service()))
        stack.enter_context(bound_catalogue(get_catalogue_service().snapshot()))
        graph = build_graph_client(
            base_url=datasets.graph_base_url,
            token=build.graph_token,
            un_base_url=datasets.un_graph_base_url,
            un_availability=SdmxClient(
                base_url=datasets.un_graph_base_url, timeout=build.sdmx_timeout_seconds
            ),
            **datasets.graph_cache_options(),
        )
        stack.callback(graph.close)
        serving = ServingRelease.of(current_release())
        yield OpsProver(
            store=store,
            source=StoredVersions(
                stored_inputs=StoredInputs(store=store, code_index=get_index()),
                reads={tier: artifacts.named_objects(tier) for tier in Tier},
                enrichment=EnrichmentLookup(graph),
                groupby_index=get_index(),
                serving=serving,
                coverage=get_coverage_service().current,
            ),
            release=current_release().release_id,
            serving=serving,
            rules=enabled_rules(),
        )


def _write(document: Mapping[str, object], out: Path | GcsObject | None) -> None:
    """Write `document` as one JSON line to the new file or object `out`, or to stdout."""
    text = json.dumps(document, sort_keys=True) + "\n"
    if out is None:
        sys.stdout.write(text)
    elif isinstance(out, Path):
        with out.open("x", encoding="utf-8") as file:
            try:
                file.write(text)
                file.flush()
            except BaseException:
                out.unlink()
                raise
    else:
        with tempfile.TemporaryDirectory() as scratch:
            source = Path(scratch) / "report"
            source.write_text(text, encoding="utf-8")
            upload_references(out, source)


def prove_ops_command(
    *,
    bucket: str,
    snapshot: str,
    snapshot_sha256: str,
    dry_run: bool,
    map_redirects: bool = False,
    out: str | None = None,
) -> int:
    """A run that is not dry registers each definition it proves. `--map` leaves an earlier redirect
    as it stands, and exits 1 when a write is refused or a bare `ops_` id is left unproven, since
    no later step reads it. `--dry-run` writes nothing
    and prints the definition of each dataset the recipes read. A failed run writes no report.

    What a run prints goes to the new file or `gs://` object `out` when it is given, since Cloud
    Logging cuts a line at 256 KB. A failed write exits 1 and leaves the proofs and redirects
    written, which a second run finds.
    """
    try:
        with conversation_export.bucket_reads(bucket) as reads:
            data = conversation_export.read_pinned_object(reads, snapshot, sha256=snapshot_sha256)
    except conversation_export.ExportRefused as exc:
        emit(
            "datasets_maintenance_failed",
            severity="ERROR",
            task="prove-ops",
            reason=exc.reason.value,
            error=failure_text(exc),
        )
        return 1
    try:
        rehearsed, snapshot_references = ops_references(data)
        references = [
            reference
            for reference in snapshot_references
            if not reference.options and not reference.options_unknown
        ]
        settings = MaintenanceSettings()
        target = None if out is None else references_out(out)
        if isinstance(target, Path) and target.exists():
            raise JobRefusal(f"{target} exists; name a new file")
    except (OSError, ValueError, ValidationError) as exc:
        emit(
            "datasets_maintenance_failed",
            severity="ERROR",
            task="prove-ops",
            error=failure_text(exc),
        )
        return 1
    store = LiveDatasetStore(connections=shared_pool())
    redirects: dict[str, Redirect] = {}
    held_mapped: dict[str, str] = {}
    try:
        if dry_run:
            ids = [reference.spec_id for reference in references]
            read = parents(store, ids, rules=enabled_rules())
            _write({"parents": read}, target)
            emit("datasets_ops_counted", severity="INFO", **count_ops(store, references))
            return 0
        with (
            stating_the_way_back(store, task="prove-ops"),
            _live_prover(store, settings) as prover,
        ):
            proved = prover.prove(reference.spec_id for reference in references)
            release = prover.release
            outcomes = by_reference(references, proved)
            if map_redirects:
                mapped = redirectable(snapshot_references, outcomes)
                redirects = write_redirects(
                    store, [outcome for outcome in proved if outcome.ops_id in mapped]
                )
                held = [
                    outcome.ops_id
                    for outcome in proved
                    if outcome.dataset_id is not None and outcome.ops_id not in mapped
                ]
                held_mapped = held_redirects(store, held)
                for ops_id in held:
                    redirects[ops_id] = (
                        Redirect.HELD_MAPPED if ops_id in held_mapped else Redirect.HELD
                    )
    except Exception as exc:
        logger.exception("proving the ops_ references failed")
        emit(
            "datasets_maintenance_failed",
            severity="ERROR",
            task="prove-ops",
            error=failure_text(exc),
        )
        return 1
    finally:
        close_shared_pool()
    report: dict[str, object] = {
        "release": rehearsed,
        "graph_release": release,
        "proof_checks": PROOF_CHECKS,
        "snapshot_sha256": hashlib.sha256(data).hexdigest(),
        "references": outcomes,
        "stopped_at": stopped_at(references, proved),
    }
    if map_redirects:
        report["redirects"] = {ops_id: str(written) for ops_id, written in redirects.items()}
        report["held_mapped"] = held_mapped
    try:
        _write(report, target)
    except Exception as exc:
        logger.exception("writing the report of the ops_ references failed")
        emit(
            "datasets_maintenance_failed",
            severity="ERROR",
            task="prove-ops",
            error=failure_text(exc),
        )
        return 1
    counts: dict[str, int] = {}
    for outcome in outcomes.values():
        key = outcome["status"] if outcome["status"] == "publishable" else outcome["reason"]
        counts[key] = counts.get(key, 0) + 1
    unwritten = [written for written in redirects.values() if written in REFUSED]
    fields: dict[str, object] = {"references": len(outcomes), "outcomes": counts}
    failed = bool(unwritten)
    if map_redirects:
        fields["redirects"] = dict(sorted(Counter(map(str, redirects.values())).items()))
        left = Counter(
            str(outcome.unproven.reason) for outcome in proved if outcome.unproven is not None
        )
        run = RunOutcome(
            task="prove-ops", found=len(proved), completed=len(proved) - left.total(), left=left
        )
        fields.update(run.summary_fields())
        failed = failed or bool(run.exit_code)
    emit("datasets_ops_proved", severity="ERROR" if failed else "INFO", **fields)
    return 1 if failed else 0


__all__ = [
    "by_reference",
    "count_ops",
    "held_redirects",
    "ops_references",
    "prove_ops",
    "prove_ops_command",
    "redirectable",
    "stopped_at",
]
