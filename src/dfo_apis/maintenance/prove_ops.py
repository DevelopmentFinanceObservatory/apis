"""`datasets-maintenance admin prove-ops SNAPSHOT [--dry-run]`: prove the legacy `ops_`
recipes an identity rehearsal's snapshot references (`analysis.builds.ops_proof`).

The snapshot is the one `scripts/identity_pilot.py` rehearses. Its `ops_` references made with
no rendering option are the bare ids `admin load-id-map` maps.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from dfo_apis.datasets.analysis.builds.build import StoredVersions
from dfo_apis.datasets.analysis.builds.ops_decompile import classify
from dfo_apis.datasets.analysis.builds.ops_proof import (
    PROOF_CHECKS,
    OpsProver,
    rehearsal_outcome,
    stored_bodies,
)
from dfo_apis.datasets.analysis.recipes.replay_verdict import replay_verdict
from dfo_apis.datasets.identities.import_v1 import Reference
from dfo_apis.maintenance.upkeep import MaintenanceSettings
from dfo_apis.stores.artifacts.inventory import LiveArtifactInventory
from dfo_apis.stores.artifacts.store import LiveArtifactStore, Tier
from dfo_apis.stores.database.provider import close_shared_pool, shared_pool
from dfo_apis.stores.database.store import DatasetStore, LiveDatasetStore
from dfo_apis.stores.specs.runtime import enabled_rules, mint_version
from dfo_data_tools.indexes.binding.release import bound_served_release, current_release
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.platform.publication.jobs import emit
from dfo_data_tools.release.serving.service import get_release_service

logger = logging.getLogger(__name__)

_REFERENCES = TypeAdapter(list[Reference])


def ops_references(snapshot: bytes) -> tuple[str, list[Reference]]:
    """The release the snapshot `snapshot` rehearses, and its `ops_` references made with no
    rendering option.

    Raises:
        ValueError: The snapshot is not JSON with a `release` and a `references` list of the
            rehearsal's form.
    """
    try:
        document = json.loads(snapshot)
        release = document["release"]
        references = _REFERENCES.validate_python(document["references"])
        if not isinstance(release, str):
            raise TypeError("the release is not a string")
    except (KeyError, TypeError, ValidationError, json.JSONDecodeError) as exc:
        raise ValueError(f"unreadable snapshot: {type(exc).__name__}: {exc}") from exc
    return release, [
        reference
        for reference in references
        if reference.spec_id.startswith("ops_") and not reference.options
    ]


def count_ops(store: DatasetStore, references: Sequence[Reference]) -> dict[str, object]:
    """Check 1 counts over the `ops_` ids `references` name (`ops_decompile.classify`):
    referenced ids, how many have a `Replayable` recipe, and how many of those decompile."""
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
    """The outcome of each of `references` in the rehearsal's form, by its key, proving the
    recipes of the `ops_` ids they name (`OpsProver.prove`)."""
    outcomes = {
        outcome.ops_id: rehearsal_outcome(outcome)
        for outcome in prover.prove(reference.spec_id for reference in references)
    }
    return {reference.key: outcomes[reference.spec_id] for reference in references}


def prove_ops_command(*, snapshot: Path, dry_run: bool) -> int:
    """Prove the snapshot's `ops_` references on the graph release the process serves. Prints
    the outcomes as a rehearsal report (`{"release", "snapshot_sha256", "graph_release",
    "proof_checks", "references"}`, `release` being the snapshot's, `proof_checks` the version
    of the checks run, `ops_proof.PROOF_CHECKS`), whose entries `scripts/identity_pilot.py`
    merges into its report, and writes one `datasets_ops_proved` line with the count of each
    outcome. `--dry-run` runs check 1 alone, writes nothing, and writes the counts on one
    `datasets_ops_counted` line. A recipe the runner or the grouping refuses is an unproven
    outcome (`ops_proof.ProofReason`). Exits 1 for a snapshot it cannot read, identity version 2
    off, or any other failure of the run, with one `datasets_maintenance_failed` line and no
    report."""
    try:
        data = snapshot.read_bytes()
        rehearsed, references = ops_references(data)
        settings = MaintenanceSettings()
        if not dry_run and mint_version() != 2:
            raise ValueError("identity version 2 is off, so no proven dataset can be stored")
    except (OSError, ValueError, ValidationError) as exc:
        emit("datasets_maintenance_failed", severity="ERROR", task="prove-ops", error=str(exc))
        return 1
    store = LiveDatasetStore(connections=shared_pool())
    try:
        if dry_run:
            emit("datasets_ops_counted", severity="INFO", **count_ops(store, references))
            return 0
        artifacts = LiveArtifactStore(
            buckets={
                Tier.working: settings.artifact_bucket_working,
                Tier.pinned: settings.artifact_bucket_pinned,
            },
            inventory=LiveArtifactInventory(store=store),
        )
        with bound_served_release(get_release_service()):
            release = current_release().release_id
            prover = OpsProver(
                store=store,
                source=StoredVersions(
                    store=store,
                    reads={tier: artifacts.named_objects(tier) for tier in Tier},
                    groupby_index=get_index(),
                ),
                release=release,
                rules=enabled_rules(),
            )
            outcomes = prove_ops(prover, references)
    except Exception as exc:
        logger.exception("proving the ops_ references failed")
        emit(
            "datasets_maintenance_failed",
            severity="ERROR",
            task="prove-ops",
            error=f"{type(exc).__name__}: {exc}",
        )
        return 1
    finally:
        close_shared_pool()
    sys.stdout.write(
        json.dumps(
            {
                "release": rehearsed,
                "graph_release": release,
                "proof_checks": PROOF_CHECKS,
                "snapshot_sha256": hashlib.sha256(data).hexdigest(),
                "references": outcomes,
            },
            sort_keys=True,
        )
        + "\n"
    )
    counts: dict[str, int] = {}
    for outcome in outcomes.values():
        key = outcome["status"] if outcome["status"] == "publishable" else outcome["reason"]
        counts[key] = counts.get(key, 0) + 1
    emit("datasets_ops_proved", severity="INFO", references=len(outcomes), outcomes=counts)
    return 0


__all__ = ["count_ops", "ops_references", "prove_ops", "prove_ops_command"]
