"""Compare a tier's bucket listing with `artifact_location` in both directions, read only.

Bucket and database reads are unsynchronised, so writes in flight can show as missing or orphaned;
confirm with another sweep before acting. A renewal leaves the previous object orphaned until the
lifecycle rule deletes it. A pinned digest needs an `artifact_reference` row, even soft-deleted, or
a v2 version with no withdrawal naming its object.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import cast

from dfo_apis.stores.artifacts.store import ArtifactStore, Tier
from dfo_apis.stores.database.store import DatasetStore
from dfo_apis.stores.dataset_records.snapshot import working_tier_expired


@dataclass(frozen=True)
class ReconciliationReport:
    tier: Tier
    orphaned_objects: frozenset[str]
    missing_objects: frozenset[str]
    """Expired working rows are left out, since the lifecycle rule deletes their objects."""
    expired_working_locations: frozenset[str]
    """Always empty for pinned."""
    unreferenced_pinned_digests: frozenset[str]
    """Digests, since the remedy (a reference backfill or a copy removal) keys on the digest."""


def sweep_tier(
    *, store: DatasetStore, artifact_store: ArtifactStore, tier: Tier, now: datetime
) -> ReconciliationReport:
    with store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT object_name, stored_at FROM datasets.artifact_location WHERE tier = %s",
            (tier.value,),
        )
        unreferenced_rows = (
            tx.fetch_all(
                "SELECT artifact_digest FROM datasets.artifact_location al "
                "WHERE al.tier = %s AND NOT EXISTS ("
                "SELECT 1 FROM datasets.artifact_reference ar "
                "WHERE ar.artifact_digest = al.artifact_digest"
                ") AND NOT EXISTS ("
                "SELECT 1 FROM datasets.v2_version v, jsonb_each(v.files) f "
                "WHERE f.value ->> 'object' = al.object_name AND NOT EXISTS ("
                "SELECT 1 FROM datasets.withdrawal w WHERE w.version_id = v.id))",
                (tier.value,),
            )
            if tier == Tier.pinned
            else []
        )
    inventory_objects = frozenset(str(row["object_name"]) for row in rows)
    expired_objects = (
        frozenset(
            str(row["object_name"])
            for row in rows
            if working_tier_expired(cast(datetime, row["stored_at"]), now=now)
        )
        if tier == Tier.working
        else frozenset()
    )
    bucket_objects = artifact_store.list(tier=tier)
    return ReconciliationReport(
        tier=tier,
        orphaned_objects=bucket_objects - inventory_objects,
        missing_objects=inventory_objects - expired_objects - bucket_objects,
        expired_working_locations=expired_objects,
        unreferenced_pinned_digests=frozenset(
            str(row["artifact_digest"]) for row in unreferenced_rows
        ),
    )


def sweep(
    *, store: DatasetStore, artifact_store: ArtifactStore, now: datetime
) -> tuple[ReconciliationReport, ...]:
    return tuple(
        sweep_tier(store=store, artifact_store=artifact_store, tier=tier, now=now) for tier in Tier
    )
