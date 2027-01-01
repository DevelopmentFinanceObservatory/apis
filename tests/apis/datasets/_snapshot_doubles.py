"""Snapshot readers and artifact rows for datasets API door tests.
Includes reader doubles, row builders, and a helper for mounting one door on a platform app.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime

from dfo_apis.datasets.versions.storage.version_store import (
    enriched_rendering_key,
)
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database.version_facts import VersionFacts
from dfo_apis.stores.dataset_records.snapshot import (
    Revocation,
    StoredArtifactLocation,
    StoredVersion,
    VersionState,
)
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_data_tools.indexes.code_index.model.shared import get_index
from tests.apis.datasets._artifact_doubles import FakeArtifactStore
from tests.apis.datasets._version_facts import facts_from_body

_NOW = datetime(2026, 6, 1, tzinfo=UTC)


class FakeSpecReader:
    """Return a pinned-arm definition for known IDs, whose identity is its own canonical form
    (`dfo_data_tools.indexes.code_index.views.members.canonical_identity`), so each id is its own served id and no served
    id is bound to it."""

    def __init__(self, *, spec_ids: Sequence[str] = ()) -> None:
        self._spec_ids = set(spec_ids)

    def read_definition(self, spec_id: str, *, schema_version: int | None = None):
        if spec_id not in self._spec_ids:
            return None
        return StoredDefinition(
            spec_id=spec_id,
            schema_version=1,
            identity={"shape": {"kind": "stat_var"}},
            identity_bytes=b"",
            identity_digest="",
        )

    def read_definitions(self, spec_ids):
        return {}

    def read_served_spec_ids(self, spec_id: str) -> tuple[str, ...] | None:
        return () if spec_id in self._spec_ids else None


@dataclass
class FakeSnapshotReader:
    versions: dict[tuple[str, str], StoredVersion] = field(default_factory=dict)
    locations: dict[tuple[str, str], list[StoredArtifactLocation]] = field(default_factory=dict)
    revocations: dict[tuple[str, str], Revocation] = field(default_factory=dict)
    # Digests the inventory holds beyond those `locations` link.
    inventoried: set[str] = field(default_factory=set)

    def read_version(self, subject_id: str, content_version: str) -> StoredVersion | None:
        return self.versions.get((subject_id, content_version))

    def read_artifact_locations(
        self, subject_id: str, content_version: str
    ) -> list[StoredArtifactLocation]:
        return list(self.locations.get((subject_id, content_version), []))

    def read_revocation(self, subject_id: str, content_version: str) -> Revocation | None:
        return self.revocations.get((subject_id, content_version))

    def artifact_inventoried(self, artifact_digest: str) -> bool:
        return (
            any(
                location.artifact_digest == artifact_digest
                for locations in self.locations.values()
                for location in locations
            )
            or artifact_digest in self.inventoried
        )

    def read_version_state(
        self, subject_id: str, content_version: str, *, revoked_under: Sequence[str] = ()
    ) -> VersionState | None:
        version = self.read_version(subject_id, content_version)
        if version is None:
            return None
        subjects = dict.fromkeys((subject_id, *revoked_under))
        revocation = next(
            (
                revoked
                for cv in (content_version, version.base_content_version)
                if cv is not None
                for subject in subjects
                if (revoked := self.read_revocation(subject, cv)) is not None
            ),
            None,
        )
        return VersionState(
            version=version,
            revocation=revocation,
            locations=self.read_artifact_locations(subject_id, content_version),
        )


def version_body(content_version: str = "cv1") -> dict[str, object]:
    """A minimal stored dataset version body, projected onto facts by `facts_from_body`."""
    return {
        "schema_version": 1,
        "definition": {
            "schema_version": 1,
            "spec_id": "spec_a",
            "identity": {"identity_version": "spec1"},
        },
        "content_version": content_version,
        "prepared_at": "2026-01-01T00:00:00Z",
        "coverage": {"rows": 1, "dimensions": []},
        "citation": {"text": "", "sources": []},
        "trace": {},
        "warnings": [],
    }


def _version(
    *,
    facts: VersionFacts | None = None,
    content_version: str = "cv1",
    base_content_version: str | None = None,
) -> StoredVersion:
    return StoredVersion(
        subject_id="spec_a",
        subject_kind="spec",
        content_version=content_version,
        schema_version=1,
        facts=facts if facts is not None else facts_from_body(version_body(content_version)),
        base_content_version=base_content_version,
    )


def _location(
    *,
    digest: str = "sha256:aaa",
    tier: str = "working",
    stored_at: datetime = _NOW,
    created_at: datetime = _NOW,
    rendering_key: str | None = None,
    rendering: Mapping[str, object] | None = None,
    media_type: str = "text/csv",
    move_facts: Sequence[Mapping[str, object]] = (),
) -> StoredArtifactLocation:
    rendering = dict(rendering) if rendering is not None else {"format": "csv", "bundle": False}
    return StoredArtifactLocation(
        artifact_digest=digest,
        # The default key is the one the rendering is linked under for the packaged code index,
        # which the fake dependencies serve, so a snapshot read lists the location. Tests that
        # narrow by key, or hold more than one location of a rendering, pass a key.
        rendering_key=(
            rendering_key
            if rendering_key is not None
            else enriched_rendering_key(rendering, get_index().enrichment_digest)
        ),
        rendering=rendering,
        media_type=media_type,
        size_bytes=10,
        created_at=created_at,
        stored_at=stored_at,
        tier=tier,
        bucket="fake-bucket",
        object_name=digest,
        move_facts=tuple(move_facts),
    )


def _store_and_locate(
    store: FakeArtifactStore,
    data: bytes,
    *,
    tier: Tier = Tier.working,
    stored_at: datetime = _NOW,
    created_at: datetime = _NOW,
    rendering_key: str | None = None,
    rendering: Mapping[str, object] | None = None,
    media_type: str = "text/csv",
) -> StoredArtifactLocation:
    """Store `data` and return a location with its actual digest."""
    stored = store.put(data, tier=tier)
    return _location(
        digest=stored.digest,
        tier=tier.value,
        stored_at=stored_at,
        created_at=created_at,
        rendering_key=rendering_key,
        rendering=rendering,
        media_type=media_type,
    )
