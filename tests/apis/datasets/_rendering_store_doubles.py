"""Shared test data and doubles for Dataset readers."""

from __future__ import annotations

import dataclasses
import itertools
from datetime import UTC, datetime, timedelta

from dfo_apis.datasets.wire.records.versions import SubjectHead
from dfo_apis.stores.artifacts.errors import (
    ArtifactNotFoundError,
)
from dfo_apis.stores.artifacts.inventory import (
    LiveArtifactInventory,
)
from dfo_apis.stores.artifacts.store import (
    StoredArtifact,
    Tier,
)
from dfo_data_tools.materialise.vocabulary.trace import RecordedFamily
from tests.apis.datasets._inventory_doubles import _InventoryRecordingArtifactStore


class _RenderableArtifactStore(_InventoryRecordingArtifactStore):
    """Adds stored frame reads and put counting to the inventory-recording store."""

    def __init__(self, *, inventory: LiveArtifactInventory) -> None:
        super().__init__(inventory=inventory)
        self.put_calls = 0

    def put(self, data: bytes, *, tier: Tier) -> StoredArtifact:
        self.put_calls += 1
        return super().put(data, tier=tier)

    def get(self, *, artifact_digest: str, tier: Tier) -> bytes:
        key = (artifact_digest, tier.value)
        if key not in self._objects:
            raise ArtifactNotFoundError(digest=artifact_digest, tier=tier)
        return self._objects[key]


class _FakeHeadStore:
    """Models compare-and-set head writes and lets tests age confirmation and materialisation
    timestamps independently."""

    def __init__(self) -> None:
        self._heads: dict[str, SubjectHead] = {}
        self._runs = itertools.count(1)
        self.read_head_calls = 0
        self.advance_head_calls = 0
        self.confirm_head_calls = 0

    def read_head(self, subject_id: str) -> SubjectHead | None:
        self.read_head_calls += 1
        return self._heads.get(subject_id)

    def advance_head(
        self,
        *,
        materialisation,
        family,
        basis,
        expected_materialisation_id: int | None,
        fence=None,
    ) -> SubjectHead | None:
        subject_id = materialisation.subject_id
        content_version = materialisation.content_version
        self.advance_head_calls += 1
        existing = self._heads.get(subject_id)
        stored_run = existing.materialisation_id if existing is not None else None
        if stored_run != expected_materialisation_id:
            return None
        now = datetime.now(UTC)
        written = SubjectHead(
            subject_id=subject_id,
            content_version=content_version,
            confirmed_at=now,
            materialised_at=now,
            materialisation_id=next(self._runs),
            dependencies=materialisation.dependencies,
            family=RecordedFamily(stated=family, confirmed_at=now, basis=basis),
        )
        self._heads[subject_id] = written
        return written

    def confirm_head(
        self, *, subject_id: str, content_version: str, family, basis
    ) -> SubjectHead | None:
        self.confirm_head_calls += 1
        existing = self._heads.get(subject_id)
        if existing is None or existing.content_version != content_version:
            return None
        confirmed_at = datetime.now(UTC)
        written = SubjectHead(
            subject_id=existing.subject_id,
            content_version=existing.content_version,
            confirmed_at=confirmed_at,
            materialised_at=existing.materialised_at,
            materialisation_id=existing.materialisation_id,
            dependencies=existing.dependencies,
            family=RecordedFamily(stated=family, confirmed_at=confirmed_at, basis=basis),
        )
        self._heads[subject_id] = written
        return written

    def head_for(self, subject_id: str) -> SubjectHead:
        return self._heads[subject_id]

    def drop_family(self, subject_id: str) -> None:
        """Leave the head as an image recording no family wrote it."""
        self._heads[subject_id] = dataclasses.replace(self._heads[subject_id], family=None)

    def age_head(
        self, subject_id: str, *, age: timedelta, materialised_age: timedelta | None = None
    ) -> None:
        """Ages `confirmed_at` by `age` and `materialised_at` by
        `materialised_age`, defaulting the latter to `age` itself so a
        caller aging both together (every existing call site) need only
        name one delta. A caller wanting to age a head that has been
        repeatedly confirmed without ever re-materialising passes the two
        separately.
        """
        resolved_materialised_age = age if materialised_age is None else materialised_age
        existing = self._heads[subject_id]
        confirmed_at = datetime.now(UTC) - age
        self._heads[subject_id] = SubjectHead(
            subject_id=existing.subject_id,
            content_version=existing.content_version,
            confirmed_at=confirmed_at,
            materialised_at=datetime.now(UTC) - resolved_materialised_age,
            materialisation_id=existing.materialisation_id,
            dependencies=existing.dependencies,
            family=(
                dataclasses.replace(existing.family, confirmed_at=confirmed_at)
                if existing.family is not None
                else None
            ),
        )
