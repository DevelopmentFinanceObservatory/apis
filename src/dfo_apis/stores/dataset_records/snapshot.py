"""Version, artefact-location and revocation records for dataset retrieval and pinning.

Working-tier artefacts expire `WORKING_TIER_RETENTION` after `stored_at`, and pinned ones never.
`read_servable_version` is the one check every stored-version read makes. A version's facts are
columns of `datasets.version_record`: `ManifestFacts` for a dataset version, `FrameLineage` for a
derived frame.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from typing import Protocol, cast

from dfo_apis.stores.database.ops_proofs import withdrawn_frame
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_apis.stores.database.version_facts import (
    VERSION_FACT_COLUMNS,
    VersionFacts,
    facts_of_columns,
)
from dfo_data_tools.platform.wire.problem import Refusal

# An `ocv_` frame computed from a withdrawn version is refused at its addresses.
# `stores/database/migrate.py` refuses an image without this line once a version is taken down.
HONOURS = "withdrawn_inputs_at_computed_addresses"

# Downloads do not extend it.
WORKING_TIER_RETENTION = timedelta(days=30)


def working_tier_expired(stored_at: datetime, *, now: datetime) -> bool:
    return now - stored_at > WORKING_TIER_RETENTION


class SnapshotNotFound(Refusal):
    """The registry knows the id, and this content version has no record. It maps to
    `snapshot_not_found`, 404.
    """

    code = "snapshot_not_found"

    def __init__(self, *, id: str, content_version: str) -> None:
        self.id = id
        self.content_version = content_version
        super().__init__(f"{id!r} has no version at content_version {content_version!r}")


class SnapshotInputsUnknown(SnapshotNotFound):
    """A derived frame the store cannot name the inputs of, so no read can check them. It maps to
    `snapshot_not_found`, 404, since the frame has no record that can be served."""

    def __init__(self, *, id: str, content_version: str) -> None:
        super().__init__(id=id, content_version=content_version)
        self.args = (
            f"{id!r} at content_version {content_version!r} has no record of the versions it was "
            "computed from, so it is not served",
        )


class SnapshotRevoked(Refusal):
    """A taken-down version, a derived version whose base version was taken down, or a derived
    frame computed at any depth from a version that was. It maps to `snapshot_revoked`, 410, on
    snapshot retrieval, pin and download.
    """

    code = "snapshot_revoked"

    def __init__(self, *, id: str, content_version: str, reason: str | None) -> None:
        self.id = id
        self.content_version = content_version
        self.reason = reason
        detail = f"{id!r} at content_version {content_version!r} was taken down"
        if reason is not None:
            detail += f": {reason}"
        super().__init__(detail)


class ArtifactNotFound(Refusal):
    """The digest is absent from this version's artefacts.

    It maps to `artifact_not_found`, 404.
    """

    code = "artifact_not_found"

    def __init__(self, *, id: str, content_version: str, artifact_digest: str) -> None:
        self.id = id
        self.content_version = content_version
        self.artifact_digest = artifact_digest
        super().__init__(
            f"artifact_digest {artifact_digest!r} is not among the artifacts of "
            f"{id!r} at content_version {content_version!r}"
        )


@dataclass(frozen=True)
class StoredVersion:
    subject_id: str
    subject_kind: str
    content_version: str
    schema_version: int
    facts: VersionFacts
    # Set on collapsed versions, to the raw materialisation's content version.
    base_content_version: str | None = None
    # The same for every encoding of the same rows.
    frame_sha256: str | None = None
    # On a derived version, whether its frame has summed rows (groupby collapse) or is a
    # party-totals cut. None on one not recorded with it.
    frame_summed: bool | None = None


@dataclass(frozen=True)
class StoredArtifactLocation:
    """One version-linked artefact location, keyed by digest, rendering and tier.

    `created_at` is the digest's first sighting; `stored_at` starts this tier's retention clock.
    """

    artifact_digest: str
    rendering_key: str
    rendering: Mapping[str, object]
    media_type: str
    size_bytes: int
    created_at: datetime
    stored_at: datetime
    tier: str
    bucket: str
    object_name: str
    move_facts: tuple[Mapping[str, object], ...] = ()


@dataclass(frozen=True)
class Revocation:
    reason: str | None
    # None for a derived frame withdrawn by its inputs.
    revoked_at: datetime | None


@dataclass(frozen=True)
class VersionState:
    version: StoredVersion
    # The version's, else its base's, else the one a withdrawn input gives a derived frame.
    revocation: Revocation | None
    # Unfiltered by expiry.
    locations: list[StoredArtifactLocation]
    inputs_unknown: bool = False


class SnapshotReader(Protocol):
    def read_version(self, subject_id: str, content_version: str) -> StoredVersion | None:
        """Raises `VersionFactsMissing` for a record with no facts."""
        ...

    def read_artifact_locations(
        self, subject_id: str, content_version: str
    ) -> list[StoredArtifactLocation]:
        """Unfiltered by expiry, data renderings first."""
        ...

    def read_revocation(self, subject_id: str, content_version: str) -> Revocation | None: ...

    def artifact_inventoried(self, artifact_digest: str) -> bool: ...

    def read_version_state(
        self, subject_id: str, content_version: str, *, revoked_under: Sequence[str] = ()
    ) -> VersionState | None:
        """The version, its revocation and locations from one transaction.

        A revocation under any id in `revoked_under` withdraws it, as does a withdrawn input.
        """
        ...


_LOCATIONS_SQL = (
    "SELECT va.artifact_digest AS artifact_digest, "
    "va.rendering_key AS rendering_key, va.rendering AS rendering, "
    "va.media_type AS media_type, ai.size_bytes AS size_bytes, "
    "ai.created_at AS created_at, al.stored_at AS stored_at, al.tier AS tier, "
    "al.bucket AS bucket, al.object_name AS object_name "
    "FROM datasets.version_artifact va "
    "JOIN datasets.artifact_inventory ai ON ai.artifact_digest = va.artifact_digest "
    "JOIN datasets.artifact_location al ON al.artifact_digest = va.artifact_digest "
    "WHERE va.subject_id = %s AND va.content_version = %s "
    # Data renderings sort first even when `statistics` is absent.
    "ORDER BY COALESCE((va.rendering ->> 'statistics') = 'series', false), "
    "va.artifact_digest, va.rendering_key, al.tier"
)

_MOVE_FACTS_SQL = (
    "SELECT artifact_digest, move_facts FROM datasets.move_facts "
    "WHERE subject_id = %s AND content_version = %s{stamp} "
    "ORDER BY artifact_digest, stamp, judged"
)
# Derived stamps extend a facts stamp after a `+`.
_SERVING_STAMP_SQL = " AND (stamp = %s OR substr(stamp, 1, %s) = %s)"


class _EveryFactsRow:
    def __repr__(self) -> str:
        return "EVERY_FACTS_ROW"


class _NoFacts:
    def __repr__(self) -> str:
        return "NO_FACTS"


EVERY_FACTS_ROW = _EveryFactsRow()
"""For maintenance readers and for bundles before they are stamped."""

NO_FACTS = _NoFacts()
"""For readers of no move facts."""

FactsRows = str | _EveryFactsRow | _NoFacts


def move_facts_rows(
    tx: Transaction, *, subject_id: str, content_version: str, stamp: FactsRows
) -> list[Mapping[str, object]]:
    """Raises `TypeError` for any other `stamp`, such as None, which must not mean every row."""
    if not isinstance(stamp, str | _EveryFactsRow | _NoFacts):
        raise TypeError(
            f"a move facts read names a stamp, EVERY_FACTS_ROW or NO_FACTS, not {stamp!r}"
        )
    if isinstance(stamp, _NoFacts):
        return []
    if isinstance(stamp, _EveryFactsRow):
        return tx.fetch_all(_MOVE_FACTS_SQL.format(stamp=""), (subject_id, content_version))
    prefix = f"{stamp}+"
    return tx.fetch_all(
        _MOVE_FACTS_SQL.format(stamp=_SERVING_STAMP_SQL),
        (subject_id, content_version, stamp, len(prefix), prefix),
    )


def _stored_locations(
    tx: Transaction,
    *,
    subject_id: str,
    content_version: str,
    facts_stamp: FactsRows,
) -> list[StoredArtifactLocation]:
    rows = tx.fetch_all(_LOCATIONS_SQL, (subject_id, content_version))
    if not rows:
        return []
    facts: dict[str, list[Mapping[str, object]]] = {}
    for row in move_facts_rows(
        tx, subject_id=subject_id, content_version=content_version, stamp=facts_stamp
    ):
        stored = row["move_facts"]
        if isinstance(stored, Mapping):
            facts.setdefault(cast(str, row["artifact_digest"]), []).append(
                cast("Mapping[str, object]", stored)
            )
    return [
        _stored_location(row, move_facts=facts.get(cast(str, row["artifact_digest"]), ()))
        for row in rows
    ]


_VERSION_SQL = (
    "SELECT subject_kind, schema_version, base_content_version, frame_sha256, frame_summed, "
    f"{', '.join(VERSION_FACT_COLUMNS)} "
    "FROM datasets.version_record WHERE subject_id = %s AND content_version = %s"
)


def revoking_subjects_sql(count: int) -> str:
    return f"subject_id IN ({', '.join(['%s'] * count)})"


def _stored_version(
    row: Mapping[str, object], *, subject_id: str, content_version: str
) -> StoredVersion:
    return StoredVersion(
        subject_id=subject_id,
        subject_kind=cast(str, row["subject_kind"]),
        content_version=content_version,
        schema_version=cast(int, row["schema_version"]),
        facts=facts_of_columns(row, subject_id=subject_id, content_version=content_version),
        base_content_version=cast("str | None", row["base_content_version"]),
        frame_sha256=cast("str | None", row["frame_sha256"]),
        frame_summed=cast("bool | None", row["frame_summed"]),
    )


def _stored_location(
    row: Mapping[str, object], *, move_facts: Sequence[Mapping[str, object]] = ()
) -> StoredArtifactLocation:
    return StoredArtifactLocation(
        artifact_digest=cast(str, row["artifact_digest"]),
        rendering_key=cast(str, row["rendering_key"]),
        rendering=cast(Mapping[str, object], row["rendering"]),
        media_type=cast(str, row["media_type"]),
        size_bytes=cast(int, row["size_bytes"]),
        created_at=cast(datetime, row["created_at"]),
        stored_at=cast(datetime, row["stored_at"]),
        tier=cast(str, row["tier"]),
        bucket=cast(str, row["bucket"]),
        object_name=cast(str, row["object_name"]),
        move_facts=tuple(move_facts),
    )


class LiveSnapshotReader:
    """`SnapshotReader` with one read-only transaction per public call.

    Every construction states `facts_stamp`.
    """

    def __init__(self, *, store: DatasetStore, facts_stamp: FactsRows) -> None:
        self._store = store
        self._facts_stamp = facts_stamp

    @property
    def facts_stamp(self) -> FactsRows:
        return self._facts_stamp

    @property
    def store(self) -> DatasetStore:
        return self._store

    def with_facts_stamp(self, facts_stamp: str) -> LiveSnapshotReader:
        """A `NO_FACTS` reader stays one."""
        if isinstance(self._facts_stamp, _NoFacts):
            return self
        return LiveSnapshotReader(store=self._store, facts_stamp=facts_stamp)

    def read_version(self, subject_id: str, content_version: str) -> StoredVersion | None:
        with self._store.transaction() as tx:
            row = tx.fetch_one(_VERSION_SQL, (subject_id, content_version))
        if row is None:
            return None
        return _stored_version(row, subject_id=subject_id, content_version=content_version)

    def read_artifact_locations(
        self, subject_id: str, content_version: str
    ) -> list[StoredArtifactLocation]:
        stamp = self._facts_stamp
        with self._store.transaction() as tx:
            return _stored_locations(
                tx, subject_id=subject_id, content_version=content_version, facts_stamp=stamp
            )

    def read_revocation(self, subject_id: str, content_version: str) -> Revocation | None:
        with self._store.transaction() as tx:
            row = tx.fetch_one(
                "SELECT reason, revoked_at FROM datasets.version_revocation "
                "WHERE subject_id = %s AND content_version = %s",
                (subject_id, content_version),
            )
        if row is None:
            return None
        return Revocation(
            reason=cast("str | None", row["reason"]), revoked_at=cast(datetime, row["revoked_at"])
        )

    def artifact_inventoried(self, artifact_digest: str) -> bool:
        with self._store.transaction() as tx:
            row = tx.fetch_one(
                "SELECT 1 AS inventoried FROM datasets.artifact_inventory "
                "WHERE artifact_digest = %s",
                (artifact_digest,),
            )
        return row is not None

    def read_version_state(
        self, subject_id: str, content_version: str, *, revoked_under: Sequence[str] = ()
    ) -> VersionState | None:
        stamp = self._facts_stamp
        with self._store.transaction() as tx:
            state = version_state_in(
                tx,
                subject_id=subject_id,
                content_version=content_version,
                revoked_under=revoked_under,
                facts_stamp=stamp,
            )
            if state is None:
                return None
            return with_inputs_judged(
                tx, state, subject_id=subject_id, content_version=content_version
            )


_INPUT_WITHDRAWN = Revocation(
    reason="a version it was computed from was withdrawn", revoked_at=None
)


def stamped_reader(reader: SnapshotReader, facts_stamp: str) -> SnapshotReader:
    if isinstance(reader, LiveSnapshotReader):
        return reader.with_facts_stamp(facts_stamp)
    return reader


def with_inputs_judged(
    tx: Transaction,
    state: VersionState,
    *,
    subject_id: str,
    content_version: str,
) -> VersionState:
    if state.revocation is not None or not content_version.startswith("ocv_"):
        return state
    frame = (subject_id, content_version)
    refusal = withdrawn_frame(tx, [frame])
    if refusal is None:
        return state
    _, reason = refusal
    if reason == "revoked":
        return replace(state, revocation=_INPUT_WITHDRAWN)
    return replace(state, inputs_unknown=True)


def version_state_in(
    tx: Transaction,
    *,
    subject_id: str,
    content_version: str,
    revoked_under: Sequence[str] = (),
    facts_stamp: FactsRows,
) -> VersionState | None:
    """The version's state in `tx`, without judging a derived frame's inputs (`with_inputs_judged`).

    The version's revocation wins over its base's, and `subject_id` over other ids.
    """
    row = tx.fetch_one(_VERSION_SQL, (subject_id, content_version))
    if row is None:
        return None
    subjects = list(dict.fromkeys((subject_id, *revoked_under)))
    revocations = tx.fetch_all(
        "SELECT subject_id, content_version, reason, revoked_at "
        f"FROM datasets.version_revocation WHERE {revoking_subjects_sql(len(subjects))} "
        "AND content_version IN (%s, %s)",
        (*subjects, content_version, row["base_content_version"]),
    )
    locations = _stored_locations(
        tx, subject_id=subject_id, content_version=content_version, facts_stamp=facts_stamp
    )
    revoked = min(
        revocations,
        key=lambda r: (r["content_version"] != content_version, r["subject_id"] != subject_id),
        default=None,
    )
    revocation = (
        Revocation(
            reason=cast("str | None", revoked["reason"]),
            revoked_at=cast(datetime, revoked["revoked_at"]),
        )
        if revoked is not None
        else None
    )
    return VersionState(
        version=_stored_version(row, subject_id=subject_id, content_version=content_version),
        revocation=revocation,
        locations=locations,
    )


def select_servable_locations(
    locations: Sequence[StoredArtifactLocation], *, now: datetime
) -> list[StoredArtifactLocation]:
    """One location per (digest, rendering), preferring pinned. Renderings can share stored bytes."""
    by_rendering: dict[tuple[str, str], list[StoredArtifactLocation]] = {}
    for location in locations:
        by_rendering.setdefault((location.artifact_digest, location.rendering_key), []).append(
            location
        )

    servable: list[StoredArtifactLocation] = []
    for rendering_locations in by_rendering.values():
        pinned = next((loc for loc in rendering_locations if loc.tier == "pinned"), None)
        if pinned is not None:
            servable.append(pinned)
            continue
        working = next((loc for loc in rendering_locations if loc.tier == "working"), None)
        if working is not None and not working_tier_expired(working.stored_at, now=now):
            servable.append(working)
    return servable


@dataclass(frozen=True)
class ServableVersion:
    version: StoredVersion
    servable: list[StoredArtifactLocation]
    # Working locations past retention.
    aged_out: list[StoredArtifactLocation]

    def servable_digest(self, artifact_digest: str) -> StoredArtifactLocation | None:
        matches = [loc for loc in self.servable if loc.artifact_digest == artifact_digest]
        return next((loc for loc in matches if loc.tier == "pinned"), next(iter(matches), None))


def read_servable_version(
    reader: SnapshotReader,
    *,
    subject_id: str,
    content_version: str,
    now: datetime,
    artifact_digest: str | None = None,
    revoked_under: Sequence[str] = (),
) -> ServableVersion:
    """The version cleared to serve at `now`, from one transaction.

    Raises `SnapshotNotFound`, `SnapshotRevoked`, `SnapshotInputsUnknown` or `ArtifactNotFound`.
    """
    state = reader.read_version_state(subject_id, content_version, revoked_under=revoked_under)
    if state is None:
        raise SnapshotNotFound(id=subject_id, content_version=content_version)
    if state.revocation is not None:
        raise SnapshotRevoked(
            id=subject_id, content_version=content_version, reason=state.revocation.reason
        )
    if state.inputs_unknown:
        raise SnapshotInputsUnknown(id=subject_id, content_version=content_version)
    if artifact_digest is not None and not any(
        location.artifact_digest == artifact_digest for location in state.locations
    ):
        raise ArtifactNotFound(
            id=subject_id, content_version=content_version, artifact_digest=artifact_digest
        )
    servable = select_servable_locations(state.locations, now=now)
    served = {(location.artifact_digest, location.rendering_key) for location in servable}
    return ServableVersion(
        version=state.version,
        servable=servable,
        aged_out=[
            location
            for location in state.locations
            if (location.artifact_digest, location.rendering_key) not in served
        ],
    )


@dataclass(frozen=True)
class ReferenceWrite:
    created_at: datetime
    changed: bool


class ArtifactReferenceWriter(Protocol):
    def claim_reference_unless_revoked(
        self,
        *,
        principal: str,
        artifact_digest: str,
        subject_id: str,
        content_version: str,
        reference_kind: str,
        now: datetime,
        revoked_under: Sequence[str] = (),
    ) -> ReferenceWrite:
        """Insert or reactivate a reference unless a revocation is visible, else raise
        `SnapshotRevoked`.

        A revocation committed later goes unseen. Takes the version's link lock, as every link write
        does, and raises `ArtifactNotFound` for an unlinked digest.
        """
        ...

    def holds_reference(self, *, subject_id: str, content_version: str) -> bool:
        """Live or removed, of any kind but `live_share`, whose writer reads no recipe."""
        ...
