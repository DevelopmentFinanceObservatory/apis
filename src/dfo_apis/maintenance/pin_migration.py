"""`admin migrate-pins`: today's pins become kept v2 versions. It runs once, when Presentation
switches to v2 ids and stops writing v1 pins.

The rows of the pinned canonical frame must mint the old `cv_` under one of v1's two rules, `cv2` on
the frame's hash or `cv1` with the lineage in the trace. The pair's map row is written before any
`hold` or pinned object, so a takedown at any point finds it. A dataset with a block gets no new
version unless the operator accepts the pin, since a corrected source does not correct the pinned
frame. A run that dies leaves staged objects or unkept rows that expire, or a pending keep that
`recover` finishes. A rerun writes nothing for a migrated pin.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from contextlib import ExitStack, suppress
from dataclasses import dataclass, field, replace
from enum import StrEnum
from functools import partial
from typing import Protocol, cast

from dfo_frame_grammar import Frame, frame_sha256, mint_content_version
from dfo_frame_grammar.grammar import FrameError
from dfo_spec_kit.identity import canonicalize
from pyarrow import ArrowException
from pydantic import ValidationError

from dfo_apis.datasets.render.renditions import (
    is_canonical_frame_rendering,
    is_frame1_rendering,
)
from dfo_apis.datasets.serving.builds import keeping
from dfo_apis.datasets.serving.builds.facts import (
    citation_facts,
    coverage_facts,
    dimension_facts,
    files_facts,
    series_entries,
    unit_facts,
    warning_facts,
)
from dfo_apis.datasets.serving.builds.files import (
    FILE_NAMES,
    MEDIA_TYPES,
    NO_ENRICHMENT,
    encode_version_files,
    kept_prefix,
    recorded_file,
)
from dfo_apis.datasets.serving.builds.keeping import Holder
from dfo_apis.datasets.serving.builds.price_basis import native_prices, stored_amounts
from dfo_apis.datasets.serving.builds.publication import fenced_withdrawal
from dfo_apis.datasets.serving.builds.version_units import FROM_CELLS
from dfo_apis.datasets.versions.manifests.manifest import stored_manifest
from dfo_apis.datasets.versions.storage.reference_store import PIN_REFERENCE_KIND
from dfo_apis.maintenance.run_outcome import RunOutcome, shortfall_codes
from dfo_apis.maintenance.served_release import bind_served_release
from dfo_apis.maintenance.upkeep import MaintenanceSettings
from dfo_apis.presentation.frames.pins import (
    PRESENTATION_PIN_REFERENCE_KIND,
    PRESENTATION_PRINCIPAL_PREFIX,
)
from dfo_apis.stores.artifacts.inventory import LiveArtifactInventory
from dfo_apis.stores.artifacts.named import (
    NamedCopies,
    NamedDeletes,
    NamedObjects,
    NamedReads,
    ObjectMissing,
    ObjectNameTaken,
)
from dfo_apis.stores.artifacts.store import LiveArtifactStore, Tier
from dfo_apis.stores.database import pinned_map, v2_versions, write_grants
from dfo_apis.stores.database.build_record import BuildRecord
from dfo_apis.stores.database.pinned_map import PinnedMapping
from dfo_apis.stores.database.provider import close_shared_pool, shared_pool
from dfo_apis.stores.database.store import DatasetStore, LiveDatasetStore
from dfo_apis.stores.database.stored_facts import BuildFacts, stored_facts
from dfo_apis.stores.database.v2_versions import FileFormat, RecordedFile, Version
from dfo_apis.stores.database.version_facts import ManifestFacts
from dfo_apis.stores.database.version_id import base_version_id
from dfo_apis.stores.database.write_grants import WriteGrant
from dfo_apis.stores.dataset_records.snapshot import (
    NO_FACTS,
    LiveSnapshotReader,
    SnapshotReader,
    StoredArtifactLocation,
    StoredVersion,
)
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.materialise.frames.statistics import (
    SeriesStatisticsSink,
    compute_series_statistics_table,
)
from dfo_data_tools.materialise.output.formats import read_canonical_frame
from dfo_data_tools.materialise.vocabulary.continued_series import continued_series_of_trace
from dfo_data_tools.platform.publication.jobs import emit
from dfo_data_tools.platform.telemetry.job_output import failure_text

logger = logging.getLogger(__name__)

MIGRATED_REFERENCE_KINDS = (PIN_REFERENCE_KIND, PRESENTATION_PIN_REFERENCE_KIND)
"""An export's reference keeps an export file and is no pin."""


class Outcome(StrEnum):
    """What the migration did, or would do, with one pinned version."""

    MIGRATED = "migrated"
    ALREADY_MIGRATED = "already_migrated"
    DERIVED_FRAME = "derived_frame"
    DERIVED_RENDERING = "derived_rendering"
    NO_MANIFEST_FACTS = "no_manifest_facts"
    REVOKED = "revoked"
    DATASET_UNMAPPED = "dataset_unmapped"
    HOLDER_GONE = "holder_gone"
    OBJECTS_MISSING = "objects_missing"
    FRAME1_ONLY = "frame1_only"
    ROWS_UNPROVEN = "rows_unproven"
    WITHDRAWN = "withdrawn"
    DATASET_BLOCKED = "dataset_blocked"
    MAPPING_CONFLICT = "mapping_conflict"
    KEEP_IN_FLIGHT = "keep_in_flight"
    KEEP_FAILED = "keep_failed"
    ERROR = "error"


SKIPPED = frozenset(Outcome) - {Outcome.MIGRATED, Outcome.ALREADY_MIGRATED}
"""`WITHDRAWN` alone writes, outside a dry run: the pair's map row and v1 revocation."""

FAILED = frozenset(
    {Outcome.MAPPING_CONFLICT, Outcome.KEEP_IN_FLIGHT, Outcome.KEEP_FAILED, Outcome.ERROR}
)
"""A map row naming another target is an inconsistency in the store, and a keep in flight leaves the
pin for a rerun.
"""

OUT_OF_SCOPE = frozenset({Outcome.REVOKED, Outcome.WITHDRAWN, Outcome.HOLDER_GONE})
"""The skips that leave nothing to keep."""

NO_PINS = "no_pins"
ID_MAP_EMPTY = "id_map_empty"

READ_FORMATS: frozenset[FileFormat] = frozenset({"parquet", "data", "csv", "codes"})
CITED_FRAMES_HOLDER = Holder(kind="pin", id="cited-frames")
"""A `pin` `hold` row is permanent until takedown, so the version has no `expires_at` while it
stands.
"""


@dataclass(frozen=True)
class Pin:
    """A version record with live pin references: each reference's kind and principal."""

    subject_id: str
    content_version: str
    references: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class Skipped:
    subject_id: str
    content_version: str
    outcome: Outcome
    detail: str
    blocked: Mapping[str, object] | None = None


@dataclass
class PinMigration:
    outcomes: dict[Outcome, int] = field(default_factory=lambda: dict.fromkeys(Outcome, 0))
    holds_placed: int = 0
    holders_gone: int = 0
    skipped: list[Skipped] = field(default_factory=list)
    spec_v1_mappings: int = 0

    @property
    def failed(self) -> int:
        return sum(self.outcomes[outcome] for outcome in FAILED)

    def outcome(self, *, accepted: Iterable[str] = ()) -> RunOutcome:
        """Raises:
        ValueError: `accepted` names a code that cannot be accepted.
        """
        done = {Outcome.MIGRATED, Outcome.ALREADY_MIGRATED}
        refusals: list[str] = []
        if not sum(self.outcomes.values()):
            refusals.append(NO_PINS)
        if self.outcomes[Outcome.DATASET_UNMAPPED] and not self.spec_v1_mappings:
            refusals.append(ID_MAP_EMPTY)
        return RunOutcome(
            task="migrate-pins",
            found=sum(self.outcomes.values()),
            completed=sum(self.outcomes[outcome] for outcome in done),
            left={
                outcome.value: count
                for outcome, count in self.outcomes.items()
                if outcome not in done
            },
            out_of_scope=frozenset(outcome.value for outcome in OUT_OF_SCOPE),
            refusals=tuple(refusals),
            accepted=shortfall_codes(accepted),
        )


class PinSkipped(Exception):
    """A pin left on the v1 path, with its outcome and evidence."""

    def __init__(
        self, outcome: Outcome, detail: str, *, blocked: Mapping[str, object] | None = None
    ) -> None:
        super().__init__(detail)
        self.blocked = blocked
        self.outcome = outcome
        self.detail = detail


@dataclass(frozen=True)
class PinBasis:
    stored: StoredVersion
    facts: ManifestFacts
    dataset_id: str
    holders: tuple[Holder, ...]
    holders_gone: int


@dataclass(frozen=True)
class PlannedKeep:
    version: Version
    holders: tuple[Holder, ...]
    mapping: PinnedMapping
    holders_gone: int


def live_pins(store: DatasetStore) -> list[Pin]:
    with store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT DISTINCT subject_id, content_version, reference_kind, principal "
            "FROM datasets.artifact_reference "
            "WHERE removed_at IS NULL AND reference_kind = ANY(%s) "
            "ORDER BY subject_id, content_version, reference_kind, principal",
            (list(MIGRATED_REFERENCE_KINDS),),
        )
    pins: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for row in rows:
        key = (cast(str, row["subject_id"]), cast(str, row["content_version"]))
        pins.setdefault(key, []).append(
            (cast(str, row["reference_kind"]), cast(str, row["principal"]))
        )
    return [
        Pin(subject_id=subject, content_version=version, references=tuple(references))
        for (subject, version), references in pins.items()
    ]


def spec_v1_mappings(store: DatasetStore) -> int:
    with store.transaction() as tx:
        row = tx.fetch_one("SELECT count(*) AS n FROM datasets.id_map WHERE kind = 'spec_v1'")
    return 0 if row is None else cast(int, row["n"])


def component_ids(pins: Iterable[Pin]) -> list[str]:
    return sorted(
        {
            principal.removeprefix(PRESENTATION_PRINCIPAL_PREFIX)
            for pin in pins
            for kind, principal in pin.references
            if kind == PRESENTATION_PIN_REFERENCE_KIND
            and principal.startswith(PRESENTATION_PRINCIPAL_PREFIX)
        }
    )


@dataclass(frozen=True)
class BlockAccepts:
    task: str
    reasons: Mapping[tuple[str, str], str]
    dry_run: bool
    _matched: set[tuple[str, str]] = field(default_factory=set)

    def take(self, mapping: PinnedMapping, refusal: keeping.DatasetBlocked) -> bool:
        """Only the blocks logged here are accepted."""
        pair = (mapping.old_dataset, mapping.old_version)
        if pair not in self.reasons:
            return False
        self._matched.add(pair)
        self._emit("datasets_blocked_import_accepted", pair, **refusal.fields)
        return True

    def emit_unmatched(self) -> None:
        for pair in self.reasons:
            if pair not in self._matched:
                self._emit("datasets_blocked_import_accept_unmatched", pair)

    def _emit(self, event: str, pair: tuple[str, str], **fields: object) -> None:
        emit(
            event,
            severity="WARNING",
            task=self.task,
            subject_id=pair[0],
            content_version=pair[1],
            reason=self.reasons[pair],
            dry_run=self.dry_run,
            **fields,
        )


def migrate_pins(
    store: DatasetStore,
    *,
    snapshots: SnapshotReader,
    pinned: NamedReads,
    working: NamedReads,
    working_writes: WorkingWrites,
    copies: NamedCopies,
    missing_components: Callable[[Sequence[str]], Collection[str]],
    dry_run: bool = False,
    accept_blocked: Mapping[tuple[str, str], str] | None = None,
) -> PinMigration:
    """Keep every live pin as a v2 version and count each pin's outcome. An error is counted and the
    run goes on. A pin whose version a takedown withdrew after its keep counts as `withdrawn`.
    """
    pins = live_pins(store)
    gone = frozenset(missing_components(component_ids(pins)))
    migration = PinMigration(spec_v1_mappings=spec_v1_mappings(store))
    accepts = BlockAccepts("migrate-pins", accept_blocked or {}, dry_run=dry_run)
    for pin in pins:
        try:
            planned, encoded = _plan(store, pin, snapshots=snapshots, pinned=pinned, gone=gone)
            outcome, placed = keep_planned(
                store,
                planned,
                copies=copies,
                dry_run=dry_run,
                working=working,
                working_writes=working_writes,
                accepts=accepts,
                stage_files=partial(
                    place_kept_files, working, working_writes, planned.version.files, encoded
                ),
            )
        except PinSkipped as skip:
            migration.outcomes[skip.outcome] += 1
            migration.skipped.append(
                Skipped(
                    pin.subject_id,
                    pin.content_version,
                    skip.outcome,
                    skip.detail,
                    blocked=skip.blocked,
                )
            )
            continue
        except Exception as exc:
            logger.exception("migrating the pin %s@%s raised", pin.subject_id, pin.content_version)
            migration.outcomes[Outcome.ERROR] += 1
            migration.skipped.append(
                Skipped(
                    pin.subject_id,
                    pin.content_version,
                    Outcome.ERROR,
                    failure_text(exc),
                )
            )
            continue
        migration.holds_placed += placed
        if outcome is Outcome.MIGRATED and _withdrawn_since(store, planned.version.version_id):
            # A takedown committed after the keep and revoked the pair through its map row.
            migration.outcomes[Outcome.WITHDRAWN] += 1
            migration.skipped.append(
                Skipped(
                    pin.subject_id,
                    pin.content_version,
                    Outcome.WITHDRAWN,
                    f"{planned.version.version_id} was withdrawn during its keep",
                )
            )
            continue
        migration.outcomes[outcome] += 1
        if outcome is Outcome.MIGRATED:
            migration.holders_gone += planned.holders_gone
    accepts.emit_unmatched()
    return migration


def _withdrawn_since(store: DatasetStore, version_id: str) -> bool:
    with store.transaction() as tx:
        return v2_versions.get_withdrawal(tx, version_id) is not None


def _plan(
    store: DatasetStore,
    pin: Pin,
    *,
    snapshots: SnapshotReader,
    pinned: NamedReads,
    gone: Collection[str],
) -> tuple[PlannedKeep, dict[FileFormat, bytes]]:
    """Raises:
    PinSkipped: the pin is left on the v1 path.
    """
    basis = pin_basis(store, pin, snapshots=snapshots, gone=gone)
    locations = snapshots.read_artifact_locations(pin.subject_id, pin.content_version)
    location, data = pinned_frame(locations, pinned)
    frame, rows_sha256 = proven_rows(data, stored=basis.stored, source=location.object_name)
    encoded = kept_files(frame)
    version_id = base_version_id(dataset_id=basis.dataset_id, rows_sha256=rows_sha256)
    files = recorded_kept_files(version_id, encoded)
    return planned_keep(pin, basis, frame, rows_sha256=rows_sha256, files=files), encoded


def kept_files(frame: Frame) -> dict[FileFormat, bytes]:
    """The named Parquet is left out, since it needs a graph read, so the version answers its
    `parquet` data as not ready.
    """
    return encode_version_files(
        lambda: iter((frame,)), enrichment=NO_ENRICHMENT, formats=("parquet", "csv")
    )


def recorded_kept_files(
    version_id: str, encoded: Mapping[FileFormat, bytes]
) -> dict[FileFormat, RecordedFile]:
    """Each file is in a directory named by its hash, so a re-encoding never meets an earlier
    stage's object and `build_token` changes with every rewrite.
    """
    prefix = kept_prefix(version_id)
    return {
        file_format: recorded_file(
            f"{prefix}{hashlib.sha256(data).hexdigest()[:16]}/{FILE_NAMES[file_format]}", data
        )
        for file_format, data in encoded.items()
    }


def place_kept_files(
    reads: NamedReads,
    writes: NamedObjects,
    files: Mapping[FileFormat, RecordedFile],
    encoded: Mapping[FileFormat, bytes],
    grant: WriteGrant,
) -> None:
    """An object with the recorded SHA-256 is kept, so a stopped run is finished by the next.

    Raises:
        KeptFileDiffers: An object under the name has other bytes or is a takedown's tombstone.
    """
    for file_format, data in encoded.items():
        recorded = files[file_format]
        try:
            with writes.create(
                recorded.object_name, grant=grant, content_type=MEDIA_TYPES[file_format]
            ) as sink:
                sink.write(data)
        except ObjectNameTaken:
            try:
                placed = reads.read(recorded.object_name)
            except ObjectMissing:
                raise KeptFileDiffers(reads.bucket, recorded.object_name) from None
            if hashlib.sha256(placed).hexdigest() != recorded.sha256:
                raise KeptFileDiffers(reads.bucket, recorded.object_name) from None


class KeptFileDiffers(Exception):
    """Every rerun fails the same way until an operator deletes the object."""

    def __init__(self, bucket: str, object_name: str) -> None:
        super().__init__(
            f"gs://{bucket}/{object_name} has other bytes than the kept file; an operator "
            "deletes that object, then a rerun keeps the version"
        )
        self.bucket = bucket
        self.object_name = object_name


def pin_basis(
    store: DatasetStore, pin: Pin, *, snapshots: SnapshotReader, gone: Collection[str]
) -> PinBasis:
    """Raises:
    PinSkipped: with the outcome and evidence.
    """
    basis = record_basis(
        store, subject_id=pin.subject_id, content_version=pin.content_version, snapshots=snapshots
    )
    holders, holders_gone = pin_holders(pin, gone=gone)
    if not holders:
        raise PinSkipped(
            Outcome.HOLDER_GONE, f"none of its {holders_gone} components has a component row"
        )
    return replace(basis, holders=holders, holders_gone=holders_gone)


def record_basis(
    store: DatasetStore, *, subject_id: str, content_version: str, snapshots: SnapshotReader
) -> PinBasis:
    """Raises:
    PinSkipped: with the outcome and evidence.
    """
    if not subject_id.startswith("spec_"):
        raise PinSkipped(Outcome.DERIVED_FRAME, f"{subject_id} is not a dataset spec_ id")
    stored = snapshots.read_version(subject_id, content_version)
    if stored is None or not isinstance(stored.facts, ManifestFacts):
        raise PinSkipped(Outcome.NO_MANIFEST_FACTS, "the version record stores no manifest facts")
    if stored.base_content_version is not None:
        raise PinSkipped(
            Outcome.DERIVED_RENDERING,
            f"a rendering derived from {stored.base_content_version}",
        )
    if snapshots.read_revocation(subject_id, content_version) is not None:
        raise PinSkipped(Outcome.REVOKED, "the version is revoked")
    return PinBasis(
        stored=stored,
        facts=stored.facts,
        dataset_id=_dataset_of(store, subject_id),
        holders=(),
        holders_gone=0,
    )


def _lineage_content_version(rows_sha256: str, trace: Mapping[str, object]) -> str | None:
    """`None` for a trace that lacks a member rule `cv1` hashes, or that states more than one
    conversion.
    """
    try:
        document: dict[str, object] = {
            "identity_version": "cv1",
            "frame_sha256": rows_sha256,
            "graph_revision": trace["graph_revision"],
            "source_revisions": _members(
                trace.get("source_revisions") or (), ("source", "revision")
            ),
            "facets": _members(trace["mint_facets"], ("axis", "ref", "basis")),
        }
        if trace.get("conversion") is not None:
            (entry,) = cast("Sequence[Mapping[str, object]]", trace["conversion"])
            members = ["recipe", "rate_table_version"]
            if "deflator_table_version" in entry:
                members.append("deflator_table_version")
            document["conversion"] = {member: entry[member] for member in members}
        canonical = canonicalize(document)
    except (KeyError, TypeError, ValueError):
        return None
    return f"cv_{hashlib.sha256(canonical).hexdigest()[:32]}"


def _members(entries: object, members: tuple[str, ...]) -> list[dict[str, object]]:
    listed = cast("Iterable[Mapping[str, object]]", entries)
    return sorted(
        ({member: entry[member] for member in members} for entry in listed),
        key=lambda entry: cast(str, entry[members[0]]),
    )


def proven_rows(data: bytes, *, stored: StoredVersion, source: str) -> tuple[Frame, str]:
    """The frame and its `rows_sha256`, which must give the old `cv_` under one of the two rules.

    Raises:
        PinSkipped: `rows_unproven`.
    """
    try:
        frame = read_canonical_frame(data)
    except (FrameError, ArrowException, OSError) as exc:
        raise PinSkipped(
            Outcome.ROWS_UNPROVEN,
            f"{source} does not read as a canonical frame: {type(exc).__name__}",
        ) from None
    rows_sha256 = frame_sha256(frame)
    minted = [mint_content_version(frame_sha256=rows_sha256)]
    if isinstance(stored.facts, ManifestFacts):
        with_lineage = _lineage_content_version(rows_sha256, stored.facts.trace)
        if with_lineage is not None:
            minted.append(with_lineage)
    if stored.content_version not in minted:
        raise PinSkipped(
            Outcome.ROWS_UNPROVEN,
            f"the rows of {source} hash to {rows_sha256}, which mints {' or '.join(minted)}",
        )
    return frame, rows_sha256


def planned_keep(
    pin: Pin,
    basis: PinBasis,
    frame: Frame,
    *,
    rows_sha256: str,
    files: Mapping[FileFormat, RecordedFile],
) -> PlannedKeep:
    facts = basis.facts
    version = Version(
        version_id=base_version_id(dataset_id=basis.dataset_id, rows_sha256=rows_sha256),
        dataset_id=basis.dataset_id,
        built_at=facts.prepared_at,
        read_at=facts.prepared_at,
        release=None,
        release_read_at=facts.prepared_at,
        facts=pinned_facts(
            basis.stored, frame, dataset_id=basis.dataset_id, rows_sha256=rows_sha256, files=files
        ),
        files=files,
        manifest=BuildRecord.of(facts).document,
    )
    mapping = PinnedMapping(
        old_dataset=pin.subject_id,
        old_version=pin.content_version,
        dataset_id=basis.dataset_id,
        new_version=version.version_id,
        support="rows_equal",
    )
    return PlannedKeep(
        version=version, holders=basis.holders, mapping=mapping, holders_gone=basis.holders_gone
    )


def _dataset_of(store: DatasetStore, subject: str) -> str:
    """Raises:
    PinSkipped: `dataset_unmapped`.
    """
    with store.transaction() as tx:
        mapping = v2_versions.get_id_mapping(tx, subject)
        if mapping is not None and mapping.kind == "spec_v1":
            return mapping.new_id
        if v2_versions.registered_identity_version(tx, subject) == "2":
            return subject
    raise PinSkipped(
        Outcome.DATASET_UNMAPPED,
        f"{subject} has no spec_v1 mapping and no identity version 2 registration",
    )


def pin_holders(pin: Pin, *, gone: Collection[str]) -> tuple[tuple[Holder, ...], int]:
    holders: list[Holder] = []
    missing = 0
    for kind, principal in pin.references:
        if kind == PIN_REFERENCE_KIND:
            holders.append(Holder(kind="pin", id=principal))
            continue
        component = principal.removeprefix(PRESENTATION_PRINCIPAL_PREFIX)
        if component == principal or component in gone:
            missing += 1
            continue
        holders.append(Holder(kind="component", id=component))
    return tuple(dict.fromkeys(holders)), missing


def pinned_frame(
    locations: Sequence[StoredArtifactLocation], pinned: NamedReads
) -> tuple[StoredArtifactLocation, bytes]:
    """Raises:
    PinSkipped: `frame1_only` or `objects_missing`.
    """
    in_pinned = [location for location in locations if location.tier == Tier.pinned.value]
    canonical = next(
        (link for link in in_pinned if is_canonical_frame_rendering(link.rendering)), None
    )
    if canonical is None:
        if any(is_frame1_rendering(link.rendering) for link in in_pinned):
            raise PinSkipped(
                Outcome.FRAME1_ONLY,
                "the pinned frame is a frame1 document alone. `backfill-frame1` in the build that "
                "serves v1 and v2 converts it, and this build has no command for it",
            )
        raise PinSkipped(Outcome.OBJECTS_MISSING, "no canonical frame is in the pinned bucket")
    try:
        data = pinned.read(canonical.object_name)
    except ObjectMissing:
        raise PinSkipped(
            Outcome.OBJECTS_MISSING, f"gs://{pinned.bucket}/{canonical.object_name} has gone"
        ) from None
    if "sha256:" + hashlib.sha256(data).hexdigest() != canonical.artifact_digest:
        raise PinSkipped(
            Outcome.OBJECTS_MISSING,
            f"gs://{pinned.bucket}/{canonical.object_name} has other bytes than its digest",
        )
    return canonical, data


def pinned_facts(
    stored: StoredVersion,
    frame: Frame,
    *,
    dataset_id: str,
    rows_sha256: str,
    files: Mapping[FileFormat, RecordedFile],
) -> dict[str, object]:
    """Read with no graph read."""
    facts = stored.facts
    assert isinstance(facts, ManifestFacts)
    manifest = stored_manifest(stored)
    prices = native_prices(
        dataset_id,
        identity=cast("Mapping[str, object]", facts.definition.get("identity") or {}),
        trace=facts.trace,
        code_index=get_index(),
    )
    sink = SeriesStatisticsSink(continuing=continued_series_of_trace(facts.trace))
    sink.write(compute_series_statistics_table(frame))
    statistics = sink.finish()
    series = series_entries(
        statistics.data,
        fields={},
        price_basis=lambda _stat_var: None,
        continuing=continued_series_of_trace(facts.trace),
    )
    return stored_facts(
        rows_sha256=rows_sha256,
        coverage=coverage_facts(
            manifest,
            series=statistics.figures.series,
            judged=facts.incomplete_after is not None,
            span=statistics.figures.span,
        ),
        series=series,
        unit=unit_facts(statistics.data, fields={}, units=FROM_CELLS),
        citation=citation_facts(manifest),
        files=files_facts(files),
        dimensions=dimension_facts(manifest),
        warnings=warning_facts(manifest) if manifest.warnings else (),
        build=BuildFacts(amounts=stored_amounts(prices)),
    )


def missing_objects(
    row: v2_versions.Version, bucket: NamedReads, formats: Collection[FileFormat] = READ_FORMATS
) -> list[str]:
    """A tombstone reads as no object."""
    return sorted(
        recorded.object_name
        for format_, recorded in row.files.items()
        if format_ in formats and not bucket.exists(recorded.object_name)
    )


def keep_planned(
    store: DatasetStore,
    planned: PlannedKeep,
    *,
    copies: NamedCopies,
    dry_run: bool,
    working: NamedReads,
    working_writes: WorkingWrites,
    stage_files: Callable[[WriteGrant], None],
    accepts: BlockAccepts,
) -> tuple[Outcome, int]:
    """Keep `planned`, or with `dry_run` only judge it.

    The pair's map row is written before any `hold` or pinned object. A built or kept version of the
    same `cv_` is kept from its files, unless it expired or lost an object: then the proven files
    replace it.

    Raises:
        PinSkipped: the pin cannot be kept, with its outcome.
    """
    version, mapping = planned.version, planned.mapping
    with store.transaction() as tx:
        # Read before the withdrawal: a takedown writes both at once, so a run that sees the block
        # sees the withdrawal, and revokes a pair whose version went.
        refusal = keeping.import_refusal(
            tx, version.dataset_id, sources=keeping.sources_read(version)
        )
        row = v2_versions.get_version(tx, version.version_id)
        withdrawal = v2_versions.get_withdrawal(tx, version.version_id)
        held = {
            Holder(kind=hold.holder_kind, id=hold.holder_id)
            for hold in v2_versions.live_holds(tx, version.version_id)
        }
        mapped = pinned_map.get_pinned_mapping(tx, mapping.old_dataset, mapping.old_version)
        now = v2_versions.database_now(tx)
    if withdrawal is not None:
        if not dry_run:
            # The pair maps to a withdrawn version, so the map row and its revocation are written
            # together.
            with suppress(keeping.MappingConflict, keeping.VersionWithdrawn):
                map_pair(store, mapping)
        raise PinSkipped(Outcome.WITHDRAWN, f"{version.version_id} is withdrawn")
    if mapped is not None and mapped != mapping:
        raise PinSkipped(
            Outcome.MAPPING_CONFLICT,
            f"the pinned map has {mapping.old_dataset}@{mapping.old_version} "
            f"as {mapped.new_version}",
        )
    if (
        row is not None
        and row.kept_at is not None
        and held.issuperset(planned.holders)
        and mapped is not None
    ):
        return Outcome.ALREADY_MIGRATED, 0
    accepted_blocks: Collection[tuple[str, str]] = ()
    if refusal is not None and (
        row is None
        or (row.expires_at is not None and row.expires_at <= now)
        or (row.kept_at is None and missing_objects(row, working))
    ):
        if not accepts.take(mapping, refusal):
            raise PinSkipped(Outcome.DATASET_BLOCKED, failure_text(refusal), blocked=refusal.fields)
        accepted_blocks = refusal.pairs
    if dry_run:
        return Outcome.MIGRATED, 0
    stage_and_keep = partial(
        _stage_and_keep,
        store,
        planned,
        copies=copies,
        working_writes=working_writes,
        stage_files=stage_files,
        accepted_blocks=accepted_blocks,
    )
    try:
        if row is None or (row.expires_at is not None and row.expires_at <= now):
            return Outcome.MIGRATED, stage_and_keep()
        map_pair(store, mapping)
        placed = 0
        try:
            for holder in planned.holders:
                kept_built = keeping.keep(
                    store, copies, version_id=version.version_id, holder=holder
                )
                placed += kept_built.placed
        except keeping.VersionExpired:
            # The row expired or lost an object since it was read, so the proven files replace its
            # build.
            return Outcome.MIGRATED, stage_and_keep(lost=row.files)
    except keeping.VersionWithdrawn:
        raise PinSkipped(Outcome.WITHDRAWN, f"{version.version_id} is withdrawn") from None
    except keeping.PairRevoked as exc:
        raise PinSkipped(Outcome.REVOKED, failure_text(exc)) from None
    except keeping.DatasetBlocked as exc:
        raise PinSkipped(Outcome.DATASET_BLOCKED, failure_text(exc), blocked=exc.fields) from None
    except keeping.MappingConflict:
        raise PinSkipped(
            Outcome.MAPPING_CONFLICT,
            f"the pinned map has {mapping.old_dataset}@{mapping.old_version} elsewhere",
        ) from None
    except KeepInFlight as exc:
        raise PinSkipped(Outcome.KEEP_IN_FLIGHT, failure_text(exc)) from None
    except (
        keeping.VersionExpired,
        keeping.KeepUnfinished,
        keeping.DatasetUnregistered,
        KeptFileDiffers,
    ) as exc:
        logger.warning("the keep of %s failed", version.version_id, exc_info=True)
        raise PinSkipped(Outcome.KEEP_FAILED, failure_text(exc)) from None
    return Outcome.MIGRATED, placed


def map_pair(store: DatasetStore, mapping: PinnedMapping) -> None:
    """Write the pinned map row of the pair under the retention lock, the version's write lock and
    its row lock.

    Takedown takes the retention lock exclusive, so of the two the second to commit writes the v1
    revocation. An existing row naming the same version stays as it is.

    Raises:
        keeping.MappingConflict, keeping.VersionWithdrawn, keeping.PairRevoked
    """
    version_id = mapping.new_version
    with store.transaction() as tx:
        v2_versions.lock_retention(tx)
        write_grants.lock_version_writes(tx, [version_id])
        withdrawal = v2_versions.lock_version(tx, version_id).withdrawal
        if not pinned_map.insert_pinned_mapping(tx, mapping):
            existing = pinned_map.get_pinned_mapping(tx, mapping.old_dataset, mapping.old_version)
            if existing is None or _target(existing) != _target(mapping):
                raise keeping.MappingConflict(mapping)
        if withdrawal is not None:
            pinned_map.revoke_pinned_pairs(tx, version_id, reason=withdrawal.reason)
        else:
            keeping.refuse_revoked(tx, mapping)
    if withdrawal is not None:
        raise keeping.VersionWithdrawn(version_id, withdrawal.replaced_by, reason=withdrawal.reason)


def _target(mapping: PinnedMapping) -> tuple[str, str]:
    return mapping.dataset_id, mapping.new_version


def _stage_and_keep(
    store: DatasetStore,
    planned: PlannedKeep,
    *,
    copies: NamedCopies,
    working_writes: WorkingWrites,
    stage_files: Callable[[WriteGrant], None],
    lost: Mapping[FileFormat, RecordedFile] | None = None,
    accepted_blocks: Collection[tuple[str, str]] = (),
) -> int:
    """No `hold` or pinned object exists before the version row and its map row commit together.

    Raises:
        keeping.VersionWithdrawn, keeping.PairRevoked, KeepInFlight, KeptFileDiffers
    """
    version = planned.version
    try:
        grant = register_working(store, working_writes, version.version_id, version.files)
        try:
            stage_files(grant)
        except KeptFileDiffers:
            withdrawal = fenced_withdrawal(store, version.version_id)
            if withdrawal is None:
                raise
            raise keeping.VersionWithdrawn(
                version.version_id, withdrawal.replaced_by, reason=withdrawal.reason
            ) from None
    except keeping.VersionWithdrawn:
        # The pair maps to a withdrawn version, so v1 stops serving it.
        with suppress(keeping.MappingConflict, keeping.VersionWithdrawn):
            map_pair(store, planned.mapping)
        raise
    keeping.store_in_place(
        store,
        version=version,
        mapping=planned.mapping,
        lost=lost,
        accepted_blocks=accepted_blocks,
    )
    placed = 0
    for holder in planned.holders:
        placed += keeping.keep(store, copies, version_id=version.version_id, holder=holder).placed
    return placed


class WorkingWrites(NamedObjects, NamedDeletes, Protocol):
    """The working bucket's creates and deletes."""


class KeepInFlight(Exception):
    """A keep is copying the version's working objects, so they are not renewed or written."""

    def __init__(self, version_id: str) -> None:
        super().__init__(f"a keep of {version_id} is copying its working objects; a rerun takes it")
        self.version_id = version_id


def register_working(
    store: DatasetStore,
    working_writes: WorkingWrites,
    version_id: str,
    files: Mapping[FileFormat, RecordedFile],
) -> WriteGrant:
    """Register the working-tier names of `files` in a separate transaction, then under the
    version's write lock delete and renew stale names, so the next placement gets a full
    `expires_at`.

    No object call runs under the retention lock. A takedown waits on the write lock while the
    deletes run.

    Raises:
        keeping.VersionWithdrawn: The registration meets a withdrawal.
        KeepInFlight: The version has a live `hold` row.
    """
    names = [recorded.object_name for recorded in files.values()]
    with store.transaction() as tx:
        grant = write_grants.register(tx, version_id, "working", names)
    if isinstance(grant, v2_versions.Withdrawal):
        raise keeping.VersionWithdrawn(version_id, grant.replaced_by, reason=grant.reason)
    with store.transaction() as tx:
        write_grants.lock_version_writes(tx, [version_id])
        withdrawal = v2_versions.get_withdrawal(tx, version_id)
        if withdrawal is not None:
            raise keeping.VersionWithdrawn(
                version_id, withdrawal.replaced_by, reason=withdrawal.reason
            )
        if v2_versions.live_holds(tx, version_id):
            raise KeepInFlight(version_id)
        for name in write_grants.renew_stale(
            tx, version_id, "working", names, older_than=keeping.IMPORTED_OBJECT_LIFETIME
        ):
            working_writes.delete(name)
    return grant


def migrate_pins_command(
    *,
    dry_run: bool,
    accept_shortfalls: Sequence[str] | None = None,
    accept_blocked: Sequence[tuple[str, str, str]] | None = None,
) -> int:
    """Exits 0 only when every pin left is out of scope or accepted and no refusal stands."""
    # Presentation is another surface's store, so its modules load for this task alone.
    from dfo_apis.presentation.reads.withdrawn import refusing_withdrawn
    from dfo_apis.presentation.store import provider as presentation_provider
    from dfo_apis.presentation.store.revisions import LivePresentationStore

    try:
        settings = MaintenanceSettings()
        accepted = shortfall_codes(accept_shortfalls or ())
    except (ValidationError, ValueError) as exc:
        emit(
            "datasets_maintenance_failed",
            severity="ERROR",
            task="migrate-pins",
            error=failure_text(exc),
        )
        return 1
    with ExitStack() as stores:
        if not bind_served_release(stores, task="migrate-pins"):
            return 1
        store = LiveDatasetStore(connections=shared_pool())
        stores.callback(close_shared_pool)
        presentation = LivePresentationStore(
            store=LiveDatasetStore(connections=presentation_provider.shared_pool()),
            check=refusing_withdrawn(store),
        )
        stores.callback(presentation_provider.close_shared_pool)
        artifacts = LiveArtifactStore(
            buckets={
                Tier.working: settings.artifact_bucket_working,
                Tier.pinned: settings.artifact_bucket_pinned,
            },
            inventory=LiveArtifactInventory(store=store),
        )
        try:
            migration = migrate_pins(
                store,
                snapshots=LiveSnapshotReader(store=store, facts_stamp=NO_FACTS),
                pinned=artifacts.named_objects(Tier.pinned),
                working=artifacts.named_objects(Tier.working),
                working_writes=artifacts.named_objects(Tier.working),
                copies=artifacts.named_copies(source=Tier.working, target=Tier.pinned),
                missing_components=lambda ids: presentation.list_orphaned_presentation_references(
                    referenced_component_ids=ids
                ),
                dry_run=dry_run,
                accept_blocked=blocked_accepts(accept_blocked),
            )
        except Exception as exc:
            logger.exception("migrating the pins failed")
            emit(
                "datasets_maintenance_failed",
                severity="ERROR",
                task="migrate-pins",
                error=failure_text(exc),
            )
            return 1
    return report_migration(migration, dry_run=dry_run, accepted=accepted)


def blocked_accepts(
    entries: Sequence[tuple[str, str, str]] | None,
) -> dict[tuple[str, str], str]:
    return {(dataset_id, version_id): reason for dataset_id, version_id, reason in entries or ()}


def report_migration(migration: PinMigration, *, dry_run: bool, accepted: Iterable[str]) -> int:
    run = migration.outcome(accepted=accepted)
    for skipped in migration.skipped:
        emit(
            "datasets_pin_unmigrated",
            severity="WARNING",
            subject_id=skipped.subject_id,
            content_version=skipped.content_version,
            outcome=skipped.outcome.value,
            detail=skipped.detail,
            **({} if skipped.blocked is None else skipped.blocked),
        )
    run.emit_shortfalls()
    emit(
        "datasets_pins_migrated",
        severity="ERROR"
        if run.exit_code
        else "WARNING"
        if run.completed < run.found or run.covered
        else "INFO",
        dry_run=dry_run,
        holds_placed=migration.holds_placed,
        holders_gone=migration.holders_gone,
        **{outcome.value: count for outcome, count in migration.outcomes.items()},
        **run.summary_fields(),
    )
    return run.exit_code


__all__ = [
    "CITED_FRAMES_HOLDER",
    "FAILED",
    "ID_MAP_EMPTY",
    "MIGRATED_REFERENCE_KINDS",
    "NO_PINS",
    "OUT_OF_SCOPE",
    "READ_FORMATS",
    "SKIPPED",
    "BlockAccepts",
    "KeepInFlight",
    "KeptFileDiffers",
    "Outcome",
    "Pin",
    "PinBasis",
    "PinMigration",
    "PinSkipped",
    "PlannedKeep",
    "Skipped",
    "WorkingWrites",
    "blocked_accepts",
    "component_ids",
    "keep_planned",
    "kept_files",
    "live_pins",
    "map_pair",
    "migrate_pins",
    "migrate_pins_command",
    "missing_objects",
    "pin_basis",
    "pin_holders",
    "pinned_facts",
    "pinned_frame",
    "place_kept_files",
    "planned_keep",
    "proven_rows",
    "record_basis",
    "recorded_kept_files",
    "register_working",
    "report_migration",
    "spec_v1_mappings",
]
