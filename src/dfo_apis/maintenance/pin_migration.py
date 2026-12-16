"""`datasets-maintenance admin migrate-pins`: today's pins become kept v2 versions. It runs
once, when Presentation switches to v2 ids and stops writing v1 pins.

A pin is a version record's set of live `artifact_reference` rows of kind `pin` (the datasets
pin door's) or `presentation_draft` (a Presentation component's, whose principal is
`presentation:<component_id>`). Each pinned version gets, through an in-place keep
(`keeping.claim_in_place`, then `keeping.keep_in_place`), a v2 version row kept in place with a
file job for its xlsx and its bundle, a `hold` row for each holder that made a pin, `pin` with
the reference's
principal or `component` with the component id, and a `pinned_version_map` row with support
`rows_equal` from the v1 pair (old dataset, old `cv_`) to the kept one, which `/v2` answers
with a `308` (`dfo_apis.v2.known.resolve_version`). Two v1 datasets with the same rows share
an old `cv_`, and each pair maps to a kept version of that pair's dataset.

The kept `cv_` is the one a v2 build of the same rows mints (`version_id.base_version_id`):
the dataset the id map has for the old `spec_` id with kind `spec_v1`, or the old id itself
when the registry records it at identity version 2, and `rows_sha256`, the hash of the pinned
canonical frame's rows (`dfo_frame_grammar.frame_sha256`). The old `cv_` must be minted from
that hash (`mint_content_version`), so the bytes are the rows the old id names. Its files are
the canonical Parquet and the CSV of those rows, written by the writers a v2 build uses
(`files.encode_version_files`) to the pinned bucket under `{cv}/kept/` (`files.kept_prefix`),
create-only, after the claim's `hold` rows commit and before `kept_at` is set; an object an
earlier run placed there with the same bytes is kept. No graph is read, so the CSV's enrichment columns are empty (`files.NO_ENRICHMENT`). The
v1 pinned object and its `artifact_location` row stay with v1. Its facts are those the pinned rows and the v1 record
give without a graph read: `rows_sha256`, `coverage`, `series` (each labelled by its node ids),
`series_total`, `citation`, `dimensions` and `warnings`. Its `manifest` is the v1 record's
facts, its `built_at`, `read_at` and `release_read_at` the record's `prepared_at`, and its
`release` `None`, since no graph release built it. The first build whose rows mint the same
`cv_` completes the row with its release, files, facts and sources
(`publication.publish_version`). A v2 version of the same `cv_` built already keeps its
files through `keeping.keep`. The pair's map row precedes every object of a keep (`map_pair`), and follows an in-place keep's claim, so it always names a version row. A built version past its
expiry, or whose objects have gone, takes the proven files in place of its build
(`keeping.claim_in_place`), so it does not block the pin.

After the run the two ledgers have the same rows. A Presentation component's v1 release of a
pin ends the component's `hold` row on the kept version too, through the pair's map row
(`dfo_apis.presentation.frames.pins.release_pin`). A datasets pin has no release, and its
`pin` `hold` is permanent until takedown. Each ledger keeps the other's objects:

- The expiry passes (`v2_versions.mark_expired_kept`) skip a kept version while a live v1
  `artifact_reference` row is for the canonical frame of a pair the pinned map maps to the
  version.
- The reconciliation sweep reports no pinned digest as unreferenced while a v2 version row
  with no withdrawal names its object (`reconciliation.sweep_tier`).
- `admin takedown` of a kept version deletes the objects under its `{cv}/` prefix and writes
  the v1 revocation of its old pair (`pinned_map.revoke_pinned_pairs`), and `recover` names
  each revoked pair whose kept version has no withdrawal (`takedown.unwithdrawn_revocations`).

A pin is counted and skipped, with nothing written, as one `Outcome`: a derived frame (an
`ops_` subject), a derived rendering (`base_content_version` set: a groupby collapse or a
party-totals cut, which the pinned map cannot place), a version with no manifest facts, a
revoked version, an old id with no `spec_v1` mapping and no identity version 2 registration,
a pin whose holders are all gone (no `presentation.component` row) or that has none, a
canonical frame missing from the pinned bucket or with other bytes than its digest, a
pinned frame1 document with no canonical frame (`backfill-frame1` converts it), rows that do
not mint the old `cv_` or do not read as a canonical frame, a map row of the pair naming
another target, an object under a kept file's name with other bytes, and a keep of a built
version that failed. A pin of a withdrawn kept `cv_` is counted and skipped as `withdrawn` with
no `hold` row and no keep, and a run that is not a dry run writes the pair's map row and its v1 revocation, so v1 stops serving the pair. A
holder that is gone beside a live one does not get a
`hold` row and is counted in `holders_gone`. A pin whose migration raises anything else is
logged with its traceback and counted as `error`, and the run goes on to the next pin; a
rerun takes it again. A map row naming another target, a failed keep and an error are
failures (`PinMigration.failed`), and the command exits 1 for any.

`--dry-run` reads the same rows and objects, writes nothing and counts the same outcomes, with
`already_migrated` for a pin whose version, `hold` rows and map row are all present. A rerun writes
nothing for a migrated pin.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from contextlib import ExitStack, suppress
from dataclasses import dataclass, field, replace
from enum import StrEnum
from functools import partial
from typing import cast

from dfo_frame_grammar import Frame, frame_sha256, mint_content_version
from dfo_frame_grammar.grammar import FrameError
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
from dfo_apis.datasets.serving.builds.publication import fenced_withdrawal
from dfo_apis.datasets.serving.builds.version_id import base_version_id
from dfo_apis.datasets.versions.manifests.manifest import stored_manifest
from dfo_apis.datasets.versions.storage.reference_store import PIN_REFERENCE_KIND
from dfo_apis.maintenance.upkeep import MaintenanceSettings
from dfo_apis.presentation.frames.pins import (
    PRESENTATION_PIN_REFERENCE_KIND,
    PRESENTATION_PRINCIPAL_PREFIX,
)
from dfo_apis.stores.artifacts.inventory import LiveArtifactInventory
from dfo_apis.stores.artifacts.named import (
    NamedCopies,
    NamedObjects,
    NamedReads,
    ObjectMissing,
    ObjectNameTaken,
)
from dfo_apis.stores.artifacts.store import LiveArtifactStore, Tier
from dfo_apis.stores.database import pinned_map, v2_versions, write_grants
from dfo_apis.stores.database.pinned_map import PinnedMapping
from dfo_apis.stores.database.provider import close_shared_pool, shared_pool
from dfo_apis.stores.database.store import DatasetStore, LiveDatasetStore
from dfo_apis.stores.database.v2_versions import FileFormat, RecordedFile, Version
from dfo_apis.stores.database.write_grants import WriteGrant
from dfo_apis.stores.dataset_records.snapshot import (
    NO_FACTS,
    LiveSnapshotReader,
    ManifestFacts,
    SnapshotReader,
    StoredArtifactLocation,
    StoredVersion,
    manifest_facts_document,
)
from dfo_apis.stores.specs.runtime import mint_version
from dfo_data_tools.materialise.frames.statistics import (
    SeriesStatisticsSink,
    compute_series_statistics_table,
)
from dfo_data_tools.materialise.output.formats import read_canonical_frame
from dfo_data_tools.materialise.vocabulary.continued_series import continued_series_of_trace
from dfo_data_tools.platform.publication.jobs import emit

logger = logging.getLogger(__name__)

MIGRATED_REFERENCE_KINDS = (PIN_REFERENCE_KIND, PRESENTATION_PIN_REFERENCE_KIND)
"""The `artifact_reference` kinds a pin is made of. An export's reference keeps an export file
and is no pin."""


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
    MAPPING_CONFLICT = "mapping_conflict"
    KEEP_FAILED = "keep_failed"
    ERROR = "error"


SKIPPED = frozenset(Outcome) - {Outcome.MIGRATED, Outcome.ALREADY_MIGRATED}
"""The outcomes that leave a pin on the v1 path, with nothing kept. Each writes nothing but
`WITHDRAWN`, whose pair gets its map row and v1 revocation outside a dry run."""

FAILED = frozenset({Outcome.MAPPING_CONFLICT, Outcome.KEEP_FAILED, Outcome.ERROR})
"""The outcomes a run counts as failures: a map row naming another target is an
inconsistency in the store, since one v1 pair keeps one version."""


CITED_FRAMES_HOLDER = Holder(kind="pin", id="cited-frames")
"""The holder that keeps a pair a live reference or the conversation export cites and no pin
with a live holder does (`cited_gate`, `cited_frames`). A `pin` `hold` row is permanent until
takedown: no door releases it, so the version has no `expires_at` while it stands."""


@dataclass(frozen=True)
class Pin:
    """A version record with live pin references: each reference's kind and principal."""

    subject_id: str
    content_version: str
    references: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class Skipped:
    """A pin left on the v1 path, with the evidence for its outcome."""

    subject_id: str
    content_version: str
    outcome: Outcome
    detail: str


@dataclass
class PinMigration:
    """What one run did: the pins per outcome, the `hold` rows it placed, the holders it found
    gone beside a live one, the claim `hold` rows it ended for pins that went
    (`_end_vanished_claims`), and each skipped pin."""

    outcomes: dict[Outcome, int] = field(default_factory=lambda: dict.fromkeys(Outcome, 0))
    holds_placed: int = 0
    holders_gone: int = 0
    claims_ended: int = 0
    skipped: list[Skipped] = field(default_factory=list)

    @property
    def failed(self) -> int:
        """The pins a run should have migrated and did not: a map row of the pair naming
        another target, a keep that failed, and a pin whose migration raised."""
        return sum(self.outcomes[outcome] for outcome in FAILED)


class PinSkipped(Exception):
    """A pin left on the v1 path, with its outcome and evidence."""

    def __init__(self, outcome: Outcome, detail: str) -> None:
        super().__init__(detail)
        self.outcome = outcome
        self.detail = detail


@dataclass(frozen=True)
class PinBasis:
    """What a pin's kept version rests on: its v1 record and the record's manifest facts, the
    v2 dataset it is kept under, the holders that exist and how many are gone."""

    stored: StoredVersion
    facts: ManifestFacts
    dataset_id: str
    holders: tuple[Holder, ...]
    holders_gone: int


@dataclass(frozen=True)
class PlannedKeep:
    """A pin's kept version and what keeping it writes."""

    version: Version
    holders: tuple[Holder, ...]
    mapping: PinnedMapping
    holders_gone: int


def live_pins(store: DatasetStore) -> list[Pin]:
    """Every version record with a live `artifact_reference` of a `MIGRATED_REFERENCE_KINDS`
    kind, by subject and version, its references sorted."""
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


def component_ids(pins: Iterable[Pin]) -> list[str]:
    """The component ids `pins`' Presentation references name, sorted."""
    return sorted(
        {
            principal.removeprefix(PRESENTATION_PRINCIPAL_PREFIX)
            for pin in pins
            for kind, principal in pin.references
            if kind == PRESENTATION_PIN_REFERENCE_KIND
            and principal.startswith(PRESENTATION_PRINCIPAL_PREFIX)
        }
    )


def migrate_pins(
    store: DatasetStore,
    *,
    snapshots: SnapshotReader,
    pinned: NamedReads,
    pinned_writes: NamedObjects,
    copies: NamedCopies,
    missing_components: Callable[[Sequence[str]], Collection[str]],
    dry_run: bool = False,
) -> PinMigration:
    """Keep every live pin as a v2 version, as the module docstring states, one transaction
    per pin, and count each pin's outcome. A pin whose migration raises anything but a skip is
    logged with its traceback, counted as `error`, and the run goes on to the next pin.
    `snapshots` reads the v1 records, `pinned` and `pinned_writes` read and write the pinned
    bucket's objects, `copies` copies a built version's objects for `keep`, and
    `missing_components` names the component ids Presentation has no row of. With `dry_run`
    nothing is written. A pin whose version a takedown withdrew after its keep finished is
    counted `withdrawn`: the takedown revoked the pair through its map row."""
    pins = live_pins(store)
    gone = frozenset(missing_components(component_ids(pins)))
    migration = PinMigration()
    for pin in pins:
        try:
            planned, encoded = _plan(store, pin, snapshots=snapshots, pinned=pinned, gone=gone)
            outcome, placed = keep_planned(
                store,
                planned,
                copies=copies,
                dry_run=dry_run,
                place_files=partial(
                    place_kept_files, pinned, pinned_writes, planned.version.files, encoded
                ),
            )
        except PinSkipped as skip:
            migration.outcomes[skip.outcome] += 1
            migration.skipped.append(
                Skipped(pin.subject_id, pin.content_version, skip.outcome, skip.detail)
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
                    f"{type(exc).__name__}: {exc}",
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
    if not dry_run:
        migration.claims_ended = _end_vanished_claims(store, pins)
    return migration


def _end_vanished_claims(store: DatasetStore, pins: Sequence[Pin]) -> int:
    """End the claim `hold` rows no live pin needs, and return how many it ended. An in-place
    keep interrupted after its claim leaves `hold` rows on an unkept row that `recover` leaves
    to the rerun (`v2_versions.claimed_pairs`). When the pins of every pair mapped to that
    version have lost a holder, or gone, the rerun never takes the pair again, so the `hold`
    rows of holders no live pin of those pairs has end here (`keeping.release_claims`), and
    the delete removes what was placed. `CITED_FRAMES_HOLDER`, which the cited
    frames backfill places for citers other than pins, stays."""
    wanted = {(pin.subject_id, pin.content_version): pin_holders(pin, gone=())[0] for pin in pins}
    with store.transaction() as tx:
        claimed = v2_versions.claimed_pairs(tx)
    needed: dict[str, set[Holder]] = {}
    for old_dataset, old_version, version_id in claimed:
        needed.setdefault(version_id, set()).update(wanted.get((old_dataset, old_version), ()))
    ended = 0
    for version_id, holders in needed.items():
        with store.transaction() as tx:
            live = {
                Holder(kind=hold.holder_kind, id=hold.holder_id)
                for hold in v2_versions.live_holds(tx, version_id)
            }
        vanished = live - holders - {CITED_FRAMES_HOLDER}
        if vanished:
            ended += keeping.release_claims(store, version_id, vanished)
    return ended


def _withdrawn_since(store: DatasetStore, version_id: str) -> bool:
    """Whether `version_id` has a withdrawal, read after its keep finished."""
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
    """The kept version of `pin` over its pinned canonical frame and what keeping it writes,
    with its files' bytes (`kept_files`) under `{cv}/kept/` (`recorded_kept_files`).

    Raises:
        PinSkipped: the pin is left on the v1 path, with its outcome and evidence.
    """
    basis = pin_basis(store, pin, snapshots=snapshots, gone=gone)
    locations = snapshots.read_artifact_locations(pin.subject_id, pin.content_version)
    location, data = pinned_frame(locations, pinned)
    frame, rows_sha256 = proven_rows(data, old_id=pin.content_version, source=location.object_name)
    encoded = kept_files(frame)
    version_id = base_version_id(dataset_id=basis.dataset_id, rows_sha256=rows_sha256)
    files = recorded_kept_files(version_id, encoded)
    return planned_keep(pin, basis, frame, rows_sha256=rows_sha256, files=files), encoded


def kept_files(frame: Frame) -> dict[FileFormat, bytes]:
    """The canonical Parquet and the CSV of `frame`'s rows, as a v2 build writes them
    (`files.encode_version_files`), with no graph read or code index (`files.NO_ENRICHMENT`)."""
    return encode_version_files(lambda: iter((frame,)), enrichment=NO_ENRICHMENT)


def recorded_kept_files(
    version_id: str, encoded: Mapping[FileFormat, bytes]
) -> dict[FileFormat, RecordedFile]:
    """The record of each of `encoded` under the version's `{cv}/kept/` prefix
    (`files.kept_prefix`)."""
    prefix = kept_prefix(version_id)
    return {
        file_format: recorded_file(prefix + FILE_NAMES[file_format], data)
        for file_format, data in encoded.items()
    }


def place_kept_files(
    reads: NamedReads,
    writes: NamedObjects,
    files: Mapping[FileFormat, RecordedFile],
    encoded: Mapping[FileFormat, bytes],
    grant: WriteGrant,
) -> None:
    """Write each of `encoded` to the bucket of `reads` and `writes` (the pinned bucket for a
    kept version, the working bucket for a stored one) under the name `files` records for it,
    create-only, through `grant`, which registered the names in that tier. An object an earlier
    run placed under the name is kept when it has the recorded SHA-256, so a run that stopped
    between the writes and the rows is finished by the next.

    Raises:
        KeptFileDiffers: An object under the name has other bytes, or is a takedown's
            tombstone, so the caller reads the withdrawal and answers withdrawn.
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
    """An object under a kept file's name has other bytes than the file. A live v1 reference
    keeps the version's pinned prefix from the delete pass, so the object stays until an
    operator deletes it, and every rerun until then fails the same way."""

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
    """What `pin`'s kept version rests on, read from its v1 record, the id map and the
    registry, with `gone` the component ids Presentation has no row of.

    Raises:
        PinSkipped: `derived_frame`, `no_manifest_facts`, `derived_rendering`, `revoked`,
            `dataset_unmapped` or `holder_gone`, with the evidence.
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
    """What a kept or stored version of the v1 pair `subject_id@content_version` rests on, read
    from its v1 record, the id map and the registry, with no holder.

    Raises:
        PinSkipped: `derived_frame`, `no_manifest_facts`, `derived_rendering`, `revoked` or
            `dataset_unmapped`, with the evidence.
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


def proven_rows(data: bytes, *, old_id: str, source: str) -> tuple[Frame, str]:
    """The canonical frame in `data` and its `rows_sha256`, which must mint `old_id`.
    `source` names the object in the evidence.

    Raises:
        PinSkipped: `rows_unproven` for bytes that do not read as a canonical frame, or rows
            that mint another `cv_`.
    """
    try:
        frame = read_canonical_frame(data)
    except (FrameError, ArrowException, OSError) as exc:
        raise PinSkipped(
            Outcome.ROWS_UNPROVEN,
            f"{source} does not read as a canonical frame: {type(exc).__name__}",
        ) from None
    rows_sha256 = frame_sha256(frame)
    minted = mint_content_version(frame_sha256=rows_sha256)
    if minted != old_id:
        raise PinSkipped(
            Outcome.ROWS_UNPROVEN,
            f"the rows of {source} hash to {rows_sha256}, which mints {minted}",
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
    """The kept version of `pin`'s proven `frame` with `files`, as the module docstring
    states, and the pinned map row from the v1 pair to it."""
    facts = basis.facts
    version = Version(
        version_id=base_version_id(dataset_id=basis.dataset_id, rows_sha256=rows_sha256),
        dataset_id=basis.dataset_id,
        built_at=facts.prepared_at,
        read_at=facts.prepared_at,
        release=None,
        release_read_at=facts.prepared_at,
        facts=pinned_facts(basis.stored, frame, rows_sha256=rows_sha256, files=files),
        files=files,
        manifest=manifest_facts_document(facts),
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
    """The v2 dataset the old `spec_` id is kept under: its `spec_v1` mapping, else the id
    itself when the registry records it at identity version 2.

    Raises:
        PinSkipped: `dataset_unmapped` for any other id.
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
    """The holders of `pin`'s references that still exist, and how many are gone."""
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
    """The pinned canonical frame of a version and its bytes, checked against its digest.

    Raises:
        PinSkipped: `frame1_only` for a version whose pinned frame is a frame1 document alone, and
            `objects_missing` for one with no pinned frame, whose object has gone or has
            other bytes.
    """
    in_pinned = [location for location in locations if location.tier == Tier.pinned.value]
    canonical = next(
        (link for link in in_pinned if is_canonical_frame_rendering(link.rendering)), None
    )
    if canonical is None:
        if any(is_frame1_rendering(link.rendering) for link in in_pinned):
            raise PinSkipped(Outcome.FRAME1_ONLY, "the pinned frame is a frame1 document alone")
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
    rows_sha256: str,
    files: Mapping[FileFormat, RecordedFile],
) -> dict[str, object]:
    """The facts of a version kept from the pinned `frame` of the v1 record `stored`, read
    with no graph read: `series` from the frame's statistics with each entry labelled by its
    node ids and each continuation folded into the entry it continues, by the rule a build's
    stored facts use (`facts.folded_series`), `coverage` with its span and count from the same statistics and its judgement
    from the record's `incomplete_after`, and `citation`, `dimensions` and `warnings` from the
    record's manifest."""
    facts = stored.facts
    assert isinstance(facts, ManifestFacts)
    manifest = stored_manifest(stored)
    sink = SeriesStatisticsSink(continuing=continued_series_of_trace(facts.trace))
    sink.write(compute_series_statistics_table(frame))
    statistics = sink.finish()
    series = series_entries(
        statistics.data,
        fields={},
        price_basis=lambda _stat_var: None,
        continuing=continued_series_of_trace(facts.trace),
    )
    kept: dict[str, object] = {
        "rows_sha256": rows_sha256,
        "coverage": coverage_facts(
            manifest,
            series=statistics.figures.series,
            judged=facts.incomplete_after is not None,
            span=statistics.figures.span,
        ),
        "series": series,
        "series_total": len(series),
        "citation": citation_facts(manifest),
        "files": files_facts(files),
        "dimensions": dimension_facts(manifest),
    }
    if manifest.warnings:
        kept["warnings"] = warning_facts(manifest)
    return kept


def keep_planned(
    store: DatasetStore,
    planned: PlannedKeep,
    *,
    copies: NamedCopies,
    dry_run: bool,
    place_files: Callable[[WriteGrant], None] | None = None,
) -> tuple[Outcome, int]:
    """Keep `planned`, or with `dry_run` only judge it, and return the pin's outcome and how
    many `hold` rows the keep placed. The pinned map row of the pair is written before any
    registration or object of the keep (`map_pair`), so a takedown that commits at any point
    of the keep finds the row and revokes the pair, and one that committed before is read
    there: first for a keep of a built version, and right after the claim for an in-place keep
    (`_keep_in_place`), so the row never names a `cv_` with no row. A version kept in place is claimed first
    (`keeping.claim_in_place`), then gets its files in the pinned bucket from `place_files`,
    through the grant the registration of their names gives (`write_grants.register`), and is
    marked kept last (`keeping.keep_in_place`). A built version of the same `cv_` is kept from
    its files through `keeping.keep`. A built version past its expiry, or one whose objects the
    keep finds gone, is kept in place from the proven files instead (`keeping.keep_in_place`),
    and a dry run judges it the same way.

    Raises:
        PinSkipped: the kept `cv_` is withdrawn, and the map row and the v1 revocation of the
            pair are written unless `dry_run` is set or the map already has the pair under
            another version, which writes nothing and leaves that version's mapping to govern
            the pair. The pinned map has the pair
            elsewhere. An object under a kept file's name has other bytes. The keep of a built
            version failed.
    """
    version, mapping = planned.version, planned.mapping
    with store.transaction() as tx:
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
            # The pair maps to a withdrawn version, so v1 stops serving it: the map row and its
            # revocation are written together (`map_pair`).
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
    if dry_run:
        return Outcome.MIGRATED, 0
    in_place = (
        row is None
        or (row.expires_at is not None and row.expires_at <= now)
        or (row.kept_at is not None and row.files == version.files)
    )
    try:
        if in_place:
            return Outcome.MIGRATED, _keep_in_place(store, planned, place_files=place_files)
        assert row is not None
        map_pair(store, mapping)
        placed = 0
        try:
            for holder in planned.holders:
                kept_built = keeping.keep(
                    store, copies, version_id=version.version_id, holder=holder
                )
                placed += kept_built.placed
        except keeping.VersionExpired:
            # The built row expired, or an object of its files has gone, since it was read:
            # the proven files replace its build.
            return Outcome.MIGRATED, _keep_in_place(
                store, planned, place_files=place_files, lost=row.files
            )
    except keeping.VersionWithdrawn:
        raise PinSkipped(Outcome.WITHDRAWN, f"{version.version_id} is withdrawn") from None
    except keeping.MappingConflict:
        raise PinSkipped(
            Outcome.MAPPING_CONFLICT,
            f"the pinned map has {mapping.old_dataset}@{mapping.old_version} elsewhere",
        ) from None
    except (
        keeping.VersionExpired,
        keeping.KeepUnfinished,
        keeping.VersionStoredOtherwise,
        keeping.DatasetUnregistered,
        KeptFileDiffers,
    ) as exc:
        logger.warning("the keep of %s failed", version.version_id, exc_info=True)
        raise PinSkipped(Outcome.KEEP_FAILED, f"{type(exc).__name__}: {exc}") from None
    return Outcome.MIGRATED, placed


def map_pair(store: DatasetStore, mapping: PinnedMapping) -> None:
    """Write the pinned map row of the pair, in one transaction that takes the retention lock
    shared (`v2_versions.lock_retention`), the version's write lock
    (`write_grants.lock_version_writes`) and its row lock (`v2_versions.lock_version`), and
    reads the version's withdrawal under them. Takedown takes the retention lock exclusive and
    revokes every pair the map maps to a version in its closure, so of the two transactions the
    second to commit writes the v1 revocation of the pair: a takedown that comes later finds
    the row, and a withdrawal that committed first is read here, and the row is written with
    the revocation (`pinned_map.revoke_pinned_pairs`).

    Raises:
        keeping.MappingConflict: the map has the pair under another version.
        keeping.VersionWithdrawn: the version is withdrawn, and the row and its revocation are
            written.
    """
    version_id = mapping.new_version
    with store.transaction() as tx:
        v2_versions.lock_retention(tx)
        write_grants.lock_version_writes(tx, [version_id])
        withdrawal = v2_versions.lock_version(tx, version_id).withdrawal
        if not pinned_map.insert_pinned_mapping(tx, mapping) and (
            pinned_map.get_pinned_mapping(tx, mapping.old_dataset, mapping.old_version) != mapping
        ):
            raise keeping.MappingConflict(mapping)
        if withdrawal is not None:
            pinned_map.revoke_pinned_pairs(tx, version_id, reason=withdrawal.reason)
    if withdrawal is not None:
        raise keeping.VersionWithdrawn(version_id, withdrawal.replaced_by, reason=withdrawal.reason)


def _keep_in_place(
    store: DatasetStore,
    planned: PlannedKeep,
    *,
    place_files: Callable[[WriteGrant], None] | None,
    lost: Mapping[FileFormat, RecordedFile] | None = None,
) -> int:
    """Claim `planned` (`keeping.claim_in_place`), write the pair's map row (`map_pair`),
    register its file names in the pinned tier, place its files, then keep it in place
    (`keeping.keep_in_place`), and return how many `hold` rows the keep placed. The claim's
    `hold` rows commit before any file is placed, so the delete of the version's pinned prefix
    waits for them to end. The map row follows the claim, so it never names a `cv_` with no
    row: a claim refused for an unregistered dataset writes nothing, and the pair is judged by
    its own record as before. A claim refused for a withdrawal writes the map row with its v1
    revocation. A takedown between the claim and the map row is read there, and one after it
    finds the row. A placement that fails for
    good ends the `hold` rows the claim placed (`keeping.end_claim`); one interrupted otherwise
    leaves them for a rerun, which claims and places again.

    Raises:
        keeping.VersionWithdrawn: The claim or the registration met the version's withdrawal,
            or a placement found a name taken and the version is withdrawn: a takedown's
            tombstone took it.
    """
    try:
        claim = keeping.claim_in_place(
            store, version=planned.version, holders=planned.holders, lost=lost
        )
    except keeping.VersionWithdrawn:
        # The pair maps to a withdrawn version, so v1 stops serving it (`map_pair`).
        with suppress(keeping.MappingConflict, keeping.VersionWithdrawn):
            map_pair(store, planned.mapping)
        raise
    try:
        map_pair(store, planned.mapping)
    except keeping.MappingConflict:
        keeping.end_claim(store, claim)
        raise
    if place_files is not None:
        version = planned.version
        names = [recorded.object_name for recorded in version.files.values()]
        with store.transaction() as tx:
            grant = write_grants.register(tx, version.version_id, "pinned", names)
        if isinstance(grant, v2_versions.Withdrawal):
            raise keeping.VersionWithdrawn(
                version.version_id, grant.replaced_by, reason=grant.reason
            )
        try:
            place_files(grant)
        except KeptFileDiffers:
            withdrawal = fenced_withdrawal(store, version.version_id)
            if withdrawal is None:
                keeping.end_claim(store, claim)
                raise
            raise keeping.VersionWithdrawn(
                version.version_id, withdrawal.replaced_by, reason=withdrawal.reason
            ) from None
    kept = keeping.keep_in_place(store, claim=claim, mapping=planned.mapping)
    return kept.placed


def migrate_pins_command(*, dry_run: bool) -> int:
    """Run `migrate_pins` over the runtime store, the pinned bucket and Presentation's
    components, once, when Presentation switches to v2 ids. Writes one `datasets_pin_unmigrated` `WARNING` line per skipped pin with its
    outcome and evidence, then one `datasets_pins_migrated` line with the counts and
    `dry_run`. Exits 1 for unreadable settings, identity version 2 off, or any failure
    (`FAILED`): a map row of the pair naming another target, a keep that failed, or a pin whose
    migration raised, after the summary line."""
    # Presentation is another surface's store, so its modules load for this task alone.
    from dfo_apis.presentation.store import provider as presentation_provider
    from dfo_apis.presentation.store.revisions import LivePresentationStore

    try:
        settings = MaintenanceSettings()
        if mint_version() != 2:
            raise ValueError("identity version 2 is off, so no pin has a v2 dataset")
    except (ValidationError, ValueError) as exc:
        emit("datasets_maintenance_failed", severity="ERROR", task="migrate-pins", error=str(exc))
        return 1
    with ExitStack() as stores:
        store = LiveDatasetStore(connections=shared_pool())
        stores.callback(close_shared_pool)
        presentation = LivePresentationStore(
            store=LiveDatasetStore(connections=presentation_provider.shared_pool())
        )
        stores.callback(presentation_provider.close_shared_pool)
        artifacts = LiveArtifactStore(
            buckets={
                Tier.working: settings.artifact_bucket_working,
                Tier.pinned: settings.artifact_bucket_pinned,
            },
            inventory=LiveArtifactInventory(store=store),
        )
        migration = migrate_pins(
            store,
            snapshots=LiveSnapshotReader(store=store, facts_stamp=NO_FACTS),
            pinned=artifacts.named_objects(Tier.pinned),
            pinned_writes=artifacts.named_objects(Tier.pinned),
            copies=artifacts.named_copies(source=Tier.working, target=Tier.pinned),
            missing_components=lambda ids: presentation.list_orphaned_presentation_references(
                referenced_component_ids=ids
            ),
            dry_run=dry_run,
        )
    for skipped in migration.skipped:
        emit(
            "datasets_pin_unmigrated",
            severity="WARNING",
            subject_id=skipped.subject_id,
            content_version=skipped.content_version,
            outcome=skipped.outcome.value,
            detail=skipped.detail,
        )
    emit(
        "datasets_pins_migrated",
        severity="ERROR" if migration.failed else "INFO",
        dry_run=dry_run,
        holds_placed=migration.holds_placed,
        holders_gone=migration.holders_gone,
        **{outcome.value: count for outcome, count in migration.outcomes.items()},
    )
    return 1 if migration.failed else 0


__all__ = [
    "CITED_FRAMES_HOLDER",
    "FAILED",
    "MIGRATED_REFERENCE_KINDS",
    "SKIPPED",
    "KeptFileDiffers",
    "Outcome",
    "Pin",
    "PinBasis",
    "PinMigration",
    "PinSkipped",
    "PlannedKeep",
    "Skipped",
    "component_ids",
    "keep_planned",
    "kept_files",
    "live_pins",
    "map_pair",
    "migrate_pins",
    "migrate_pins_command",
    "pin_basis",
    "pin_holders",
    "pinned_facts",
    "pinned_frame",
    "place_kept_files",
    "planned_keep",
    "proven_rows",
    "record_basis",
    "recorded_kept_files",
]
