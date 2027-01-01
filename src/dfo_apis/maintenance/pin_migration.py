"""`datasets-maintenance admin migrate-pins`: today's pins become kept v2 versions. It runs
once, when Presentation switches to v2 ids and stops writing v1 pins.

A pin is a version record's set of live `artifact_reference` rows of kind `pin` (the datasets
pin door's) or `presentation_draft` (a Presentation component's, whose principal is
`presentation:<component_id>`). Each pinned version gets a v2 version row, staged in the
working bucket and stored unkept with its map row (`keeping.store_in_place`), then kept
(`keeping.keep`), with a file job for its xlsx and its bundle, a `hold` row for each holder
that made a pin, `pin` with the reference's principal or `component` with the component id,
and a `pinned_version_map` row with support
`rows_equal` from the v1 pair (old dataset, old `cv_`) to the kept one, which `/v2` answers
with a `308` (`dfo_apis.v2.known.resolve_version`). Two v1 datasets with the same rows share
an old `cv_`, and each pair maps to a kept version of that pair's dataset.

The kept `cv_` is the one a v2 build of the same rows mints (`version_id.base_version_id`):
the dataset the id map has for the old `spec_` id with kind `spec_v1`, or the old id itself
when the registry records it at identity version 2, and `rows_sha256`, the hash of the pinned
canonical frame's rows (`dfo_frame_grammar.frame_sha256`). The rows must give the old `cv_`
(`proven_rows`), so the bytes are the rows the old id names. V1 has named versions under two
rules: `cv2` hashes the frame's hash alone (`mint_content_version`), and `cv1`, which named the
older versions, hashed it with the lineage the version's record still states in its trace
(`_lineage_content_version`). Either rule proves the rows, and the kept `cv_` is the same under
both. Its files are
the canonical Parquet and the CSV of those rows, written by the writers a v2 build uses
(`files.encode_version_files`) to the working bucket under `{cv}/kept/{sha}/`, named by each
file's content hash (`recorded_kept_files`),
create-only, under a grant of those names in the working tier (`register_working`); an object
an earlier run placed there with the same bytes is kept. The keep then copies them to the
pinned bucket under the same names, as for a build. No graph is read, so the CSV's enrichment
columns are empty (`files.NO_ENRICHMENT`). The
v1 pinned object and its `artifact_location` row stay with v1. Its facts are those the pinned rows and the v1 record
give without a graph read: `rows_sha256`, `coverage`, `series` (each labelled by its node ids),
`series_total`, `citation`, `dimensions` and `warnings`. Its `manifest` is the v1 record's
facts, its `built_at`, `read_at` and `release_read_at` the record's `prepared_at`, and its
`release` `None`, since no graph release built it. The first build whose rows mint the same
`cv_` completes the row with its release, facts and sources and leaves its files
(`publication.publish_version`); `admin write-names` writes the files with the names
(`dfo_apis.maintenance.named_files`). A v2 version of the same `cv_` built already, or kept and
unexpired, keeps its files through `keeping.keep`. The pair's map row precedes every `hold`
and pinned object of a keep: `map_pair` writes it first for a built version, and
`keeping.store_in_place` writes it with the version row, so it always names a version row. A
version past its expiry, or whose working objects have gone, takes the proven files in place of
its build (`keeping.store_in_place`), so it does not block the pin.

A run that dies part way leaves a state with an owner. Staged objects with no row are
registrations `write_grants.delete_orphaned` removes. A stored, unkept row expires like any
other. A `hold` on that row is a pending keep the `recover` task finishes from the staged
objects, or ends with a refund once they have gone.

After the run the two ledgers have the same rows. A component's `hold` row ends with its next
revision, its deletion or its expiry (`component_retention`), and its v1 reference stays. A
datasets pin has no release, and its `pin` `hold` is permanent until takedown. Each ledger
keeps the other's objects:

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
pinned frame1 document with no canonical frame (`frame1_only`), rows that do
not give the old `cv_` under either rule or do not read as a canonical frame, a map row of
the pair naming another target, an object under a kept file's name with other bytes, a version another keep is
copying (`keep_in_flight`), and a keep that failed. The build that serves v1 and v2 has a
`backfill-frame1` task, which gives a `frame1_only` pin a canonical frame. This build has no
command for it, so convert such pins before that build is replaced. A pin of a withdrawn kept `cv_` is counted and skipped as `withdrawn` with
no `hold` row and no keep, and a run that is not a dry run writes the pair's map row and its v1 revocation, so v1 stops serving the pair. A
pin whose kept `cv_` would be a new version of a dataset with a block, one that stands or a lifted
one (`dataset_ids.import_blocks`), is left as `dataset_blocked` with nothing written, since a
corrected source does not correct the pinned frame. `--accept-blocked` takes one such pin by name,
once its values are compared with the withdrawn ones. A
holder that is gone beside a live one does not get a
`hold` row and is counted in `holders_gone`. A pin whose migration raises anything else is
logged with its traceback and counted as `error`, and the run goes on to the next pin; a
rerun takes it again. A map row naming another target, a keep in flight, a failed keep and
an error are failures (`PinMigration.failed`), and the command exits 1 for any.

The run ends with a `RunOutcome` (`PinMigration.outcome`). Every pin is found, completed as
`migrated` or `already_migrated`, or left under its outcome. `revoked`, `withdrawn` and
`holder_gone` are out of scope (`OUT_OF_SCOPE`), since they leave nothing to keep. Every other
skip leaves a pin with no v2 home, and the command exits 1 for it unless `--accept-shortfall`
names its outcome. The flag takes `dataset_unmapped`, `derived_frame` and `derived_rendering`
(`run_outcome.ACCEPTABLE_SHORTFALLS`). A pin `objects_missing`, `rows_unproven`,
`no_manifest_facts` or `frame1_only` and a failure always exit 1. A run that reads no live pin
refuses as `no_pins`, one that finds a pin `dataset_unmapped` while the id map has no `spec_v1`
row refuses as `id_map_empty`, and one that migrates no pin while the flag covers one refuses
as `nothing_proven`. No flag accepts a refusal.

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
    DATASET_BLOCKED = "dataset_blocked"
    MAPPING_CONFLICT = "mapping_conflict"
    KEEP_IN_FLIGHT = "keep_in_flight"
    KEEP_FAILED = "keep_failed"
    ERROR = "error"


SKIPPED = frozenset(Outcome) - {Outcome.MIGRATED, Outcome.ALREADY_MIGRATED}
"""The outcomes that leave a pin on the v1 path, with nothing kept. Each writes nothing but
`WITHDRAWN`, whose pair gets its map row and v1 revocation outside a dry run."""

FAILED = frozenset(
    {Outcome.MAPPING_CONFLICT, Outcome.KEEP_IN_FLIGHT, Outcome.KEEP_FAILED, Outcome.ERROR}
)
"""The outcomes a run counts as failures: a map row naming another target is an
inconsistency in the store, since one v1 pair keeps one version, and a keep in flight leaves
the pin for a rerun."""

OUT_OF_SCOPE = frozenset({Outcome.REVOKED, Outcome.WITHDRAWN, Outcome.HOLDER_GONE})
"""The skips that leave nothing to keep: a revoked version, a withdrawn kept `cv_` whose pair
the run maps and revokes, and a pin no live holder holds. Every other skip leaves a pin with no
v2 home, so the run exits 1 for it unless the operator accepts its outcome by name
(`run_outcome.ACCEPTABLE_SHORTFALLS`)."""

NO_PINS = "no_pins"
"""The refusal of a run that reads no live pin, so it has nothing to migrate."""

ID_MAP_EMPTY = "id_map_empty"
"""The refusal of a run that finds a pin `dataset_unmapped` while the id map has no
`spec_v1` row, such as before `admin load-id-map` has run."""


READ_FORMATS: frozenset[FileFormat] = frozenset({"parquet", "data", "csv", "codes"})
"""The recorded files a read of a cited frame needs: the canonical Parquet, the named Parquet, the
CSV and the codebook. The prepared xlsx and bundle are left out."""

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
    blocked: Mapping[str, object] | None = None


@dataclass
class PinMigration:
    """What one run did: the pins per outcome, the `hold` rows it placed, the holders it found
    gone beside a live one, each skipped pin, and the `spec_v1` rows of the id map."""

    outcomes: dict[Outcome, int] = field(default_factory=lambda: dict.fromkeys(Outcome, 0))
    holds_placed: int = 0
    holders_gone: int = 0
    skipped: list[Skipped] = field(default_factory=list)
    spec_v1_mappings: int = 0

    @property
    def failed(self) -> int:
        """The pins a run should have migrated and did not: a map row of the pair naming
        another target, a keep in flight, a keep that failed, and a pin whose migration
        raised."""
        return sum(self.outcomes[outcome] for outcome in FAILED)

    def outcome(self, *, accepted: Iterable[str] = ()) -> RunOutcome:
        """The run's `RunOutcome`: every pin found, the migrated and already migrated ones
        completed, the rest left by outcome with `OUT_OF_SCOPE` out of scope, the `NO_PINS`
        and `ID_MAP_EMPTY` refusals, and the `accepted` codes.

        Raises:
            ValueError: `accepted` names a code outside `run_outcome.ACCEPTABLE_SHORTFALLS`.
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
    """A pin left on the v1 path, with its outcome and evidence, and what refused it when that
    was a block of its dataset."""

    def __init__(
        self, outcome: Outcome, detail: str, *, blocked: Mapping[str, object] | None = None
    ) -> None:
        super().__init__(detail)
        self.blocked = blocked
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


def spec_v1_mappings(store: DatasetStore) -> int:
    """The rows of the id map with kind `spec_v1`, which `admin load-id-map` writes."""
    with store.transaction() as tx:
        row = tx.fetch_one("SELECT count(*) AS n FROM datasets.id_map WHERE kind = 'spec_v1'")
    return 0 if row is None else cast(int, row["n"])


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


@dataclass(frozen=True)
class BlockAccepts:
    """The old pairs an operator takes in spite of the blocks of their dataset in one run of
    `task`, each with the reason (`--accept-blocked`), and those the run met a block for."""

    task: str
    reasons: Mapping[tuple[str, str], str]
    dry_run: bool
    _matched: set[tuple[str, str]] = field(default_factory=set)

    def take(self, mapping: PinnedMapping, refusal: keeping.DatasetBlocked) -> bool:
        """Whether the operator named the pair of `mapping`, which `refusal` refuses. A pair
        taken gets one `datasets_blocked_import_accepted` line with the reason and every block it
        is taken in spite of. Those blocks alone are accepted (`keeping.store_in_place`)."""
        pair = (mapping.old_dataset, mapping.old_version)
        if pair not in self.reasons:
            return False
        self._matched.add(pair)
        self._emit("datasets_blocked_import_accepted", pair, **refusal.fields)
        return True

    def emit_unmatched(self) -> None:
        """Write one `datasets_blocked_import_accept_unmatched` line per pair named that no block
        refused in this run: a pair the run did not meet, or one already imported."""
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
    """Keep every live pin as a v2 version, as the module docstring states, and count each
    pin's outcome. A pin whose migration raises anything but a skip is logged with its
    traceback, counted as `error`, and the run goes on to the next pin. `snapshots` reads the
    v1 records, `pinned` reads the pinned bucket's objects, `working` and `working_writes` read,
    write and delete the working bucket's, `copies` copies a version's objects to the pinned
    bucket for `keep`, and `missing_components` names the component ids Presentation has no row
    of. `accept_blocked` maps each pin an operator takes in spite of a block of its dataset, by
    subject and version, to the reason. With `dry_run`
    nothing is written. A pin whose version a takedown withdrew after its keep finished is
    counted `withdrawn`: the takedown revoked the pair through its map row."""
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
    with its files' bytes (`kept_files`) under `{cv}/kept/{sha}/` (`recorded_kept_files`).

    Raises:
        PinSkipped: the pin is left on the v1 path, with its outcome and evidence.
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
    """The canonical Parquet and the CSV of `frame`'s rows, as a v2 build writes them
    (`files.encode_version_files`), with no graph read or code index (`files.NO_ENRICHMENT`).
    The named Parquet is left out, since it states the names a graph read gives, so the version
    answers its `parquet` data as not ready (`v2_versions.can_make`)."""
    return encode_version_files(
        lambda: iter((frame,)), enrichment=NO_ENRICHMENT, formats=("parquet", "csv")
    )


def recorded_kept_files(
    version_id: str, encoded: Mapping[FileFormat, bytes]
) -> dict[FileFormat, RecordedFile]:
    """The record of each of `encoded` under the version's `{cv}/kept/` prefix
    (`files.kept_prefix`), in a directory named by the first 16 hex digits of its SHA-256
    (`{cv}/kept/{sha}/data.csv`). Files with other bytes, such as a re-encoding by another
    writer version, get other names, so a stage never meets an earlier stage's object, and the
    row's `build_token` changes with every rewrite of its files."""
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
    """Write each of `encoded` to the bucket of `reads` and `writes`, the working bucket,
    under the name `files` records for it, create-only, through `grant`, which registered the
    names in the working tier (`register_working`). An object an earlier run placed under the
    name is kept when it has the recorded SHA-256, so a run that stopped between the writes and
    the rows is finished by the next.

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
    """An object under a staged file's name has other bytes than the file, so every rerun
    fails the same way until an operator deletes it."""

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


def _lineage_content_version(rows_sha256: str, trace: Mapping[str, object]) -> str | None:
    """The `cv_` that rule `cv1` gives rows with the hash `rows_sha256` and the lineage `trace`
    states: the graph revision, the source revisions, the facets the mint chose (`mint_facets`)
    and the conversion. `None` for a trace that lacks a member the rule hashes, as one written
    under `cv2` does, or that states more than one conversion."""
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
    """Each of a trace's `entries` with `members` alone, sorted by the first of them."""
    listed = cast("Iterable[Mapping[str, object]]", entries)
    return sorted(
        ({member: entry[member] for member in members} for entry in listed),
        key=lambda entry: cast(str, entry[members[0]]),
    )


def proven_rows(data: bytes, *, stored: StoredVersion, source: str) -> tuple[Frame, str]:
    """The canonical frame in `data` and its `rows_sha256`, which must give the old `cv_` of
    the v1 record `stored`: by the hash alone (`mint_content_version`), or by the hash with the
    lineage the record's own trace states (`_lineage_content_version`). `source` names the
    object in the evidence.

    Raises:
        PinSkipped: `rows_unproven` for bytes that do not read as a canonical frame, or rows
            that give another `cv_` under both rules.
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
    """The facts of a version of `dataset_id` kept from the pinned `frame` of the v1 record
    `stored`, read with no graph read, in their stored form (`stored_facts`): `series` from the
    frame's statistics with each entry labelled by its node ids and each continuation folded
    into the entry it continues, by the rule a build's stored facts use
    (`facts.folded_series`), `coverage` with its span and count from the same statistics and
    its judgement from the record's `incomplete_after`, and `citation`, `dimensions` and
    `warnings` from the record's manifest. What is known of its native units of money is worked out
    from the record's definition and trace, as a build does (`price_basis.native_prices`)."""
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
    """The names of the files of `row` recorded under `formats`, by default those a read needs
    (`READ_FORMATS`), that `bucket` has no object under, a tombstone reading as none, sorted."""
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
    """Keep `planned`, or with `dry_run` only judge it, and return the pin's outcome and how
    many `hold` rows the keep placed. The pinned map row of the pair is written before any
    `hold` or pinned object of the keep, so a takedown that commits at any point of the keep
    finds the row and revokes the pair, and one that committed before is read there. A
    version with no row, or past its expiry, is staged and stored first (`_stage_and_keep`),
    and `stage_files` writes its files to the working bucket through the grant the
    registration of their names gives (`register_working`), which `working_writes` renews. A
    built or kept version of the same `cv_` gets the map row (`map_pair`) and is kept from its
    files through `keeping.keep`. One whose working objects the keep finds gone, or that
    expired since it was read, is staged and stored from the proven files instead, and a dry
    run judges it the same way. Where the dataset has a block, `working` tells whether a
    built version lost an object, so a dry run names every pin a block refuses.

    Raises:
        PinSkipped: the kept `cv_` is withdrawn, and the map row and the v1 revocation of the
            pair are written unless `dry_run` is set or the map already has the pair under
            another version, which writes nothing and leaves that version's mapping to govern
            the pair. The keep would store a new version of a dataset that has a block and
            `accepts` does not name the pair, or a takedown blocked the dataset since the pair was
            accepted (`dataset_blocked`), which writes nothing. A takedown revoked the pair since
            it was planned (`revoked`), which writes nothing. The pinned map has the pair
            elsewhere. Another keep is copying the version's working objects. An object under a
            kept file's name has other bytes. The keep failed.
    """
    version, mapping = planned.version, planned.mapping
    with store.transaction() as tx:
        # Read before the withdrawal: a takedown writes both at once, so a run that sees the
        # block sees the withdrawal, and maps and revokes a pair whose own version went.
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
            # The row expired, or an object of its files has gone from the working bucket,
            # since it was read: the proven files replace its build.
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
    """Write the pinned map row of the pair, in one transaction that takes the retention lock
    shared (`v2_versions.lock_retention`), the version's write lock
    (`write_grants.lock_version_writes`) and its row lock (`v2_versions.lock_version`), and
    reads the version's withdrawal under them. Takedown takes the retention lock exclusive and
    revokes every pair the map maps to a version in its closure, so of the two transactions the
    second to commit writes the v1 revocation of the pair: a takedown that comes later finds
    the row, and a withdrawal that committed first is read here, and the row is written with
    the revocation (`pinned_map.revoke_pinned_pairs`).

    An existing row naming the same version of the same dataset is the pair's mapping, whatever
    its `support`, so it stays as it is and takes the revocation the same way.

    Raises:
        keeping.MappingConflict: the map has the pair under another version.
        keeping.VersionWithdrawn: the version is withdrawn, and the row and its revocation are
            written.
        keeping.PairRevoked: the pair is withdrawn and the version is not. Nothing is written.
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
    """The version a mapping names, with its dataset."""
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
    """Register the working-tier names of `planned`'s files (`register_working`), write them
    to the working bucket (`stage_files`), store the version unkept with the pair's map row
    (`keeping.store_in_place`, with `lost` the files of the row in which an object had gone and
    `accepted_blocks` the blocks an operator took the pair in spite of),
    then keep it for each holder (`keeping.keep`), and return how many `hold` rows the keeps
    placed. No `hold` or pinned object exists before the version row and its map row commit
    together. A withdrawal met at the registration or as a tombstone under a staged name
    writes the map row and the pair's v1 revocation (`map_pair`).

    Raises:
        keeping.VersionWithdrawn: The version is withdrawn.
        keeping.PairRevoked: The v1 pair is withdrawn and the version is not.
        KeepInFlight: A keep of the version is copying its working objects.
        KeptFileDiffers: A staged name holds other bytes.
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
        # The pair maps to a withdrawn version, so v1 stops serving it (`map_pair`).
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
    """A keep of the version is copying its working objects, so they are neither renewed nor
    written again. A rerun takes the version once the keep finished or ended."""

    def __init__(self, version_id: str) -> None:
        super().__init__(f"a keep of {version_id} is copying its working objects; a rerun takes it")
        self.version_id = version_id


def register_working(
    store: DatasetStore,
    working_writes: WorkingWrites,
    version_id: str,
    files: Mapping[FileFormat, RecordedFile],
) -> WriteGrant:
    """Register the working-tier names of `files` and return the grant, the one registration
    of a staged or imported version's names. The registration commits in a transaction of its
    own, which takes the retention lock shared. A second transaction takes only the version's
    write lock (`write_grants.lock_version_writes`), which a takedown takes before it writes a
    withdrawal, reads the withdrawal again, and deletes the objects under each name registered
    `keeping.IMPORTED_OBJECT_LIFETIME` or more ago and renews its registration
    (`write_grants.renew_stale`), so the next placement creates them afresh and
    `keeping.store_in_place` gives them a full `expires_at`. No object call runs under the
    retention lock. No tombstone is under such a name, since the version has no withdrawal. A
    version with a live `hold` row has a keep copying its working objects, so nothing is
    renewed or deleted under it. A takedown of the version waits on the write lock while the
    deletes run, and fails at its lock timeout and is rerun when they outlast it.

    Raises:
        keeping.VersionWithdrawn: The registration meets the version's withdrawal.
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
    """Run `migrate_pins` over the runtime store, the pinned bucket and Presentation's
    components, when Presentation switches to v2 ids. The whole run reads the one graph
    release the process serves when it starts (`served_release.bind_served_release`). Writes one
    `datasets_pin_unmigrated` `WARNING` line per skipped pin with its outcome and evidence, and for a
    `dataset_blocked` one the dataset and every block of it, the lines of `accept_blocked`
    (`BlockAccepts`), the
    accepted and refused lines of its `RunOutcome` (`RunOutcome.emit_shortfalls`), then one
    `datasets_pins_migrated` line with the counts, `dry_run` and the outcome's fields. Exits 1
    for unreadable settings, an `accept_shortfalls` code outside
    `run_outcome.ACCEPTABLE_SHORTFALLS`, no graph release to open
    (`served_release.RELEASE_UNAVAILABLE`), or a migration that raised, with one
    `datasets_maintenance_failed` line, and, after the summary line, for any failure
    (`FAILED`), any skip outside `OUT_OF_SCOPE` that `accept_shortfalls` does not name, or a
    refusal (`NO_PINS`, `ID_MAP_EMPTY`, `run_outcome.NOTHING_PROVEN`). Exits 0 only when every
    pin left is out of scope or accepted, and the summary line counts them."""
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
    """The `--accept-blocked` entries as a map from each pair to the operator's reason."""
    return {(dataset_id, version_id): reason for dataset_id, version_id, reason in entries or ()}


def report_migration(migration: PinMigration, *, dry_run: bool, accepted: Iterable[str]) -> int:
    """Write the lines `migrate_pins_command` writes after a run, and return its exit code
    (`RunOutcome.exit_code`). The summary line is `ERROR` when the run exits 1, `WARNING` when
    it leaves a pin out of scope or accepted, and `INFO` otherwise."""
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
