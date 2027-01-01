"""Version-record and subject-head interfaces used by the Datasets API.

`VersionRecordWriter` stores a version's immutable facts (`dfo_apis.stores.dataset_records.version_facts.VersionFacts`),
and `write_version` stores everything one
serve writes (`VersionWrite`) in one transaction. A record's `VersionDescriber` writes its
description record in the transaction that writes its row. `VersionLister` lists a
subject's stored versions. `HeadWriter` records each materialisation run
(`MaterialisationRecord`) and moves the current content version, and `HeadReader`
reads it. An operation run fences its head advance on its claim (`HeadFence`), and a write the
fence refuses raises `HeadFenceLost`. The default null writers record or advance nothing.
`datasets_surface` injects live implementations.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Literal, Protocol

from pydantic import JsonValue

from dfo_apis.stores.artifacts.inventory import InventoryEntry
from dfo_apis.stores.database.withheld_rows import NOT_CHECKED, RowsChecked, WithheldRows
from dfo_apis.stores.dataset_records.snapshot import NamedRowsRead, StoredVersion, VersionState
from dfo_apis.stores.dataset_records.version_facts import VersionFacts
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_data_tools.description.records.facts import Basis, DescriptionRecord
from dfo_data_tools.description.records.stored import FieldPath
from dfo_data_tools.materialise.reads.enrichment import PARTY_FIELDS, is_party_role
from dfo_data_tools.materialise.vocabulary.trace import RecordedFamily, StatedFamily
from dfo_data_tools.platform.vocabulary import roles

logger = logging.getLogger(__name__)

# Logs a description record that could not be built, with the version's id and content version.
# The version is stored without a record, which `backfill-descriptions` fills once fixed.
DESCRIPTION_BUILD_FAILED_MARKER = "description_record_build_failed"

# The entry point a materialisation ran through, recorded on its `MaterialisationRecord` and
# logged on its `datasets.timings` line.
Trigger = Literal["mint", "get", "options", "refresh", "worker"]


def carries_party_kind(rendering: Mapping[str, object]) -> bool:
    """Whether the options of `rendering` ask for party-kind cells, which the code index's
    party rows fill.

    A requested rendering (`bundle` is always set on one; the canonical frame, a frame1 document
    and the observation-group statistics have none) asks for them in two cases. The long layout, which has
    neither a `pivot` nor `layout: "frame"` (a bare long file records its layout version under
    `layout`, so only the value `"frame"` marks the frame layout), writes a `{role}_kind`
    column for every party role of its frame by default. Any other layout asks for them when its
    `columns` name a party field (`party_kind`, `party_class` or `party_whole`), bare or
    qualified as `{role}_{field}`. A frame with no party role does not get any such cell either way
    (`enrichment_stamp`).
    """
    if "bundle" not in rendering:
        return False
    if "pivot" not in rendering and rendering.get("layout") != "frame":
        return True
    columns = rendering.get("columns")
    return isinstance(columns, list) and any(
        isinstance(column, str)
        and any(column == field or column.endswith(f"_{field}") for field in PARTY_FIELDS)
        for column in columns
    )


NO_PARTY_ROLE = "no_party_role"
"""The salt in place of a digest of a file whose rendering `carries_party_kind` and whose frame
holds no party role. It holds no party-kind cell, so its bytes are the same under every code
index and its key is the same under every digest. No digest, a hex SHA-256, equals it. Its key
also carries the party roles it was judged against (`party_role_names`)."""


def party_role_names() -> tuple[str, ...]:
    """The graph role names `is_party_role` places on a flow axis (`dfo_data_tools.platform.vocabulary.roles.ROLE_AXES`),
    sorted. A file linked under `NO_PARTY_ROLE` has none of them, so its key includes them
    (`version_store.rendering_key_under`): a role the set gains leaves the link matching no
    request, and the frame renders again with its kind cells. A key salted with a code index digest does not need any such salt,
    since its frame's party roles were judged parties then too."""
    return tuple(sorted(roles.ROLE_AXES))


RENDER_FORMAT = "axis_dcid_party_kind_series_filer"
"""The cells a render writes into a frame-layout file and a derived version's frame for unchanged
data and options. Under `axis_dcid_party_kind_series_filer` each decoded `stat_var_<code_system>`
cell holds its code's dcid (`datasets_api.decode`), a party's kind and class cells on a declared
composite's rows read the composite's component tables (`dfo_data_tools.indexes.code_index.model.types.PartyRow.kinds_over`),
as a party-totals cut does, and a sum over a dataset declaring
`members_report_overlapping_accounts` reads an absent member by the member provenance the
release's coverage records filing its series (`groupby.ReporterCheck`). It salts the link key of
a frame-layout file (`version_store.rendering_key`) and joins the stamp a derived version's links record
(`rendering_stamp`), so a file or version rendered under another format matches no request and
the next request renders it again. It also names an analysis root read from a frame-layout file
(`analysis_roots.frame_ref_for`), so an analysis over such a root after a change is a new output
pair. Change it with any change to those cells, and add the format it replaces to
`KNOWN_RENDER_FORMATS`."""

KNOWN_RENDER_FORMATS: tuple[str, ...] = (RENDER_FORMAT, "axis_dcid_party_kind", "axis_dcid")
"""Every render format a frame-layout file has been written in, newest first. A stored recipe's
root names the format of the file it read (`analysis_roots.frame_ref_under`), and the recipe
checker reads the file linked under that format's key (`recipe_replay.StoredRootSource`)."""

SUM_RULE = "fsum"
"""The rule a summing rendering adds its cells by: the correctly rounded sum of each cell's
values (`dfo_analysis_engine.vocabulary.sums.summed_total`). It salts the link key of every rendering whose
options sum (`sums`), in any layout (`version_store.rendering_key`), and joins the stamp a
derived version's summing links record (`link_stamp`), so a file or recorded sum added under
another rule matches no request and the next request renders it again. It also names an
analysis root read summed (`analysis_roots.frame_ref_for`), so an analysis over such a root
after a change is a new output pair. A rendering that sums nothing keeps its key and name.
Change it with any change to `summed_total`, and add the rule it replaces to
`KNOWN_SUM_RULES`."""

KNOWN_SUM_RULES: tuple[str | None, ...] = (SUM_RULE, None)
"""Every sum rule a summing rendering's key has carried, newest first, `None` for a key written
before keys carried one. A stored recipe's summed root names the rule of the file it read
(`analysis_roots.frame_ref_under`), and the recipe checker reads the file linked under that
rule's key (`recipe_replay.StoredRootSource`)."""


def sums(rendering: Mapping[str, object]) -> bool:
    """Whether a file of `rendering` has sums: its options state a `groupby`."""
    return rendering.get("groupby") is not None


def link_stamp(stamp: str, rendering: Mapping[str, object]) -> str:
    """The stamp a link of `rendering` records for `stamp` (`rendering_stamp`): with `+` and
    `SUM_RULE` for a rendering that `sums`, so a recorded sum added under another rule is
    rendered again."""
    return f"{stamp}+{SUM_RULE}" if sums(rendering) else stamp


EARLIER_RENDER_FORMATS: tuple[str | None, ...] = (
    None,
    "axis_label",
    "axis_dcid",
    "axis_dcid_party_kind",
)
"""Every format frame-layout files were written in before `RENDER_FORMAT`, oldest first: `None`
for a key written before keys carried a format, then each value `RENDER_FORMAT` has held. A file
linked under a key of one of them was written in an earlier format
(`analysis_roots._holds_earlier_format`). Enter the old value here whenever `RENDER_FORMAT`
changes."""


def holds_frame_cells(rendering: Mapping[str, object]) -> bool:
    """Whether `rendering` is a frame-layout file's (`layout: "frame"`), whose cells are the
    frame's as reshaped, so its link key includes `RENDER_FORMAT`."""
    return rendering.get("layout") == "frame"


def rendering_stamp(code_index_hash: str) -> str:
    """The stamp a derived version's links record beside the head they were rendered from
    (`HeadLink.rendered_under`): `code_index_hash`, the content hash of the code index the render
    read, then `+` and `RENDER_FORMAT`, which a summing link records with the sum rule
    (`link_stamp`). A recorded sum is reused only under the stamp the serving build computes
    (`recorded_rendering.mintings_rendered_under`)."""
    return f"{code_index_hash}+{RENDER_FORMAT}"


def enrichment_stamp(
    rendering: Mapping[str, object], *, role_columns: Iterable[str], enrichment_digest: str | None
) -> str | None:
    """Return the code index `enrichment_digest` if `rendering` requests party kinds
    and a column in `role_columns` is a party role. Return `None` otherwise."""
    if enrichment_digest is None or not carries_party_kind(rendering):
        return None
    return enrichment_digest if holds_party_role(role_columns) else None


def holds_party_role(role_columns: Iterable[str]) -> bool:
    """Whether a frame whose role columns are `role_columns` has a party role
    (`is_party_role`), so a file of it that `carries_party_kind` contains party-kind cells."""
    return any(is_party_role(role) for role in role_columns)


def link_digest(rendering: Mapping[str, object], *, stamp: str | None) -> str | None:
    """The `ArtifactRecord.enrichment_digest` of a file of `rendering` rendered with `stamp`,
    its `enrichment_stamp`: the stamp, else `NO_PARTY_ROLE` for a rendering that
    `carries_party_kind` (its frame has no party role), else `None`."""
    if stamp is not None:
        return stamp
    return NO_PARTY_ROLE if carries_party_kind(rendering) else None


@dataclass(frozen=True)
class ArtifactRecord:
    """Rendering metadata for one artefact in a version record.

    `artifact_digest` joins to stored bytes and location.
    `rendering` and `media_type` preserve how the manifest entry was produced.
    `enrichment_digest` salts the link key of a rendering that `carries_party_kind`
    (`version_store.enriched_rendering_key`) and never enters `rendering`: the
    `CodeIndex.enrichment_digest` the artefact has the party kinds of, or
    `NO_PARTY_ROLE` for a frame with no party role (`link_digest`).
    `None` links under the unsalted key.
    `move_facts` is the row of the file's move facts its render read, facts or none, with the
    digest and key they were read under (`manifest_models.ArtifactEntryModel.stored_move_facts`),
    inserted beside the link unless a row of that key is stored (`datasets.move_facts`), `None`
    for a file whose facts are unread or that states none for want of a frame-layout rendering.
    """

    artifact_digest: str
    rendering: Mapping[str, object]
    media_type: str
    enrichment_digest: str | None = None
    move_facts: Mapping[str, object] | None = None


@dataclass(frozen=True, kw_only=True)
class RenderingName:
    """The frame name of one linked data file (`frame_name.link_name`), as
    `datasets.rendering_name` keeps it.

    `frame_version` is the `content_version` a frame read from the artefact is stored under in
    dfo-ai's frame store (`frame_name.frame_version_for`), and `content_version` the dataset
    version the file is linked under. `rendering` has the members of the artefact's rendering the name
    is computed from: `columns`, `groupby` and a true `without_party_totals`, each left out when
    unset. The name records `artifact_digest` and `enrichment_stamp`. Both are `None`
    for a rendering named by the version's pair, and a stamp is set only for columns that ask
    for party kinds. `created_at` is when the row was first written, `None` before it is."""

    spec_id: str
    frame_version: str
    content_version: str
    rendering: Mapping[str, object]
    artifact_digest: str | None
    enrichment_stamp: str | None
    created_at: datetime | None = None


@dataclass(frozen=True)
class VersionRecord:
    subject_id: str
    subject_kind: str  # "spec"
    content_version: str
    schema_version: int
    facts: VersionFacts
    # A manifest's download links derive from the subject, version and digest, so writers store
    # artefact metadata without them.
    artifacts: tuple[ArtifactRecord, ...] = ()
    # The raw version a full collapse was rendered from. Other records use `None`.
    base_content_version: str | None = None
    # The frame grammar version that minted `content_version`. `None` for a derived frame,
    # whose token another service minted.
    frame_grammar_version: str | None = None
    # The hash of the version's frame (`dfo_frame_grammar.frame_sha256`), available to every
    # writer when it records the version.
    frame_sha256: str | None = None
    # Whether a derived version's frame has its summed rows (`render.DerivedVersion.summed`):
    # set exactly when `base_content_version` is.
    frame_summed: bool | None = None
    # The stamp of the code index and render format a derived version's files were rendered
    # under (`rendering_stamp`), which each link records beside the head it names
    # (`datasets.version_artifact_head.code_index_stamp`). `None` records none.
    code_index_stamp: str | None = None
    # The key of the overlap policy the version's reporter verdict was counted under
    # (`reporter_counts.policy_key_of`), stored beside it
    # (`datasets.version_record.reporter_policy_key`). `None` records none.
    reporter_policy_key: str | None = None
    # Builds and settles the version's description record in the transaction that writes the
    # version row. `None` writes no record.
    describer: VersionDescriber | None = field(default=None, compare=False)
    # The dataset and version of each root of the recipe a published frame came with, which is
    # stored after the version, with an empty text for what a root leaves out. The write judges them
    # for withdrawals and does not store them.
    recipe_roots: tuple[tuple[str, str], ...] = field(default=(), compare=False)

    def __post_init__(self) -> None:
        if (self.base_content_version is None) != (self.frame_summed is None):
            raise ValueError(
                "frame_summed is set exactly when base_content_version is: "
                f"base_content_version={self.base_content_version!r} "
                f"frame_summed={self.frame_summed!r}"
            )


@dataclass(frozen=True)
class LateFields:
    """Members of a stored description record to fill once, and what they arrived by.

    `derived` members follow the fill: the write that fills a `values` member sets them too,
    replacing what they had, and a write that fills nothing leaves them as they are.
    `continuations` follows the fill the same way on the version row: a published frame's
    continuations (`dfo_apis.stores.dataset_records.version_facts.FrameLineage.continuations`) derived from the steps
    the fill brings, replacing those its publish stored; `None` leaves them.
    """

    values: Mapping[FieldPath, JsonValue]
    basis: Basis
    derived: Mapping[FieldPath, JsonValue] = field(default_factory=dict)
    continuations: Sequence[Mapping[str, object]] | None = None


class DescriptionDiverges(Exception):
    """A write's evidence states facts of a version that differ from those its description
    record has. `pointer` names the request member that included them."""

    def __init__(self, message: str, *, pointer: str) -> None:
        self.pointer = pointer
        super().__init__(message)


def log_description_build_failure(version: VersionRecord) -> None:
    """Log, at error level with the exception in hand, that `version`'s description record
    could not be built."""
    logger.exception(
        "%s id=%s content_version=%s",
        DESCRIPTION_BUILD_FAILED_MARKER,
        version.subject_id,
        version.content_version,
    )


class VersionDescriber(Protocol):
    """How a version write records the version's `DescriptionRecord`.

    The writer calls it inside the transaction that writes the version row. A version that
    has no record gets the one `describe` builds from the version as stored, so a write that
    found the row already recorded describes the stored facts, not the facts supplied by the write. A version that
    has one gets the late fields `settle` returns. Both run with no I/O. Any
    exception either raises, other than `DescriptionDiverges`, is a defect: the writer logs it
    (`log_description_build_failure`) and stores the version without touching its record.
    """

    def describe(
        self, version: VersionRecord, *, base: DescriptionRecord | None
    ) -> DescriptionRecord | None:
        """The record of `version`, whose facts and frame hash are the stored ones. `base` is
        the stored record of the version `version.base_content_version` names, `None` when it
        names none or that version has no record. `None` when no record can be built."""
        ...

    def settle(self, stored: DescriptionRecord, *, version: VersionRecord) -> LateFields | None:
        """The late fields this write fills in `stored`, or `None` for none.

        Raises:
            DescriptionDiverges: this write's evidence contradicts `stored`.
        """
        ...


@dataclass(frozen=True)
class VersionWrite:
    """Everything one serve writes for a version, for `VersionRecordWriter.write_version`.

    `record` is inserted once, and its `artifacts` (the canonical frame and observation-group statistics, which
    depend on no option and have no fact a render reads) are linked whoever inserted it. Their
    inventory rows are written before it (`VersionRecordWriter.write_inventory`).

    `judged_built_at` is the `built_at` of the catalogue build that judged this call's
    record (`manifest.JudgedIncompleteAfter.built_at`), `None` when this call judged none. It is
    kept apart from `record`'s `incomplete_after_built_at`, which a version on record keeps from
    its stored judgement when this call judged none. On a version already on record whose
    stored judgement names a build, only a write judged by that build or a later one stores the
    reads its build made of the frame again (`version_store._refresh_rebuilt_reads`).

    `read_at` is when the serve's build began reading its sources. A takedown's block that stood
    at that moment or after it refuses the write (`dataset_blocks.refusing_block`), and with
    `None` only one that stands now does. `rows_checked` is what the build compared its rows with
    (`BuildStart.withheld`).
    """

    record: VersionRecord
    judged_built_at: datetime | None = None
    read_at: datetime | None = None
    rows_checked: RowsChecked = NOT_CHECKED


@dataclass(frozen=True)
class WrittenVersion:
    """What a `write_version` call stored.

    `state` is the version the response serves, read in the same transaction. `created` says
    this call inserted it, so `state` has this call's body. Otherwise it has the stored one.
    """

    created: bool
    state: VersionState


@dataclass(frozen=True, kw_only=True)
class DerivedRecordWrite:
    """What `VersionRecordWriter.store_derived_facts` did: `updated`, the links of the frame
    file the version has, 0 when it links no such file and nothing was written, and
    `stored`, the record stored under the write's stamp after the call, `None` when none is."""

    updated: int
    stored: Mapping[str, object] | None


@dataclass(frozen=True)
class BuildStart:
    """What a build reads before it starts (`VersionRecordWriter.refuse_blocked`). `read_at` is the
    store's clock, which stamps a lift too, as the time it begins reading (`VersionWrite.read_at`).
    `withheld` has the source rows that it may not have read
    (`stores.database.withheld_rows.refusing`). `VersionRecordWriter.rows_refusal` gives the
    refusal of a build that did."""

    read_at: datetime
    withheld: frozenset[WithheldRows] = frozenset()


class VersionRecordWriter(Protocol):
    def record_version(self, record: VersionRecord, *, trace_id: str | None = None) -> bool:
        """Insert the immutable record once. Return `True` only when this call creates the
        row, including under concurrent first writes.

        Raises:
            SnapshotRevoked: The version is a derived frame that is revoked, or was computed at
                any depth from a version withdrawn when the transaction reads it. Or it is new
                and groups or cuts a withdrawn version or, with no base version, a takedown
                blocks its dataset. Nothing is written.
            NamedRowsRead: The version is new, and an operator named a source row that a version
                it groups, cuts or was computed from has. Nothing is written.
        """
        ...

    def record_artifact(
        self,
        *,
        subject_id: str,
        content_version: str,
        artifact: ArtifactRecord,
        trace_id: str | None = None,
    ) -> str:
        """Add one rendering, idempotent on `(subject_id, content_version, rendering_key)`.
        Return the digest linked under `artifact`'s rendering key after the call. That is
        `artifact`'s, or the one a link kept."""
        ...

    def record_move_facts(
        self, *, subject_id: str, content_version: str, move_facts: Mapping[str, object]
    ) -> None:
        """Insert `move_facts`, a row of the move facts of a file of `{subject_id,
        content_version}` (`manifest_models.facts_row`), under the file's digest and the key it
        names, unless a row of them is stored, which it keeps: a row is final for its key.

        Raises:
            DatasetsStoreUnavailable: The store failed."""
        ...

    def store_derived_facts(
        self,
        *,
        subject_id: str,
        content_version: str,
        artifact_digest: str,
        move_facts: Mapping[str, object],
    ) -> DerivedRecordWrite:
        """Store `move_facts`, the record the run that computed the derived version
        `{subject_id, content_version}` wrote of its frame (`analysis.derived_facts_stamp`),
        for `artifact_digest`, its frame file, as the row of the stamp `move_facts` names
        (`datasets.move_facts`, `manifest_models.DERIVED_JUDGED`), in place of the record
        stored under that stamp, a record of none included, so the last run to write under a
        stamp wins. Each derived stamp keeps its record, so a write under one stamp
        replaces no record under another. Return how many links of the file the version has,
        none when it links no such file and nothing is written, and the record stored after
        the call (`DerivedRecordWrite`)."""

    def read_derived_facts(
        self, *, subject_id: str, content_version: str, artifact_digest: str, stamp: str
    ) -> Mapping[str, object] | None:
        """The record `store_derived_facts` last wrote for the frame file `artifact_digest` of
        `{subject_id, content_version}` under `stamp`, the derived stamp the caller serves
        (`analysis.derived_facts_stamp`), or `None` when none stands under it.

        Raises:
            DatasetsStoreUnavailable: The store could not be read."""

    def write_inventory(
        self, entries: Sequence[InventoryEntry], *, subject_id: str, content_version: str
    ) -> None:
        """Write `entries`, the inventory rows the artefacts a serve of `subject_id` at
        `content_version` stored owe, in one transaction (`inventory.write_entry`), before the
        version write links them. A row no link names yet is harmless: the reconciliation sweep
        counts its object as neither orphaned nor missing.

        Raises:
            ArtifactRecordConflictError: A recorded row differs in bucket or size. It includes
                `subject_id` and `content_version`, and nothing is written.
            DatasetsStoreUnavailable: The store failed. Nothing is written.
        """
        ...

    def refuse_blocked(self, subject_id: str) -> BuildStart:
        """Refuse a build of `subject_id` before it starts, and say when it begins reading and which
        source rows it may not read, in one transaction.

        Raises:
            BuildBlocked: A block stands on the dataset, or on one it is derived from.
            DatasetsStoreUnavailable: The store could not be read."""
        ...

    def rows_refusal(self, rows: WithheldRows) -> NamedRowsRead:
        """The refusal of a build that read `rows`, one of `BuildStart.withheld`.

        Raises:
            DatasetsStoreUnavailable: The store could not be read."""
        ...

    def write_version(self, write: VersionWrite, *, trace_id: str | None = None) -> WrittenVersion:
        """Store `write` in one transaction. It writes the record and its links, and reads back
        the version the response serves. A version whose rows a takedown withdrew is stored with
        its revocation, which the state read back has. The caller moves the head to it and refuses.

        Raises:
            SnapshotRevoked: A takedown blocks the dataset, or one it is derived from, or an
                operator named source rows since `VersionWrite.rows_checked` that the build can
                have read. Nothing is written, whether or not the version is on record."""
        ...

    def record_rendering_names(self, names: Sequence[RenderingName]) -> None:
        """Insert `names` in one transaction (`datasets.rendering_name`), keeping a row already
        stored under a name's `(spec_id, frame_version)`.

        Raises:
            DatasetsStoreUnavailable: The store failed. Nothing is written."""
        ...


class NullVersionRecordWriter:
    """Records nothing: the injection point / interface other `VersionRecordWriter`
    implementations plug into (see `datasets_surface`'s `version_writer`
    parameter).
    """

    def record_version(self, record: VersionRecord, *, trace_id: str | None = None) -> bool:
        # No stored row can win a concurrent insert race.
        return True

    def record_artifact(
        self,
        *,
        subject_id: str,
        content_version: str,
        artifact: ArtifactRecord,
        trace_id: str | None = None,
    ) -> str:
        return artifact.artifact_digest

    def record_move_facts(
        self, *, subject_id: str, content_version: str, move_facts: Mapping[str, object]
    ) -> None:
        pass

    def store_derived_facts(
        self,
        *,
        subject_id: str,
        content_version: str,
        artifact_digest: str,
        move_facts: Mapping[str, object],
    ) -> DerivedRecordWrite:
        # Nothing is linked, so no link stores the record.
        return DerivedRecordWrite(updated=0, stored=None)

    def read_derived_facts(
        self, *, subject_id: str, content_version: str, artifact_digest: str, stamp: str
    ) -> Mapping[str, object] | None:
        # Nothing is linked, so no record is stored.
        return None

    def write_inventory(
        self, entries: Sequence[InventoryEntry], *, subject_id: str, content_version: str
    ) -> None:
        pass

    def refuse_blocked(self, subject_id: str) -> BuildStart:
        # No store has a block to read.
        return BuildStart(read_at=datetime.now(UTC))

    def rows_refusal(self, rows: WithheldRows) -> NamedRowsRead:
        return NamedRowsRead(id=rows.version_id, content_version=rows.version_id, reason=None)

    def write_version(self, write: VersionWrite, *, trace_id: str | None = None) -> WrittenVersion:
        # Every write creates, and nothing is linked for a response to list.
        return WrittenVersion(created=True, state=unlinked_state(write.record))

    def record_rendering_names(self, names: Sequence[RenderingName]) -> None:
        pass


def unlinked_state(record: VersionRecord) -> VersionState:
    """`record` as a stored version with no revocation and no linked location."""
    return VersionState(
        version=StoredVersion(
            subject_id=record.subject_id,
            subject_kind=record.subject_kind,
            content_version=record.content_version,
            schema_version=record.schema_version,
            facts=record.facts,
            base_content_version=record.base_content_version,
            frame_sha256=record.frame_sha256,
            frame_summed=record.frame_summed,
        ),
        revocation=None,
        locations=[],
    )


NULL_VERSION_RECORD_WRITER = NullVersionRecordWriter()


@dataclass(frozen=True)
class ListedVersion:
    """One stored version of a subject. `base_content_version` names the raw version a derived
    version (a full groupby collapse, a party-totals cut, or both) was rendered from, and is
    `None` on every other version. `recorded_at` is when its record was written. `renderings`
    has the rendering of each file linked under the version, in the order
    `SnapshotReader.read_artifact_locations` returns them. A derived version's options are read
    from them (`dfo_apis.datasets.render.recorded_rendering`).

    `holds_party_role` says whether the version's frame has a party role (`holds_party_role`),
    so whether a file of it that `carries_party_kind` contains party-kind cells. It is read from
    the role columns of the output profile the version stored when it was written. A version
    stored without one has `False` when a file of it that `carries_party_kind` is linked
    under the `NO_PARTY_ROLE` salt, which only a frame with no party role is linked under, and
    `None` otherwise, since nothing it stores says.
    """

    content_version: str
    base_content_version: str | None
    recorded_at: datetime
    renderings: tuple[Mapping[str, object], ...] = ()
    holds_party_role: bool | None = None


@dataclass(frozen=True)
class HeadLink:
    """One file linked under a version: its `rendering`, and every raw head a write named as
    making it (`datasets.version_artifact_head`), empty on a link no write named a head for, as
    on every link under a raw version and every link written before links recorded heads.
    `rendered_under` maps each of those heads whose row records it to the stamp
    (`rendering_stamp`) of the code index and render format the last write naming that head
    rendered the file under, and `read_at` each head whose row records it to the last time an
    analysis root read the file as the rendering made from that head
    (`render_ahead.READ_MARK_INTERVAL`)."""

    rendering: Mapping[str, object]
    heads: frozenset[str] = frozenset()
    rendered_under: Mapping[str, str] = field(default_factory=dict)
    read_at: Mapping[str, datetime] = field(default_factory=dict)


@dataclass(frozen=True)
class ReadRendering:
    """A rendering an analysis root read as made from some head of its dataset, and the last
    time it did (`datasets.version_artifact_head.read_at`)."""

    rendering: Mapping[str, object]
    read_at: datetime


@dataclass(frozen=True)
class HeadVersion:
    """A version a listing by head names (`VersionLister.list_head_versions`), with every file
    linked under it (`links`), whichever heads each names. `base_content_version` is the base its
    record keeps, the one it was first recorded from. `labels_incomplete` says its output
    profile's labels were not read (`ManifestFacts.labels_incomplete`), so a later write of it
    reads them (`version_store._refresh_labelled_profile`)."""

    content_version: str
    base_content_version: str | None
    links: tuple[HeadLink, ...] = ()
    labels_incomplete: bool = False


@dataclass(frozen=True)
class VersionsPageKey:
    """Where a page of a versions listing ends: the last listed version's `recorded_at` and
    `content_version`, the listing's sort key."""

    recorded_at: datetime
    content_version: str


class VersionLister(Protocol):
    def list_versions(self, subject_id: str) -> list[ListedVersion]:
        """Return the subject's stored versions, newest first. Empty when it has none."""
        ...

    def list_head_versions(
        self, subject_id: str, *, head_content_version: str
    ) -> list[HeadVersion]:
        """Return the subject's versions that link a file made from `head_content_version` or
        are recorded as derived from it, newest first, each with every file linked under it.
        Empty when it has none."""
        ...

    def list_servable_versions(
        self, subject_ids: Sequence[str], *, after: VersionsPageKey | None, limit: int
    ) -> list[ListedVersion]:
        """Return at most `limit` versions recorded under any of `subject_ids`, newest first,
        starting after `after`. A version lists once, from its record under the earliest of
        `subject_ids` that records it, and is left out when that record's version or base
        version is revoked under any of them."""
        ...

    def list_read_renderings(self, subject_id: str, *, read_since: datetime) -> list[ReadRendering]:
        """Return each rendering of the subject's links that an analysis root read as made from
        any head at or after `read_since`, once with its latest read, latest first."""
        ...

    def renderings_read_since(self, subject_id: str, *, read_since: datetime) -> bool:
        """Whether an analysis root read a rendering of the subject's links as made from any
        head at or after `read_since`."""
        ...

    def mark_rendering_read(
        self,
        subject_id: str,
        *,
        content_version: str,
        head_content_version: str,
        rendering_keys: Sequence[str],
        read_at: datetime,
        unless_read_since: datetime,
    ) -> None:
        """Record `read_at` as the last read of the links under `content_version` keyed by any
        of `rendering_keys`, as made from `head_content_version`, unless they record a read at
        or after `unless_read_since`. A link with no row for that head records nothing."""
        ...

    def mark_files_read(
        self,
        subject_id: str,
        *,
        content_version: str,
        artifact_digests: Sequence[str],
        read_at: datetime,
        unless_read_since: datetime,
    ) -> None:
        """Record `read_at` as the last read of each file of `artifact_digests` linked under
        `{subject_id, content_version}` (`datasets.file_read`), the read a move facts sweep
        selects by, unless its row records a read at or after `unless_read_since`.

        Raises:
            DatasetsStoreUnavailable: The write failed."""
        ...

    def read_frame_stat_vars(self, subject_id: str, content_version: str) -> list[str] | None:
        """Return the statistical variables with rows in the version's stored frame, as bare dcids, as an
        analysis read recorded them (`record_frame_stat_vars`), or `None` when none did."""
        ...

    def record_frame_stat_vars(
        self,
        subject_id: str,
        content_version: str,
        *,
        stat_vars: Sequence[str],
        recorded_at: datetime,
    ) -> None:
        """Record `stat_vars`, the statistical variables with rows in the version's stored frame, unless a
        read recorded them already."""
        ...

    def read_sum_refused(
        self,
        subject_id: str,
        content_version: str,
        *,
        options_sha256: str,
        rendered_under: str,
        fold_version: int,
        method_status: str,
    ) -> dict[str, str] | None:
        """Return the `{axis, precondition}` of the `rollup_not_summable` a read of the version
        with the mint options whose RFC 8785 JSON hashes to `options_sha256` met under
        `rendered_under` (`rendering_stamp`), the fold `fold_version`
        (`dfo_data_tools.materialise.output.reshape.SUM_FOLD_VERSION`) and the measurement-method classification
        `method_status` (`dfo_data_tools.indexes.source_facts.method_status.method_status_classes_digest`), or `None`
        when none is recorded."""
        ...

    def record_sum_refused(
        self,
        subject_id: str,
        content_version: str,
        *,
        options_sha256: str,
        rendered_under: str,
        fold_version: int,
        method_status: str,
        refused: Mapping[str, str],
        recorded_at: datetime,
    ) -> None:
        """Record `refused`, the `{axis, precondition}` a read of the version with the mint
        options hashing to `options_sha256` met under `rendered_under`, the fold
        `fold_version` and the classification `method_status`, unless it is recorded
        already."""
        ...

    def read_rendering_name(self, spec_id: str, frame_version: str) -> RenderingName | None:
        """The row naming the frame `{spec_id, frame_version}`, written with the link of its file
        or by a mint (`rendering_names`), or `None` when none was written.

        Raises:
            DatasetsStoreUnavailable: The store could not be read."""
        ...


@dataclass(frozen=True)
class MaterialisationRecord:
    """One materialisation run, stored as a `datasets.materialisation` row.

    `dependencies` is the run's fingerprint (`dfo_data_tools.materialise.run.dependencies.Dependencies.as_json`).
    `selection` has the run's `trace.facets` under `facets`, and `conversion` its
    `trace.conversion` entries under `entries`, which name
    the rate and deflator table row digests, or `None` for an unconverted run.
    `code_index_stamp` is the code index's content hash, and `dfo_data_tools.platform.generation` the graph
    service's serving revision, `None` when unknown. The store stamps `materialised_at`.
    `materialiser_build` names the release that ran it and is never empty. `read_at` is when the
    run began reading its sources (`VersionWrite.read_at`), which the row does not store.
    """

    subject_id: str
    content_version: str
    trigger: Trigger
    materialiser_build: str
    frame_grammar_version: str
    code_index_stamp: str
    origin_catalogue_build_id: str
    coverage_stamp: str | None
    graph_generation: str | None
    dependencies: Mapping[str, object]
    selection: Mapping[str, object]
    conversion: Mapping[str, object] | None
    trace_id: str | None
    read_at: datetime | None = None

    def __post_init__(self) -> None:
        assert self.materialiser_build, "a materialisation run names the build that ran it"


@dataclass(frozen=True)
class SubjectHead:
    """`confirmed_at` advances when a freshness check confirms the head or a materialisation
    advances it. `materialised_at` advances only when materialisation writes a version.
    Maximum-age checks use it.

    `materialisation_id` names the `datasets.materialisation` row of the run that produced
    the head's version, and `dependencies` is that run's fingerprint as stored, which
    freshness compares. Both are `None` on a head written before runs were recorded, and
    `dependencies` is `None` on a head whose run produced another version.

    `family` is the member family the head's latest admission stated, a run's or a freshness
    check's, with the head confirmation it was stated at and the member-resolution inputs it
    was resolved under (`adapter.family_basis`). A head serve states it only while its
    `confirmed_at` equals the head's and its `basis` the serving one. A write that moves
    the head without stating a family leaves it behind, and a moved basis resolves families
    afresh.
    `None` on a head no write has reached since the column was added.

    `labels_incomplete` says whether the head's version record has an output profile whose
    labels were not read (`ManifestFacts.labels_incomplete`). `mixed_latest_window` says
    whether that record stores a `latest` applied window (`coverage.window`) whose start and
    end years differ. `revoked` says whether the head's version is revoked under `subject_id`.
    `serves_excluded_series` says whether that record has rows of a series the origin registry
    excludes (`excluded_series.serves_excluded_series`). A head a write returns is read back in
    the write's transaction, so it states what a later head read states.
    """

    subject_id: str
    content_version: str
    confirmed_at: datetime
    materialised_at: datetime
    materialisation_id: int | None
    dependencies: Mapping[str, object] | None
    family: RecordedFamily | None = None
    labels_incomplete: bool | None = None
    mixed_latest_window: bool = False
    serves_excluded_series: bool = False
    revoked: bool = False


@dataclass(frozen=True)
class HeadFence:
    """The operation claim a worker run advances the head under: the `datasets.operation` row
    `operation_id` must still be `running` at `attempt_count` `attempt`."""

    operation_id: str
    attempt: int


class HeadFenceLost(Exception):
    """A fenced head advance found its operation claimed by another attempt or is not
    `running`, and wrote neither the run's row nor the head."""

    def __init__(self, fence: HeadFence) -> None:
        super().__init__(
            f"operation {fence.operation_id!r} is no longer running at attempt {fence.attempt}"
        )
        self.fence = fence


class HeadWriter(Protocol):
    def advance_head(
        self,
        *,
        materialisation: MaterialisationRecord,
        family: StatedFamily,
        basis: str,
        expected_materialisation_id: int | None,
        fence: HeadFence | None = None,
    ) -> SubjectHead | None:
        """Insert the run's row and, in the same transaction, move the subject's head to the
        run's version only if the head still names the run `expected_materialisation_id`.

        The caller passes the `materialisation_id` of the head read before materialisation,
        `None` for no head. `None` matches an empty row or a head that names no run, so of two
        writers with one expectation only the first applies, whatever versions they produce.
        An applied write sets both timestamps to the run's `materialised_at`, names the run, stores
        its dependencies and the `family` its trace states, resolved under `basis`, as a
        `RecordedFamily` stated at the run's `materialised_at`, and returns the stored head. A
        mismatch keeps the run's row, leaves the head unchanged, and returns `None`. The caller
        rereads the head to find the winner. A failure writes neither.

        A `fence` makes the same transaction first lock the fence's operation row and check it
        is still `running` at the fence's attempt. When it is not, the call raises
        `HeadFenceLost` and writes neither. A claim that races the write either commits first,
        and the write refuses, or waits until the write commits. `None` checks nothing.

        Raises:
            SnapshotRevoked: A takedown blocks the dataset, or one it is derived from
                (`VersionWrite.read_at`). Neither row is written.
        """
        ...

    def confirm_head(
        self,
        *,
        subject_id: str,
        content_version: str,
        family: StatedFamily,
        basis: str,
    ) -> SubjectHead | None:
        """Advance `confirmed_at` and store `family`, the family the confirming check resolved
        under `basis`, as a `RecordedFamily` stated at that confirmation, only if the stored
        version matches. Leave the version, `materialised_at`, and dependencies unchanged. Return
        `None` on a mismatch or missing row.
        """
        ...


@dataclass(frozen=True)
class StoredHeadRead:
    """The head a stored read of one registered spec would judge, as
    `HeadReader.read_stored_heads` reads it: the head of the spec's served id, or `None`, and
    whether the version it names is withdrawn, that is, has no record or is revoked, or its
    base version is, under the served id or the spec's id (`read_stored_version`)."""

    head: SubjectHead | None
    withdrawn: bool = False


class HeadReader(Protocol):
    def read_head(self, subject_id: str) -> SubjectHead | None:
        """`None` when no head has ever been written for this subject."""
        ...

    def read_stored_heads(
        self, spec_ids: Sequence[str], *, served_id: Callable[[StoredDefinition], str | None]
    ) -> dict[str, StoredHeadRead]:
        """For each of `spec_ids` that is registered, the head of its served id, the id
        `served_id` gives for its stored definition, and that head's version state, read in one
        transaction. A spec missing from the result is unregistered, has no served id
        (`served_id` gives `None`), or is quarantined: the spec, a served id bound to it, or
        its served id. Reads only."""
        ...


class HeadStore(HeadReader, HeadWriter, Protocol):
    """Before deciding a new version, writers read the head and pass it to `advance_head`.
    The definition door also reads heads. `LiveHeadStore` implements both protocols.
    """


class NullHeadWriter:
    """No-op `HeadStore` for surfaces without persistence. `advance_head` accepts any expected
    run and any fence, and returns a head stamped with the current time that names no run and
    states the run's family. `confirm_head` and `read_head` return `None`, and
    `read_stored_heads` reads no spec.
    """

    def advance_head(
        self,
        *,
        materialisation: MaterialisationRecord,
        family: StatedFamily,
        basis: str,
        expected_materialisation_id: int | None,
        fence: HeadFence | None = None,
    ) -> SubjectHead:
        now = datetime.now(UTC)
        return SubjectHead(
            subject_id=materialisation.subject_id,
            content_version=materialisation.content_version,
            confirmed_at=now,
            materialised_at=now,
            materialisation_id=None,
            dependencies=materialisation.dependencies,
            family=RecordedFamily(stated=family, confirmed_at=now, basis=basis),
        )

    def confirm_head(
        self, *, subject_id: str, content_version: str, family: StatedFamily, basis: str
    ) -> SubjectHead | None:
        return None

    def read_head(self, subject_id: str) -> SubjectHead | None:
        return None

    def read_stored_heads(
        self, spec_ids: Sequence[str], *, served_id: Callable[[StoredDefinition], str | None]
    ) -> dict[str, StoredHeadRead]:
        return {}
