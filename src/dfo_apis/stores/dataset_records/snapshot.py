"""Snapshot version, artefact-location and revocation records for dataset retrieval and pinning.

Working-tier artefacts expire 30 days after `stored_at`. Pinned artefacts are permanent. Artifact
links retain the rendering and media type recorded for each version.

`read_servable_version` is the one check every stored-version read makes: the version exists,
neither it nor its base version is revoked, a derived frame was computed from no withdrawn
version, and a named digest is linked to it. The snapshot, pin and download doors, the definition
head path and Presentation's frame reads call it.

A version stores its facts in columns of `datasets.version_record` (`VERSION_FACT_COLUMNS`): a
dataset version its `ManifestFacts`, from which every read assembles the wire manifest, and a
published derived frame its `FrameLineage`. `version_fact_values` encodes facts for those
columns and `LiveSnapshotReader.read_version` decodes them. Every row has one of the two:
migration 0030's insert trigger fills a row written with only `immutable_body` from that body,
and migration 0031 fills the rows older than the trigger. A row with neither, whose body
names neither `prepared_at` nor `input_content_versions`, refuses with `VersionFactsMissing`.
`frame_sha256` has the hash of the version's frame, NULL on a row written before versions
stored it. `frame_summed` says whether a derived version's frame has its summed rows (migration
0038).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import Protocol, cast

from dfo_apis.stores.database.ops_proofs import withdrawn_frame
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_data_tools.platform.wire.problem import Refusal

# The protection `with_inputs_judged` gives: an `ocv_` frame computed at any
# depth from a withdrawn version is refused at its own addresses, which are its manifest,
# description, files, export, pin, and Presentation's frame route. The rollback check
# (`stores/database/migrate.py`) refuses an image without this line once a version is taken down.
# The line does not cover a card stored in a share (`withdrawn_components_and_inputs_in_shares`).
HONOURS = "withdrawn_inputs_at_computed_addresses"

# The 30-day working-tier retention clock ignores downloads.
WORKING_TIER_RETENTION = timedelta(days=30)


def working_tier_expired(stored_at: datetime, *, now: datetime) -> bool:
    """Whether a working-tier artefact is more than 30 days old. Pinned locations are permanent."""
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


class BuildBlocked(SnapshotRevoked):
    """A build of a dataset that a takedown blocks, naming the version taken down. A caller
    reads it as `SnapshotRevoked`. An operator can lift the block."""


class NamedRowsRead(BuildBlocked):
    """A build or a calculation that read source rows an operator named as wrong, naming the version
    taken down that showed them (`stores.database.withheld_rows`). It is known only once the
    source or the stored rows were read."""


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
class ManifestFacts:
    """The facts a dataset version stores, from which a read assembles its manifest
    (`dfo_apis.datasets.versions.manifests.manifest.stored_manifest`).

    `definition`, `coverage`, `citation`, `trace` and each entry of `warnings` have the
    manifest member of that name as the wire model dumps it. `series_count` and
    `series_coverage_stamp` are `None` on a version minted before the manifest included them.
    `output_profile` is the version's `OutputProfile` JSON, `None` on a version minted before
    versions stored it. `series_conversions` has one conversion record per converted observation group,
    `None` on an unconverted version and on a derived one. Otherwise it is the list of
    per-group entries `dfo_data_tools.materialise.conversion.series_conversion.encode_series_conversions` gives, or the
    packed object `decode_series_conversion_entries` also reads.
    `default_scope_plural` says whether the mint's default place scope had more than one place,
    `None` on a collapse and on a version minted before versions stored it.
    `incomplete_after` has how complete the version's rows are, judged per source at its mint
    (`dfo_apis.datasets.versions.manifests.coverage.incomplete_after`): one `dfo_apis.datasets.models.manifest.IncompleteAfter`
    per group of partial or unjudged cells, empty when every cell is complete, and `None` when
    the mint had no catalogue or the version was recorded before versions stored it.
    `incomplete_after_built_at` is the `built_at` of the origin catalogue build that judged
    `incomplete_after`, a collapse's that of its base's, and `None` with it or on a version
    recorded before versions stored it.
    `labels_incomplete` says why `output_profile`'s graph fields were not read
    (`dfo_apis.datasets.serving.reads.serve.LabelsIncomplete`): `deadline` when the label read ran out of time,
    `graph_error` when the graph failed it. Every ref then counts as missing each graph field
    (`dfo_data_tools.materialise.output.profile.MeasuredProfile.unlabelled`). `None` when the labels were read, and
    on a version recorded before versions stored it or by an image that does not write it,
    neither of which records a profile whose read failed.
    """

    prepared_at: datetime
    definition: Mapping[str, object]
    coverage: Mapping[str, object]
    citation: Mapping[str, object]
    trace: Mapping[str, object]
    warnings: Sequence[Mapping[str, object]]
    series_count: int | None = None
    series_coverage_stamp: str | None = None
    output_profile: Mapping[str, object] | None = None
    series_conversions: dict[str, object] | list[Mapping[str, object]] | None = None
    default_scope_plural: bool | None = None
    incomplete_after: Sequence[Mapping[str, object]] | None = None
    incomplete_after_built_at: datetime | None = None
    labels_incomplete: str | None = None


@dataclass(frozen=True)
class FrameLineage:
    """The facts a published derived frame stores: the versions it was derived from, the
    composed statistical variables its stored body described, `None` when it described none, and the
    continuations of its observation groups. The publish door stores no composed statistical variables. The description
    record reads the stored entries (`dfo_apis.datasets.versions.manifests.description_steps.composed_variables`).

    `continuations` has the entries the publish door derived from the versions the frame was
    computed from (`dfo_apis.datasets.wire.records.lineage_continuations`), each a
    `dfo_data_tools.materialise.vocabulary.continued_series.ContinuedSeries.as_entry`, empty when the frame has no
    continued groups, and `None` on a version recorded before versions stored them, until the
    `backfill-descriptions` task fills it.

    `incomplete_after` has the entries the publish door derived from the same versions for
    the frame's rows (`dfo_apis.datasets.versions.manifests.lineage_incomplete`), each a
    `dfo_apis.datasets.models.manifest.IncompleteAfter`, every cell listed, the complete ones as
    `unmarked`. `None` when an input's record is unknown and on a version recorded before
    versions stored it, which reads as unknown. `incomplete_after_built_at` is the newest
    `built_at` among the catalogue builds that judged the input records it was derived from,
    `None` when one of them names none."""

    input_content_versions: Sequence[str]
    composed_stat_vars: Sequence[Mapping[str, object]] | None = None
    continuations: Sequence[Mapping[str, object]] | None = None
    incomplete_after: Sequence[Mapping[str, object]] | None = None
    incomplete_after_built_at: datetime | None = None


type VersionFacts = ManifestFacts | FrameLineage

# The fact columns of `datasets.version_record`, in the order `version_fact_values` gives
# their values.
VERSION_FACT_COLUMNS = (
    "prepared_at",
    "definition",
    "coverage",
    "citation",
    "trace",
    "warnings",
    "series_count",
    "series_coverage_stamp",
    "output_profile",
    "series_conversions",
    "default_scope_plural",
    "input_content_versions",
    "composed_stat_vars",
    "continuations",
    "incomplete_after",
    "incomplete_after_built_at",
    "labels_incomplete",
    "missing_year",
)

# The `coverage` member stored in its column, outside `coverage` and the `coverage` of
# `immutable_body`, since an image whose `CoverageModel` does not name it refuses a coverage
# object containing it (migration 0063).
_OWN_COLUMN_COVERAGE = "missing_year"


def stored_coverage(coverage: Mapping[str, object]) -> dict[str, object]:
    """`coverage` as the `coverage` column and the `coverage` of `immutable_body` store it,
    without the member its column stores (`_OWN_COLUMN_COVERAGE`)."""
    return {key: value for key, value in coverage.items() if key != _OWN_COLUMN_COVERAGE}


def own_column_coverage(coverage: Mapping[str, object]) -> str | None:
    """The `missing_year` column's value for `coverage`, NULL when it states none."""
    return _json(coverage.get(_OWN_COLUMN_COVERAGE))


def _json(value: object) -> str | None:
    # A JSON parameter goes as text: the driver would send a list as a Postgres array.
    return None if value is None else json.dumps(value)


def version_fact_values(facts: VersionFacts) -> tuple[object, ...]:
    """The values of `VERSION_FACT_COLUMNS` for `facts`, NULL for the other kind's columns."""
    if isinstance(facts, FrameLineage):
        return (
            *(None,) * 11,
            _json(list(facts.input_content_versions)),
            _json(None if facts.composed_stat_vars is None else list(facts.composed_stat_vars)),
            _json(None if facts.continuations is None else list(facts.continuations)),
            _json(None if facts.incomplete_after is None else list(facts.incomplete_after)),
            facts.incomplete_after_built_at,
            None,
            None,
        )
    return (
        facts.prepared_at,
        _json(dict(facts.definition)),
        _json(stored_coverage(facts.coverage)),
        _json(dict(facts.citation)),
        _json(dict(facts.trace)),
        _json(list(facts.warnings)),
        facts.series_count,
        facts.series_coverage_stamp,
        _json(None if facts.output_profile is None else dict(facts.output_profile)),
        _json(facts.series_conversions),
        facts.default_scope_plural,
        None,
        None,
        None,
        _json(None if facts.incomplete_after is None else list(facts.incomplete_after)),
        facts.incomplete_after_built_at,
        facts.labels_incomplete,
        own_column_coverage(facts.coverage),
    )


# The fact columns `version_fact_values` gives as a timestamp. Every other column it gives as
# JSON text, an integer, a string or a boolean.
_TIMESTAMP_FACT_COLUMNS = frozenset({"prepared_at", "incomplete_after_built_at"})
# The fact columns `version_fact_values` gives as JSON text.
_JSON_FACT_COLUMNS = frozenset(
    {
        "definition",
        "coverage",
        "citation",
        "trace",
        "warnings",
        "output_profile",
        "series_conversions",
        "input_content_versions",
        "composed_stat_vars",
        "continuations",
        "incomplete_after",
        "missing_year",
    }
)


def manifest_facts_document(facts: ManifestFacts) -> dict[str, object]:
    """`facts` as one JSON object keyed by `VERSION_FACT_COLUMNS`, each member the value
    `version_fact_values` stores in that column, a JSON column parsed and a timestamp in ISO
    8601. A v2 version row stores it (`datasets.v2_version.manifest`), and
    `manifest_facts_from_document` reads it back as `LiveSnapshotReader` reads the columns."""
    document: dict[str, object] = {}
    for column, value in zip(VERSION_FACT_COLUMNS, version_fact_values(facts), strict=True):
        if column in _TIMESTAMP_FACT_COLUMNS and value is not None:
            document[column] = cast(datetime, value).isoformat()
        elif column in _JSON_FACT_COLUMNS and value is not None:
            document[column] = json.loads(cast(str, value))
        else:
            document[column] = value
    return document


def manifest_facts_from_document(
    document: Mapping[str, object], *, subject_id: str, content_version: str
) -> ManifestFacts:
    """The facts `manifest_facts_document` encoded as `document`.

    Raises:
        VersionFactsMissing: `document` names no `prepared_at`.
    """
    row: dict[str, object] = {}
    for column in VERSION_FACT_COLUMNS:
        value = document.get(column)
        if column in _TIMESTAMP_FACT_COLUMNS and value is not None:
            value = datetime.fromisoformat(cast(str, value))
        row[column] = value
    facts = _version_facts(row, subject_id=subject_id, content_version=content_version)
    if not isinstance(facts, ManifestFacts):
        raise VersionFactsMissing(subject_id=subject_id, content_version=content_version)
    return facts


class VersionFactsMissing(Exception):
    """A version row with neither a dataset version's facts nor a published frame's
    lineage: one whose `immutable_body` names neither `prepared_at` nor
    `input_content_versions`. Migration 0030's insert trigger and migration 0031's backfill fill
    every other row, and 0031 fails while such a row exists."""

    def __init__(self, *, subject_id: str, content_version: str) -> None:
        self.subject_id = subject_id
        self.content_version = content_version
        super().__init__(
            f"version record subject_id {subject_id!r} content_version {content_version!r} "
            "stores no facts; its immutable_body names neither prepared_at nor "
            "input_content_versions"
        )


def _with_own_columns(
    coverage: Mapping[str, object], row: Mapping[str, object]
) -> Mapping[str, object]:
    """`coverage` with the member its column of `row` stores, when it states one."""
    stated = row.get(_OWN_COLUMN_COVERAGE)
    if stated is None or not isinstance(coverage, Mapping):
        return coverage
    return {**coverage, _OWN_COLUMN_COVERAGE: stated}


def _version_facts(
    row: Mapping[str, object], *, subject_id: str, content_version: str
) -> VersionFacts:
    """The facts a `VERSION_FACT_COLUMNS` row has. `prepared_at` and
    `incomplete_after_built_at` read in UTC, whatever the session's time zone."""
    prepared_at = cast("datetime | None", row["prepared_at"])
    stored_built_at = cast("datetime | None", row["incomplete_after_built_at"])
    built_at = None if stored_built_at is None else stored_built_at.astimezone(UTC)
    if prepared_at is not None:
        series_count = row["series_count"]
        default_scope_plural = row["default_scope_plural"]
        return ManifestFacts(
            prepared_at=prepared_at.astimezone(UTC),
            definition=cast("Mapping[str, object]", row["definition"]),
            coverage=_with_own_columns(cast("Mapping[str, object]", row["coverage"]), row),
            citation=cast("Mapping[str, object]", row["citation"]),
            trace=cast("Mapping[str, object]", row["trace"]),
            warnings=cast("list[Mapping[str, object]] | None", row["warnings"]) or [],
            series_count=None if series_count is None else int(cast(int, series_count)),
            series_coverage_stamp=cast("str | None", row["series_coverage_stamp"]),
            output_profile=cast("Mapping[str, object] | None", row["output_profile"]),
            series_conversions=cast(
                "dict[str, object] | list[Mapping[str, object]] | None",
                row["series_conversions"],
            ),
            default_scope_plural=(
                None if default_scope_plural is None else bool(default_scope_plural)
            ),
            incomplete_after=cast("list[Mapping[str, object]] | None", row["incomplete_after"]),
            incomplete_after_built_at=built_at,
            labels_incomplete=cast("str | None", row["labels_incomplete"]),
        )
    input_content_versions = cast("list[str] | None", row["input_content_versions"])
    if input_content_versions is not None:
        return FrameLineage(
            input_content_versions=input_content_versions,
            composed_stat_vars=cast("list[Mapping[str, object]] | None", row["composed_stat_vars"]),
            continuations=cast("list[Mapping[str, object]] | None", row["continuations"]),
            incomplete_after=cast("list[Mapping[str, object]] | None", row["incomplete_after"]),
            incomplete_after_built_at=built_at,
        )
    raise VersionFactsMissing(subject_id=subject_id, content_version=content_version)


@dataclass(frozen=True)
class StoredVersion:
    subject_id: str
    subject_kind: str
    content_version: str
    schema_version: int
    facts: VersionFacts
    # Collapsed versions record the raw materialisation's content version. Other versions use None.
    base_content_version: str | None = None
    # The hash of the version's frame (`dfo_frame_grammar.frame_sha256`), the same for every
    # encoding of the same rows. `None` on a version recorded before versions stored it.
    frame_sha256: str | None = None
    # On a derived version (`base_content_version` set), whether its frame has its summed
    # rows: `True` for the groupby collapse, `False` for the party-totals cut frame. `None` on a
    # version naming no base, and on a derived version not recorded with it, which renders from
    # its base frame when it is a party-totals cut with a groupby.
    frame_summed: bool | None = None


@dataclass(frozen=True)
class StoredArtifactLocation:
    """One version-linked artefact location, keyed by digest, rendering and tier. A digest can have
    multiple renderings or both working and pinned locations. `created_at` records the digest's
    first sighting. Promotion leaves it unchanged. `stored_at` starts this tier's retention clock.
    `move_facts` has the rows stored of the move facts of the file of `artifact_digest` in
    the version (`datasets.move_facts`), one per key the file was read under, each the JSON
    `dfo_apis.datasets.models.manifest.facts_row` writes: the rows its reader's `facts_stamp` names
    (`LiveSnapshotReader`).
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
    # `None` for a derived frame withdrawn by what it was computed from.
    revoked_at: datetime | None


@dataclass(frozen=True)
class VersionState:
    """A version record, the revocation that withdraws it, and every location linked to it, as
    one transaction reads them."""

    version: StoredVersion
    # The version's revocation, else its base version's, else, for a derived frame, the one its
    # inputs' withdrawal gives it (`_INPUT_WITHDRAWN`). `None` when none stands.
    revocation: Revocation | None
    # Every linked location, unfiltered by expiry, in `read_artifact_locations` order.
    locations: list[StoredArtifactLocation]
    # Whether the version is a derived frame whose inputs the store cannot name.
    inputs_unknown: bool = False


class SnapshotReader(Protocol):
    def read_version(self, subject_id: str, content_version: str) -> StoredVersion | None:
        """Return `None` when the subject/version pair has no record. Raise
        `VersionFactsMissing` for a record with no facts."""
        ...

    def read_artifact_locations(
        self, subject_id: str, content_version: str
    ) -> list[StoredArtifactLocation]:
        """Return all linked locations, unfiltered by expiry. Data renderings precede
        `series-statistics/1`. Each group is ordered by `(artifact_digest, rendering_key, tier)`.
        """
        ...

    def read_revocation(self, subject_id: str, content_version: str) -> Revocation | None:
        """Return the revocation record, or `None` when the version is live."""
        ...

    def artifact_inventoried(self, artifact_digest: str) -> bool:
        """Whether `datasets.artifact_inventory` has `artifact_digest`, bytes this deployment
        stored at some point."""
        ...

    def read_version_state(
        self, subject_id: str, content_version: str, *, revoked_under: Sequence[str] = ()
    ) -> VersionState | None:
        """Return the version, its or its base version's revocation, and its linked locations
        from one transaction. `None` when the subject/version pair has no record.

        A revocation of the version or its base version under `subject_id` or any id in
        `revoked_under` withdraws it, so a door that answers one version under several ids
        honours a revocation recorded under any of them. The withdrawal of any version a derived
        frame was computed from withdraws the frame (`ops_proofs.withdrawn_frame`)."""
        ...

    def read_versions_of(self, content_versions: Sequence[str]) -> list[StoredVersion]:
        """Every version recorded at one of `content_versions`, under any subject, read in one
        transaction, in no set order. Raise `VersionFactsMissing` for a record with no
        facts."""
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
    # Put data renderings before the auxiliary statistics file, even when `statistics` is
    # absent. Remaining keys make multiple renderings and tiers deterministic.
    "ORDER BY COALESCE((va.rendering ->> 'statistics') = 'series', false), "
    "va.artifact_digest, va.rendering_key, al.tier"
)

# The move facts rows of a version's files, keyed by file digest and read key (`move_facts`
# on each `StoredArtifactLocation`), in a fixed order.
_MOVE_FACTS_SQL = (
    "SELECT artifact_digest, move_facts FROM datasets.move_facts "
    "WHERE subject_id = %s AND content_version = %s{stamp} "
    "ORDER BY artifact_digest, stamp, judged"
)
# Narrows `_MOVE_FACTS_SQL` to the rows of one facts stamp and of the derived stamps built on it,
# which extend it after a `+` (`dfo_apis.datasets.analysis.runner.computing.derived_facts_stamp`).
_SERVING_STAMP_SQL = " AND (stamp = %s OR substr(stamp, 1, %s) = %s)"


class _EveryFactsRow:
    """The facts stamp of a read that loads every move facts row (`EVERY_FACTS_ROW`)."""

    def __repr__(self) -> str:
        return "EVERY_FACTS_ROW"


class _NoFacts:
    """The facts stamp of a read that loads no move facts row (`NO_FACTS`)."""

    def __repr__(self) -> str:
        return "NO_FACTS"


EVERY_FACTS_ROW = _EveryFactsRow()
"""Read every move facts row of a file, under any stamp (`LiveSnapshotReader`'s
`facts_stamp`): the readers of `datasets-maintenance` tasks, the reference gate's among them
(`datasets_api.maintenance`), and the bundles' readers before they are stamped: the surface's,
which `datasets_api.deps.Deps.serving` stamps for each request, and the worker's, which
`datasets_api.current.DefinitionDeps` stamps for each run."""

NO_FACTS = _NoFacts()
"""Read no move facts row: the locations carry none, for a reader of no move facts, as
Presentation's (`LiveSnapshotReader`'s `facts_stamp`)."""

FactsRows = str | _EveryFactsRow | _NoFacts
"""The move facts rows a snapshot read loads: those of a facts stamp and the derived stamps built
on it, `EVERY_FACTS_ROW` or `NO_FACTS`."""


def move_facts_rows(
    tx: Transaction, *, subject_id: str, content_version: str, stamp: FactsRows
) -> list[Mapping[str, object]]:
    """The move facts rows of the version's files: those of `stamp` and of the derived stamps
    built on it, every row for `EVERY_FACTS_ROW`, and none for `NO_FACTS`.

    Raises:
        TypeError: `stamp` is none of those, as `None`, which once meant every row.
    """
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
    """The version's linked locations (`_LOCATIONS_SQL`), each with the move facts rows of its
    file (`move_facts_rows` under `facts_stamp`), read in `tx`."""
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
    """`subject_id IN (...)` over `count` placeholders, the subjects whose revocation of a
    version withdraws it."""
    return f"subject_id IN ({', '.join(['%s'] * count)})"


def _stored_version(
    row: Mapping[str, object], *, subject_id: str, content_version: str
) -> StoredVersion:
    return StoredVersion(
        subject_id=subject_id,
        subject_kind=cast(str, row["subject_kind"]),
        content_version=content_version,
        schema_version=cast(int, row["schema_version"]),
        facts=_version_facts(row, subject_id=subject_id, content_version=content_version),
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
    """`SnapshotReader` backed by one read-only store transaction per public call.

    `facts_stamp` names the move facts rows a location includes, and every construction states
    it: a facts stamp its caller serves (`dfo_apis.datasets.frames.move_facts.facts_stamp`), whose rows and
    those of the derived stamps built on it are the rows a serve can state; `EVERY_FACTS_ROW`,
    for `datasets-maintenance` tasks, the reference gate, and the surface's and the worker's
    bundles before they are stamped for a request or a run (`stamped_reader`); or `NO_FACTS`,
    for a caller that reads no move facts."""

    def __init__(self, *, store: DatasetStore, facts_stamp: FactsRows) -> None:
        self._store = store
        self._facts_stamp = facts_stamp

    @property
    def facts_stamp(self) -> FactsRows:
        """The move facts rows a location includes."""
        return self._facts_stamp

    @property
    def store(self) -> DatasetStore:
        """The dataset store this reader reads, which also contains `datasets.v2_version`."""
        return self._store

    def with_facts_stamp(self, facts_stamp: str) -> LiveSnapshotReader:
        """This reader over the same store, reading the move facts rows of `facts_stamp`. A
        reader of `NO_FACTS` stays one."""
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

    def read_versions_of(self, content_versions: Sequence[str]) -> list[StoredVersion]:
        requested = list(dict.fromkeys(content_versions))
        if not requested:
            return []
        with self._store.transaction() as tx:
            rows = tx.fetch_all(
                "SELECT subject_id, content_version, subject_kind, schema_version, "
                f"base_content_version, frame_sha256, frame_summed, {', '.join(VERSION_FACT_COLUMNS)} "
                "FROM datasets.version_record "
                f"WHERE content_version IN ({', '.join(['%s'] * len(requested))})",
                tuple(requested),
            )
        return [
            _stored_version(
                row,
                subject_id=cast(str, row["subject_id"]),
                content_version=cast(str, row["content_version"]),
            )
            for row in rows
        ]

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
    """`reader` reading the move facts rows of `facts_stamp` alone, where it is a
    `LiveSnapshotReader`; any other reader as it is."""
    if isinstance(reader, LiveSnapshotReader):
        return reader.with_facts_stamp(facts_stamp)
    return reader


def with_inputs_judged(
    tx: Transaction,
    state: VersionState,
    *,
    subject_id: str,
    content_version: str,
    recipe_roots: Sequence[tuple[str, str]] = (),
) -> VersionState:
    """`state` (`version_state_in`), with a derived frame revoked too when a version it was
    computed from, at any depth, is withdrawn (`ops_proofs.withdrawn_frame`). `recipe_roots` are
    the frames a recipe not stored yet names, each a dataset and its version, judged with the
    frame's own, and they say which dataset an input of the frame is of (`recipe_roots_of`)."""
    if state.revocation is not None or not content_version.startswith("ocv_"):
        return state
    frame = (subject_id, content_version)
    refusal = withdrawn_frame(
        tx, [frame, *recipe_roots], unstored={frame: recipe_roots} if recipe_roots else {}
    )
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
    """The version's own state, read inside the caller's transaction `tx`, without what a derived
    frame was computed from (`with_inputs_judged`). The
    version's revocation wins over its base version's, and a revocation under
    `subject_id` over one under another id. The locations include the move facts rows of
    `facts_stamp` (`LiveSnapshotReader`), every row for `EVERY_FACTS_ROW`, none for
    `NO_FACTS`."""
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


class SharedVersionReads:
    """`SnapshotReader` over `inner` that reads each version once while it is open, for one
    caller's span of reads that writes no version record, link or revocation meanwhile.

    A version state (`read_version_state`) is read once per subject, version and set of
    revoking subjects, and answers every later read of that state. A version record
    (`read_version`) and its locations (`read_artifact_locations`) come from any state of the
    pair already read, since one transaction read them by the same queries, else the record is
    read once. A read that does not find any record reads again. Other reads pass through.

    `close` ends the span: every read after it passes through to `inner`, so a holder that
    outlives the span reads the stores as they stand.
    """

    def __init__(self, inner: SnapshotReader) -> None:
        self._inner = inner
        self._open = True
        self._states: dict[tuple[str, str, frozenset[str]], VersionState] = {}
        self._versions: dict[tuple[str, str], StoredVersion] = {}

    def close(self) -> None:
        """Pass every later read through to `inner`, and forget the reads recorded."""
        self._open = False
        self._states.clear()
        self._versions.clear()

    def _state_of(self, subject_id: str, content_version: str) -> VersionState | None:
        return next(
            (
                state
                for (subject, version, _), state in self._states.items()
                if (subject, version) == (subject_id, content_version)
            ),
            None,
        )

    def read_version(self, subject_id: str, content_version: str) -> StoredVersion | None:
        if not self._open:
            return self._inner.read_version(subject_id, content_version)
        state = self._state_of(subject_id, content_version)
        if state is not None:
            return state.version
        key = (subject_id, content_version)
        held = self._versions.get(key)
        if held is None:
            held = self._inner.read_version(subject_id, content_version)
            if held is not None:
                self._versions[key] = held
        return held

    def read_artifact_locations(
        self, subject_id: str, content_version: str
    ) -> list[StoredArtifactLocation]:
        state = self._state_of(subject_id, content_version) if self._open else None
        if state is not None:
            return list(state.locations)
        return self._inner.read_artifact_locations(subject_id, content_version)

    def read_revocation(self, subject_id: str, content_version: str) -> Revocation | None:
        return self._inner.read_revocation(subject_id, content_version)

    def artifact_inventoried(self, artifact_digest: str) -> bool:
        return self._inner.artifact_inventoried(artifact_digest)

    def read_versions_of(self, content_versions: Sequence[str]) -> list[StoredVersion]:
        return self._inner.read_versions_of(content_versions)

    def read_version_state(
        self, subject_id: str, content_version: str, *, revoked_under: Sequence[str] = ()
    ) -> VersionState | None:
        if not self._open:
            return self._inner.read_version_state(
                subject_id, content_version, revoked_under=revoked_under
            )
        key = (subject_id, content_version, frozenset((subject_id, *revoked_under)))
        held = self._states.get(key)
        if held is None:
            held = self._inner.read_version_state(
                subject_id, content_version, revoked_under=revoked_under
            )
            if held is not None:
                self._states[key] = held
        return held


def select_servable_locations(
    locations: Sequence[StoredArtifactLocation], *, now: datetime
) -> list[StoredArtifactLocation]:
    """Choose one servable location per `(artifact_digest, rendering_key)`. Prefer `pinned`. Return
    an unexpired `working` location as fallback. Return pairs with a servable location. Group by
    rendering as well as digest because distinct renderings can share stored bytes.
    """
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
    """A stored version cleared to serve, and its linked locations split by servability."""

    version: StoredVersion
    # One location per linked `(artifact_digest, rendering_key)` pair, per
    # `select_servable_locations`, in `read_artifact_locations` order.
    servable: list[StoredArtifactLocation]
    # The linked locations of every pair with no servable location: working locations past
    # retention.
    aged_out: list[StoredArtifactLocation]

    def servable_digest(self, artifact_digest: str) -> StoredArtifactLocation | None:
        """The servable location with `artifact_digest`, or `None`. A pinned location wins over
        a working one, across rendering keys, then the first location in order."""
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
    """The version at `content_version`, cleared to serve, from one `read_version_state`
    transaction.

    Raises `SnapshotNotFound` for an unknown version, `SnapshotRevoked` when the version or its
    base version is revoked under `subject_id` or any id in `revoked_under`, or a version a
    derived frame was computed from is withdrawn, `SnapshotInputsUnknown` for a derived frame
    whose inputs the store cannot name, and, when
    `artifact_digest` is given, `ArtifactNotFound` when no location of that digest is linked to
    the version. Servability is judged at `now`.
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


class ArtifactReferenceWriter(Protocol):
    def record_reference(
        self,
        *,
        principal: str,
        artifact_digest: str,
        subject_id: str,
        content_version: str,
        reference_kind: str,
        now: datetime,
    ) -> datetime:
        """Insert or reactivate the reference at `now`. A live row keeps its `created_at` timestamp.
        Return the resulting timestamp.
        """
        ...

    def record_reference_unless_revoked(
        self,
        *,
        principal: str,
        artifact_digest: str,
        subject_id: str,
        content_version: str,
        reference_kind: str,
        now: datetime,
        revoked_under: Sequence[str] = (),
        require_link: bool = True,
    ) -> datetime:
        """Same write as `record_reference`, made in one statement that also checks
        `datasets.version_revocation` for the version and its base version, under `subject_id`
        and every id in `revoked_under`. A revocation visible in the statement's starting snapshot
        raises `SnapshotRevoked` and writes nothing. A revocation committed later goes unseen,
        and nothing here locks against a concurrent revocation write.

        Before the write it takes the version's link lock, the one every artefact link write
        takes, and requires a `datasets.version_artifact` row linking `artifact_digest` to the
        version. A digest without a link, because a re-render replaced its expired link, raises
        `ArtifactNotFound` and writes nothing. A link write after
        this one commits sees the pinned location its caller recorded first, and keeps the link.

        `require_link=False` skips the lock and that check, for a reference to a file its caller
        serves by its record, such as an export, which no snapshot reads by link.
        """
        ...

    def remove_reference(
        self,
        *,
        principal: str,
        artifact_digest: str,
        subject_id: str,
        content_version: str,
        reference_kind: str,
        now: datetime,
    ) -> None:
        """Set `removed_at` on a matching live row. Missing or removed rows are a no-op."""
        ...

    def holds_reference(self, *, subject_id: str, content_version: str) -> bool:
        """Whether any reference row identifies the version, live or removed, of any principal,
        digest or kind but `live_share`, whose writer reads no recipe."""
        ...
