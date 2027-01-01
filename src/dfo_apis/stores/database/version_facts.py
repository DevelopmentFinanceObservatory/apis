"""The facts that a version record stores, and the two forms they are stored in: the columns of
`datasets.version_record`, and one JSON object on a v2 version row."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import cast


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
    `manifest_facts_from_document` reads it back as `facts_of_columns` reads the columns."""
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
    facts = facts_of_columns(row, subject_id=subject_id, content_version=content_version)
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


def facts_of_columns(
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
