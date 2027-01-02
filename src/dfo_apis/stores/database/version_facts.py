"""The facts a version record stores, as `datasets.version_record` columns or one JSON object on a
v2 version row.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import cast


@dataclass(frozen=True)
class ManifestFacts:
    """The facts a dataset version stores, from which a read assembles its manifest.

    `series_conversions` is None on an unconverted or derived version, else a list or the packed
    object `decode_series_conversion_entries` reads. For `incomplete_after`, empty means every cell
    is complete and None means not judged. Optional members are None on versions recorded before
    them. `labels_incomplete` says why the graph fields of `output_profile` were not read.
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
    """The lineage a published derived frame stores.

    In `continuations` and `incomplete_after`, None means unknown.
    """

    input_content_versions: Sequence[str]
    composed_stat_vars: Sequence[Mapping[str, object]] | None = None
    continuations: Sequence[Mapping[str, object]] | None = None
    incomplete_after: Sequence[Mapping[str, object]] | None = None
    incomplete_after_built_at: datetime | None = None


type VersionFacts = ManifestFacts | FrameLineage

# Ordered as `version_fact_values`.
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

# An image whose `CoverageModel` does not name `missing_year` refuses a coverage object with it, so
# it has its column.
_OWN_COLUMN_COVERAGE = "missing_year"


def stored_coverage(coverage: Mapping[str, object]) -> dict[str, object]:
    return {key: value for key, value in coverage.items() if key != _OWN_COLUMN_COVERAGE}


def own_column_coverage(coverage: Mapping[str, object]) -> str | None:
    return _json(coverage.get(_OWN_COLUMN_COVERAGE))


def _json(value: object) -> str | None:
    # The driver would send a list as a Postgres array, so JSON goes as text.
    return None if value is None else json.dumps(value)


def version_fact_values(facts: VersionFacts) -> tuple[object, ...]:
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


_TIMESTAMP_FACT_COLUMNS = frozenset({"prepared_at", "incomplete_after_built_at"})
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
    """`facts` as one JSON object keyed by `VERSION_FACT_COLUMNS`."""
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
    """Raises `VersionFactsMissing` when `document` names no `prepared_at`."""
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
    """A version row with neither a dataset version's facts nor a frame's lineage."""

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
    stated = row.get(_OWN_COLUMN_COVERAGE)
    if stated is None or not isinstance(coverage, Mapping):
        return coverage
    return {**coverage, _OWN_COLUMN_COVERAGE: stated}


def facts_of_columns(
    row: Mapping[str, object], *, subject_id: str, content_version: str
) -> VersionFacts:
    """Timestamps read in UTC whatever the session's time zone."""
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
