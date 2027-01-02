"""Layout, pointer and manifest of a published origin catalogue, without I/O.

`current.json` under `<ORIGIN_CATALOGUE_URI>/format-<N>/` names one immutable build directory.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Final, NamedTuple

from dfo_data_tools.platform.publication.jobs import Ingestion
from dfo_data_tools.platform.publication.reader_formats import CATALOGUE_FORMAT

CATALOGUE_FORMAT_VERSION: Final[int] = CATALOGUE_FORMAT
"""File names, Parquet schemas and manifest fields. Changing it starts a new, empty root that the
next job run fills.
"""

FORMAT_ROOT: Final[str] = f"format-{CATALOGUE_FORMAT_VERSION}"
MANIFEST_FILE: Final[str] = "manifest.json"

PROVENANCES_FILE: Final[str] = "provenances.json"
DFO_VARIABLES_FILE: Final[str] = "dfo_variables.parquet"
BASE_VARIABLES_FILE: Final[str] = "base_variables.parquet"
PROVENANCE_PLACES_FILE: Final[str] = "provenance_places.parquet"
WITHHELD_VARIABLES_FILE: Final[str] = "withheld_variables.parquet"
TOPICS_FILE: Final[str] = "topics.parquet"
SCAN_FILE: Final[str] = "scan.json"
UN_FILE: Final[str] = "un.json"
DATASET_FACTS_FILE: Final[str] = "dataset_facts.json"
SOURCE_DOCUMENTATION_FILE: Final[str] = "source_documentation.json"
SUPERSEDED_VARIABLES_FILE: Final[str] = "superseded_variables.parquet"
UN_VARIABLES_FILE: Final[str] = "un_variables.parquet"
UN_ARCS_FILE: Final[str] = "un_arcs.parquet"
UN_EXCLUDED_VARIABLES_FILE: Final[str] = "un_excluded_variables.parquet"
UN_TOPICS_FILE: Final[str] = "un_topics.parquet"
UN_MIRROR_FILE: Final[str] = "un_mirror.json"
DFO_ARCS_FILE: Final[str] = "dfo_arcs.parquet"
BASE_ARCS_FILE: Final[str] = "base_arcs.parquet"
SCHEMA_ARCS_FILE: Final[str] = "schema_arcs.parquet"
ARC_TARGETS_FILE: Final[str] = "arc_targets.parquet"
WALK_ARCS_FILE: Final[str] = "walk_arcs.parquet"
WALK_PAGES_FILE: Final[str] = "walk_pages.parquet"
FAMILIES_FILE: Final[str] = "families.parquet"

_BUILD_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def identity_key(inputs: Mapping[str, str]) -> str:
    """Builds with equal inputs describe the same catalogue, so the job skips the second."""
    encoded = json.dumps(dict(inputs), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class ScanLevel:
    """`within=None` means every place of `place_type`."""

    place_type: str
    within: str | None = None


@dataclass(frozen=True, slots=True)
class CataloguePointer:
    """`current.json`: the published build and the identity it was built from."""

    build_id: str
    identity: str

    def to_json(self) -> str:
        return json.dumps({"build_id": self.build_id, "identity": self.identity}, sort_keys=True)

    @classmethod
    def from_json(cls, raw: bytes | str) -> CataloguePointer:
        """Raises `ValueError` for a malformed pointer or unsafe `build_id`."""
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            raise ValueError(f"pointer is not a JSON object: {payload!r}")
        build_id = payload.get("build_id")
        identity = payload.get("identity")
        if not isinstance(build_id, str) or not _BUILD_ID_PATTERN.fullmatch(build_id):
            raise ValueError(f"pointer has no valid 'build_id': {payload!r}")
        if not isinstance(identity, str) or not identity:
            raise ValueError(f"pointer has no string 'identity': {payload!r}")
        return cls(build_id=build_id, identity=identity)


@dataclass(frozen=True, slots=True)
class UnCarryForward:
    """Why a build serves an earlier build's UN rows and tables: the UN stage failed."""

    from_build: str
    reason: str


@dataclass(frozen=True, slots=True)
class UnAgencyCounts:
    """`variables` includes the excluded ones and equals the UN deployment's count for the agency's
    root group.
    """

    series: int
    variables: int
    excluded_series: int
    excluded_variables: int


@dataclass(frozen=True, slots=True)
class UnMirrorManifest:
    row_counts: Mapping[str, int] = field(default_factory=dict)
    agencies: Mapping[str, UnAgencyCounts] = field(default_factory=dict)
    resident_bytes: int = 0


@dataclass(frozen=True, slots=True)
class IndexPresence:
    """`carried` subjects were taken as absent from the published build without a read."""

    carried: int = 0
    read: int = 0


NO_INDEX_PRESENCE: Final = IndexPresence()


@dataclass(frozen=True, slots=True)
class ArcTablesManifest:
    row_counts: Mapping[str, int] = field(default_factory=dict)
    resident_bytes: int = 0
    index_presence: IndexPresence = field(default_factory=IndexPresence)


class WalkRequest(NamedTuple):
    """`filters` are sorted by property."""

    dcid: str
    property: str
    filters: tuple[tuple[str, str], ...]

    @classmethod
    def of(cls, dcid: str, *, property: str, filters: Mapping[str, str] | None) -> WalkRequest:
        return cls(dcid=dcid, property=property, filters=tuple(sorted((filters or {}).items())))


@dataclass(frozen=True, slots=True)
class WalkSelection:
    """`sweep_complete` selections are carried by the next build of the same base tables."""

    requests: tuple[WalkRequest, ...] = ()
    sweep_complete: bool = False


NO_WALK_SELECTION: Final = WalkSelection()


@dataclass(frozen=True, slots=True)
class WalkPagesManifest:
    row_counts: Mapping[str, int] = field(default_factory=dict)
    resident_bytes: int = 0
    selection: WalkSelection = NO_WALK_SELECTION


@dataclass(frozen=True, slots=True)
class FamilyTablesManifest:
    row_counts: Mapping[str, int] = field(default_factory=dict)
    resident_bytes: int = 0


@dataclass(frozen=True, slots=True)
class CatalogueManifest:
    """One build's manifest.

    The loader checks `resident_bytes` against its budget before reading and each file against
    `file_sha256`. `row_counts` and `resident_bytes` leave out the UN, arc, family and walk tables.
    `ingestion` is `None` for a build made outside the job.
    """

    build_id: str
    built_at: datetime
    build_seconds: float
    identity_inputs: Mapping[str, str]
    registry_hash: str
    row_counts: Mapping[str, int]
    resident_bytes: int
    overlaps: tuple[str, ...]
    files: Mapping[str, str]
    file_sha256: Mapping[str, str] = field(default_factory=dict)
    un_carried_forward: UnCarryForward | None = None
    un_mirror: UnMirrorManifest = field(default_factory=UnMirrorManifest)
    arc_tables: ArcTablesManifest = field(default_factory=ArcTablesManifest)
    families: FamilyTablesManifest = field(default_factory=FamilyTablesManifest)
    walk_pages: WalkPagesManifest = field(default_factory=WalkPagesManifest)
    ingestion: Ingestion | None = None
    format_version: int = CATALOGUE_FORMAT_VERSION

    @property
    def identity(self) -> str:
        return identity_key(self.identity_inputs)

    def to_json(self) -> str:
        return json.dumps(
            {
                "build_id": self.build_id,
                "built_at": self.built_at.isoformat(),
                "build_seconds": self.build_seconds,
                "identity_inputs": dict(self.identity_inputs),
                "registry_hash": self.registry_hash,
                "row_counts": dict(self.row_counts),
                "resident_bytes": self.resident_bytes,
                "overlaps": list(self.overlaps),
                "files": dict(self.files),
                "file_sha256": dict(self.file_sha256),
                "un_carried_forward": (
                    None
                    if self.un_carried_forward is None
                    else {
                        "from_build": self.un_carried_forward.from_build,
                        "reason": self.un_carried_forward.reason,
                    }
                ),
                "un_mirror": {
                    "row_counts": dict(self.un_mirror.row_counts),
                    "agencies": {
                        segment: {
                            "series": counts.series,
                            "variables": counts.variables,
                            "excluded_series": counts.excluded_series,
                            "excluded_variables": counts.excluded_variables,
                        }
                        for segment, counts in self.un_mirror.agencies.items()
                    },
                    "resident_bytes": self.un_mirror.resident_bytes,
                },
                "arc_tables": {
                    "row_counts": dict(self.arc_tables.row_counts),
                    "resident_bytes": self.arc_tables.resident_bytes,
                    "index_presence": {
                        "carried": self.arc_tables.index_presence.carried,
                        "read": self.arc_tables.index_presence.read,
                    },
                },
                "families": {
                    "row_counts": dict(self.families.row_counts),
                    "resident_bytes": self.families.resident_bytes,
                },
                "walk_pages": {
                    "row_counts": dict(self.walk_pages.row_counts),
                    "resident_bytes": self.walk_pages.resident_bytes,
                    "selection": {
                        "requests": [
                            {
                                "dcid": request.dcid,
                                "property": request.property,
                                "filters": [list(pair) for pair in request.filters],
                            }
                            for request in self.walk_pages.selection.requests
                        ],
                        "sweep_complete": self.walk_pages.selection.sweep_complete,
                    },
                },
                "ingestion": None if self.ingestion is None else self.ingestion.to_json(),
                "format_version": self.format_version,
            },
            sort_keys=True,
        )

    @classmethod
    def from_json(cls, raw: bytes | str) -> CatalogueManifest:
        """Raises `ValueError` if malformed and `KeyError` for a missing field. `built_at` needs a
        UTC offset.
        """
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            raise ValueError(f"manifest is not a JSON object: {payload!r}")
        built_at = datetime.fromisoformat(payload["built_at"])
        if built_at.tzinfo is None:
            raise ValueError(f"manifest built_at {payload['built_at']!r} has no UTC offset")
        return cls(
            build_id=str(payload["build_id"]),
            built_at=built_at,
            build_seconds=float(payload["build_seconds"]),
            identity_inputs={str(k): str(v) for k, v in dict(payload["identity_inputs"]).items()},
            registry_hash=str(payload["registry_hash"]),
            row_counts={str(k): int(v) for k, v in dict(payload["row_counts"]).items()},
            resident_bytes=int(payload["resident_bytes"]),
            overlaps=tuple(str(v) for v in payload["overlaps"]),
            files={str(k): str(v) for k, v in dict(payload["files"]).items()},
            file_sha256={str(k): str(v) for k, v in dict(payload["file_sha256"]).items()},
            un_carried_forward=(
                None
                if (carried := payload["un_carried_forward"]) is None
                else UnCarryForward(
                    from_build=str(carried["from_build"]), reason=str(carried["reason"])
                )
            ),
            un_mirror=UnMirrorManifest(
                row_counts={
                    str(k): int(v) for k, v in dict(payload["un_mirror"]["row_counts"]).items()
                },
                agencies={
                    str(segment): agency_counts_from_json(counts)
                    for segment, counts in dict(payload["un_mirror"]["agencies"]).items()
                },
                resident_bytes=int(payload["un_mirror"]["resident_bytes"]),
            ),
            arc_tables=ArcTablesManifest(
                row_counts={
                    str(k): int(v) for k, v in dict(payload["arc_tables"]["row_counts"]).items()
                },
                resident_bytes=int(payload["arc_tables"]["resident_bytes"]),
                index_presence=IndexPresence(
                    carried=int(payload["arc_tables"]["index_presence"]["carried"]),
                    read=int(payload["arc_tables"]["index_presence"]["read"]),
                ),
            ),
            families=FamilyTablesManifest(
                row_counts={
                    str(k): int(v) for k, v in dict(payload["families"]["row_counts"]).items()
                },
                resident_bytes=int(payload["families"]["resident_bytes"]),
            ),
            walk_pages=_walk_pages_manifest(payload["walk_pages"]),
            ingestion=(
                None
                if (ingestion := payload["ingestion"]) is None
                else Ingestion.from_json(ingestion)
            ),
            format_version=int(payload["format_version"]),
        )


def _walk_pages_manifest(payload: Mapping[str, Any]) -> WalkPagesManifest:
    selection = payload["selection"]
    return WalkPagesManifest(
        row_counts={str(k): int(v) for k, v in dict(payload["row_counts"]).items()},
        resident_bytes=int(payload["resident_bytes"]),
        selection=WalkSelection(
            requests=tuple(
                WalkRequest(
                    dcid=str(request["dcid"]),
                    property=str(request["property"]),
                    filters=tuple((str(key), str(value)) for key, value in request["filters"]),
                )
                for request in selection["requests"]
            ),
            sweep_complete=bool(selection["sweep_complete"]),
        ),
    )


def agency_counts_from_json(payload: Mapping[str, Any]) -> UnAgencyCounts:
    return UnAgencyCounts(
        series=int(payload["series"]),
        variables=int(payload["variables"]),
        excluded_series=int(payload["excluded_series"]),
        excluded_variables=int(payload["excluded_variables"]),
    )


__all__ = [
    "ARC_TARGETS_FILE",
    "BASE_ARCS_FILE",
    "BASE_VARIABLES_FILE",
    "CATALOGUE_FORMAT_VERSION",
    "DATASET_FACTS_FILE",
    "DFO_ARCS_FILE",
    "DFO_VARIABLES_FILE",
    "FAMILIES_FILE",
    "FORMAT_ROOT",
    "MANIFEST_FILE",
    "NO_INDEX_PRESENCE",
    "NO_WALK_SELECTION",
    "PROVENANCES_FILE",
    "PROVENANCE_PLACES_FILE",
    "SCAN_FILE",
    "SCHEMA_ARCS_FILE",
    "SOURCE_DOCUMENTATION_FILE",
    "SUPERSEDED_VARIABLES_FILE",
    "TOPICS_FILE",
    "UN_ARCS_FILE",
    "UN_EXCLUDED_VARIABLES_FILE",
    "UN_FILE",
    "UN_MIRROR_FILE",
    "UN_TOPICS_FILE",
    "UN_VARIABLES_FILE",
    "WALK_ARCS_FILE",
    "WALK_PAGES_FILE",
    "WITHHELD_VARIABLES_FILE",
    "ArcTablesManifest",
    "CatalogueManifest",
    "CataloguePointer",
    "FamilyTablesManifest",
    "IndexPresence",
    "ScanLevel",
    "UnAgencyCounts",
    "UnCarryForward",
    "UnMirrorManifest",
    "WalkPagesManifest",
    "WalkRequest",
    "WalkSelection",
    "agency_counts_from_json",
    "identity_key",
]
