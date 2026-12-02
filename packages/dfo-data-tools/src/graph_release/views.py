"""The serving views of a release: the `CoverageIndex` and the code and measure indexes.

The builder's gate (`graph_release.gate.check_views`) and a serving process build them through
these functions, so a release the gate passes is one a serving process can open. Each raises
`ViewRefused` when its view does not build.

`coverage_index` builds the coverage rows of `series` under the role map `edges` and the
declared role axes give (`graph_release.coverage`), takes each covered facet's metadata from
`facets`, and checks the rows as `series_coverage.loader` checks a published coverage build.
`code_indexes` parses the `code_index_blocks` document with `code_index.loader`.
`release_entities` parses the `entities` part (`graph_release.entities`). The gate
reads a staged document through `staged_code_indexes`, which first checks that its blocks hash
to the `content_hash` its stamp states, so an exporter that stamps the wrong hash fails the
gate. A serving process skips that check: `graph_release.format` already checks each part it
downloads against the manifest's SHA-256, and the manifest names the part the gate passed.

For a published release, `release_coverage_index` takes the role axes from the `declarations`
part and the build year from the manifest's `read_timestamp`. `release_code_indexes` stamps the
document with the release id as its `coverage_build`, since the coverage it joined is the
release's own, and the read time as its `exported_at`. The part cannot carry either: its bytes
feed the release id, and a stamp that moved with every build would give an unchanged index a
new part in every release. Its `content_hash` covers the blocks alone, so it moves only when
the index does.

Each `release_*` view of a published release builds from the `ViewBuild` its `*_view_build`
gives. That holds the function that builds the view, the arguments it takes, and `ViewBuild.key`,
which names what those arguments hold (`view_build`). Two releases whose view has one key build that view from
the same arguments, so the release service hands a release the served release's view when
their keys match (`graph_release.service.ViewReuse`). What a view reads of the bound release at
request time stays outside its key, and the view reads it from the release each request binds.
The coverage index's held-back cut, for one, maps each provenance to its dataset in the bound
code index (`series_coverage.index.CoverageIndex._held_facets`). The code index's arguments carry the
release id, so its key differs between any two releases.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Final, cast

import pyarrow as pa
import pyarrow.compute as pc

from code_index.loader import check_content_hash, parse_index, parse_measure_axes
from code_index.query import CodeIndex
from code_index.types import MeasureIndex
from dfo_platform.roles import RoleAxis
from graph_release.coverage import HORIZON, coverage_rows, role_map
from graph_release.entities import ENTITIES_PART, EntityRefused, ReleaseEntities, parse_entities
from graph_release.format import PLATFORM, LoadedRelease, Manifest
from graph_release.platform import PlatformRefusal
from series_coverage.index import CoverageIndex
from series_coverage.loader import CoverageArtifactError, checked_index
from series_coverage.schema import FACET_COLUMN, FacetMetadata

CODE_INDEX_PART: Final[str] = "code_index_blocks"
DECLARATIONS_PART: Final[str] = "declarations"

_EXPORTED_AT_FORMAT: Final[str] = "%Y-%m-%dT%H:%M:%SZ"


class ViewRefused(Exception):
    """A release whose serving view does not build."""


@dataclass(frozen=True, eq=False)
class ViewBuild[T]:
    """One view of a published release: `build`, the function that builds it, the `arguments`
    it takes, and `key`, the digest of what those arguments hold (`view_build`), or `None` when
    one of them has no digest."""

    build: Callable[..., T]
    arguments: Mapping[str, object]
    key: str | None

    def __call__(self) -> T:
        """The view, built."""
        return self.build(**self.arguments)


def view_build[T](
    loaded: LoadedRelease, build: Callable[..., T], /, **arguments: object
) -> ViewBuild[T]:
    """`build` over `arguments`, keyed on the SHA-256 of what each argument holds.

    An argument that is one of `loaded`'s tables or blobs, the object itself, is named by its
    part's name and the SHA-256 of each file the manifest lists for it, in manifest order, which
    is the order the files were joined in. Any other argument is named by its JSON. An argument
    that is neither, or a part the manifest lists no file of, leaves the build without a key.
    The key trusts `loaded` to hold the bytes its manifest names, which `open_release` checks.
    """
    named: dict[str, object] = {}
    for name, value in arguments.items():
        held = _part_hashes(loaded, value)
        if held is None:
            try:
                held = ["value", json.dumps(value, sort_keys=True, separators=(",", ":"))]
            except (TypeError, ValueError):
                return ViewBuild(build=build, arguments=arguments, key=None)
        named[name] = held
    payload = json.dumps(named, sort_keys=True, separators=(",", ":"))
    key = f"sha256:{hashlib.sha256(payload.encode('utf-8')).hexdigest()}"
    return ViewBuild(build=build, arguments=arguments, key=key)


def _part_hashes(loaded: LoadedRelease, value: object) -> list[object] | None:
    """`["part", name, [sha256, ...]]` for the table or blob of `loaded` that `value` is, or
    `None` for a value that is neither or a part the manifest lists no file of."""
    parts = (*loaded.tables.items(), *loaded.blobs.items())
    for name, held in parts:
        if held is value:
            hashes = [ref.sha256 for ref in loaded.manifest.parts if ref.name == name]
            return ["part", name, hashes] if hashes else None
    return None


def coverage_index(
    *,
    series: pa.Table,
    edges: pa.Table,
    facets: pa.Table,
    role_axes: Mapping[str, RoleAxis],
    build_year: int | None,
) -> CoverageIndex:
    """The `CoverageIndex` of the `series`, `edges` and `facets` parts under `role_axes`.

    Raises `ViewRefused` where `role_map` or `coverage_rows` refuses, or where the rows fail a
    check of `series_coverage.loader.checked_index`.
    """
    try:
        roles = role_map(edges, role_axes)
        rows = coverage_rows(series, roles)
        return checked_index(
            rows,
            roles,
            _facet_metadata(facets, rows),
            horizon=HORIZON,
            build_year=build_year,
            label="the release's coverage rows",
        )
    except (PlatformRefusal, CoverageArtifactError, ValueError) as exc:
        raise ViewRefused(f"the coverage view does not build: {exc}") from exc


def _facet_metadata(facets: pa.Table, rows: pa.Table) -> dict[str, FacetMetadata]:
    """Each facet of `rows` with its `facets` row's metadata. `scaling_factor` stays `None`,
    as the coverage build's `facets.json` holds it, since `TimeSeries` carries none."""
    covered = rows[FACET_COLUMN].cast(pa.string()).unique()
    held = facets.filter(pc.is_in(facets["facet_id"], value_set=covered))
    return {
        row["facet_id"]: FacetMetadata(
            provenance_id=row["provenance"],
            measurement_method=row["measurement_method"],
            unit=row["unit"],
            observation_period=row["observation_period"],
        )
        for row in held.select(
            ["facet_id", "provenance", "measurement_method", "unit", "observation_period"]
        ).to_pylist()
    }


def code_indexes(document: Mapping[str, object]) -> tuple[CodeIndex, MeasureIndex]:
    """The code index and measure index of a code index `document`. Raises `ViewRefused` where
    `parse_index` or `parse_measure_axes` refuses it."""
    try:
        return parse_index(document, source=CODE_INDEX_PART), parse_measure_axes(
            document, source=CODE_INDEX_PART
        )
    except ValueError as exc:
        raise ViewRefused(f"the code index does not load: {exc}") from exc


def staged_code_indexes(document: Mapping[str, object]) -> tuple[CodeIndex, MeasureIndex]:
    """`code_indexes` of a staged `document`, the gate's read. Raises `ViewRefused` where its
    data blocks do not hash to the `content_hash` its stamp states (`check_content_hash`), and
    where `code_indexes` refuses it."""
    try:
        check_content_hash(document, source=CODE_INDEX_PART)
    except ValueError as exc:
        raise ViewRefused(f"the code index does not load: {exc}") from exc
    return code_indexes(document)


def read_document(data: bytes) -> dict[str, object]:
    """The gzipped JSON object of a `code_index_blocks` part. Raises `ViewRefused` for bytes
    that are not one."""
    try:
        document = json.loads(gzip.decompress(data))
    except (OSError, EOFError, ValueError) as exc:
        raise ViewRefused(f"the {CODE_INDEX_PART} part is not gzipped JSON: {exc}") from exc
    if not isinstance(document, dict):
        raise ViewRefused(f"the {CODE_INDEX_PART} part is not a JSON object")
    return document


def declared_role_axes(data: bytes) -> Mapping[str, RoleAxis]:
    """The `role_axes` of a `declarations` part. Raises `ViewRefused` for a part that holds
    none."""
    try:
        role_axes = json.loads(data)["role_axes"]
    except (ValueError, KeyError, TypeError) as exc:
        raise ViewRefused(f"the {DECLARATIONS_PART} part holds no role_axes: {exc!r}") from exc
    if not isinstance(role_axes, dict):
        raise ViewRefused(f"the {DECLARATIONS_PART} part's role_axes is not an object")
    return cast("Mapping[str, RoleAxis]", role_axes)


def coverage_view_build(loaded: LoadedRelease) -> ViewBuild[CoverageIndex]:
    """`coverage_index` over a published release, with the role axes of its `declarations`
    part and the year of its `read_timestamp` as the build year. Raises `ViewRefused` for a
    release that lacks a part the view reads."""
    try:
        series, edges, facets = (loaded.tables[name] for name in ("series", "edges", "facets"))
        declarations = loaded.blobs[DECLARATIONS_PART]
    except KeyError as exc:
        raise ViewRefused(f"the release holds no {exc.args[0]} part") from exc
    return view_build(
        loaded,
        coverage_index,
        series=series,
        edges=edges,
        facets=facets,
        role_axes=declared_role_axes(declarations),
        build_year=_read_at(loaded.manifest).year,
    )


def release_coverage_index(loaded: LoadedRelease) -> CoverageIndex:
    """`coverage_view_build`'s view, built."""
    return coverage_view_build(loaded)()


def code_indexes_view_build(loaded: LoadedRelease) -> ViewBuild[tuple[CodeIndex, MeasureIndex]]:
    """`code_indexes` of a published release's `code_index_blocks` part, its stamp naming the
    release id as `coverage_build` and the manifest's `read_timestamp` as `exported_at`. Raises
    `ViewRefused` for a release that lacks the part."""
    data = loaded.blobs.get(CODE_INDEX_PART)
    if data is None:
        raise ViewRefused(f"the release holds no {CODE_INDEX_PART} part")
    return view_build(
        loaded,
        _stamped_code_indexes,
        data=data,
        release_id=loaded.manifest.release_id,
        exported_at=_read_at(loaded.manifest).strftime(_EXPORTED_AT_FORMAT),
    )


def _stamped_code_indexes(
    *, data: bytes, release_id: str, exported_at: str
) -> tuple[CodeIndex, MeasureIndex]:
    document = read_document(data)
    if isinstance(stamp := document.get("stamp"), dict):
        document["stamp"] = {**stamp, "coverage_build": release_id, "exported_at": exported_at}
    return code_indexes(document)


def release_code_indexes(loaded: LoadedRelease) -> tuple[CodeIndex, MeasureIndex]:
    """`code_indexes_view_build`'s view, built."""
    return code_indexes_view_build(loaded)()


def entities_view_build(loaded: LoadedRelease) -> ViewBuild[ReleaseEntities]:
    """The records of a published release's `entities` part, named by the part's SHA-256.
    Raises `ViewRefused` for a release that lacks the part, and the build raises it for a part
    that does not parse."""
    data = loaded.blobs.get(ENTITIES_PART)
    refs = [ref for ref in loaded.manifest.parts if ref.name == ENTITIES_PART]
    if data is None or not refs:
        raise ViewRefused(f"the release holds no {ENTITIES_PART} part")
    return view_build(loaded, _entities, data=data, digest=refs[0].sha256)


def _entities(*, data: bytes, digest: str) -> ReleaseEntities:
    try:
        records = parse_entities(data)
    except EntityRefused as exc:
        raise ViewRefused(str(exc)) from exc
    return ReleaseEntities(records=records, digest=digest)


def release_entities(loaded: LoadedRelease) -> ReleaseEntities:
    """`entities_view_build`'s view, built."""
    return entities_view_build(loaded)()


def imported_data_digest(loaded: LoadedRelease) -> str:
    """`sha256:` and the hex digest of what a mint reads from `loaded` that only an import or a
    serving-view change moves: the import execution id, the hashes of the platform parts (the
    copy of Spanner the import left), the `code_index_blocks` part's hash (the code index,
    which carries composites, parties and families), and of the `declarations` part the role
    axes and build year the coverage view takes (`release_coverage_index`). The DC serving
    revision, the builder and declarations hashes, the rest of the `declarations` part and the
    `base_parties` part, which reaches a mint only through the code index, stay out. Raises
    `ViewRefused` for a release that lacks the `code_index_blocks` or `declarations` part."""
    manifest = loaded.manifest
    code_index = [ref.sha256 for ref in manifest.parts if ref.name == CODE_INDEX_PART]
    declarations = loaded.blobs.get(DECLARATIONS_PART)
    if not code_index or declarations is None:
        raise ViewRefused(
            f"the release holds no {CODE_INDEX_PART} or {DECLARATIONS_PART} part to key on"
        )
    payload = {
        "import_execution_id": manifest.import_execution_id,
        "platform_parts": sorted(ref.sha256 for ref in manifest.parts if ref.layer == PLATFORM),
        "code_index_blocks": code_index,
        "role_axes": dict(declared_role_axes(declarations)),
        "build_year": _read_at(manifest).year,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"


def _read_at(manifest: Manifest) -> datetime:
    return datetime.fromisoformat(manifest.read_timestamp).astimezone(UTC)


__all__ = [
    "CODE_INDEX_PART",
    "DECLARATIONS_PART",
    "ViewBuild",
    "ViewRefused",
    "code_indexes",
    "code_indexes_view_build",
    "coverage_index",
    "coverage_view_build",
    "declared_role_axes",
    "entities_view_build",
    "imported_data_digest",
    "read_document",
    "release_code_indexes",
    "release_coverage_index",
    "release_entities",
    "staged_code_indexes",
    "view_build",
]
