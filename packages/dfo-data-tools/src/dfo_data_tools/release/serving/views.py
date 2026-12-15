"""The serving views of a release: the `CoverageIndex` and the code and measure indexes.

The builder's gate (`dfo_data_tools.release.jobs.gate.check_views`) and a serving process build them through
these functions, so a release the gate passes is one a serving process can open. Each raises
`ViewRefused` when its view does not build.

`coverage_index` builds the coverage rows of `series` under the role map `edges` and the
declared role axes give (`dfo_data_tools.release.parts.coverage`), takes each covered facet's metadata from
`facets`, and checks the rows as `dfo_data_tools.release.serving.coverage_loader` checks a published coverage build.
`code_indexes` parses the `code_index_blocks` document with `dfo_data_tools.indexes.code_index.exchange.loader`.
`release_entities` parses the `entities` part (`dfo_data_tools.indexes.entity_resolution.pack.entities`). The gate
reads a staged document through `staged_code_indexes`, which first checks that its blocks hash
to the `content_hash` its stamp states, so an exporter that stamps the wrong hash fails the
gate. A serving process skips that check: `dfo_data_tools.release.format` already checks each part it
downloads against the manifest's SHA-256, and the manifest identifies the part the gate passed.

For a published release, `release_coverage_index` takes the role axes from the `declarations`
part and the build year from the manifest's `read_timestamp`. `release_code_indexes` reads the
`code_index_blocks` part alone, so its view has only what the blocks determine and one index
serves every release whose blocks are equal. The index's lineage belongs to the release that
serves it. The release id identifies the coverage the export joined, and `exported_at` gives the
manifest's read time in the stamp's format. Its `content_hash` covers the blocks alone, so it
moves only when the index does.

Each `release_*` view of a published release builds from the `ViewBuild` its `*_view_build`
gives. That has the function that builds the view, the arguments it takes, and `ViewBuild.key`,
which names the argument contents (`view_build`). Two releases whose view has one key build that view from
the same arguments, so the release service hands a release the served release's view when
their keys match (`dfo_data_tools.release.serving.service.ViewReuse`). What a view reads of the bound release at
request time stays outside its key, and the view reads it from the release each request binds.
The coverage index's exclusion filter, for one, maps each provenance to its dataset in the bound
code index (`dfo_data_tools.indexes.series_coverage.reads.held_cut.HeldBackCut.held_facets`). The code index view's key
identifies the `code_index_blocks` part alone, so a swap that leaves the blocks equal keeps the served
index object and every memo keyed by index (`dfo_data_tools.indexes.code_index.model.shared.per_index`).
"""

from __future__ import annotations

import gzip
import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Final, cast

import pyarrow as pa
import pyarrow.compute as pc

from dfo_data_tools.indexes.code_index.exchange.loader import (
    parse_index,
    parse_measure_axes,
)
from dfo_data_tools.indexes.code_index.exchange.loader_checks import (
    check_content_hash,
)
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import MeasureIndex
from dfo_data_tools.indexes.code_index.views.donor_classes import (
    ProvenanceExclusions,
    exclusions_by_provenance,
    provenance_exclusions,
)
from dfo_data_tools.indexes.entity_resolution.pack.entities import (
    ENTITIES_PART,
    EntityRefused,
    ReleaseEntities,
    parse_entities,
)
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.indexes.series_coverage.schema import FACET_COLUMN, FacetMetadata
from dfo_data_tools.platform.vocabulary.roles import RoleAxis
from dfo_data_tools.release.format import (
    PLATFORM,
    SOURCE_REVISIONS_PART,
    LoadedRelease,
    Manifest,
)
from dfo_data_tools.release.parts.coverage import HORIZON, coverage_rows, role_map, withheld_rows
from dfo_data_tools.release.parts.platform import PlatformRefusal
from dfo_data_tools.release.serving.coverage_loader import CoverageArtifactError, checked_index

CODE_INDEX_PART: Final[str] = "code_index_blocks"
DECLARATIONS_PART: Final[str] = "declarations"

_EXPORTED_AT_FORMAT: Final[str] = "%Y-%m-%dT%H:%M:%SZ"


class ViewRefused(Exception):
    """A release whose serving view does not build."""


@dataclass(frozen=True, eq=False)
class ViewBuild[T]:
    """One view of a published release: `build`, the function that builds it, the `arguments`
    it takes, and `key`, the digest of the argument contents (`view_build`), or `None` when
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
    """`build` over `arguments`, keyed on the SHA-256 of each argument.

    An argument that is one of `loaded`'s tables or blobs, the object itself, is named by its
    part's name and the SHA-256 of each file the manifest lists for it, in manifest order, which
    is the order the files were joined in. Any other argument is named by its JSON. An argument
    that is neither, or a part the manifest does not list any file of, leaves the build without a key.
    The key trusts `loaded` to have the bytes its manifest names, which `open_release` checks.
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
    `None` for a value that is neither or a part the manifest does not list any file of."""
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
    exclusions: ProvenanceExclusions,
) -> CoverageIndex:
    """The `CoverageIndex` of the `series`, `edges` and `facets` parts under `role_axes`, less
    the rows of each provider an official-finance variable leaves out on a provenance
    (`exclusions`, `dfo_data_tools.indexes.code_index.views.donor_classes.provenance_exclusions`,
    `dfo_data_tools.release.parts.coverage.withheld_rows`), which the index records by provenance
    (`CoverageIndex.withheld_donors`).

    Raises `ViewRefused` where `role_map` or `coverage_rows` refuses, or where the rows fail a
    check of `dfo_data_tools.release.serving.coverage_loader.checked_index`.
    """
    try:
        roles = role_map(edges, role_axes)
        rows = coverage_rows(series, roles)
        metadata = _facet_metadata(facets, rows)
        rows, withheld = withheld_rows(
            rows,
            {facet: held.provenance_id for facet, held in metadata.items()},
            exclusions_by_provenance(exclusions),
        )
        # The metadata of the facets the rows left name, as `_facet_metadata` reads it.
        kept = set(rows[FACET_COLUMN].unique().cast(pa.string()).to_pylist())
        return checked_index(
            rows,
            roles,
            {facet: held for facet, held in metadata.items() if facet in kept},
            horizon=HORIZON,
            build_year=build_year,
            label="the release's coverage rows",
            withheld=withheld,
        )
    except (PlatformRefusal, CoverageArtifactError, ValueError) as exc:
        raise ViewRefused(f"the coverage view does not build: {exc}") from exc


def _facet_metadata(facets: pa.Table, rows: pa.Table) -> dict[str, FacetMetadata]:
    """Each facet of `rows` with its `facets` row's metadata. `scaling_factor` stays `None`,
    as the coverage build's `facets.json` has it, since `TimeSeries` includes none."""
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
    """The `role_axes` of a `declarations` part. Raises `ViewRefused` for a part that contains
    none."""
    try:
        role_axes = json.loads(data)["role_axes"]
    except (ValueError, KeyError, TypeError) as exc:
        raise ViewRefused(f"the {DECLARATIONS_PART} part holds no role_axes: {exc!r}") from exc
    if not isinstance(role_axes, dict):
        raise ViewRefused(f"the {DECLARATIONS_PART} part's role_axes is not an object")
    return cast("Mapping[str, RoleAxis]", role_axes)


def coverage_view_build(
    loaded: LoadedRelease, *, code_index: CodeIndex | None = None
) -> ViewBuild[CoverageIndex]:
    """`coverage_index` over a published release, with the role axes of its `declarations`
    part, the year of its `read_timestamp` as the build year, and the providers its code index
    leaves out of official-finance variables, by provenance
    (`dfo_data_tools.indexes.code_index.views.donor_classes.provenance_exclusions`). The key reads those exclusions in
    place of the `code_index_blocks` part, so a code index that leaves out the same providers
    keeps the view. `dfo_data_tools.indexes.code_index` is the index already built from that part
    (`code_indexes_view_build`), read in place of parsing it again. Raises `ViewRefused` for a
    release that lacks a part the view reads."""
    try:
        series, edges, facets = (loaded.tables[name] for name in ("series", "edges", "facets"))
        declarations = loaded.blobs[DECLARATIONS_PART]
        blocks = loaded.blobs[CODE_INDEX_PART]
    except KeyError as exc:
        raise ViewRefused(f"the release holds no {exc.args[0]} part") from exc
    index = code_index if code_index is not None else _part_code_indexes(data=blocks)[0]
    return view_build(
        loaded,
        coverage_index,
        series=series,
        edges=edges,
        facets=facets,
        role_axes=declared_role_axes(declarations),
        build_year=_read_at(loaded.manifest).year,
        exclusions=provenance_exclusions(index),
    )


def release_coverage_index(loaded: LoadedRelease) -> CoverageIndex:
    """`coverage_view_build`'s view, built."""
    return coverage_view_build(loaded)()


def code_indexes_view_build(loaded: LoadedRelease) -> ViewBuild[tuple[CodeIndex, MeasureIndex]]:
    """`code_indexes` of a published release's `code_index_blocks` part, keyed on that part
    alone. Raises `ViewRefused` for a release that lacks the part."""
    data = loaded.blobs.get(CODE_INDEX_PART)
    if data is None:
        raise ViewRefused(f"the release holds no {CODE_INDEX_PART} part")
    return view_build(loaded, _part_code_indexes, data=data)


def _part_code_indexes(*, data: bytes) -> tuple[CodeIndex, MeasureIndex]:
    return code_indexes(read_document(data))


def release_exported_at(manifest: Manifest) -> str:
    """The manifest's `read_timestamp` in UTC as `%Y-%m-%dT%H:%M:%SZ`, the time a release's
    code index lineage reports it was read."""
    return _read_at(manifest).strftime(_EXPORTED_AT_FORMAT)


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
    copy of Spanner the import left) less the `source_revisions` part, which digests them, and
    the view inputs (`mint_view_inputs`). The DC serving revision, the builder and
    declarations hashes, the rest of the `declarations` part and the `base_parties` part, which
    reaches a mint only through the code index, stay out. Raises `ViewRefused` for a release
    that lacks the `code_index_blocks` or `declarations` part."""
    manifest = loaded.manifest
    payload = {
        "import_execution_id": manifest.import_execution_id,
        "platform_parts": sorted(
            ref.sha256
            for ref in manifest.parts
            if ref.layer == PLATFORM and ref.name != SOURCE_REVISIONS_PART
        ),
        **mint_view_inputs(loaded),
    }
    return _digest(payload)


def mint_view_inputs(loaded: LoadedRelease) -> dict[str, object]:
    """What a mint reads of `loaded`'s DFO layer and manifest beside the platform parts: the
    `code_index_blocks` part's hash (the code index, which includes composites, parties and
    families), and of the `declarations` part the role axes and build year the coverage view
    takes (`release_coverage_index`). Raises `ViewRefused` for a release that lacks the
    `code_index_blocks` or `declarations` part."""
    manifest = loaded.manifest
    code_index = [ref.sha256 for ref in manifest.parts if ref.name == CODE_INDEX_PART]
    declarations = loaded.blobs.get(DECLARATIONS_PART)
    if not code_index or declarations is None:
        raise ViewRefused(
            f"the release holds no {CODE_INDEX_PART} or {DECLARATIONS_PART} part to key on"
        )
    return {
        "code_index_blocks": code_index,
        "role_axes": dict(declared_role_axes(declarations)),
        "build_year": _read_at(manifest).year,
    }


def release_source_revisions(loaded: LoadedRelease) -> Mapping[str, str] | None:
    """The revision of each facet provenance the `source_revisions` part records
    (`dfo_data_tools.release.parts.platform.source_revisions_document`), or `None` for a release
    built without the part. Raises `ViewRefused` for a part that is not an object of string
    revisions under `revisions`."""
    data = loaded.blobs.get(SOURCE_REVISIONS_PART)
    return None if data is None else parse_source_revisions(data)


def parse_source_revisions(data: bytes) -> dict[str, str]:
    """The `revisions` of a `source_revisions` part's bytes. Raises `ViewRefused` for bytes that
    are not an object of string revisions under `revisions`."""
    try:
        revisions = json.loads(data)["revisions"]
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise ViewRefused(f"the {SOURCE_REVISIONS_PART} part is malformed: {exc!r}") from exc
    if not isinstance(revisions, dict) or not all(
        isinstance(key, str) and isinstance(value, str) for key, value in revisions.items()
    ):
        raise ViewRefused(f"the {SOURCE_REVISIONS_PART} part is malformed")
    return cast("dict[str, str]", revisions)


def source_revision(
    *,
    view_inputs: Mapping[str, object],
    members: Sequence[str],
    revisions: Mapping[str, str],
) -> str:
    """`sha256:` and the hex digest of the recorded revision of each of `members`, the
    provenances of one source (`null` for a member `revisions` lacks), with the release's view
    inputs (`mint_view_inputs`). It moves when an import moves one of the members or a
    provenance sharing a variable with one, or when the graph's arcs or nodes, the code index,
    the role axes or the build year move, and stays when only another provenance's import
    does."""
    return _digest(
        {
            "members": {member: revisions.get(member) for member in sorted(members)},
            **view_inputs,
        }
    )


def _digest(payload: Mapping[str, object]) -> str:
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
    "mint_view_inputs",
    "parse_source_revisions",
    "read_document",
    "release_code_indexes",
    "release_coverage_index",
    "release_entities",
    "release_exported_at",
    "release_source_revisions",
    "source_revision",
    "staged_code_indexes",
    "view_build",
]
