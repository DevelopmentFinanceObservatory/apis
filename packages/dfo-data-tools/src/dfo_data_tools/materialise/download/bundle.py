"""Data Package 2.0 bundles as an in-memory path to bytes mapping.

A bundle is a pure function of its inputs: nothing reads a clock, so the same inputs give the same
bytes. Runtime imports must fit the `datasets` extra.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import cast

from dfo_data_tools.materialise.download.bundle_citation import build_citation_cff
from dfo_data_tools.materialise.download.bundle_docs import (
    blank_to_none,
    build_readme,
    build_sources,
    composite_line,
    site_path,
)
from dfo_data_tools.materialise.download.license_type import licence_ids, licence_title
from dfo_data_tools.materialise.vocabulary.cell_safety import spreadsheet_safe
from dfo_data_tools.materialise.vocabulary.errors import MaterialisationUsageError
from dfo_data_tools.platform.vocabulary.publisher import DFO_NAME
from dfo_data_tools.platform.wire.codes import CodeCatalogue
from dfo_data_tools.platform.wire.links import source_documentation_path

DATAPACKAGE_PROFILE_URL = "https://datapackage.org/profiles/2.0/datapackage.json"
"""Python frictionless 5.19 recognises only the legacy `profile` keyword and CRAN frictionless 1.3.0
requires a resource-level `profile`, so every resource has that field beside v2 `type`.
"""

DFO_EMAIL = "data@one.org"
CODES_PATH = "data/codes.csv"
CODES_RESOURCE_NAME = "codes"
BUNDLE_CODE_CATALOGUE: CodeCatalogue = {
    "processing_level_undeclared": (
        "Processing Level Undeclared",
        "A source StatVar lacks a processing-level declaration; the citation "
        "credits the source and omits the processing qualifier.",
    ),
    "observation_attributes_in_notes": (
        "Observation Attributes In Notes",
        "Per-observation qualifications (provisional, estimated) ride the "
        "bundle's README and descriptor metadata rather than inline frame columns.",
    ),
}


@dataclass(frozen=True)
class ArtifactEntry:
    """One rendered data file of a member."""

    path: str
    """The extension is the resource `format`, and the path minus `data/` and extension is its
    `name`.
    """
    bytes: int
    digest: str
    """`sha256:<hex>` over the file's exact bytes."""
    media_type: str
    table_schema: Mapping[str, object]


@dataclass(frozen=True)
class Licence:
    type_id: str | None = None
    label: str | None = None
    url: str | None = None


@dataclass(frozen=True)
class TransformationDoc:
    title: str
    description: str
    """CommonMark."""


@dataclass(frozen=True)
class ChangeDoc:
    kind: str
    """A Keep a Changelog group, lowercase."""
    note: str


@dataclass(frozen=True)
class ReleaseDoc:
    date: str
    title: str
    changes: tuple[ChangeDoc, ...] = ()


@dataclass(frozen=True)
class SourceDocumentation:
    """A source's documentation as it stood at first mint. Every field is empty where the
    graph documents nothing."""

    publisher: str | None = None
    description: str | None = None
    source_data_url: str | None = None
    attribution: str | None = None
    """The publisher's requested citation, quoted verbatim."""
    update_cadence: str | None = None
    last_update: str | None = None
    years_covered: str | None = None
    granularity: str | None = None
    currencies: tuple[str, ...] = ()
    transformation_log: tuple[TransformationDoc, ...] = ()
    version_history: tuple[ReleaseDoc, ...] = ()
    """Newest first."""


@dataclass(frozen=True)
class SourceProvenance:
    ref: str | None
    name: str
    url: str | None = None
    licence: Licence = field(default_factory=Licence)
    documentation: SourceDocumentation | None = None
    """`None` when the read failed or the snapshot predates it."""
    publisher: str | None = None

    @property
    def credited_publisher(self) -> str | None:
        """`None` when neither names one, and the DFO then authors the source's citation."""
        documented = self.documentation.publisher if self.documentation is not None else None
        return blank_to_none(documented) or blank_to_none(self.publisher)


@dataclass(frozen=True)
class CompositeNote:
    """A composite provenance in a member's `provenance` column. Its component tables are the
    `sources`.
    """

    ref: str
    label: str
    summary: str


@dataclass(frozen=True)
class ColumnDoc:
    name: str
    """Must name a field of the member's `table_schema`."""
    title: str
    description: str
    coded: bool = False
    """Cells are codes from the codes table: with codes present, every non-empty cell must be
    listed.
    """
    empty: bool = False


@dataclass(frozen=True)
class CodeEntry:
    code: str
    """Exactly as in data cells, `dcid:` prefix included."""
    label: str
    kind: str


@dataclass(frozen=True)
class MemberProvenance:
    spec_id: str
    """Must match the spec's `spec_id`."""
    title: str
    artifact: ArtifactEntry
    sources: tuple[SourceProvenance, ...]
    columns: tuple[ColumnDoc, ...] = ()
    description: str | None = None
    composites: tuple[CompositeNote, ...] = ()


@dataclass(frozen=True)
class ReproducingCall:
    path: str
    options: Mapping[str, object] = field(default_factory=dict)
    """The request's JSON body for a `POST`, else its query options."""
    method: str = "GET"


@dataclass(frozen=True)
class BundleLinks:
    version: str | None
    """`None` for a card that no public route serves."""
    latest: str | None = None
    """`None` for a card export and for a dataset that has no later version."""


@dataclass(frozen=True)
class BundleContext:
    """Every field is fixed for a version, so only the graph metadata the caller reads can change a
    re-render.
    """

    heading: str
    summary: str
    """Empty omits the abstract, and the description where no composite follows."""
    slug: str
    version: str
    prepared_at: datetime
    """Timezone-aware."""
    site_url: str
    """Without a trailing slash."""
    links: BundleLinks
    warnings: tuple[str, ...] = ()
    get_again: tuple[str, ...] = ()
    more_files: tuple[tuple[str, str], ...] = ()
    data_built_at: datetime | None = None
    """Timezone-aware: when the oldest data that a calculation read were prepared."""


@dataclass(frozen=True)
class ComponentExport:
    component_id: str
    revision: int
    frame_ref: Mapping[str, str]
    select: Mapping[str, object] | None
    window: Mapping[str, object] | None


def assemble_bundle(
    *,
    spec: Mapping[str, object],
    members: Sequence[MemberProvenance],
    reproducing_call: ReproducingCall | None,
    context: BundleContext,
    codes: Sequence[CodeEntry],
) -> dict[str, bytes]:
    """Assemble one data resource per member, plus the codes resource when `codes` is non-empty.

    Raises `MaterialisationUsageError` for no members, an identity mismatch, a column description
    naming no schema field, colliding resource names or paths, an invalid slug, a naive
    `prepared_at`, a code listed twice with different entries, or a code a spreadsheet would read as
    a formula.
    """
    if not members:
        raise MaterialisationUsageError("assemble_bundle requires at least one member")
    _validate_identity(spec, members)

    dfo_property: dict[str, object] = {
        "spec": dict(spec),
        "content_version": context.version,
        "prepared_at": _rfc3339(context.prepared_at),
        "links": _links_entry(context, members),
    }
    if context.data_built_at is not None:
        dfo_property["data_built_at"] = _rfc3339(context.data_built_at)
    if reproducing_call is not None:
        dfo_property["reproducing_call"] = _reproducing_call_entry(reproducing_call, context)
    definition_id = spec.get("spec_id")
    return _assemble(
        members=members,
        context=context,
        codes=codes,
        dfo_property=dfo_property,
        reproducing_call=reproducing_call,
        definition_id=definition_id if isinstance(definition_id, str) else None,
    )


def assemble_component_bundle(
    *,
    export: ComponentExport,
    members: Sequence[MemberProvenance],
    reproducing_call: ReproducingCall | None,
    context: BundleContext,
    codes: Sequence[CodeEntry],
) -> dict[str, bytes]:
    """Assemble the bundle for one component revision's exported rows.

    `members` are in the order shown, as the README's instructions for opening the data name the
    first. `reproducing_call=None` is for rows no public route serves again. Raises
    `MaterialisationUsageError` as `assemble_bundle` does.
    """
    if not members:
        raise MaterialisationUsageError("assemble_component_bundle requires at least one member")
    dfo_property: dict[str, object] = {
        "component": {
            "component_id": export.component_id,
            "revision": export.revision,
            "frame_ref": dict(export.frame_ref),
            "select": dict(export.select) if export.select is not None else None,
            "window": dict(export.window) if export.window is not None else None,
        },
        "prepared_at": _rfc3339(context.prepared_at),
        "links": _links_entry(context, members),
    }
    if reproducing_call is not None:
        dfo_property["reproducing_call"] = _reproducing_call_entry(reproducing_call, context)
    return _assemble(
        members=members,
        context=context,
        codes=codes,
        dfo_property=dfo_property,
        reproducing_call=reproducing_call,
        export=export,
    )


def _assemble(
    *,
    members: Sequence[MemberProvenance],
    context: BundleContext,
    codes: Sequence[CodeEntry],
    dfo_property: Mapping[str, object],
    reproducing_call: ReproducingCall | None,
    definition_id: str | None = None,
    export: ComponentExport | None = None,
) -> dict[str, bytes]:
    codes_csv = _codes_csv(codes) if codes else None
    descriptor = _build_datapackage(
        members=members, context=context, codes_csv=codes_csv, dfo_property=dfo_property
    )
    sources = _distinct_sources(members)
    composites = distinct_composites(members)
    readme = build_readme(
        members=members,
        sources=sources,
        composites=composites,
        context=context,
        codes=codes,
        codes_path=CODES_PATH if codes_csv is not None else None,
        definition_id=definition_id,
        reproducing_call=reproducing_call,
        export=export,
    )
    files = {
        "datapackage.json": (json.dumps(descriptor, indent=2, ensure_ascii=False) + "\n").encode(
            "utf-8"
        ),
        "CITATION.cff": build_citation_cff(
            sources=sources, context=context, dfo_entity=_dfo_entity(context)
        ),
        "README.md": readme.encode("utf-8"),
        "SOURCES.md": build_sources(sources=sources, composites=composites, context=context).encode(
            "utf-8"
        ),
    }
    if codes_csv is not None:
        files[CODES_PATH] = codes_csv
    return files


def _validate_identity(spec: Mapping[str, object], members: Sequence[MemberProvenance]) -> None:
    """A spec's data can fill several files, so members may share a `spec_id`."""
    if "spec_id" not in spec:
        raise MaterialisationUsageError(
            "a standalone spec requires a spec_id key to validate "
            f"against its members' spec_id ({members[0].spec_id!r})"
        )
    for member in members:
        if member.spec_id != spec["spec_id"]:
            raise MaterialisationUsageError(
                f"member spec_id {member.spec_id!r} does not match "
                f"spec's spec_id {spec['spec_id']!r}"
            )


def _rfc3339(moment: datetime) -> str:
    """UTC to the second. Raises for a naive datetime, whose instant is unknown."""
    if moment.tzinfo is None:
        raise MaterialisationUsageError("prepared_at must be timezone-aware")
    return moment.astimezone(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def _links_entry(context: BundleContext, members: Sequence[MemberProvenance]) -> dict[str, object]:
    links: dict[str, object] = {}
    if context.links.version is not None:
        links["version"] = context.links.version
    if context.links.latest is not None:
        links["latest"] = context.links.latest
    documentation = {
        source.ref: site_path(context, source_documentation_path(source.ref))
        for source in _distinct_sources(members)
        if source.ref is not None
    }
    if documentation:
        links["documentation"] = documentation
    return links


def _reproducing_call_entry(call: ReproducingCall, context: BundleContext) -> dict[str, object]:
    return {
        "method": call.method,
        "url": site_path(context, call.path),
        "options": dict(call.options),
    }


def distinct_composites(members: Sequence[MemberProvenance]) -> list[CompositeNote]:
    seen: dict[str, CompositeNote] = {}
    for member in members:
        for composite in member.composites:
            seen.setdefault(composite.ref, composite)
    return list(seen.values())


def _distinct_sources(members: Sequence[MemberProvenance]) -> list[SourceProvenance]:
    seen: dict[str | None, SourceProvenance] = {}
    for member in members:
        for source in member.sources:
            seen.setdefault(source.ref, source)
    return list(seen.values())


# ---------------------------------------------------------------------------
# datapackage.json

_NAME_PATTERN = re.compile(r"^[a-z0-9._-]+$")
_DATA_PREFIX = "data/"


def _build_datapackage(
    *,
    members: Sequence[MemberProvenance],
    context: BundleContext,
    codes_csv: bytes | None,
    dfo_property: Mapping[str, object],
) -> dict[str, object]:
    if not _NAME_PATTERN.match(context.slug):
        raise MaterialisationUsageError(
            f"bundle slug {context.slug!r} is not a valid Data Package name"
        )
    resources = [_resource_entry(member, has_codes=codes_csv is not None) for member in members]
    if codes_csv is not None:
        resources.append(_codes_resource_entry(codes_csv))
    _check_resource_collisions(resources)

    sources = _distinct_sources(members)
    descriptor: dict[str, object] = {
        "$schema": DATAPACKAGE_PROFILE_URL,
        "name": context.slug,
        **({} if context.links.version is None else {"id": context.links.version}),
        "title": context.heading,
    }
    description = "\n\n".join(
        part
        for part in (
            context.summary,
            *(composite_line(composite) for composite in distinct_composites(members)),
        )
        if part
    )
    if description:
        descriptor["description"] = description
    descriptor |= {
        "version": context.version,
        "created": _rfc3339(context.prepared_at),
        "homepage": context.site_url,
        "keywords": list(dict.fromkeys(source.name for source in sources)),
    }
    licences = _distinct(
        entry for source in sources if (entry := _licence_entry(source.licence)) is not None
    )
    if licences:
        descriptor["licenses"] = licences
    if sources:
        descriptor["sources"] = [_source_entry(source) for source in sources]
    descriptor["contributors"] = _contributors(sources, context=context)
    descriptor["resources"] = resources
    descriptor["dfo"] = dict(dfo_property)
    return descriptor


def _contributors(
    sources: Sequence[SourceProvenance], *, context: BundleContext
) -> list[dict[str, object]]:
    contributors: list[dict[str, object]] = [
        {
            "title": DFO_NAME,
            "path": context.site_url,
            "email": DFO_EMAIL,
            "roles": ["dataCurator", "contact"],
        }
    ]
    publishers = dict.fromkeys(
        publisher for source in sources if (publisher := source.credited_publisher) is not None
    )
    contributors += [{"title": publisher, "roles": ["creator"]} for publisher in publishers]
    return contributors


def _dfo_entity(context: BundleContext) -> dict[str, str]:
    return {"name": DFO_NAME, "website": context.site_url, "email": DFO_EMAIL}


def _distinct(entries: Iterable[dict[str, object]]) -> list[dict[str, object]]:
    seen: dict[str, dict[str, object]] = {}
    for entry in entries:
        seen.setdefault(json.dumps(entry, sort_keys=True), entry)
    return list(seen.values())


def _check_resource_collisions(resources: Sequence[Mapping[str, object]]) -> None:
    # Path-derived names can collide, and frictionless rejects duplicate resource names.
    seen_names: set[object] = set()
    seen_paths: set[object] = set()
    for resource in resources:
        name = resource["name"]
        path = resource["path"]
        if name in seen_names:
            raise MaterialisationUsageError(
                f"two resources share the name {name!r}; resource names must "
                "be unique across the package"
            )
        if path in seen_paths:
            raise MaterialisationUsageError(
                f"two resources share the path {path!r}; resource paths must "
                "be unique across the package"
            )
        seen_names.add(name)
        seen_paths.add(path)


def _split_extension(path: str) -> tuple[str, str | None]:
    stem, sep, extension = path.rpartition(".")
    if not sep or "/" in extension:
        return path, None
    return stem, extension


def _resource_name(path: str) -> str:
    stem, _ = _split_extension(path.removeprefix(_DATA_PREFIX))
    name = stem.replace("/", "-").lower()
    if not _NAME_PATTERN.match(name):
        raise MaterialisationUsageError(
            f"artifact path {path!r} gives the resource name {name!r}, which is not a valid "
            "Data Package name"
        )
    return name


def _resource_entry(member: MemberProvenance, *, has_codes: bool) -> dict[str, object]:
    artifact = member.artifact
    entry: dict[str, object] = {
        "name": _resource_name(artifact.path),
        "title": member.title,
    }
    if member.description is not None:
        entry["description"] = member.description
    entry |= {
        "type": "table",
        # The v1 `profile` is for the pinned CRAN `frictionless` R reader, which is v1-only.
        "profile": "tabular-data-resource",
        "path": artifact.path,
    }
    _, extension = _split_extension(artifact.path)
    if extension:
        entry["format"] = extension
    entry["mediatype"] = artifact.media_type
    if extension == "csv":
        entry["encoding"] = "utf-8"
    entry |= {"bytes": artifact.bytes, "hash": artifact.digest}
    if member.sources:
        entry["sources"] = [_source_entry(source) for source in member.sources]
        licences = [
            licence
            for source in member.sources
            if (licence := _licence_entry(source.licence)) is not None
        ]
        if licences:
            entry["licenses"] = licences
    entry["schema"] = _table_schema(member, has_codes=has_codes)
    return entry


def _table_schema(member: MemberProvenance, *, has_codes: bool) -> dict[str, object]:
    schema = dict(member.artifact.table_schema)
    fields = [
        dict(entry) for entry in cast("Sequence[Mapping[str, object]]", schema.get("fields", ()))
    ]
    docs = {column.name: column for column in member.columns}
    unknown = sorted(set(docs) - {entry.get("name") for entry in fields})
    if unknown:
        raise MaterialisationUsageError(
            f"member {member.spec_id} documents columns its data file lacks: {unknown}"
        )
    for entry in fields:
        doc = docs.get(cast(str, entry.get("name")))
        if doc is not None:
            entry["title"] = doc.title
            entry["description"] = doc.description
    schema["fields"] = fields
    if has_codes:
        foreign_keys = [
            {
                "fields": [column.name],
                "reference": {"resource": CODES_RESOURCE_NAME, "fields": ["code"]},
            }
            for column in member.columns
            if column.coded
        ]
        if foreign_keys:
            schema["foreignKeys"] = foreign_keys
    return schema


def _source_entry(source: SourceProvenance) -> dict[str, object]:
    entry: dict[str, object] = {"title": source.name}
    if url := blank_to_none(source.url):
        entry["path"] = url
    return entry


def _licence_entry(licence: Licence) -> dict[str, object] | None:
    """`None` when there is neither a name nor a path, since the profile requires one."""
    name = licence_ids(licence.type_id).open_definition
    path = blank_to_none(licence.url)
    if name is None and path is None:
        return None
    entry: dict[str, object] = {}
    if name is not None:
        entry["name"] = name
    if path is not None:
        entry["path"] = path
    if title := licence_title(licence.type_id, blank_to_none(licence.label)):
        entry["title"] = title
    return entry


# ---------------------------------------------------------------------------
# data/codes.csv

_CODES_COLUMNS = ("code", "label", "kind")

# A code that needs spreadsheet escaping is refused, as the escaped data cells would differ from it.


def _codes_csv(codes: Sequence[CodeEntry]) -> bytes:
    """CRLF line endings, as in the data files."""
    by_code: dict[str, CodeEntry] = {}
    for entry in codes:
        if by_code.setdefault(entry.code, entry) != entry:
            raise MaterialisationUsageError(
                f"code {entry.code!r} is listed twice with different labels or kinds"
            )
        if spreadsheet_safe(entry.code) != entry.code:
            raise MaterialisationUsageError(
                f"code {entry.code!r} starts with a spreadsheet formula trigger"
            )
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(_CODES_COLUMNS)
    for code in sorted(by_code):
        entry = by_code[code]
        writer.writerow((entry.code, spreadsheet_safe(entry.label), spreadsheet_safe(entry.kind)))
    return buffer.getvalue().encode("utf-8")


def _codes_resource_entry(codes_csv: bytes) -> dict[str, object]:
    return {
        "name": CODES_RESOURCE_NAME,
        "title": "Codes",
        "description": "The plain name of every code in the data.",
        "type": "table",
        "profile": "tabular-data-resource",
        "path": CODES_PATH,
        "format": "csv",
        "mediatype": "text/csv",
        "encoding": "utf-8",
        "bytes": len(codes_csv),
        "hash": "sha256:" + hashlib.sha256(codes_csv).hexdigest(),
        "schema": {
            "fields": [
                {"name": "code", "type": "string", "title": "Code"},
                {"name": "label", "type": "string", "title": "Label"},
                {"name": "kind", "type": "string", "title": "Kind"},
            ],
            "primaryKey": ["code"],
        },
    }
