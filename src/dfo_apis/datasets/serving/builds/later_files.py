"""The files the worker prepares after publication: a version's xlsx and its bundle.

Both are made from the version's stored files and inputs only, reading no graph, so the bytes are a
function of the version's row, those under it and its recorded files. Each attempt writes
create-only under its prefix and records the file in a transaction fenced on the attempt, only while
the row still records the canonical Parquet it read. A withdrawn version gets no file.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import zipfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any, BinaryIO, Protocol, cast

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from dfo_frame_grammar import TIME_PERIOD_COLUMN
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE

from dfo_analysis_engine.definition.lines import STAT_VAR_PREFIX
from dfo_apis.citations import cite_as
from dfo_apis.datasets.render.reshape import ZIP_FIXED_DATE_TIME
from dfo_apis.datasets.serving.builds.admission import job_withdrawal_problem
from dfo_apis.datasets.serving.builds.files import (
    attempt_prefix,
    csv_column_types,
    file_columns,
    read_codebook,
    served_codes,
)
from dfo_apis.datasets.serving.builds.publication import VERSION_LIFETIME, fenced_withdrawal
from dfo_apis.datasets.serving.operations.jobs import (
    FILES_REPLACED,
    FileKind,
    Job,
    complete_job,
    fail_job,
    fence_job,
)
from dfo_apis.datasets.versions.manifests.description_facts import reader_warnings
from dfo_apis.stores.artifacts.named import NamedCopies, NamedObjects, ObjectNameTaken
from dfo_apis.stores.database import v2_versions, write_grants
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_apis.stores.database.v2_versions import (
    FileFormat,
    RecordedFile,
    Version,
    unit_words,
    version_title,
)
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_data_tools.materialise.download.bundle import (
    ArtifactEntry,
    BundleContext,
    BundleLinks,
    Licence,
    MemberProvenance,
    ReproducingCall,
    SourceDocumentation,
    SourceProvenance,
    assemble_bundle,
)
from dfo_data_tools.materialise.download.bundle_columns import column_docs, summary_line
from dfo_data_tools.materialise.download.bundle_naming import sources_slug
from dfo_data_tools.materialise.download.bundle_sources import source_provenance
from dfo_data_tools.materialise.output.formats import (
    EXCEL_MAX_ROWS,
    ArrowRows,
    ExcelLimitError,
    Rendering,
    WrittenArtifact,
    table_schema_for,
    write_excel,
)

XLSX_FILE = "data.xlsx"
BUNDLE_FILE = "bundle.zip"

MEDIA_TYPES: Mapping[FileKind, str] = {
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "bundle": "application/zip",
}

XLSX_MAX_ROWS = EXCEL_MAX_ROWS - 1

# The website's gateway answers `/v2/*` at its root, so the bundle's links are `{site}/v2/...`.
PUBLIC_V2_PATH = "/v2"

DEFINITION_MEMBER = "definition.json"
REQUEST_MEMBER = "request.json"

_PLAIN = Rendering()

# Bounds how many Python rows are built at a time.
_WORKBOOK_CHUNK_ROWS = 8_192

_CSV_CHUNK_BYTES = 1 << 20


class FileRefused(Exception):
    """The version cannot have the file. `problem` is the body the file job fails with."""

    def __init__(self, problem: Mapping[str, object]) -> None:
        super().__init__(str(problem.get("detail")))
        self.problem = problem


def too_many_rows(version: Version, *, rows: int) -> Mapping[str, object]:
    return _xlsx_ceiling(
        version,
        f"The version has {rows} rows and an xlsx sheet holds at most "
        f"{XLSX_MAX_ROWS}. Download the CSV or the Parquet file.",
    )


def too_many_bytes(version: Version) -> Mapping[str, object]:
    """The problem of an xlsx refused because holding its files costs more memory than a build may
    reserve.
    """
    return _xlsx_ceiling(
        version,
        "The version's files are too large to build an xlsx within the memory a build may "
        "hold. Download the CSV or the Parquet file.",
    )


def _xlsx_ceiling(version: Version, detail: str) -> Mapping[str, object]:
    return {
        "status": 422,
        "code": "too_many_rows",
        "action": "fix",
        "detail": detail,
        "next": [
            {
                "method": "GET",
                "href": f"/v2/datasets/{version.dataset_id}/versions/{version.version_id}"
                "/data?format=parquet",
            }
        ],
    }


class StoredFiles(Protocol):
    def read(self, file_format: FileFormat) -> bytes: ...

    def open(self, file_format: FileFormat) -> AbstractContextManager[BinaryIO]:
        """A seekable reader of the file, which downloads only the byte ranges read."""
        ...


def xlsx_refused(refused: ExcelLimitError) -> Mapping[str, object]:
    return {
        "status": 422,
        "code": "too_many_rows",
        "action": "fix",
        "detail": f"The version has no xlsx: {refused}.",
    }


@dataclass(frozen=True)
class BundleInputs:
    """What a bundle reads beside the version's files. A dataset the importer `set_aside` has no
    later version to link.
    """

    definition: StoredDefinition
    site_url: str
    data_built_at: datetime | None
    set_aside: bool
    recorded_sources: Sequence[Mapping[str, object]]


def parquet_rows(parquet: BinaryIO) -> int:
    return pq.ParquetFile(parquet).metadata.num_rows


def write_xlsx(named: bytes, *, facts: Mapping[str, object], sink: BinaryIO) -> WrittenArtifact:
    """Write the xlsx from the named Parquet. The caller must check the rows first
    (`XLSX_MAX_ROWS`).
    """
    table = _numbered_years(pq.read_table(io.BytesIO(named)))
    cited = _citation(facts)
    return write_excel(
        workbook_chunks(table),
        rendering=_PLAIN,
        sink=sink,
        sources=workbook_chunks(_citation_table(cited)) if cited else (),
    )


_YEAR = re.compile(r"\d{4}", re.ASCII)


def _numbered_years(table: pa.Table) -> pa.Table:
    """Excel marks a year stored as text as an error, and no lookup or axis reads it."""
    if TIME_PERIOD_COLUMN not in table.column_names:
        return table
    index = table.column_names.index(TIME_PERIOD_COLUMN)
    periods = table.column(index)
    if not all(period and _YEAR.fullmatch(period) for period in pc.unique(periods).to_pylist()):
        return table
    return table.set_column(index, TIME_PERIOD_COLUMN, periods.cast(pa.int32()))


def _citation_table(cited: Sequence[Mapping[str, str]]) -> pa.Table:
    columns = ("source", "publisher", "attribution", "licence", "licence_url", "url")
    return pa.table(
        {name: pa.array([entry.get(name) for entry in cited], pa.string()) for name in columns}
    )


@dataclass(frozen=True)
class WorkbookRows:
    columns: tuple[str, ...]
    rows: tuple[tuple[object, ...], ...]


def workbook_chunks(table: pa.Table) -> Iterator[WorkbookRows]:
    """`write_excel` chunks of `table`, with every character a workbook cannot contain removed, so
    the writer has none to refuse. An empty table still gives a chunk naming the headers.
    """
    columns = tuple(_without_illegal(column) for column in table.column_names)
    for index, field in enumerate(table.schema):
        if pa.types.is_string(field.type):
            cleaned = pc.replace_substring_regex(
                table.column(index), pattern=ILLEGAL_CHARACTERS_RE.pattern, replacement=""
            )
            assert isinstance(cleaned, pa.ChunkedArray)
            table = table.set_column(index, field, cleaned)
    for start in range(0, table.num_rows or 1, _WORKBOOK_CHUNK_ROWS):
        cells = [column.to_pylist() for column in table.slice(start, _WORKBOOK_CHUNK_ROWS).columns]
        yield WorkbookRows(columns=columns, rows=tuple(zip(*cells, strict=True)))


def _without_illegal(text: str) -> str:
    return ILLEGAL_CHARACTERS_RE.sub("", text)


def _citation(facts: Mapping[str, object]) -> list[Mapping[str, str]]:
    """Two sources can have one name."""
    entries = cast("Sequence[Mapping[str, str]]", facts.get("citation") or ())
    return list(
        {entry.get("ref", (entry["source"], entry.get("url"))): entry for entry in entries}.values()
    )


def _sources(
    facts: Mapping[str, object], recorded: Sequence[Mapping[str, object]]
) -> tuple[SourceProvenance, ...]:
    """Each source the facts cite, with what the manifests recorded of it. One that none of them
    names, such as one of an input whose row is gone, has what the facts state.
    """
    known = [source_provenance(str(source["ref"]), source) for source in recorded]
    sources: dict[str | None, SourceProvenance] = {}
    for entry in _citation(facts):
        # A version built before citations had a ref names its source alone.
        matched = [
            source
            for source in known
            if (source.ref == entry["ref"] if "ref" in entry else source.name == entry["source"])
        ]
        for source in matched or [_stated_source(entry)]:
            sources.setdefault(source.ref, _as_stated(source, entry))
    return tuple(sources.values())


def _as_stated(source: SourceProvenance, entry: Mapping[str, str]) -> SourceProvenance:
    """The citation `entry` wins over `source`, as an input built again since can record others."""
    documentation = source.documentation
    if attribution := entry.get("attribution"):
        documentation = replace(documentation or SourceDocumentation(), attribution=attribution)
    if documentation is not None and "publisher" in entry:
        documentation = replace(documentation, publisher=entry["publisher"])
    return replace(
        source,
        name=entry["source"],
        publisher=entry.get("publisher", source.publisher),
        documentation=documentation,
    )


def _stated_source(entry: Mapping[str, str]) -> SourceProvenance:
    attribution = entry.get("attribution")
    return SourceProvenance(
        ref=entry.get("ref", entry["source"]),
        name=entry["source"],
        url=entry.get("url"),
        licence=Licence(label=entry.get("licence"), url=entry.get("licence_url")),
        documentation=SourceDocumentation(attribution=attribution) if attribution else None,
        publisher=entry.get("publisher"),
    )


def reproducing_request(version: Version) -> dict[str, object]:
    return {
        "method": "POST",
        "href": f"/v2/datasets/{version.dataset_id}/versions",
        "body": {"rebuild": version.version_id},
    }


def _get_again_lines(version: Version, *, site: str, latest: bool) -> tuple[str, ...]:
    """The README's commands for getting the data again. `-L` follows the redirect, and `-d` with no
    `-X POST` stops curl repeating the POST at the `303`.
    """
    this = (
        f'This exact version: `curl -fLOJ "{cite_as(version.version_id, site=site)}/data'
        '?format=bundle"` downloads this bundle again. A version that no saved work uses is '
        f"removed after {VERSION_LIFETIME.days} days, and the request in `{REQUEST_MEMBER}` then "
        "rebuilds it."
    )
    if not latest:
        return (this,)
    versions = f"{site}{PUBLIC_V2_PATH}/datasets/{version.dataset_id}/versions"
    return (
        this,
        'The latest data for the same definition: `curl -fLOJ -H "Content-Type: '
        f'application/json" -d "{{}}" "{versions}?format=csv"` downloads a CSV. When the data '
        "take long to build, it saves a file named `versions` that describes the build. Run it "
        "again once the build is done.",
    )


class _Hashing:
    def __init__(self, sink: BinaryIO) -> None:
        self._sink = sink
        self._hash = hashlib.sha256()
        self.size = 0

    def write(self, data: bytes) -> int:
        self._sink.write(data)
        self._hash.update(data)
        self.size += len(data)
        return len(data)

    def flush(self) -> None:
        return None

    def close(self) -> None:
        """Leaves `sink` open: closing it stores the object, which is its owner's decision."""

    @property
    def digest(self) -> str:
        return "sha256:" + self._hash.hexdigest()


def _member_info(path: str) -> zipfile.ZipInfo:
    """A `ZipInfo` does not default to deflate, and the fixed time keeps the bytes stable."""
    info = zipfile.ZipInfo(path, date_time=ZIP_FIXED_DATE_TIME)
    info.compress_type = zipfile.ZIP_DEFLATED
    return info


def _member(zf: zipfile.ZipFile, path: str, data: bytes) -> None:
    zf.writestr(_member_info(path), data)


def _csv_header(reader: BinaryIO) -> tuple[list[str], bytes]:
    read = b""
    while b"\n" not in read:
        chunk = reader.read(_CSV_CHUNK_BYTES)
        if not chunk:
            break
        read += chunk
    header_line = read.split(b"\n", 1)[0].decode("utf-8")
    return next(csv.reader([header_line]), []), read


def csv_table_schema(
    parquet: BinaryIO, header: Sequence[str], *, properties: Sequence[str] = ()
) -> dict[str, object]:
    """The Table Schema of the version's CSV, typed as the CSV writer types it, without reading a
    row.

    Raises:
        ValueError: the CSV's columns are not the Parquet's followed by enrichment columns the
            writer writes, in its order.
    """
    columns = list(pq.ParquetFile(parquet).schema_arrow.names)
    present = set(header)
    codes = [name for name in columns if name.startswith(STAT_VAR_PREFIX)]
    held = codes if present.isdisjoint(codes) else ()
    own = file_columns(columns, held)
    types = csv_column_types(
        columns, properties=[each for each in properties if each not in own], held=held
    )
    if list(header) != [name for name in types if name in present] or not present.issuperset(own):
        raise ValueError("the CSV's columns are not the canonical Parquet's and their enrichment")
    empty = pa.schema([(name, pa.string()) for name in header]).empty_table()
    return table_schema_for(
        ArrowRows(columns=tuple(header), table=empty),
        rendering=Rendering(column_types={name: types[name] for name in header}),
    )


def empty_columns(named: BinaryIO) -> frozenset[str]:
    footer = pq.ParquetFile(named).metadata
    groups = [footer.row_group(index) for index in range(footer.num_row_groups)]
    return frozenset(
        name
        for at, name in enumerate(footer.schema.names)
        if all(
            (counted := group.column(at).statistics) is not None
            and counted.null_count == group.num_rows
            for group in groups
        )
    )


def write_bundle(
    version: Version,
    *,
    files: StoredFiles,
    inputs: BundleInputs,
    sink: BinaryIO,
) -> WrittenArtifact:
    codebook = read_codebook(files.read("codes"))
    scan, codes = codebook.scan, served_codes(codebook.codes)
    sources = _sources(version.facts, inputs.recorded_sources)
    slug = sources_slug([source.name for source in sources])
    title = version_title(version.facts) or version.dataset_id
    sentence = version.facts.get("sentence")
    unit = unit_words(cast("Mapping[str, Any] | None", version.facts.get("unit")))
    counts = summary_line((scan,), codes=codes, unit=unit)
    csv_file = version.files["csv"]
    site = inputs.site_url.rstrip("/")
    request = reproducing_request(version)
    hashing = _Hashing(sink)
    with files.open("csv") as csv_reader:
        header, head = _csv_header(csv_reader)
        with files.open("parquet") as parquet_reader:
            table_schema = csv_table_schema(
                parquet_reader, header, properties=list(scan.axis_kinds)
            )
        empty: frozenset[str] = frozenset()
        if "data" in version.files:
            with files.open("data") as named_reader:
                empty = empty_columns(named_reader)
        member = MemberProvenance(
            spec_id=version.dataset_id,
            title=title,
            artifact=ArtifactEntry(
                path=f"data/{slug}.csv",
                bytes=csv_file.bytes,
                digest="sha256:" + csv_file.sha256,
                media_type="text/csv",
                table_schema=table_schema,
            ),
            sources=sources,
            columns=column_docs(
                scan, code_system_names=scan.axis_kinds, columns=header, empty=empty
            ),
        )
        documents = assemble_bundle(
            spec={"spec_id": version.dataset_id},
            members=(member,),
            reproducing_call=ReproducingCall(
                path=f"{PUBLIC_V2_PATH}/datasets/{version.dataset_id}/versions",
                options={"rebuild": version.version_id},
                method="POST",
            ),
            context=BundleContext(
                heading=title,
                summary=f"{sentence} {counts}" if sentence and sentence != title else counts,
                slug=slug,
                version=version.version_id,
                prepared_at=version.built_at,
                data_built_at=inputs.data_built_at if version.inputs else None,
                site_url=site,
                links=BundleLinks(
                    version=cite_as(version.version_id, site=site),
                    latest=None
                    if inputs.set_aside
                    else f"{site}{PUBLIC_V2_PATH}/datasets/{version.dataset_id}/versions",
                ),
                warnings=tuple(
                    str(warning["detail"]) for warning in reader_warnings(version.facts)
                ),
                get_again=_get_again_lines(version, site=site, latest=not inputs.set_aside),
                more_files=(
                    (DEFINITION_MEMBER, "The definition of the dataset, as the DFO stores it"),
                    (REQUEST_MEMBER, "The request that builds this version again"),
                ),
            ),
            codes=codes,
        )
        with zipfile.ZipFile(hashing, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            info = _member_info(member.artifact.path)
            # The recorded size tells the writer whether the member needs ZIP64 sizes.
            info.file_size = csv_file.bytes
            with zf.open(info, "w") as data:
                data.write(head)
                while chunk := csv_reader.read(_CSV_CHUNK_BYTES):
                    data.write(chunk)
            for path, body in sorted(documents.items()):
                _member(zf, path, body)
            _member(zf, DEFINITION_MEMBER, inputs.definition.identity_bytes)
            _member(
                zf, REQUEST_MEMBER, (json.dumps(request, indent=2, sort_keys=True) + "\n").encode()
            )
    return WrittenArtifact(
        media_type=MEDIA_TYPES["bundle"], digest=hashing.digest, size_bytes=hashing.size
    )


def write_later_file(
    kind: FileKind,
    version: Version,
    *,
    store: DatasetStore,
    job: Job,
    files: StoredFiles,
    objects: NamedObjects,
    inputs: BundleInputs | None,
) -> RecordedFile:
    """Write `version`'s `kind` file create-only under the attempt's prefix. A bundle needs
    `inputs`, and the caller must check an xlsx's rows first.

    Raises:
        FileRefused: the version or an input is withdrawn, or an xlsx passes Excel's limits.
    """
    if kind != "xlsx" and inputs is None:
        raise ValueError("a bundle needs its BundleInputs")
    prefix = attempt_prefix(version_id=version.version_id, job_id=job.id, attempt=job.attempt_count)
    name = prefix + (XLSX_FILE if kind == "xlsx" else BUNDLE_FILE)
    version_inputs = sorted(set(version.inputs.values()))
    with store.transaction() as tx:
        grant = write_grants.register(
            tx, version.version_id, "working", [name], inputs=version_inputs
        )
        if isinstance(grant, v2_versions.Withdrawal):
            raise FileRefused(_withdrawal_problem(tx, grant, version_id=version.version_id))
    try:
        if kind == "xlsx":
            named = files.read("data")
            try:
                with objects.create(name, grant=grant, content_type=MEDIA_TYPES["xlsx"]) as sink:
                    written = write_xlsx(
                        named,
                        facts=version.facts,
                        sink=sink,  # ty: ignore[invalid-argument-type]
                    )
            except ExcelLimitError as refused:
                raise FileRefused(xlsx_refused(refused)) from refused
        else:
            assert inputs is not None
            with objects.create(name, grant=grant, content_type=MEDIA_TYPES["bundle"]) as sink:
                written = write_bundle(
                    version,
                    files=files,
                    inputs=inputs,
                    sink=sink,  # ty: ignore[invalid-argument-type]
                )
    except ObjectNameTaken:
        withdrawal = fenced_withdrawal(store, version.version_id, inputs=version_inputs)
        if withdrawal is None:
            raise
        with store.transaction() as tx:
            raise FileRefused(
                _withdrawal_problem(tx, withdrawal, version_id=version.version_id)
            ) from None
    return RecordedFile(
        object_name=name, bytes=written.size_bytes, sha256=written.digest.removeprefix("sha256:")
    )


def _withdrawal_problem(
    tx: Transaction, withdrawal: v2_versions.Withdrawal, *, version_id: str
) -> Mapping[str, object]:
    subject = (
        version_id if withdrawal.version_id == version_id else f"input {withdrawal.version_id}"
    )
    return job_withdrawal_problem(tx, withdrawal, subject=subject)


def xlsx_rows(version: Version, files: StoredFiles) -> int:
    coverage = version.facts.get("coverage")
    rows = coverage.get("rows") if isinstance(coverage, Mapping) else None
    if type(rows) is int:
        return rows
    with files.open("parquet") as parquet:
        return parquet_rows(parquet)


def record_later_file(
    store: DatasetStore,
    copies: NamedCopies | None,
    *,
    job: Job,
    kind: FileKind,
    file: RecordedFile,
    token: str | None,
) -> bool:
    """Record `file`, written from the row whose `build_token` was `token`, and mark the job done in
    one transaction fenced on the attempt. Returns whether this attempt recorded it.

    A withdrawal, or a build that rewrote the row since, fails the job. The version row is locked
    before the job row, the order takedown takes them in.

    Raises:
        ValueError: the version is kept and no `copies` were given.
    """
    version_id = job.file_version
    assert version_id is not None
    copied = False
    while True:
        with store.transaction() as tx:
            locked = v2_versions.lock_built(tx, version_id, token)
            if fence_job(tx, job_id=job.id, attempt=job.attempt_count) is None:
                return False
            if locked.withdrawal is not None:
                problem = job_withdrawal_problem(tx, locked.withdrawal, subject=version_id)
                fail_job(tx, job_id=job.id, attempt=job.attempt_count, problem=problem)
                return False
            if isinstance(locked, v2_versions.Moved):
                fail_job(tx, job_id=job.id, attempt=job.attempt_count, problem=FILES_REPLACED)
                return False
            version = locked.row
            if version is None:
                return False
            if version.kept_at is None or copied:
                v2_versions.record_file(tx, version_id=version_id, file_format=kind, file=file)
                completed = complete_job(
                    tx, job_id=job.id, attempt=job.attempt_count, version_id=version_id
                )
                return completed is not None
        if copies is None:
            raise ValueError(f"version {version_id} is kept and its {kind} needs the pinned copy")
        result = _copy_pinned(store, copies, version, file, job=job)
        if isinstance(result, v2_versions.Withdrawal):
            with store.transaction() as tx:
                if fence_job(tx, job_id=job.id, attempt=job.attempt_count) is None:
                    return False
                problem = _withdrawal_problem(tx, result, version_id=version_id)
                fail_job(tx, job_id=job.id, attempt=job.attempt_count, problem=problem)
            return False
        copied = result


def _copy_pinned(
    store: DatasetStore, copies: NamedCopies, version: Version, file: RecordedFile, *, job: Job
) -> bool | v2_versions.Withdrawal:
    """Register the name before copying, so that takedown can tombstone it. Returns True when the
    pinned copy exists, False when the caller must recheck the job and version, or the withdrawal
    that stopped it.

    Raises:
        ObjectNameTaken: the name is taken and nothing is withdrawn.
    """
    inputs = sorted(set(version.inputs.values()))
    with store.transaction() as tx:
        grant = write_grants.register(
            tx, version.version_id, "pinned", [file.object_name], inputs=inputs
        )
    if isinstance(grant, v2_versions.Withdrawal):
        return grant
    try:
        with store.transaction() as tx:
            if not v2_versions.lock_pinned_copy(
                tx, version, job_id=job.id, attempt=job.attempt_count
            ):
                return False
            copies.copy(file.object_name, grant=grant, size=file.bytes, sha256=file.sha256)
    except ObjectNameTaken:
        withdrawal = fenced_withdrawal(store, version.version_id, inputs=inputs)
        if withdrawal is None:
            raise
        return withdrawal
    return True


__all__ = [
    "BUNDLE_FILE",
    "DEFINITION_MEMBER",
    "MEDIA_TYPES",
    "PUBLIC_V2_PATH",
    "REQUEST_MEMBER",
    "XLSX_FILE",
    "XLSX_MAX_ROWS",
    "BundleInputs",
    "FileRefused",
    "StoredFiles",
    "WorkbookRows",
    "csv_table_schema",
    "parquet_rows",
    "record_later_file",
    "reproducing_request",
    "too_many_bytes",
    "too_many_rows",
    "workbook_chunks",
    "write_bundle",
    "write_later_file",
    "write_xlsx",
    "xlsx_refused",
    "xlsx_rows",
]
