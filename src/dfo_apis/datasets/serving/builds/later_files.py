"""The files the worker prepares after publication: a version's xlsx and its bundle.

The publication transaction leaves one `pending` file job per file (`jobs.insert_file_jobs`).
The worker claims it as it claims a build, renders the file from the stored files of the
version and writes it create-only under `{cv}/{job_id}.{attempt}/` (`files.attempt_prefix`),
so no attempt overwrites another's bytes. `record_later_file` then adds it to the version's
`files` and marks the job done in one transaction, fenced on the job's attempt, so a lapsed
attempt that finishes late records nothing and its object is an orphan. The same transaction
takes the version row only while it records the canonical Parquet the job read
(`v2_versions.lock_built`): a build that rewrote the row since fails the job with
`jobs.FILES_REPLACED`, and the build's own file job writes the file from the new CSV.

A withdrawn version does not get a file. `write_later_file` reads the withdrawal before it creates the
object, and `record_later_file` reads it under the version's row lock
(`v2_versions.lock_version`), the lock takedown keeps while it writes the withdrawal and fails
the version's live file jobs. When the withdrawal commits first, the record finds the job failed
or the withdrawal, and records nothing; takedown deletes the object it finds under `{cv}/`.
When the record commits first, takedown finds the recorded file there and deletes it.

The xlsx has the CSV's columns: the canonical Parquet's, read typed, then the CSV's
enrichment columns, the labels, codes and party kinds the build read and froze
(`enriched_table`). Every text the workbook receives, each header and each cell's text, loses
the characters a workbook cannot contain (openpyxl's `ILLEGAL_CHARACTERS_RE`: the control
characters but tab, line feed and carriage return), as the file contract asks
(`workbook_chunks`). The writer is v1's (`formats.write_excel`), which then sanitises formula
triggers and fixes the workbook's timestamps, and so does not find a character to refuse. A version of
more than `XLSX_MAX_ROWS` rows has no xlsx: the job fails with `422 too_many_rows` before any
render.

The bundle is a zip of the CSV under `data/`, the documents v1's pure renderers write from
plain arguments (`bundle.assemble_bundle`: `README.md`, `SOURCES.md`, `CITATION.cff`,
`datapackage.json` and `data/codes.csv`, every code the rows use with its label), the
definition (`definition.json`) and the request that reproduces the version (`request.json`).
Its inputs are the version's facts, its stored definition and the canonical Parquet. A role
code's label is the one the CSV records. Every other code's label, and every role code's kind,
comes from a graph read (`BundleInputs.lookup`). Every member has a fixed timestamp and the
bundle's `prepared_at` is the version's `built_at`, so the same inputs give the same bytes.

A version kept before its file is recorded gets the file in the pinned bucket too:
`record_later_file` copies it there before the transaction that records it, and when the
version became kept between that copy check and the transaction, copies it and tries again. A
keep that runs later copies every file `files` records (`keeping.keep`).
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import zipfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import BinaryIO

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
from dfo_frame_grammar.grammar import ComposedUnit, UnitRequest
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE

from dfo_apis.datasets.render.reshape import ZIP_FIXED_DATE_TIME
from dfo_apis.datasets.serving.builds.facts import role_columns
from dfo_apis.datasets.serving.builds.files import attempt_prefix
from dfo_apis.datasets.serving.builds.publication import job_withdrawal_problem
from dfo_apis.datasets.serving.operations.jobs import (
    FILES_REPLACED,
    FileKind,
    Job,
    complete_job,
    fail_job,
    fence_job,
)
from dfo_apis.stores.artifacts.named import NamedCopies, NamedObjects
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.store import DatasetStore
from dfo_apis.stores.database.v2_versions import RecordedFile, Version
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_data_tools.materialise.download.bundle import (
    ArtifactEntry,
    BundleContext,
    BundleLinks,
    Licence,
    MemberProvenance,
    ReproducingCall,
    SourceProvenance,
    assemble_bundle,
)
from dfo_data_tools.materialise.download.bundle_columns import (
    TableScan,
    bundle_codes,
    column_docs,
    summary_line,
)
from dfo_data_tools.materialise.download.bundle_naming import sources_slug
from dfo_data_tools.materialise.output.formats import (
    EXCEL_MAX_ROWS,
    ArrowRows,
    ExcelLimitError,
    Rendering,
    WrittenArtifact,
    iter_rows,
    read_canonical_frame,
    table_schema_for,
    write_excel,
)
from dfo_data_tools.materialise.output.unit_cells import unit_cell_text
from dfo_data_tools.materialise.vocabulary.cell_safety import FORMULA_TRIGGERS

XLSX_FILE = "data.xlsx"
BUNDLE_FILE = "bundle.zip"

MEDIA_TYPES: Mapping[FileKind, str] = {
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "bundle": "application/zip",
}

# Data rows an xlsx has room for: Excel's sheet limit less the header row.
XLSX_MAX_ROWS = EXCEL_MAX_ROWS - 1

# Where the public site serves `/v2`: the website's gateway answers `/v2/*` at its root, so the
# bundle's links are `{site}/v2/...`.
PUBLIC_V2_PATH = "/v2"

DEFINITION_MEMBER = "definition.json"
REQUEST_MEMBER = "request.json"

_LABEL_SUFFIX = "_label"
_PLAIN = Rendering()

# The rows one `write_excel` chunk contains, so `workbook_chunks` builds Python rows a chunk at a
# time.
_WORKBOOK_CHUNK_ROWS = 8_192

type Lookup = Callable[[Sequence[str]], Mapping[str, Mapping[str, str]]]


class FileRefused(Exception):
    """The version cannot have the file. `problem` is the body the file job fails with."""

    def __init__(self, problem: Mapping[str, object]) -> None:
        super().__init__(str(problem.get("detail")))
        self.problem = problem


def too_many_rows(rows: int) -> Mapping[str, object]:
    """The problem of an xlsx refused for its `rows`."""
    return {
        "status": 422,
        "code": "too_many_rows",
        "action": "fix",
        "detail": f"The version has {rows} rows and an xlsx sheet holds at most "
        f"{XLSX_MAX_ROWS}. Download the CSV or the Parquet file.",
    }


def xlsx_refused(refused: ExcelLimitError) -> Mapping[str, object]:
    """The problem of an xlsx the writer refused for a column or cell past Excel's limits:
    v1's code for it, `excel_limit`, with its detail."""
    return {
        "status": 422,
        "code": refused.code,
        "action": "fix",
        "detail": f"The version has no xlsx: {refused}.",
    }


@dataclass(frozen=True)
class BundleInputs:
    """What a bundle reads beside the version's files: its stored definition, the public
    site origin its links start with, and the graph label read (`EnrichmentLookup.lookup`
    with the run's deadline) for codes the CSV does not label."""

    definition: StoredDefinition
    site_url: str
    lookup: Lookup


def _unsanitised(cell: str | None) -> str | None:
    """`cell` as it was before the CSV writer escaped it (`formats.sanitize_csv_cell` adds one
    apostrophe to a cell that, after its leading apostrophes, starts with a formula trigger)."""
    if cell and cell.startswith("'") and cell.lstrip("'").startswith(FORMULA_TRIGGERS):
        return cell[1:]
    return cell


def enriched_table(parquet: bytes, csv_bytes: bytes) -> ArrowRows:
    """The rows of the version's CSV with typed cells: the canonical Parquet's columns as
    stored, then the CSV's enrichment columns as the build wrote them, read back as text.

    Raises:
        ValueError: The CSV does not start with the Parquet's columns or has other rows.
    """
    frame = read_canonical_frame(parquet)
    header_line = csv_bytes.split(b"\n", 1)[0].decode("utf-8")
    header = next(csv.reader([header_line]))
    columns = list(frame.columns)
    if header[: len(columns)] != columns:
        raise ValueError("the CSV does not start with the canonical Parquet's columns")
    enrichment = header[len(columns) :]
    table = frame.table
    if enrichment:
        read = pacsv.read_csv(
            io.BytesIO(csv_bytes),
            parse_options=pacsv.ParseOptions(newlines_in_values=True),
            convert_options=pacsv.ConvertOptions(
                include_columns=enrichment,
                column_types=dict.fromkeys(enrichment, pa.string()),
                null_values=[""],
                strings_can_be_null=True,
            ),
        )
        if read.num_rows != table.num_rows:
            raise ValueError(
                f"the CSV has {read.num_rows} rows and the canonical Parquet {table.num_rows}"
            )
        for name in enrichment:
            cells = [_unsanitised(cell) for cell in read.column(name).to_pylist()]
            table = table.append_column(name, pa.array(cells, type=pa.string()))
    return ArrowRows(columns=(*columns, *enrichment), table=table)


def parquet_rows(parquet: bytes) -> int:
    """The rows of a canonical Parquet file, read from its footer."""
    return pq.ParquetFile(io.BytesIO(parquet)).metadata.num_rows


def write_xlsx(parquet: bytes, csv_bytes: bytes, *, sink: BinaryIO) -> WrittenArtifact:
    """Write the xlsx of the version whose stored files are `parquet` and `csv_bytes`, every
    text stripped of the characters a workbook cannot contain (`workbook_chunks`). The caller
    checks the rows first (`parquet_rows`, `XLSX_MAX_ROWS`)."""
    return write_excel(
        workbook_chunks(enriched_table(parquet, csv_bytes)), rendering=_PLAIN, sink=sink
    )


@dataclass(frozen=True)
class WorkbookRows:
    """A `write_excel` chunk: `rows` as the workbook receives them, under the headers
    `columns`."""

    columns: tuple[str, ...]
    rows: tuple[tuple[object, ...], ...]


def workbook_chunks(rows: ArrowRows) -> Iterator[WorkbookRows]:
    """`rows` as `write_excel` chunks of `_WORKBOOK_CHUNK_ROWS` rows, with every character
    openpyxl's `ILLEGAL_CHARACTERS_RE` matches removed from every text the workbook receives,
    so the writer has none to refuse: each header, each cell of a string column, stripped in
    Arrow, and the text of each cell of any other column (`_workbook_cell`), such as a `unit`
    ref. A table with no rows gives one empty chunk, which names the headers."""
    columns = tuple(_without_illegal(column) for column in rows.columns)
    table = rows.table
    stripped: set[str] = set()
    for index, field in enumerate(table.schema):
        if pa.types.is_string(field.type) or pa.types.is_large_string(field.type):
            cleaned = pc.replace_substring_regex(
                table.column(index), pattern=ILLEGAL_CHARACTERS_RE.pattern, replacement=""
            )
            assert isinstance(cleaned, pa.ChunkedArray)
            table = table.set_column(index, field, cleaned)
            stripped.add(field.name)
    others = [index for index, column in enumerate(rows.columns) if column not in stripped]
    chunk: list[tuple[object, ...]] = []
    for row in iter_rows(ArrowRows(columns=rows.columns, table=table)):
        if others:
            cells = list(row)
            for index in others:
                cells[index] = _workbook_cell(cells[index])
            row = tuple(cells)
        chunk.append(row)
        if len(chunk) == _WORKBOOK_CHUNK_ROWS:
            yield WorkbookRows(columns=columns, rows=tuple(chunk))
            chunk = []
    if chunk or not table.num_rows:
        yield WorkbookRows(columns=columns, rows=tuple(chunk))


def _workbook_cell(cell: object) -> object:
    """`cell` as the workbook receives it: a number, a boolean or `None` as it is, and any
    other cell as the text `write_excel` gives it, a converted or composed unit's JCS
    (`unit_cell_text`) or `str`, stripped (`_without_illegal`)."""
    if cell is None or isinstance(cell, (bool, int, float)):
        return cell
    if isinstance(cell, (UnitRequest, ComposedUnit)):
        return _without_illegal(unit_cell_text(cell))
    return _without_illegal(str(cell))


def _without_illegal(text: str) -> str:
    return ILLEGAL_CHARACTERS_RE.sub("", text)


def _sources(facts: Mapping[str, object]) -> tuple[SourceProvenance, ...]:
    """Each source the version's facts cite, with its licence and page."""
    cited = facts.get("citation")
    sources: list[SourceProvenance] = []
    for entry in cited if isinstance(cited, list) else ():
        if not isinstance(entry, Mapping) or not isinstance(entry.get("source"), str):
            continue
        licence = entry.get("licence")
        url = entry.get("url")
        sources.append(
            SourceProvenance(
                ref=None,
                name=entry["source"],
                url=url if isinstance(url, str) else None,
                licence=Licence(label=licence if isinstance(licence, str) else None),
            )
        )
    return tuple(sources)


def _role_labels(table: ArrowRows, roles: Sequence[str]) -> dict[str, str]:
    """Each role cell's label as the CSV records it, in `<role>_label`."""
    labels: dict[str, str] = {}
    for role in roles:
        label_column = role + _LABEL_SUFFIX
        if label_column not in table.columns:
            continue
        pairs = table.table.select([role, label_column]).group_by([role, label_column])
        for row in pairs.aggregate([]).to_pylist():
            code, label = row[role], row[label_column]
            if isinstance(code, str) and isinstance(label, str) and label:
                labels.setdefault(code, label)
    return labels


def reproducing_request(version: Version) -> dict[str, object]:
    """The request that serves `version` again: a version request that rebuilds it."""
    return {
        "method": "POST",
        "href": f"/v2/datasets/{version.dataset_id}/versions?rebuild={version.version_id}",
        "body": {},
    }


class _Hashing:
    """A write-only stream that passes every write on to `sink` and counts and hashes it."""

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
        """Leaves `sink` open: its owner closes it, which stores the object."""

    @property
    def digest(self) -> str:
        return "sha256:" + self._hash.hexdigest()


def _member(zf: zipfile.ZipFile, path: str, data: bytes) -> None:
    zf.writestr(zipfile.ZipInfo(path, date_time=ZIP_FIXED_DATE_TIME), data)


def write_bundle(
    version: Version,
    *,
    parquet: bytes,
    csv_bytes: bytes,
    inputs: BundleInputs,
    sink: BinaryIO,
) -> WrittenArtifact:
    """Write the bundle of `version`, whose stored files are `parquet` and `csv_bytes`, as the
    module docstring describes."""
    frame = read_canonical_frame(parquet)
    roles = role_columns(frame.columns)
    scan = TableScan(role_columns=roles)
    for _ in scan.observe((frame,)):
        pass
    table = enriched_table(parquet, csv_bytes)
    csv_labels = _role_labels(table, roles)

    def labelled(refs: Sequence[str]) -> Mapping[str, Mapping[str, str]]:
        read = inputs.lookup(refs)
        return {
            ref: {**read.get(ref, {}), **({"label": csv_labels[ref]} if ref in csv_labels else {})}
            for ref in refs
        }

    codes = bundle_codes((scan,), known_labels={}, lookup=labelled).entries
    sources = _sources(version.facts)
    slug = sources_slug([source.name for source in sources])
    sentence = version.facts.get("sentence")
    title = sentence if isinstance(sentence, str) and sentence else version.dataset_id
    csv_file = version.files["csv"]
    member = MemberProvenance(
        spec_id=version.dataset_id,
        title=title,
        artifact=ArtifactEntry(
            path=f"data/{slug}.csv",
            bytes=csv_file.bytes,
            digest="sha256:" + csv_file.sha256,
            media_type="text/csv",
            table_schema=table_schema_for(table, rendering=_PLAIN),
        ),
        sources=sources,
        columns=column_docs(scan, code_system_names={}),
    )
    site = inputs.site_url.rstrip("/")
    request = reproducing_request(version)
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
            summary=summary_line((scan,), codes=codes),
            slug=slug,
            version=version.version_id,
            prepared_at=version.built_at,
            site_url=site,
            links=BundleLinks(
                version=f"{site}{PUBLIC_V2_PATH}/datasets/{version.dataset_id}/versions/"
                f"{version.version_id}",
                latest=f"{site}{PUBLIC_V2_PATH}/datasets/{version.dataset_id}/versions",
            ),
        ),
        codes=codes,
    )
    hashing = _Hashing(sink)
    with zipfile.ZipFile(hashing, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        _member(zf, member.artifact.path, csv_bytes)
        for path, body in sorted(documents.items()):
            _member(zf, path, body)
        _member(zf, DEFINITION_MEMBER, inputs.definition.identity_bytes)
        _member(zf, REQUEST_MEMBER, (json.dumps(request, indent=2, sort_keys=True) + "\n").encode())
    return WrittenArtifact(
        media_type=MEDIA_TYPES["bundle"], digest=hashing.digest, size_bytes=hashing.size
    )


def write_later_file(
    kind: FileKind,
    version: Version,
    *,
    store: DatasetStore,
    job: Job,
    parquet: bytes,
    csv_bytes: bytes,
    objects: NamedObjects,
    inputs: BundleInputs | None,
) -> RecordedFile:
    """Write `version`'s `kind` file create-only under the attempt's prefix and return its
    object name, size and SHA-256. A bundle needs `inputs`.

    Raises:
        FileRefused: A withdrawn version, read from `store` before the object is created, with
            the `410` its jobs fail with (`publication.job_withdrawal_problem`).
        FileRefused: An xlsx of more than `XLSX_MAX_ROWS` rows, refused from the Parquet
            footer before any object is created, or one the writer refuses for a column or
            cell past Excel's limits (`xlsx_refused`), which stores no object.
    """
    with store.transaction() as tx:
        withdrawal = v2_versions.get_withdrawal(tx, version.version_id)
        if withdrawal is not None:
            raise FileRefused(job_withdrawal_problem(tx, withdrawal, subject=version.version_id))
    prefix = attempt_prefix(version_id=version.version_id, job_id=job.id, attempt=job.attempt_count)
    if kind == "xlsx":
        rows = parquet_rows(parquet)
        if rows > XLSX_MAX_ROWS:
            raise FileRefused(too_many_rows(rows))
        name = prefix + XLSX_FILE
        try:
            with objects.create(name, content_type=MEDIA_TYPES["xlsx"]) as sink:
                written = write_xlsx(parquet, csv_bytes, sink=sink)  # ty: ignore[invalid-argument-type]
        except ExcelLimitError as refused:
            raise FileRefused(xlsx_refused(refused)) from refused
    else:
        if inputs is None:
            raise ValueError("a bundle needs its BundleInputs")
        name = prefix + BUNDLE_FILE
        with objects.create(name, content_type=MEDIA_TYPES["bundle"]) as sink:
            written = write_bundle(
                version,
                parquet=parquet,
                csv_bytes=csv_bytes,
                inputs=inputs,
                sink=sink,  # ty: ignore[invalid-argument-type]
            )
    return RecordedFile(
        object_name=name, bytes=written.size_bytes, sha256=written.digest.removeprefix("sha256:")
    )


def record_later_file(
    store: DatasetStore,
    copies: NamedCopies | None,
    *,
    job: Job,
    kind: FileKind,
    file: RecordedFile,
    token: str | None,
) -> bool:
    """Record `file`, written from the version row whose `build_token` was `token`, as the
    `kind` file of the version `job` prepares and mark the job done, in one transaction fenced
    on the job's attempt, as the module docstring describes. Return whether this attempt
    recorded it: `False` when another attempt owns the job, the job left `running`, or the
    version row is gone, when the version is withdrawn, which fails the job with its `410`,
    and when a build rewrote the row since, which fails the job with `jobs.FILES_REPLACED`. A version that already records a `kind` file keeps it, and the job is
    done. The transaction locks the version row before the job row, the order takedown takes
    them in.

    Raises:
        ValueError: The version is kept and no `copies` were given.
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
        copies.copy(file.object_name, size=file.bytes, sha256=file.sha256)
        copied = True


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
    "WorkbookRows",
    "enriched_table",
    "parquet_rows",
    "record_later_file",
    "reproducing_request",
    "too_many_rows",
    "workbook_chunks",
    "write_bundle",
    "write_later_file",
    "write_xlsx",
    "xlsx_refused",
]
