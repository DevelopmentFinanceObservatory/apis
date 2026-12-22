"""The files a v2 build writes: the canonical Parquet, the CSV of the same rows and the
codebook a bundle reads.

Each attempt writes under `{cv}/{job_id}.{attempt}/`, create-only (`NamedObjects.create`), the
names `attempt_names` gives, which the build registers first (`write_grants.register`), so
no attempt overwrites another's bytes and a losing attempt's objects are orphans the working
bucket's lifecycle rule removes. The canonical Parquet is the frame as v1 stores its canonical
frame (`formats.write_canonical_frame`): one column per axis, node ids and codes, no label
column, in row groups of at most `PARQUET_ROW_GROUP_ROWS` rows, so a JSON page of route 11
decodes at most two small groups. The canonical Parquet is the frame grammar's, so its
`stat_var` cells keep the `dcid:` prefix, and a derived build reads it back as its input's
frame. The CSV has the same columns in the same order (`formats.write_csv`), with each
`stat_var` cell the bare dcid (`served_ids`) and a unit cell as its text with any `stat_var`
in it bare (`served_unit_text`), then `stat_var_label`, the variable's graph name, and the
enrichment columns of every role in column order (`enriched_chunks`): `<role>_label`,
`<role>_code`, `<role>_code_system` (`CODE_SYSTEMS`), for a role on a flow axis
`<role>_party_kind`, and the
columns v1's default enrichment (`default_enrichment.enrichment_columns`) gives the role's
graph property (`graph_role`), such as `<role>_type`, `<role>_party_class` and
`<role>_party_whole`, with v1's cells. Every file's
size and SHA-256 come from the bytes written.

The codebook (`codebook`, `codes.json`) is internal: no route serves it. It has every code the
rows use with its label and kind, from the same graph read that fills the CSV's enrichment
columns (`bundle_columns.bundle_codes`), and the scan of the frame the bundle documents its
columns and coverage from (`TableScan.record`), so a bundle reads no graph and no Parquet rows
and its bytes are a function of the version's row and its recorded files.

A version `admin migrate-pins` keeps from a frame v1 pinned has the Parquet and the CSV,
written by the same writers from the pinned rows under `{cv}/kept/{sha}/`, named by each
file's content hash (`kept_prefix`, `encode_version_files`), staged in the working bucket and
copied to the pinned bucket. It reads no graph and no code index, so its CSV's
enrichment columns are empty, and it has no codebook, so it has no bundle until a build
completes its row.
"""

from __future__ import annotations

import hashlib
import io
import itertools
import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, cast

import pyarrow as pa
import pyarrow.compute as pc
from dfo_frame_grammar import UNIT_COLUMN, VALUE_COLUMN, Frame
from dfo_frame_grammar.grammar import STAT_VAR_REF_PREFIX, UnitCell

from dfo_analysis_engine.vocabulary.place_type import FLOW_ROLE_COLUMNS, TYPED_ROLES
from dfo_apis.datasets.frames.default_enrichment import enrichment_columns
from dfo_apis.stores.artifacts.named import NamedObjects
from dfo_apis.stores.database.v2_versions import FileFormat, RecordedFile
from dfo_apis.stores.database.write_grants import WriteGrant
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.materialise.download.bundle import CodeEntry
from dfo_data_tools.materialise.download.bundle_columns import TableScan, bundle_codes
from dfo_data_tools.materialise.frames.statistics import FIXED_COLUMNS
from dfo_data_tools.materialise.output.formats import (
    CANONICAL_FRAME_MEDIA_TYPE,
    Rendering,
    Sink,
    WrittenArtifact,
    write_canonical_frame,
    write_csv,
)
from dfo_data_tools.materialise.output.pivot import parse_column_tokens
from dfo_data_tools.materialise.output.reshape import (
    SUPPORTED_ENRICHMENTS,
    Table,
    fill_lookup_columns,
)
from dfo_data_tools.materialise.output.unit_cells import unit_cell_text
from dfo_data_tools.materialise.reads.enrichment import PARTY_KIND_FIELD, is_party_role
from dfo_data_tools.materialise.vocabulary.progress import RowProgress
from dfo_data_tools.platform.vocabulary.roles import role_key_axis

PARQUET_FILE = "canonical.parquet"
PARQUET_ROW_GROUP_ROWS = 10_000
"""Rows in each row group of a v2 build's canonical Parquet but the last."""
CSV_FILE = "data.csv"
CODES_FILE = "codes.json"
ENRICHMENT_SLICE_ROWS = 8_000
"""Rows of a chunk the CSV's enrichment builds as Python objects at once."""
KEPT_DIRECTORY = "kept"
"""The directory under a version's `cv_` that holds the files `admin migrate-pins` writes."""


LABEL_FIELD = "label"
CODE_FIELD = "code"
CODE_SYSTEM_FIELD = "code_system"
TYPE_FIELD = "type"
STAT_VAR_COLUMN = "stat_var"

type CodeSystem = Literal["iso3166-1-alpha3", "oecd-dac", "iati"]

ISO3_SYSTEM: CodeSystem = "iso3166-1-alpha3"
CODE_SYSTEMS: Mapping[str, CodeSystem] = {"iatiTransactionType": "iati"}
"""The publisher of each code index system whose codes the OECD DAC does not publish, by the
code row's `code_system`. Every other code index system is a DAC list (CRS purposes, flow
types, aid types, donor and recipient codes), so its codes are `oecd-dac`."""


@dataclass(frozen=True)
class CsvEnrichment:
    """What the CSV's enrichment columns read: the graph fields of each node the frame names
    (`facts.read_entity_fields`) and the code index, whose code rows give a code's
    publisher code and whose party rows give a party's kind. With no code index a code is a
    node's ISO3 code alone and no party has a kind."""

    fields: Mapping[str, Mapping[str, str]]
    code_index: CodeIndex | None


NO_ENRICHMENT = CsvEnrichment(fields={}, code_index=None)
"""The enrichment of a CSV written with no graph read and no code index: every enrichment cell
is empty but a node's ISO3 code, which no field gives either."""


def standard_code(ref: str, enrichment: CsvEnrichment) -> tuple[str, CodeSystem] | None:
    """The standard code of the node `ref` with the system it belongs to: the publisher's
    code of a code the code index lists, such as a DAC purpose code, with its publisher
    (`CODE_SYSTEMS`), else the node's ISO3 code (`iso3166-1-alpha3`), else `None`."""
    row = None if enrichment.code_index is None else enrichment.code_index.code_by_dcid(ref)
    if row is not None and row.code:
        return row.code, CODE_SYSTEMS.get(row.code_system, "oecd-dac")
    iso3 = enrichment.fields.get(ref, {}).get("iso3")
    return None if not iso3 else (iso3, ISO3_SYSTEM)


_PREFIXED_STAT_VAR = f'"stat_var":"{STAT_VAR_REF_PREFIX}'


def served_unit_text(cell: UnitCell | None) -> str | None:
    """The text a served file and a JSON row give a `unit` cell: a unit ref as it is, and a
    converted or composed unit as its JCS (`unit_cell_text`), with the `stat_var` of a composed
    unit's side the bare dcid. The JCS has no whitespace and escapes every quote inside a string,
    so `"stat_var":"dcid:` occurs only where a `stat_var` member starts."""
    if cell is None:
        return None
    if isinstance(cell, str):
        return cell
    return unit_cell_text(cell).replace(_PREFIXED_STAT_VAR, '"stat_var":"')


def served_ids(table: pa.Table) -> pa.Table:
    """`table` with each `stat_var` cell the bare dcid, as served files and responses state
    a variable. The canonical frame, which the `cv_` hashes, keeps the `dcid:` prefix. A unit
    cell's own `stat_var` is stripped where the cell becomes text (`served_unit_text`)."""
    if STAT_VAR_COLUMN not in table.column_names:
        return table
    index = table.column_names.index(STAT_VAR_COLUMN)
    column = table.column(index)
    if pa.types.is_dictionary(column.type):
        column = column.cast(pa.string())
    stripped = pc.replace_substring_regex(
        column, pattern=f"^{STAT_VAR_REF_PREFIX}", replacement="", max_replacements=1
    )
    assert isinstance(stripped, pa.ChunkedArray)
    return table.set_column(index, STAT_VAR_COLUMN, stripped)


def enrichment_requests(roles: Sequence[str]) -> list[tuple[str, str]]:
    """The `(column, field)` enrichment columns of a frame with `roles`: first the `stat_var`
    label, then each role's columns, grouped by role in column order. A role's columns are its
    label, its standard code and that code's system, its party kind on a flow axis. Then come
    the columns v1's default enrichment gives the role's graph property (`graph_role`), as a v1
    mint's `options.enrichment: "default"` parses them (`enrichment_columns`,
    `parse_column_tokens`). Those are the place type of a typed role and the party kind, class and whole
    of a flow party role. A `recipient` column gets the columns of `financingRecipient`."""
    requests: list[tuple[str, str]] = [(STAT_VAR_COLUMN, LABEL_FIELD)]
    for role in roles:
        requests += [(role, LABEL_FIELD), (role, CODE_FIELD), (role, CODE_SYSTEM_FIELD)]
        if is_party_role(role):
            requests.append((role, PARTY_KIND_FIELD))
        graph = graph_role(role)
        default = parse_column_tokens(
            enrichment_columns((graph,)),
            table_columns=(),
            entity_columns=(graph,),
            supported_fields=SUPPORTED_ENRICHMENTS,
        ).enrichments
        requests += [(role, field) for _, field in default if (role, field) not in requests]
    return requests


def graph_role(role: str) -> str:
    """The graph property v1's default enrichment keys `role` on: a typed role
    (`TYPED_ROLES`) as it is, a role on a flow axis (`role_key_axis`, such as `recipient`)
    as that axis's flow column (`FLOW_ROLE_COLUMNS`), any other role as it is."""
    if role in TYPED_ROLES or (axis := role_key_axis(role)) is None:
        return role
    return FLOW_ROLE_COLUMNS[axis]


def csv_column_types(columns: Sequence[str]) -> dict[str, str]:
    """The CSV type of every column of a frame with `columns` and of its enrichment columns
    (`enrichment_requests`), from the canonical frame schema: `value` a number, every other
    column text. A slice whose cells are all empty types its columns as every other slice does."""
    roles = [column for column in columns if column not in FIXED_COLUMNS]
    names = [*columns, *(f"{role}_{field}" for role, field in enrichment_requests(roles))]
    return {name: "number" if name == VALUE_COLUMN else "string" for name in names}


def enriched_chunks(chunks: Iterator[Frame], enrichment: CsvEnrichment) -> Iterator[Table]:
    """Each chunk in slices of at most `ENRICHMENT_SLICE_ROWS` rows, each `stat_var` cell the
    bare dcid (`served_ids`), with the `stat_var` label and the enrichment columns of every
    role appended (`enrichment_requests`): a role's label, its standard code and its system
    (`standard_code`), its place type as the graph reads it, and the party fields for the row's
    dataset and year (`fill_lookup_columns`), as a v1 mint fills them. A cell the reads do not
    give is empty, and so is the label of a variable whose only graph name is its own id. Only one slice's rows are Python objects at a time."""
    lookup: dict[str, dict[str, str]] = {}
    parties = {} if enrichment.code_index is None else enrichment.code_index.parties
    for chunk in chunks:
        roles = [column for column in chunk.columns if column not in FIXED_COLUMNS]
        requests = enrichment_requests(roles)
        for column in (STAT_VAR_COLUMN, *roles):
            for cell in chunk.table.column(column).unique().to_pylist():
                # The lookup is keyed as the served slice states each cell (`served_ids`).
                ref = (
                    cell.removeprefix(STAT_VAR_REF_PREFIX)
                    if column == STAT_VAR_COLUMN and isinstance(cell, str)
                    else cell
                )
                if isinstance(ref, str) and ref not in lookup:
                    read = enrichment.fields.get(ref, {})
                    cells = {}
                    label = read.get(LABEL_FIELD)
                    # The label read gives a node named only by its own id that id.
                    if label and not (column == STAT_VAR_COLUMN and label == ref):
                        cells[LABEL_FIELD] = label
                    if coded := standard_code(ref, enrichment):
                        cells[CODE_FIELD], cells[CODE_SYSTEM_FIELD] = coded
                    if place_type := read.get(TYPE_FIELD):
                        cells[TYPE_FIELD] = place_type
                    lookup[ref] = cells
        for start in range(0, chunk.table.num_rows or 1, ENRICHMENT_SLICE_ROWS):
            piece = Frame(
                columns=chunk.columns,
                table=served_ids(chunk.table.slice(start, ENRICHMENT_SLICE_ROWS)),
            )
            table, _ = fill_lookup_columns(piece, requests=requests, lookup=lookup, parties=parties)
            yield _served_units(table)


def _served_units(table: Table) -> Table:
    """`table` with each `unit` cell its served text (`served_unit_text`)."""
    if UNIT_COLUMN not in table.columns:
        return table
    index = table.columns.index(UNIT_COLUMN)
    return Table(
        columns=table.columns,
        rows=tuple(
            (*row[:index], served_unit_text(cast("UnitCell | None", row[index])), *row[index + 1 :])
            for row in table.rows
        ),
    )


@dataclass(frozen=True)
class Codebook:
    """A version's codebook: one entry per code the rows use, sorted by code, and the scan of
    its canonical frame (`TableScan`, over the role columns)."""

    codes: tuple[CodeEntry, ...]
    scan: TableScan


def codebook(frame_chunks: Iterator[Frame], fields: Mapping[str, Mapping[str, str]]) -> bytes:
    """The codebook of the frame `frame_chunks` yields, as `codes.json`'s bytes: each code
    labelled and kinded from `fields`, the graph fields the build read for the CSV
    (`facts.read_entity_fields`), as `bundle_codes` reads a lookup's, and the scan the bundle
    documents the frame from. A source code is labelled with itself."""
    scan: TableScan | None = None
    for chunk in frame_chunks:
        if scan is None:
            scan = TableScan(
                role_columns=[column for column in chunk.columns if column not in FIXED_COLUMNS]
            )
        for _ in scan.observe((chunk,)):
            pass
    if scan is None:
        scan = TableScan(role_columns=())
    codes = bundle_codes(
        (scan,), known_labels={}, lookup=lambda refs: {ref: fields.get(ref, {}) for ref in refs}
    )
    document = {
        "codes": [
            {"code": entry.code, "label": entry.label, "kind": entry.kind}
            for entry in codes.entries
        ],
        "scan": scan.record(),
    }
    return (json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n").encode()


def read_codebook(data: bytes) -> Codebook:
    """The codebook `codes.json`'s bytes `data` contain (`codebook`)."""
    document = json.loads(data)
    return Codebook(
        codes=tuple(CodeEntry(**entry) for entry in document["codes"]),
        scan=TableScan.from_record(document["scan"]),
    )


def attempt_prefix(*, version_id: str, job_id: str, attempt: int) -> str:
    """The object-name prefix every file of one build attempt shares."""
    return f"{version_id}/{job_id}.{attempt}/"


def attempt_names(*, version_id: str, job_id: str, attempt: int) -> tuple[str, ...]:
    """The object names `write_version_files` writes for one build attempt."""
    prefix = attempt_prefix(version_id=version_id, job_id=job_id, attempt=attempt)
    return tuple(prefix + name for name in (PARQUET_FILE, CSV_FILE, CODES_FILE))


def kept_prefix(version_id: str) -> str:
    """The object-name prefix of the files `admin migrate-pins` writes for a version; each file
    sits under a directory of its content hash below it
    (`pin_migration.recorded_kept_files`)."""
    return f"{version_id}/{KEPT_DIRECTORY}/"


def _write_parquet(frame_chunks: Iterator[Frame], sink: Sink) -> WrittenArtifact:
    return write_canonical_frame(frame_chunks, sink=sink, row_group_rows=PARQUET_ROW_GROUP_ROWS)


def _write_csv(
    frame_chunks: Iterator[Frame], enrichment: CsvEnrichment, sink: Sink
) -> WrittenArtifact:
    first = next(frame_chunks, None)
    if first is None:
        return write_csv((), rendering=Rendering(), sink=sink)
    return write_csv(
        enriched_chunks(itertools.chain([first], frame_chunks), enrichment),
        rendering=Rendering(column_types=csv_column_types(first.columns)),
        sink=sink,
    )


def encode_version_files(
    frame_chunks: Callable[[], Iterator[Frame]], *, enrichment: CsvEnrichment
) -> dict[FileFormat, bytes]:
    """The canonical Parquet and the CSV of the frame `frame_chunks` yields, in memory, as
    `write_version_files` writes them."""
    parquet, csv = io.BytesIO(), io.BytesIO()
    _write_parquet(frame_chunks(), parquet)
    _write_csv(frame_chunks(), enrichment, csv)
    return {"parquet": parquet.getvalue(), "csv": csv.getvalue()}


def recorded_file(object_name: str, data: bytes) -> RecordedFile:
    """The record of the object `object_name` containing `data`."""
    return RecordedFile(
        object_name=object_name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest()
    )


FILE_NAMES: Mapping[FileFormat, str] = {
    "parquet": PARQUET_FILE,
    "csv": CSV_FILE,
    "codes": CODES_FILE,
}
"""The file name of each file a build writes, under its prefix."""

MEDIA_TYPES: Mapping[FileFormat, str] = {
    "parquet": CANONICAL_FRAME_MEDIA_TYPE,
    "csv": "text/csv",
    "codes": "application/json",
}
"""The media type each file a build writes is stored with."""


def write_version_files(
    frame_chunks: Callable[[], Iterator[Frame]],
    *,
    version_id: str,
    job_id: str,
    attempt: int,
    objects: NamedObjects,
    grant: WriteGrant,
    enrichment: CsvEnrichment,
    progress: RowProgress | None = None,
) -> Mapping[FileFormat, RecordedFile]:
    """Write the canonical Parquet, the CSV with its enrichment columns (`enriched_chunks`)
    and the codebook (`codebook`) of the frame `frame_chunks` yields, under the attempt's
    prefix, through `grant`, which registered `attempt_names`, and return each file's object
    name, size and SHA-256. A cancelled `progress` stops the writes between files
    (`MaterialisationCancelled`)."""
    prefix = attempt_prefix(version_id=version_id, job_id=job_id, attempt=attempt)
    files: dict[FileFormat, RecordedFile] = {}
    name = prefix + PARQUET_FILE
    with objects.create(name, grant=grant, content_type=MEDIA_TYPES["parquet"]) as sink:
        written = _write_parquet(frame_chunks(), sink)
    files["parquet"] = _recorded(name, written)
    if progress is not None:
        progress.raise_if_cancelled()
    name = prefix + CSV_FILE
    with objects.create(name, grant=grant, content_type=MEDIA_TYPES["csv"]) as sink:
        written = _write_csv(frame_chunks(), enrichment, sink)
    files["csv"] = _recorded(name, written)
    if progress is not None:
        progress.raise_if_cancelled()
    data = codebook(frame_chunks(), enrichment.fields)
    name = prefix + CODES_FILE
    with objects.create(name, grant=grant, content_type=MEDIA_TYPES["codes"]) as sink:
        sink.write(data)
    files["codes"] = recorded_file(name, data)
    return files


def _recorded(object_name: str, written: WrittenArtifact) -> RecordedFile:
    return RecordedFile(
        object_name=object_name,
        bytes=written.size_bytes,
        sha256=written.digest.removeprefix("sha256:"),
    )


__all__ = [
    "CODES_FILE",
    "CODE_SYSTEMS",
    "CSV_FILE",
    "ENRICHMENT_SLICE_ROWS",
    "FILE_NAMES",
    "KEPT_DIRECTORY",
    "MEDIA_TYPES",
    "NO_ENRICHMENT",
    "PARQUET_FILE",
    "Codebook",
    "CsvEnrichment",
    "attempt_names",
    "attempt_prefix",
    "codebook",
    "csv_column_types",
    "encode_version_files",
    "enriched_chunks",
    "enrichment_requests",
    "graph_role",
    "kept_prefix",
    "read_codebook",
    "recorded_file",
    "served_ids",
    "standard_code",
    "write_version_files",
]
