"""The files a v2 build writes: the canonical Parquet and the CSV of the same rows.

Each attempt writes under `{cv}/{job_id}.{attempt}/`, create-only (`NamedObjects.create`), so
no attempt overwrites another's bytes and a losing attempt's objects are orphans the working
bucket's lifecycle rule removes. The canonical Parquet is the frame as v1 stores its canonical
frame (`formats.write_canonical_frame`): one column per axis, node ids and codes, no label
column, in row groups of at most `PARQUET_ROW_GROUP_ROWS` rows, so a JSON page of route 11
decodes at most two small groups. The CSV has the same columns in the same order (`formats.write_csv`), a unit cell as
its text, then the enrichment columns of every role in column order (`enriched_chunks`):
`<role>_label`, `<role>_code`, for a role on a flow axis `<role>_party_kind`, and the
columns v1's default enrichment (`default_enrichment.enrichment_columns`) gives the role's
graph property (`graph_role`), such as `<role>_type`, `<role>_party_class` and
`<role>_party_whole`, with v1's cells. Each file's
size and SHA-256 come from the bytes written.

A version `admin migrate-pins` keeps from a frame v1 pinned has the same two files, written by
the same writers from the pinned rows under `{cv}/kept/` (`kept_prefix`, `encode_version_files`)
in the pinned bucket. It reads no graph and no code index, so its CSV's enrichment columns are
empty, as a build's are after a failed label read.
"""

from __future__ import annotations

import hashlib
import io
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass

from dfo_frame_grammar import Frame

from dfo_analysis_engine.vocabulary.place_type import FLOW_ROLE_COLUMNS, TYPED_ROLES
from dfo_apis.datasets.frames.default_enrichment import enrichment_columns
from dfo_apis.stores.artifacts.named import NamedObjects
from dfo_apis.stores.database.v2_versions import FileFormat, RecordedFile
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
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
from dfo_data_tools.materialise.reads.enrichment import PARTY_KIND_FIELD, is_party_role
from dfo_data_tools.materialise.vocabulary.progress import RowProgress
from dfo_data_tools.platform.vocabulary.roles import role_key_axis

PARQUET_FILE = "canonical.parquet"
PARQUET_ROW_GROUP_ROWS = 10_000
"""Rows in each row group of a v2 build's canonical Parquet but the last."""
CSV_FILE = "data.csv"
KEPT_DIRECTORY = "kept"
"""The directory under a version's `cv_` that holds the files `admin migrate-pins` writes."""


LABEL_FIELD = "label"
CODE_FIELD = "code"
TYPE_FIELD = "type"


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


def standard_code(ref: str, enrichment: CsvEnrichment) -> str | None:
    """The standard code of the node `ref`: the publisher's code of a code the code index
    lists, such as a DAC purpose code, else the node's ISO3 code, else `None`."""
    row = None if enrichment.code_index is None else enrichment.code_index.code_by_dcid(ref)
    if row is not None and row.code:
        return row.code
    return enrichment.fields.get(ref, {}).get("iso3")


def enrichment_requests(roles: Sequence[str]) -> list[tuple[str, str]]:
    """The `(role, field)` enrichment columns of a frame with `roles`, grouped by role in
    column order: its label, its standard code, its party kind on a flow axis, then the
    columns v1's default enrichment gives the role's graph property (`graph_role`), as a v1
    mint's `options.enrichment: "default"` parses them (`enrichment_columns`,
    `parse_column_tokens`): the place type of a typed role and the party kind, class and whole
    of a flow party role. A `recipient` column gets the columns of `financingRecipient`."""
    requests: list[tuple[str, str]] = []
    for role in roles:
        requests += [(role, LABEL_FIELD), (role, CODE_FIELD)]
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


def enriched_chunks(chunks: Iterator[Frame], enrichment: CsvEnrichment) -> Iterator[Table]:
    """Each chunk with the enrichment columns of every role appended (`enrichment_requests`):
    its label, its standard code (`standard_code`), its place type as the graph reads it, and
    the party fields for the row's dataset and year (`fill_lookup_columns`), as a v1 mint
    fills them. A cell the reads do not give is empty."""
    lookup: dict[str, dict[str, str]] = {}
    for chunk in chunks:
        roles = [column for column in chunk.columns if column not in FIXED_COLUMNS]
        requests = enrichment_requests(roles)
        for role in roles:
            for ref in chunk.table.column(role).unique().to_pylist():
                if isinstance(ref, str) and ref not in lookup:
                    read = enrichment.fields.get(ref, {})
                    cells = {}
                    if label := read.get(LABEL_FIELD):
                        cells[LABEL_FIELD] = label
                    if code := standard_code(ref, enrichment):
                        cells[CODE_FIELD] = code
                    if place_type := read.get(TYPE_FIELD):
                        cells[TYPE_FIELD] = place_type
                    lookup[ref] = cells
        table, _ = fill_lookup_columns(
            chunk,
            requests=requests,
            lookup=lookup,
            parties={} if enrichment.code_index is None else enrichment.code_index.parties,
        )
        yield table


def attempt_prefix(*, version_id: str, job_id: str, attempt: int) -> str:
    """The object-name prefix every file of one build attempt shares."""
    return f"{version_id}/{job_id}.{attempt}/"


def kept_prefix(version_id: str) -> str:
    """The object-name prefix of the files `admin migrate-pins` writes for a version."""
    return f"{version_id}/{KEPT_DIRECTORY}/"


def _write_parquet(frame_chunks: Iterator[Frame], sink: Sink) -> WrittenArtifact:
    return write_canonical_frame(frame_chunks, sink=sink, row_group_rows=PARQUET_ROW_GROUP_ROWS)


def _write_csv(
    frame_chunks: Iterator[Frame], enrichment: CsvEnrichment, sink: Sink
) -> WrittenArtifact:
    return write_csv(enriched_chunks(frame_chunks, enrichment), rendering=Rendering(), sink=sink)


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


FILE_NAMES: Mapping[FileFormat, str] = {"parquet": PARQUET_FILE, "csv": CSV_FILE}
"""The file name of each file a build writes, under its prefix."""

MEDIA_TYPES: Mapping[FileFormat, str] = {
    "parquet": CANONICAL_FRAME_MEDIA_TYPE,
    "csv": "text/csv",
}
"""The media type each file a build writes is stored with."""


def write_version_files(
    frame_chunks: Callable[[], Iterator[Frame]],
    *,
    version_id: str,
    job_id: str,
    attempt: int,
    objects: NamedObjects,
    enrichment: CsvEnrichment,
    progress: RowProgress | None = None,
) -> Mapping[FileFormat, RecordedFile]:
    """Write the canonical Parquet, then the CSV with its enrichment columns
    (`enriched_chunks`), of the frame `frame_chunks` yields, under the attempt's prefix, and
    return each file's object name, size and SHA-256. A cancelled `progress` stops the writes
    between files (`MaterialisationCancelled`)."""
    prefix = attempt_prefix(version_id=version_id, job_id=job_id, attempt=attempt)
    files: dict[FileFormat, RecordedFile] = {}
    name = prefix + PARQUET_FILE
    with objects.create(name, content_type=MEDIA_TYPES["parquet"]) as sink:
        written = _write_parquet(frame_chunks(), sink)
    files["parquet"] = _recorded(name, written)
    if progress is not None:
        progress.raise_if_cancelled()
    name = prefix + CSV_FILE
    with objects.create(name, content_type=MEDIA_TYPES["csv"]) as sink:
        written = _write_csv(frame_chunks(), enrichment, sink)
    files["csv"] = _recorded(name, written)
    return files


def _recorded(object_name: str, written: WrittenArtifact) -> RecordedFile:
    return RecordedFile(
        object_name=object_name,
        bytes=written.size_bytes,
        sha256=written.digest.removeprefix("sha256:"),
    )


__all__ = [
    "CSV_FILE",
    "FILE_NAMES",
    "KEPT_DIRECTORY",
    "MEDIA_TYPES",
    "NO_ENRICHMENT",
    "PARQUET_FILE",
    "CsvEnrichment",
    "attempt_prefix",
    "encode_version_files",
    "enriched_chunks",
    "enrichment_requests",
    "graph_role",
    "kept_prefix",
    "recorded_file",
    "standard_code",
    "write_version_files",
]
