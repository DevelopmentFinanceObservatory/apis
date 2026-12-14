"""The files a v2 build writes: the canonical Parquet and the CSV of the same rows.

Each attempt writes under `{cv}/{job_id}.{attempt}/`, create-only (`NamedObjects.create`), so
no attempt overwrites another's bytes and a losing attempt's objects are orphans the working
bucket's lifecycle rule removes. The canonical Parquet is the frame as v1 stores its canonical
frame (`formats.write_canonical_frame`): one column per axis, node ids and codes, no label
column, in row groups of at most `PARQUET_ROW_GROUP_ROWS` rows, so a JSON page of route 11
decodes at most two small groups. The CSV has the same columns in the same order (`formats.write_csv`), a unit cell as
its text, then the enrichment columns of every role in column order (`enriched_chunks`):
`<role>_label`, `<role>_code` and, for a role on a flow axis, `<role>_party_kind`. Each file's
size and SHA-256 come from the bytes written.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass

from dfo_frame_grammar import Frame

from dfo_apis.stores.artifacts.named import NamedObjects
from dfo_apis.stores.database.v2_versions import FileFormat, RecordedFile
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.materialise.frames.statistics import FIXED_COLUMNS
from dfo_data_tools.materialise.output.formats import (
    CANONICAL_FRAME_MEDIA_TYPE,
    Rendering,
    WrittenArtifact,
    write_canonical_frame,
    write_csv,
)
from dfo_data_tools.materialise.output.reshape import Table, fill_lookup_columns
from dfo_data_tools.materialise.reads.enrichment import PARTY_KIND_FIELD, is_party_role
from dfo_data_tools.materialise.vocabulary.progress import RowProgress

PARQUET_FILE = "canonical.parquet"
PARQUET_ROW_GROUP_ROWS = 10_000
"""Rows in each row group of a v2 build's canonical Parquet but the last."""
CSV_FILE = "data.csv"


LABEL_FIELD = "label"
CODE_FIELD = "code"


@dataclass(frozen=True)
class CsvEnrichment:
    """What the CSV's enrichment columns read: the graph fields of each node the frame names
    (`facts.read_entity_fields`) and the code index, whose code rows give a code's
    publisher code and whose party rows give a party's kind."""

    fields: Mapping[str, Mapping[str, str]]
    code_index: CodeIndex


def standard_code(ref: str, enrichment: CsvEnrichment) -> str | None:
    """The standard code of the node `ref`: the publisher's code of a code the code index
    lists, such as a DAC purpose code, else the node's ISO3 code, else `None`."""
    row = enrichment.code_index.code_by_dcid(ref)
    if row is not None and row.code:
        return row.code
    return enrichment.fields.get(ref, {}).get("iso3")


def enriched_chunks(chunks: Iterator[Frame], enrichment: CsvEnrichment) -> Iterator[Table]:
    """Each chunk with the enrichment columns of every role appended in column order: its
    label, its standard code (`standard_code`) and, for a role on a flow axis, its party
    kind (`party`, `total` or `residual`) for the row's dataset and year (`fill_lookup_columns`).
    A cell the reads do not give is empty."""
    lookup: dict[str, dict[str, str]] = {}
    for chunk in chunks:
        roles = [column for column in chunk.columns if column not in FIXED_COLUMNS]
        requests: list[tuple[str, str]] = []
        for role in roles:
            requests += [(role, LABEL_FIELD), (role, CODE_FIELD)]
            if is_party_role(role):
                requests.append((role, PARTY_KIND_FIELD))
        for role in roles:
            for ref in chunk.table.column(role).unique().to_pylist():
                if isinstance(ref, str) and ref not in lookup:
                    cells = {}
                    if label := enrichment.fields.get(ref, {}).get(LABEL_FIELD):
                        cells[LABEL_FIELD] = label
                    if code := standard_code(ref, enrichment):
                        cells[CODE_FIELD] = code
                    lookup[ref] = cells
        table, _ = fill_lookup_columns(
            chunk,
            requests=requests,
            lookup=lookup,
            parties=enrichment.code_index.parties,
        )
        yield table


def attempt_prefix(*, version_id: str, job_id: str, attempt: int) -> str:
    """The object-name prefix every file of one build attempt shares."""
    return f"{version_id}/{job_id}.{attempt}/"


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
    with objects.create(name, content_type=CANONICAL_FRAME_MEDIA_TYPE) as sink:
        written = write_canonical_frame(
            frame_chunks(), sink=sink, row_group_rows=PARQUET_ROW_GROUP_ROWS
        )
    files["parquet"] = _recorded(name, written)
    if progress is not None:
        progress.raise_if_cancelled()
    name = prefix + CSV_FILE
    with objects.create(name, content_type="text/csv") as sink:
        written = write_csv(
            enriched_chunks(frame_chunks(), enrichment), rendering=Rendering(), sink=sink
        )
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
    "PARQUET_FILE",
    "CsvEnrichment",
    "attempt_prefix",
    "enriched_chunks",
    "standard_code",
    "write_version_files",
]
