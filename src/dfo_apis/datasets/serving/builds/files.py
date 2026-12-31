"""The files a v2 build writes: the canonical Parquet, the named Parquet and the CSV of the
same rows, and the codebook a bundle reads.

Each attempt writes under `{cv}/{job_id}.{attempt}/`, create-only (`NamedObjects.create`), the
names `attempt_names` gives, which the build registers first (`write_grants.register`), so
no attempt overwrites another's bytes and a losing attempt's objects are orphans the working
bucket's lifecycle rule removes. The canonical Parquet is the frame as v1 stores its canonical
frame (`formats.write_canonical_frame`): one column per axis, node ids and codes, no label
column. It is the frame grammar's, so its `stat_var` cells keep the `dcid:` prefix, a derived
build reads it back as its input's frame, and the version id is computed from its rows.

The named Parquet (`NAMED_FILE`, stored under the key `data`) and the CSV have the same columns,
rows and cells, from one writer (`enriched_chunks`): the canonical columns in their order, with
each `stat_var` cell the bare dcid (`served_ids`) and a unit cell as its text with any
`stat_var` in it bare (`served_unit_text`), then `stat_var_label`, the variable's graph name, the
enrichment columns of every role in column order, and `unit_label`, `measurementMethod_label` and
`provenance_label`. The files of a version of the rows of a share end with the two amounts of
each row (`AMOUNT_COLUMNS`), which the canonical Parquet does not have. A role's columns are
`<role>_label`, `<role>_code`, `<role>_code_system`
(`CODE_SYSTEMS`), for a role on a flow axis `<role>_party_kind`, and the
columns v1's default enrichment (`default_enrichment.enrichment_columns`) gives the role's
graph property (`graph_role`), such as `<role>_type`, `<role>_party_class` and
`<role>_party_whole`, with v1's cells. An empty cell is null in the named Parquet, whose `value`
and amounts are numbers and every other column text, and the CSV escapes a text a spreadsheet
would run as a formula (`formats.sanitize_csv_cell`). Route 11's JSON rows and the xlsx read the named Parquet,
so every format of a version states the names its build read. Both Parquet files have row groups
of at most `PARQUET_ROW_GROUP_ROWS` rows, so a JSON page decodes at most two small groups. Every
file's size and SHA-256 come from the bytes written.

The codebook (`codebook`, `codes.json`) is internal: no route serves it. It has every code the
rows use with its label and kind, from the same graph read that fills the enrichment
columns (`bundle_columns.bundle_codes`), and the scan of the frame the bundle documents its
columns and coverage from (`TableScan.record`), so a bundle reads no graph and no Parquet rows
and its bytes are a function of the version's row and its recorded files. It describes the
canonical frame, so its variables keep the `dcid:` prefix, and a bundle lists each one by the bare
dcid its CSV has (`served_codes`).

A version `admin migrate-pins` keeps from a frame v1 pinned has the canonical Parquet and the CSV
`encode_version_files` encodes from the pinned rows, under `{cv}/kept/{sha}/`, named by each
file's content hash (`kept_prefix`), staged in the working bucket and copied to the pinned
bucket. It reads no graph and no code index, so its CSV's enrichment columns are empty. It has no
named Parquet, so its `parquet` and `json` data and its xlsx are not ready, and with no codebook
it has no bundle, until `admin write-names` (`dfo_apis.maintenance.named_files`) writes the named
Parquet, the CSV and the codebook from its canonical Parquet. A build of the same rows leaves its
files as they are.
"""

from __future__ import annotations

import functools
import hashlib
import io
import itertools
import json
import logging
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import ExitStack
from dataclasses import dataclass, replace
from typing import Literal, cast

import pyarrow as pa
import pyarrow.compute as pc
from dfo_frame_grammar import UNIT_COLUMN, VALUE_COLUMN, Frame
from dfo_frame_grammar.grammar import STAT_VAR_REF_PREFIX, UnitCell

from dfo_analysis_engine.vocabulary.place_type import FLOW_ROLE_COLUMNS, TYPED_ROLES
from dfo_apis.datasets.frames.default_enrichment import enrichment_columns
from dfo_apis.datasets.serving.builds.native_units import NativeBasis, unit_words
from dfo_apis.stores.artifacts.named import NamedObjects, ObjectNameTaken
from dfo_apis.stores.database.stored_facts import AMOUNT_COLUMNS
from dfo_apis.stores.database.v2_versions import FileFormat, RecordedFile
from dfo_apis.stores.database.write_grants import WriteGrant
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.materialise.download.bundle import CodeEntry
from dfo_data_tools.materialise.download.bundle_columns import (
    VARIABLE_KIND,
    TableScan,
    bundle_codes,
)
from dfo_data_tools.materialise.frames.statistics import FIXED_COLUMNS
from dfo_data_tools.materialise.output.formats import (
    CANONICAL_FRAME_MEDIA_TYPE,
    Rendering,
    Sink,
    WrittenArtifact,
    write_canonical_frame,
    write_csv,
    write_parquet,
)
from dfo_data_tools.materialise.output.pivot import parse_column_tokens
from dfo_data_tools.materialise.output.projection import PriceBasis
from dfo_data_tools.materialise.output.reshape import (
    MEASUREMENT_METHOD_COLUMN,
    SUPPORTED_ENRICHMENTS,
    Table,
    fill_lookup_columns,
)
from dfo_data_tools.materialise.output.unit_cells import unit_cell_text
from dfo_data_tools.materialise.reads.enrichment import PARTY_KIND_FIELD, is_party_role
from dfo_data_tools.materialise.vocabulary.progress import MaterialisationCancelled, RowProgress
from dfo_data_tools.platform.telemetry.timings import phase
from dfo_data_tools.platform.vocabulary.columns import PROVENANCE_COLUMN
from dfo_data_tools.platform.vocabulary.roles import role_key_axis

logger = logging.getLogger(__name__)

PARQUET_FILE = "canonical.parquet"
PARQUET_ROW_GROUP_ROWS = 10_000
"""Rows in each row group of a v2 build's Parquet files but the last."""
NAMED_FILE = "data.parquet"
NAMED_MEDIA_TYPE = "application/vnd.apache.parquet"
CSV_FILE = "data.csv"
CODES_FILE = "codes.json"
ENRICHMENT_SLICE_ROWS = 8_000
"""Rows of a chunk the enrichment builds as Python objects at once."""
KEPT_DIRECTORY = "kept"
"""The directory under a version's `cv_` that holds the files `admin migrate-pins` writes."""


LABEL_FIELD = "label"
CODE_FIELD = "code"
CODE_SYSTEM_FIELD = "code_system"
TYPE_FIELD = "type"
STAT_VAR_COLUMN = "stat_var"
NAMED_FACETS = (UNIT_COLUMN, MEASUREMENT_METHOD_COLUMN, PROVENANCE_COLUMN)
"""The facet columns whose nodes the named files name, in the order of their label columns."""

type CodeSystem = Literal["iso3166-1-alpha3", "oecd-dac", "iati"]

ISO3_SYSTEM: CodeSystem = "iso3166-1-alpha3"
CODE_SYSTEMS: Mapping[str, CodeSystem] = {"iatiTransactionType": "iati"}
"""The publisher of each code index system whose codes the OECD DAC does not publish, by the
code row's `code_system`. Every other code index system is a DAC list (CRS purposes, flow
types, aid types, donor and recipient codes), so its codes are `oecd-dac`."""


@dataclass(frozen=True)
class CsvEnrichment:
    """What the enrichment columns read: the graph fields of each node the frame names
    (`facts.read_entity_fields`), the code index, whose code rows give a code's
    publisher code and whose party rows give a party's kind, and what is known of the native units
    of a `StatVar` beyond the cell (`price_basis.version_price_basis`), which completes a
    unit's label as the facts' `series` state it, and those of the native sides of a quotient of
    money (`price_basis.quotient_prices`). With no code index a code is a
    node's ISO3 code alone and no party has a kind. `amounts` has the `AMOUNT_COLUMNS` of a share,
    one row for each row of the frame."""

    fields: Mapping[str, Mapping[str, str]]
    code_index: CodeIndex | None
    price_basis: Callable[[object], NativeBasis | None] = lambda _stat_var: None
    quotient_prices: PriceBasis | None = None
    amounts: pa.Table | None = None


NO_ENRICHMENT = CsvEnrichment(fields={}, code_index=None)
"""The enrichment of files written with no graph read and no code index: every enrichment cell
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


def served_codes(codes: Iterable[CodeEntry]) -> tuple[CodeEntry, ...]:
    """The codebook's `codes` as the served files write their cells, sorted by code: each
    variable the bare dcid, as `served_ids` writes the `stat_var` column, and every other code as
    it is. A variable labelled with its own code keeps the bare dcid as its label."""
    served: list[CodeEntry] = []
    for entry in codes:
        if entry.kind == VARIABLE_KIND:
            bare = entry.code.removeprefix(STAT_VAR_REF_PREFIX)
            label = bare if entry.label == entry.code else entry.label
            entry = replace(entry, code=bare, label=label)
        served.append(entry)
    return tuple(sorted(served, key=lambda entry: entry.code))


def role_requests(roles: Sequence[str]) -> list[tuple[str, str]]:
    """The `(column, field)` enrichment columns of `stat_var` and `roles`: first the `stat_var`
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


def enrichment_requests(columns: Sequence[str]) -> list[tuple[str, str]]:
    """The `(column, field)` enrichment columns of a frame with `columns`, in the order the
    named files write them: those of `stat_var` and the roles (`role_requests`), then the label
    of each of `NAMED_FACETS` the frame has."""
    roles = [column for column in columns if column not in FIXED_COLUMNS]
    facets = [(column, LABEL_FIELD) for column in NAMED_FACETS if column in columns]
    return [*role_requests(roles), *facets]


def graph_role(role: str) -> str:
    """The graph property v1's default enrichment keys `role` on: a typed role
    (`TYPED_ROLES`) as it is, a role on a flow axis (`role_key_axis`, such as `recipient`)
    as that axis's flow column (`FLOW_ROLE_COLUMNS`), any other role as it is."""
    if role in TYPED_ROLES or (axis := role_key_axis(role)) is None:
        return role
    return FLOW_ROLE_COLUMNS[axis]


def csv_column_types(columns: Sequence[str]) -> dict[str, str]:
    """The type the named files give every column of a frame with `columns` and its enrichment
    columns (`enrichment_requests`), from the canonical frame schema: `value` a number, every other
    column text. The `AMOUNT_COLUMNS` that end the files of a share are numbers. A slice
    whose cells are all empty types its columns as every other slice does."""
    names = [*columns, *(f"{column}_{field}" for column, field in enrichment_requests(columns))]
    types = {name: "number" if name == VALUE_COLUMN else "string" for name in names}
    return types | dict.fromkeys(AMOUNT_COLUMNS, "number")


def enriched_chunks(chunks: Iterator[Frame], enrichment: CsvEnrichment) -> Iterator[Table]:
    """Each chunk in slices of at most `ENRICHMENT_SLICE_ROWS` rows, each `stat_var` cell the
    bare dcid (`served_ids`), with the `stat_var` label and the enrichment columns of every
    role and facet appended (`enrichment_requests`): a role's label, its standard code and its system
    (`standard_code`), its place type as the graph reads it, and the party fields for the row's
    dataset and year (`fill_lookup_columns`), as a v1 mint fills them, and each facet's label
    (`_FacetLabels`), then the row's amounts where `enrichment` has them. A
    cell the reads do not give is `None`, and so is the label of a variable
    or facet whose only graph name is its id. Only one slice's rows are Python objects at a time."""
    lookup: dict[str, dict[str, str]] = {}
    parties = {} if enrichment.code_index is None else enrichment.code_index.parties
    labels = _FacetLabels(enrichment)
    written = 0
    for chunk in chunks:
        roles = [column for column in chunk.columns if column not in FIXED_COLUMNS]
        requests = role_requests(roles)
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
                    # The label read gives a node named only by its id that id.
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
            served = labels.served(table)
            if enrichment.amounts is not None:
                amounts = enrichment.amounts.slice(written, len(served.rows))
                cells = zip(*(column.to_pylist() for column in amounts.columns), strict=True)
                served = Table(
                    columns=(*served.columns, *amounts.column_names),
                    rows=tuple((*row, *pair) for row, pair in zip(served.rows, cells, strict=True)),
                )
                written += len(served.rows)
            yield served


class _FacetLabels:
    """The labels of the facet cells (`NAMED_FACETS`) of the slices of one frame, each distinct
    cell's label built once."""

    def __init__(self, enrichment: CsvEnrichment) -> None:
        self._fields = enrichment.fields
        self._quotient_prices = enrichment.quotient_prices
        self._price_basis = functools.cache(enrichment.price_basis)
        # Keyed by the cell's served text, since a converted or composed cell is a mapping.
        self._unit_labels: dict[tuple[str | None, NativeBasis | None], str | None] = {}

    def served(self, table: Table) -> Table:
        """`table`, a slice with its role columns filled, with the label column of each facet it
        has appended, each `unit` cell its served text (`served_unit_text`) and each empty cell
        `None`."""
        facets = [column for column in NAMED_FACETS if column in table.columns]
        at = {column: table.columns.index(column) for column in (STAT_VAR_COLUMN, *facets)}
        rows: list[tuple[object, ...]] = []
        for row in table.rows:
            cells = [None if cell == "" else cell for cell in row]
            for column in facets:
                cell = cells[at[column]]
                if column == UNIT_COLUMN:
                    unit = cast("UnitCell | None", cell)
                    text = served_unit_text(unit)
                    cells[at[column]] = text
                    # The basis is keyed by the frame's own cell, which has the prefix.
                    basis = self._price_basis(f"{STAT_VAR_REF_PREFIX}{cells[at[STAT_VAR_COLUMN]]}")
                    if (text, basis) not in self._unit_labels:
                        self._unit_labels[text, basis] = self._unit_label(unit, basis)
                    cells.append(self._unit_labels[text, basis])
                else:
                    cells.append(self._name(cell))
            rows.append(tuple(cells))
        return Table(
            columns=(*table.columns, *(f"{column}_{LABEL_FIELD}" for column in facets)),
            rows=tuple(rows),
        )

    def _name(self, ref: object) -> str | None:
        """The graph name of the node `ref`, `None` for one named only by its id."""
        name = self._fields.get(ref, {}).get(LABEL_FIELD) if isinstance(ref, str) else None
        return None if name == ref else name

    def _unit_label(self, unit: UnitCell | None, basis: NativeBasis | None) -> str | None:
        """The label of a `unit` cell (`unit_words`)."""
        words = unit_words(unit, basis, self._name, quotient_prices=self._quotient_prices)
        return None if words is None else words.label


@dataclass(frozen=True)
class Codebook:
    """A version's codebook: one entry per code the rows use, sorted by code, and the scan of
    its canonical frame (`TableScan`, over the role columns)."""

    codes: tuple[CodeEntry, ...]
    scan: TableScan


def codebook(frame_chunks: Iterator[Frame], fields: Mapping[str, Mapping[str, str]]) -> bytes:
    """The codebook of the frame `frame_chunks` yields, as `codes.json`'s bytes: each code
    labelled and kinded from `fields`, the graph fields the build read for the named files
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


def attempt_names(
    *, version_id: str, job_id: str, attempt: int, formats: Collection[FileFormat] | None = None
) -> tuple[str, ...]:
    """The object names `write_version_files` writes for one build attempt, or for its
    `formats` files only."""
    prefix = attempt_prefix(version_id=version_id, job_id=job_id, attempt=attempt)
    return tuple(
        prefix + name for key, name in FILE_NAMES.items() if formats is None or key in formats
    )


def kept_prefix(version_id: str) -> str:
    """The object-name prefix of the files `admin migrate-pins` writes for a version; each file
    sits under a directory of its content hash below it
    (`pin_migration.recorded_kept_files`)."""
    return f"{version_id}/{KEPT_DIRECTORY}/"


def _write_canonical(
    frame_chunks: Iterator[Frame], enrichment: CsvEnrichment, sink: Sink
) -> WrittenArtifact:
    return write_canonical_frame(frame_chunks, sink=sink, row_group_rows=PARQUET_ROW_GROUP_ROWS)


def _named_chunks(
    frame_chunks: Iterator[Frame], enrichment: CsvEnrichment
) -> tuple[Iterator[Table], Rendering]:
    """The enriched slices of the frame `frame_chunks` yields (`enriched_chunks`) and the
    rendering that types their columns (`csv_column_types`)."""
    first = next(frame_chunks, None)
    if first is None:
        return iter(()), Rendering()
    return (
        enriched_chunks(itertools.chain([first], frame_chunks), enrichment),
        Rendering(column_types=csv_column_types(first.columns)),
    )


def _write_named(
    frame_chunks: Iterator[Frame], enrichment: CsvEnrichment, sink: Sink
) -> WrittenArtifact:
    chunks, rendering = _named_chunks(frame_chunks, enrichment)
    return write_parquet(
        chunks,
        rendering=rendering,
        sink=sink,
        size_bound=None,
        row_group_rows=PARQUET_ROW_GROUP_ROWS,
    )


def _write_csv(
    frame_chunks: Iterator[Frame], enrichment: CsvEnrichment, sink: Sink
) -> WrittenArtifact:
    chunks, rendering = _named_chunks(frame_chunks, enrichment)
    return write_csv(chunks, rendering=rendering, sink=sink)


def _write_codes(
    frame_chunks: Iterator[Frame], enrichment: CsvEnrichment, sink: Sink
) -> WrittenArtifact:
    data = codebook(frame_chunks, enrichment.fields)
    sink.write(data)
    return WrittenArtifact(
        media_type=MEDIA_TYPES["codes"],
        digest="sha256:" + hashlib.sha256(data).hexdigest(),
        size_bytes=len(data),
    )


FILE_NAMES: Mapping[FileFormat, str] = {
    "parquet": PARQUET_FILE,
    "data": NAMED_FILE,
    "csv": CSV_FILE,
    "codes": CODES_FILE,
}
"""The file name of each file a build writes, under its prefix, in the order it writes them."""

MEDIA_TYPES: Mapping[FileFormat, str] = {
    "parquet": CANONICAL_FRAME_MEDIA_TYPE,
    "data": NAMED_MEDIA_TYPE,
    "csv": "text/csv",
    "codes": "application/json",
}
"""The media type each file a build writes is stored with."""

_WRITERS: Mapping[FileFormat, Callable[[Iterator[Frame], CsvEnrichment, Sink], WrittenArtifact]] = {
    "parquet": _write_canonical,
    "data": _write_named,
    "csv": _write_csv,
    "codes": _write_codes,
}


def encode_version_files(
    frame_chunks: Callable[[], Iterator[Frame]],
    *,
    enrichment: CsvEnrichment,
    formats: Collection[FileFormat],
) -> dict[FileFormat, bytes]:
    """The `formats` files of the frame `frame_chunks` yields, in memory, as
    `write_version_files` writes them."""
    encoded: dict[FileFormat, bytes] = {}
    for file_format in formats:
        sink = io.BytesIO()
        _WRITERS[file_format](frame_chunks(), enrichment, sink)
        encoded[file_format] = sink.getvalue()
    return encoded


def recorded_file(object_name: str, data: bytes) -> RecordedFile:
    """The record of the object `object_name` containing `data`."""
    return RecordedFile(
        object_name=object_name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest()
    )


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
    formats: Collection[FileFormat] | None = None,
) -> Mapping[FileFormat, RecordedFile]:
    """Write every file of the frame `frame_chunks` yields (`FILE_NAMES`), or its `formats` files
    only, under the attempt's prefix, through `grant`, which registered `attempt_names`, and return
    each file's object name, size and SHA-256.

    The files are encoded one after another, each into its own sink, and each is sent on its own
    thread as soon as it is encoded, while the next is encoded. A file past the sink's one-request
    size also sends its full chunks while it is encoded. At most four sinks are open at once, one
    being encoded and three being sent, and each holds less than one upload chunk of 16 MiB
    (`stores.artifacts.named`). That is under 64 MiB in all, and as much again for the request
    bodies. A sink is freed when its send ends.

    A cancelled `progress` stops the write as soon as the file being encoded is done
    (`MaterialisationCancelled`). A cancellation or a failure to encode drops that file and
    starts no other.
    Every send that started ends before this returns or raises, and the files stored by a write
    that raises are orphans. Every failure is logged with its object name. The one raised is an
    `ObjectNameTaken` where there is one, since its caller then looks for a withdrawal, else the
    failure to encode or the cancellation, else the first failed send in file order.

    The phase `encode_files` times the encoding of every file, with the chunks a large file sends
    as it is encoded. `send_files` times the wait for the sends still running after that, so the
    two never cover the same time and their sum is the time the write took."""
    prefix = attempt_prefix(version_id=version_id, job_id=job_id, attempt=attempt)
    files: dict[FileFormat, RecordedFile] = {}
    sends: list[tuple[str, Future[None]]] = []
    stopped: Exception | None = None
    # Leaving the pool's block waits for every send, whatever ends the block.
    with ThreadPoolExecutor(max_workers=len(_WRITERS), thread_name_prefix="send-files") as pool:
        with phase("encode_files"):
            for file_format, write in _WRITERS.items():
                if formats is not None and file_format not in formats:
                    continue
                name = prefix + FILE_NAMES[file_format]
                upload = objects.create(name, grant=grant, content_type=MEDIA_TYPES[file_format])
                try:
                    with ExitStack() as opened:
                        written = write(frame_chunks(), enrichment, opened.enter_context(upload))
                        if progress is not None:
                            progress.raise_if_cancelled()
                        # From here the send closes the upload.
                        send = opened.pop_all().close
                except Exception as exc:
                    if not isinstance(exc, MaterialisationCancelled):
                        logger.warning("Encoding %s failed", name, exc_info=exc)
                    stopped = exc
                    break
                sends.append((name, pool.submit(send)))
                files[file_format] = _recorded(name, written)
        with phase("send_files"):
            wait([sent for _, sent in sends])
    failure = _failure_to_raise(sends, stopped)
    if failure is None:
        return files
    try:
        raise failure
    finally:
        # The failure's traceback holds this frame, so a reference back would keep the rows
        # `frame_chunks` reads in memory until a garbage collection.
        del failure, stopped, sends


def _failure_to_raise(
    sends: Sequence[tuple[str, Future[None]]], stopped: Exception | None
) -> BaseException | None:
    """The failure `write_version_files` raises, chosen from those of its ended `sends`, each an
    object name and its future in file order, and `stopped`, what ended the encoding. Each
    failed send is logged."""
    failures: list[BaseException] = [] if stopped is None else [stopped]
    for name, sent in sends:
        if (failed := sent.exception()) is not None:
            logger.warning("Sending %s failed", name, exc_info=failed)
            failures.append(failed)
    taken = (failure for failure in failures if isinstance(failure, ObjectNameTaken))
    return next(taken, failures[0] if failures else None)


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
    "NAMED_FILE",
    "NAMED_MEDIA_TYPE",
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
    "served_codes",
    "served_ids",
    "standard_code",
    "write_version_files",
]
