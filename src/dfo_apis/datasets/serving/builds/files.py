"""The files a v2 build writes: canonical Parquet, named Parquet, CSV and the codebook.

Each attempt writes create-only under its prefix, after registering the names, so no attempt
overwrites another's bytes. The canonical Parquet is the frame v1 stores, from whose rows the
version id is computed, so its `stat_var` cells keep the `dcid:` prefix. The named Parquet and the
CSV come from one writer, so their columns, rows and cells agree. The codebook is internal: no route
serves it, and a bundle built from it reads no graph.
"""

from __future__ import annotations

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
from dfo_frame_grammar.columnar import unit_cells, unit_codes
from dfo_frame_grammar.grammar import STAT_VAR_REF_PREFIX, ComposedUnit, UnitCell

from dfo_analysis_engine.vocabulary.place_type import (
    ATTRIBUTE_WORDS,
    FLOW_ROLE_COLUMNS,
    TYPED_ROLES,
)
from dfo_apis.datasets.frames.default_enrichment import enrichment_columns
from dfo_apis.datasets.render.unit_labels import unit_currency
from dfo_apis.datasets.serving.builds.breakdowns import (
    Breakdowns,
    file_column,
    read_breakdowns,
)
from dfo_apis.datasets.serving.builds.native_units import (
    NativeBasis,
    money_parts,
    served_unit_text,
    unit_code,
)
from dfo_apis.datasets.serving.builds.version_units import FROM_CELLS, VersionUnits
from dfo_apis.stores.artifacts.named import NamedObjects, ObjectNameTaken
from dfo_apis.stores.database.stored_facts import AMOUNT_COLUMNS
from dfo_apis.stores.database.v2_versions import FileFormat, RecordedFile
from dfo_apis.stores.database.write_grants import WriteGrant
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.unit_words.currency_nouns import currency_noun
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
from dfo_data_tools.materialise.output.reshape import (
    MEASUREMENT_METHOD_COLUMN,
    SUPPORTED_ENRICHMENTS,
    Table,
    fill_lookup_columns,
)
from dfo_data_tools.materialise.reads.enrichment import (
    PARTY_CLASS_FIELD,
    PARTY_KIND_FIELD,
    is_party_role,
)
from dfo_data_tools.materialise.vocabulary.progress import MaterialisationCancelled, RowProgress
from dfo_data_tools.platform.telemetry.timings import phase
from dfo_data_tools.platform.vocabulary.columns import PROVENANCE_COLUMN
from dfo_data_tools.platform.vocabulary.roles import role_key_axis

logger = logging.getLogger(__name__)

PARQUET_FILE = "canonical.parquet"
PARQUET_ROW_GROUP_ROWS = 10_000
NAMED_FILE = "data.parquet"
NAMED_MEDIA_TYPE = "application/vnd.apache.parquet"
CSV_FILE = "data.csv"
CODES_FILE = "codes.json"
ENRICHMENT_SLICE_ROWS = 8_000
KEPT_DIRECTORY = "kept"

LABEL_FIELD = "label"
CODE_FIELD = "code"
CODE_SYSTEM_FIELD = "code_system"
TYPE_FIELD = "type"
DROPPABLE_FIELDS = (
    LABEL_FIELD,
    CODE_FIELD,
    CODE_SYSTEM_FIELD,
    PARTY_CLASS_FIELD,
)
"""The fields a download may leave out. A row reads the same without them."""
STAT_VAR_COLUMN = "stat_var"
MONEY_COLUMNS = ("currency", "price_basis", "base_year")
NAMED_FACETS = (UNIT_COLUMN, MEASUREMENT_METHOD_COLUMN, PROVENANCE_COLUMN)
type CodeSystem = Literal["iso3166-1-alpha3", "oecd-dac", "iati"]

ISO3_SYSTEM: CodeSystem = "iso3166-1-alpha3"
CODE_SYSTEMS: Mapping[str, CodeSystem] = {"iatiTransactionType": "iati"}
"""The publisher of each code index system whose codes the OECD DAC does not publish. Every other
system is a DAC list.
"""


@dataclass(frozen=True)
class CsvEnrichment:
    """What the enrichment columns read.

    With no code index no party has a kind. With `breakdowns` the rows have the form of the files,
    without it that of a component's rows.
    """

    fields: Mapping[str, Mapping[str, str]]
    code_index: CodeIndex | None
    units: VersionUnits = FROM_CELLS
    amounts: pa.Table | None = None
    breakdowns: Breakdowns | None = None


NO_ENRICHMENT = CsvEnrichment(fields={}, code_index=None)
"""Every enrichment cell is empty."""


def standard_code(ref: str, enrichment: CsvEnrichment) -> tuple[str, CodeSystem] | None:
    """The standard code of node `ref` with its system, `None` where it has neither a listed code
    nor an ISO3 code.
    """
    row = None if enrichment.code_index is None else enrichment.code_index.code_by_dcid(ref)
    if row is not None and row.code:
        return row.code, CODE_SYSTEMS.get(row.code_system, "oecd-dac")
    iso3 = enrichment.fields.get(ref, {}).get("iso3")
    return None if not iso3 else (iso3, ISO3_SYSTEM)


def served_ids(table: pa.Table) -> pa.Table:
    """`table` with each `stat_var` cell the bare dcid, as served. The canonical frame, which the
    `cv_` hashes, keeps the prefix.
    """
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
    served: list[CodeEntry] = []
    for entry in codes:
        if entry.kind == VARIABLE_KIND:
            bare = entry.code.removeprefix(STAT_VAR_REF_PREFIX)
            label = bare if entry.label == entry.code else entry.label
            entry = CodeEntry(bare, label, entry.kind)
        served.append(entry)
    return tuple(sorted(served, key=lambda entry: entry.code))


def role_requests(roles: Sequence[str]) -> list[tuple[str, str]]:
    """The `(column, field)` enrichment columns of `stat_var` and `roles`, matching a v1 mint's
    default enrichment.
    """
    requests: list[tuple[str, str]] = [(STAT_VAR_COLUMN, LABEL_FIELD)]
    for role in roles:
        if role in ATTRIBUTE_WORDS:
            requests.append((role, LABEL_FIELD))
            continue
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
    """The `(column, field)` enrichment columns of a frame, in the order the named files write them."""
    roles = [column for column in columns if column not in FIXED_COLUMNS]
    facets = [(column, LABEL_FIELD) for column in NAMED_FACETS if column in columns]
    return [*role_requests(roles), *facets]


def graph_role(role: str) -> str:
    if role in TYPED_ROLES or (axis := role_key_axis(role)) is None:
        return role
    return FLOW_ROLE_COLUMNS[axis]


def file_columns(names: Iterable[str], held: Sequence[str]) -> tuple[str, ...]:
    prefixes = tuple(f"{column}_" for column in held)
    return tuple(
        file_column(name) if name in held or name.startswith(prefixes) else name for name in names
    )


def droppable_columns(header: Sequence[str]) -> frozenset[str]:
    """The columns of a CSV `header` that a reader can do without. Any column the rule does not know
    stays, as does one with a label column, which the rows are by.
    """
    names = set(header)
    beside = {f"{name}_{field}" for name in header for field in DROPPABLE_FIELDS}
    own_label = {name for name in header if f"{name}_{LABEL_FIELD}" in names}
    return frozenset(names & (beside | {*AMOUNT_COLUMNS}) - own_label)


def csv_column_types(
    columns: Sequence[str], *, properties: Sequence[str] = (), held: Sequence[str] = ()
) -> dict[str, str]:
    """The type of every column, in file order. A slice whose cells are all empty must type its
    columns as every other slice does.
    """
    enriched = [*columns, *(f"{column}_{field}" for column, field in enrichment_requests(columns))]
    names = [
        *file_columns(enriched, held),
        *AMOUNT_COLUMNS,
        *_added_columns(properties, money=UNIT_COLUMN in columns),
    ]
    numbers = {VALUE_COLUMN: "number", **dict.fromkeys(AMOUNT_COLUMNS, "number")}
    types = numbers | {"base_year": "integer"}
    return {name: types.get(name, "string") for name in names}


def _added_columns(properties: Iterable[str], *, money: bool) -> tuple[str, ...]:
    pairs = (name for each in properties for name in (each, f"{each}_{LABEL_FIELD}"))
    return (*pairs, *(MONEY_COLUMNS if money else ()))


def enriched_chunks(chunks: Iterator[Frame], enrichment: CsvEnrichment) -> Iterator[Table]:
    """Each chunk in slices with its labels, codes and party fields appended. A cell the reads do
    not give is `None`. Only one slice's rows are Python objects at a time.
    """
    lookup: dict[str, dict[str, str]] = {}
    parties = {} if enrichment.code_index is None else enrichment.code_index.parties
    labels = _FacetLabels(enrichment)
    written = 0
    for chunk in chunks:
        roles = [column for column in chunk.columns if column not in FIXED_COLUMNS]
        requests = role_requests(roles)
        for column in (STAT_VAR_COLUMN, *roles):
            for cell in chunk.table.column(column).unique().to_pylist():
                ref = (
                    cell.removeprefix(STAT_VAR_REF_PREFIX)
                    if column == STAT_VAR_COLUMN and isinstance(cell, str)
                    else cell
                )
                if isinstance(ref, str) and ref not in lookup:
                    read = enrichment.fields.get(ref, {})
                    cells = {}
                    label = read.get(LABEL_FIELD)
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
            amounts = enrichment.amounts
            if amounts is not None:
                amounts = amounts.slice(written, len(table.rows))
                written += len(table.rows)
            yield labels.served(table, amounts)


@dataclass(frozen=True, slots=True)
class _Unit:
    text: str | None
    label: str | None
    money: tuple[object, ...]


class _FacetLabels:
    """The rows of one frame with the labels of their facet cells. Each distinct cell is built once."""

    def __init__(self, enrichment: CsvEnrichment) -> None:
        self._fields = enrichment.fields
        self._units = enrichment.units
        self._breakdowns = enrichment.breakdowns
        # Keyed by the cell's text, since a converted or composed cell can be a mapping.
        self._units_of: dict[tuple[str | None, object], _Unit] = {}

    def served(self, table: Table, amounts: pa.Table | None) -> Table:
        breakdowns = self._breakdowns
        facets = [column for column in NAMED_FACETS if column in table.columns]
        at = {column: table.columns.index(column) for column in (STAT_VAR_COLUMN, *facets)}
        held = [
            (table.columns.index(column), table.columns.index(f"{column}_{LABEL_FIELD}"))
            for column in (() if breakdowns is None else breakdowns.held)
        ]
        pairs = (
            itertools.repeat(())
            if amounts is None
            else zip(*(column.to_pylist() for column in amounts.columns), strict=True)
        )
        rows: list[tuple[object, ...]] = []
        for row, pair in zip(table.rows, pairs, strict=amounts is not None):
            cells = [None if cell == "" else cell for cell in row]
            stat_var = cells[at[STAT_VAR_COLUMN]]
            money: tuple[object, ...] = ()
            for column in facets:
                cell = cells[at[column]]
                if column == UNIT_COLUMN:
                    unit = self._unit(cast("UnitCell | None", cell), stat_var)
                    cells[at[column]], money = unit.text, unit.money
                    cells.append(unit.label)
                else:
                    cells.append(self._name(cell))
            cells += pair
            if breakdowns is not None:
                for code, label in held:
                    cells[code], cells[label] = breakdowns.held_cell(
                        cast("str | None", cells[code]), cast("str | None", cells[label])
                    )
                cells += breakdowns.of(stat_var)
                cells += money
            rows.append(tuple(cells))
        columns = (
            *table.columns,
            *(f"{column}_{LABEL_FIELD}" for column in facets),
            *(() if amounts is None else amounts.column_names),
        )
        if breakdowns is not None:
            columns = (
                *file_columns(columns, breakdowns.held),
                *_added_columns(breakdowns.added, money=UNIT_COLUMN in facets),
            )
        return Table(columns=columns, rows=tuple(rows))

    def _name(self, ref: object) -> str | None:
        name = self._fields.get(ref, {}).get(LABEL_FIELD) if isinstance(ref, str) else None
        return None if name == ref else name

    def _unit(self, cell: UnitCell | None, stat_var: object) -> _Unit:
        text = served_unit_text(cell)
        if (found := self._units_of.get((text, stat_var))) is not None:
            return found
        words = self._units.words(str(stat_var), cell, self._name)
        label = None if words is None else words.label
        if self._breakdowns is None:
            unit = _Unit(text, label, ())
        else:
            # The basis is keyed by the frame's own cell, which has the prefix.
            basis = self._units.basis_of(f"{STAT_VAR_REF_PREFIX}{stat_var}")
            unit = _Unit(
                unit_code(cell, basis),
                label,
                money_parts(cell, basis, quotient_prices=self._units.quotient_prices),
            )
        self._units_of[text, stat_var] = unit
        return unit


@dataclass(frozen=True)
class Codebook:
    codes: tuple[CodeEntry, ...]
    scan: TableScan


def codebook(frame_chunks: Iterator[Frame], enrichment: CsvEnrichment) -> bytes:
    """The `codes.json` bytes of the frame, labelled from the graph fields the build already read."""
    fields, breakdowns = enrichment.fields, enrichment.breakdowns or Breakdowns()
    scan: TableScan | None = None
    stat_vars: set[str] = set()
    units: set[str] = set()
    composed = False
    for chunk in frame_chunks:
        columns = file_columns(chunk.columns, breakdowns.held)
        chunk = Frame(columns=columns, table=chunk.table.rename_columns(list(columns)))
        if scan is None:
            scan = TableScan(
                role_columns=[
                    column
                    for column in columns
                    if column not in FIXED_COLUMNS and column not in (breakdowns.nouns or {})
                ],
                axis_kinds=breakdowns.nouns,
            )
        for _ in scan.observe((chunk,)):
            pass
        cells = chunk.table.column(STAT_VAR_COLUMN).unique().to_pylist()
        stat_vars |= {cell for cell in cells if cell is not None}
        if UNIT_COLUMN in columns:
            found = _unit_codes(chunk.table, enrichment.units.basis_of)
            composed = composed or found is None
            units |= found or set()
    if scan is None:
        scan = TableScan(role_columns=())
    labels = {
        code: label
        for name in map(file_column, breakdowns.held)
        for code in scan.codes(name)
        if (label := breakdowns.held_cell(code, fields.get(code, {}).get(LABEL_FIELD))[1])
    }
    labels |= {
        code: label
        for code in scan.codes(PROVENANCE_COLUMN)
        if (label := fields.get(code, {}).get(LABEL_FIELD))
    }
    for at, name in enumerate(breakdowns.added):
        pairs = {
            breakdowns.of(ref.removeprefix(STAT_VAR_REF_PREFIX))[2 * at :][:2] for ref in stat_vars
        }
        named = {code: label for code, label in pairs if code and label}
        labels |= named
        scan.add(name, named)
    if units and not composed:
        labels |= {
            code: currency_noun(money.currency, label=None)
            for code in units - fields.keys()
            if (money := unit_currency(code)) is not None
        }
        scan.add(UNIT_COLUMN, units)
    codes = bundle_codes(
        (scan,), known_labels=labels, lookup=lambda refs: {ref: fields.get(ref, {}) for ref in refs}
    )
    document = {
        "codes": [
            {"code": entry.code, "label": entry.label, "kind": entry.kind}
            for entry in codes.entries
        ],
        "scan": scan.record(),
    }
    return (json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _unit_codes(
    table: pa.Table, price_basis: Callable[[object], NativeBasis | None]
) -> set[str] | None:
    """The codes the files give the units, `None` where one is a quotient, which no code list names."""
    unit = table.column(UNIT_COLUMN)
    cells = unit_cells(unit, coded := unit_codes(unit))
    if any(isinstance(cell, ComposedUnit) for cell in cells):
        return None
    pairs = pa.table({STAT_VAR_COLUMN: table.column(STAT_VAR_COLUMN), "at": coded.codes})
    found = {
        unit_code(cells[pair["at"]], price_basis(pair[STAT_VAR_COLUMN]))
        for pair in pairs.group_by([STAT_VAR_COLUMN, "at"]).aggregate([]).to_pylist()
    }
    return {code for code in found if code}


def read_codebook(data: bytes) -> Codebook:
    document = json.loads(data)
    return Codebook(
        codes=tuple(CodeEntry(**entry) for entry in document["codes"]),
        scan=TableScan.from_record(document["scan"]),
    )


def attempt_prefix(*, version_id: str, job_id: str, attempt: int) -> str:
    return f"{version_id}/{job_id}.{attempt}/"


def attempt_names(
    *, version_id: str, job_id: str, attempt: int, formats: Collection[FileFormat] | None = None
) -> tuple[str, ...]:
    prefix = attempt_prefix(version_id=version_id, job_id=job_id, attempt=attempt)
    return tuple(
        prefix + name for key, name in FILE_NAMES.items() if formats is None or key in formats
    )


def kept_prefix(version_id: str) -> str:
    return f"{version_id}/{KEPT_DIRECTORY}/"


def _write_canonical(
    frame_chunks: Iterator[Frame], enrichment: CsvEnrichment, sink: Sink
) -> WrittenArtifact:
    return write_canonical_frame(frame_chunks, sink=sink, row_group_rows=PARQUET_ROW_GROUP_ROWS)


def _named_chunks(
    frame_chunks: Iterator[Frame], enrichment: CsvEnrichment
) -> tuple[Iterator[Table], Rendering]:
    first = next(frame_chunks, None)
    if first is None:
        return iter(()), Rendering()
    found = enrichment.breakdowns or Breakdowns()
    types = csv_column_types(first.columns, properties=found.added, held=found.held)
    return (
        enriched_chunks(itertools.chain([first], frame_chunks), enrichment),
        Rendering(column_types=types),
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
    data = codebook(frame_chunks, enrichment)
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
MEDIA_TYPES: Mapping[FileFormat, str] = {
    "parquet": CANONICAL_FRAME_MEDIA_TYPE,
    "data": NAMED_MEDIA_TYPE,
    "csv": "text/csv",
    "codes": "application/json",
}
_WRITERS: Mapping[FileFormat, Callable[[Iterator[Frame], CsvEnrichment, Sink], WrittenArtifact]] = {
    "parquet": _write_canonical,
    "data": _write_named,
    "csv": _write_csv,
    "codes": _write_codes,
}


def _in_file_form(
    frame_chunks: Callable[[], Iterator[Frame]], enrichment: CsvEnrichment
) -> CsvEnrichment:
    return replace(enrichment, breakdowns=read_breakdowns(frame_chunks(), enrichment.code_index))


def encode_version_files(
    frame_chunks: Callable[[], Iterator[Frame]],
    *,
    enrichment: CsvEnrichment,
    formats: Collection[FileFormat],
) -> dict[FileFormat, bytes]:
    enrichment = _in_file_form(frame_chunks, enrichment)
    encoded: dict[FileFormat, bytes] = {}
    for file_format in formats:
        sink = io.BytesIO()
        _WRITERS[file_format](frame_chunks(), enrichment, sink)
        encoded[file_format] = sink.getvalue()
    return encoded


def recorded_file(object_name: str, data: bytes) -> RecordedFile:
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
    """Write every file of the frame, or its `formats` only, and return each file's record.

    Sends overlap the encoding and memory stays bounded. Every send that started ends before this
    returns or raises, and the files of a write that raises are orphans. The error raised is an
    `ObjectNameTaken` where there is one, as the caller then looks for a withdrawal, else the
    encoding failure or `MaterialisationCancelled`, else the first failed send.
    """
    prefix = attempt_prefix(version_id=version_id, job_id=job_id, attempt=attempt)
    files: dict[FileFormat, RecordedFile] = {}
    sends: list[tuple[str, Future[None]]] = []
    stopped: Exception | None = None
    # Leaving the block waits for every send, whatever ends it.
    with ThreadPoolExecutor(max_workers=len(_WRITERS), thread_name_prefix="send-files") as pool:
        with phase("encode_files"):
            enrichment = _in_file_form(frame_chunks, enrichment)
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
        # The failure's traceback holds this frame, so a reference back would keep the rows in
        # memory until a garbage collection.
        del failure, stopped, sends


def _failure_to_raise(
    sends: Sequence[tuple[str, Future[None]]], stopped: Exception | None
) -> BaseException | None:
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
    "droppable_columns",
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
