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
each `stat_var` cell the bare dcid (`served_ids`), a unit cell as its code (`unit_code`) and a
column of codes without its `stat_var_` (`breakdowns.file_column`), then `stat_var_label`, the variable's graph name, the
enrichment columns of every role in column order, and `unit_label`, `measurementMethod_label` and
`provenance_label`. The files of a version of the rows of a share then have the two amounts of
each row (`AMOUNT_COLUMNS`), which the canonical Parquet does not have. Last come `<property>` and
`<property>_label` for each property that the variables of the rows state (`Breakdowns.added`), and
the parts of the unit (`MONEY_COLUMNS`). A role's columns are
`<role>_label`, `<role>_code`, `<role>_code_system`
(`CODE_SYSTEMS`), for a role on a flow axis `<role>_party_kind`, and the
columns v1's default enrichment (`default_enrichment.enrichment_columns`) gives the role's
graph property (`graph_role`), such as `<role>_type`, `<role>_party_class` and
`<role>_party_whole`, with v1's cells. An empty cell is null in the named Parquet, whose `value`,
amounts and `base_year` are numbers and every other column text, and the CSV escapes a text a spreadsheet
would run as a formula (`formats.sanitize_csv_cell`). Route 11's JSON rows and the xlsx read the named Parquet,
so every format of a version states the names its build read. Both Parquet files have row groups
of at most `PARQUET_ROW_GROUP_ROWS` rows, so a JSON page decodes at most two small groups. Every
file's size and SHA-256 come from the bytes written.

The codebook (`codebook`, `codes.json`) is internal: no route serves it. It has every code the
rows use with its label and kind, from the same graph read that fills the enrichment
columns (`bundle_columns.bundle_codes`), and the scan of the frame the bundle documents its
columns and coverage from (`TableScan.record`), so a bundle reads no graph and no Parquet rows
and its bytes are a function of the version's row and its recorded files. It has the codes of the
columns the files add and of a converted unit too. It is made from the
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
    unit_code,
    unit_words,
)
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
from dfo_data_tools.materialise.output.projection import PriceBasis
from dfo_data_tools.materialise.output.reshape import (
    MEASUREMENT_METHOD_COLUMN,
    SUPPORTED_ENRICHMENTS,
    Table,
    fill_lookup_columns,
)
from dfo_data_tools.materialise.output.unit_cells import unit_cell_text
from dfo_data_tools.materialise.reads.enrichment import (
    PARTY_CLASS_FIELD,
    PARTY_KIND_FIELD,
    PARTY_WHOLE_FIELD,
    is_party_role,
)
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
DROPPABLE_FIELDS = (
    LABEL_FIELD,
    CODE_FIELD,
    CODE_SYSTEM_FIELD,
    PARTY_CLASS_FIELD,
    PARTY_WHOLE_FIELD,
)
"""The fields a download may leave out (`droppable_columns`). A row reads the same without them."""
STAT_VAR_COLUMN = "stat_var"
MONEY_COLUMNS = ("currency", "price_basis", "base_year")
"""The parts of the unit of an amount of money (`native_units.money_parts`), which a frame with a
`unit` column has in its files."""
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
    one row for each row of the frame. With `breakdowns`, which the writers of the files read
    (`read_breakdowns`), the rows have the form of the files. Without, they have that of a
    component's rows: the unit as `served_unit_text`, and no column for a property or a part of the
    unit."""

    fields: Mapping[str, Mapping[str, str]]
    code_index: CodeIndex | None
    price_basis: Callable[[object], NativeBasis | None] = lambda _stat_var: None
    quotient_prices: PriceBasis | None = None
    amounts: pa.Table | None = None
    breakdowns: Breakdowns | None = None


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
    """The text a component's row gives a `unit` cell: a unit ref as it is, and a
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
    cell's own `stat_var` is stripped where the cell becomes text."""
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
    it is. A variable whose label is its code has the bare dcid as its label."""
    served: list[CodeEntry] = []
    for entry in codes:
        if entry.kind == VARIABLE_KIND:
            bare = entry.code.removeprefix(STAT_VAR_REF_PREFIX)
            label = bare if entry.label == entry.code else entry.label
            entry = CodeEntry(bare, label, entry.kind)
        served.append(entry)
    return tuple(sorted(served, key=lambda entry: entry.code))


def role_requests(roles: Sequence[str]) -> list[tuple[str, str]]:
    """The `(column, field)` enrichment columns of `stat_var` and `roles`: first the `stat_var`
    label, then each role's columns, grouped by role in column order. A role's columns are its
    label, its standard code and that code's system, its party kind on a flow axis. Then come
    the columns v1's default enrichment gives the role's graph property (`graph_role`), as a v1
    mint's `options.enrichment: "default"` parses them (`enrichment_columns`,
    `parse_column_tokens`). Those are the place type of a typed role and the party kind, class and whole
    of a flow party role. A `recipient` column gets the columns of `financingRecipient`.
    A class or type that a calculation is by has its label alone."""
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


def file_columns(names: Iterable[str], held: Sequence[str]) -> tuple[str, ...]:
    """`names`, the columns of enriched rows, as the files name them: each column of codes in `held`
    and those beside it under the property (`file_column`)."""
    prefixes = tuple(f"{column}_" for column in held)
    return tuple(
        file_column(name) if name in held or name.startswith(prefixes) else name for name in names
    )


def droppable_columns(header: Sequence[str]) -> frozenset[str]:
    """The columns of a CSV with `header` that a reader can do without: what the writers put beside
    another column of it (`DROPPABLE_FIELDS`), and the amounts of a share. Any column the rule does
    not know stays. So does one that has a label of its own, which the rows are by, such as the
    `recipient_party_class` of a calculation by class."""
    names = set(header)
    beside = {f"{name}_{field}" for name in header for field in DROPPABLE_FIELDS}
    own_label = {name for name in header if f"{name}_{LABEL_FIELD}" in names}
    return frozenset(names & (beside | {*AMOUNT_COLUMNS}) - own_label)


def csv_column_types(
    columns: Sequence[str], *, properties: Sequence[str] = (), held: Sequence[str] = ()
) -> dict[str, str]:
    """The type the named files give every column of a frame with `columns`, in file order, where
    `properties` are its `Breakdowns.added` and `held` its columns of codes: a number for `value` and
    the amounts, an integer for `base_year` and text for every other. A slice
    whose cells are all empty types its columns as every other slice does. `AMOUNT_COLUMNS` are
    listed for every frame, and only the files of a share have them."""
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
    """Each chunk in slices of at most `ENRICHMENT_SLICE_ROWS` rows, each `stat_var` cell the
    bare dcid (`served_ids`), with the `stat_var` label and the enrichment columns of every
    role and facet appended (`enrichment_requests`): a role's label, its standard code and its system
    (`standard_code`), its place type as the graph reads it, and the party fields for the row's
    dataset and year (`fill_lookup_columns`), as a v1 mint fills them, and each facet's label
    (`_FacetLabels`), then the row's amounts where `enrichment` has them, and in the form of the
    files what the row is broken down by and the parts of its unit. A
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
            amounts = enrichment.amounts
            if amounts is not None:
                amounts = amounts.slice(written, len(table.rows))
                written += len(table.rows)
            yield labels.served(table, amounts)


@dataclass(frozen=True, slots=True)
class _Unit:
    """What a row states of its unit: the `text` of its cell, its `label` and its `money`."""

    text: str | None
    label: str | None
    money: tuple[object, ...]


class _FacetLabels:
    """The rows of one frame with the labels of their facet cells (`NAMED_FACETS`), and in the form
    of the files where the enrichment has `breakdowns`. What each distinct cell gives is built
    once."""

    def __init__(self, enrichment: CsvEnrichment) -> None:
        self._fields = enrichment.fields
        self._quotient_prices = enrichment.quotient_prices
        self._price_basis = enrichment.price_basis
        self._breakdowns = enrichment.breakdowns
        # Keyed by the cell's text, since a converted or composed cell can be a mapping.
        self._units: dict[tuple[str | None, object], _Unit] = {}

    def served(self, table: Table, amounts: pa.Table | None) -> Table:
        """`table`, a slice with its role columns filled, with the label column of each facet it
        has and its `amounts` appended, and each empty cell `None`."""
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
        """The graph name of the node `ref`, `None` for one named only by its id."""
        name = self._fields.get(ref, {}).get(LABEL_FIELD) if isinstance(ref, str) else None
        return None if name == ref else name

    def _unit(self, cell: UnitCell | None, stat_var: object) -> _Unit:
        text = served_unit_text(cell)
        if (found := self._units.get((text, stat_var))) is not None:
            return found
        # The basis is keyed by the frame's own cell, which has the prefix.
        basis = self._price_basis(f"{STAT_VAR_REF_PREFIX}{stat_var}")
        words = unit_words(cell, basis, self._name, quotient_prices=self._quotient_prices)
        label = None if words is None else words.label
        unit = (
            _Unit(text, label, ())
            if self._breakdowns is None
            else _Unit(
                unit_code(cell, basis),
                label,
                money_parts(cell, basis, quotient_prices=self._quotient_prices),
            )
        )
        self._units[text, stat_var] = unit
        return unit


@dataclass(frozen=True)
class Codebook:
    """A version's codebook: one entry per code the rows use, sorted by code, and the scan of
    its canonical frame (`TableScan`, over the role columns)."""

    codes: tuple[CodeEntry, ...]
    scan: TableScan


def codebook(frame_chunks: Iterator[Frame], enrichment: CsvEnrichment) -> bytes:
    """The codebook of the frame `frame_chunks` yields, as `codes.json`'s bytes: each code
    labelled and kinded from the graph fields the build read for the named files
    (`facts.read_entity_fields`), as `bundle_codes` reads a lookup's, and the scan the bundle
    documents the frame from. The code of a property is labelled as the files label it."""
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
            found = _unit_codes(chunk.table, enrichment.price_basis)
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
    """The codes the files give the units of `table` (`unit_code`), `None` where one is a quotient,
    which no list of codes names."""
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
    """The `formats` files of the frame `frame_chunks` yields, in memory, as
    `write_version_files` writes them."""
    enrichment = _in_file_form(frame_chunks, enrichment)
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
