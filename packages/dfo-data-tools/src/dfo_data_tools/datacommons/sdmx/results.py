"""Typed results and parsers for SDMX-CSV 2.0.0 and SDMX-JSON structure 2.0.0."""

from __future__ import annotations

import csv
import io
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import IO, TYPE_CHECKING, cast

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pydantic

if TYPE_CHECKING:
    from _typeshed import WriteableBuffer

from dfo_data_tools.datacommons.sdmx.errors import SdmxResponseError

# Marks a missing dimension cell. Measure and attribute cells use `""`.
_NOT_APPLICABLE = "NotApplicable"

# Validated by column name, because deployments may omit a trailing `facetId`.
_HEADER_PREFIX = ("STRUCTURE", "STRUCTURE_ID", "ACTION", "variableMeasured")
_REQUIRED_TRAILING_COLUMNS = (
    "unit",
    "measurementMethod",
    "observationPeriod",
    "provenance",
    "TIME_PERIOD",
    "OBS_VALUE",
    "scalingFactor",
)
_OPTIONAL_TRAILING_COLUMNS = ("facetId",)
_TRAILING_COLUMNS = frozenset(_REQUIRED_TRAILING_COLUMNS + _OPTIONAL_TRAILING_COLUMNS)


VARIABLE_COLUMN = "variableMeasured"

# `NotApplicable` or an absent column is null, as is an empty role cell. Other empty cells stay
# `""`.
DIMENSION_COLUMNS = ("unit", "measurementMethod", "observationPeriod", "provenance", "TIME_PERIOD")

VALUE_COLUMN = "OBS_VALUE"

ATTRIBUTE_COLUMNS = ("scalingFactor", "facetId")

# The wire never sends this column; the dataset read fills it from `provenance`.
REPORTING_ORGANISATION_COLUMN = "reporting_organisation"


def observation_columns(roles: Sequence[str]) -> tuple[str, ...]:
    return (
        VARIABLE_COLUMN,
        *roles,
        *_REQUIRED_TRAILING_COLUMNS,
        *_OPTIONAL_TRAILING_COLUMNS,
        REPORTING_ORGANISATION_COLUMN,
    )


def observation_schema(roles: Sequence[str]) -> pa.Schema:
    return pa.schema([(name, pa.string()) for name in observation_columns(roles)])


def observed_value(cell: str | None) -> float | None:
    """The value of an `OBS_VALUE` cell, `None` when absent, empty or unparseable.

    NaN and the infinities parse, so they count as observations. Every reader must use this rule.
    """
    if not cell:
        return None
    try:
        return float(cell)
    except ValueError:
        return None


def is_observed(value: float | None) -> bool:
    return value is not None


@pydantic.dataclasses.dataclass(frozen=True)
class SdmxObservation:
    """One SDMX-CSV data row. Empty role cells are left out of `role_values`."""

    variable: str
    role_values: Mapping[str, str]
    unit: str | None
    measurement_method: str | None
    observation_period: str | None
    provenance: str | None
    time_period: str | None
    value: str
    scaling_factor: str | None
    facet_id: str | None

    def value_as_float(self) -> float | None:
        return observed_value(self.value)


@pydantic.dataclasses.dataclass(frozen=True)
class SdmxFacetAggregate:
    """Aggregate for one `facet_id`.

    For a `LATEST` read `row_count` counts series, otherwise observation rows, including rows with
    no period.
    """

    facet_id: str | None
    provenance: str | None
    unit: str | None
    measurement_method: str | None
    scaling_factor: str | None
    periods: tuple[str, ...]
    row_count: int


def aggregate_observations_by_facet(
    rows: Sequence[SdmxObservation],
) -> list[SdmxFacetAggregate]:
    """Group rows by `facet_id` in first-seen order.

    Raises:
        SdmxResponseError: a group disagrees on unit, method, provenance or scaling factor.
    """
    by_facet: dict[str | None, list[SdmxObservation]] = {}
    for row in rows:
        by_facet.setdefault(row.facet_id, []).append(row)

    aggregates: list[SdmxFacetAggregate] = []
    for facet_id, group in by_facet.items():
        _check_facet_consistency(facet_id, group)
        periods = tuple(sorted(row.time_period for row in group if row.time_period))
        aggregates.append(
            SdmxFacetAggregate(
                facet_id=facet_id,
                provenance=group[0].provenance,
                unit=group[0].unit,
                measurement_method=group[0].measurement_method,
                scaling_factor=group[0].scaling_factor,
                periods=periods,
                row_count=len(group),
            )
        )
    return aggregates


def _check_facet_consistency(facet_id: str | None, rows: list[SdmxObservation]) -> None:
    for field_name in ("unit", "measurement_method", "provenance", "scaling_factor"):
        values = {getattr(row, field_name) for row in rows}
        if len(values) > 1:
            raise SdmxResponseError(
                f"SDMX rows sharing facet_id {facet_id!r} disagree on "
                f"{field_name!r}: {sorted(v for v in values if v is not None)!r}"
            )


@pydantic.dataclasses.dataclass(frozen=True)
class SdmxDataResult:
    roles: tuple[str, ...]
    rows: tuple[SdmxObservation, ...]


@pydantic.dataclasses.dataclass(frozen=True)
class SdmxAvailabilityResult:
    """A parsed `/availability` response. `raw` is `{}` for merged chunks."""

    components: Mapping[str, tuple[str, ...]]
    raw: dict


def parse_data_csv(text: str) -> SdmxDataResult:
    """Parse a full SDMX-CSV `/data` body."""
    roles, rows = iter_data_csv_rows(io.StringIO(text))
    return SdmxDataResult(roles=roles, rows=tuple(rows))


def iter_data_csv_rows(lines: Iterable[str]) -> tuple[tuple[str, ...], Iterator[SdmxObservation]]:
    """Validate the header and return a lazy row iterator. `lines` must keep their terminators."""
    reader = csv.reader(lines)
    try:
        header = next(reader)
    except StopIteration:
        raise SdmxResponseError("SDMX-CSV response has no header row") from None

    roles = resolve_data_header(header)

    def _rows() -> Iterator[SdmxObservation]:
        for i, raw_row in enumerate(reader, start=1):
            yield _parse_row(header, roles, raw_row, row_index=i)

    return roles, _rows()


def resolve_data_header(header: Sequence[str]) -> tuple[str, ...]:
    """The entity-role columns of a validated header. `facetId` is optional."""
    if tuple(header[: len(_HEADER_PREFIX)]) != _HEADER_PREFIX:
        raise SdmxResponseError(f"unexpected SDMX-CSV header: {header!r}")

    rest = header[len(_HEADER_PREFIX) :]
    boundary = next((i for i, name in enumerate(rest) if name in _TRAILING_COLUMNS), len(rest))
    roles = tuple(rest[:boundary])
    trailing = rest[boundary:]

    unknown = [name for name in trailing if name not in _TRAILING_COLUMNS]
    if unknown:
        raise SdmxResponseError(
            f"unrecognized SDMX-CSV trailing column(s) {unknown!r} in {header!r}"
        )
    missing = [name for name in _REQUIRED_TRAILING_COLUMNS if name not in trailing]
    if missing:
        raise SdmxResponseError(
            f"SDMX-CSV header is missing required column(s) {missing!r}: {header!r}"
        )
    return roles


_MALFORMED_UTF8_MARKER = "invalid UTF8"

_EMPTY_CSV_MARKER = "Empty CSV file"

_NOT_APPLICABLE_SCALAR = pa.scalar(_NOT_APPLICABLE, type=pa.string())
_EMPTY_STRING_SCALAR = pa.scalar("", type=pa.string())
_NULL_STRING_SCALAR = pa.scalar(None, type=pa.string())


class _HeaderPeekReader(io.RawIOBase):
    """Validate the header before pyarrow consumes the stream, replaying bytes read past it."""

    def __init__(self, source: io.BufferedReader) -> None:
        self._source = source
        self._replay = b""

    def readable(self) -> bool:
        return True

    def peek_header(self) -> bytes:
        buf = bytearray()
        chunk = bytearray(io.DEFAULT_BUFFER_SIZE)
        while b"\n" not in buf:
            n = self._source.readinto(chunk)
            if not n:
                break
            buf += chunk[:n]
        newline_index = buf.find(b"\n")
        if newline_index == -1:
            self._replay = b""
            return bytes(buf)
        header_line = bytes(buf[: newline_index + 1])
        self._replay = bytes(buf[newline_index + 1 :])
        return header_line

    def readinto(self, buffer: WriteableBuffer, /) -> int:
        if self._replay:
            view = memoryview(buffer)
            chunk, self._replay = self._replay[: len(view)], self._replay[len(view) :]
            view[: len(chunk)] = chunk
            return len(chunk)
        return self._source.readinto(buffer)


def iter_data_csv_batches(
    source: io.RawIOBase, *, block_size: int = 1 << 20
) -> tuple[tuple[str, ...], Iterator[pa.RecordBatch]]:
    """Validate the header and return a lazy Arrow iterator under `observation_schema(roles)`.

    `source` is buffered because pyarrow takes a short read as a whole block, which could push a row
    over its two-block limit. A header-only body yields no batches.

    Raises:
        SdmxResponseError: empty input, malformed UTF-8, empty rows or wrong column count.
    """
    wrapper = _HeaderPeekReader(io.BufferedReader(source, buffer_size=block_size))
    header_line = wrapper.peek_header()
    if not header_line:
        raise SdmxResponseError("SDMX-CSV response has no header row")
    try:
        (header,) = csv.reader([header_line.decode("utf-8")])
    except UnicodeDecodeError as exc:
        raise SdmxResponseError(
            f"SDMX /data response body contained malformed UTF-8: {exc}"
        ) from exc
    roles = resolve_data_header(header)

    try:
        reader = pacsv.open_csv(
            # PyArrow reads any source with `readinto`, but its stub requires an `IO`.
            cast(IO[bytes], wrapper),
            read_options=pacsv.ReadOptions(
                column_names=header, use_threads=False, block_size=block_size
            ),
            parse_options=pacsv.ParseOptions(
                newlines_in_values=True,
                # Retain blank records for explicit validation.
                ignore_empty_lines=False,
            ),
            convert_options=pacsv.ConvertOptions(
                column_types={name: pa.string() for name in header},
                strings_can_be_null=False,
            ),
        )
    except pa.ArrowInvalid as exc:
        # A header-only body has no bytes for `open_csv()` to buffer and yields zero batches.
        if _EMPTY_CSV_MARKER in str(exc):
            return roles, iter(())
        raise SdmxResponseError(_batch_error_message(str(exc), rows_yielded=0)) from exc

    def _batches() -> Iterator[pa.RecordBatch]:
        rows_yielded = 0
        while True:
            try:
                batch = reader.read_next_batch()
            except StopIteration:
                return
            except pa.ArrowInvalid as exc:
                raise SdmxResponseError(
                    _batch_error_message(str(exc), rows_yielded=rows_yielded)
                ) from exc
            _reject_empty_records(batch, rows_yielded=rows_yielded)
            rows_yielded += batch.num_rows
            yield _contract_batch(batch, roles)

    return roles, _batches()


def _reject_empty_records(batch: pa.RecordBatch, *, rows_yielded: int) -> None:
    empty = pc.equal(batch.column(0), _EMPTY_STRING_SCALAR)
    for column in batch.columns[1:]:
        matches = pc.equal(column, _EMPTY_STRING_SCALAR)
        empty = pc.and_(empty, matches)
    if pc.any(empty).as_py():
        offset = pc.index(empty, True).as_py()
        assert offset is not None
        row_index = rows_yielded + offset + 1
        raise SdmxResponseError(f"SDMX-CSV data row {row_index} is empty")


def _batch_error_message(message: str, *, rows_yielded: int) -> str:
    """Column-count errors name the batch's start row, since PyArrow gives no row number."""
    if _MALFORMED_UTF8_MARKER in message:
        return f"SDMX /data response body contained malformed UTF-8: {message}"
    return (
        "SDMX /data response body has a malformed row in the batch after "
        f"data row {rows_yielded}: {message}"
    )


def _contract_batch(batch: pa.RecordBatch, roles: tuple[str, ...]) -> pa.RecordBatch:
    schema = observation_schema(roles)
    sentinel_mapped = frozenset((*roles, *DIMENSION_COLUMNS))
    empty_mapped = frozenset((*roles, *ATTRIBUTE_COLUMNS))
    names = frozenset(batch.schema.names)
    arrays = []
    for name in schema.names:
        if name not in names:
            arrays.append(pa.nulls(batch.num_rows, type=pa.string()))
            continue
        column = batch.column(name)
        if name in sentinel_mapped:
            column = pc.if_else(
                pc.equal(column, _NOT_APPLICABLE_SCALAR),
                _NULL_STRING_SCALAR,
                column,
            )
        if name in empty_mapped:
            column = pc.if_else(
                pc.equal(column, _EMPTY_STRING_SCALAR),
                _NULL_STRING_SCALAR,
                column,
            )
        arrays.append(column)
    return pa.RecordBatch.from_arrays(arrays, schema=schema)


def _parse_row(
    header: list[str], roles: tuple[str, ...], raw_row: list[str], *, row_index: int
) -> SdmxObservation:
    try:
        row = dict(zip(header, raw_row, strict=True))
    except ValueError:
        raise SdmxResponseError(
            f"SDMX-CSV data row {row_index} has {len(raw_row)} column(s), expected {len(header)}"
        ) from None
    role_values = {role: row[role] for role in roles if row[role] not in (_NOT_APPLICABLE, "")}
    dimensions = {name: _none_if_na(row.get(name)) for name in DIMENSION_COLUMNS}
    attributes = {name: row.get(name) or None for name in ATTRIBUTE_COLUMNS}
    return SdmxObservation(
        variable=row[VARIABLE_COLUMN],
        role_values=role_values,
        unit=dimensions["unit"],
        measurement_method=dimensions["measurementMethod"],
        observation_period=dimensions["observationPeriod"],
        provenance=dimensions["provenance"],
        time_period=dimensions["TIME_PERIOD"],
        value=row.get(VALUE_COLUMN) or "",
        scaling_factor=attributes["scalingFactor"],
        facet_id=attributes["facetId"],
    )


def _none_if_na(value: str | None) -> str | None:
    return None if value is None or value == _NOT_APPLICABLE else value


def _as_list(value: object, *, field: str) -> list:
    if not isinstance(value, list):
        raise SdmxResponseError(
            f"SDMX availability response {field!r} is not a JSON array: {value!r}"
        )
    return value


def _as_dict(value: object, *, field: str) -> dict:
    if not isinstance(value, dict):
        raise SdmxResponseError(
            f"SDMX availability response {field!r} entry is not a JSON object: {value!r}"
        )
    return value


def _require_key(container: dict, key: str, *, field: str) -> object:
    """Absence of a required key means a malformed response, even when there is no data."""
    if key not in container:
        raise SdmxResponseError(f"SDMX availability response is missing required field {field!r}")
    return container[key]


def parse_availability_json(body: dict) -> SdmxAvailabilityResult:
    """Parse an SDMX-JSON 2.0.0 `/availability` body.

    Missing `omitempty` collections mean empty results. Exclusions (`include: false`) are
    unsupported.

    Raises:
        SdmxResponseError: the body does not match the schema.
    """
    if not isinstance(body, dict):
        raise SdmxResponseError(f"SDMX availability response body is not a JSON object: {body!r}")
    data = _require_key(body, "data", field="data")
    if not isinstance(data, dict):
        raise SdmxResponseError(f"SDMX availability response 'data' is not a JSON object: {data!r}")

    components: dict[str, list[str]] = {}
    seen: dict[str, set[str]] = {}
    data_constraints_raw = _require_key(data, "dataConstraints", field="data.dataConstraints")
    constraints = _as_list(data_constraints_raw, field="data.dataConstraints")
    for raw_constraint in constraints:
        constraint = _as_dict(raw_constraint, field="dataConstraints[]")
        regions = _as_list(constraint.get("cubeRegions", []), field="cubeRegions")
        for raw_region in regions:
            region = _as_dict(raw_region, field="cubeRegions[]")
            key_values = _as_list(region.get("keyValues", []), field="keyValues")
            if region.get("include", True) is False:
                excluded_ids = [kv.get("id") for kv in key_values if isinstance(kv, dict)]
                raise SdmxResponseError(
                    "SDMX availability response cube region has include=false "
                    f"(component(s): {excluded_ids!r}); exclusion semantics are not "
                    "supported by this client"
                )
            for raw_key_value in key_values:
                key_value = _as_dict(raw_key_value, field="keyValues[]")
                component_id = key_value.get("id")
                if not component_id:
                    continue
                if not isinstance(component_id, str):
                    raise SdmxResponseError(
                        f"SDMX availability response keyValues[].id is not a string: "
                        f"{component_id!r}"
                    )
                if key_value.get("include", True) is False:
                    raise SdmxResponseError(
                        f"SDMX availability response component {component_id!r} has "
                        "include=false; exclusion semantics are not supported by this client"
                    )
                bucket = components.setdefault(component_id, [])
                bucket_seen = seen.setdefault(component_id, set())
                values = _as_list(key_value.get("values", []), field="keyValues[].values")
                for raw_value in values:
                    value = raw_value.get("value") if isinstance(raw_value, dict) else raw_value
                    if not isinstance(value, str):
                        raise SdmxResponseError(
                            f"SDMX availability response component {component_id!r} has "
                            f"a non-string value: {raw_value!r}"
                        )
                    if value not in bucket_seen:
                        bucket_seen.add(value)
                        bucket.append(value)
    return SdmxAvailabilityResult(
        components={component_id: tuple(values) for component_id, values in components.items()},
        raw=body,
    )
