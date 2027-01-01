"""Load and cache currency-conversion rate and deflator tables.

A table is everything one `StatVar` serves under its table provenance. Actuals are preferred over
`IMFProjection` rows. The version is a digest of the rows, and a request pins each table it uses, so
all its members convert against one version.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Literal, cast, override

import pyarrow as pa

from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.datacommons.sdmx.errors import SdmxQueryError
from dfo_data_tools.datacommons.sdmx.results import SdmxObservation
from dfo_data_tools.indexes.binding.release import bound_release_or_none
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.materialise.vocabulary.errors import (
    MaterialisationError,
    UpstreamResponseError,
    UpstreamVersionChangedError,
)

# Requests prefix statistical variables with `dcid:`. Graph and SDMX reads use bare dcids.
_STAT_VAR_REF_PREFIX = "dcid:"

_SUBJECT_ROLE = "observationAbout"

# SDMX marks projected rate facets with this method. Actual facets have `None` or another.
_PROJECTION_MEASUREMENT_METHOD = "IMFProjection"

_REFRESH_PROPERTY = "lastDataRefreshDate"

# The exchange rate of the US dollar must be one, or the table is refused.
_USD_ENTITY = "CurrencyUSD"

# Published rate ratios are rounded.
_USD_ANCHOR_RELATIVE_TOLERANCE = 1e-6

# Quarters, months and ranges fail admission.
_ANNUAL_TIME_PERIOD_RE = re.compile(r"^\d{4}$")

RateTableKind = Literal["exchange_rate", "deflator"]

RATE_TABLE_SCHEMA = pa.schema(
    [
        ("entity", pa.string()),
        ("year", pa.int32()),
        ("value", pa.float64()),
        ("facet", pa.string()),
    ]
)


class RateTableInvalidError(MaterialisationError):
    """501 `capability_unavailable` when a table lacks an annual period, has
    duplicate entity-year rows from its provenance, contains a non-finite or
    non-positive value, or an exchange-rate table fails the USD anchor check.
    It is also raised when the provenance has no `lastDataRefreshDate`, when
    the `StatVar` serves no entities, or when its entity list cannot fit one
    `/data` request. Every conversion reading that table then refuses with
    this code.
    """

    code = "capability_unavailable"
    status = 501

    def __init__(self, detail: str) -> None:
        super().__init__(detail, detail=detail)


@dataclass(frozen=True)
class RateTable:
    """IDs are bare dcids and rows are sorted by `(entity, year)` for deterministic bytes.
    `refresh_date` is the change signal.
    """

    kind: RateTableKind
    stat_var: str
    provenance_id: str
    version: str
    refresh_date: str
    table: pa.Table

    @cached_property
    def lookup(self) -> dict[tuple[str, int], tuple[float, str]]:
        entities = cast("list[str]", self.table["entity"].to_pylist())
        years = cast("list[int]", self.table["year"].to_pylist())
        values = cast("list[float]", self.table["value"].to_pylist())
        facets = cast("list[str]", self.table["facet"].to_pylist())
        return {
            (entity, year): (value, facet)
            for entity, year, value, facet in zip(entities, years, values, facets, strict=True)
        }

    @cached_property
    def entities(self) -> frozenset[str]:
        return frozenset(cast("list[str]", self.table["entity"].to_pylist()))


def _table_digest(table: pa.Table) -> str:
    rows = sorted(
        zip(
            table["entity"].to_pylist(),
            table["year"].to_pylist(),
            table["facet"].to_pylist(),
            table["value"].to_pylist(),
            strict=True,
        ),
        key=lambda row: (row[0], row[1], row[2]),
    )
    hasher = hashlib.sha256()
    for row in rows:
        hasher.update(json.dumps(list(row)).encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def _bound_import() -> str | None:
    release = bound_release_or_none()
    return release.imported_data if release is not None else None


class RateTableCache:
    """The key includes the bound release's import key, as a table re-imported on the day of an
    earlier import keeps its refresh date. The first admitted table for a key wins.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[tuple[str, str, str, str | None], RateTable] = {}

    def pinned(self, *, stat_var: str, provenance_id: str) -> RateTable | None:
        """The process cache pins nothing."""
        return None

    def get(self, *, stat_var: str, provenance_id: str, refresh_date: str) -> RateTable | None:
        key = (stat_var, provenance_id, refresh_date, _bound_import())
        with self._lock:
            return self._entries.get(key)

    def admit(self, table: RateTable) -> RateTable:
        key = (table.stat_var, table.provenance_id, table.refresh_date, _bound_import())
        with self._lock:
            return self._entries.setdefault(key, table)

    def for_request(self) -> RateTableCache:
        return RequestRateTables(self)


class RequestRateTables(RateTableCache):
    """The first table pinned for a pair wins, even if the provenance refreshes mid-request.
    `for_request` returns the view itself, so nested entry points share one scope.
    """

    def __init__(self, shared: RateTableCache) -> None:
        self._shared = shared
        self._lock = threading.Lock()
        self._pins: dict[tuple[str, str], RateTable] = {}

    @property
    def shared(self) -> RateTableCache:
        return self._shared

    @override
    def pinned(self, *, stat_var: str, provenance_id: str) -> RateTable | None:
        with self._lock:
            return self._pins.get((stat_var, provenance_id))

    @override
    def get(self, *, stat_var: str, provenance_id: str, refresh_date: str) -> RateTable | None:
        return self._shared.get(
            stat_var=stat_var, provenance_id=provenance_id, refresh_date=refresh_date
        )

    @override
    def admit(self, table: RateTable) -> RateTable:
        cached = self._shared.admit(table)
        with self._lock:
            return self._pins.setdefault((cached.stat_var, cached.provenance_id), cached)

    @override
    def for_request(self) -> RateTableCache:
        return self


def load_table(
    *,
    kind: RateTableKind,
    stat_var: str,
    provenance_id: str,
    sdmx: SdmxClient,
    graph: GraphReader,
    cache: RateTableCache,
    deadline: float | None = None,
) -> RateTable:
    """Load, validate and cache the whole table `stat_var` serves under `provenance_id`.

    A pinned table returns with no read. Both fetches sit between two refresh-date reads.
    """
    bare_stat_var = stat_var.removeprefix(_STAT_VAR_REF_PREFIX)
    pinned = cache.pinned(stat_var=bare_stat_var, provenance_id=provenance_id)
    if pinned is not None:
        return pinned
    before = _read_refresh_date(graph, provenance_id, deadline=deadline)
    if before is not None:
        cached = cache.get(stat_var=bare_stat_var, provenance_id=provenance_id, refresh_date=before)
        if cached is not None:
            return cache.admit(cached)

    def _fetch() -> tuple[SdmxObservation, ...]:
        return _fetch_rows(sdmx=sdmx, stat_var=bare_stat_var, deadline=deadline)

    rows, refresh_date = _admit_with_version_guard(
        graph=graph,
        provenance_id=provenance_id,
        before=before,
        fetch=_fetch,
        deadline=deadline,
    )
    table = _union_and_validate(
        rows, kind=kind, bare_stat_var=bare_stat_var, provenance_id=provenance_id
    )
    result = RateTable(
        kind=kind,
        stat_var=bare_stat_var,
        provenance_id=provenance_id,
        version=_table_digest(table),
        refresh_date=refresh_date,
        table=table,
    )
    return cache.admit(result)


def _read_refresh_date(
    graph: GraphReader, provenance_id: str, *, deadline: float | None
) -> str | None:
    arcs_by_id = graph.node_arcs_many(
        [provenance_id], properties=(_REFRESH_PROPERTY,), deadline=deadline
    )
    arcs = arcs_by_id.get(provenance_id)
    if arcs is None:
        return None
    values = arcs.get(_REFRESH_PROPERTY, ())
    return values[0] if values else None


def _admit_with_version_guard(
    *,
    graph: GraphReader,
    provenance_id: str,
    before: str | None,
    fetch: Callable[[], tuple[SdmxObservation, ...]],
    deadline: float | None,
) -> tuple[tuple[SdmxObservation, ...], str]:
    """Fetch and compare refresh dates, retrying once.

    A second mismatch raises `UpstreamVersionChangedError`. Matching `None` dates raise
    `RateTableInvalidError`, as the table has no cache key.
    """
    for _attempt in range(2):
        rows = fetch()
        after = _read_refresh_date(graph, provenance_id, deadline=deadline)
        if before == after:
            if after is None:
                raise RateTableInvalidError(
                    f"provenance {provenance_id!r} carries no lastDataRefreshDate; its "
                    "rate table cannot be versioned"
                )
            return rows, after
        before = after

    raise UpstreamVersionChangedError(
        f"provenance {provenance_id!r}'s lastDataRefreshDate changed while its rate "
        "table was loading, and the retry did not converge either"
    )


def _fetch_rows(
    *, sdmx: SdmxClient, stat_var: str, deadline: float | None
) -> tuple[SdmxObservation, ...]:
    """Raises `RateTableInvalidError` for no entity or too many for the URL budget, and
    `UpstreamResponseError` for another role shape.
    """
    availability = sdmx.availability(
        variables=[stat_var], component=_SUBJECT_ROLE, deadline=deadline
    )
    entities = availability.components.get(_SUBJECT_ROLE, ())
    if not entities:
        raise RateTableInvalidError(
            f"rate/deflator StatVar {stat_var!r} serves no {_SUBJECT_ROLE} entities"
        )
    try:
        result = sdmx.data(
            variables=[stat_var], entities={_SUBJECT_ROLE: list(entities)}, deadline=deadline
        )
    except SdmxQueryError as exc:
        raise RateTableInvalidError(
            f"rate/deflator StatVar {stat_var!r} serves {len(entities)} entities, which "
            f"no single /data request can carry: {exc}"
        ) from exc
    if result.roles != (_SUBJECT_ROLE,):
        raise UpstreamResponseError(
            f"rate/deflator StatVar {stat_var!r} returned entity roles {result.roles!r}, "
            "not the expected ('observationAbout',); this loader only handles a "
            "subject-only rate/deflator StatVar"
        )
    return result.rows


def _union_and_validate(
    rows: Sequence[SdmxObservation], *, kind: RateTableKind, bare_stat_var: str, provenance_id: str
) -> pa.Table:
    """Split out so a test can drive it over hand-built rows."""
    unioned = _union_facets(rows, bare_stat_var=bare_stat_var, provenance_id=provenance_id)
    return _validate_table(unioned, kind=kind)


@dataclass(frozen=True)
class _UnionedRow:
    entity: str
    year: int
    value: float
    facet: Literal["actual", "projected"]
    provenance: str | None


def _resolve_facet_duplicates(
    candidates: list[_UnionedRow], *, provenance_id: str
) -> list[_UnionedRow]:
    """Drops stale re-imports even without a current replacement. Duplicates are left to
    `_validate_table`.
    """
    return [row for row in candidates if row.provenance == provenance_id]


def _union_facets(
    rows: Sequence[SdmxObservation], *, bare_stat_var: str, provenance_id: str
) -> list[_UnionedRow]:
    """Actuals win over projections for each `(entity, year)`. Unexpected variables or a missing
    `observationAbout` raise `UpstreamResponseError`.
    """
    by_key: dict[tuple[str, int], dict[str, list[_UnionedRow]]] = {}
    for row in rows:
        if row.variable.removeprefix(_STAT_VAR_REF_PREFIX) != bare_stat_var:
            raise UpstreamResponseError(
                f"rate/deflator fetch for {bare_stat_var!r} returned a row for "
                f"variable {row.variable!r}"
            )
        entity = row.role_values.get(_SUBJECT_ROLE)
        if entity is None:
            raise UpstreamResponseError(
                f"rate/deflator fetch for {bare_stat_var!r} returned a row with no "
                "observationAbout role value"
            )
        value = row.value_as_float()
        if value is None:
            continue
        year = _parse_annual_year(row)
        facet: Literal["actual", "projected"] = (
            "projected" if row.measurement_method == _PROJECTION_MEASUREMENT_METHOD else "actual"
        )
        group = by_key.setdefault((entity, year), {"actual": [], "projected": []})
        group[facet].append(
            _UnionedRow(
                entity=entity, year=year, value=value, facet=facet, provenance=row.provenance
            )
        )

    unioned: list[_UnionedRow] = []
    for by_facet in by_key.values():
        actual = _resolve_facet_duplicates(by_facet["actual"], provenance_id=provenance_id)
        projected = _resolve_facet_duplicates(by_facet["projected"], provenance_id=provenance_id)
        if actual:
            unioned.extend(actual)
        else:
            unioned.extend(projected)
    return unioned


def _parse_annual_year(row: SdmxObservation) -> int:
    """The period check applies even when the cadence is absent."""
    if row.observation_period is not None and row.observation_period != "P1Y":
        raise RateTableInvalidError(
            f"non-annual period {row.observation_period!r} for entity "
            f"{row.role_values.get(_SUBJECT_ROLE)!r}, TIME_PERIOD {row.time_period!r}"
        )
    time_period = row.time_period
    if time_period is None or not _ANNUAL_TIME_PERIOD_RE.match(time_period):
        raise RateTableInvalidError(
            f"non-annual TIME_PERIOD {time_period!r} for entity "
            f"{row.role_values.get(_SUBJECT_ROLE)!r}"
        )
    return int(time_period)


def _validate_table(rows: Sequence[_UnionedRow], *, kind: RateTableKind) -> pa.Table:
    """Raises `RateTableInvalidError` for duplicate entity-years, non-finite or non-positive values,
    or an exchange-rate table without its USD anchor.
    """
    by_key: dict[tuple[str, int], list[_UnionedRow]] = {}
    for row in rows:
        by_key.setdefault((row.entity, row.year), []).append(row)

    for (entity, year), group in by_key.items():
        if len(group) > 1:
            raise RateTableInvalidError(
                f"duplicate entity-year: {len(group)} rows for entity {entity!r}, year {year}"
            )
        value = group[0].value
        if not math.isfinite(value) or value <= 0:
            raise RateTableInvalidError(
                f"non-finite or non-positive value {value!r} for entity {entity!r}, year {year}"
            )

    if kind == "exchange_rate":
        usd_rows = [row for row in rows if row.entity == _USD_ENTITY]
        if not usd_rows:
            raise RateTableInvalidError(
                f"missing USD anchor: no {_USD_ENTITY!r} row in the exchange-rate table"
            )
        for row in usd_rows:
            if not math.isclose(row.value, 1.0, rel_tol=_USD_ANCHOR_RELATIVE_TOLERANCE):
                raise RateTableInvalidError(
                    f"USD anchor {_USD_ENTITY!r} carries rate {row.value!r} in year "
                    f"{row.year}, not within {_USD_ANCHOR_RELATIVE_TOLERANCE!r} relative "
                    "tolerance of 1.0"
                )

    ordered = sorted(rows, key=lambda row: (row.entity, row.year))
    return pa.Table.from_pylist(
        [
            {"entity": row.entity, "year": row.year, "value": row.value, "facet": row.facet}
            for row in ordered
        ],
        schema=RATE_TABLE_SCHEMA,
    )
