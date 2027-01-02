"""Batch a role-bearing preview's per-pair reads into fewer SDMX requests.

`BulkPairSdmx` fetches the union of the planned reads and serves each read its rows, so materialise
sees the rows a separate request would return: SDMX filters variables, entities and facets as a
product and `LATEST` is per observation group. Any request the bulk rows cannot reproduce goes to
the wrapped client.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Generator, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Literal

import pyarrow as pa
import pyarrow.compute as pc

from dfo_apis.search.runtime.config import settings
from dfo_data_tools.datacommons.sdmx.client import (
    SdmxClient,
)
from dfo_data_tools.datacommons.sdmx.errors import (
    SdmxCapExceededError,
    SdmxClientError,
)
from dfo_data_tools.datacommons.sdmx.query import (
    Among,
    ContainedIn,
    EntityFilter,
)
from dfo_data_tools.datacommons.sdmx.results import VARIABLE_COLUMN, observation_schema

logger = logging.getLogger(__name__)

_FACET_COLUMN = "facetId"
_STAT_VAR_PREFIX = "dcid:"

type _Period = Literal["LATEST"] | tuple[str, ...] | None
type _Bound = tuple[tuple[str, tuple[str, ...]], ...]
type _Group = tuple[frozenset[str], frozenset[str]]


@dataclass(frozen=True)
class PlannedRead:
    """One variable read the preview will make. `periods` is None for every period."""

    variable: str
    bound: _Bound
    facet_ids: frozenset[str]
    declared_roles: frozenset[str]
    latest: bool
    elected_year: int | None = None
    periods: tuple[str, ...] | None = None

    @property
    def group(self) -> _Group:
        return self.declared_roles, frozenset(role for role, _dcids in self.bound)

    def requests(self, period: _Period) -> bool:
        """Under `latest` the read asks for `LATEST` or the one year its member elected."""
        if not self.latest:
            return period == self.periods
        if period == "LATEST":
            return True
        return self.elected_year is not None and period == (str(self.elected_year),)


@dataclass
class _Request:
    """`lock` makes the first read needing the request the only one to fetch."""

    reads: tuple[PlannedRead, ...]
    lock: threading.Lock = field(default_factory=threading.Lock)
    done: bool = False
    rows: _BulkRows | None = None


@dataclass(frozen=True)
class _BulkRows:
    roles: tuple[str, ...]
    table: pa.Table


def _period_key(time_period: Literal["LATEST"] | Sequence[str] | None) -> _Period:
    if time_period is None:
        return None
    if time_period == "LATEST":
        return "LATEST"
    return tuple(time_period)


def _bound_key(entities: Mapping[str, EntityFilter]) -> _Bound | None:
    """None for a containment filter, which no planned read sends."""
    bound: list[tuple[str, tuple[str, ...]]] = []
    for role, dcids in entities.items():
        if isinstance(dcids, ContainedIn):
            return None
        bound.append((role, dcids.members if isinstance(dcids, Among) else tuple(dcids)))
    return tuple(bound)


def _plan_requests(reads: Sequence[PlannedRead]) -> dict[tuple[str, _Bound], _Request]:
    """Split `reads` of one group into requests selecting exactly the required combinations.

    A request takes the union of dcids per role, so its reads may differ on one role only.
    """
    roles = [role for role, _dcids in reads[0].bound]
    best: dict[tuple[object, ...], list[PlannedRead]] | None = None
    for varying in roles or [None]:
        fixed = {
            r: tuple((role, dcids) for role, dcids in r.bound if role != varying) for r in reads
        }
        union: dict[tuple[object, str], set[str]] = {}
        for r in reads:
            dcids = dict(r.bound).get(varying, ())
            union.setdefault((fixed[r], r.variable), set()).update(dcids)
        split: dict[tuple[object, ...], list[PlannedRead]] = {}
        for r in reads:
            key = (fixed[r], frozenset(union[(fixed[r], r.variable)]))
            split.setdefault(key, []).append(r)
        if best is None or len(split) < len(best):
            best = split
    assert best is not None
    return {
        (r.variable, r.bound): request
        for members in best.values()
        for request in [_Request(tuple(members))]
        for r in members
    }


class BulkPairSdmx:
    """The materialise SDMX client for one preview, serving each read from a bulk request."""

    def __init__(
        self, inner: SdmxClient, reads: Sequence[PlannedRead], *, deadline: float | None
    ) -> None:
        self._inner = inner
        self._deadline = deadline
        self._reads = {(read.variable, read.bound): read for read in reads}
        self._requests: dict[tuple[_Group, _Period], dict[tuple[str, _Bound], _Request]] = {}
        self._lock = threading.Lock()

    def __getattr__(self, name: str) -> object:
        return getattr(self._inner, name)

    @contextmanager
    def stream_data_batches(
        self,
        *,
        variables: Sequence[str],
        entities: Mapping[str, EntityFilter],
        facet_ids: Sequence[str] | None = None,
        time_period: Literal["LATEST"] | Sequence[str] | None = None,
        roles: Sequence[str] | None = None,
        max_rows: int | None = None,
        max_bytes: int | None = None,
        deadline: float | None = None,
    ) -> Generator[tuple[tuple[str, ...], Iterator[pa.RecordBatch]]]:
        """Served from the bulk rows when a planned read makes this request, else by the wrapped
        client.

        A served read past `max_rows` raises `SdmxCapExceededError`, as its request would.
        """
        period = _period_key(time_period)
        bound = _bound_key(entities)
        read = (
            self._reads.get((variables[0], bound))
            if len(variables) == 1 and bound is not None
            else None
        )
        rows = (
            self._bulk_rows(read, period)
            if read is not None
            and roles is None
            and max_bytes is None
            and facet_ids
            and read.facet_ids.issuperset(facet_ids)
            and read.requests(period)
            else None
        )
        if rows is None:
            with self._inner.stream_data_batches(
                variables=variables,
                entities=entities,
                facet_ids=facet_ids,
                time_period=time_period,
                roles=roles,
                max_rows=max_rows,
                max_bytes=max_bytes,
                deadline=deadline,
            ) as streamed:
                yield streamed
            return
        assert read is not None and facet_ids  # `rows`
        selected = _select(rows, read.variable, bound=read.bound, facet_ids=facet_ids)
        if max_rows is not None and selected.num_rows > max_rows:
            raise SdmxCapExceededError(
                f"SDMX /data read exceeded the row cap of {max_rows} "
                f"(observed {selected.num_rows} rows)",
                cap_kind="rows",
                cap=max_rows,
                observed=selected.num_rows,
            )
        yield rows.roles, iter(selected.to_batches())

    def _bulk_rows(self, read: PlannedRead, period: _Period) -> _BulkRows | None:
        """None when the bulk read cannot serve. Only workers needing the same request wait on it."""
        key = (read.group, period)
        with self._lock:
            if key not in self._requests:
                self._requests[key] = _plan_requests(
                    [
                        r
                        for r in self._reads.values()
                        if r.group == read.group and r.requests(period)
                    ]
                )
            request = self._requests[key][(read.variable, read.bound)]
        with request.lock:
            if not request.done:
                request.rows = self._read_bulk(request.reads, period)
                request.done = True
            return request.rows

    def _read_bulk(self, reads: Sequence[PlannedRead], period: _Period) -> _BulkRows | None:
        variables = list(dict.fromkeys(r.variable for r in reads))
        entities: dict[str, set[str]] = {}
        for r in reads:
            for role, dcids in r.bound:
                entities.setdefault(role, set()).update(dcids)
        declared, filtered = reads[0].group
        started = time.monotonic()
        try:
            with self._inner.stream_data_batches(
                variables=variables,
                entities={role: sorted(dcids) for role, dcids in entities.items()},
                facet_ids=sorted({f for r in reads for f in r.facet_ids}),
                time_period=list(period) if isinstance(period, tuple) else period,
                max_rows=settings().sdmx_max_rows,
                max_bytes=settings().sdmx_max_bytes,
                deadline=self._deadline,
            ) as (roles, batches):
                table = pa.Table.from_batches(list(batches), schema=observation_schema(roles))
        except (SdmxClientError, TimeoutError):
            logger.warning(
                "bulk pair read of %d variables at %r failed; each read requests its own rows",
                len(variables),
                period,
                exc_info=True,
            )
            return None
        if set(roles) != declared or not filtered <= declared:
            logger.warning(
                "bulk pair read of %d variables at %r named roles %r for the declared %r "
                "filtered on %r; each read requests its own rows",
                len(variables),
                period,
                sorted(roles),
                sorted(declared),
                sorted(filtered),
            )
            return None
        if table[_FACET_COLUMN].null_count:
            logger.warning(
                "bulk pair read of %d variables at %r holds rows with no facet id; each read "
                "requests its own rows",
                len(variables),
                period,
            )
            return None
        logger.info(
            "bulk pair read of %d variables for %d reads at %r: %d rows, %.3fs",
            len(variables),
            len(reads),
            period,
            table.num_rows,
            time.monotonic() - started,
        )
        return _BulkRows(roles=tuple(roles), table=table)


def _select(rows: _BulkRows, variable: str, *, bound: _Bound, facet_ids: Sequence[str]) -> pa.Table:
    table = rows.table
    # A response states a variable bare or `dcid:`-prefixed.
    variables = pa.array([variable, f"{_STAT_VAR_PREFIX}{variable}"], type=pa.string())
    mask = pc.and_(
        pc.is_in(table[VARIABLE_COLUMN], value_set=variables),
        pc.is_in(table[_FACET_COLUMN], value_set=pa.array(list(facet_ids), type=pa.string())),
    )
    for role, dcids in bound:
        mask = pc.and_(
            mask, pc.is_in(table[role], value_set=pa.array(list(dcids), type=pa.string()))
        )
    return table.filter(mask)
