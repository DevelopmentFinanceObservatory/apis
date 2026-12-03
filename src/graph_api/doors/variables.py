"""Serve `GET /api/graph/variables`, every StatVar Search serves, one item per StatVar.

The list is the set `GET /api/search/catalogue` counts as `indicators`
(`series_coverage.served_variables.served_variables`): the variables the origin catalogue lists
under the DFO, base Data Commons and UN System origins, and the coverage variables with an
observation on a facet of an admitted provenance, less the withheld ones. Its unfiltered `total`
is that count for the catalogue build and graph release the request binds.

Each item, from `series_coverage.served_variables.variable_rows`, holds the StatVar's dcid
(`ref`), its `label`, the origin groups serving it (`origins`: `dfo`, `data_commons`, `un`), the
source-index entries holding it (`datasets`), each a ref `GET /api/graph/sources` lists and
`dataset=` accepts, and the sources `GET /api/graph/sources` lists those entries under
(`sources`), each a value `source=` accepts. Labels come from memory, with no graph read: the UN tables' names for a UN
variable, else the bound release's or the arc tables' (`Catalogue.held_arcs`). A label is
`null` where its owner holds no name, and where no in-memory table holds the variable, such as
a coverage variable no arc table names. The second kind adds the permanent gap
`labels_not_held` to every page, filtered or not: it describes the build, as the Parquet
table's `gaps` metadata does, so a filtered page carries it exactly when the unfiltered list does.

Three filters narrow the list, and combine:

- `origin`: one origin group, `dfo`, `data_commons` or `un`. With the UN origin off,
  `origin=un` answers no items with `complete: false`, `total: null` and the gap
  `origin_not_served`, since Search would serve UN variables with it on.
- `source`: a source dcid `GET /api/graph/sources` lists; keeps the variables naming it in
  `sources`, those held by any of its Datasets.
- `dataset`: a source-index entry; keeps the variables naming it. A base Data Commons Dataset
  holds the variables with data at the catalogue's scan places, which can be fewer than the
  graph holds for that Dataset. A DFO Dataset holds the variables
  `GET /api/graph/node/{dcid}/members?relation=variables` lists for it, and the coverage
  variables on its facets.

The rows are built once per catalogue build, graph release, coverage build, code index and UN
switch, on a worker thread, with the source index lists they read (`_catalogue_lists`).
Concurrent requests under one key share one build, and only the build holds a thread
(`_Latest`). The builds of the last two keys asked for are kept, so during a swap the requests
still bound to the old builds and those bound to the new ones each find theirs; a third key
drops the oldest finished build and never one still running. A failed build is dropped with
the locals its traceback held. A live surface builds the rows of the stamp it binds at
startup (`warm_variables`); a later stamp builds on its first request.

The build also groups the rows by origin group, dataset and source. A filtered list starts
from the smallest group a filter names, and the `_SELECTIONS_KEPT` lists asked for most
recently are kept with their gaps. Each page is selected, assembled as plain JSON, hashed and
gzip-encoded on a worker thread, so the event loop only sends it. A page holds `VARIABLES_PAGE_DEFAULT`
items unless `limit` asks for up to `VARIABLES_PAGE_MAX`, in dcid order. The cursor
(`graph_api.cursor`) is bound to the filters and continues after the last item's dcid, so a
page read after a rebuild repeats no item and skips none present in both builds; `built_from`
names the builds each page read, so a client can tell a list read across two. `complete` is
true when the page ends a whole list, and `total` is the list's length, `null` where the list
is partial.

Refusals: 400 `request_invalid` at `/origin` for an origin outside the three groups, at
`/limit` for a limit outside 1 to `VARIABLES_PAGE_MAX`, at `/cursor` for a cursor that does not
decode or was issued under other filters, and at `/dataset` for a member provenance of a
Dataset, naming the Dataset. 404 `node_not_held` at `/source` or `/dataset` for a source or
entry the catalogue does not list. A deployment whose catalogue is not a loaded
`CatalogueSnapshot` holds no tables to list from and refuses 404 `not_found` with the cause
`origin_not_served`, as the schema door's origin usage routes do.

Every page answers `public, max-age=300` with an `ETag` (`gapped_public_json`), since each of
its gaps is permanent.

The whole unfiltered list is also one Parquet file (`graph_api.variables_table`), built with the
rows and held in memory beside them, gzip-encoded where gzip saves bytes:

- `GET /api/graph/variables/table` answers 303 to `/api/graph/variables/table/{digest}`, the
  sha256 hex of the identity Parquet bytes, with `public, max-age=60`, so a client learns a new
  build within a minute.
- `GET /api/graph/variables/table/{digest}` answers the file as `application/vnd.apache.parquet`
  with `public, max-age=31536000, immutable` and a strong `ETag`, as each digest names one body
  for good. A digest this instance does not hold, such as one a superseded build gave, answers
  404 `not_found`; a client then follows the 303 again for the current digest. Identical rows
  give identical bytes on every instance of one image, so a digest one instance gave serves on
  another bound to the same builds.

Clients filter the table themselves: `origins`, `datasets` and `sources` hold what `origin`,
`dataset` and `source` match on the JSON route. The file's key-value metadata carries the
unfiltered list's `gaps`, its `built_from`, and `origins_served`, a JSON array of the origin
groups the deployment serves. With the UN origin off, `origins_served` holds no `un`, and a
client filtering the table to `un` answers as `origin=un` does here: no rows, incomplete,
with the gap `origin_not_served`.
"""

from __future__ import annotations

import asyncio
import bisect
import contextvars
import hashlib
import logging
import threading
import time
import traceback
from collections import OrderedDict, defaultdict
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Annotated, NamedTuple

from fastapi import APIRouter, Query, Request, Response
from pydantic import ConfigDict, Field

from code_index.query import CodeIndex
from code_index.shared import get_index
from dfo_platform import ProblemSpec
from dfo_platform.compression import EncodedJSON, encode_json
from dfo_platform.doors import DoorContribution, path_registry_endpoints
from dfo_platform.problem import Cause
from dfo_platform.static_response import FrozenBody, freeze_public_body
from dfo_platform.wire import ResponseModel
from graph_api import cursor
from graph_api.deps import GraphDepsDep
from graph_api.doors.members import ListRequestInvalid, _catalogue_lists
from graph_api.node_models import BuiltFromTable
from graph_api.variables_table import TABLE_MEDIA_TYPE, encode_table
from graph_release.context import served_origin_key
from origin_catalogue import CatalogueSnapshot, current_catalogue, entry_ref
from series_coverage.served_variables import (
    ORIGIN_GROUPS,
    OriginGroup,
    VariableRow,
    variable_rows,
)
from series_coverage.shared import CoverageSnapshot, ServedCoverage

logger = logging.getLogger(__name__)

VARIABLES_PAGE_MAX = 5000
VARIABLES_PAGE_DEFAULT = 1000

_PATH = "/api/graph/variables"
_TABLE_PATH = "/api/graph/variables/table"
_TABLE_REDIRECT_CACHE = "public, max-age=60"
_TABLE_CACHE = "public, max-age=31536000, immutable"
_ORIGIN_NOT_SERVED = "origin_not_served"
_LABELS_NOT_HELD = "labels_not_held"
_PAGE_CACHE = "public, max-age=300"
_SELECTIONS_KEPT = 64
_BUILDS_KEPT = 2


class VariableItem(ResponseModel):
    """One StatVar Search serves."""

    model_config = ConfigDict(title="GraphVariableItem")

    ref: str = Field(description="the StatVar's dcid")
    label: str | None = Field(
        description="the StatVar's name; null where its owner holds none or no table holds it"
    )
    origins: list[OriginGroup] = Field(description="the origin groups serving the StatVar")
    datasets: list[str] = Field(
        description="the source-index entries holding the StatVar, each a value `dataset` takes"
    )
    sources: list[str] = Field(
        description="the sources listing any of the StatVar's datasets, each a value `source` takes"
    )


class VariablesPage(ResponseModel):
    """One page of `GET /api/graph/variables`."""

    model_config = ConfigDict(title="GraphVariablesPage")

    items: list[VariableItem]
    next_cursor: str | None = Field(
        description="the cursor for the next page; null when this page ends the list"
    )
    complete: bool = Field(description="whether the walk reached the end of a whole list")
    total: int | None = Field(description="the list's length; null where the list is partial")
    gaps: list[str] = Field(description="the code of each way the list or its labels fall short")
    built_from: dict[BuiltFromTable, str] = Field(
        description="the build of each table the list read"
    )


class VariablesNotServed(Exception):
    """The bound catalogue is not a loaded `CatalogueSnapshot`, so it holds no tables to list
    StatVars from. The door refuses 404 `not_found`."""

    def __init__(self) -> None:
        super().__init__("this deployment holds no origin catalogue to list StatVars from")


class TableNotHeld(Exception):
    """A table digest names no body this instance holds, such as one a superseded build gave.
    The door refuses 404 `not_found`; the client follows `GET /api/graph/variables/table` again
    for the current digest."""

    def __init__(self, digest: str) -> None:
        super().__init__(
            f"this instance holds no variables table {digest!r}; "
            f"GET {_TABLE_PATH} redirects to the current one"
        )


class FilterNotHeld(Exception):
    """A `source` or `dataset` filter names nothing the catalogue lists. The door refuses 404
    `node_not_held` at `pointer`."""

    def __init__(self, pointer: str, dcid: str) -> None:
        super().__init__(f"the origin catalogue lists no {pointer.lstrip('/')} {dcid!r}")
        self.pointer = pointer


class _ListingKey(NamedTuple):
    """What the rows depend on: the catalogue build, the bound release (its DFO arcs label the
    DFO variables), the coverage build, the code index and the UN switch."""

    catalogue: str
    release: str
    coverage: str
    code_index: str
    un_system_enabled: bool


type _Filters = tuple[OriginGroup | None, str | None, str | None]


class _Selection(NamedTuple):
    """The rows one filter tuple keeps, in dcid order, the page's gaps, and whether the rows are
    the whole list the filters name."""

    rows: tuple[VariableRow, ...]
    gaps: tuple[str, ...]
    whole: bool = True


@dataclass(slots=True)
class _Variables:
    """Every served StatVar's row in dcid order, the rows of each origin group, dataset and
    source, the gaps of the unfiltered list (every filtered page carries them), the sources and entries the source
    index lists, the Parquet table of every row and the sha256 hex of its identity bytes, and
    the filtered lists asked for most recently."""

    rows: tuple[VariableRow, ...]
    by_group: dict[OriginGroup, tuple[VariableRow, ...]]
    by_dataset: dict[str, tuple[VariableRow, ...]]
    by_source: dict[str, tuple[VariableRow, ...]]
    gaps: tuple[str, ...]
    sources: frozenset[str]
    entries: frozenset[str]
    table: FrozenBody
    digest: str
    selections: OrderedDict[_Filters, _Selection] = field(default_factory=OrderedDict)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def select(self, filters: _Filters) -> _Selection:
        """The rows `filters` keep and their gaps, kept for the next page of the same walk.
        Blocks on a scan of up to every row, so callers run it off the event loop."""
        with self.lock:
            if (found := self.selections.get(filters)) is not None:
                self.selections.move_to_end(filters)
                return found
        selection = self._scan(filters)
        with self.lock:
            self.selections[filters] = selection
            self.selections.move_to_end(filters)
            while len(self.selections) > _SELECTIONS_KEPT:
                self.selections.popitem(last=False)
        return selection

    def _scan(self, filters: _Filters) -> _Selection:
        """Start from the smallest group a filter names and keep the rows the others match."""
        origin, source, dataset = filters
        groups = [
            (rows, name)
            for rows, name in (
                (self.by_dataset.get(dataset, ()) if dataset is not None else None, "dataset"),
                (self.by_source.get(source, ()) if source is not None else None, "source"),
                (self.by_group[origin] if origin is not None else None, "origin"),
            )
            if rows is not None
        ]
        if not groups:
            rows, start = self.rows, None
        else:
            rows, start = min(groups, key=lambda group: len(group[0]))
        if origin is not None and start != "origin":
            rows = tuple(row for row in rows if origin in row.origins)
        if source is not None and start != "source":
            rows = tuple(row for row in rows if source in row.sources)
        if dataset is not None and start != "dataset":
            rows = tuple(row for row in rows if dataset in row.datasets)
        return _Selection(rows=rows, gaps=self.gaps)


@dataclass(frozen=True, slots=True)
class _Bound:
    """What one request binds: the catalogue, coverage and code index the rows read, the key
    naming them, and the builds `built_from` names."""

    catalogue: CatalogueSnapshot
    coverage: CoverageSnapshot
    index: CodeIndex
    key: _ListingKey
    built_from: dict[BuiltFromTable, str]


def _bind(served: ServedCoverage) -> _Bound:
    """The builds the request binds, its coverage from `served`. Refuses `VariablesNotServed`
    where the catalogue is no loaded `CatalogueSnapshot`."""
    catalogue = current_catalogue()
    if not isinstance(catalogue, CatalogueSnapshot):
        raise VariablesNotServed()
    index = get_index()
    coverage = served.snapshot()
    return _Bound(
        catalogue=catalogue,
        coverage=coverage,
        index=index,
        key=_ListingKey(
            catalogue=catalogue.build_id,
            release=served_origin_key(),
            coverage=coverage.manifest.build_id,
            code_index=index.stamp.content_hash,
            un_system_enabled=catalogue.un_system_enabled,
        ),
        built_from={
            "origin_catalogue": catalogue.build_id,
            "coverage_index": coverage.manifest.build_id,
            "code_index": index.stamp.content_hash,
        },
    )


def _build(bound: _Bound) -> _Variables:
    """The rows, groups and table of the builds `bound` names. Runs on a worker thread in the
    request's context, so the source index lists read the catalogue the request binds."""
    started = time.monotonic()
    catalogue = bound.catalogue
    lists = _catalogue_lists(catalogue.build_id)
    dataset_sources: dict[str, list[str]] = {}
    for source, datasets in lists.datasets_by_source.items():
        for dataset in datasets:
            dataset_sources.setdefault(dataset.ref, []).append(source)
    built = variable_rows(
        catalogue=catalogue,
        coverage=bound.coverage.index,
        index=bound.index,
        dataset_sources=dataset_sources,
    )
    by_group: dict[OriginGroup, list[VariableRow]] = {group: [] for group in ORIGIN_GROUPS}
    by_dataset: dict[str, list[VariableRow]] = defaultdict(list)
    by_source: dict[str, list[VariableRow]] = defaultdict(list)
    unlabelled: set[str] = set()
    for row in built.rows:
        for group in row.origins:
            by_group[group].append(row)
        for dataset in row.datasets:
            by_dataset[dataset].append(row)
        for source in row.sources:
            by_source[source].append(row)
        # Only a row with no label can be one no table holds.
        if (
            row.label is None
            and catalogue.un_variable(row.ref) is None
            and catalogue.held_arcs(row.ref) is None
        ):
            unlabelled.add(row.ref)
    rows_built = time.monotonic()
    gaps = (_LABELS_NOT_HELD,) if unlabelled else ()
    sources = frozenset(lists.datasets_by_source)
    entries = frozenset(lists.provenances_by_dataset)
    body = encode_table(
        built.rows,
        built_from=bound.built_from,
        gaps=gaps,
        origins_served=tuple(
            group for group in ORIGIN_GROUPS if group != "un" or catalogue.un_system_enabled
        ),
        # The refs `_check_filters` accepts, from the sets `_Variables` holds for it.
        sources_held=sources,
        datasets_held=entries | by_dataset.keys(),
    )
    table = freeze_public_body(body, media_type=TABLE_MEDIA_TYPE, cache_control=_TABLE_CACHE)
    logger.info(
        "served variables under catalogue %s took %d ms: %d rows, %d unlabelled, rows %d ms, "
        "table %d ms, %d bytes, %d gzip",
        catalogue.build_id,
        round((time.monotonic() - started) * 1_000),
        len(built.rows),
        len(unlabelled),
        round((rows_built - started) * 1_000),
        round((time.monotonic() - rows_built) * 1_000),
        len(body),
        len(table.gzip) if table.gzip is not None else len(body),
    )
    return _Variables(
        rows=built.rows,
        by_group={group: tuple(rows) for group, rows in by_group.items()},
        by_dataset={dataset: tuple(rows) for dataset, rows in by_dataset.items()},
        by_source={source: tuple(rows) for source, rows in by_source.items()},
        gaps=gaps,
        sources=sources,
        entries=entries,
        table=table,
        digest=hashlib.sha256(body).hexdigest(),
    )


class _Latest:
    """The builds of the last `_BUILDS_KEPT` keys asked for, finished or running, in the order
    first asked. The first request under a key starts its build on a worker thread; every
    request under the key awaits the same future, so concurrent requests share one build and
    only the build holds a thread.

    A new key drops the oldest finished build past the limit and never a running one, so during
    a swap a request still bound to the old builds cannot evict the new build while it runs. A
    failed build, or one whose thread does not start, fails its future and is dropped at once,
    with the locals of its traceback's frames cleared, so it pins no rows; the next request
    under its key builds again."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[_ListingKey, Future[_Variables]] = {}

    def peek(self, key: _ListingKey) -> _Variables | None:
        """The rows built under `key`, where its build has finished."""
        future = self._entries.get(key)
        if future is None or not future.done() or future.exception() is not None:
            return None
        return future.result()

    async def get(self, key: _ListingKey, build: Callable[[], _Variables]) -> _Variables:
        """The rows built under `key`, joining its build or starting one."""
        with self._lock:
            future = self._entries.get(key)
            started = future is None
            if future is None:
                future = Future()
                # A running future refuses `cancel`, so a request that goes away while it waits
                # leaves the build to the others.
                future.set_running_or_notify_cancel()
                self._entries[key] = future
                self._trim()
        if started:
            context = contextvars.copy_context()
            # The thread completes the future whatever becomes of this request.
            thread = threading.Thread(
                target=context.run,
                args=(self._run, key, future, build),
                name="graph-variables-build",
                daemon=True,
            )
            try:
                thread.start()
            except BaseException as exc:
                self._fail(key, future, exc)
        return await asyncio.wrap_future(future)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def _run(
        self, key: _ListingKey, future: Future[_Variables], build: Callable[[], _Variables]
    ) -> None:
        try:
            result = build()
        except BaseException as exc:
            self._fail(key, future, exc)
            return
        future.set_result(result)
        with self._lock:
            self._trim()

    def _fail(self, key: _ListingKey, future: Future[_Variables], exc: BaseException) -> None:
        with self._lock:
            if self._entries.get(key) is future:
                del self._entries[key]
        seen: set[int] = set()
        chained: BaseException | None = exc
        while chained is not None and id(chained) not in seen:
            seen.add(id(chained))
            if chained.__traceback__ is not None:
                traceback.clear_frames(chained.__traceback__)
            chained = chained.__cause__ or chained.__context__
        future.set_exception(exc)

    def _trim(self) -> None:
        """Drop the oldest finished builds past `_BUILDS_KEPT`. Holds `_lock`."""
        while len(self._entries) > _BUILDS_KEPT:
            oldest = next((key for key, f in self._entries.items() if f.done()), None)
            if oldest is None:
                return
            del self._entries[oldest]


_LATEST = _Latest()


async def _variables(bound: _Bound) -> _Variables:
    """The rows and table of the builds `bound` names, built once per key."""
    found = _LATEST.peek(bound.key)
    if found is not None:
        return found
    return await _LATEST.get(bound.key, lambda: _build(bound))


async def warm_variables(coverage: ServedCoverage) -> None:
    """Build the rows and table of the builds the caller binds, with `coverage` the surface
    serves, so the first request finds them. A request that arrives during the build joins
    it. A failure logs, and the first request builds again."""
    started = time.monotonic()
    try:
        await _variables(_bind(coverage))
    except VariablesNotServed:
        return
    except Exception:
        logger.warning("Graph variables warm-up failed", exc_info=True)
    else:
        logger.info("Graph variables warm-up built in %.2f s", time.monotonic() - started)


def _origin(value: str | None) -> OriginGroup | None:
    if value is None:
        return None
    for group in ORIGIN_GROUPS:
        if value == group:
            return group
    raise ListRequestInvalid("/origin", f"origin must be one of {', '.join(ORIGIN_GROUPS)}")


def _check_filters(
    catalogue: CatalogueSnapshot, variables: _Variables, source: str | None, dataset: str | None
) -> None:
    """Refuse a `source` the source index does not list, 404, and a `dataset` that is no
    source-index entry: 400 naming the entry for a member provenance of one, 404 for anything
    else."""
    if source is not None and source not in variables.sources:
        raise FilterNotHeld("/source", source)
    if dataset is None or dataset in variables.by_dataset or dataset in variables.entries:
        return
    row = catalogue.provenance(dataset)
    if row is not None and (entry := entry_ref(row)) != dataset:
        raise ListRequestInvalid(
            "/dataset", f"{dataset!r} is a member of {entry!r}; its variables are listed under it"
        )
    raise FilterNotHeld("/dataset", dataset)


def _page(
    rows: tuple[VariableRow, ...], binding: cursor.Binding, after: str | None, limit: int
) -> tuple[tuple[VariableRow, ...], str | None]:
    """The rows that follow the cursor `after`, and the cursor past them."""
    start = 0
    if after is not None:
        try:
            position = cursor.decode(after, binding)
        except cursor.CursorInvalid as exc:
            raise ListRequestInvalid("/cursor", str(exc)) from None
        start = bisect.bisect_right(rows, position.dcid, key=lambda row: row.ref)
    page = rows[start : start + limit]
    next_cursor = None
    if start + limit < len(rows):
        last = page[-1].ref
        next_cursor = cursor.encode(binding, cursor.Position(key=last, dcid=last))
    return page, next_cursor


def _page_json(
    variables: _Variables,
    filters: _Filters,
    *,
    origin_served: bool,
    binding: cursor.Binding,
    after: str | None,
    limit: int,
    built_from: dict[BuiltFromTable, str],
    accept_encoding: str,
) -> EncodedJSON:
    """The page body of `VariablesPage`'s shape as plain JSON, encoded and gzip-encoded for
    `accept_encoding`. Runs on a worker thread: it may scan every row, and the body of 5,000
    items is about 2 MB."""
    if origin_served:
        selection = variables.select(filters)
    else:
        selection = _Selection(rows=(), gaps=(_ORIGIN_NOT_SERVED,), whole=False)
    rows, next_cursor = _page(selection.rows, binding, after, limit)
    payload = {
        "items": [
            {
                "ref": row.ref,
                "label": row.label,
                "origins": list(row.origins),
                "datasets": list(row.datasets),
                "sources": list(row.sources),
            }
            for row in rows
        ],
        "next_cursor": next_cursor,
        "complete": next_cursor is None and selection.whole,
        "total": len(selection.rows) if selection.whole else None,
        "gaps": list(selection.gaps),
        "built_from": built_from,
    }
    return encode_json(payload, accept_encoding=accept_encoding)


async def list_variables(
    request: Request,
    deps: GraphDepsDep,
    origin: Annotated[
        str | None,
        Query(
            description="keep one origin group's StatVars",
            json_schema_extra={"enum": list(ORIGIN_GROUPS)},
        ),
    ] = None,
    source: Annotated[
        str | None, Query(description="keep the StatVars any Dataset of this source holds")
    ] = None,
    dataset: Annotated[
        str | None, Query(description="keep the StatVars this source-index entry holds")
    ] = None,
    limit: int = VARIABLES_PAGE_DEFAULT,
    cursor_token: Annotated[str | None, Query(alias="cursor")] = None,
) -> Response:
    group = _origin(origin)
    # Checked here, as a query-parameter bound would refuse without a pointer.
    if not 1 <= limit <= VARIABLES_PAGE_MAX:
        raise ListRequestInvalid("/limit", f"limit must be between 1 and {VARIABLES_PAGE_MAX}")
    bound = _bind(deps.coverage)
    variables = await _variables(bound)
    _check_filters(bound.catalogue, variables, source, dataset)
    named = (("origin", origin), ("source", source), ("dataset", dataset))
    binding = cursor.Binding(
        node=_PATH,
        relation="variables",
        projection=None,
        as_of=None,
        order="dcid",
        filters=tuple((name, value) for name, value in named if value is not None),
    )
    encoded = await asyncio.to_thread(
        _page_json,
        variables,
        (group, source, dataset),
        origin_served=group != "un" or bound.catalogue.un_system_enabled,
        binding=binding,
        after=cursor_token,
        limit=limit,
        built_from=bound.built_from,
        accept_encoding=", ".join(request.headers.getlist("accept-encoding")),
    )
    # Every gap is permanent, so the page is public with an `ETag`.
    return encoded.respond(request, cache_control=_PAGE_CACHE)


async def get_variables_table(deps: GraphDepsDep) -> Response:
    """Redirect to the Parquet table of every StatVar Search serves, named by its digest."""
    variables = await _variables(_bind(deps.coverage))
    return Response(
        status_code=303,
        headers={
            "Location": f"{_TABLE_PATH}/{variables.digest}",
            "Cache-Control": _TABLE_REDIRECT_CACHE,
        },
    )


async def get_variables_table_file(digest: str, request: Request, deps: GraphDepsDep) -> Response:
    """The Parquet table `digest` names, while it is the one this instance holds. Any other
    digest refuses 404 `not_found`: the client follows `GET /api/graph/variables/table` again
    for the current one."""
    variables = await _variables(_bind(deps.coverage))
    if digest != variables.digest:
        raise TableNotHeld(digest)
    return variables.table.respond(request)


def classify_variables_exception(exc: BaseException) -> ProblemSpec | None:
    if isinstance(exc, ListRequestInvalid):
        return ProblemSpec(
            status=400,
            code="request_invalid",
            detail=str(exc),
            pointer=exc.pointer,
            retryable=False,
        )
    if isinstance(exc, FilterNotHeld):
        return ProblemSpec(
            status=404,
            code="node_not_held",
            detail=str(exc),
            pointer=exc.pointer,
            retryable=False,
        )
    if isinstance(exc, TableNotHeld):
        return ProblemSpec(status=404, code="not_found", detail=str(exc), retryable=False)
    if isinstance(exc, VariablesNotServed):
        return ProblemSpec(
            status=404,
            code="not_found",
            detail=str(exc),
            retryable=False,
            cause=Cause(code=_ORIGIN_NOT_SERVED),
        )
    return None


_TABLE_REDIRECT_RESPONSE = {
    "description": "a redirect to the current table, named by the sha256 of its bytes",
    "headers": {
        "Location": {
            "description": "`/api/graph/variables/table/{digest}`",
            "schema": {"type": "string"},
        }
    },
}

_TABLE_RESPONSE = {
    "description": (
        "the Parquet table of every StatVar Search serves: stat_var, name, origins, datasets "
        "and sources"
    ),
    "content": {TABLE_MEDIA_TYPE: {"schema": {"type": "string", "format": "binary"}}},
}


def build_variables_door() -> DoorContribution:
    """The variables routes. Their literal paths sit apart from the node route's. The table
    routes refuse only `not_found`, a platform code, so they bind no registry endpoint."""
    router = APIRouter()
    # `response_model` documents the response body in OpenAPI. The handler's response passes
    # through.
    router.add_api_route(_PATH, list_variables, methods=["GET"], response_model=VariablesPage)
    router.add_api_route(
        _TABLE_PATH,
        get_variables_table,
        methods=["GET"],
        status_code=303,
        response_class=Response,
        responses={303: _TABLE_REDIRECT_RESPONSE},
    )
    router.add_api_route(
        f"{_TABLE_PATH}/{{digest}}",
        get_variables_table_file,
        methods=["GET"],
        response_class=Response,
        responses={200: _TABLE_RESPONSE},
    )
    return DoorContribution(
        router=router,
        registry_endpoints=path_registry_endpoints(router, {_PATH: "graph.variables"}),
        classify=classify_variables_exception,
        exception_types=(ListRequestInvalid, FilterNotHeld, VariablesNotServed, TableNotHeld),
        exception_exemplars=(
            ListRequestInvalid("/cursor", "exemplar"),
            FilterNotHeld("/source", "exemplar/dcid"),
            VariablesNotServed(),
            TableNotHeld("exemplar"),
        ),
    )
