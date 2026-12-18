"""Serve `GET /api/graph/variables`, every `StatVar` Search serves, one item per `StatVar`.

The list is the set `GET /api/search/catalogue` counts as `indicators`
(`dfo_data_tools.indexes.series_coverage.served_variables.served_variables`): the variables the origin catalogue lists
under the DFO, base Data Commons and UN System origins, and the coverage variables with an
observation on a facet of an admitted provenance, less the withheld ones. Its unfiltered `total`
is that count for the catalogue build and graph release the request binds. `complete` speaks for
that inventory under the builds `built_from` names: the origin catalogue, coverage index and
code index builds (`dfo_data_tools.indexes.origin_catalogue`, `coverage_index`, `dfo_data_tools.indexes.code_index`), and the id of the
graph release whose arcs give the labels (`dfo_data_tools.release`). Search can also admit a base Data
Commons indicator through a live lookup, and the inventory does not list such a variable.

Each item, from `dfo_data_tools.indexes.series_coverage.served_variables.variable_rows`, has the `StatVar`'s dcid
(`ref`), its `label`, the origin groups serving it (`origins`: `dfo`, `data_commons`, `un`), the
Dataset refs with it (`datasets`), each a ref `dataset=` accepts, and the sources
`GET /api/graph/sources` lists those refs' entries under (`sources`), each a value `source=`
accepts. A Dataset ref is a source-index entry `GET /api/graph/sources` lists, unless the entry
has some member provenances of a declared code index dataset and not all of them
(`dfo_data_tools.indexes.series_coverage.served_variables.split_dataset`). Such an entry is no ref, and its variables are
listed under the declared dataset's id, as
`GET /api/graph/node/{dcid}/members?relation=variables` lists them. The refs `dataset` accepts
are built apart from the rows (`dfo_data_tools.indexes.series_coverage.served_variables.VariableRows.dataset_refs`, and
the source index's entries), so a Dataset whose variables Search serves none of is still a ref,
and its list is empty and complete.

Labels come from memory with no graph read, from the UN tables' names for a UN variable, else
the bound release's or the arc tables' (`Catalogue.held_arcs`). A label is `null` where its
owner has no name, and where no in-memory table has the variable, such as a coverage
variable no arc table names. The second kind adds the permanent gap `labels_not_held` to every
page, filtered or not. The gap describes the build, as the Parquet table's `gaps` metadata
does, so a filtered page includes it exactly when the unfiltered list does.

Three filters narrow the list, and combine:

- `origin`: one origin group, `dfo`, `data_commons` or `un`. With the UN origin off,
  `origin=un` answers no items with `complete: false`, `total: null` and the gap
  `origin_not_served`, since Search would serve UN variables with it on.
- `source`: a source dcid `GET /api/graph/sources` lists. Keeps the variables naming it in
  `sources`, those listed by any of its Datasets.
- `dataset`: a Dataset ref. Keeps the variables naming it. A base Data Commons Dataset
  has the variables with data at the catalogue's scan places, which can be fewer than the
  graph has for that Dataset. A DFO Dataset has the variables
  `GET /api/graph/node/{dcid}/members?relation=variables` lists for it, and the coverage
  variables on its facets.

The rows are built once per catalogue build, graph release, coverage build, code index and UN
switch, on a worker thread, with the source index lists they read (`catalogue_lists`).
Concurrent requests under one key share one build, and only the build has a thread
(`Latest`). Running builds are kept apart from the last two finished builds asked for, so a
running build never evicts a finished one, and during a swap the requests still bound to the old
builds and those bound to the new ones each find theirs. A failed build is dropped with the
local variables referenced by its traceback. A live surface builds the rows of the stamp it binds at startup
(`warm_variables`), and a later stamp builds on its first request. The server rebuilds when its
bound catalogue, coverage or code index changes. The origin catalogue's background refresh, run
on a request, checks for a new build at most once every 300 s
(`ORIGIN_CATALOGUE_RECHECK_SECONDS`).

The build also groups the rows by origin group, dataset and source. A filtered list starts
from the smallest group a filter names, and the `SELECTIONS_KEPT` lists specified most
recently are kept with their gaps. Each page is selected, assembled as plain JSON, hashed and
gzip-encoded on a worker thread, so the event loop only sends it. A page includes
`VARIABLES_PAGE_DEFAULT` items unless `limit` asks for up to `VARIABLES_PAGE_MAX`, in dcid
order. `listing` names the listing each page read. It is the table digest of its build
(`Variables.digest`), the sha256 hex the table route's `ETag` names, which covers the rows and
the table's `sources_held`, `datasets_held`, `origins_served` and `built_from`. Two instances
naming the same builds can differ in their packaged source registries, and so in `sources` and
the filters they accept, and their listings then differ. The cursor (`dfo_apis.graph.wire.cursor`) is
bound to the filters and the listing and continues after the last item's dcid, so a cursor
issued under another listing refuses at `/cursor`. The door reads a cursor before the filters,
so a walk whose filter names a ref the new listing lacks refuses at `/cursor` too. A client
restarts the walk when `/cursor` refuses or `listing` changes. During a rollout, or until every
instance has refreshed after a build change (up to about six minutes), instances can serve
different listings, so a walk can meet a refused cursor more than once, and a client waits and
restarts. `built_from` names the
builds each page read and `origins_served` the origin groups its build served, the UN switch
being part of the build key. `complete` is true when the page ends a whole list, and `total` is
the list's length, `null` where the list is partial.

The door refuses 400 `request_invalid` at `/origin` for an origin outside the three groups, at
`/limit` for a limit that is no whole number from 1 to `VARIABLES_PAGE_MAX` (it accepts what a
declared `int` query parameter accepts, `page_limit`), at `/cursor` for a cursor that does not
decode or was issued under other filters or another listing, and at `/dataset` for a member
provenance of a Dataset or a source-index entry that is no Dataset ref, naming the Dataset
that lists its variables. It refuses 404 `node_not_held` at `/source` or `/dataset` for a
source or ref the catalogue does not list. A deployment whose catalogue is
not a loaded `CatalogueSnapshot` has no tables to list from and refuses 404 `not_found` with
the cause `origin_not_served`, as the schema door's origin usage routes do.

Every page answers `public, no-cache` with an `ETag`, so a cache revalidates each page and a
walk restarted after a build change never meets a cached page of the old listing.

The whole unfiltered list is also one Parquet file with Snappy compression
(`dfo_apis.graph.nodes.variables_table`), built with the rows and stored in memory beside them,
gzip-encoded where gzip saves bytes.
`GET /api/graph/variables/table` answers the file as `application/vnd.apache.parquet` with
`public, max-age=60`, so a client learns a new build within a minute, and the weak `ETag`
`W/"<digest>"`, the sha256 hex of the identity Parquet bytes, on the gzip and identity encodings
alike. An `If-None-Match` naming the digest, with or without `W/`, or `*`, answers 304 with no
body. The body and the digest naming it leave in one response, so no request can meet an
instance on another build. Identical rows give identical bytes on every instance of one image,
so a digest one instance gave revalidates on another bound to the same builds.

Both routes are public paths: any origin may `GET` them, and they expose `ETag` to browser
scripts, so a page can keep the file by digest and revalidate it.

Clients filter the table themselves, since `origins`, `datasets` and `sources` have what
`origin`, `dataset` and `source` match on the JSON route. `dfo_apis.graph.nodes.variables_table` lists the
key-value metadata that includes the unfiltered list's gaps and the refs the filters accept.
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
from collections.abc import Callable, Mapping
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Annotated, NamedTuple

from fastapi import APIRouter, Query, Request, Response
from pydantic import ConfigDict, Field

from dfo_apis.graph.doors.members import (
    ListRequestInvalid,
    catalogue_lists,
    limit_openapi,
    page_limit,
)
from dfo_apis.graph.nodes.variables_table import TABLE_MEDIA_TYPE, VariablesBuiltFrom, encode_table
from dfo_apis.graph.reads.deps import GraphDepsDep
from dfo_apis.graph.wire import cursor
from dfo_apis.graph.wire.openapi_examples import (
    VARIABLES_DATASET,
    VARIABLES_ORIGIN,
    VARIABLES_SOURCE,
)
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.binding.release import served_origin_key
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import CatalogueSnapshot
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.indexes.series_coverage.served_variables import (
    ORIGIN_GROUPS,
    OriginGroup,
    VariableRow,
    provenance_ref,
    variable_rows,
)
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot, ServedCoverage
from dfo_data_tools.platform.web.compression import EncodedJSON, encode_json
from dfo_data_tools.platform.web.doors import DoorContribution, path_registry_endpoints
from dfo_data_tools.platform.web.static_response import FrozenBody, freeze_public_body
from dfo_data_tools.platform.wire.problem import Cause, ProblemSpec
from dfo_data_tools.platform.wire.response_model import ResponseModel

logger = logging.getLogger(__name__)

VARIABLES_PAGE_MAX = 5000
VARIABLES_PAGE_DEFAULT = 1000

_PATH = "/api/graph/variables"
_TABLE_PATH = "/api/graph/variables/table"
_TABLE_CACHE = "public, max-age=60"
_ORIGIN_NOT_SERVED = "origin_not_served"
_LABELS_NOT_HELD = "labels_not_held"
_PAGE_CACHE = "public, no-cache"
_EXPOSED = "ETag"
SELECTIONS_KEPT = 64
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
        description="the Dataset refs holding the StatVar, each a value `dataset` takes"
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
    built_from: dict[VariablesBuiltFrom, str] = Field(
        description="the build of each table the list read"
    )
    origins_served: list[OriginGroup] = Field(
        description="the origin groups the deployment serves, as the Parquet table names them"
    )
    listing: str = Field(
        description=(
            "the sha256 hex digest of the table this page's rows come from, the digest the "
            "Parquet table's `ETag` names for the same build. The cursor is bound to it, so a "
            "walk reads one listing"
        )
    )


class VariablesNotServed(Exception):
    """The bound catalogue is not a loaded `CatalogueSnapshot`, so it has no tables to list
    statistical variables from. The door refuses 404 `not_found`."""

    def __init__(self) -> None:
        super().__init__("this deployment holds no origin catalogue to list StatVars from")


class FilterNotHeld(Exception):
    """A `source` or `dataset` filter names nothing the catalogue lists. The door refuses 404
    `node_not_held` at `pointer`."""

    def __init__(self, pointer: str, dcid: str) -> None:
        super().__init__(f"the origin catalogue lists no {pointer.lstrip('/')} {dcid!r}")
        self.pointer = pointer


class ListingKey(NamedTuple):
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
class Variables:
    """Every served `StatVar`'s row in dcid order, the rows of each origin group, dataset and
    source, the gaps of the unfiltered list (every filtered page includes them), the origin
    groups the deployment serves (every page and the table name them), the sources the source
    index lists, every Dataset ref `dataset` accepts (`refs`, a superset of the refs the rows
    name), each source-index entry that is no ref mapped to the declared dataset listing its
    variables, the Parquet table of every row and the sha256 hex of its identity bytes, and the
    filtered lists specified most recently."""

    rows: tuple[VariableRow, ...]
    by_group: dict[OriginGroup, tuple[VariableRow, ...]]
    by_dataset: dict[str, tuple[VariableRow, ...]]
    by_source: dict[str, tuple[VariableRow, ...]]
    gaps: tuple[str, ...]
    origins_served: tuple[OriginGroup, ...]
    sources: frozenset[str]
    refs: frozenset[str]
    split_entries: Mapping[str, str]
    table: FrozenBody
    digest: str
    selections: OrderedDict[_Filters, _Selection] = field(default_factory=OrderedDict)
    place_selections: OrderedDict[str, tuple[VariableRow, ...]] = field(default_factory=OrderedDict)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def at_place(
        self, place: str, *, catalogue: CatalogueSnapshot, coverage: CoverageIndex
    ) -> tuple[VariableRow, ...]:
        """Rows the bound build indexes at the place, reused across pages."""
        with self.lock:
            if (found := self.place_selections.get(place)) is not None:
                self.place_selections.move_to_end(place)
                return found

        tables = catalogue.tables
        indexed = set()
        if catalogue.is_scan_place(place) and catalogue.scope is None:
            mask = 1 << tables.scan_places.index(place)
            held_units = catalogue.unit_hold.stat_vars if catalogue.unit_hold is not None else ()
            indexed.update(
                ref
                for ref, variable in tables.base_variables.items()
                if variable.places & mask and ref not in held_units
            )
        # The role index can hold more variables than the public listing admits.
        ids = list(coverage.role_names)
        entities = frozenset({place})
        indexed.update(coverage.variables_with_rows(variables=ids, bound={"recipient": entities}))
        indexed.update(coverage.variables_with_rows(variables=ids, bound={"donor": entities}))
        rows = tuple(row for row in self.rows if row.ref in indexed)
        with self.lock:
            self.place_selections[place] = rows
            self.place_selections.move_to_end(place)
            while len(self.place_selections) > SELECTIONS_KEPT:
                self.place_selections.popitem(last=False)
        return rows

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
            while len(self.selections) > SELECTIONS_KEPT:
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
    key: ListingKey
    built_from: dict[VariablesBuiltFrom, str]


def bind_variables(served: ServedCoverage) -> _Bound:
    """The builds the request binds, its coverage from `served`. Refuses `VariablesNotServed`
    where the catalogue is no loaded `CatalogueSnapshot`."""
    catalogue = current_catalogue()
    if not isinstance(catalogue, CatalogueSnapshot):
        raise VariablesNotServed()
    index = get_index()
    coverage = served.snapshot()
    release = served_origin_key()
    return _Bound(
        catalogue=catalogue,
        coverage=coverage,
        index=index,
        key=ListingKey(
            catalogue=catalogue.build_id,
            release=release,
            coverage=coverage.manifest.build_id,
            code_index=index.stamp.content_hash,
            un_system_enabled=catalogue.un_system_enabled,
        ),
        built_from={
            "origin_catalogue": catalogue.build_id,
            "coverage_index": coverage.manifest.build_id,
            "code_index": index.stamp.content_hash,
            "graph_release": release,
        },
    )


def build(bound: _Bound) -> Variables:
    """The rows, groups and table of the builds `bound` names. Runs on a worker thread in the
    request's context, so the source index lists read the catalogue the request binds."""
    started = time.monotonic()
    catalogue = bound.catalogue
    lists = catalogue_lists(catalogue.build_id)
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
    unlabelled: set[str] = set()
    for row in built.rows:
        # Only a row with no label can be one no table has.
        if (
            row.label is None
            and catalogue.un_variable(row.ref) is None
            and catalogue.held_arcs(row.ref) is None
        ):
            unlabelled.add(row.ref)
    rows_built = time.monotonic()
    gaps = (_LABELS_NOT_HELD,) if unlabelled else ()
    origins_served = tuple(
        group for group in ORIGIN_GROUPS if group != "un" or catalogue.un_system_enabled
    )
    sources = frozenset(lists.datasets_by_source)
    # Built apart from the rows, so a ref no served variable names is still available.
    refs = (frozenset(lists.provenances_by_dataset) - built.split_entries.keys()) | (
        built.dataset_refs
    )
    body = encode_table(
        built.rows,
        built_from=bound.built_from,
        gaps=gaps,
        origins_served=origins_served,
        # The refs `_check_filters` accepts, from the sets in `Variables`.
        sources_held=sources,
        datasets_held=refs,
    )
    digest = hashlib.sha256(body).hexdigest()
    table = freeze_public_body(
        body, media_type=TABLE_MEDIA_TYPE, cache_control=_TABLE_CACHE, etag=f'W/"{digest}"'
    )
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
    return _group(
        built.rows,
        gaps=gaps,
        origins_served=origins_served,
        sources=sources,
        refs=refs,
        split_entries=built.split_entries,
        table=table,
        digest=digest,
    )


def _group(
    rows: tuple[VariableRow, ...],
    *,
    gaps: tuple[str, ...],
    origins_served: tuple[OriginGroup, ...],
    sources: frozenset[str],
    refs: frozenset[str],
    split_entries: Mapping[str, str],
    table: FrozenBody,
    digest: str,
) -> Variables:
    by_group: dict[OriginGroup, list[VariableRow]] = {group: [] for group in ORIGIN_GROUPS}
    by_dataset: dict[str, list[VariableRow]] = defaultdict(list)
    by_source: dict[str, list[VariableRow]] = defaultdict(list)
    for row in rows:
        for group in row.origins:
            by_group[group].append(row)
        for dataset in row.datasets:
            by_dataset[dataset].append(row)
        for source in row.sources:
            by_source[source].append(row)
    return Variables(
        rows=rows,
        by_group={group: tuple(rows) for group, rows in by_group.items()},
        by_dataset={dataset: tuple(rows) for dataset, rows in by_dataset.items()},
        by_source={source: tuple(rows) for source, rows in by_source.items()},
        gaps=gaps,
        origins_served=origins_served,
        sources=sources,
        refs=refs,
        split_entries=split_entries,
        table=table,
        digest=digest,
    )


class Latest:
    """The builds running and the last `_BUILDS_KEPT` finished builds asked for. The first
    request under a key starts its build on a worker thread. Every request under the key awaits
    the same future, so concurrent requests share one build and only the build has a thread.

    Running builds are kept apart from finished ones and never count against the limit, so no
    number of running builds evicts a finished one. A build that finishes joins the finished
    builds, and the one asked for least recently drops past the limit, so during a swap the
    requests still bound to the old builds and those bound to the new ones each find theirs. A
    failed build, or one whose thread does not start, fails its future and is dropped at once,
    with the locals of its traceback's frames cleared, so it pins no rows. The next request
    under its key builds again."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._running: dict[ListingKey, Future[Variables]] = {}
        self._done: OrderedDict[ListingKey, Variables] = OrderedDict()

    def peek(self, key: ListingKey) -> Variables | None:
        """The rows built under `key`, where its build has finished."""
        with self._lock:
            found = self._done.get(key)
            if found is not None:
                self._done.move_to_end(key)
            return found

    async def get(self, key: ListingKey, build: Callable[[], Variables]) -> Variables:
        """The rows built under `key`, joining its build or starting one."""
        with self._lock:
            if (found := self._done.get(key)) is not None:
                self._done.move_to_end(key)
                return found
            future = self._running.get(key)
            started = future is None
            if future is None:
                future = Future()
                # A running future refuses `cancel`, so a request that goes away while it waits
                # leaves the build to the others.
                future.set_running_or_notify_cancel()
                self._running[key] = future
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
            self._running.clear()
            self._done.clear()

    def _run(
        self, key: ListingKey, future: Future[Variables], build: Callable[[], Variables]
    ) -> None:
        try:
            result = build()
        except BaseException as exc:
            self._fail(key, future, exc)
            return
        with self._lock:
            if self._running.get(key) is future:
                del self._running[key]
                self._done[key] = result
                self._done.move_to_end(key)
                while len(self._done) > _BUILDS_KEPT:
                    self._done.popitem(last=False)
        future.set_result(result)

    def _fail(self, key: ListingKey, future: Future[Variables], exc: BaseException) -> None:
        with self._lock:
            if self._running.get(key) is future:
                del self._running[key]
        seen: set[int] = set()
        chained: BaseException | None = exc
        while chained is not None and id(chained) not in seen:
            seen.add(id(chained))
            if chained.__traceback__ is not None:
                traceback.clear_frames(chained.__traceback__)
            chained = chained.__cause__ or chained.__context__
        future.set_exception(exc)


LATEST = Latest()


async def variables_of(bound: _Bound) -> Variables:
    """The rows and table of the builds `bound` names, built once per key."""
    found = LATEST.peek(bound.key)
    if found is not None:
        return found
    return await LATEST.get(bound.key, lambda: build(bound))


def publish_variables() -> tuple[bytes, Mapping[str, str]]:
    """The public Parquet payload and the filter refusals it omits."""
    from dfo_data_tools.indexes.series_coverage.shared import get_coverage_service

    variables = build(bind_variables(get_coverage_service()))
    return variables.table.identity, variables.split_entries


class VariablesMismatch(ValueError):
    """The published table names different builds."""


@dataclass(frozen=True)
class PreparedVariables:
    built_from: dict[VariablesBuiltFrom, str]
    variables: Variables


def decode_variables(body: bytes, split_entries: Mapping[str, str]) -> PreparedVariables:
    """Decode and group the published table before draining Datasets requests."""
    import json

    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pq.ParquetFile(pa.BufferReader(body))
    metadata = table.schema_arrow.metadata
    if not metadata:
        raise ValueError("Variables table has no metadata")
    built_from = json.loads(metadata[b"built_from"])
    if built_from.get("origin_catalogue") != current_catalogue().build_id:
        raise VariablesMismatch("Variables table does not match the staged catalogue")
    rows = tuple(
        VariableRow(
            ref=item["stat_var"],
            label=item["name"],
            origins=tuple(item["origins"]),
            datasets=tuple(item["datasets"]),
            sources=tuple(item["sources"]),
        )
        for batch in table.iter_batches(batch_size=4096)
        for item in batch.to_pylist()
    )
    digest = hashlib.sha256(body).hexdigest()
    variables = _group(
        rows,
        gaps=tuple(json.loads(metadata[b"gaps"])),
        origins_served=tuple(json.loads(metadata[b"origins_served"])),
        sources=frozenset(json.loads(metadata[b"sources_held"])),
        refs=frozenset(json.loads(metadata[b"datasets_held"])),
        split_entries=split_entries,
        table=freeze_public_body(
            body, media_type=TABLE_MEDIA_TYPE, cache_control=_TABLE_CACHE, etag=f'W/"{digest}"'
        ),
        digest=digest,
    )

    return PreparedVariables(built_from, variables)


async def load_variables(coverage: ServedCoverage, prepared: PreparedVariables) -> None:
    """Only the candidate release views can validate the staged table's identity."""
    bound = bind_variables(coverage)
    if prepared.built_from != bound.built_from:
        raise VariablesMismatch("Variables table does not match the served release")
    await LATEST.get(bound.key, lambda: prepared.variables)


async def warm_variables(coverage: ServedCoverage) -> None:
    """Build the rows and table of the builds the caller binds, with `coverage` the surface
    serves, so the first request finds them. A request that arrives during the build joins
    it. A failure logs, and the first request builds again."""
    started = time.monotonic()
    try:
        await variables_of(bind_variables(coverage))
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
    bound: _Bound, variables: Variables, source: str | None, dataset: str | None
) -> None:
    """Refuse a `source` the source index does not list with 404. Refuse a `dataset` that is no
    Dataset ref with 400 naming the ref listing its variables, for a source-index entry with
    some members of a declared dataset and not all, and for a member provenance of a ref. Refuse
    anything else with 404."""
    if source is not None and source not in variables.sources:
        raise FilterNotHeld("/source", source)
    if dataset is None or dataset in variables.refs:
        return
    if (declared := variables.split_entries.get(dataset)) is not None:
        raise ListRequestInvalid(
            "/dataset",
            f"{dataset!r} holds some members of {declared!r} and not all; its variables are "
            "listed under it",
        )
    row = bound.catalogue.provenance(dataset)
    if (
        row is not None
        and (ref := provenance_ref(row, bound.index, variables.split_entries)) != dataset
    ):
        raise ListRequestInvalid(
            "/dataset", f"{dataset!r} is a member of {ref!r}; its variables are listed under it"
        )
    raise FilterNotHeld("/dataset", dataset)


def _position(token: str | None, binding: cursor.Binding) -> cursor.Position | None:
    """The position the cursor `token` names under `binding`. Refuses at `/cursor` a cursor that
    does not decode or was issued under other filters or another listing."""
    if token is None:
        return None
    try:
        return cursor.decode(token, binding)
    except cursor.CursorInvalid as exc:
        raise ListRequestInvalid("/cursor", str(exc)) from None


def variable_page(
    rows: tuple[VariableRow, ...],
    binding: cursor.Binding,
    after: cursor.Position | None,
    limit: int,
) -> tuple[tuple[VariableRow, ...], str | None]:
    """The rows that follow the position `after`, and the cursor past them."""
    start = 0
    if after is not None:
        start = bisect.bisect_right(rows, after.dcid, key=lambda row: row.ref)
    page = rows[start : start + limit]
    next_cursor = None
    if start + limit < len(rows):
        last = page[-1].ref
        next_cursor = cursor.encode(binding, cursor.Position(key=last, dcid=last))
    return page, next_cursor


def _page_json(
    variables: Variables,
    filters: _Filters,
    *,
    binding: cursor.Binding,
    after: cursor.Position | None,
    limit: int,
    built_from: dict[VariablesBuiltFrom, str],
    accept_encoding: str,
) -> EncodedJSON:
    """The page body of `VariablesPage`'s shape as plain JSON, encoded and gzip-encoded for
    `accept_encoding`. Runs on a worker thread, since it may scan every row and the body of
    5,000 items is about 2 MB."""
    origin = filters[0]
    if origin is None or origin in variables.origins_served:
        selection = variables.select(filters)
    else:
        # The build's gaps first, then the filter's, as a filtered selection includes them.
        gaps = tuple(dict.fromkeys((*variables.gaps, _ORIGIN_NOT_SERVED)))
        selection = _Selection(rows=(), gaps=gaps, whole=False)
    rows, next_cursor = variable_page(selection.rows, binding, after, limit)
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
        "origins_served": list(variables.origins_served),
        "listing": variables.digest,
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
            openapi_examples=VARIABLES_ORIGIN,
        ),
    ] = None,
    source: Annotated[
        str | None,
        Query(
            description="keep the StatVars any Dataset of this source holds",
            openapi_examples=VARIABLES_SOURCE,
        ),
    ] = None,
    dataset: Annotated[
        str | None,
        Query(
            description="keep the StatVars this source-index entry holds",
            openapi_examples=VARIABLES_DATASET,
        ),
    ] = None,
    cursor_token: Annotated[str | None, Query(alias="cursor")] = None,
) -> Response:
    limit = page_limit(request, default=VARIABLES_PAGE_DEFAULT, maximum=VARIABLES_PAGE_MAX)
    bound = bind_variables(deps.coverage)
    variables = await variables_of(bound)
    named = (("origin", origin), ("source", source), ("dataset", dataset))
    binding = cursor.Binding(
        node=_PATH,
        relation="variables",
        projection=None,
        as_of=None,
        order="dcid",
        filters=tuple((name, value) for name, value in named if value is not None),
        # The table's digest covers the rows and every ref the filters accept, so a cursor from
        # another build, even one naming the same builds, refuses.
        listing=variables.digest,
    )
    # A cursor from another listing refuses before any filter is read, `origin` included, as
    # its filter can name a ref this listing lacks, so the client restarts the walk. The binding
    # has the raw `origin`.
    position = _position(cursor_token, binding)
    group = _origin(origin)
    _check_filters(bound, variables, source, dataset)
    encoded = await asyncio.to_thread(
        _page_json,
        variables,
        (group, source, dataset),
        binding=binding,
        after=position,
        limit=limit,
        built_from=bound.built_from,
        accept_encoding=", ".join(request.headers.getlist("accept-encoding")),
    )
    # Every gap is permanent, so the page is public with an `ETag`.
    response = encoded.respond(request, cache_control=_PAGE_CACHE)
    response.headers["Access-Control-Expose-Headers"] = _EXPOSED
    return response


async def get_variables_table(request: Request, deps: GraphDepsDep) -> Response:
    """The Parquet table of every StatVar Search serves, under the weak `ETag` of its digest,
    the sha256 hex of its identity bytes. An `If-None-Match` naming the digest answers 304.
    The body and its digest arrive in one response, so no request can meet an instance on
    another build."""
    variables = await variables_of(bind_variables(deps.coverage))
    response = variables.table.respond(request)
    response.headers["Access-Control-Expose-Headers"] = _EXPOSED
    return response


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
    if isinstance(exc, VariablesNotServed):
        return ProblemSpec(
            status=404,
            code="not_found",
            detail=str(exc),
            retryable=False,
            cause=Cause(code=_ORIGIN_NOT_SERVED),
        )
    return None


_TABLE_RESPONSE = {
    "description": (
        "the Parquet table of every StatVar Search serves: stat_var, name, origins, datasets "
        "and sources"
    ),
    "content": {TABLE_MEDIA_TYPE: {"schema": {"type": "string", "format": "binary"}}},
    "headers": {
        "ETag": {
            "description": '`W/"{digest}"`, the sha256 hex of the identity Parquet bytes',
            "schema": {"type": "string"},
        }
    },
}

_TABLE_NOT_MODIFIED_RESPONSE = {"description": "`If-None-Match` names the current digest"}


def build_variables_door() -> DoorContribution:
    """The variables routes, both public paths. Their literal paths sit apart from the node
    route's. The table route refuses only `not_found`, a platform code, so it binds no registry
    endpoint."""
    router = APIRouter()
    # `response_model` documents the response body in OpenAPI. The handler's response passes
    # through.
    router.add_api_route(
        _PATH,
        list_variables,
        methods=["GET"],
        response_model=VariablesPage,
        openapi_extra=limit_openapi(default=VARIABLES_PAGE_DEFAULT, maximum=VARIABLES_PAGE_MAX),
    )
    router.add_api_route(
        _TABLE_PATH,
        get_variables_table,
        methods=["GET"],
        response_class=Response,
        responses={200: _TABLE_RESPONSE, 304: _TABLE_NOT_MODIFIED_RESPONSE},
    )
    return DoorContribution(
        router=router,
        registry_endpoints=path_registry_endpoints(router, {_PATH: "graph.variables"}),
        classify=classify_variables_exception,
        public_paths=frozenset((_PATH, _TABLE_PATH)),
        exception_types=(ListRequestInvalid, FilterNotHeld, VariablesNotServed),
        exception_exemplars=(
            ListRequestInvalid("/cursor", "exemplar"),
            FilterNotHeld("/source", "exemplar/dcid"),
            VariablesNotServed(),
        ),
    )
