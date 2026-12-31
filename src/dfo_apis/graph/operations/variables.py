"""Build and page the list of every `StatVar` Search serves, one row per `StatVar`.

`dfo_apis.v2.graph` reads it for `GET /v2/graph/node?kind=indicator`, for the Parquet file
`format=parquet` redirects to, and, through `Variables.at_place`, for the indicators
`GET /v2/graph/node/members?relation=variable` lists at a place.

The list is the set `GET /internal/search/catalogue` counts as `indicators`
(`dfo_data_tools.indexes.series_coverage.served_variables.served_variables`): the variables the origin catalogue lists
under the DFO, base Data Commons and UN System origins, and the coverage variables with an
observation on a facet of an admitted provenance, less the withheld ones. It is complete for the
builds a request binds: the origin catalogue, coverage index and code index, and the graph release
whose arcs give the labels. Search can also admit a base Data Commons indicator through a live
lookup, and the inventory does not list such a variable.

Each row, from `dfo_data_tools.indexes.series_coverage.served_variables.variable_rows`, has the `StatVar`'s dcid
(`ref`), its `label`, the origin groups serving it (`origins`: `dfo`, `data_commons`, `un`), the
Dataset refs with it (`datasets`), and the sources the source catalogue
(`dfo_apis.graph.operations.sources.build_source_catalogue`) lists those refs' entries under
(`sources`). A Dataset ref is a source catalogue entry, unless the entry has some member
provenances of a declared code index dataset and not all of them
(`dfo_data_tools.indexes.series_coverage.served_variables.split_dataset`). Such an entry is no ref, and its variables are
listed under the declared dataset's id, as `dfo_apis.graph.operations.members` lists them. The refs
are built apart from the rows (`dfo_data_tools.indexes.series_coverage.served_variables.VariableRows.dataset_refs`, and
the source catalogue's entries), so a Dataset whose variables Search serves none of is still a ref.

Labels come from memory with no graph read, from the UN tables' names for a UN variable, else
the bound release's or the arc tables' (`Catalogue.held_arcs`). A label is `null` where its
owner has no name, and where no in-memory table has the variable, such as a coverage
variable no arc table names. The second kind adds the permanent gap `labels_not_held` to
`Variables.gaps` and to the Parquet table's `gaps` metadata.

The rows are built once per catalogue build, graph release, coverage build, code index and UN
switch (`ListingKey`), on a worker thread, with the source index lists they read
(`catalogue_lists`). Concurrent requests under one key share one build, and only the build has a
thread (`Latest`). Running builds are kept apart from the last two finished builds asked for, so a
running build never evicts a finished one, and during a swap the requests still bound to the old
builds and those bound to the new ones each find theirs. A failed build is dropped with the
local variables referenced by its traceback. A live surface builds the rows of the stamp it binds at startup
(`warm_variables`), and a later stamp builds on its first request. The origin catalogue's
background refresh, run on a request, checks for a new build at most once every 300 s
(`ORIGIN_CATALOGUE_RECHECK_SECONDS`).

`variable_page` pages rows in dcid order. `Variables.digest` names the listing: the sha256 hex of
the table's Parquet bytes, which covers the rows and the table's `sources_held`, `datasets_held`,
`origins_served` and `built_from`. Two instances naming the same builds can differ in their packaged
source registries, and so in `sources`, and their digests then differ. The routes bind each cursor
(`dfo_apis.graph.wire.cursor`) to the digest, so a cursor issued under another listing is refused and
the client restarts the walk. During a rollout, or until every instance has refreshed after a build
change (up to about six minutes), instances can serve different listings, so a walk can meet a
refused cursor more than once.

The whole list is also one Parquet file with Snappy compression
(`dfo_apis.graph.nodes.variables_table`), built with the rows and stored in memory beside them.
Identical rows give identical bytes on every instance of one image, so its digest names the same
file on each. The file's `origins`, `datasets` and `sources` columns let a client filter it.

`bind_variables` raises `VariablesNotServed` where the catalogue is not a loaded
`CatalogueSnapshot`, since it has no tables to list from. The routes answer it 404 `not_found` with
the cause `origin_not_served`.
"""

from __future__ import annotations

import asyncio
import bisect
import contextvars
import hashlib
import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import NamedTuple

from dfo_apis.graph.nodes.variables_table import TABLE_MEDIA_TYPE, VariablesBuiltFrom, encode_table
from dfo_apis.graph.operations.members import (
    catalogue_lists,
)
from dfo_apis.graph.wire import cursor
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.binding.release import served_origin_key
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import CatalogueSnapshot
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.indexes.series_coverage.served_variables import (
    ORIGIN_GROUPS,
    VariableRow,
    variable_rows,
)
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot, ServedCoverage
from dfo_data_tools.platform.runtime.heap import clear_frames
from dfo_data_tools.platform.web.static_response import FrozenBody, freeze_public_body

logger = logging.getLogger(__name__)


_TABLE_CACHE = "public, max-age=60"
_LABELS_NOT_HELD = "labels_not_held"
SELECTIONS_KEPT = 64
_BUILDS_KEPT = 2


class VariablesNotServed(Exception):
    """The bound catalogue is not a loaded `CatalogueSnapshot`, so it has no tables to list
    statistical variables from. The routes answer it 404 `not_found`."""

    def __init__(self) -> None:
        super().__init__("this deployment holds no origin catalogue to list StatVars from")


class ListingKey(NamedTuple):
    """What the rows depend on: the catalogue build, the bound release (its DFO arcs label the
    DFO variables), the coverage build, the code index and the UN switch."""

    catalogue: str
    release: str
    coverage: str
    code_index: str
    un_system_enabled: bool


@dataclass(slots=True)
class Variables:
    """Every served `StatVar`'s row in dcid order, the list's gaps, each source-index entry that
    is no Dataset ref mapped to the declared dataset listing its variables, the Parquet table of
    every row and the sha256 hex of its identity bytes, and the rows of the places asked for most
    recently."""

    rows: tuple[VariableRow, ...]
    gaps: tuple[str, ...]
    split_entries: Mapping[str, str]
    table: FrozenBody
    digest: str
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
        # The role index can list more variables than the public listing admits.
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
    """The rows and table of the builds `bound` names. Runs on a worker thread in the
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
    return Variables(
        rows=built.rows,
        gaps=gaps,
        split_entries=built.split_entries,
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
        clear_frames(exc)
        future.set_exception(exc)


LATEST = Latest()


async def variables_of(bound: _Bound) -> Variables:
    """The rows and table of the builds `bound` names, built once per key."""
    found = LATEST.peek(bound.key)
    if found is not None:
        return found
    return await LATEST.get(bound.key, lambda: build(bound))


def publish_variables() -> tuple[bytes, Mapping[str, str]]:
    """The Parquet table and the split source-index entries it omits."""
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
    """Decode the published table before draining Datasets requests."""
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
    variables = Variables(
        rows=rows,
        gaps=tuple(json.loads(metadata[b"gaps"])),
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
