"""Serve `GET /api/graph/variables`, every StatVar Search serves, one item per StatVar.

The list is the set `GET /api/search/catalogue` counts as `indicators`
(`series_coverage.served_variables.served_variables`): the variables the origin catalogue lists
under the DFO, base Data Commons and UN System origins, and the coverage variables with an
observation on a facet of an admitted provenance, less the withheld ones. Its unfiltered `total`
is that count for the catalogue build and graph release the request binds.

Each item, from `series_coverage.served_variables.variable_rows`, holds the StatVar's dcid
(`ref`), its `label`, the origin groups serving it (`origins`: `dfo`, `data_commons`, `un`) and
the source-index entries holding it (`datasets`), each a ref `GET /api/graph/sources` lists and
`dataset=` accepts. Labels come from memory, with no graph read: the UN tables' names for a UN
variable, else the bound release's or the arc tables' (`Catalogue.held_arcs`). A label is
`null` where its owner holds no name, and where no in-memory table holds the variable, such as
a coverage variable no arc table names. The second kind adds the permanent gap
`labels_not_held` to the page.

Three filters narrow the list, and combine:

- `origin`: one origin group, `dfo`, `data_commons` or `un`. With the UN origin off,
  `origin=un` answers no items with `complete: false`, `total: null` and the gap
  `origin_not_served`, since Search would serve UN variables with it on.
- `source`: a source dcid `GET /api/graph/sources` lists; keeps the variables held by any of
  its Datasets.
- `dataset`: a source-index entry; keeps the variables naming it. A base Data Commons Dataset
  holds the variables with data at the catalogue's scan places, which can be fewer than the
  graph holds for that Dataset. A DFO Dataset holds the variables
  `GET /api/graph/node/{dcid}/members?relation=variables` lists for it, and the coverage
  variables on its facets.

The rows are built once per catalogue build, graph release, coverage build, code index and UN
switch, on a worker thread, and kept until any of them changes. A page holds `VARIABLES_PAGE_DEFAULT`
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
"""

from __future__ import annotations

import asyncio
import bisect
import logging
import threading
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Annotated, NamedTuple

from fastapi import APIRouter, Query, Request, Response
from pydantic import ConfigDict, Field

from code_index.query import CodeIndex
from code_index.shared import get_index
from dfo_platform import ProblemSpec
from dfo_platform.doors import DoorContribution, path_registry_endpoints
from dfo_platform.problem import Cause
from dfo_platform.static_response import gapped_public_json
from dfo_platform.wire import ResponseModel
from graph_api import cursor
from graph_api.deps import GraphDepsDep
from graph_api.doors.members import ListRequestInvalid, _catalogue_lists
from graph_api.node_models import BuiltFromTable
from graph_release.context import served_origin_key
from origin_catalogue import CatalogueSnapshot, current_catalogue, entry_ref
from series_coverage.index import CoverageIndex
from series_coverage.served_variables import (
    ORIGIN_GROUPS,
    OriginGroup,
    VariableRow,
    variable_rows,
)

logger = logging.getLogger(__name__)

VARIABLES_PAGE_MAX = 5000
VARIABLES_PAGE_DEFAULT = 1000

_PATH = "/api/graph/variables"
_ORIGIN_NOT_SERVED = "origin_not_served"
_LABELS_NOT_HELD = "labels_not_held"
_SELECTIONS_KEPT = 64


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


type _Filters = tuple[OriginGroup | None, frozenset[str] | None, str | None]


@dataclass(slots=True)
class _Variables:
    """Every served StatVar's row in dcid order, the rows of each origin group and dataset,
    the dcids whose label no in-memory table holds, and the filtered lists asked for so far."""

    rows: tuple[VariableRow, ...]
    by_group: dict[OriginGroup, tuple[VariableRow, ...]]
    by_dataset: dict[str, tuple[VariableRow, ...]]
    unlabelled: frozenset[str]
    selections: dict[_Filters, tuple[VariableRow, ...]] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def kept(self, filters: _Filters) -> tuple[VariableRow, ...] | None:
        """The rows `filters` keep, where an earlier request selected them."""
        with self.lock:
            return self.selections.get(filters)

    def select(self, filters: _Filters) -> tuple[VariableRow, ...]:
        """The rows `filters` keep, in dcid order, kept for the next page of the same walk."""
        if (found := self.kept(filters)) is not None:
            return found
        origin, source_datasets, dataset = filters
        if dataset is not None:
            rows = self.by_dataset.get(dataset, ())
        elif origin is not None:
            rows = self.by_group[origin]
        else:
            rows = self.rows
        if dataset is not None and origin is not None:
            rows = tuple(row for row in rows if origin in row.origins)
        if source_datasets is not None:
            rows = tuple(row for row in rows if not source_datasets.isdisjoint(row.datasets))
        with self.lock:
            if len(self.selections) >= _SELECTIONS_KEPT:
                self.selections.clear()
            self.selections[filters] = rows
        return rows


def _build(catalogue: CatalogueSnapshot, coverage: CoverageIndex, index: CodeIndex) -> _Variables:
    started = time.monotonic()
    built = variable_rows(catalogue=catalogue, coverage=coverage, index=index)
    by_group: dict[OriginGroup, list[VariableRow]] = {group: [] for group in ORIGIN_GROUPS}
    by_dataset: dict[str, list[VariableRow]] = defaultdict(list)
    unlabelled: set[str] = set()
    for row in built.rows:
        for group in row.origins:
            by_group[group].append(row)
        for dataset in row.datasets:
            by_dataset[dataset].append(row)
        # Only a row with no label can be one no table holds.
        if (
            row.label is None
            and catalogue.un_variable(row.ref) is None
            and catalogue.held_arcs(row.ref) is None
        ):
            unlabelled.add(row.ref)
    logger.info(
        "served variables under catalogue %s took %d ms: %d rows, %d unlabelled",
        catalogue.build_id,
        round((time.monotonic() - started) * 1_000),
        len(built.rows),
        len(unlabelled),
    )
    return _Variables(
        rows=built.rows,
        by_group={group: tuple(rows) for group, rows in by_group.items()},
        by_dataset={dataset: tuple(rows) for dataset, rows in by_dataset.items()},
        unlabelled=frozenset(unlabelled),
    )


class _Latest:
    """The rows of the last key asked for. A miss builds under the lock, so concurrent misses
    share one build."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entry: tuple[_ListingKey, _Variables] | None = None

    def peek(self, key: _ListingKey) -> _Variables | None:
        entry = self._entry
        return entry[1] if entry is not None and entry[0] == key else None

    def get(self, key: _ListingKey, build: Callable[[], _Variables]) -> _Variables:
        with self._lock:
            if (found := self.peek(key)) is not None:
                return found
            built = build()
            self._entry = (key, built)
            return built

    def clear(self) -> None:
        with self._lock:
            self._entry = None


_LATEST = _Latest()


@dataclass(frozen=True, slots=True)
class _Listing:
    rows: tuple[VariableRow, ...]
    gaps: tuple[str, ...]
    whole: bool


def _origin(value: str | None) -> OriginGroup | None:
    if value is None:
        return None
    for group in ORIGIN_GROUPS:
        if value == group:
            return group
    raise ListRequestInvalid("/origin", f"origin must be one of {', '.join(ORIGIN_GROUPS)}")


def _source_datasets(catalogue: CatalogueSnapshot, source: str | None) -> frozenset[str] | None:
    if source is None:
        return None
    datasets = _catalogue_lists(catalogue.build_id).datasets_by_source.get(source)
    if datasets is None:
        raise FilterNotHeld("/source", source)
    return frozenset(item.ref for item in datasets)


def _check_dataset(catalogue: CatalogueSnapshot, variables: _Variables, dataset: str) -> None:
    """Refuse a `dataset` that is no source-index entry: 400 naming the entry for a member
    provenance of one, 404 for anything else."""
    if dataset in variables.by_dataset:
        return
    if dataset in _catalogue_lists(catalogue.build_id).provenances_by_dataset:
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


def _item(row: VariableRow) -> VariableItem:
    return VariableItem(
        ref=row.ref, label=row.label, origins=list(row.origins), datasets=list(row.datasets)
    )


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
    catalogue = current_catalogue()
    if not isinstance(catalogue, CatalogueSnapshot):
        raise VariablesNotServed()
    source_datasets = _source_datasets(catalogue, source)
    index = get_index()
    coverage = deps.coverage.snapshot()
    key = _ListingKey(
        catalogue=catalogue.build_id,
        release=served_origin_key(),
        coverage=coverage.manifest.build_id,
        code_index=index.stamp.content_hash,
        un_system_enabled=catalogue.un_system_enabled,
    )
    variables = _LATEST.peek(key) or await asyncio.to_thread(
        _LATEST.get, key, lambda: _build(catalogue, coverage.index, index)
    )
    if dataset is not None:
        _check_dataset(catalogue, variables, dataset)
    filters: _Filters = (group, source_datasets, dataset)
    if group == "un" and not catalogue.un_system_enabled:
        listing = _Listing(rows=(), gaps=(_ORIGIN_NOT_SERVED,), whole=False)
    else:
        # A selection not yet kept filters every row, off the event loop.
        rows = variables.kept(filters) or await asyncio.to_thread(variables.select, filters)
        unlabelled = bool(variables.unlabelled) and any(
            row.ref in variables.unlabelled for row in rows
        )
        listing = _Listing(rows=rows, gaps=(_LABELS_NOT_HELD,) if unlabelled else (), whole=True)

    named = (("origin", origin), ("source", source), ("dataset", dataset))
    binding = cursor.Binding(
        node=_PATH,
        relation="variables",
        projection=None,
        as_of=None,
        order="dcid",
        filters=tuple((name, value) for name, value in named if value is not None),
    )
    rows, next_cursor = _page(listing.rows, binding, cursor_token, limit)
    page = VariablesPage(
        items=[_item(row) for row in rows],
        next_cursor=next_cursor,
        complete=next_cursor is None and listing.whole,
        total=len(listing.rows) if listing.whole else None,
        gaps=list(listing.gaps),
        built_from={
            "origin_catalogue": catalogue.build_id,
            "coverage_index": coverage.manifest.build_id,
            "code_index": index.stamp.content_hash,
        },
    )
    return gapped_public_json(page.model_dump(mode="json"), request, transient_gap=False)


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


def build_variables_door() -> DoorContribution:
    """The variables route. Its literal path sits apart from the node route's."""
    router = APIRouter()
    # `response_model` documents the response body in OpenAPI. The handler's response passes
    # through.
    router.add_api_route(_PATH, list_variables, methods=["GET"], response_model=VariablesPage)
    return DoorContribution(
        router=router,
        registry_endpoints=path_registry_endpoints(router, {_PATH: "graph.variables"}),
        classify=classify_variables_exception,
        exception_types=(ListRequestInvalid, FilterNotHeld, VariablesNotServed),
        exception_exemplars=(
            ListRequestInvalid("/cursor", "exemplar"),
            FilterNotHeld("/source", "exemplar/dcid"),
            VariablesNotServed(),
        ),
    )
