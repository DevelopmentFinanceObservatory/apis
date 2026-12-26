"""`GET /api/graph/variables` and its Parquet table over the origin catalogue sample build and
the coverage fixture: a paged walk of the whole list, each filter, the total against the catalogue
counts, the cursor's binding to the filters, the gaps and the refusals; the table's weak `ETag`
and 304, columns and rows, its bytes in a second process, both routes read from any origin, and
one build per key shared by the startup warm-up and concurrent first requests."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import gc
import hashlib
import io
import json
import os
import subprocess
import sys
import threading
import time
import weakref
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from dfo_apis.graph.capability.codes import GRAPH_CODE_CATALOGUE
from dfo_apis.graph.capability.version import GRAPH_CAPABILITY_VERSION
from dfo_apis.graph.doors.v1.variables import build_variables_door
from dfo_apis.graph.operations import members, variables
from dfo_apis.graph.operations.schema import new_schema_cache
from dfo_apis.graph.operations.sources import new_provenance_doc_cache
from dfo_apis.graph.operations.variables import VariablesPage, warm_variables
from dfo_apis.graph.reads.deps import (
    GRAPH_DEPS_SLOT,
    DcpReadExecutor,
    GraphDeps,
    new_check_executor,
)
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
from dfo_data_tools.indexes.entity_resolution.shared import SharedResolver
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import (
    Catalogue,
    CatalogueSnapshot,
    UnTables,
    entry_ref,
)
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.indexes.series_coverage.schema import CoverageManifest
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from dfo_data_tools.platform.generation.provider import UNKNOWN_GENERATION
from dfo_data_tools.platform.web.app import Surface, create_app
from dfo_data_tools.platform.web.doors import combine_classifiers, flatten
from search.catalogue.counts import catalogue_counts
from tests.apis.datasets._release_doubles import bound_index
from tests.apis.graph.conftest import FakeGraphNodeReader, make_resolver
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import FakeCatalogue
from tests.data_tools.indexes.origin_catalogue.support import (
    CRS,
    CRS_VARIABLE,
    EUROSTAT_GDP,
    GDP,
    POPULATION,
    UN_VARIABLE,
    UN_VARIABLE_FEMALE,
    UN_WHO,
    WDI,
    WDI_DATASET,
    sample_un_mirror,
)
from tests.data_tools.indexes.series_coverage.support import V1, V2, V3, V5, build_test_index
from tests.data_tools.indexes.series_coverage.test_served_variables import (
    ledger_catalogue,
    ledger_code_index,
)
from tests.data_tools.materialise._ledger import LEDGER
from tests.search_catalogue.support import origin_snapshot

pytestmark = pytest.mark.usefixtures("_register_dfo_graph_pack")

_COVERED = sorted((V1, V2, V3, V5))


@dataclass
class _StaticCoverage:
    """Serves `index` as the coverage of one build, as `ReleaseCoverage` serves the bound
    release's."""

    index: CoverageIndex
    build_id: str = "coverage-0"

    def current(self) -> CoverageIndex:
        return self.index

    @property
    def stamp(self) -> str:
        return self.build_id

    @property
    def manifest(self) -> CoverageManifest:
        return self.snapshot().manifest

    def snapshot(self) -> CoverageSnapshot:
        manifest = CoverageManifest(
            stamp=self.build_id,
            build_id=self.build_id,
            built_at="2026-09-30T00:00:00Z",
            horizon=self.index.horizon,
        )
        return CoverageSnapshot(index=self.index, manifest=manifest, stamp=self.build_id)


def _app(
    shared: SharedResolver, catalogue: Catalogue, coverage: CoverageIndex | None = None
) -> FastAPI:
    graph = FakeGraphNodeReader()
    doors = (build_variables_door(),)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        with DcpReadExecutor(max_workers=1, thread_name_prefix="test-dcp") as dcp:
            GRAPH_DEPS_SLOT.set(
                app,
                GraphDeps(
                    graph=graph,
                    resolver=make_resolver(shared, graph=graph),
                    dcp_executor=dcp,
                    generation=UNKNOWN_GENERATION,
                    provenance_docs=new_provenance_doc_cache(
                        executor=dcp, generation=UNKNOWN_GENERATION
                    ),
                    coverage=_StaticCoverage(coverage or build_test_index()),
                    schema=new_schema_cache(entries=2, executor=dcp, generation=UNKNOWN_GENERATION),
                    dataset_usage=new_schema_cache(
                        entries=1, executor=dcp, generation=UNKNOWN_GENERATION
                    ),
                    origin_usage=new_schema_cache(
                        entries=2, executor=dcp, generation=UNKNOWN_GENERATION
                    ),
                    check_executor=new_check_executor(),
                ),
            )
            yield

    return create_app(
        [
            Surface(
                name="graph",
                prefix="/api/graph",
                router=flatten(doors),
                capability_version=GRAPH_CAPABILITY_VERSION,
                codes=GRAPH_CODE_CATALOGUE,
                classify=combine_classifiers(*(door.classify for door in doors)),
                exception_types=tuple(t for door in doors for t in door.exception_types),
                exception_exemplars=tuple(e for door in doors for e in door.exception_exemplars),
                lifespan=lifespan,
                request_scope=lambda: bound_catalogue(catalogue),
                public_paths=frozenset(path for door in doors for path in door.public_paths),
            )
        ]
    )


@pytest.fixture(autouse=True)
def _fresh_caches() -> Iterator[None]:
    """The door keeps its rows, and the members door its lists, per build id, which every
    sample shares."""
    variables.LATEST.clear()
    members.catalogue_lists.cache_clear()
    yield
    variables.LATEST.clear()
    members.catalogue_lists.cache_clear()


@pytest.fixture
def snapshot(tmp_path: Path) -> CatalogueSnapshot:
    return replace(origin_snapshot(tmp_path), un=UnTables(mirror=sample_un_mirror()))


@pytest.fixture
def serve(shared_resolver: SharedResolver) -> Callable[..., TestClient]:
    def serve(catalogue: Catalogue, coverage: CoverageIndex | None = None) -> TestClient:
        return TestClient(_app(shared_resolver, catalogue, coverage), raise_server_exceptions=False)

    return serve


@pytest.fixture
def client(serve, snapshot) -> Iterator[TestClient]:
    with serve(snapshot) as client:
        yield client


def _get(client: TestClient, **params: str | int) -> Any:
    return client.get("/api/graph/variables", params=params)


def _page(client: TestClient, **params: str | int) -> dict[str, Any]:
    response = _get(client, **params)
    assert response.status_code == 200, response.text
    return response.json()


def _walk(client: TestClient, **params: str | int) -> tuple[list[str], list[dict[str, Any]]]:
    page = _page(client, **params)
    pages = [page]
    while page["next_cursor"] is not None:
        page = _page(client, **{**params, "cursor": page["next_cursor"]})
        pages.append(page)
    return [item["ref"] for page in pages for item in page["items"]], pages


def _assert_refused(response: Any, status: int, code: str, pointer: str | None) -> None:
    assert response.status_code == status, response.text
    assert response.json()["code"] == code
    assert response.json().get("pointer") == pointer


def test_a_paged_walk_holds_the_whole_list_once_in_dcid_order(client):
    whole = _page(client)
    refs, pages = _walk(client, limit=2)

    assert refs == [item["ref"] for item in whole["items"]]
    assert refs == sorted(set(refs))
    assert len(pages) == (len(refs) + 1) // 2
    assert [page["complete"] for page in pages] == [False] * (len(pages) - 1) + [True]
    assert {page["total"] for page in pages} == {len(refs)}


def test_each_item_carries_its_label_origins_datasets_and_sources(client, snapshot):
    items = {item["ref"]: item for item in _page(client)["items"]}
    sources = sorted(
        row.source.ref
        for dataset in (EUROSTAT_GDP, WDI_DATASET)
        for row in snapshot.provenance_rows()
        if entry_ref(row) == dataset
    )

    assert items[GDP] == {
        "ref": GDP,
        "label": "Gross domestic product",
        "origins": ["data_commons"],
        "datasets": [EUROSTAT_GDP, WDI_DATASET],
        "sources": sources,
    }
    assert len(sources) == 2
    assert items[POPULATION]["origins"] == ["dfo", "data_commons"]
    assert items[UN_VARIABLE]["label"] == "Under-five mortality rate"


@pytest.mark.parametrize("un_system_enabled", [True, False], ids=["un-on", "un-off"])
def test_the_unfiltered_total_is_the_catalogue_s_indicators(serve, snapshot, un_system_enabled):
    catalogue = replace(snapshot, un_system_enabled=un_system_enabled)
    coverage = build_test_index()
    counts = catalogue_counts(
        catalogue=catalogue, coverage=coverage, datasets=set(), parties={}
    ).counts

    with serve(catalogue, coverage) as client:
        totals = {
            origin: _page(client, origin=origin, limit=1)["total"]
            for origin in ("dfo", "data_commons")
        }
        page = _page(client, limit=1)

    assert page["total"] == counts.indicators
    assert totals == {
        "dfo": counts.by_origin.dfo.indicators,
        "data_commons": counts.by_origin.data_commons.indicators,
    }


@pytest.mark.parametrize(
    ("params", "refs"),
    [
        pytest.param({"origin": "un"}, [UN_VARIABLE, UN_VARIABLE_FEMALE], id="origin"),
        pytest.param({"dataset": WDI_DATASET}, [GDP, POPULATION], id="dataset"),
        pytest.param({"dataset": CRS}, _COVERED, id="dataset-of-coverage"),
        pytest.param({"dataset": WDI_DATASET, "origin": "dfo"}, [POPULATION], id="combined"),
        pytest.param({"origin": "dfo"}, sorted((CRS_VARIABLE, POPULATION, *_COVERED)), id="dfo"),
    ],
)
def test_a_filter_keeps_its_variables(client, params, refs):
    walked, pages = _walk(client, limit=1, **params)

    assert walked == refs
    assert pages[-1]["complete"] is True
    assert pages[-1]["total"] == len(refs)


def test_a_source_keeps_the_variables_of_its_datasets(client, snapshot):
    source = snapshot.provenance(WDI)
    assert source is not None

    walked, _ = _walk(client, source=source.source.ref)

    assert GDP in walked
    assert POPULATION in walked
    assert UN_VARIABLE not in walked


def test_a_cursor_reused_under_other_filters_is_refused(client):
    page = _page(client, origin="dfo", limit=1)

    response = _get(client, origin="data_commons", limit=1, cursor=page["next_cursor"])

    _assert_refused(response, 400, "request_invalid", "/cursor")


@pytest.mark.parametrize(
    "stale",
    [
        pytest.param({}, id="dataset-not-held"),
        pytest.param({"origin": "base"}, id="origin-invalid"),
    ],
)
def test_a_cursor_from_another_listing_refuses_before_its_filters_are_read(serve, snapshot, stale):
    """The walk's dataset is not held under the new listing, so reading the filter first would
    refuse 404 at `/dataset`, and an invalid `origin` 400 at `/origin`. The cursor refuses
    first, so the client restarts."""
    with serve(snapshot) as client:
        page = _page(client, dataset=UN_WHO, limit=1)
    variables.LATEST.clear()
    members.catalogue_lists.cache_clear()
    with serve(replace(snapshot, un_system_enabled=False)) as client:
        response = _get(client, dataset=UN_WHO, limit=1, cursor=page["next_cursor"], **stale)

    assert page["next_cursor"] is not None
    _assert_refused(response, 400, "request_invalid", "/cursor")


@pytest.mark.parametrize(
    ("params", "status", "code", "pointer"),
    [
        pytest.param({"origin": "base"}, 400, "request_invalid", "/origin", id="origin"),
        pytest.param({"limit": 0}, 400, "request_invalid", "/limit", id="limit-0"),
        pytest.param({"limit": 5001}, 400, "request_invalid", "/limit", id="limit-past-max"),
        pytest.param({"limit": "1.5"}, 400, "request_invalid", "/limit", id="limit-fraction"),
        pytest.param({"limit": "abc"}, 400, "request_invalid", "/limit", id="limit-not-a-number"),
        pytest.param({"limit": "1e2"}, 400, "request_invalid", "/limit", id="limit-exponent"),
        pytest.param(
            {"limit": "5_001"}, 400, "request_invalid", "/limit", id="limit-spelt-past-max"
        ),
        pytest.param({"source": "dc/s/Nothing"}, 404, "node_not_held", "/source", id="source"),
        pytest.param({"dataset": "dc/d/Nothing"}, 404, "node_not_held", "/dataset", id="dataset"),
        pytest.param({"cursor": "not-a-cursor"}, 400, "request_invalid", "/cursor", id="cursor"),
    ],
)
def test_a_request_the_list_cannot_take_is_refused_at_its_member(
    client, params, status, code, pointer
):
    _assert_refused(_get(client, **params), status, code, pointer)


def test_a_member_provenance_is_refused_naming_its_dataset(client):
    response = _get(client, dataset=WDI)

    _assert_refused(response, 400, "request_invalid", "/dataset")
    assert WDI_DATASET in response.json()["detail"]


@pytest.mark.parametrize(
    "path",
    ["/api/graph/variables", "/api/graph/variables/table"],
    ids=["page", "table"],
)
def test_a_catalogue_holding_no_tables_is_refused_as_not_served(serve, path):
    with serve(FakeCatalogue()) as client:
        response = client.get(path)

    _assert_refused(response, 404, "not_found", None)
    assert response.json()["cause"]["code"] == "origin_not_served"


@pytest.mark.parametrize(
    ("every_variable_held", "gaps"),
    [
        pytest.param(True, ["origin_not_served"], id="labelled-build"),
        # The build's own gap comes first, as on every other page of the build.
        pytest.param(False, ["labels_not_held", "origin_not_served"], id="unlabelled-build"),
    ],
)
def test_the_un_origin_off_answers_a_partial_list(
    serve, snapshot, monkeypatch, every_variable_held, gaps
):
    if every_variable_held:
        monkeypatch.setattr(CatalogueSnapshot, "held_arcs", lambda self, ref: {})
    with serve(replace(snapshot, un_system_enabled=False)) as client:
        page = _page(client, origin="un")

    assert page["items"] == []
    assert page["complete"] is False
    assert page["total"] is None
    assert page["gaps"] == gaps


def test_a_page_names_the_un_switch_its_build_bound(serve, snapshot):
    """The UN switch is part of the build key but no table build, so two listings that differ
    only in it share `built_from` and differ in `origins_served`."""
    with serve(snapshot) as client:
        on = _page(client, limit=1)
    with serve(replace(snapshot, un_system_enabled=False)) as client:
        off = _page(client, limit=1)

    assert on["built_from"] == off["built_from"]
    assert on["origins_served"] == ["dfo", "data_commons", "un"]
    assert off["origins_served"] == ["dfo", "data_commons"]


@pytest.mark.parametrize(
    ("params", "gaps"),
    [
        # The CRS variable and the coverage variables have no table naming them.
        pytest.param({}, ["labels_not_held"], id="unlabelled"),
        # The gap describes the build: a filter keeping only labelled rows still carries it.
        pytest.param({"dataset": WDI_DATASET}, ["labels_not_held"], id="labelled-selection"),
    ],
)
def test_a_build_holding_a_variable_no_table_names_carries_a_gap_on_every_page(
    client, params, gaps
):
    page = _page(client, **params)

    assert page["gaps"] == gaps
    assert page["complete"] is True


def test_a_build_with_every_variable_held_carries_no_gap_on_any_page(client, monkeypatch):
    # Every variable counts as held by an arc table, so no row is one no table holds.
    monkeypatch.setattr(CatalogueSnapshot, "held_arcs", lambda self, ref: {})
    unfiltered = _page(client)
    filtered = _page(client, origin="dfo")

    assert unfiltered["gaps"] == filtered["gaps"] == []


def test_a_page_is_public_with_an_etag_and_names_its_builds(client):
    response = _get(client)

    assert response.headers["cache-control"] == "public, no-cache"
    assert "etag" in response.headers
    assert set(response.json()["built_from"]) == {
        "origin_catalogue",
        "coverage_index",
        "code_index",
        "graph_release",
    }


def test_each_dataset_lists_what_the_members_route_lists_for_it(serve, tmp_path):
    index = ledger_code_index()
    catalogue = ledger_catalogue(tmp_path, index)
    with bound_catalogue(catalogue):
        datasets = {
            *members.catalogue_lists(catalogue.build_id).provenances_by_dataset,
            *(d for d in index.variables_by_provenance if catalogue.provenance(d) is None),
        }
        listed = {dataset: members.variables(dataset, index).rows for dataset in datasets}
    assert any(listed.values())

    with bound_index(index), serve(catalogue) as client:
        walked = {dataset: set(_walk(client, dataset=dataset)[0]) for dataset in datasets}

    assert {d: set(v) - walked[d] for d, v in listed.items() if set(v) - walked[d]} == {}


@pytest.mark.parametrize(
    "split",
    [
        pytest.param({}, id="whole-ledger"),
        pytest.param(
            {"north": "dc/d/LedgerNorthOnly", "south": "dc/d/LedgerSouthOnly"}, id="split-ledger"
        ),
    ],
)
def test_no_dataset_lists_a_code_index_variable_the_members_route_does_not_list(
    serve, tmp_path, split
):
    """The converse of the test above, over the variables the code index lists under a
    dataset. A Dataset holding only some members of a declared dataset lists none of them, as
    the members route refuses it. With no Dataset holding every member they are listed under
    the declared dataset's own id, as the members route lists them."""
    index = ledger_code_index()
    catalogue = ledger_catalogue(tmp_path, index, **split)
    indexed = {v for dcids in index.variables_by_provenance.values() for v in dcids}
    members.catalogue_lists.cache_clear()
    try:
        with bound_catalogue(catalogue):
            datasets = {
                *members.catalogue_lists(catalogue.build_id).provenances_by_dataset,
                *(d for d in index.variables_by_provenance if catalogue.provenance(d) is None),
            }
            listed: dict[str, set[str]] = {}
            for dataset in datasets:
                # A Dataset the members route refuses the variables route refuses too.
                with contextlib.suppress(members.RelationLacked):
                    listed[dataset] = set(members.variables(dataset, index).rows)
        with bound_index(index), serve(catalogue) as client:
            walked = {d: set(_walk(client, dataset=d)[0]) & indexed for d in listed}
    finally:
        members.catalogue_lists.cache_clear()

    assert walked[LEDGER] == {"Ledger_A", "Ledger_B"}
    assert {d: v - listed[d] for d, v in walked.items() if v - listed[d]} == {}


@pytest.mark.parametrize(
    ("split", "refused"),
    [
        pytest.param({}, set(), id="whole-ledger"),
        pytest.param(
            {"north": "dc/d/LedgerNorthOnly", "south": "dc/d/LedgerSouthOnly"},
            {"dc/d/LedgerNorthOnly", "dc/d/LedgerSouthOnly"},
            id="split-ledger",
        ),
    ],
)
def test_an_entry_holding_some_members_of_a_declared_dataset_is_no_dataset_ref(
    serve, tmp_path, split, refused
):
    """A Dataset holding some members of the Ledger and not all is refused at `/dataset` naming
    the Ledger, as the members route refuses it, and the table does not hold it. A Dataset
    holding every member stays a ref, as does the Ledger's own id where it lists the Ledger's
    variables."""
    index = ledger_code_index()
    catalogue = ledger_catalogue(tmp_path, index, **split)
    with bound_index(index), serve(catalogue) as client:
        _, table = _table(client)
        answers = {entry: _get(client, dataset=entry) for entry in {LEDGER, *split.values()}}
    held = set(json.loads(pq.read_schema(io.BytesIO(table.content)).metadata[b"datasets_held"]))

    assert held.isdisjoint(refused)
    for entry, response in answers.items():
        if entry in refused:
            _assert_refused(response, 400, "request_invalid", "/dataset")
            assert LEDGER in response.json()["detail"]
        else:
            assert response.status_code == 200, response.text
            assert entry in held


def test_a_dataset_whose_variables_search_serves_none_of_is_a_ref(serve, tmp_path):
    """With the Ledger split, its own id is the ref the members route lists its variables
    under. Search serves none of them here, and the Ledger is still held and answers an empty,
    complete list."""
    index = ledger_code_index()
    catalogue = ledger_catalogue(
        tmp_path, index, north="dc/d/LedgerNorthOnly", south="dc/d/LedgerSouthOnly"
    )
    ledger_variables = set(index.variables_by_provenance[LEDGER])
    catalogue = replace(
        catalogue,
        tables=replace(
            catalogue.tables, dfo_variables=catalogue.tables.dfo_variables - ledger_variables
        ),
    )
    with bound_catalogue(catalogue):
        listed = set(members.variables(LEDGER, index).rows)
    with bound_index(index), serve(catalogue) as client:
        _, response = _table(client)
        page = _page(client, dataset=LEDGER)
    table = pq.read_table(io.BytesIO(response.content))
    held = set(json.loads(table.schema.metadata[b"datasets_held"]))

    assert listed == ledger_variables
    assert LEDGER in held
    assert (page["items"], page["complete"], page["total"]) == ([], True, 0)
    assert held >= {dataset for row in table.to_pylist() for dataset in row["datasets"]}


def test_the_rows_are_built_once_per_key(client, monkeypatch):
    built: list[int] = []
    build = variables.build

    def counted(*args: Any) -> Any:
        built.append(1)
        return build(*args)

    monkeypatch.setattr(variables, "build", counted)
    _walk(client, limit=3)
    _page(client, origin="dfo")

    assert len(built) == 1


# --- the Parquet table -----------------------------------------------------------------------

_TABLE = "/api/graph/variables/table"

_COLUMNS = [
    ("stat_var", pa.string()),
    ("name", pa.string()),
    ("origins", pa.list_(pa.field("element", pa.string(), nullable=False))),
    ("datasets", pa.list_(pa.field("element", pa.string(), nullable=False))),
    ("sources", pa.list_(pa.field("element", pa.string(), nullable=False))),
]

# Binds the session release as `tests.conftest` does, builds the rows and table from the same
# sample build and coverage fixture as `client`, and prints the table's digest.
_BUILD_IN_CHILD = """
import tempfile
from dataclasses import replace
from pathlib import Path

import tests.conftest as session


class _Config:
    def addinivalue_line(self, *_: object) -> None: ...


session.pytest_configure(_Config())
from dfo_apis.graph.operations import variables
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import UnTables
from tests.apis.graph.doors.test_variables_door import _StaticCoverage
from tests.data_tools.indexes.origin_catalogue.support import sample_un_mirror
from tests.search_catalogue.support import origin_snapshot
from tests.data_tools.indexes.series_coverage.support import build_test_index

try:
    with tempfile.TemporaryDirectory() as base:
        snapshot = replace(origin_snapshot(Path(base)), un=UnTables(mirror=sample_un_mirror()))
        with bound_catalogue(snapshot):
            bound = variables.bind_variables(_StaticCoverage(build_test_index()))
            print(variables.build(bound).digest)
finally:
    session.pytest_unconfigure(_Config())
"""


def _table(client: TestClient, **headers: str) -> tuple[str, Any]:
    """The digest the weak `ETag` names, and the 200 carrying it, identity-encoded unless
    `headers` ask otherwise."""
    response = client.get(_TABLE, headers={"accept-encoding": "identity", **headers})
    assert response.status_code == 200, response.text
    etag = response.headers["etag"]
    assert etag.startswith('W/"') and etag.endswith('"')
    return etag.removeprefix('W/"').removesuffix('"'), response


@pytest.mark.parametrize("encoding", ["identity", "gzip"])
def test_the_table_answers_under_the_weak_etag_of_its_identity_bytes(client, encoding):
    """The tag names the identity Parquet bytes, so both encodings carry one tag and a client
    checks the decoded body against it."""
    identity_digest, _ = _table(client)
    digest, response = _table(client, **{"accept-encoding": encoding})

    assert digest == identity_digest
    assert len(digest) == 64 and digest == digest.lower()
    assert hashlib.sha256(response.content).hexdigest() == digest
    assert response.headers.get("content-encoding", "identity") == encoding
    assert response.headers["content-type"] == "application/vnd.apache.parquet"
    assert response.headers["cache-control"] == "public, max-age=60"
    assert response.headers["vary"] == "Accept-Encoding, Origin"


@pytest.mark.parametrize("encoding", ["identity", "gzip"])
@pytest.mark.parametrize(
    "if_none_match",
    [
        pytest.param('W/"{digest}"', id="weak"),
        pytest.param('"{digest}"', id="strong"),
        pytest.param('W/"{other}", "{digest}"', id="listed"),
        pytest.param("*", id="star"),
    ],
)
def test_a_request_naming_the_digest_answers_304(client, if_none_match, encoding):
    digest, _ = _table(client)
    other = hashlib.sha256(digest.encode()).hexdigest()

    response = client.get(
        _TABLE,
        headers={
            "accept-encoding": encoding,
            "if-none-match": if_none_match.format(digest=digest, other=other),
        },
    )

    assert response.status_code == 304
    assert response.content == b""
    assert response.headers["etag"] == f'W/"{digest}"'
    assert response.headers["cache-control"] == "public, max-age=60"
    assert response.headers["vary"] == "Accept-Encoding, Origin"


def test_a_request_naming_another_digest_answers_the_table(client):
    digest, _ = _table(client)
    other = hashlib.sha256(digest.encode()).hexdigest()

    response = client.get(_TABLE, headers={"if-none-match": f'W/"{other}"'})

    assert response.status_code == 200
    assert response.headers["etag"] == f'W/"{digest}"'


def test_no_route_serves_the_table_by_digest(client):
    digest, _ = _table(client)

    response = client.get(f"{_TABLE}/{digest}")

    _assert_refused(response, 404, "not_found", None)
    assert "cause" not in response.json()


@pytest.mark.parametrize("path", ["/api/graph/variables", _TABLE], ids=["page", "table"])
def test_any_origin_reads_both_routes_and_their_etag(client, path):
    origin = "https://elsewhere.example"

    response = client.get(path, headers={"origin": origin})
    preflight = client.options(
        path,
        headers={
            "origin": origin,
            "access-control-request-method": "GET",
            "access-control-request-headers": "if-none-match",
        },
    )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "*"
    exposed = [
        name.strip() for name in response.headers["access-control-expose-headers"].split(",")
    ]
    assert "ETag" in exposed
    assert preflight.status_code == 200
    assert preflight.headers["access-control-allow-origin"] == "*"
    assert "if-none-match" in preflight.headers["access-control-allow-headers"]


def test_the_table_holds_the_json_route_s_whole_list(client):
    _, pages = _walk(client, limit=3)
    items = [item for page in pages for item in page["items"]]
    _, response = _table(client)

    table = pq.read_table(io.BytesIO(response.content))

    assert [(field.name, field.type) for field in table.schema] == _COLUMNS
    assert table.schema.field("name").nullable
    assert table.to_pylist() == [
        {
            "stat_var": item["ref"],
            "name": item["label"],
            "origins": item["origins"],
            "datasets": item["datasets"],
            "sources": item["sources"],
        }
        for item in items
    ]
    metadata = table.schema.metadata
    assert json.loads(metadata[b"built_from"]) == pages[-1]["built_from"]
    assert json.loads(metadata[b"gaps"]) == pages[-1]["gaps"] == ["labels_not_held"]
    assert metadata[b"complete"] == b"true"


def test_the_table_lists_the_sources_and_datasets_the_json_route_accepts(client):
    _, response = _table(client)
    table = pq.read_table(io.BytesIO(response.content))
    metadata = table.schema.metadata
    sources = json.loads(metadata[b"sources_held"])
    datasets = json.loads(metadata[b"datasets_held"])
    rows = table.to_pylist()

    assert sources == sorted(sources) and datasets == sorted(datasets)
    assert len(sources) >= 2 and len(datasets) >= 2
    for ref in sources:
        assert _get(client, source=ref, limit=1).status_code == 200
    for ref in datasets:
        assert _get(client, dataset=ref, limit=1).status_code == 200
    for param in ("source", "dataset"):
        refused = _get(client, **{param: "no-such-ref"})
        _assert_refused(refused, 404, "node_not_held", f"/{param}")
    # Every ref a row names is held.
    assert set(datasets) >= {dataset for row in rows for dataset in row["datasets"]}
    assert set(sources) >= {source for row in rows for source in row["sources"]}


@pytest.mark.parametrize(
    ("un_system_enabled", "served"),
    [(True, ["dfo", "data_commons", "un"]), (False, ["dfo", "data_commons"])],
    ids=["un-on", "un-off"],
)
def test_the_table_names_the_origins_the_deployment_serves(
    serve, snapshot, un_system_enabled, served
):
    """A client filtering the table to `un` reads `origins_served` to answer as `origin=un`
    does: complete with the UN origin on, incomplete with it off."""
    with serve(replace(snapshot, un_system_enabled=un_system_enabled)) as client:
        _, response = _table(client)
        page = _page(client, origin="un")

    metadata = pq.read_schema(io.BytesIO(response.content)).metadata
    assert json.loads(metadata[b"origins_served"]) == page["origins_served"] == served
    assert page["complete"] is ("un" in served)


def test_a_row_names_each_source_listing_one_of_its_datasets(client, snapshot):
    """A row names a source exactly when the source index lists one of the row's datasets under
    it, so the table's `sources` and the route's `source` filter keep the same rows."""
    with bound_catalogue(snapshot):
        datasets_by_source = members.catalogue_lists(snapshot.build_id).datasets_by_source
    _, response = _table(client)
    rows = pq.read_table(io.BytesIO(response.content)).to_pylist()

    held = {
        source: {
            row["stat_var"]
            for row in rows
            if not {dataset.ref for dataset in datasets}.isdisjoint(row["datasets"])
        }
        for source, datasets in datasets_by_source.items()
    }
    named = {
        source: {row["stat_var"] for row in rows if source in row["sources"]}
        for source in datasets_by_source
    }
    walked = {source: set(_walk(client, source=source)[0]) for source, refs in held.items() if refs}

    assert sum(map(bool, held.values())) >= 2
    assert named == held
    assert walked == {source: held[source] for source in walked}


def test_another_process_builds_the_same_table_from_the_same_builds(client):
    """The child builds the rows as well as the bytes under another hash seed, so an order that
    follows set or dict iteration fails here. Its imports and session release take a few
    seconds, which this test pays once."""
    digest, _ = _table(client)

    child = subprocess.run(
        [sys.executable, "-c", _BUILD_IN_CHILD],
        capture_output=True,
        text=True,
        cwd=Path(__file__).parents[4],
        env={**os.environ, "PYTHONHASHSEED": "4321"},
        check=True,
        timeout=120,
    )

    assert child.stdout.strip().splitlines()[-1] == digest


def test_the_warm_up_builds_once_for_every_route(client, snapshot, monkeypatch):
    built: list[int] = []
    build = variables.build

    def counted(*args: Any) -> Any:
        built.append(1)
        return build(*args)

    monkeypatch.setattr(variables, "build", counted)
    with bound_catalogue(snapshot):
        asyncio.run(warm_variables(_StaticCoverage(build_test_index())))
    assert built == [1]

    _table(client)
    _page(client, limit=5000)

    assert built == [1]


def test_concurrent_first_requests_share_one_build(client, monkeypatch):
    built: list[int] = []
    build = variables.build
    started = threading.Event()

    def slow(*args: Any) -> Any:
        built.append(1)
        started.set()
        # Long enough for every request to arrive while the build runs.
        time.sleep(0.3)
        return build(*args)

    monkeypatch.setattr(variables, "build", slow)
    paths = [_TABLE, "/api/graph/variables"] * 4
    # Each request carries the bound release in its own copy of this context.
    contexts = [contextvars.copy_context() for _ in paths]

    def get(at: int) -> Any:
        return contexts[at].run(client.get, paths[at])

    with ThreadPoolExecutor(len(paths)) as pool:
        responses = list(pool.map(get, range(len(paths))))

    assert started.is_set()
    assert built == [1]
    assert {response.status_code for response in responses} == {200}
    assert len({response.headers["etag"] for response in responses[::2]}) == 1


def test_a_failed_build_is_not_kept(client, monkeypatch):
    build = variables.build
    calls: list[int] = []

    def failing_once(*args: Any) -> Any:
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("build failed")
        return build(*args)

    monkeypatch.setattr(variables, "build", failing_once)

    assert client.get(_TABLE).status_code == 500
    assert client.get(_TABLE).status_code == 200
    assert len(calls) == 2


def test_a_gzip_page_carries_the_weak_form_of_the_identity_etag(client):
    """The page is gzip-encoded off the event loop with the headers the gzip middleware gives
    a JSON response."""
    identity = _get_encoded(client, "identity")
    zipped = _get_encoded(client, "gzip")
    etag = identity.headers["etag"]

    assert zipped.headers["content-encoding"] == "gzip"
    assert zipped.headers["etag"] == f"W/{etag}"
    assert zipped.json() == identity.json()
    assert VariablesPage.model_validate(identity.json()).model_dump(mode="json") == identity.json()
    for named in (etag, f"W/{etag}"):
        revalidated = _get_encoded(client, "gzip", if_none_match=named)
        assert revalidated.status_code == 304
        assert revalidated.headers["etag"] == named


def _get_encoded(client: TestClient, encoding: str, if_none_match: str | None = None) -> Any:
    headers = {"accept-encoding": encoding}
    if if_none_match is not None:
        headers["if-none-match"] = if_none_match
    return client.get("/api/graph/variables", headers=headers)


def test_a_selection_is_scanned_once_however_empty(client, monkeypatch):
    scans: list[Any] = []
    scan = variables.Variables._scan

    def counted(self: Any, filters: Any) -> Any:
        scans.append(filters)
        return scan(self, filters)

    monkeypatch.setattr(variables.Variables, "_scan", counted)
    first = _page(client, origin="un", dataset=WDI_DATASET)
    second = _page(client, origin="un", dataset=WDI_DATASET)

    assert first == second
    assert (first["items"], first["total"], first["complete"]) == ([], 0, True)
    assert len(scans) == 1


def test_the_selections_asked_for_least_recently_are_dropped_first(client, monkeypatch):
    scans: list[Any] = []
    scan = variables.Variables._scan

    def counted(self: Any, filters: Any) -> Any:
        scans.append(filters[0])
        return scan(self, filters)

    monkeypatch.setattr(variables.Variables, "_scan", counted)
    monkeypatch.setattr(variables, "SELECTIONS_KEPT", 2)
    for origin in ("dfo", "un", "dfo", "data_commons", "dfo", "un"):
        _page(client, origin=origin)

    assert scans == ["dfo", "un", "data_commons", "un"]


def _key(catalogue: str) -> variables.ListingKey:
    return variables.ListingKey(
        catalogue=catalogue, release="r", coverage="c", code_index="i", un_system_enabled=True
    )


def _returning(value: Any) -> Callable[[], Any]:
    """A build answering `value`, which stands in for the rows."""
    return lambda: value


def test_a_request_bound_to_older_builds_never_evicts_a_newer_running_build():
    """During a swap, requests bound to the old builds and to the new ones each share their
    own build; a third key drops the oldest finished build and keeps the running one."""
    latest = variables.Latest()
    old, new, third = _key("old"), _key("new"), _key("third")
    built: list[str] = []
    release = threading.Event()

    def build(name: str, *, wait: bool = False) -> Callable[[], Any]:
        def run() -> Any:
            built.append(name)
            if wait:
                release.wait(5)
            return name

        return run

    async def swap() -> None:
        assert await latest.get(old, build("old")) == "old"
        running = asyncio.ensure_future(latest.get(new, build("new", wait=True)))
        await asyncio.sleep(0)
        assert await latest.get(old, build("old")) == "old"
        assert await latest.get(third, build("third")) == "third"
        joined = asyncio.ensure_future(latest.get(new, build("new")))
        release.set()
        assert await running == await joined == "new"

    asyncio.run(swap())

    assert built == ["old", "new", "third"]
    assert latest.peek(old) is None


def test_a_build_whose_thread_does_not_start_fails_and_is_not_kept(monkeypatch):
    latest = variables.Latest()
    start = threading.Thread.start
    starts: list[int] = []

    def refuse_once(self: threading.Thread) -> None:
        starts.append(1)
        if len(starts) == 1:
            raise RuntimeError("can't start new thread")
        start(self)

    monkeypatch.setattr(threading.Thread, "start", refuse_once)

    async def twice() -> Any:
        with pytest.raises(RuntimeError, match="can't start new thread"):
            await asyncio.wait_for(latest.get(_key("a"), _returning("a")), 2)
        return await asyncio.wait_for(latest.get(_key("a"), _returning("a")), 2)

    assert asyncio.run(twice()) == "a"


def test_a_failed_build_holds_none_of_its_locals():
    """A caller keeping the exception, as a log record does, keeps no rows the build made."""
    latest = variables.Latest()
    made: list[weakref.ref[Any]] = []

    class _Rows:
        pass

    def failing() -> Any:
        rows = _Rows()
        made.append(weakref.ref(rows))
        raise RuntimeError("build failed")

    async def fail() -> pytest.ExceptionInfo[RuntimeError]:
        with pytest.raises(RuntimeError) as raised:
            await latest.get(_key("a"), failing)
        return raised

    raised = asyncio.run(fail())
    gc.collect()

    assert raised.value.__traceback__ is not None
    assert made[0]() is None
    assert latest.peek(_key("a")) is None


@pytest.mark.parametrize("limit", [" 2", "2 ", "+2", "02", "2.0", "0_2"])
def test_a_limit_a_declared_int_parameter_takes_is_accepted(client, limit):
    page = _page(client, limit=limit)

    assert len(page["items"]) == 2
    assert page["next_cursor"] is not None


def test_a_page_names_its_listing_by_the_table_s_digest(client):
    digest, _ = _table(client)

    assert {_page(client, limit=1)["listing"], _page(client, origin="dfo")["listing"]} == {digest}


def test_a_cursor_issued_under_another_listing_is_refused(serve, snapshot, monkeypatch):
    """Two listings naming the same builds and origins, as two instances whose packaged source
    registries differ do, differ in `listing`, and a cursor from one refuses under the other."""
    with serve(snapshot) as client:
        first = _page(client, limit=1)
    variables.LATEST.clear()
    # Every variable now counts as labelled, so the rows change under the same builds.
    monkeypatch.setattr(CatalogueSnapshot, "held_arcs", lambda self, ref: {})
    with serve(snapshot) as client:
        second = _page(client, limit=1)
        response = _get(client, limit=1, cursor=first["next_cursor"])
        resumed = _get(client, limit=1, cursor=second["next_cursor"])

    assert (first["built_from"], first["origins_served"]) == (
        second["built_from"],
        second["origins_served"],
    )
    assert first["listing"] != second["listing"]
    _assert_refused(response, 400, "request_invalid", "/cursor")
    assert resumed.status_code == 200


def test_running_builds_never_evict_the_newest_finished_build():
    """With one build finished and two running, the finished build stays until two builds
    finish after it, and the build finished first among them is kept with the newest."""
    latest = variables.Latest()
    first, second, third = _key("first"), _key("second"), _key("third")
    gates = {name: threading.Event() for name in ("second", "third")}

    def build(name: str) -> Callable[[], Any]:
        def run() -> Any:
            if name in gates:
                gates[name].wait(5)
            return name

        return run

    async def order() -> None:
        assert await latest.get(first, build("first")) == "first"
        second_build = asyncio.ensure_future(latest.get(second, build("second")))
        third_build = asyncio.ensure_future(latest.get(third, build("third")))
        await asyncio.sleep(0)
        assert latest.peek(first) == "first"
        gates["third"].set()
        assert await third_build == "third"
        assert (latest.peek(first), latest.peek(third)) == ("first", "third")
        gates["second"].set()
        assert await second_build == "second"

    asyncio.run(order())

    assert (latest.peek(first), latest.peek(third), latest.peek(second)) == (
        None,
        "third",
        "second",
    )
