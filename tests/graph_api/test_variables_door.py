"""`GET /api/graph/variables` and its Parquet table over the origin catalogue sample build and
the coverage fixture: a paged walk of the whole list, each filter, the total against the catalogue
counts, the cursor's binding to the filters, the gaps and the refusals; the table's redirect,
digest, columns and rows, its bytes in a second process, and one build per key shared by the
startup warm-up and concurrent first requests."""

from __future__ import annotations

import asyncio
import contextvars
import hashlib
import io
import json
import os
import subprocess
import sys
import threading
import time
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

from dfo_platform.app import Surface, create_app
from dfo_platform.doors import combine_classifiers, flatten
from entity_resolution.shared import SharedResolver
from graph_api.codes import GRAPH_CODE_CATALOGUE
from graph_api.deps import GRAPH_DEPS_SLOT, DcpReadExecutor, GraphDeps, new_check_executor
from graph_api.doors import members, variables
from graph_api.doors.schema import new_schema_cache
from graph_api.doors.sources import new_provenance_doc_cache
from graph_api.doors.variables import build_variables_door, warm_variables
from graph_api.version import GRAPH_CAPABILITY_VERSION
from graph_generation import UNKNOWN_GENERATION
from origin_catalogue import Catalogue, CatalogueSnapshot, bound_catalogue
from origin_catalogue.catalogue import UnTables, entry_ref
from search.catalogue.counts import catalogue_counts
from series_coverage.index import CoverageIndex
from series_coverage.schema import CoverageManifest
from series_coverage.shared import CoverageSnapshot
from tests.datasets_api._release_doubles import bound_index
from tests.origin_catalogue.fake_catalogue import FakeCatalogue
from tests.origin_catalogue.support import (
    CRS,
    CRS_VARIABLE,
    EUROSTAT_GDP,
    GDP,
    POPULATION,
    UN_VARIABLE,
    UN_VARIABLE_FEMALE,
    WDI,
    WDI_DATASET,
    sample_un_mirror,
)
from tests.search_catalogue.support import origin_snapshot
from tests.series_coverage.support import V1, V2, V3, V5, build_test_index
from tests.series_coverage.test_served_variables import _ledger_catalogue, _ledger_code_index

from .conftest import FakeGraphNodeReader, make_resolver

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
            )
        ]
    )


@pytest.fixture(autouse=True)
def _fresh_caches() -> Iterator[None]:
    """The door keeps its rows, and the members door its lists, per build id, which every
    sample shares."""
    variables._LATEST.clear()
    members._catalogue_lists.cache_clear()
    yield
    variables._LATEST.clear()
    members._catalogue_lists.cache_clear()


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
    ("params", "status", "code", "pointer"),
    [
        pytest.param({"origin": "base"}, 400, "request_invalid", "/origin", id="origin"),
        pytest.param({"limit": 0}, 400, "request_invalid", "/limit", id="limit-0"),
        pytest.param({"limit": 5001}, 400, "request_invalid", "/limit", id="limit-past-max"),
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
    ["/api/graph/variables", "/api/graph/variables/table", "/api/graph/variables/table/0"],
    ids=["page", "table", "table-digest"],
)
def test_a_catalogue_holding_no_tables_is_refused_as_not_served(serve, path):
    with serve(FakeCatalogue()) as client:
        response = client.get(path, follow_redirects=False)

    _assert_refused(response, 404, "not_found", None)
    assert response.json()["cause"]["code"] == "origin_not_served"


def test_the_un_origin_off_answers_a_partial_list(serve, snapshot):
    with serve(replace(snapshot, un_system_enabled=False)) as client:
        page = _page(client, origin="un")

    assert page["items"] == []
    assert page["complete"] is False
    assert page["total"] is None
    assert page["gaps"] == ["origin_not_served"]


@pytest.mark.parametrize(
    ("params", "gaps"),
    [
        # The CRS variable and the coverage variables have no table naming them.
        pytest.param({}, ["labels_not_held"], id="unlabelled"),
        # A held variable with no name is no gap.
        pytest.param({"dataset": WDI_DATASET}, [], id="labelled"),
    ],
)
def test_a_list_holding_a_variable_no_table_names_carries_a_gap(client, params, gaps):
    page = _page(client, **params)

    assert page["gaps"] == gaps
    assert page["complete"] is True


def test_a_page_is_public_with_an_etag_and_names_its_builds(client):
    response = _get(client)

    assert response.headers["cache-control"] == "public, max-age=300"
    assert "etag" in response.headers
    assert set(response.json()["built_from"]) == {
        "origin_catalogue",
        "coverage_index",
        "code_index",
    }


def test_each_dataset_lists_what_the_members_route_lists_for_it(serve, tmp_path):
    index = _ledger_code_index()
    catalogue = _ledger_catalogue(tmp_path, index)
    with bound_catalogue(catalogue):
        datasets = {
            *members._catalogue_lists(catalogue.build_id).provenances_by_dataset,
            *(d for d in index.variables_by_provenance if catalogue.provenance(d) is None),
        }
        listed = {dataset: members._variables(dataset, index).rows for dataset in datasets}
    assert any(listed.values())

    with bound_index(index), serve(catalogue) as client:
        walked = {dataset: set(_walk(client, dataset=dataset)[0]) for dataset in datasets}

    assert {d: set(v) - walked[d] for d, v in listed.items() if set(v) - walked[d]} == {}


def test_the_rows_are_built_once_per_key(client, monkeypatch):
    built: list[int] = []
    build = variables._build

    def counted(*args: Any) -> Any:
        built.append(1)
        return build(*args)

    monkeypatch.setattr(variables, "_build", counted)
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

# Re-encodes the rows on stdin with `encode_table`, each distinct list one shared tuple as the
# row builder gives them, and prints the sha256 of the bytes.
_ENCODE_IN_CHILD = """
import hashlib, json, sys
from graph_api.variables_table import encode_table
from series_coverage.served_variables import VariableRow
sent = json.load(sys.stdin)
shared = {}
def one(values):
    value = tuple(values)
    return shared.setdefault(value, value)
rows = [
    VariableRow(ref=r, label=n, origins=one(o), datasets=one(d), sources=one(s))
    for r, n, o, d, s in sent["rows"]
]
body = encode_table(rows, built_from=sent["built_from"], gaps=sent["gaps"])
print(hashlib.sha256(body).hexdigest())
"""


def _table(client: TestClient) -> tuple[str, Any]:
    """The digest the redirect names, and the response serving it identity-encoded."""
    redirect = client.get(_TABLE, follow_redirects=False)
    assert redirect.status_code == 303, redirect.text
    location = redirect.headers["location"]
    assert location.startswith(f"{_TABLE}/")
    return location.removeprefix(f"{_TABLE}/"), client.get(
        location, headers={"accept-encoding": "identity"}
    )


def test_the_redirect_names_the_sha256_of_the_table_it_serves(client):
    redirect = client.get(_TABLE, follow_redirects=False)
    digest, response = _table(client)

    assert redirect.headers["cache-control"] == "public, max-age=60"
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/vnd.apache.parquet"
    assert response.headers["cache-control"] == "public, max-age=31536000, immutable"
    assert hashlib.sha256(response.content).hexdigest() == digest
    etag = response.headers["etag"]
    assert not etag.startswith("W/")
    revalidated = client.get(
        f"{_TABLE}/{digest}", headers={"accept-encoding": "identity", "if-none-match": etag}
    )
    assert revalidated.status_code == 304


def test_the_table_answers_gzip_for_a_client_that_takes_it(client):
    digest, identity = _table(client)

    response = client.get(f"{_TABLE}/{digest}", headers={"accept-encoding": "gzip"})

    assert response.headers["content-encoding"] == "gzip"
    assert response.headers["etag"] != identity.headers["etag"]
    assert response.content == identity.content


def test_a_digest_the_instance_does_not_hold_is_not_found(client):
    digest, _ = _table(client)
    other = hashlib.sha256(digest.encode()).hexdigest()

    _assert_refused(client.get(f"{_TABLE}/{other}"), 404, "not_found", None)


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


def test_a_row_names_each_source_listing_one_of_its_datasets(client, snapshot):
    """A row names a source exactly when the source index lists one of the row's datasets under
    it, so the table's `sources` and the route's `source` filter keep the same rows."""
    with bound_catalogue(snapshot):
        datasets_by_source = members._catalogue_lists(snapshot.build_id).datasets_by_source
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


def test_the_table_bytes_are_the_same_in_another_process(client):
    """The second interpreter takes a few seconds to import, which this test pays once."""
    digest, response = _table(client)
    table = pq.read_table(io.BytesIO(response.content))
    sent = {
        "rows": [list(row.values()) for row in table.to_pylist()],
        "built_from": json.loads(table.schema.metadata[b"built_from"]),
        "gaps": json.loads(table.schema.metadata[b"gaps"]),
    }

    child = subprocess.run(
        [sys.executable, "-c", _ENCODE_IN_CHILD],
        input=json.dumps(sent),
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONHASHSEED": "4321"},
        check=True,
        timeout=120,
    )

    assert child.stdout.strip() == digest


def test_the_warm_up_builds_once_for_every_route(client, snapshot, monkeypatch):
    built: list[int] = []
    build = variables._build

    def counted(*args: Any) -> Any:
        built.append(1)
        return build(*args)

    monkeypatch.setattr(variables, "_build", counted)
    with bound_catalogue(snapshot):
        asyncio.run(warm_variables(_StaticCoverage(build_test_index())))
    assert built == [1]

    _table(client)
    _page(client, limit=5000)

    assert built == [1]


def test_concurrent_first_requests_share_one_build(client, monkeypatch):
    built: list[int] = []
    build = variables._build
    started = threading.Event()

    def slow(*args: Any) -> Any:
        built.append(1)
        started.set()
        # Long enough for every request to arrive while the build runs.
        time.sleep(0.3)
        return build(*args)

    monkeypatch.setattr(variables, "_build", slow)
    paths = [_TABLE, "/api/graph/variables"] * 4
    # Each request carries the bound release in its own copy of this context.
    contexts = [contextvars.copy_context() for _ in paths]

    def get(at: int) -> Any:
        return contexts[at].run(client.get, paths[at], follow_redirects=False)

    with ThreadPoolExecutor(len(paths)) as pool:
        responses = list(pool.map(get, range(len(paths))))

    assert started.is_set()
    assert built == [1]
    assert {response.status_code for response in responses} == {200, 303}
    assert len({response.headers["location"] for response in responses[::2]}) == 1


def test_a_failed_build_is_not_kept(client, monkeypatch):
    build = variables._build
    calls: list[int] = []

    def failing_once(*args: Any) -> Any:
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("build failed")
        return build(*args)

    monkeypatch.setattr(variables, "_build", failing_once)

    assert client.get(_TABLE, follow_redirects=False).status_code == 500
    assert client.get(_TABLE, follow_redirects=False).status_code == 303
    assert len(calls) == 2
