from __future__ import annotations

import threading

import httpx
import pytest

from dfo_data_tools.datacommons.sdmx.client import SdmxClient
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata, RoleNames
from dfo_data_tools.materialise.run.pipeline import materialise_group, materialise_spec
from dfo_data_tools.materialise.vocabulary.errors import OverCeilingError
from dfo_data_tools.materialise.vocabulary.window import RequestedWindow
from tests.apis.search.support._fake_coverage import build_coverage_index
from tests.data_tools.materialise._group_support import (
    BARE_A,
    BARE_B,
    BOUND_FACETS,
    CSV_HEADER,
    ENTITY,
    OTHER_ENTITY,
    SHARED_FACET,
    STAT_VAR_A,
    STAT_VAR_B,
    csv_row,
    group_request,
    sdmx_client_for,
)
from tests.data_tools.materialise.conftest import FakeGraphReader


def _coverage_for(entries: list[tuple[str, str, str]]) -> CoverageIndex:
    bare_stat_vars = {bare for bare, _, _ in entries}
    role_names = {bare: RoleNames(donor="donor", recipient="recipient") for bare in bare_stat_vars}
    facet_ids = {facet_id for _, facet_id, _ in entries}
    facet_metadata = {
        facet_id: FacetMetadata(provenance_id="PROV1", measurement_method="METH1", unit="UNIT1")
        for facet_id in facet_ids
    }
    rows = [(bare, facet_id, "country/DONOR", entity, [2015]) for bare, facet_id, entity in entries]
    return build_coverage_index(rows, role_names=role_names, facet_metadata=facet_metadata)


class _RoutedStreamingTransport(httpx.BaseTransport):
    def __init__(
        self,
        bodies_by_bare_stat_var: dict[str, bytes],
        *,
        chunk_size: int = 32,
        block_until_requested: dict[str, str] | None = None,
    ) -> None:
        self._bodies = bodies_by_bare_stat_var
        self._chunk_size = chunk_size
        self.requests: list[httpx.Request] = []
        self.chunks_yielded: dict[str, int] = dict.fromkeys(bodies_by_bare_stat_var, 0)
        self.requested: dict[str, threading.Event] = {
            stat_var: threading.Event() for stat_var in bodies_by_bare_stat_var
        }
        self._block_until_requested = block_until_requested or {}

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        stat_var = str(request.url.params.get("c[variableMeasured]"))
        self.requested[stat_var].set()
        return httpx.Response(
            200,
            headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
            content=self._iter_chunks(stat_var),
        )

    def _iter_chunks(self, stat_var: str):
        wait_for = self._block_until_requested.get(stat_var)
        if wait_for is not None and not self.requested[wait_for].wait(timeout=5.0):
            raise AssertionError(
                f"{wait_for!r} was never requested while streaming {stat_var!r}; "
                "the bounded pool should dispatch both members' fetches concurrently"
            )
        body = self._bodies[stat_var]
        for i in range(0, len(body), self._chunk_size):
            self.chunks_yielded[stat_var] += 1
            yield body[i : i + self._chunk_size]

    def total_chunks(self, stat_var: str) -> int:
        body = self._bodies[stat_var]
        return -(-len(body) // self._chunk_size) if body else 0


def test_group_member_oversized_stream_aborts_mid_stream_before_reading_every_chunk():
    # A crosses its 5-row ceiling mid-stream. B's request is gated to arrive before A yields bytes,
    # so the abort leaves A unread while B completes.
    from dfo_data_tools.datacommons.sdmx.response import STREAM_BATCH_BLOCK_SIZE

    ceiling = 5
    one_row = csv_row(
        stat_var=STAT_VAR_A,
        year="2000",
        value="1000",
        unit="UNIT1",
        method="METH1",
        provenance="PROV1",
        facet_id="facet1",
    )
    n_rows = -(-80 * STREAM_BATCH_BLOCK_SIZE // len(one_row))
    body_a = (
        CSV_HEADER
        + "".join(
            csv_row(
                stat_var=STAT_VAR_A,
                year=str(2000 + i),
                value="1000",
                unit="UNIT1",
                method="METH1",
                provenance="PROV1",
                facet_id="facet1",
            )
            for i in range(n_rows)
        )
    ).encode()
    body_b = (
        CSV_HEADER
        + csv_row(
            stat_var=STAT_VAR_B,
            year="2015",
            value="10",
            unit="UNIT1",
            method="METH1",
            provenance="PROV1",
            facet_id="facet1",
        )
    ).encode()
    transport = _RoutedStreamingTransport(
        {BARE_A: body_a, BARE_B: body_b},
        chunk_size=4096,
        block_until_requested={BARE_A: BARE_B},
    )
    sdmx = SdmxClient(base_url="https://datacommons.one.org/core/api", transport=transport)
    graph = FakeGraphReader(
        facets={
            (BARE_A, ENTITY): [SHARED_FACET],
            (BARE_B, OTHER_ENTITY): [SHARED_FACET],
        }
    )
    coverage = _coverage_for([(BARE_A, "facet1", ENTITY), (BARE_B, "facet1", OTHER_ENTITY)])
    requests = [
        group_request(stat_var=STAT_VAR_A, facet_bindings=BOUND_FACETS),
        group_request(stat_var=STAT_VAR_B, facet_bindings=BOUND_FACETS, entity=OTHER_ENTITY),
    ]

    with pytest.raises(OverCeilingError) as excinfo:
        materialise_group(
            requests,
            sdmx=sdmx,
            graph=graph,
            parties={},
            ceiling=ceiling,
            materialiser_build="build-123",
            capability_version="cap-v1",
            coverage=coverage,
        )

    assert excinfo.value.code == "too_many_rows"
    assert excinfo.value.detail is not None
    assert "was not measured" in excinfo.value.detail
    assert STAT_VAR_A in excinfo.value.detail
    assert STAT_VAR_B not in excinfo.value.detail
    assert transport.chunks_yielded[BARE_A] < transport.total_chunks(BARE_A)
    assert len(transport.requests) == 2


def test_group_latest_window_over_a_huge_raw_response_does_not_early_refuse_and_succeeds():
    # A shared chunk draws 180 raw rows on a budget of 20 x ceiling, so ceiling 20 keeps that guard
    # quiet.
    ceiling = 20
    bodies = {
        bare: CSV_HEADER
        + "".join(
            csv_row(
                stat_var=stat_var,
                year=str(2000 + i),
                value="1000",
                unit="UNIT1",
                method="METH1",
                provenance="PROV1",
                facet_id="facet1",
            )
            for i in range(90)
        )
        for bare, stat_var in ((BARE_A, STAT_VAR_A), (BARE_B, STAT_VAR_B))
    }
    sdmx, _requests = sdmx_client_for(bodies)
    graph = FakeGraphReader(
        facets={
            (BARE_A, ENTITY): [SHARED_FACET],
            (BARE_B, ENTITY): [SHARED_FACET],
        }
    )
    coverage = _coverage_for([(BARE_A, "facet1", ENTITY), (BARE_B, "facet1", ENTITY)])
    requests = [
        group_request(
            stat_var=STAT_VAR_A,
            facet_bindings=BOUND_FACETS,
            window=RequestedWindow(kind="latest"),
        ),
        group_request(
            stat_var=STAT_VAR_B,
            facet_bindings=BOUND_FACETS,
            window=RequestedWindow(kind="latest"),
        ),
    ]

    result = materialise_group(
        requests,
        sdmx=sdmx,
        graph=graph,
        parties={},
        ceiling=ceiling,
        materialiser_build="build-123",
        capability_version="cap-v1",
        coverage=coverage,
    )

    assert result.coverage.rows == 2  # one latest-year row per member
    assert result.trace.applied_window["kind"] == "latest"


def test_group_shared_raw_budget_refuses_a_combined_total_neither_member_alone_would_trip():
    # Both members share one chunk and a budget of 100 rows: each 60-row response fits, the 120
    # combined do not.
    ceiling = 5
    bodies = {
        bare: CSV_HEADER
        + "".join(
            csv_row(
                stat_var=stat_var,
                year=str(2000 + i),
                value="1000",
                unit="UNIT1",
                method="METH1",
                provenance="PROV1",
                facet_id="facet1",
            )
            for i in range(60)
        )
        for bare, stat_var in ((BARE_A, STAT_VAR_A), (BARE_B, STAT_VAR_B))
    }
    sdmx, _requests = sdmx_client_for(bodies)
    graph = FakeGraphReader(
        facets={
            (BARE_A, ENTITY): [SHARED_FACET],
            (BARE_B, ENTITY): [SHARED_FACET],
        }
    )
    coverage = _coverage_for([(BARE_A, "facet1", ENTITY), (BARE_B, "facet1", ENTITY)])
    requests = [
        group_request(
            stat_var=STAT_VAR_A,
            facet_bindings=BOUND_FACETS,
            window=RequestedWindow(kind="latest"),
        ),
        group_request(
            stat_var=STAT_VAR_B,
            facet_bindings=BOUND_FACETS,
            window=RequestedWindow(kind="latest"),
        ),
    ]

    with pytest.raises(OverCeilingError) as excinfo:
        materialise_group(
            requests,
            sdmx=sdmx,
            graph=graph,
            parties={},
            ceiling=ceiling,
            materialiser_build="build-123",
            capability_version="cap-v1",
            member_concurrency=1,
            coverage=coverage,
        )

    assert excinfo.value.ceiling_kind == "rows"
    assert excinfo.value.cap == 20 * ceiling
    assert excinfo.value.count > 20 * ceiling
    assert excinfo.value.detail is not None
    assert STAT_VAR_A in excinfo.value.detail
    assert STAT_VAR_B in excinfo.value.detail


def test_group_latest_window_serves_the_one_year_its_family_elects():
    # Pooled, 2024 has one of two series, so the family elects 2024 and B serves nothing.
    bodies = {
        BARE_A: CSV_HEADER
        + csv_row(
            stat_var=STAT_VAR_A,
            year="2020",
            value="10",
            unit="UNIT1",
            method="METH1",
            provenance="PROV1",
            facet_id="facet1",
        )
        + csv_row(
            stat_var=STAT_VAR_A,
            year="2024",
            value="20",
            unit="UNIT1",
            method="METH1",
            provenance="PROV1",
            facet_id="facet1",
        ),
        BARE_B: CSV_HEADER
        + csv_row(
            stat_var=STAT_VAR_B,
            year="2019",
            value="30",
            unit="UNIT1",
            method="METH1",
            provenance="PROV1",
            facet_id="facet1",
        )
        + csv_row(
            stat_var=STAT_VAR_B,
            year="2022",
            value="40",
            unit="UNIT1",
            method="METH1",
            provenance="PROV1",
            facet_id="facet1",
        ),
    }
    sdmx, _requests = sdmx_client_for(bodies)
    graph = FakeGraphReader(
        facets={
            (BARE_A, ENTITY): [SHARED_FACET],
            (BARE_B, ENTITY): [SHARED_FACET],
        }
    )
    coverage = build_coverage_index(
        [
            (BARE_A, "facet1", "country/DONOR", ENTITY, [2020, 2024]),
            (BARE_B, "facet1", "country/DONOR", ENTITY, [2019, 2022]),
        ],
        role_names=dict.fromkeys((BARE_A, BARE_B), RoleNames(donor="donor", recipient="recipient")),
        facet_metadata={
            "facet1": FacetMetadata(provenance_id="PROV1", measurement_method="METH1", unit="UNIT1")
        },
    )
    requests = [
        group_request(
            stat_var=STAT_VAR_A,
            facet_bindings=BOUND_FACETS,
            window=RequestedWindow(kind="latest"),
        ),
        group_request(
            stat_var=STAT_VAR_B,
            facet_bindings=BOUND_FACETS,
            window=RequestedWindow(kind="latest"),
        ),
    ]

    result = materialise_group(
        requests,
        sdmx=sdmx,
        graph=graph,
        parties={},
        ceiling=10,
        materialiser_build="build-123",
        capability_version="cap-v1",
        coverage=coverage,
    )

    assert result.coverage.rows == 1
    years = next(d for d in result.coverage.dimensions if d["label"] == "years")
    assert years["count"] == 1
    assert result.trace.applied_window == {
        "kind": "latest",
        "start_year": 2024,
        "end_year": 2024,
        "origin": "query",
    }


def test_aggregate_ceiling_trips_on_the_sum_not_per_member():
    graph = FakeGraphReader(
        facets={
            (BARE_A, ENTITY): [SHARED_FACET],
            (BARE_B, ENTITY): [SHARED_FACET],
        }
    )
    bodies = {
        BARE_A: CSV_HEADER
        + csv_row(
            stat_var=STAT_VAR_A,
            year="2015",
            value="10",
            unit="UNIT1",
            method="METH1",
            provenance="PROV1",
            facet_id="facet1",
        )
        + csv_row(
            stat_var=STAT_VAR_A,
            year="2016",
            value="20",
            unit="UNIT1",
            method="METH1",
            provenance="PROV1",
            facet_id="facet1",
        ),
        BARE_B: CSV_HEADER
        + csv_row(
            stat_var=STAT_VAR_B,
            year="2015",
            value="10",
            unit="UNIT1",
            method="METH1",
            provenance="PROV1",
            facet_id="facet1",
        )
        + csv_row(
            stat_var=STAT_VAR_B,
            year="2016",
            value="20",
            unit="UNIT1",
            method="METH1",
            provenance="PROV1",
            facet_id="facet1",
        ),
    }
    sdmx, _requests = sdmx_client_for(bodies)
    coverage = _coverage_for([(BARE_A, "facet1", ENTITY), (BARE_B, "facet1", ENTITY)])
    requests = [
        group_request(stat_var=STAT_VAR_A, facet_bindings=BOUND_FACETS),
        group_request(stat_var=STAT_VAR_B, facet_bindings=BOUND_FACETS),
    ]

    sdmx_solo, _r = sdmx_client_for(bodies)
    graph_solo = FakeGraphReader(facets={(BARE_A, ENTITY): [SHARED_FACET]})
    coverage_solo = _coverage_for([(BARE_A, "facet1", ENTITY)])
    solo_result = materialise_spec(
        requests[0],
        sdmx=sdmx_solo,
        graph=graph_solo,
        parties={},
        ceiling=3,
        materialiser_build="build-123",
        capability_version="cap-v1",
        coverage=coverage_solo,
    )
    assert solo_result.coverage.rows == 2

    with pytest.raises(OverCeilingError) as excinfo:
        materialise_group(
            requests,
            sdmx=sdmx,
            graph=graph,
            parties={},
            ceiling=3,
            materialiser_build="build-123",
            capability_version="cap-v1",
            coverage=coverage,
        )

    assert excinfo.value.detail is not None
    assert "4" in excinfo.value.detail
    assert "3" in excinfo.value.detail


class _SharedChunkStreamingTransport(httpx.BaseTransport):
    def __init__(self, body: bytes, *, chunk_size: int) -> None:
        self._body = body
        self._chunk_size = chunk_size
        self.requests: list[httpx.Request] = []
        self.chunks_yielded = 0

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return httpx.Response(
            200,
            headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
            content=self._iter_chunks(),
        )

    def _iter_chunks(self):
        for i in range(0, len(self._body), self._chunk_size):
            self.chunks_yielded += 1
            yield self._body[i : i + self._chunk_size]

    def total_chunks(self) -> int:
        return -(-len(self._body) // self._chunk_size) if self._body else 0


def test_shared_chunk_mid_stream_ceiling_names_a_member_of_the_chunk_not_a_specific_one():
    # Both members share a chunk, and the first batch crosses ceiling 40 for either, so the named
    # `StatVar` is nondeterministic. The batch stays below the 800-row raw budget.
    from dfo_data_tools.datacommons.sdmx.response import STREAM_BATCH_BLOCK_SIZE

    ceiling = 40

    def _row(stat_var: str, year: int) -> str:
        return csv_row(
            stat_var=stat_var,
            year=str(year),
            value="1000",
            unit="UNIT1",
            method="METH1",
            provenance="PROV1",
            facet_id="facet1",
        )

    one_pair = _row(BARE_A, 2000) + _row(BARE_B, 2000)
    n_pairs = -(-80 * STREAM_BATCH_BLOCK_SIZE // len(one_pair))
    body = (
        CSV_HEADER
        + "".join(_row(BARE_A, 2000 + i) + _row(BARE_B, 2000 + i) for i in range(n_pairs))
    ).encode()

    transport = _SharedChunkStreamingTransport(body, chunk_size=4096)
    sdmx = SdmxClient(base_url="https://datacommons.one.org/core/api", transport=transport)
    graph = FakeGraphReader(
        facets={
            (BARE_A, ENTITY): [SHARED_FACET],
            (BARE_B, ENTITY): [SHARED_FACET],
        }
    )
    coverage = _coverage_for([(BARE_A, "facet1", ENTITY), (BARE_B, "facet1", ENTITY)])
    requests = [
        group_request(stat_var=STAT_VAR_A, facet_bindings=BOUND_FACETS),
        group_request(stat_var=STAT_VAR_B, facet_bindings=BOUND_FACETS),
    ]

    with pytest.raises(OverCeilingError) as excinfo:
        materialise_group(
            requests,
            sdmx=sdmx,
            graph=graph,
            parties={},
            ceiling=ceiling,
            materialiser_build="build-123",
            capability_version="cap-v1",
            member_concurrency=1,
            coverage=coverage,
        )

    assert excinfo.value.ceiling_kind == "rows"
    # `cap == ceiling`, not 20 x it, shows the shared raw budget did not trip.
    assert excinfo.value.cap == ceiling
    assert excinfo.value.detail is not None
    assert (
        "fetched together with 1 other member(s) sharing this member's own "
        "entity scope, in one combined SDMX request"
    ) in excinfo.value.detail
    named_a = STAT_VAR_A in excinfo.value.detail
    named_b = STAT_VAR_B in excinfo.value.detail
    assert named_a != named_b  # Exactly one chunk member is named.
    assert transport.chunks_yielded < transport.total_chunks()
