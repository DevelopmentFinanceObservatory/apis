"""Checks group `content_version` and rows across single- and multi-chunk runs.

Setting `_FRAME_CHUNK_TARGET_ROWS` to 1 puts each member in its own chunk. The default (100,000)
never splits these small fixtures.
"""

from __future__ import annotations

from dfo_data_tools.materialise.run import group_generation
from dfo_data_tools.materialise.run.pipeline import materialise_group
from tests.data_tools.materialise._group_support import (
    BARE_A,
    BARE_B,
    BARE_C,
    BOUND_FACETS,
    CSV_HEADER,
    ENTITY,
    SHARED_FACET,
    STAT_VAR_A,
    STAT_VAR_B,
    STAT_VAR_C,
    coverage_for,
    csv_row,
    group_request,
    sdmx_client_for,
)
from tests.data_tools.materialise.conftest import FakeGraphReader

_STAT_VAR_D = "dcid:Stat_D"
_BARE_D = "Stat_D"
_STAT_VAR_E = "dcid:Stat_E"
_BARE_E = "Stat_E"

_MEMBERS = (
    (BARE_A, STAT_VAR_A, "2015"),
    (BARE_B, STAT_VAR_B, "2016"),
    (BARE_C, STAT_VAR_C, "2017"),
    (_BARE_D, _STAT_VAR_D, "2018"),
    (_BARE_E, _STAT_VAR_E, "2019"),
)


def _bodies() -> dict[str, str]:
    return {
        bare: CSV_HEADER
        + csv_row(
            stat_var=stat_var,
            year=year,
            value="100",
            unit="UNIT1",
            method="METH1",
            provenance="PROV1",
            facet_id="facet1",
        )
        for bare, stat_var, year in _MEMBERS
    }


def _run(
    monkeypatch, *, target_rows: int | None
) -> tuple[str, tuple[tuple[object, ...], ...], int]:
    """Runs a fresh group fetch and returns its version, concatenated rows, and chunk count."""
    if target_rows is not None:
        monkeypatch.setattr(group_generation, "FRAME_CHUNK_TARGET_ROWS", target_rows)
    graph = FakeGraphReader(facets={(bare, ENTITY): [SHARED_FACET] for bare, _, _ in _MEMBERS})
    sdmx, _requests = sdmx_client_for(_bodies())
    requests = [
        group_request(stat_var=stat_var, facet_bindings=BOUND_FACETS) for _, stat_var, _ in _MEMBERS
    ]
    coverage = coverage_for([(bare, "facet1") for bare, _, _ in _MEMBERS])
    result = materialise_group(
        requests,
        sdmx=sdmx,
        graph=graph,
        parties={},
        materialiser_build="build-123",
        capability_version="cap-v1",
        coverage=coverage,
    )
    chunks = list(result.frame_chunks())
    rows = tuple(row for chunk in chunks for row in chunk.rows)
    return result.content_version, rows, len(chunks)


def test_streamed_content_version_matches_the_single_chunk_case(monkeypatch):
    whole_version, whole_rows, whole_chunk_count = _run(monkeypatch, target_rows=None)
    assert whole_chunk_count == 1

    streamed_version, streamed_rows, streamed_chunk_count = _run(monkeypatch, target_rows=1)
    assert streamed_chunk_count == len(_MEMBERS)

    assert streamed_version == whole_version
    assert streamed_rows == whole_rows
