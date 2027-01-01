from __future__ import annotations

from collections.abc import Callable, Iterator

import pytest
from dfo_frame_grammar import Frame

from dfo_apis.datasets.models.options import MintOptions
from dfo_apis.datasets.render import reshape as render_module
from dfo_apis.datasets.render.render_and_store import render_and_store
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup
from tests.apis.datasets._artifact_doubles import FakeArtifactStore
from tests.apis.datasets._frame_chunks import frame_chunks_of
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets._render_inputs import SITE

_STAT_VAR = "dcid:MalariaGrantDisbursements"
_COLUMNS = ("stat_var", "recipient", "time_period", "value", "unit")

_GRAPH = FakeMintGraphReader(arcs={"country/KEN": {"countryAlpha3Code": ("KEN",)}})
_ROWS_BY_CHUNK = (
    (
        (_STAT_VAR, "country/KEN", "2015", 100.0, "USD"),
        (_STAT_VAR, "country/KEN", "2016", 300.0, "USD"),
    ),
    (
        (_STAT_VAR, "country/TGO", "2016", 400.0, "USD"),
        (_STAT_VAR, "country/UGA", "2015", 200.0, "USD"),
    ),
)


def _options() -> MintOptions:
    return MintOptions(
        format="csv",
        bundle=False,
        columns=[
            "stat_var",
            "recipient",
            "time_period",
            "value",
            "unit",
            "provenance",
            "recipient_iso3",
        ],
    )


def _render(chunks: Callable[[], Iterator[Frame]]) -> tuple:
    rendered = render_and_store(
        facts_stamp=None,
        frame_chunks=chunks,
        options=_options(),
        spec={"spec_id": "streaming-warnings-test"},
        provenance_refs=[],
        citations={},
        content_version="sha256:" + "0" * 64,
        artifact_store=FakeArtifactStore(),
        entity_columns=("recipient",),
        enrichment=EnrichmentLookup(_GRAPH),
        resolved_stat_var_refs=(),
        pivot_max_output_cells=5_000_000,
        groupby_fold_max_rows=2_000_000,
        site=SITE,
    )
    return rendered.artifact, rendered.warnings


def test_enrichment_warnings_merge_across_chunks_to_the_whole_table_answer(
    monkeypatch: pytest.MonkeyPatch,
):
    _one_artifact, one_chunk_warnings = _render(frame_chunks_of(_COLUMNS, _ROWS_BY_CHUNK))
    monkeypatch.setattr(render_module, "RESHAPE_CHUNK_ROWS", 2)
    _two_artifact, two_chunk_warnings = _render(frame_chunks_of(_COLUMNS, _ROWS_BY_CHUNK))

    one_chunk_enrichment = [w for w in one_chunk_warnings if w["code"] == "enrichment_unavailable"]
    two_chunk_enrichment = [w for w in two_chunk_warnings if w["code"] == "enrichment_unavailable"]

    # The graph names and kinds nothing, so the default name and kind columns miss on every row.
    assert [(w["column"], w["count"]) for w in one_chunk_enrichment] == [
        ("recipient_iso3", 2),
        ("stat_var_label", 4),
        ("recipient_label", 4),
        ("recipient_kind", 4),
    ]
    assert two_chunk_enrichment == one_chunk_enrichment


_TWO_COLUMN_GRAPH = FakeMintGraphReader(
    arcs={
        "country/TGO": {"countryAlpha2Code": ("TG",)},
        "country/UGA": {"countryAlpha3Code": ("UGA",)},
    }
)
"""Each row misses one requested field, and the misses land in separate chunks."""

_TWO_COLUMN_OPTIONS_COLUMNS = (
    "stat_var",
    "recipient",
    "time_period",
    "value",
    "unit",
    "provenance",
    "recipient_iso2",
    "recipient_iso3",
)
_TWO_COLUMN_ROWS_BY_CHUNK = (
    # Only the later-requested column, `recipient_iso3`, misses in chunk 1.
    ((_STAT_VAR, "country/TGO", "2015", 100.0, "USD"),),
    # The earlier-requested column, `recipient_iso2`, first misses in chunk 2.
    ((_STAT_VAR, "country/UGA", "2016", 400.0, "USD"),),
)


def _render_two_columns(chunks: Callable[[], Iterator[Frame]]) -> tuple:
    rendered = render_and_store(
        facts_stamp=None,
        frame_chunks=chunks,
        options=MintOptions(format="csv", bundle=False, columns=list(_TWO_COLUMN_OPTIONS_COLUMNS)),
        spec={"spec_id": "streaming-warnings-order-test"},
        provenance_refs=[],
        citations={},
        content_version="sha256:" + "0" * 64,
        artifact_store=FakeArtifactStore(),
        entity_columns=("recipient",),
        enrichment=EnrichmentLookup(_TWO_COLUMN_GRAPH),
        resolved_stat_var_refs=(),
        pivot_max_output_cells=5_000_000,
        groupby_fold_max_rows=2_000_000,
        site=SITE,
    )
    return rendered.artifact, rendered.warnings


def test_streamed_warning_order_matches_whole_table_order_across_two_columns(
    monkeypatch: pytest.MonkeyPatch,
):
    chunks = frame_chunks_of(_COLUMNS, _TWO_COLUMN_ROWS_BY_CHUNK)
    _whole_artifact, whole_table_warnings = _render_two_columns(chunks)
    monkeypatch.setattr(render_module, "RESHAPE_CHUNK_ROWS", 1)
    _streamed_artifact, streamed_warnings = _render_two_columns(chunks)

    whole_table_enrichment = [
        w for w in whole_table_warnings if w["code"] == "enrichment_unavailable"
    ]
    streamed_enrichment = [w for w in streamed_warnings if w["code"] == "enrichment_unavailable"]

    assert [w["column"] for w in whole_table_enrichment] == [
        "recipient_iso2",
        "recipient_iso3",
        "stat_var_label",
        "recipient_label",
        "recipient_kind",
    ]
    assert streamed_enrichment == whole_table_enrichment
