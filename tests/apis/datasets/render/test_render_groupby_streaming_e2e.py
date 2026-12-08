"""A groupby collapse renders to identical CSV bytes from one chunk or three through
`render_and_store`, and refuses a frame past its fold ceiling before folding.
"""

from __future__ import annotations

import pytest
from dfo_frame_grammar import Frame

from dfo_apis.datasets.frames.move_facts import serving_facts_stamp
from dfo_apis.datasets.render import reshape as render
from dfo_apis.datasets.render.render_and_store import render_and_store
from dfo_apis.datasets.wire.models.mint import GroupbyOptions, MintOptions
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import (
    CodeRow,
    CodeSystemDeclaration,
    IndexStamp,
    StatVarRow,
)
from dfo_data_tools.materialise.frames.frame_build import (
    ParquetFrameChunks,
    ParquetFrameSink,
    build_frame,
)
from dfo_data_tools.materialise.output import groupby_codes
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup
from dfo_data_tools.materialise.vocabulary.errors import OverCeilingError
from tests.apis.datasets._artifact_doubles import FakeArtifactStore
from tests.apis.datasets._frame_chunks import frame_chunks_of, frame_of_rows
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets._render_inputs import PREPARED_AT, SITE

_STAMP = IndexStamp(
    graph_endpoint="https://example.test/core/api",
    code_counts={},
    statvar_shape_counts={},
    content_hash="deadbeef",
)

_PURPOSE_HEALTH = CodeRow(
    dcid="dcid:CRSPurposeCode122",
    code_system="crsPurpose",
    code="122",
    label="Basic health care",
    synonyms=(),
    parent=None,
)
_PURPOSE_MALARIA = CodeRow(
    dcid="dcid:CRSPurposeCode12250",
    code_system="crsPurpose",
    code="12250",
    label="Malaria control",
    synonyms=(),
    parent=None,
)
_FINANCE_GRANT = CodeRow(
    dcid="dcid:CRSTypeOfFinanceCode110",
    code_system="crsTypeOfFinance",
    code="110",
    label="Standard grant",
    synonyms=(),
    parent=None,
)
_FINANCE_LOAN = CodeRow(
    dcid="dcid:CRSTypeOfFinanceCode421",
    code_system="crsTypeOfFinance",
    code="421",
    label="Standard loan",
    synonyms=(),
    parent=None,
)

_DECLARATIONS = (
    CodeSystemDeclaration(
        code_system="crsPurpose",
        hierarchical=True,
        disjoint_from_children=True,
        summable=True,
        absent_reading="not_declared",
        plain_name="sector",
    ),
    CodeSystemDeclaration(
        code_system="crsTypeOfFinance",
        hierarchical=True,
        disjoint_from_children=True,
        summable=True,
        absent_reading="not_declared",
        plain_name="instrument",
    ),
)


def _statvar(dcid: str, *, purpose: str, finance: str) -> StatVarRow:
    return StatVarRow(
        dcid=dcid,
        population_type="Amount",
        measured_property="amount",
        stat_type=None,
        measurement_qualifier=None,
        measurement_denominator=None,
        observation_properties=("recipient",),
        constraint_properties={"crsPurpose": purpose, "crsTypeOfFinance": finance},
    )


_INDEX = CodeIndex(
    stamp=_STAMP,
    declarations=_DECLARATIONS,
    codes=(_PURPOSE_HEALTH, _PURPOSE_MALARIA, _FINANCE_GRANT, _FINANCE_LOAN),
    statvars=(
        _statvar("SV_A", purpose=_PURPOSE_HEALTH.dcid, finance=_FINANCE_GRANT.dcid),
        _statvar("SV_B", purpose=_PURPOSE_HEALTH.dcid, finance=_FINANCE_LOAN.dcid),
        _statvar("SV_C", purpose=_PURPOSE_MALARIA.dcid, finance=_FINANCE_GRANT.dcid),
    ),
)

_GRAPH = FakeMintGraphReader()
_TABLE_COLUMNS = ("stat_var", "recipient", "time_period", "value", "unit", "provenance")
_ROWS = (
    ("dcid:SV_A", "country/KEN", "2022", 10.0, "USD", "p1"),
    ("dcid:SV_B", "country/KEN", "2022", 5.0, "USD", "p1"),
    ("dcid:SV_C", "country/KEN", "2022", 7.0, "USD", "p1"),
)
_RESOLVED_STAT_VAR_REFS = ("dcid:SV_A", "dcid:SV_B", "dcid:SV_C")


def _render(
    chunks: tuple[Frame, ...] | ParquetFrameChunks,
    *,
    groupby_fold_max_rows: int = 2_000_000,
    frame_rows: int | None = None,
):
    artifact_store = FakeArtifactStore()
    rendered = render_and_store(
        facts_stamp=serving_facts_stamp(_INDEX),
        frame_chunks=chunks if isinstance(chunks, ParquetFrameChunks) else lambda: iter(chunks),
        options=MintOptions(
            format="csv", bundle=False, groupby=GroupbyOptions(by=["crsPurpose"], op="sum")
        ),
        spec={"spec_id": "groupby-streaming-e2e"},
        provenance_refs=["p1"],
        citations={},
        reproducing_call=None,
        content_version="sha256:" + "0" * 64,
        artifact_store=artifact_store,
        entity_columns=("recipient",),
        enrichment=EnrichmentLookup(_GRAPH),
        code_index=_INDEX,
        resolved_stat_var_refs=_RESOLVED_STAT_VAR_REFS,
        pivot_max_output_cells=5_000_000,
        groupby_fold_max_rows=groupby_fold_max_rows,
        frame_rows=frame_rows,
        prepared_at=PREPARED_AT,
        site=SITE,
    )
    return rendered, artifact_store.fetch(rendered.artifact.url)


def test_a_three_way_split_matches_the_single_chunk_artifact_digest(monkeypatch):
    one_rendered, one_bytes = _render((frame_of_rows(_TABLE_COLUMNS, _ROWS),))
    monkeypatch.setattr(render, "_RESHAPE_CHUNK_ROWS", 1)
    three_rendered, three_bytes = _render(_frames())

    assert one_rendered.artifact.artifact_digest == three_rendered.artifact.artifact_digest
    assert one_bytes == three_bytes
    body = one_bytes.decode("utf-8")
    assert "15.0" in body  # SV_A + SV_B merged under crsPurpose=health
    assert "7.0" in body  # SV_C stays apart (malaria)


def _frames() -> tuple[Frame, ...]:
    """`_ROWS` as three one-row Arrow frames."""
    return tuple(frame_chunks_of(_TABLE_COLUMNS, [(row,) for row in _ROWS])())


def _parquet_frame() -> ParquetFrameChunks:
    """`_ROWS` held as a one-row-group Parquet frame, as a mint holds its frame."""
    frame = build_frame(
        role_keys=("recipient",),
        rows=[
            dict(zip(_TABLE_COLUMNS, (*row[:4], "unit/USD", row[5]), strict=True)) for row in _ROWS
        ],
    )
    sink = ParquetFrameSink()
    sink.write(frame.table)
    return sink.finish(columns=frame.columns)


@pytest.mark.parametrize(
    ("chunks", "frame_rows", "fold_functions"),
    [
        pytest.param(
            _frames,
            None,
            ((groupby_codes._Encoder, "finish"),),
            id="arrow-slices-read",
        ),
    ],
)
def test_a_frame_past_the_fold_ceiling_refuses_before_any_fold(
    monkeypatch, chunks, frame_rows, fold_functions
):
    """A collapse of a frame of more rows than the fold ceiling refuses `over_ceiling` (`rows`)
    before any fold runs, and codes only the slices within the ceiling, and not the one that
    crosses it. A frame at the ceiling renders as an uncapped render does."""
    monkeypatch.setattr(render, "_RESHAPE_CHUNK_ROWS", 1)

    uncapped, uncapped_bytes = _render(chunks())
    at_ceiling, at_ceiling_bytes = _render(
        chunks(), frame_rows=frame_rows, groupby_fold_max_rows=len(_ROWS)
    )

    def unreached(*_args, **_kwargs):
        raise AssertionError("the fold ran")

    coded: list[int] = []
    add = groupby_codes._Encoder.add

    def coding(encoder, raw):
        coded.append(raw.num_rows)
        return add(encoder, raw)

    for owner, name in fold_functions:
        monkeypatch.setattr(owner, name, unreached)
    monkeypatch.setattr(groupby_codes._Encoder, "add", coding)
    with pytest.raises(OverCeilingError) as refused:
        _render(chunks(), frame_rows=frame_rows, groupby_fold_max_rows=len(_ROWS) - 1)

    assert coded == [1] * (len(_ROWS) - 1)
    assert at_ceiling.artifact.artifact_digest == uncapped.artifact.artifact_digest
    assert at_ceiling_bytes == uncapped_bytes
    assert (refused.value.code, refused.value.ceiling_kind) == ("over_ceiling", "rows")
    assert (refused.value.count, refused.value.cap) == (len(_ROWS), len(_ROWS) - 1)


@pytest.mark.parametrize(
    ("chunks", "frame_rows"),
    [
        pytest.param(_frames, len(_ROWS), id="stated-rows"),
        pytest.param(_parquet_frame, None, id="parquet-footer"),
    ],
)
def test_a_frame_whose_rows_are_known_refuses_past_the_ceiling_before_it_is_read(
    monkeypatch, chunks, frame_rows
):
    """A frame whose rows are known before it is read, stated or in a Parquet footer, and are
    past the fold ceiling refuses over_ceiling before any fold runs."""

    def unreached(*_args, **_kwargs):
        raise AssertionError("the fold ran")

    monkeypatch.setattr(render, "_reshape_groupby_collapse", unreached)
    with pytest.raises(OverCeilingError) as refused:
        _render(chunks(), groupby_fold_max_rows=len(_ROWS) - 1, frame_rows=frame_rows)

    assert (refused.value.count, refused.value.cap) == (len(_ROWS), len(_ROWS) - 1)
