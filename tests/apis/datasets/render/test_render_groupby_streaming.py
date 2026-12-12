"""Compares streamed and whole-table groupby results, including collapses that cross
chunk boundaries. A streamed collapse reads the frame slices `_reslice_chunks` cuts, and the
whole-table path the same frame's rows as one table.

`resolved_stat_var_refs` includes each fixture StatVar, including members absent from a
chunk.
"""

from __future__ import annotations

import pytest
from dfo_frame_grammar import Frame

from dfo_apis.datasets.render import collapse
from dfo_apis.datasets.render import reshape as render
from dfo_apis.datasets.render.reshape import RenderReads, reshape_frame
from dfo_apis.datasets.wire.models.mint import GroupbyOptions, MintOptions
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import (
    CodeRow,
    CodeSystemDeclaration,
    IndexStamp,
    StatVarRow,
)
from dfo_data_tools.materialise.output import groupby_codes, pivot, reshape
from dfo_data_tools.materialise.output.reshape import RollupNotSummableError, Table
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup
from tests.apis.datasets._frame_chunks import frame_of_rows
from tests.apis.datasets._graph_doubles import FakeMintGraphReader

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
        observation_properties=("financingProvider", "financingRecipient"),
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

_ENTITY_COLUMNS = ("financingProvider", "financingRecipient")
_TABLE_COLUMNS = (
    "stat_var",
    "financingProvider",
    "financingRecipient",
    "time_period",
    "value",
    "unit",
    "provenance",
)
_ROWS = (
    ("dcid:SV_A", "country/USA", "country/KEN", "2022", 10.0, "USD", "p1"),
    ("dcid:SV_B", "country/USA", "country/KEN", "2022", 5.0, "USD", "p1"),
    ("dcid:SV_C", "country/USA", "country/KEN", "2022", 7.0, "USD", "p1"),
)
_RESOLVED_STAT_VAR_REFS = ("dcid:SV_A", "dcid:SV_B", "dcid:SV_C")


def _enrichment() -> EnrichmentLookup:
    return EnrichmentLookup(FakeMintGraphReader())


def _frame(rows: tuple[tuple[object, ...], ...] = _ROWS) -> Frame:
    return frame_of_rows(_TABLE_COLUMNS, rows)


def _whole(frame: Frame) -> Table:
    """`frame`'s rows as one tuple table."""
    return Table(columns=frame.columns, rows=frame.rows)


def _slices(monkeypatch: pytest.MonkeyPatch, frame: Frame, *, rows: int) -> list[Table]:
    """`frame` cut into slices of `rows` rows, as a streamed render cuts it."""
    monkeypatch.setattr(render, "RESHAPE_CHUNK_ROWS", rows)
    return list(render.reslice_chunks([frame]))


def test_a_collapse_group_spanning_a_chunk_boundary_matches_the_whole_table_result(monkeypatch):
    # SV_A (chunk 1) and SV_B (chunk 2) share `crsPurpose`, so collapsing
    # `crsTypeOfFinance`+`stat_var` must merge their rows (10 + 5 = 15)
    # across the chunk boundary.
    options = MintOptions(groupby=GroupbyOptions(by=["crsPurpose"], op="sum"))
    whole_table = _whole(_frame())
    chunks = _slices(monkeypatch, _frame(), rows=1)

    whole = reshape_frame(
        whole_table,
        options=options,
        entity_columns=_ENTITY_COLUMNS,
        reads=RenderReads(enrichment=_enrichment(), parties={}, known={}, deadline=None),
        code_index=_INDEX,
        resolved_stat_var_refs=_RESOLVED_STAT_VAR_REFS,
        provenance_refs=("p1",),
        subject_id="family-spec",
        pivot_max_output_cells=5_000_000,
    )
    streamed = reshape_frame(
        chunks[0],
        options=options,
        entity_columns=_ENTITY_COLUMNS,
        reads=RenderReads(enrichment=_enrichment(), parties={}, known={}, deadline=None),
        code_index=_INDEX,
        resolved_stat_var_refs=_RESOLVED_STAT_VAR_REFS,
        provenance_refs=("p1",),
        subject_id="family-spec",
        frame_chunks=iter(chunks),
        pivot_max_output_cells=5_000_000,
    )

    assert streamed.table == whole.table
    assert streamed.warnings == whole.warnings
    assert streamed.collapse == whole.collapse

    purpose_pos = streamed.table.columns.index("stat_var_crsPurpose")
    value_pos = streamed.table.columns.index("value")
    by_purpose = {row[purpose_pos]: row[value_pos] for row in streamed.table.rows}
    assert by_purpose == {_PURPOSE_HEALTH.dcid: 15.0, _PURPOSE_MALARIA.dcid: 7.0}


def test_a_full_collapse_across_chunks_restores_the_family_dcid_the_same_way(monkeypatch):
    # Naming no CRS axis at all is a full collapse: every declared-summable
    # axis this frame decoded joins `stat_var`'s own collapse, restoring
    # one family dcid across all three (streamed) contributors.
    options = MintOptions(groupby=GroupbyOptions(by=["financingProvider"], op="sum"))
    whole_table = _whole(_frame())
    chunks = _slices(monkeypatch, _frame(), rows=2)

    whole = reshape_frame(
        whole_table,
        options=options,
        entity_columns=_ENTITY_COLUMNS,
        reads=RenderReads(enrichment=_enrichment(), parties={}, known={}, deadline=None),
        code_index=_INDEX,
        resolved_stat_var_refs=_RESOLVED_STAT_VAR_REFS,
        provenance_refs=("p1",),
        subject_id="family-spec",
        pivot_max_output_cells=5_000_000,
    )
    streamed = reshape_frame(
        chunks[0],
        options=options,
        entity_columns=_ENTITY_COLUMNS,
        reads=RenderReads(enrichment=_enrichment(), parties={}, known={}, deadline=None),
        code_index=_INDEX,
        resolved_stat_var_refs=_RESOLVED_STAT_VAR_REFS,
        provenance_refs=("p1",),
        subject_id="family-spec",
        frame_chunks=iter(chunks),
        pivot_max_output_cells=5_000_000,
    )

    assert streamed.table == whole.table
    assert streamed.collapse is not None and whole.collapse is not None
    assert streamed.collapse.stat_var_ref == whole.collapse.stat_var_ref == "dcid:family-spec"
    assert (
        streamed.collapse.contributing_member_count == whole.collapse.contributing_member_count == 3
    )
    value_pos = streamed.table.columns.index("value")
    assert sum(row[value_pos] for row in streamed.table.rows) == 22.0


def test_distinct_measures_sharing_every_decoded_axis_value_still_refuse_when_streamed(
    monkeypatch,
):
    # The stat_var_ambiguous refusal (`refuse_stat_var_collision`) is
    # deferred to run after axis-0's fold on the streaming path (see
    # `reshape_frame`'s own docstring) -- this proves it still fires, from the
    # distinct-dcid set the fold collects, split across two chunks.
    gross_net_index = CodeIndex(
        stamp=_STAMP,
        declarations=_DECLARATIONS,
        codes=(_PURPOSE_HEALTH, _PURPOSE_MALARIA, _FINANCE_GRANT, _FINANCE_LOAN),
        statvars=(
            StatVarRow(
                dcid="SV_gross",
                population_type="Amount",
                measured_property="amount",
                stat_type=None,
                measurement_qualifier="gross",
                measurement_denominator=None,
                observation_properties=("financingProvider", "financingRecipient"),
                constraint_properties={
                    "crsPurpose": _PURPOSE_HEALTH.dcid,
                    "crsTypeOfFinance": _FINANCE_GRANT.dcid,
                },
            ),
            StatVarRow(
                dcid="SV_net",
                population_type="Amount",
                measured_property="amount",
                stat_type=None,
                measurement_qualifier="net",
                measurement_denominator=None,
                observation_properties=("financingProvider", "financingRecipient"),
                constraint_properties={
                    "crsPurpose": _PURPOSE_HEALTH.dcid,
                    "crsTypeOfFinance": _FINANCE_GRANT.dcid,
                },
            ),
        ),
    )
    rows = (
        ("dcid:SV_gross", "country/USA", "country/KEN", "2022", 10.0, "USD", "p1"),
        ("dcid:SV_net", "country/USA", "country/KEN", "2022", 4.0, "USD", "p1"),
    )
    chunks = _slices(monkeypatch, _frame(rows), rows=1)
    options = MintOptions(groupby=GroupbyOptions(by=["crsPurpose"], op="sum"))

    with pytest.raises(RollupNotSummableError) as exc_info:
        reshape_frame(
            chunks[0],
            options=options,
            entity_columns=_ENTITY_COLUMNS,
            reads=RenderReads(enrichment=_enrichment(), parties={}, known={}, deadline=None),
            code_index=gross_net_index,
            resolved_stat_var_refs=("dcid:SV_gross", "dcid:SV_net"),
            provenance_refs=("p1",),
            frame_chunks=iter(chunks),
            pivot_max_output_cells=5_000_000,
        )
    assert exc_info.value.axis == "stat_var"
    assert exc_info.value.precondition == "stat_var_ambiguous"


def test_a_collapse_over_frame_slices_folds_as_arrow_and_matches_the_whole_table_result(
    monkeypatch,
):
    """Frame chunks collapse without a row read as Python. No slice builds its rows, and the
    result is the one the whole-table path gives the same rows."""
    frame = _frame()
    options = MintOptions(groupby=GroupbyOptions(by=["crsPurpose"], op="sum"))
    reshaped = {
        "options": options,
        "entity_columns": _ENTITY_COLUMNS,
        "code_index": _INDEX,
        "resolved_stat_var_refs": _RESOLVED_STAT_VAR_REFS,
        "provenance_refs": ("p1",),
        "subject_id": "family-spec",
        "pivot_max_output_cells": 5_000_000,
    }
    whole = reshape_frame(
        _whole(frame),
        reads=RenderReads(enrichment=_enrichment(), parties={}, known={}, deadline=None),
        **reshaped,
    )

    slices = _slices(monkeypatch, frame, rows=2)
    assert [type(chunk) for chunk in slices] == [collapse.FrameSlice, collapse.FrameSlice]
    row_folds: list[int] = []
    for module in (reshape, groupby_codes, pivot):
        original = module.groupby_sum

        def recording(table, /, *args, _original=original, **kwargs):
            if table.rows:
                row_folds.append(len(table.rows))
            return _original(table, *args, **kwargs)

        monkeypatch.setattr(module, "groupby_sum", recording)
    by_arrow = reshape_frame(
        slices[0],
        reads=RenderReads(enrichment=_enrichment(), parties={}, known={}, deadline=None),
        frame_chunks=iter(slices),
        **reshaped,
    )

    assert all("rows" not in vars(chunk) for chunk in slices[1:])
    assert row_folds == []
    assert by_arrow.table == whole.table
    assert by_arrow.warnings == whole.warnings
    assert by_arrow.collapse == whole.collapse
