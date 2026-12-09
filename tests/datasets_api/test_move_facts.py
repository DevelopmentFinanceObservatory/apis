"""A frame-layout file's move facts (`datasets_api.move_facts`): the wire model mirrors the
engine's facts, `summed_read` states the refusal the summed read itself then makes, the
manifest states the facts of the file it lists, and a later serve of the linked file states
them again from its link."""

from __future__ import annotations

import dataclasses
import logging
import math
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Any, cast

import httpx
import pyarrow as pa
import pytest
from dfo_frame_grammar import Frame
from pydantic import BaseModel

from code_index import CodeIndex, CodeRow, CodeSystemDeclaration, IndexStamp
from code_index.types import StatVarRow
from datasets_api import (
    current,
    ledger,
    manifest_models,
    mint_deps,
    move_facts,
    render,
    version_store,
)
from datasets_api.frame_layout import frame_from_frame_layout
from datasets_api.mint_models import GroupbyOptions, MintOptions
from datasets_api.move_facts import serving_facts_stamp
from datasets_api.operations import move_facts_refill
from datasets_api.recipe_store import LiveRecipeStore
from datasets_api.render import FRAME_LAYOUT, RenderedDefinition, render_and_store
from datasets_api.version_store import LiveVersionLister
from datasets_api.versions import ArtifactRecord
from dc_graph import (
    GraphCapExceededError,
    GraphDeadlineExceededError,
    GraphNotAdvancingError,
    GraphOmittedDcidsError,
    GraphReadError,
)
from dc_sdmx import SdmxClient
from dfo_analysis_engine.calls import admit, build_op_spec, call_verb
from dfo_analysis_engine.engine import move_facts as engine
from dfo_analysis_engine.refusal import AnalysisRefused
from materialise import formats, groupby_codes
from materialise.enrichment import EnrichmentLookup
from materialise.graph import UNRESOLVED_NODE, Facet, GraphReader
from materialise.reshape import RollupNotSummableError
from materialise.trace import ResolvedStatVar
from series_coverage.schema import ABSENT_ENTITY, FacetMetadata, RoleNames
from tests.engine._fake_coverage import FakeCoverageService, build_coverage_index

from . import test_analysis_summed_roots as summed_roots
from . import test_exports
from . import test_serve_groupby_collapse as groupby_collapse
from ._artifact_doubles import FakeArtifactStore
from ._description_doubles import _FakeHeadStore
from ._frame_chunks import frame_chunks_of
from ._graph_doubles import FakeMintGraphReader
from ._render_inputs import PREPARED_AT, SITE
from ._snapshot_doubles import _location
from ._version_record_store import FakeVersionRecordDatasetStore
from .test_exports import _DATASETS, _Dataset, _Rig
from .test_manifest_schema_conformance import (
    _fully_populated_citation,
    _fully_populated_coverage,
)

_STAMP = IndexStamp(
    graph_endpoint="https://example.test/core/api",
    code_counts={},
    statvar_shape_counts={},
    content_hash="deadbeef",
)
_HEALTH = CodeRow(
    dcid="dcid:CRSPurposeCode122",
    code_system="crsPurpose",
    code="122",
    label="Basic health care",
    synonyms=(),
    parent=None,
)
_MALARIA = CodeRow(
    dcid="dcid:CRSPurposeCode12250",
    code_system="crsPurpose",
    code="12250",
    label="Malaria control",
    synonyms=(),
    parent=None,
)
_SUMMABLE_PURPOSE = CodeSystemDeclaration(
    code_system="crsPurpose",
    hierarchical=True,
    disjoint_from_children=True,
    summable=True,
    absent_reading="not_declared",
    plain_name="sector",
)


def _statvar(
    dcid: str,
    purpose: str,
    *,
    stat_type: str | None = "measuredValue",
    denominator: str | None = None,
) -> StatVarRow:
    return StatVarRow(
        dcid=dcid,
        population_type="Amount",
        measured_property="amount",
        stat_type=stat_type,
        measurement_qualifier=None,
        measurement_denominator=denominator,
        observation_properties=("recipient",),
        constraint_properties={"crsPurpose": purpose},
    )


def _index(*statvars: StatVarRow, summable: bool = True) -> CodeIndex:
    return CodeIndex(
        stamp=_STAMP,
        declarations=(_SUMMABLE_PURPOSE,) if summable else (),
        codes=(_HEALTH, _MALARIA),
        statvars=statvars,
    )


_GRANT_CODE = CodeRow(
    dcid="dcid:CRSFinanceTypeCode110",
    code_system="crsFinanceType",
    code="110",
    label="Standard grant",
    synonyms=(),
    parent=None,
)
_UNSUMMED_FINANCE = CodeSystemDeclaration(
    code_system="crsFinanceType",
    hierarchical=False,
    disjoint_from_children=False,
    summable=False,
    absent_reading="not_declared",
    plain_name="finance type",
)

_A = _statvar("SV_A", _HEALTH.dcid)
_B = _statvar("SV_B", _MALARIA.dcid)
# Decodes as SV_A does, so a sum of both merges two measures.
_A_TWIN = _statvar("SV_A_TWIN", _HEALTH.dcid)

_COLUMNS = ("stat_var", "recipient", "time_period", "value", "unit", "provenance")
_YEARS = ("2021", "2022", "2023")


def _rows(stat_vars: tuple[str, ...]) -> list[tuple[object, ...]]:
    return [
        (f"dcid:{stat_var}", recipient, year, 1.0 + at, "USD", "p1")
        for at, stat_var in enumerate(stat_vars)
        for recipient in ("country/KEN", "country/ETH")
        for year in _YEARS
    ]


# Each case: the index, the StatVars with rows, the frame's provenances, and the refusal.
_CASES = {
    "passes": (_index(_A, _B), ("SV_A", "SV_B"), ("p1",), None),
    "no_summable_axis": (
        _index(_A, _B, summable=False),
        ("SV_A", "SV_B"),
        ("p1",),
        "no_summable_axis",
    ),
    "stat_var_ambiguous": (
        _index(_A, _A_TWIN),
        ("SV_A", "SV_A_TWIN"),
        ("p1",),
        "stat_var_ambiguous",
    ),
    "index_gap": (_index(_A), ("SV_A", "SV_B"), ("p1",), "index_gap"),
    # SV_B's code on an axis no sum collapses is not in the index: a gap, though the axis then
    # holds two values across the members, which a frame-layout sum refuses after the gap
    # check.
    "index_gap_on_an_unsummed_axis": (
        CodeIndex(
            stamp=_STAMP,
            declarations=(_SUMMABLE_PURPOSE, _UNSUMMED_FINANCE),
            codes=(_HEALTH, _MALARIA, _GRANT_CODE),
            statvars=(
                dataclasses.replace(
                    _A,
                    constraint_properties={
                        **_A.constraint_properties,
                        "crsFinanceType": _GRANT_CODE.dcid,
                    },
                ),
                dataclasses.replace(
                    _B,
                    constraint_properties={
                        **_B.constraint_properties,
                        "crsFinanceType": "dcid:CRSFinanceTypeCode999",
                    },
                ),
            ),
        ),
        ("SV_A", "SV_B"),
        ("p1",),
        "index_gap",
    ),
    "provenance_disagreement": (
        _index(_A, _B),
        ("SV_A", "SV_B"),
        ("p1", "p2"),
        "provenance_disagreement",
    ),
}


def _render(
    index: CodeIndex,
    stat_vars: tuple[str, ...],
    provenance_refs: tuple[str, ...],
    *,
    options: MintOptions,
    partial_years: frozenset[int] = frozenset(),
    artifact_store: FakeArtifactStore | None = None,
    rows: list[tuple[object, ...]] | None = None,
    columns: tuple[str, ...] = _COLUMNS,
    deadline: float | None = None,
    resolved_without_rows: tuple[str, ...] = (),
    sum_priced: bool = True,
    groupby_fold_max_rows: int = 2_000_000,
    applied_window: dict[str, object] | None = None,
) -> RenderedDefinition:
    rows = _rows(stat_vars) if rows is None else rows
    return render_and_store(
        # Two chunks, so the facts and the streamed sum each read the frame across them.
        facts_stamp=serving_facts_stamp(index),
        frame_chunks=frame_chunks_of(columns, [rows[:5], rows[5:]]),
        options=options,
        spec={"spec_id": "spec_move_facts"},
        provenance_refs=list(provenance_refs),
        citations={},
        reproducing_call=None,
        content_version="sha256:" + "0" * 64,
        artifact_store=artifact_store if artifact_store is not None else FakeArtifactStore(),
        entity_columns=("recipient",),
        enrichment=EnrichmentLookup(cast(GraphReader, FakeMintGraphReader())),
        code_index=index,
        resolved_stat_var_refs=tuple(
            f"dcid:{stat_var}" for stat_var in (*stat_vars, *resolved_without_rows)
        ),
        pivot_max_output_cells=5_000_000,
        groupby_fold_max_rows=groupby_fold_max_rows,
        prepared_at=PREPARED_AT,
        site=SITE,
        partial_years=partial_years,
        deadline=deadline,
        facts_sum_priced=sum_priced,
        applied_window=applied_window,
    )


_FRAME_FILE = MintOptions(format="parquet", bundle=False, layout=FRAME_LAYOUT)
_SUMMED_FRAME_FILE = _FRAME_FILE.model_copy(
    update={"groupby": GroupbyOptions(by=["time_period"], op="sum")}
)
_SUMMED = MintOptions(
    format="csv", bundle=False, groupby=GroupbyOptions(by=["time_period"], op="sum")
)


def _fields(cls: Any) -> set[str]:
    return {field.name for field in dataclasses.fields(cls)}


@pytest.mark.parametrize(
    ("facts", "model"),
    [
        (engine.MoveFacts, manifest_models.MoveFactsModel),
        (engine.PeriodFacts, manifest_models.PeriodFactsModel),
        (engine.RoleMoveFacts, manifest_models.RoleMoveFactsModel),
        (engine.StatedCall, manifest_models.StatedCallModel),
        (engine.SummedRead, manifest_models.SummedReadModel),
    ],
)
def test_the_wire_model_holds_the_engine_s_fields(facts: type, model: type[BaseModel]) -> None:
    assert _fields(facts) == set(model.model_fields)


def _summed_read(
    index: CodeIndex,
    stat_vars: tuple[str, ...],
    provenance_refs: tuple[str, ...],
    rows: list[tuple[object, ...]],
    applied_window: dict[str, object] | None = None,
) -> object:
    """`render.check_summed_read` of the frame of `rows`, in two chunks."""
    return render.check_summed_read(
        frame_chunks_of(_COLUMNS, [rows[:5], rows[5:]])(),
        code_index=index,
        entity_columns=("recipient",),
        resolved_stat_var_refs=tuple(f"dcid:{stat_var}" for stat_var in stat_vars),
        provenance_refs=provenance_refs,
        subject_id="spec_move_facts",
        fold_max_rows=2_000_000,
        frame_rows=None,
        deadline=None,
        applied_window=applied_window,
    )


def _checked_refusal(
    index: CodeIndex,
    stat_vars: tuple[str, ...],
    provenance_refs: tuple[str, ...],
    rows: list[tuple[object, ...]],
) -> str | None:
    """The precondition `render.check_summed_read` refuses the frame of `rows` with."""
    try:
        _summed_read(index, stat_vars, provenance_refs, rows)
    except RollupNotSummableError as exc:
        return exc.precondition
    return None


def _tap(
    index: CodeIndex,
    *,
    summed: bool,
    partial_years: frozenset[int] | None = None,
    reading_budget_s: float | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> move_facts.MoveFactsTap:
    return move_facts.MoveFactsTap(
        code_index=index,
        resolved_stat_var_refs=("dcid:SV_A", "dcid:SV_B"),
        partial_years=partial_years,
        subject_id="spec_move_facts",
        identity={},
        stated_five_tuples={},
        entity_columns=("recipient",),
        default_enrichment_alone=True,
        enrich=lambda cells, _deadline: cells,
        summed_read=(lambda _deadline, _stat_vars: None) if summed else None,
        clock=clock,
        reading_budget_s=reading_budget_s,
    )


def test_a_row_group_whose_cells_cannot_be_read_leaves_the_file_with_no_facts(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A struct cell has no distinct rows to read, so the tap logs the failure, stops
    reading, and the file states no facts; the writer is not interrupted."""
    tap = _tap(_index(_A, _B), summed=False)
    group = pa.table(
        {
            "stat_var": ["dcid:SV_A"],
            "recipient": ["country/KEN"],
            "time_period": ["2021"],
            "value": [1.0],
            "unit": pa.array([{"code": "USD"}], pa.struct([("code", pa.string())])),
        }
    )

    with caplog.at_level(logging.ERROR, logger=move_facts.__name__):
        tap.add(group)
        tap.add(group)

    assert [record.getMessage() for record in caplog.records] == [
        f"{move_facts.MOVE_FACTS_FAILED_MARKER} subject_id=spec_move_facts"
    ]
    assert tap.facts(deadline=time.monotonic() + 60) is None


def test_a_summed_read_s_group_cells_keep_a_role_after_a_column_dropped_ahead_of_stat_var() -> None:
    """The group cells drop the collapsed axes and the method and write the definition's ref
    in place of `stat_var`, at its place among the columns left."""
    tap = _tap(_index(_A, _B), summed=True)

    tap.add(
        pa.table(
            {
                "stat_var_crsPurpose": [_HEALTH.dcid, _MALARIA.dcid],
                "stat_var": ["dcid:SV_A", "dcid:SV_B"],
                "recipient": ["country/KEN", "country/KEN"],
                "time_period": ["2021", "2021"],
                "value": [1.0, 2.0],
                "unit": ["USD", "USD"],
            }
        )
    )

    assert tap._group_cells is not None
    cells = tap._group_cells.table()
    assert cells is not None
    assert cells.to_pylist() == [
        {
            "stat_var": "dcid:spec_move_facts",
            "recipient": "country/KEN",
            "time_period": "2021",
            "unit": "USD",
        }
    ]


def test_a_tap_past_both_caps_holds_no_more_cells(monkeypatch: pytest.MonkeyPatch) -> None:
    """Once the file's cells and its summed read's group cells both pass the cap, the tap
    reads no later row group's cells, and its facts are those each column's distinct values
    give, with no check (`checked` false)."""
    monkeypatch.setattr(move_facts, "MOVE_FACTS_MAX_CELLS", 2)
    monkeypatch.setattr(move_facts, "_SLICE_ROWS", 1)
    tap = _tap(_index(_A, _B), summed=True)
    group = pa.table(
        {name: [row[at] for row in _rows(("SV_A", "SV_B"))] for at, name in enumerate(_COLUMNS)}
    )
    tap.add(group)
    scans: list[str] = []
    scan = move_facts._distinct
    monkeypatch.setattr(
        move_facts, "_distinct", lambda *args: scans.append("_distinct") or scan(*args)
    )

    tap.add(group)
    facts = tap.facts(deadline=time.monotonic() + 60)

    assert scans == []
    assert facts is not None
    assert (facts.checked, facts.calls, facts.sum_all) == (False, [], None)


@pytest.mark.parametrize(
    ("summed", "cap", "budget", "within", "past"),
    [
        # One StatVar, two recipients, three years, one unit and one provenance hold eight
        # values; a third recipient passes the budget past the cell cap.
        pytest.param(False, 2, 8, ("SV_A",), ("SV_A",), id="columns_past_the_cell_cap"),
        # The summed read's group cells stay within the cap, and its StatVars pass the budget.
        pytest.param(
            True, 100_000, 3, ("SV_A", "SV_B"), ("SV_C", "SV_D"), id="stat_vars_of_a_summed_read"
        ),
    ],
)
def test_a_read_whose_columns_pass_the_distinct_budget_states_no_facts(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    summed: bool,
    cap: int,
    budget: int,
    within: tuple[str, ...],
    past: tuple[str, ...],
) -> None:
    """The tap holds at most `MOVE_FACTS_MAX_DISTINCT` of a file's StatVars, and past
    `MOVE_FACTS_MAX_CELLS` at most as many of the values of the columns the facts read. A file
    passing either states no facts, holds none of those values, and is no deferral, since its
    bytes hold the same values at a later read."""
    monkeypatch.setattr(move_facts, "MOVE_FACTS_MAX_CELLS", cap)
    monkeypatch.setattr(move_facts, "_SLICE_ROWS", 1)
    # Set without `raising`, so a tap that reads no budget fails on what it holds.
    monkeypatch.setattr(move_facts, "MOVE_FACTS_MAX_DISTINCT", budget, raising=False)

    def table(stat_vars: tuple[str, ...]) -> pa.Table:
        return pa.table(
            {name: [row[at] for row in _rows(stat_vars)] for at, name in enumerate(_COLUMNS)}
        )

    def held(tap: move_facts.MoveFactsTap) -> int:
        values = tap._columns.distinct()
        return sum(len(column) for column in values.values()) + len(tap._stat_vars)

    within_table = table(within)
    past_table = table(past).set_column(
        _COLUMNS.index("recipient"), "recipient", pa.array(["country/UGA"] * len(_rows(past)))
    )
    control = _tap(_index(_A, _B), summed=summed)
    control.add(within_table)
    tap = _tap(_index(_A, _B), summed=summed)
    tap.add(within_table)
    tap.add(past_table)

    assert control.facts(deadline=time.monotonic() + 60) is not None
    assert held(tap) == 0
    with caplog.at_level(logging.INFO, logger=move_facts.__name__):
        assert tap.facts(deadline=time.monotonic() + 60) is None
    assert not tap.deferred
    assert [record.getMessage().split()[0] for record in caplog.records] == [
        move_facts.MOVE_FACTS_SKIPPED_MARKER
    ]


def test_a_tap_whose_reads_took_its_budget_reads_no_later_row_group() -> None:
    """Each read of a row group counts against the tap's reading budget, so once its reads
    have taken it the tap reads no later group and its facts are deferred."""
    ticks = iter(range(100))
    tap = _tap(_index(_A, _B), summed=False, reading_budget_s=1.5, clock=lambda: next(ticks))
    group = pa.table(
        {name: [row[at] for row in _rows(("SV_A",))] for at, name in enumerate(_COLUMNS)}
    )

    tap.add(group)
    tap.add(group)
    cells = tap._cells.table()
    tap.add(group)

    assert tap.reading_s == 2
    assert tap._cells.table() == cells
    assert tap.facts(deadline=math.inf) is None
    assert tap.deferred


def test_a_span_covering_a_partial_year_is_partial() -> None:
    """A span is partly reported when any year it covers is, its end year included, so the
    complete periods stop before the span that reaches 2023."""
    tap = _tap(_index(_A), summed=False, partial_years=frozenset({2023}))
    tap.add(
        pa.table(
            {
                "stat_var": ["dcid:SV_A", "dcid:SV_A"],
                "recipient": ["country/KEN", "country/KEN"],
                "time_period": ["2015/2019", "2020/2023"],
                "value": [1.0, 2.0],
                "unit": ["USD", "USD"],
            }
        )
    )

    facts = tap.facts(deadline=time.monotonic() + 60)

    assert facts is not None
    assert (facts.periods.last, facts.periods.complete_through) == ("2020/2023", "2015/2019")


def test_the_summed_read_of_a_frame_of_no_rows_is_none() -> None:
    index, stat_vars, provenance_refs, _refusal = _CASES["passes"]

    assert _summed_read(index, stat_vars, provenance_refs, []) is None


def _made_refusal(
    index: CodeIndex,
    stat_vars: tuple[str, ...],
    provenance_refs: tuple[str, ...],
    rows: list[tuple[object, ...]],
) -> str | None:
    """The precondition a render of the summed read of the frame of `rows` refuses with."""
    try:
        _render(index, stat_vars, provenance_refs, options=_SUMMED, rows=rows)
    except RollupNotSummableError as exc:
        return exc.precondition
    return None


@pytest.mark.parametrize("case", list(_CASES))
def test_summed_read_states_the_refusal_the_summed_read_makes(case: str) -> None:
    index, stat_vars, provenance_refs, expected = _CASES[case]
    rows = _rows(stat_vars)
    stated = _checked_refusal(index, stat_vars, provenance_refs, rows)
    made = _made_refusal(index, stat_vars, provenance_refs, rows)
    facts = _render(index, stat_vars, provenance_refs, options=_FRAME_FILE).artifact.move_facts

    assert stated == made == expected
    # A frame-layout file with an undecoded StatVar reads as no frame, so it states no facts.
    if expected != "index_gap":
        assert facts is not None and facts.summed_read is not None
        assert facts.summed_read.refusal == expected


@pytest.mark.parametrize(
    ("window", "expected"),
    [
        pytest.param(("latest", 2021, 2023), "latest_mixed_years", id="latest-of-three-years"),
        pytest.param(("latest", 2023, 2023), None, id="latest-of-one-year"),
        pytest.param(("range", 2021, 2023), None, id="range"),
    ],
)
def test_a_sum_across_the_stat_vars_of_a_latest_frame_of_several_years_refuses(
    window: tuple[str, int, int], expected: str | None
) -> None:
    """A `latest` frame a group minted before it elected one year for every member stores a
    window of several years. A render's sum, the summed read and a frame file's facts all
    refuse it."""
    kind, start, end = window
    applied = {"kind": kind, "start_year": start, "end_year": end, "origin": "query"}
    index, stat_vars, provenance_refs, _refusal = _CASES["passes"]
    rows = _rows(stat_vars)

    try:
        _render(index, stat_vars, provenance_refs, options=_SUMMED, applied_window=applied)
        made = None
    except RollupNotSummableError as exc:
        made = exc.precondition
    try:
        _summed_read(index, stat_vars, provenance_refs, rows, applied_window=applied)
        stated = None
    except RollupNotSummableError as exc:
        stated = exc.precondition
    facts = _render(
        index, stat_vars, provenance_refs, options=_FRAME_FILE, applied_window=applied
    ).artifact.move_facts

    assert made == stated == expected
    assert facts is not None and facts.summed_read is not None
    assert facts.summed_read.refusal == expected


@pytest.mark.parametrize("counted", [False, True], ids=["frame_counts", "tap_counts"])
def test_a_summed_read_that_sums_nothing_reads_no_more_of_a_frame_whose_stat_vars_it_was_given(
    monkeypatch: pytest.MonkeyPatch, counted: bool
) -> None:
    """A read whose probe finds no axis to sum refuses from the StatVar count. Given the count
    the tap read from the file, it reads the frame no further than its first slice."""
    monkeypatch.setattr(render, "_RESHAPE_CHUNK_ROWS", 2)
    index, stat_vars, provenance_refs, _refusal = _CASES["no_summable_axis"]
    rows = _rows(stat_vars)
    pass_over = frame_chunks_of(_COLUMNS, [[row] for row in rows])
    read: list[Frame] = []

    def counting() -> Any:
        for chunk in pass_over():
            read.append(chunk)
            yield chunk

    with pytest.raises(RollupNotSummableError) as refused:
        render.check_summed_read(
            counting(),
            code_index=index,
            entity_columns=("recipient",),
            resolved_stat_var_refs=tuple(f"dcid:{stat_var}" for stat_var in stat_vars),
            provenance_refs=provenance_refs,
            subject_id="spec_move_facts",
            fold_max_rows=2_000_000,
            frame_rows=None,
            deadline=None,
            stat_vars=len(stat_vars) if counted else None,
        )

    assert refused.value.precondition == "no_summable_axis"
    assert len(read) == (2 if counted else len(rows))


def test_a_file_whose_render_price_holds_no_summed_read_defers_its_facts(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A render whose reservation was priced without the summed read's fold
    (`pricing.render_with_facts`) runs no summed read: a file of two StatVars leaves its facts
    unread, with no stamp and so no row stored, logged as skipped with no traceback, though the deadline leaves them
    time. A file of one StatVar, which no root reads summed, states its facts."""
    caplog.set_level(logging.INFO, logger=move_facts.__name__)
    index, stat_vars, provenance_refs, _refusal = _CASES["passes"]

    unpriced = _render(index, stat_vars, provenance_refs, options=_FRAME_FILE, sum_priced=False)
    sole = _render(index, stat_vars[:1], provenance_refs, options=_FRAME_FILE, sum_priced=False)

    assert unpriced.artifact.move_facts is None
    assert unpriced.artifact.move_facts_stamp is None
    assert sole.artifact.move_facts is not None
    assert sole.artifact.move_facts.summed_read is None
    assert [(record.getMessage(), record.exc_info) for record in caplog.records] == [
        (
            f"{move_facts.MOVE_FACTS_SKIPPED_MARKER} subject_id=spec_move_facts rows=12: the "
            "render's reservation did not price the summed read",
            None,
        )
    ]


def test_a_render_whose_summed_read_passes_the_fold_ceiling_defers_its_facts() -> None:
    """A render priced for the summed read whose fold then passes the fold ceiling it runs
    under leaves its facts unread, with no row stored, which the worker's refill reads under
    its own larger ceiling."""
    index, stat_vars, provenance_refs, _refusal = _CASES["passes"]

    past = _render(index, stat_vars, provenance_refs, options=_FRAME_FILE, groupby_fold_max_rows=2)

    assert past.artifact.move_facts is None
    assert past.artifact.move_facts_stamp is None


@pytest.mark.parametrize(
    ("slowed", "step_s", "steps"),
    [
        pytest.param((groupby_codes._Encoder, "add"), 0.1, 3, id="slice"),
        pytest.param((groupby_codes, "_fold_stage"), 0.3, 1, id="stage"),
        pytest.param((groupby_codes, "_fold_stage"), 0.15, 2, id="last-stage"),
    ],
)
def test_a_slow_summed_read_ends_within_one_step_of_the_facts_deadline(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    slowed: tuple[object, str],
    step_s: float,
    steps: int,
) -> None:
    """The facts check their deadline before each slice the summed read codes, before each
    stage it folds and once the fold ends, so a fold whose slices or stages are slow runs one
    step past the deadline at most, and the file states no facts, logged as skipped. The
    render's clock is a fake one each slowed step moves by `step_s`; the deadline falls 0.25 s
    after the write, and the summed read folds two stages. No summed cell is read past it."""
    clock = [1_000.0]
    monkeypatch.setattr(render, "_monotonic", lambda: clock[0])
    owner, name = slowed
    step = getattr(owner, name)
    taken: list[float] = []

    def slow(*args: Any, **kwargs: Any) -> Any:
        clock[0] += step_s
        taken.append(clock[0])
        return step(*args, **kwargs)

    def unread(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("the summed cells were read past the deadline")

    monkeypatch.setattr(owner, name, slow)
    monkeypatch.setattr(move_facts.MoveFactsTap, "_summed_cells", unread)
    monkeypatch.setattr(render, "_RESHAPE_CHUNK_ROWS", 1)
    caplog.set_level(logging.INFO, logger=move_facts.__name__)
    index, stat_vars, provenance_refs, _refusal = _CASES["passes"]

    rendered = _render(
        index,
        stat_vars,
        provenance_refs,
        options=_FRAME_FILE,
        deadline=clock[0] + render._MOVE_FACTS_MARGIN_S + 0.25,
    )

    assert taken == pytest.approx([1_000.0 + step_s * (at + 1) for at in range(steps)])
    assert rendered.artifact.move_facts is None
    assert [record.getMessage() for record in caplog.records] == [
        f"{move_facts.MOVE_FACTS_SKIPPED_MARKER} subject_id=spec_move_facts rows=12"
    ]


def test_facts_taking_longer_than_two_seconds_stay_in_place_within_the_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A summed read whose fold takes 3 s on the render's fake clock, past the 2 s budget
    the facts once had and within `_MOVE_FACTS_BUDGET_S`, states its facts in the file and
    leaves nothing unread for the worker."""
    clock = [1_000.0]
    monkeypatch.setattr(render, "_monotonic", lambda: clock[0])
    stage = groupby_codes._fold_stage

    def slow(*args: Any, **kwargs: Any) -> Any:
        clock[0] += 3.0
        return stage(*args, **kwargs)

    monkeypatch.setattr(groupby_codes, "_fold_stage", slow)
    monkeypatch.setattr(render, "_RESHAPE_CHUNK_ROWS", 1)
    index, stat_vars, provenance_refs, _refusal = _CASES["passes"]

    rendered = _render(index, stat_vars, provenance_refs, options=_FRAME_FILE)

    assert 2.0 < clock[0] - 1_000.0 < render._MOVE_FACTS_BUDGET_S
    facts = rendered.artifact.move_facts
    assert facts is not None and facts.summed_read is not None
    assert rendered.artifact.move_facts_stamp is not None


def test_a_tap_reading_past_the_render_deadline_less_the_margin_defers_the_facts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The tap reads the writer's row groups by the render's deadline less
    `_MOVE_FACTS_MARGIN_S`, though its own budget is not spent: each group's read takes 0.5 s
    on the render's fake clock and the margin leaves 1 s, so it reads two groups, the render
    ends before its deadline, and the file's facts are unread."""
    clock = [1_000.0]
    monkeypatch.setattr(render, "_monotonic", lambda: clock[0])
    monkeypatch.setattr(formats, "_PARQUET_ROW_GROUP_ROWS", 1)
    add_cells = move_facts.MoveFactsTap._add_cells
    reads: list[float] = []

    def slow(self: move_facts.MoveFactsTap, group: pa.Table) -> None:
        clock[0] += 0.5
        reads.append(clock[0])
        add_cells(self, group)

    monkeypatch.setattr(move_facts.MoveFactsTap, "_add_cells", slow)
    index, stat_vars, provenance_refs, _refusal = _CASES["passes"]
    deadline = clock[0] + render._MOVE_FACTS_MARGIN_S + 1.0

    rendered = _render(index, stat_vars, provenance_refs, options=_FRAME_FILE, deadline=deadline)

    assert reads == [1_000.5, 1_001.0]
    assert clock[0] < deadline
    assert rendered.artifact.move_facts is None
    assert rendered.artifact.move_facts_stamp is None


@pytest.mark.parametrize("read_by_roots", [True, False], ids=["states_facts", "states_none"])
def test_a_render_near_its_deadline_defers_only_facts_its_file_can_state(
    monkeypatch: pytest.MonkeyPatch, read_by_roots: bool
) -> None:
    """A render left less than `_MOVE_FACTS_MARGIN_S` skips the facts. A file whose columns a
    root reads leaves them unread; a file no root reads states none for good."""
    monkeypatch.setattr(
        render, "requests_default_enrichment_alone", lambda *_args, **_kwargs: read_by_roots
    )
    index, stat_vars, provenance_refs, _refusal = _CASES["passes"]

    rendered = _render(
        index,
        stat_vars,
        provenance_refs,
        options=_FRAME_FILE,
        deadline=time.monotonic() + render._MOVE_FACTS_MARGIN_S - 1.0,
    )

    assert rendered.artifact.move_facts is None
    assert (rendered.artifact.move_facts_stamp is None) is read_by_roots


# The facts of a file of two StatVars describe the summed read an analysis root makes of
# it, and the file itself when that read refuses.
_UNRESOLVED = {"sum_over": "stat_var_unresolved"}
_PASSING = {"sum_over": None}


def _windowed(code: str | None) -> list[dict[str, object]]:
    """The calls the facts of a recipient frame of 2021 to 2023, 2023 partial, state, each
    refusing `code`."""
    return [
        {
            "verb": "rank",
            "arguments": {
                "rank_by": ["recipient"],
                "aggregation": "sum",
                "window_start": "2022",
                "window_end": "2022",
            },
            "code": code,
        },
        *(
            {
                "verb": "growth",
                "arguments": {
                    "window_start": "2021",
                    "window_end": "2022",
                    "entity_by": ["recipient"],
                    "change": change,
                },
                "code": code,
            }
            for change in ("relative", "absolute")
        ),
    ]


@pytest.mark.parametrize(
    ("case", "described"),
    [
        pytest.param(
            "passes",
            {
                "rows": 6,
                "stat_vars": 1,
                "summed_read": {"refusal": None, "stat_vars": 2},
                "sum_all": None,
                "roles": [{"column": "recipient", "count": 2, **_PASSING}],
                "calls": _windowed(None),
            },
            id="summed",
        ),
        pytest.param(
            "no_summable_axis",
            {
                "rows": 12,
                "stat_vars": 2,
                "summed_read": {"refusal": "no_summable_axis", "stat_vars": 2},
                "sum_all": "stat_var_unresolved",
                "roles": [{"column": "recipient", "count": 2, **_UNRESOLVED}],
                "calls": _windowed("stat_var_unresolved"),
            },
            id="sum_refused",
        ),
    ],
)
def test_a_manifest_states_the_move_facts_of_the_frame_file_it_lists(
    case: str, described: dict[str, object]
) -> None:
    index, stat_vars, provenance_refs, _expected = _CASES[case]
    rendered = _render(
        index, stat_vars, provenance_refs, options=_FRAME_FILE, partial_years=frozenset({2023})
    )
    manifest = manifest_models.Manifest(
        definition=manifest_models.DefinitionModel(
            schema_version=1, spec_id="spec_move_facts", identity={}
        ),
        content_version="cv_aaaaaaaaaaaaaaaa",
        prepared_at=PREPARED_AT,
        coverage=_fully_populated_coverage(),
        citation=_fully_populated_citation(),
        trace={},
        artifacts=[rendered.artifact],
    )

    # The doors dump with `exclude_none`; the facts keep their nulls.
    wire = manifest.model_dump(mode="json", exclude_none=True)["move_facts"]

    assert wire == {
        "version": 2,
        "periods": {"count": 3, "first": "2021", "last": "2023", "complete_through": "2022"},
        "units": 1,
        "facets_uniform": True,
        "additive_across_entities": True,
        # The index's StatVars are amounts, no counts.
        "measure_is_count": False,
        "dimensionless": False,
        "ordinal": False,
        "composed_unit": False,
        **described,
    }


_ROOT_REF = {"spec_id": "spec_" + "c" * 32, "content_version": "cv_" + "3" * 32}


def _call_code(arguments: dict[str, Any], frame: Frame) -> str | None:
    """The code `call_verb` refuses the call `arguments` over `frame`, a root, with, None when
    it runs."""
    try:
        call_verb(
            build_op_spec({**arguments, "frame_ref": _ROOT_REF}),
            {"frame_ref": admit(frame, content_version=_ROOT_REF["content_version"])},
        )
    except AnalysisRefused as refused:
        return str(refused.code)
    return None


def _call_codes(frame: Frame, facts: manifest_models.MoveFactsModel) -> dict[str, str | None]:
    """The refusal code of each shape `facts` describes, from `call_verb` over `frame`, run
    as dfo-ai renders it: the sums, and a top five of each role in the last complete year,
    and each call the facts state, sent with exactly its arguments."""
    through = facts.periods.complete_through
    assert through is not None and through.isdigit()
    codes = {
        "sum_all": _call_code(
            {"verb": "aggregate", "group_by": ["time_period"], "aggregation": "sum"}, frame
        )
    }
    for role in facts.roles:
        codes[f"rank:{role.column}"] = _call_code(
            {
                "verb": "rank",
                "rank_by": [role.column],
                "aggregation": "sum",
                "window_start": through,
                "window_end": through,
                "ascending": False,
                "limit": 5,
            },
            frame,
        )
        codes[f"sum_over:{role.column}"] = _call_code(
            {"verb": "aggregate", "group_by": [role.column, "time_period"], "aggregation": "sum"},
            frame,
        )
    for at, call in enumerate(facts.calls):
        codes[f"stated:{at}"] = _call_code({"verb": call.verb, **call.arguments}, frame)
    return codes


def _fact_codes(facts: manifest_models.MoveFactsModel) -> dict[str, str | None]:
    codes = {"sum_all": facts.sum_all}
    for role in facts.roles:
        codes[f"sum_over:{role.column}"] = role.sum_over
    for at, call in enumerate(facts.calls):
        if call.verb == "rank":
            (column,) = call.arguments["rank_by"]
            codes[f"rank:{column}"] = call.code
        codes[f"stated:{at}"] = call.code
    return codes


def test_a_file_of_several_stat_vars_states_the_facts_of_its_summed_read() -> None:
    """The summed read of two StatVars is a frame of one, on which a rank and a sum over its
    role pass. The file of both states the facts its summed read's own file states, and each
    code is the one `call_verb` gives over the frame that file holds."""
    index, stat_vars, provenance_refs, _expected = _CASES["passes"]
    store = FakeArtifactStore()
    summed = _render(
        index, stat_vars, provenance_refs, options=_SUMMED_FRAME_FILE, artifact_store=store
    ).artifact
    unsummed = _render(index, stat_vars, provenance_refs, options=_FRAME_FILE).artifact
    assert summed.move_facts is not None and unsummed.move_facts is not None
    frame = frame_from_frame_layout(store.fetch(summed.url))

    assert (summed.move_facts.stat_vars, summed.move_facts.summed_read) == (1, None)
    assert unsummed.move_facts.model_copy(update={"summed_read": None}) == summed.move_facts
    # The facts read the summed members' arcs, not the family ref the sum writes.
    assert (summed.move_facts.additive_across_entities, summed.move_facts.dimensionless) == (
        True,
        False,
    )
    assert _fact_codes(summed.move_facts) == _call_codes(frame, summed.move_facts)
    assert {
        shape: code
        for shape, code in _fact_codes(summed.move_facts).items()
        if not shape.startswith("stated:")
    } == {"sum_all": None, "rank:recipient": None, "sum_over:recipient": None}


def _growth_rows(stat_vars: tuple[str, ...], base: float) -> list[tuple[object, ...]]:
    """Each StatVar's rows for two recipients: `base` in 2021, then 2.0, then 3.0 more for
    each later StatVar, so the summed read goes from twice `base` to 7.0 for two."""
    return [
        (f"dcid:{stat_var}", recipient, year, value, "USD", "p1")
        for at, stat_var in enumerate(stat_vars)
        for recipient in ("country/KEN", "country/ETH")
        for year, value in (("2021", base), ("2022", 2.0), ("2023", 3.0 + at))
    ]


@pytest.mark.parametrize(
    ("stat_vars", "base", "relative_runs"),
    [
        pytest.param(("SV_A",), 0.0, False, id="file-from-zero"),
        pytest.param(("SV_A",), 1.0, True, id="file-control"),
        pytest.param(("SV_A", "SV_B"), 0.0, False, id="summed-from-zero"),
        pytest.param(("SV_A", "SV_B"), 1.0, True, id="summed-control"),
    ],
)
def test_a_file_s_stated_growths_read_the_values_its_root_reads(
    stat_vars: tuple[str, ...], base: float, relative_runs: bool
) -> None:
    """A money file's facts state the relative growth first and the absolute one second, each
    with the code it gives over the frame the root reads, from the file's own values or from
    the totals of its summed read. A series from 0 has no base for a relative change, so only
    the absolute growth runs over it."""
    index = _index(_A, _B)
    rows = _growth_rows(stat_vars, base)
    store = FakeArtifactStore()
    facts = _render(index, stat_vars, ("p1",), options=_FRAME_FILE, rows=rows).artifact.move_facts
    read = _render(
        index,
        stat_vars,
        ("p1",),
        options=_SUMMED_FRAME_FILE if len(stat_vars) > 1 else _FRAME_FILE,
        artifact_store=store,
        rows=rows,
    ).artifact
    assert facts is not None and facts.dimensionless is False

    growths = [call for call in facts.calls if call.verb == "growth"]
    assert [call.arguments for call in growths] == [
        {
            "window_start": "2021",
            "window_end": "2023",
            "entity_by": ["recipient"],
            "change": change,
        }
        for change in ("relative", "absolute")
    ]
    assert [call.code is None for call in growths] == [relative_runs, True]
    frame = frame_from_frame_layout(store.fetch(read.url))
    assert [_call_code({"verb": "growth", **call.arguments}, frame) for call in growths] == [
        call.code for call in growths
    ]


def _sparse_rows(stat_vars: tuple[str, ...]) -> list[tuple[object, ...]]:
    """Each StatVar's rows for three recipients, each reporting in one year of three."""
    return [
        (f"dcid:{stat_var}", recipient, year, 1.0, "USD", "p1")
        for stat_var in stat_vars
        for recipient, year in zip(
            ("country/KEN", "country/ETH", "country/UGA"), _YEARS, strict=True
        )
    ]


def test_a_sparse_summed_read_states_the_coverage_its_sum_over_a_role_refuses() -> None:
    """Over the summed read of a sparse panel a sum by recipient and year covers a third of
    its grid, which `call_verb` refuses `coverage_insufficient`."""
    index, stat_vars, provenance_refs, _expected = _CASES["passes"]
    store = FakeArtifactStore()
    rows = _sparse_rows(stat_vars)
    facts = _render(index, stat_vars, provenance_refs, options=_FRAME_FILE, rows=rows)
    summed = _render(
        index,
        stat_vars,
        provenance_refs,
        options=_SUMMED_FRAME_FILE,
        artifact_store=store,
        rows=rows,
    )
    assert facts.artifact.move_facts is not None

    called = _call_codes(
        frame_from_frame_layout(store.fetch(summed.artifact.url)), facts.artifact.move_facts
    )
    assert _fact_codes(facts.artifact.move_facts) == called
    assert called["sum_over:recipient"] == "coverage_insufficient"


@pytest.mark.parametrize(
    ("member", "without_rows", "additive"),
    [
        pytest.param(_A, (), True, id="amount"),
        pytest.param(
            _statvar("SV_PER_HEAD", _HEALTH.dcid, denominator="Count_Person"),
            (),
            False,
            id="per_head",
        ),
        pytest.param(
            _statvar("SV_MEDIAN", _HEALTH.dcid, stat_type="medianValue"), (), False, id="median"
        ),
        pytest.param(_statvar("SV_NO_TYPE", _HEALTH.dcid, stat_type=None), (), None, id="unknown"),
        # A resolved StatVar of unknown arcs that holds no row decides nothing.
        pytest.param(_A, ("SV_OFF_INDEX",), True, id="resolved_without_rows"),
    ],
)
def test_a_frame_file_states_whether_its_values_add(
    member: StatVarRow, without_rows: tuple[str, ...], additive: bool | None
) -> None:
    rendered = _render(
        _index(member),
        (member.dcid,),
        ("p1",),
        options=_FRAME_FILE,
        resolved_without_rows=without_rows,
    )
    facts = rendered.artifact.move_facts
    assert facts is not None

    assert (facts.additive_across_entities, facts.dimensionless) == (additive, False)


_PER_HEAD_MALARIA = _statvar("SV_PER_HEAD", _MALARIA.dcid, denominator="Count_Person")


@pytest.mark.parametrize(
    ("codes", "additive"),
    [
        pytest.param(None, False, id="sums_the_per_head_member"),
        # The selection leaves the per-head member out of the sum, so it decides nothing.
        pytest.param({"crsPurpose": [_HEALTH.dcid]}, True, id="selection_leaves_it_out"),
    ],
)
def test_a_summed_file_states_whether_the_stat_vars_its_sum_added_add(
    codes: dict[str, list[str]] | None, additive: bool
) -> None:
    options = _FRAME_FILE.model_copy(
        update={"groupby": GroupbyOptions(by=["time_period", "crsPurpose"], op="sum", codes=codes)}
    )
    rendered = _render(
        _index(_A, _PER_HEAD_MALARIA), ("SV_A", "SV_PER_HEAD"), ("p1",), options=options
    )
    facts = rendered.artifact.move_facts
    assert facts is not None

    assert facts.additive_across_entities is additive


@pytest.mark.parametrize(
    ("index", "stat_vars", "deferred"),
    [
        pytest.param(
            _index(_A, _PER_HEAD_MALARIA), ("SV_A", "SV_PER_HEAD"), False, id="several_on_the_index"
        ),
        # `SV_PER_HEAD` has no code index row and no trace entry, so its count fact is unknown.
        pytest.param(_index(_A), ("SV_PER_HEAD",), True, id="one_off_the_index"),
    ],
)
def test_a_summed_file_defers_its_facts_only_for_a_stat_var_it_leaves_unclassified(
    index: CodeIndex, stat_vars: tuple[str, ...], deferred: bool
) -> None:
    """A `groupby` sum's render defers the facts as any render does: on a statistical variable
    with no code index row whose trace leaves its count fact unknown, with no row stored, for
    the refill's graph read. A sum over several statistical variables refuses one with no row
    (`RollupNotSummableError`), so every one it adds has a row and its facts never defer."""
    rendered = _render(index, stat_vars, ("p1",), options=_SUMMED_FRAME_FILE)

    assert (rendered.artifact.move_facts is None) is deferred
    assert (rendered.artifact.move_facts_stamp is None) is deferred


@pytest.mark.parametrize(
    "options",
    [
        pytest.param(MintOptions(format="csv", bundle=False), id="long_csv"),
        pytest.param(_FRAME_FILE.model_copy(update={"bundle": True}), id="frame_bundle"),
    ],
)
def test_a_file_an_analysis_root_does_not_read_states_no_move_facts(options: MintOptions) -> None:
    index, stat_vars, provenance_refs, _expected = _CASES["passes"]
    rendered = _render(index, stat_vars, provenance_refs, options=options)

    assert rendered.artifact.move_facts is None


@pytest.mark.parametrize(
    ("options", "rows"),
    [
        pytest.param(
            _FRAME_FILE.model_copy(update={"columns": ["recipient_label"]}),
            None,
            id="columns_past_default_enrichment",
        ),
        pytest.param(_FRAME_FILE, [], id="no_rows"),
    ],
)
def test_a_frame_file_that_states_no_move_facts_logs_why_once(
    caplog: pytest.LogCaptureFixture, options: MintOptions, rows: list | None
) -> None:
    """A frame-layout file no analysis root reads, or one with no rows, states no facts and
    logs `MOVE_FACTS_SKIPPED_MARKER` once, so a file served with none has a line saying why."""
    index, stat_vars, provenance_refs, _expected = _CASES["passes"]

    with caplog.at_level(logging.INFO, logger=move_facts.logger.name):
        rendered = _render(index, stat_vars, provenance_refs, options=options, rows=rows)

    assert rendered.artifact.move_facts is None
    assert [
        record.getMessage().split(" ", 1)[0]
        for record in caplog.records
        if record.name == move_facts.logger.name
    ] == [move_facts.MOVE_FACTS_SKIPPED_MARKER]


@pytest.mark.parametrize(
    ("case", "cap", "checked"),
    [
        # Twelve rows of two StatVars sum to six cells, which a cap of six holds.
        pytest.param("passes", 6, True, id="summed_cells_within_cap"),
        pytest.param("passes", 5, False, id="summed_cells_past_cap"),
        # A refused sum leaves the twelve cells of the file's own frame.
        pytest.param("no_summable_axis", 12, True, id="unsummed_cells_within_cap"),
        pytest.param("no_summable_axis", 11, False, id="unsummed_cells_past_cap"),
    ],
)
def test_a_read_of_more_cells_than_the_cap_states_the_facts_its_columns_give(
    monkeypatch: pytest.MonkeyPatch, case: str, cap: int, checked: bool
) -> None:
    """A read within the cap states its checked facts, with no `checked` member. A read past
    it states the facts each column's distinct values give, which are the checked facts but
    for each sum's code and the calls, with `checked` false: the summed read's past its cap,
    and the file's own when its sum refuses."""
    index, stat_vars, provenance_refs, _expected = _CASES[case]
    reference = _render(index, stat_vars, provenance_refs, options=_FRAME_FILE).artifact
    monkeypatch.setattr(move_facts, "MOVE_FACTS_MAX_CELLS", cap)
    rendered = _render(index, stat_vars, provenance_refs, options=_FRAME_FILE).artifact

    assert reference.move_facts is not None
    assert rendered.move_facts is not None
    within = reference.move_facts.model_dump(mode="json")
    assert "checked" not in within
    expected = (
        within
        if checked
        else {
            **within,
            "sum_all": None,
            "roles": [{**role, "sum_over": None} for role in within["roles"]],
            "calls": [],
            "checked": False,
        }
    )
    assert rendered.move_facts.model_dump(mode="json") == expected
    assert rendered.move_facts_stamp is not None


def _overlapping_rows() -> list[tuple[object, ...]]:
    """Two StatVars reporting the same recipients and years: their summed read holds four
    cells of the eight rows, each the sum of two, and covers four of the nine cells of its
    recipients and years."""
    cells = (
        ("country/KEN", "2021"),
        ("country/KEN", "2022"),
        ("country/ETH", "2021"),
        ("country/UGA", "2023"),
    )
    return [
        (f"dcid:{stat_var}", recipient, year, 1.0, "USD", "p1")
        for stat_var in ("SV_A", "SV_B")
        for recipient, year in cells
    ]


def test_the_cells_of_a_summed_read_state_the_facts_of_the_whole_summed_frame() -> None:
    """The tap states the facts of a summed read from its cells, each held once. Each code
    is the one `call_verb` gives over the whole frame the summed read's own file holds."""
    index, stat_vars, provenance_refs, _expected = _CASES["passes"]
    rows = _overlapping_rows()
    store = FakeArtifactStore()
    facts = _render(
        index, stat_vars, provenance_refs, options=_FRAME_FILE, rows=rows
    ).artifact.move_facts
    summed = _render(
        index,
        stat_vars,
        provenance_refs,
        options=_SUMMED_FRAME_FILE,
        artifact_store=store,
        rows=rows,
    ).artifact
    frame = frame_from_frame_layout(store.fetch(summed.url))
    assert facts is not None

    assert (facts.rows, frame.num_rows, facts.summed_read) == (
        4,
        4,
        manifest_models.SummedReadModel(refusal=None, stat_vars=2),
    )
    called = _call_codes(frame, facts)
    assert _fact_codes(facts) == called
    assert called["sum_over:recipient"] == "coverage_insufficient"


_METHOD_COLUMNS = (*_COLUMNS, "measurementMethod")


def test_a_summed_cell_adding_an_estimate_states_the_facts_of_its_estimated_total() -> None:
    """Two StatVars whose 2023 values are one reported and one estimated sum to a total that
    carries the estimated method (`reshape._estimated_total`). The facts read one method a
    cell, as the summed read's own file holds, and each code is the one `call_verb` gives
    over that file's frame."""
    index, stat_vars, provenance_refs, _expected = _CASES["passes"]
    rows = [
        (*row, "Estimated" if row[0] == "dcid:SV_B" and row[2] == "2023" else "Reported")
        for row in _rows(stat_vars)
    ]
    store = FakeArtifactStore()
    facts = _render(
        index, stat_vars, provenance_refs, options=_FRAME_FILE, rows=rows, columns=_METHOD_COLUMNS
    ).artifact.move_facts
    summed = _render(
        index,
        stat_vars,
        provenance_refs,
        options=_SUMMED_FRAME_FILE,
        artifact_store=store,
        rows=rows,
        columns=_METHOD_COLUMNS,
    ).artifact
    frame = frame_from_frame_layout(store.fetch(summed.url))
    assert facts is not None

    assert sorted(set(frame.table.column("measurementMethod").to_pylist())) == [
        "Estimated",
        "Reported",
    ]
    # One cell a recipient and year: the 2023 totals carry the estimated method alone.
    assert (facts.rows, facts.summed_read) == (
        frame.num_rows,
        manifest_models.SummedReadModel(refusal=None, stat_vars=2),
    )
    assert _fact_codes(facts) == _call_codes(frame, facts)


def _judged_entry(status: str, partial_period: str | None) -> dict[str, object]:
    return {
        "provenance": "dc/base/OECD_DAC2A",
        "source": "OECD_DAC2A",
        "status": status,
        "partial_period": partial_period,
        "stat_vars": ["dcid:SV_A"],
        "reported_share": None,
    }


@pytest.mark.parametrize(
    ("incomplete_after", "partial"),
    [
        pytest.param(None, None, id="unstated"),
        pytest.param([], frozenset(), id="judged_none_held"),
        pytest.param([_judged_entry("unknown", None)], frozenset(), id="judged_unknown_alone"),
        # A version minted before versions stated their runs: the entry names 2023 as the
        # year its partial period starts in, but not the last year its rows reach.
        pytest.param([_judged_entry("partial", "2023-06")], None, id="judged_before_runs"),
        pytest.param([_judged_entry("projected", "2024")], None, id="projected_before_runs"),
    ],
)
def test_partial_years_need_the_version_to_state_its_runs(
    incomplete_after: list[dict[str, object]] | None, partial: frozenset[int] | None
) -> None:
    coverage = _fully_populated_coverage().model_copy(update={"held_back": None})

    assert move_facts.served_partial_years(coverage, incomplete_after=incomplete_after) == partial


_STORED_FACTS = manifest_models.MoveFactsModel.model_validate(
    {
        "rows": 1,
        "periods": {"count": 1, "first": "2021", "last": "2021", "complete_through": "2021"},
        "units": 1,
        "stat_vars": 1,
        "facets_uniform": True,
        "additive_across_entities": None,
        "dimensionless": None,
        "ordinal": False,
        "composed_unit": False,
        "summed_read": None,
        "sum_all": None,
        "roles": [],
        "version": 2,
        "calls": [],
    }
)


@pytest.mark.parametrize(
    ("digest", "stamp", "judged", "stated"),
    [
        pytest.param("sha256:aaa", "index+1", "judged1", True, id="same_bytes_and_key"),
        pytest.param("sha256:bbb", "index+1", "judged1", False, id="link_replaced"),
        pytest.param("sha256:aaa", "index+2", "judged1", False, id="index_exported"),
        pytest.param("sha256:aaa", "index+1", "judged2", False, id="version_re_judged"),
        pytest.param("sha256:aaa", None, None, False, id="no_key"),
    ],
)
def test_a_link_states_stored_facts_only_for_its_bytes_and_key(
    digest: str, stamp: str | None, judged: str | None, stated: bool
) -> None:
    """A row stores a file's facts beside its digest and the key they were read under: the
    index's stamp and the version's judged digest. A link replaced by other bytes, an index
    export and a re-judged version each find no row, and so state none."""
    written = manifest_models.ArtifactEntryModel(
        artifact_digest="sha256:aaa",
        rendering={},
        bytes=1,
        media_type="application/vnd.apache.parquet",
        created_at="2026-01-01T00:00:00+00:00",
        tier="working",
        url="/x",
        move_facts=_STORED_FACTS,
        move_facts_stamp="index+1",
        move_facts_judged="judged1",
    ).stored_move_facts()
    assert written is not None
    rendering = {"format": "parquet", "bundle": False, "layout": "frame"}
    location = _location(
        digest=digest,
        rendering=rendering,
        move_facts=(written,) if digest == "sha256:aaa" else (),
    )

    entry = render.stored_artifact_entry(
        location,
        subject_id="spec_move_facts",
        content_version="cv_aaaaaaaaaaaaaaaa",
        enrichment_digest=None,
        facts_key=None
        if stamp is None or judged is None
        else manifest_models.FactsKey(stamp=stamp, judged=judged),
    )

    assert (entry.move_facts == _STORED_FACTS) is stated
    assert (entry.move_facts is None) is not stated
    assert (entry.move_facts_stamp is not None) is stated
    assert entry.move_facts_judged == judged


_FRAME = {"format": "parquet", "bundle": False, "layout": "frame", "enrichment": "default"}


def test_a_re_served_frame_file_states_the_move_facts_its_link_stores(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rig = _Rig("fetched", monkeypatch, dataset="flow")
    minted = _DATASETS["flow"].mint(rig.client, _FRAME)
    assert minted["move_facts"]["roles"][0]["column"] == "financingProvider"

    def refuse(**_kwargs: Any) -> None:
        raise AssertionError("a linked file is served without a render")

    monkeypatch.setattr(current, "render_and_store", refuse)
    monkeypatch.setattr(render, "render_and_store", refuse)
    served = _DATASETS["flow"].mint(rig.client, _FRAME)

    assert served["move_facts"] == minted["move_facts"]


def test_a_link_whose_facts_were_deferred_is_served_without_a_render(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A render left too little time skips the facts and its link stores no read of them. A
    serve of the linked file states what the link holds and renders nothing, however often."""
    rig = _Rig("fetched", monkeypatch, dataset="flow")
    with monkeypatch.context() as short:
        short.setattr(render, "move_facts_deadline", lambda _deadline, *, subject_id: None)
        skipped = _DATASETS["flow"].mint(rig.client, _FRAME)
    assert "move_facts" not in skipped
    renders: list[object] = []

    def recorded(**kwargs: Any) -> RenderedDefinition:
        renders.append(kwargs["options"])
        return render_and_store(**kwargs)

    monkeypatch.setattr(current, "render_and_store", recorded)
    served = [_DATASETS["flow"].mint(rig.client, _FRAME) for _ in range(2)]

    assert renders == []
    assert ["move_facts" in manifest for manifest in served] == [False, False]
    assert [manifest["artifacts"] for manifest in served] == [skipped["artifacts"]] * 2


def test_a_link_storing_that_its_file_states_no_facts_is_served_without_a_render(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A file that states no facts, as one whose read's roles the enrichment would add, states
    none for good under its index, so a later serve renders nothing to read them again."""
    rig = _Rig("fetched", monkeypatch, dataset="flow")
    with monkeypatch.context() as stating_none:
        stating_none.setattr(move_facts.MoveFactsTap, "_facts", lambda self, deadline: None)
        minted = _DATASETS["flow"].mint(rig.client, _FRAME)
    assert "move_facts" not in minted
    renders: list[object] = []

    def recorded(**kwargs: Any) -> RenderedDefinition:
        renders.append(kwargs["options"])
        return render_and_store(**kwargs)

    # A failed refill serves the linked file, so the renders are counted, not refused.
    monkeypatch.setattr(current, "render_and_store", recorded)
    served = _DATASETS["flow"].mint(rig.client, _FRAME)

    assert "move_facts" not in served
    assert renders == []


def _facts_envelope(
    digest: str, stamp: str, *, judged: str = "judged1", stated: bool = True
) -> dict[str, object]:
    return manifest_models.facts_row(
        artifact_digest=digest,
        key=manifest_models.FactsKey(stamp=stamp, judged=judged),
        facts={"rows": 1} if stated else None,
    )


def _link(
    store: FakeVersionRecordDatasetStore,
    digest: str,
    stamp: str | None,
    *,
    judged: str = "judged1",
    stated: bool = True,
) -> None:
    """Link `digest` with the facts an index of `stamp` read under `judged`, none when not
    `stated`, or with no read of them when `stamp` is `None`."""
    with store.transaction() as tx:
        version_store._insert_artifact(
            tx,
            subject_id="spec_move_facts",
            content_version="cv_aaaaaaaaaaaaaaaa",
            artifact=ArtifactRecord(
                artifact_digest=digest,
                rendering=dict(_FRAME),
                media_type="application/vnd.apache.parquet",
                move_facts=None
                if stamp is None
                else _facts_envelope(digest, stamp, judged=judged, stated=stated),
            ),
            now=datetime.now(UTC),
        )


def _stored_rows(store: FakeVersionRecordDatasetStore) -> list[object]:
    """Every move facts row the version stores, by digest, stamp and judged digest."""
    with store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT move_facts FROM datasets.move_facts ORDER BY artifact_digest, stamp, judged"
        )
    return [row["move_facts"] for row in rows]


def test_two_stamps_of_one_file_each_keep_their_row() -> None:
    """While a graph-index reload rolls out, renders under two code indexes write the facts of
    one link's bytes: each keeps its own row, so neither stamp's serve finds the other's
    facts in place of its own. A render of other bytes adds their row beside them."""
    store = FakeVersionRecordDatasetStore()
    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.artifact_location (artifact_digest, tier, bucket, object_name) "
            "VALUES ('sha256:aaa', 'pinned', 'b', 'o')"
        )
    _link(store, "sha256:aaa", "index+1")
    _link(store, "sha256:aaa", "index+2")
    _link(store, "sha256:aaa", "index+1")
    _link(store, "sha256:bbb", "index+3")

    assert _stored_rows(store) == [
        _facts_envelope("sha256:aaa", "index+1"),
        _facts_envelope("sha256:aaa", "index+2"),
        _facts_envelope("sha256:bbb", "index+3"),
    ]


@pytest.mark.parametrize(
    ("judged", "rows"),
    [
        pytest.param("judged1", 1, id="same_key"),
        pytest.param("judged2", 2, id="version_re_judged"),
    ],
)
def test_a_row_is_final_for_its_key(judged: str, rows: int) -> None:
    """A row is final for its key: a later render of the same bytes under the same key that
    finds the file states none keeps the stored row. A render under a re-judged version's
    digest writes a row of its own beside it."""
    store = FakeVersionRecordDatasetStore()
    _link(store, "sha256:aaa", "index+1")
    _link(store, "sha256:aaa", "index+1", judged=judged, stated=False)

    stored = _stored_rows(store)
    assert len(stored) == rows
    assert stored[0] == _facts_envelope("sha256:aaa", "index+1")
    if rows == 2:
        assert stored[1] == _facts_envelope("sha256:aaa", "index+1", judged=judged, stated=False)


def test_a_render_that_left_its_facts_unread_stores_no_row() -> None:
    """A render that left its facts unread stores no row, whether the link held a row of its
    bytes or not: a replacing link of the same bytes keeps the stored row, and a link of other
    bytes has none."""
    store = FakeVersionRecordDatasetStore()
    _link(store, "sha256:aaa", "index+1")
    _link(store, "sha256:aaa", None)
    kept = _stored_rows(store)
    _link(store, "sha256:bbb", None)

    assert kept == [_facts_envelope("sha256:aaa", "index+1")]
    assert _stored_rows(store) == kept


def _route_code(client: Any, tree: dict[str, Any]) -> str | None:
    response = client.post("/api/datasets/analysis", json={"tree": tree})
    if response.status_code == 200:
        return None
    assert response.status_code == 422, response.text
    return response.json()["code"]


# A member's rows at the door: its StatVar, method, year, value and facet.
type _DoorRow = tuple[str, str, int, float, str]


def _door_rig(rows: Sequence[_DoorRow]) -> Any:
    """A client over the DAC2a family of `summed_roots._rig` whose source serves `rows` for
    its one recipient, each facet's method that of its rows."""
    body = groupby_collapse._CSV_HEADER + "".join(
        f"dataflow,DC:DF_OBS(1.0.0),I,{member},{groupby_collapse._RECIPIENT},USD,{method},"
        f"NotApplicable,OECD_DAC2A,{year},{value},,{facet}\r\n"
        for member, method, year, value, facet in rows
    )
    years: dict[tuple[str, str], list[int]] = {}
    methods: dict[str, str] = {}
    for member, method, year, _value, facet in rows:
        years.setdefault((member, facet), []).append(year)
        methods[facet] = method
    coverage = FakeCoverageService(
        build_coverage_index(
            [
                (member, facet, ABSENT_ENTITY, groupby_collapse._RECIPIENT, sorted(held))
                for (member, facet), held in years.items()
            ],
            role_names={
                member: RoleNames(donor=None, recipient="recipient") for member, _ in years
            },
            facet_metadata={
                facet: FacetMetadata(
                    provenance_id="OECD_DAC2A", measurement_method=method, unit="USD"
                )
                for facet, method in methods.items()
            },
        )
    )
    store = FakeVersionRecordDatasetStore()
    return summed_roots._client(
        graph=groupby_collapse._graph(),
        sdmx_transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                text=body,
                headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
            )
        ),
        version_store=store,
        head_writer=_FakeHeadStore(),
        code_index=summed_roots._hierarchical_code_index(),
        coverage=coverage,
        recipe_store=LiveRecipeStore(store=store),
        version_lister=LiveVersionLister(store=store),
    )


_A_MEMBER, _B_MEMBER = groupby_collapse._MEMBER_A, groupby_collapse._MEMBER_B
_GRANT = groupby_collapse._MEASUREMENT_METHOD

# B reports 2020 alone, so the summed read misses it in 2021 and refuses `missing_members`.
_MISSING_MEMBER: tuple[_DoorRow, ...] = (
    (_A_MEMBER, _GRANT, 2020, 1000.0, "facet1"),
    (_A_MEMBER, _GRANT, 2021, 1100.0, "facet1"),
    (_B_MEMBER, _GRANT, 2020, 500.0, "facet1"),
)


def _door_mint(rows: Sequence[_DoorRow] | None) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """The client, the facts the mint door states for the family's frame file with the
    default enrichment, and the root naming its version. `rows` replaces the source's rows."""
    client = summed_roots._rig()[0] if rows is None else _door_rig(rows)
    spec_id, sidecar = groupby_collapse._spec_id_and_sidecar()
    minted = groupby_collapse._mint(
        client, spec_id=spec_id, sidecar=sidecar, options={**_FRAME, "enrichment": "default"}
    )
    return (
        client,
        minted["move_facts"],
        {"spec_id": spec_id, "content_version": minted["content_version"]},
    )


def test_a_summed_read_missing_a_member_states_its_refusal_and_the_file_s_own_facts() -> None:
    """A member missing from one cell of a dataset that does not read absence as zero makes
    the summed read refuse `missing_members` as it folds. The facts state that refusal and
    describe the file's own frame of two StatVars, which a root then reads."""
    _client, facts, _root = _door_mint(_MISSING_MEMBER)

    assert facts["summed_read"] == {"refusal": "missing_members", "stat_vars": 2}
    assert (facts["rows"], facts["stat_vars"]) == (3, 2)


@pytest.mark.parametrize(
    ("rows", "summed_read", "unsummed"),
    [
        pytest.param(None, {"refusal": None, "stat_vars": 2}, False, id="sums"),
        pytest.param(
            _MISSING_MEMBER,
            {"refusal": "missing_members", "stat_vars": 2},
            True,
            id="missing-member",
        ),
    ],
)
def test_a_family_root_states_the_codes_the_route_gives_over_its_summed_read(
    monkeypatch: pytest.MonkeyPatch,
    rows: Sequence[_DoorRow] | None,
    summed_read: dict[str, object],
    unsummed: bool,
) -> None:
    """A root of two StatVars that names no groupby is read summed by the analysis route, and
    unsummed when that read refuses. Read unsummed every call refuses `stat_var_unresolved`.
    The facts state the codes the route gives over the read it makes.

    A step over a `stat_var_<axis>` column names that axis, so the route sums by it as well
    (`analysis_roots.implied_groupby`), while the facts state the read by `time_period` alone.
    Those shapes are compared only where that read sums.

    The version states that it serves no partial year, so its last year is complete and the
    facts state a rank and a growth ending there. The render and the read of the version both
    take that judgement, so the read finds the facts under the judged digest the render
    stored them under."""
    for module in (current, move_facts):
        monkeypatch.setattr(
            module, "served_partial_years", lambda _coverage, *, incomplete_after: frozenset()
        )
    client, facts, root = _door_mint(rows)
    trees = {"sum_all": summed_roots._aggregate(root, group_by=["time_period"])}
    stated = {"sum_all": facts["sum_all"]}
    for role in facts["roles"]:
        column = role["column"]
        if unsummed and column.startswith("stat_var_"):
            continue
        trees[f"sum_over:{column}"] = summed_roots._aggregate(
            root, group_by=[column, "time_period"]
        )
        stated[f"sum_over:{column}"] = role["sum_over"]
    for at, call in enumerate(facts["calls"]):
        if unsummed and any(column.startswith("stat_var_") for column in _call_roles(call)):
            continue
        trees[f"{call['verb']}:{at}"] = _stated_tree(root, call)
        stated[f"{call['verb']}:{at}"] = call["code"]

    assert facts["summed_read"] == summed_read
    assert facts["periods"]["complete_through"] == facts["periods"]["last"]
    assert any(name.startswith("rank:") for name in stated)
    assert {name: _route_code(client, tree) for name, tree in trees.items()} == stated
    assert ("stat_var_unresolved" in stated.values()) is unsummed


# dfo-ai's default mint: a frame-layout file naming no columns and no enrichment.
_DEFAULT_MINT = {"format": "parquet", "bundle": False, "layout": "frame"}


def _flow_client() -> Any:
    """A client over the flow dataset of `test_exports`: two providers' flows to Kenya, each
    role a typed one, whose default enrichment adds its type and party cells."""
    store = FakeVersionRecordDatasetStore()
    return summed_roots._client(
        graph=test_exports._graph(),
        sdmx_transport=test_exports._sdmx_transport(),
        version_store=store,
        head_writer=_FakeHeadStore(),
        code_index=test_exports._code_index(),
        coverage=test_exports._coverage_service(),
        recipe_store=LiveRecipeStore(store=store),
        version_lister=LiveVersionLister(store=store),
    )


def _call_roles(call: dict[str, Any]) -> list[str]:
    """The role columns a stated call names."""
    arguments = call["arguments"]
    return [*arguments.get("rank_by", ()), *arguments.get("entity_by", ())]


def _stated_tree(root: dict[str, Any], call: dict[str, Any]) -> dict[str, Any]:
    """The analysis route's step of the stated `call` over `root`, sent with exactly its
    arguments."""
    return {"verb": call["verb"], "arguments": call["arguments"], "inputs": {"data": root}}


def _route_codes(client: Any, root: dict[str, Any], facts: dict[str, Any]) -> dict[str, Any]:
    """The code the analysis route gives each shape the facts state, over `root`."""
    trees = {"sum_all": summed_roots._aggregate(root, group_by=["time_period"])}
    for role in facts["roles"]:
        column = role["column"]
        trees[f"sum_over:{column}"] = summed_roots._aggregate(
            root, group_by=[column, "time_period"]
        )
    for at, call in enumerate(facts["calls"]):
        trees[f"{call['verb']}:{at}"] = _stated_tree(root, call)
    return {name: _route_code(client, tree) for name, tree in trees.items()}


def _stated_codes(facts: dict[str, Any]) -> dict[str, Any]:
    stated = {"sum_all": facts["sum_all"]}
    for role in facts["roles"]:
        stated[f"sum_over:{role['column']}"] = role["sum_over"]
    for at, call in enumerate(facts["calls"]):
        stated[f"{call['verb']}:{at}"] = call["code"]
    return stated


@pytest.mark.parametrize(
    ("columns", "stated"),
    [
        pytest.param({"columns": ["financingRecipient_type"]}, True, id="part-read-from-graph"),
        pytest.param({}, False, id="no-columns"),
        pytest.param(
            {"columns": ["financingRecipient_party_kind"]}, False, id="qualified-party-kind"
        ),
    ],
)
def test_a_file_of_the_default_mint_states_the_facts_of_its_default_enrichment(
    columns: dict[str, Any], stated: bool
) -> None:
    """A root that leaves its columns to the default reads the file of the default
    enrichment of its roles, which states the codes the analysis route gives over the root.
    A file minted with part of that enrichment states the same facts, the rest read for its
    cells, when its render read a name; one whose render read none, with no columns or with
    only party fields, which the code index fills, states none, so its mint reads no graph."""
    client = _flow_client()
    mint = _DATASETS["flow"].mint
    part = mint(client, {**_DEFAULT_MINT, **columns})
    enriched = mint(client, {**_DEFAULT_MINT, "enrichment": "default"})
    root = {"spec_id": part["definition"]["spec_id"], "content_version": part["content_version"]}

    facts = enriched["move_facts"]
    assert [role["column"] for role in facts["roles"]] == [
        "financingProvider",
        "financingRecipient",
    ]
    assert _route_codes(client, root, facts) == _stated_codes(facts)
    assert part.get("move_facts") == (facts if stated else None)


@pytest.mark.parametrize(
    ("failed", "read"),
    [
        pytest.param(False, True, id="read"),
        pytest.param(True, True, id="failed"),
        pytest.param(False, False, id="no_name_read"),
    ],
)
def test_cells_whose_default_enrichment_cannot_be_read_have_no_root_view(
    failed: bool, read: bool
) -> None:
    """The cells of a typed role take its type from the graph. After a read of the render
    fails none is read, and the cells describe no frame a root reads. A render that read no
    name reads none for them either, so its facts make no graph read."""
    cells = pa.table(
        {
            "stat_var": ["dcid:SV_A"],
            "observationAbout": ["country/KEN"],
            "time_period": ["2021"],
        }
    )
    reads = render._RenderReads(
        enrichment=EnrichmentLookup(
            cast(GraphReader, FakeMintGraphReader(arcs={"country/KEN": {"typeOf": ("Country",)}}))
        ),
        parties={},
        known={},
        deadline=None,
        failed=failed,
        read=read,
    )

    def enrich() -> pa.Table | None:
        return render.with_root_enrichment(
            cells,
            roles=("observationAbout",),
            entity_columns=("observationAbout",),
            reads=reads,
            code_index=None,
            deadline=time.monotonic() + 60.0,
        )

    if not read:
        with pytest.raises(move_facts.RootViewUnread):
            enrich()
        return
    enriched = enrich()
    if failed:
        assert enriched is None
    else:
        assert enriched is not None
        assert enriched.column("observationAbout_type").to_pylist() == ["Country"]


def test_cells_lacking_only_party_fields_read_them_after_a_failed_graph_read() -> None:
    """Party fields come from the code index, not the graph, so cells holding their role's
    type read the party fields they lack though an earlier graph read of the render failed."""
    cells = pa.table(
        {
            "stat_var": ["dcid:SV_A"],
            "financingProvider": ["country/FRA"],
            "financingProvider_type": ["Country"],
            "time_period": ["2021"],
        }
    )
    reads = render._RenderReads(
        enrichment=EnrichmentLookup(cast(GraphReader, FakeMintGraphReader())),
        parties={},
        known={},
        deadline=None,
        failed=True,
    )

    enriched = render.with_root_enrichment(
        cells,
        roles=("financingProvider",),
        entity_columns=("financingProvider",),
        reads=reads,
        code_index=None,
        deadline=time.monotonic() + 60.0,
    )

    assert enriched is not None
    assert {"party_kind", "party_class", "party_whole"} <= {
        name.removeprefix("financingProvider_") for name in enriched.column_names
    }


class _FailingTypeGraph(FakeMintGraphReader):
    """A graph whose batched arc read moves `clock` by `read_s` and then fails."""

    def __init__(self, clock: list[float], read_s: float) -> None:
        super().__init__()
        self._clock = clock
        self._read_s = read_s

    def node_arcs_many(self, dcids, *, properties, individual_probe_budget=None, deadline=None):
        self._clock[0] += self._read_s
        raise GraphDeadlineExceededError("graph read past its deadline")


@pytest.mark.parametrize(("read_s", "timed_out"), [(0.1, False), (1.0, True)])
def test_a_type_read_that_runs_out_of_time_raises_a_timeout(
    monkeypatch: pytest.MonkeyPatch, read_s: float, timed_out: bool
) -> None:
    """A type read that fails before the facts' deadline reads as a failed read, `None`. One
    that ends past it, the deadline having passed while it read, raises `TimeoutError`, which
    the facts log as skipped."""
    clock = [1_000.0]
    monkeypatch.setattr(render, "_monotonic", lambda: clock[0])
    cells = pa.table(
        {"stat_var": ["dcid:SV_A"], "observationAbout": ["country/KEN"], "time_period": ["2021"]}
    )
    reads = render._RenderReads(
        enrichment=EnrichmentLookup(cast(GraphReader, _FailingTypeGraph(clock, read_s))),
        parties={},
        known={},
        deadline=None,
        read=True,
    )

    def enrich() -> pa.Table | None:
        return render.with_root_enrichment(
            cells,
            roles=("observationAbout",),
            entity_columns=("observationAbout",),
            reads=reads,
            code_index=None,
            deadline=clock[0] + 0.5,
        )

    if timed_out:
        with pytest.raises(TimeoutError):
            enrich()
    else:
        assert enrich() is None


def test_a_file_naming_columns_outside_the_default_enrichment_states_no_move_facts() -> None:
    """A file whose columns name more than the default enrichment holds a frame no root that
    leaves its columns to the default reads, since every column outside the grammar's reads
    as a role."""
    minted = _DATASETS["flow"].mint(
        _flow_client(), {**_DEFAULT_MINT, "columns": ["financingProvider_label"]}
    )

    assert "move_facts" not in minted


# A pinned StatVar off the code index, as the World Bank serves one: Kenya's gross national
# income in US dollars, and that income per person.
_KENYA = "country/KEN"
_GNI = "GrossNationalIncome_Nominal_Fixture"
_GNI_PER_HEAD = "GrossNationalIncome_Nominal_PerCapita_Fixture"
_POPULATION = "Count_Person_Fixture"


def _off_index_stores(
    stat_var: str, denominator: str | None, *, measured_property: str | None = "grossNationalIncome"
) -> dict[str, Any]:
    arcs: dict[str, tuple[str, ...]] = {
        "typeOf": ("StatisticalVariable",),
        "populationType": ("EconomicActivity",),
        "statType": ("measuredValue",),
    }
    if measured_property is not None:
        arcs["measuredProperty"] = (measured_property,)
    if denominator is not None:
        arcs["measurementDenominator"] = (denominator,)
    graph = FakeMintGraphReader(
        arcs={stat_var: arcs, _KENYA: {"typeOf": ("Country",)}},
        facets={
            (stat_var, _KENYA): [
                Facet(
                    facet_id="facet1",
                    provenance_id="WorldBank",
                    measurement_method="dc-aggregate",
                    unit="USD",
                    obs_count=2,
                    earliest_date="2015",
                    latest_date="2016",
                )
            ]
        },
        labels={"WorldBank": "World Bank", _KENYA: "Kenya"},
    )
    body = (
        "STRUCTURE,STRUCTURE_ID,ACTION,variableMeasured,observationAbout,unit,"
        "measurementMethod,observationPeriod,provenance,TIME_PERIOD,OBS_VALUE,scalingFactor,"
        "facetId\r\n"
    ) + "".join(
        f"dataflow,DC:DF_OBS(1.0.0),I,dcid:{stat_var},{_KENYA},USD,dc-aggregate,"
        f"NotApplicable,WorldBank,{year},{value},,facet1\r\n"
        for year, value in (("2015", "1.0e10"), ("2016", "1.1e10"))
    )
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200, text=body, headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"}
        )
    )
    return {
        "graph": cast(GraphReader, graph),
        "sdmx": SdmxClient(base_url=test_exports._BASE_URL, transport=transport),
    }


def _off_index_mint(stat_var: str, *, first: dict[str, Any], served: list[dict[str, Any]]) -> Any:
    """The mint of `stat_var`, which reads `first` when called with no options, as the rig's
    own first mint is, and records every response in `served`."""

    def mint(client: Any, options: dict[str, Any] | None = None) -> dict[str, Any]:
        resp = client.post(
            "/api/datasets",
            json={
                "schema_version": 1,
                "input": {
                    "kind": "statvar_set",
                    "statvars": [f"dcid:{stat_var}"],
                    "scope": {
                        "entities": {"observationAbout": [_KENYA]},
                        "facets": {
                            "provenance": {"ref": "WorldBank"},
                            "measurementMethod": {"ref": "dc-aggregate"},
                            "unit": {"ref": "USD"},
                        },
                    },
                },
                "options": first if options is None else options,
            },
        )
        assert resp.status_code == 200, resp.text
        served.append(resp.json())
        return resp.json()

    return mint


def _rendered_by(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The modules whose `render_and_store` renders, in call order."""
    calls: list[str] = []
    for module in (current,):
        original = module.render_and_store

        def spy(*args: Any, _name: str = module.__name__, _render: Any = original, **kw: Any):
            calls.append(_name)
            return _render(*args, **kw)

        monkeypatch.setattr(module, "render_and_store", spy)
    return calls


@pytest.mark.parametrize(
    ("stat_var", "measured_property", "denominator", "additive", "count"),
    [
        pytest.param(_GNI, "grossNationalIncome", None, True, False, id="amount"),
        pytest.param(
            _GNI_PER_HEAD, "grossNationalIncome", "Count_Person", False, False, id="per_head"
        ),
        pytest.param(_POPULATION, "count", None, True, True, id="count"),
    ],
)
@pytest.mark.parametrize(
    ("first", "renderer"),
    [
        # The mint renders the frame file from the frame it stored.
        pytest.param(_FRAME, "datasets_api.current", id="mint"),
        # The mint renders a CSV, so the frame file renders later from the stored version.
        pytest.param(test_exports._BARE_FILE, "datasets_api.current", id="head_hit"),
    ],
)
def test_a_pinned_stat_var_off_the_index_states_whether_its_values_add(
    monkeypatch: pytest.MonkeyPatch,
    stat_var: str,
    measured_property: str,
    denominator: str | None,
    additive: bool,
    count: bool,
    first: dict[str, Any],
    renderer: str,
) -> None:
    """The graph read of the pinned shape states its arcs in the trace, so a render at the
    mint and one from the stored version both read them: whether its values add and whether
    they are counts."""
    served: list[dict[str, Any]] = []
    monkeypatch.setitem(
        _DATASETS,
        stat_var,
        _Dataset(
            stores=lambda: _off_index_stores(
                stat_var, denominator, measured_property=measured_property
            ),
            mint=_off_index_mint(stat_var, first=first, served=served),
        ),
    )
    rendered_by = _rendered_by(monkeypatch)
    rig = _Rig("fetched", monkeypatch, dataset=stat_var)
    if first is not _FRAME:
        _DATASETS[stat_var].mint(rig.client, _FRAME)
    [resolved] = served[-1]["trace"]["resolved_stat_vars"]

    assert rendered_by[-1] == renderer
    assert (
        resolved["measured_property"],
        resolved["stat_type"],
        resolved["measurement_denominator"],
    ) == (measured_property, "measuredValue", denominator)
    assert served[-1]["move_facts"]["additive_across_entities"] is additive
    assert served[-1]["move_facts"]["measure_is_count"] is count


@dataclasses.dataclass
class _DeferredVersion:
    """A pinned off-index version whose render deferred its facts, and the refill of its
    frame file: `arc_reads` records each graph read of the `StatVar` arcs, with whether the
    read held a ledger reservation, `renders` each render's graph reads by method, and
    `request` serves the frame file again."""

    deps: Any
    spec_id: str
    content_version: str
    link: Any
    served: list[dict[str, Any]]
    graph: Any
    arc_reads: list[tuple[tuple[str, ...], bool]]
    renders: list[list[str]]
    request: Callable[[], Any]

    def refill(self) -> move_facts_refill.RefillOutcome:
        return move_facts_refill.refill_move_facts(
            subject_id=self.spec_id,
            content_version=self.content_version,
            target=move_facts_refill.RefillTarget(
                rendering_key=self.link.rendering_key,
                artifact_digest=self.link.artifact_digest,
                stamp=self.deps.facts_stamp,
            ),
            deps=self.deps,
        )

    def rows(self) -> list[dict[str, Any]]:
        [linked] = [
            location
            for location in self.deps.snapshot_reader.read_artifact_locations(
                self.spec_id, self.content_version
            )
            if location.artifact_digest == self.link.artifact_digest
        ]
        return [row for row in linked.move_facts if row["stamp"] == self.deps.facts_stamp]


# Trace entries of a mint before entries stated `measured_property`, and of one before they
# stated `stat_type`, which a dropped unresolved denominator leaves stating none.
_BEFORE_MEASURED_PROPERTY = ("measured_property", "denominator_unresolved")
_BEFORE_STAT_TYPE = (*_BEFORE_MEASURED_PROPERTY, "stat_type", "measurement_denominator")


def _deferred_version(
    monkeypatch: pytest.MonkeyPatch,
    *,
    left_out: Sequence[str],
    first: dict[str, Any],
    denominator: str | None = None,
    measured_property: str | None = "count",
) -> _DeferredVersion:
    """Mint a pinned `Count_Person`-like version off the index whose trace entries leave out
    `left_out`, first as `first` asks and then as its frame file, and return it once the
    frame file's render has deferred its facts."""
    trace_entry = ResolvedStatVar.as_trace_entry

    def old_entry(self: Any) -> dict[str, object]:
        entry = trace_entry(self)
        for key in left_out:
            entry.pop(key, None)
        return entry

    monkeypatch.setattr(ResolvedStatVar, "as_trace_entry", old_entry)
    stores = _off_index_stores(_POPULATION, denominator, measured_property=measured_property)
    graph = cast(Any, stores["graph"])
    arc_reads: list[tuple[tuple[str, ...], bool]] = []
    arcs_many = graph.node_arcs_many

    renders: list[list[str]] = []
    rendering: list[bool] = [False]

    def watched(dcids: Any, *, properties: Any, **kwargs: Any) -> Any:
        if rendering[0]:
            renders[-1].append("node_arcs_many")
        if "measuredProperty" in properties:
            arc_reads.append((tuple(dcids), ledger.holding()))
        return arcs_many(dcids, properties=properties, **kwargs)

    arc_values = graph.node_arc_values

    def watched_values(dcid: Any, **kwargs: Any) -> Any:
        if rendering[0]:
            renders[-1].append("node_arc_values")
        return arc_values(dcid, **kwargs)

    render_and_store = current.render_and_store

    def render(*args: Any, **kwargs: Any) -> Any:
        renders.append([])
        rendering[0] = True
        try:
            return render_and_store(*args, **kwargs)
        finally:
            rendering[0] = False

    monkeypatch.setattr(graph, "node_arcs_many", watched)
    monkeypatch.setattr(graph, "node_arc_values", watched_values)
    monkeypatch.setattr(current, "render_and_store", render)
    served: list[dict[str, Any]] = []
    monkeypatch.setitem(
        _DATASETS,
        _POPULATION,
        _Dataset(
            stores=lambda: stores, mint=_off_index_mint(_POPULATION, first=first, served=served)
        ),
    )
    captured: list[Any] = []
    to_definition_deps = mint_deps.MintDeps.to_definition_deps

    def capture(self: Any) -> Any:
        captured.append(to_definition_deps(self))
        return captured[-1]

    monkeypatch.setattr(mint_deps.MintDeps, "to_definition_deps", capture)
    rig = _Rig("fetched", monkeypatch, dataset=_POPULATION)
    # The frame file renders at the mint, or later from the stored version of a CSV-first
    # mint; the last request serves the stored version and its link.
    _DATASETS[_POPULATION].mint(rig.client, _FRAME)
    _DATASETS[_POPULATION].mint(rig.client, _FRAME)
    deps = dataclasses.replace(captured[-1], deadline=None)
    spec_id = served[-1]["definition"]["spec_id"]
    content_version = served[-1]["content_version"]
    [link] = [
        location
        for location in deps.snapshot_reader.read_artifact_locations(spec_id, content_version)
        if location.rendering.get("layout") == "frame"
    ]
    return _DeferredVersion(
        deps=deps,
        spec_id=spec_id,
        content_version=content_version,
        link=link,
        served=served,
        graph=graph,
        arc_reads=arc_reads,
        renders=renders,
        request=lambda: _DATASETS[_POPULATION].mint(rig.client, _FRAME),
    )


@pytest.mark.parametrize(
    ("left_out", "first", "denominator", "measured_property", "count"),
    [
        pytest.param(_BEFORE_MEASURED_PROPERTY, _FRAME, None, "count", True, id="no_property"),
        pytest.param(_BEFORE_STAT_TYPE, _FRAME, None, "count", True, id="no_stat_type"),
        pytest.param(
            _BEFORE_MEASURED_PROPERTY,
            test_exports._BARE_FILE,
            None,
            "count",
            True,
            id="csv_first",
        ),
        pytest.param(
            _BEFORE_MEASURED_PROPERTY,
            _FRAME,
            UNRESOLVED_NODE,
            "count",
            False,
            id="unresolved_denominator",
        ),
        # The graph states no `measuredProperty`, so no read classifies it.
        pytest.param((), _FRAME, None, None, None, id="unclassified"),
    ],
)
def test_a_count_version_its_trace_leaves_unclassified_gains_its_count_fact_off_the_request(
    monkeypatch: pytest.MonkeyPatch,
    left_out: Sequence[str],
    first: dict[str, Any],
    denominator: str | None,
    measured_property: str | None,
    count: bool | None,
) -> None:
    """A pinned `Count_Person`-like version off the index whose trace leaves its count fact
    unknown, as one minted before entries stated `measured_property` or `stat_type`, defers
    the facts of its frame file's render, at the mint or at a later render of a CSV-first
    version, and stores no row, so the refill is due under the serving stamp. The refill reads
    the arcs in one batch, holding no reservation, and stores the facts once, with the graph's
    denominator, unresolved included, and with the count unknown where the graph states no
    `measuredProperty`."""
    version = _deferred_version(
        monkeypatch,
        left_out=left_out,
        first=first,
        denominator=denominator,
        measured_property=measured_property,
    )

    assert "move_facts" not in version.served[-1]
    assert version.rows() == []
    assert version.arc_reads == []
    # The render that deferred read no graph: whether to defer reads the trace and the index.
    assert version.renders[-1] == []

    assert version.refill() is move_facts_refill.RefillOutcome.STORED
    assert version.arc_reads == [((_POPULATION,), False)]
    [row] = version.rows()
    assert row["facts"].get("measure_is_count") is count
    # The row is final for its key: no later refill reads the graph again, and a later
    # request serves the link with its row, rendering nothing and queueing nothing.
    assert version.refill() is move_facts_refill.RefillOutcome.NOTHING
    renders = len(version.renders)
    version.request()
    assert len(version.renders) == renders
    [frame_file] = [
        artifact
        for artifact in version.served[-1]["artifacts"]
        if artifact["artifact_digest"] == version.link.artifact_digest
    ]
    assert not move_facts_refill.refill_due(manifest_models.ArtifactEntryModel(**frame_file))
    assert len(version.arc_reads) == 1


def _failing_arc_reads(version: _DeferredVersion, error: Callable[[], Exception]) -> Any:
    """A `node_arcs_many` of `version`'s graph whose read of the `StatVar` arcs raises
    `error()`, and the graph's own read it replaced."""
    arcs_many = version.graph.node_arcs_many

    def failing(dcids: Any, *, properties: Any, **kwargs: Any) -> Any:
        if "measuredProperty" in properties:
            raise error()
        return arcs_many(dcids, properties=properties, **kwargs)

    return failing, arcs_many


def _read_error_from(cause: Exception) -> GraphReadError:
    """The read error the graph client raises from `cause`."""
    try:
        raise GraphReadError("graph read failed") from cause
    except GraphReadError as error:
        return error


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(
            lambda: GraphDeadlineExceededError("graph read past its deadline"), id="deadline"
        ),
        pytest.param(lambda: GraphReadError("graph transport error"), id="transport"),
        pytest.param(lambda: GraphReadError("HTTP 503", upstream_status=503), id="http_5xx"),
        pytest.param(lambda: GraphReadError("HTTP 403", upstream_status=403), id="http_4xx"),
    ],
)
def test_a_failed_arc_read_leaves_the_facts_unread_for_a_later_refill(
    monkeypatch: pytest.MonkeyPatch, error: Callable[[], Exception]
) -> None:
    """A refill whose batched arc read fails for a reason a later delivery may not meet stores
    no row, since a row with the count unknown would be final for its key, so Cloud Tasks'
    next delivery reads the arcs and stores the facts with the count."""
    version = _deferred_version(monkeypatch, left_out=_BEFORE_MEASURED_PROPERTY, first=_FRAME)
    graph = version.graph
    failing, arcs_many = _failing_arc_reads(version, error)

    monkeypatch.setattr(graph, "node_arcs_many", failing)
    with pytest.raises(move_facts_refill.FactsNamesUnread):
        version.refill()
    assert version.rows() == []

    monkeypatch.setattr(graph, "node_arcs_many", arcs_many)
    assert version.refill() is move_facts_refill.RefillOutcome.STORED
    [row] = version.rows()
    assert row["facts"]["measure_is_count"] is True


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(
            lambda: GraphCapExceededError("past the cap", cap_kind="bytes", cap=10, observed=11),
            id="byte_cap",
        ),
        pytest.param(
            lambda: GraphReadError("graph returned a non-JSON body", upstream_status=200),
            id="malformed_reply",
        ),
        pytest.param(
            lambda: _read_error_from(GraphOmittedDcidsError("omitted again", dcids=[_POPULATION])),
            id="omitted_dcids",
        ),
        pytest.param(
            lambda: _read_error_from(
                GraphNotAdvancingError("stuck", dcid=_POPULATION, property="measuredProperty")
            ),
            id="not_advancing",
        ),
    ],
)
def test_an_arc_read_that_fails_on_every_delivery_stores_the_facts_with_the_count_unknown(
    monkeypatch: pytest.MonkeyPatch, error: Callable[[], Exception]
) -> None:
    """A refill whose batched arc read fails the same way on every delivery stores the facts
    with the count unknown, as the render used to, so the file gains its other facts. The row
    is final for its key: a later refill finds it and reads nothing."""
    version = _deferred_version(monkeypatch, left_out=_BEFORE_MEASURED_PROPERTY, first=_FRAME)
    failing, _arcs_many = _failing_arc_reads(version, error)
    monkeypatch.setattr(version.graph, "node_arcs_many", failing)

    assert version.refill() is move_facts_refill.RefillOutcome.STORED
    [row] = version.rows()
    assert row["facts"] is not None
    assert row["facts"].get("measure_is_count") is None
    assert row["facts"]["additive_across_entities"] is True
    assert version.refill() is move_facts_refill.RefillOutcome.NOTHING
