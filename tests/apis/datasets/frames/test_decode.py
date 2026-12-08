"""Tests for `build_decode_plan` use a synthetic `CodeIndex` to pin declared and absent
readings, including the distinction between bare index dcids and prefixed frame refs.
"""

from __future__ import annotations

import random
from typing import cast

import pyarrow as pa
import pytest
from dfo_frame_grammar import Frame

from dfo_apis.datasets.frames.decode import build_decode_plan
from dfo_apis.datasets.render.reshape import _enrichment_refs
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import (
    AbsentReading,
    CodeRow,
    CodeSystemDeclaration,
    IndexStamp,
    StatVarRow,
)
from dfo_data_tools.materialise.output.reshape import Table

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
_FUTURE_A = CodeRow(
    dcid="dcid:FutureCodeA",
    code_system="futureCodeSystem",
    code="A",
    label="Future Value A",
    synonyms=(),
    parent=None,
)

_DECLARATIONS = (
    CodeSystemDeclaration(
        code_system="crsPurpose",
        hierarchical=True,
        disjoint_from_children=True,
        summable=False,
        absent_reading="not_declared",
        plain_name="sector",
    ),
    # A different reading proves the value comes from the declaration. The cast bypasses
    # the closed production literal for this fixture only.
    CodeSystemDeclaration(
        code_system="futureCodeSystem",
        hierarchical=False,
        disjoint_from_children=False,
        summable=False,
        absent_reading=cast(AbsentReading, "unmeasured"),
        plain_name="axis",
    ),
)


def _index(*, statvars: tuple[StatVarRow, ...]) -> CodeIndex:
    return CodeIndex(
        stamp=_STAMP,
        declarations=_DECLARATIONS,
        codes=(_PURPOSE_HEALTH, _FUTURE_A),
        statvars=statvars,
    )


def _statvar(dcid: str, *, constraint_properties: dict[str, str]) -> StatVarRow:
    return StatVarRow(
        dcid=dcid,
        population_type="Amount",
        measured_property="amount",
        stat_type=None,
        measurement_qualifier=None,
        measurement_denominator=None,
        observation_properties=("financingProvider", "financingRecipient"),
        constraint_properties=constraint_properties,
    )


_TABLE_COLUMNS = ("stat_var", "financingProvider", "financingRecipient", "time_period", "value")


def _table(rows: tuple[tuple[object, ...], ...]) -> Table:
    return Table(columns=_TABLE_COLUMNS, rows=rows)


def test_no_stat_var_column_at_all_returns_none():
    table = Table(columns=("entity", "value"), rows=(("country/KEN", 1.0),))
    index = _index(statvars=())

    assert build_decode_plan(table, index=index) is None


def test_a_frame_whose_statvars_declare_no_known_code_system_decodes_nothing():
    table = _table((("dcid:SV_unknown", "p1", "r1", "2020", 1.0),))
    index = _index(statvars=())  # The index has no row for this StatVar.

    assert build_decode_plan(table, index=index) is None


def test_happy_path_resolves_the_code_dcid_for_a_declared_code():
    table = _table((("dcid:SV_A", "p1", "r1", "2020", 1.0),))
    index = _index(
        statvars=(_statvar("SV_A", constraint_properties={"crsPurpose": _PURPOSE_HEALTH.dcid}),)
    )

    plan = build_decode_plan(table, index=index)

    assert plan is not None
    assert plan.requests == (("stat_var", "crsPurpose"),)
    assert plan.lookup == {"dcid:SV_A": {"crsPurpose": _PURPOSE_HEALTH.dcid}}


def test_a_property_not_declared_on_the_row_reads_as_the_declaration_own_absent_reading():
    # The sibling declares `crsPurpose`. This row reads its declared absence value.
    table_two_rows = _table(
        (
            ("dcid:SV_A", "p1", "r1", "2020", 1.0),
            ("dcid:SV_B", "p1", "r2", "2021", 2.0),
        )
    )
    index_two = _index(
        statvars=(
            _statvar("SV_A", constraint_properties={}),
            _statvar("SV_B", constraint_properties={"crsPurpose": _PURPOSE_HEALTH.dcid}),
        )
    )

    plan = build_decode_plan(table_two_rows, index=index_two)

    assert plan is not None
    assert plan.requests == (("stat_var", "crsPurpose"),)
    assert plan.lookup["dcid:SV_A"] == {"crsPurpose": "not_declared"}
    assert plan.lookup["dcid:SV_B"] == {"crsPurpose": _PURPOSE_HEALTH.dcid}


def test_the_absent_reading_value_placed_in_the_cell_is_read_generically_not_hardcoded():
    # This declaration uses "unmeasured", so a hard-coded CRS sentinel fails.
    table_two_rows = _table(
        (
            ("dcid:SV_A", "p1", "r1", "2020", 1.0),
            ("dcid:SV_B", "p1", "r2", "2021", 2.0),
        )
    )
    index = _index(
        statvars=(
            _statvar("SV_A", constraint_properties={}),
            _statvar("SV_B", constraint_properties={"futureCodeSystem": _FUTURE_A.dcid}),
        )
    )

    plan = build_decode_plan(table_two_rows, index=index)

    assert plan is not None
    assert plan.lookup["dcid:SV_A"] == {"futureCodeSystem": "unmeasured"}
    assert plan.lookup["dcid:SV_B"] == {"futureCodeSystem": _FUTURE_A.dcid}


def test_a_declared_value_the_index_carries_no_code_row_for_is_a_genuine_miss():
    # The declared code has no `CodeRow`. Omit it so decode handles the miss.
    table = _table((("dcid:SV_A", "p1", "r1", "2020", 1.0),))
    index = _index(
        statvars=(_statvar("SV_A", constraint_properties={"crsPurpose": "dcid:NoSuchCodeRow"}),)
    )

    plan = build_decode_plan(table, index=index)

    assert plan is not None
    assert plan.lookup["dcid:SV_A"] == {}


def test_a_constraint_property_the_index_does_not_declare_is_never_requested():
    # Without a matching `CodeSystemDeclaration`, `crsMysteryAxis` has no code system to decode.
    table = _table((("dcid:SV_A", "p1", "r1", "2020", 1.0),))
    index = _index(
        statvars=(_statvar("SV_A", constraint_properties={"crsMysteryAxis": "dcid:Whatever"}),)
    )

    assert build_decode_plan(table, index=index) is None


def test_a_statvar_absent_from_the_index_entirely_is_a_genuine_miss_for_every_request():
    table = _table(
        (
            ("dcid:SV_known", "p1", "r1", "2020", 1.0),
            ("dcid:SV_ghost", "p1", "r2", "2021", 2.0),
        )
    )
    index = _index(
        statvars=(_statvar("SV_known", constraint_properties={"crsPurpose": _PURPOSE_HEALTH.dcid}),)
    )

    plan = build_decode_plan(table, index=index)

    assert plan is not None
    assert plan.lookup["dcid:SV_known"] == {"crsPurpose": _PURPOSE_HEALTH.dcid}
    assert plan.lookup["dcid:SV_ghost"] == {}


def test_extra_refs_decode_a_zero_row_member_absent_from_the_table():
    # The groupby population includes this resolved StatVar with zero rows.
    table = _table((("dcid:SV_A", "p1", "r1", "2020", 1.0),))
    index = _index(
        statvars=(
            _statvar("SV_A", constraint_properties={"crsPurpose": _PURPOSE_HEALTH.dcid}),
            _statvar("SV_zero", constraint_properties={"crsPurpose": _PURPOSE_HEALTH.dcid}),
        )
    )

    plan = build_decode_plan(table, index=index, extra_refs=("dcid:SV_zero",))

    assert plan is not None
    assert plan.lookup["dcid:SV_A"] == {"crsPurpose": _PURPOSE_HEALTH.dcid}
    assert plan.lookup["dcid:SV_zero"] == {"crsPurpose": _PURPOSE_HEALTH.dcid}


def test_extra_refs_alone_with_no_stat_var_column_still_builds_a_plan():
    table = Table(columns=("entity", "value"), rows=(("country/KEN", 1.0),))
    index = _index(
        statvars=(_statvar("SV_zero", constraint_properties={"crsPurpose": _PURPOSE_HEALTH.dcid}),)
    )

    plan = build_decode_plan(table, index=index, extra_refs=("dcid:SV_zero",))

    assert plan is not None
    assert plan.lookup == {"dcid:SV_zero": {"crsPurpose": _PURPOSE_HEALTH.dcid}}


def test_an_index_gap_extra_ref_decodes_the_same_way_a_table_row_would():
    table = _table((("dcid:SV_A", "p1", "r1", "2020", 1.0),))
    index = _index(
        statvars=(_statvar("SV_A", constraint_properties={"crsPurpose": _PURPOSE_HEALTH.dcid}),)
    )

    plan = build_decode_plan(table, index=index, extra_refs=("dcid:SV_ghost",))

    assert plan is not None
    assert plan.lookup["dcid:SV_ghost"] == {}


def test_two_code_systems_produce_two_sorted_requests():
    table = _table((("dcid:SV_A", "p1", "r1", "2020", 1.0),))
    index = _index(
        statvars=(
            _statvar(
                "SV_A",
                constraint_properties={
                    "futureCodeSystem": _FUTURE_A.dcid,
                    "crsPurpose": _PURPOSE_HEALTH.dcid,
                },
            ),
        )
    )

    plan = build_decode_plan(table, index=index)

    assert plan is not None
    assert plan.requests == (("stat_var", "crsPurpose"), ("stat_var", "futureCodeSystem"))


_ORACLE_COLUMNS = ("stat_var", "financingProvider", "recipient", "provenance", "value")


def _seeded_frame(seed: int) -> Frame:
    """A frame of 2,000 rows in three Arrow chunks whose string columns repeat a few values,
    with nulls and empty strings among them."""
    rng = random.Random(seed)

    def cells(prefix: str, distinct: int) -> list[str | None]:
        pool = [None, "", *(f"{prefix}{k}" for k in range(distinct))]
        return [rng.choice(pool) for _ in range(2_000)]

    whole = pa.table(
        {
            "stat_var": cells("dcid:SV_", 12),
            "financingProvider": cells("country/P", 30),
            "recipient": cells("country/R", 30),
            "provenance": cells("dc/base/Source", 3),
            "value": [rng.random() for _ in range(2_000)],
        }
    )
    chunked = pa.concat_tables([whole.slice(0, 700), whole.slice(700, 900), whole.slice(1_600)])
    assert chunked.column("stat_var").num_chunks == 3
    return Frame(columns=_ORACLE_COLUMNS, table=chunked)


def _rows_enrichment_refs(
    columns: tuple[str, ...], rows: tuple[tuple[object, ...], ...], entity_columns: list[str]
) -> tuple[str, ...]:
    """The enrichment refs `render._enrichment_refs` gives, read from every row of `rows`: each
    `str` cell of the sorted `entity_columns`, column by column, first-seen order, once."""
    refs: list[str] = []
    seen: set[str] = set()
    for column in sorted(set(entity_columns)):
        pos = columns.index(column)
        for row in rows:
            ref = row[pos]
            if isinstance(ref, str) and ref not in seen:
                seen.add(ref)
                refs.append(ref)
    return tuple(refs)


@pytest.mark.parametrize("seed", range(5))
def test_arrow_distinct_readers_match_the_row_readers(seed: int):
    # The Arrow `unique` path must give the decode plan, lookup order included, and the
    # first-seen enrichment refs that reading every row gives.
    frame = _seeded_frame(seed)
    rows_table = Table(columns=frame.columns, rows=frame.rows)
    index = _index(
        statvars=tuple(
            _statvar(
                f"SV_{k}",
                constraint_properties={"crsPurpose": _PURPOSE_HEALTH.dcid} if k % 3 else {},
            )
            for k in range(0, 12, 2)
        )
    )

    arrow_plan = build_decode_plan(frame, index=index, extra_refs=("dcid:SV_zero",))
    rows_plan = build_decode_plan(rows_table, index=index, extra_refs=("dcid:SV_zero",))

    assert arrow_plan is not None
    assert rows_plan is not None
    assert arrow_plan == rows_plan
    assert list(arrow_plan.lookup) == list(rows_plan.lookup)
    enrichments = (("recipient", "name"), ("financingProvider", "name"), ("recipient", "iso"))
    expected = _rows_enrichment_refs(
        frame.columns, frame.rows, [column for column, _field in enrichments]
    )
    assert "" in expected
    assert _enrichment_refs(cast(Table, frame), enrichments=enrichments) == expected
    assert _enrichment_refs(rows_table, enrichments=enrichments) == expected
