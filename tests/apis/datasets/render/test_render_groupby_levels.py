"""Tests `groupby.levels`: a kept CRS purpose axis rolled up to one depth before the sum.

The fixture mirrors CRS: `crsPurpose` is ragged and disjoint from its children, so the
parent-coded StatVar `SV_SOCIAL` holds records none of its child-coded StatVars hold. At depth 0
social infrastructure is 4 + 10 + 5 = 19, economic infrastructure 7, and unallocated 2.
"""

from __future__ import annotations

import dfo_frame_grammar
import pytest

from dfo_apis.datasets.frames.query_options import QueryOptionsInvalid
from dfo_apis.datasets.render.reshape import (
    RenderReads,
    ReshapeResult,
    check_options_supported,
    reshape_frame,
    reslice_chunks,
)
from dfo_apis.datasets.wire.models.mint import GroupbyOptions, MintOptions
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import (
    CodeRow,
    CodeSystemDeclaration,
    IndexStamp,
    StatVarRow,
)
from dfo_data_tools.materialise.frames.content_version import mint_version
from dfo_data_tools.materialise.frames.frame_build import build_frame
from dfo_data_tools.materialise.output.reshape import Table
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup
from dfo_data_tools.platform.wire.named import named_capped
from tests.apis.datasets._frame_chunks import frame_of_rows
from tests.apis.datasets._graph_doubles import FakeMintGraphReader

_STAMP = IndexStamp(
    graph_endpoint="https://example.test/core/api",
    code_counts={},
    statvar_shape_counts={},
    content_hash="deadbeef",
)


def _purpose(code: str, label: str, parent: str | None) -> CodeRow:
    return CodeRow(
        dcid=f"CRSPurposeCode{code}",
        code_system="crsPurpose",
        code=code,
        label=label,
        synonyms=(),
        parent=None if parent is None else f"CRSPurposeCode{parent}",
    )


def _finance(code: str, label: str) -> CodeRow:
    return CodeRow(
        dcid=f"CRSTypeOfFinance{code}",
        code_system="crsTypeOfFinance",
        code=code,
        label=label,
        synonyms=(),
        parent=None,
    )


_CODES = (
    _purpose("100", "Social infrastructure", None),
    _purpose("120", "Health", "100"),
    _purpose("12250", "Malaria control", "120"),
    _purpose("200", "Economic infrastructure", None),
    _purpose("210", "Transport", "200"),
    _purpose("998", "Unallocated", None),
    _finance("110", "Grant"),
    _finance("421", "Loan"),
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
        hierarchical=False,
        disjoint_from_children=False,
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
        constraint_properties={
            "crsPurpose": f"CRSPurposeCode{purpose}",
            "crsTypeOfFinance": f"CRSTypeOfFinance{finance}",
        },
    )


_INDEX = CodeIndex(
    stamp=_STAMP,
    declarations=_DECLARATIONS,
    codes=_CODES,
    statvars=(
        _statvar("SV_SOCIAL", purpose="100", finance="110"),
        _statvar("SV_HEALTH", purpose="120", finance="110"),
        _statvar("SV_MALARIA", purpose="12250", finance="421"),
        _statvar("SV_TRANSPORT", purpose="210", finance="110"),
        _statvar("SV_UNALLOCATED", purpose="998", finance="110"),
    ),
)

_ENTITY_COLUMNS = ("financingProvider", "financingRecipient")
# Rows sit in frame order, sorted by `stat_var`, as the streamed fold requires.
_TABLE = Table(
    columns=(
        "stat_var",
        "financingProvider",
        "financingRecipient",
        "time_period",
        "value",
        "unit",
        "provenance",
    ),
    rows=(
        ("dcid:SV_HEALTH", "country/USA", "country/KEN", "2024", 10.0, "USD", "p1"),
        ("dcid:SV_MALARIA", "country/USA", "country/KEN", "2024", 5.0, "USD", "p1"),
        ("dcid:SV_SOCIAL", "country/USA", "country/KEN", "2024", 4.0, "USD", "p1"),
        ("dcid:SV_TRANSPORT", "country/USA", "country/KEN", "2024", 7.0, "USD", "p1"),
        ("dcid:SV_UNALLOCATED", "country/USA", "country/KEN", "2024", 2.0, "USD", "p1"),
    ),
)
_SUBJECT_ID = "spec_991000"


def _options(
    levels: dict[str, int] | None, *, codes: dict[str, list[str]] | None = None
) -> MintOptions:
    return MintOptions(
        groupby=GroupbyOptions(
            by=["time_period", "crsPurpose"], op="sum", levels=levels, codes=codes
        )
    )


def _reshape_with(
    options: MintOptions, *, chunked: bool = False, table: Table = _TABLE
) -> ReshapeResult:
    """`table` reshaped whole, or `chunked` as the one frame slice a streamed render cuts from
    its frame."""
    if chunked:
        (table,) = reslice_chunks([frame_of_rows(table.columns, table.rows)])
    return reshape_frame(
        table,
        options=options,
        entity_columns=_ENTITY_COLUMNS,
        reads=RenderReads(
            enrichment=EnrichmentLookup(FakeMintGraphReader()),
            parties={},
            known={},
            deadline=None,
        ),
        code_index=_INDEX,
        resolved_stat_var_refs=(),
        provenance_refs=("p1",),
        subject_id=_SUBJECT_ID,
        frame_chunks=iter((table,)) if chunked else None,
        pivot_max_output_cells=5_000_000,
    )


def _by_sector(result: ReshapeResult) -> dict[str, float]:
    table = result.table
    sector_pos = table.columns.index("stat_var_crsPurpose")
    value_pos = table.columns.index("value")
    return {row[sector_pos]: row[value_pos] for row in table.rows}


@pytest.mark.parametrize("chunked", [False, True], ids=["whole-table", "streamed"])
def test_level_zero_sums_parent_and_child_coded_stat_vars_into_their_root_sector(chunked: bool):
    result = _reshape_with(_options({"crsPurpose": 0}), chunked=chunked)

    assert _by_sector(result) == {
        "CRSPurposeCode100": 19.0,
        "CRSPurposeCode200": 7.0,
        "CRSPurposeCode998": 2.0,
    }


@pytest.mark.parametrize("chunked", [False, True], ids=["whole-table", "streamed"])
def test_a_code_selection_matches_the_rolled_code_and_keeps_the_rest_of_the_sum(chunked: bool):
    # Health and malaria are selected through their root sector, 100, beside social itself.
    result = _reshape_with(
        _options({"crsPurpose": 0}, codes={"crsPurpose": ["CRSPurposeCode100"]}),
        chunked=chunked,
    )

    assert _by_sector(result) == {"CRSPurposeCode100": 19.0}
    assert result.collapse is not None
    # The three StatVars coded under 100, not the five with rows.
    assert result.collapse.contributing_member_count == 3
    assert result.collapse.adds


@pytest.mark.parametrize("chunked", [False, True], ids=["whole-table", "streamed"])
def test_a_selection_keeping_one_stat_var_per_kept_code_adds_none(chunked: bool):
    """Transport alone is selected, so the collapse re-keys one StatVar and adds nothing,
    though the frame's other StatVars hold codes that would add."""
    result = _reshape_with(
        _options(None, codes={"crsPurpose": ["CRSPurposeCode210"]}), chunked=chunked
    )

    assert result.collapse is not None
    assert result.collapse.contributing_member_count == 1
    assert not result.collapse.adds


@pytest.mark.parametrize(
    ("levels", "listed", "refused"),
    [
        pytest.param(None, ["CRSPurposeCode120", "120"], ["120"], id="publisher-code"),
        pytest.param(None, ["Health"], ["Health"], id="label"),
        pytest.param(
            None, ["dcid:CRSPurposeCode120"], ["dcid:CRSPurposeCode120"], id="dcid-prefixed"
        ),
        pytest.param(None, ["CRSTypeOfFinance110"], ["CRSTypeOfFinance110"], id="other-axis"),
        pytest.param(
            {"crsPurpose": 0},
            ["CRSPurposeCode100", "CRSPurposeCode120", "CRSPurposeCode12250"],
            ["CRSPurposeCode120", "CRSPurposeCode12250"],
            id="below-the-depth",
        ),
    ],
)
def test_a_listed_code_no_row_can_hold_refuses_before_any_read(
    levels: dict[str, int] | None, listed: list[str], refused: list[str]
):
    with pytest.raises(QueryOptionsInvalid) as raised:
        check_options_supported(_options(levels, codes={"crsPurpose": listed}), code_index=_INDEX)

    assert raised.value.pointer == "/options/groupby/codes/crsPurpose"
    # The refusal names exactly the codes no row can hold, in the order the options hold them.
    assert f" {named_capped(refused)} " in str(raised.value)


@pytest.mark.parametrize(
    ("levels", "listed"),
    [
        pytest.param(None, ["CRSPurposeCode12250", "CRSPurposeCode998"], id="any-depth"),
        pytest.param({"crsPurpose": 1}, ["CRSPurposeCode120", "CRSPurposeCode998"], id="at-depth"),
    ],
)
def test_a_code_at_or_above_the_depth_is_selectable(
    levels: dict[str, int] | None, listed: list[str]
):
    """998 is a root, shallower than depth 1, so the roll-up keeps its own code."""
    check_options_supported(_options(levels, codes={"crsPurpose": listed}), code_index=_INDEX)


def test_a_code_shallower_than_the_level_stays_as_itself_under_its_own_code():
    result = _reshape_with(_options({"crsPurpose": 1}))

    # 100 and 998 are root codes, so at depth 1 each keeps its own records and code.
    assert _by_sector(result) == {
        "CRSPurposeCode100": 4.0,
        "CRSPurposeCode120": 15.0,
        "CRSPurposeCode210": 7.0,
        "CRSPurposeCode998": 2.0,
    }


def test_a_level_roll_up_is_a_grammar_frame_with_the_family_ref_and_a_sector_role():
    result = _reshape_with(_options({"crsPurpose": 0}))

    assert result.collapse is not None
    frame = result.collapse.frame
    assert isinstance(frame, dfo_frame_grammar.Frame)
    assert frame.columns == (
        "stat_var",
        "financingProvider",
        "financingRecipient",
        "stat_var_crsPurpose",
        "time_period",
        "value",
        "unit",
        "measurementMethod",
        "provenance",
        "status",
    )
    stat_var_pos = frame.columns.index("stat_var")
    sector_pos = frame.columns.index("stat_var_crsPurpose")
    assert {row[stat_var_pos] for row in frame.rows} == {f"dcid:{_SUBJECT_ID}"}
    assert all(isinstance(row[sector_pos], str) and row[sector_pos] for row in frame.rows)
    assert len(frame.rows) == 3


@pytest.mark.parametrize("levels", [None, {"crsPurpose": 0}], ids=["kept", "level"])
def test_a_sole_contributor_frame_that_keeps_a_code_axis_names_the_family(
    levels: dict[str, int] | None,
):
    # Only SV_MALARIA has rows. The frame keeps a sector column, so it is a new frame and
    # names the family.
    sole = Table(columns=_TABLE.columns, rows=(_TABLE.rows[1],))
    result = _reshape_with(_options(levels), table=sole)

    assert result.collapse is not None
    assert result.collapse.stat_var_ref == f"dcid:{_SUBJECT_ID}"
    frame = result.collapse.frame
    stat_var_pos = frame.columns.index("stat_var")
    assert {row[stat_var_pos] for row in frame.rows} == {f"dcid:{_SUBJECT_ID}"}
    assert result.warnings == ()


def test_each_level_mints_its_own_content_version_apart_from_the_separate_frame():
    separate = build_frame(
        role_keys=_ENTITY_COLUMNS,
        rows=[dict(zip(_TABLE.columns, row, strict=True)) for row in _TABLE.rows],
    )
    separate_version = mint_version(separate)

    versions = set()
    for levels in (None, {"crsPurpose": 0}, {"crsPurpose": 1}):
        collapse = _reshape_with(_options(levels)).collapse
        assert collapse is not None
        versions.add(collapse.content_version)

    assert len(versions) == 3
    assert separate_version not in versions
