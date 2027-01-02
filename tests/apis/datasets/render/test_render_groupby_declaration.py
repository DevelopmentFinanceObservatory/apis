from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import pytest

from dfo_apis.datasets.frames.reporter_checks import MemberCoverage
from dfo_apis.datasets.models.options import GroupbyOptions, MintOptions
from dfo_apis.datasets.render.reshape import RenderReads, reshape_frame
from dfo_apis.datasets.wire.warnings import reporters_summed_message
from dfo_apis.search.families.values.walked_members import apply_slot_summability
from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.model.types import (
    CodeRow,
    CodeSystemDeclaration,
    DatasetDeclaration,
    IndexStamp,
    StatVarRow,
)
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.indexes.series_coverage.schema import FacetMetadata, RoleNames
from dfo_data_tools.materialise.output.reshape import RollupNotSummableError, Table
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.search.support._builders import unbound_slot
from tests.apis.search.support._fake_coverage import build_coverage_index
from tests.data_tools.release.support import serving_index

_STAMP = IndexStamp(
    graph_endpoint="https://example.test/core/api",
    code_counts={},
    statvar_shape_counts={},
    content_hash="deadbeef",
)

_CRS_PROVENANCE = "provenance/OECDCreditorReportingSystem"
_OTHER_PROVENANCE = "provenance/SomeOtherSource"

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
        code_system="crsCooperationModality",
        hierarchical=False,
        disjoint_from_children=False,
        summable=True,
        absent_reading="not_declared",
        plain_name="modality",
    ),
)


def _statvar(dcid: str, *, purpose: str) -> StatVarRow:
    return StatVarRow(
        dcid=dcid,
        population_type="Amount",
        measured_property="amount",
        stat_type=None,
        measurement_qualifier=None,
        measurement_denominator=None,
        observation_properties=("financingProvider", "financingRecipient"),
        constraint_properties={"crsPurpose": purpose},
    )


def _index(*, declares_crs_zero: bool) -> CodeIndex:
    return CodeIndex(
        stamp=_STAMP,
        declarations=_DECLARATIONS,
        codes=(_PURPOSE_HEALTH, _PURPOSE_MALARIA),
        statvars=(
            _statvar("SV_health", purpose=_PURPOSE_HEALTH.dcid),
            _statvar("SV_malaria", purpose=_PURPOSE_MALARIA.dcid),
        ),
        datasets=(
            (
                DatasetDeclaration(
                    id=_CRS_PROVENANCE,
                    label="OECD Creditor Reporting System (CRS)",
                    description="A test table.",
                    opt_in=False,
                    absent_observation="zero",
                    account="provider",
                    rank=0,
                ),
            )
            if declares_crs_zero
            else ()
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

_TABLE = Table(
    columns=_TABLE_COLUMNS,
    rows=(("dcid:SV_health", "country/USA", "country/KEN", "2022", 10.0, "USD", _CRS_PROVENANCE),),
)
_RESOLVED_REFS = ("dcid:SV_health", "dcid:SV_malaria")


def _enrichment() -> EnrichmentLookup:
    return EnrichmentLookup(FakeMintGraphReader())


def _options() -> MintOptions:
    return MintOptions(groupby=GroupbyOptions(by=["crsCooperationModality"], op="sum"))


def test_a_zero_row_member_from_a_declared_zero_source_sums_and_publishes():
    reshaped = reshape_frame(
        _TABLE,
        options=_options(),
        entity_columns=_ENTITY_COLUMNS,
        reads=RenderReads(enrichment=_enrichment(), parties={}, known={}, deadline=None),
        code_index=_index(declares_crs_zero=True),
        resolved_stat_var_refs=_RESOLVED_REFS,
        provenance_refs=(_CRS_PROVENANCE,),
        pivot_max_output_cells=5_000_000,
    )

    assert reshaped.warnings == ()
    assert "stat_var_crsPurpose" not in reshaped.table.columns
    stat_var_pos = reshaped.table.columns.index("stat_var")
    value_pos = reshaped.table.columns.index("value")
    assert [row[stat_var_pos] for row in reshaped.table.rows] == ["dcid:SV_health"]
    assert [row[value_pos] for row in reshaped.table.rows] == [10.0]


def test_the_same_zero_row_member_under_an_undeclared_provenance_still_refuses():
    try:
        reshape_frame(
            _TABLE,
            options=_options(),
            entity_columns=_ENTITY_COLUMNS,
            reads=RenderReads(enrichment=_enrichment(), parties={}, known={}, deadline=None),
            code_index=_index(declares_crs_zero=False),
            resolved_stat_var_refs=_RESOLVED_REFS,
            provenance_refs=(_CRS_PROVENANCE,),
            pivot_max_output_cells=5_000_000,
        )
    except RollupNotSummableError as exc:
        assert exc.precondition == "missing_members"
        assert _PURPOSE_MALARIA.dcid in str(exc)
    else:
        raise AssertionError("expected RollupNotSummableError")


def test_two_distinct_provenance_refs_refuse_before_any_declaration_lookup():
    complete_table = Table(
        columns=_TABLE_COLUMNS,
        rows=(
            ("dcid:SV_health", "country/USA", "country/KEN", "2022", 10.0, "USD", _CRS_PROVENANCE),
            ("dcid:SV_malaria", "country/USA", "country/KEN", "2022", 4.0, "USD", _CRS_PROVENANCE),
        ),
    )

    try:
        reshape_frame(
            complete_table,
            options=_options(),
            entity_columns=_ENTITY_COLUMNS,
            reads=RenderReads(enrichment=_enrichment(), parties={}, known={}, deadline=None),
            code_index=_index(declares_crs_zero=True),
            resolved_stat_var_refs=(),
            provenance_refs=(_CRS_PROVENANCE, _OTHER_PROVENANCE),
            pivot_max_output_cells=5_000_000,
        )
    except RollupNotSummableError as exc:
        assert exc.axis == "provenance"
        assert exc.precondition == "provenance_disagreement"
    else:
        raise AssertionError("expected RollupNotSummableError")


_LEDGER = "dataset/Ledger"
_NORTH = "provenance/LedgerNorth"
_SOUTH = "provenance/LedgerSouth"


def _ledger_index(
    *,
    absent_zero: bool = False,
    reporters: bool = True,
    dataset: str = _LEDGER,
    flows: bool = False,
) -> CodeIndex:
    base = _index(declares_crs_zero=False)
    measure = {"population_type": "FinancialFlow", "stat_type": "measuredValue"} if flows else {}
    return CodeIndex(
        stamp=_STAMP,
        declarations=_DECLARATIONS,
        codes=(_PURPOSE_HEALTH, _PURPOSE_MALARIA),
        statvars=tuple(replace(row, datasets=(dataset,), **measure) for row in base.statvars),
        datasets=(
            DatasetDeclaration(
                id=dataset,
                label="Ledger",
                description="A test register filed by publisher.",
                opt_in=False,
                absent_observation="zero" if absent_zero else "unknown",
                account="provider",
                rank=0,
                members_report_overlapping_accounts=reporters,
            ),
        ),
        dataset_members={dataset: (_NORTH, _SOUTH)},
    )


def test_rows_of_two_member_provenances_of_one_dataset_sum_to_one_total():
    table = Table(
        columns=_TABLE_COLUMNS,
        rows=(
            ("dcid:SV_health", "country/USA", "country/KEN", "2022", 10.0, "USD", _LEDGER),
            ("dcid:SV_malaria", "country/USA", "country/KEN", "2022", 4.0, "USD", _LEDGER),
        ),
    )

    reshaped = reshape_frame(
        table,
        options=_options(),
        entity_columns=_ENTITY_COLUMNS,
        reads=RenderReads(enrichment=_enrichment(), parties={}, known={}, deadline=None),
        code_index=_ledger_index(),
        resolved_stat_var_refs=_RESOLVED_REFS,
        provenance_refs=(_LEDGER,),
        subject_id="spec_ledger",
        pivot_max_output_cells=5_000_000,
    )

    columns = reshaped.table.columns
    assert [
        (row[columns.index("value")], row[columns.index("provenance")])
        for row in reshaped.table.rows
    ] == [(14.0, _LEDGER)]


def _reported(*rows: tuple[str, str, float, str]) -> Table:
    return Table(
        columns=(*_TABLE_COLUMNS, "reporting_organisation"),
        rows=tuple(
            (f"dcid:{stat_var}", "country/USA", "country/KEN", year, value, "USD", _LEDGER, by)
            for stat_var, year, value, by in rows
        ),
    )


def _sum_ledger(
    table: Table,
    *,
    index: CodeIndex,
    coverage: CoverageIndex | None = None,
    scope: frozenset[str] | None = None,
):
    return reshape_frame(
        table,
        options=_options(),
        entity_columns=_ENTITY_COLUMNS,
        reads=RenderReads(enrichment=_enrichment(), parties={}, known={}, deadline=None),
        code_index=index,
        resolved_stat_var_refs=_RESOLVED_REFS,
        provenance_refs=(_LEDGER,),
        subject_id="spec_ledger",
        pivot_max_output_cells=5_000_000,
        member_coverage=None
        if coverage is None
        else MemberCoverage(index=lambda: coverage, scope=scope),
    )


def _ledger_coverage(*series: tuple[str, str, str, Sequence[int]]) -> CoverageIndex:
    return build_coverage_index(
        [
            (stat_var, f"facet{member.removeprefix('provenance/')}", "country/USA", to, years)
            for stat_var, to, member, years in series
        ],
        role_names={
            stat_var: RoleNames(donor="financingProvider", recipient="financingRecipient")
            for stat_var in ("SV_health", "SV_malaria")
        },
        facet_metadata={
            f"facet{member.removeprefix('provenance/')}": FacetMetadata(
                provenance_id=member,
                measurement_method=None,
                unit="USD",
                observation_period="P1Y",
            )
            for member in (_NORTH, _SOUTH)
        },
    )


def _totals(reshaped) -> dict[str, float]:
    columns = reshaped.table.columns
    return {
        row[columns.index("time_period")]: row[columns.index("value")]
        for row in reshaped.table.rows
    }


@pytest.mark.parametrize(
    ("reporters", "malaria_by", "warned"),
    [
        pytest.param(True, _SOUTH, True, id="two-reporters"),
        pytest.param(True, _NORTH, False, id="one-reporter"),
        pytest.param(False, _SOUTH, False, id="undeclared"),
    ],
)
def test_a_total_of_two_reporting_organisations_rows_warns_reporters_summed(
    reporters: bool, malaria_by: str, warned: bool
):
    table = _reported(("SV_health", "2022", 10.0, _NORTH), ("SV_malaria", "2022", 4.0, malaria_by))

    reshaped = _sum_ledger(table, index=_ledger_index(reporters=reporters))

    assert [row[reshaped.table.columns.index("value")] for row in reshaped.table.rows] == [14.0]
    summed = [w["message"] for w in reshaped.warnings if w["code"] == "reporters_summed"]
    assert summed == ([reporters_summed_message()] if warned else [])


# North has 2021 to 2023 across its series; South files malaria to Kenya from 2021 to 2024.
_HELD_COVERAGE = _ledger_coverage(
    ("SV_health", "country/KEN", _NORTH, [2021, 2023]),
    ("SV_health", "country/UGA", _NORTH, [2022]),
    ("SV_malaria", "country/KEN", _SOUTH, [2021, 2022, 2023, 2024]),
)


@pytest.mark.parametrize(
    ("reporters", "last_year", "totals"),
    [
        pytest.param(
            True, 2023, {"2021": 14.0, "2022": 4.0, "2023": 14.0}, id="held-year-reads-zero"
        ),
        pytest.param(True, 2024, None, id="unheld-year-reads-unknown"),
        pytest.param(
            False,
            2024,
            {"2021": 14.0, "2022": 4.0, "2023": 14.0, "2024": 4.0},
            id="undeclared-reads-zero-every-year",
        ),
    ],
)
def test_a_reporters_missing_row_reads_zero_only_in_years_it_holds(
    reporters: bool, last_year: int, totals: dict[str, float] | None
):
    """North has 2022 in another series, so its missing health row reads zero there; it has nothing
    in 2024.
    """
    table = _reported(
        ("SV_health", "2021", 10.0, _NORTH),
        ("SV_health", "2023", 10.0, _NORTH),
        *(("SV_malaria", str(year), 4.0, _SOUTH) for year in range(2021, last_year + 1)),
    )
    index = _ledger_index(absent_zero=True, reporters=reporters)

    if totals is None:
        with pytest.raises(RollupNotSummableError) as refused:
            _sum_ledger(table, index=index, coverage=_HELD_COVERAGE)
        assert refused.value.precondition == "missing_members"
        return
    assert _totals(_sum_ledger(table, index=index, coverage=_HELD_COVERAGE)) == totals


# North files health to Kenya in 2022 alone and South malaria to Kenya in 2021 alone.
_SPLIT_COVERAGE = _ledger_coverage(
    ("SV_health", "country/KEN", _NORTH, [2022]),
    ("SV_malaria", "country/KEN", _SOUTH, [2021]),
)


@pytest.mark.parametrize(
    "rows",
    [
        pytest.param((("SV_health", "2022", 10.0, _NORTH),), id="2022-alone"),
        pytest.param(
            (("SV_malaria", "2021", 4.0, _SOUTH), ("SV_health", "2022", 10.0, _NORTH)),
            id="2021-and-2022",
        ),
    ],
)
def test_a_missing_series_is_judged_by_the_member_filing_it_whatever_the_window(rows):
    """South files the malaria series and has nothing in 2022, so Kenya's 2022 total is unknown
    whether or not the window reaches South's 2021 row.
    """
    with pytest.raises(RollupNotSummableError) as refused:
        _sum_ledger(
            _reported(*rows), index=_ledger_index(absent_zero=True), coverage=_SPLIT_COVERAGE
        )

    assert refused.value.precondition == "missing_members"


def test_a_collapse_reads_the_release_coverage_once():
    reads: list[CoverageIndex] = []

    def index() -> CoverageIndex:
        reads.append(_SPLIT_COVERAGE)
        return _SPLIT_COVERAGE

    with pytest.raises(RollupNotSummableError):
        reshape_frame(
            _reported(("SV_malaria", "2021", 4.0, _SOUTH), ("SV_health", "2022", 10.0, _NORTH)),
            options=_options(),
            entity_columns=_ENTITY_COLUMNS,
            reads=RenderReads(enrichment=_enrichment(), parties={}, known={}, deadline=None),
            code_index=_ledger_index(absent_zero=True),
            resolved_stat_var_refs=_RESOLVED_REFS,
            provenance_refs=(_LEDGER,),
            subject_id="spec_ledger",
            pivot_max_output_cells=5_000_000,
            member_coverage=MemberCoverage(index=index),
        )

    assert len(reads) == 1


def test_a_series_filed_outside_the_pinned_members_is_not_missing():
    """A pin to North sums North's accounts alone."""
    reshaped = _sum_ledger(
        _reported(("SV_health", "2022", 10.0, _NORTH)),
        index=_ledger_index(absent_zero=True),
        coverage=_SPLIT_COVERAGE,
        scope=frozenset({_NORTH}),
    )

    assert _totals(reshaped) == {"2022": 10.0}


@pytest.mark.parametrize(
    ("north_years", "totals"),
    [([2022], {"2022": 10.0}), ([2021], None)],
    ids=["reporter-holds-the-year", "reporter-lacks-the-year"],
)
def test_a_never_published_series_is_judged_by_the_totals_reporters(
    north_years: list[int], totals: dict[str, float] | None
):
    coverage = _ledger_coverage(
        ("SV_health", "country/KEN", _NORTH, north_years),
        ("SV_health", "country/UGA", _NORTH, [2020]),
    )
    table = _reported(("SV_health", "2022", 10.0, _NORTH))
    index = _ledger_index(absent_zero=True)

    if totals is None:
        with pytest.raises(RollupNotSummableError) as refused:
            _sum_ledger(table, index=index, coverage=coverage)
        assert refused.value.precondition == "missing_members"
        return
    assert _totals(_sum_ledger(table, index=index, coverage=coverage)) == totals


_LEDGER_IDENTITY = BaseIdentity.model_validate(
    {
        "identity_version": "spec1",
        "shape": {
            "kind": "statvar_schema",
            "population_type": "Amount",
            "measured_property": "amount",
        },
        "slots": [{"property": "crsPurpose", "binding": {"state": "unbound"}}],
        "requested_window": {"kind": "all"},
    }
)


@pytest.mark.parametrize("last_year", [2023, 2024], ids=["held-years", "unheld-year"])
def test_search_reads_a_ledger_sum_summable_exactly_where_the_collapse_sums(last_year: int):
    table = _reported(
        ("SV_health", "2021", 10.0, _NORTH),
        ("SV_health", "2023", 10.0, _NORTH),
        *(("SV_malaria", str(year), 4.0, _SOUTH) for year in range(2021, last_year + 1)),
    )
    index = _ledger_index(absent_zero=True)

    try:
        _sum_ledger(table, index=index, coverage=_HELD_COVERAGE)
    except RollupNotSummableError as refused:
        assert refused.precondition == "missing_members"
        sums = False
    else:
        sums = True
    with serving_index(index):
        (slot,) = apply_slot_summability(
            [unbound_slot("how", "crsPurpose", "crsPurpose")],
            _LEDGER_IDENTITY,
            years=range(2021, last_year + 1),
            coverage=_HELD_COVERAGE,
            stat_vars=("SV_health", "SV_malaria"),
        )

    assert sums is (last_year == 2023)
    assert slot.summable is sums


def test_declaration_follows_the_injected_index_even_when_the_singleton_disagrees():
    # The served index has the opposite declaration, so a fallback to it changes the result.
    with serving_index(_index(declares_crs_zero=False)):
        reshaped = reshape_frame(
            _TABLE,
            options=_options(),
            entity_columns=_ENTITY_COLUMNS,
            reads=RenderReads(enrichment=_enrichment(), parties={}, known={}, deadline=None),
            code_index=_index(declares_crs_zero=True),
            resolved_stat_var_refs=_RESOLVED_REFS,
            provenance_refs=(_CRS_PROVENANCE,),
            pivot_max_output_cells=5_000_000,
        )
        assert reshaped.warnings == ()
        value_pos = reshaped.table.columns.index("value")
        assert [row[value_pos] for row in reshaped.table.rows] == [10.0]

    with serving_index(_index(declares_crs_zero=True)):
        try:
            reshape_frame(
                _TABLE,
                options=_options(),
                entity_columns=_ENTITY_COLUMNS,
                reads=RenderReads(enrichment=_enrichment(), parties={}, known={}, deadline=None),
                code_index=_index(declares_crs_zero=False),
                resolved_stat_var_refs=_RESOLVED_REFS,
                provenance_refs=(_CRS_PROVENANCE,),
                pivot_max_output_cells=5_000_000,
            )
        except RollupNotSummableError as exc:
            assert exc.precondition == "missing_members"
        else:
            raise AssertionError("expected RollupNotSummableError")

        assert get_index().absent_observation(_CRS_PROVENANCE) == "zero"
