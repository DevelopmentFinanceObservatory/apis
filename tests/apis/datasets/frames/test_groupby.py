"""Tests the groupby door's axis checks, StatVar collision refusal, and grammar-frame rules.
A synthetic non-summable code system covers a declaration no live CRS system uses.
"""

from __future__ import annotations

import pyarrow as pa
import pytest

from dfo_apis.datasets.frames import reporter_checks
from dfo_apis.datasets.frames.groupby import (
    collapse_axes,
    contributing_dcids,
    kept_axes,
    recorded_fold_groups,
    refuse_decode_gaps,
    refuse_frameless_sum,
    refuse_stat_var_collision,
    refuse_unknown_by_axes,
    yields_grammar_frame,
)
from dfo_apis.datasets.frames.reporter_checks import (
    MemberCoverage,
    ReporterCheck,
)
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import (
    CodeRow,
    CodeSystemDeclaration,
    IndexStamp,
    StatVarRow,
)
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY, FacetMetadata, RoleNames
from dfo_data_tools.materialise.output.profile import ColumnProfile, OutputProfile
from dfo_data_tools.materialise.output.reshape import RollupNotSummableError, Table
from dfo_data_tools.platform.vocabulary.declared_roles import KNOWN_ROLE_NAMES
from tests.data_tools.indexes.series_coverage.support import coverage_table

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
    # No live CRS declaration is non-summable, so this synthetic system covers that branch.
    CodeSystemDeclaration(
        code_system="futureCodeSystem",
        hierarchical=False,
        disjoint_from_children=False,
        summable=False,
        absent_reading="not_declared",
        plain_name="axis",
    ),
)


def _index(*, statvars: tuple[StatVarRow, ...]) -> CodeIndex:
    return CodeIndex(
        stamp=_STAMP,
        declarations=_DECLARATIONS,
        codes=(_PURPOSE_HEALTH, _PURPOSE_MALARIA, _FINANCE_GRANT),
        statvars=statvars,
    )


def _statvar(
    dcid: str,
    *,
    constraint_properties: dict[str, str],
    measurement_qualifier: str | None = None,
) -> StatVarRow:
    return StatVarRow(
        dcid=dcid,
        population_type="Amount",
        measured_property="amount",
        stat_type=None,
        measurement_qualifier=measurement_qualifier,
        measurement_denominator=None,
        observation_properties=("financingProvider", "financingRecipient"),
        constraint_properties=constraint_properties,
    )


_TABLE_COLUMNS = ("stat_var", "financingProvider", "financingRecipient", "time_period", "value")


def _table(rows: tuple[tuple[object, ...], ...]) -> Table:
    return Table(columns=_TABLE_COLUMNS, rows=rows)


class TestCollapseAxes:
    def test_naming_one_axis_to_keep_collapses_the_other_declared_summable_decoded_axes(self):
        collapsed = collapse_axes(
            by=["crsPurpose"],
            decoded_code_systems=("crsPurpose", "crsTypeOfFinance"),
            declarations={d.code_system: d for d in _DECLARATIONS},
        )

        assert collapsed == ("crsTypeOfFinance",)

    def test_naming_every_declared_summable_decoded_axis_collapses_nothing(self):
        collapsed = collapse_axes(
            by=["crsPurpose", "crsTypeOfFinance"],
            decoded_code_systems=("crsPurpose", "crsTypeOfFinance"),
            declarations={d.code_system: d for d in _DECLARATIONS},
        )

        assert collapsed == ()

    def test_a_declared_not_summable_axis_never_collapses_even_when_decoded_and_unkept(self):
        # `summable=False` keeps this decoded, unselected axis out of the collapse set.
        collapsed = collapse_axes(
            by=["crsPurpose"],
            decoded_code_systems=("crsPurpose", "crsTypeOfFinance", "futureCodeSystem"),
            declarations={d.code_system: d for d in _DECLARATIONS},
        )

        assert collapsed == ("crsTypeOfFinance",)

    def test_a_by_entry_naming_an_axis_this_frame_never_decoded_is_not_an_error(self):
        collapsed = collapse_axes(
            by=["crsPurpose", "crsCooperationModality"],
            decoded_code_systems=("crsPurpose", "crsTypeOfFinance"),
            declarations={d.code_system: d for d in _DECLARATIONS},
        )

        assert collapsed == ("crsTypeOfFinance",)


class TestRefuseStatVarCollision:
    def test_no_stat_var_column_is_a_no_op(self):
        table = Table(columns=("entity", "value"), rows=(("country/KEN", 1.0),))
        index = _index(statvars=())

        refuse_stat_var_collision(table, index=index, decoded_code_systems=("crsPurpose",))

    def test_distinct_measures_sharing_every_decoded_axis_value_refuse(self):
        # Gross and net StatVars share decoded axes. `measurement_qualifier` distinguishes them,
        # and the frame omits that field.
        table = _table(
            (
                ("dcid:SV_gross", "country/USA", "country/KEN", "2022", 10.0),
                ("dcid:SV_net", "country/USA", "country/KEN", "2022", 4.0),
            )
        )
        index = _index(
            statvars=(
                _statvar(
                    "SV_gross",
                    constraint_properties={"crsPurpose": _PURPOSE_HEALTH.dcid},
                    measurement_qualifier="gross",
                ),
                _statvar(
                    "SV_net",
                    constraint_properties={"crsPurpose": _PURPOSE_HEALTH.dcid},
                    measurement_qualifier="net",
                ),
            )
        )

        try:
            refuse_stat_var_collision(table, index=index, decoded_code_systems=("crsPurpose",))
        except RollupNotSummableError as exc:
            assert exc.axis == "stat_var"
            assert exc.precondition == "stat_var_ambiguous"
        else:
            raise AssertionError("expected RollupNotSummableError")

    def test_distinct_measures_differing_on_a_decoded_axis_do_not_collide(self):
        table = _table(
            (
                ("dcid:SV_health", "country/USA", "country/KEN", "2022", 10.0),
                ("dcid:SV_malaria", "country/USA", "country/KEN", "2022", 7.0),
            )
        )
        index = _index(
            statvars=(
                _statvar("SV_health", constraint_properties={"crsPurpose": _PURPOSE_HEALTH.dcid}),
                _statvar("SV_malaria", constraint_properties={"crsPurpose": _PURPOSE_MALARIA.dcid}),
            )
        )

        refuse_stat_var_collision(table, index=index, decoded_code_systems=("crsPurpose",))

    def test_the_same_dcid_repeated_across_rows_is_not_a_collision(self):
        table = _table(
            (
                ("dcid:SV_health", "country/USA", "country/KEN", "2021", 5.0),
                ("dcid:SV_health", "country/USA", "country/KEN", "2022", 10.0),
            )
        )
        index = _index(
            statvars=(
                _statvar("SV_health", constraint_properties={"crsPurpose": _PURPOSE_HEALTH.dcid}),
            )
        )

        refuse_stat_var_collision(table, index=index, decoded_code_systems=("crsPurpose",))


class TestRefuseUnknownByAxes:
    def test_a_declared_not_summable_axis_refuses_too(self):
        # `futureCodeSystem` declares a non-summable axis, which this function refuses.
        try:
            refuse_unknown_by_axes(
                by=["futureCodeSystem"], declarations={d.code_system: d for d in _DECLARATIONS}
            )
        except RollupNotSummableError as exc:
            assert exc.axis == "futureCodeSystem"
            assert exc.precondition == "not_declared_summable"
        else:
            raise AssertionError("expected RollupNotSummableError")

    def test_a_name_no_deployment_declares_at_all_refuses(self):
        try:
            refuse_unknown_by_axes(
                by=["crsPurpose", "crsTypoedAxis"],
                declarations={d.code_system: d for d in _DECLARATIONS},
            )
        except RollupNotSummableError as exc:
            assert exc.axis == "crsTypoedAxis"
            assert exc.precondition == "not_declared_summable"
        else:
            raise AssertionError("expected RollupNotSummableError")

    @pytest.mark.parametrize(
        "by",
        [
            pytest.param(["crsPurpose"], id="declared-summable-axis"),
            *(pytest.param([role], id=f"role-{role}") for role in sorted(KNOWN_ROLE_NAMES)),
            pytest.param(["stat_var"], id="stat_var"),
            # `value` is a real frame1 column even though grouping by it changes nothing.
            *(
                pytest.param([column], id=f"column-{column}")
                for column in (
                    "time_period",
                    "value",
                    "unit",
                    "measurementMethod",
                    "provenance",
                    "status",
                )
            ),
            # Role names and code systems can appear together in `by`.
            pytest.param(
                ["financingRecipient", "crsPurpose"],
                id="role-alongside-summable-axis",
            ),
        ],
    )
    def test_known_axes_are_allowed(self, by):
        refuse_unknown_by_axes(by=by, declarations={d.code_system: d for d in _DECLARATIONS})

    def test_a_role_shaped_typo_still_refuses(self):
        # This typo matches no known role, frame column, `stat_var`, or summable code system.
        try:
            refuse_unknown_by_axes(
                by=["finiancingRecipient"], declarations={d.code_system: d for d in _DECLARATIONS}
            )
        except RollupNotSummableError as exc:
            assert exc.axis == "finiancingRecipient"
            assert exc.precondition == "not_declared_summable"
        else:
            raise AssertionError("expected RollupNotSummableError")


class TestRefuseDecodeGaps:
    def test_every_ref_fully_decoded_is_a_no_op(self):
        refuse_decode_gaps(
            lookup={"dcid:SV_A": {"crsPurpose": "Basic health care"}},
            refs=("dcid:SV_A",),
            code_systems=("crsPurpose",),
        )

    def test_a_ref_missing_from_the_lookup_entirely_refuses(self):
        try:
            refuse_decode_gaps(
                lookup={"dcid:SV_A": {"crsPurpose": "Basic health care"}},
                refs=("dcid:SV_A", "dcid:SV_ghost"),
                code_systems=("crsPurpose",),
            )
        except RollupNotSummableError as exc:
            assert exc.axis == "stat_var"
            assert exc.precondition == "index_gap"
            assert "dcid:SV_ghost" in str(exc)
        else:
            raise AssertionError("expected RollupNotSummableError")

    def test_a_ref_present_but_missing_one_code_system_cell_refuses(self):
        # The ref has a `crsPurpose` cell but lacks `crsTypeOfFinance`.
        try:
            refuse_decode_gaps(
                lookup={"dcid:SV_A": {"crsPurpose": "Basic health care"}},
                refs=("dcid:SV_A",),
                code_systems=("crsPurpose", "crsTypeOfFinance"),
            )
        except RollupNotSummableError as exc:
            assert exc.precondition == "index_gap"
            assert "crsTypeOfFinance" in str(exc)
        else:
            raise AssertionError("expected RollupNotSummableError")


class TestYieldsGrammarFrame:
    """The sum yields a grammar frame when the frame decodes a summable axis and every decoded
    axis the sum leaves alone holds one value across the resolved members. A summable axis named
    in `by` stays on that frame as a grain column (`kept_axes`)."""

    def test_by_keeping_a_decoded_axis_still_yields_a_frame_that_keeps_it(self):
        declarations = {d.code_system: d for d in _DECLARATIONS}
        assert yields_grammar_frame(
            decoded_code_systems=("crsPurpose", "crsTypeOfFinance"),
            declarations=declarations,
            lookup={},
        )
        assert kept_axes(
            by=["time_period", "crsPurpose", "crsCooperationModality"],
            decoded_code_systems=("crsPurpose", "crsTypeOfFinance"),
            declarations=declarations,
        ) == ("crsPurpose",)

    def test_nothing_decoded_at_all_never_yields_a_frame(self):
        # `stat_var` joins a collapse only when at least one CRS axis is decoded.
        assert not yields_grammar_frame(
            decoded_code_systems=(),
            declarations={d.code_system: d for d in _DECLARATIONS},
            lookup={},
        )

    def test_an_unsummed_axis_holding_one_value_yields_a_frame(self):
        # Every member carries the same `futureCodeSystem` value, so the column the sum
        # leaves alone is constant and the rows are one series per entity tuple.
        assert yields_grammar_frame(
            decoded_code_systems=("crsPurpose", "crsTypeOfFinance", "futureCodeSystem"),
            declarations={d.code_system: d for d in _DECLARATIONS},
            lookup={
                "dcid:SV_A": {"crsPurpose": "Health", "futureCodeSystem": "One"},
                "dcid:SV_B": {"crsPurpose": "Education", "futureCodeSystem": "One"},
            },
        )

    def test_an_unsummed_axis_holding_two_values_yields_no_frame(self):
        # The sum groups by `futureCodeSystem`, so two values leave two series per entity
        # tuple and the rows are no grammar frame.
        assert not yields_grammar_frame(
            decoded_code_systems=("crsPurpose", "crsTypeOfFinance", "futureCodeSystem"),
            declarations={d.code_system: d for d in _DECLARATIONS},
            lookup={
                "dcid:SV_A": {"crsPurpose": "Health", "futureCodeSystem": "One"},
                "dcid:SV_B": {"crsPurpose": "Health", "futureCodeSystem": "Two"},
            },
        )


_ONE_VALUE = {
    "dcid:SV_A": {"crsPurpose": "Health", "futureCodeSystem": "One"},
    "dcid:SV_B": {"crsPurpose": "Education", "futureCodeSystem": "One"},
}
_TWO_VALUES = {
    "dcid:SV_A": {"crsPurpose": "Health", "futureCodeSystem": "One"},
    "dcid:SV_B": {"crsPurpose": "Health", "futureCodeSystem": "Two"},
}


@pytest.mark.parametrize(
    ("decoded", "lookup", "components", "refusal"),
    [
        pytest.param(("crsPurpose", "futureCodeSystem"), _ONE_VALUE, False, None, id="frame"),
        pytest.param(
            ("crsPurpose", "futureCodeSystem"),
            _TWO_VALUES,
            False,
            "unsummed_axis_values",
            id="unsummed_axis_values",
        ),
        pytest.param(("futureCodeSystem",), _ONE_VALUE, False, "no_summable_axis", id="no_axis"),
        pytest.param(("futureCodeSystem",), _ONE_VALUE, True, None, id="components"),
        pytest.param(
            ("futureCodeSystem",),
            _TWO_VALUES,
            True,
            "unsummed_axis_values",
            id="components_unsummed_axis_values",
        ),
    ],
)
def test_a_frame_layout_sum_refuses_exactly_when_it_yields_no_grammar_frame(
    decoded: tuple[str, ...],
    lookup: dict[str, dict[str, str]],
    components: bool,
    refusal: str | None,
) -> None:
    declarations = {d.code_system: d for d in _DECLARATIONS}

    def refused() -> str | None:
        try:
            refuse_frameless_sum(
                decoded_code_systems=decoded,
                declarations=declarations,
                lookup=lookup,
                components=components,
            )
        except RollupNotSummableError as exc:
            return exc.precondition
        return None

    assert refused() == refusal
    assert (refusal is None) is yields_grammar_frame(
        decoded_code_systems=decoded,
        declarations=declarations,
        lookup=lookup,
        components=components,
    )


class TestContributingDcids:
    def test_zero_row_members_are_absent_even_when_the_column_has_other_rows(self):
        table = _table(
            (
                ("dcid:SV_A", "country/USA", "country/KEN", "2022", 10.0),
                ("dcid:SV_A", "country/USA", "country/TZA", "2022", 3.0),
                ("dcid:SV_B", "country/USA", "country/KEN", "2022", 5.0),
            )
        )
        assert contributing_dcids(table) == frozenset({"dcid:SV_A", "dcid:SV_B"})

    def test_no_stat_var_column_at_all_is_empty(self):
        table = Table(columns=("value",), rows=((10.0,),))
        assert contributing_dcids(table) == frozenset()

    def test_no_rows_at_all_is_empty(self):
        assert contributing_dcids(_table(())) == frozenset()


_HEALTH_GRANT = _statvar(
    "HealthGrant",
    constraint_properties={
        "crsPurpose": _PURPOSE_HEALTH.dcid,
        "crsTypeOfFinance": _FINANCE_GRANT.dcid,
    },
)
_MALARIA_GRANT = _statvar(
    "MalariaGrant",
    constraint_properties={
        "crsPurpose": _PURPOSE_MALARIA.dcid,
        "crsTypeOfFinance": _FINANCE_GRANT.dcid,
    },
)
_RESOLVED = ("dcid:HealthGrant", "dcid:MalariaGrant")


def _profile(
    *, stat_vars: int = 2, periods: int | None = 5, within: bool | None = True
) -> OutputProfile:
    """A stored profile of a frame of `stat_vars` StatVars, 3 providers, 4 recipients and
    `periods` periods, its StatVars all within the trace when `within`."""
    return OutputProfile(
        schema_version=1,
        rows=1_000,
        columns=(
            ColumnProfile(name="stat_var", kind="grain", droppable=False, distinct=stat_vars),
            ColumnProfile(name="financingProvider", kind="role", droppable=False, distinct=3),
            ColumnProfile(name="financingRecipient", kind="role", droppable=False, distinct=4),
            ColumnProfile(name="time_period", kind="grain", droppable=False, distinct=periods),
            ColumnProfile(name="value", kind="value", droppable=False, distinct=None),
            ColumnProfile(name="unit", kind="unit", droppable=False, distinct=7),
        ),
        pivots=(),
        enrichments=(),
        stat_vars_within_trace=within,
    )


class TestRecordedFoldGroups:
    """`recorded_fold_groups` bounds a sum's groups by the frame's recorded distinct counts,
    times the code tuples the kept axes hold, at most the frame's rows."""

    @pytest.mark.parametrize(
        ("by", "rows", "profile", "resolved", "groups"),
        [
            # One finance code kept, or an undecoded StatVar's empty cell: 2 tuples, times 3
            # providers, 4 recipients and 5 periods. The unit passes through.
            pytest.param(["crsTypeOfFinance"], 10_000, _profile(), _RESOLVED, 120, id="few-groups"),
            # Two purposes and an empty cell are 3 tuples, held to the frame's 2 StatVars.
            pytest.param(
                ["crsPurpose"],
                10_000,
                _profile(),
                _RESOLVED,
                120,
                id="tuples-at-most-the-stat-vars",
            ),
            pytest.param(
                ["crsPurpose"], 50, _profile(), _RESOLVED, 50, id="many-groups-at-most-the-rows"
            ),
            # The traced StatVar decodes no code system, so the frame's one StatVar bounds the
            # tuples: 1, times 3 providers, 4 recipients and 5 periods.
            pytest.param(
                ["crsPurpose"],
                10_000,
                _profile(stat_vars=1),
                ("dcid:Unindexed",),
                60,
                id="nothing-decoded-at-the-frame-s-stat-vars",
            ),
        ],
    )
    def test_the_recorded_counts_bound_the_groups(self, by, rows, profile, resolved, groups):
        index = _index(statvars=(_HEALTH_GRANT, _MALARIA_GRANT))

        bounded = recorded_fold_groups(
            by=by,
            levels=None,
            rows=rows,
            profile=profile,
            resolved_stat_var_refs=resolved,
            index=index,
        )

        assert bounded == groups

    @pytest.mark.parametrize(
        ("by", "profile", "resolved"),
        [
            pytest.param(["crsPurpose"], _profile(periods=None), _RESOLVED, id="no-period-count"),
            pytest.param(["stat_var"], _profile(), _RESOLVED, id="by-keeps-stat-var"),
        ],
    )
    def test_records_that_bound_no_count_give_the_rows(self, by, profile, resolved):
        index = _index(statvars=(_HEALTH_GRANT, _MALARIA_GRANT))

        bounded = recorded_fold_groups(
            by=by,
            levels=None,
            rows=10_000,
            profile=profile,
            resolved_stat_var_refs=resolved,
            index=index,
        )

        assert bounded == 10_000

    @pytest.mark.parametrize(
        ("within", "groups"),
        [
            # The three traced StatVars decode to one purpose, or to an empty cell: 2 tuples.
            pytest.param(True, 120, id="within-the-trace-at-the-traced-tuples"),
            # The frame's 3 StatVars, some outside the trace, may decode to 3 purposes.
            pytest.param(False, 180, id="outside-the-trace-at-the-frame-s-stat-vars"),
            pytest.param(None, 180, id="recorded-before-the-flag-at-the-frame-s-stat-vars"),
        ],
    )
    def test_a_frame_whose_stat_vars_leave_the_trace_is_bounded_by_its_stat_vars(
        self, within, groups
    ):
        """A trace of three health StatVars decodes to fewer tuples than the frame's three
        StatVars, which, outside the trace, can each name another purpose. Only a profile that
        records its StatVars within the trace takes the trace's tuples."""
        traced = tuple(
            _statvar(f"Health{i}", constraint_properties={"crsPurpose": _PURPOSE_HEALTH.dcid})
            for i in range(3)
        )
        index = _index(statvars=(*traced, _MALARIA_GRANT))

        bounded = recorded_fold_groups(
            by=["crsPurpose"],
            levels=None,
            rows=10_000,
            profile=_profile(stat_vars=3, within=within),
            resolved_stat_var_refs=tuple(f"dcid:{row.dcid}" for row in traced),
            index=index,
        )

        assert bounded == groups


_NORTH = "provenance/LedgerNorth"
_SOUTH = "provenance/LedgerSouth"
_EAST = "provenance/LedgerEast"
# The overlap policy the checks below count under: a reporter outside it counts as none.
_OVERLAPPING = frozenset({_NORTH, _SOUTH, _EAST})


def _reporter_check(
    rows: list[tuple[str, str, str, str | None]],
    *,
    members: tuple[str, ...],
    reads_zero: bool = True,
) -> ReporterCheck:
    """A check over `rows` of `(StatVar, recipient, year, reporting organisation)`, expecting
    every one of `members` in each total, and reading a missing member as zero in every year
    when `reads_zero`, else in none."""
    check = ReporterCheck(
        cell_columns=("financingRecipient", "time_period"),
        members=members,
        lookup={},
        kept_code_systems=(),
        reads_zero=lambda provenance, year: reads_zero,
        overlapping=_OVERLAPPING,
    )
    stat_vars, recipients, years, reporters = (list(column) for column in zip(*rows, strict=True))
    check.note(
        pa.array(stat_vars, pa.string()),
        pa.array(reporters, pa.string()),
        pa.table({"financingRecipient": recipients, "time_period": years}),
    )
    return check


class TestReporterCheck:
    @pytest.mark.parametrize(
        ("rows", "summed", "framed"),
        [
            pytest.param(
                [
                    ("dcid:A", "country/KEN", "2022", _NORTH),
                    ("dcid:B", "country/KEN", "2022", None),
                ],
                0,
                1,
                id="null-reporter-mixes-with-none",
            ),
            pytest.param(
                [
                    ("dcid:A", "country/KEN", "2022", _NORTH),
                    ("dcid:B", "country/KEN", "2022", _SOUTH),
                    ("dcid:A", "country/UGA", "2022", _EAST),
                ],
                2,
                3,
                id="non-mixing-reporter-uncounted",
            ),
            pytest.param(
                [
                    ("dcid:A", "country/KEN", "2022", _NORTH),
                    ("dcid:A", "country/UGA", "2022", _SOUTH),
                ],
                0,
                2,
                id="one-reporter-per-total",
            ),
            pytest.param(
                [
                    ("dcid:A", "country/KEN", "2022", _NORTH),
                    ("dcid:A", "country/UGA", "2022", "provenance/Elsewhere"),
                ],
                0,
                1,
                id="a-reporter-outside-the-policy-counts-as-none",
            ),
        ],
    )
    def test_summed_reporters_counts_the_reporters_of_mixing_totals(self, rows, summed, framed):
        """`framed_reporters` counts the overlap policy's members the noted rows name, by the
        rule every count reads (`named_reporters`), whether or not a total mixes them."""
        check = _reporter_check(rows, members=("dcid:A", "dcid:B"), reads_zero=True)

        assert (check.summed_reporters(), check.framed_reporters()) == (summed, framed)

    @pytest.mark.parametrize("reads_zero", [True, False], ids=["reads-zero", "reads-unknown"])
    def test_only_a_refused_total_is_read_into_python(self, monkeypatch, reads_zero):
        """Of 20,000 recipients' totals, Kenya's 2022 total alone lacks member B. The check
        finds and judges it in Arrow, and Python reads that total's one row only to name it
        when its absence reads unknown and the check refuses."""
        rows = [
            (stat_var, f"country/R{i}", year, reporter)
            for i in range(20_000)
            for year in ("2021", "2022")
            for stat_var, reporter in (("dcid:A", _NORTH), ("dcid:B", _SOUTH))
        ]
        rows += [
            ("dcid:A", "country/KEN", "2021", _NORTH),
            ("dcid:B", "country/KEN", "2021", _SOUTH),
            ("dcid:A", "country/KEN", "2022", _NORTH),
        ]
        check = _reporter_check(rows, members=("dcid:A", "dcid:B"), reads_zero=reads_zero)
        read: list[int] = []
        python_rows = reporter_checks._python_rows

        def counting(table: pa.Table) -> list[dict[str, object]]:
            read.append(table.num_rows)
            return python_rows(table)

        monkeypatch.setattr(reporter_checks, "_python_rows", counting)

        if reads_zero:
            check.refuse_unknown_absence()
        else:
            with pytest.raises(RollupNotSummableError) as refused:
                check.refuse_unknown_absence()
            assert refused.value.precondition == "missing_members"
            assert "'dcid:B'" in str(refused.value)
            assert "country/KEN" in str(refused.value)

        assert read == ([] if reads_zero else [1])


_CELLS = ("financingProvider", "financingRecipient", "time_period")
_ROLE_NAMES = RoleNames(donor="financingProvider", recipient="financingRecipient")


def _member_coverage(
    series: list[tuple[str, str, str, list[int]]],
    *,
    role_names: dict[str, RoleNames] | None = None,
) -> CoverageIndex:
    """The release coverage of `series`, each `(StatVar, recipient, member provenance, years)`
    from the USA, a facet per member, every StatVar under `_ROLE_NAMES` unless `role_names`
    names its own."""
    table, horizon = coverage_table(
        [(v, f"facet{p[-5:]}", "country/USA", to, years) for v, to, p, years in series]
    )
    return CoverageIndex(
        table,
        role_names if role_names is not None else {s[0]: _ROLE_NAMES for s in series},
        {
            f"facet{p[-5:]}": FacetMetadata(provenance_id=p, observation_period="P1Y")
            for p in (_NORTH, _SOUTH)
        },
        horizon=horizon,
    )


def _release_coverage(
    series: list[tuple[str, str, str, str, list[int]]],
    *,
    provenances: dict[str, str | None],
    role_names: dict[str, RoleNames],
) -> CoverageIndex:
    """The release coverage of `series`, each `(StatVar, donor, recipient, facet, years)`,
    each facet naming its provenance in `provenances`, None for a facet with no metadata."""
    table, horizon = coverage_table(
        [(v, facet, donor, to, years) for v, donor, to, facet, years in series]
    )
    return CoverageIndex(
        table,
        role_names,
        {
            facet: FacetMetadata(provenance_id=provenance, observation_period="P1Y")
            for facet, provenance in provenances.items()
            if provenance is not None
        },
        horizon=horizon,
    )


_HEALTH_ROW = {
    "stat_var": "dcid:SV_health",
    "reporter": _NORTH,
    "financingProvider": "country/USA",
    "financingRecipient": "country/KEN",
    "time_period": "2022",
}


def _covered_check(
    index: CoverageIndex,
    rows: list[dict[str, str]],
    *,
    members: tuple[str, ...],
    cells: tuple[str, ...] = _CELLS,
) -> ReporterCheck:
    """A check over `rows`, each a row's cells with its `stat_var` and `reporter`, reading a
    missing member as zero only in the years its provenance holds in `index`."""

    def reads_zero(provenance: str | None, year: int | None) -> bool:
        return provenance is not None and year in index.provenance_years(provenance)

    check = ReporterCheck(
        cell_columns=cells,
        members=members,
        lookup={},
        kept_code_systems=(),
        reads_zero=reads_zero,
        coverage=MemberCoverage(index=lambda: index),
        member_provenances=(_NORTH, _SOUTH),
        overlapping=_OVERLAPPING,
    )
    check.note(
        pa.array([row["stat_var"] for row in rows], pa.string()),
        pa.array([row["reporter"] for row in rows], pa.string()),
        pa.table({cell: [row[cell] for row in rows] for cell in cells}),
    )
    return check


class TestReporterCheckOverCoverage:
    @pytest.mark.parametrize(
        "cells",
        [_CELLS, ("financingProvider", "financingRecipient", "channel", "time_period")],
        ids=["coverage-roles", "extra-role-column"],
    )
    def test_a_role_column_coverage_records_none_for_matches_any_value(self, cells):
        """South files malaria to Kenya in 2021 alone, so Kenya's 2022 total, which holds
        North's health row, is unknown. A cell column coverage records no role in matches
        any value, so the extra column leaves South the series' filer."""
        index = _member_coverage(
            [
                ("SV_health", "country/KEN", _NORTH, [2022]),
                ("SV_malaria", "country/KEN", _SOUTH, [2021]),
            ]
        )
        row = {
            "stat_var": "dcid:SV_health",
            "reporter": _NORTH,
            "financingProvider": "country/USA",
            "financingRecipient": "country/KEN",
            "channel": "channel/X",
            "time_period": "2022",
        }
        check = _covered_check(
            index, [row], members=("dcid:SV_health", "dcid:SV_malaria"), cells=cells
        )

        with pytest.raises(RollupNotSummableError) as refused:
            check.refuse_unknown_absence()

        assert refused.value.precondition == "missing_members"
        assert "'dcid:SV_malaria'" in str(refused.value)

    def test_a_member_coverage_holds_without_role_names_reads_unknown(self):
        """North holds 2022, so a never-published malaria series would read zero, but the
        coverage holds malaria with no role names, so its place is unknown and the total
        refuses."""
        index = _member_coverage(
            [
                ("SV_health", "country/KEN", _NORTH, [2022]),
                ("SV_malaria", "country/UGA", _NORTH, [2022]),
            ],
            role_names={"SV_health": _ROLE_NAMES},
        )
        row = {
            "stat_var": "dcid:SV_health",
            "reporter": _NORTH,
            "financingProvider": "country/USA",
            "financingRecipient": "country/KEN",
            "time_period": "2022",
        }

        with pytest.raises(RollupNotSummableError) as refused:
            _covered_check(
                index, [row], members=("dcid:SV_health", "dcid:SV_malaria")
            ).refuse_unknown_absence()

        assert "'dcid:SV_malaria'" in str(refused.value)

    @pytest.mark.parametrize(
        ("expected", "observed"),
        [(2, 1), (64, 1), (8, 5), (64, 5)],
        ids=["2-series", "64-series", "8-series-spread", "64-series-spread"],
    )
    def test_the_check_reads_only_counts_and_observed_series(self, monkeypatch, expected, observed):
        """Every expected series is filed at each of 200 recipients, the unobserved ones in
        2021 alone, and each recipient's 2022 total holds `observed` of them in rotation,
        whose filer holds 2022, so every total reads zero. The index returns one count row
        per recipient and filer and one filer per observed series, the filed absences hold
        one row per total and filer, and no coverage row is listed, however many series are
        expected."""
        members = tuple(f"dcid:V{i}" for i in range(expected))
        filer = {i: _NORTH if i % 2 == 0 else _SOUTH for i in range(200)}
        held = {i: {(observed * i + k) % expected for k in range(observed)} for i in range(200)}
        index = _member_coverage(
            [
                (
                    m.removeprefix("dcid:"),
                    f"country/R{i}",
                    filer[i],
                    [2021, 2022] if j in held[i] else [2021],
                )
                for i in range(200)
                for j, m in enumerate(members)
            ]
        )
        rows = [
            {
                "stat_var": members[j],
                "reporter": filer[i],
                "financingProvider": "country/USA",
                "financingRecipient": f"country/R{i}",
                "time_period": "2022",
            }
            for i in range(200)
            for j in sorted(held[i])
        ]
        sizes: dict[str, list[int]] = {"counts": [], "observed": [], "absences": [], "listed": []}
        filers, absences, listed = (
            CoverageIndex.series_filers,
            ReporterCheck._filed_absences,
            CoverageIndex.series_provenances,
        )

        def recording_filers(self, **kwargs):
            found = filers(self, **kwargs)
            sizes["counts"].append(found.counts.num_rows)
            sizes["observed"].append(found.observed.num_rows)
            return found

        def recording_absences(self, located):
            found = absences(self, located)
            sizes["absences"].append(found.num_rows)
            return found

        def recording_listed(self, **kwargs):
            found = listed(self, **kwargs)
            sizes["listed"].append(found.num_rows)
            return found

        monkeypatch.setattr(CoverageIndex, "series_filers", recording_filers)
        monkeypatch.setattr(ReporterCheck, "_filed_absences", recording_absences)
        monkeypatch.setattr(CoverageIndex, "series_provenances", recording_listed)

        _covered_check(index, rows, members=members).refuse_unknown_absence()

        assert sizes == {
            "counts": [200],
            "observed": [200 * observed],
            "absences": [200],
            "listed": [],
        }

    @pytest.mark.parametrize(
        ("facet_provenance", "refuses"),
        [(None, True), ("provenance/Elsewhere", False)],
        ids=["unnamed-facet-refuses", "non-member-ignored"],
    )
    def test_a_series_filed_under_a_facet_naming_no_provenance_reads_unknown(
        self, facet_provenance, refuses
    ):
        """North holds 2022, so a malaria series no member files would read zero. A facet
        naming no provenance files malaria at Kenya, so its publisher is unknown and the
        total refuses. A facet naming a provenance outside the members is ignored."""
        index = _release_coverage(
            [
                ("SV_health", "country/USA", "country/KEN", "north", [2022]),
                ("SV_malaria", "country/USA", "country/KEN", "other", [2022]),
            ],
            provenances={"north": _NORTH, "other": facet_provenance},
            role_names={"SV_health": _ROLE_NAMES, "SV_malaria": _ROLE_NAMES},
        )
        check = _covered_check(index, [_HEALTH_ROW], members=("dcid:SV_health", "dcid:SV_malaria"))

        if not refuses:
            check.refuse_unknown_absence()
            return
        with pytest.raises(RollupNotSummableError) as refused:
            check.refuse_unknown_absence()
        assert refused.value.precondition == "missing_members"
        assert "'dcid:SV_malaria'" in str(refused.value)

    def test_a_statvar_lacking_a_role_column_matches_any_value_in_it(self):
        """Malaria records no recipient, so the cell's recipient column matches any value.
        South files malaria from the USA in 2021 alone, so Kenya's 2022 total, which holds
        North's health row, is unknown."""
        index = _release_coverage(
            [
                ("SV_health", "country/USA", "country/KEN", "north", [2022]),
                ("SV_malaria", "country/USA", ABSENT_ENTITY, "south", [2021]),
            ],
            provenances={"north": _NORTH, "south": _SOUTH},
            role_names={
                "SV_health": _ROLE_NAMES,
                "SV_malaria": RoleNames(donor="financingProvider", recipient=None),
            },
        )

        with pytest.raises(RollupNotSummableError) as refused:
            _covered_check(
                index, [_HEALTH_ROW], members=("dcid:SV_health", "dcid:SV_malaria")
            ).refuse_unknown_absence()

        assert refused.value.precondition == "missing_members"
        assert "'dcid:SV_malaria'" in str(refused.value)

    def test_a_statvar_filed_at_two_values_of_an_uncelled_role_counts_once(self):
        """The cells hold no donor column, so North's health series from the USA and from
        France are one series at Kenya. Kenya's 2022 total holds it, from South, so North
        files no absent member there, though North holds 2021 alone. The never-published
        malaria reads zero because South holds 2022."""
        index = _release_coverage(
            [
                ("SV_health", "country/USA", "country/KEN", "north", [2021]),
                ("SV_health", "country/FRA", "country/KEN", "north", [2021]),
                ("SV_health", "country/USA", "country/UGA", "south", [2022]),
            ],
            provenances={"north": _NORTH, "south": _SOUTH},
            role_names={"SV_health": _ROLE_NAMES},
        )
        row = {
            "stat_var": "dcid:SV_health",
            "reporter": _SOUTH,
            "financingRecipient": "country/KEN",
            "time_period": "2022",
        }

        _covered_check(
            index,
            [row],
            members=("dcid:SV_health", "dcid:SV_malaria"),
            cells=("financingRecipient", "time_period"),
        ).refuse_unknown_absence()

    def test_the_coverage_read_is_bound_to_the_totals_roles(self, monkeypatch):
        """An expected member the coverage does not hold leaves the read bound to the short
        total's recipient."""
        index = _member_coverage([("SV_health", "country/KEN", _NORTH, [2022])])
        bounds: list[object] = []
        filers = CoverageIndex.series_filers

        def recording(self, **kwargs):
            bounds.append(kwargs["bound"])
            return filers(self, **kwargs)

        monkeypatch.setattr(CoverageIndex, "series_filers", recording)
        row = {
            "stat_var": "dcid:SV_health",
            "reporter": _NORTH,
            "financingProvider": "country/USA",
            "financingRecipient": "country/KEN",
            "time_period": "2022",
        }

        _covered_check(
            index, [row], members=("dcid:SV_health", "dcid:SV_never")
        ).refuse_unknown_absence()

        assert bounds == [
            {"donor": frozenset({"country/USA"}), "recipient": frozenset({"country/KEN"})}
        ]
