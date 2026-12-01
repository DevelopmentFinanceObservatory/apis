"""Tests the groupby door's axis checks, StatVar collision refusal, and grammar-frame rules.
A synthetic non-summable code system covers a declaration no live CRS system uses.
"""

from __future__ import annotations

import pytest

from code_index import CodeIndex, CodeRow, CodeSystemDeclaration, IndexStamp
from code_index.types import StatVarRow
from datasets_api.groupby import (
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
from materialise.profile import ColumnProfile, OutputProfile
from materialise.reshape import RollupNotSummableError, Table
from materialise.roles import KNOWN_ROLE_NAMES

_STAMP = IndexStamp(
    graph_endpoint="https://example.test/core/api",
    exported_at="2026-09-09T00:00:00Z",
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
