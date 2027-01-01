"""An average over years that counts a year with no recorded aid as zero (`absent_years`)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from typing import Any, cast

import pytest

from dfo_analysis_engine.definition.lines import Lines
from dfo_analysis_engine.refusal import AnalysisRefused, RefusalCode
from dfo_apis.datasets.analysis.builds import absent_years
from dfo_apis.datasets.analysis.builds.absent_years import runs, with_codes, years_in
from dfo_apis.datasets.analysis.builds.findings import (
    NewerPeriod,
    years_lacking,
)
from dfo_apis.datasets.analysis.builds.plan import compute_plan
from dfo_apis.datasets.analysis.builds.reader_words import Sides
from dfo_apis.datasets.analysis.builds.resolved_periods import Recorded, resolution
from dfo_apis.datasets.analysis.builds.stored_inputs import InputUnreadable
from dfo_apis.datasets.analysis.builds.stored_versions import StoredVersions
from dfo_apis.datasets.analysis.builds.tree import InputVersion, calculation_plan
from dfo_apis.datasets.execution.step_refusals import step_refusal_detail
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.code_index.model.declarations import DAC2A
from dfo_data_tools.indexes.series_coverage.schema import RoleNames
from tests.apis.datasets._frame_chunks import frame_of_rows
from tests.apis.datasets.analysis.builds._inputs import OwnInputs, no_store, warnings_of
from tests.apis.datasets.analysis.builds.test_ops_decompile import (
    _canonical as canonical_definition,
)
from tests.apis.datasets.support.stand_ins import version_stand_in
from tests.apis.search.support._fake_coverage import build_coverage_index
from tests.apis.v2.support import facts_of, schema_errors
from tests.data_tools.indexes.code_index.support import INDEX_FIXTURE, load_index
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import documenting

_A = InputVersion(dataset_id="spec_" + "a" * 32, version_id="cv_" + "a" * 32)
_NET = "Amount_FinancialFlow_Net_Disbursement_DAC2aAidType206_Nominal"
_LOANS = "Amount_FinancialFlow_Net_Disbursement_DACTypeOfFinanceNonGrants_DAC2aAidType218_Nominal"
_CREDITOR = (
    "Amount_FinancialFlow_Gross_Disbursement_CRSTypeOfFlow10_CRSTypeOfFinance110"
    "_CRSCooperationModalityA01_CRSPurposeCode11330_Nominal"
)
_GROSS = "Amount_FinancialFlow_Gross_Disbursement_DAC2aAidType206_Nominal"
_FRA, _DEU, _KOR = "country/FRA", "country/DEU", "country/KOR"
_AGO, _KEN = "country/AGO", "country/KEN"
_FIVE = {"kind": "range", "from": 2018, "to": 2022}
_MEAN = {"as": "m", "op": "aggregate", "by": "recipient", "period": "all", "operation": "mean"}
_RANK = {"as": "m", "op": "rank", "by": "value", "period": _FIVE, "operation": "mean"}
_RANK["period"] = {"from": 2018, "to": 2022}

_PURPOSES = ("11330", "15110")

type _Row = tuple[str, str, int, float]

# Angola has a row for two of the five years, as France's health aid to it does.
_ROWS: list[_Row] = [
    *((_FRA, _KEN, year, 10.0) for year in range(2018, 2023)),
    (_FRA, _AGO, 2019, 10.0),
    (_FRA, _AGO, 2021, 2.0),
]
_REPORTED = {(_FRA, _NET): range(2010, 2023)}


@dataclass(kw_only=True)
class _Aid(OwnInputs, StoredVersions):
    rows_held: Sequence[_Row] = ()
    definition: Mapping[str, Any] | None = None
    variable: str = _NET
    facts: Mapping[str, Any] | None = None
    of_release: bool = True
    donor: str = "financingProvider"

    def version(self, version_id: str) -> Any:
        ref = {"ref": f"dcid:{self.variable}"}
        return version_stand_in(
            dataset_id=_A.dataset_id,
            version_id=version_id,
            inputs={},
            facts=facts_of(**(self.facts or {})),
            manifest={"trace": {"resolved_stat_vars": [ref]}},
        )

    def has_rows_of_release(self, version: Any) -> bool:
        return self.of_release

    def rows(self, version: Any) -> int:
        return len(self.rows_held)

    def _definition(self, dataset_id: str) -> Mapping[str, Any]:
        assert self.definition is not None
        return self.definition

    def unstated_parties(self, version: Any) -> tuple[str, ...]:
        return ()

    def stored_frame(self, version: Any) -> Any:
        columns = ("stat_var", self.donor, "financingRecipient", "time_period", "value")
        return frame_of_rows(
            (*columns, "provenance", "unit"),
            [
                (f"dcid:{self.variable}", *row[:2], str(row[2]), row[3], "p", "USD")
                for row in self.rows_held
            ],
        )


class _Index:
    """`held`, with the rows `statvars` alone."""

    def __init__(self, held: Any, *, statvars: tuple[Any, ...]) -> None:
        self.held, self.statvars = held, statvars

    def __getattr__(self, name: str) -> Any:
        return getattr(self.held, name)

    def statvar_by_dcid(self, dcid: str) -> Any:
        return next((row for row in self.statvars if row.dcid == dcid), None)


def _source(
    rows: Sequence[_Row],
    reported: Mapping[tuple[str, str], Sequence[int]],
    *,
    provider: Sequence[str] = (_FRA,),
    window: Mapping[str, Any] = _FIVE,
    **changes: Any,
) -> _Aid:
    index = build_coverage_index(
        [
            (variable, f"f{number}", donor, _KEN, list(years))
            for number, ((donor, variable), years) in enumerate(reported.items())
        ],
        role_names=dict.fromkeys(
            (variable for _, variable in reported),
            RoleNames(donor="financingProvider", recipient="financingRecipient"),
        ),
    )
    definition = {
        "identity_version": 2,
        "shape": {"variable": _NET},
        "roles": {"provider": list(provider)} if provider else {},
        "window": dict(window),
    }
    return replace(
        _Aid(
            stored_inputs=no_store(),
            reads={},
            enrichment=cast(Any, None),
            groupby_index=current_release().views.code_index,
            coverage=lambda: index,
            rows_held=rows,
            definition={key: value for key, value in definition.items() if value != {}},
        ),
        **changes,
    )


def _run(source: _Aid, *steps: Mapping[str, Any], keys: Sequence[str] = ("provider", "recipient")):
    """The figures of the last step by member, and the warnings about years."""
    evaluation, warnings, read = _evaluated(source, *steps, keys=keys)
    member = next(
        (
            name
            for name in ("financingRecipient", "financingProvider")
            if name in evaluation.frame.columns
        ),
        None,
    )
    figures = {
        row[member] if member else None: pytest.approx(row["value"])
        for row in evaluation.frame.table.to_pylist()
    }
    return figures, warnings, read


def _evaluated(
    source: _Aid, *steps: Mapping[str, Any], keys: Sequence[str] = ("provider", "recipient")
):
    named: list[dict[str, Any]] = []
    for step in steps:
        named.append({"input": named[-1]["as"] if named else "a", **step})
    definition = canonical_definition(
        {"identity_version": 2, "inputs": {"a": _A.dataset_id}, "steps": named}
    )
    slots = frozenset(keys) - {"provider", "recipient"}
    lines = {"a": Lines(keys=frozenset(keys), slots=slots, base=True)}
    read = source.reading(definition)
    computed = compute_plan(
        calculation_plan(definition, versions={"a": _A}, lines=lines),
        source=read,
        memberships=read.memberships,
    )
    evaluation = computed.evaluation
    warnings = warnings_of(
        years_lacking(evaluation, definition=definition, lines=lines),
        sides=Sides(definition["steps"], {}),
        fields={_AGO: {"label": _AGO}},
    )
    for warning in warnings:
        assert not schema_errors("Warning", warning)
    return evaluation, warnings, read


@pytest.mark.parametrize("step", [_MEAN, _RANK], ids=["average", "ranking"])
def test_a_year_with_no_recorded_aid_counts_as_zero_in_an_average(step):
    figures, [warning], _ = _run(_source(_ROWS, _REPORTED), step)

    assert figures == {_KEN: 10.0, _AGO: 12 / 5}
    params = warning["params"]
    assert params["counted_as_zero"] is True
    named = params.get("combinations") or [params["members"]]
    assert [key[-1]["id"] for key in named] == [_AGO]
    assert (params["years"], params["years_present"]) == (5, 5)


@pytest.mark.parametrize("step", [_MEAN, _RANK], ids=["by-recipient", "ranking"])
def test_the_lowest_year_is_one_without_recorded_aid(step):
    figures, [warning], _ = _run(_source(_ROWS, _REPORTED), {**step, "operation": "min"})

    assert figures == {_KEN: 10.0, _AGO: 0.0}
    assert warning["params"]["counted_as_zero"] is True


def test_a_ranking_counts_no_year_its_input_did_not_ask_for():
    longer = {**_RANK, "period": {"from": 2010, "to": 2022}}

    figures, [zeros, short], _ = _run(_source(_ROWS, _REPORTED), longer)

    assert figures == {_KEN: 10.0, _AGO: 12 / 5}
    assert zeros["params"]["counted_as_zero"] is True
    for warning in (zeros, short):
        assert (warning["params"]["years"], warning["params"]["years_present"]) == (13, 5)


_UGA, _TZA = "country/UGA", "country/TZA"
_CHANGE = {"as": "c", "op": "growth", "period": {"from": 2018, "to": 2022}}
# Uganda has a row in the last year alone, Tanzania in the first.
_CHANGED = [*_ROWS, (_FRA, _UGA, 2022, 10.0), (_FRA, _TZA, 2018, 10.0)]


@pytest.mark.parametrize(
    "before",
    [(), ({"as": "t", "op": "aggregate", "by": ["recipient", "period"], "operation": "sum"},)],
    ids=["rows", "totals"],
)
@pytest.mark.parametrize(
    ("operation", "changes"),
    [
        ("difference", {_KEN: 0.0, _AGO: 0.0, _UGA: 10.0, _TZA: -10.0}),
        ("relative", {_KEN: 0.0, _TZA: -1.0}),
    ],
)
def test_a_change_counts_a_year_with_no_recorded_aid_as_zero(operation, changes, before):
    step = {**_CHANGE, "operation": operation}

    figures, warnings, _ = _run(_source(_CHANGED, _REPORTED), *before, step)

    assert figures == changes
    assert {
        params["zero_year"]: [
            key[-1]["id"]
            for key in params.get("combinations") or [[each] for each in params["members"]]
        ]
        for params in (warning["params"] for warning in warnings)
    } == {2018: [_AGO, _UGA], 2022: [_AGO, _TZA]}


def test_a_change_counts_no_year_the_donor_did_not_report():
    source = _source(_CHANGED, {(_FRA, _NET): range(2019, 2023)})

    figures, [warning], _ = _run(source, {**_CHANGE, "operation": "difference"})

    assert figures == {_KEN: 0.0, _TZA: -10.0}
    assert warning["params"]["zero_year"] == 2022


_LATEST = {"as": "l", "op": "rank", "by": "value", "period": "latest", "limit": "all"}
_KEPT = {
    "as": "k",
    "op": "filter",
    "where": {"column": "period", "comparison": "=", "value": "latest"},
}


@pytest.mark.parametrize(
    "steps",
    [[_LATEST], [_KEPT], [_KEPT, {**_LATEST, "period": "all"}]],
    ids=["rank", "filter", "both"],
)
@pytest.mark.parametrize(
    ("until", "period", "newer"),
    [(2022, "2022", None), (2021, "2021", "2022")],
    ids=["all", "one-late"],
)
def test_a_named_donor_has_the_latest_year_it_reported_in(steps, until, period, newer):
    """Korea reported in every year up to `until`, and has a loan in 2019 alone."""
    rows = [*((_FRA, _KEN, year, 10.0) for year in range(2018, 2023)), (_KOR, _KEN, 2019, 5.0)]
    source = _source(
        rows,
        {(_FRA, _NET): range(2010, 2023), (_KOR, _NET): range(2010, until + 1)},
        provider=(_FRA, _KOR),
        window={"kind": "all"},
    )
    definition = canonical_definition(
        {
            "identity_version": 2,
            "inputs": {"a": _A.dataset_id},
            "steps": [
                {"input": "a" if not at else steps[at - 1]["as"], **step}
                for at, step in enumerate(steps)
            ],
        }
    )
    named = frozenset({"provider"})
    lines = {"a": Lines(keys=frozenset({"provider", "recipient"}), named=named, base=True)}

    def run(source: _Aid, repeated: str | None):
        read = source.reading(definition, lines=lines, period=repeated)
        request = calculation_plan(definition, versions={"a": _A}, lines=lines, period=repeated)
        return compute_plan(request, source=read, memberships=read.memberships).evaluation, read

    built, read = run(source, None)
    again, _ = run(replace(source, recorded_years=read.years_reported), period)
    before, _ = run(replace(source, recorded_years={}), period)

    def figures(evaluation: Any) -> dict[str, float]:
        table = evaluation.frame.table.to_pylist()
        assert {row["time_period"] for row in table} == {period}
        return {row["financingProvider"]: row["value"] for row in table}

    assert figures(built) == figures(again) == {_FRA: 10.0, _KOR: 0.0}
    assert figures(before) == {_FRA: 10.0}
    resolved = built.resolved_periods
    assert resolved is not None
    assert (resolved.newer and (resolved.newer.period, resolved.newer.without)) == (
        newer and (newer, ((_KOR,),))
    )
    [warning] = warnings_of(
        years_lacking(built, definition=definition, lines=lines),
        sides=Sides(definition["steps"], {}),
        fields={},
    )
    assert not schema_errors("Warning", warning)
    assert warning["params"]["zero_year"] == int(period)
    assert [each["id"] for each in warning["params"]["members"]] == [_KOR]
    document = resolution(resolved, recorded=Recorded(), growth_from={}, left_out=[])
    if newer:
        assert document is not None
        [late] = warnings_of([NewerPeriod(document)], sides=Sides([], {}))
        assert not schema_errors("Warning", late)
        assert [each["id"] for each in late["params"]["members"]] == [_KOR]
        repeated = Recorded(period=period, document=document)
        assert document == resolution(None, recorded=repeated, growth_from={}, left_out=[])


@pytest.mark.parametrize(
    ("of_grants", "mean"),
    [((), 12 / 3), ([2020, 2022], 12 / 4)],
    ids=["one-table", "another-table"],
)
def test_a_recipient_counts_as_zero_between_its_first_and_last_year_of_aid(of_grants, mean):
    """Angola has aid in 2019 and 2021 alone, or up to 2022 in another table of the OECD."""
    rows = [row for row in _ROWS if row[1] == _AGO]
    aid = [
        (_NET, "f0", _FRA, _KEN, list(range(2010, 2023))),
        (_NET, "f0", _FRA, _AGO, [2019, 2021]),
        *([(_CREDITOR, "f1", _DEU, _AGO, list(of_grants))] if of_grants else []),
    ]
    index = build_coverage_index(
        aid,
        role_names=dict.fromkeys(
            (_NET, _CREDITOR),
            RoleNames(donor="financingProvider", recipient="financingRecipient"),
        ),
    )
    source = replace(_source(rows, _REPORTED), coverage=lambda: index)

    figures, _, read = _run(source, _MEAN)
    again, _, _ = _run(replace(source, recorded_years=read.years_reported), _MEAN)
    archived, _, _ = _run(
        replace(source, recorded_years=read.years_reported, coverage=None, strict_replay=True),
        _MEAN,
    )
    assert figures == again == archived == {_AGO: mean}

    [years] = read.years_reported.values()
    assert set(years.recipients) == {_AGO}
    for lacking in ("donors", "recipients"):
        record = {_A.version_id: years.model_copy(update={lacking: {}})}
        with pytest.raises(InputUnreadable, match=lacking):
            _run(replace(source, recorded_years=record), _MEAN)

    assert source.definition is not None
    of_one = {**source.definition, "roles": {"provider": [_FRA], "recipient": [_AGO]}}
    by_donor = {**_MEAN, "by": "provider"}
    total = {"as": "s", "op": "aggregate", "by": "provider", "operation": "sum"}
    summed, _, _ = _run(replace(source, definition=of_one), total, by_donor)
    assert summed == {_FRA: mean}


def test_a_total_with_a_row_in_every_year_has_no_warning():
    rows = [row for row in _ROWS if row[1] == _KEN]

    _, warnings, _ = _run(_source(rows, _REPORTED), {**_MEAN, "operation": "sum"})

    assert warnings == []


def test_the_highest_year_counts_no_year_without_a_row():
    figures, warnings, _ = _run(_source(_ROWS, _REPORTED), {**_MEAN, "operation": "max"})

    assert figures[_AGO] == 10.0
    assert not any("counted_as_zero" in warning["params"] for warning in warnings)


@pytest.mark.parametrize("step", [_MEAN, _RANK], ids=["aggregate", "ranking"])
@pytest.mark.parametrize("operation", ["sum", "mean"])
@pytest.mark.parametrize(
    ("until", "changes", "period", "years"),
    [
        (2022, {}, "2018/2022", 5),
        (2021, {}, "2018/2021", 4),
        (2022, {"variable": "Count_Person"}, "2019/2021", 2),
    ],
    ids=["asked", "not-reported", "not-declared"],
)
def test_the_period_has_the_years_that_count_as_zero(
    step, operation, until, changes, period, years
):
    """Angola has rows in 2019 and 2021 alone, and `years` are those counted with them."""
    rows = [row for row in _ROWS if row[1] == _AGO]
    source = _source(rows, {(_FRA, _NET): range(2010, until + 1)}, **changes)

    evaluation, warnings, _ = _evaluated(source, {**step, "operation": operation})

    [row] = evaluation.frame.table.to_pylist()
    assert (row["time_period"], row["value"]) == (
        period,
        12.0 if operation == "sum" else 12.0 / years,
    )
    assert any(each["params"].get("counted_as_zero") for each in warnings) == (years > 2)


def test_a_mean_by_donor_has_the_period_of_the_total_of_its_rows():
    """Korea began to report in 2019, so 2018 counts as zero for France alone."""
    rows = [(donor, _AGO, year, 2.0) for donor in (_FRA, _KOR) for year in (2019, 2021)]
    reported = {(_FRA, _NET): range(2010, 2023), (_KOR, _NET): range(2019, 2023)}
    source = _source(rows, reported, provider=(_FRA, _KOR))

    found = {
        operation: _evaluated(source, {**_MEAN, "by": "provider", "operation": operation})[0]
        for operation in ("sum", "mean")
    }

    periods = {
        name: {row["time_period"] for row in each.frame.table.to_pylist()}
        for name, each in found.items()
    }
    assert periods == {"sum": {"2019/2022"}, "mean": {"2019/2022"}}


@pytest.mark.parametrize(
    ("reported", "divisor"),
    [
        ({(_FRA, _NET): range(2019, 2023)}, 4),
        ({(_FRA, _NET): range(2010, 2022)}, 4),
        # Other loans say that the donor reported, and gross amounts say nothing of net ones.
        (
            {
                (_FRA, _NET): [2019, 2021],
                (_FRA, _LOANS): [2018, 2020],
                (_DEU, _NET): range(2010, 2023),
            },
            4,
        ),
        # No donor has an amount under the code in the other two years.
        ({(_FRA, _NET): [2019, 2021], (_FRA, _LOANS): range(2010, 2023)}, 2),
        ({(_FRA, _NET): [2019, 2021], (_FRA, _GROSS): [2018, 2020]}, 2),
        ({(_DEU, _NET): range(2010, 2023), (_FRA, _NET): [2019, 2021]}, 2),
    ],
    ids=[
        "began-late",
        "not-reported-yet",
        "other-aid",
        "code-not-in-use",
        "other-measure",
        "another-donor",
    ],
)
def test_only_a_year_the_donor_reported_counts(reported, divisor):
    rows = [row for row in _ROWS if row[1] == _AGO]

    figures, _, _ = _run(_source(rows, reported), _MEAN)

    assert figures == {_AGO: 12 / divisor}


def test_a_year_the_source_has_only_part_of_does_not_count(bind_catalogue):
    bind_catalogue(documenting({DAC2A: {"partialObservationDate": ("2022",)}}))

    figures, _, _ = _run(_source(_ROWS, _REPORTED), _MEAN)

    assert figures == {_KEN: 10.0, _AGO: 12 / 4}


def test_the_codes_of_a_line_say_which_variables_it_adds():
    """France's health aid by purpose: each purpose came into use in its own year."""
    index = load_index(INDEX_FIXTURE)
    prefix = "Amount_FinancialFlow_Gross_Disbursement_CRSTypeOfFlow10_CRSTypeOfFinance110_"
    refs = [f"dcid:{prefix}CRSCooperationModalityA01_CRSPurposeCode{n}_Nominal" for n in _PURPOSES]
    schools, budgets = (ref.removeprefix("dcid:") for ref in refs)

    def under(column: str, *values: str):
        return with_codes(refs, index)(frozenset({(column, frozenset(values))}))

    first = f"CRSPurposeCode{_PURPOSES[0]}"
    assert under("stat_var_crsPurpose", first) == ({schools}, first)
    assert under("stat_var", budgets) == ({budgets}, budgets)
    assert under("stat_var_crsPurpose", "CRSPurposeCode99999") == (set(), "CRSPurposeCode99999")
    training = frozenset({("stat_var_crsPurpose", frozenset({first}))})
    assert with_codes(refs, index)(frozenset(), training) == ({budgets}, f"but {first}")
    # Neither the name of a sum nor a code that every variable has leaves one out.
    assert under("stat_var", "ops_" + "a" * 32) is None
    assert under("stat_var_crsTypeOfFlow", "CRSTypeOfFlow10") is None


def test_a_total_of_donors_counts_a_year_any_of_them_reported():
    rows = [(_FRA, _AGO, 2019, 10.0), (_KOR, _AGO, 2022, 2.0)]
    reported = {(_FRA, _NET): range(2018, 2021), (_KOR, _NET): range(2021, 2023)}
    total = {"as": "t", "op": "aggregate", "by": ["recipient", "period"], "operation": "sum"}
    each = {**_MEAN, "by": "provider"}

    together, _, _ = _run(_source(rows, reported, provider=(_FRA, _KOR)), total, _MEAN)
    apart, _, _ = _run(_source(rows, reported, provider=(_FRA, _KOR, _DEU)), each)

    assert together == {_AGO: 12 / 5}
    # Each has its own years, and Germany, with no row at all, has no average.
    assert apart == {_FRA: 10 / 3, _KOR: 1.0}


@dataclass(kw_only=True)
class _Health(_Aid):
    """Health aid to Angola by its purpose, a row's first cell."""

    def version(self, version_id: str) -> Any:
        version = super().version(version_id)
        version.manifest["trace"]["resolved_stat_vars"] = [
            {"ref": f"dcid:{variable}"} for variable in _BY_PURPOSE.values()
        ]
        return version

    def stored_frame(self, version: Any) -> Any:
        columns = ("stat_var", "stat_var_crsPurpose", "financingProvider", "financingRecipient")
        return frame_of_rows(
            (*columns, "time_period", "value", "provenance", "unit"),
            [
                (f"dcid:{_BY_PURPOSE[code]}", code, _FRA, to, str(year), value, "p", "USD")
                for code, to, year, value in self.rows_held
            ],
        )


_BY_PURPOSE = {f"CRSPurposeCode{n}": _CREDITOR.replace("11330", n) for n in _PURPOSES}
_TRAINING, _SCHOOLS = _BY_PURPOSE
_ALL, _LATE = range(2018, 2023), range(2020, 2023)


@pytest.mark.parametrize("named", [True, False], ids=["named", "open"])
@pytest.mark.parametrize("column", ["provider", "recipient", "crsPurpose"])
@pytest.mark.parametrize(
    "then",
    [{**_MEAN, "by": []}, {**_CHANGE, "operation": "difference"}],
    ids=["average", "change"],
)
def test_a_year_that_only_a_member_left_out_reported_is_no_year_of_the_others(then, column, named):
    """One member has 10 in each of five years, and the others 5 in the last three of them. The
    total of all donors reported in every year, as the member did."""
    gone, kept = {
        "provider": (_FRA, _DEU),
        "recipient": (_KEN, _AGO),
        "crsPurpose": (_TRAINING, _SCHOOLS),
    }[column]

    def cells(member: str) -> tuple[str, str]:
        return (_FRA, member) if column == "recipient" else (member, _AGO)

    amounts = [(gone, _ALL, 10.0), (kept, _LATE, 5.0)]
    rows = [(*cells(member), year, value) for member, years, value in amounts for year in years]
    held: list[Any] = []
    for number, (member, years, _) in enumerate(amounts):
        donor, recipient = (_FRA, _AGO) if column == "crsPurpose" else cells(member)
        variable = _BY_PURPOSE[member] if column == "crsPurpose" else _NET
        held.append((variable, f"f{number}", donor, recipient, list(years)))
        if column == "provider":
            held.append((_NET, f"f{number}", "DACOfficialDonors", recipient, list(years)))
    index = build_coverage_index(
        held,
        role_names=dict.fromkeys(
            (variable for variable, *_ in held),
            RoleNames(donor="financingProvider", recipient="financingRecipient"),
        ),
    )
    source = _source(rows, _REPORTED, provider=(), coverage=lambda: index)
    if named:
        parties = {"provider": [_FRA, _DEU], "recipient": [_KEN, _AGO]}
        source.definition = {**cast(Any, source.definition), "roles": parties}
    if column == "crsPurpose":
        held_by = {each.name: getattr(source, each.name) for each in fields(source) if each.init}
        source = _Health(**held_by)
    keys = ("provider", "recipient", *(["crsPurpose"] if column == "crsPurpose" else []))
    total = {"as": "t", "op": "aggregate", "by": ["period"], "operation": "sum"}

    def figures(source: _Aid, *steps: Mapping[str, Any]) -> tuple[Any, Any]:
        try:
            found, _, read = _run(source, *steps, keys=keys)
        except AnalysisRefused as refused:
            return refused.code, None
        return found, read

    without = {**total, "leave_out": [{"column": column, "values": [gone]}]}
    others = {"as": "k", "op": "filter", "where": {"column": column, "in": [kept]}}

    found, read = figures(source, without, then)

    assert found == figures(source, others, total, then)[0]
    if then["op"] == "growth":
        assert found is RefusalCode.GROWTH_GAP_YEAR
        return
    assert found == {None: 5.0}
    nothing = build_coverage_index([], role_names={})
    recorded = {"recorded_years": read.years_reported, "recorded_left_out": read.left_out}
    assert figures(replace(source, coverage=lambda: nothing, **recorded), without, then)[0] == found


def _divided(operation: str, where: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The total to Angola over the total to all, of the rows that `where` keeps."""
    total = {"op": "aggregate", "by": [], "operation": "sum", "period": "all", "allow_sparse": True}
    return [
        {"as": "f", "op": "filter", "where": where},
        {"as": "g", "op": "filter", "where": {"column": "recipient", "in": [_AGO]}},
        {"as": "part", **total},
        {"as": "whole", **total, "input": "f"},
        {"as": "r", "op": "share", "input": "part", "of": "whole", "operation": operation},
    ]


@pytest.mark.parametrize(
    ("operation", "factor"), [("share", 100), ("quotient", 1)], ids=["share", "quotient"]
)
@pytest.mark.parametrize(
    ("years", "expected"),
    [
        (range(2019, 2023), 12 / 52),
        (range(2018, 2022), 12 / 52),
        (range(2018, 2023), 12 / 62),
    ],
    ids=["last-missing", "first-missing", "both-missing"],
)
def test_a_total_divides_by_one_over_the_years_its_side_counts_as_zero(
    years, expected, operation, factor
):
    kept = {"column": "period", "in": list(map(str, years))}

    figures, warnings, _ = _run(_source(_ROWS, _REPORTED), *_divided(operation, kept))

    assert figures == {None: pytest.approx(expected * factor)}
    zeros = [each["params"] for each in warnings if each["params"].get("counted_as_zero")]
    assert {each["step"] for each in zeros} == {"part", "whole"}
    assert {(each["years"], each["years_present"]) for each in zeros} == {(len(years), len(years))}
    details = [str(each["detail"]) for each in warnings]
    assert " ".join(details).count("counts a year with no recorded aid as zero") == 1
    assert all(_AGO in detail for detail in details)


@pytest.mark.parametrize("operation", ["share", "quotient"])
@pytest.mark.parametrize(
    ("changes", "until"),
    [({"variable": "Count_Person"}, 2022), ({}, 2021)],
    ids=["not-declared", "not-reported"],
)
def test_a_total_is_not_divided_by_one_over_years_it_has_no_figure_for(changes, until, operation):
    source = _source(_ROWS, {(_FRA, _NET): range(2010, until + 1)}, **changes)
    kept = {"column": "period", "in": list(map(str, range(2019, 2023)))}

    steps = _divided(operation, kept)

    with pytest.raises(AnalysisRefused) as refused:
        _run(source, *steps)

    fix = refused.value.refusal.fix
    assert fix["years_missing"] == {"numerator": [2022]}
    refused.value.refusal = replace(
        refused.value.refusal, fix={**fix, "measures": {"a": {"label": "Net aid"}}}
    )
    steps[1]["input"], steps[2]["input"] = "f", "g"
    definition = {"inputs": {"a": _A.dataset_id}, "steps": [{**steps[0], "input": "a"}, *steps[1:]]}
    detail = step_refusal_detail(
        refused.value, definition, lines={"a": Lines(keys=frozenset({"recipient"}), base=True)}
    )
    assert 'part has no figure of "Net aid" for 2022' in detail
    assert "from 2019 to 2021, which both cover" in detail


def test_the_agency_of_an_iati_amount_is_its_donor():
    index = current_release().views.code_index
    row = index.statvar_by_dcid(_NET)
    assert row is not None
    agency = "financingExtender"
    held = replace(row, observation_properties=(agency, "financingRecipient"))
    source = _source(
        _ROWS,
        _REPORTED,
        donor=agency,
        groupby_index=cast(Any, _Index(index, statvars=(held,))),
    )

    figures, _, _ = _run(source, _MEAN)

    assert figures == {_KEN: 10.0, _AGO: 12 / 5}


def test_a_filter_says_which_years_are_asked_for():
    since = {
        "as": "f",
        "op": "filter",
        "where": {"column": "period", "comparison": ">=", "value": 2020},
    }

    figures, _, _ = _run(_source(_ROWS, _REPORTED), since, _MEAN)

    assert figures == {_KEN: 10.0, _AGO: 2 / 3}


@pytest.mark.parametrize(
    "steps",
    [
        [
            {
                "as": "f",
                "op": "filter",
                "where": {"column": "value", "comparison": ">", "value": 1},
            },
            _MEAN,
        ],
        [{**_MEAN, "as": "t", "by": ["recipient", "period"], "period": None}, _MEAN],
    ],
    ids=["chosen-by-value", "mean-of-means"],
)
def test_a_step_that_does_more_than_add_keeps_the_years_with_a_row(steps):
    steps = [{key: value for key, value in step.items() if value is not None} for step in steps]

    figures, _, _ = _run(_source(_ROWS, _REPORTED), *steps)

    assert figures[_AGO] == 6.0


@pytest.mark.parametrize(
    "changes",
    [
        {"facts": {"warnings": [{"code": "deflator_missing_omitted"}]}},
        {"recorded_years": {}},
        {"of_release": False, "facts": {"coverage": {"to": 2017}}},
        {"variable": "Count_Person"},
    ],
    ids=["no-deflator", "rebuild-of-an-earlier-version", "newer-coverage", "not-declared"],
)
def test_an_input_whose_gaps_may_say_something_else_keeps_the_years_with_a_row(changes):
    figures, _, _ = _run(_source(_ROWS, _REPORTED, **changes), _MEAN)

    assert figures == {_KEN: 10.0, _AGO: 6.0}


def test_a_rebuild_repeats_the_years_its_version_read():
    """Also where its base has no row in the last year, and was or was not the release's."""
    rows = [row for row in _ROWS if row[0:2] == (_FRA, _AGO)]
    later = {(_FRA, _NET): [2019]}
    means = []
    for of_release in (True, False):
        kept = {"facts": {"coverage": {"to": 2021}}, "of_release": of_release}
        first, _, read = _run(_source(rows, _REPORTED, **kept), _MEAN)
        kept |= {"of_release": not of_release, "recorded_years": read.years_reported}

        again, _, _ = _run(_source(rows, later, **kept), _MEAN)

        assert again == first
        means.append(first)
    assert means == [{_AGO: 12 / 5}, {_AGO: 12 / 4}]


def test_a_run_asks_once_whether_the_rows_of_a_base_are_those_of_the_release(monkeypatch):
    """A build of the base that ends within the run could change the answer between two donors."""
    asked = []
    monkeypatch.setattr(
        _Aid, "has_rows_of_release", lambda self, version: bool(asked.append(version))
    )
    rows = [*_ROWS, *((_DEU, *row[1:]) for row in _ROWS)]
    source = _source(rows, _REPORTED, facts={"coverage": {"to": 2021}})

    _run(source, {**_MEAN, "by": ["provider", "recipient"]})

    assert len(asked) == 1


def test_two_steps_over_one_base_look_for_its_variables_once(monkeypatch):
    """The code index has tens of thousands of variables, and each look goes through all of them."""
    looked = []
    found = absent_years.reported_with
    monkeypatch.setattr(
        absent_years, "reported_with", lambda *asked: looked.append(1) or found(*asked)
    )
    total = {**_MEAN, "as": "total", "operation": "sum", "input": "a"}
    apart = {"as": "gap", "op": "compare", "operation": "difference"}
    apart |= {"input": _MEAN["as"], "of": "total"}

    figures, _, _ = _run(_source(_ROWS, _REPORTED), _MEAN, total, apart)

    assert figures[_AGO] == 12 / 5 - 12
    assert looked == [1]


def test_runs_give_their_years_back():
    years = {2010, 2011, 2013, 2020, 2021, 2022}

    assert runs(years) == ((2010, 2011), (2013, 2013), (2020, 2022))
    assert (years_in(runs(years)), runs([])) == (years, ())
