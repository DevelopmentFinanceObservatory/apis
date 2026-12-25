"""Two amounts of money make one figure only in one unit, whichever step takes them together."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from dfo_frame_grammar.grammar import ComposedUnit, StatVarPart, UnitCell, UnitRequest

from dfo_analysis_engine.kernel.memberships import Memberships, PartyCells
from dfo_analysis_engine.refusal import AnalysisRefused, RefusalCode
from dfo_apis.datasets.analysis.builds import build
from dfo_apis.datasets.analysis.builds.build import StoredVersions
from dfo_apis.datasets.analysis.builds.compared_units import compared_unit
from dfo_apis.datasets.analysis.builds.lines import Lines
from dfo_apis.datasets.analysis.builds.tree import InputVersion, derived_request
from dfo_apis.datasets.analysis.runner.computing import compute_analysis
from dfo_apis.datasets.doors.worker.step_refusals import step_refusal_detail
from dfo_apis.datasets.serving.builds.price_basis import NativePrices, native_prices
from tests.apis.datasets._frame_chunks import frame_of_rows

_CURRENT = UnitRequest(currency="USD", prices="current")
_EUROS = UnitRequest(currency="EUR", prices="current")
_DONOR = UnitRequest(currency="USD", prices="constant", base_year=2024, deflation_basis="donor")
_DONOR_2023 = UnitRequest(
    currency="USD", prices="constant", base_year=2023, deflation_basis="donor"
)
_RECIPIENT = UnitRequest(
    currency="USD", prices="constant", base_year=2024, deflation_basis="recipient"
)

_AT = {name: InputVersion(f"spec_{name * 32}", f"cv_{name * 32}") for name in "ab"}
_LINES = {name: Lines(keys=frozenset(), columns=frozenset({"recipient"})) for name in "ab"}
_MEMBERSHIPS = Memberships(
    parties=lambda _ref: None,
    places=lambda _refs: (),
    party=lambda *_: PartyCells(),
    series=None,
    single=lambda _role, _ref: False,
    inside=lambda _role, _ref, _total: False,
    check=False,
)
_QUOTIENT = {"op": "share", "operation": "quotient", "match": "pooled"}
_SHARE = {"op": "share", "operation": "share", "match": "pooled"}
_DIFFERENCE = {"op": "compare", "operation": "difference"}
_SUM = {"op": "compare", "operation": "sum"}
_GROWTH = {
    "as": "g",
    "op": "growth",
    "input": "r",
    "operation": "relative",
    "period": {"from": 2020, "to": 2021},
}


_NOMINAL = ("Nominal", "Nominal")
_REAL = ("RealValue", "RealValue")


def _version(
    version_id: str,
    *,
    dataset_id: str = "",
    qualifier: str | None = "",
    measure: str = "",
    unit: str | None = "USDollar",
    inputs: dict[str, str] | None = None,
) -> Any:
    """A stored version of two rows, whose statistical variables have the measurement `qualifier`,
    or one computed from `inputs`. With no `qualifier` at all it has no manifest to state one. Its
    trace records its one variable, `measure`, and the native `unit` it read."""
    shape = {"measured_property": {"ref": measure}, "measurement_qualifier": qualifier or None}
    trace = {
        "resolved_stat_vars": [{"ref": f"dcid:{measure}"}] if measure else [],
        "facets": [{"axis": "unit", "ref": unit}],
    }
    return SimpleNamespace(
        dataset_id=dataset_id,
        version_id=version_id,
        inputs=inputs or {},
        facts={"coverage": {"rows": 2}},
        manifest=None
        if inputs or qualifier is None
        else {"trace": trace, "definition": {"identity": {"shape": shape}}},
    )


def _built(
    monkeypatch: pytest.MonkeyPatch,
    units: tuple[UnitCell | None, UnitCell | None],
    *steps: dict[str, Any],
    qualifiers: tuple[str | None, str | None] = ("Nominal", "Nominal"),
    measures: tuple[str, str] = ("", ""),
) -> list[dict[str, Any]]:
    """The rows of the calculation of `steps` over 10 in the first of `units` and 4 in the second,
    whose statistical variables are `measures` and have the measurement `qualifiers`."""
    definition = {
        "identity_version": 2,
        "inputs": {name: version.dataset_id for name, version in _AT.items()},
        "steps": list(steps),
    }
    frames = {
        version.version_id: frame_of_rows(
            ("stat_var", "recipient", "time_period", "value", "unit"),
            [(f"dcid:{name}", "country/KEN", year, value, unit) for year in ("2020", "2021")],
        )
        for (name, version), value, unit in zip(_AT.items(), (10.0, 4.0), units, strict=True)
    }
    monkeypatch.setattr(
        build, "read_version_frame", lambda version, *, reads: frames[version.version_id]
    )
    source = StoredVersions(
        store=None,  # ty: ignore[invalid-argument-type]
        reads={},
        enrichment=None,  # ty: ignore[invalid-argument-type]
        groupby_index=None,
        definitions={
            version.dataset_id: {"identity_version": 2, "roles": {"recipient": ["country/KEN"]}}
            for version in _AT.values()
        },
    ).reading(definition)
    for version, qualifier, measure, unit in zip(
        _AT.values(), qualifiers, measures, units, strict=True
    ):
        source.versions[version.version_id] = _version(
            version.version_id,
            dataset_id=version.dataset_id,
            qualifier=qualifier,
            measure=measure,
            unit=unit if unit is None or isinstance(unit, str) else "CurrencyUSD",
        )
    request = derived_request(definition, versions=_AT, lines=_LINES)
    try:
        computed = compute_analysis(request, source=source, memberships=_MEMBERSHIPS)
    except AnalysisRefused as refused:
        refused.args = (step_refusal_detail(refused, definition, lines=_LINES),)
        raise
    return computed.evaluation.frame.table.to_pylist()


def _two(step: dict[str, Any]) -> dict[str, Any]:
    return {"as": "r", "input": "a", "of": "b", **step}


@pytest.mark.parametrize(
    "steps",
    [
        pytest.param([_two(_QUOTIENT)], id="quotient"),
        pytest.param([_two(_QUOTIENT), _GROWTH], id="growth-of-the-quotient"),
        pytest.param([_two(_SHARE)], id="share"),
        pytest.param([_two(_DIFFERENCE)], id="difference"),
        pytest.param([_two(_SUM)], id="sum"),
    ],
)
@pytest.mark.parametrize(
    ("units", "qualifiers", "edit"),
    [
        pytest.param((_DONOR, _CURRENT), _NOMINAL, "same unit", id="constant-and-current"),
        pytest.param((_DONOR, "CurrencyUSD"), _NOMINAL, "same unit", id="constant-and-native"),
        pytest.param((_DONOR_2023, _DONOR), _NOMINAL, "same unit", id="two-base-years"),
        pytest.param((_EUROS, _CURRENT), _NOMINAL, "same unit", id="two-currencies"),
        pytest.param(("CurrencyKES", "USDollar"), _NOMINAL, "same unit", id="native-currencies"),
        pytest.param((_DONOR, _RECIPIENT), _NOMINAL, "current prices", id="two-deflators"),
    ],
)
def test_amounts_in_unlike_units_are_refused_with_the_unit_to_state(
    monkeypatch, steps, units, qualifiers, edit
):
    with pytest.raises(AnalysisRefused) as refused:
        _built(monkeypatch, units, *steps, qualifiers=qualifiers)

    assert refused.value.code is RefusalCode.CROSS_FRAME_UNIT_MISMATCH
    assert edit in str(refused.value)
    # The edit the detail names is one that builds.
    assert _built(monkeypatch, (_CURRENT, _CURRENT), *steps)


@pytest.mark.parametrize(
    ("units", "qualifiers"),
    [
        pytest.param((_DONOR, _DONOR), _NOMINAL, id="one-conversion"),
        pytest.param(("CurrencyUSD", "USDollar"), _NOMINAL, id="two-names-of-dollars"),
        pytest.param(("CurrencyUSD", _CURRENT), _NOMINAL, id="native-and-current"),
        pytest.param(("PPPInternationalDollar",) * 2, _NOMINAL, id="purchasing-power"),
    ],
)
@pytest.mark.parametrize(
    ("step", "value"), [(_QUOTIENT, 2.5), (_SHARE, 250.0), (_DIFFERENCE, 6.0), (_SUM, 14.0)]
)
def test_amounts_in_one_unit_pass_by_whichever_name(monkeypatch, units, qualifiers, step, value):
    rows = _built(monkeypatch, units, _two(step), qualifiers=qualifiers)

    assert [row["value"] for row in rows] == [value, value]


@pytest.mark.parametrize("unit", [_DONOR, "CurrencyUSD"])
@pytest.mark.parametrize("count", [None, "Person", "Percent"])
def test_money_divides_by_what_is_no_money(monkeypatch, unit, count):
    rows = _built(monkeypatch, (unit, count), _two(_QUOTIENT), qualifiers=("Nominal", ""))

    assert [row["value"] for row in rows] == [2.5, 2.5]


_GDP = "worldBank/NY_GDP_MKTP_CD"
_REAL_GDP = "worldBank/NY_GDP_MKTP_KD"
_LOCAL_GDP = "worldBank/NY_GDP_MKTP_CN"


@pytest.mark.parametrize("step", [_QUOTIENT, _SHARE, _DIFFERENCE, _SUM])
@pytest.mark.parametrize(
    ("units", "qualifiers", "measures", "sides", "edit"),
    [
        pytest.param(
            (None, None), ("", ""), (_REAL_GDP, _LOCAL_GDP), "a and b cannot", "two", id="no-unit"
        ),
        pytest.param(
            ("USDollar", "USDollar"),
            ("RealValue", "Nominal"),
            ("Real", "Amount"),
            "a cannot",
            "prices as a",
            id="stated",
        ),
        pytest.param(
            ("USDollar", "USDollar"), _REAL, ("Real", "Other"), "a and b", "two", id="no-base-year"
        ),
        pytest.param(
            ("PPPInternationalDollar", "USDollar"),
            _NOMINAL,
            ("One", "Two"),
            "a cannot",
            "prices as a",
            id="purchasing-power",
        ),
        pytest.param(
            ("undata/UNIT_MEASURE-CR_LCU", "undata/UNIT_MEASURE-CR_LCU"),
            ("", ""),
            ("One", "Two"),
            "a and b cannot",
            "two",
            id="currency-with-no-name",
        ),
    ],
)
def test_an_amount_no_definition_can_convert_is_refused_with_another_series_to_use(
    monkeypatch, step, units, qualifiers, measures, sides, edit
):
    with pytest.raises(AnalysisRefused) as refused:
        _built(monkeypatch, units, _two(step), qualifiers=qualifiers, measures=measures)

    assert refused.value.code is RefusalCode.CROSS_FRAME_UNIT_MISMATCH
    assert sides in str(refused.value)
    assert edit in str(refused.value)
    assert "definitions of both inputs" not in str(refused.value)
    # The edit the detail names is one that builds.
    assert _built(monkeypatch, ("USDollar",) * 2, _two(step), measures=(_GDP, _GDP))


@pytest.mark.parametrize("names", [("a", "b"), ("b", "a")])
def test_real_output_divided_by_nominal_is_refused_though_it_states_no_unit(monkeypatch, names):
    step = {"as": "r", "input": names[0], "of": names[1], **_QUOTIENT}
    with pytest.raises(AnalysisRefused) as refused:
        _built(
            monkeypatch,
            (None, "USDollar"),
            step,
            qualifiers=("", ""),
            measures=(_REAL_GDP, _GDP),
        )

    assert "a cannot be converted" in str(refused.value)
    assert "a series at the same prices as a" in str(refused.value)


def test_debt_divides_by_output_that_states_no_prices(monkeypatch):
    rows = _built(
        monkeypatch,
        ("CurrencyUSD", "USDollar"),
        _two(_QUOTIENT),
        qualifiers=("Nominal", ""),
        measures=("DebtService", _GDP),
    )

    assert [row["value"] for row in rows] == [2.5, 2.5]


@pytest.mark.parametrize("step", [_QUOTIENT, _SHARE, _DIFFERENCE, _SUM])
@pytest.mark.parametrize(
    ("unit", "qualifier", "measure"),
    [
        pytest.param("USDollar", "RealValue", "Real", id="no-base-year"),
        pytest.param("INR", "", "Undeclared", id="prices-not-known"),
        pytest.param(None, "", _REAL_GDP, id="no-unit"),
        pytest.param("undata/UNIT_MEASURE-CR_LCU", "", "Wage", id="currency-with-no-name"),
    ],
)
def test_a_series_is_one_unit_with_itself(monkeypatch, step, unit, qualifier, measure):
    rows = _built(
        monkeypatch, (unit, unit), _two(step), qualifiers=(qualifier,) * 2, measures=(measure,) * 2
    )

    assert len(rows) == 2


def test_one_series_at_two_base_years_is_two_units(monkeypatch):
    with pytest.raises(AnalysisRefused):
        _built(monkeypatch, (_DONOR_2023, _DONOR), _two(_QUOTIENT), measures=(_GDP, _GDP))


@pytest.mark.parametrize(
    ("units", "qualifiers", "sides"),
    [
        pytest.param(("USDollar", _CURRENT), (None, "Nominal"), "a", id="one-side"),
        pytest.param(("USDollar", "USDollar"), (None, None), "a and b", id="both"),
        pytest.param(("USDollar", "INR"), ("Nominal", ""), "b", id="none-stated"),
    ],
)
@pytest.mark.parametrize("step", [_QUOTIENT, _SHARE, _DIFFERENCE, _SUM])
def test_an_amount_at_prices_not_known_is_refused_by_the_input_it_is_of(
    monkeypatch, units, qualifiers, sides, step
):
    with pytest.raises(AnalysisRefused) as refused:
        _built(monkeypatch, units, _two(step), qualifiers=qualifiers)

    assert refused.value.code is RefusalCode.CROSS_FRAME_UNIT_MISMATCH
    assert f"the prices of {sides} are not known" in str(refused.value)
    assert _built(monkeypatch, (_CURRENT, _CURRENT), _two(step), qualifiers=qualifiers)


def test_no_prices_are_missing_where_the_other_side_is_no_money(monkeypatch):
    with pytest.raises(AnalysisRefused) as refused:
        _built(monkeypatch, ("USDollar", "Percent"), _two(_DIFFERENCE), qualifiers=(None, ""))

    assert "not known" not in str(refused.value)


_REAL_PER_HEAD = ComposedUnit("dcid:USDollar", StatVarPart("dcid:Count_Person"))


def _native(*prices: str | None, series: str = "one") -> Any:
    return NativePrices(prices=frozenset(prices), series=frozenset({series}))  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize(
    ("native", "left", "right", "same"),
    [
        # Which of the two prices its rows are at is not known.
        (_native("current", "constant"), "USDollar", "USDollar", False),
        (_native("current", "constant"), _REAL_PER_HEAD, _REAL_PER_HEAD, False),
        (_native("current", "constant"), "Percent", "dcid:Percent", True),
        # Which of the two series its rows are of is not known.
        (_native("constant") | _native("constant", series="two"), "USDollar", "USDollar", False),
        # A count under the amount says nothing of its prices.
        (_native("constant") | NativePrices(), _REAL_PER_HEAD, _REAL_PER_HEAD, True),
        (
            _native("constant"),
            _REAL_PER_HEAD,
            ComposedUnit(_DONOR, StatVarPart("dcid:Count_Person")),
            False,
        ),
    ],
)
def test_rows_from_several_inputs(native, left, right, same):
    keys = [compared_unit(unit, native=native).key for unit in (left, right)]

    assert (keys[0] == keys[1]) is same


@pytest.mark.parametrize(
    ("bases", "same"),
    [
        pytest.param({"cv_base": "RealValue"}, False, id="constant"),
        pytest.param({"cv_base": "Nominal"}, True, id="current"),
        pytest.param({"cv_base": ""}, False, id="none-stated"),
        pytest.param({"cv_base": None}, False, id="not-known"),
    ],
)
def test_a_calculation_is_at_the_prices_of_the_data_under_it(bases, same):
    source = StoredVersions(
        store=None,  # ty: ignore[invalid-argument-type]
        reads={},
        enrichment=None,  # ty: ignore[invalid-argument-type]
        groupby_index=None,
    )
    source.versions["cv_top"] = _version("cv_top", inputs={"a": "cv_mid"})
    source.versions["cv_mid"] = _version("cv_mid", inputs={"a": "cv_base"})
    for name, qualifier in bases.items():
        source.versions[name] = _version(name, qualifier=qualifier)
    tree = {"frame": {"content_version": "cv_top"}, "root": 0}

    keys = [source.compared_unit(unit, tree).key for unit in ("USDollar", _CURRENT)]

    assert (keys[0] == keys[1]) is same


_ROWS = {
    "Nominal": SimpleNamespace(measurement_qualifier="Nominal"),
    "Real": SimpleNamespace(measurement_qualifier="RealValue"),
    "Unstated": SimpleNamespace(measurement_qualifier=None),
}


@pytest.mark.parametrize(
    ("variables", "shape", "unit", "prices", "unnamed"),
    [
        pytest.param(["Nominal", "Real"], {}, "INR", {"current", "constant"}, False, id="two"),
        pytest.param(
            ["Real"], {"measurement_qualifier": "Nominal"}, "INR", {"constant"}, False, id="row"
        ),
        pytest.param(
            ["Unstated"],
            {"measurement_qualifier": "Nominal"},
            "INR",
            {"current"},
            False,
            id="shape",
        ),
        pytest.param([_GDP], {"measure": _GDP}, "USDollar", {"current"}, False, id="listed"),
        pytest.param([_REAL_GDP], {}, None, {"constant"}, True, id="listed-variable"),
        pytest.param(
            ["undata/unido/NA_COD"],
            {"population_type": "undata/unido/SERIES-NA_COD"},
            "undata/UNIT_MEASURE-CR_USD",
            {"constant"},
            False,
            id="registry",
        ),
        pytest.param(["Count_Person"], {}, None, set(), False, id="count"),
        pytest.param(["Real"], {}, "Percent", set(), False, id="percent"),
        pytest.param(["Unstated"], {}, "INR", {None}, False, id="none"),
    ],
)
def test_the_prices_of_a_dataset_are_read_from_its_variables_its_shape_and_the_declarations(
    variables, shape, unit, prices, unnamed
):
    version = _version("cv_base", unit=unit)
    version.manifest["trace"]["resolved_stat_vars"] = [{"ref": f"dcid:{v}"} for v in variables]
    version.manifest["definition"]["identity"]["shape"] = shape
    index = SimpleNamespace(statvar_by_dcid=_ROWS.get)

    found = native_prices(version, index)  # ty: ignore[invalid-argument-type]

    assert (found.prices, found.unnamed) == (prices, unnamed)


@pytest.mark.parametrize(
    ("unit", "qualifier", "prices"),
    [
        (ComposedUnit("CurrencyUSD", "USDollar"), "Nominal", "current"),
        (ComposedUnit("CurrencyUSD", "USDollar"), "RealValue", "constant"),
        (ComposedUnit("CurrencyUSD", "USDollar"), None, None),
        (ComposedUnit("CurrencyUSD", "USDollar"), "", None),
        (ComposedUnit(_CURRENT, "USDollar"), "Nominal", "current"),
        (ComposedUnit("USDollar", _CURRENT), "Nominal", "current"),
        (ComposedUnit(_DONOR, _DONOR), "Nominal", None),
        (_REAL_PER_HEAD, "RealValue", None),
        ("USDollar", "Nominal", None),
    ],
)
def test_a_quotient_records_the_prices_of_the_native_units_it_divides(unit, qualifier, prices):
    source = StoredVersions(
        store=None,  # ty: ignore[invalid-argument-type]
        reads={},
        enrichment=None,  # ty: ignore[invalid-argument-type]
        groupby_index=None,
    )
    source.versions["cv_base"] = _version("cv_base", qualifier=qualifier)
    frame = frame_of_rows(
        ("stat_var", "recipient", "time_period", "value", "unit"),
        [("dcid:a", "country/KEN", "2020", 1.0, unit)],
    )

    tree = {"frame": {"content_version": "cv_base"}, "root": 0}
    assert source.quotient_prices(frame, tree) == prices
