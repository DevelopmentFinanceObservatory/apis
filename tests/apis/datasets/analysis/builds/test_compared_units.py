"""Two amounts of money make one figure only in one unit, whichever step takes them together."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from dfo_frame_grammar.grammar import ComposedUnit, StatVarPart, UnitCell, UnitRequest

from dfo_analysis_engine.kernel.memberships import Memberships, PartyCells
from dfo_analysis_engine.refusal import AnalysisRefused, RefusalCode
from dfo_apis.datasets.analysis.builds import build
from dfo_apis.datasets.analysis.builds.build import InputUnreadable, StoredVersions
from dfo_apis.datasets.analysis.builds.compared_units import compared_unit
from dfo_apis.datasets.analysis.builds.lines import Lines
from dfo_apis.datasets.analysis.builds.tree import InputVersion, derived_request
from dfo_apis.datasets.analysis.runner.computing import compute_analysis
from dfo_apis.datasets.doors.worker.step_refusals import step_refusal_detail
from dfo_data_tools.materialise.output.projection import PriceBasis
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


class _Gone(StoredVersions):
    """The versions of a build whose store has no row beyond those it holds."""

    def version(self, version_id: str) -> Any:
        if version_id not in self.versions:
            raise InputUnreadable(version_id)
        return self.versions[version_id]


def _version(
    version_id: str,
    *,
    dataset_id: str = "",
    qualifier: str = "",
    inputs: dict[str, str] | None = None,
) -> Any:
    """A stored version of two rows, whose statistical variables have the measurement `qualifier`,
    or one computed from `inputs`."""
    shape = {"measurement_qualifier": qualifier or None}
    return SimpleNamespace(
        dataset_id=dataset_id,
        version_id=version_id,
        inputs=inputs or {},
        facts={"coverage": {"rows": 2}},
        manifest=None if inputs else {"trace": {}, "definition": {"identity": {"shape": shape}}},
    )


def _built(
    monkeypatch: pytest.MonkeyPatch,
    units: tuple[UnitCell | None, UnitCell | None],
    *steps: dict[str, Any],
    qualifiers: tuple[str, str] = ("", ""),
) -> list[dict[str, Any]]:
    """The rows of the calculation of `steps` over 10 in the first of `units` and 4 in the second,
    whose statistical variables have the measurement `qualifiers`."""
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
    for version, qualifier in zip(_AT.values(), qualifiers, strict=True):
        source.versions[version.version_id] = _version(
            version.version_id, dataset_id=version.dataset_id, qualifier=qualifier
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
        pytest.param((_DONOR, _CURRENT), ("", ""), "same unit", id="constant-and-current"),
        pytest.param((_DONOR, "CurrencyUSD"), ("", ""), "same unit", id="constant-and-native"),
        pytest.param((_DONOR_2023, _DONOR), ("", ""), "same unit", id="two-base-years"),
        pytest.param((_EUROS, _CURRENT), ("", ""), "same unit", id="two-currencies"),
        pytest.param(("CurrencyKES", "USDollar"), ("", ""), "same unit", id="native-currencies"),
        pytest.param(
            ("USDollar", "USDollar"), ("RealValue", "Nominal"), "same unit", id="native-prices"
        ),
        pytest.param(
            ("PPPInternationalDollar", "USDollar"), ("", ""), "same unit", id="purchasing-power"
        ),
        pytest.param((_DONOR, _RECIPIENT), ("", ""), "current prices", id="two-deflators"),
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
        pytest.param((_DONOR, _DONOR), ("", ""), id="one-conversion"),
        pytest.param(("CurrencyUSD", "USDollar"), ("", "Nominal"), id="two-names-of-dollars"),
        pytest.param(("CurrencyUSD", _CURRENT), ("Nominal", ""), id="native-and-current"),
        pytest.param(("USDollar", "USDollar"), ("RealValue", "RealValue"), id="native-constant"),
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
    assert [row["value"] for row in _built(monkeypatch, (unit, count), _two(_QUOTIENT))] == [
        2.5
    ] * 2


_REAL_PER_HEAD = ComposedUnit("dcid:USDollar", StatVarPart("dcid:Count_Person"))
_BOTH: frozenset[PriceBasis] = frozenset({"current", "constant"})


@pytest.mark.parametrize(
    ("left", "right", "same"),
    [
        # Which of the two prices its rows are at is not known.
        ("USDollar", "USDollar", False),
        ("Percent", "dcid:Percent", True),
        # The count beside a constant amount is of an input that states no prices.
        (_REAL_PER_HEAD, _REAL_PER_HEAD, True),
        (_REAL_PER_HEAD, ComposedUnit(_DONOR, StatVarPart("dcid:Count_Person")), False),
    ],
)
def test_rows_from_inputs_at_two_prices(left, right, same):
    keys = [compared_unit(unit, native_prices=_BOTH).key for unit in (left, right)]

    assert (keys[0] == keys[1]) is same


@pytest.mark.parametrize(
    ("bases", "same"),
    [
        pytest.param({"cv_base": "RealValue"}, False, id="constant"),
        pytest.param({"cv_base": "Nominal"}, True, id="current"),
        pytest.param({"cv_base": ""}, True, id="none-stated"),
        pytest.param({}, True, id="gone"),
    ],
)
def test_a_calculation_is_at_the_prices_of_the_data_under_it(bases, same):
    source = _Gone(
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
