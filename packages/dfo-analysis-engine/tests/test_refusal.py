"""The engine-exception mapping for the verbs the differential cases do not cover,
and the composite rewrite of a `stat_var_unresolved` refusal."""

from __future__ import annotations

import pytest
from dfo_frame_grammar.grammar import ComposedUnit, StatVarPart, UnitRequest

from dfo_analysis_engine.kernel.common import StatVarUnresolvedError
from dfo_analysis_engine.kernel.compared_units import ComparedUnit, UnitVerdict, compare_cells
from dfo_analysis_engine.paired_verbs.paired import (
    PairedNoKeyMatchedError,
    PairedUnknownColumnError,
)
from dfo_analysis_engine.paired_verbs.quotient_of import QuotientOfUnitMismatchError
from dfo_analysis_engine.paired_verbs.share_of import ShareOfUnitMismatchError
from dfo_analysis_engine.paired_verbs.two_sided import NonFiniteCellError
from dfo_analysis_engine.refusal import (
    Refusal,
    RefusalCode,
    deflated_apart,
)
from dfo_analysis_engine.run.engine_refusals import (
    CompositeComponent,
    composite_refusal,
    refusal_for_engine_error,
)
from dfo_analysis_engine.verbs.aggregate import ComposedUnitSumError
from dfo_analysis_engine.verbs.compare import CompareAmbiguousSliceError, CompareUnitMismatchError

_PER_HEAD = ComposedUnit(numerator="dcid:USDollar", denominator=StatVarPart("dcid:Count_Person"))
_NGN_DONOR = UnitRequest("NGN", "constant", 2024, deflation_basis="donor")
_NGN_RECIPIENT = UnitRequest("NGN", "constant", 2024, deflation_basis="recipient")


@pytest.mark.parametrize(
    ("verb", "exc", "code", "fix"),
    [
        pytest.param(
            "sum_of",
            ComposedUnitSumError(_PER_HEAD, side="left"),
            "composed_unit_sum_unsupported",
            {"verb": "sum_of", "unit": _PER_HEAD.as_json(), "side": "left"},
            id="sum_of-names-the-side",
        ),
        pytest.param(
            "aggregate",
            ComposedUnitSumError(_PER_HEAD, side="left"),
            "composed_unit_sum_unsupported",
            {"verb": "aggregate", "unit": _PER_HEAD.as_json()},
            id="aggregate-names-no-side",
        ),
        pytest.param(
            "compare", ComposedUnitSumError(_PER_HEAD), None, None, id="compare-adds-nothing"
        ),
        pytest.param(
            "quotient_of",
            NonFiniteCellError(time_period="2022", reason="overflow"),
            "non_finite_result",
            {"group_key": {"time_period": "2022"}, "aggregation": "quotient_of"},
            id="quotient_of-overflow",
        ),
        *(
            pytest.param(
                verb,
                PairedNoKeyMatchedError(
                    left_keys=[(("destination", "country/KEN"),)],
                    right_keys=[(("observationAbout", "country/NGA"),)],
                    left_key_count=1,
                    right_key_count=3,
                ),
                f"{verb}_no_key_matched",
                {
                    "left_keys": [{"destination": "country/KEN"}],
                    "right_keys": [{"observationAbout": "country/NGA"}],
                    "left_key_count": 1,
                    "right_key_count": 3,
                },
                id=f"{verb}-no-member-pairs",
            )
            for verb in ("compare", "sum_of")
        ),
        pytest.param(
            "sum_of",
            PairedUnknownColumnError(side="left", columns=["recipient"], available=["donor"]),
            "role_ambiguous",
            {"parameter": "on", "columns": ["recipient"], "available": ["donor"], "side": "left"},
            id="sum_of-on-names-an-unknown-column",
        ),
        pytest.param(
            "compare",
            CompareAmbiguousSliceError(
                side="right", entity={}, available=["destination", "origin"], by=["destination"]
            ),
            "role_ambiguous",
            {
                "parameter": "right_entity",
                "side": "right",
                "columns": [],
                "members": ["destination"],
                "available": ["destination", "origin"],
            },
            id="compare-paired-member-ambiguous",
        ),
        pytest.param(
            "compare",
            CompareUnitMismatchError(
                left_unit=_NGN_DONOR,
                right_unit=_NGN_RECIPIENT,
                verdict=compare_cells(_NGN_DONOR, _NGN_RECIPIENT),
            ),
            "cross_frame_unit_mismatch",
            {"left": _NGN_DONOR.as_json(), "right": _NGN_RECIPIENT.as_json()},
            id="compare-deflation-bases-differ",
        ),
        pytest.param("join", ValueError("not an engine refusal"), None, None, id="other-exception"),
    ],
)
def test_each_verb_refuses_its_own_exceptions(
    verb: str, exc: Exception, code: str | None, fix: dict[str, object] | None
) -> None:
    refusal = refusal_for_engine_error(verb, exc)

    if code is None:
        assert refusal is None
        return
    assert refusal is not None
    assert (refusal.as_json()["code"], refusal.fix) == (code, fix)


_KWACHA = {"frame_ref": ComparedUnit(key="local", money=True, about={"prices": "current"})}
_PEOPLE = {"frame_ref": ComparedUnit(key="people", about={"prices": None})}
_SIDES = {"frame_ref": {"prices": "current"}}


@pytest.mark.parametrize(
    ("verdict", "told"),
    [
        (UnitVerdict("unit", _KWACHA), {"sides": _SIDES}),
        (UnitVerdict("unit", _PEOPLE), {}),
        (UnitVerdict("place", _KWACHA), {"sides": _SIDES, "places_apart": True}),
        (
            UnitVerdict("series", _KWACHA, unlike_at=frozenset({"country/ZMB"})),
            {"sides": _SIDES, "unlike_at": ["country/ZMB"], "alike_elsewhere": False},
        ),
    ],
    ids=["two-units-of-money", "a-unit-of-no-money", "two-places", "two-series"],
)
@pytest.mark.parametrize("verb", ["compare", "sum_of", "share_of", "quotient_of"])
def test_a_refusal_of_two_units_says_what_the_comparison_found(
    verb: str, verdict: UnitVerdict, told: dict[str, object]
) -> None:
    one, other = "ZMW", "CurrencyUSD"
    exc: Exception
    if verb in ("compare", "sum_of"):
        exc = CompareUnitMismatchError(left_unit=one, right_unit=other, verdict=verdict)
    else:
        error = ShareOfUnitMismatchError if verb == "share_of" else QuotientOfUnitMismatchError
        exc = error(numerator_unit=one, denominator_unit=other, verdict=verdict)

    refusal = refusal_for_engine_error(verb, exc)

    assert refusal is not None
    assert refusal.fix.items() >= told.items()
    assert ("sides" in refusal.fix) is ("sides" in told)


@pytest.mark.parametrize(
    ("left", "right", "apart"),
    [
        pytest.param(_NGN_DONOR, _NGN_RECIPIENT, True, id="one-recipe-two-bases"),
        pytest.param(
            UnitRequest("NGN", "constant", 2024, "ConversionRecipeDAC", "donor"),
            UnitRequest("NGN", "constant", 2024, "ConversionRecipeIDS", "recipient"),
            True,
            id="dac2a-donor-beside-ids-recipient",
        ),
        pytest.param(
            UnitRequest("NGN", "constant", 2024, "ConversionRecipeDAC", "donor"),
            UnitRequest("NGN", "constant", 2024, "ConversionRecipeIMF", "donor"),
            False,
            id="two-recipes-one-basis",
        ),
        pytest.param(
            _NGN_DONOR,
            UnitRequest("NGN", "constant", 2020, deflation_basis="recipient"),
            False,
            id="two-base-years",
        ),
        pytest.param(
            _NGN_DONOR, UnitRequest("NGN", "constant", 2024), False, id="one-basis-stated"
        ),
    ],
)
def test_two_units_are_deflated_apart_when_only_their_stated_bases_differ(
    left: UnitRequest, right: UnitRequest, apart: bool
) -> None:
    """The recipe a cell names plays no part, as in dfo-ai's analysis-mcp, so a DAC2a
    provider-priced side and an IDS recipient-priced side get the current-prices retry."""
    assert deflated_apart(left, right) is apart


def _retry(left: object, right: object) -> str:
    """The advice a `cross_frame_unit_mismatch` gives after the units it names."""
    message = Refusal.cross_frame_unit_mismatch(
        left_label="left", left_unit=left, right_label="right", right_unit=right
    ).message
    return message.split("inconvenient. ", 1)[1]


@pytest.mark.parametrize(
    "other",
    [
        pytest.param(_NGN_DONOR, id="converted"),
        pytest.param(_PER_HEAD, id="composed"),
    ],
)
@pytest.mark.parametrize("growth_side", ["left", "right"])
def test_a_growth_rate_side_gets_the_growth_advice_whatever_the_other_unit(
    other: object, growth_side: str
) -> None:
    """No get_data binding or quotient turns a growth rate into another unit, so the
    advice a growth beside a plain declared unit gets wins over the converted- and
    composed-unit advice."""
    pair = ("RelativeChange", other) if growth_side == "left" else (other, "RelativeChange")

    assert _retry(*pair) == _retry("RelativeChange", "dcid:USDollar")


_FAMILY = StatVarUnresolvedError(reason="several", distinct_stat_vars=["dcid:A", "dcid:B"])
_COMPOSITE = (
    CompositeComponent(role="bilateral", stat_vars=("dcid:A",)),
    CompositeComponent(role="imputed", stat_vars=("dcid:B", "dcid:C")),
)


@pytest.mark.parametrize(
    ("components", "rewritten"),
    [
        pytest.param([(), _COMPOSITE], True, id="composite-side"),
        pytest.param([()], False, id="plain-frame"),
    ],
)
def test_a_composite_refusal_names_its_components(
    components: list[tuple[CompositeComponent, ...]], rewritten: bool
) -> None:
    plain = refusal_for_engine_error("growth", _FAMILY)
    assert isinstance(plain, Refusal)

    refusal = composite_refusal(plain, components)

    assert refusal.code is RefusalCode.STAT_VAR_UNRESOLVED
    assert ("components" in refusal.fix) is rewritten
    if rewritten:
        assert refusal.fix["components"] == [
            {"role": "bilateral", "stat_vars": 1},
            {"role": "imputed", "stat_vars": 2},
        ]
        assert refusal.fix["get_data"] == {"stat_vars": "sum"}
