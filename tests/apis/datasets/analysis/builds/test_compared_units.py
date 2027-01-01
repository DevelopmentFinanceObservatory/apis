"""Two amounts of money make one figure only in one unit, whichever step takes them together."""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any, cast

import pytest
from dfo_frame_grammar.grammar import ComposedUnit, StatVarPart, UnitCell, UnitRequest

from dfo_analysis_engine.definition.lines import Lines
from dfo_analysis_engine.kernel.memberships import Memberships, PartyCells
from dfo_analysis_engine.refusal import AnalysisRefused, RefusalCode
from dfo_analysis_engine.run.evaluate import Evaluation
from dfo_apis.datasets.analysis.builds import frame_facts, stored_versions
from dfo_apis.datasets.analysis.builds.base_years import places_unchecked
from dfo_apis.datasets.analysis.builds.compared_units import compared_unit
from dfo_apis.datasets.analysis.builds.currency_years import last_years_before
from dfo_apis.datasets.analysis.builds.findings import (
    BaseYearNotChecked,
    BeforeTheEuro,
    worded,
)
from dfo_apis.datasets.analysis.builds.frame_facts import FrameFacts
from dfo_apis.datasets.analysis.builds.plan import compute_plan
from dfo_apis.datasets.analysis.builds.reader_words import Sides
from dfo_apis.datasets.analysis.builds.stored_versions import StoredVersions
from dfo_apis.datasets.analysis.builds.tree import InputVersion, calculation_plan
from dfo_apis.datasets.execution.step_refusals import step_refusal_detail
from dfo_apis.datasets.render.unit_labels import composed_prices_label
from dfo_apis.datasets.serving.builds.native_units import (
    NativeBasis,
    is_ratio,
    names_another_unit,
)
from dfo_apis.datasets.serving.builds.price_basis import (
    NativePrices,
    native_prices,
    priced_unit,
    quotient_prices,
    stored_amounts,
    version_price_basis,
    version_prices,
)
from dfo_apis.datasets.serving.builds.unit_composer import native_label, quotient_words
from dfo_apis.datasets.serving.reads.other_amounts import (
    other_amounts_caution,
    refuse_other_amounts,
    stored_amounts_caution,
)
from dfo_apis.stores.database.stored_facts import BuildFacts, findings_of
from dfo_apis.stores.database.v2_versions import Version
from dfo_data_tools.indexes.origin_catalogue.tables.series_prices import (
    SeriesAmount,
    declared_amount,
    in_current_dollars,
)
from dfo_data_tools.materialise.facets.candidates import FacetBinding
from dfo_data_tools.materialise.facets.candidates import UnitRequest as AskedUnit
from dfo_data_tools.materialise.rates.recipes import RecipeNotDeclaredError
from dfo_data_tools.materialise.run.request import MaterialisationRequest
from dfo_data_tools.materialise.vocabulary.window import RequestedWindow
from tests.apis.datasets._frame_chunks import frame_of_rows
from tests.apis.datasets.analysis.builds._inputs import (
    no_store,
    warnings_of,
    words_of,
)
from tests.apis.datasets.support.stand_ins import version_stand_in
from tests.apis.v2.support import facts_of

_CURRENT = UnitRequest(currency="USD", prices="current")
_EUROS = UnitRequest(currency="EUR", prices="current")
_DONOR = UnitRequest(currency="USD", prices="constant", base_year=2024, deflation_basis="donor")
_DONOR_2023 = UnitRequest(
    currency="USD", prices="constant", base_year=2023, deflation_basis="donor"
)
_RECIPIENT = UnitRequest(
    currency="USD", prices="constant", base_year=2024, deflation_basis="recipient"
)

_BUILT = datetime(2026, 1, 1, tzinfo=UTC)
_PLACE = "observationAbout"
_AT = {name: InputVersion(f"spec_{name * 32}", f"cv_{name * 32}") for name in "ab"}
_LINES = {name: Lines(keys=frozenset(), columns=frozenset({"place"})) for name in "ab"}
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


def _held(place: str | tuple[str, ...]) -> list[str]:
    return [place] if isinstance(place, str) else list(place)


def _version(
    version_id: str,
    *,
    dataset_id: str = "",
    qualifier: str | None = "",
    measure: str = "",
    unit: str | None = "USDollar",
    place: str | tuple[str, ...] = "country/KEN",
    population: str = "",
    inputs: dict[str, str] | None = None,
    origin: str = "",
) -> Any:
    """A stored version of two rows, whose statistical variables have the measurement `qualifier`,
    or one computed from `inputs`. With no `qualifier` at all it stores nothing of its prices. Its
    trace records its one variable, `measure`, and the native `unit` it read."""
    shape = {
        "population_type": population,
        "measured_property": {"ref": measure},
        "measurement_qualifier": qualifier or None,
    }
    identity = {"shape": shape, "entities": {_PLACE: _held(place)}}
    trace = {
        "resolved_stat_vars": [{"ref": f"dcid:{measure}"}] if measure else [],
        "facets": [
            {"axis": "unit", "ref": unit},
            *([{"axis": "provenance", "ref": origin}] if origin else []),
        ],
    }
    unread = bool(inputs) or qualifier is None
    amounts = (
        None
        if unread
        else stored_amounts(
            native_prices(dataset_id, identity=identity, trace=trace, code_index=None)
        )
    )
    return version_stand_in(
        dataset_id=dataset_id,
        version_id=version_id,
        inputs=inputs or {},
        facts=facts_of(coverage={"rows": 2}, build=BuildFacts(amounts=amounts)),
        manifest=None if unread else {"trace": trace, "definition": {"identity": identity}},
    )


def _after(spec: dict[str, Any], *over: FrameFacts, name: str = "ops_any") -> FrameFacts:
    """What is known of the result `name` of a step of `spec` over frames of which `over` is."""
    known = {"change": "absolute", "per_period": False, "limit": None, **spec}
    return frame_facts.after(SimpleNamespace(**known), over, name=name)


def _computed(dataset_id: str, known: FrameFacts, *refs: str) -> Version:
    """The stored version `cv_computed` of the frame of which `known` is known, whose rows are of
    the variables `refs`."""
    build = BuildFacts(
        amounts=stored_amounts(known.stored_prices), variables=known.variables(refs, steps={})
    )
    return Version(
        version_id="cv_computed",
        dataset_id=dataset_id,
        built_at=_BUILT,
        read_at=_BUILT,
        release=None,
        release_read_at=_BUILT,
        facts=json.loads(json.dumps(facts_of(build=build))),
        files={},
        inputs={"a": "cv_any"},
    )


def _built(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
    """The rows of `_evaluated`."""
    return _evaluated(*args, **kwargs).frame.table.to_pylist()


def _evaluated(
    monkeypatch: pytest.MonkeyPatch,
    units: tuple[UnitCell | None, UnitCell | None],
    *steps: dict[str, Any],
    qualifiers: tuple[str | None, str | None] = ("Nominal", "Nominal"),
    measures: tuple[str, str] = ("", ""),
    places: tuple[str | tuple[str, ...], str | tuple[str, ...]] = ("country/KEN", "country/KEN"),
    populations: tuple[str, str] = ("", ""),
    role: str = _PLACE,
    years: tuple[str, ...] = ("2020", "2021"),
    origin: str = "",
) -> Evaluation:
    """The calculation of `steps` over 10 in the first of `units` and 4 in the second,
    whose statistical variables are `measures` and have the measurement `qualifiers`, each at its one
    of `places` in the column `role`."""
    definition = {
        "identity_version": 2,
        "inputs": {name: version.dataset_id for name, version in _AT.items()},
        "steps": list(steps),
    }
    frames = {
        version.version_id: frame_of_rows(
            ("stat_var", role, "time_period", "value", "unit"),
            [
                (f"dcid:{measure or name}", each, year, value, unit)
                for each in _held(place)
                for year in years
            ],
        )
        for (name, version), value, unit, place, measure in zip(
            _AT.items(), (10.0, 4.0), units, places, measures, strict=True
        )
    }
    monkeypatch.setattr(
        stored_versions, "read_version_frame", lambda version, *, reads: frames[version.version_id]
    )
    source = StoredVersions(
        stored_inputs=no_store(
            definitions={
                version.dataset_id: {"identity_version": 2, "roles": {"place": _held(place)}}
                for version, place in zip(_AT.values(), places, strict=True)
            }
        ),
        reads={},
        enrichment=None,  # ty: ignore[invalid-argument-type]
        groupby_index=None,
    ).reading(definition)
    for version, qualifier, measure, unit, place, population in zip(
        _AT.values(), qualifiers, measures, units, places, populations, strict=True
    ):
        source.stored_inputs.versions[version.version_id] = _version(
            version.version_id,
            dataset_id=version.dataset_id,
            qualifier=qualifier,
            measure=measure,
            place=place,
            population=population,
            unit=unit if unit is None or isinstance(unit, str) else "CurrencyUSD",
            origin=origin,
        )
    request = calculation_plan(definition, versions=_AT, lines=_LINES)
    try:
        computed = compute_plan(request, source=source, memberships=_MEMBERSHIPS)
    except AnalysisRefused as refused:
        refused.args = (step_refusal_detail(refused, definition, lines=_LINES),)
        raise
    return computed.evaluation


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


@pytest.mark.parametrize("ratio", [_SHARE, _QUOTIENT], ids=["share", "quotient"])
def test_the_years_of_a_ratio_of_two_stored_datasets_are_not_added(monkeypatch, ratio):
    years = {"as": "s", "op": "aggregate", "input": "r", "by": [], "period": "all"}
    units = (_CURRENT, _CURRENT)

    with pytest.raises(AnalysisRefused) as refused:
        _built(monkeypatch, units, _two(ratio), {**years, "operation": "sum"})

    assert refused.value.code is RefusalCode.COMPOSED_UNIT_SUM_UNSUPPORTED
    assert _built(monkeypatch, units, _two(ratio), {**years, "operation": "mean"})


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


_EXPORTS_IN_DOLLARS = "worldBank/NE_EXP_GNFS_CD"
_AID, _AID_IN_DOLLARS = "worldBank/DT_ODA_ODAT_KD", "worldBank/DT_ODA_ODAT_CD"
_DOLLARS = ("USDollar", "USDollar")


@pytest.mark.parametrize("step", [_QUOTIENT, _SHARE, _DIFFERENCE, _SUM])
@pytest.mark.parametrize(
    ("units", "qualifiers", "measures", "found", "edit", "edited"),
    [
        pytest.param(
            (None, None),
            ("", ""),
            (_AID, _REAL_GDP),
            "a is in US dollars at constant prices, whose base year the data does not state",
            f"Read {_AID_IN_DOLLARS} for a, and read {_GDP} for b.",
            (_DOLLARS, (_AID_IN_DOLLARS, _GDP), ("", "")),
            id="two-base-years",
        ),
        pytest.param(
            (None, None),
            ("", ""),
            (_REAL_GDP, _LOCAL_GDP),
            "b is in the local currency of each place at current prices",
            f"Read {_GDP} for a, and read {_GDP} for b.",
            (_DOLLARS, (_GDP, _GDP), ("", "")),
            id="real-and-local",
        ),
        pytest.param(
            ("CurrencyKES", None),
            ("Nominal", ""),
            ("Spending", _LOCAL_GDP),
            "a is in KES at current prices",
            f"State current US dollars in the definition of a, and read {_GDP} for b.",
            ((_CURRENT, "USDollar"), ("Spending", _GDP), ("Nominal", "")),
            id="convertible-and-local",
        ),
        pytest.param(
            ("USDollar", "USDollar"),
            ("RealValue", "Nominal"),
            ("Real", "Amount"),
            "a is in US dollars at constant prices, whose base year the data does not state",
            "use a with figures of the same series alone",
            (_DOLLARS, ("Real", "Real"), _REAL),
            id="no-current-series",
        ),
        pytest.param(
            (None, None),
            ("", ""),
            ("worldBank/GC_TAX_INTT_CN", "worldBank/NY_GDP_MKTP_KN"),
            "a is in the local currency of each place at current prices",
            "use a with other series of the World Development Indicators in the same currency",
            ((None, None), ("worldBank/GC_TAX_INTT_CN", "worldBank/GC_REV_XGRT_CN"), ("", "")),
            id="local-with-no-dollars",
        ),
        pytest.param(
            ("PPPInternationalDollar", "USDollar"),
            _NOMINAL,
            ("One", "Two"),
            "a is in purchasing-power dollars at current prices",
            "use a with figures of the same series alone",
            (("PPPInternationalDollar",) * 2, ("One", "One"), _NOMINAL),
            id="purchasing-power",
        ),
    ],
)
def test_a_refusal_says_what_each_side_is_in_and_its_edit_builds(
    monkeypatch, step, units, qualifiers, measures, found, edit, edited
):
    with pytest.raises(AnalysisRefused) as refused:
        _built(monkeypatch, units, _two(step), qualifiers=qualifiers, measures=measures)

    assert refused.value.code in (
        RefusalCode.CROSS_FRAME_UNIT_MISMATCH,
        RefusalCode.CROSS_FRAME_UNIT_UNBOUND,
    )
    assert found in str(refused.value)
    assert edit in str(refused.value)
    in_units, series, stated = edited
    assert _built(monkeypatch, in_units, _two(step), qualifiers=stated, measures=series)


_PER_HEAD_IN_DOLLARS = "undata/UNIT_MEASURE-RATIO_CR_USD_PER_COUNT_POP"
_HEALTH = "undata/who/SERIES-GHED_PER_CAP"
_PAY = "undata/ilo/SERIES-EAR_EMTA_NB_PPP"
_PRODUCT = "undata/unido/SERIES-NA_COD"


@pytest.mark.parametrize("step", [_QUOTIENT, _SHARE, _DIFFERENCE, _SUM])
@pytest.mark.parametrize("turned", [False, True])
@pytest.mark.parametrize(
    ("unit", "indicator"),
    [
        (_PER_HEAD_IN_DOLLARS, _HEALTH),
        ("undata/UNIT_MEASURE-CR_USD_PPP_2021", _PAY),
        ("undata/UNIT_MEASURE-CR_USD_K", _PRODUCT),
    ],
)
def test_two_breakdowns_of_one_indicator_are_one_unit(monkeypatch, step, turned, unit, indicator):
    """Women and men, government and total, one product and all of them: each is a variable."""
    variables = (f"{indicator}.PART--ONE", f"{indicator}.PART--TWO")
    rows = _built(
        monkeypatch,
        (unit, unit),
        _two(step),
        qualifiers=("", ""),
        measures=variables[::-1] if turned else variables,
        populations=(indicator, indicator),
    )

    assert len(rows) == 2


@pytest.mark.parametrize("names", [("a", "b"), ("b", "a")])
@pytest.mark.parametrize(
    ("unit", "indicator", "other", "measure"),
    [
        (_PER_HEAD_IN_DOLLARS, _HEALTH, None, "worldBank/NY_GDP_PCAP_KD"),
        (_PER_HEAD_IN_DOLLARS, _HEALTH, "USDollar", "worldBank/NY_GDP_PCAP_CD"),
        (
            "undata/UNIT_MEASURE-RATIO_CR_USD_PPP_PER_COUNT_POP",
            "undata/undphdro/SERIES-HDI_gnipc",
            "USDollar",
            "worldBank/NY_GDP_PCAP_CD",
        ),
    ],
)
def test_un_amounts_per_head_divide_by_no_other_money(
    monkeypatch, names, unit, indicator, other, measure
):
    step = {"as": "r", "input": names[0], "of": names[1], **_QUOTIENT}
    with pytest.raises(AnalysisRefused) as refused:
        _built(
            monkeypatch,
            (unit, other),
            step,
            qualifiers=("", ""),
            measures=(f"{indicator}.PART--ONE", measure),
            populations=(indicator, ""),
        )

    assert refused.value.code is RefusalCode.CROSS_FRAME_UNIT_MISMATCH
    assert "at prices that the data does not state" in str(refused.value)


@pytest.mark.parametrize("step", [_QUOTIENT, _DIFFERENCE])
def test_constant_figures_that_a_definition_calls_current_dollars_are_constant(monkeypatch, step):
    """No conversion starts from constant prices, so the figures under the unit are the native
    ones."""
    with pytest.raises(AnalysisRefused) as refused:
        _built(
            monkeypatch,
            (_CURRENT, "USDollar"),
            _two(step),
            qualifiers=("", ""),
            measures=(_REAL_GDP, _GDP),
        )

    assert "a is in US dollars at constant prices" in str(refused.value)
    assert f"Read {_GDP} for a." in str(refused.value)


def test_a_reader_can_state_the_prices_that_the_data_does_not(monkeypatch):
    measures = ("undata/who/SERIES-CIG_PRICE_USD", _GDP)
    of_series = {"qualifiers": ("", ""), "measures": measures}
    with pytest.raises(AnalysisRefused) as refused:
        _built(monkeypatch, _DOLLARS, _two(_QUOTIENT), **of_series)

    assert "only if you know that its figures are at current prices" in str(refused.value)
    assert _built(monkeypatch, (_CURRENT, "USDollar"), _two(_QUOTIENT), **of_series)


_KEPT = [
    {
        "as": f"{name}_total",
        "op": "aggregate",
        "input": name,
        "by": ["place", "period"],
        "operation": "sum",
    }
    for name in "ab"
]
_FILTERED = [
    {
        "as": f"{name}_total",
        "op": "filter",
        "input": name,
        "where": {"column": "place", "in": ["country/KEN"]},
    }
    for name in "ab"
]


@pytest.mark.parametrize("before", [_KEPT, _FILTERED], ids=["sum", "filter"])
@pytest.mark.parametrize("turned", [False, True])
@pytest.mark.parametrize(("other", "same"), [(_REAL_GDP, True), (_AID, False)])
def test_a_collection_matches_after_other_steps(monkeypatch, before, turned, other, same):
    measures = ("worldBank/NE_EXP_GNFS_KD", other)
    steps = [*before, {**_two(_QUOTIENT), "input": "a_total", "of": "b_total"}]

    def built():
        return _built(
            monkeypatch,
            (None, None),
            *steps,
            qualifiers=("", ""),
            measures=measures[::-1] if turned else measures,
        )

    if same:
        assert len(built()) == 2
        return
    with pytest.raises(AnalysisRefused):
        built()


_EXPORTS = "worldBank/NE_EXP_GNFS_"
_OUTPUT = "worldBank/NY_GDP_MKTP_"


@pytest.mark.parametrize("step", [_QUOTIENT, _SHARE, _DIFFERENCE, _SUM])
@pytest.mark.parametrize("names", [("a", "b"), ("b", "a")])
@pytest.mark.parametrize(
    ("units", "measures", "same"),
    [
        pytest.param((None, None), (_EXPORTS + "KD", _OUTPUT + "KD"), True, id="constant-dollars"),
        pytest.param((None, None), (_EXPORTS + "CN", _OUTPUT + "CN"), True, id="local-currency"),
        pytest.param((None, None), (_EXPORTS + "KN", _OUTPUT + "KN"), True, id="constant-local"),
        pytest.param(
            (None, None),
            ("worldBank/GC_TAX_INTT_CN", "worldBank/GC_REV_XGRT_CN"),
            True,
            id="local-currency-taxes",
        ),
        pytest.param((None, None), (_OUTPUT + "PP_KD", _REAL_GDP), False, id="constant-ppp"),
        pytest.param((None, None), (_EXPORTS + "KN", _OUTPUT + "CN"), False, id="local-prices"),
        # Aid is at another base year than output.
        pytest.param((None, None), ("worldBank/DT_ODA_ODAT_KD", _REAL_GDP), False, id="aid"),
        pytest.param((None, "USDollar"), (_REAL_GDP, "Other"), False, id="another-source"),
        # The World Bank serves both in US dollars.
        pytest.param(("USDollar",) * 2, (_OUTPUT + "PP_CD", _GDP), False, id="current-ppp"),
        pytest.param(
            ("USDollar", "USDollar"),
            ("worldBank/NE_CON_PRVT_PP_CD", _OUTPUT + "PP_CD"),
            True,
            id="one-ppp-collection",
        ),
        # The World Bank serves one of the two with no unit.
        pytest.param(
            (None, "USDollar"),
            ("worldBank/NE_CON_PCAP_PP_CD", _OUTPUT + "PP_CD"),
            True,
            id="one-ppp-collection-one-unit",
        ),
    ],
)
def test_two_series_are_one_unit_by_the_currency_prices_and_collection_declared(
    monkeypatch, step, names, units, measures, same
):
    step = {"as": "r", "input": names[0], "of": names[1], **step}
    qualifiers = tuple("RealValue" if each == "Other" else "" for each in measures)

    def built():
        return _built(monkeypatch, units, step, qualifiers=qualifiers, measures=measures)

    if same:
        assert len(built()) == 2
        return
    with pytest.raises(AnalysisRefused) as refused:
        built()
    assert refused.value.code in (
        RefusalCode.CROSS_FRAME_UNIT_MISMATCH,
        RefusalCode.CROSS_FRAME_UNIT_UNBOUND,
    )


_TWO_PLACES = ("country/KEN", "country/GHA")
_TOTALS = [
    {"as": f"{name}_total", "op": "aggregate", "input": name, "by": ["period"], "operation": "sum"}
    for name in "ab"
]


@pytest.mark.parametrize("step", [_QUOTIENT, _SHARE, _DIFFERENCE, _SUM])
@pytest.mark.parametrize("totals", [False, True], ids=["rows", "without-the-place"])
@pytest.mark.parametrize(
    ("unit", "measure"),
    [(None, _LOCAL_GDP), ("undata/UNIT_MEASURE-CR_LCU", "undata/ilo/SERIES-EAR_EMTA_NB_LCU")],
    ids=["no-unit", "currency-with-no-name"],
)
def test_local_currency_is_one_unit_at_one_place_alone(monkeypatch, step, totals, unit, measure):
    """The place is in the rows, or in the definition of the data under a step without it."""
    steps = [_two(step)]
    if totals:
        steps = [*_TOTALS, {**_two(step), "input": "a_total", "of": "b_total"}]
    of_one = {"qualifiers": ("", ""), "measures": (measure, measure)}

    assert len(_built(monkeypatch, (unit, unit), *steps, **of_one)) == 2
    with pytest.raises(AnalysisRefused) as refused:
        _built(monkeypatch, (unit, unit), *steps, **of_one, places=_TWO_PLACES)

    assert refused.value.code is RefusalCode.CROSS_FRAME_UNIT_MISMATCH
    assert "Use figures of one place on both sides" in str(refused.value)

    both = {"places": (_TWO_PLACES, _TWO_PLACES)}
    if totals or step["op"] == "compare":
        return
    with pytest.raises(AnalysisRefused) as refused:
        _built(monkeypatch, (unit, unit), *steps, **of_one, **both)

    assert "Pair the two sides by place" in str(refused.value)
    paired = {**_two(step), "by": ["place"], "match": "keyed"}
    assert len(_built(monkeypatch, (unit, unit), paired, **of_one, **both)) == 4


_JAMAICA = "country/JAM"
_LOCAL_REAL = {"qualifiers": ("", ""), "measures": (_EXPORTS + "KN", _OUTPUT + "KN")}


@pytest.mark.parametrize("step", [_QUOTIENT, _SHARE, _DIFFERENCE, _SUM])
@pytest.mark.parametrize("totals", [False, True], ids=["rows", "without-the-place"])
def test_a_place_with_no_one_base_year_has_one_unit_with_the_same_series_alone(
    monkeypatch, step, totals
):
    """Jamaica's exports are at the prices of one year, and its output at those of another."""
    steps = [_two(step)]
    if totals:
        steps = [*_TOTALS, {**_two(step), "input": "a_total", "of": "b_total"}]

    def built(ends: str, *, output: str = _OUTPUT, unit: str | None = None):
        of = {"qualifiers": ("", ""), "measures": (output + ends, _OUTPUT + ends)}
        return _built(monkeypatch, (unit, unit), *steps, **of, places=(_JAMAICA, _JAMAICA))

    with pytest.raises(AnalysisRefused) as refused:
        built("KN", output=_EXPORTS)

    assert refused.value.code is RefusalCode.CROSS_FRAME_UNIT_MISMATCH
    names = ("a_total", "b_total") if totals else ("a", "b")
    dollars = f"read {_EXPORTS}KD for {names[0]} and {_OUTPUT}KD for {names[1]}"
    assert dollars in str(refused.value).replace("Read", "read")
    assert "read both sides in current local currency" in str(refused.value)
    assert "leave out" not in str(refused.value).lower()
    # Each edit it names builds, and so does the series with itself.
    assert len(built("KD", output=_EXPORTS)) == 2
    assert len(built("CN", output=_EXPORTS)) == 2
    assert len(built("KN")) == 2


@pytest.mark.parametrize("kept", ["a", "b"])
def test_a_place_with_no_one_base_year_is_named_and_left_out_of_a_pairing(monkeypatch, kept):
    held = ("country/GHA", _JAMAICA, "country/KEN", "country/PNG")
    paired = {**_two(_PER_PLACE)}

    def built(*steps, places=(held, held)):
        return _built(monkeypatch, (None, None), *steps, **_LOCAL_REAL, places=places)

    with pytest.raises(AnalysisRefused) as refused:
        built(paired)

    assert f"Leave out {_JAMAICA} and country/PNG with a filter step" in str(refused.value)
    others = {"column": "place", "in": ["country/GHA", "country/KEN"]}
    keeps = {"as": "others", "op": "filter", "input": kept, "where": others}
    side = "input" if kept == "a" else "of"
    assert len(built(keeps, {**paired, side: "others"})) == 4
    # A place that one side alone has is in no pair.
    assert len(built(paired, places=(held, ("country/GHA", "country/KEN")))) == 4
    of_one = {**keeps, "where": {"column": "place", "in": [_JAMAICA]}}
    with pytest.raises(AnalysisRefused) as refused:
        built(of_one, {**paired, side: "others"})
    assert "Leave out" not in str(refused.value)


@pytest.mark.parametrize(
    ("exports", "place", "offered"),
    [
        (_EXPORTS, "country/JAM", True),
        (_EXPORTS, "country/USA", True),
        (_EXPORTS, "country/PNG", False),
        (_EXPORTS, "country/ERI", False),
        ("worldBank/NV_AGR_TOTL_", "country/PNG", True),
    ],
)
def test_a_refusal_offers_constant_dollars_only_where_both_series_have_them(
    monkeypatch, exports, place, offered
):
    of_two = {"qualifiers": ("", ""), "measures": (exports + "KN", _OUTPUT + "KN")}
    with pytest.raises(AnalysisRefused) as refused:
        _built(monkeypatch, (None, None), _two(_QUOTIENT), **of_two, places=(place, place))

    assert ("in constant US dollars" in str(refused.value)) is offered
    assert "read both sides in current local currency" in str(refused.value).replace("Read", "read")


_VENEZUELA, _FARMING = "country/VEN", "worldBank/NV_AGR_TOTL_"


@pytest.mark.parametrize("step", [_SHARE, _DIFFERENCE])
def test_two_series_per_person_are_compared_by_the_base_years_of_their_amounts(monkeypatch, step):
    """No step divides one ratio by another as a quotient, whatever their units."""
    people = StatVarPart("dcid:Count_Person")

    def built(first: str, place: str) -> Evaluation:
        series = (first + "KN", _OUTPUT + "KN")
        units = tuple(ComposedUnit(StatVarPart(f"dcid:{each}"), people) for each in series)
        of = {"qualifiers": ("", ""), "measures": series, "places": (place, place)}
        return _evaluated(monkeypatch, units, _two(step), **of)

    with pytest.raises(AnalysisRefused) as refused:
        built(_EXPORTS, _JAMAICA)

    assert refused.value.code is RefusalCode.CROSS_FRAME_UNIT_MISMATCH
    assert "read both sides in current local currency" in str(refused.value).replace("Read", "read")
    for first, place, unsure in (
        (_OUTPUT, _JAMAICA, []),
        (_EXPORTS, "country/KEN", []),
        (_EXPORTS, _VENEZUELA, []),
        (_FARMING, _VENEZUELA, [_VENEZUELA]),
    ):
        found = built(first, place)
        assert places_unchecked(found, inputs=[], each_place_alone=False) == unsure


@pytest.mark.parametrize("step", [_QUOTIENT, _SHARE, _DIFFERENCE, _SUM])
@pytest.mark.parametrize("totals", [False, True], ids=["rows", "without-the-place"])
@pytest.mark.parametrize(("place", "part"), [(_VENEZUELA, _FARMING), ("country/AFG", _EXPORTS)])
def test_two_series_whose_base_year_cannot_be_checked_combine_and_name_the_place(
    monkeypatch, step, totals, place, part
):
    """Venezuela's exports and its output are shown to have one base year, and its farming is not."""
    steps = [_two(step)]
    if totals:
        steps = [*_TOTALS, {**_two(step), "input": "a_total", "of": "b_total"}]

    def unchecked(first: str, second: str, at: str = place) -> list[str]:
        of = {"qualifiers": ("", ""), "measures": (first, second)}
        found = _evaluated(monkeypatch, (None, None), *steps, **of, places=(at, at))
        assert found.frame.num_rows == 2
        return places_unchecked(found, inputs=[], each_place_alone=False)

    assert unchecked(part + "KN", _OUTPUT + "KN") == [place]
    assert unchecked(_EXPORTS + "KN", _OUTPUT + "KN", _VENEZUELA) == []
    for same_unit in ((_OUTPUT + "KN", _OUTPUT + "KN"), (part + "CN", _OUTPUT + "CN")):
        assert unchecked(*same_unit) == []
    assert unchecked(_EXPORTS + "KN", _OUTPUT + "KN", "country/KEN") == []


def test_a_place_that_no_row_rests_on_is_not_named(monkeypatch):
    places = ("country/GHA", "country/KEN", _VENEZUELA)
    others = {"column": "place", "in": ["country/GHA", "country/KEN"]}
    keeps = {"as": "others", "op": "filter", "input": "r", "where": others}

    of = {"qualifiers": ("", ""), "measures": (_FARMING + "KN", _OUTPUT + "KN")}

    def unchecked(*steps, alone: bool, inputs=()):
        found = _evaluated(monkeypatch, (None, None), *steps, **of, places=(places, places))
        return places_unchecked(found, inputs=inputs, each_place_alone=alone)

    assert unchecked(_two(_PER_PLACE), alone=True) == [_VENEZUELA]
    assert unchecked(_two(_PER_PLACE), keeps, alone=True) == []
    # A rank among the places rests on those that a later step leaves out.
    assert unchecked(_two(_PER_PLACE), keeps, alone=False) == [_VENEZUELA]
    [caution] = worded([BaseYearNotChecked(("country/KEN",), True)], words_of(Sides([], {})))
    kept = facts_of(warnings=[caution.warning], build=BuildFacts(findings=findings_of([caution])))
    stored = cast("Version", SimpleNamespace(facts=kept))
    assert unchecked(_two(_PER_PLACE), alone=True, inputs=[stored]) == ["country/KEN", _VENEZUELA]


def test_a_change_in_per_cent_and_a_ratio_of_one_series_have_no_base_year(monkeypatch):
    changes = [{**_GROWTH, "as": f"{name}_g", "input": name} for name in "ab"]
    compared = {**_two(_DIFFERENCE), "input": "a_g", "of": "b_g"}
    places = (_JAMAICA, _JAMAICA)
    assert _built(monkeypatch, (None, None), *changes, compared, **_LOCAL_REAL, places=places)

    exports, output = (StatVarPart(f"dcid:{each}") for each in _LOCAL_REAL["measures"])
    amount = SeriesAmount("local", "constant", "World Development Indicators")
    native = NativePrices(
        prices=frozenset({"constant"}),
        series=frozenset({"Exports"}),
        amounts=frozenset({amount}),
        places=frozenset({_JAMAICA}),
    )
    people = StatVarPart("dcid:Count_Person")
    assert not compared_unit(ComposedUnit(exports, output), native=native).apart_at
    assert _JAMAICA in compared_unit(ComposedUnit(exports, people), native=native).apart_at


@pytest.mark.parametrize("step", [_QUOTIENT, _SHARE])
def test_totals_that_dropped_the_one_place_a_filter_kept_say_to_keep_it(monkeypatch, step):
    """The definitions hold two places, so the rows of a total no longer tell which one it is of."""
    of_two = {
        "qualifiers": ("", ""),
        "measures": (_LOCAL_GDP, _LOCAL_GDP),
        "places": (_TWO_PLACES, _TWO_PLACES),
    }
    of_one = [{**each, "as": f"{each['input']}_one"} for each in _FILTERED]
    totals = [{**each, "input": f"{each['input']}_one"} for each in _TOTALS]
    ratio = {**_two(step), "input": "a_total", "of": "b_total"}
    with pytest.raises(AnalysisRefused) as refused:
        _built(monkeypatch, (None, None), *of_one, *totals, ratio, **of_two)

    edit = "Keep place in the by of a_total and b_total, and pair the two sides by place"
    assert edit in str(refused.value)
    kept = [{**each, "by": ["place", "period"]} for each in totals]
    paired = {**ratio, "by": ["place"], "match": "keyed"}
    assert len(_built(monkeypatch, (None, None), *of_one, *kept, paired, **of_two)) == 2


@pytest.mark.parametrize(
    ("measure", "unit"),
    [(_LOCAL_GDP, None), ("undata/ilo/SERIES-EAR_EMTA_NB_LCU", "undata/UNIT_MEASURE-CR_LCU")],
)
@pytest.mark.parametrize("operation", ["sum", "mean", "max"])
def test_local_currency_of_several_places_makes_no_one_figure(
    monkeypatch, measure, unit, operation
):
    def built(*steps, series=measure, cell=unit):
        return _built(
            monkeypatch,
            (cell, cell),
            *steps,
            qualifiers=("", ""),
            measures=(series, series),
            places=(_TWO_PLACES, "country/KEN"),
        )

    total = {**_TOTALS[0], "operation": operation}
    with pytest.raises(AnalysisRefused) as refused:
        built(total)

    assert refused.value.code is RefusalCode.UNIT_HETEROGENEOUS
    assert "puts several places into one figure" in str(refused.value)
    assert (f"read {_GDP} for a" in str(refused.value)) is (measure == _LOCAL_GDP)
    # Each edit it names builds: the places apart, and the series in dollars.
    assert len(built({**total, "by": ["place", "period"]})) == 4
    assert len(built(total, series=_GDP, cell="USDollar")) == 2
    # A total of one place is of one currency.
    assert len(built({**total, "input": "b"})) == 2
    rank = {"as": "top", "op": "rank", "input": "a", "by": "value", "period": 2021}
    rank |= {"order": "desc", "limit": 10}
    with pytest.raises(AnalysisRefused) as refused:
        built(rank)
    assert "ranks several places together" in str(refused.value)
    assert "Keep one place with a filter step before it" in str(refused.value)
    of_one = {"column": "place", "in": ["country/KEN"]}
    kept_one = {"as": "one", "op": "filter", "input": "a", "where": of_one}
    assert len(built(kept_one, {**rank, "input": "one"})) == 1
    assert len(built(rank, series=_GDP, cell="USDollar")) == 2
    # So do changes, shares and a listing within each place.
    assert len(built({**_GROWTH, "input": "a"})) == 2
    of_itself = {**_QUOTIENT, "as": "r", "input": "a", "of": "a", "match": "keyed"}
    of_itself["by"] = ["place"]
    assert len(built(of_itself)) == 4
    kept = {"column": "place", "in": list(_TWO_PLACES)}
    assert len(built({"as": "l", "op": "filter", "input": "a", "where": kept})) == 4


_RANK = {"as": "top", "op": "rank", "input": "a", "by": "value", "order": "desc", "limit": 10}


def _of_places(monkeypatch, *steps, places, measure=_LOCAL_GDP, unit=None, years=("2020", "2021")):
    return _built(
        monkeypatch,
        (unit, unit),
        *steps,
        qualifiers=("", ""),
        measures=(measure, measure),
        places=(places, places),
        years=years,
    )


@pytest.mark.parametrize(
    ("places", "unit", "label"),
    [
        (("country/DEU", "country/FRA"), "CurrencyEUR", "Current euros"),
        (("country/BEN", "country/SEN"), "CurrencyXOF", "Current West African CFA francs"),
        (("country/CMR", "country/GAB"), "CurrencyXAF", "Current Central African CFA francs"),
    ],
)
def test_amounts_of_places_with_one_currency_are_added_up_and_ranked_in_it(
    monkeypatch, places, unit, label
):
    basis = NativeBasis("current", currency="local")
    for operation, value in (("sum", 20.0), ("mean", 10.0)):
        rows = _of_places(monkeypatch, {**_TOTALS[0], "operation": operation}, places=places)
        assert [(row["value"], row["unit"]["ref"]) for row in rows] == [(value, unit)] * 2
    ranked = _of_places(monkeypatch, {**_RANK, "period": 2021}, places=places)
    assert [row["unit"]["ref"] for row in ranked] == [unit] * 2
    assert native_label(unit, basis, None) == label
    # Two totals in one currency divide.
    ratio = {**_two(_QUOTIENT), "input": "a_total", "of": "b_total"}
    assert _of_places(monkeypatch, *_TOTALS, ratio, places=places)[0]["value"] == 2.5


@pytest.mark.parametrize(
    ("places", "measure"),
    [
        pytest.param(("country/DEU", "country/SEN"), _LOCAL_GDP, id="two-currencies"),
        pytest.param(("country/SEN", "country/CMR"), _LOCAL_GDP, id="two-cfa-francs"),
        pytest.param(("country/ISR", "country/PSE"), _LOCAL_GDP, id="served-in-dollars"),
        pytest.param(("country/DEU", "country/KEN"), _LOCAL_GDP, id="one-not-known"),
        pytest.param(("country/DEU", "country/FRA"), "worldBank/NY_GDP_MKTP_KN", id="constant"),
    ],
)
@pytest.mark.parametrize("step", [_TOTALS[0], {**_RANK, "period": 2021}], ids=["sum", "rank"])
def test_amounts_are_not_put_together_where_one_currency_is_not_shown(
    monkeypatch, step, places, measure
):
    with pytest.raises(AnalysisRefused) as refused:
        _of_places(monkeypatch, step, places=places, measure=measure)

    assert refused.value.code is RefusalCode.UNIT_HETEROGENEOUS
    assert "local currency of each place" in str(refused.value)
    in_dollars = _GDP if measure == _LOCAL_GDP else in_current_dollars(measure)
    assert f"read {in_dollars} for a" in str(refused.value)
    assert _of_places(monkeypatch, step, places=places, measure=in_dollars, unit="USDollar")


def test_years_before_a_place_had_the_currency_are_refused_with_the_first_that_all_have(
    monkeypatch,
):
    at = {"places": ("country/DEU", "country/HRV"), "years": ("2022", "2023", "2024")}
    with pytest.raises(AnalysisRefused) as refused:
        _of_places(monkeypatch, _TOTALS[0], **at)
    assert "country/HRV did not use" in str(refused.value)
    assert "Keep the periods from 2023 with a filter step before it" in str(refused.value)
    assert f"read {_GDP} for a" in str(refused.value)
    where = {"column": "period", "comparison": ">=", "value": 2023}
    kept = {"as": "kept", "op": "filter", "input": "a", "where": where}
    assert len(_of_places(monkeypatch, kept, {**_TOTALS[0], "input": "kept"}, **at)) == 2

    # A ranking reads the years of its period alone.
    over = {**_RANK, "operation": "mean"}
    with pytest.raises(AnalysisRefused) as refused:
        _of_places(monkeypatch, {**over, "period": {"from": 2022, "to": 2024}}, **at)
    assert "Give the step top a period that starts in 2023 or later" in str(refused.value)
    assert len(_of_places(monkeypatch, {**over, "period": {"from": 2023, "to": 2024}}, **at)) == 2


@pytest.mark.parametrize(
    ("series", "unit", "of_each_place"),
    [
        ("who/GDO_q18x2x1_1", None, True),
        ("undata/who/SERIES-DEM_RES_EXP_SR", "undata/UNIT_MEASURE-CR_LCU", True),
        ("who/GHED_CHE_pc_US_SHA2011", None, False),
        ("undata/sdg/SERIES-GF_COM_PPPI_KD", "undata/UNIT_MEASURE-CR_USD_K", False),
    ],
)
def test_two_places_of_a_series_match_by_the_currency_its_source_states(
    monkeypatch, series, unit, of_each_place
):
    def built(places):
        of_two = {"measures": (series, series), "places": places, "qualifiers": ("", "")}
        return _built(monkeypatch, (unit, unit), _two(_QUOTIENT), **of_two)

    assert built(("country/KEN", "country/KEN"))
    if not of_each_place:
        assert built(_TWO_PLACES)
        return
    with pytest.raises(AnalysisRefused) as refused:
        built(_TWO_PLACES)
    assert refused.value.code is RefusalCode.CROSS_FRAME_UNIT_MISMATCH
    assert "local currency" in str(refused.value)


@pytest.mark.parametrize("rate", ["NY_GDP_PCAP", "SL_EMP_PCAP"])
def test_a_growth_rate_of_real_output_is_no_amount(monkeypatch, rate):
    measures = (f"undata/sdg/SERIES-{rate}", "worldBank/NY_GDP_MKTP_KD_ZG")
    of_two = {"measures": measures, "qualifiers": ("", "")}

    assert len(_built(monkeypatch, ("Percent", "Percent"), _two(_DIFFERENCE), **of_two)) == 2


_TAX = "worldBank/GC_TAX_TOTL_CN"
_PER_PLACE = {"op": "share", "operation": "quotient", "by": ["place"], "match": "keyed"}


def _total_at(name: str, place: str) -> list[dict[str, Any]]:
    """The total of the input `name` at `place`, as a step named after both, without the place."""
    where = {"column": "place", "in": [f"country/{place}"]}
    return [
        {"as": f"{name}_{place}_rows", "op": "filter", "input": name, "where": where},
        {**_TOTALS[0], "as": f"{name}_{place}", "input": f"{name}_{place}_rows"},
    ]


@pytest.mark.parametrize("step", [_DIFFERENCE, _SHARE])
def test_local_currency_per_head_of_two_places_is_refused_with_its_reason(monkeypatch, step):
    parts = [each for name in "ab" for place in ("KEN", "GHA") for each in _total_at(name, place)]
    per_head = [
        {**_QUOTIENT, "as": place, "input": f"a_{place}", "of": f"b_{place}"}
        for place in ("KEN", "GHA")
    ]

    def built(*steps, measure=_LOCAL_GDP, unit=None):
        return _built(
            monkeypatch,
            (unit, None),
            *parts,
            *per_head,
            *steps,
            qualifiers=("", ""),
            measures=(measure, "Count_Person"),
            places=(_TWO_PLACES, _TWO_PLACES),
        )

    with pytest.raises(AnalysisRefused) as refused:
        built({"as": "r", "input": "KEN", "of": "GHA", **step})

    assert refused.value.code is RefusalCode.CROSS_FRAME_UNIT_MISMATCH
    assert "KEN and GHA are in the local currency of each place" in str(refused.value)
    assert f"read {_GDP} for the amounts of KEN" in str(refused.value)
    ratio = {"as": "r", "input": "KEN", "of": "GHA", **step}
    assert built(ratio, measure=_GDP, unit="USDollar")
    rank = {"as": "r", "op": "rank", "by": "value", "period": 2021, "order": "desc", "limit": 10}
    both = {"as": "both", "input": "a", "of": "b", **_PER_PLACE}
    with pytest.raises(AnalysisRefused) as refused:
        built(both, {**rank, "input": "both"})
    assert "ranks several places together" in str(refused.value)
    assert len(built(both, {**rank, "input": "both"}, measure=_GDP, unit="USDollar")) == 2


@pytest.mark.parametrize(
    ("rate", "other", "same"),
    [
        ("PA_NUS_FCRF", (_GDP, "USDollar"), True),
        ("PA_NUS_ATLS", (_GDP, "USDollar"), True),
        ("PA_NUS_FCRF", (_REAL_GDP, None), False),
        ("PA_NUS_FCRF", (_OUTPUT + "PP_CD", "USDollar"), False),
        ("PA_NUS_PPP", (_OUTPUT + "PP_CD", "USDollar"), True),
        ("PA_NUS_PRVT_PP", (_OUTPUT + "PP_CD", "USDollar"), True),
        ("PA_NUS_PPP", (_GDP, "USDollar"), False),
        ("PA_NUS_PRVT_PP", (_GDP, "USDollar"), False),
    ],
)
def test_local_currency_over_an_exchange_rate_is_in_the_currency_of_the_rate(rate, other, same):
    native = NativePrices(
        prices=frozenset({"current"}),
        series=frozenset({"tax"}),
        amounts=frozenset({declared_amount([_TAX])}),
        in_dollars=frozenset({None}),
        places=frozenset({None}),
        unnamed=True,
    )
    converted = compared_unit(
        ComposedUnit(StatVarPart(f"dcid:{_TAX}"), StatVarPart(f"dcid:worldBank/{rate}")),
        native=native,
    )
    series, unit = other
    amount = declared_amount([series])
    assert amount is not None
    beside = compared_unit(
        unit,
        native=NativePrices(
            prices=frozenset({amount.prices}),  # ty: ignore[invalid-argument-type]
            series=frozenset({series}),
            amounts=frozenset({amount}),
            unnamed=unit is None,
        ),
    )

    assert converted.money and beside.money
    assert not converted.by_place
    assert (converted.key == beside.key) is same


@pytest.mark.parametrize("rate", ["PA_NUS_FCRF", "PA_NUS_ATLS", "PA_NUS_PPP", "PA_NUS_PRVT_PP"])
def test_local_currency_over_an_exchange_rate_ranks_places(monkeypatch, rate):
    converted = {"as": "c", "input": "a", "of": "b", **_PER_PLACE}
    rank = {"as": "r", "op": "rank", "input": "c", "by": "value", "period": 2021}
    rows = _built(
        monkeypatch,
        (None, None),
        converted,
        {**rank, "order": "desc", "limit": 10},
        qualifiers=("", ""),
        measures=(_TAX, f"worldBank/{rate}"),
        places=(_TWO_PLACES, _TWO_PLACES),
    )

    assert len(rows) == 2


@pytest.mark.parametrize(
    ("rate", "constant"),
    [("PA_NUS_FCRF", _REAL_GDP), ("PA_NUS_PPP", _OUTPUT + "PP_KD")],
)
def test_constant_local_currency_over_an_exchange_rate_is_in_no_known_dollars(rate, constant):
    """A rate of each year turns it into neither current nor constant dollars."""
    series = _OUTPUT + "KN"
    native = NativePrices(
        prices=frozenset({"constant"}),
        series=frozenset({series}),
        amounts=frozenset({declared_amount([series])}),
        unnamed=True,
    )
    cell = ComposedUnit(StatVarPart(f"dcid:{series}"), StatVarPart(f"dcid:worldBank/{rate}"))
    real = NativePrices(
        prices=frozenset({"constant"}),
        series=frozenset({constant}),
        amounts=frozenset({declared_amount([constant])}),
        unnamed=True,
    )
    converted = compared_unit(cell, native=native)

    assert converted.money
    assert converted.key != compared_unit(None, native=real).key
    assert converted.key == compared_unit(cell, native=native).key


_RATE = "worldBank/PA_NUS_FCRF"
_UN_RATE = "undata/sdg/PA_NUS_ATLS"
_RATIO = "undata/UNIT_MEASURE-RATIO"


def test_constant_local_currency_over_a_rate_is_of_the_base_year_of_each_place(monkeypatch):
    converted = {**_PER_PLACE, "as": "c", "input": "a", "of": "b"}
    rank = {"as": "r", "op": "rank", "input": "c", "by": "value", "period": 2021}
    rank |= {"order": "desc", "limit": 10}

    def built(*steps, series=_OUTPUT + "KN"):
        return _built(
            monkeypatch,
            (None, None),
            converted,
            *steps,
            qualifiers=("", ""),
            measures=(series, _RATE),
            places=(_TWO_PLACES, _TWO_PLACES),
        )

    with pytest.raises(AnalysisRefused) as refused:
        built(rank)
    assert "base year is each place's own" in str(refused.value)
    assert f"read {_GDP} for c" in str(refused.value)
    of_one = {"column": "place", "in": ["country/KEN"]}
    kept = {"as": "one", "op": "filter", "input": "c", "where": of_one}
    assert len(built(kept, {**rank, "input": "one"})) == 1
    # Wages at prices that nobody states are ranked in dollars all the same.
    assert len(built(rank, series="undata/ilo/SERIES-EAR_EMTA_NB_LCU")) == 2


@pytest.mark.parametrize("own", [(_TAX, None), ("Farm_Output", "CurrencyKES")])
@pytest.mark.parametrize(("rate", "unit"), [(_RATE, None), (_UN_RATE, _RATIO)])
def test_an_exchange_rate_converts_amounts_of_its_own_place_alone(monkeypatch, rate, unit, own):
    def built(step, *places, series=own[0], cell=own[1]):
        return _built(
            monkeypatch,
            (cell, unit),
            {**step, "as": "c", "input": "a", "of": "b"},
            qualifiers=("", ""),
            measures=(series, rate),
            populations=("", "undata/sdg/SERIES-PA_NUS_ATLS" if unit else ""),
            places=places,
        )

    places_apart = [("country/KEN", "country/GHA"), ("country/KEN", _TWO_PLACES)]
    if own[1] is None:
        # One named currency for several places is that of each of them.
        places_apart.append((_TWO_PLACES, "country/GHA"))
    else:
        assert built(_QUOTIENT, "wikidataId/Q853211", "country/KEN")
    for places in places_apart:
        with pytest.raises(AnalysisRefused) as refused:
            built(_QUOTIENT, *places)
        assert refused.value.code is not RefusalCode.OP_SPEC_INVALID
        assert "one place" in str(refused.value) or "several places" in str(refused.value)
    assert built(_QUOTIENT, "country/KEN", "country/KEN")
    assert len(built(_PER_PLACE, _TWO_PLACES, _TWO_PLACES)) == 4
    # An amount in dollars and a number of people are in no currency of a place.
    assert built(_QUOTIENT, "country/KEN", "country/GHA", series=_GDP, cell="USDollar")
    assert built(_QUOTIENT, "country/KEN", "country/GHA", series="Count_Person", cell=None)


def test_constant_prices_in_one_named_currency_over_a_rate_have_one_base_year():
    native = NativePrices(
        prices=frozenset({"constant"}),
        series=frozenset({"Farm_Output"}),
        places=frozenset({None}),
        rates=frozenset({(None, "USD")}),
    )
    rate = StatVarPart(f"dcid:{_RATE}")

    assert not compared_unit(ComposedUnit("CurrencyKES", rate), native=native).by_place
    assert compared_unit(
        ComposedUnit(StatVarPart(f"dcid:{_OUTPUT}KN"), rate), native=native
    ).by_place


def test_the_refusal_of_a_rate_of_another_place_names_the_rate_and_an_edit(monkeypatch):
    of = {"qualifiers": ("", ""), "measures": (_TAX, _RATE)}
    with pytest.raises(AnalysisRefused) as refused:
        _built(
            monkeypatch,
            (None, None),
            _two(_QUOTIENT),
            places=("country/KEN", "country/GHA"),
            **of,
        )

    assert "b converts the currency of its own place alone" in str(refused.value)
    assert "Use figures of one place on both sides." in str(refused.value)


def test_local_currency_over_the_rate_of_the_un_is_in_dollars(monkeypatch):
    converted = {**_PER_PLACE, "as": "c", "input": "a", "of": "b"}
    rank = {"as": "r", "op": "rank", "input": "c", "by": "value", "period": 2021}
    rows = _built(
        monkeypatch,
        (None, _RATIO),
        converted,
        {**rank, "order": "desc", "limit": 10},
        qualifiers=("", ""),
        measures=(_TAX, _UN_RATE),
        populations=("", "undata/sdg/SERIES-PA_NUS_ATLS"),
        places=(_TWO_PLACES, _TWO_PLACES),
    )

    assert len(rows) == 2


@pytest.mark.parametrize("step", [_DIFFERENCE, _SUM])
@pytest.mark.parametrize("units", [(None, "USDollar"), ("USDollar", None)])
def test_a_figure_of_two_amounts_has_the_unit_that_one_of_them_states(monkeypatch, step, units):
    measures = ("worldBank/NE_CON_PCAP_PP_CD", _OUTPUT + "PP_CD")
    rows = _built(monkeypatch, units, _two(step), qualifiers=("", ""), measures=measures)

    beside = _built(
        monkeypatch, ("USDollar",) * 2, _two(step), qualifiers=("", ""), measures=measures
    )

    assert len(rows) == 2
    assert [row["unit"] for row in rows] == [row["unit"] for row in beside]


@pytest.mark.parametrize(
    ("measures", "places", "same"),
    [
        ((_EXPORTS + "KD", _REAL_GDP), ("KEN", "GHA"), True),
        ((_EXPORTS + "KN", _OUTPUT + "KN"), ("KEN", "KEN"), True),
        ((_EXPORTS + "KN", _OUTPUT + "KN"), ("KEN", "GHA"), False),
        ((_EXPORTS + "KD", "worldBank/DT_ODA_ODAT_KD"), ("KEN", "KEN"), False),
        ((_EXPORTS + "KD", _OUTPUT + "PP_KD"), ("KEN", "KEN"), False),
    ],
)
def test_amounts_per_head_of_one_collection_are_one_unit(measures, places, same):
    def per_head(series, place):
        declared = declared_amount([series])
        assert declared is not None
        return compared_unit(
            ComposedUnit(StatVarPart(f"dcid:{series}"), StatVarPart("dcid:Count_Person")),
            native=NativePrices(
                prices=frozenset({declared.prices}),  # ty: ignore[invalid-argument-type]
                series=frozenset({series}),
                amounts=frozenset({declared}),
                places=frozenset({place}),
                unnamed=True,
            ),
        )

    one, other = map(per_head, measures, places)
    at_one_place = not one.by_place or places[0] == places[1]
    assert (one.key == other.key and at_one_place) is same


_AID_PER_HEAD = "worldBank/DT_ODA_ODAT_PC_ZS"


@pytest.mark.parametrize("names", [("a", "b"), ("b", "a")])
def test_an_amount_served_in_per_cent_is_in_the_currency_declared_for_it(monkeypatch, names):
    step = {"as": "r", "input": names[0], "of": names[1], **_QUOTIENT}
    real, current = "worldBank/NY_GDP_PCAP_KD", "worldBank/NY_GDP_PCAP_CD"
    with pytest.raises(AnalysisRefused) as refused:
        _built(
            monkeypatch,
            ("Percent", None),
            step,
            qualifiers=("", ""),
            measures=(_AID_PER_HEAD, real),
        )

    assert "a is in US dollars at current prices" in str(refused.value)
    assert f"Read {current} for b." in str(refused.value)
    cells, series = ("Percent", "USDollar"), (_AID_PER_HEAD, current)
    assert _built(monkeypatch, cells, step, qualifiers=("", ""), measures=series)


def test_a_share_of_an_amount_served_in_per_cent_is_a_share(monkeypatch):
    shares = [{**_SHARE, "as": f"{name}_part", "input": name, "of": name} for name in "ab"]
    points = {"as": "r", "input": "a_part", "of": "b_part", **_DIFFERENCE}
    series = (_AID_PER_HEAD, "worldBank/NY_GDP_PCAP_KD")
    cells = ("Percent", None)

    assert _built(monkeypatch, cells, *shares, points, qualifiers=("", ""), measures=series)


@pytest.mark.parametrize(("operation", "money"), [("share", False), ("quotient", True)])
def test_the_per_cent_of_a_stored_share_is_no_native_unit(operation, money):
    base = frame_facts.of_version(_version("cv_base", measure=_AID_PER_HEAD, unit="Percent"))
    top = _computed("ds_top", _after({"verb": f"{operation}_of"}, base, base), "ops_any")

    assert compared_unit("Percent", native=frame_facts.of_version(top).native).money is money


def test_two_undeclared_purchasing_power_sources_under_one_side_match_a_third():
    one, two = (_native("current", series=name) for name in ("one", "two"))
    of_two = NativePrices(prices=one.prices, series=one.series | two.series)
    keys = [compared_unit("PPPInternationalDollar", native=each).key for each in (of_two, one)]

    assert keys[0] == keys[1]


@pytest.mark.parametrize("step", [_QUOTIENT, _SHARE, _DIFFERENCE, _SUM])
@pytest.mark.parametrize("indicator", ["GDP_211P_NB", "GDP_2HRW_NB", "NOT_LISTED"])
def test_purchasing_power_dollars_of_two_places_are_one_unit(monkeypatch, step, indicator):
    """The unit says so, also for a series that nothing declares."""
    series = f"undata/ilo/SERIES-{indicator}"
    rows = _built(
        monkeypatch,
        ("undata/UNIT_MEASURE-CR_USD_PPP",) * 2,
        _two(step),
        qualifiers=("", ""),
        measures=(series, series),
        places=_TWO_PLACES,
    )

    assert len(rows) == 2


@pytest.mark.parametrize("names", [("a", "b"), ("b", "a")])
@pytest.mark.parametrize("unit", ["USDollar", _CURRENT])
def test_purchasing_power_dollars_that_a_definition_calls_us_dollars_are_no_us_dollars(
    monkeypatch, names, unit
):
    step = {"as": "r", "input": names[0], "of": names[1], **_QUOTIENT}
    power = _OUTPUT + "PP_CD"
    with pytest.raises(AnalysisRefused) as refused:
        _built(monkeypatch, (unit, "USDollar"), step, qualifiers=("", ""), measures=(power, _GDP))

    assert "a is in purchasing-power dollars at current prices" in str(refused.value)
    assert f"Read {_GDP} for a." in str(refused.value)
    cells = (unit, "USDollar")
    assert _built(monkeypatch, cells, step, qualifiers=("", ""), measures=(power, power))


def test_a_total_of_two_units_at_two_places_is_refused_for_its_units(monkeypatch):
    """US dollars at one place and purchasing-power dollars at the other, at constant prices."""
    mixed = frame_of_rows(
        ("stat_var", _PLACE, "time_period", "value", "unit"),
        [
            ("dcid:a", place, "2020", 1.0, unit)
            for place, unit in zip(_TWO_PLACES, ("USDollar", "PPPInternationalDollar"), strict=True)
        ],
    )
    monkeypatch.setattr(sys.modules[__name__], "frame_of_rows", lambda *_: mixed)
    with pytest.raises(AnalysisRefused) as refused:
        _built(
            monkeypatch,
            _DOLLARS,
            _TOTALS[0],
            qualifiers=_REAL,
            places=(_TWO_PLACES, _TWO_PLACES),
        )

    assert refused.value.code is RefusalCode.UNIT_HETEROGENEOUS
    assert "both sides" not in str(refused.value)
    assert "local currency" not in str(refused.value)


def test_dollars_of_two_places_are_one_unit(monkeypatch):
    rows = _built(
        monkeypatch,
        (None, None),
        _two(_QUOTIENT),
        qualifiers=("", ""),
        measures=(_REAL_GDP, _REAL_GDP),
        places=_TWO_PLACES,
    )

    assert len(rows) == 2


@pytest.mark.parametrize(
    ("unit", "by_place"),
    [
        (ComposedUnit(StatVarPart(f"dcid:{_LOCAL_GDP}"), StatVarPart("dcid:Count_Person")), True),
        (
            ComposedUnit(StatVarPart(f"dcid:{_EXPORTS}CN"), StatVarPart(f"dcid:{_LOCAL_GDP}")),
            False,
        ),
        (ComposedUnit(StatVarPart(f"dcid:{_GDP}"), StatVarPart("dcid:Count_Person")), False),
    ],
)
def test_a_quotient_is_in_the_currency_of_its_place_where_one_side_alone_is(unit, by_place):
    assert compared_unit(unit, native=NativePrices()).by_place is by_place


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

    assert "a is in US dollars at constant prices, whose base year" in str(refused.value)
    assert f"Read {_GDP} for a." in str(refused.value)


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
    ("units", "qualifiers", "found", "edited"),
    [
        pytest.param(
            ("USDollar", _CURRENT),
            (None, "Nominal"),
            "a is in US dollars at prices",
            (_CURRENT, _CURRENT),
            id="one-side",
        ),
        pytest.param(
            ("USDollar", "USDollar"),
            (None, None),
            "b is in US dollars at prices",
            (_CURRENT, _CURRENT),
            id="both",
        ),
        pytest.param(
            ("USDollar", "INR"),
            ("Nominal", ""),
            "b is in INR at prices",
            ("INR", "INR"),
            id="none-stated",
        ),
    ],
)
@pytest.mark.parametrize("step", [_QUOTIENT, _SHARE, _DIFFERENCE, _SUM])
def test_an_amount_at_prices_not_known_is_refused_by_the_input_it_is_of(
    monkeypatch, units, qualifiers, found, edited, step
):
    with pytest.raises(AnalysisRefused) as refused:
        _built(monkeypatch, units, _two(step), qualifiers=qualifiers)

    assert refused.value.code is RefusalCode.CROSS_FRAME_UNIT_MISMATCH
    assert f"{found} that the data does not state" in str(refused.value)
    stated = ("", "") if edited == ("INR", "INR") else qualifiers
    assert _built(monkeypatch, edited, _two(step), qualifiers=stated, measures=("One", "One"))


def test_no_prices_are_missing_where_the_other_side_is_no_money(monkeypatch):
    with pytest.raises(AnalysisRefused) as refused:
        _built(monkeypatch, ("USDollar", "Percent"), _two(_DIFFERENCE), qualifiers=(None, ""))

    assert "does not state" not in str(refused.value)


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
    """Beside an amount converted to current US dollars."""
    [(name, qualifier)] = bases.items()
    known = frame_facts.of_version(_version(name, qualifier=qualifier))
    for _ in range(3):
        known = frame_facts.of_version(_computed("spec_mid", _after({"verb": "join"}, known)))

    converted = compared_unit(_CURRENT, native=_native("current"))

    assert (compared_unit("USDollar", native=known.native).key == converted.key) is same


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
    index = SimpleNamespace(statvar_by_dcid=_ROWS.get, statvars=())

    found = native_prices(
        "",
        identity=version.manifest["definition"]["identity"],
        trace=version.manifest["trace"],
        code_index=index,  # ty: ignore[invalid-argument-type]
    )

    assert (found.prices, found.unnamed) == (prices, unnamed)


@pytest.mark.parametrize(
    ("held", "unit", "place"),
    [
        ({"entities": {_PLACE: ["country/GHA"]}}, "USDollar", "country/GHA"),
        ({"roles": {"place": ["country/GHA"]}}, "USDollar", "country/GHA"),
        ({"roles": {"place": ["country/GHA"]}}, None, "country/GHA"),
        ({}, "USDollar", None),
        ({"roles": {"place": ["country/GHA"]}}, "Person", None),
    ],
)
def test_the_amounts_of_a_dataset_are_of_the_one_place_its_definition_names(held, unit, place):
    refs = [{"ref": f"dcid:{each}"} for each in (_GDP, _OUTPUT + "PP_CD")]
    trace = {"resolved_stat_vars": refs, "facets": [{"axis": "unit", "ref": unit}]}

    found = native_prices("spec_two", identity=held, trace=trace, code_index=None)

    assert found.place == place
    assert bool(found.by_variable) is (unit != "Person")


@pytest.mark.parametrize(
    ("unit", "qualifier", "label"),
    [
        (ComposedUnit("CurrencyUSD", "USDollar"), "Nominal", "In current prices"),
        (ComposedUnit("CurrencyUSD", "USDollar"), "RealValue", "In constant prices"),
        (ComposedUnit("CurrencyUSD", "USDollar"), None, None),
        (ComposedUnit("CurrencyUSD", "USDollar"), "", None),
        (ComposedUnit("USDollar", _CURRENT), "RealValue", None),
        (ComposedUnit(_DONOR, _DONOR), "Nominal", "In constant 2024 donor prices"),
        (_REAL_PER_HEAD, "RealValue", None),
    ],
)
def test_a_quotient_records_the_prices_of_the_native_units_it_divides(unit, qualifier, label):
    base = frame_facts.of_version(_version("cv_base", qualifier=qualifier))
    top = _computed("spec_top", _after({"verb": "quotient_of"}, base), "ops_any")

    assert composed_prices_label(unit, native_prices=quotient_prices(top)) == label


_DOLLARS_NOW = {"currency": "USD", "prices": "current"}
_PPP_NOW = "Current PPP international dollars"
_PPP_2021 = "Constant 2021 PPP international dollars"


@pytest.mark.parametrize(
    ("step", "unit", "qualifier", "measure", "stated"),
    [
        pytest.param(_DIFFERENCE, "USDollar", "Nominal", "", _DOLLARS_NOW, id="difference"),
        pytest.param(_SUM, "CurrencyUSD", "Nominal", "", _DOLLARS_NOW, id="sum"),
        pytest.param(_DIFFERENCE, "USDollar", "", _GDP, _DOLLARS_NOW, id="declared"),
        pytest.param(
            _SUM,
            "ConstantPriceUSDollar2015",
            "RealValue",
            "",
            {"currency": "USD", "prices": "constant", "base_year": 2015},
            id="base-year",
        ),
        pytest.param(
            _SUM,
            "USDollar",
            "",
            _REAL_GDP,
            {"currency": "USD", "prices": "constant", "base_year": 2015},
            id="declared-base-year",
        ),
        pytest.param(
            _DIFFERENCE,
            "USDollar",
            "",
            "worldBank/EA_PRD_AGRI_KD",
            {"currency": "USD", "prices": "constant"},
            id="no-base-year",
        ),
        pytest.param(
            _DIFFERENCE,
            "CurrencyKES",
            "",
            _OUTPUT + "KN",
            {"currency": "KES", "prices": "constant"},
            id="base-year-of-each-place",
        ),
        pytest.param(
            _DIFFERENCE,
            "CurrencyKES",
            "Nominal",
            "",
            {"currency": "KES", "prices": "current"},
            id="local-currency",
        ),
        pytest.param(_DIFFERENCE, "USDollar", "", "SV", None, id="not-known"),
        pytest.param(
            _DIFFERENCE, "USDollar", "", _OUTPUT + "PP_CD", _PPP_NOW, id="purchasing-power"
        ),
        pytest.param(_DIFFERENCE, "ChainedUSDollarBaseYr2017", "", "SV", None, id="chained"),
        pytest.param(_QUOTIENT, "USDollar", "Nominal", "", None, id="quotient"),
        pytest.param(_SHARE, "USDollar", "Nominal", "", None, id="share"),
        pytest.param(_SUM, "Person", "", "", None, id="count"),
    ],
)
def test_a_calculation_in_a_currency_states_the_prices_of_its_inputs(
    monkeypatch, step, unit, qualifier, measure, stated
):
    data = {"qualifiers": (qualifier,) * 2, "measures": (measure,) * 2}
    evaluation = _evaluated(monkeypatch, (unit, unit), _two(step), **data)
    top = _computed("spec_top", cast(FrameFacts, evaluation.known), "ops_any")
    rows = evaluation.frame.table.to_pylist()

    prices = version_prices(top)
    [ref] = {None if (cell := row["unit"]) is None else cell["ref"] for row in rows}

    assert (None if ref is None else priced_unit(ref, None, prices=prices)) == stated
    assert version_price_basis(top)("dcid:any") == prices.basis


_REAL_DOLLARS = {"currency": "USD", "prices": "constant", "base_year": 2015}


@pytest.mark.parametrize(
    ("unit", "qualifier", "measure", "stated"),
    [
        pytest.param(None, "", _REAL_GDP, _REAL_DOLLARS, id="declared"),
        pytest.param("USDollar", "", _REAL_GDP, _REAL_DOLLARS, id="declared-with-a-unit"),
        pytest.param(None, "", _LOCAL_GDP, None, id="local-currency"),
        pytest.param(None, "", _OUTPUT + "PP_KD", _PPP_2021, id="purchasing-power"),
        pytest.param(None, "Nominal", "SV", None, id="not-declared"),
        pytest.param(None, "", "SV", None, id="not-known"),
    ],
)
def test_a_base_version_with_no_unit_is_in_the_dollars_its_series_is_declared_in(
    unit, qualifier, measure, stated
):
    version = _version("cv_base", unit=unit, qualifier=qualifier, measure=measure)

    prices = version_prices(version)

    assert priced_unit(unit, None, prices=prices) == stated
    label = native_label(unit, version_price_basis(version)(f"dcid:{measure}"), None)
    assert label == ("Constant 2015 US dollars" if stated == _REAL_DOLLARS else stated)


@pytest.mark.parametrize(
    ("cell", "measure", "stated", "label"),
    [
        (_CURRENT, _OUTPUT + "PP_CD", _PPP_NOW, _PPP_NOW),
        (_CURRENT, _OUTPUT + "PP_KD", _PPP_2021, _PPP_2021),
        (_CURRENT, _REAL_GDP, _REAL_DOLLARS, "Constant 2015 US dollars"),
        (_DONOR, _REAL_GDP, _REAL_DOLLARS, "Constant 2015 US dollars"),
        (_CURRENT, _OUTPUT + "KN", *["Constant local currency"] * 2),
        # A conversion can start from these.
        (_CURRENT, _GDP, None, "Current US dollars"),
        (_DONOR, _GDP, None, "Constant 2024 US dollars, donor prices"),
        (_CURRENT, _LOCAL_GDP, None, "Current US dollars"),
        (_CURRENT, "SV", None, "Current US dollars"),
    ],
)
def test_a_unit_that_no_conversion_made_gives_way_to_the_declared_one(cell, measure, stated, label):
    version = _version("cv_base", qualifier="", measure=measure)

    prices = version_prices(version)
    assert priced_unit(cell.as_json(), None, prices=prices) == stated
    basis = version_price_basis(version)(f"dcid:{measure}")
    assert native_label(cell, basis, None) == label


_BASE_2015 = NativeBasis("constant", base_year=2015)
_REAL_PART = StatVarPart(f"dcid:{_REAL_GDP}")


@pytest.mark.parametrize(
    ("numerator", "denominator", "basis", "ratio"),
    [
        ("USDollar", "USDollar", NativeBasis("current"), True),
        ("dcid:USDollar", "CurrencyUSD", NativeBasis("current"), True),
        ("USDollar", _CURRENT, NativeBasis("current"), True),
        ("USDollar", "USDollar", _BASE_2015, True),
        ("USDollar", "PPPInternationalDollar", NativeBasis("current", None, "international"), True),
        ("USDollar", "USDollar", NativeBasis(None, None, "international"), False),
        (_DONOR, _DONOR, None, True),
        (_REAL_PART, _REAL_PART, None, True),
        (_REAL_PART, "USDollar", _BASE_2015, True),
        # Prices, a base year or a deflator that differ.
        ("USDollar", _CURRENT, _BASE_2015, False),
        (_DONOR, _DONOR_2023, None, False),
        (_DONOR, _RECIPIENT, None, False),
        (_REAL_PART, _CURRENT, None, False),
        ("USDollar", "CurrencyKES", NativeBasis("current"), False),
        # Prices, a base year or a currency that nothing states.
        ("USDollar", "USDollar", None, False),
        ("USDollar", "USDollar", NativeBasis("constant"), False),
        (StatVarPart(f"dcid:{_LOCAL_GDP}"), StatVarPart(f"dcid:{_LOCAL_GDP}"), None, False),
        # No money.
        ("Person", "Person", NativeBasis("current"), False),
        ("USDollar", StatVarPart("dcid:Count_Person"), NativeBasis("current"), False),
    ],
)
def test_money_over_money_is_a_ratio_only_in_one_unit(numerator, denominator, basis, ratio):
    assert is_ratio(ComposedUnit(numerator, denominator), basis) is ratio


_KENYA = {"column": "place", "in": ["country/KEN"]}
_EACH_PLACE = {"as": "s", "input": "a", "by": ["place"], "period": "all"}
_RANKED = {"as": "s", "input": "a", "op": "rank", "order": "desc", "period": 2021}


@pytest.mark.parametrize(
    ("step", "keeps"),
    [
        (_two(_SUM), True),
        (_two(_DIFFERENCE), True),
        ({"as": "s", "input": "a", "op": "filter", "where": _KENYA}, True),
        ({**_EACH_PLACE, "op": "aggregate", "operation": "mean"}, True),
        ({**_GROWTH, "input": "a", "operation": "difference"}, True),
        ({**_RANKED, "limit": 1, "output": "amount"}, True),
        (_two(_QUOTIENT), False),
        (_two(_SHARE), False),
        ({**_GROWTH, "input": "a"}, False),
        ({**_RANKED, "limit": "all", "per_period": True, "output": "position"}, False),
    ],
)
def test_a_value_with_no_unit_is_an_amount_only_where_every_step_keeps_amounts(
    monkeypatch, step, keeps
):
    series = (_REAL_GDP, _REAL_GDP)
    evaluation = _evaluated(monkeypatch, (None, None), step, measures=series, qualifiers=("", ""))
    middle = _computed("spec_mid", cast(FrameFacts, evaluation.known))
    top = _computed("spec_top", _after({"verb": "join"}, frame_facts.of_version(middle)))

    assert priced_unit(None, None, prices=version_prices(top)) == (_REAL_DOLLARS if keeps else None)


def test_the_prices_of_inputs_that_differ_or_have_no_row_are_not_known():
    now, real, gone = (
        frame_facts.of_version(_version(name, qualifier=qualifier))
        for name, qualifier in (
            ("cv_now", "Nominal"),
            ("cv_real", "RealValue"),
            ("cv_not_known", None),
        )
    )
    middle = frame_facts.of_version(_computed("spec_mid", _after({"verb": "join"}, now)))

    found = [
        version_prices(_computed("spec_top", _after({"verb": "join"}, middle, other))).of_currency
        for other in (now, real, gone)
    ]

    assert found == ["current", None, None]


_MIXED = {
    "cv_ppp": _version("cv_ppp", dataset_id="spec_ppp", measure=_OUTPUT + "PP_CD"),
    "cv_ppp_real": _version("cv_ppp_real", dataset_id="spec_ppp_real", measure=_OUTPUT + "PP_KD"),
    "cv_usd": _version("cv_usd", dataset_id="spec_usd", measure=_GDP),
    "cv_real": _version("cv_real", dataset_id="spec_real", measure=_REAL_GDP),
    "cv_aid": _version("cv_aid", dataset_id="spec_aid", measure=_AID, unit=None),
    "cv_oecd": _version("cv_oecd", dataset_id="spec_oecd", measure="SV", qualifier="Nominal"),
    "cv_people": _version("cv_people", dataset_id="spec_people", measure="People", unit="Person"),
    "cv_not_known": _version("cv_not_known", qualifier=None),
}


def _read(*names: str) -> NativePrices:
    """What a calculation over the versions `names` states."""
    over = [frame_facts.of_version(_MIXED[name]) for name in names]
    return version_prices(_computed("spec_top", _after({"verb": "join"}, *over)))


@pytest.mark.parametrize(
    ("beside", "stat_var", "cell", "stated"),
    [
        ("cv_usd", _OUTPUT + "PP_CD", "USDollar", _PPP_NOW),
        ("cv_usd", _GDP, "USDollar", {"currency": "USD", "prices": "current"}),
        ("cv_real", _REAL_GDP, "USDollar", _REAL_DOLLARS),
        ("cv_real", _OUTPUT + "PP_CD", "USDollar", _PPP_NOW),
        ("cv_aid", _AID, "USDollar", {"currency": "USD", "prices": "constant", "base_year": 2023}),
        # A sum is under the id of its dataset, or of one measure of it.
        ("cv_usd", "spec_ppp", "USDollar", _PPP_NOW),
        ("cv_usd", f"spec_both.{_OUTPUT}PP_CD", "USDollar", _PPP_NOW),
        # A conversion of an undeclared series stands, and one of a declared series was not made.
        ("cv_oecd", "SV", _CURRENT, None),
        ("cv_oecd", _OUTPUT + "PP_CD", _CURRENT, _PPP_NOW),
        ("cv_oecd", "SV", "USDollar", None),
        # An input that states nothing can be of any currency.
        ("cv_not_known", "SV", _CURRENT, None),
        ("cv_not_known", "SV", "USDollar", None),
        ("cv_not_known", _OUTPUT + "PP_CD", "USDollar", _PPP_NOW),
        # The other input is no money.
        ("cv_people", "ops_any", "USDollar", _PPP_NOW),
    ],
)
def test_a_row_is_in_the_unit_of_its_own_series(beside, stat_var, cell, stated):
    prices = _read("cv_ppp", beside)
    in_json = cell if isinstance(cell, str) else cell.as_json()

    assert priced_unit(in_json, f"dcid:{stat_var}", prices=prices) == stated


def test_a_dataset_of_two_series_in_two_currencies_names_each():
    refs = [{"ref": f"dcid:{each}"} for each in (_GDP, _OUTPUT + "PP_CD")]
    trace = {"resolved_stat_vars": refs, "facets": [{"axis": "unit", "ref": "USDollar"}]}

    basis = native_prices("spec_two", identity={}, trace=trace, code_index=None).named_basis()

    found = [native_label("USDollar", basis(each["ref"]), None) for each in refs]
    assert found == ["Current US dollars", _PPP_NOW]


_NAMES = {"USDollar": "US dollars", "Person": "People"}


@pytest.mark.parametrize(
    ("money", "cell", "numerator", "label"),
    [
        ("cv_ppp", ("USDollar", "Person"), _PPP_NOW, f"{_PPP_NOW} per person"),
        ("cv_ppp_real", ("USDollar", "Person"), _PPP_2021, f"{_PPP_2021} per person"),
        (
            "cv_ppp",
            ("dcid:USDollar", StatVarPart("dcid:People")),
            _PPP_NOW,
            f"{_PPP_NOW} per person",
        ),
        # Nothing converts constant figures.
        ("cv_real", (_CURRENT, "Person"), _REAL_DOLLARS, "Constant 2015 US dollars per person"),
        ("cv_real", ("USDollar", "Person"), None, "Constant 2015 US dollars per person"),
        ("cv_usd", ("USDollar", "Person"), None, "Current US dollars per person"),
        ("cv_usd", (_CURRENT, "Person"), None, "Current US dollars per person"),
        ("cv_oecd", (_DONOR, "Person"), None, "Constant 2024 US dollars, donor prices per person"),
    ],
)
def test_a_figure_per_head_is_in_the_currency_of_its_series(money, cell, numerator, label):
    prices = _read(money, "cv_people")
    composed = ComposedUnit(*cell)

    stated = priced_unit(composed.as_json(), "dcid:ops_any", prices=prices)

    assert stated == (
        None
        if numerator is None
        else {"numerator": numerator, "denominator": composed.as_json()["denominator"]}
    )
    names = {**_NAMES, "People": "People"}
    words = quotient_words(composed, prices.basis_of("dcid:ops_any"), names.get)
    assert (words and words.label) == label
    assert (words and words.sides) == (label and tuple(label.split(" per ")))


@pytest.mark.parametrize(
    ("series", "are"),
    [
        (_OUTPUT + "PP_CD", "purchasing-power dollars at current prices"),
        ("worldBank/NY_GNP_PCAP_PP_CD", "purchasing-power dollars at current prices"),
        (_REAL_GDP, "US dollars at constant 2015 prices"),
        ("worldBank/NY_GDP_MKTP_KN", "the currency of each place at constant prices"),
        (_GDP, None),
        # Nobody states its prices, so a definition can.
        ("undata/who/CIG_PRICE_USD", None),
        ("Amount_EconomicActivity_GrossDomesticProduction_Nominal", None),
    ],
)
def test_a_unit_that_would_only_rename_the_figures_is_refused(series, are):
    def requests(unit):
        return [
            MaterialisationRequest(
                stat_var=f"dcid:{series}",
                role_bindings={},
                declared_roles=(_PLACE,),
                facet_bindings={"unit": unit},
                window=RequestedWindow(kind="all"),
            )
        ]

    refuse_other_amounts(requests(FacetBinding(state="unbound")))
    asked = requests(FacetBinding(state="request", request=AskedUnit("USD", "current")))
    caution = other_amounts_caution(asked)
    if are is None:
        refuse_other_amounts(asked)
        assert caution is None
        return
    with pytest.raises(RecipeNotDeclaredError) as error:
        refuse_other_amounts(asked)
    assert error.value.cause == "nominal_undeclared"
    assert f"{series} is in {are}, which" in str(error.value)
    assert caution is not None
    # A card shows the unit of the series, and a file stored earlier the one asked for.
    assert "label" not in str(caution["detail"])
    assert "asks for current US dollars, which this series" in str(caution["detail"])
    assert f"Its figures are in {are}." in str(caution["detail"])
    dollars = in_current_dollars(series)
    assert (f"read {dollars}" in str(error.value)) is (dollars is not None)


def test_a_variable_a_calculation_wrote_is_in_the_unit_of_what_it_is_computed_from():
    """A join keeps the rows of two steps, whose ids name no series, and of a calculation that a
    dataset of its own already holds."""
    roots = {name: frame_facts.of_version(version) for name, version in _MIXED.items()}

    def step(verb: str, written: str, *over: FrameFacts) -> FrameFacts:
        return _after({"verb": verb}, *over, name=written)

    real = step("compare", "ops_real", roots["cv_real"], roots["cv_real"])
    beside = step("join", "ops_join", real, step("sum_of", "ops_sum", *[roots["cv_ppp"]] * 2))
    inner = frame_facts.of_version(_computed("spec_inner", beside, "ops_real"))
    of_ppp = frame_facts.of_version(
        _computed("spec_ppp_total", step("sum_of", "ops_total", *[roots["cv_ppp"]] * 2))
    )
    ppp = step("quotient_of", "ops_ppp", roots["cv_ppp"], roots["cv_people"])
    usd = step("quotient_of", "ops_usd", roots["cv_usd"], roots["cv_people"])
    both = step("compare", "ops_both", roots["cv_ppp"], roots["cv_usd"])
    known = step(
        "join",
        "ops_top",
        step("join", "ops_j", ppp, usd),
        step("join", "ops_k", both, step("join", "ops_l", inner, of_ppp)),
    )
    variables = ("ops_ppp", "ops_usd", "ops_real", "ops_both", "spec_ppp_total", "spec_inner")

    read = version_prices(_computed("spec_top", known, *variables))

    stated = {ref: priced_unit("USDollar", f"dcid:{ref}", prices=read) for ref in variables}
    assert stated == {
        "ops_ppp": _PPP_NOW,
        "ops_usd": {"currency": "USD", "prices": "current"},
        "ops_real": _REAL_DOLLARS,
        "ops_both": None,
        "spec_ppp_total": _PPP_NOW,
        "spec_inner": None,
    }


@pytest.mark.parametrize(
    ("steps", "positions"),
    [
        (["rank"], True),
        ([], False),
        (["rank", "category_match"], True),
        (["rank", "aggregate"], True),
        (["rank", "growth"], False),
        (["rank", "compare"], False),
        (["rank", "share_of"], False),
        (["rank", "join"], False),
        (["rank", "rank-of-amounts"], False),
    ],
)
def test_the_values_are_positions_where_every_side_gives_them(steps, positions):
    aid = frame_facts.of_version(_version("cv_aid", measure=_AID))
    known = aid
    for verb in ("join", *steps):
        spec = {"verb": verb.partition("-")[0], "per_period": True}
        # The rows of a join are beside those of the amounts that the first rank read.
        over = (known, aid) if verb == "join" else (known,)
        known = _after(spec | ({"limit": 5} if "-" in verb else {}), *over, name=f"ops_{verb}")

    variables = [f"ops_{each}" for each in steps] or [_AID]
    top = _computed("spec_top", known, *{variables[-1], _AID})
    over_top = _after({"verb": "category_match"}, frame_facts.of_version(top))

    assert frame_facts.holds_positions(top) is positions
    assert frame_facts.holds_positions(_computed("spec_over", over_top, _AID)) is positions


def test_the_unit_that_a_series_is_in_already_is_not_refused():
    unit = FacetBinding(state="request", request=AskedUnit("USD", "constant", 2015))
    asked = MaterialisationRequest(
        stat_var=f"dcid:{_REAL_GDP}",
        role_bindings={},
        declared_roles=(_PLACE,),
        facet_bindings={"unit": unit},
        window=RequestedWindow(kind="all"),
    )

    refuse_other_amounts([asked])


def test_a_refused_unit_names_the_base_year_of_a_series_declared_by_its_population_type():
    unit = FacetBinding(state="request", request=AskedUnit("USD", "constant", 2015))
    asked = MaterialisationRequest(
        stat_var="dcid:undata/unido/NA_GDPCOD",
        role_bindings={},
        declared_roles=(_PLACE,),
        facet_bindings={"unit": unit},
        window=RequestedWindow(kind="all"),
    )
    shape = {"measure": "value", "population_type": "undata/unido/SERIES-NA_GDPCOD"}

    with pytest.raises(RecipeNotDeclaredError) as error:
        refuse_other_amounts([asked], shape)

    assert "SERIES-NA_GDPCOD is in US dollars at constant 2020 prices" in str(error.value)
    # A version stored before the refusal says the same of its figures, at its build and later.
    facets = {"unit": {"request": {"currency": "USD", "prices": "constant", "base_year": 2015}}}
    stored = version_stand_in(
        inputs={},
        manifest={
            "definition": {"identity": {"shape": shape, "facets": facets}},
            "trace": {"resolved_stat_vars": [{"ref": asked.stat_var}]},
        },
    )
    for caution in (
        other_amounts_caution([asked], shape),
        stored_amounts_caution(cast(Version, stored)),
    ):
        assert caution is not None
        assert "Its figures are in US dollars at constant 2020 prices." in str(caution["detail"])


@pytest.mark.parametrize(("year", "warned"), [(2015, False), (2020, True)])
def test_a_stored_dataset_that_asks_for_the_unit_of_its_series_has_no_caution(year, warned):
    unit = FacetBinding(state="request", request=AskedUnit("USD", "constant", year))
    asked = MaterialisationRequest(
        stat_var=f"dcid:{_REAL_GDP}",
        role_bindings={},
        declared_roles=(_PLACE,),
        facet_bindings={"unit": unit},
        window=RequestedWindow(kind="all"),
    )

    assert (other_amounts_caution([asked]) is not None) is warned


_ASKED = UnitRequest(currency="USD", prices="constant", base_year=2021)


@pytest.mark.parametrize(
    ("cell", "basis", "another"),
    [
        ("USDollar", NativeBasis("current", currency="USD"), False),
        ("USDollar", NativeBasis("constant", 2015, "USD"), False),
        ("dcid:USDollar", NativeBasis("current", currency="international"), True),
        ("InternationalDollar", NativeBasis("constant", 2021, "international"), False),
        ("CR_USD_K", NativeBasis("current", currency="USD"), False),
        ("Percent", NativeBasis("current"), False),
        (None, NativeBasis("current", currency="USD", unnamed=True), False),
        ("USDollar", None, False),
        (_ASKED, NativeBasis("current", currency="USD"), False),
        (_ASKED, NativeBasis("constant", 2015, "USD"), True),
        (_ASKED, NativeBasis("constant", 2021, "local"), True),
        (UnitRequest(currency="USD", prices="current"), NativeBasis("constant", 2015, "USD"), True),
        (
            ComposedUnit(numerator="USDollar", denominator=StatVarPart(stat_var="dcid:Count")),
            NativeBasis("current", currency="international"),
            True,
        ),
    ],
)
def test_a_basis_names_another_unit_only_where_it_contradicts_the_cell(cell, basis, another):
    assert names_another_unit(cell, basis) is another


_GREECE, _GERMANY, _CROATIA = "country/GRC", "country/DEU", "country/HRV"
_ONLY = {"op": "filter", "input": "a", "where": {"column": "place", "in": [_GREECE]}}


def _euros(monkeypatch, *steps, places, years, unit: Any = "CurrencyEUR", **changed) -> Evaluation:
    """`steps` over the gross domestic product of `places` as the World Economic Outlook has it."""
    of = {
        "measures": ("Amount_GDP", "Amount_GDP"),
        "origin": "provenance/IMFWorldEconomicOutlook",
        "years": years,
        **changed,
    }
    return _evaluated(monkeypatch, (unit, unit), *steps, places=places, **of)


@pytest.mark.parametrize(
    ("steps", "until"),
    [
        pytest.param([_TOTALS[0]], {_GERMANY: 1998, _GREECE: 2000}, id="sum"),
        pytest.param(
            [{**_TOTALS[0], "operation": "mean"}], {_GERMANY: 1998, _GREECE: 2000}, id="mean"
        ),
        pytest.param([{**_RANK, "period": 1985}], {_GERMANY: 1998, _GREECE: 2000}, id="rank"),
        pytest.param([{**_RANK, "period": 2000}], {_GREECE: 2000}, id="rank-one-early"),
        pytest.param([{**_RANK, "period": 2005}], {}, id="rank-all-joined"),
        pytest.param([_two(_PER_PLACE)], {}, id="ratio-in-each-place"),
        pytest.param([{**_TOTALS[0], "by": ["place"]}], {}, id="years-of-each-place"),
        pytest.param([{**_ONLY, "as": "one"}, {**_TOTALS[0], "input": "one"}], {}, id="one-place"),
        pytest.param(
            [
                {**_ONLY, "as": "one"},
                {**_TOTALS[0], "as": "greek", "input": "one"},
                {**_two(_QUOTIENT), "input": "greek", "of": "b"},
            ],
            {_GERMANY: 1998, _GREECE: 2000},
            id="one-place-over-both",
        ),
    ],
)
def test_euro_amounts_from_before_a_place_had_the_euro_are_counted_with_a_caution(
    monkeypatch, steps, until
):
    both = (_GREECE, _GERMANY)
    found = _euros(monkeypatch, *steps, places=(both, both), years=("1985", "2000", "2005"))

    assert last_years_before(found, inputs=[], held={}) == until


_PEAK = {
    "as": "peak",
    "op": "aggregate",
    "input": "a",
    "by": [],
    "period": "all",
    "operation": "max",
}
_GROWN = {"as": "grown", "op": "growth", "input": "a", "operation": "difference"}


def _since(year: int, *, of: str) -> dict[str, Any]:
    where = {"column": "period", "comparison": ">=", "value": year}
    return {"as": "since", "op": "filter", "input": of, "where": where}


@pytest.mark.parametrize(
    ("steps", "stated"),
    [
        pytest.param([_since(2005, of="a")], False, id="years-dropped"),
        pytest.param([_since(2000, of="a")], True, id="one-kept"),
        pytest.param([_PEAK], True, id="pick"),
        pytest.param(
            [_since(2005, of="a"), {**_PEAK, "input": "since"}],
            False,
            id="pick-of-later-years",
        ),
        pytest.param(
            [{**_GROWN, "period": {"from": 2000, "to": 2005}}],
            True,
            id="growth",
        ),
    ],
)
def test_the_caution_of_early_euros_stays_where_their_years_reach_the_result(
    monkeypatch, steps, stated
):
    """How large was the output of Greece and Germany together, of some of the years or their peak?"""
    both = (_GREECE, _GERMANY)
    years = ("1985", "2000", "2005")
    summed = {**_TOTALS[0], "as": "by_year", "input": "a", "by": ["period"]}
    summed.pop("period", None)
    above = [{**step, "input": "by_year"} if step["input"] == "a" else step for step in steps]
    found = _euros(monkeypatch, summed, *above, places=(both, both), years=years)

    assert (_GREECE in last_years_before(found, inputs=[], held={})) is stated


def test_only_the_euros_of_the_outlook_have_the_caution(monkeypatch):
    at = {"places": ((_GREECE, _GERMANY),) * 2, "years": ("1985", "2005")}
    asked = UnitRequest(currency="EUR", prices="current")
    dollars = {"unit": "CurrencyUSD"}
    others = {"origin": "dc/base/Other"}

    def until(**changed):
        found = _euros(monkeypatch, _TOTALS[0], **at, **changed)
        return last_years_before(found, inputs=[], held={})

    assert until(unit=asked) == {_GERMANY: 1998, _GREECE: 2000}
    assert until(**dollars) == until(**others) == {}


def test_a_calculation_has_one_caution_with_the_places_of_its_inputs(monkeypatch):
    places = (_GERMANY, _CROATIA)
    found = _euros(monkeypatch, _TOTALS[0], places=(places, places), years=("2000", "2020"))
    fields = {_GREECE: {"label": "Greece"}, _GERMANY: {"label": "Germany"}}

    def said(until, fields=fields):
        [warning] = warnings_of([BeforeTheEuro(until)], sides=Sides([], {}), fields=fields)
        return warning

    def stored(until):
        return cast(
            "Version",
            SimpleNamespace(facts=facts_of(warnings=[said(until)])),
        )

    # An input states only places with an early year among those read of it.
    read = frozenset({2000, 2020})
    inputs = [(stored({_GREECE: 2000}), read), (stored({_GERMANY: 1998}), read)]
    assert last_years_before(found, inputs=inputs, held={}) == {_GREECE: 2000, _CROATIA: 2022}
    caution = said({_GERMANY: 1998, _GREECE: 2000})
    assert "Germany (until 1998) and Greece (until 2000)" in str(caution["detail"])
    lettered = {f"country/{each}": {"label": f"Place {each}"} for each in "ABCDEFG"}
    many = said(dict.fromkeys(lettered, 2000), lettered)
    assert "Place E (until 2000), and 2 more" in str(many["detail"])
    assert len(cast("dict[str, Any]", many["params"])["places"]) == 7
