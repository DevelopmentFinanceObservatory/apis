"""The label of each unit, as every reader prints it, from what the build stored and without it."""

from __future__ import annotations

import io
import json
from collections.abc import Mapping
from dataclasses import replace
from types import MappingProxyType
from typing import Any, NamedTuple, cast

import pyarrow.parquet as pq
import pytest
from dfo_frame_grammar import Frame

from dfo_apis.datasets.analysis.builds.derived_version import labelled_once
from dfo_apis.datasets.serving.builds import version_units as version_units_module
from dfo_apis.datasets.serving.builds.facts import frame_units
from dfo_apis.datasets.serving.builds.files import CsvEnrichment, encode_version_files
from dfo_apis.datasets.serving.builds.price_basis import (
    NativePrices,
    stored_amounts,
)
from dfo_apis.datasets.serving.builds.version_units import built_units, version_units
from dfo_apis.presentation.components.card_description import _row_units
from dfo_apis.presentation.components.chart import _read_frame, _with_unit_labels, frame_view
from dfo_apis.presentation.components.row_projection import projected_rows
from dfo_apis.presentation.components.selection import read_rows
from dfo_apis.stores.database.stored_facts import (
    BUILD,
    AmountsFacts,
    BuildFacts,
    UnitFacts,
    bound_facts,
    build_facts,
)
from dfo_apis.stores.database.v2_versions import Version
from dfo_data_tools.assembler.core.frame_view import hashable_cell
from dfo_data_tools.indexes.origin_catalogue.tables.series_prices import (
    SeriesAmount,
    declared_amount,
)
from dfo_data_tools.materialise.frames.frame_build import build_frame
from tests.apis.presentation.components.test_chart import _stored
from tests.apis.v2.support import facts_of

_PPP = declared_amount(["worldBank/NY_GDP_MKTP_PP_CD"])
_GDP = declared_amount(["worldBank/NY_GDP_MKTP_CD"])
_LOCAL = SeriesAmount("local", "constant")
_NOT_KNOWN = SeriesAmount("not_known", "constant")
_REAL = SeriesAmount("USD", "constant", base_year=2015)
_ADDED = "ops_" + "a" * 12
_CURRENT = {"currency": "USD", "prices": "current"}
_DONOR = {"currency": "USD", "prices": "constant", "base_year": 2024, "deflation_basis": "donor"}
_GRAPH = {
    "CurrencyUSD": "US Dollar",
    "CurrencyKES": "Kenyan Shilling",
    "USDollar": "USDollar",
    "Person": "People",
    "SDG_PERCENT": "SDG_PERCENT",
    "Count_Person": "Total population",
    "Ratio_Unit": "Ratio",
}


def _over(numerator: object, denominator: object) -> dict[str, object]:
    return {"numerator": numerator, "denominator": denominator}


def _of(variable: str) -> dict[str, object]:
    return {"stat_var": f"dcid:{variable}"}


def _money(*amounts: SeriesAmount | None, **known: Any) -> NativePrices:
    prices = {
        None if each is None or each.prices == "not_known" else each.prices for each in amounts
    }
    return NativePrices(
        **{"prices": frozenset(prices), "amounts": frozenset(amounts), **known}  # ty: ignore[invalid-argument-type]
    )


_AT_CURRENT = NativePrices(prices=frozenset({"current"}))
_TWO = _money(
    _PPP,
    _GDP,
    by_variable=frozenset(
        {("SV_A", cast("SeriesAmount", _PPP)), ("SV_B", cast("SeriesAmount", _GDP))}
    ),
)


class _Case(NamedTuple):
    cells: tuple[tuple[str, object], ...]
    """The variable and the unit of each row."""
    prices: NativePrices
    calculated: bool = False
    names: Mapping[str, str] = MappingProxyType({})
    """The names that the version gives what a calculation wrote."""


_CASES = {
    "native": _Case((("SV_A", "CurrencyUSD"), ("SV_A", "CurrencyKES")), _AT_CURRENT),
    "native-real": _Case((("SV_A", "USDollar"),), _money(_REAL)),
    "prices-not-known": _Case((("SV_A", "CurrencyUSD"), ("SV_A", "USDollar")), NativePrices()),
    "purchasing-power": _Case((("SV_A", "USDollar"), ("SV_A", None)), _money(_PPP, unnamed=True)),
    "local": _Case((("SV_A", None), ("SV_A", _CURRENT)), _money(_LOCAL, unnamed=True)),
    "no-code": _Case((("SV_A", _CURRENT),), _money(_NOT_KNOWN)),
    "no-unit-dollars": _Case((("SV_A", None),), _money(_REAL, unnamed=True)),
    "no-unit": _Case((("SV_A", None),), NativePrices()),
    "converted": _Case((("SV_A", _DONOR), ("SV_A", _CURRENT)), _AT_CURRENT),
    "asked-for": _Case((("SV_A", _DONOR),), _money(_REAL)),
    "no-money": _Case(
        (
            ("SV_A", "Percent"),
            ("SV_A", "SDG_PERCENT"),
            ("SV_A", "Person"),
            ("SV_A", "Unheard"),
            ("SV_A", "Ratio_Unit"),
        ),
        NativePrices(),
    ),
    "ratio": _Case((("SV_A", _over("USDollar", "CurrencyUSD")),), _AT_CURRENT, calculated=True),
    "restated-side": _Case(
        (
            ("SV_A", _over("USDollar", _of("Count_Person"))),
            ("SV_A", _over("USDollar", "Person")),
            ("SV_A", _over("USDollar", _of("SV_Unnamed"))),
        ),
        _money(_PPP),
        calculated=True,
    ),
    "calculated-side": _Case(
        (("SV_A", _over("USDollar", _of(_ADDED))),),
        _money(_PPP),
        calculated=True,
        names={_ADDED: "People"},
    ),
    "calculated-side-with-rows": _Case(
        (("SV_A", _over("USDollar", _of(_ADDED))), (_ADDED, None)),
        _money(_PPP),
        calculated=True,
        names={_ADDED: "People"},
    ),
    "same-prices": _Case((("SV_A", _over("CurrencyUSD", "CurrencyKES")),), _AT_CURRENT, True),
    "same-prices-converted": _Case(
        (("SV_A", _over(_DONOR, {**_DONOR, "currency": "EUR"})),), _AT_CURRENT, True
    ),
    "other-quotient": _Case(
        (
            ("SV_A", _over("CurrencyUSD", _of("Count_Person"))),
            ("SV_A", _over(_DONOR, _CURRENT)),
            ("SV_A", _over("Person", "Person")),
        ),
        _AT_CURRENT,
        calculated=True,
    ),
    "variables-at-other-prices": _Case(
        (("SV_A", "USDollar"), ("SV_B", "USDollar"), ("SV_A", "Person"), ("SV_B", "Person")), _TWO
    ),
    "variables-that-state-prices": _Case(
        (("SV_A", "CurrencyUSD"), ("SV_B", "CurrencyUSD")),
        replace(_AT_CURRENT, stated=("current", frozenset({("dcid:SV_B", "constant")}))),
    ),
}


_PRINTED = {
    "native": (
        ["Current US dollars", "Current Kenyan shillings"],
        ["Current US dollars", "Current Kenyan shillings"],
        ["Current US dollars", "Current Kenyan shillings"],
    ),
    "native-real": (
        ["Constant 2015 US dollars"],
        ["Constant 2015 US dollars"],
        ["Constant 2015 US dollars"],
    ),
    "prices-not-known": (
        ["US dollars", "US dollars"],
        ["US dollars", "US dollars"],
        ["US dollars", "US dollars"],
    ),
    "purchasing-power": (
        ["Current PPP international dollars", "Current PPP international dollars"],
        ["Current PPP international dollars", None],
        ["Current PPP international dollars", "Current PPP international dollars"],
    ),
    "local": (
        [None, "Constant local currency"],
        [None, "Constant local currency"],
        [None, "Constant local currency"],
    ),
    "no-code": (["Constant prices"], ["Constant prices"], ["Constant prices"]),
    "no-unit-dollars": (["Constant 2015 US dollars"], [None], ["Constant 2015 US dollars"]),
    "no-unit": ([None], [None], [None]),
    "converted": (
        ["Constant 2024 US dollars, donor prices", "Current US dollars"],
        ["Constant 2024 US dollars, donor prices", "Current US dollars"],
        ["Constant 2024 US dollars, donor prices", "Current US dollars"],
    ),
    "asked-for": (
        ["Constant 2015 US dollars"],
        ["Constant 2015 US dollars"],
        ["Constant 2015 US dollars"],
    ),
    "no-money": (
        ["Percent", "Percent", "People", None, "Ratio"],
        ["Percent", "SDG_PERCENT", "People", None, "Ratio"],
        ["Percent", "Percent", "People", None, "Ratio"],
    ),
    "ratio": (["Ratio"], ["Ratio"], [("Ratio", None, True)]),
    "restated-side": (
        [
            "Current PPP international dollars per person",
            "Current PPP international dollars per person",
            "Current PPP international dollars per SV_Unnamed",
        ],
        [
            "Current PPP international dollars per person",
            "Current PPP international dollars per person",
            "Current PPP international dollars per SV_Unnamed",
        ],
        [
            (
                "Current PPP international dollars per person",
                ("Current PPP international dollars", "person"),
                False,
            ),
            (
                "Current PPP international dollars per person",
                ("Current PPP international dollars", "person"),
                False,
            ),
            (
                "Current PPP international dollars per SV_Unnamed",
                ("Current PPP international dollars", "SV_Unnamed"),
                False,
            ),
        ],
    ),
    "calculated-side": (
        ["Current PPP international dollars per ops_aaaaaaaaaaaa"],
        ["Current PPP international dollars per person"],
        [
            (
                "Current PPP international dollars per person",
                ("Current PPP international dollars", "person"),
                False,
            )
        ],
    ),
    "calculated-side-with-rows": (
        ["Current PPP international dollars per person", None],
        ["Current PPP international dollars per person", None],
        [
            (
                "Current PPP international dollars per person",
                ("Current PPP international dollars", "person"),
                False,
            ),
            None,
        ],
    ),
    "same-prices": (["In current prices"], [None], ["In current prices"]),
    "same-prices-converted": (
        ["In constant 2024 donor prices"],
        [None],
        ["In constant 2024 donor prices"],
    ),
    "other-quotient": (
        ["Current US dollars per person", None, None],
        ["Current US dollars per person", None, None],
        [("Current US dollars per person", ("Current US dollars", "person"), False), None, None],
    ),
    "variables-at-other-prices": (
        ["Current PPP international dollars", "People", "Current US dollars", "People"],
        ["USDollar", "USDollar", "People", "People"],
        ["Current PPP international dollars", "Current US dollars", "People", "People"],
    ),
    "variables-that-state-prices": (
        ["Current US dollars", "Constant US dollars"],
        ["US Dollar", "US Dollar"],
        ["Current US dollars", "Constant US dollars"],
    ),
}
"""What the rows and the files print for each case, in the frame's order, then what a chart and the
frame view print, and the words of a card, both in the order of its cells. A card's words are its
label, with the words of both sides and whether it is a ratio where it is a quotient that has them."""


class _Labels:
    """A graph that gives `names`."""

    def __init__(self, names: Mapping[str, str]) -> None:
        self._names = names

    def lookup(self, refs: Any, *, deadline: float | None = None) -> dict[str, dict[str, str]]:
        return {ref: {"label": self._names[ref]} for ref in refs if ref in self._names}


def _version(case: _Case, *, stores: bool) -> tuple[io.BytesIO, Version, Frame, CsvEnrichment]:
    """The version of the rows of `case` with its frame, and what its build writes its files from.
    One that `stores` has the words for its units in its facts."""
    rows = [
        {
            "stat_var": f"dcid:{stat_var}",
            "recipient": "country/KEN",
            "time_period": str(2000 + at),
            "unit": unit,
            "value": 1.0 + at,
            "provenance": "provenance/test",
        }
        for at, (stat_var, unit) in enumerate(case.cells)
    ]
    frame = build_frame(role_keys=["recipient"], rows=rows)
    stream, version = _stored(frame)
    of_variables = {ref: name for ref, name in case.names.items() if (ref, None) in case.cells}
    fields = {ref: {"label": name} for ref, name in {**_GRAPH, **of_variables}.items()}
    units = built_units(
        labelled_once(frame_units(lambda: iter((frame,))), names=case.names),
        fields=fields,
        basis_of=case.prices.named_basis(),
        quotient_prices=case.prices.one if case.calculated else None,
    )
    build = BuildFacts(
        amounts=stored_amounts(case.prices),
        names=case.names,
        units=tuple(units.stored.values()) if stores else None,
    )
    version = replace(
        version,
        facts=json.loads(json.dumps(facts_of(build=build))),
        inputs={"in0": "cv_" + "0" * 32} if case.calculated else {},
    )
    written = units if stores else version_units(version)
    return stream, version, frame, CsvEnrichment(fields=fields, code_index=None, units=written)


def _printed(
    case: _Case, *, stores: bool, graph: Mapping[str, str] = MappingProxyType(_GRAPH)
) -> dict[str, list[object]]:
    """What each reader prints for the rows of `case`, once the graph has the names `graph`."""
    stream, version, frame, enrichment = _version(case, stores=stores)
    lookup: Any = _Labels(graph)
    selected = read_rows(stream, kind="table", select={})
    rows = projected_rows(lookup, None, selected, version=version, deadline=None)

    stream.seek(0)
    drawn = _read_frame(stream, version=version, datasets=None, enrichment=lookup)
    units = version_units(version)
    named = _with_unit_labels(drawn, units)
    stream.seek(0)
    view = frame_view(stream, version=version, dimension="unit", enrichment=lookup, units=units)
    texts = [cast("str", hashable_cell(cell)) for _, cell in case.cells]
    cells = [{"unit": cell, "stat_var": f"dcid:{variable}"} for variable, cell in case.cells]
    card = [words for row in cells for words in _row_units(version, [row], drawn.labels)]

    stored = encode_version_files(lambda: iter((frame,)), enrichment=enrichment, formats=("data",))
    return {
        "rows": [row["unit_label"] for row in rows],
        "files": pq.read_table(io.BytesIO(stored["data"])).column("unit_label").to_pylist(),
        "chart": [named.labels.get(text) for text in texts],
        "frame": [cast("dict[str, str]", view["labels"]).get(text) for text in texts],
        "card": [
            words
            and (
                (words.label, words.sides, words.ratio)
                if words.sides or words.ratio
                else words.label
            )
            for words in card
        ],
    }


@pytest.mark.parametrize("stores", [True, False], ids=["stored", "not-stored"])
@pytest.mark.parametrize("name", _CASES)
def test_every_reader_prints_the_label_that_the_build_gave_the_unit(name, stores) -> None:
    rows, chart, card = _PRINTED[name]

    printed = _printed(_CASES[name], stores=stores)

    assert printed == {"rows": rows, "files": rows, "chart": chart, "frame": chart, "card": card}


def test_a_stored_label_stays_when_the_graph_renames_the_unit() -> None:
    case = _Case((("SV_A", "Person"),), NativePrices())
    renamed = {**_GRAPH, "Person": "Persons"}

    stored = _printed(case, stores=True, graph=renamed)
    composed = _printed(case, stores=False, graph=renamed)

    assert {name: each for name, [each] in stored.items()} == dict.fromkeys(stored, "People")
    assert (composed["rows"], composed["chart"], composed["card"]) == (["Persons"],) * 3


@pytest.mark.parametrize(
    ("case", "before", "after"),
    [
        (_Case((("SV_A", "Unheard"),), NativePrices()), None, "Tonnes"),
        (
            _Case((("SV_A", _over("USDollar", "Unheard")),), _money(_PPP), calculated=True),
            "Current PPP international dollars per unheard",
            "Current PPP international dollars per tonne",
        ),
    ],
    ids=["native", "quotient"],
)
def test_a_unit_that_the_graph_names_after_the_build_gets_its_name(case, before, after) -> None:
    for graph, label in ((_GRAPH, before), ({**_GRAPH, "Unheard": "Tonnes"}, after)):
        stored = _printed(case, stores=True, graph=graph)

        assert stored == _printed(case, stores=False, graph=graph) | {"files": stored["files"]}
        assert (stored["rows"], stored["chart"]) == ([label], [label])
        assert stored["files"] == [before]


def test_a_reader_composes_no_label_that_the_build_stored(monkeypatch) -> None:
    case = _CASES["restated-side"]
    case = case._replace(cells=case.cells[:2])
    stream, version, _, _ = _version(case, stores=True)
    monkeypatch.setattr(
        version_units_module, "unit_words", lambda *_, **__: pytest.fail("composed")
    )

    rows = projected_rows(
        cast("Any", _Labels(_GRAPH)),
        None,
        read_rows(stream, kind="table", select={}),
        version=version,
        deadline=None,
    )

    assert [row["unit_label"] for row in rows] == _PRINTED["restated-side"][0][:2]


@pytest.mark.parametrize(
    ("mapped", "labels"),
    [
        (True, ["Current US dollars", "Current Kenyan shillings"]),
        (False, ["US dollars", "Kenyan shillings"]),
    ],
)
def test_a_saved_card_s_unit_that_no_build_stored_is_worded_from_what_is_known(
    mapped, labels
) -> None:
    """The rows of a card that v1 saved: on a version that has rows in one of its units alone, and
    on no version."""
    _, version, _, _ = _version(_Case((("SV_A", "CurrencyUSD"),), _AT_CURRENT), stores=True)
    stream, _, _, _ = _version(_CASES["native"], stores=False)
    graph: Any = _Labels({"CurrencyUSD": "US Dollar", "CurrencyKES": "Kenyan Shilling"})

    rows = projected_rows(
        graph,
        None,
        read_rows(stream, kind="table", select={}),
        version=version if mapped else None,
        deadline=None,
    )

    assert [row["unit_label"] for row in rows] == labels


def test_no_stored_units_differ_from_no_rows() -> None:
    none, empty = facts_of(), facts_of(build=BuildFacts(units=()))

    assert build_facts(none).units is None
    assert build_facts(json.loads(json.dumps(empty))).units == ()


def test_a_unit_without_a_label_is_stored_as_one() -> None:
    _, version, _, _ = _version(_CASES["no-unit"], stores=True)

    assert build_facts(version.facts).units == (UnitFacts(stat_var="SV_A"),)


def test_a_rebuild_with_other_unit_labels_or_the_first_ones_replaces_no_files() -> None:
    amounts = stored_amounts(_AT_CURRENT)

    def bound(label: str | None, amounts: AmountsFacts | None = amounts) -> BuildFacts:
        units = None if label is None else (UnitFacts(stat_var="SV_A", unit="Person", label=label),)
        return bound_facts(facts_of(build=BuildFacts(amounts=amounts, units=units)))

    assert bound(None) == bound("People") == bound("Persons")
    assert bound("People") != bound("People", amounts=None)


def test_a_build_that_does_not_know_a_member_reads_the_others() -> None:
    """An instance that knows no `units` reads a row that has them as it reads any unknown member."""
    facts = facts_of(build=BuildFacts(rules=3, amounts=stored_amounts(_AT_CURRENT)), rules=3)
    later = {**facts, BUILD: {**facts[BUILD], "not_known_here": [{"stat_var": "SV_A"}]}}

    assert build_facts(later) == build_facts(facts)
