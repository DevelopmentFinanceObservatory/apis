from __future__ import annotations

import json

import pytest
from jsonschema import Draft202012Validator

from dfo_spec_kit_components import bundle_dir

_BUNDLE = bundle_dir()
_GRAMMAR = json.loads(
    (_BUNDLE / "schemas" / "intent.v0.json").read_text(encoding="utf-8")
)
_VALIDATOR = Draft202012Validator(_GRAMMAR)

_SHIPPED_INTENT_PATHS = [
    "intents/line_chart.minimal.json",
    "intents/bar_chart.minimal.json",
    "intents/table.minimal.json",
    "intents/stat_card.minimal.json",
    "intents/note_narration.minimal.json",
    "intents/source_card.minimal.json",
    "fixtures/line_chart/intent.json",
    "fixtures/line_chart/intent_relative_window.json",
    "fixtures/bar_chart/intent.json",
    "fixtures/table/intent.json",
    "fixtures/stat_card/intent.json",
    "fixtures/stat_card/intent_relative_change.json",
    "fixtures/note_narration/intent.json",
    "fixtures/source_card/intent.json",
]


def test_grammar_id_names_the_release() -> None:
    assert _GRAMMAR["$id"] == "dfo/presentation/intent.v0"


def test_grammar_is_a_oneof_over_six_component_shapes() -> None:
    assert len(_GRAMMAR["oneOf"]) == 6


@pytest.mark.parametrize("relative_path", _SHIPPED_INTENT_PATHS)
def test_shipped_intent_validates_against_the_grammar(relative_path: str) -> None:
    intent = json.loads((_BUNDLE / relative_path).read_text(encoding="utf-8"))
    _VALIDATOR.validate(intent)


@pytest.mark.parametrize(
    "relative_path",
    [
        "intents/line_chart.minimal.json",
        "intents/bar_chart.minimal.json",
        "intents/table.minimal.json",
        "intents/stat_card.minimal.json",
    ],
)
def test_minimal_intents_select_exactly_one_dimension(relative_path: str) -> None:
    intent = json.loads((_BUNDLE / relative_path).read_text(encoding="utf-8"))
    assert set(intent) == {"type", "frame_ref", "select"}
    assert len(intent["select"]) == 1


@pytest.mark.parametrize(
    ("relative_path", "expected_type"),
    [
        ("fixtures/line_chart/intent.json", "line_chart"),
        ("fixtures/stat_card/intent.json", "stat_card"),
    ],
)
def test_worked_fixture_intents_select_multiple_dimensions_with_scalar_values(
    relative_path: str, expected_type: str
) -> None:
    intent = json.loads((_BUNDLE / relative_path).read_text(encoding="utf-8"))
    assert intent["type"] == expected_type
    assert len(intent["select"]) >= 2
    assert all(isinstance(value, str) for value in intent["select"].values())


@pytest.mark.parametrize(
    ("relative_path", "expected_type"),
    [
        ("fixtures/bar_chart/intent.json", "bar_chart"),
        ("fixtures/table/intent.json", "table"),
    ],
)
def test_worked_fixture_intents_carry_an_arrayed_dimension(
    relative_path: str, expected_type: str
) -> None:
    intent = json.loads((_BUNDLE / relative_path).read_text(encoding="utf-8"))
    assert intent["type"] == expected_type
    assert len(intent["select"]) >= 2
    assert any(isinstance(value, list) for value in intent["select"].values())


def test_note_narration_minimal_intent_is_type_and_text_only() -> None:
    intent = json.loads(
        (_BUNDLE / "intents/note_narration.minimal.json").read_text(encoding="utf-8")
    )
    assert set(intent) == {"type", "text"}
    assert intent["type"] == "note_narration"
    assert isinstance(intent["text"], str) and intent["text"]


def test_source_card_minimal_intent_is_type_and_frame_ref_only() -> None:
    intent = json.loads(
        (_BUNDLE / "intents/source_card.minimal.json").read_text(encoding="utf-8")
    )
    assert set(intent) == {"type", "frame_ref"}
    assert intent["type"] == "source_card"


@pytest.mark.parametrize("side", ["start", "end"])
@pytest.mark.parametrize(
    ("bound", "admitted"),
    [
        ("2024-01-01/2024-01-31", True),
        ("2024-01-01/2024-01-310", False),
    ],
    ids=["day_span_21_chars", "22_chars"],
)
def test_window_bound_admits_a_day_grain_span(
    side: str, bound: str, admitted: bool
) -> None:
    """21 characters, a day-grain span, is the longest period the frame grammar parses."""
    intent = json.loads(
        (_BUNDLE / "intents/table.minimal.json").read_text(encoding="utf-8")
    )
    intent["window"] = {side: bound}
    assert _VALIDATOR.is_valid(intent) is admitted


_RELATIVE_PERIOD_CASES = [
    ({"anchor": "latest", "offset": 0}, True),
    ({"anchor": "latest", "offset": -9}, True),
    ({"anchor": "latest", "offset": 1}, False),
    ({"anchor": "latest", "offset": -1.5}, False),
    ({"anchor": "latest", "offset": "-1"}, False),
    ({"anchor": "latest"}, False),
    ({"offset": 0}, False),
    ({"anchor": "earliest", "offset": 0}, False),
    ({"anchor": "latest", "offset": 0, "rule": "half1"}, False),
]
_RELATIVE_PERIOD_IDS = [
    "anchor",
    "back_nine",
    "forward",
    "fractional_offset",
    "string_offset",
    "no_offset",
    "no_anchor",
    "other_anchor",
    "extra_member",
]


@pytest.mark.parametrize("side", ["start", "end"])
@pytest.mark.parametrize(
    ("bound", "admitted"), _RELATIVE_PERIOD_CASES, ids=_RELATIVE_PERIOD_IDS
)
def test_window_bound_admits_a_relative_period(
    side: str, bound: dict[str, object], admitted: bool
) -> None:
    intent = json.loads(
        (_BUNDLE / "intents/table.minimal.json").read_text(encoding="utf-8")
    )
    intent["window"] = {side: bound}
    assert _VALIDATOR.is_valid(intent) is admitted


@pytest.mark.parametrize("position", [0, 1])
@pytest.mark.parametrize(
    ("period", "admitted"), _RELATIVE_PERIOD_CASES, ids=_RELATIVE_PERIOD_IDS
)
def test_change_basis_admits_a_relative_period(
    position: int, period: dict[str, object], admitted: bool
) -> None:
    intent = json.loads(
        (_BUNDLE / "intents/stat_card.minimal.json").read_text(encoding="utf-8")
    )
    basis: list[object] = ["2023", "2024"]
    basis[position] = period
    intent["change"] = {"basis": basis}
    assert _VALIDATOR.is_valid(intent) is admitted


def test_relative_fixtures_carry_relative_periods() -> None:
    window = json.loads(
        (_BUNDLE / "fixtures/line_chart/intent_relative_window.json").read_text(
            encoding="utf-8"
        )
    )["window"]
    basis = json.loads(
        (_BUNDLE / "fixtures/stat_card/intent_relative_change.json").read_text(
            encoding="utf-8"
        )
    )["change"]["basis"]
    assert window["end"] == basis[1] == {"anchor": "latest", "offset": 0}
    assert window["start"]["offset"] < 0
    assert basis[0]["offset"] < 0


def _minimal_intent(component: str) -> dict[str, object]:
    return json.loads(
        (_BUNDLE / f"intents/{component}.minimal.json").read_text(encoding="utf-8")
    )


_ORDER = {"by": "value", "direction": "descending"}
_PERIOD_ORDER = {**_ORDER, "period": "2023"}


@pytest.mark.parametrize(
    ("component", "order", "admitted"),
    [
        ("bar_chart", _ORDER, True),
        ("bar_chart", {"by": "value", "direction": "ascending"}, True),
        ("line_chart", _ORDER, True),
        ("line_chart", _PERIOD_ORDER, True),
        ("table", _ORDER, True),
        ("table", _PERIOD_ORDER, True),
        ("table", {**_ORDER, "period": "2024-01-01/2024-01-31"}, True),
        ("bar_chart", _PERIOD_ORDER, False),
        ("table", {**_ORDER, "period": ""}, False),
        ("table", {**_ORDER, "period": "2024-01-01/2024-01-310"}, False),
        ("table", {**_ORDER, "period": {"anchor": "latest", "offset": 0}}, False),
        ("line_chart", {"by": "value"}, False),
        ("line_chart", {"direction": "descending"}, False),
        ("line_chart", {"by": "name", "direction": "descending"}, False),
        ("line_chart", {"by": "value", "direction": "up"}, False),
        ("table", {**_ORDER, "limit": 5}, False),
        ("stat_card", _ORDER, False),
        ("note_narration", _ORDER, False),
        ("source_card", _ORDER, False),
    ],
)
def test_order_is_admitted_on_charts_and_tables_only(
    component: str, order: dict[str, object], admitted: bool
) -> None:
    """A bar chart names no `period`, since the platform chooses the one its bars stand at."""
    intent = _minimal_intent(component)
    intent["order"] = order
    assert _VALIDATOR.is_valid(intent) is admitted


def test_line_chart_and_table_share_one_order_shape() -> None:
    shapes = {
        name: _GRAMMAR["$defs"][name]["properties"]["order"]
        for name in ("line_chart", "table")
    }
    assert shapes["line_chart"] == shapes["table"]
    assert (
        "period"
        not in _GRAMMAR["$defs"]["bar_chart"]["properties"]["order"]["properties"]
    )
