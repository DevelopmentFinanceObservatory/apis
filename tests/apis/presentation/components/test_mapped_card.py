"""The intent of a mapped v1 card, and the comparison of its two drawings."""

from __future__ import annotations

import copy
import json
from importlib.resources import files
from typing import Any

import pytest

from dfo_apis.presentation.components.mapped_card import (
    CARD_KINDS,
    INTENT_FIELDS,
    MappingDeferred,
    drawing_difference,
    mapped_intent,
)


def _line(**changes: object) -> dict[str, Any]:
    return {
        "type": "line_chart",
        "title": {"text": "Aid", "authorship": "model"},
        "series": [
            {
                "id": f"s_{name}",
                "label": name,
                "unit": "InternationalDollar",
                "points": [{"period": "2023", "value": 1}, {"period": "2024", "value": value}],
            }
            for name, value in (("Kenya", 2.5), ("Uganda", 3))
        ],
        **changes,
    }


def _set(drawing: dict, path: str, value: object) -> dict:
    changed = copy.deepcopy(drawing)
    *parents, last = [int(key) if key.isdigit() else key for key in path.split("/")]
    target = changed
    for key in parents:
        target = target[key]
    target[last] = value
    return changed


_NAMES = {"InternationalDollar": "International dollar"}


@pytest.mark.parametrize(
    ("path", "value", "code"),
    [
        ("series/0/id", "s_other", None),
        ("series/0/points/0/value", 1.0, None),
        ("series/0/unit", "International dollar", None),
        ("scale", "linear", None),
        ("series/0/points/1/value", 2.6, "values_differ"),
        ("series/0/points", [{"period": "2023", "value": 1}], "values_differ"),
        ("series/0/points/1/period", "2025", "periods_differ"),
        ("series/0/label", "Republic of Kenya", "labels_differ"),
        ("title/text", "Loans", "labels_differ"),
        ("series/0/unit", "US dollar", "units_differ"),
        ("series/0/unit", None, "units_differ"),
        ("series", _line()["series"][::-1], "order_differs"),
        ("type", "bar_chart", "settings_differ"),
    ],
)
def test_a_difference_a_reader_could_see_is_named(path, value, code):
    found = drawing_difference(_line(), _set(_line(), path, value), name_of=_NAMES.get)
    assert (found and found[0]) == code


def test_a_name_the_graph_no_longer_gives_and_a_setting_v2_leaves_out_are_differences():
    named = _set(_line(), "series/0/unit", "International dollar")
    renamed = drawing_difference(named, _line(), name_of=_NAMES.get)
    unscaled = drawing_difference(_line(scale="log"), _line(), name_of=_NAMES.get)
    assert renamed is not None and renamed[0] == "units_differ"
    assert unscaled is not None and unscaled[0] == "settings_differ"


def test_every_field_a_v1_card_can_store_has_a_place_and_any_other_defers():
    path = files("dfo_spec_kit_components") / "catalogue" / "schemas" / "intent.v0.json"
    definitions = json.loads(path.read_text())["$defs"]
    for member, kind in CARD_KINDS.items():
        if kind in INTENT_FIELDS:
            fields = set(definitions[member]["properties"])
            assert fields - {"type", "frame_ref", "title"} == INTENT_FIELDS[kind], member
    stored = {"type": "table", "frame_ref": {}, "title": "T", "order": {"by": "value"}}
    assert mapped_intent("table", stored) == {"order": {"by": "value"}}
    with pytest.raises(MappingDeferred) as refused:
        mapped_intent("table", {**stored, "scale": "log"})
    assert refused.value.code == "intent_unsupported"
