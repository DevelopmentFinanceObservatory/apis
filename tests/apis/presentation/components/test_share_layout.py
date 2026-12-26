"""The layout a share's saved arrangement gives its `/v2` page. The expected layouts are the ones
the website's `pageLayoutOf` gives."""

import pytest

from dfo_apis.presentation.components.share_layout import share_layout

_WIDGETS = [
    {"id": "a", "kind": "chart", "turn": 1, "slot": 0},
    {"id": "b", "kind": "table", "turn": 1, "slot": 1},
    {"id": "c", "kind": "key_number", "turn": 1, "slot": 2},
    {"id": "d", "kind": "key_number", "turn": 1, "slot": 3},
]


def _rect(col, row, w, h):
    return {"col": col, "row": row, "w": w, "h": h}


def _card(place, width, height, **members):
    return {"place": place, "width": width, "height": height, **members}


# A chart, a table that wrapped under it, and two key numbers stacked beside the table.
_BOARD = {
    "widgets": _WIDGETS,
    "layout": {
        "a": _rect(0, 0, 22, 14),
        "b": _rect(0, 15, 30, 18),
        "c": _rect(31, 15, 14, 8),
        "d": _rect(31, 24, 14, 9),
    },
    "pads": {"d": 1},
}
_LINES = {**_BOARD, "order": [[["a"], ["b"], ["c", "d"]]]}
_DRAWN = [
    _card("new_line", 22, 14),
    _card("new_line", 30, 18),
    _card("beside", 14, 8),
    _card("below", 14, 9, spare_height=1),
]
_ONE = {"widgets": _WIDGETS[:1], "layout": {"a": _rect(4, 2, 22, 14)}}
_SHAPED = {**_ONE, "ratios": {"a": 2.5}, "pitches": {"a": 1.1}, "shownRows": {"a": 12}}


@pytest.mark.parametrize(
    ("kind", "payload", "expected"),
    [
        pytest.param("canvas", _LINES, _DRAWN, id="saved lines"),
        pytest.param("canvas", _BOARD, _DRAWN, id="places alone"),
        pytest.param("card", _ONE, [_card("new_line", 22, 14)], id="one card"),
        pytest.param(
            "canvas",
            _SHAPED,
            [_card("new_line", 22, 14, plot_ratio=2.5, bar_pitch=1.1, rows_shown=12)],
            id="shapes",
        ),
        pytest.param("card", {"widgets": _WIDGETS[:1], "layout": {}}, None, id="one card unsaved"),
        pytest.param("canvas", {"widgets": _WIDGETS, "layout": {}}, "not_saved", id="unsaved"),
        pytest.param("canvas", None, "not_saved", id="no payload"),
        pytest.param(
            "canvas",
            {**_ONE, "textCards": [{"id": "n", "kind": "text", "body": "A note"}]},
            "cards_unlike_items",
            id="a note",
        ),
        pytest.param(
            "canvas",
            {**_LINES, "order": [[["b"]], [["a"], ["c", "d"]]]},
            "item_order",
            id="read in another order",
        ),
        pytest.param(
            "canvas", {**_LINES, "order": [[["a"]]]}, "card_not_placed", id="off the lines"
        ),
        pytest.param("card", {**_ONE, "layout": {"b": 1}}, "card_not_placed", id="no size"),
        pytest.param(
            "canvas",
            {key: value for key, value in _BOARD.items() if key != "pads"},
            "spare_height_unknown",
            id="a key number of unknown spare height",
        ),
        pytest.param(
            "card",
            {**_ONE, "layout": {"a": _rect(0, 0, 101, 14)}},
            "size_unsupported",
            id="wider than a page holds",
        ),
        pytest.param(
            "card",
            {**_ONE, "layout": {"a": _rect(0, 0, 22.5, 14)}},
            "size_unsupported",
            id="part of a cell",
        ),
    ],
)
def test_an_arrangement_becomes_the_same_layout_or_none(kind, payload, expected):
    widgets = (payload or {}).get("widgets", _WIDGETS)
    assert share_layout(kind, payload, range(1, len(widgets) + 1)) == expected
