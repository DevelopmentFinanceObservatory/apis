"""Turn a v1 share's saved arrangement into the layout of its `/v2` page.

The rule must match the website's `pageLayoutOf` (`src/lib/components/pageBoard.ts`), since the
website moves an old link only when both give the same layout. Unlike it, this rule does not round
or fill in sizes, so a share that needs either has no layout.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from math import inf
from typing import Literal, NamedTuple, cast

from dfo_apis import contract
from dfo_apis.presentation.components.share_slots import (
    id_of,
    is_number,
    is_slotted,
    list_of,
    object_of,
    shown_cards,
    strings_of,
)

type LayoutCode = Literal[
    "not_saved",
    "cards_unlike_items",
    "card_not_placed",
    "item_order",
    "spare_height_unknown",
    "size_unsupported",
]
_ARRANGEMENT = ("layout", "order", "pads", "ratios", "pitches", "shownRows")
_SMALL_KINDS = frozenset({"key_number", "text"})
# The website's `DEFAULT_THEME` (`src/lib/studio/theme.ts`).
_SITE_THEME = {"preset": "default", "overrides": {}}
_GAP = 1
type _Rows = list[list[list[str]]]


class _Rect(NamedTuple):
    col: float
    row: float
    w: float
    h: float


def share_layout(
    kind: str, payload: object, filled: Iterable[int]
) -> list[dict[str, object]] | LayoutCode | None:
    """One entry per filled slot in order, or why the page cannot hold the arrangement. `None` for a
    share of at most one card that saved none.
    """
    slots = sorted(filled)
    if not slots:
        return None
    saved = object_of(payload) or {}
    if not any(isinstance(saved.get(name), list | dict) and saved[name] for name in _ARRANGEMENT):
        return "not_saved" if len(slots) > 1 else None
    cards = {id_of(card): card for card in shown_cards(kind, saved) if is_slotted(card)}
    slot_of = {card_id: int(cast(float, card["slot"])) + 1 for card_id, card in cards.items()}
    if _shows_unslotted(kind, saved) or sorted(slot_of.values()) != slots:
        return "cards_unlike_items"

    rects = _rects(saved.get("layout"), cards)
    order = saved.get("order")
    rows = _rows_of_order(order, cards) if isinstance(order, list) else _rows_of_rects(cards, rects)
    placed = [card_id for line in rows for stack in line for card_id in stack]
    if rects.keys() != cards.keys() or len(placed) != len(cards):
        return "card_not_placed"
    # A place is relative to the item before, so the cards have to be read in the items' order.
    if [slot_of[card_id] for card_id in placed] != slots:
        return "item_order"
    # Only a browser can tell how much of a key number's saved height is spare.
    if object_of(saved.get("pads")) is None and any(
        card["kind"] == "key_number" for card in cards.values()
    ):
        return "spare_height_unknown"

    layout = [
        _entry(saved, rects[card_id], card_id, column=column, depth=depth)
        for line in rows
        for column, stack in enumerate(line)
        for depth, card_id in enumerate(stack)
    ]
    accepted = contract.validator("ComponentLayoutCardRequest")
    return layout if all(map(accepted.is_valid, layout)) else "size_unsupported"


def shows_more(kind: str, payload: object) -> bool:
    """Whether the share's page shows something a component page has no member for. Hidden cards and
    the arrangement do not count.
    """
    saved = object_of(payload) or {}
    if (theme := object_of(saved.get("theme"))) is not None and theme != _SITE_THEME:
        return True
    shown = {id_of(card) for card in shown_cards(kind, saved)}
    return _shows_unslotted(kind, saved) or any(
        shown & (object_of(saved.get(name)) or {}).keys() for name in ("notes", "titles", "views")
    )


def _shows_unslotted(kind: str, saved: Mapping[str, object]) -> bool:
    removed = set(strings_of(saved.get("removedIds")) or ())
    notes = (object_of(note) or {} for note in list_of(saved.get("textCards")))
    return any(
        note.get("kind") == "text" and isinstance(note.get("id"), str) and note["id"] not in removed
        for note in notes
    ) or not all(map(is_slotted, shown_cards(kind, saved)))


def _entry(
    saved: Mapping[str, object], rect: _Rect, card_id: str, *, column: int, depth: int
) -> dict[str, object]:
    # A line wider than its owner's screen wrapped, and the card at the left edge began the next
    # one.
    beside = column > 0 and rect.col != 0
    entry: dict[str, object] = {
        "place": "below" if depth else "beside" if beside else "new_line",
        "width": _whole(rect.w),
        "height": _whole(rect.h),
    }
    for member, name in (
        ("plot_ratio", "ratios"),
        ("bar_pitch", "pitches"),
        ("rows_shown", "shownRows"),
        ("spare_height", "pads"),
    ):
        value = (object_of(saved.get(name)) or {}).get(card_id)
        if is_number(value):
            entry[member] = _whole(cast(float, value))
    return entry


def _whole(value: float) -> float:
    return int(value) if value % 1 == 0 else value


def _rects(value: object, ids: Iterable[str]) -> dict[str, _Rect]:
    saved = object_of(value) or {}
    rects = {}
    for card_id in ids:
        place = object_of(saved.get(card_id)) or {}
        numbers = [place.get(name) for name in _Rect._fields]
        if all(map(is_number, numbers)):
            rects[card_id] = _Rect(*cast(list[float], numbers))
    return rects


def _rows_of_order(order: list[object], ids: Iterable[str]) -> _Rows:
    left = set(ids)
    rows: _Rows = []
    for line in order:
        stacks = []
        for stack in list_of(line):
            held = []
            for card_id in list_of(stack):
                if isinstance(card_id, str) and card_id in left:
                    left.remove(card_id)
                    held.append(card_id)
            if held:
                stacks.append(held)
        if stacks:
            rows.append(stacks)
    return rows


@dataclass(slots=True)
class _Span:
    """The cards of a stack share one span."""

    row: float
    h: float


@dataclass(slots=True)
class _Placed:
    id: str
    rect: _Rect
    small: bool
    span: _Span


def _shared(a: _Rect | _Span, b: _Rect | _Span) -> float:
    return min(a.row + a.h, b.row + b.h) - max(a.row, b.row)


def _alongside(a: _Rect | _Span, b: _Rect | _Span) -> bool:
    return _shared(a, b) >= min(a.h, b.h) / 2


def _stands_under(lower: _Placed, upper: _Placed) -> bool:
    a, b = lower.rect, upper.rect
    columns = a.col < b.col + b.w and b.col < a.col + a.w
    return lower.small and upper.small and columns and 0 <= a.row - (b.row + b.h) <= _GAP + 1


def _rows_of_rects(cards: Mapping[str, Mapping[str, object]], rects: Mapping[str, _Rect]) -> _Rows:
    items = [
        _Placed(card_id, rect, cards[card_id]["kind"] in _SMALL_KINDS, _Span(rect.row, rect.h))
        for card_id in cards
        if (rect := rects.get(card_id)) is not None
    ]
    items.sort(key=lambda item: (item.rect.row, item.rect.col))
    _join_spans(items)

    lines: list[list[_Placed]] = []
    for item in items:
        hits = [line for line in lines if _joins(line, item)]
        if not hits:
            lines.append([item])
            continue
        first, *rest = hits
        for line in rest:
            first.extend(line)
        first.append(item)
        lines = [line for line in lines if not any(line is other for other in rest)]
    return [_stacks(line) for line in lines]


def _join_spans(items: Sequence[_Placed]) -> None:
    for item in items:
        above = next(
            (
                other
                for other in items
                if _stands_under(item, other)
                and any(
                    not (
                        beside.rect.col < item.rect.col + item.rect.w
                        and item.rect.col < beside.rect.col + beside.rect.w
                    )
                    and _shared(beside.rect, other.rect) > 0
                    and _shared(beside.rect, item.rect) > 0
                    for beside in items
                )
            ),
            None,
        )
        if above is not None:
            item.span = above.span
        bottom = max(item.span.row + item.span.h, item.rect.row + item.rect.h)
        item.span.h = bottom - item.span.row


def _joins(line: Sequence[_Placed], item: _Placed) -> bool:
    bottom = max(other.rect.row + other.rect.h for other in line)
    return any(
        _alongside(other.rect, item.rect)
        or _alongside(other.span, item.span)
        or (_stands_under(item, other) and item.rect.row < bottom)
        for other in line
    )


def _stacks(line: Iterable[_Placed]) -> list[list[str]]:
    stacks: list[list[_Placed]] = []
    end = -inf
    for item in sorted(line, key=lambda item: (item.rect.col, item.rect.row)):
        right = item.rect.col + item.rect.w
        if (
            stacks
            and item.rect.col < end
            and not any(_alongside(other.rect, item.rect) for other in stacks[-1])
        ):
            stacks[-1].append(item)
            end = max(end, right)
        else:
            stacks.append([item])
            end = right
    return [[item.id for item in sorted(stack, key=lambda item: item.rect.row)] for stack in stacks]
