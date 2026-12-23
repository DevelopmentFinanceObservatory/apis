"""Which filled slots of a v1 share its page on the website never draws.

A share's `payload` is the website's own JSON. Each card in its `widgets` names the slot it draws
by a zero-based `slot`, and the fields beside it (`canvas`, `localIds`, `removedIds` and the
others read here) decide which cards the page shows. The website empties a slot that no shown
card names before a viewer reads the share, and answers 404 for its card. A `/v2` page made from
every filled slot would publish those rows.

This is the rule of the website's `shareForViewer` (`src/lib/chat/sharePrune.ts`), with what it
reads from `canvas.ts`, `storedCanvas.ts` and `owedRemovals.ts`. The cases in
`tests/apis/presentation/components/share_slots.json` hold for both.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import cast

type _Object = Mapping[str, object]

_SAFE_INTEGER = 2**53 - 1


def unshown_slots(kind: str, payload: object, filled: Iterable[int]) -> tuple[int, ...]:
    """The one-based slots of `filled` that no card the share's page shows names, in order.

    None is unshown in a conversation or search share, whose page hides no card, nor in a share
    whose payload lists no well-formed card, whose page draws every filled slot.
    """
    if kind not in {"canvas", "card"}:
        return ()
    saved = _object(payload) or {}
    widgets = [
        widget
        for item in _list(saved.get("widgets"))
        if (widget := _object(item)) is not None
        and isinstance(widget.get("id"), str)
        and isinstance(widget.get("kind"), str)
    ]
    if not widgets:
        return ()
    shown = _shown(saved, widgets)
    if kind == "card":
        # A card share's page draws one card from a slot, the first it shows.
        shown = [card for place, card in enumerate(shown) if place == 0 or not _slotted(card)]
    named = {cast(float, card["slot"]) + 1 for card in shown if _number(card.get("slot"))}
    return tuple(sorted(slot for slot in filled if slot not in named))


def _shown(saved: _Object, widgets: list[_Object]) -> list[_Object]:
    """The cards of `widgets` the canvas shows (`savedCanvasWidgetsOf`). A field that is missing
    or malformed reads as a save without it."""
    removed = set(_strings(saved.get("removedIds")) or ())
    local = set(_strings(saved.get("localIds")) or ())
    canvas = _baseline(saved.get("canvas"))
    held = set(_strings(canvas["ids"]) or ()) if canvas else set()
    # A manifest from before the page kept its pins beside it.
    unpinned = canvas is not None and canvas["compositionId"] is not None and "pinned" not in canvas
    by_turn = _by_turn(saved, widgets)
    if unpinned:
        local |= {_id(widget) for widget in by_turn} - held - removed

    owed = _owed(saved.get("owedRemovals"))
    if owed is None:
        owed = (held & removed) - local if unpinned else set()

    if canvas is None and not local:
        return [widget for widget in by_turn if _id(widget) not in removed | owed]
    return [
        widget
        for widget in widgets
        if (
            _id(widget) not in removed
            if _id(widget) in local
            else _id(widget) in held and _id(widget) not in owed
        )
    ]


def _by_turn(saved: _Object, widgets: list[_Object]) -> list[_Object]:
    """The cards a save without a manifest shows (`legacyCanvasWidgetsOf`): the latest turn's,
    the pinned ones, and those on grace since that turn."""
    turns = [cast(float, turn) if _number(turn := w.get("turn")) else 0 for w in widgets]
    latest = max(0, *turns)
    kept = set(_strings(saved.get("pinnedIds")) or ())
    grace_turn = saved.get("graceTurn")
    if (grace_turn if _number(grace_turn) else 0) == latest:
        kept |= set(_strings(saved.get("graceIds")) or ())
    return [
        widget
        for widget, turn in zip(widgets, turns, strict=True)
        if turn == latest or _id(widget) in kept
    ]


def _baseline(value: object) -> _Object | None:
    """The harness's manifest of the canvas (`baselineOf`)."""
    canvas = _object(value)
    if canvas is None:
        return None
    composition = canvas.get("compositionId", False)
    well_formed = (
        _strings(canvas.get("ids")) is not None
        and (composition is None or isinstance(composition, str))
        and _number(canvas.get("revision"))
        and ("pinned" not in canvas or _strings(canvas["pinned"]) is not None)
    )
    if well_formed and "revisions" in canvas:
        revisions = _object(canvas["revisions"])
        well_formed = revisions is not None and all(map(_number, revisions.values()))
    return canvas if well_formed else None


def _owed(value: object) -> set[str] | None:
    """The ids of the harness cards whose removal is owed (`owedOf`)."""
    if not isinstance(value, list):
        return None
    owed = set()
    for item in value:
        entry = _object(item) or {}
        revision = entry.get("revision", False)
        if not isinstance(entry.get("id"), str) or not (revision is None or _number(revision)):
            return None
        owed.add(_id(entry))
    return owed


def _slotted(card: _Object) -> bool:
    slot = card.get("slot")
    return (
        card["kind"] != "text"
        and _number(slot)
        and cast(float, slot) % 1 == 0
        and abs(cast(float, slot)) <= _SAFE_INTEGER
    )


def _id(card: _Object) -> str:
    return cast(str, card["id"])


def _object(value: object) -> _Object | None:
    return cast(_Object, value) if isinstance(value, Mapping) else None


def _list(value: object) -> list[object]:
    return value if isinstance(value, list) else []


def _strings(value: object) -> list[str] | None:
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return value
    return None


def _number(value: object) -> bool:
    """Whether JavaScript reads the JSON value as a number, which it does not for a boolean."""
    return isinstance(value, int | float) and not isinstance(value, bool)
