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
    saved = object_of(payload) or {}
    if not _widgets(saved):
        return ()
    shown = shown_cards(kind, saved)
    named = {cast(float, card["slot"]) + 1 for card in shown if is_number(card.get("slot"))}
    return tuple(sorted(slot for slot in filled if slot not in named))


def shown_cards(kind: str, saved: _Object) -> list[_Object]:
    """The cards of the payload's `widgets` that the page of a card or canvas share shows. A
    card share's page draws one card from a slot, the first it shows."""
    shown = _shown(saved, _widgets(saved))
    if kind == "card":
        shown = [card for place, card in enumerate(shown) if place == 0 or not is_slotted(card)]
    return shown


def _widgets(saved: _Object) -> list[_Object]:
    """The well-formed cards of the payload's `widgets`."""
    return [
        widget
        for item in list_of(saved.get("widgets"))
        if (widget := object_of(item)) is not None
        and isinstance(widget.get("id"), str)
        and isinstance(widget.get("kind"), str)
    ]


def _shown(saved: _Object, widgets: list[_Object]) -> list[_Object]:
    """The cards of `widgets` the canvas shows (`savedCanvasWidgetsOf`). A field that is missing
    or malformed reads as a save without it."""
    removed = set(strings_of(saved.get("removedIds")) or ())
    local = set(strings_of(saved.get("localIds")) or ())
    canvas = _baseline(saved.get("canvas"))
    held = set(strings_of(canvas["ids"]) or ()) if canvas else set()
    # A manifest from before the page kept its pins beside it.
    unpinned = canvas is not None and canvas["compositionId"] is not None and "pinned" not in canvas
    by_turn = _by_turn(saved, widgets)
    if unpinned:
        local |= {id_of(widget) for widget in by_turn} - held - removed

    owed = _owed(saved.get("owedRemovals"))
    if owed is None:
        owed = (held & removed) - local if unpinned else set()

    if canvas is None and not local:
        return [widget for widget in by_turn if id_of(widget) not in removed | owed]
    return [
        widget
        for widget in widgets
        if (
            id_of(widget) not in removed
            if id_of(widget) in local
            else id_of(widget) in held and id_of(widget) not in owed
        )
    ]


def _by_turn(saved: _Object, widgets: list[_Object]) -> list[_Object]:
    """The cards a save without a manifest shows (`legacyCanvasWidgetsOf`): the latest turn's,
    the pinned ones, and those on grace since that turn."""
    turns = [cast(float, turn) if is_number(turn := w.get("turn")) else 0 for w in widgets]
    latest = max([0, *turns])
    kept = set(strings_of(saved.get("pinnedIds")) or ())
    grace_turn = saved.get("graceTurn")
    if (grace_turn if is_number(grace_turn) else 0) == latest:
        kept |= set(strings_of(saved.get("graceIds")) or ())
    return [
        widget
        for widget, turn in zip(widgets, turns, strict=True)
        if turn == latest or id_of(widget) in kept
    ]


def _baseline(value: object) -> _Object | None:
    """The harness's manifest of the canvas (`baselineOf`)."""
    canvas = object_of(value)
    if canvas is None:
        return None
    composition = canvas.get("compositionId", False)
    well_formed = (
        strings_of(canvas.get("ids")) is not None
        and (composition is None or isinstance(composition, str))
        and is_number(canvas.get("revision"))
        and ("pinned" not in canvas or strings_of(canvas["pinned"]) is not None)
    )
    if well_formed and "revisions" in canvas:
        revisions = object_of(canvas["revisions"])
        well_formed = revisions is not None and all(map(is_number, revisions.values()))
    return canvas if well_formed else None


def _owed(value: object) -> set[str] | None:
    """The ids of the harness cards whose removal is owed (`owedOf`)."""
    if not isinstance(value, list):
        return None
    owed = set()
    for item in value:
        entry = object_of(item) or {}
        revision = entry.get("revision", False)
        if not isinstance(entry.get("id"), str) or not (revision is None or is_number(revision)):
            return None
        owed.add(id_of(entry))
    return owed


def is_slotted(card: _Object) -> bool:
    """Whether the card is drawn from a slot of the share."""
    slot = card.get("slot")
    return (
        card["kind"] != "text"
        and is_number(slot)
        and cast(float, slot) % 1 == 0
        and abs(cast(float, slot)) <= _SAFE_INTEGER
    )


def id_of(card: _Object) -> str:
    """The id of a well-formed card."""
    return cast(str, card["id"])


def object_of(value: object) -> _Object | None:
    """`value` where it is a JSON object."""
    return cast(_Object, value) if isinstance(value, Mapping) else None


def list_of(value: object) -> list[object]:
    """`value` where it is a list, else no members."""
    return value if isinstance(value, list) else []


def strings_of(value: object) -> list[str] | None:
    """`value` where it is a list of strings alone."""
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return value
    return None


def is_number(value: object) -> bool:
    """Whether JavaScript reads the JSON value as a number, which it does not for a boolean."""
    return isinstance(value, int | float) and not isinstance(value, bool)
