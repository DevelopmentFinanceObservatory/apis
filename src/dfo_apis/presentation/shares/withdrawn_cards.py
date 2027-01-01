"""Withhold what a share's stored payload shows of a withdrawn version, and refuse to store one.

The website writes payload JSON, and unslotted cards keep their values in it, so every read goes
through `withhold`, and a create must refuse exactly what `withhold` would change. A withdrawn card
becomes a notice; a withdrawn version named outside a card withholds the whole share. No assistant
text names its version, so when a share loses a card all its words go; what a person typed stays,
but for suggestions they clicked. An operator's component withdrawal counts; an expired version does
not.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping, Sequence, Set
from dataclasses import dataclass, field, replace
from itertools import zip_longest
from typing import Any, cast

from dfo_apis.presentation.store.shares import (
    CardRevision,
    HeldCard,
    ShareKind,
    SlotCards,
    card_versions,
    frame_references,
    slot_cards,
)
from dfo_apis.presentation.store.v2_components import STILL_DRAWS
from dfo_apis.stores.database.pinned_map import VersionReference
from dfo_apis.stores.database.store import DatasetStore, Transaction

# The rollback check (`stores/database/migrate.py`) refuses an image without this line once a
# component or version is withdrawn, since `withdrawn_versions_in_shares` alone does not cover
# component withdrawal, computed `ocv_` frames or v2 titles. It does not cover a computed frame at
# its address in the Datasets API.
HONOURS = "withdrawn_components_and_inputs_in_shares"

__all__ = [
    "HONOURS",
    "AffectedShares",
    "PayloadReading",
    "PayloadWithdrawn",
    "ShareWithheld",
    "StoreReads",
    "affected_shares",
    "read_payload",
    "require_unwithdrawn",
    "shares_with_component",
    "shares_without_title",
    "shown_versions",
    "withhold",
]

# A derived frame's `ocv_` id is no `cv_`.
_VERSION = re.compile(r"(?<![a-z])cv_[0-9a-f]{32}(?![0-9a-f])")


_VERSION_ID = re.compile(r"o?cv_[0-9a-f]{32}")

_DATASET_MEMBERS = ("spec_id", "id")

_SEARCH_PARTS = ("parts", "version_parts")

_VALUE_MEMBERS = ("data", "series", "rows", "value", "stat")
# A 0 is a value.
_NOTHING = (None, "", [], {})

_CARD_TEXTS = ("titles", "notes")

_WITHDRAWN_TITLE = "Card withdrawn"
_WITHDRAWN_BODY = "The data behind this card was withdrawn, so the card is no longer shown."

_ABSENT = object()
_WITHHELD_TITLE = "Text withheld"
_WITHHELD_TEXT = "This text was withheld because data behind it was withdrawn."

_REPLY_PLACE = ("role", "turn", "harnessTurn", "inherited")
# What a person's message contains that the assistant wrote.
_QUOTED = ("asked", "card")

# Postgres compresses a payload, so a search expands several times this many bytes.
_PAGE_SHARES = 500
_BATCH_BYTES = 8 * 1024 * 1024


class ShareWithheld(Exception):
    """A payload names a withdrawn version outside its cards, so no card can be singled out."""


class PayloadWithdrawn(Exception):
    """A `cards` id is `None` for a card with no string id."""

    def __init__(self, cards: Mapping[int, str | None], *, elsewhere: bool) -> None:
        self.cards = cards
        self.elsewhere = elsewhere
        super().__init__("the payload shows data that was withdrawn")


@dataclass(frozen=True)
class PayloadReading:
    """`untied` cards keep values and name no frame. `named_slots` are from 1. `shown` matters only
    to `worded`.
    """

    cards: Mapping[int, Set[VersionReference]]
    loose: Set[VersionReference]
    untied: Mapping[int, CardRevision | None]
    refs: Mapping[int, str] = field(default_factory=dict)
    named_slots: Mapping[int, int] = field(default_factory=dict)
    worded: bool = False
    shown: Sequence[CardRevision] = ()
    titled: bool = False
    canvas_title: str | None = None

    @property
    def references(self) -> set[VersionReference]:
        return set(self.loose).union(*self.cards.values())

    @property
    def components(self) -> list[CardRevision]:
        return list(dict.fromkeys(card for card in self.untied.values() if card is not None))

    def tied(self, drawn: Mapping[CardRevision, Set[VersionReference]]) -> PayloadReading:
        found = {
            index: drawn[card]
            for index, card in self.untied.items()
            if card is not None and drawn.get(card)
        }
        return replace(
            self,
            cards={**self.cards, **{i: self.cards.get(i, set()) | found[i] for i in found}},
            untied={index: card for index, card in self.untied.items() if index not in found},
        )


def _references(value: object, *, whole: bool) -> set[VersionReference]:
    """With `whole`, a string or key names a version only when it is nothing else, so a sentence or
    link names none.
    """
    found: set[VersionReference] = set()
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, Mapping):
            version = item.get("content_version")
            if isinstance(version, str):
                found.update(
                    (dataset, version)
                    for name in _DATASET_MEMBERS
                    if isinstance(dataset := item.get(name), str)
                )
            pending.extend(item)
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)
        elif isinstance(item, str):
            if not whole:
                found.update(_VERSION.findall(item))
            elif _VERSION.fullmatch(item):
                found.add(item)
    return found


def _component_revision(widget: Mapping[str, object]) -> CardRevision | None:
    ref = widget.get("ref")
    if not isinstance(ref, Mapping):
        return None
    component_id, revision = ref.get("component_id"), ref.get("revision")
    if not isinstance(component_id, str) or type(revision) is not int:
        return None
    # A revision outside Postgres's `integer` names no stored revision.
    return (component_id, revision) if 0 < revision < 2**31 else None


def _component_id(widget: Mapping[str, object]) -> str | None:
    ref = widget.get("ref")
    component_id = ref.get("component_id") if isinstance(ref, Mapping) else None
    return component_id if isinstance(component_id, str) else None


def _keeps_values(widget: Mapping[str, object]) -> bool:
    return any(widget.get(name) not in _NOTHING for name in _VALUE_MEMBERS)


def _named_cards(page: Mapping[str, object]) -> set[str]:
    kept = [page.get(name) for name in _CARD_TEXTS]
    return {card_id for texts in kept if isinstance(texts, Mapping) for card_id in texts}


def read_payload(payload: object, *, kind: ShareKind, title: str | None = None) -> PayloadReading:
    titled = kind == "card" and bool(title)
    canvas_title = title if kind == "canvas" and title else None
    if not isinstance(payload, Mapping):
        loose = _references(payload, whole=True)
        return PayloadReading(
            cards={}, loose=loose, untied={}, titled=titled, canvas_title=canvas_title
        )
    rest = dict(payload)
    if kind == "search":
        for name in _SEARCH_PARTS:
            rest.pop(name, None)
    cards: dict[int, Set[VersionReference]] = {}
    untied: dict[int, CardRevision | None] = {}
    refs: dict[int, str] = {}
    named_slots: dict[int, int] = {}
    named_cards = _named_cards(payload)
    widgets = rest.get("widgets")
    if isinstance(widgets, list):
        other = []
        for index, widget in enumerate(widgets):
            if not isinstance(widget, Mapping):
                other.append(widget)
            elif widget.get("kind") == "text":
                continue
            else:
                if named := _references(widget, whole=False):
                    cards[index] = named
                if (component := _component_id(widget)) is not None:
                    refs[index] = component
                card_id = widget.get("id")
                slot = widget.get("slot")
                if type(slot) is int and isinstance(card_id, str) and card_id in named_cards:
                    named_slots[index] = slot + 1
                if not _names_frame(widget) and _keeps_values(widget):
                    untied[index] = _component_revision(widget)
        rest["widgets"] = other
    worded = kind != "search" and _has_words(payload)
    return PayloadReading(
        cards=cards,
        loose=_references(rest, whole=True),
        untied=untied,
        refs=refs,
        named_slots=named_slots,
        worded=worded,
        shown=[(component, None) for component in _shown_components(payload)] if worded else (),
        titled=titled,
        canvas_title=canvas_title,
    )


def _mappings(value: object) -> list[Mapping[str, object]]:
    return [each for each in value if isinstance(each, Mapping)] if isinstance(value, list) else []


def _strings(value: object) -> list[str]:
    return [each for each in value if isinstance(each, str)] if isinstance(value, list) else []


def _shown_components(page: Mapping[str, object]) -> list[str]:
    ids = {
        old for widget in _mappings(page.get("widgets")) for old in _strings(widget.get("replaced"))
    }
    for entry in _mappings(page.get("activity")):
        ids.update(_strings([tool.get("widgetId") for tool in _mappings(entry.get("tools"))]))
    return sorted(ids)


def _names_frame(widget: Mapping[str, object]) -> bool:
    frame = widget.get("frame")
    return isinstance(frame, Mapping) and all(
        isinstance(frame.get(name), str) for name in ("spec_id", "content_version")
    )


def _wordless(page: Mapping[str, object]) -> dict[str, object]:
    return {**page, **{name: list(entries) for name, entries in _with_notices(page).items()}}


def _has_words(page: Mapping[str, object]) -> bool:
    """Compares one entry at a time, since a second page can take several times the memory."""
    return any(
        not isinstance(stored := page[name], list)
        or any(old != new for old, new in zip_longest(stored, entries, fillvalue=_ABSENT))
        for name, entries in _with_notices(page).items()
    )


def _with_notices(page: Mapping[str, object]) -> dict[str, Iterator[object]]:
    held: dict[str, Iterator[object]] = {}
    suggested = _suggestions(page)
    if messages := page.get("messages"):
        listed = messages if isinstance(messages, list) else []
        held["messages"] = (_wordless_message(each, suggested) for each in listed)
    if activity := page.get("activity"):
        listed = activity if isinstance(activity, list) else []
        held["activity"] = (
            _wordless_entry(each, suggested) for each in listed if isinstance(each, Mapping)
        )
    if isinstance(widgets := page.get("widgets"), list):
        held["widgets"] = (
            {**widget, "title": _WITHHELD_TITLE, "body": _WITHHELD_TEXT}
            if isinstance(widget, Mapping) and widget.get("kind") == "text"
            else widget
            for widget in widgets
        )
    return held


def _suggestions(page: Mapping[str, object]) -> set[str]:
    """A click sends one as the person's message."""
    found: set[str] = set()
    for message in _mappings(page.get("messages")):
        if message.get("role") != "user":
            found.update(_strings(message.get("followups")))
            found.update(_strings([message.get("newQuestion")]))
            found.update(_strings([chip.get("label") for chip in _mappings(message.get("chips"))]))
    return {text.strip() for text in found}


def _is_suggested(text: object, suggested: Set[str]) -> bool:
    return isinstance(text, str) and text.strip() in suggested


def _wordless_message(message: object, suggested: Set[str]) -> dict[str, object]:
    if not isinstance(message, Mapping):
        return {"role": "bot", "text": _WITHHELD_TEXT}
    if message.get("role") == "user":
        typed = {name: value for name, value in message.items() if name not in _QUOTED}
        return typed | (
            {"text": _WITHHELD_TEXT} if _is_suggested(message.get("text"), suggested) else {}
        )
    placed = {name: message[name] for name in _REPLY_PLACE if name in message}
    return {"role": "bot", **placed, "text": _WITHHELD_TEXT}


def _wordless_entry(entry: Mapping[str, object], suggested: Set[str]) -> dict[str, object]:
    """An older entry has the assistant's `thoughts`, which go."""
    held = {name: value for name, value in entry.items() if name != "thoughts"}
    if _is_suggested(entry.get("prompt"), suggested):
        held["prompt"] = _WITHHELD_TEXT
    if "tools" in entry:
        held["tools"] = [
            {
                **tool,
                **({"summary": _WITHHELD_TEXT} if tool.get("summary") not in _NOTHING else {}),
                **({"name": _WITHHELD_TITLE} if tool.get("widgetId") else {}),
            }
            for tool in _mappings(entry["tools"])
        ]
    return held


type DrawnVersions = Callable[
    [Sequence[CardRevision]], Mapping[CardRevision, Set[VersionReference]]
]
type WithdrawnVersions = Callable[[Set[VersionReference]], Set[VersionReference]]
type RemovedComponents = Callable[[Set[str]], Set[str]]
type GivenCards = Callable[[], SlotCards]
type SlotVersions = Callable[[Set[int]], Mapping[int, Set[VersionReference]]]


@dataclass(frozen=True)
class StoreReads:
    slots: Callable[[Set[str]], Mapping[str, SlotCards]]
    drawn: DrawnVersions
    served: Callable[[Mapping[str, Set[int]]], Mapping[str, Mapping[int, Set[VersionReference]]]]
    withdrawn: WithdrawnVersions
    removed: RemovedComponents


@dataclass(frozen=True)
class _AskSlots:
    pass


@dataclass(frozen=True)
class _AskDrawn:
    cards: Sequence[CardRevision]


@dataclass(frozen=True)
class _AskServed:
    slots: Set[int]


@dataclass(frozen=True)
class _AskWithdrawn:
    references: Set[VersionReference]


@dataclass(frozen=True)
class _AskRemoved:
    components: Set[str]


type _Ask = _AskSlots | _AskDrawn | _AskServed | _AskWithdrawn | _AskRemoved


@dataclass(frozen=True)
class _Withdrawals:
    """`renamed` are slot cards whose title and note go when any version the slot recorded or served
    is withdrawn, since the payload does not say which one a person named. `quoted` is whether the
    page's words are about withdrawn data.
    """

    cards: Set[int] = frozenset()
    renamed: Set[int] = frozenset()
    loose: bool = False
    quoted: bool = False
    untitled: bool = False


def _judged(readings: Mapping[str, PayloadReading], reads: StoreReads) -> dict[str, _Withdrawals]:
    """Shares are judged side by side, so each read is called at most once."""
    judges = {key: _withdrawals(reading) for key, reading in readings.items()}
    asked: dict[str, _Ask] = {}
    found: dict[str, _Withdrawals] = {}

    def answer(key: str, value: object) -> None:
        asked.pop(key, None)
        try:
            asked[key] = judges[key].send(value)
        except StopIteration as done:
            found[key] = done.value

    for key in judges:
        answer(key, None)
    # In the order `_withdrawals` asks, so every share is past a question when it is put.
    if wanting := {key for key, ask in asked.items() if isinstance(ask, _AskSlots)}:
        given = reads.slots(wanting)
        for key in wanting:
            answer(key, given[key])
    if cards := {key: ask.cards for key, ask in asked.items() if isinstance(ask, _AskDrawn)}:
        drawn = reads.drawn(list(dict.fromkeys(card for each in cards.values() for card in each)))
        for key in cards:
            answer(key, drawn)
    if slots := {key: ask.slots for key, ask in asked.items() if isinstance(ask, _AskServed)}:
        served = reads.served(slots)
        for key in slots:
            answer(key, served[key])
    if named := {k: ask.references for k, ask in asked.items() if isinstance(ask, _AskWithdrawn)}:
        gone = reads.withdrawn(set().union(*named.values()))
        for key in named:
            answer(key, gone)
    if shown := {key: ask.components for key, ask in asked.items() if isinstance(ask, _AskRemoved)}:
        out = reads.removed(set().union(*shown.values()))
        for key in shown:
            answer(key, out)
    # A question left over would leave its share out of the result, and its title up.
    assert not asked, "a judge asked out of order"
    return found


def _judged_alone(
    reading: PayloadReading,
    *,
    slots: GivenCards,
    drawn: DrawnVersions,
    withdrawn: WithdrawnVersions,
    removed: RemovedComponents,
    served: SlotVersions,
) -> _Withdrawals:
    reads = StoreReads(
        slots=lambda _: {"": slots()},
        drawn=drawn,
        served=lambda numbers: {"": served(numbers[""])},
        withdrawn=withdrawn,
        removed=removed,
    )
    return _judged({"": reading}, reads)[""]


def _withdrawals(reading: PayloadReading) -> Generator[_Ask, Any, _Withdrawals]:
    """Yields each question for the stores and is sent the answer, in the order slots, drawn,
    served, withdrawn, removed, which `_judged` relies on.
    """
    # A slot refuses its data, so its cards matter here only for what the page says about them.
    asks = reading.worded or reading.titled or reading.canvas_title or reading.named_slots
    given: SlotCards = (yield _AskSlots()) if asks else SlotCards()
    numbers = {held.slot for held in given.held}
    named_slots = {i: number for i, number in reading.named_slots.items() if number in numbers}
    named = numbers if reading.titled else set(named_slots.values())
    placed = [held for held in given.held if reading.worded or held.slot in named]
    titling = _titling(reading, given)
    components = [
        *reading.components,
        *(held.card for held in [*placed, *titling] if not held.recorded),
        *reading.shown,
    ]
    found: Mapping[CardRevision, Set[VersionReference]] = (
        (yield _AskDrawn(components)) if components else {}
    )
    reading = reading.tied(found)
    recorded: dict[int, set[VersionReference]] = {}
    in_slots: dict[int, set[str]] = {}
    for held in placed:
        versions = held.recorded or found.get(held.card, frozenset())
        recorded.setdefault(held.slot, set()).update(versions)
        in_slots.setdefault(held.slot, set()).add(held.card[0])
    quoted: set[VersionReference] = set()
    if reading.worded:
        quoted = quoted.union(
            *recorded.values(), *(found.get(card, frozenset()) for card in reading.shown)
        )
    history: Mapping[int, Set[VersionReference]] = (yield _AskServed(named)) if named else {}
    about = {number: recorded[number] | history.get(number, set()) for number in named}
    copied = [(held, held.recorded or found.get(held.card, frozenset())) for held in titling]
    references = reading.references.union(
        quoted, *about.values(), *(versions for _, versions in copied)
    )
    gone: Set[VersionReference] = (yield _AskWithdrawn(references)) if references else frozenset()
    shown = {component for component, _ in reading.shown}
    ids = shown.union(reading.refs.values(), *in_slots.values(), (each.card[0] for each in titling))
    out: Set[str] = (yield _AskRemoved(ids)) if ids else frozenset()
    cards = {index for index, versions in reading.cards.items() if versions & gone}
    cards |= {index for index, component in reading.refs.items() if component in out}
    dropped = {n for n, shows in in_slots.items() if n in given.removed or shows & out}
    lost = {number for number in named if about[number] & gone or number in dropped}
    title_lost = any(
        versions & gone or held.slot in given.removed or held.card[0] in out
        for held, versions in copied
    )
    return _Withdrawals(
        cards=cards,
        renamed={index for index, number in named_slots.items() if number in lost},
        loose=bool(reading.loose & gone),
        quoted=reading.worded and bool(quoted & gone or shown & out or dropped),
        untitled=title_lost or (reading.titled and bool(cards or lost)),
    )


def _titling(reading: PayloadReading, given: SlotCards) -> list[HeldCard]:
    if reading.canvas_title is None:
        return []
    return [held for held in given.held if held.title == reading.canvas_title]


def require_unwithdrawn(
    payload: object,
    *,
    kind: ShareKind,
    slots: GivenCards,
    drawn: DrawnVersions,
    withdrawn: WithdrawnVersions,
    removed: RemovedComponents,
    served: SlotVersions,
) -> None:
    """Raises:
    PayloadWithdrawn: The payload shows withdrawn data.
    """
    found = _judged_alone(
        read_payload(payload, kind=kind),
        slots=slots,
        drawn=drawn,
        withdrawn=withdrawn,
        removed=removed,
        served=served,
    )
    elsewhere = found.loose or found.quoted
    if not (found.cards or found.renamed or elsewhere):
        return
    cards: dict[int, str | None] = {}
    if at_fault := found.cards | found.renamed:
        page = cast("Mapping[str, list[Mapping[str, object]]]", payload)
        for index in sorted(at_fault):
            card_id = page["widgets"][index].get("id")
            cards[index] = card_id if isinstance(card_id, str) else None
    raise PayloadWithdrawn(cards, elsewhere=elsewhere)


def withhold(
    payload: object,
    *,
    kind: ShareKind,
    title: str | None,
    slots: GivenCards,
    drawn: DrawnVersions,
    withdrawn: WithdrawnVersions,
    removed: RemovedComponents,
    served: SlotVersions,
) -> tuple[object, str | None]:
    """Raises:
    ShareWithheld: A withdrawn version is named outside the cards.
    """
    found = _judged_alone(
        read_payload(payload, kind=kind, title=title),
        slots=slots,
        drawn=drawn,
        withdrawn=withdrawn,
        removed=removed,
        served=served,
    )
    if found.loose:
        raise ShareWithheld
    title = None if found.untitled else title
    if not (found.cards or found.renamed or found.quoted):
        return payload, title
    page = dict(cast("Mapping[str, object]", payload))
    if found.cards or found.quoted:
        page = _wordless(page)
    if not (at_fault := found.cards | found.renamed):
        return page, title
    widgets = cast("list[Mapping[str, object]]", page["widgets"])
    page["widgets"] = [
        _withdrawn_card(widget) if index in found.cards else widget
        for index, widget in enumerate(widgets)
    ]
    ids = {card_id for index in at_fault if isinstance(card_id := widgets[index].get("id"), str)}
    for name in _CARD_TEXTS:
        if isinstance(texts := page.get(name), Mapping):
            page[name] = {key: text for key, text in texts.items() if key not in ids}
    return page, title


def shares_without_title(readings: Mapping[str, PayloadReading], reads: StoreReads) -> set[str]:
    """Includes shares withheld whole."""
    judged = _judged(readings, reads)
    return {key for key, found in judged.items() if found.loose or found.untitled}


def _withdrawn_card(widget: Mapping[str, object]) -> dict[str, object]:
    placed = {name: widget[name] for name in ("id", "turn") if name in widget}
    return {**placed, "kind": "text", "title": _WITHDRAWN_TITLE, "body": _WITHDRAWN_BODY}


@dataclass
class AffectedShares:
    """A share can be in several lists. `unnamed` shares name no version or have unrecorded analysis
    inputs, so no takedown can judge them and reads still serve their rows.
    """

    cards: list[str] = field(default_factory=list)
    whole: list[str] = field(default_factory=list)
    slots: list[str] = field(default_factory=list)
    text: list[str] = field(default_factory=list)
    unnamed: list[str] = field(default_factory=list)
    computed_frames: dict[str, list[tuple[str, str]]] = field(default_factory=dict)
    untraced_frames: dict[str, list[tuple[str, str]]] = field(default_factory=dict)

    @property
    def computed(self) -> list[str]:
        return sorted(self.computed_frames)

    @property
    def affected(self) -> list[str]:
        return sorted({*self.cards, *self.whole, *self.slots, *self.text})


type FramePairs = Set[tuple[str, str]]


def affected_shares(
    presentation: DatasetStore,
    versions: Set[VersionReference],
    *,
    trace: Callable[[FramePairs], tuple[FramePairs, FramePairs]],
) -> AffectedShares:
    """The shares not taken down that show one of `versions`. It writes nothing; each query has a
    separate transaction, and only candidate payloads leave the database.
    """
    found = AffectedShares()
    names = sorted({v if isinstance(v, str) else v[1] for v in versions})
    if not names:
        return found
    for batch in _batches(presentation):
        with presentation.transaction() as tx:
            slots = _slot_frames(tx, batch, names)
            suspects = _suspects(tx, batch, names)
            frames = _analysis_frames(tx, batch)
            showed = _once_showed(tx, batch)
            history = _slot_history(tx, batch, names)
            given = _given_frames(tx, batch, names)
        analysed = set().union(
            *map(_analysis_pairs, showed.values()),
            *map(_analysis_pairs, history.values()),
            *map(_analysis_pairs, given.values()),
            *(_analysis_pairs(slot.served) for slot in slots),
            *frames.values(),
        )
        computed, untraced = trace(analysed) if analysed else (set(), set())
        gone = versions | computed
        served = _by_share((slot.share_id, slot.served) for slot in slots)
        written = {share_id for share_id, drawn in showed.items() if drawn & gone}
        found.slots += sorted(share_id for share_id, shown in served.items() if shown & gone)
        placed = {place for place, recorded in given.items() if recorded & gone}
        written |= {share_id for share_id, _ in placed}
        moved = placed | {place for place, shown in history.items() if shown & gone}
        judged = {share_id for share_id, pairs in frames.items() if pairs & (computed | untraced)}
        judged |= {share_id for share_id, shown in served.items() if shown & (computed | untraced)}
        judged |= {share_id for share_id, _ in moved}
        for share_id in sorted({*suspects, *written, *judged}):
            with presentation.transaction() as tx:
                reading = _stored_reading(tx, share_id)
            if reading is None:
                continue
            shown = reading.references | served.get(share_id, set())
            if frames_shown := _analysis_pairs(shown) & computed:
                found.computed_frames[share_id] = sorted(frames_shown)
            if reading.loose & gone:
                found.whole.append(share_id)
                continue
            lost = {index for index, named in reading.cards.items() if named & gone}
            if lost:
                found.cards.append(share_id)
            renamed = any((share_id, slot) in moved for slot in reading.named_slots.values())
            renamed |= reading.titled and (bool(lost) or any(each == share_id for each, _ in moved))
            titling = _titling_cards(presentation, share_id, reading) if share_id in written else []
            renamed |= any(
                held.recorded & gone if held.recorded else (share_id, held.slot) in placed
                for held in titling
            )
            if renamed or (reading.worded and (lost or share_id in written)):
                found.text.append(share_id)
            kept = set(reading.loose).union(
                served.get(share_id, set()),
                *(named for index, named in reading.cards.items() if index not in lost),
            )
            if unjudged := _analysis_pairs(kept) & untraced:
                found.untraced_frames[share_id] = sorted(unjudged)
            if unjudged or reading.untied.keys() - lost:
                found.unnamed.append(share_id)
    return found


def shares_with_component(presentation: DatasetStore, component_id: str) -> AffectedShares:
    """What shares lose when an operator withdraws a v2 component. Writes nothing."""
    found = AffectedShares()
    with presentation.transaction() as tx:
        mapped = tx.fetch_all(
            "SELECT old_id, kind FROM presentation.v2_component_map WHERE comp_id = %s",
            (component_id,),
        )
    names = {component_id, *(row["old_id"] for row in mapped if row["kind"] == "component")}
    places = [row["old_id"] for row in mapped if row["kind"] == "slot"]
    for batch in _batches(presentation):
        with presentation.transaction() as tx:
            rows = tx.fetch_all(
                "SELECT sl.share_id, sl.slot, bool_or(sl.revision = (SELECT max(r.revision) "
                "FROM presentation.share_revision r WHERE r.share_id = sl.share_id)) AS now "
                "FROM presentation.share_slot sl "
                "WHERE sl.share_id = ANY(%s) AND sl.component_id IS NOT NULL "
                "AND (sl.component_id = ANY(%s) OR sl.share_id || ':' || sl.slot = ANY(%s)) "
                "GROUP BY sl.share_id, sl.slot",
                (batch, list(names), places),
            )
            naming = tx.fetch_all(
                "SELECT DISTINCT id FROM presentation.share, unnest(%s::text[]) AS place, "
                "jsonb_path_query(payload, place::jsonpath) AS component "
                "WHERE id = ANY(%s) AND component #>> '{}' = ANY(%s)",
                ([_STORED_COMPONENTS, *_SHOWN_COMPONENTS], batch, list(names)),
            )
        # Only a slot that shows the component now closes. One given it before has words about it.
        slots = {(cast(str, row["share_id"]), cast(int, row["slot"])) for row in rows}
        slotted = {share_id for share_id, _ in slots}
        found.slots += sorted({cast(str, row["share_id"]) for row in rows if row["now"]})
        for share_id in sorted(slotted.union(cast(str, row["id"]) for row in naming)):
            with presentation.transaction() as tx:
                reading = _stored_reading(tx, share_id)
            if reading is None:
                continue
            lost = names & set(reading.refs.values())
            if lost:
                found.cards.append(share_id)
            quoted = lost or share_id in slotted or names & {each for each, _ in reading.shown}
            renamed = any((share_id, slot) in slots for slot in reading.named_slots.values())
            renamed |= reading.titled and (bool(lost) or share_id in slotted)
            titling = _titling_cards(presentation, share_id, reading) if share_id in slotted else []
            renamed |= any(
                held.card[0] in names or f"{share_id}:{held.slot}" in places for held in titling
            )
            if renamed or (reading.worded and quoted):
                found.text.append(share_id)
    return found


def _titling_cards(
    presentation: DatasetStore, share_id: str, reading: PayloadReading
) -> list[HeldCard]:
    if reading.canvas_title is None:
        return []
    with presentation.transaction() as tx:
        return _titling(reading, slot_cards(tx, {share_id})[share_id])


def _by_share(
    named: Iterable[tuple[str, Set[VersionReference]]],
) -> dict[str, set[VersionReference]]:
    found: dict[str, set[VersionReference]] = {}
    for share_id, references in named:
        found.setdefault(share_id, set()).update(references)
    return found


def _analysis_pairs(references: Set[VersionReference]) -> set[tuple[str, str]]:
    return {ref for ref in references if not isinstance(ref, str) and ref[1].startswith("ocv_")}


def _batches(presentation: DatasetStore) -> Iterator[list[str]]:
    after = ""
    while True:
        with presentation.transaction() as tx:
            rows = tx.fetch_all(
                "SELECT id, COALESCE(pg_column_size(payload), 0) AS size FROM presentation.share "
                "WHERE id > %s AND deleted_at IS NULL ORDER BY id LIMIT %s",
                (after, _PAGE_SHARES),
            )
        batch: list[str] = []
        held = 0
        for row in rows:
            size = cast(int, row["size"])
            if batch and held + size > _BATCH_BYTES:
                yield batch
                batch, held = [], 0
            batch.append(cast(str, row["id"]))
            held += size
        if batch:
            yield batch
        if len(rows) < _PAGE_SHARES:
            return
        after = cast(str, rows[-1]["id"])


# Finds every card `read_payload` calls untied, and some with an empty member, which it does not.
_FRAMELESS_CARD = (
    '$.widgets[*] ? (!(@.kind == "text") && !(@.frame.spec_id.type() == "string" '
    '&& @.frame.content_version.type() == "string") && ('
    + " || ".join(f"exists(@.{member})" for member in _VALUE_MEMBERS)
    + "))"
)


def _suspects(tx: Transaction, share_ids: Sequence[str], names: Sequence[str]) -> list[str]:
    rows = tx.fetch_all(
        "SELECT id FROM presentation.share WHERE id = ANY(%s) AND payload IS NOT NULL "
        # One pass over each payload finds every version in it, however many `names` there are.
        "AND (jsonb_path_exists(payload, %s::jsonpath) OR EXISTS (SELECT 1 "
        "FROM regexp_matches(payload::text, '(?:o?cv|spec|ops)_[0-9a-f]{32}', 'g') AS found "
        "WHERE found[1] = ANY(%s))) ORDER BY id",
        (list(share_ids), _FRAMELESS_CARD, list(names)),
    )
    return [cast(str, row["id"]) for row in rows]


def _analysis_frames(tx: Transaction, share_ids: Sequence[str]) -> dict[str, set[tuple[str, str]]]:
    rows = tx.fetch_all(
        "SELECT DISTINCT share.id, frame ->> name AS dataset, "
        "frame ->> 'content_version' AS version FROM presentation.share, "
        "jsonb_path_query(payload, %s::jsonpath) AS frame, unnest(%s::text[]) AS name "
        "WHERE share.id = ANY(%s) AND jsonb_typeof(frame -> name) = 'string'",
        (
            '$.** ? (@.content_version starts with "ocv_")',
            list(_DATASET_MEMBERS),
            list(share_ids),
        ),
    )
    found: dict[str, set[tuple[str, str]]] = {}
    for row in rows:
        pair = (cast(str, row["dataset"]), cast(str, row["version"]))
        found.setdefault(cast(str, row["id"]), set()).add(pair)
    return found


# Must match the place `read_payload` reads a stored card's component.
_STORED_COMPONENTS = "$.widgets[*].ref.component_id"

# Must match `_shown_components`.
_SHOWN_COMPONENTS = ("$.widgets[*].replaced[*]", "$.activity[*].tools[*].widgetId")


def _once_showed(tx: Transaction, share_ids: Sequence[str]) -> dict[str, set[VersionReference]]:
    rows = tx.fetch_all(
        "SELECT DISTINCT id, component #>> '{}' AS component FROM presentation.share, "
        "unnest(%s::text[]) AS place, jsonb_path_query(payload, place::jsonpath) AS component "
        "WHERE id = ANY(%s) AND jsonb_typeof(component) = 'string'",
        (list(_SHOWN_COMPONENTS), list(share_ids)),
    )
    shown = [(cast(str, row["id"]), cast(str, row["component"])) for row in rows]
    drawn = card_versions(tx, [(component, None) for component in {each[1] for each in shown}])
    found: dict[str, set[VersionReference]] = {}
    for share_id, component in shown:
        if named := drawn.get((component, None)):
            found.setdefault(share_id, set()).update(named)
    return found


def _given_frames(
    tx: Transaction, share_ids: Sequence[str], names: Sequence[str]
) -> dict[tuple[str, int], set[VersionReference]]:
    """A card placed with no recorded frame has its component revision's versions."""
    rows = tx.fetch_all(
        "SELECT DISTINCT share_id, slot, component_id, component_revision, "
        "frame_spec_id AS dataset, frame_content_version AS version FROM presentation.share_slot "
        "WHERE share_id = ANY(%s) AND component_id IS NOT NULL AND (frame_content_version IS NULL "
        "OR frame_content_version = ANY(%s) OR starts_with(frame_content_version, 'ocv_'))",
        (list(share_ids), list(names)),
    )
    cards: list[CardRevision] = [
        (cast(str, row["component_id"]), cast(int, row["component_revision"])) for row in rows
    ]
    unread = {card for card, row in zip(cards, rows, strict=True) if row["version"] is None}
    drawn = card_versions(tx, list(unread))
    found: dict[tuple[str, int], set[VersionReference]] = {}
    for card, row in zip(cards, rows, strict=True):
        recorded = frame_references(row["dataset"], row["version"]) or drawn.get(card, set())
        place = (cast(str, row["share_id"]), cast(int, row["slot"]))
        found.setdefault(place, set()).update(recorded)
    return found


def _slot_history(
    tx: Transaction, share_ids: Sequence[str], names: Sequence[str]
) -> dict[tuple[str, int], set[VersionReference]]:
    rows = tx.fetch_all(
        "SELECT DISTINCT share_id, slot, frame_spec_id AS dataset, "
        "frame_content_version AS version FROM presentation.served_frame "
        "WHERE share_id = ANY(%s) AND (frame_content_version = ANY(%s) "
        "OR starts_with(frame_content_version, 'ocv_'))",
        (list(share_ids), list(names)),
    )
    found: dict[tuple[str, int], set[VersionReference]] = {}
    for row in rows:
        place = (cast(str, row["share_id"]), cast(int, row["slot"]))
        found.setdefault(place, set()).update(frame_references(row["dataset"], row["version"]))
    return found


def _stored_reading(tx: Transaction, share_id: str) -> PayloadReading | None:
    row = tx.fetch_one(
        "SELECT kind, title, payload FROM presentation.share WHERE id = %s AND deleted_at IS NULL",
        (share_id,),
    )
    if row is None:
        return None
    reading = read_payload(
        row["payload"], kind=cast("ShareKind", row["kind"]), title=cast("str | None", row["title"])
    )
    if not reading.components:
        return reading
    return reading.tied(card_versions(tx, reading.components))


@dataclass(frozen=True)
class _SlotFrames:
    """Words are about the `recorded` frame; a live slot's `served` one is its last check."""

    share_id: str
    slot: int
    live: bool
    recorded: Set[VersionReference]
    served: Set[VersionReference]


def _slot_frames(
    tx: Transaction, share_ids: Sequence[str], names: Sequence[str]
) -> list[_SlotFrames]:
    """A slot that records no frame, as an imported one may not, has its revision's versions."""
    rows = tx.fetch_all(
        "SELECT s.id, s.mode, sl.slot, sl.component_id, sl.component_revision, "
        "sl.frame_spec_id AS dataset, "
        "sl.frame_content_version AS version, c.frame_spec_id AS checked_dataset, "
        "c.frame_content_version AS checked_version "
        "FROM presentation.share s JOIN presentation.share_slot sl ON sl.share_id = s.id "
        "AND sl.revision = (SELECT max(r.revision) FROM presentation.share_revision r "
        "WHERE r.share_id = s.id) LEFT JOIN presentation.share_slot_check c "
        "ON s.mode = 'live' AND c.share_id = sl.share_id AND c.slot = sl.slot "
        "AND c.component_id = sl.component_id AND c.component_revision = sl.component_revision "
        "WHERE s.id = ANY(%s) AND sl.component_id IS NOT NULL "
        "AND (sl.frame_content_version IS NULL OR sl.frame_content_version = ANY(%s) "
        "OR c.frame_content_version = ANY(%s) OR sl.frame_spec_id = ANY(%s) "
        "OR c.frame_spec_id = ANY(%s) "
        "OR starts_with(sl.frame_content_version, 'ocv_') "
        "OR starts_with(c.frame_content_version, 'ocv_'))",
        (list(share_ids), *([list(names)] * 4)),
    )
    cards: list[CardRevision] = [
        (cast(str, row["component_id"]), cast(int, row["component_revision"])) for row in rows
    ]
    unread = {card for card, row in zip(cards, rows, strict=True) if row["version"] is None}
    drawn = card_versions(tx, list(unread))
    found = []
    for card, row in zip(cards, rows, strict=True):
        recorded = frame_references(row["dataset"], row["version"]) or drawn.get(card, set())
        checked = frame_references(row["checked_dataset"], row["checked_version"])
        found.append(
            _SlotFrames(
                cast(str, row["id"]),
                cast(int, row["slot"]),
                row["mode"] == "live",
                recorded,
                checked or recorded,
            )
        )
    return found


# A v1 card `r` closes with its v2 component.
_WITHOUT_CLOSED_CARDS = (
    "AND NOT EXISTS (SELECT 1 FROM presentation.v2_component_map m "
    "JOIN presentation.v2_component c ON c.id = m.comp_id "
    "WHERE m.old_id = r.component_id AND c.withdrawn_at IS NOT NULL)"
)


def old_cards(tx: Transaction, versions: Set[VersionReference]) -> list[str]:
    """Without those whose v2 component is withdrawn, which closes the card too."""
    names = sorted({v if isinstance(v, str) else v[1] for v in versions})
    closed = ""
    if tx.fetch_one("SELECT 1 WHERE to_regclass('presentation.v2_component_map') IS NOT NULL"):
        closed = _WITHOUT_CLOSED_CARDS
    rows = tx.fetch_all(
        "SELECT DISTINCT r.component_id AS id, r.stored_intent -> 'frame_ref' ->> 'spec_id' "
        "AS dataset, r.stored_intent -> 'frame_ref' ->> 'content_version' AS version "
        "FROM presentation.component_revision r "
        f"WHERE r.stored_intent -> 'frame_ref' ->> 'content_version' = ANY(%s) {closed}",
        (names,),
    )
    return sorted(
        {
            cast(str, row["id"])
            for row in rows
            if frame_references(row["dataset"], row["version"]) & versions
        }
    )


def shown_versions(presentation: DatasetStore) -> dict[str, set[str]]:
    """Every version public content shows, by bare id, with what shows it. Only version ids leave
    the database.
    """
    found: dict[str, set[str]] = {}

    def add(version: object, shown_by: str) -> None:
        if isinstance(version, str) and _VERSION_ID.fullmatch(version):
            found.setdefault(version, set()).add(shown_by)

    for batch in _batches(presentation):
        with presentation.transaction() as tx:
            named = tx.fetch_all(
                "SELECT DISTINCT id, found[1] AS version FROM presentation.share, "
                "regexp_matches(payload::text, %s, 'g') AS found WHERE id = ANY(%s)",
                (r"(?<![a-z])(o?cv_[0-9a-f]{32})(?![0-9a-f])", batch),
            )
            cards = _payload_cards(tx, batch)
            slots = tx.fetch_all(
                "SELECT s.id, sl.component_id, sl.component_revision, "
                "sl.frame_content_version AS recorded, c.frame_content_version AS checked "
                "FROM presentation.share s JOIN presentation.share_slot sl ON sl.share_id = s.id "
                "AND sl.revision = (SELECT max(r.revision) FROM presentation.share_revision r "
                "WHERE r.share_id = s.id) LEFT JOIN presentation.share_slot_check c "
                "ON s.mode = 'live' AND c.share_id = sl.share_id AND c.slot = sl.slot "
                "AND c.component_id = sl.component_id "
                "AND c.component_revision = sl.component_revision "
                "WHERE s.id = ANY(%s) AND sl.component_id IS NOT NULL",
                (batch,),
            )
            cards += [
                (cast(str, row["id"]), (cast(str, row["component_id"]), cast(int, revision)))
                for row in slots
                if row["recorded"] is None and (revision := row["component_revision"]) is not None
            ]
            drawn = card_versions(tx, list({card for _, card in cards}))
        for row in named:
            add(row["version"], cast(str, row["id"]))
        for share_id, card in cards:
            for reference in drawn.get(card, ()):
                add(reference, share_id)
        for row in slots:
            share_id = cast(str, row["id"])
            add(row["recorded"], share_id)
            add(row["checked"], share_id)
    with presentation.transaction() as tx:
        for component_id, version in _component_versions(tx):
            add(version, component_id)
    return found


def _payload_cards(tx: Transaction, share_ids: Sequence[str]) -> list[tuple[str, CardRevision]]:
    rows = tx.fetch_all(
        "SELECT DISTINCT id, component ->> 'component_id' AS component, "
        "component -> 'revision' AS revision FROM presentation.share, "
        "jsonb_path_query(payload, '$.widgets[*].ref') AS component WHERE id = ANY(%s) "
        "UNION SELECT DISTINCT id, component #>> '{}', NULL::jsonb FROM presentation.share, "
        "unnest(%s::text[]) AS place, jsonb_path_query(payload, place::jsonpath) AS component "
        "WHERE id = ANY(%s) AND jsonb_typeof(component) = 'string'",
        (list(share_ids), list(_SHOWN_COMPONENTS), list(share_ids)),
    )
    found: list[tuple[str, CardRevision]] = []
    for row in rows:
        share_id = cast(str, row["id"])
        component, revision = row["component"], row["revision"]
        if revision is None and isinstance(component, str):
            found.append((share_id, (component, None)))
        elif card := _component_revision(
            {"ref": {"component_id": component, "revision": revision}}
        ):
            found.append((share_id, card))
    return found


def _component_versions(tx: Transaction) -> list[tuple[str, str]]:
    rows: list[Mapping[str, object]] = []
    closed = ""
    if tx.fetch_one("SELECT 1 WHERE to_regclass('presentation.v2_component_version') IS NOT NULL"):
        rows += tx.fetch_all(
            "SELECT DISTINCT c.id, v.version_id AS version "
            "FROM presentation.v2_component_version v "
            "JOIN presentation.v2_component c ON c.id = v.comp_id "
            f"WHERE c.withdrawn_at IS NULL AND {STILL_DRAWS}"
        )
    if tx.fetch_one("SELECT 1 WHERE to_regclass('presentation.v2_component_map') IS NOT NULL"):
        closed = _WITHOUT_CLOSED_CARDS
    rows += tx.fetch_all(
        "SELECT DISTINCT r.component_id AS id, "
        "r.stored_intent -> 'frame_ref' ->> 'content_version' AS version "
        "FROM presentation.component_revision r "
        f"WHERE r.stored_intent -> 'frame_ref' ->> 'content_version' IS NOT NULL {closed}"
    )
    return [(cast(str, row["id"]), cast(str, row["version"])) for row in rows]
