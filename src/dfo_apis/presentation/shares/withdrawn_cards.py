"""Withholds what a share's stored payload shows of a withdrawn version.

A payload is JSON the website wrote. A card with no slot keeps its values there, in
`widgets`, beside the frame it was drawn on. Every read of a payload goes through
`withhold`, which compares the versions the payload names with those withdrawn at that moment.
The rows stay in the database, and no write can bring them back to a reader. A takedown writes
a withdrawal for each version derived from the one it names, so a card drawn on a derived
version is withheld by its own version's withdrawal.

`read_payload` ties each version to what names it:

- A data card names every `cv_` and every `{spec_id, content_version}` or
  `{id, content_version}` pair in its widget. A card that keeps values and names no frame also
  names the versions its component revision drew (`ShareStore.card_versions`). A withdrawn card
  becomes a text card with its id and turn that says so, and the title and note the page kept
  for it go too.
- A version named anywhere else, as the whole of a string, a key or a pair, may sit beside rows
  of any card. When it is withdrawn, the whole share is withheld.
- The parts of a search share (`parts`, `version_parts`) are references with no rows. Each part
  is refused where its version is read, so they withhold nothing here.

The assistant wrote its words from the data of the page, and none of them names a version. So
when a share loses a card, stored or in a slot, `_wordless` withholds all of them: each reply
with its follow-ups, each activity summary, and each text card in `widgets`, which holds the
assistant's notes and does not say who wrote one. What the person typed stays: their messages,
and their own text cards in `textCards`. The titles of the page and of its other cards stay.

A card that keeps values and names no frame, and whose component revision has no version, cannot
be judged. It is served, and `affected_shares` lists its share as `unnamed`. A card drawn on an
`ocv_` frame an analysis computed from a withdrawn version is served, as its frame is, and its
share is listed as `computed`.

`affected_shares` finds the shares a takedown reaches, by the same reading.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Mapping, Sequence, Set
from dataclasses import dataclass, field, replace
from typing import cast

from dfo_apis.presentation.store.shares import CardRevision, ShareCard, ShareKind, card_versions
from dfo_apis.stores.database.pinned_map import VersionReference
from dfo_apis.stores.database.store import DatasetStore, Transaction

__all__ = [
    "AffectedShares",
    "PayloadReading",
    "ShareWithheld",
    "affected_shares",
    "read_payload",
    "withhold",
]

# A derived frame's `ocv_` id is no `cv_`.
_VERSION = re.compile(r"(?<![a-z])cv_[0-9a-f]{32}(?![0-9a-f])")

_SEARCH_PARTS = ("parts", "version_parts")

# The members in which a card of each kind keeps its values.
_VALUE_MEMBERS = ("data", "series", "rows", "value", "stat")

_WITHDRAWN_TITLE = "Card withdrawn"
_WITHDRAWN_BODY = "The data behind this card was withdrawn, so the card is no longer shown."

_WITHHELD_TITLE = "Text withheld"
_WITHHELD_TEXT = "This text was withheld because data behind it was withdrawn."

# What a withheld reply keeps: who wrote it and where it stands.
_REPLY_PLACE = ("role", "turn", "harnessTurn", "inherited")
# What a person's message holds that the assistant wrote: the question it answers and the title
# of the card it is about.
_QUOTED = ("asked", "card")

# How many share rows one listing reads, and how many stored payload bytes one search covers.
# Postgres compresses a payload, so a search expands several times this many.
_PAGE_SHARES = 500
_BATCH_BYTES = 8 * 1024 * 1024


class ShareWithheld(Exception):
    """A payload names a withdrawn version outside its cards, so no card can be singled out."""


@dataclass(frozen=True)
class PayloadReading:
    """The versions a payload names: `cards` by index in `widgets`, `loose` outside a card.
    `untied` has the cards that keep values and name no frame, each with the component revision
    it names, if any. `worded` is whether the payload has words the assistant wrote."""

    cards: Mapping[int, Set[VersionReference]]
    loose: Set[VersionReference]
    untied: Mapping[int, CardRevision | None]
    worded: bool = False

    @property
    def references(self) -> set[VersionReference]:
        return set(self.loose).union(*self.cards.values())

    @property
    def components(self) -> list[CardRevision]:
        """The component revisions that may name the versions of the untied cards."""
        return sorted({card for card in self.untied.values() if card is not None})

    def tied(self, drawn: Mapping[CardRevision, Set[VersionReference]]) -> PayloadReading:
        """The reading with the versions `drawn` has for its component revision added to each
        untied card."""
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
    """The versions `value` names at any depth. With `whole`, a string or key names a version
    only when it is nothing else, so a sentence or a link names none."""
    found: set[VersionReference] = set()
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, Mapping):
            version = item.get("content_version")
            if isinstance(version, str):
                found.update(
                    (dataset, version)
                    for name in ("spec_id", "id")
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


def read_payload(payload: object, *, kind: ShareKind) -> PayloadReading:
    """The versions the payload of a share of `kind` names, by the rules of the module
    docstring."""
    if not isinstance(payload, Mapping):
        return PayloadReading(cards={}, loose=_references(payload, whole=True), untied={})
    rest = dict(payload)
    if kind == "search":
        for name in _SEARCH_PARTS:
            rest.pop(name, None)
    cards: dict[int, Set[VersionReference]] = {}
    untied: dict[int, CardRevision | None] = {}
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
                if not _names_frame(widget) and any(widget.get(name) for name in _VALUE_MEMBERS):
                    untied[index] = _component_revision(widget)
        rest["widgets"] = other
    return PayloadReading(
        cards=cards,
        loose=_references(rest, whole=True),
        untied=untied,
        worded=kind != "search" and _wordless(payload) != payload,
    )


def _names_frame(widget: Mapping[str, object]) -> bool:
    frame = widget.get("frame")
    return isinstance(frame, Mapping) and all(
        isinstance(frame.get(name), str) for name in ("spec_id", "content_version")
    )


def _wordless(page: Mapping[str, object]) -> dict[str, object]:
    """`page` with a notice in place of every text the assistant wrote, or may have written."""
    held = dict(page)
    if messages := page.get("messages"):
        held["messages"] = (
            [_wordless_message(each) for each in messages] if isinstance(messages, list) else []
        )
    if activity := page.get("activity"):
        held["activity"] = (
            [_wordless_entry(each) for each in activity if isinstance(each, Mapping)]
            if isinstance(activity, list)
            else []
        )
    if isinstance(widgets := page.get("widgets"), list):
        held["widgets"] = [
            {**widget, "title": _WITHHELD_TITLE, "body": _WITHHELD_TEXT}
            if isinstance(widget, Mapping) and widget.get("kind") == "text"
            else widget
            for widget in widgets
        ]
    return held


def _wordless_message(message: object) -> dict[str, object]:
    if not isinstance(message, Mapping):
        return {"role": "bot", "text": _WITHHELD_TEXT}
    if message.get("role") == "user":
        return {name: value for name, value in message.items() if name not in _QUOTED}
    placed = {name: message[name] for name in _REPLY_PLACE if name in message}
    return {"role": "bot", **placed, "text": _WITHHELD_TEXT}


def _wordless_entry(entry: Mapping[str, object]) -> dict[str, object]:
    """An activity entry with a notice for each step's summary. An older entry has the
    assistant's `thoughts`, which go."""
    held = {name: value for name, value in entry.items() if name != "thoughts"}
    if isinstance(tools := entry.get("tools"), list):
        held["tools"] = [
            {**tool, "summary": _WITHHELD_TEXT} if tool.get("summary") else tool
            for tool in tools
            if isinstance(tool, Mapping)
        ]
    return held


def _frame_references(dataset: object, version: object) -> set[VersionReference]:
    """The references of the frame a slot records: the version alone, as a v2 one is named, and
    the pair."""
    if not isinstance(dataset, str) or not isinstance(version, str):
        return set()
    return {version, (dataset, version)}


def withhold(
    payload: object,
    *,
    kind: ShareKind,
    slots: Sequence[ShareCard],
    drawn: Callable[[Sequence[CardRevision]], Mapping[CardRevision, Set[VersionReference]]],
    withdrawn: Callable[[Set[VersionReference]], Set[VersionReference]],
) -> object:
    """`payload` as a reader may see it, for a share with the cards `slots` in its slots. `drawn`
    reads the versions component revisions drew, and `withdrawn` which of the versions given are
    withdrawn. Each is called only when the payload needs it.

    Raises:
        ShareWithheld: A withdrawn version is named outside the cards.
    """
    reading = read_payload(payload, kind=kind)
    # A slot refuses its own data. Its frame matters here for the words about it alone.
    cards = slots if reading.worded else ()
    in_slots: set[VersionReference] = set()
    for card in cards:
        if card.frame is not None:
            in_slots |= _frame_references(card.frame.spec_id, card.frame.content_version)
    unread = [(card.component_id, card.revision) for card in cards if card.frame is None]
    if components := [*reading.components, *unread]:
        found = drawn(components)
        reading = reading.tied(found)
        in_slots = in_slots.union(*(found.get(card, set()) for card in unread))
    references = reading.references | in_slots
    if not references:
        return payload
    gone = withdrawn(references)
    if reading.loose & gone:
        raise ShareWithheld
    lost = {index for index, named in reading.cards.items() if named & gone}
    if not lost and not in_slots & gone:
        return payload
    page = _wordless(cast("Mapping[str, object]", payload))
    if not lost:
        return page
    widgets = cast("list[Mapping[str, object]]", page["widgets"])
    page["widgets"] = [
        _withdrawn_card(widget) if index in lost else widget for index, widget in enumerate(widgets)
    ]
    lost_ids = {card_id for index in lost if isinstance(card_id := widgets[index].get("id"), str)}
    for name in ("titles", "notes"):
        if isinstance(words := page.get(name), Mapping):
            page[name] = {key: text for key, text in words.items() if key not in lost_ids}
    return page


def _withdrawn_card(widget: Mapping[str, object]) -> dict[str, object]:
    placed = {name: widget[name] for name in ("id", "turn") if name in widget}
    return {**placed, "kind": "text", "title": _WITHDRAWN_TITLE, "body": _WITHDRAWN_BODY}


@dataclass
class AffectedShares:
    """The shares, by id, that show a version a takedown reaches. `cards` lose one or more stored
    cards, `whole` are withheld in full, and `slots` show the version in a slot of their
    latest revision. `text` lose the assistant's words, and each lost a card too, or first
    drew one of its slots on the version. A share can be in several. Two lists are for a
    person to settle: `unnamed`, the shares with a stored card that names no version, which
    no takedown can judge, and `computed`, those that show an analysis frame computed from
    the version."""

    cards: list[str] = field(default_factory=list)
    whole: list[str] = field(default_factory=list)
    slots: list[str] = field(default_factory=list)
    text: list[str] = field(default_factory=list)
    unnamed: list[str] = field(default_factory=list)
    computed: list[str] = field(default_factory=list)

    @property
    def affected(self) -> list[str]:
        return sorted({*self.cards, *self.whole, *self.slots, *self.text})


type FramePairs = Set[tuple[str, str]]


def affected_shares(
    presentation: DatasetStore,
    versions: Set[VersionReference],
    *,
    computed: Callable[[FramePairs], FramePairs],
) -> AffectedShares:
    """The shares not taken down that show one of `versions`, each a `cv_` or a v1 pair, or a
    frame computed from one. `computed` reads which of the `ocv_` frames given were computed from
    `versions` and are served. It writes nothing.

    It reads the table in id order, `_PAGE_SHARES` ids and stored sizes at a time, and searches
    the payloads in the database in batches of `_BATCH_BYTES`. A payload leaves the database
    only when it names a version string of `versions` or has a stored card without a frame, or
    the share has a slot on one of `versions`, one payload to a query. Each query runs in its own
    transaction."""
    found = AffectedShares()
    names = sorted({v if isinstance(v, str) else v[1] for v in versions})
    if not names:
        return found
    analysed: dict[str, set[tuple[str, str]]] = {}
    for batch in _batches(presentation):
        with presentation.transaction() as tx:
            slots = _slot_frames(tx, batch, names)
            suspects = _suspects(tx, batch, names)
            frames = _analysis_frames(tx, batch)
        found.slots += sorted({slot.share_id for slot in slots if slot.served & versions})
        written = {slot.share_id for slot in slots if slot.recorded & versions}
        for slot in slots:
            analysed.setdefault(slot.share_id, set()).update(_analysis_pairs(slot.served))
        for share_id in sorted({*suspects, *written}):
            with presentation.transaction() as tx:
                reading = _stored_reading(tx, share_id)
            if reading is None:
                continue
            if reading.loose & versions:
                found.whole.append(share_id)
                analysed.pop(share_id, None)
                frames.pop(share_id, None)
                continue
            lost = {index for index, named in reading.cards.items() if named & versions}
            if lost:
                found.cards.append(share_id)
            if reading.worded and (lost or share_id in written):
                found.text.append(share_id)
            if reading.untied.keys() - lost:
                found.unnamed.append(share_id)
            kept = (named for index, named in reading.cards.items() if index not in lost)
            frames[share_id] = _analysis_pairs(set(reading.loose).union(*kept))
        for share_id, pairs in frames.items():
            analysed.setdefault(share_id, set()).update(pairs)
    if pairs := {pair for each in analysed.values() for pair in each}:
        derived = computed(pairs)
        found.computed = sorted(share_id for share_id, each in analysed.items() if each & derived)
    return found


def _analysis_pairs(references: Set[VersionReference]) -> set[tuple[str, str]]:
    return {ref for ref in references if not isinstance(ref, str) and ref[1].startswith("ocv_")}


def _batches(presentation: DatasetStore) -> Iterator[list[str]]:
    """The ids of the shares not taken down in id order, in batches whose payloads take at most
    `_BATCH_BYTES` as stored, or of one share."""
    after = ""
    while True:
        with presentation.transaction() as tx:
            # The stored size of a payload is read from its row, without the payload.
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


# A stored card that keeps values and names no frame. `_VALUE_MEMBERS` lists the members.
_FRAMELESS_CARD = (
    '$.widgets[*] ? (!(@.kind == "text") '
    "&& !(exists(@.frame.spec_id) && exists(@.frame.content_version)) && ("
    + " || ".join(f"exists(@.{member})" for member in _VALUE_MEMBERS)
    + "))"
)


def _suspects(tx: Transaction, share_ids: Sequence[str], names: Sequence[str]) -> list[str]:
    """The shares among `share_ids` whose payload may show a version in `names`."""
    rows = tx.fetch_all(
        "SELECT id FROM presentation.share WHERE id = ANY(%s) AND payload IS NOT NULL "
        # One pass over each payload finds every version in it, however many `names` there are.
        "AND (jsonb_path_exists(payload, %s::jsonpath) OR EXISTS (SELECT 1 "
        "FROM regexp_matches(payload::text, 'cv_[0-9a-f]{32}', 'g') AS found "
        "WHERE found[1] = ANY(%s))) ORDER BY id",
        (list(share_ids), _FRAMELESS_CARD, list(names)),
    )
    return [cast(str, row["id"]) for row in rows]


def _analysis_frames(tx: Transaction, share_ids: Sequence[str]) -> dict[str, set[tuple[str, str]]]:
    """The `ocv_` frames the stored cards of the shares `share_ids` name as theirs."""
    rows = tx.fetch_all(
        "SELECT DISTINCT id, frame ->> 'spec_id' AS dataset, frame ->> 'content_version' AS version "
        "FROM presentation.share, jsonb_path_query(payload, %s::jsonpath) AS frame "
        "WHERE id = ANY(%s) AND frame ->> 'spec_id' IS NOT NULL",
        ('$.widgets[*].frame ? (@.content_version starts with "ocv_")', list(share_ids)),
    )
    found: dict[str, set[tuple[str, str]]] = {}
    for row in rows:
        pair = (cast(str, row["dataset"]), cast(str, row["version"]))
        found.setdefault(cast(str, row["id"]), set()).add(pair)
    return found


def _stored_reading(tx: Transaction, share_id: str) -> PayloadReading | None:
    row = tx.fetch_one(
        "SELECT kind, payload FROM presentation.share WHERE id = %s AND deleted_at IS NULL",
        (share_id,),
    )
    if row is None:
        return None
    reading = read_payload(row["payload"], kind=cast("ShareKind", row["kind"]))
    if not reading.components:
        return reading
    return reading.tied(card_versions(tx, reading.components))


@dataclass(frozen=True)
class _SlotFrames:
    """The frame a slot `recorded` when its card was placed, which the words of the page are
    about, and the one it `served` last: a live slot's last check, else the recorded one."""

    share_id: str
    recorded: Set[VersionReference]
    served: Set[VersionReference]


def _slot_frames(
    tx: Transaction, share_ids: Sequence[str], names: Sequence[str]
) -> list[_SlotFrames]:
    """The slots of the latest revisions of the shares `share_ids` that may show a version in
    `names` or an `ocv_` frame. A slot that records no frame, as an imported one may not, has
    the versions its component revision drew."""
    rows = tx.fetch_all(
        "SELECT s.id, sl.component_id, sl.component_revision, sl.frame_spec_id AS dataset, "
        "sl.frame_content_version AS version, c.frame_spec_id AS checked_dataset, "
        "c.frame_content_version AS checked_version "
        "FROM presentation.share s JOIN presentation.share_slot sl ON sl.share_id = s.id "
        "AND sl.revision = (SELECT max(r.revision) FROM presentation.share_revision r "
        "WHERE r.share_id = s.id) LEFT JOIN presentation.share_slot_check c "
        "ON s.mode = 'live' AND c.share_id = sl.share_id AND c.slot = sl.slot "
        "AND c.component_id = sl.component_id AND c.component_revision = sl.component_revision "
        "WHERE s.id = ANY(%s) AND sl.component_id IS NOT NULL "
        "AND (sl.frame_content_version IS NULL OR sl.frame_content_version = ANY(%s) "
        "OR c.frame_content_version = ANY(%s) "
        "OR starts_with(COALESCE(c.frame_content_version, sl.frame_content_version), 'ocv_'))",
        (list(share_ids), list(names), list(names)),
    )
    cards = [(cast(str, row["component_id"]), cast(int, row["component_revision"])) for row in rows]
    unread = {card for card, row in zip(cards, rows, strict=True) if row["version"] is None}
    drawn = card_versions(tx, sorted(unread))
    found = []
    for card, row in zip(cards, rows, strict=True):
        recorded = _frame_references(row["dataset"], row["version"]) or drawn.get(card, set())
        checked = _frame_references(row["checked_dataset"], row["checked_version"])
        found.append(_SlotFrames(cast(str, row["id"]), recorded, checked or recorded))
    return found
