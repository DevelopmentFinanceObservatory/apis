"""Withholds what a share's stored payload shows of a withdrawn version, and refuses to store a
payload that shows one.

A payload is JSON the website wrote. A card with no slot keeps its values there, in
`widgets`, beside the frame it was drawn on. Every read of a payload goes through
`withhold`, which compares the versions the payload names with those withdrawn at that moment.
A create goes through `require_unwithdrawn`, which makes the same comparison and raises where
`withhold` would change or withhold the payload. An import stores the payload as given, and its
reads withhold. An expired version is not a withdrawn one, and a card of a withdrawn component
whose version stands is served, so both are stored.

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
with its follow-ups, each activity summary, the name of each step that made a card, which has the
card's title, and each text card in `widgets`, which holds the assistant's notes and does not say
who wrote one. What the person typed stays: their messages, but for a suggestion of the assistant's
they clicked, and their own text cards in `textCards`. The titles of the page and of its other
cards stay.

A page also loses its words when a card it once showed drew on a withdrawn version, since a
reply can quote a card that a change replaced. The payload names such a component in
`widgets[].replaced` and `activity[].tools[].widgetId` with no revision, so any revision counts, as
a takedown withdraws a component for any. The card that stands in its place stays while its
own version does.

A card that keeps values and names no frame, and whose component revision has no version, cannot
be judged. It is served, and `affected_shares` lists its share as `unnamed`. So is one on an
`ocv_` frame whose recipe, or one it reads through, is not stored. A card drawn on an
`ocv_` frame an analysis computed from a withdrawn version is served, as its frame is, and its
share is listed as `computed`.

`affected_shares` finds the shares a takedown reaches, by the same reading. `find_drawings` finds
what draws on versions a takedown leaves, such as another version of the same data.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Mapping, Sequence, Set
from dataclasses import dataclass, field, replace
from typing import cast

from dfo_apis.presentation.store.shares import CardRevision, ShareCard, ShareKind, card_versions
from dfo_apis.presentation.store.v2_components import STILL_DRAWS
from dfo_apis.stores.database.pinned_map import VersionReference
from dfo_apis.stores.database.store import DatasetStore, Transaction

__all__ = [
    "AffectedShares",
    "Drawings",
    "PayloadReading",
    "PayloadWithdrawn",
    "PublicVersions",
    "ShareWithheld",
    "affected_shares",
    "find_drawings",
    "public_versions",
    "read_payload",
    "require_unwithdrawn",
    "withhold",
]

# A derived frame's `ocv_` id is no `cv_`.
_VERSION = re.compile(r"(?<![a-z])cv_[0-9a-f]{32}(?![0-9a-f])")

# A version id and nothing else. A payload can have any text where a version belongs.
_VERSION_ID = re.compile(r"o?cv_[0-9a-f]{32}")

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


class PayloadWithdrawn(Exception):
    """A payload to store shows withdrawn data. `cards` has the id, or None for a card with no
    string id, of each card at fault by its index in `widgets`, in order, and `elsewhere` is
    whether something outside those cards is at fault."""

    def __init__(self, cards: Mapping[int, str | None], *, elsewhere: bool) -> None:
        self.cards = cards
        self.elsewhere = elsewhere
        super().__init__("the payload shows data that was withdrawn")


@dataclass(frozen=True)
class PayloadReading:
    """The versions a payload names: `cards` by index in `widgets`, `loose` outside a card.
    `untied` has the cards that keep values and name no frame, each with the component revision
    it names, if any. `worded` is whether the payload has words the assistant wrote, and `shown`
    has every revision of the components it says the page has shown, which matter to them alone."""

    cards: Mapping[int, Set[VersionReference]]
    loose: Set[VersionReference]
    untied: Mapping[int, CardRevision | None]
    worded: bool = False
    shown: Sequence[CardRevision] = ()

    @property
    def references(self) -> set[VersionReference]:
        return set(self.loose).union(*self.cards.values())

    @property
    def components(self) -> list[CardRevision]:
        """The component revisions that may name the versions of the untied cards."""
        return list(dict.fromkeys(card for card in self.untied.values() if card is not None))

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
    worded = kind != "search" and _wordless(payload) != payload
    return PayloadReading(
        cards=cards,
        loose=_references(rest, whole=True),
        untied=untied,
        worded=worded,
        shown=[(component, None) for component in _shown_components(payload)] if worded else (),
    )


def _mappings(value: object) -> list[Mapping[str, object]]:
    return [each for each in value if isinstance(each, Mapping)] if isinstance(value, list) else []


def _strings(value: object) -> list[str]:
    return [each for each in value if isinstance(each, str)] if isinstance(value, list) else []


def _shown_components(page: Mapping[str, object]) -> list[str]:
    """The ids of the cards the page says it replaced or a step made (`_SHOWN_COMPONENTS`)."""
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
    """`page` with a notice in place of every text the assistant wrote, or may have written."""
    held = dict(page)
    suggested = _suggestions(page)
    if messages := page.get("messages"):
        held["messages"] = (
            [_wordless_message(each, suggested) for each in messages]
            if isinstance(messages, list)
            else []
        )
    if activity := page.get("activity"):
        held["activity"] = [_wordless_entry(each, suggested) for each in _mappings(activity)]
    if isinstance(widgets := page.get("widgets"), list):
        held["widgets"] = [
            {**widget, "title": _WITHHELD_TITLE, "body": _WITHHELD_TEXT}
            if isinstance(widget, Mapping) and widget.get("kind") == "text"
            else widget
            for widget in widgets
        ]
    return held


def _suggestions(page: Mapping[str, object]) -> set[str]:
    """The prompts the assistant offered. A click sends one as the person's message."""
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
    """An activity entry with a notice for each step's summary, for the name of a step that made
    a card, and for a prompt the assistant suggested. An older entry has the assistant's
    `thoughts`, which go."""
    held = {name: value for name, value in entry.items() if name != "thoughts"}
    if _is_suggested(entry.get("prompt"), suggested):
        held["prompt"] = _WITHHELD_TEXT
    if "tools" in entry:
        held["tools"] = [
            {
                **tool,
                **({"summary": _WITHHELD_TEXT} if tool.get("summary") else {}),
                **({"name": _WITHHELD_TITLE} if tool.get("widgetId") else {}),
            }
            for tool in _mappings(entry["tools"])
        ]
    return held


def _frame_references(dataset: object, version: object) -> set[VersionReference]:
    """The references of the frame a slot records: the version alone, as a v2 one is named, and
    the pair."""
    if not isinstance(dataset, str) or not isinstance(version, str):
        return set()
    return {version, (dataset, version)}


type DrawnVersions = Callable[
    [Sequence[CardRevision]], Mapping[CardRevision, Set[VersionReference]]
]
type WithdrawnVersions = Callable[[Set[VersionReference]], Set[VersionReference]]


@dataclass(frozen=True)
class _Withdrawals:
    """Where a payload names withdrawn versions: `cards` has the indexes in `widgets` of the cards
    that do, `loose` is whether one is named outside a card, and `quoted` whether the words of the
    page are about one, through a slot or a card the page has shown."""

    cards: Set[int] = frozenset()
    loose: bool = False
    quoted: bool = False


def _withdrawals(
    reading: PayloadReading,
    *,
    slots: Sequence[ShareCard],
    drawn: DrawnVersions,
    withdrawn: WithdrawnVersions,
) -> _Withdrawals:
    """What the payload of `reading` names that is withdrawn, for a share with the cards `slots`
    in its slots. `drawn` reads the versions component revisions drew, and `withdrawn` which of
    the versions given are withdrawn. Each is called only when the payload needs it."""
    # A slot refuses its own data. Its frame matters here for the words about it alone, as do
    # those of the cards the page has shown.
    cards = slots if reading.worded else ()
    quoted: set[VersionReference] = set()
    for card in cards:
        if card.frame is not None:
            quoted |= _frame_references(card.frame.spec_id, card.frame.content_version)
    unread: list[CardRevision] = [
        (card.component_id, card.revision) for card in cards if card.frame is None
    ]
    unread += reading.shown
    if components := [*reading.components, *unread]:
        found = drawn(components)
        reading = reading.tied(found)
        quoted = quoted.union(*(found.get(card, set()) for card in unread))
    references = reading.references | quoted
    if not references:
        return _Withdrawals()
    gone = withdrawn(references)
    return _Withdrawals(
        cards={index for index, named in reading.cards.items() if named & gone},
        loose=bool(reading.loose & gone),
        quoted=bool(quoted & gone),
    )


def require_unwithdrawn(
    payload: object,
    *,
    kind: ShareKind,
    slots: Sequence[ShareCard],
    drawn: DrawnVersions,
    withdrawn: WithdrawnVersions,
) -> None:
    """Refuse exactly the payload that `withhold` would change or withhold.

    Raises:
        PayloadWithdrawn: The payload shows withdrawn data.
    """
    reading = read_payload(payload, kind=kind)
    found = _withdrawals(reading, slots=slots, drawn=drawn, withdrawn=withdrawn)
    elsewhere = found.loose or found.quoted
    if not found.cards and not elsewhere:
        return
    cards: dict[int, str | None] = {}
    if found.cards:
        page = cast("Mapping[str, list[Mapping[str, object]]]", payload)
        for index in sorted(found.cards):
            card_id = page["widgets"][index].get("id")
            cards[index] = card_id if isinstance(card_id, str) else None
    raise PayloadWithdrawn(cards, elsewhere=elsewhere)


def withhold(
    payload: object,
    *,
    kind: ShareKind,
    slots: Sequence[ShareCard],
    drawn: DrawnVersions,
    withdrawn: WithdrawnVersions,
) -> object:
    """`payload` as a reader may see it, for a share with the cards `slots` in its slots
    (`_withdrawals`).

    Raises:
        ShareWithheld: A withdrawn version is named outside the cards.
    """
    reading = read_payload(payload, kind=kind)
    found = _withdrawals(reading, slots=slots, drawn=drawn, withdrawn=withdrawn)
    if found.loose:
        raise ShareWithheld
    lost = found.cards
    if not lost and not found.quoted:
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
    latest revision. `text` lose the assistant's words, and each lost a card too, first drew one
    of its slots on the version, or once showed a card that drew on it. A share can be in
    several. Two lists are for a person to settle: `unnamed`, the shares with a stored card that
    names no version or an analysis frame with no stored recipe, which no takedown can judge, and
    `computed`, those that show an analysis frame computed from the version, each with those
    frames in `computed_frames`. A read of a share in either list still answers with its rows."""

    cards: list[str] = field(default_factory=list)
    whole: list[str] = field(default_factory=list)
    slots: list[str] = field(default_factory=list)
    text: list[str] = field(default_factory=list)
    unnamed: list[str] = field(default_factory=list)
    computed: list[str] = field(default_factory=list)
    computed_frames: dict[str, list[tuple[str, str]]] = field(default_factory=dict)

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
    """The shares not taken down that show one of `versions`, each a `cv_` or a v1 pair, or a
    frame computed from one. `trace` reads, of the `ocv_` frames given that are served, those
    computed from `versions` and those whose recipe is not stored. It writes nothing.

    It reads the table in id order, `_PAGE_SHARES` ids and stored sizes at a time, and searches
    the payloads in the database in batches of `_BATCH_BYTES`. A payload leaves the database
    only when it names a version string of `versions` or has a stored card without a frame, or
    the share has a slot on one of `versions` or once showed a card on one, one payload to a query. Each query runs in its own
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
            written = set(_once_showed(tx, batch, versions))
        found.slots += sorted({slot.share_id for slot in slots if slot.served & versions})
        written |= {slot.share_id for slot in slots if slot.recorded & versions}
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
        computed, untraced = trace(pairs)
        found.computed_frames = {
            share_id: sorted(each & computed)
            for share_id, each in analysed.items()
            if each & computed
        }
        found.computed = sorted(found.computed_frames)
        unjudged = {share_id for share_id, each in analysed.items() if each & untraced}
        found.unnamed = sorted(unjudged.union(found.unnamed))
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
    """The shares among `share_ids` whose payload may show a version in `names`, or names a
    dataset in it."""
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


# Where a payload names the components its page has shown, as `_shown_components` reads them.
_SHOWN_COMPONENTS = ("$.widgets[*].replaced[*]", "$.activity[*].tools[*].widgetId")


def _once_showed(
    tx: Transaction, share_ids: Sequence[str], versions: Set[VersionReference]
) -> dict[str, set[VersionReference]]:
    """The shares among `share_ids` whose payload names a component that drew on some of
    `versions`, each with those versions."""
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
        if named := drawn.get((component, None), set()) & versions:
            found.setdefault(share_id, set()).update(named)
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
    slot: int
    live: bool
    recorded: Set[VersionReference]
    served: Set[VersionReference]


def _slot_frames(
    tx: Transaction, share_ids: Sequence[str], names: Sequence[str]
) -> list[_SlotFrames]:
    """The slots of the latest revisions of the shares `share_ids` that may show a version in
    `names` or an `ocv_` frame, or on a dataset in `names`. A slot that records no frame, as an imported one may not, has
    the versions its component revision drew."""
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
        "OR starts_with(COALESCE(c.frame_content_version, sl.frame_content_version), 'ocv_'))",
        (list(share_ids), *([list(names)] * 4)),
    )
    cards: list[CardRevision] = [
        (cast(str, row["component_id"]), cast(int, row["component_revision"])) for row in rows
    ]
    unread = {card for card, row in zip(cards, rows, strict=True) if row["version"] is None}
    drawn = card_versions(tx, list(unread))
    found = []
    for card, row in zip(cards, rows, strict=True):
        recorded = _frame_references(row["dataset"], row["version"]) or drawn.get(card, set())
        checked = _frame_references(row["checked_dataset"], row["checked_version"])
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


@dataclass
class Drawings:
    """What draws on each version, by the reference that names it: `shares` by id, the live
    slots among them as `<share id>:<slot>`, and `components`, pages included, by id.
    `analysed` has the `ocv_` frames each share shows, by share id. `named` has the frames of
    the datasets asked about that a share shows, those with a well-formed version id alone."""

    shares: dict[VersionReference, set[str]] = field(default_factory=dict)
    live_slots: dict[VersionReference, set[str]] = field(default_factory=dict)
    components: dict[VersionReference, set[str]] = field(default_factory=dict)
    analysed: dict[str, set[tuple[str, str]]] = field(default_factory=dict)
    named: dict[tuple[str, str], set[str]] = field(default_factory=dict)


def find_drawings(
    presentation: DatasetStore, versions: Set[VersionReference], *, datasets: Set[str]
) -> Drawings:
    """What draws on `versions`, among the shares not taken down and the components not
    withdrawn. A share draws on a version its payload names anywhere, the parts of a search
    share included, that a slot recorded or last served, or that a card it shows or once showed
    drew on. It reads the shares as `affected_shares` does, with the payload of each share
    that names one of `datasets` too, and writes nothing."""
    found = Drawings()
    names = sorted({v if isinstance(v, str) else v[1] for v in versions} | datasets)
    if not names:
        return found
    for batch in _batches(presentation):
        with presentation.transaction() as tx:
            slots = _slot_frames(tx, batch, names)
            suspects = _suspects(tx, batch, names)
            frames = _analysis_frames(tx, batch)
            showed = _once_showed(tx, batch, versions)
        for slot in slots:
            showed.setdefault(slot.share_id, set()).update(slot.recorded | slot.served)
            frames.setdefault(slot.share_id, set()).update(_analysis_pairs(slot.served))
            if slot.live:
                for version in slot.served & versions:
                    found.live_slots.setdefault(version, set()).add(f"{slot.share_id}:{slot.slot}")
        for share_id in suspects:
            with presentation.transaction() as tx:
                named = _payload_references(tx, share_id)
            showed.setdefault(share_id, set()).update(named)
        for share_id, references in showed.items():
            for version in references & versions:
                found.shares.setdefault(version, set()).add(share_id)
            for version in references:
                if (
                    not isinstance(version, str)
                    and version[0] in datasets
                    and _VERSION_ID.fullmatch(version[1])
                ):
                    found.named.setdefault(version, set()).add(share_id)
        for share_id, pairs in frames.items():
            if pairs:
                found.analysed.setdefault(share_id, set()).update(pairs)
    with presentation.transaction() as tx:
        found.components = _drawn_components(tx, versions)
    return found


def _payload_references(tx: Transaction, share_id: str) -> set[VersionReference]:
    """Every version the payload of the share names, and those its cards with no frame drew."""
    row = tx.fetch_one(
        "SELECT kind, payload FROM presentation.share WHERE id = %s AND deleted_at IS NULL",
        (share_id,),
    )
    if row is None:
        return set()
    untied = read_payload(row["payload"], kind=cast("ShareKind", row["kind"])).components
    return _references(row["payload"], whole=False).union(*card_versions(tx, untied).values())


# A v1 card `r` closes with its v2 component.
_WITHOUT_CLOSED_CARDS = (
    "AND NOT EXISTS (SELECT 1 FROM presentation.v2_component_map m "
    "JOIN presentation.v2_component c ON c.id = m.comp_id "
    "WHERE m.old_id = r.component_id AND c.withdrawn_at IS NOT NULL)"
)


def old_cards(tx: Transaction, versions: Set[VersionReference]) -> list[str]:
    """The v1 cards (`cmp_`) that drew on `versions` at any revision, by id, without those whose v2
    component is withdrawn, since that closes the card too."""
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
            if _frame_references(row["dataset"], row["version"]) & versions
        }
    )


def _drawn_components(
    tx: Transaction, versions: Set[VersionReference]
) -> dict[VersionReference, set[str]]:
    """The components not withdrawn that drew on `versions` at any revision, as a takedown
    withdraws them, and the v1 components with no v2 component."""
    names = sorted({v if isinstance(v, str) else v[1] for v in versions})
    rows: list[Mapping[str, object]] = []
    unmapped = ""
    if tx.fetch_one("SELECT 1 WHERE to_regclass('presentation.v2_component_version') IS NOT NULL"):
        rows += tx.fetch_all(
            "SELECT DISTINCT c.id, NULL AS dataset, v.version_id AS version "
            "FROM presentation.v2_component_version v "
            "JOIN presentation.v2_component c ON c.id = v.comp_id "
            f"WHERE v.version_id = ANY(%s) AND c.withdrawn_at IS NULL AND {STILL_DRAWS}",
            (names,),
        )
    if tx.fetch_one("SELECT 1 WHERE to_regclass('presentation.v2_component_map') IS NOT NULL"):
        unmapped = (
            "AND NOT EXISTS (SELECT 1 FROM presentation.v2_component_map m "
            "WHERE m.old_id = r.component_id)"
        )
    rows += tx.fetch_all(
        "SELECT DISTINCT r.component_id AS id, r.stored_intent -> 'frame_ref' ->> 'spec_id' "
        "AS dataset, r.stored_intent -> 'frame_ref' ->> 'content_version' AS version "
        "FROM presentation.component_revision r "
        f"WHERE r.stored_intent -> 'frame_ref' ->> 'content_version' = ANY(%s) {unmapped}",
        (names,),
    )
    found: dict[VersionReference, set[str]] = {}
    for row in rows:
        version = cast(str, row["version"])
        named: set[VersionReference] = {version, (cast(str, row["dataset"]), version)}
        for reference in named & versions:
            found.setdefault(reference, set()).add(cast(str, row["id"]))
    return found


@dataclass
class PublicVersions:
    """The versions public content shows, by bare id (`cv_`, v1 or v2, or `ocv_`): the `shares` that
    name each, the live slots that serve it as `<share id>:<slot>`, and the `components`, pages and
    v1 cards included."""

    shares: dict[str, set[str]] = field(default_factory=dict)
    live_slots: dict[str, set[str]] = field(default_factory=dict)
    components: dict[str, set[str]] = field(default_factory=dict)

    @property
    def versions(self) -> set[str]:
        return {*self.shares, *self.live_slots, *self.components}

    def holders(self, version: str) -> set[str]:
        """The shares and components that show `version`, by id."""
        return self.shares.get(version, set()) | self.components.get(version, set())


def public_versions(presentation: DatasetStore) -> PublicVersions:
    """Every version a share not taken down, a live slot, or a component or v1 card not withdrawn
    shows. A share shows the versions its payload names, those its slots recorded or last served,
    and those drawn by a card it shows or once showed. It reads the shares in batches
    (`_batches`), and only version ids leave the database."""
    found = PublicVersions()

    def add(place: dict[str, set[str]], version: object, shown_by: str) -> None:
        if isinstance(version, str) and _VERSION_ID.fullmatch(version):
            place.setdefault(version, set()).add(shown_by)

    for batch in _batches(presentation):
        with presentation.transaction() as tx:
            named = tx.fetch_all(
                "SELECT DISTINCT id, found[1] AS version FROM presentation.share, "
                "regexp_matches(payload::text, %s, 'g') AS found WHERE id = ANY(%s)",
                (r"(?<![a-z])(o?cv_[0-9a-f]{32})(?![0-9a-f])", batch),
            )
            cards = _payload_cards(tx, batch)
            slots = tx.fetch_all(
                "SELECT s.id, s.mode, sl.slot, sl.component_id, sl.component_revision, "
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
            add(found.shares, row["version"], cast(str, row["id"]))
        for share_id, card in cards:
            for reference in drawn.get(card, ()):
                add(found.shares, reference, share_id)
        for row in slots:
            share_id = cast(str, row["id"])
            add(found.shares, row["recorded"], share_id)
            add(found.shares, row["checked"], share_id)
            if row["mode"] == "live":
                served = row["checked"] or row["recorded"]
                add(found.live_slots, served, f"{share_id}:{row['slot']}")
    with presentation.transaction() as tx:
        for component_id, version in _component_versions(tx):
            add(found.components, version, component_id)
    return found


def _payload_cards(tx: Transaction, share_ids: Sequence[str]) -> list[tuple[str, CardRevision]]:
    """The component revisions the stored cards of the shares `share_ids` name, and the components
    their pages once showed, each at every revision."""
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
    """Each component not withdrawn with each version a takedown would withdraw it for, and each v1
    card whose v2 component is not withdrawn with each version it drew."""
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
