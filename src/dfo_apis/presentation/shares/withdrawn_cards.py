"""Withholds what a share's stored payload shows of a withdrawn version.

A payload is JSON the website wrote. A card with no slot keeps its values there, in
`widgets`, beside the frame it was drawn on. Every read of a payload goes through
`withhold`, which compares the versions the payload names with those withdrawn at that moment.
The rows stay in the database, and no write can bring them back to a reader. A takedown writes
a withdrawal for each version derived from the one it names, so a card drawn on a derived
version is withheld by its own version's withdrawal.

`read_payload` ties each version to what names it:

- A data card names every `cv_` and every `{spec_id, content_version}` or
  `{id, content_version}` pair in its widget. A card that keeps values and names no version is
  tied through its component revision (`ShareStore.card_versions`). A withdrawn card becomes a
  text card with its id and turn that says so, and the title and note the page kept for it go
  too.
- A version named anywhere else, as the whole of a string, a key or a pair, may sit beside rows
  of any card. When it is withdrawn, the whole share is withheld.
- The parts of a search share (`parts`, `version_parts`) are references with no rows. Each part
  is refused where its version is read, so they withhold nothing here.

Prose is outside the rule. The messages, activity summaries, text cards and titles of a page
are served as written, and a sentence that quotes a withdrawn figure still quotes it. A card
that keeps values and names neither a version nor a component revision that has one cannot be
judged. It is served, and `affected_shares` lists its share as `unnamed`.

`affected_shares` finds the shares a takedown reaches, by the same reading.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Mapping, Sequence, Set
from dataclasses import dataclass, field
from typing import cast

from dfo_apis.presentation.store.shares import CardRevision, ShareKind, card_versions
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

# How many share rows one listing reads, and how many stored payload bytes one search covers.
# Postgres compresses a payload, so a search expands several times this many.
_PAGE_SHARES = 500
_BATCH_BYTES = 8 * 1024 * 1024


class ShareWithheld(Exception):
    """A payload names a withdrawn version outside its cards, so no card can be singled out."""


@dataclass(frozen=True)
class PayloadReading:
    """The versions a payload names: `cards` by index in `widgets`, `loose` outside a card.
    `untied` has the cards that keep values and name no version, each with the component
    revision it names, if any."""

    cards: Mapping[int, Set[VersionReference]]
    loose: Set[VersionReference]
    untied: Mapping[int, CardRevision | None]

    @property
    def references(self) -> set[VersionReference]:
        return set(self.loose).union(*self.cards.values())

    @property
    def components(self) -> list[CardRevision]:
        """The component revisions that may name the versions of the untied cards."""
        return sorted({card for card in self.untied.values() if card is not None})

    def tied(self, drawn: Mapping[CardRevision, Set[VersionReference]]) -> PayloadReading:
        """The reading with each untied card tied to the versions `drawn` has for its component
        revision."""
        found = {
            index: drawn[card]
            for index, card in self.untied.items()
            if card is not None and drawn.get(card)
        }
        return PayloadReading(
            cards={**self.cards, **found},
            loose=self.loose,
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
            elif named := _references(widget, whole=False):
                cards[index] = named
            elif any(widget.get(member) for member in _VALUE_MEMBERS):
                untied[index] = _component_revision(widget)
        rest["widgets"] = other
    return PayloadReading(cards=cards, loose=_references(rest, whole=True), untied=untied)


def withhold(
    payload: object,
    *,
    kind: ShareKind,
    drawn: Callable[[Sequence[CardRevision]], Mapping[CardRevision, Set[VersionReference]]],
    withdrawn: Callable[[Set[VersionReference]], Set[VersionReference]],
) -> object:
    """`payload` as a reader may see it. `drawn` reads the versions component revisions drew,
    and `withdrawn` which of the versions given are withdrawn. Each is called only when the
    payload needs it.

    Raises:
        ShareWithheld: A withdrawn version is named outside the cards.
    """
    reading = read_payload(payload, kind=kind)
    if reading.components:
        reading = reading.tied(drawn(reading.components))
    references = reading.references
    if not references:
        return payload
    gone = withdrawn(references)
    if reading.loose & gone:
        raise ShareWithheld
    lost = {index for index, named in reading.cards.items() if named & gone}
    if not lost:
        return payload
    page = dict(cast("Mapping[str, object]", payload))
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
    """The shares, by id, that show a version a takedown reaches. `cards` lose one or more
    stored cards, `whole` are withheld in full, and `slots` show the version in a slot of their
    latest revision. A share can be in several. `unnamed` lists the shares with a stored card
    that names no version, which no takedown can judge."""

    cards: list[str] = field(default_factory=list)
    whole: list[str] = field(default_factory=list)
    slots: list[str] = field(default_factory=list)
    unnamed: list[str] = field(default_factory=list)

    @property
    def affected(self) -> list[str]:
        return sorted({*self.cards, *self.whole, *self.slots})


def affected_shares(presentation: DatasetStore, versions: Set[VersionReference]) -> AffectedShares:
    """The shares not taken down that show one of `versions`, each a `cv_` or a v1 pair. It
    writes nothing.

    It reads the table in id order, `_PAGE_SHARES` ids and stored sizes at a time, and searches
    the payloads in the database in batches of `_BATCH_BYTES`. A payload leaves the database
    only when it names a version string of `versions` or has a stored card without a frame, one
    payload to a query. Each query runs in its own transaction."""
    found = AffectedShares()
    names = sorted({v if isinstance(v, str) else v[1] for v in versions})
    if not names:
        return found
    for batch in _batches(presentation):
        with presentation.transaction() as tx:
            slots = _slot_shares(tx, batch, versions, names)
            suspects = _suspects(tx, batch, names)
        found.slots += slots
        for share_id in suspects:
            with presentation.transaction() as tx:
                reading = _stored_reading(tx, share_id)
            if reading is None:
                continue
            if reading.loose & versions:
                found.whole.append(share_id)
            if any(named & versions for named in reading.cards.values()):
                found.cards.append(share_id)
            if reading.untied:
                found.unnamed.append(share_id)
    return found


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


def _slot_shares(
    tx: Transaction,
    share_ids: Sequence[str],
    versions: Set[VersionReference],
    names: Sequence[str],
) -> list[str]:
    """The shares among `share_ids` with a slot that serves one of `versions`: the frame of a
    live slot's last check, else the frame the latest revision records."""
    rows = tx.fetch_all(
        "SELECT s.id, COALESCE(c.frame_spec_id, sl.frame_spec_id) AS dataset, "
        "COALESCE(c.frame_content_version, sl.frame_content_version) AS version "
        "FROM presentation.share s JOIN presentation.share_slot sl ON sl.share_id = s.id "
        "AND sl.revision = (SELECT max(r.revision) FROM presentation.share_revision r "
        "WHERE r.share_id = s.id) LEFT JOIN presentation.share_slot_check c "
        "ON s.mode = 'live' AND c.share_id = sl.share_id AND c.slot = sl.slot "
        "AND c.component_id = sl.component_id AND c.component_revision = sl.component_revision "
        "WHERE s.id = ANY(%s) "
        "AND COALESCE(c.frame_content_version, sl.frame_content_version) = ANY(%s)",
        (list(share_ids), list(names)),
    )
    return sorted(
        {
            cast(str, row["id"])
            for row in rows
            if row["version"] in versions
            or (cast(str, row["dataset"]), cast(str, row["version"])) in versions
        }
    )
