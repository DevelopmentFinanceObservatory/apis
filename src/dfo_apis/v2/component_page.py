"""Read the items of a component, then draw them: one path for a card and for a page of cards.

`read_component` reads the component and, for an expanded page, what each item shows, and
`draw_component` draws the versions they stand on. Each reads its store in a number of statements
that does not grow with the items. A single component is a page of one card, read and drawn the same
way.

An item that cannot be shown does not fail the page. Its id stands in its place, and
`Drawing.problems` gives, by place, the problem that a reader of that component alone would get. So
an item the reader may not see has the problem of an unknown one. A store that does not answer
(`component_render.StoreOutage`, or an error that is no problem) says nothing of an item and fails
the page.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any

from dfo_apis.presentation.components.selection import counted_row
from dfo_apis.presentation.components.share_layout import shows_more
from dfo_apis.presentation.shares.mapped_titles import closed_with_card, without_withdrawn_titles
from dfo_apis.presentation.store.v2_component_reads import (
    ComponentRevision,
    ItemRef,
    ReadPageItem,
    SavedDrawing,
    StoredComponent,
    component_revisions,
    historical_page_drawings,
    stored_revisions,
)
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_apis.v2.component_access import missing, withheld
from dfo_apis.v2.component_render import (
    ROW_ENVELOPE_BYTES,
    Card,
    ComponentPreview,
    Drawn,
    LegacyFrames,
    StoreOutage,
    attach_drawing,
    attach_saved_history,
    encoded,
    limited,
    read_drawings,
)
from dfo_apis.v2.known import set_aside_datasets
from dfo_apis.v2.problems import ProblemError, problem_body
from dfo_apis.v2.runtime import DatasetsRuntime
from dfo_apis.v2.versions import dataset_ref, wire_time

EDITING_MEMBERS = ("view", "title", "text", "source", "select")

PAGE_DRAWING_BYTES = 8 * 1024 * 1024
"""The most bytes the items of a page have together in one read of them."""


_ITEM_PROBLEM = ("code", "action", "cause", "detail", "params", "next")


def item_problem(problem: ProblemError, pointer: str) -> dict[str, Any]:
    """The contract's `ItemProblem` for the `problem` of the page item at `pointer`: the members
    of the problem that the item alone would answer (`problem_body`)."""
    stated = problem_body(
        problem.code,
        detail=problem.detail,
        cause=problem.cause,
        params=problem.params,
        next_requests=problem.next_requests,
    )
    return {"pointer": pointer} | {name: stated[name] for name in _ITEM_PROBLEM if name in stated}


def public_history(read: StoredComponent) -> list[dict[str, Any]]:
    """Start a drawing made in private at the first public revision that used it."""
    visible = {entry.revision: entry for entry in read.entries if entry.published}
    history = []
    newer = read.revision.current_revision + 1
    for drawing in read.revision.history:
        revision = drawing["revision"]
        if revision in visible:
            history.append(drawing)
        elif revision < newer:
            # Several switches can occur during one private revision. Only the
            # last can still be active when the owner publishes the component.
            first = next((entry for key, entry in visible.items() if revision < key <= newer), None)
            if first is not None and first.drawn_version == drawing["version"]:
                history.append(
                    {
                        "revision": first.revision,
                        "since": wire_time(first.created_at),
                        "version": first.drawn_version,
                    }
                )
        newer = revision
    return history


def _states_code(page: ComponentRevision) -> bool:
    """Whether the page's code leads to it. The code of a page made from a v1 share is the share's
    id, which stays with the share where the page would show less."""
    if page.share_code is None or page.share_code_behind:
        return False
    share = page.code_share
    return share is None or not shows_more(share["kind"], share["payload"])


def revision_body(read: StoredComponent, *, private: bool, frozen: bool = False) -> dict[str, Any]:
    selected = read.revision
    entries = [
        {"revision": rev.revision, "created_at": wire_time(rev.created_at)}
        | ({"version": rev.drawn_version} if rev.drawn_version is not None else {})
        for rev in read.entries
        if (private or rev.published)
        and ((selected.current and not frozen) or rev.revision == selected.revision)
    ]
    body: dict[str, Any] = {
        "id": selected.id,
        "kind": selected.kind,
        "revision": selected.revision,
        "created_at": wire_time(selected.created_at),
        "published": selected.public,
        "listed": selected.listed and selected.public,
        "revisions": entries,
    } | {
        key: selected.editing_state[key] for key in EDITING_MEMBERS if key in selected.editing_state
    }
    if selected.kind == "page":
        body["items"] = [item.item_id for item in read.items]
        layout = selected.editing_state.get("layout")
        if layout is not None and layout["items"] == body["items"]:
            body["layout"] = layout["cards"]
        body["live"] = read.live
        if _states_code(selected):
            body["share_code"] = selected.share_code
    if selected.current and not frozen and selected.drawn_on and selected.drawn_since:
        drawn: dict[str, Any] = {
            "version": selected.drawn_on,
            "since": wire_time(selected.drawn_since),
        }
        if selected.fallback is not None:
            drawn["fallback"] = selected.fallback
        history = selected.history if private else public_history(read)
        if not private and history and history[0]["version"] == selected.drawn_on:
            drawn["since"] = history[0]["since"]
        body["drawn_on"] = drawn
        body["history"] = history
    return body


@dataclass(frozen=True, slots=True)
class PageItem:
    """An item of a page, with what it shows or the problem that a reader of it alone gets."""

    item: ReadPageItem
    shown: StoredComponent | ProblemError


@dataclass(frozen=True, slots=True)
class ComponentRead:
    """A component as the Presentation store has it, and the items of an expanded page. `timelines`
    are the frames that each fixed item served while the page was live, by its place from one."""

    component: StoredComponent
    items: Sequence[PageItem] = ()
    timelines: Mapping[int, Sequence[SavedDrawing]] = field(default_factory=dict)

    def titled(self, *, presentation: DatasetStore, datasets: DatasetStore) -> ComponentRead:
        """The same read without the titles that may not be shown (`without_withdrawn_titles`)."""
        shown = [each.shown for each in self.items if isinstance(each.shown, StoredComponent)]
        reads = [self.component, *shown]
        titled = without_withdrawn_titles(
            [each.revision for each in reads], presentation=presentation, datasets=datasets
        )
        following = iter(
            [replace(each, revision=to) for each, to in zip(reads, titled, strict=True)]
        )
        return replace(
            self,
            component=next(following),
            items=[
                replace(each, shown=next(following))
                if isinstance(each.shown, StoredComponent)
                else each
                for each in self.items
            ],
        )


def read_component(
    tx: Transaction, selected: ComponentRevision, *, expand: bool = False
) -> ComponentRead:
    """`selected`, which the reader may read, and with `expand` the items of a page."""
    (read,) = stored_revisions(tx, [selected])
    if not expand or selected.kind != "page":
        return ComponentRead(read)
    timelines: Mapping[int, Sequence[SavedDrawing]] = {}
    if any(item.item_revision is not None for item in read.items):
        ended = next((each for each in read.entries if each.revision > selected.revision), None)
        timelines = historical_page_drawings(
            tx, selected, before=ended.created_at if ended else None
        )
    found = component_revisions(tx, [item.ref for item in read.items if item.available])
    closed = closed_with_card(tx, list(found.values()))
    told = {ref: withheld(member, closed) for ref, member in found.items()}
    visible = [ref for ref, problem in told.items() if problem is None]
    shown: dict[ItemRef, StoredComponent | ProblemError] = {
        ref: problem for ref, problem in told.items() if problem is not None
    }
    shown |= zip(visible, stored_revisions(tx, [found[ref] for ref in visible]), strict=True)
    items = [
        PageItem(item, (shown.get(item.ref) if item.available else None) or missing())
        for item in read.items
    ]
    return ComponentRead(read, items, timelines)


@dataclass(slots=True)
class _Room:
    """The room for the items of a page: 2 MiB each, as a component read by itself, and
    `PAGE_DRAWING_BYTES` together. An item that does not fit stays an id, and the items after it are
    drawn."""

    chart: bool
    drawn_bytes: int = 0

    def take(self, item: Mapping[str, Any]) -> None:
        """Take the room of `item` as it is served, with its drawn chart where `chart` says so.

        Raises:
            ProblemError: `select_limit_exceeded` when it does not fit.
        """
        payload = item.get("payload")
        if not self.chart and isinstance(payload, dict):
            item = {**item, "payload": {k: v for k, v in payload.items() if k != "chart"}}
        raw = json_within_bound(item)
        if raw is None or self.drawn_bytes + len(raw) > PAGE_DRAWING_BYTES:
            raise limited("The item does not fit on the page. Read it by itself.")
        self.drawn_bytes += len(raw)


@dataclass(slots=True)
class Drawing:
    """The body of a component and its cache tags. `problems` has, by place, the problem of each
    item that stays an id. `live` has those bodies, of the component and its items, that follow the
    current state of their component. `set_aside` has the datasets of the drawn sources that the
    importer set aside, and `drawn_datasets` the dataset of each version drawn."""

    body: dict[str, Any]
    tags: list[str]
    live: list[dict[str, Any]]
    set_aside: set[str] = field(default_factory=set)
    drawn_datasets: dict[str, str] = field(default_factory=dict)
    problems: dict[int, ProblemError] = field(default_factory=dict)


def draw_component(
    read: ComponentRead,
    *,
    runtime: DatasetsRuntime,
    legacy_frames: Callable[[], LegacyFrames | None],
    expand: bool = False,
    frozen_revision: bool = False,
    describe: bool = False,
    chart: bool = False,
    preview: ComponentPreview | None = None,
) -> Drawing:
    """Draw `read`: the component, and with `expand` the items of a page. `chart` says that the
    response has the drawn charts, whose bytes then count.

    Raises:
        ProblemError: the component itself cannot be drawn, or a store did not answer.
    """
    selected = read.component.revision
    shown = [
        (place, each.item, each.shown)
        for place, each in enumerate(read.items)
        if isinstance(each.shown, StoredComponent)
    ]
    cards = [Card(selected, frozen_revision=frozen_revision)] + [
        Card(member.revision, saved=item if item.item_revision is not None else None)
        for _, item, member in shown
    ]
    (own, *others), reads, history = read_drawings(
        cards,
        runtime=runtime,
        describe=describe,
        frames={
            (drawing.frame_spec_id, drawing.frame_content_version)
            for timeline in read.timelines.values()
            for drawing in timeline
        },
    )

    def draw(body: dict[str, Any], card: Card, drawn: Drawn | ProblemError) -> str | None:
        if isinstance(drawn, ProblemError):
            raise drawn
        return attach_drawing(
            body,
            card,
            drawn,
            runtime=runtime,
            legacy_frames=legacy_frames,
            reads=reads,
            preview=preview if card is cards[0] else None,
        )

    body = revision_body(read.component, private=not selected.public)
    drawings = [
        (card, each.version)
        for card, each in zip(cards, (own, *others), strict=True)
        if isinstance(each, Drawn)
    ]
    versions = [version for _, version in drawings if version is not None]
    set_aside = {version.dataset_id for version in versions if version.set_aside}
    # A card can have no version of its source's dataset: an older revision read by itself draws
    # none, and one mapped from v1 can draw another dataset's. The version that its revision
    # records is then linked.
    set_aside |= set_aside_datasets(
        runtime.store,
        {
            card.dataset
            for card, version in drawings
            if (version is None or version.dataset_id != card.dataset)
            and card.component.drawn_version is not None
        },
    )
    tags = [selected.id]
    if selected.current and selected.drawn_on is not None:
        tags.append(selected.drawn_on)
    if version := draw(body, cards[0], own):
        tags.append(version)
    drawing = Drawing(
        body,
        tags,
        live=[] if frozen_revision else [body],
        set_aside=set_aside,
        drawn_datasets={version.version_id: version.dataset_id for version in versions},
    )
    if not expand or selected.kind != "page":
        return drawing

    items: list[dict[str, Any] | str] = [each.item.item_id for each in read.items]
    drawing.problems = {
        place: each.shown
        for place, each in enumerate(read.items)
        if isinstance(each.shown, ProblemError)
    }
    start = next(
        entry.created_at for entry in read.component.entries if entry.revision == selected.revision
    )
    room = _Room(chart=chart)
    for (place, item, member), card, drawn in zip(shown, cards[1:], others, strict=True):
        tags.append(item.item_id)
        item_body = revision_body(member, private=False, frozen=card.frozen)
        try:
            version = draw(item_body, card, drawn)
            room.take(item_body)
        except StoreOutage:
            raise
        except ProblemError as exc:
            drawing.problems[place] = exc
            continue
        items[place] = item_body
        if not card.frozen:
            drawing.live.append(item_body)
        if version is not None:
            tags.append(version)
        if card.frozen and (timeline := read.timelines.get(place + 1)):
            attach_saved_history(item_body, timeline, start=start, versions=history)
            tags.extend(served.slot_id for served in timeline if served.slot_id is not None)
    body["items"] = items
    return drawing


def json_within_bound(response: Mapping[str, Any]) -> bytes | None:
    """`response`, one component, as JSON, `None` where it is over the 2 MiB bound. The bound counts
    neither the names of the variables of its rows nor its description, so no card is refused for
    them."""
    raw = encoded(response)
    if len(raw) <= ROW_ENVELOPE_BYTES:
        return raw
    counted = {key: value for key, value in response.items() if key != "description"}
    payload = counted.get("payload")
    if isinstance(payload, dict) and "rows" in payload:
        counted["payload"] = {**payload, "rows": [counted_row(row) for row in payload["rows"]]}
    return raw if len(encoded(counted)) <= ROW_ENVELOPE_BYTES else None


def _source_version(body: Mapping[str, Any], drawn_datasets: Mapping[str, str]) -> str | None:
    """The version of its source's dataset that the component of `body` shows: the one its source
    fixes, else the one it draws unless `drawn_datasets` has it under another dataset, else the one
    its revision was made on."""
    dataset = body["source"]["dataset"]
    if (fixed := body["source"].get("version")) is not None:
        return fixed
    drawn = (body.get("drawn_on") or {}).get("version")
    if drawn is not None and drawn_datasets.get(drawn, dataset) == dataset:
        return drawn
    return next(
        (
            entry.get("version")
            for entry in body["revisions"]
            if entry["revision"] == body["revision"]
        ),
        None,
    )


def response_body(
    body: dict[str, Any],
    *,
    chart: bool = False,
    set_aside: Collection[str] = (),
    drawn_datasets: Mapping[str, str] = MappingProxyType({}),
) -> dict[str, Any]:
    """`body` and its expanded items in their response form: `source.dataset` as a dataset
    reference (`versions.dataset_ref`), and without the drawn chart unless `chart`, since only
    the first-party drawing serves it. A source of one of the datasets `set_aside`
    (`known.set_aside_datasets`) is linked at the version the component shows of it
    (`_source_version`), told by the `Drawing.drawn_datasets` of its drawing."""
    source = body.get("source")
    if isinstance(source, dict) and isinstance(source.get("dataset"), str):
        stored = _source_version(body, drawn_datasets) if source["dataset"] in set_aside else None
        body["source"] = {**source, "dataset": dataset_ref(source["dataset"], stored=stored)}
    payload = body.get("payload")
    if not chart and isinstance(payload, dict):
        payload.pop("chart", None)
    for item in body.get("items", ()):
        if isinstance(item, dict):
            response_body(item, chart=chart, set_aside=set_aside, drawn_datasets=drawn_datasets)
    return body
