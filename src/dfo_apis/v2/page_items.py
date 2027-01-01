"""Resolve the items of a page that a write names: a new page, a revised one or one it fixes.

An item of a new page is the id of a component, a component as the item states it, or a new
component (`new_items`). A revision takes ids alone (`edited_items`), and a fix takes the items as
they are (`fixed_items`). Every item at fault is listed in one refusal (`items_refused`).
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from collections.abc import Collection, Mapping
from dataclasses import dataclass, replace
from typing import Any

from dfo_apis.contract import validator
from dfo_apis.presentation.components.write import Edit, PageItem
from dfo_apis.presentation.shares.mapped_titles import closed_with_card, without_withdrawn_titles
from dfo_apis.presentation.store.ids import mint_v2_component_id
from dfo_apis.presentation.store.v2_component_reads import (
    ComponentRevision,
    component_revisions,
    external_legacy_slots,
    page_items,
)
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_apis.v2.callers import V2Caller
from dfo_apis.v2.component_access import owns
from dfo_apis.v2.component_edits import (
    Frame,
    check_kind,
    checked_body,
    component_edit,
    fix_source,
    original_frame,
    original_versions,
    request_key,
    written_text,
)
from dfo_apis.v2.component_page import EDITING_MEMBERS, item_problem
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.runtime import DatasetsRuntime


def _item_missing() -> ProblemError:
    return ProblemError("not_found", detail="A page item is unavailable.")


def _item_unpublished() -> ProblemError:
    return ProblemError(
        "request_invalid",
        detail="A published page takes only published items.",
        cause="item_unpublished",
    )


def items_refused(problems: Mapping[int, ProblemError]) -> ProblemError:
    """The refusal of a page for the `problems` of its items, keyed by place in page order. It is
    the first problem that the same request sent again would meet again, or the first of all where
    a repeat may clear every one. It names its item, and `params.items` lists every problem."""
    listed = [
        item_problem(problem, f"/items/{place}{problem.pointer or ''}")
        for place, problem in problems.items()
    ]
    lasting = (at for at, item in enumerate(listed) if item["action"] != "retry")
    lead = next(lasting, 0)
    refusal = [*problems.values()][lead]
    refusal.pointer = listed[lead]["pointer"]
    refusal.params = {**(refusal.params or {}), "items": listed}
    return refusal


def visible_members(
    tx: Transaction, caller: V2Caller, item_ids: Collection[str], *, page_id: str | None
) -> dict[str, ComponentRevision]:
    """Those of `item_ids` that `caller` may put on a page, by id."""
    external_slots = external_legacy_slots(tx, list(item_ids), page_id=page_id)
    asked = [(item_id, None) for item_id in item_ids if item_id not in external_slots]
    members = {
        member.id: member
        for member in component_revisions(tx, asked).values()
        if not member.withdrawn_at and (member.public or owns(caller, member))
    }
    for item_id, _ in closed_with_card(tx, list(members.values())):
        del members[item_id]
    return members


@dataclass(frozen=True, slots=True)
class NewItem:
    """An item of a new page: how the page refers to it, the create that makes it when the page
    does, and the version the page keeps for it when it saves its drawing."""

    item: PageItem
    create: Edit | None = None
    version: str | None = None


@dataclass(frozen=True, slots=True)
class _Draft:
    """The component a new page makes for an item, whether the page saves its drawing, and whether
    its source is `copied` from a component the item shows."""

    body: dict[str, Any]
    saved: bool
    copied: bool = False


def new_items(
    *,
    runtime: DatasetsRuntime,
    presentation: DatasetStore,
    caller: V2Caller,
    payload: dict[str, Any],
    key: str,
) -> list[NewItem]:
    """The items of the page `payload` asks for, in order, the new ones drawn.

    Raises:
        ProblemError: the refusal of every item at fault (`items_refused`).
    """
    listed = payload.get("items", [])
    if not listed:
        return []
    if payload["kind"] != "page":
        raise ProblemError(
            "request_invalid", detail="Only a page can contain items.", pointer="/items"
        )
    named = {item if isinstance(item, str) else item.get("from") for item in listed} - {None}
    with presentation.transaction() as tx:
        found = visible_members(tx, caller, named, page_id=None)
    # A copy has no v1 card to lose its title with, so it takes none that may not be shown.
    shown = {
        component.id: component
        for component in without_withdrawn_titles(
            list(found.values()), presentation=presentation, datasets=runtime.store
        )
    }
    originals = original_versions(runtime, [each.editing_state for each in shown.values()])
    published = payload.get("published", True)
    members: list[NewItem] = []
    problems: dict[int, ProblemError] = {}
    # An item at fault does not stop the others from being drawn, so one refusal names them all.
    # The contract bounds a page to 24 items, and the request deadline bounds their drawing.
    for place, item in enumerate(listed):
        try:
            checked = _checked_item(caller, shown, item, published=published, originals=originals)
            if isinstance(checked, _Draft):
                checked = _made(
                    runtime=runtime,
                    caller=caller,
                    body=checked.body,
                    key=request_key([key, place]),
                    saved=checked.saved,
                    copied=checked.copied,
                )
        except ProblemError as exc:
            problems[place] = exc
        else:
            members.append(checked)
    if problems:
        raise items_refused(problems)
    return members


def _checked_item(
    caller: V2Caller,
    shown: Mapping[str, ComponentRevision],
    item: str | Mapping[str, Any],
    *,
    published: bool,
    originals: Mapping[Frame, str],
) -> NewItem | _Draft:
    """What a new page has for `item`. Raises the refusal of all that is known before the item is
    drawn. `shown` are the components the caller may put on the page, `originals` the versions of
    their original frames (`original_versions`), and `published` is the page's."""
    if isinstance(item, Mapping) and "from" not in item:
        body = {"published": True, **{key: item[key] for key in item if key != "saved"}}
        if published and not body["published"]:
            raise _item_unpublished()
        checked = _Draft(written_text(body), saved="saved" in item)
    else:
        component = shown.get(item if isinstance(item, str) else item["from"])
        if component is None:
            raise _item_missing()
        if published and not component.public:
            raise _item_unpublished()
        if isinstance(item, str):
            return NewItem(PageItem(id=item))
        checked = _shown_as(caller, component, item, originals=originals)
    if isinstance(checked, _Draft):
        check_kind(checked.body)
    return checked


def _shown_as(
    caller: V2Caller,
    component: ComponentRevision,
    item: Mapping[str, Any],
    *,
    originals: Mapping[Frame, str],
) -> NewItem | _Draft:
    """The page item that shows `component` as `item` states it: `component` itself, or a copy
    that `caller` owns. The copy is for an item whose words or view differ, that is to follow the
    dataset of a component drawn on one version (`live`), or that saves a drawing of another owner,
    who alone may keep that drawing."""
    if item["revision"] != component.revision:
        raise ProblemError(
            "request_invalid", detail="The item changed. Read it again.", cause="item_changed"
        )
    saved = "saved" in item
    if saved and component.drawn_on is None and component.kind not in {"note", "page"}:
        raise ProblemError(
            "request_invalid", detail="The item has no drawing to save.", cause="item_undrawn"
        )
    changes = _changes(component, item)
    if "live" in item:
        source = component.editing_state.get("source")
        if source is None:
            raise ProblemError(
                "request_invalid", detail="The item has no dataset to follow.", pointer="/live"
            )
        if "version" in source:
            changes["source"] = {"dataset": source["dataset"]}
    if not changes and not saved:
        return NewItem(PageItem(id=component.id))
    if not changes and owns(caller, component):
        return _saved(
            component_id=component.id,
            revision=component.revision,
            state=component.editing_state,
            drawn_on=component.drawn_on,
            originals=originals,
        )
    if component.kind in {"page", "citation"}:
        raise ProblemError(
            "request_invalid",
            detail="A page or a citation cannot be copied. Give its id to show it as it is.",
        )
    state = {
        name: component.editing_state[name]
        for name in EDITING_MEMBERS
        if name in component.editing_state
    }
    body = {**state, **changes, "kind": component.kind, "published": component.public}
    if saved and component.drawn_on is not None:
        body["source"] = {**body["source"], "version": component.drawn_on}
    if body.get("view") == component.kind:
        del body["view"]
    return _Draft(body, saved, copied=True)


def _changes(component: ComponentRevision, item: Mapping[str, Any]) -> dict[str, Any]:
    """The title, text and view of `item` that differ from those of `component`, each within what
    a revision takes and compared as it would be stored. A mapped component can have longer words,
    which stay as they are. Where `item` has a `note`, the text is that of the component with the
    note after it. Only the words that `item` states are checked (`written_text`), and the text the
    component has stands as it is stored."""
    own = {"title": "", "text": "", "view": component.kind, **component.editing_state}
    stated = {
        name: item[name]
        for name in ("title", "text", "view")
        if name in item and item[name] != own[name]
    }
    changes = {
        name: value
        for name, value in checked_body(stated, "ComponentPatch").items()
        if value != own[name]
    }
    if "note" in item:
        note = written_text({"note": item["note"]})["note"]
        text = "\n\n".join(part for part in (own["text"], note) if part)
        if not validator("ComponentText").is_valid(text):
            raise ProblemError(
                "request_invalid",
                detail="The component's text and the note are too long together.",
                pointer="/note",
            )
        changes["text"] = text
    return changes


def _made(
    *,
    runtime: DatasetsRuntime,
    caller: V2Caller,
    body: dict[str, Any],
    key: str,
    saved: bool,
    copied: bool,
) -> NewItem:
    """The page item for a component that is made from `body` along with the page. With `saved`,
    the item stays at the revision and version the component is made at."""
    component_id = mint_v2_component_id()
    create = component_edit(
        runtime=runtime, caller=caller, body=body, key=key, copied=copied
    ).model_copy(update={"component_id": component_id})
    if not saved:
        return NewItem(PageItem(id=component_id), create)
    member = _saved(
        component_id=component_id,
        revision=1,
        state=create.editing_state,
        drawn_on=create.drawn_on,
        originals={},
    )
    return replace(member, create=create)


def _saved(
    *,
    component_id: str,
    revision: int,
    state: Mapping[str, Any],
    drawn_on: str | None,
    originals: Mapping[Frame, str],
) -> NewItem:
    """The page item that stays at `revision` of a component and at the version it draws there.
    Where the component still draws its original frame, whose version `originals` has, the item
    saves that frame."""
    if drawn_on is None:
        return NewItem(PageItem(id=component_id, revision=revision))
    original = original_frame(state)
    dataset, version = (
        original
        if original is not None and originals[original] == drawn_on
        else (state["source"]["dataset"], drawn_on)
    )
    item = PageItem(
        id=component_id, revision=revision, frame_spec_id=dataset, frame_content_version=version
    )
    return NewItem(item, version=drawn_on)


def saved_items(tx: Transaction, page: ComponentRevision) -> tuple[PageItem, ...]:
    return tuple(
        PageItem(
            id=item.item_id,
            revision=item.item_revision,
            frame_spec_id=item.frame_spec_id,
            frame_content_version=item.frame_content_version,
        )
        for item in page_items(tx, page.id, page.revision)
    )


def _with_readers(tx: Transaction, items: Collection[PageItem]) -> set[tuple[str, int | None]]:
    """Those of `items` that readers of a page can see, or could until they were withdrawn. A
    withdrawal leaves an item its place."""
    found = component_revisions(tx, [(item.id, item.revision) for item in items])
    return {
        ref for ref, member in found.items() if member.public or member.withdrawn_at is not None
    }


def edited_items(
    tx: Transaction,
    caller: V2Caller,
    page: ComponentRevision,
    refs: tuple[PageItem, ...],
    requested: list[str],
    *,
    published: bool,
) -> tuple[PageItem, ...]:
    """The items `requested` of `page`, which has `refs` and is `published` with them. Distinct
    drawings of the same card keep their saved order, and an item the page has already shown its
    readers keeps its place."""
    saved: dict[str, deque[PageItem]] = defaultdict(deque)
    for item in refs:
        saved[item.id].append(item)
    counts = Counter(requested)
    shown = set(saved) if page.public else set()
    added = counts.keys() - saved.keys()
    for item_id in visible_members(tx, caller, added, page_id=page.id):
        saved[item_id].append(PageItem(id=item_id))
    for item_id, count in counts.items():
        drawings = saved[item_id]
        if len(drawings) != count and len(set(drawings)) > 1:
            raise ProblemError(
                "request_invalid",
                detail="Keep all occurrences of a card with different saved drawings or remove them all.",
                pointer="/items",
            )
    unshown = [item for item_id in counts.keys() - shown for item in saved[item_id]]
    with_readers = _with_readers(tx, unshown) if published else set()
    result: list[PageItem] = []
    problems: dict[int, ProblemError] = {}
    for place, item_id in enumerate(requested):
        drawings = saved[item_id]
        if item_id == page.id:
            problems[place] = ProblemError(
                "request_invalid", detail="A page cannot contain itself."
            )
        elif not drawings:
            problems[place] = _item_missing()
        else:
            item = drawings.popleft() if len(drawings) > 1 else drawings[0]
            if published and item_id not in shown and (item.id, item.revision) not in with_readers:
                problems[place] = _item_unpublished()
            result.append(item)
    if problems:
        raise items_refused(problems)
    return tuple(result)


def fixed_items(
    *,
    runtime: DatasetsRuntime,
    presentation: DatasetStore,
    caller: V2Caller,
    refs: tuple[PageItem, ...],
    key: str,
) -> tuple[tuple[PageItem, ...], list[Edit], tuple[str, ...]]:
    """Pin the page's unpinned items that the caller owns. Returns the items with those pinned, the
    edits that fix the live ones on the version they draw, and those versions, which the page must
    keep. An item whose source already has its version does not need an edit, and is kept as a saved
    drawing is."""
    with presentation.transaction() as tx:
        live = [(item.id, item.revision) for item in refs if item.revision is None]
        originals = {each.id: each for each in component_revisions(tx, live).values()}
        closed = closed_with_card(tx, list(originals.values()))
    versions = original_versions(runtime, [each.editing_state for each in originals.values()])
    edits: list[Edit] = []
    frozen: dict[str, PageItem] = {}
    kept: set[str] = set()
    for item in refs:
        existing = originals.get(item.id)
        if (
            item.revision is not None
            or existing is None
            or existing.withdrawn_at
            or (existing.id, existing.revision) in closed
            or not owns(caller, existing)
        ):
            continue
        if item.id in frozen:
            continue
        state: dict[str, Any] = {
            **existing.editing_state,
            "kind": existing.kind,
            "listed": existing.listed,
        }
        revision = existing.revision
        if fix_source(state, existing, originals=versions):
            edits.append(
                component_edit(
                    runtime=runtime,
                    caller=caller,
                    body=state,
                    key=request_key([key, item.id]),
                    current=existing,
                )
            )
            revision += 1
            if existing.drawn_on is not None:
                kept.add(existing.drawn_on)
        source = state.get("source") or {}
        dataset = state.get("legacy_frame_spec_id") or source.get("dataset")
        version = state.get("legacy_frame_content_version") or existing.drawn_on
        frozen[item.id] = PageItem(
            id=item.id,
            revision=revision,
            frame_spec_id=dataset if dataset is not None and version is not None else None,
            frame_content_version=version if dataset is not None and version is not None else None,
        )
    return (
        tuple(frozen.get(item.id, item) if item.revision is None else item for item in refs),
        edits,
        tuple(sorted(kept)),
    )
