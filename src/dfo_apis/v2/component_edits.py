"""Build the edit that stores the body of a component: its checks, the version it draws and the
versions it keeps.

`checked_body` checks a request against the contract's schema. `component_edit` makes the edit of
one body, new or revised, and draws a new source or selection first, so that no write stores one a
read would refuse. For a stored component, `merged_state` gives the state its patch leaves and
`revision_edit` makes the edit. The routes (`component_writes`) and the items of a page
(`page_items`) both build their edits here.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Collection, Iterable, Mapping
from typing import Any

from dfo_apis.contract import validator
from dfo_apis.presentation.components.mapped_card import draws_saved_card
from dfo_apis.presentation.components.write import (
    Edit,
    PageItem,
    has_account,
    keeps_drawing,
    page_layout,
)
from dfo_apis.presentation.store.v2_component_reads import (
    ROWS_KINDS,
    ComponentRevision,
    mapped_page_versions,
)
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.pinned_map import pinned_version_under, pinned_versions_under
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_apis.v2.callers import V2Caller
from dfo_apis.v2.component_access import actor_key, component_owner, owner_model
from dfo_apis.v2.component_render import stored_payload
from dfo_apis.v2.frame_rows import served_rows
from dfo_apis.v2.known import dataset_unknown, moved_to
from dfo_apis.v2.limits.ledger import component_count_keys
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.runtime import DatasetsRuntime
from dfo_apis.v2.versions import available_version


def checked_body(payload: object, schema: str) -> dict[str, Any]:
    if error := next(iter(validator(schema).iter_errors(payload)), None):
        # The members a refused choice of schemas breaks are errors of its own.
        at = max([error, *(error.context or ())], key=lambda each: len(each.absolute_path))
        path = "/".join(str(key).replace("~", "~0").replace("/", "~1") for key in at.absolute_path)
        raise ProblemError(
            "request_invalid",
            detail="The component request does not match the contract.",
            pointer=f"/{path}" if path else "",
        ) from error
    assert isinstance(payload, dict)
    return written_text(payload)


_IGNORABLE = (
    "\u00ad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180b-\u180f\u200b-\u200f\u202a-\u202e\u2060-\u206f"
    "\u3164\ufe00-\ufe0f\ufeff\uffa0\ufff0-\ufff8\U0001bca0-\U0001bca3\U0001d173-\U0001d17a"
    "\U000e0000-\U000e0fff"
)
"""The characters that a page shows nothing for: Unicode's Default_Ignorable_Code_Point. They can
hold text that a person does not see."""

_SELECTORS = "\u180b-\u180d\u180f\ufe00-\ufe0f"
_JOINING = f"\u034f\u115f\u1160\u180e\u200c\u200d{_SELECTORS}"
_WRITTEN_WITH = f"\u061c\u200e\u200f{_JOINING}"
"""Those of `_IGNORABLE` that scripts and emoji are written with: the plain marks of direction, and
as `_JOINING` the joiners, the combining grapheme joiner, the fillers of Hangul letters, the
Mongolian vowel separator and the variation selectors."""

_DROPPED = re.compile("[\u00ad\u200b\u202a-\u202e\u2066-\u206f\ufeff]")
"""The soft hyphen, the zero-width space and the byte order mark, the embeddings, overrides and
isolates of text direction, and the format characters that Unicode deprecates (U+206A to U+206F). A
text reads the same without them, and an override shows it in another order than it has."""

_FLAG = re.compile("\U0001f3f4[\U000e0030-\U000e0039\U000e0061-\U000e007a]{3,6}\U000e007f")
"""The emoji flag of a part of a country, such as Scotland: a black flag, then the letters and digits
of its code as tags, which end in a cancel tag."""

_UNSEEN = re.compile(
    f"(?![{_WRITTEN_WITH}])[{_IGNORABLE}]|[{_SELECTORS}]{{2}}|[{_JOINING}]{{3}}|[{_WRITTEN_WITH}]{{5}}"
)
"""A character of `_IGNORABLE` that no text is written with, two selectors in a row, three of
`_JOINING`, or five of `_WRITTEN_WITH`. An emoji can have two of `_JOINING`, a selector and a joiner,
and marks of direction after them."""

_VISIBLE = re.compile(rf"[^\s{_IGNORABLE}]")

_REFUSED_CATEGORIES = frozenset({"Cc", "Cs", "Zl", "Zp"})
"""Control characters, lone surrogates, and the line and paragraph separators, which a browser and
a file do not break a line at alike."""


def written_text(body: Mapping[str, Any]) -> dict[str, Any]:
    """`body` with its title, text and note as they are stored, without the characters of
    `_DROPPED`.

    Raises:
        ProblemError: `request_invalid` for a character of `_REFUSED_CATEGORIES`, for one that
            `_UNSEEN` finds outside a `_FLAG`, and for a title, text or note with no `_VISIBLE`
            character. An empty text states that there is none.
    """
    written = dict(body)
    for key in ("title", "text", "note"):
        value = body.get(key)
        if not isinstance(value, str):
            continue
        text = _DROPPED.sub("", value)
        multiline = "" if key == "title" else "\t\r\n"
        found = _UNSEEN.search(_FLAG.sub(" ", text))
        refused = next(
            (
                char
                for char in text
                if char not in multiline and unicodedata.category(char) in _REFUSED_CATEGORIES
            ),
            None if found is None else found[0][-1],
        )
        if refused is not None:
            raise ProblemError(
                "request_invalid",
                detail=f"The character U+{ord(refused):04X} cannot stand here. Take it out.",
                pointer=f"/{key}",
            )
        if value and not _VISIBLE.search(text):
            raise ProblemError(
                "request_invalid",
                detail=f"The {key} has no character that a page shows.",
                pointer=f"/{key}",
            )
        written[key] = text
    return written


def _by_value(value: object) -> object:
    """JSON numbers of one value in one form. An integral float becomes the integer it equals,
    so `10.0` and `1e1` match `10`. Every other value stays exact."""
    match value:
        case float() if value.is_integer():
            return int(value)
        case dict():
            return {key: _by_value(member) for key, member in value.items()}
        case list():
            return [_by_value(member) for member in value]
    return value


def request_key(value: object) -> str:
    return hashlib.sha256(
        json.dumps(_by_value(value), sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def check_kind(body: Mapping[str, Any]) -> None:
    """Refuse a member that components of the kind of `body` do not have."""
    kind = body["kind"]
    if (kind in {"note", "page"} and "source" in body) or (kind != "page" and "items" in body):
        raise ProblemError(
            "request_invalid", detail="The source or items do not belong to this component kind."
        )
    if "select" in body and kind not in ROWS_KINDS:
        raise ProblemError(
            "request_invalid", detail="Only charts and tables take a selection.", pointer="/select"
        )
    if "view" in body and kind not in {"line", "bar"}:
        raise ProblemError(
            "request_invalid", detail="Only a line or bar component takes a view.", pointer="/view"
        )


def _tie_layout(body: dict[str, Any], items: tuple[PageItem, ...]) -> None:
    """Store the layout of `body` beside the ids of the items it lays out (`page_layout`).

    A layout a request sends is the contract's list, one entry per item. One carried over from
    the revision before is in the stored form, and is dropped when `items` names other cards or
    another order. A read serves a layout only while its ids are those of the page, so a writer
    that does not know the member cannot put a size on the wrong card.

    Raises:
        ProblemError: `request_invalid` for a layout on another kind than a page, or with
            another number of entries than `items`.
    """
    if (layout := body.get("layout")) is None:
        return
    if body["kind"] != "page":
        raise ProblemError("request_invalid", detail="Only a page has a layout.", pointer="/layout")
    ids = [item.id for item in items]
    if isinstance(layout, list):
        if len(layout) != len(ids):
            raise ProblemError(
                "request_invalid",
                detail="Give the layout one entry per page item.",
                pointer="/layout",
            )
        body["layout"] = page_layout(ids, layout)
    elif layout["items"] != ids:
        del body["layout"]


def _check_selection(
    runtime: DatasetsRuntime,
    version: v2_versions.Version,
    *,
    kind: str,
    state: dict[str, Any],
) -> None:
    """Refuse, before the write stores it, a selection that the component's read would refuse
    on `version`: one that draws no value, or whose rows, projected and bounded as the read
    sends them (`frame_rows.served_rows`), pass the row or byte bound.

    Raises:
        ProblemError: `binding_invalid` for a selection that draws no value,
            `select_limit_exceeded` for one past the bound, and the label read's
            `service_unavailable` when the graph read fails.
    """
    rows = stored_payload(runtime, version, kind=kind, state=state)["rows"]
    if not rows:
        raise ProblemError(
            "binding_invalid", detail="The component selection draws no values.", pointer="/select"
        )
    served_rows(runtime, rows, version=version)


def _source(
    runtime: DatasetsRuntime, body: dict[str, Any], *, copied: bool
) -> tuple[str | None, str | None, str | None]:
    """The dataset, fixed version and drawn version of `body`'s source, which is stored in `body`
    under the id its dataset moved to. A source that names no version follows its dataset, and
    one that `body` has `copied` from a stored component goes on following it.

    Raises:
        ProblemError: `dataset_not_carried_over` for a new source that follows a dataset the
            importer set aside, `dataset_unknown` for one with no version to draw, and the
            refusals of `available_version` and `_check_selection`.
    """
    source = body.get("source")
    if source is None:
        return None, None, None
    dataset, fixed = source["dataset"], source.get("version")
    with runtime.store.transaction() as tx:
        new_id = moved_to(tx, dataset, stored=copied or fixed is not None)
        if fixed is not None:
            known = v2_versions.get_version(tx, fixed)
            if known is None or known.dataset_id != dataset:
                pinned = pinned_version_under(tx, dataset, fixed)
                if pinned is not None:
                    dataset, fixed = pinned.dataset_id, pinned.new_version
                elif new_id is not None:
                    dataset = new_id
            drawn = fixed
        else:
            if new_id is not None:
                dataset = new_id
            head = v2_versions.get_head(tx, dataset)
            if head is None or head.dataset.latest_version is None:
                raise dataset_unknown(dataset)
            drawn = head.dataset.latest_version
        version = available_version(tx, dataset_id=dataset, version_id=drawn)
    body["source"] = {"dataset": dataset} | ({"version": fixed} if fixed is not None else {})
    if body["kind"] in ROWS_KINDS:
        _check_selection(runtime, version, kind=body["kind"], state=body)
    return dataset, fixed, version.version_id


def component_edit(
    *,
    runtime: DatasetsRuntime,
    caller: V2Caller,
    body: dict[str, Any],
    key: str,
    current: ComponentRevision | None = None,
    items: tuple[PageItem, ...] = (),
    items_changed: bool = False,
    preserve_legacy_hold: bool = False,
    copied: bool = False,
) -> Edit:
    """The write that makes a component from `body`, or that revises `current`. `copied` says that
    `body`'s source is that of a stored component (`_source`)."""
    identity = (current.owner_kind, current.owner) if current else component_owner(caller)
    owner = owner_model(identity)
    kind = body["kind"]
    check_kind(body)
    _tie_layout(body, items)
    published = body.get("published", True)
    listed = body.pop("listed", False)
    if listed and not published:
        raise ProblemError(
            "request_invalid", detail="A listed component must be published.", pointer="/listed"
        )
    if not caller.token and not published:
        raise ProblemError(
            "request_invalid", detail="A component without an owner must be published."
        )
    fallback = None
    saved: tuple[str, ...] = ()
    source = body.get("source") or {}
    prior = (current.editing_state.get("source") or {}) if current is not None else {}
    # The retention check applies to a published result and to a change of source, selection or
    # page items. An unpublish that keeps them stores no new drawing, whatever its version's
    # state.
    checked = (
        current is None
        or published
        or items_changed
        or source != prior
        or body.get("select") != current.editing_state.get("select")
    )
    if current is not None and (
        source == prior
        or (
            source.get("dataset") == prior.get("dataset")
            and source.get("version") == current.drawn_on
        )
    ):
        dataset, fixed, drawn = source.get("dataset"), source.get("version"), current.drawn_on
        saved = (drawn,) if drawn is not None else ()
        selection_changed = body.get("select") != current.editing_state.get("select")
        if fixed is None and not selection_changed:
            fallback = current.fallback
        # Only a new selection changes the rows the read sends. A title or text edit projects
        # nothing. A fix makes the figure of a key number permanent, so it is checked again.
        fixes_figure = kind == "key_number" and source != prior and not draws_saved_card(body)
        if (selection_changed or fixes_figure) and drawn is not None and dataset is not None:
            with runtime.store.transaction() as tx:
                version = available_version(tx, dataset_id=dataset, version_id=drawn)
            _check_selection(runtime, version, kind=kind, state=body)
    else:
        dataset, fixed, drawn = _source(runtime, body, copied=copied)
    cite_requested = kind == "citation" and current is None
    return Edit(
        actor_key=actor_key(caller),
        dedup_key=key,
        component_id=current.id if current else None,
        base_seq=current.state_seq if current else 0,
        expected_owner=owner if current else None,
        owner=owner,
        address_key=caller.key if owner is None and current is None else None,
        pin_key=None if has_account(owner) else caller.address_key or caller.key,
        editing_state=body,
        listed=listed,
        source_dataset=dataset,
        source_version=fixed,
        drawn_on=drawn,
        fallback=fallback,
        preserve_legacy_hold=preserve_legacy_hold,
        retention_checked=checked,
        versions=(drawn,) if drawn is not None and keeps_drawing(owner, body) else (),
        saved_versions=saved,
        cite=fixed if cite_requested else None,
        counts=component_count_keys(caller, cite=cite_requested),
        items=items,
    )


def merged_state(current: ComponentRevision, patch: dict[str, Any]) -> dict[str, Any]:
    if patch.get("kind", current.kind) != current.kind:
        raise ProblemError(
            "request_invalid", detail="A revision cannot change kind.", pointer="/kind"
        )
    state = {**current.editing_state, "kind": current.kind, "listed": current.listed}
    if current.kind == "page":
        # Only the immutable mapped revision may substitute the legacy slot archive.
        state = {key: value for key, value in state.items() if not key.startswith("legacy_")}
    for key, value in patch.items():
        if value is None:
            state.pop(key, None)
        elif key == "select":
            prior = state.get(key, {})
            state[key] = value if "intent" in value or "intent" in prior else {**prior, **value}
        else:
            state[key] = value
    if not state.get("published", True) and "listed" not in patch:
        state["listed"] = False
    prior_source = current.editing_state.get("source") or {}
    same_draw = current.drawn_on is not None and state.get("source") == {
        **prior_source,
        "version": current.drawn_on,
    }
    if state.get("select") != current.editing_state.get("select") or (
        state.get("source") != current.editing_state.get("source") and not same_draw
    ):
        state = {key: value for key, value in state.items() if not key.startswith("legacy_")}
    return state


type Frame = tuple[str, str]
"""A dataset and a version as a page item or a card mapped from v1 names them."""


def saved_versions(tx: Transaction, frames: Collection[Frame]) -> dict[Frame, str]:
    """The version that each of `frames` has now, in one read. It is the version in the frame unless
    the frame was mapped from v1. The frame itself stays stored, since it is what the item
    renders."""
    mapped = pinned_versions_under(tx, frames)
    return {frame: mapped[frame].new_version if frame in mapped else frame[1] for frame in frames}


def item_frame(item: PageItem) -> Frame | None:
    """The frame `item` saves, or `None` for an item that saves no drawing."""
    if item.frame_spec_id and item.frame_content_version:
        return item.frame_spec_id, item.frame_content_version
    return None


def original_frame(state: Mapping[str, Any]) -> Frame | None:
    """The v1 frame that a component of editing `state` was mapped with, if any."""
    dataset = state.get("legacy_frame_spec_id")
    version = state.get("legacy_frame_content_version")
    if isinstance(dataset, str) and isinstance(version, str):
        return dataset, version
    return None


def original_versions(
    runtime: DatasetsRuntime, states: Iterable[Mapping[str, Any]]
) -> dict[Frame, str]:
    """The versions of the original frames of the components of `states`, in one read."""
    frames = {frame for state in states if (frame := original_frame(state)) is not None}
    if not frames:
        return {}
    with runtime.store.transaction() as tx:
        return saved_versions(tx, frames)


def fix_source(
    state: dict[str, Any], current: ComponentRevision, *, originals: Mapping[Frame, str]
) -> bool:
    """Name in the source of `state` the version that `current` draws. Returns False where `state`
    has no source or its source already has a version. `originals` are the versions of the
    original frames (`original_versions`).

    Raises:
        ProblemError: `request_invalid` where `current` draws nothing or has another source.
    """
    source = state.get("source")
    if source is None or "version" in source:
        return False
    if current.drawn_on is None or source != current.editing_state.get("source"):
        raise ProblemError(
            "request_invalid",
            detail="Fix the component on the version it already draws.",
        )
    original = original_frame(state)
    if original is not None and originals[original] != current.drawn_on:
        # The live pass has advanced beyond the original imported frame.
        state["legacy_frame_spec_id"] = source["dataset"]
        state["legacy_frame_content_version"] = current.drawn_on
    state["source"] = {**source, "version": current.drawn_on}
    return True


def revision_edit(
    *,
    runtime: DatasetsRuntime,
    presentation: DatasetStore,
    caller: V2Caller,
    component: ComponentRevision,
    body: dict[str, Any],
    key: str,
    items: tuple[PageItem, ...] = (),
    items_changed: bool = False,
    fixed_versions: tuple[str, ...] = (),
    preserve_legacy_hold: bool = False,
) -> Edit:
    """The edit that stores `body`, and on a page `items`, as the next revision of `component`.
    `fixed_versions` are the versions the same batch fixes its items on."""
    edit = component_edit(
        runtime=runtime,
        caller=caller,
        body=body,
        key=key,
        current=component,
        items=items,
        items_changed=items_changed,
        preserve_legacy_hold=preserve_legacy_hold,
    )
    if component.kind != "page" or (edit.owner is None and not preserve_legacy_hold):
        return edit
    # Keep the mapped archive and the saved frames. Those of an unpublished guest page are only
    # recorded, for the move at sign-in.
    with presentation.transaction() as tx:
        archived = mapped_page_versions(tx, component.id)
    frames = {frame for item in items if (frame := item_frame(item)) is not None}
    with runtime.store.transaction() as tx:
        saved = archived.union(saved_versions(tx, frames).values())
        carried = v2_versions.saved_frames(tx, sorted(saved)).keepable
    kept = tuple(sorted(carried.union(fixed_versions)))
    # Keep archived references in the index. The reservation refuses a frozen item's drawing
    # that cannot be kept.
    return edit.model_copy(
        update={
            "versions": kept,
            "saved_versions": kept,
            "snapshot_versions": tuple(sorted(saved.union(fixed_versions))),
        }
    )
