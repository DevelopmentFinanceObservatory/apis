"""Whether a stored recipe can be computed again, from its body alone.

The first rule that matches decides: 1 the body is no recipe the runner reads, 2 a root states a
rendering it does not read, or a scope at `RECIPE_FORM`, 3 a root is `RENDERING_SHARED`, 4 the owner
marked it frozen, 5 it is at `RECIPE_FORM` and `Replayable`, 6 else `Settleable`. A body with a
scoped root is never `Replayable`. The function is total: any JSON value gets a verdict.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, cast, final

from pydantic import ValidationError

from dfo_analysis_engine.run.evaluate import op_specs_parse
from dfo_apis.datasets.analysis.recipes.forms import (
    FROZEN_MARK,
    PINNED_FILE,
    RECIPE_FORM,
    RENDERING_SHARED,
    states_scope,
)
from dfo_apis.datasets.analysis.recipes.root_options import DatasetRoot, record_rendering

_ANCHOR_ROOTS = "anchor_roots"


class FrozenReason(StrEnum):
    """Why a stored recipe is never computed again (`Frozen`)."""

    BODY_UNREADABLE = "body_unreadable"
    ROOT_NOT_READ = "root_not_read"
    RENDERING_SHARED = "rendering_shared"
    ACCEPTED = "accepted"


@final
@dataclass(frozen=True)
class Replayable:
    roots: tuple[DatasetRoot, ...]


@final
@dataclass(frozen=True)
class Settleable:
    """`scoped` is the first root stating a scope, which no run reads until the sweep clears it."""

    scoped: int | None = None


@final
@dataclass(frozen=True)
class Frozen:
    """`accepted` is the reason in the owner's mark. `root` is set for `root_not_read` and
    `rendering_shared` only.
    """

    reason: FrozenReason
    accepted: str | None = None
    root: int | None = None


type Verdict = Replayable | Settleable | Frozen


def recorded_roots(
    body: object, *, pinned: bool = False
) -> tuple[DatasetRoot, ...] | Settleable | Frozen:
    """The dataset roots a run storing nothing reads the recipe through, else its verdict.

    With `pinned`, as archived replay reads, each root pins the file its record names, and one with
    no pinnable digest makes the body `Frozen(body_unreadable)`.
    """
    verdict = replay_verdict(body)
    if isinstance(verdict, Frozen) and verdict.reason in _UNREAD:
        return verdict
    if not isinstance(verdict, Replayable):
        recipe = cast("Mapping[str, Any]", body)
        if any(states_scope(record) for record in recipe["roots"]):
            return verdict
    if isinstance(verdict, Replayable) and not pinned:
        return verdict.roots
    return _read_roots(body, pinned=pinned)


_UNREAD = frozenset({FrozenReason.BODY_UNREADABLE, FrozenReason.ROOT_NOT_READ})


def replay_verdict(body: object) -> Verdict:
    roots = _read_roots(body)
    if isinstance(roots, Frozen):
        return roots
    recipe = cast("Mapping[str, Any]", body)
    records = cast("list[Mapping[str, Any]]", recipe["roots"])
    form = recipe.get("schema_version") == RECIPE_FORM
    if form and (scoped := _first(records, states_scope)) is not None:
        return Frozen(FrozenReason.ROOT_NOT_READ, root=scoped)
    if (shared := _first(records, lambda record: record.get(RENDERING_SHARED) is True)) is not None:
        return Frozen(FrozenReason.RENDERING_SHARED, root=shared)
    if (mark := recipe.get(FROZEN_MARK)) is not None:
        return Frozen(FrozenReason.ACCEPTED, accepted=mark)
    if form:
        return Replayable(roots)
    return Settleable(scoped=_first(records, states_scope))


def _read_roots(body: object, *, pinned: bool = False) -> tuple[DatasetRoot, ...] | Frozen:
    """Rule 1, or rule 2 for an unread rendering, gives `Frozen`."""
    if not walks_tree(body):
        return Frozen(FrozenReason.BODY_UNREADABLE)
    recipe = cast("Mapping[str, Any]", body)
    records = cast("list[object]", recipe["roots"])
    if not op_specs_parse(recipe["tree"]):
        return Frozen(FrozenReason.BODY_UNREADABLE)
    if FROZEN_MARK in recipe and not isinstance(recipe[FROZEN_MARK], str):
        return Frozen(FrozenReason.BODY_UNREADABLE)
    pairs: list[DatasetRoot] = []
    for record in records:
        dataset = record.get("dataset") if isinstance(record, Mapping) else None
        if not isinstance(dataset, Mapping):
            return Frozen(FrozenReason.BODY_UNREADABLE)
        dataset = cast("Mapping[str, Any]", dataset)
        pair = {key: dataset.get(key) for key in ("spec_id", "content_version")}
        if pinned and (file := cast("Mapping[str, Any]", record).get(PINNED_FILE)) is not None:
            pair[PINNED_FILE] = file
        try:
            pairs.append(DatasetRoot.model_validate(pair))
        except ValidationError:
            return Frozen(FrozenReason.BODY_UNREADABLE)
    roots: list[DatasetRoot] = []
    for index, (pair, record) in enumerate(zip(pairs, records, strict=True)):
        rendering = record_rendering(record)
        if rendering is None:
            return Frozen(FrozenReason.ROOT_NOT_READ, root=index)
        roots.append(pair.model_copy(update={"rendering": rendering}))
    return tuple(roots)


def walks_tree(body: object) -> bool:
    if not isinstance(body, Mapping):
        return False
    recipe = cast("Mapping[str, Any]", body)
    records = recipe.get("roots")
    return isinstance(records, list) and _reads_tree(recipe.get("tree"), len(records))


def _first(
    records: list[Mapping[str, Any]], holds: Callable[[Mapping[str, Any]], bool]
) -> int | None:
    return next((index for index, record in enumerate(records) if holds(record)), None)


def _reads_tree(node: object, count: int) -> bool:
    if not isinstance(node, Mapping):
        return False
    node = cast("Mapping[str, Any]", node)
    if "root" in node:
        index = node["root"]
        return type(index) is int and 0 <= index < count
    op_spec, inputs = node.get("op_spec"), node.get("inputs")
    if not (
        isinstance(op_spec, Mapping)
        and "verb" in op_spec
        and isinstance(op_spec.get("parameters"), Mapping)
        and isinstance(inputs, Mapping)
    ):
        return False
    anchors = node.get(_ANCHOR_ROOTS) or []
    if not isinstance(anchors, list):
        return False
    return all(_reads_tree(child, count) for child in (*inputs.values(), *anchors))
