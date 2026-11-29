"""Whether a stored recipe can be computed again, from its body alone.

`replay_verdict` reads a recipe body and answers one `Verdict`, the first rule that matches:

1. the body is no recipe the runner reads: no object, `roots` no list of root records naming a
   dataset version, a `tree` whose nodes are neither a root index inside `roots` nor an op-spec
   over inputs, or a `FROZEN_MARK` that is no string: `Frozen(body_unreadable)`;
2. a root states a rendering the runner does not read (`root_options.record_rendering`), such as
   a pivot: `Frozen(root_not_read)`;
3. a root is marked `RENDERING_SHARED`, so its options may be another request's:
   `Frozen(rendering_shared)`;
4. the owner accepted the row as never replaying (`FROZEN_MARK`): `Frozen(accepted)`, holding
   the reason `maintenance normalise-recipes` left it;
5. the body states `RECIPE_FORM`: `Replayable`, with the dataset root each root record names;
6. otherwise `Settleable`: a version 1 row `normalise-recipes` may still bring to the form.

The function is total: any JSON value answers a verdict and raises nothing. The analysis runner
expands a derived root in a run that stores its answer only from a `Replayable` verdict's roots
(`analysis._recipe_roots`), and `normalise-recipes` counts the rows it leaves by verdict.
`recorded_roots` is rules 1 and 2 alone, which a run storing nothing reads a recipe through.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, cast

from pydantic import ValidationError

from datasets_api.recipe_store import FROZEN_MARK, RECIPE_FORM, RENDERING_SHARED
from datasets_api.root_options import DatasetRoot, record_rendering

_ANCHOR_ROOTS = "anchor_roots"


class FrozenReason(StrEnum):
    """Why a stored recipe is never computed again (`Frozen`)."""

    BODY_UNREADABLE = "body_unreadable"
    ROOT_NOT_READ = "root_not_read"
    RENDERING_SHARED = "rendering_shared"
    ACCEPTED = "accepted"


@dataclass(frozen=True)
class Replayable:
    """A recipe in the canonical form whose every root the runner reads: `roots`, the dataset
    root each root record names, in the order of the body's `roots`."""

    roots: tuple[DatasetRoot, ...]


@dataclass(frozen=True)
class Settleable:
    """A recipe outside the canonical form that `normalise-recipes` may still bring to it."""


@dataclass(frozen=True)
class Frozen:
    """A recipe the runner never computes again, for `reason`. `accepted` is the reason the
    owner's mark holds (`FROZEN_MARK`), `None` for any other reason."""

    reason: FrozenReason
    accepted: str | None = None


type Verdict = Replayable | Settleable | Frozen


def recorded_roots(body: object) -> tuple[DatasetRoot, ...] | Frozen:
    """The dataset root each root record of the recipe `body` names, in the order of its
    `roots`, or `Frozen` by the module's rules 1 and 2 when the runner cannot read them."""
    if not isinstance(body, Mapping):
        return Frozen(FrozenReason.BODY_UNREADABLE)
    recipe = cast("Mapping[str, Any]", body)
    records = recipe.get("roots")
    if not isinstance(records, list) or not _reads_tree(recipe.get("tree"), len(records)):
        return Frozen(FrozenReason.BODY_UNREADABLE)
    if FROZEN_MARK in recipe and not isinstance(recipe[FROZEN_MARK], str):
        return Frozen(FrozenReason.BODY_UNREADABLE)
    pairs: list[DatasetRoot] = []
    for record in cast("list[object]", records):
        dataset = record.get("dataset") if isinstance(record, Mapping) else None
        if not isinstance(dataset, Mapping):
            return Frozen(FrozenReason.BODY_UNREADABLE)
        dataset = cast("Mapping[str, Any]", dataset)
        try:
            pairs.append(
                DatasetRoot.model_validate(
                    {key: dataset.get(key) for key in ("spec_id", "content_version")}
                )
            )
        except ValidationError:
            return Frozen(FrozenReason.BODY_UNREADABLE)
    roots: list[DatasetRoot] = []
    for pair, record in zip(pairs, records, strict=True):
        rendering = record_rendering(record)
        if rendering is None:
            return Frozen(FrozenReason.ROOT_NOT_READ)
        roots.append(pair.model_copy(update={"rendering": rendering}))
    return tuple(roots)


def replay_verdict(body: object) -> Verdict:
    """The verdict of the stored recipe `body`, by the first of the module's rules that
    matches."""
    roots = recorded_roots(body)
    if isinstance(roots, Frozen):
        return roots
    # `recorded_roots` read `body` as a recipe whose every root record is a mapping.
    recipe = cast("Mapping[str, Any]", body)
    if any(record.get(RENDERING_SHARED) is True for record in recipe["roots"]):
        return Frozen(FrozenReason.RENDERING_SHARED)
    if (mark := recipe.get(FROZEN_MARK)) is not None:
        return Frozen(FrozenReason.ACCEPTED, accepted=mark)
    if recipe.get("schema_version") == RECIPE_FORM:
        return Replayable(roots)
    return Settleable()


def _reads_tree(node: object, count: int) -> bool:
    """Whether `node` is a tree the runner walks over `count` roots: a root `{"root": i}` with
    `i` an index inside them, or an op-spec node, its `op_spec` naming a `verb` and its
    `parameters` and each of its `inputs` and any `anchor_roots` such a tree."""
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
