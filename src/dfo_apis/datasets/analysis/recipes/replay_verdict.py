"""Whether a stored recipe can be computed again, from its body alone.

`replay_verdict` reads a recipe body and answers one `Verdict`, the first rule that matches:

1. the body is no recipe the runner reads: no object, `roots` no list of root records naming a
   dataset version, a `tree` whose nodes are neither a root index inside `roots` nor an op-spec
   over inputs, a `tree` with an op-spec the engine does not parse
   (`dfo_analysis_engine.run.evaluate.op_specs_parse`), which every run refuses `op_spec_invalid`,
   or a `FROZEN_MARK` that is no string: `Frozen(body_unreadable)`.
2. a root states a rendering the runner does not read (`root_options.record_rendering`), such as
   a pivot, or states a scope in a body at `RECIPE_FORM`, which has none, so nothing clears
   it: `Frozen(root_not_read)`.
3. a root is marked `RENDERING_SHARED`, so its options may be another request's:
   `Frozen(rendering_shared)`;
4. the owner accepted the row as never replaying (`FROZEN_MARK`): `Frozen(accepted)`, with
   the reason `maintenance normalise-recipes` left it.
5. the body states `RECIPE_FORM`: `Replayable`, with the dataset root each root record names;
6. otherwise `Settleable`: a version 1 row `normalise-recipes` may still bring to the form.

A root's scope (`recipe_store.states_scope`) is read only once `normalise-recipes` proves it a
fixed point of the root's `dataset.spec_id` and clears it, writing the row at `RECIPE_FORM`. So
a body with a scoped root is never `Replayable`, and `recorded_roots` reads none either.

The function is total: any JSON value answers a verdict and raises nothing. The analysis runner
expands a derived root in a run that stores its answer from a `Replayable` verdict's roots, and
from a `Settleable` one's only with `AnalysisBounds.refuse_unmigrated_recipes` off, as
`recorded_roots` reads it (`analysis._recipe_roots`); `normalise-recipes` counts the rows it
leaves by verdict.
`recorded_roots` gives the roots a run storing nothing reads a recipe through: those of any
recipe whose roots rules 1 and 2 read and none of which states a scope.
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
    """A recipe in the canonical form whose every root the runner reads: `roots`, the dataset
    root each root record names, in the order of the body's `roots`."""

    roots: tuple[DatasetRoot, ...]


@final
@dataclass(frozen=True)
class Settleable:
    """A recipe outside the canonical form that `normalise-recipes` may still bring to it.
    `scoped` is the index in the body's `roots` of the first root record stating a scope, which
    no run reads until the sweep proves and clears it, `None` when none states one."""

    scoped: int | None = None


@final
@dataclass(frozen=True)
class Frozen:
    """A recipe the runner never computes again, for `reason`. `accepted` is the reason recorded in the
    owner's mark (`FROZEN_MARK`), `None` for any other reason. `root` is the index in the
    body's `roots` of the root record a `root_not_read` or `rendering_shared` verdict names,
    the first such record, `None` for any other reason."""

    reason: FrozenReason
    accepted: str | None = None
    root: int | None = None


type Verdict = Replayable | Settleable | Frozen


def recorded_roots(
    body: object, *, pinned: bool = False
) -> tuple[DatasetRoot, ...] | Settleable | Frozen:
    """The dataset roots a run storing nothing reads the recipe `body` through, in the order of
    its `roots`: a `Replayable` verdict's, or those of any other recipe whose roots the
    runner reads (rules 1 and 2) when none states a scope. Otherwise the body's verdict, which
    names why no run reads them: a scoped root's row answers as its verdict does, `Settleable`
    until `normalise-recipes` proves its scope and clears it.

    With `pinned`, as archived replay reads a recipe, each root pins the file its record names
    (`recipe_store.PINNED_FILE`), so two records of one version and rendering that read two
    files are two roots. A record naming a file by no digest a root pins
    (`root_options.ARTIFACT_DIGEST_PATTERN`) then makes the body `Frozen(body_unreadable)`."""
    verdict = replay_verdict(body)
    if isinstance(verdict, Frozen) and verdict.reason in _UNREAD:
        return verdict
    if not isinstance(verdict, Replayable):
        # Rules 1 and 2 read `body` as a recipe whose every root record is a mapping it reads.
        recipe = cast("Mapping[str, Any]", body)
        if any(states_scope(record) for record in recipe["roots"]):
            return verdict
    if isinstance(verdict, Replayable) and not pinned:
        return verdict.roots
    return _read_roots(body, pinned=pinned)


# The reasons rules 1 and 2 give, which do not leave any root a run reads.
_UNREAD = frozenset({FrozenReason.BODY_UNREADABLE, FrozenReason.ROOT_NOT_READ})


def replay_verdict(body: object) -> Verdict:
    """The verdict of the stored recipe `body`, by the first of the module's rules that
    matches."""
    roots = _read_roots(body)
    if isinstance(roots, Frozen):
        return roots
    # `_read_roots` read `body` as a recipe whose every root record is a mapping.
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
    """The dataset root each root record of the recipe `body` names, in the order of its
    `roots`, or `Frozen` by the module's rule 1, or by rule 2 for a root whose rendering the
    runner does not read. With `pinned`, each root pins the file its record names
    (`recorded_roots`)."""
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
    """Whether the recipe `body` has a `roots` list and a `tree` the runner walks over them
    (`_reads_tree`), the first test of rule 1."""
    if not isinstance(body, Mapping):
        return False
    recipe = cast("Mapping[str, Any]", body)
    records = recipe.get("roots")
    return isinstance(records, list) and _reads_tree(recipe.get("tree"), len(records))


def _first(
    records: list[Mapping[str, Any]], holds: Callable[[Mapping[str, Any]], bool]
) -> int | None:
    """The index of the first of `records` that `holds`, or `None`."""
    return next((index for index, record in enumerate(records) if holds(record)), None)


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
