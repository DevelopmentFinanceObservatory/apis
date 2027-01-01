from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, cast

import rfc8785
from dfo_frame_grammar.grammar import (
    ComposedUnit,
    FrameError,
    UnitCell,
    UnitRequest,
    unit_cell_from_json,
)

from dfo_analysis_engine.spec.recipe import (
    RECIPE_SCHEMA_VERSION,
    derived_nodes,
    left_out_coverage,
    normal_form,
    normal_form_hash,
    replay_key,
    root_identity,
)
from dfo_analysis_engine.spec.rolling import anchor_roots_of
from dfo_apis.datasets.analysis.recipes.root_options import (
    READ_OPTIONS,
    UNREADABLE_BODY,
    options_malformed,
    read_options,
    record_rendering,
    stated_options,
)


@dataclass(frozen=True)
class RecipeRecord:
    """`body` is the whole recipe as it was written."""

    spec_id: str
    content_version: str
    normal_form_hash: str
    replay_key: str
    body: Mapping[str, object]


_ANCHOR_ROOTS = "anchor_roots"


_PRIMARY_SLOT = "frame_ref"


def canonical_tree(tree: Mapping[str, Any]) -> Mapping[str, Any]:
    """`tree` with its anchor roots on the top node alone.

    The runner and `maintenance normalise-recipes` both use this, so they place anchors alike.

    Raises:
        AnalysisRefused: `op_spec_invalid`.
    """
    if "root" in tree:
        return tree
    anchors = anchor_roots_of(tree)
    canonical = _unanchored(tree)
    if anchors:
        canonical[_ANCHOR_ROOTS] = [dict(node) for node in anchors]
    return tree if canonical == tree else canonical


def _unanchored(node: Mapping[str, Any]) -> dict[str, Any]:
    unanchored = {key: value for key, value in node.items() if key != _ANCHOR_ROOTS}
    unanchored["inputs"] = {
        slot: child if "root" in child else _unanchored(child)
        for slot, child in node["inputs"].items()
    }
    return unanchored


def canonical_recipe(body: Mapping[str, Any]) -> Mapping[str, Any]:
    """The recipe `body` in the canonical form the v1 API stored, `body` itself when already so.
    Roots are numbered as the v1 API numbered them before evaluating, so a hoisted row equals
    what v1 stored for its request.

    Raises:
        AnalysisRefused: As `canonical_tree`.
    """
    tree = cast("Mapping[str, Any]", body["tree"])
    roots = cast("Sequence[Mapping[str, Any]]", body["roots"])
    canonical = canonical_tree(tree)
    if "root" in canonical:
        return body
    order: list[int] = []
    numbered = numbered_roots(canonical, order)
    if _ANCHOR_ROOTS in numbered:
        anchors = numbered[_ANCHOR_ROOTS]
        if not tree.get(_ANCHOR_ROOTS):
            # An empty `anchor_roots` states none, as an absent member does.
            anchors = sorted(anchors, key=lambda node: node["root"])
        numbered[_ANCHOR_ROOTS] = [
            {
                **({"frame": frame} if (frame := roots[order[node["root"]]].get("frame")) else {}),
                **node,
            }
            for node in anchors
        ]
    ordered = [roots[index] for index in order]
    if numbered == tree and ordered == list(roots):
        return body
    return {**body, "tree": numbered, "roots": ordered}


def numbered_roots(node: Mapping[str, Any], order: list[int]) -> dict[str, Any]:
    if "root" in node:
        if node["root"] not in order:
            order.append(node["root"])
        return {**node, "root": order.index(node["root"])}
    inputs = cast("Mapping[str, Mapping[str, Any]]", node["inputs"])
    slots = [_PRIMARY_SLOT, *sorted(slot for slot in inputs if slot != _PRIMARY_SLOT)]
    numbered = {
        **node,
        "inputs": {slot: numbered_roots(inputs[slot], order) for slot in slots if slot in inputs},
    }
    if _ANCHOR_ROOTS in node:
        numbered[_ANCHOR_ROOTS] = [numbered_roots(root, order) for root in node[_ANCHOR_ROOTS]]
    return numbered


ROOT_RECORD_MEMBERS = (
    "schema_version",
    "frame",
    "dataset",
    "options",
    "scope",
    "enrichment_stamp",
)
"""A stored root may have other members: `read_options` and `PINNED_FILE`, which locate the file it
read, and `stat_var_count` or `rendering_shared`, which locate nothing.
"""


PINNED_FILE = "artifact_digest"
"""The root record member naming the file a root read, which a data-mcp mint record copies.
The analysis runner writes none. Archived replay locates a
stored root carrying it by that digest (`recipe_replay._recorded_file`)."""


def root_merge_key(record: Mapping[str, Any]) -> bytes:
    """The identity by which two roots of a recipe are one root: every fact a read of the
    root `record` locates its frame or file by. Those are the members the runner records
    (`ROOT_RECORD_MEMBERS`), the options its frame was read with
    (`root_options.read_options`), which archived replay reads in place of `options`, and the
    file it names (`PINNED_FILE`), by which archived replay locates a copied root
    (`recipe_replay._recorded_file`). Roots alike in all of these locate one frame in one
    file, and roots that differ in any stay two, so no merge drops a file a read of either
    locates.

    The runner merges its resolved roots by it (`computing.merged_roots`) and bounds their rows
    by it. A stored recipe's roots are merged by it (`merged_recipe`). A copy naming a file and
    one naming none, two copies naming different files, and two roots the sweep
    rewrote to one request from different read options stay two in both."""
    held = {name: record[name] for name in ROOT_RECORD_MEMBERS if name in record}
    held[READ_OPTIONS] = read_options(record)
    if (file := record.get(PINNED_FILE)) is not None:
        held[PINNED_FILE] = file
    return rfc8785.dumps(held)


def anchors_by_record(
    tree: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
) -> Mapping[str, Any]:
    """The recipe tree `tree` with the anchor roots of its top node that name a root its inputs
    do not reach ordered by the identity of the root each names (`root_merge_key` of its record in
    `records`), each in a place such a root had, `tree` itself when
    there are none or an anchor names no root. Anchor roots name the set of roots a period is
    taken over, and the walk that numbers roots (`canonical_recipe`) numbers a root only an
    anchor reaches where its anchor stands, so two requests listing one set of such roots in
    two orders number them alike only once they are in this order. The runner orders a
    request's anchor roots so before it numbers them. Anchors naming a root the inputs reach keep their
    places, so the runner and the merge `maintenance normalise-recipes` runs list them alike."""
    anchors = tree.get(_ANCHOR_ROOTS)
    if not anchors or not all(isinstance(node, Mapping) and "root" in node for node in anchors):
        return tree
    reached = set(_input_roots(tree))
    places = [at for at, node in enumerate(anchors) if node["root"] not in reached]

    def identity(node: Mapping[str, Any]) -> bytes:
        return root_merge_key(records[node["root"]])

    ordered = list(anchors)
    for place, node in zip(
        places, sorted((anchors[at] for at in places), key=identity), strict=True
    ):
        ordered[place] = node
    return tree if ordered == list(anchors) else {**tree, _ANCHOR_ROOTS: ordered}


def _input_roots(node: Mapping[str, Any]) -> Iterator[int]:
    if "root" in node:
        yield node["root"]
        return
    for child in node["inputs"].values():
        yield from _input_roots(child)


def merged_recipe(body: Mapping[str, Any]) -> Mapping[str, Any]:
    """The recipe `body` with identical roots (`root_merge_key`) made one, as the runner merges
    them.

    A merged root is `rendering_shared` if any part was, so a judged copy keeps the row frozen. The
    merge moves the replay key, and the normal form only where an anchor list named two merged
    roots.
    """
    roots = cast("Sequence[Mapping[str, Any]]", body["roots"])
    first: dict[bytes, int] = {}
    index = {
        at: first.setdefault(root_merge_key(root), len(first)) for at, root in enumerate(roots)
    }
    if len(first) == len(roots):
        return body
    kept: list[Mapping[str, Any]] = []
    for at, root in enumerate(roots):
        if index[at] == len(kept):
            kept.append(root)
        elif root.get(RENDERING_SHARED) is True:
            kept[index[at]] = {**kept[index[at]], RENDERING_SHARED: True}
    return {
        **body,
        "tree": with_root_index(body["tree"], index),
        "roots": kept,
    }


def with_root_index(node: Any, index: Mapping[int, int]) -> Any:
    """Each renumbered anchor root is named once, in first-named order. The runner and
    `merged_recipe` share this, so a run and a stored row list anchors in one order.
    """
    if not isinstance(node, Mapping):
        return node
    if "root" in node:
        return {**node, "root": index[node["root"]]}
    renumbered = {
        **node,
        "inputs": {slot: with_root_index(child, index) for slot, child in node["inputs"].items()},
    }
    if _ANCHOR_ROOTS in node:
        renumbered[_ANCHOR_ROOTS] = _anchors_with_root_index(node[_ANCHOR_ROOTS], index)
    return renumbered


def _anchors_with_root_index(anchors: Sequence[Any], index: Mapping[int, int]) -> list[Any]:
    kept: list[Any] = []
    named: set[int] = set()
    for child in anchors:
        anchor = with_root_index(child, index)
        if isinstance(anchor, Mapping) and "root" in anchor:
            if anchor["root"] in named:
                continue
            named.add(anchor["root"])
        kept.append(anchor)
    return kept


def recipe_hashes(body: Mapping[str, Any]) -> tuple[str, str]:
    """The `normal_form_hash` and `replay_key` of the recipe `body`."""
    tree = cast("Mapping[str, Any]", body["tree"])
    roots = cast("Sequence[Mapping[str, Any]]", body["roots"])
    normal_hash = normal_form_hash(normal_form(tree, roots))
    key = replay_key(
        normal_form_hash=normal_hash,
        root_datasets=[
            root_identity(root["dataset"], enrichment_stamp=root.get("enrichment_stamp"))
            for root in roots
        ],
        execution_identities=[cast(str, body["execution_identity"])],
        left_out_coverage=left_out_coverage(tree),
    )
    return normal_hash, key


RECIPE_FORM = RECIPE_SCHEMA_VERSION
"""The `schema_version` of a recipe in the canonical form, which `maintenance normalise-recipes`
writes. The hashes do not read it.

The faults `form_faults` finds are fixed for this number. A new `FormFault` is allowed only for a
body no row stored at it can hold. Any other change to the test needs a new number.
"""


LEGACY_KIND_COLUMN = "kind"
"""The door refuses it as `column_unknown`."""


MINT_RECORD_KEY = "stat_var_count"
"""On every root copied from a data-mcp mint record. The runner's roots never have it."""


RENDERING_SHARED = "rendering_shared"
"""True when a copied root's recorded options may be another request's. The normal form leaves it
out.
"""


FROZEN_MARK = "frozen"
"""Written on a version 1 row the owner accepts as never replaying. No hash reads it."""


PIN_SLOTS: Mapping[str, str | None] = {
    "unit": None,
    "left_unit": "frame_ref",
    "right_unit": "right_frame_ref",
    "numerator_unit": "frame_ref",
    "denominator_unit": "denominator_frame_ref",
}
"""`None` is every slot. A slot left unset falls back to `frame_ref`."""


class FormFault(StrEnum):
    """How a recipe falls short of the canonical form (`form_faults`)."""

    TREE = "tree_not_canonical"
    ROOT_OPTIONS = "root_options_not_canonical"
    KIND_COLUMN = "kind_column"
    # The runner cannot expand it, such as a pivot.
    ROOT_UNREAD = "root_not_read"
    # The runner reads a root by `dataset` alone, so only a root with the scope cleared is
    # canonical.
    ROOT_SCOPED = "root_scoped"
    UNJUDGED_COPY = "mint_copy_unjudged"
    PIN_WITHOUT_BASIS = "pin_without_basis"
    FROZEN_MARKED = "frozen_marked"


def form_faults(body: Mapping[str, Any]) -> list[FormFault]:
    """How `body` falls short of `RECIPE_FORM`, in `FormFault` order. Total: a body that is no
    recipe has a fault, and nothing a body can cause raises.
    """
    found: set[FormFault] = set()
    try:
        if canonical_recipe(body) != body:
            found.add(FormFault.TREE)
    except UNREADABLE_BODY:
        found.add(FormFault.TREE)
    if FROZEN_MARK in body:
        found.add(FormFault.FROZEN_MARKED)
    roots = body.get("roots")
    if not isinstance(roots, list):
        found.add(FormFault.TREE)
    for root in roots if isinstance(roots, list) else ():
        if record_rendering(root) is None:
            found.add(FormFault.ROOT_UNREAD)
        if isinstance(root, Mapping) and states_scope(root):
            found.add(FormFault.ROOT_SCOPED)
        options = root.get("options") if isinstance(root, Mapping) else None
        if not isinstance(options, Mapping):
            found.add(FormFault.ROOT_OPTIONS)
            continue
        if options_malformed(options) or stated_options(options) != options:
            found.add(FormFault.ROOT_OPTIONS)
        columns = options.get("columns")
        if isinstance(columns, list) and LEGACY_KIND_COLUMN in columns:
            found.add(FormFault.KIND_COLUMN)
        if MINT_RECORD_KEY in root and not isinstance(root.get(RENDERING_SHARED), bool):
            found.add(FormFault.UNJUDGED_COPY)
    tree = body.get("tree")
    try:
        if isinstance(tree, Mapping) and pins_without_basis(tree):
            found.add(FormFault.PIN_WITHOUT_BASIS)
    except UNREADABLE_BODY:
        # A tree the walk cannot read is no tree the engine reads either.
        found.add(FormFault.TREE)
    return [fault for fault in FormFault if fault in found]


def states_scope(root: Mapping[str, Any]) -> bool:
    return root.get("scope") not in (None, {})


def pins_without_basis(tree: Mapping[str, Any]) -> list[str]:
    """A pin that is no unit cell is left to the engine to refuse."""
    named: list[str] = []
    if "root" in tree:
        return named
    for node in derived_nodes(tree):
        parameters = node["op_spec"].get("parameters") or {}
        for name in sorted(PIN_SLOTS.keys() & parameters.keys()):
            try:
                cell = unit_cell_from_json(parameters[name])
            except FrameError:
                continue
            if cell is not None and constant_without_basis(cell):
                named.append(name)
    return named


def constant_without_basis(cell: UnitCell) -> bool:
    sides = (cell.numerator, cell.denominator) if isinstance(cell, ComposedUnit) else (cell,)
    return any(side_without_basis(side) for side in sides)


def side_without_basis(side: object) -> bool:
    return (
        isinstance(side, UnitRequest) and side.prices == "constant" and side.deflation_basis is None
    )
