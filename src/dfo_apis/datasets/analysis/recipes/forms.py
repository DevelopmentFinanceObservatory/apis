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
from dfo_data_tools.platform.wire.problem import Refusal


@dataclass(frozen=True)
class RecipeRecord:
    """One frame's stored recipe. `body` is the whole recipe as it was written."""

    spec_id: str
    content_version: str
    normal_form_hash: str
    replay_key: str
    body: Mapping[str, object]


class RecipeRefusal(Refusal):
    """A recipe write this store refuses whatever the retry."""


class RecipeFormRefused(RecipeRefusal):
    """A recipe stating `schema_version` 2 that is not in the canonical form or does not give
    the hashes it sends (`form_faults`), or, while the write fence is on
    (`LiveRecipeStore.write_fence`), a recipe stating 1 that the rewrite leaves at version 1,
    its reasons in `skipped`. Maps to `request_invalid` (400), naming each fault or reason."""

    code = "request_invalid"

    def __init__(
        self,
        *,
        spec_id: str,
        content_version: str,
        faults: Sequence[FormFault] = (),
        skipped: Sequence[str] = (),
    ) -> None:
        self.spec_id = spec_id
        self.content_version = content_version
        self.faults = tuple(faults)
        self.skipped = tuple(skipped)
        if self.skipped:
            message = (
                f"the recipe for spec_id {spec_id!r} content_version {content_version!r} "
                f"states schema_version 1 and cannot be brought to the canonical form, "
                f"schema_version {RECIPE_FORM}, while recipe writes are fenced; it holds "
                f"{', '.join(self.skipped)}"
            )
        else:
            message = (
                f"the recipe for spec_id {spec_id!r} content_version {content_version!r} is "
                f"not in the canonical form, schema_version {RECIPE_FORM}, with the hashes it "
                f"gives itself; it holds {', '.join(self.faults)}"
            )
        super().__init__(message)


@dataclass(frozen=True, slots=True)
class NormalisedRecipe:
    """A record as the store writes it. `skipped` has the `maintenance.RecipeSkip` or
    `maintenance.WriteSkip` values that leave a body stating version 1 as sent. It is empty
    for a record in the canonical form."""

    record: RecipeRecord
    skipped: tuple[str, ...] = ()


_ANCHOR_ROOTS = "anchor_roots"


_PRIMARY_SLOT = "frame_ref"


_ROLLING = "rolling"


# The members of a stored recipe body its two hashes fill.
HASH_MEMBERS = ("normal_form_hash", "replay_key")


def canonical_tree(tree: Mapping[str, Any]) -> Mapping[str, Any]:
    """The recipe tree `tree` with its anchor roots on its top node alone: the roots its
    latest period is taken over (`dfo_analysis_engine.spec.rolling.anchor_roots_of`), named there
    when there are any, and every `anchor_roots` below the top removed. `tree` itself when it
    is already so.

    The runner calls it before it evaluates and hashes a tree, `maintenance normalise-recipes`
    rewrites every stored tree to it, and the write path compares a stored body under it
    (`names_same_recipe`), so the three place a recipe's anchors by one rule.

    Raises:
        AnalysisRefused: As `anchor_roots_of` refuses, `op_spec_invalid` for a predicate that
            is no object.
    """
    if "root" in tree:
        return tree
    anchors = anchor_roots_of(tree)
    canonical = _unanchored(tree)
    if anchors:
        canonical[_ANCHOR_ROOTS] = [dict(node) for node in anchors]
    return tree if canonical == tree else canonical


def _unanchored(node: Mapping[str, Any]) -> dict[str, Any]:
    """The derived node `node` with no `anchor_roots` on it or any node below it."""
    unanchored = {key: value for key, value in node.items() if key != _ANCHOR_ROOTS}
    unanchored["inputs"] = {
        slot: child if "root" in child else _unanchored(child)
        for slot, child in node["inputs"].items()
    }
    return unanchored


def canonical_recipe(body: Mapping[str, Any]) -> Mapping[str, Any]:
    """The recipe `body` in the canonical form the analysis route stores, `body` itself when it
    already is: its tree's anchor roots on the top node alone (`canonical_tree`), its roots
    numbered in the order a depth-first walk first reaches them, slots in
    `recipe.input_slots` order and then the top node's anchor roots, `roots` in that order
    with any no node reaches left out, and each anchor root naming its root's frame. Anchor
    roots the top node did not name, an empty `anchor_roots` naming none, are listed in root
    order.

    The route numbers its roots by the same walk before it evaluates (`analysis._renumbered`),
    so a row the task hoists and the route's write of its request store one recipe.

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
            # Anchor roots the top node did not state, `[]` stating none as an absent member
            # does, which `anchor_roots_of` derived.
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
    """`node` with each root numbered by where a depth-first walk first reaches it, appending
    each old index to `order` as it is reached."""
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
"""The members of the record the analysis runner writes for a root (`rendering.resolved_root`).
A stored root may carry others: `read_options` (`root_options.READ_OPTIONS`) and a copied
`PINNED_FILE`, which locate the file it read (`root_merge_key`), and `stat_var_count` or
`rendering_shared`, which name how it was judged and locate nothing."""


PINNED_FILE = "artifact_digest"
"""The root record member naming the file a root read or pins, which a data-mcp mint record
copies and the analysis runner keeps apart from the record (`analysis.ResolvedRoot.pinned`).
A row the runner stores therefore records no pin on its roots. Archived replay locates a
stored root carrying it by that digest (`recipe_replay._recorded_file`)."""


def root_merge_key(record: Mapping[str, Any], *, pin: str | None = None) -> bytes:
    """The identity by which two roots of a recipe are one root: every fact a read of the
    root `record` locates its frame or file by. Those are the members the runner records
    (`ROOT_RECORD_MEMBERS`), the options its frame was read with
    (`root_options.read_options`), which archived replay reads in place of `options`, and the
    file it pins: `pin`, which the analysis route keeps apart from the record, else the
    record's `PINNED_FILE`, by which archived replay locates a copied root
    (`recipe_replay._recorded_file`). Roots alike in all of these locate one frame in one
    file, and roots that differ in any stay two, so no merge drops a file a read of either
    locates.

    The analysis route merges its resolved roots by it (`analysis.merged_roots`) and bounds
    their rows by it, taking the pin from the request, so a pinned and an unpinned root of one
    record stay two there, and the pin decides the refusal and the answer's key of the pinned
    one. A stored recipe's roots are merged by it (`merged_recipe`), so a pinned and an
    unpinned copy of one record, two copies naming different files, and two roots the sweep
    rewrote to one request from different read options stay two there too."""
    held = {name: record[name] for name in ROOT_RECORD_MEMBERS if name in record}
    held[READ_OPTIONS] = read_options(record)
    file = pin if pin is not None else record.get(PINNED_FILE)
    if file is not None:
        held[PINNED_FILE] = file
    return rfc8785.dumps(held)


def anchors_by_record(
    tree: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    *,
    pins: Sequence[str | None] | None = None,
) -> Mapping[str, Any]:
    """The recipe tree `tree` with the anchor roots of its top node that name a root its inputs
    do not reach ordered by the identity of the root each names (`root_merge_key` of its record in `records` and
    its pin in `pins`), each in a place such a root had, `tree` itself when
    there are none or an anchor names no root. Anchor roots name the set of roots a period is
    taken over, and the walk that numbers roots (`canonical_recipe`) numbers a root only an
    anchor reaches where its anchor stands, so two requests listing one set of such roots in
    two orders number them alike only once they are in this order. The route orders a
    request's anchor roots so before it numbers them, and `names_same_recipe` orders both
    bodies so before it compares them. Anchors naming a root the inputs reach keep their
    places, so the route and the merge `maintenance normalise-recipes` runs list them alike."""
    anchors = tree.get(_ANCHOR_ROOTS)
    if not anchors or not all(isinstance(node, Mapping) and "root" in node for node in anchors):
        return tree
    reached = set(_input_roots(tree))
    places = [at for at, node in enumerate(anchors) if node["root"] not in reached]

    def identity(node: Mapping[str, Any]) -> bytes:
        at = node["root"]
        return root_merge_key(records[at], pin=None if pins is None else pins[at])

    ordered = list(anchors)
    for place, node in zip(
        places, sorted((anchors[at] for at in places), key=identity), strict=True
    ):
        ordered[place] = node
    return tree if ordered == list(anchors) else {**tree, _ANCHOR_ROOTS: ordered}


def _input_roots(node: Mapping[str, Any]) -> Iterator[int]:
    """The root indices the derived or root node `node` reaches through its inputs."""
    if "root" in node:
        yield node["root"]
        return
    for child in node["inputs"].values():
        yield from _input_roots(child)


def merged_recipe(body: Mapping[str, Any]) -> Mapping[str, Any]:
    """The recipe `body` with the roots that are one root (`root_merge_key`) made one, each
    numbered by the first such root and keeping that root's other members, as the analysis
    route makes them one before it numbers and hashes a tree (`analysis.merged_roots`),
    `body` itself when no two roots are one. A merged root drops the second root's other
    members, such as `stat_var_count`, none of which a read locates by, so every file a read
    of either root locates is still located. It is marked `rendering_shared`
    when any root it merges is, so a judged copy keeps the row frozen (`replay_verdict`). The
    replay key lists the roots, so the merge moves it. The normal form states each root's
    options where the tree reads it, so renumbering leaves it as it is, but an anchor root
    list that named two merged roots names one, which moves the normal form too. A body with
    two such roots passes `form_faults`. The merge names one recipe in two root lists, which
    `names_same_recipe` reads as one."""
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
    """The recipe tree node `node` with each root renumbered by `index`, and its anchor roots
    naming each renumbered root once, since an anchor root that names a root again adds no
    root to those its period is taken over, in the order first named. The analysis route
    renumbers its working tree by it when it merges roots (`analysis.merged_roots`), before it
    derives any anchor roots the request did not state, and a stored recipe's roots are
    renumbered by it (`merged_recipe`), so a run and a stored row of one tree with stated
    anchor roots list them in one order. A node that is no object, or an anchor that names no
    root, is kept as it is."""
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
    """The anchor roots `anchors` renumbered by `index` (`with_root_index`)."""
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
    """The `normal_form_hash` and `replay_key` of the recipe `body`, its `tree`, `roots` and
    `execution_identity`, as the analysis route names the frame it runs: the normal form reads
    each root's `spec_id` and `options`, and the replay key each root's identity (its dataset
    pair and any `enrichment_stamp`) and what the tree's `leave_out` names covered."""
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


def names_same_recipe(
    stored: Mapping[str, Any], *, stored_hashes: tuple[str, str], record: RecipeRecord
) -> bool:
    """Whether the stored recipe body `stored`, whose row has `stored_hashes`, and `record`
    name one recipe: each body reproduces its hashes, and the two hash alike in the
    form the runner stores, its roots that are one root merged and then canonical
    (`runner_form`, `recipe_hashes`). That is the
    equivalence a repeat write already rests on, so display members, `left_out` and root
    record members the hashes leave out do not count, and a body whose hashes it does not
    give itself stays divergent. The test is symmetric: a canonical write meets a row stored
    before the runner placed anchors or numbered roots so, and a writer that still sends that
    form meets the row `maintenance normalise-recipes` rewrote, and a row stored listing one
    root record twice meets the runner's write of the same tree, which lists it once. Options
    the task rewrites
    from a root version's roles, such as the legacy `kind` column, are no part of the
    canonical form, so a write still naming them diverges from a rewritten row."""
    try:
        if recipe_hashes(stored) != stored_hashes:
            return False
        incoming = cast("Mapping[str, Any]", record.body)
        if recipe_hashes(incoming) != (record.normal_form_hash, record.replay_key):
            return False
        stored_form = runner_form(stored)
        incoming_form = runner_form(incoming)
        return recipe_hashes(stored_form) == recipe_hashes(incoming_form) and _pins_agree(
            stored_form, incoming_form
        )
    except UNREADABLE_BODY:
        # A body that is no recipe tree the engine reads names no recipe the other could
        # match, and the write diverges as a differing hash does.
        return False


def _pins_agree(stored: Mapping[str, Any], incoming: Mapping[str, Any]) -> bool:
    """Whether the recipes `stored` and `incoming`, both in runner form, name no different
    file for one root: each root, by place in the merged root lists, that states a
    `PINNED_FILE` on both sides states the same one. The hashes leave the pin out, and a merge
    makes two roots one only when they pin alike, so a body whose merged root pins file A
    would otherwise match one whose root pins file B and replay another file. A root that
    states a pin on one side only matches as it always has: older rows and rows the runner
    stores record no pin, and replay reads for them the newest file linked under their frame's
    pair (`recipe_replay._recorded_file`)."""
    stored_roots = cast("Sequence[Mapping[str, Any]]", stored["roots"])
    incoming_roots = cast("Sequence[Mapping[str, Any]]", incoming["roots"])
    return all(
        left.get(PINNED_FILE) is None
        or right.get(PINNED_FILE) is None
        or left[PINNED_FILE] == right[PINNED_FILE]
        for left, right in zip(stored_roots, incoming_roots, strict=False)
    )


def runner_form(body: Mapping[str, Any]) -> Mapping[str, Any]:
    """The recipe `body` as the analysis runner stores it: its roots that are one root made
    one (`merged_recipe`), then in canonical form (`canonical_recipe`), its top node's anchor
    roots in walk order. Anchor roots name the set of roots a period is taken over, and a
    merge can leave them in another order than the runner, which merges before it places
    them, lists them in, so both sides are compared with them sorted, each root named once.
    A row whose anchor roots name one root twice, which a merge of its roots leaves as it is,
    then meets a run's write, which names it once (`with_root_index`). The anchor roots are
    put in record order (`anchors_by_record`) before the roots are numbered, so a row whose
    roots only an anchor reaches were numbered in its request's order meets a write listing
    them in another."""
    merged = merged_recipe(body)
    roots = cast("Sequence[Mapping[str, Any]]", merged["roots"])
    tree = canonical_tree(cast("Mapping[str, Any]", merged["tree"]))
    canonical = canonical_recipe({**merged, "tree": anchors_by_record(tree, roots)})
    tree = cast("Mapping[str, Any]", canonical["tree"])
    if _ANCHOR_ROOTS not in tree:
        return canonical
    named: dict[int, Any] = {}
    for anchor in tree[_ANCHOR_ROOTS]:
        named.setdefault(anchor["root"], anchor)
    anchors = sorted(named.values(), key=lambda anchor: anchor["root"])
    return {**canonical, "tree": {**tree, _ANCHOR_ROOTS: anchors}}


RECIPE_FORM = RECIPE_SCHEMA_VERSION
"""The `schema_version` of a recipe in the canonical form: its tree's anchor roots and roots
as `canonical_recipe` places them, each root's options as `root_options.stated_options` writes
them, naming no `LEGACY_KIND_COLUMN` and stating a rendering the analysis runner reads
(`root_options.record_rendering`), no root stating a scope, each mint-record copy judged
(`RENDERING_SHARED`), no unit pin at constant prices without its deflation basis, and no
`FROZEN_MARK`. The analysis route writes every recipe so, `write_recipe` stores every recipe
so, and `maintenance normalise-recipes` writes it on each row it brings to that form. A row
stating 1 is one stored in its writer's form before `write_recipe` brought every recipe to this
one, or one `restore-recipes` put back. The hashes read a recipe's `tree`, `roots` and
`execution_identity` alone, so the version moves neither.

The faults `form_faults` finds are fixed for this form number: every row stored at it passes
the test, so a build may add a `FormFault` here only for a body no row stored at this form can
hold, as `FROZEN_MARKED`, which only a version 1 row carries, and any other change to the test
names a new form, 3. The test leaves op-specs to the engine: a body holding one it does not
parse is stored, and its verdict is `Frozen(body_unreadable)` (`replay_verdict`), so no run
expands it."""


LEGACY_KIND_COLUMN = "kind"
"""The column token for every party role's kind that recipes recorded before the mint door read
the kinds as `default_enrichment.KIND_COLUMNS`. The door refuses it as `column_unknown`."""


MINT_RECORD_KEY = "stat_var_count"
"""The member every root a recipe copied from a data-mcp mint record carries
(`common.materialisation.mint_record.MintRecord`, which dumps it even when `None`). The
analysis route's runner records its roots itself (`rendering.resolved_root`) and writes none."""


RENDERING_SHARED = "rendering_shared"
"""The root record member `maintenance normalise-recipes` writes on each mint-record copy it
judges: true when the root's recorded options may be another request's, false otherwise. It
describes the root's reading, so the normal form, which reads a root's `spec_id` and `options`
alone, leaves it out."""


FROZEN_MARK = "frozen"
"""The top-level member `maintenance normalise-recipes --accept` writes on a version 1 row the
owner accepts as never replaying, holding the reason the run left it (`maintenance.RecipeSkip`).
The hashes read no top-level member but `tree`, `roots` and `execution_identity`, so the mark
moves neither, and the run that next brings the row to `RECIPE_FORM` drops it."""


PIN_SLOTS: Mapping[str, str | None] = {
    "unit": None,
    "left_unit": "frame_ref",
    "right_unit": "right_frame_ref",
    "numerator_unit": "frame_ref",
    "denominator_unit": "denominator_frame_ref",
}
"""The frame slot whose roots feed each op-spec parameter that pins a unit
(`dfo_analysis_engine.spec.op_spec.PinnedUnit`), `None` for every slot. A slot left unset falls back
to `frame_ref`, which is then a second slice of the same frame."""


class FormFault(StrEnum):
    """How a recipe falls short of the canonical form (`form_faults`)."""

    # Its anchor roots or root order differ from `canonical_recipe`'s, or the engine cannot
    # place them.
    TREE = "tree_not_canonical"
    # A root's options differ from `root_options.stated_options`, are no object, or state
    # `columns` or `groupby.by` that are no list of names (`root_options.options_malformed`).
    ROOT_OPTIONS = "root_options_not_canonical"
    # A root's `options.columns` name `LEGACY_KIND_COLUMN`.
    KIND_COLUMN = "kind_column"
    # A root states a rendering the analysis runner does not read
    # (`root_options.record_rendering`), such as a pivot, so the runner cannot expand it.
    ROOT_UNREAD = "root_not_read"
    # A root states a `scope` other than `{}`. The runner reads a root by its `dataset` alone, so
    # only a root whose `spec_id` names its scoped identity, with the scope cleared, is canonical.
    ROOT_SCOPED = "root_scoped"
    # A mint-record copy (it includes `MINT_RECORD_KEY`) has no boolean `RENDERING_SHARED`.
    UNJUDGED_COPY = "mint_copy_unjudged"
    # A unit pin (`PIN_SLOTS`) has a constant-price side naming no deflation basis.
    PIN_WITHOUT_BASIS = "pin_without_basis"
    # The body has `FROZEN_MARK`, which only a version 1 row includes.
    FROZEN_MARKED = "frozen_marked"
    # The recipe's hashes (`recipe_hashes`) are not the ones it is written under.
    HASHES = "hashes_not_reproduced"


def form_faults(body: Mapping[str, Any]) -> list[FormFault]:
    """How the recipe `body` falls short of the canonical form `RECIPE_FORM` names, in
    `FormFault` order, empty when it is in that form. The test reads `body` alone and is
    total: a body that is no recipe, such as a tree naming a root index past its `roots`,
    has a fault, and the test raises nothing a body can cause (`UNREADABLE_BODY`).

    Every row stored at `RECIPE_FORM` passes it: the analysis route writes only such bodies,
    `write_recipe` refuses any other stating that form, and `maintenance normalise-recipes`
    writes it only on a body that passes. So the analysis runner reads every root of such a
    row, and none states a scope."""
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
    """Whether the recipe root record `root` states a `scope` other than `{}`, the empty scope
    the analysis runner records (`rendering.resolved_root`)."""
    return root.get("scope") not in (None, {})


def pins_without_basis(tree: Mapping[str, Any]) -> list[str]:
    """The op-spec parameters of `tree` that pin a unit (`PIN_SLOTS`) with a constant-price
    side naming no deflation basis, in walk order. A pin that is no unit cell is left to the
    engine, which refuses it."""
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
    """Whether `cell`, or a side of it when composed, is a converted unit at constant prices
    that names no deflation basis."""
    sides = (cell.numerator, cell.denominator) if isinstance(cell, ComposedUnit) else (cell,)
    return any(side_without_basis(side) for side in sides)


def side_without_basis(side: object) -> bool:
    """Whether `side` is a converted unit at constant prices that names no deflation basis."""
    return (
        isinstance(side, UnitRequest) and side.prices == "constant" and side.deflation_basis is None
    )


def form_refusal(record: RecipeRecord) -> RecipeFormRefused | None:
    """The refusal of `record` when its body states `RECIPE_FORM` but has a `FormFault` or
    is written under hashes it does not give, `None` for any other record. It reads `record`
    alone, so a publish asks it before it writes anything (`doors.publish.record_published_frame`)
    and `write_recipe` asks it again."""
    body = cast("Mapping[str, Any]", record.body)
    if body.get("schema_version") != RECIPE_FORM:
        return None
    faults = form_faults(body)
    try:
        hashes = recipe_hashes(body)
    except UNREADABLE_BODY:
        hashes = None
    if hashes != (record.normal_form_hash, record.replay_key):
        faults.append(FormFault.HASHES)
    if not faults:
        return None
    return RecipeFormRefused(
        spec_id=record.spec_id, content_version=record.content_version, faults=faults
    )
