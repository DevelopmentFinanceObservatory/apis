"""A derived frame's recipe: the tree of op-specs that computed it, down to the
root datasets, and the two hashes apis indexes it by.

This module has the part of a recipe that does not need any store: the normal form and
the two hashes. The walk of the materialisation store from a
derived frame's pair, which builds the recipe, is outside this package. Each
derived frame's stored trace includes the canonical op-spec that produced it
(`execution_record.content`, the RFC 8785 text `identity.canonicalize_op_spec`
wrote), and the op-spec identifies its input frames. An input with an `ops_` id is
derived and is followed to its trace. An input with a `spec_` id is a root,
described by its mint record. An op-spec is read as the parsed JSON object.

The recipe is the JSON object the apis service's analysis runner stores:

- `tree`: a node per frame. A derived node is `{"frame", "op_spec", "inputs"}`,
  where `op_spec` is the parsed canonical op-spec and `inputs` maps each of its
  frame slots to the node of the frame in that slot. The slots are `frame_ref`,
  and every parameter whose name ends `_frame_ref` and is set, keyed by that
  name. A root node is `{"frame", "root"}`, with `root` an index into `roots`.
- `roots`: each root's mint record, once per root frame, in the order a
  depth-first walk of `tree` first reaches them (slots in the order above,
  parameters by name).
- `normal_form_hash`, `replay_key`, `execution_identity`, and `anchor`.

The normal form (`normal_form`) is the recipe with everything a replay on newer
data changes taken out. A derived node becomes its verb, its parameters and its
inputs' normal forms, so no frame id appears. A root becomes its dataset's
`spec_id` and the mint `options` that select its rendering, without its
`content_version`. A literal a rolling overlay governs is dropped, since a replay
rewrites it: on an op-spec whose `rolling` parameter is an object, each member
that is a rolling reference (an object, which parses as `op_spec.RollingRef`
or raises `RollingRefInvalid`) names the sibling
parameter it governs, and a predicate whose `rolling` is set has its `value`
governed. The overlay itself stays. A `leave_out` entry keeps the members it names
and drops `covered`, what each name covers, since a replay over newer data takes that
from the membership of its own day. Two frames computed by one recipe from
different versions of the same datasets therefore share a normal form. A derived
node that names `anchor_roots`, the roots its tree's latest period is taken over
(`dfo_analysis_engine.run.evaluate`), keeps them as their roots' normal forms, in order,
and each is a root of `roots` in the walk order, after the node's inputs.

Three keys name a calculation, each over more than the one before it:
- `normal_form_hash` names the definition: verbs, parameters, the members left out by name,
  and each root's `spec_id` and `options`. A card is drawn by it.
- `replay_key` names one computation of it: the definition, what each name left out covered
  (`left_out_coverage`), the roots' versions and stamps, and the engine that computed it.
  A frame's `ops_`/`ocv_` pair names the same computation with its input frames' pairs.
- The request key (`dfo_apis.datasets.analysis.runner.answers.request_key`) names a cached
  answer: the tree with its coverage, the roots' records, versions and pinned files, the
  engine, the answer format, whether it reads the latest data, the overlap policy, what may
  hold a member left out, and the newest years.

`normal_form_hash` is `rnf_` and 32 hex digits of the SHA-256 of the RFC 8785
form of `{"identity_version": "rnf1", "recipe": <normal form>}`.

`replay_key` is `rpk_` and 32 hex digits of the SHA-256 of the RFC 8785 form of
`{"identity_version": "rpk1", "normal_form_hash", "roots", "execution_identities"}`,
with `left_out_coverage` too for a recipe that leaves members out.
`roots` has each root's identity (`root_identity`) in `roots` order: its apis
pair, and the enrichment stamp its frame was named under when it has one. A root
with no stamp is identified by its pair alone. `execution_identities` has every
distinct `ExecutionIdentity.canonical_string()` in the tree, sorted. A replay
computes the key before it runs: the hash from the stored recipe, the coverage it sums
under, the roots' current identities, and the one identity of the engine replaying. A frame whose
ancestors were computed by different engine builds lists
each of them, so its key is not the key of a replay under any single build.

`execution_identity` is the identity of the frame the recipe is for.

`anchor` is null for a tree with no rolling op-spec. For a tree with one it is
`{"period", "rule", "left_out"}`, read from the anchor record
the rolling calls were checked against:
the latest period, the rule that chose it, and each observation group that has no value
at it as `{"root", "coordinates"}`, `root` indexing the populations the rolling
op-specs include. The record is filed under the key
`dfo_analysis_engine.spec.rolling.anchor_key` gives for those populations and the
root frames the tree's rolling periods are taken over
(`dfo_analysis_engine.spec.rolling.rolling_roots`), which are the roots under its
rolling op-specs. A dataset joined beside a rolling step is no part of the key.

A frame can be part of a wider plan than its tree: its rolling op-specs then
include populations naming a dataset none of its rolling periods reads, and the
period was taken over that dataset too. Such a frame has no separate anchor.
A replay over the populations of its tree
(`dfo_analysis_engine.spec.rolling.anchor_populations`) gives a frame with an anchor.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any, cast

import rfc8785
from pydantic import ValidationError

from dfo_analysis_engine.spec.frame_ref import FrameRef
from dfo_analysis_engine.spec.op_spec import (
    WINDOW_BOUNDS,
    ParameterInvalid,
    RollingRef,
    latest_fills,
)

__all__ = [
    "RECIPE_SCHEMA_VERSION",
    "RollingRefInvalid",
    "check_rolling_entries",
    "check_rolling_place",
    "derived_nodes",
    "input_slots",
    "left_out_coverage",
    "normal_form",
    "normal_form_hash",
    "pair",
    "parse_rolling_ref",
    "replay_key",
    "rolling_literals",
    "rolling_places",
    "root_identity",
]

RECIPE_SCHEMA_VERSION = 2
"""The `schema_version` of a recipe in its canonical form, the one apis' analysis route stores.
A stored recipe stating 1 is in the form its writer sent. The two hashes leave the member out,
so the version names a recipe's form and moves neither."""

NORMAL_FORM_IDENTITY_VERSION = "rnf1"
NORMAL_FORM_HASH_PREFIX = "rnf_"
REPLAY_KEY_IDENTITY_VERSION = "rpk1"
REPLAY_KEY_PREFIX = "rpk_"

_DIGEST_HEX_LENGTH = 32
_PRIMARY_SLOT = "frame_ref"
_SLOT_SUFFIX = "_frame_ref"
_ROLLING = "rolling"
_ANCHOR_ROOTS = "anchor_roots"
_LEAVE_OUT = "leave_out"
_COVERED = "covered"


def _digest(preimage: Mapping[str, Any], *, prefix: str) -> str:
    return f"{prefix}{hashlib.sha256(rfc8785.dumps(preimage)).hexdigest()[:_DIGEST_HEX_LENGTH]}"


def pair(ref: FrameRef) -> dict[str, str]:
    """`ref` as the `{spec_id, content_version}` object a tree node has."""
    return {"spec_id": ref.spec_id, "content_version": ref.content_version}


def input_slots(op_spec: Mapping[str, Any]) -> list[tuple[str, Mapping[str, Any]]]:
    """Each frame slot `op_spec` fills, with the pair in it: `frame_ref`, then every
    set parameter named `*_frame_ref`, by name."""
    parameters = op_spec["parameters"]
    return [
        (_PRIMARY_SLOT, op_spec[_PRIMARY_SLOT]),
        *(
            (name, parameters[name])
            for name in sorted(parameters)
            if name.endswith(_SLOT_SUFFIX) and parameters[name] is not None
        ),
    ]


class RollingRefInvalid(ParameterInvalid):
    """An object where a rolling reference sits, at `at`, that does not parse as
    `RollingRef`. In a stored recipe it is a corrupt recipe. A caller's request
    maps it to `op_spec_invalid` (`calls.rolling_ref`)."""


def parse_rolling_ref(value: object, *, at: str) -> RollingRef | None:
    """The `RollingRef` at `at`, `None` when `value` is no object.

    Raises:
        RollingRefInvalid: `value` is an object that does not parse as one.
    """
    if not isinstance(value, Mapping):
        return None
    try:
        return RollingRef.model_validate(value)
    except ValidationError as exc:
        raise RollingRefInvalid(at, exc) from exc


def _overlay_refs(parameters: Mapping[str, Any]) -> Iterator[tuple[str, RollingRef]]:
    """Each rolling reference in `parameters`' rolling overlay, by name. Every object in the
    overlay is one. `population` is a list and yields nothing."""
    overlay = parameters.get(_ROLLING)
    if not isinstance(overlay, Mapping):
        return
    for name, value in overlay.items():
        if (ref := parse_rolling_ref(value, at=f"{_ROLLING}.{name}")) is not None:
            yield name, ref


def _normal_predicates(predicates: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """`predicates` without the `value` of each one whose `rolling` is set, in the
    order of their RFC 8785 bytes, which is the order an op-spec keeps its
    predicates in before any literal is dropped. A `rolling` that does not parse
    is `check_rolling_entries`'s to refuse."""
    normal = [
        {
            key: value
            for key, value in predicate.items()
            if not (key == "value" and predicate.get(_ROLLING) is not None)
        }
        for predicate in predicates
    ]
    return sorted(normal, key=rfc8785.dumps)


def _normal_parameters(parameters: Mapping[str, Any], *, slots: Iterable[str]) -> dict[str, Any]:
    """`parameters` without its filled frame slots, without every literal a
    rolling overlay governs, and without what each `leave_out` name covers."""
    governed = {name for name, _ in _overlay_refs(parameters)}
    dropped = governed | set(slots)
    normal = {name: value for name, value in parameters.items() if name not in dropped}
    if isinstance(normal.get("predicates"), list):
        normal["predicates"] = _normal_predicates(normal["predicates"])
    if isinstance(entries := normal.get(_LEAVE_OUT), list):
        normal[_LEAVE_OUT] = [
            {name: value for name, value in entry.items() if name != _COVERED} for entry in entries
        ]
    return normal


def normal_form(tree: Mapping[str, Any], roots: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The normal form of a recipe's `tree` over its `roots`. See the module docstring."""
    if "root" in tree:
        root = roots[tree["root"]]
        return {"spec_id": root["dataset"]["spec_id"], "rendering": root["options"]}
    op_spec = tree["op_spec"]
    inputs = tree["inputs"]
    normal = {
        "identity_version": op_spec["identity_version"],
        "verb": op_spec["verb"],
        "parameters": _normal_parameters(op_spec["parameters"], slots=inputs),
        "inputs": {slot: normal_form(node, roots) for slot, node in inputs.items()},
    }
    if anchors := tree.get(_ANCHOR_ROOTS):
        normal[_ANCHOR_ROOTS] = [normal_form(node, roots) for node in anchors]
    return normal


def left_out_coverage(tree: Mapping[str, Any]) -> list[Any]:
    """What each `leave_out` name of a recipe's `tree` covered when it was computed, the part of
    an op-spec the normal form drops, in one order for every recipe of one normal form. `None`
    for an entry that states none. Empty where no sum leaves a member out."""
    if "root" in tree:
        return []
    entries = tree["op_spec"]["parameters"].get(_LEAVE_OUT) or ()
    inputs = tree["inputs"]
    return [
        *(entry.get(_COVERED) for entry in entries),
        *(covered for slot in sorted(inputs) for covered in left_out_coverage(inputs[slot])),
    ]


def normal_form_hash(normal: Mapping[str, Any]) -> str:
    """`rnf_` and 32 hex digits naming the normal form `normal`."""
    return _digest(
        {"identity_version": NORMAL_FORM_IDENTITY_VERSION, "recipe": normal},
        prefix=NORMAL_FORM_HASH_PREFIX,
    )


def root_identity(dataset: Mapping[str, str], *, enrichment_stamp: str | None) -> dict[str, str]:
    """A root's identity: the apis `{spec_id, content_version}` its frame was
    minted from, and the enrichment stamp the frame was named under
    (`MintRecord.enrichment_stamp`) when it has one. apis keeps a version's
    `content_version` across a change of party kinds, so the stamp is what tells two
    frames of one version apart.
    Without a stamp the identity is the pair alone."""
    identity = {"spec_id": dataset["spec_id"], "content_version": dataset["content_version"]}
    if enrichment_stamp is not None:
        identity["enrichment_stamp"] = enrichment_stamp
    return identity


def replay_key(
    *,
    normal_form_hash: str,
    root_datasets: Sequence[Mapping[str, str]],
    execution_identities: Iterable[str],
    left_out_coverage: Sequence[Any] = (),
) -> str:
    """`rpk_` and 32 hex digits naming one replay of a recipe.

    Args:
        normal_form_hash: The recipe's `normal_form_hash`.
        root_datasets: Each root's identity (`root_identity`), in the recipe's
            `roots` order. A bare `{spec_id, content_version}` is a root with no stamp.
        execution_identities: The `ExecutionIdentity.canonical_string()` of every
            frame in the tree. Order and repeats do not matter.
        left_out_coverage: The tree's `left_out_coverage`. Empty is no part of the key.
    """
    preimage: dict[str, Any] = {
        "identity_version": REPLAY_KEY_IDENTITY_VERSION,
        "normal_form_hash": normal_form_hash,
        "roots": [
            root_identity(root, enrichment_stamp=root.get("enrichment_stamp"))
            for root in root_datasets
        ],
        "execution_identities": sorted(set(execution_identities)),
    }
    if left_out_coverage:
        preimage["left_out_coverage"] = left_out_coverage
    return _digest(preimage, prefix=REPLAY_KEY_PREFIX)


def rolling_places[P: Mapping[str, Any]](
    parameters: P,
) -> Iterator[tuple[P, str, RollingRef]]:
    """Where each literal period of `parameters` a rolling reference governs sits,
    as the object containing it, its key there, and the reference: a window bound
    named in `rolling`, contained in `parameters`, and a rolling predicate's `value`,
    contained in the predicate, which is an object of the same kind as `parameters`.

    Raises:
        RollingRefInvalid: an object in the overlay or a predicate's `rolling` that
            does not parse as `RollingRef`.
        ParameterInvalid: `predicates` is a string or no sequence.
    """
    for name, ref in _overlay_refs(parameters):
        yield parameters, name, ref
    for index, predicate in _predicates(parameters):
        at = f"predicates.{index}.{_ROLLING}"
        if (ref := parse_rolling_ref(predicate.get(_ROLLING), at=at)) is not None:
            yield predicate, "value", ref


def _predicates(parameters: Mapping[str, Any]) -> Iterator[tuple[int, Any]]:
    """Each of `parameters`' predicates that is an object, with its index. Unset or
    null `predicates` have none. An entry that is no object is the op-spec model's to
    refuse.

    Raises:
        ParameterInvalid: `predicates` is a string or no sequence.
    """
    predicates = parameters.get("predicates")
    if predicates is None:
        return
    if isinstance(predicates, str | bytes) or not isinstance(predicates, Sequence):
        raise ParameterInvalid("predicates", TypeError("must be a list of objects"))
    for index, predicate in enumerate(predicates):
        if isinstance(predicate, Mapping):
            yield index, predicate


def check_rolling_entries(tree: object) -> None:
    """Parse every rolling entry of a stored recipe's `tree` (`rolling_places`), so a
    corrupt one is found once, when the recipe is read, before anything walks it.
    The walk reads each node's `op_spec.parameters`, its predicates and its
    `inputs`, so a fault is refused at its path under the node's: `tree` for the top
    node, `tree.inputs.frame_ref` for the node in its `frame_ref` slot, and
    `tree.op_spec.parameters.rolling.window_start` for an entry of the top node. A
    node may leave out each literal a `latest` run fills (`check_rolling_place`), which
    a run without `latest` refuses.

    Raises:
        ParameterInvalid: a node that is not an object or lacks an object at
            `op_spec`, `op_spec.parameters` or `inputs`, a predicate list or
            predicate that is not an object, a predicate `rolling` that is
            neither null nor an object, or an entry that does not parse;
            `RollingRefInvalid` for a rolling entry.
    """
    _check_node(tree, at="tree")


def _check_node(node: object, *, at: str) -> None:
    """`check_rolling_entries` for the node at `at` and the nodes below it."""
    node = _object_at(node, at=at)
    if "root" in node:
        return
    op_spec = _object_at(node.get("op_spec"), at=f"{at}.op_spec")
    within = f"{at}.op_spec.parameters"
    parameters = _object_at(op_spec.get("parameters"), at=within)
    try:
        predicates = parameters.get("predicates")
        if isinstance(predicates, Sequence) and not isinstance(predicates, str | bytes):
            for index, predicate in enumerate(predicates):
                rolling = _object_at(predicate, at=f"predicates.{index}").get(_ROLLING)
                if rolling is not None and not isinstance(rolling, Mapping):
                    raise ParameterInvalid(
                        f"predicates.{index}.{_ROLLING}",
                        TypeError("must be a rolling reference object"),
                    )
        for holder, key, _ in rolling_places(parameters):
            check_rolling_place(parameters, holder, key, verb=op_spec.get("verb"), fill=True)
    except ParameterInvalid as exc:
        raise type(exc)(f"{within}.{exc.at}", exc.error) from exc
    inputs = _object_at(node.get("inputs"), at=f"{at}.inputs")
    for slot, child in inputs.items():
        _check_node(child, at=f"{at}.inputs.{slot}")


def check_rolling_place(
    parameters: Mapping[str, Any],
    holder: Mapping[str, Any],
    key: str,
    *,
    verb: object,
    fill: bool,
) -> None:
    """Refuse a place `rolling_places` yields that a walk cannot read. An overlay entry
    must name a window bound `verb`'s op-spec declares, and a rolling threshold must
    state its `op` and `column`. A threshold must sit on an op-spec that declares
    `predicates`. With `fill`, the literals a `latest` run writes (`op_spec.latest_fills`)
    may be left out; without it, `parameters` must give the bound and the threshold its
    `value`.

    Raises:
        ParameterInvalid: at `rolling.<key>` or `predicates.<n>`.
    """
    fills = latest_fills(verb)
    if holder is parameters:
        if key not in fills.intersection(WINDOW_BOUNDS):
            raise ParameterInvalid(
                f"{_ROLLING}.{key}", ValueError("must name a window bound the op-spec declares")
            )
        if key not in holder and not fill:
            raise ParameterInvalid(
                f"{_ROLLING}.{key}", ValueError("must name a parameter the op-spec states")
            )
        return
    index = next(at for at, predicate in enumerate(parameters["predicates"]) if predicate is holder)
    if key not in fills:
        raise ParameterInvalid(
            f"predicates.{index}", ValueError("must sit on an op-spec that declares predicates")
        )
    wanted = ("op", "column") if fill else ("op", "column", key)
    missing = [name for name in wanted if name not in holder]
    if missing:
        raise ParameterInvalid(
            f"predicates.{index}",
            ValueError(f"a rolling threshold must state {', '.join(missing)}"),
        )


def _object_at(value: object, *, at: str) -> Mapping[str, Any]:
    """`value`, which a recipe has at `at` as an object.

    Raises:
        ParameterInvalid: `value` is not an object.
    """
    if not isinstance(value, Mapping):
        raise ParameterInvalid(at, TypeError("must be an object"))
    return cast(Mapping[str, Any], value)


def rolling_literals(parameters: Mapping[str, Any]) -> Iterator[tuple[str | None, RollingRef]]:
    """Each literal period of `parameters` a rolling reference governs, with the
    reference (`rolling_places`): `None` for a literal left out for `latest` to fill
    (`check_rolling_place`)."""
    for holder, key, ref in rolling_places(parameters):
        yield holder.get(key), ref


def derived_nodes(tree: Mapping[str, Any]) -> Iterator[Mapping[str, Any]]:
    """Every derived node of `tree`, depth first, `tree` itself first."""
    if "root" in tree:
        return
    yield tree
    for node in tree["inputs"].values():
        yield from derived_nodes(node)
