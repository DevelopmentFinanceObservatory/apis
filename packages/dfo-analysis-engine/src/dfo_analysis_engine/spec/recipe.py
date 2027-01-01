"""A derived frame's recipe, the tree of op-specs down to its root datasets, and its hashes.

The normal form drops what a replay on newer data changes. `normal_form_hash` names the definition,
by which a card is drawn. `replay_key` names one computation of it, which a replay works out before
it runs.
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
"""The form apis' v1 API stored. The two hashes leave `schema_version` out, so it moves neither."""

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
    return {"spec_id": ref.spec_id, "content_version": ref.content_version}


def input_slots(op_spec: Mapping[str, Any]) -> list[tuple[str, Mapping[str, Any]]]:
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
    """In a stored recipe this is corruption, and for a caller's request `op_spec_invalid`."""


def parse_rolling_ref(value: object, *, at: str) -> RollingRef | None:
    if not isinstance(value, Mapping):
        return None
    try:
        return RollingRef.model_validate(value)
    except ValidationError as exc:
        raise RollingRefInvalid(at, exc) from exc


def _overlay_refs(parameters: Mapping[str, Any]) -> Iterator[tuple[str, RollingRef]]:
    overlay = parameters.get(_ROLLING)
    if not isinstance(overlay, Mapping):
        return
    for name, value in overlay.items():
        if (ref := parse_rolling_ref(value, at=f"{_ROLLING}.{name}")) is not None:
            yield name, ref


def _normal_predicates(predicates: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Predicates without their rolling `value`, re-sorted by RFC 8785 bytes, the order an op-spec
    keeps them in.
    """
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
    if "root" in tree:
        return []
    entries = tree["op_spec"]["parameters"].get(_LEAVE_OUT) or ()
    inputs = tree["inputs"]
    return [
        *(entry.get(_COVERED) for entry in entries),
        *(covered for slot in sorted(inputs) for covered in left_out_coverage(inputs[slot])),
    ]


def normal_form_hash(normal: Mapping[str, Any]) -> str:
    return _digest(
        {"identity_version": NORMAL_FORM_IDENTITY_VERSION, "recipe": normal},
        prefix=NORMAL_FORM_HASH_PREFIX,
    )


def root_identity(dataset: Mapping[str, str], *, enrichment_stamp: str | None) -> dict[str, str]:
    """A root's identity. apis keeps `content_version` across a change of party kinds, so the
    enrichment stamp is what tells two frames of one version apart.
    """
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
    """`root_datasets` are `root_identity` values in the recipe's `roots` order.

    A tree computed by several engine builds lists each, so no replay under one build has its key.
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
    """Each literal a rolling reference governs, as the object containing it, its key and the
    reference.
    """
    for name, ref in _overlay_refs(parameters):
        yield parameters, name, ref
    for index, predicate in _predicates(parameters):
        at = f"predicates.{index}.{_ROLLING}"
        if (ref := parse_rolling_ref(predicate.get(_ROLLING), at=at)) is not None:
            yield predicate, "value", ref


def _predicates(parameters: Mapping[str, Any]) -> Iterator[tuple[int, Any]]:
    """Predicates that are objects, with their index. The op-spec model refuses the others."""
    predicates = parameters.get("predicates")
    if predicates is None:
        return
    if isinstance(predicates, str | bytes) or not isinstance(predicates, Sequence):
        raise ParameterInvalid("predicates", TypeError("must be a list of objects"))
    for index, predicate in enumerate(predicates):
        if isinstance(predicate, Mapping):
            yield index, predicate


def check_rolling_entries(tree: object) -> None:
    """Parse every rolling entry of a stored recipe's `tree` before anything walks it.

    Raises:
        ParameterInvalid: a malformed node, predicate or entry.
    """
    _check_node(tree, at="tree")


def _check_node(node: object, *, at: str) -> None:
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
    """Refuse a rolling place a walk cannot read."""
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
    if not isinstance(value, Mapping):
        raise ParameterInvalid(at, TypeError("must be an object"))
    return cast(Mapping[str, Any], value)


def rolling_literals(parameters: Mapping[str, Any]) -> Iterator[tuple[str | None, RollingRef]]:
    for holder, key, ref in rolling_places(parameters):
        yield holder.get(key), ref


def derived_nodes(tree: Mapping[str, Any]) -> Iterator[Mapping[str, Any]]:
    if "root" in tree:
        return
    yield tree
    for node in tree["inputs"].values():
        yield from derived_nodes(node)
