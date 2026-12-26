"""Read the replay inputs of an exact, certified archive frame."""

from collections.abc import Mapping
from typing import Any

from dfo_analysis_engine.run.evaluate import op_specs_parse
from dfo_analysis_engine.spec.frame_ref import FrameRef
from dfo_apis.datasets.analysis.recipes.forms import PINNED_FILE, ROOT_RECORD_MEMBERS
from dfo_apis.datasets.analysis.recipes.root_options import READ_OPTIONS, ROOT_MINT_OPTIONS
from dfo_apis.datasets.models.recipe import MAX_STEPS, Recipe
from dfo_apis.stores.database.store import Transaction
from dfo_apis.v2.problems import ProblemError

_ROOT_FIELDS = {
    *ROOT_RECORD_MEMBERS,
    PINNED_FILE,
    READ_OPTIONS,
    "rendering_shared",
    "stat_var_count",
}
_SCOPE_FIELDS = {"entities", "window", "facets"}


def read_saved_recipe(
    tx: Transaction, *, dataset_id: str, version_id: str
) -> dict[str, Any] | None:
    """Return the replay data, with private store metadata excluded. The caller has certified
    this pair in the same snapshot.
    """
    row = tx.fetch_one(
        "SELECT recipe, normal_form_hash, replay_key FROM datasets.frame_recipe "
        "WHERE subject_id = %s AND content_version = %s",
        (dataset_id, version_id),
    )
    if row is None:
        return None
    try:
        recipe = Recipe.model_validate(row["recipe"])
        tree = _tree(recipe.tree, roots=len(recipe.roots), depth=0)
        if (
            recipe.normal_form_hash != row["normal_form_hash"]
            or recipe.replay_key != row["replay_key"]
            or not op_specs_parse(tree)
        ):
            raise ValueError("Invalid recipe")
        return {
            **recipe.model_dump(mode="json", exclude={"roots", "tree"}, exclude_none=True),
            "tree": tree,
            "roots": [_root(root) for root in recipe.roots],
            "anchor": None if recipe.anchor is None else recipe.anchor.model_dump(mode="json"),
            "left_out": None
            if recipe.left_out is None
            else recipe.left_out.model_dump(mode="json"),
        }
    except (AttributeError, KeyError, TypeError, ValueError):
        raise ProblemError(
            "service_unavailable", detail="The saved recipe could not be read."
        ) from None


def _root(record: Any) -> dict[str, Any]:
    root = {field: record[field] for field in _ROOT_FIELDS if field in record}
    for key in ("frame", "dataset"):
        root[key] = FrameRef.model_validate(root[key]).model_dump(mode="json")
    for key in ("options", READ_OPTIONS):
        if key in root and root[key] is not None:
            root[key] = {
                field: value for field, value in root[key].items() if field in ROOT_MINT_OPTIONS
            }
    scope = root.get("scope")
    if scope is not None and (not isinstance(scope, Mapping) or scope.keys() - _SCOPE_FIELDS):
        raise ValueError("Invalid recipe scope")
    return root


def _tree(node: Any, *, roots: int, depth: int) -> dict[str, Any]:
    if depth > MAX_STEPS:
        raise ValueError("Too many recipe steps")
    frame = {}
    if "frame" in node:
        frame["frame"] = FrameRef.model_validate(node["frame"]).model_dump(mode="json")
    if "root" in node:
        index = node["root"]
        if type(index) is not int or not 0 <= index < roots:
            raise ValueError("Invalid recipe root")
        return {**frame, "root": index}
    op = node["op_spec"]
    result = {
        **frame,
        "op_spec": {
            "identity_version": op["identity_version"],
            "verb": op["verb"],
            "frame_ref": FrameRef.model_validate(op["frame_ref"]).model_dump(mode="json"),
            "parameters": op["parameters"],
        },
        "inputs": {
            slot: _tree(child, roots=roots, depth=depth + 1)
            for slot, child in node["inputs"].items()
        },
    }
    if "anchor_roots" in node:
        result["anchor_roots"] = [
            _tree(child, roots=roots, depth=depth + 1) for child in node["anchor_roots"]
        ]
    return result
