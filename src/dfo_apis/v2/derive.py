"""The derive form of route 5: the checks a derived definition must pass before it is stored.

A stored id is permanent, so every check the definition alone decides runs before the store,
in this order:

1. Bounds. A derive has at most `derive_inputs` inputs and `derive_steps` steps
   (`x-input-bounds`), else `400 request_invalid` at `/derive/inputs` or `/derive/steps`. An
   input is a dataset id, `spec_` or an old `ops_` id, or `{dataset, version}`, else `400
   request_invalid` at the input.
2. Inputs. Each input's dataset resolves as route 6 resolves a dataset id
   (`known.resolve_dataset`): an old id the id map has is replaced by its identity version 2
   id, an `ops_` id the map does not have answers `404 not_found`, an unknown id `404
   dataset_unknown` and a quarantined one `409 identity_quarantined`. The version of a fixed
   input must have a row of that dataset. A `cv_` the id map has as `pinned_cv` is replaced by
   the kept version and its dataset. Any other answers `404 dataset_unknown` at the
   input's `version`. A dataset known only by the definition row an answer stored
   (`known.Defined`) is promoted into the registry (`builds.promote_definition`) once every
   check has passed, since the stored derive names it for good.
3. Depth. A base dataset has depth 0 and a derived dataset one more than its deepest input.
   The walk reads each dataset of the tree once and stops below `derive_depth`, so a derive
   deeper than `derive_depth` answers `400 request_invalid` at the input that makes it so.
4. The definition. The canonicaliser (`v2.prepare_definition`, `derived.canonical_derived`)
   refuses a step of the wrong form, a step whose `input` or `of` names neither an input nor an
   earlier step, and a name used twice, with `400 request_invalid` at the step.
5. Roll-up. An `aggregate` step by a role at a level rolls that role's codes up to their
   ancestors, which only a summable hierarchical code system disjoint from its children allows
   (`level_axes` of the code index's declarations), and only by `sum`. Any other answers `422
   rollup_not_summable` at the level or the `operation`.

A restore of a derived definition (`{"id", "definition"}`) runs the same checks on the
definition as written, with no input replaced, since its bytes must hash to its id. An old id
among its inputs is checked as the dataset it moved to.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from dfo_spec_kit.identity import IdentityError
from pydantic import ValidationError

from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.store import Transaction
from dfo_apis.stores.specs.derived import DERIVED, column_name
from dfo_apis.stores.specs.runtime import enabled_rules
from dfo_apis.stores.specs.v2 import prepare_definition
from dfo_apis.v2.builds import promote_definition
from dfo_apis.v2.contract import input_bounds
from dfo_apis.v2.datasets import stored_definition
from dfo_apis.v2.known import DatasetMoved, Defined, Registered, resolve_dataset
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.runtime import DatasetsRuntime
from dfo_data_tools.indexes.code_index.model.types import level_axes

_SPEC_ID = r"^spec_[0-9a-f]{32}$"
_OPS_ID = r"^ops_[0-9a-f]{32}$"
_CV_ID = r"^cv_[0-9a-f]{32}$"
_FIXED = frozenset({"dataset", "version"})
_DERIVE = frozenset({"inputs", "steps"})


@dataclass(slots=True)
class _Tree:
    """What the walk of one derive has read, so it reads each dataset once: each dataset id's
    resolution and stored definition, and the datasets known only by a definition row, which
    the store promotes."""

    known: dict[str, Registered | Defined] = field(default_factory=dict)
    definitions: dict[str, dict[str, Any] | None] = field(default_factory=dict)
    defined: dict[str, Defined] = field(default_factory=dict)

    def resolve(self, tx: Transaction, dataset_id: str) -> Registered | Defined:
        """What `dataset_id` names, an old id the id map has resolved to the dataset it
        moved to."""
        if dataset_id not in self.known:
            try:
                found = resolve_dataset(tx, dataset_id)
            except DatasetMoved as moved:
                found = resolve_dataset(tx, moved.new_id)
            if isinstance(found, Defined):
                self.defined[found.id] = found
            self.known[dataset_id] = found
        return self.known[dataset_id]

    def definition(self, tx: Transaction, known: Registered | Defined) -> dict[str, Any] | None:
        """The canonical public definition of `known` (`datasets.stored_definition`)."""
        if known.id not in self.definitions:
            self.definitions[known.id] = stored_definition(tx, known)
        return self.definitions[known.id]


def derive_definition(runtime: DatasetsRuntime, derive: object) -> tuple[str, bytes]:
    """The id and canonical bytes of the derive `derive`, the body's `derive` member, with
    each old input id replaced by its identity version 2 id, after every check of the module
    docstring.

    Raises:
        ProblemError: as the module docstring lists.
    """
    pointer = "/derive"
    inputs, steps = _checked_form(derive, pointer=pointer)
    with runtime.store.transaction() as tx:
        tree = _Tree()
        resolved = {
            name: _resolved_input(tx, value, pointer=f"{pointer}/inputs/{name}", tree=tree)
            for name, value in inputs.items()
        }
    definition = {"identity_version": 2, "inputs": resolved, "steps": steps}
    dataset_id, canonical = _canonical(definition, pointer=pointer)
    _check_rollups(runtime, steps, pointer=pointer)
    _promote(runtime, tree)
    return dataset_id, canonical


def check_restored(runtime: DatasetsRuntime, definition: Mapping[str, Any]) -> None:
    """Run the checks of the module docstring on the restored derived `definition` as
    written: bounds, inputs, depth and roll-up. The canonicaliser and the id check run where
    the restore is stored.

    Raises:
        ProblemError: as the module docstring lists, at `/definition`.
    """
    pointer = "/definition"
    members = {key: value for key, value in definition.items() if key != "identity_version"}
    inputs, steps = _checked_form(members, pointer=pointer)
    with runtime.store.transaction() as tx:
        tree = _Tree()
        for name, value in inputs.items():
            _resolved_input(tx, value, pointer=f"{pointer}/inputs/{name}", tree=tree)
    _check_rollups(runtime, steps, pointer=pointer)
    _promote(runtime, tree)


def _checked_form(derive: object, *, pointer: str) -> tuple[dict[str, Any], list[Any]]:
    """`derive`'s inputs and steps, within the contract's bounds."""
    if not isinstance(derive, dict):
        raise _invalid("A derive is a JSON object of inputs and steps.", pointer=pointer)
    if extra := sorted(frozenset(derive) - _DERIVE):
        raise _invalid("A derive has inputs and steps.", pointer=f"{pointer}/{extra[0]}")
    inputs, steps = derive.get("inputs"), derive.get("steps")
    bounds = input_bounds()
    if not isinstance(inputs, dict) or not inputs:
        raise _invalid("The inputs are a JSON object of named inputs.", pointer=f"{pointer}/inputs")
    if len(inputs) > bounds["derive_inputs"]:
        raise _invalid(
            f"A derive takes at most {bounds['derive_inputs']} inputs.",
            pointer=f"{pointer}/inputs",
        )
    if not isinstance(steps, list) or not steps:
        raise _invalid("The steps are a list of at least one step.", pointer=f"{pointer}/steps")
    if len(steps) > bounds["derive_steps"]:
        raise _invalid(
            f"A derive takes at most {bounds['derive_steps']} steps.", pointer=f"{pointer}/steps"
        )
    for name, value in inputs.items():
        if not _input_form(value):
            raise _invalid(
                "An input is a dataset id or {dataset, version}.",
                pointer=f"{pointer}/inputs/{name}",
            )
    return inputs, steps


def _input_form(value: object) -> bool:
    if isinstance(value, str):
        return _dataset_id_form(value)
    return (
        isinstance(value, dict)
        and frozenset(value) == _FIXED
        and isinstance(value["dataset"], str)
        and _dataset_id_form(value["dataset"])
        and isinstance(value["version"], str)
        and re.fullmatch(_CV_ID, value["version"]) is not None
    )


def _dataset_id_form(value: str) -> bool:
    return bool(re.fullmatch(_SPEC_ID, value) or re.fullmatch(_OPS_ID, value))


def _resolved_input(tx: Transaction, value: object, *, pointer: str, tree: _Tree) -> object:
    """The input `value` as it is stored, an old dataset id replaced by its identity version 2
    id and a mapped `cv_` by its kept version, after the input's existence and its depth are
    checked."""
    if isinstance(value, str):
        known = _known(tx, value, pointer=pointer, tree=tree)
        _check_depth(tx, known, pointer=pointer, tree=tree)
        return known.id
    assert isinstance(value, dict)
    known = _known(tx, value["dataset"], pointer=f"{pointer}/dataset", tree=tree)
    dataset_id, version_id = _fixed_version(
        tx, dataset_id=known.id, version_id=value["version"], pointer=f"{pointer}/version"
    )
    if dataset_id != known.id:
        known = _known(tx, dataset_id, pointer=f"{pointer}/dataset", tree=tree)
    _check_depth(tx, known, pointer=pointer, tree=tree)
    return {"dataset": known.id, "version": version_id}


def _known(tx: Transaction, dataset_id: str, *, pointer: str, tree: _Tree) -> Registered | Defined:
    """What `dataset_id` names, an old id the id map has resolved to the dataset it moved to.

    Raises:
        ProblemError: `404 not_found` for an `ops_` id the map does not have, `404
            dataset_unknown` for an unknown id, at `pointer`.
    """
    if re.fullmatch(_OPS_ID, dataset_id) and v2_versions.get_id_mapping(tx, dataset_id) is None:
        raise ProblemError("not_found", detail=f"No dataset {dataset_id}.", pointer=pointer)
    try:
        return tree.resolve(tx, dataset_id)
    except ProblemError as problem:
        problem.pointer = pointer
        raise


def _fixed_version(
    tx: Transaction, *, dataset_id: str, version_id: str, pointer: str
) -> tuple[str, str]:
    """The dataset and version a fixed input names: `version_id` when it has a row of
    `dataset_id`, else the version the id map keeps for it, with that version's dataset.

    Raises:
        ProblemError: `404 dataset_unknown` at `pointer` for any other version.
    """
    version = v2_versions.get_version(tx, version_id)
    if version is not None and version.dataset_id == dataset_id:
        return dataset_id, version_id
    mapping = v2_versions.get_id_mapping(tx, version_id)
    kept = None if mapping is None else v2_versions.get_version(tx, mapping.new_id)
    if kept is not None:
        return kept.dataset_id, kept.version_id
    raise ProblemError(
        "dataset_unknown",
        detail=f"Version {version_id} of {dataset_id} is not stored.",
        pointer=pointer,
    )


def _check_depth(
    tx: Transaction, known: Registered | Defined, *, pointer: str, tree: _Tree
) -> None:
    """Refuse an input whose depth makes the derive deeper than `derive_depth`."""
    limit = input_bounds()["derive_depth"]
    if _depth(tx, known, tree=tree, budget=limit) >= limit:
        raise _invalid(
            f"Derived inputs nest to a depth of at most {limit}, and {known.id} is derived "
            f"{limit} deep or more.",
            pointer=pointer,
        )


def _depth(tx: Transaction, known: Registered | Defined, *, tree: _Tree, budget: int) -> int:
    """The depth of `known`, or `budget` when it is at least that deep. The walk reads no
    level below `budget`."""
    if budget == 0:
        return 0
    definition = tree.definition(tx, known)
    if definition is None or "inputs" not in definition:
        return 0
    deepest = 0
    for value in definition["inputs"].values():
        inner = tree.resolve(tx, value if isinstance(value, str) else value["dataset"])
        deepest = max(deepest, _depth(tx, inner, tree=tree, budget=budget - 1))
        if deepest == budget - 1:
            break
    return 1 + deepest


def _canonical(definition: Mapping[str, Any], *, pointer: str) -> tuple[str, bytes]:
    """The id and canonical bytes of the derived `definition`.

    Raises:
        ProblemError: `400 request_invalid` at the step or input the canonicaliser refuses.
    """
    _check_references(definition, pointer=pointer)
    try:
        DERIVED.validate_python(definition, strict=True)
    except ValidationError as error:
        location = error.errors()[0]["loc"]
        at = "/".join(str(part) for part in location[:2])
        raise _invalid(
            "The derive does not match the derived definition schema.",
            pointer=f"{pointer}/{at}" if at else pointer,
        ) from None
    try:
        return prepare_definition(definition, rules=enabled_rules())
    except IdentityError as exc:
        raise _invalid(str(exc), pointer=pointer) from None


def _check_references(definition: Mapping[str, Any], *, pointer: str) -> None:
    """Refuse a step that names neither an input nor an earlier step, and a name used twice,
    at the step's member."""
    available = set(definition["inputs"])
    for index, step in enumerate(definition["steps"]):
        at = f"{pointer}/steps/{index}"
        if not isinstance(step, dict):
            raise _invalid("A step is a JSON object.", pointer=at)
        for member in ("input", "of"):
            name = step.get(member)
            if isinstance(name, str) and name not in available:
                raise _invalid(
                    f"{member} names {name!r}, which is neither an input nor an earlier step.",
                    pointer=f"{at}/{member}",
                )
        name = step.get("as")
        if isinstance(name, str):
            if name in available:
                raise _invalid(f"{name!r} names an input or step already.", pointer=f"{at}/as")
            available.add(name)


def _check_rollups(runtime: DatasetsRuntime, steps: Sequence[Any], *, pointer: str) -> None:
    """Refuse an `aggregate` step by a role at a level that cannot be rolled up, as the module
    docstring's step 5 says."""
    levelled = [
        (index, step)
        for index, step in enumerate(steps)
        if step.get("op") == "aggregate" and any(_is_level(item) for item in _by_items(step))
    ]
    if not levelled:
        return
    aliases = enabled_rules().aliases
    with runtime.request_scope():
        allowed = level_axes(runtime.definition_deps().code_index.declarations)
    for index, step in levelled:
        at = f"{pointer}/steps/{index}"
        by = step["by"]
        for position, item in enumerate(_by_items(step)):
            if not isinstance(item, dict) or not _is_level(item):
                continue
            role = column_name(item["role"], aliases)
            if role not in allowed:
                raise ProblemError(
                    "rollup_not_summable",
                    detail=(
                        f"{item['role']} has no code hierarchy whose codes add up to their "
                        f"ancestors. Roles that roll up by level: {', '.join(sorted(allowed))}."
                    ),
                    pointer=f"{at}/by/{position}" if isinstance(by, list) else f"{at}/by",
                )
        if step.get("operation", "sum") != "sum":
            raise ProblemError(
                "rollup_not_summable",
                detail="A role at a level rolls its codes up by sum alone.",
                pointer=f"{at}/operation",
            )


def _by_items(step: Mapping[str, Any]) -> list[object]:
    by = step.get("by")
    return by if isinstance(by, list) else [by]


def _is_level(item: object) -> bool:
    return isinstance(item, dict) and "level" in item and isinstance(item.get("role"), str)


def _promote(runtime: DatasetsRuntime, tree: _Tree) -> None:
    """Register each dataset of the tree known only by a definition row."""
    for defined in tree.defined.values():
        promote_definition(runtime, defined)


def _invalid(detail: str, *, pointer: str) -> ProblemError:
    return ProblemError("request_invalid", detail=detail, pointer=pointer)


__all__ = ["check_restored", "derive_definition"]
