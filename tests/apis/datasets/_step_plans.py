"""The plan of a tree of steps stated as tests state them: `{verb, arguments, inputs}` over
dataset roots, with the keys of a two-sided verb as `on`."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from dfo_analysis_engine.spec.op_spec import Verb
from dfo_apis.datasets.analysis.builds.plan import CalculationPlan, Call, Read, compute_plan
from dfo_apis.datasets.analysis.runner.computing import Computed, compute_analysis
from dfo_apis.datasets.analysis.runner.requests import (
    SLOTS,
    DatasetRoot,
    DerivedRoot,
    ResolvedRoot,
    RootSource,
)


@dataclass(frozen=True, kw_only=True)
class RootRead(Read):
    """The read of a dataset root in the rendering it states."""

    root: DatasetRoot


class PlanSource:
    """The root source `source` as a plan reads it: each `RootRead` at the version it names."""

    def __init__(self, source: RootSource[Any]) -> None:
        self._source = source

    def __getattr__(self, name: str) -> Any:
        return getattr(self._source, name)

    def resolve_read(self, read: RootRead) -> ResolvedRoot:
        return self._source.resolve(read.root, latest=False)


def _read(root: Mapping[str, Any]) -> RootRead:
    named = DatasetRoot.model_validate(root)
    return RootRead(dataset_id=named.spec_id, version_id=named.content_version, root=named)


def _call(node: Mapping[str, Any]) -> Call | Read:
    if "verb" not in node:
        return _read(node)
    verb = Verb(node["verb"])
    parameters = copy.deepcopy(dict(node["arguments"]))
    if verb in (Verb.SHARE_OF, Verb.QUOTIENT_OF, Verb.JOIN) and "on" in parameters:
        on = parameters.pop("on")
        keys = dict(on) if isinstance(on, Mapping) else {word: word for word in on}
        lists, pairs = (
            ("join_keys", "right_keys") if verb is Verb.JOIN else ("numerator_by", "denominator_by")
        )
        parameters[lists] = sorted({*parameters.get(lists, ()), *keys})
        if verb is not Verb.JOIN or any(key != value for key, value in keys.items()):
            parameters[pairs] = {**parameters.get(pairs, {}), **keys}
    sides = node["inputs"]
    # A two-sided verb over one input reads it as its first frame.
    slots = SLOTS[verb] if "other" in sides else ("frame_ref",)
    inputs = {
        slot: _call(sides[side])
        for side, slot in zip(("data", "other"), slots, strict=False)
        if slot is not None
    }
    return Call(verb=verb, parameters=parameters, inputs=inputs)


def step_plan(
    tree: Mapping[str, Any], *, anchor_roots: Sequence[Mapping[str, Any]] = ()
) -> CalculationPlan:
    """The plan of `tree`, its latest period taken over `anchor_roots` as well."""
    top = _call(tree)
    assert isinstance(top, Call)
    return CalculationPlan(top=top, anchors=tuple(_read(root) for root in anchor_roots))


def computed(
    tree: Mapping[str, Any],
    *,
    source: RootSource[Any],
    anchor_roots: Sequence[Mapping[str, Any]] = (),
    latest: bool = False,
    **options: Any,
) -> Computed[Any]:
    """`tree` computed over `source`: a tree of steps by its plan, and a stored frame's pair by
    its recipe, which `latest` reads over the newest versions of its roots."""
    if "verb" not in tree:
        derived = DerivedRoot.model_validate(tree)
        return compute_analysis(derived, source=source, latest=latest, **options)
    assert not latest, "a plan reads the versions it names"
    plan = step_plan(tree, anchor_roots=anchor_roots)
    return compute_plan(plan, source=PlanSource(source), **options)
