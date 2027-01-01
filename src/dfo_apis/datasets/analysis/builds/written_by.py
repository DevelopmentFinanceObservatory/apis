"""Which step of a definition wrote the rows under each id of a calculation's frame. The id of a
two-sided step can rest on the engine's version, so the definition alone does not give it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from dfo_apis.datasets.analysis.builds.tree import verb_of
from dfo_apis.datasets.analysis.runner.requests import SLOTS

_WRITING = frozenset({"compare", "sum_of", "share_of", "quotient_of"})


def written_by(steps: Sequence[Mapping[str, Any]], tree: Mapping[str, Any]) -> dict[str, str]:
    """Empty where the tree is not of those steps, one node for each."""
    by_name = {step["as"]: step for step in steps}
    found: dict[str, str] = {}

    def walk(name: str, node: Mapping[str, Any]) -> bool:
        step = by_name.get(name)
        if step is None or "root" in node:
            return step is None and "root" in node
        verb = verb_of(step)
        if node["op_spec"]["verb"] != verb:
            return False
        if verb in _WRITING:
            found[node["frame"]["spec_id"]] = name
        slots = zip(("input", "of"), SLOTS[verb], strict=True)
        return all(walk(step[side], node["inputs"][slot]) for side, slot in slots if slot)

    return found if walk(steps[-1]["as"], tree) else {}


__all__ = ["written_by"]
