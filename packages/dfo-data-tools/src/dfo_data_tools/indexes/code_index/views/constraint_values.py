"""Whether a `StatVar`'s constraint value identifies a resolved graph node. The export and the
schema check use one test, so the check predicts the refusal.
"""

from __future__ import annotations

from collections.abc import Collection
from typing import Final, Literal

PROVISIONAL_NODE: Final[str] = "ProvisionalNode"
type ConstraintValueFault = Literal["not_held", "untyped", "provisional"]


def constraint_value_fault(types: Collection[str] | None) -> ConstraintValueFault | None:
    """Why a constraint value's node is unresolved, or `None`.

    `types` is `None` when the graph has no node. `UNRESOLVED_NODE` counts as no type, so filtered
    and unfiltered values both work. `ProvisionalNode` beside a real type is resolved.
    """
    from dfo_data_tools.platform.vocabulary.arc_markers import UNRESOLVED_NODE

    if types is None:
        return "not_held"
    distinct = set(types) - {UNRESOLVED_NODE}
    if not distinct:
        return "untyped"
    if distinct == {PROVISIONAL_NODE}:
        return "provisional"
    return None
