"""Whether a set of `StatVar` rows reads a code the query names, by the code or a descendant.

Recall, rival refusal and family election share this one rule.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from collections.abc import Set as AbstractSet

from dfo_data_tools.indexes.code_index.model.query import CodeIndex


def carried_values(
    constraints: Iterable[Mapping[str, str]], axes: Mapping[str, str | None] | None = None
) -> dict[str, frozenset[str]]:
    values: dict[str, set[str]] = {}
    for row in constraints:
        for prop, value in row.items():
            values.setdefault(prop, set()).add(value)
    for prop, value in (axes or {}).items():
        if value:
            values.setdefault(prop, set()).add(value)
    return {prop: frozenset(held) for prop, held in values.items()}


def reads_code(
    carried: Mapping[str, AbstractSet[str]], code_system: str, code_dcid: str, *, index: CodeIndex
) -> bool:
    held = carried.get(code_system)
    return bool(held) and not held.isdisjoint(index.descendants(code_dcid))
