from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from dfo_apis.search.families.series.member_facts import MemberFacts


def _bind_aware_order(
    svs: list[str],
    member_facts: Mapping[str, MemberFacts],
    bound_values: dict[str, list[str]],
) -> list[str]:
    """Rank explicit bound-property matches first, preserving order within ties.

    Shared by probe ordering and representative selection. Reads constraints
    through ``MemberFacts`` so recall- and index-sourced members rank alike.
    """
    if not bound_values:
        return list(svs)
    return sorted(
        svs,
        key=lambda sv: (
            -sum(1 for prop in bound_values if prop in member_facts[sv].read_constraints())
        ),
    )
