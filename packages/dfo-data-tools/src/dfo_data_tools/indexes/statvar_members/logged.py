"""A posted five-tuple is the caller's text, which logs must not contain, so a value is logged only
where the code index states it.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Final

from dfo_data_tools.indexes.statvar_members.types import FIVE_TUPLE_MEMBERS, FiveTuple

UNINDEXED: Final = "unindexed"


def logged_five_tuple(five_tuple: FiveTuple) -> FiveTuple:
    """`five_tuple` with unindexed values replaced by `UNINDEXED`.

    Raises:
        ReleaseNotBound: no graph release is bound.
    """
    # Imported here so the package imports without the release packages.
    from dfo_data_tools.indexes.binding.release import current_views

    indexed = current_views().code_index.five_tuple_values
    return replace(
        five_tuple,
        **{
            member: UNINDEXED
            for member in FIVE_TUPLE_MEMBERS
            if (value := getattr(five_tuple, member)) is not None and value not in indexed[member]
        },
    )
