"""What a log line may state of a five-tuple a caller can post.

A posted identity's five-tuple members are the caller's text, which logs do not hold. A member
is named only where the bound release's code index states it."""

from __future__ import annotations

from dataclasses import replace
from typing import Final

from dfo_data_tools.indexes.statvar_members.types import FIVE_TUPLE_MEMBERS, FiveTuple

UNINDEXED: Final = "unindexed"


def logged_five_tuple(five_tuple: FiveTuple) -> FiveTuple:
    """`five_tuple` with each member no StatVar of the code index states there replaced by
    `UNINDEXED`. An absent member stays absent.

    Raises:
        dfo_data_tools.indexes.binding.release.ReleaseNotBound: no graph release is bound.
    """
    # Imported here so `dfo_data_tools.indexes.statvar_members` imports without the release
    # packages.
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
