"""What a dataset of the members of a group leaves out of the group's published total.

The OECD counts aid that it gives to a region without a country, such as "Africa, unallocated by
country (DAC)", in its total for the region. A definition that lists the countries of the region has
none of it, and its sum is short of the total. The answer to a question says so in
`members_left_out`. A version says it by the same rule (`party_lists.residuals_left_out`), so it
stays with the figures that a reader opens, cites or downloads.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from typing import Any

from dfo_apis.stores.specs.definition import ENGINE_ROLES
from dfo_data_tools.description.words.party_lists import named_group, residuals_left_out
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.materialise.vocabulary.named_members import members_text
from dfo_data_tools.platform.vocabulary.roles import role_key_axis

MEMBERS_LEFT_OUT = "members_left_out"


def members_left_out(
    definition: Mapping[str, Any], *, index: CodeIndex, datasets: Collection[str]
) -> dict[str, tuple[str, ...]]:
    """By role of the public base `definition`, the residual members that one of `datasets`, the
    sources of its rows, counts in its total of the group that the role lists, and the role has not.
    A role that lists no group, or all of its total, has no entry, and neither has a measure that is
    divided by something, whose figures have no sum."""
    if (definition.get("shape") or {}).get("measurement_denominator"):
        return {}
    found: dict[str, tuple[str, ...]] = {}
    for role, refs in (definition.get("roles") or {}).items():
        axis = role_key_axis(ENGINE_ROLES.get(role, role))
        if axis is None:
            continue
        group = named_group(refs, axis=axis, index=index, datasets=datasets)
        if group is not None and (
            left := residuals_left_out(group, refs, axis=axis, index=index, datasets=datasets)
        ):
            found[role] = left
    return found


def left_out_text(params: Mapping[str, Any], *, of: str) -> str:
    """The sentence about the members in `params` that `of`, the data served, has not."""
    return (
        f"The published total of this group also counts {members_text(params)}. "
        f"These amounts are not in {of}, so its sum is lower than that total."
    )


def members_left_out_cautions(
    left_out: Mapping[str, Collection[str]], *, label: Callable[[str], str]
) -> list[dict[str, object]]:
    """The warning of each role in `left_out` (`members_left_out`), its members named by `label`."""
    cautions: list[dict[str, object]] = []
    for role, refs in left_out.items():
        params = {
            "members": [{"id": ref, "label": label(ref)} for ref in refs],
            "count": len(refs),
            "role": role,
        }
        cautions.append(
            {
                "code": MEMBERS_LEFT_OUT,
                "severity": "warn",
                "detail": left_out_text(params, of="this dataset"),
                "params": params,
            }
        )
    return cautions


__all__ = ["MEMBERS_LEFT_OUT", "left_out_text", "members_left_out", "members_left_out_cautions"]
