"""What a dataset of the members of a group leaves out of the group's published total, such as aid
"unallocated by country", so that the version states the same shortfall as the answer.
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
    """By role of the public base `definition`, the residual members that the group's published
    total counts and the role lacks. A divided measure has none, as its figures have no sum.
    """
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
    return (
        f"The published total of this group also counts {members_text(params)}. "
        f"These amounts are not in {of}, so its sum is lower than that total."
    )


def members_left_out_cautions(
    left_out: Mapping[str, Collection[str]], *, label: Callable[[str], str]
) -> list[dict[str, object]]:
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
