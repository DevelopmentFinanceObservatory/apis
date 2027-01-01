"""The parties a base definition says nothing of, and how a calculation reads their rows.

A version serves them as published, group totals among them. A calculation adds, ranks or divides
rows, so it leaves those totals out. This reading is hashed into the derived version's id.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, cast

from dfo_apis.datasets.frames.party_totals import open_party_roles
from dfo_apis.stores.database.v2_versions import Version
from dfo_data_tools.materialise.reads.enrichment import is_party_role
from dfo_data_tools.platform.vocabulary.roles import RoleAxis, role_key_axis


def unstated_parties(
    version: Version, *, definition: Callable[[], Mapping[str, Any] | None]
) -> tuple[str, ...]:
    """The party roles of a base `version` that its definition says nothing of and that have several
    parties. None for a derived version or a dataset built without party totals.
    """
    if version.inputs:
        return ()
    dimensions = cast("list[Mapping[str, Any]]", version.facts.get("dimensions") or [])
    several = [
        str(dimension["name"])
        for dimension in dimensions
        if is_party_role(str(dimension["name"])) and dimension.get("count", 0) > 1
    ]
    if not several or (stated := definition()) is None or stated.get("party_totals") == "left_out":
        return ()
    # A public definition binds parties in `roles`, a version 1 one in `entities`.
    bound = stated.get("roles") or stated.get("entities") or {}
    kept = parties_read_with_totals(stated)
    return tuple(
        role
        for role in open_party_roles({"entities": bound}, several)
        if role_key_axis(role) not in kept
    )


def parties_read_with_totals(definition: Mapping[str, Any]) -> frozenset[RoleAxis]:
    if definition.get("party_totals") != "kept":
        return frozenset()
    axes = map(role_key_axis, definition.get("open_roles") or ())
    return frozenset(axis for axis in axes if axis is not None)


__all__ = ["parties_read_with_totals", "unstated_parties"]
