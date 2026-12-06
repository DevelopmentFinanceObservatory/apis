"""The parties an identity's `role_classes` restrict a flow side to.

An identity's `role_classes` maps a flow role to party classes, for example
`{"origin": ["official"]}`: that side reads the parties of those classes alone. The classes
are the `PartyClass` values the code index gives the parties a dataset publishes on the side
(`CodeIndex.side_classes`). A class no table of the identity's dataset serves on the side
refuses (`RoleClassUnserved`), as an unserved provenance ref does.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from typing import TYPE_CHECKING

from code_index.composites import provenance_datasets
from code_index.shared import per_index
from dfo_platform.roles import role_key_axis

if TYPE_CHECKING:
    from code_index.query import CodeIndex
    from code_index.types import RoleAxis


class RoleClassUnserved(ValueError):
    """`role_classes` names a role that is not a flow side, or a class the dataset's tables
    do not serve on the role's side. `role` is the key the identity names."""

    def __init__(self, message: str, *, role: str) -> None:
        super().__init__(message)
        self.role = role


@per_index
def _parties_by_side_class(index: CodeIndex) -> dict[tuple[RoleAxis, str, str], tuple[str, ...]]:
    """The parties, totals aside, each dataset publishes on each flow axis, by axis, dataset
    and class, sorted."""
    held: dict[tuple[RoleAxis, str, str], list[str]] = defaultdict(list)
    for party in index.parties.values():
        for dataset, axis in party.published:
            kind = party.kind_in(dataset)
            party_class = party.class_of(kind)
            if kind != "total" and party_class is not None:
                held[axis, dataset, party_class].append(party.dcid)
    return {side: tuple(sorted(dcids)) for side, dcids in held.items()}


def class_members(
    index: CodeIndex, *, axis: RoleAxis, datasets: Collection[str], classes: Collection[str]
) -> tuple[str, ...]:
    """The parties of `classes` one of `datasets` publishes on `axis`, totals aside, sorted.
    A declared composite among `datasets` reads as its component tables."""
    by_side = _parties_by_side_class(index)
    tables = {table for dataset in datasets for table in provenance_datasets(dataset)}
    return tuple(
        sorted(
            {
                dcid
                for table in tables
                for party_class in classes
                for dcid in by_side.get((axis, table, party_class), ())
            }
        )
    )


def role_class_members(
    index: CodeIndex, role_classes: Mapping[str, Sequence[str]], *, dataset: str
) -> dict[RoleAxis, tuple[str, ...]]:
    """The parties each role `role_classes` names reads on `dataset`'s tables, by the flow
    axis the role names (`class_members`).

    Raises `RoleClassUnserved` where a key names no flow side, or a class is one none of the
    tables serves on the side (`CodeIndex.side_classes`)."""
    tables = provenance_datasets(dataset)
    members: dict[RoleAxis, tuple[str, ...]] = {}
    for role, classes in role_classes.items():
        axis = role_key_axis(role)
        if axis is None:
            raise RoleClassUnserved(
                f"role_classes names {role!r}, which is no flow side", role=role
            )
        served = {cls for table in tables for cls in index.side_classes.get((axis, table), ())}
        unserved = sorted(set(classes) - served)
        if unserved:
            raise RoleClassUnserved(
                f"role_classes[{role!r}] names {', '.join(map(repr, unserved))}, which "
                f"{dataset!r} does not serve on its {axis} side (it serves "
                f"{', '.join(sorted(served)) or 'no class'})",
                role=role,
            )
        members[axis] = class_members(index, axis=axis, datasets=tables, classes=classes)
    return members
