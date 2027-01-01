"""The kinds of entity each flow role takes, and the check that refuses any other kind.

Kinds derive from the code index's parties, so no table names them and an axis with no parties is
not judged. Search and the Datasets mint both run `check_role_kinds` before building, and a first
answer binds a place only where `role_takes` allows it, so it never binds what a resubmit refuses.
Import `entity_resolution` where used, so importing `datasets_api` loads no resolvekit.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Protocol

from dfo_data_tools.indexes.code_index.model.shared import per_index
from dfo_data_tools.indexes.code_index.model.types import ANY_DATASET
from dfo_data_tools.platform.vocabulary.roles import (
    FlowFamily,
    RoleAxis,
    role_key_axis,
    role_wording,
)

if TYPE_CHECKING:
    from dfo_data_tools.indexes.code_index.model.query import CodeIndex
    from dfo_data_tools.indexes.entity_resolution.types import Kind

TYPE_OF = "typeOf"

_KIND_PHRASES: Mapping[Kind, str] = {
    "country": "a country",
    "organisation": "an organisation",
    "group": "a group of countries",
    "continent": "a continent",
    "subregion": "a subregion",
    "continental_union": "a continental union",
    "aggregate": "an aggregate of other parties",
    "place_other": "a place other than a country or region",
    "stat_var": "a statistical variable",
    "code_system": "a code system",
    "code": "a classification code",
    "unit": "a unit",
    "source": "a source",
    "dataset": "a dataset",
    "provenance": "a provenance",
    "other": "no kind of party",
}


type TypesRead = Callable[[list[str]], Mapping[str, Sequence[str] | None]]
"""`None` means the graph has no such node."""


class TypeReader(Protocol):
    def node_arcs_many(
        self, dcids: Sequence[str], *, properties: Sequence[str]
    ) -> Mapping[str, Mapping[str, tuple[str, ...]] | None]: ...


def graph_types(graph: TypeReader) -> TypesRead:
    def read(dcids: list[str]) -> Mapping[str, Sequence[str] | None]:
        arcs = graph.node_arcs_many(dcids, properties=[TYPE_OF])
        return {dcid: types_of(arcs.get(dcid)) for dcid in dcids}

    return read


def types_of(node: Mapping[str, tuple[str, ...]] | None) -> Sequence[str] | None:
    return None if node is None else node.get(TYPE_OF, ())


class RoleKindRefused(Exception):
    """An entity whose kind the flow role `role` does not take.

    `kind` is None when neither the graph nor the membership policy lists the entity.
    """

    def __init__(
        self,
        *,
        role: str,
        axis: RoleAxis,
        dcid: str,
        kind: Kind | None,
        allowed: Sequence[Kind],
        family: FlowFamily | None,
    ) -> None:
        self.role = role
        self.axis = axis
        self.dcid = dcid
        self.kind = kind
        self.allowed = tuple(allowed)
        noun = role_wording(family).noun(axis).singular
        if kind is None:
            message = f"{dcid} is not in the graph."
        else:
            phrases = [_KIND_PHRASES[k] for k in self.allowed]
            message = f"{dcid} is {_KIND_PHRASES[kind]}; a {noun} is {_either(phrases)}."
        super().__init__(message)


def _either(phrases: Sequence[str]) -> str:
    if len(phrases) <= 2:
        return " or ".join(phrases)
    return f"{', '.join(phrases[:-1])}, or {phrases[-1]}"


@per_index
def role_kinds(code_index: CodeIndex) -> Mapping[RoleAxis, frozenset[Kind]]:
    from dfo_data_tools.indexes.entity_resolution.shared import shared_membership_policy
    from dfo_data_tools.indexes.entity_resolution.types import entity_kind

    policy = shared_membership_policy()
    party_kinds = frozenset(
        entity_kind((graph_type,))
        for graph_type, kind in code_index.party_types.items()
        if kind == "party"
    )
    kinds: dict[RoleAxis, set[Kind]] = {"origin": set(), "destination": set()}
    for party in code_index.parties.values():
        group = None if party.totals is None else policy.kind_of(party.totals)
        for dataset, axis in party.published:
            held = party.kind_in(dataset)
            if held == "party":
                kinds[axis] |= party_kinds
            else:
                kinds[axis].add("aggregate")
            if group is not None:
                kinds[axis].add(group)
    return {axis: frozenset(found) for axis, found in kinds.items()}


def kinds_to_read(entities: Mapping[str, Sequence[str]], *, code_index: CodeIndex) -> list[str]:
    """Only entities that neither the index lists on the role's axis nor the membership policy
    recognises need their types read.
    """
    from dfo_data_tools.indexes.entity_resolution.shared import shared_membership_policy

    policy = shared_membership_policy()
    return list(
        dict.fromkeys(
            dcid
            for _role, _axis, dcid in _checked_entities(entities, code_index=code_index)
            if policy.kind_of(dcid) is None
        )
    )


def _checked_entities(
    entities: Mapping[str, Sequence[str]], *, code_index: CodeIndex
) -> list[tuple[str, RoleAxis, str]]:
    allowed_by_axis = role_kinds(code_index)
    return [
        (role, axis, dcid)
        for role, dcids in entities.items()
        if (axis := role_key_axis(role)) is not None and allowed_by_axis[axis]
        for dcid in dcids
        if not _listed_on(code_index, dcid, axis)
    ]


def check_role_kinds(
    entities: Mapping[str, Sequence[str]],
    *,
    read_types: TypesRead,
    code_index: CodeIndex,
    family: FlowFamily | None,
) -> None:
    """Raise `RoleKindRefused` for the first entity whose kind its flow role does not take.

    Keys naming no flow axis and axes with no known kinds are not checked, so a refusal always lists
    a kind. At most one `read_types` call.
    """
    allowed_by_axis = role_kinds(code_index)
    unread = kinds_to_read(entities, code_index=code_index)
    types = read_types(unread) if unread else {}
    for role, axis, dcid in _checked_entities(entities, code_index=code_index):
        node_types = types.get(dcid)
        kind = (
            None
            if dcid in types and node_types is None
            else entity_kind_of(dcid, node_types or (), code_index=code_index)
        )
        if not role_takes(dcid, kind, axis, code_index=code_index):
            allowed = allowed_by_axis[axis]
            raise RoleKindRefused(
                role=role,
                axis=axis,
                dcid=dcid,
                kind=kind,
                allowed=[k for k in _KIND_PHRASES if k in allowed],
                family=family,
            )


def role_takes(dcid: str, kind: Kind | None, axis: RoleAxis, *, code_index: CodeIndex) -> bool:
    """The one rule both `check_role_kinds` and a first answer's place binding follow."""
    allowed = role_kinds(code_index)[axis]
    return not allowed or _listed_on(code_index, dcid, axis) or kind in allowed


def entity_kind_of(dcid: str, types: Sequence[str], *, code_index: CodeIndex) -> Kind:
    from dfo_data_tools.indexes.entity_resolution.kinds import classify
    from dfo_data_tools.indexes.entity_resolution.shared import shared_membership_policy

    return classify(
        dcid=dcid, types=types, code_index=code_index, membership=shared_membership_policy()
    )


def _listed_on(code_index: CodeIndex, dcid: str, axis: RoleAxis) -> bool:
    party = code_index.parties.get(dcid)
    return party is not None and party.publishes(axis, ANY_DATASET)
