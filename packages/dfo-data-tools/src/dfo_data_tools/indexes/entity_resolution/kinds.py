"""The rule that gives a node its kind. Resolve and the Graph API's node route both call it, so a
node has one kind on every route.

Order matters: a membership group wins over any graph type, then statistical and provenance types,
code index codes, membership regions, units, aggregate parties, and last the entity kind of the
types.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

from dfo_data_tools.indexes.entity_resolution.types import Kind, KindIndex, entity_kind

if TYPE_CHECKING:
    from dfo_data_tools.indexes.entity_resolution.pack.membership import MembershipPolicy

_STAT_VAR_TYPE = "StatisticalVariable"
_SOURCE_KIND_BY_TYPE: dict[str, Kind] = {
    "Provenance": "provenance",
    "Source": "source",
    "Dataset": "dataset",
}
_UNIT_TYPES = frozenset({"UnitOfMeasure", "CurrencyUnit", "Currency"})
_AGGREGATE_PARTY_KINDS = frozenset({"total", "residual"})


def classify(
    *,
    dcid: str,
    types: Iterable[str],
    code_index: KindIndex | None,
    membership: MembershipPolicy | None,
) -> Kind:
    """`code_index` or `membership` is `None` where none is wired, and then no node takes those
    kinds.
    """
    types = tuple(types)
    held = membership.kind_of(dcid) if membership is not None else None
    if held == "group":
        return held
    if _STAT_VAR_TYPE in types:
        return "stat_var"
    if source_kind := next(
        (_SOURCE_KIND_BY_TYPE[t] for t in types if t in _SOURCE_KIND_BY_TYPE), None
    ):
        return source_kind
    if code_index is not None and code_index.is_code_system(dcid):
        return "code_system"
    if code_index is not None and code_index.code_by_dcid(dcid) is not None:
        return "code"
    if held is not None:
        return held
    if _UNIT_TYPES.intersection(types):
        return "unit"
    if code_index is not None and code_index.party_kind_of(dcid, types) in _AGGREGATE_PARTY_KINDS:
        return "aggregate"
    return entity_kind(types)
