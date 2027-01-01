"""Facts recorded per member provenance, folded for a dataset id.

Rows and refs include a dataset id, while the catalogue, graph arcs, `method_status.json` and
declared defaults record facts per provenance. Every join goes through here, reading all members of
`dataset_of(ref)`, so a member and its dataset read one fact. All raise `ReleaseNotBound` with no
release bound.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from functools import cache
from typing import TYPE_CHECKING

from dfo_data_tools.indexes.code_index.model.shared import get_index, per_index
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import (
    Catalogue,
    Licence,
    ProvenanceRow,
    SourceRef,
    Undocumented,
    entry_ref,
    partial_period_of,
)
from dfo_data_tools.indexes.origin_catalogue.tables.origins import DataCommons
from dfo_data_tools.indexes.source_facts.method_status import (
    StatusClass,
    declared_projection_methods,
    method_status_classes,
    reported_provenances,
)
from dfo_data_tools.indexes.source_facts.partial_period import start_of

_log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from dfo_data_tools.datacommons.graph.wire.facets import FacetDefaultPolicy
    from dfo_data_tools.indexes.code_index.model.query import CodeIndex

__all__ = [
    "admitted_members",
    "agreed",
    "dataset_name",
    "dataset_origin",
    "dataset_policies",
    "dataset_policy",
    "dataset_recipe_id",
    "entry_licence",
    "is_projection",
    "member_set_digest",
    "members_of",
    "members_revision",
    "newest_refresh",
    "partial_mark",
    "partial_marks",
    "projection_methods",
    "refresh_nodes",
    "reported_sources",
    "row_licence",
    "shared_row_fact",
    "status_of",
]

_PROVENANCE_AXIS = "provenance"


def members_of(ref: str) -> tuple[str, ...]:
    """Sorted; `(ref,)` for a plain table."""
    index = get_index()
    return index.provenances_of(index.dataset_of(ref))


def admitted_members(ref: str, *, catalogue: Catalogue) -> tuple[str, ...]:
    """Members the catalogue's source scope admits; all of them when it admits none, since the read
    is then under another scope.
    """
    members = members_of(ref)
    scope = catalogue.scope
    if scope is None or len(members) == 1:
        return members
    return tuple(member for member in members if member in scope) or members


def agreed[T](values: Iterable[T | None]) -> T | None:
    """The value all share, `None` if any is `None`, they differ or there are none."""
    found: list[T] = []
    for value in values:
        if value is None or (found and value != found[0]):
            return None
        found.append(value)
    return found[0] if found else None


def shared_row_fact[T](
    ref: str, *, catalogue: Catalogue, fact: Callable[[ProvenanceRow], T | None]
) -> T | None:
    """`None` when a member is unlisted, since its fact is unknown, or the rows differ."""
    rows = [catalogue.provenance(member) for member in members_of(ref)]
    if any(row is None for row in rows):
        return None
    return agreed(fact(row) for row in rows if row is not None)


def dataset_origin(ref: str, *, catalogue: Catalogue) -> tuple[SourceRef, DataCommons] | None:
    return shared_row_fact(
        ref, catalogue=catalogue, fact=lambda row: (row.source, row.data_commons)
    )


def dataset_name(ref: str, *, catalogue: Catalogue) -> str | None:
    """The rows' shared name, else the declared label of a dataset with member provenances."""
    if (name := shared_row_fact(ref, catalogue=catalogue, fact=lambda row: row.name)) is not None:
        return name
    index = get_index()
    dataset = index.dataset_of(ref)
    if index.provenances_of(dataset) == (dataset,):
        return None
    declared = index.datasets.get(dataset)
    return declared.label if declared is not None else None


def entry_licence(ref: str, *, catalogue: Catalogue) -> str | None:
    def licence(row: ProvenanceRow) -> str | None:
        facts = catalogue.dataset_facts(entry_ref(row))
        return facts.license_type if facts is not None else None

    return shared_row_fact(ref, catalogue=catalogue, fact=licence)


def row_licence(ref: str, *, catalogue: Catalogue) -> Licence | None:
    """Rows stating no licence share an empty `Licence`."""
    return shared_row_fact(ref, catalogue=catalogue, fact=lambda row: row.licence)


def partial_marks(catalogue: Catalogue, source: str) -> tuple[str, ...]:
    """The distinct partial marks of the admitted members, sorted. An undocumented member adds none.

    Raises:
        Undocumented: `catalogue` documents none of the members.
    """
    marks: set[str] = set()
    documented = False
    members = admitted_members(source, catalogue=catalogue)
    for provenance in members:
        try:
            mark = partial_period_of(catalogue, provenance)
        except Undocumented:
            if len(members) > 1:
                warn_undocumented_member(source, provenance)
            continue
        documented = True
        if mark is not None:
            marks.add(mark)
    if not documented:
        raise Undocumented(source)
    return tuple(sorted(marks))


@cache
def warn_undocumented_member(source: str, member: str) -> None:
    _log.warning(
        "held-back cut: the origin catalogue documents no member %s of %s; its rows are "
        "judged by the other members' marks",
        member,
        source,
    )


def partial_mark(catalogue: Catalogue, source: str) -> str | None:
    """The earliest-starting of `partial_marks`, which covers every later one.

    Raises:
        Undocumented: as `partial_marks` does.
    """
    return min(partial_marks(catalogue, source), key=start_of, default=None)


def projection_methods(provenance: str | None) -> frozenset[str]:
    """The union of the members' declared projection methods, so rows and excluded periods agree
    under either id.
    """
    if provenance is None:
        return frozenset()
    joined = _projection_methods(get_index()).get(provenance)
    return declared_projection_methods(provenance) if joined is None else joined


@per_index
def _projection_methods(index: CodeIndex) -> dict[str, frozenset[str]]:
    methods: dict[str, frozenset[str]] = {}
    for dataset in index.datasets:
        members = index.provenances_of(dataset)
        joined = frozenset().union(*map(declared_projection_methods, members))
        methods.update(dict.fromkeys((dataset, *members), joined))
    return methods


def is_projection(provenance: str | None, method: str | None) -> bool:
    return method is not None and method in projection_methods(provenance)


def reported_sources() -> frozenset[str]:
    """Ids whose method-less values count as reported: a dataset id only when every member does."""
    return _reported_sources(get_index())


@per_index
def _reported_sources(index: CodeIndex) -> frozenset[str]:
    listed = reported_provenances()
    reported: set[str] = set()
    for dataset in {index.dataset_of(provenance) for provenance in listed}:
        members = index.provenances_of(dataset)
        if all(member in listed for member in members):
            reported.update((dataset, *members))
    return frozenset(reported)


def status_of(method: str | None, provenance: str | None) -> StatusClass | None:
    """`None` when unknown."""
    if method is None:
        return "reported" if provenance in reported_sources() else None
    return method_status_classes().get(method)


def refresh_nodes(ref: str) -> tuple[str, ...]:
    """The dataset node, then each member."""
    return tuple(dict.fromkeys((get_index().dataset_of(ref), *members_of(ref))))


def newest_refresh(dates: Iterable[str | None]) -> str | None:
    """ISO dates order as strings."""
    return max((date for date in dates if date is not None), default=None)


def member_set_digest(members: Iterable[str]) -> str:
    """Depends on the members alone, so it is known whatever dates the graph serves."""
    encoded = json.dumps(sorted(set(members)), separators=(",", ":")).encode("utf-8")
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"


def members_revision(dates: Mapping[str, str | None]) -> str | None:
    """Moves when any member's date or the set changes, which `newest_refresh` can miss. `None`
    while any date is, as for a refresh date with no value.
    """
    if any(date is None for date in dates.values()):
        return None
    pairs = sorted(dates.items())
    encoded = json.dumps(pairs, separators=(",", ":")).encode("utf-8")
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"


def dataset_recipe_id(ref: str, *, recipe_of: Callable[[str], str | None]) -> str | None:
    """The dataset node's recipe, else the one every member names, else `None`."""
    dataset = get_index().dataset_of(ref)
    if (own := recipe_of(dataset)) is not None:
        return own
    members = [member for member in members_of(ref) if member != dataset]
    return agreed(map(recipe_of, members)) if members else None


def dataset_policy(axis: str, policy: FacetDefaultPolicy) -> FacetDefaultPolicy:
    """A provenance default naming a member compares as its dataset."""
    if axis != _PROVENANCE_AXIS:
        return policy
    dataset = get_index().dataset_of(policy.resolved_ref)
    return policy if dataset == policy.resolved_ref else replace(policy, resolved_ref=dataset)


def dataset_policies(
    policies: Mapping[str, FacetDefaultPolicy | None],
) -> dict[str, FacetDefaultPolicy | None]:
    return {
        axis: None if policy is None else dataset_policy(axis, policy)
        for axis, policy in policies.items()
    }
