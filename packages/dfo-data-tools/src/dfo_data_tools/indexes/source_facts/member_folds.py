"""The facts a dataset id reads from sources that record them per member provenance.

From the read boundary on, a facet's provenance-axis value, a row's `provenance` cell and every
answer-level ref include a dataset id (`dfo_data_tools.indexes.code_index.model.shared.dataset_of`). an observation group of a declared
Dataset's member provenance includes the Dataset's id, and a plain table's observation group includes its
provenance. The origin catalogue, the graph's `lastDataRefreshDate` and `conversionRecipe` arcs, the packaged
`method_status.json` and a `StatVar`'s declared defaults record their facts per provenance. Every
reader that joins the two goes through this module, which answers for the dataset a ref
belongs to, whichever of the two vocabularies the ref is in: it reads the members of
`dataset_of(ref)` (`members_of`), so a member provenance and its dataset's id read one fact.
A plain table is its sole member, so each fold reads its fact unchanged.

The rule of each fact:

- catalogue row facts (`dataset_origin`, `dataset_name`, `entry_licence`, `row_licence`): the
  value every member the catalogue lists gives (`shared_row_fact`), else `None`. The name
  falls back to the dataset's declared label.
- the partial mark (`partial_marks`, `partial_mark`): the mark of every member the read admits
  (`admitted_members`), judged by the earliest-starting mark. The dataset excludes every
  period marked by an admitted member. A single-member read applies that member's mark.
- projection methods (`projection_methods`, `is_projection`): the union of the members'
  declarations, so a facet's rows and excluded periods agree whichever id a reader uses. A
  member that declares no projection has no row under another member's projection method.
- reported status (`reported_sources`, `status_of`): a dataset's method-less values count as
  reported when every member is a reported provenance, so a member and its dataset agree.
- the refresh date (`refresh_nodes`, `newest_refresh`): the newest of the Dataset node's
  date and every member's. Its revision (`members_revision`) digests each member with that member's
  date, so a dependency fingerprint sees a member move under a newer member's date, and is
  unknown while a member's date is. The member set (`member_set_digest`) digests the members
  alone, so it is known whatever dates the graph serves.
- the conversion recipe (`dataset_recipe_id`): the recipe named on the Dataset node, else the one every
  member names, else none (`recipe_undeclared` at the mint).
- a declared default policy (`dataset_policy`, `dataset_policies`): a provenance default
  naming a member compares as the member's dataset.

Every function reads the member map of the bound release's code index and raises
`dfo_data_tools.indexes.binding.release.ReleaseNotBound` when none is bound.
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
    """The member provenances of the dataset `ref` belongs to in the bound release's code
    index (`CodeIndex.provenances_of` of `CodeIndex.dataset_of`), sorted. It is `(ref,)` for a
    plain table, and every member of the Dataset for a Dataset's id or a member's."""
    index = get_index()
    return index.provenances_of(index.dataset_of(ref))


def admitted_members(ref: str, *, catalogue: Catalogue) -> tuple[str, ...]:
    """The members of `ref`'s dataset (`members_of`) that `catalogue`'s source scope
    (`Catalogue.scope`) admits, sorted: every member under no scope, and under a scope that
    admits none of them, since a read of the dataset then reads under another scope."""
    members = members_of(ref)
    scope = catalogue.scope
    if scope is None or len(members) == 1:
        return members
    return tuple(member for member in members if member in scope) or members


def agreed[T](values: Iterable[T | None]) -> T | None:
    """The value every one of `values` has, `None` when one is `None`, two differ or there
    are none."""
    found: list[T] = []
    for value in values:
        if value is None or (found and value != found[0]):
            return None
        found.append(value)
    return found[0] if found else None


def shared_row_fact[T](
    ref: str, *, catalogue: Catalogue, fact: Callable[[ProvenanceRow], T | None]
) -> T | None:
    """The `fact` every catalogue row of `ref`'s members (`members_of`) gives. `None` when a
    member is not listed, since its fact is unknown, or the rows give different values."""
    rows = [catalogue.provenance(member) for member in members_of(ref)]
    if any(row is None for row in rows):
        return None
    return agreed(fact(row) for row in rows if row is not None)


def dataset_origin(ref: str, *, catalogue: Catalogue) -> tuple[SourceRef, DataCommons] | None:
    """The source and Data Commons the catalogue rows of `ref`'s members share
    (`shared_row_fact`). A citation (`provenance_doc.read_source_citations`) and a Search
    answer (`dfo_apis.search.render.observations.provenance_ref`) both cite a dataset by it."""
    return shared_row_fact(
        ref, catalogue=catalogue, fact=lambda row: (row.source, row.data_commons)
    )


def dataset_name(ref: str, *, catalogue: Catalogue) -> str | None:
    """The name the catalogue rows of `ref`'s members share (`shared_row_fact`), else the
    declared label of `ref`'s dataset in the bound release's code index where the dataset has
    member provenances (`provenances_of` excluding the dataset), else `None`. A plain table
    states the name its catalogue row gives it or none."""
    if (name := shared_row_fact(ref, catalogue=catalogue, fact=lambda row: row.name)) is not None:
        return name
    index = get_index()
    dataset = index.dataset_of(ref)
    if index.provenances_of(dataset) == (dataset,):
        return None
    declared = index.datasets.get(dataset)
    return declared.label if declared is not None else None


def entry_licence(ref: str, *, catalogue: Catalogue) -> str | None:
    """The licence label the source-index entries of `ref`'s members share
    (`CardFacts.license_type` of each listed row's `entry_ref`), else `None`."""

    def licence(row: ProvenanceRow) -> str | None:
        facts = catalogue.dataset_facts(entry_ref(row))
        return facts.license_type if facts is not None else None

    return shared_row_fact(ref, catalogue=catalogue, fact=licence)


def row_licence(ref: str, *, catalogue: Catalogue) -> Licence | None:
    """The licence the catalogue rows of `ref`'s members share (`ProvenanceRow.licence`), else
    `None`. Rows that state no licence share an empty `Licence`."""
    return shared_row_fact(ref, catalogue=catalogue, fact=lambda row: row.licence)


def partial_marks(catalogue: Catalogue, source: str) -> tuple[str, ...]:
    """The distinct partial marks, sorted, of `source`'s members the read admits
    (`admitted_members`), each as the catalogue documents it
    (`dfo_data_tools.indexes.origin_catalogue.serving.catalogue.partial_period_of`), a member the catalogue does not document adding
    none and, in a dataset of several members, logged once (`warn_undocumented_member`).
    Empty where none is marked.

    Raises:
        Undocumented: `catalogue` documents none of the members."""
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
    """Logs, once per process, that the rows of `source` are judged without `member`'s partial
    mark. The catalogue documents no such member, so its partial period is unknown."""
    _log.warning(
        "held-back cut: the origin catalogue documents no member %s of %s; its rows are "
        "judged by the other members' marks",
        member,
        source,
    )


def partial_mark(catalogue: Catalogue, source: str) -> str | None:
    """The partial mark `source`'s rows are judged by, the one of `partial_marks` that starts
    first (`partial_period.start_of`). It reaches every period a later one reaches, so a
    dataset excludes each period any member marks. `None` where none is marked.

    Raises:
        Undocumented: as `partial_marks` does."""
    return min(partial_marks(catalogue, source), key=start_of, default=None)


def projection_methods(provenance: str | None) -> frozenset[str]:
    """The `measurementMethod`s the members of `provenance`'s dataset (`members_of`) declare
    as projections (`method_status.declared_projection_methods`), joined. Empty for `None` and
    for a dataset no member of which declares any, whose estimates are actual rows."""
    if provenance is None:
        return frozenset()
    joined = _projection_methods(get_index()).get(provenance)
    return declared_projection_methods(provenance) if joined is None else joined


@per_index
def _projection_methods(index: CodeIndex) -> dict[str, frozenset[str]]:
    """The projection methods (`projection_methods`) of every declared dataset of `index` and
    each of its members, by id. A plain table is read on demand."""
    methods: dict[str, frozenset[str]] = {}
    for dataset in index.datasets:
        members = index.provenances_of(dataset)
        joined = frozenset().union(*map(declared_projection_methods, members))
        methods.update(dict.fromkeys((dataset, *members), joined))
    return methods


def is_projection(provenance: str | None, method: str | None) -> bool:
    """Whether a row under `method` and `provenance` is a projection (`projection_methods`)."""
    return method is not None and method in projection_methods(provenance)


def reported_sources() -> frozenset[str]:
    """The provenances and dataset ids whose values with no `measurementMethod` count as
    reported: each id whose dataset's every member is among `method_status.reported_provenances`,
    the dataset's id included."""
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
    """The status of a facet with `method` under `provenance`. It is the
    method's class (`method_status.method_status_classes`), or for no method `reported` when
    `provenance` is among `reported_sources`, and `None` when unknown."""
    if method is None:
        return "reported" if provenance in reported_sources() else None
    return method_status_classes().get(method)


def refresh_nodes(ref: str) -> tuple[str, ...]:
    """The graph nodes whose `lastDataRefreshDate` dates `ref`'s dataset, which are the
    dataset's node, then each member provenance (`members_of`). `(ref,)` for a plain
    table."""
    return tuple(dict.fromkeys((get_index().dataset_of(ref), *members_of(ref))))


def newest_refresh(dates: Iterable[str | None]) -> str | None:
    """The newest of `dates` (ISO dates, which order as strings), a missing one adding none.
    `None` when none is given."""
    return max((date for date in dates if date is not None), default=None)


def member_set_digest(members: Iterable[str]) -> str:
    """`sha256:` and the hex digest of the JSON list of `members`, the member provenances of a
    dataset (`members_of`), sorted and distinct. It moves when a member is added or removed,
    whatever dates the members include."""
    encoded = json.dumps(sorted(set(members)), separators=(",", ":")).encode("utf-8")
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"


def members_revision(dates: Mapping[str, str | None]) -> str | None:
    """`sha256:` and the hex digest of the JSON list of `[member, date]` pairs of `dates`,
    sorted by member, each dataset member provenance (`members_of`) paired with its
    `lastDataRefreshDate`. It moves when any member's date moves or the member set changes,
    which the newest date (`newest_refresh`) misses when another member has a newer date.
    `None`, unknown, when a member's date is `None`, so a date the graph stops serving reads
    as a refresh date with no value does (`dependencies.dependency_changes`). The member set
    alone (`member_set_digest`) stays known then."""
    if any(date is None for date in dates.values()):
        return None
    pairs = sorted(dates.items())
    encoded = json.dumps(pairs, separators=(",", ":")).encode("utf-8")
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"


def dataset_recipe_id(ref: str, *, recipe_of: Callable[[str], str | None]) -> str | None:
    """The conversion recipe id of `ref`'s dataset, `recipe_of` naming each node's selected
    election: the dataset node's, else the one every member provenance names (`agreed`), else
    `None`. For a plain table, this is the recipe id `recipe_of` returns for its node."""
    dataset = get_index().dataset_of(ref)
    if (own := recipe_of(dataset)) is not None:
        return own
    members = [member for member in members_of(ref) if member != dataset]
    return agreed(map(recipe_of, members)) if members else None


def dataset_policy(axis: str, policy: FacetDefaultPolicy) -> FacetDefaultPolicy:
    """`policy`, a default `axis` declares, as a reader of the dataset vocabulary compares it.
    A provenance default naming a member provenance identifies the member's dataset
    (`CodeIndex.dataset_of`). Any other axis, and a plain table's provenance, is unchanged."""
    if axis != _PROVENANCE_AXIS:
        return policy
    dataset = get_index().dataset_of(policy.resolved_ref)
    return policy if dataset == policy.resolved_ref else replace(policy, resolved_ref=dataset)


def dataset_policies(
    policies: Mapping[str, FacetDefaultPolicy | None],
) -> dict[str, FacetDefaultPolicy | None]:
    """`policies`, by axis, each read as `dataset_policy` reads it."""
    return {
        axis: None if policy is None else dataset_policy(axis, policy)
        for axis, policy in policies.items()
    }
