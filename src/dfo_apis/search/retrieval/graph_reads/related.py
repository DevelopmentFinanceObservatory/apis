"""Related measures: the other members of the smallest StatVarGroup of a definite answer's one
`StatVar` that have data at the answer's places.

Members sharing a five-tuple and constraint values share an identity, which a mint reads as one, so
they make one measure, and none if they share the answer's.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from dfo_apis.search.families.series.facts import (
    FiveTuple,
    dcids_for,
    read_constraints,
    read_five_tuple,
    read_name,
    read_unresolved_constraints,
)
from dfo_apis.search.families.shape import identity_shape_for
from dfo_apis.search.models.spec.resolved_facts import (
    RelatedMeasure,
)
from dfo_apis.search.models.spec.spec_id import mint_identity
from dfo_apis.search.models.terms.definition import (
    SpecDefinition,
)
from dfo_apis.search.models.terms.grammar import (
    GraphRef,
    RequestedWindow,
    TimeWindow,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
)
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient, SubjectsCoverage
from dfo_apis.stores.specs.runtime import family_datasets, import_search_query
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.platform.runtime.executor import submit_with_context

RELATED_GROUP_MAX_MEMBERS = 40
RELATED_MEASURES_MAX = 5

type _Span = tuple[int, int]
type _IdentityKey = tuple[FiveTuple, tuple[tuple[str, str], ...]]


@dataclass(frozen=True, slots=True)
class RelatedMember:
    dcids: tuple[str, ...]
    stat_var: GraphRef
    five_tuple: FiveTuple
    constraints: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class Related:
    """`group` is None when no group qualifies or no other member is kept."""

    group: GraphRef | None
    members: tuple[RelatedMember, ...]


NO_RELATED = Related(group=None, members=())


def read_related(
    *,
    stat_var: str,
    arcs: Mapping | None,
    places: Sequence[str],
    window: RequestedWindow | None,
    graph: EngineGraphClient,
    deadline: float,
) -> Related:
    """The related group of `stat_var` and its members with data at `places`.

    `arcs` None reads `memberOf`. `deadline` is an absolute monotonic bound on every read. Raises
    `GraphInfraError` or `TimeoutError` when a read fails or runs late.
    """
    if arcs is None:
        read = graph.node_arcs_many([stat_var], properties=("memberOf",), deadline=deadline)
        groups = list((read.get(stat_var) or {}).get("memberOf", ()))
    else:
        groups = dcids_for(dict(arcs), "memberOf")
    if not groups:
        return NO_RELATED

    pages = graph.node_subjects_many(
        groups,
        property="memberOf",
        max_results=RELATED_GROUP_MAX_MEMBERS,
        deadline=deadline,
    )
    sized = sorted(
        (len(page.dcids), group)
        for group, page in pages.items()
        if page.coverage is SubjectsCoverage.complete and len(page.dcids) >= 2
    )
    if not sized:
        return NO_RELATED
    group = sized[0][1]
    catalogue = current_catalogue()
    candidates = [
        dcid
        for dcid in pages[group].dcids
        if dcid != stat_var and catalogue.admit_candidate(dcid) is not None
    ]

    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="related") as pool:
        arcs_read = submit_with_context(
            pool,
            graph.node_arcs_batch,
            [*candidates, group, *([stat_var] if arcs is None else [])],
            deadline=deadline,
        )
        facets_read = submit_with_context(
            pool,
            graph.observation_facets_batch,
            [stat_var, *candidates],
            list(places),
            False,
            deadline=deadline,
        )
        member_arcs, facets = arcs_read.result(), facets_read.result()
    # Members sharing an identity make one measure, and one sharing the elected `StatVar`'s makes
    # none, since its mint reads the answer's too.
    elected_arcs = arcs if arcs is not None else member_arcs.get(stat_var)
    elected_key = _identity_key(elected_arcs) if elected_arcs is not None else None
    by_key: dict[_IdentityKey, dict[str, str]] = {}
    for dcid in candidates:
        held = member_arcs.get(dcid)
        if held is None or (key := _identity_key(held)) is None or key == elected_key:
            continue
        by_key.setdefault(key, {})[dcid] = read_name(held, dcid) or dcid

    elected_spans = _spans(facets.get(stat_var, {}), places)
    elected_span = _hull(elected_spans) if elected_spans is not None else None
    ranked: list[tuple[int, RelatedMember]] = []
    for (five_tuple, constraints), labels in by_key.items():
        dcids = sorted(labels)
        by_place = {
            place: [f for dcid in dcids for f in facets.get(dcid, {}).get(place, ())]
            for place in places
        }
        spans = _spans(by_place, places)
        # The card offers the measure at every place, so each must reach a requested year.
        if spans is None or not all(_meets(span, window) for span in spans):
            continue
        member = RelatedMember(
            dcids=tuple(dcids),
            stat_var=GraphRef(ref=dcids[0], label=labels[dcids[0]]),
            five_tuple=five_tuple,
            constraints=dict(constraints),
        )
        ranked.append((_overlap(_hull(spans), elected_span), member))
    if not ranked:
        return NO_RELATED
    ranked.sort(key=lambda item: (-item[0], item[1].dcids))
    group_label = read_name(member_arcs.get(group) or {}, group) or group
    return Related(
        group=GraphRef(ref=group, label=group_label),
        members=tuple(member for _, member in ranked[:RELATED_MEASURES_MAX]),
    )


def related_measures(related: Related, elected: BaseIdentity) -> list[RelatedMeasure]:
    """Each member of `related` as a measure a resubmit can switch to.

    The elected facets are dropped, since a pinned unit or source says nothing about another
    measure, and open roles too, since another family need not declare them.
    """
    base = elected.model_dump(exclude_none=True)
    # A member reads the datasets the elected measure read, where they publish it.
    read = family_datasets(base)
    base.pop("facets", None)
    base.pop("open_roles", None)
    base.pop("party_totals", None)
    # Related measures can have different constraints on the same five-tuple.
    base.pop("family", None)
    measures: list[RelatedMeasure] = []
    for member in related.members:
        five_tuple = member.five_tuple
        shape = identity_shape_for(
            pop_type_dcid=(five_tuple.population_type or ""),
            meas_prop_dcid=(five_tuple.measured_property or ""),
            stat_type_dcid=(five_tuple.stat_type or ""),
            meas_qual_dcid=five_tuple.measurement_qualifier,
            meas_denom_dcid=five_tuple.measurement_denominator,
        )
        slots = [
            {"property": prop, "binding": {"state": "value", "ref": value}}
            for prop, value in sorted(member.constraints.items())
        ]
        projection = {**base, "shape": shape, "slots": slots}
        if projection.get("identity_version") == 2:
            projection = import_search_query(projection, near_family=read)
        spec_id, identity = mint_identity(projection)
        measures.append(
            RelatedMeasure(
                stat_var=member.stat_var,
                definition=SpecDefinition(spec_id=spec_id, identity=identity),
            )
        )
    return measures


def _identity_key(arcs: Mapping) -> _IdentityKey | None:
    """None when an unresolved constraint or denominator leaves a value no identity can name."""
    held = dict(arcs)
    five_tuple = read_five_tuple(held)
    if five_tuple.denominator_unresolved or read_unresolved_constraints(held):
        return None
    return five_tuple, tuple(sorted(read_constraints(held).items()))


def _spans(by_place: Mapping[str, Sequence[Facet]], places: Sequence[str]) -> list[_Span] | None:
    spans: list[_Span] = []
    for place in places:
        held = [
            int(date[:4])
            for facet in by_place.get(place, ())
            for date in (facet.earliest_date, facet.latest_date)
            if date
        ]
        if not held:
            return None
        spans.append((min(held), max(held)))
    return spans


def _hull(spans: Sequence[_Span]) -> _Span:
    return min(span[0] for span in spans), max(span[1] for span in spans)


def _meets(span: _Span, window: RequestedWindow | None) -> bool:
    if not isinstance(window, TimeWindow):
        return True
    start = window.start_year if window.start_year is not None else span[0]
    end = window.end_year if window.end_year is not None else span[1]
    return span[0] <= end and start <= span[1]


def _overlap(span: _Span, elected: _Span | None) -> int:
    if elected is None:
        return 0
    return max(0, min(span[1], elected[1]) - max(span[0], elected[0]) + 1)
