"""Resolve text through the shared entity resolver and map its results to the Graph API.

Group and region counts and members come from the published membership policy, never from graph
containment. One absolute deadline covers every DCP hop and the resolvekit job, and a running read
keeps its worker past it.
"""

from __future__ import annotations

import time
from enum import Enum

from dfo_apis.graph.config import GRAPH_RESOLVE_TIMEOUT_SECONDS
from dfo_apis.graph.nodes.node_models import LinkRelation, members_link
from dfo_apis.graph.nodes.resolve_models import (
    MAX_INLINE_MEMBERS,
    EntityRef,
    GraphResolveRequest,
    Matched,
    ResolveResponse,
    ResolveResult,
)
from dfo_apis.graph.reads.deps import GraphDeps
from dfo_apis.graph.wire.refs import NodeRef
from dfo_data_tools.datacommons.graph.errors import GraphDeadlineExceededError, GraphReadError
from dfo_data_tools.indexes.entity_resolution.pack.membership import (
    DEFAULT_PROJECTION,
    Membership,
    MembershipPolicy,
    NotRecorded,
)
from dfo_data_tools.indexes.entity_resolution.types import (
    Ambiguous,
    Entity,
    Group,
    NotFound,
    NotHeld,
    Resolution,
    Resolved,
)

_RELATION_BY_KIND: dict[str, LinkRelation] = {
    "group": "members",
    "continent": "countries",
    "subregion": "countries",
}


def _entity_ref(entity: Entity) -> EntityRef:
    return EntityRef(ref=entity.dcid, label=entity.name, kind=entity.kind)


def _matched(resolution: Resolved | Group) -> Matched | None:
    matched = resolution.matched
    return None if matched is None else Matched(text=matched.text, as_=matched.matched_as)


def _near_matches(resolution: NotFound) -> list[EntityRef]:
    """A removed candidate keeps its graph-confirmed kind over a hint for the same ref."""
    unique: dict[str, Entity] = {}
    for entity in (*resolution.removed, *resolution.near_matches):
        unique.setdefault(entity.dcid, entity)
    return [_entity_ref(entity) for entity in unique.values()]


def _held_relation(entity: Entity, policy: MembershipPolicy | None) -> LinkRelation | None:
    if policy is None or entity.dcid not in policy:
        return None
    return _RELATION_BY_KIND.get(entity.kind)


def _policy_members(membership: Membership) -> list[NodeRef]:
    members = membership.members(DEFAULT_PROJECTION)
    recorded = () if isinstance(members, NotRecorded) else members
    return [
        NodeRef(ref=m, label=membership.member_labels.get(m)) for m in recorded[:MAX_INLINE_MEMBERS]
    ]


def _assemble(
    text: str, resolution: Resolution, *, policy: MembershipPolicy | None, expand: bool
) -> ResolveResult:
    if isinstance(resolution, Group):
        assert resolution.dcid is not None and resolution.label is not None, "a registry group"
        countries = set(resolution.countries)
        listed = [
            NodeRef(ref=m.dcid, label=m.name) for m in resolution.members if m.dcid in countries
        ]
        return ResolveResult(
            input=text,
            status="resolved",
            entity=EntityRef(ref=resolution.dcid, label=resolution.label, kind="group"),
            matched=_matched(resolution),
            reading=resolution.reading,
            projection=DEFAULT_PROJECTION,
            member_count=len(countries),
            members=(
                listed[:MAX_INLINE_MEMBERS] if expand else members_link(resolution.dcid, "members")
            ),
        )
    if isinstance(resolution, Resolved):
        result = ResolveResult(
            input=text,
            status="resolved",
            entity=_entity_ref(resolution.entity),
            matched=_matched(resolution),
            reading=resolution.reading,
            near_matches=[_entity_ref(e) for e in resolution.near_matches] or None,
        )
        relation = _held_relation(resolution.entity, policy)
        if relation is None:
            return result
        assert policy is not None
        membership = policy.get(resolution.entity.dcid)
        count = membership.member_count(DEFAULT_PROJECTION)
        return result.model_copy(
            update={
                "entity": _entity_ref(resolution.entity).model_copy(
                    update={"label": membership.label}
                ),
                "projection": DEFAULT_PROJECTION,
                "member_count": None if isinstance(count, NotRecorded) else count,
                "members": (
                    _policy_members(membership)
                    if expand
                    else members_link(membership.ref, relation)
                ),
            }
        )
    if isinstance(resolution, Ambiguous):
        return ResolveResult(
            input=text,
            status="ambiguous",
            candidates=[_entity_ref(e) for e in resolution.candidates],
            near_matches=[_entity_ref(e) for e in resolution.near_matches] or None,
        )
    if isinstance(resolution, NotHeld):
        return ResolveResult(
            input=text,
            status="not_held",
            entity=EntityRef(ref=resolution.dcid, label=resolution.name, kind=None),
        )
    assert isinstance(resolution, NotFound)
    return ResolveResult(
        input=text,
        status="not_found",
        near_matches=_near_matches(resolution),
    )


async def run_resolve(
    deps: GraphDeps,
    body: GraphResolveRequest,
    *,
    policy: MembershipPolicy | None,
    deadline: float | None = None,
    near_matches: bool = True,
) -> ResolveResponse:
    """The generation is refreshed before the deadline is set, so `resolver.resolve` sees a fresh
    stamp after an idle gap. `deadline` is absolute, monotonic and includes executor queue time.
    """
    await deps.generation.refresh_if_stale()

    if deadline is None:
        deadline = time.monotonic() + GRAPH_RESOLVE_TIMEOUT_SECONDS
    resolutions = await deps.resolver.resolve(
        body.texts,
        kinds=body.kinds,
        code_system=body.code_system,
        near_matches=near_matches,
        deadline=deadline,
    )
    expand = "members" in body.expand
    return ResolveResponse(
        results=[
            _assemble(text, r, policy=policy, expand=expand)
            for text, r in zip(body.texts, resolutions, strict=True)
        ]
    )


class ResolveFailure(Enum):
    DEADLINE = "deadline"
    UPSTREAM_CLIENT = "upstream_client"
    UPSTREAM_UNAVAILABLE = "upstream_unavailable"


def resolve_failure(exc: BaseException) -> ResolveFailure | None:
    if isinstance(exc, GraphDeadlineExceededError):
        return ResolveFailure.DEADLINE
    if isinstance(exc, GraphReadError):
        status = exc.upstream_status
        if isinstance(status, int) and 400 <= status < 500:
            return ResolveFailure.UPSTREAM_CLIENT
        return ResolveFailure.UPSTREAM_UNAVAILABLE
    return None
