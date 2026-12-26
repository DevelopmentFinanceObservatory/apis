"""Decide who owns a component and who may read or write it, and make the validator of its stored
state.

An owner is a visitor whose token has the `components` scope. The token's tier gives the owner's
kind (`component_owner`). A curator, whose token has the `listed` scope, may write a public
component of another owner too. A private component answers a caller who does not own it as one that
does not exist. A withdrawn component answers `component_withdrawn` to a caller who may read it.

The state part of an owner's validators names the stored state a write is based on. A read sends it
in `ETag`, and a write sends it back in `If-Match`.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping
from typing import Any

from dfo_apis.contract import header_const
from dfo_apis.presentation.shares.mapped_titles import closed_with_card
from dfo_apis.presentation.store.v2_component_reads import (
    COMPONENT_ID,
    ComponentRevision,
    ItemRef,
    OwnerKind,
    component_revision,
)
from dfo_apis.presentation.store.v2_components import Owner
from dfo_apis.stores.database.store import DatasetStore
from dfo_apis.v2.caching import CacheClass
from dfo_apis.v2.callers import Tier, V2Caller
from dfo_apis.v2.component_render import encoded
from dfo_apis.v2.problems import ProblemError
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline
from dfo_data_tools.platform.web.static_response import strong_etag


def component_owner(caller: V2Caller) -> tuple[OwnerKind, str] | None:
    if not caller.token or caller.subject is None or not caller.may("components"):
        return None
    match caller.tier:
        case Tier.ANONYMOUS:
            return "guest", caller.subject
        case Tier.SIGNED_IN:
            return "user", caller.subject
        case Tier.FIRST_PARTY:
            return "first_party", caller.subject


def owns(caller: V2Caller, revision: ComponentRevision) -> bool:
    return component_owner(caller) == (revision.owner_kind, revision.owner)


def may_write(caller: V2Caller, component: ComponentRevision) -> bool:
    """Whether `caller` may write `component`: its owner, or a curator of a public one."""
    return owns(caller, component) or (component.public and caller.may("listed"))


def owner_model(owner: tuple[OwnerKind | None, str | None] | None) -> Owner | None:
    if owner is None:
        return None
    kind, subject = owner
    return Owner(kind=kind, subject=subject) if kind is not None and subject is not None else None


def keeps_versions(owner: Owner | None) -> bool:
    """Whether the versions that components of `owner` draw are kept, which those of a guest's
    components and of components without an owner are not."""
    return owner is not None and owner.kind != "guest"


def actor_key(caller: V2Caller) -> str:
    identity = component_owner(caller)
    return f"{identity[0]}:{identity[1]}" if identity else f"mcp:{caller.key}"


def require_owner(caller: V2Caller) -> None:
    if component_owner(caller) is None:
        raise ProblemError("forbidden", detail="A component owner token is required.")


def check_listed(caller: V2Caller, body: Mapping[str, Any]) -> None:
    if "listed" in body and not (caller.token and caller.may("listed")):
        raise ProblemError("forbidden", detail="The listed scope is required.", pointer="/listed")


def missing() -> ProblemError:
    return ProblemError("not_found", detail="No readable component has that ID or revision.")


def withdrawn(component_id: str) -> ProblemError:
    return ProblemError(
        "component_withdrawn",
        detail="This component was withdrawn.",
        headers={"Cache-Tag": component_id},
    )


def withheld(
    component: ComponentRevision | None,
    closed: Collection[ItemRef],
    *,
    owned: bool = False,
) -> ProblemError | None:
    """What a reader is told in place of `component`, or `None` where they may read it. A reader who
    does not own it is told the same of a private component as of one that does not exist. `closed`
    are the revisions whose v1 card was withdrawn (`mapped_titles.closed_with_card`)."""
    if component is None or not (component.public or owned):
        return missing()
    if component.withdrawn_at is not None:
        return withdrawn(component.id)
    return missing() if (component.id, component.revision) in closed else None


def check_visible(revision: ComponentRevision, caller: V2Caller) -> None:
    if (problem := withheld(revision, (), owned=owns(caller, revision))) is not None:
        raise problem


def existing_component(
    store: DatasetStore, component_id: str, *, shown: bool = False
) -> ComponentRevision:
    """The current revision of the component. With `shown`, one a read answers 404 for because its
    v1 card was withdrawn (`closed_with_card`) is missing here too."""
    if not COMPONENT_ID.fullmatch(component_id):
        raise missing()
    with store.transaction(deadline=bounded_deadline(None)) as tx:
        component = component_revision(tx, component_id)
        if component is None:
            raise missing()
        # A withdrawn component answers 410, as on a read.
        if shown and component.withdrawn_at is None and closed_with_card(tx, [component]):
            raise missing()
    return component


def writable_component(
    presentation: DatasetStore, caller: V2Caller, component_id: str, *, curates: bool = False
) -> ComponentRevision:
    """The component, where `caller` may revise it: as its owner, or with `curates` as a curator of
    a public one."""
    if not curates:
        require_owner(caller)
    component = existing_component(presentation, component_id, shown=True)
    if not (curates and component.public) and not owns(caller, component):
        raise missing()
    if component.withdrawn_at is not None:
        raise ProblemError("component_withdrawn", headers={"Cache-Tag": component.id})
    if component.kind == "citation":
        raise ProblemError(
            "request_invalid", detail="A citation is not revised. DELETE removes it."
        )
    return component


def validator_cache_control(cache: CacheClass) -> str:
    """Preserve the exact bytes named by a strong component validator."""
    if cache is CacheClass.STORED:
        return header_const("ComponentCacheStored")
    return f"{cache.cache_control}, no-transform"


STATE_HEX = 16
"""The hex width of an owner validator's state part."""

_OWNER_TAG = re.compile(rf'"([0-9a-f]{{{STATE_HEX}}})(?:[0-9a-f]{{64}})?"')


def state_part(component_id: str, state_seq: int) -> str:
    """The state part of an owner's validators of a component: a digest of its id and stored
    `state_seq`, the sequence a write compares as its `base_seq`, so a write knows it from its
    own result and a drawing that changes leaves it unchanged."""
    return strong_etag(encoded(["withdraw", component_id, state_seq]), hex_chars=STATE_HEX)[1:-1]


def withdrawal_validator(component_id: str, state_seq: int) -> str:
    """The withdrawal validator of a component at `state_seq`, its state part alone as one
    strong tag. An owner's representation `ETag` is that part followed by the body's digest."""
    return f'"{state_part(component_id, state_seq)}"'


def matched_state(if_match: str) -> str | None:
    """The state part an `If-Match` value names: one strong tag that is a withdrawal
    validator or an owner's representation `ETag`, or `None` for any other value, a public
    digest, a weak tag, a list or `*` included."""
    matched = _OWNER_TAG.fullmatch(if_match.strip())
    return matched.group(1) if matched else None
