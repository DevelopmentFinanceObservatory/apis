"""The served definition of a registered one, in canonical form, and the requests a build reads it
with. Definitions that differ only in whether they bind an invariant serve one `spec_id`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from dfo_apis.datasets.identities.adapter import member_read_bounds, rehydrate_definition
from dfo_apis.datasets.serving.reads.definition_deps import DefinitionDeps
from dfo_apis.datasets.wire.codes.materialise import MemberNotResolvable
from dfo_apis.stores.specs.identity import RecomputedIdentity, recompute_identity
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_apis.stores.specs.registry import SpecRegistry
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.views.members import canonical_identity
from dfo_data_tools.materialise.run.request import MaterialisationRequest
from dfo_data_tools.platform.wire.problem import ProblemIssue, Refusal


class DefinitionMemberNotResolvable(Refusal):
    """Unresolvable members of a registered definition.

    It maps to `member_not_resolvable`, 422, without a pointer.

    `truncated` is true when the member list was capped, and `retryable` is the wrapped
    `MemberNotResolvable`'s.
    """

    code = "member_not_resolvable"

    def __init__(
        self, *, members: tuple[str, ...], truncated: bool = False, retryable: bool = False
    ) -> None:
        self.members = members
        self.issues = tuple(ProblemIssue(member=member) for member in members)
        self.truncated = truncated
        self.retryable = retryable
        detail = f"member(s) did not resolve to exactly one registered shape: {members!r}"
        if truncated:
            detail += "; more members disagreed than are named here"
        super().__init__(detail)

    @classmethod
    def wrapping(cls, exc: MemberNotResolvable) -> DefinitionMemberNotResolvable:
        return cls(members=exc.members, truncated=exc.truncated, retryable=exc.retryable)


def served_identity(
    identity: Mapping[str, object], *, code_index: CodeIndex
) -> RecomputedIdentity | None:
    """The canonical form of `identity`, `None` when it is unchanged."""
    if identity.get("identity_version") == 2:
        return None
    served = canonical_identity(code_index, identity)
    return None if served is identity else recompute_identity(served)


def resolve_served_definition(
    stored: StoredDefinition,
    *,
    code_index: CodeIndex,
    registry: SpecRegistry,
) -> StoredDefinition:
    """The served definition of `stored`, registered and bound to its id if absent.

    The canonical form depends on the code index, so a posted id can resolve to another served id
    after an export. The registry keeps every binding, which version-addressed reads need.

    Raises:
        IdentityQuarantined: an id involved is quarantined.
        IdentityCollision: other identity bytes are registered under the served id.
    """
    served = served_identity(stored.identity, code_index=code_index)
    if served is None or served.spec_id == stored.spec_id:
        return stored
    return registry.register_served_definition(
        served=served,
        schema_version=stored.schema_version,
        posted_spec_id=stored.spec_id,
    )


def rehydrate_stored(
    stored: StoredDefinition, *, deps: DefinitionDeps
) -> Sequence[MaterialisationRequest]:
    """Raises:
    DefinitionMemberNotResolvable: a member does not resolve to one registered shape.
    """
    try:
        _shapes, requests = rehydrate_definition(
            stored,
            graph=deps.graph,
            enumerator=deps.enumerator,
            code_index=deps.code_index,
            bounds=member_read_bounds(deps.settings, request_deadline=deps.deadline),
        )
    except MemberNotResolvable as exc:
        raise DefinitionMemberNotResolvable.wrapping(exc) from exc
    return requests
