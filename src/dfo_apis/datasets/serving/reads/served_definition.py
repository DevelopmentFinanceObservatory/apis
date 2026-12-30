"""The served definition of a registered one, and the requests a build reads it with.

A definition is served in canonical form
(`dfo_data_tools.indexes.code_index.views.members.canonical_identity`): each slot an invariant of
the dataset the identity names fixes binds the invariant's value, so definitions naming one
dataset that differ only in whether they bind an invariant or leave it unbound serve and report
one `spec_id`. An identity that names no dataset keeps the bindings it was posted with. An
unchanged identity reuses its record.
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
        """The retrieval form of the refusal `exc`."""
        return cls(members=exc.members, truncated=exc.truncated, retryable=exc.retryable)


def served_identity(
    identity: Mapping[str, object], *, code_index: CodeIndex
) -> RecomputedIdentity | None:
    """The canonical form of `identity`, recomputed. `None` when that is `identity` itself, as it
    is for an identity of version 2."""
    if identity.get("identity_version") == 2:
        return None
    served = canonical_identity(code_index, identity)
    return None if served is identity else recompute_identity(served)


def resolve_served_definition(
    stored: StoredDefinition,
    *,
    code_index: CodeIndex,
    registry: SpecRegistry,
    trace_id: str | None = None,
) -> StoredDefinition:
    """The served definition of the registered definition `stored`: its canonical form
    (`served_identity`).

    One registry transaction reads the served definition, registers it when absent and binds its
    id to `stored`'s (`SpecRegistry.register_served_definition`). `stored`'s id stays registered
    and resolves to the served one through this function. Canonical form is a function of the code
    index, so the served id of one posted id can change with an index export. Each call resolves
    the served id under the index it is given, and the bindings keep every served id a posted id
    has resolved to, which is what a version-addressed read under the posted id reads
    (`subject_ids.served_subject_ids`). A `stored` that is its served definition is returned with
    no registry call: the read that produced it (`SpecReader.read_definition`) refuses a
    quarantined id and a quarantined served id bound to it.

    Raises:
        IdentityQuarantined: The served id, `stored`'s id or a served id already bound to it is
            quarantined.
        IdentityCollision: The registry has other identity bytes under the served id.
    """
    served = served_identity(stored.identity, code_index=code_index)
    if served is None or served.spec_id == stored.spec_id:
        return stored
    return registry.register_served_definition(
        served=served,
        schema_version=stored.schema_version,
        posted_spec_id=stored.spec_id,
        trace_id=trace_id,
    )


def rehydrate_stored(
    stored: StoredDefinition, *, deps: DefinitionDeps
) -> Sequence[MaterialisationRequest]:
    """Rehydrate a registered spec, its member walk bounded by `member_read_bounds`.

    Raises:
        DefinitionMemberNotResolvable: A member does not resolve to one registered shape.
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
