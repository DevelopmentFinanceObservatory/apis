"""The checks route 5 runs on a definition's role members, facet values and slot codes
against the bound release, and on an edit beside applying it (`checked_edit`).

Route 5 checks every definition and edit it stores through them. Routes 4 and 7 check every
edit they offer through `checked_edit` too (`answer.edits`), inside `checking`, so an
offered edit is one route 5 stores. An edit producer called outside `checking` raises
`ChecksNotOpen`; `unchecked` is the explicit scope that applies edits alone, for tests and
tools that serve no request. Every check reads `typeOf` through one memoised read of the
release's graph (`EditChecks.types`), so a page's checks read every node once, and
`EditChecks.prime` reads a page's nodes in one batch before its edits are checked.
"""

from __future__ import annotations

import logging
from collections.abc import Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import Any

from dfo_apis.search.models.terms.role_kinds import (
    RoleKindRefused,
    TypeReader,
    TypesRead,
    check_role_kinds,
    graph_types,
)
from dfo_apis.search.runtime.errors import GraphInfraError
from dfo_apis.stores.specs.v2 import IdentityRules
from dfo_apis.v2.builds import CAPACITY_RETRY_AFTER_SECONDS
from dfo_apis.v2.edits import edited_definition
from dfo_apis.v2.problems import ProblemError
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.indexes.code_index.model.query import CodeIndex

_GRAPH_ERRORS = (GraphReadError, GraphInfraError)
"""What the Datasets graph reader and Search's graph client raise when the graph does not
answer."""


@dataclass(frozen=True)
class EditChecks:
    """What the checks read: the bound release's code index, and `types`, one memoised
    `typeOf` read of its graph."""

    code_index: CodeIndex
    types: TypesRead

    def prime(self, dcids: Iterable[str], *, aliases: Mapping[str, str]) -> None:
        """Read the `typeOf` of `dcids`, under their node aliases, in one batch, so the
        checks that follow find them read.

        Raises:
            ProblemError: a retryable `503 service_unavailable` when the graph does not
                answer.
        """
        wanted = list(dict.fromkeys(aliases.get(dcid, dcid) for dcid in dcids))
        if not wanted:
            return
        try:
            self.types(wanted)
        except _GRAPH_ERRORS:
            raise _graph_unavailable() from None


def edit_checks(*, code_index: CodeIndex, graph: TypeReader) -> EditChecks:
    """The checks over `code_index` and `graph`, the bound release's, with every node's `typeOf`
    read once for the checks' lifetime."""
    read = graph_types(graph)
    held: dict[str, Sequence[str] | None] = {}

    def types(dcids: list[str]) -> Mapping[str, Sequence[str] | None]:
        if missing := [dcid for dcid in dict.fromkeys(dcids) if dcid not in held]:
            held.update(read(missing))
        return {dcid: held[dcid] for dcid in dcids}

    return EditChecks(code_index=code_index, types=types)


logger = logging.getLogger(__name__)


class ChecksNotOpen(RuntimeError):
    """An offered edit is checked outside `checking` and `unchecked`: a caller that offers
    edits opened neither."""


@dataclass
class CheckScope:
    """One `checking` scope: `failure` is the graph error its first failed `typeOf` read
    raised, `None` while every read answered. Edits checked after it are not offered."""

    subject: str
    failure: Exception | None = field(default=None)


_UNCHECKED = object()
"""`unchecked`'s value of `_CHECKS`: edits are applied alone."""

_CHECKS: ContextVar[tuple[EditChecks, CheckScope] | object | None] = ContextVar(
    "v2_edit_checks", default=None
)


@contextmanager
def checking(checks: EditChecks, *, subject: str) -> Generator[CheckScope]:
    """Within it, `current` is `checks`, which `answer.edits` checks every edit it offers by,
    and the scope it yields records a failed `typeOf` read. A failed read stays failed for
    the rest of the scope. Every later read raises the same error at once, without asking the
    graph again. The first failure logs one warning naming `subject`, the request the
    scope serves. The next scope asks again."""
    scope = CheckScope(subject=subject)

    def types(dcids: list[str]) -> Mapping[str, Sequence[str] | None]:
        if scope.failure is not None:
            raise scope.failure.with_traceback(None)
        try:
            return checks.types(dcids)
        except _GRAPH_ERRORS as error:
            scope.failure = error
            logger.warning("the edits of %s are not offered: %s", subject, error)
            raise

    token = _CHECKS.set((replace(checks, types=types), scope))
    try:
        yield scope
    finally:
        _CHECKS.reset(token)


@contextmanager
def unchecked() -> Generator[None]:
    """Within it, `current` is `None`: `answer.edits` applies every edit alone
    (`edits.edited_definition`), with no code index or graph check. For tests and tools that
    serve no request. A served route opens `checking`."""
    token = _CHECKS.set(_UNCHECKED)
    try:
        yield
    finally:
        _CHECKS.reset(token)


def current() -> EditChecks | None:
    """The checks `checking` set, or `None` inside `unchecked`.

    Raises:
        ChecksNotOpen: neither scope is open.
    """
    held = _CHECKS.get()
    if held is None:
        raise ChecksNotOpen("an edit is offered outside edit_checks.checking")
    if held is _UNCHECKED:
        return None
    assert isinstance(held, tuple)
    return held[0]


def checked_edit(
    checks: EditChecks,
    base: Mapping[str, Any],
    edit: Mapping[str, Any],
    *,
    base_id: str,
    rules: IdentityRules,
) -> tuple[str, bytes]:
    """The id and canonical bytes of `edit` applied to the public definition `base` of
    `base_id`, checked as route 5 checks it. The checks run in order: the codes its `set.slots` binds
    (`check_slot_codes`), the edit itself (`edits.edited_definition`), then the role members
    and facet values its `set` binds (`check_graph_refs`). A facet value `base` binds already is
    accepted.

    Raises:
        ProblemError: as `check_slot_codes`, `edited_definition` and `check_graph_refs`
            raise.
    """
    changes = edit.get("set", {})
    changes = changes if isinstance(changes, dict) else {}
    check_slot_codes(checks, changes.get("slots"))
    edited = edited_definition(base, edit, base_id=base_id, rules=rules)
    check_graph_refs(
        checks,
        roles=changes.get("roles"),
        facets=changes.get("facets"),
        pointer="/set",
        aliases=rules.aliases,
        kept=base.get("facets"),
    )
    return edited


def check_graph_refs(
    checks: EditChecks,
    *,
    roles: object,
    facets: object,
    pointer: str,
    aliases: Mapping[str, str],
    kept: object = None,
) -> None:
    """Refuse the first role member or facet value of `roles` and `facets`, the bindings a
    request states under `pointer` (`/definition` or `/set`), that is no graph node. Also refuse the
    first role member the role rule refuses (`role_kinds.check_role_kinds`, the rule the
    Datasets mint and route 4 refuse by). A member of any role, `place` included, that the graph
    has no node for, such as a spoken name, is refused, and so is a node of a kind its flow
    role does not take. A facet value, every one of a `set` included, that the graph has no node
    for, such as a frame's unit label `USD/constant/2024/donor`, is refused. No observation is
    published under it, so the engine cannot describe the dataset. A provenance the code index
    declares (a dataset, a member of one or a composite, such as the DFO layer's
    `provenance/ONEDAC2aBilateral`, which has no graph node) is accepted. So is a value the
    edit base already binds on that axis, among the facets `kept`. Refs are read under their
    node `aliases`, as the canonicaliser stores them, in one `typeOf` read of the bound
    release's graph. That read also covers the members `check_role_kinds` asks for beside the refs
    above. A party the code index lists on another axis than its role's is read, and a party
    listed on the role's axis or a group the membership policy knows is not.

    Raises:
        ProblemError: `422 invalid_role_ref` at `{pointer}/roles/<role>/<index>` for a
            refused member, `422 requested_option_unavailable` at `{pointer}/facets/<axis>`
            for a facet value that is no node, and a retryable `503 service_unavailable` when
            the graph does not answer.
    """
    members = {
        role: [aliases.get(ref, ref) for ref in refs]
        for role, refs in (roles.items() if isinstance(roles, dict) else ())
        if isinstance(refs, list) and all(isinstance(ref, str) for ref in refs)
    }
    held = kept if isinstance(kept, dict) else {}
    values = {
        axis: [aliases.get(ref, ref) for ref in refs if ref not in _facet_refs(held.get(axis))]
        for axis, binding in (facets.items() if isinstance(facets, dict) else ())
        if (refs := _facet_refs(binding))
    }
    dcids = list(dict.fromkeys(dcid for refs in members.values() for dcid in refs))
    if not dcids and not any(values.values()):
        return
    # Imported where used, as `role_kinds` imports it, so importing the route loads no resolvekit.
    from dfo_data_tools.indexes.entity_resolution.shared import shared_membership_policy

    code_index = checks.code_index
    policy = shared_membership_policy()
    values = {
        axis: [
            dcid
            for dcid in refs
            if axis != "provenance" or not _declared_provenance(code_index, dcid)
        ]
        for axis, refs in values.items()
    }
    facet_dcids = [dcid for refs in values.values() for dcid in refs]
    unknown = [
        dcid for dcid in dcids if dcid not in code_index.parties and policy.kind_of(dcid) is None
    ]
    read_types = _types_once(checks.types, also=[*unknown, *facet_dcids])
    try:
        check_role_kinds(members, read_types=read_types, code_index=code_index, family=None)
        types = read_types([])
    except RoleKindRefused as refused:
        index = members[refused.role].index(refused.dcid)
        raise ProblemError(
            "invalid_role_ref",
            detail=str(refused),
            pointer=f"{pointer}/roles/{refused.role}/{index}",
        ) from None
    except _GRAPH_ERRORS:
        raise _graph_unavailable() from None
    for role, refs in members.items():
        for index, dcid in enumerate(refs):
            if dcid in unknown and types[dcid] is None:
                raise ProblemError(
                    "invalid_role_ref",
                    detail=f"{dcid} is not in the graph.",
                    pointer=f"{pointer}/roles/{role}/{index}",
                )
    for axis, refs in values.items():
        for dcid in refs:
            if types[dcid] is None:
                raise ProblemError(
                    "requested_option_unavailable",
                    detail=(
                        f"{dcid} is not in the graph, so no {axis} facet holds it. "
                        f"GET /v2/datasets/{{id}}/options lists the {axis} facets a dataset holds."
                    ),
                    pointer=f"{pointer}/facets/{axis}",
                )


def check_slot_codes(checks: EditChecks, slots: object) -> None:
    """Refuse the first code an edit's `set.slots` binds to a constraint slot whose property
    is a code system the bound release's code index has. The refusal is where the index has no code of
    that system by that id. A slot of a property the index has no system for is left to
    the canonicaliser, which checks every slot against the definition's family.

    Raises:
        ProblemError: `422 requested_option_unavailable` at `/set/slots/<property>`.
    """
    if not isinstance(slots, dict) or not slots:
        return
    code_index = checks.code_index
    for prop, binding in slots.items():
        if prop not in code_index.declarations:
            continue
        for code in _slot_codes(binding):
            row = code_index.code_by_dcid(code)
            if row is None or row.code_system != prop:
                raise ProblemError(
                    "requested_option_unavailable",
                    detail=(
                        f"{code} is no {prop} code. GET /v2/datasets/{{id}}/options?axis="
                        f"{prop} lists the codes the dataset offers."
                    ),
                    pointer=f"/set/slots/{prop}",
                )


def _graph_unavailable() -> ProblemError:
    return ProblemError(
        "service_unavailable",
        detail="The graph did not answer.",
        retry_after=CAPACITY_RETRY_AFTER_SECONDS,
    )


def _slot_codes(binding: object) -> list[str]:
    """The code an edit's slot binding `binding` names. A binding of another form names none,
    and `edits.apply_edit` refuses it."""
    return [binding] if isinstance(binding, str) else []


def _types_once(read: TypesRead, *, also: list[str]) -> TypesRead:
    """`read`, memoised, with the dcids `also` read in the first call, so the role validator
    asks for the dcids it needs and the other checks add theirs to the same batch. A
    later call reads only what no earlier call read."""
    held: dict[str, Sequence[str] | None] = {}

    def types(dcids: list[str]) -> Mapping[str, Sequence[str] | None]:
        wanted = list(dict.fromkeys([*dcids, *also]))
        if missing := [dcid for dcid in wanted if dcid not in held]:
            held.update(read(missing))
        return {dcid: held[dcid] for dcid in wanted}

    return types


def _declared_provenance(code_index: CodeIndex, ref: str) -> bool:
    """Whether the code index declares the provenance `ref`: a dataset, a member provenance of
    one or a composite."""
    return (
        ref in code_index.datasets
        or code_index.dataset_of(ref) != ref
        or code_index.composite(ref) is not None
    )


def _facet_refs(binding: object) -> list[str]:
    """The node refs of the public facet binding `binding`: its value, or every one of its `set`.
    `null` and a national currency name no node."""
    if isinstance(binding, str):
        return [binding]
    if isinstance(binding, dict) and isinstance(refs := binding.get("set"), list):
        return [ref for ref in refs if isinstance(ref, str)]
    return []
