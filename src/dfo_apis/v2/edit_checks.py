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

import contextlib
import logging
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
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
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline, request_deadline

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
        """Read the `typeOf` of every name of `dcids`' name sets (`node_names`) in one batch,
        so the checks that follow find them read.

        Raises:
            ProblemError: a retryable `503 service_unavailable` when the graph does not
                answer.
        """
        later = _later_names(aliases)
        wanted = list(
            dict.fromkeys(name for dcid in dcids for name in node_names(dcid, aliases, later))
        )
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


class NodeNamesConflict(RuntimeError):
    """Two names of one node, a first name and a later name of the alias table, are each a node
    of the bound release's graph. It is a fault of the graph release that no request can cause
    or correct, so it reaches the route as an unhandled error, `500 internal_error`, and never
    becomes an offered edit's `reason`."""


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
def checking(
    checks: EditChecks, *, subject: str, deadline: float | None = None
) -> Generator[CheckScope]:
    """Within it, `current` is `checks`, which `answer.edits` checks every edit it offers by,
    and the scope it yields records a failed `typeOf` read. A failed read stays failed for
    the rest of the scope. Every later read raises the same error at once, without asking the
    graph again. The first failure logs one warning naming `subject`, the request the
    scope serves. The next scope asks again.

    With `deadline`, a `time.monotonic` instant, every read of the scope runs under it as well
    as under the request's own deadline, and one that crosses it has failed. A check whose nodes
    an earlier read gave needs no read, so it stands after the deadline too."""
    scope = CheckScope(subject=subject)

    def types(dcids: list[str]) -> Mapping[str, Sequence[str] | None]:
        if scope.failure is not None:
            raise scope.failure.with_traceback(None)
        try:
            if deadline is None:
                return checks.types(dcids)
            with request_deadline(bounded_deadline(deadline) or deadline):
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


def prime(dcids: Iterable[str], *, aliases: Mapping[str, str]) -> None:
    """Read the `typeOf` of `dcids` in one batch through the open `checking` scope
    (`EditChecks.prime`). A read the graph does not answer marks the scope failed, so the
    edits checked after it are not offered. Inside `unchecked` it reads nothing."""
    checks = current()
    if checks is None:
        return
    # The scope records the failure, and the edits it leaves unchecked are not offered.
    with contextlib.suppress(ProblemError):
        checks.prime(dcids, aliases=aliases)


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
    edit base already binds on that axis, among the facets `kept`.

    Each ref stands for its name set under the node `aliases` (`node_names`): its first name
    and every later name. A name held without a read is a party the code index lists or a
    group the membership policy knows (for a role member), or a provenance the code index
    declares (for a facet value). A set of one such name counts as a node without a read. In a
    set of several names every name is read: the one name the graph holds is checked, and
    where the graph holds none, a name held without a read stands, so an alias row leaves the
    verdict on a listed party with no graph node. Two names the graph holds are a fault of the
    graph release, which no request can cause or correct: it raises `NodeNamesConflict`,
    logged at error with the names, which the route answers as `500 internal_error`. Every
    read falls in one `typeOf` read of the bound release's graph, which also covers the
    members `check_role_kinds` asks for. A party the code index lists on another axis than
    its role's is read by that check. A refusal's detail names the ref as the request wrote
    it.

    Raises:
        ProblemError: `422 invalid_role_ref` at `{pointer}/roles/<role>/<index>` for a
            refused member, `422 requested_option_unavailable` at `{pointer}/facets/<axis>`
            for a facet value that is no node, and a retryable `503 service_unavailable` when
            the graph does not answer.
        NodeNamesConflict: two names of one ref are graph nodes.
    """
    later = _later_names(aliases)
    member_refs = {
        role: refs
        for role, refs in (roles.items() if isinstance(roles, dict) else ())
        if isinstance(refs, list) and all(isinstance(ref, str) for ref in refs)
    }
    held = kept if isinstance(kept, dict) else {}
    value_refs = {
        axis: [ref for ref in refs if ref not in _facet_refs(held.get(axis))]
        for axis, binding in (facets.items() if isinstance(facets, dict) else ())
        if (refs := _facet_refs(binding))
    }
    if not any(member_refs.values()) and not any(value_refs.values()):
        return
    # Imported where used, as `role_kinds` imports it, so importing the route loads no resolvekit.
    from dfo_data_tools.indexes.entity_resolution.shared import shared_membership_policy

    code_index = checks.code_index
    policy = shared_membership_policy()

    def listed(name: str) -> bool:
        return name in code_index.parties or policy.kind_of(name) is not None

    def declared(axis: str) -> Callable[[str], bool]:
        return lambda name: axis == "provenance" and _declared_provenance(code_index, name)

    # Each ref with its name set and the test of a name held without a read.
    member_sets = {
        role: [(ref, node_names(ref, aliases, later), listed) for ref in refs]
        for role, refs in member_refs.items()
    }
    value_sets = {
        axis: [(ref, node_names(ref, aliases, later), declared(axis)) for ref in refs]
        for axis, refs in value_refs.items()
    }
    sets = [entry for entries in (*member_sets.values(), *value_sets.values()) for entry in entries]
    read_types = _types_once(
        checks.types,
        also=[
            name
            for _ref, names, held_without_read in sets
            if not _held_alone(names, held_without_read)
            for name in names
        ],
    )
    try:
        types = read_types([])
    except _GRAPH_ERRORS:
        raise _graph_unavailable() from None

    def resolved(names: tuple[str, ...], held_without_read: Callable[[str], bool]) -> str | None:
        if _held_alone(names, held_without_read):
            return names[0]
        present = [name for name in names if types.get(name) is not None]
        if len(present) > 1:
            logger.error("the node aliases name several graph nodes: %s", present)
            raise NodeNamesConflict(f"the names {', '.join(present)} of one node are graph nodes")
        if present:
            return present[0]
        return next((name for name in names if held_without_read(name)), None)

    members: dict[str, list[str]] = {}
    absent: set[tuple[str, int]] = set()
    for role, entries in member_sets.items():
        members[role] = []
        for index, (_ref, names, held_without_read) in enumerate(entries):
            name = resolved(names, held_without_read)
            if name is None:
                absent.add((role, index))
            members[role].append(names[0] if name is None else name)
    try:
        check_role_kinds(members, read_types=read_types, code_index=code_index, family=None)
    except RoleKindRefused as refused:
        index = members[refused.role].index(refused.dcid)
        written = RoleKindRefused(
            role=refused.role,
            axis=refused.axis,
            dcid=member_refs[refused.role][index],
            kind=refused.kind,
            allowed=refused.allowed,
            family=None,
        )
        raise ProblemError(
            "invalid_role_ref",
            detail=str(written),
            pointer=f"{pointer}/roles/{refused.role}/{index}",
        ) from None
    except _GRAPH_ERRORS:
        raise _graph_unavailable() from None
    for role, refs in member_refs.items():
        for index, ref in enumerate(refs):
            if (role, index) in absent:
                raise ProblemError(
                    "invalid_role_ref",
                    detail=f"{ref} is not in the graph.",
                    pointer=f"{pointer}/roles/{role}/{index}",
                )
    for axis, entries in value_sets.items():
        for ref, names, held_without_read in entries:
            if resolved(names, held_without_read) is not None:
                continue
            raise ProblemError(
                "requested_option_unavailable",
                detail=(
                    f"{ref} is not in the graph, so no {axis} facet holds it. "
                    f"GET /v2/datasets/{{id}}/options lists the {axis} facets a dataset holds."
                ),
                pointer=f"{pointer}/facets/{axis}",
            )


def _held_alone(names: tuple[str, ...], held_without_read: Callable[[str], bool]) -> bool:
    """Whether the name set `names` counts as a node without a read: it is one name, and
    `held_without_read` holds it. A set of several names is resolved by the graph alone."""
    return len(names) == 1 and held_without_read(names[0])


def node_names(
    ref: str, aliases: Mapping[str, str], later: Mapping[str, Sequence[str]] | None = None
) -> tuple[str, ...]:
    """The name set of the node `ref` names under the node `aliases`: its first name, then
    every later name `aliases` maps to it, sorted. A stored definition holds first names, and
    after a rename the graph holds a later one. `later` is `aliases` inverted
    (`_later_names`), passed by a caller that resolves many refs."""
    first = aliases.get(ref, ref)
    later = _later_names(aliases) if later is None else later
    return (first, *later.get(first, ()))


def _later_names(aliases: Mapping[str, str]) -> dict[str, list[str]]:
    """Each first name of `aliases`, with the later names that map to it, sorted."""
    inverted: dict[str, list[str]] = {}
    for name, first in sorted(aliases.items()):
        inverted.setdefault(first, []).append(name)
    return inverted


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


def bound_refs(binding: object) -> list[str]:
    """The node refs a public definition's role members or facet binding names."""
    if isinstance(binding, list):
        return [ref for ref in binding if isinstance(ref, str)]
    return _facet_refs(binding)


def _facet_refs(binding: object) -> list[str]:
    """The node refs of the public facet binding `binding`: its value, or every one of its `set`.
    `null` and a national currency name no node."""
    if isinstance(binding, str):
        return [binding]
    if isinstance(binding, dict) and isinstance(refs := binding.get("set"), list):
        return [ref for ref in refs if isinstance(ref, str)]
    return []
