"""The checks route 5 runs on a definition's role members, facet values and slot codes
against the bound release, on an edit beside applying it (`checked_edit`), and on whether a
version of a definition can build (`check_buildable`).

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
import json
import logging
import re
from collections.abc import Callable, Collection, Generator, Iterable, Mapping, Sequence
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
    kinds_to_read,
)
from dfo_apis.search.runtime.errors import GraphInfraError
from dfo_apis.stores.specs.definition import ENGINE_ROLES, PARTIES, ROLES
from dfo_apis.stores.specs.node_names import bound_ids, canonical_id, later_names, node_names
from dfo_apis.stores.specs.runtime import left_out_codes, unread_members
from dfo_apis.stores.specs.v2 import IdentityRules
from dfo_apis.v2.builds import CAPACITY_RETRY_AFTER_SECONDS
from dfo_apis.v2.edits import edited_definition, escaped
from dfo_apis.v2.problems import ProblemError
from dfo_data_tools.datacommons.graph.errors import GraphOmittedDcidsError, GraphReadError
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline, request_deadline
from dfo_data_tools.platform.vocabulary.roles import role_key_axis

GRAPH_ERRORS = (GraphReadError, GraphInfraError)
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
        later = later_names(aliases)
        wanted = list(
            dict.fromkeys(name for dcid in dcids for name in node_names(dcid, aliases, later))
        )
        if not wanted:
            return
        try:
            self.types(wanted)
        except GRAPH_ERRORS:
            raise graph_unavailable() from None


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
    """One `checking` scope: `failure` is the graph error of the `typeOf` read that failed the
    scope, `None` while none has. Edits checked after it are not offered. `omitted` holds the
    nodes the graph left out of a read that did not fail the scope, each with that read's
    error. Only the edits that bind one of them are not offered."""

    subject: str
    failure: Exception | None = field(default=None)
    omitted: dict[str, Exception] = field(default_factory=dict)

    @property
    def unanswered(self) -> bool:
        """Whether the graph left a check of the scope unanswered, by a failed read or an
        omitted node, so an answer built in it can lack an edit route 5 would store."""
        return self.failure is not None or bool(self.omitted)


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
    graph again. The failure logs one warning naming `subject`, the request the
    scope serves. The next scope asks again.

    The first read that fails because the graph omits nodes it names
    (`GraphOmittedDcidsError`) leaves the scope open: the read's other nodes are read once
    more without them, and a later read of an omitted node raises the same error at once. A
    second failure of any kind fails the scope, so a scope makes at most two failed reads. A
    read that runs out of time is not made again.

    With `deadline`, a `time.monotonic` instant, every read of the scope runs under it as well
    as under the request's own deadline, and one that crosses it has failed. A check whose nodes
    an earlier read gave needs no read, so it stands after the deadline too."""
    scope = CheckScope(subject=subject)

    def read(dcids: list[str]) -> Mapping[str, Sequence[str] | None]:
        if deadline is None:
            return checks.types(dcids)
        with request_deadline(bounded_deadline(deadline) or deadline):
            return checks.types(dcids)

    def fail(error: GraphReadError | GraphInfraError) -> None:
        scope.failure = error
        logger.warning(
            "the edits of %s are not offered: %s, upstream status %s",
            subject,
            type(error).__name__,
            error.upstream_status,
        )

    def types(dcids: list[str]) -> Mapping[str, Sequence[str] | None]:
        if scope.failure is not None:
            raise scope.failure.with_traceback(None)
        if omission := next((scope.omitted[d] for d in dcids if d in scope.omitted), None):
            raise omission.with_traceback(None)
        try:
            return read(dcids)
        except GRAPH_ERRORS as error:
            omitted = omitted_of(error).intersection(dcids)
            if scope.omitted or not omitted:
                fail(error)
                raise
            scope.omitted = dict.fromkeys(omitted, error)
            logger.warning(
                "the edits of %s that bind any of %d nodes the graph omits are not offered: "
                "%s, upstream status %s",
                subject,
                len(omitted),
                type(error).__name__,
                error.upstream_status,
            )
            if rest := [dcid for dcid in dcids if dcid not in omitted]:
                try:
                    read(rest)
                except GRAPH_ERRORS as second:
                    fail(second)
            raise

    token = _CHECKS.set((replace(checks, types=types), scope))
    try:
        yield scope
    finally:
        _CHECKS.reset(token)


def omitted_of(error: BaseException) -> frozenset[str]:
    """The nodes the graph omitted from the read that raised `error`, read off the typed fault
    the graph client raises its read error from. Empty for a failure of anything else."""
    cause: BaseException | None = error
    while cause is not None:
        if isinstance(cause, GraphOmittedDcidsError):
            return frozenset(cause.dcids)
        cause = cause.__cause__
    return frozenset()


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
    (`EditChecks.prime`). The scope records what the graph does not answer, so the edits
    that need it are not offered. Inside `unchecked` it reads nothing."""
    checks = current()
    if checks is None:
        return
    # The scope records the failure, and the edits it leaves unchecked are not offered.
    with contextlib.suppress(ProblemError):
        checks.prime(dcids, aliases=aliases)


def check_buildable(canonical: bytes, *, pointer: Callable[[str], str]) -> None:
    """Refuse the canonical public base definition `canonical` where no version of it can build
    (`runtime.unread_members`, the members `engine_query.legacy_build_definition` refuses).
    `pointer` gives the JSON pointer of the posted member behind a member of the definition.

    `open_roles: ["place"]` is refused with them. A definition that names no place reads every
    place, so the refusal keeps one id for that meaning.

    Raises:
        ProblemError: `422 requested_option_unavailable` at the first such member, naming the
            edit that builds.
    """
    document = json.loads(canonical)
    for member in unread_members(document):
        if member == "open_roles":
            opened = [role for role in document["open_roles"] if role not in PARTIES]
            adding_up, _ = left_out_codes(document)
            detail = " ".join(_named_instead(role, adding_up=adding_up) for role in opened)
        elif member.startswith("roles/"):
            role = member.removeprefix("roles/")
            detail = f"No data has a role {role!r}. roles takes provider, recipient and place."
            member = f"roles/{role.replace('~', '~0').replace('/', '~1')}"
        else:
            detail = (
                "A version cannot be limited to figures with no provenance. Leave provenance "
                "out of facets, or name a source."
            )
        raise ProblemError("requested_option_unavailable", detail=detail, pointer=pointer(member))


def check_stated_roles(definition: Mapping[str, Any], roles: Iterable[str], *, at: str) -> None:
    """Refuse a graph's name for a side of a flow, such as `creditor`, among `roles`, the roles
    the request states under the pointer `at` for the public base definition `definition` of a
    measure. Search describes a measure by provider and recipient alone. A definition of one
    variable takes the names the variable declares, which tell two roles on one side apart.

    Raises:
        ProblemError: `422 requested_option_unavailable` at the role, naming the side.
    """
    if "variable" in definition["shape"]:
        return
    for role in roles:
        if role not in ENGINE_ROLES and (axis := role_key_axis(role)) is not None:
            raise ProblemError(
                "requested_option_unavailable",
                detail=f"A measure has no role {role}. Name this side {ROLES[axis]}.",
                pointer=f"{at}/{role}",
            )


def _named_instead(role: str, *, adding_up: Collection[str]) -> str:
    """What a definition states in place of the open role `role`, no provider or recipient.
    `adding_up` are the code columns it leaves out that an `aggregate` step over it may name."""
    if role == "place":
        return (
            "Leave place out of open_roles. Without it, a measure observed at places holds every "
            "place, and one of flows between a provider and a recipient has no place."
        )
    if role in adding_up:
        return (
            f"open_roles takes provider and recipient, not {role}. Leave {role} out, and for a line "
            "for each code derive from the dataset with an aggregate step directly over it, whose "
            f'by names {role} and each other column to keep, such as "by": ["{role}"].'
        )
    return (
        f"open_roles takes provider and recipient, not {role}. For a line for each code, set "
        f"shape.slots.{role} to a set of codes."
    )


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
    (`check_slot_codes`), the edit itself (`edits.edited_definition`), whether the result can
    build (`check_buildable`), the names of the roles it states (`check_stated_roles`), the codes
    its `set.shape` binds, then the role members and facet
    values its `set` binds (`check_graph_refs`). A code or facet value `base` binds already is
    accepted.

    Raises:
        ProblemError: as `check_slot_codes`, `edited_definition`, `check_buildable` and
            `check_graph_refs` raise.
    """
    changes = edit.get("set", {})
    changes = changes if isinstance(changes, dict) else {}
    slots = changes.get("slots")
    if isinstance(slots, dict):
        # A binding of another form than one code answers 400 (`edits.apply_edit`).
        single = {prop: code for prop, code in slots.items() if isinstance(code, str)}
        check_slot_codes(checks, single, pointer="/set/slots", rules=rules, kept=shape_slots(base))
    edited = edited_definition(base, edit, base_id=base_id, rules=rules)

    def pointer(member: str) -> str:
        name, _, axis = member.partition("/")
        stated = name in changes and (not axis or axis in changes[name])
        return f"/set/{member}" if stated else "/base"

    check_buildable(edited[1], pointer=pointer)
    if isinstance(roles := changes.get("roles"), dict):
        check_stated_roles(base, roles, at="/set/roles")
    check_slot_codes(
        checks,
        shape_slots(changes),
        pointer="/set/shape/slots",
        rules=rules,
        kept=shape_slots(base),
        systems_only=True,
    )
    check_graph_refs(
        checks,
        roles=changes.get("roles"),
        facets=changes.get("facets"),
        pointer="/set",
        aliases=rules.aliases,
        kept=base.get("facets"),
    )
    return edited


type _NameSet = tuple[str, tuple[str, ...], Callable[[str], bool]]
"""A ref as a request writes it, its name set (`node_names`), and the test of a name that
counts as a node without a read."""


@dataclass(frozen=True)
class _BoundRefs:
    """The refs `check_graph_refs` checks: each role's members and each facet axis's values
    less the ones the edit base binds on that axis."""

    members: dict[str, list[_NameSet]]
    values: dict[str, list[_NameSet]]

    def unheld(self) -> list[str]:
        """Every name of the refs that count as a node only by a read (`_held_alone`)."""
        return [
            name
            for entries in (*self.members.values(), *self.values.values())
            for _ref, names, held_without_read in entries
            if not _held_alone(names, held_without_read)
            for name in names
        ]


def is_listed_party(code_index: CodeIndex, name: str) -> bool:
    """Whether the code index lists the party `name`, or the membership policy has it as a group."""
    # Imported where used, as `role_kinds` imports it, so a check of no member loads no
    # resolvekit.
    from dfo_data_tools.indexes.entity_resolution.shared import shared_membership_policy

    return name in code_index.parties or shared_membership_policy().kind_of(name) is not None


def _bound_refs(
    code_index: CodeIndex,
    *,
    roles: object,
    facets: object,
    aliases: Mapping[str, str],
    kept: object,
) -> _BoundRefs:
    """The refs of the bindings `roles` and `facets`, as `check_graph_refs` takes them."""
    later = later_names(aliases)
    held = kept if isinstance(kept, dict) else {}

    def listed(name: str) -> bool:
        return is_listed_party(code_index, name)

    def declared(axis: str) -> Callable[[str], bool]:
        return lambda name: axis == "provenance" and _declared_provenance(code_index, name)

    return _BoundRefs(
        members={
            role: [(ref, node_names(ref, aliases, later), listed) for ref in refs]
            for role, refs in (roles.items() if isinstance(roles, dict) else ())
            if isinstance(refs, list) and all(isinstance(ref, str) for ref in refs)
        },
        values={
            axis: [
                (ref, node_names(ref, aliases, later), declared(axis))
                for ref in refs
                if ref not in _facet_refs(held.get(axis))
            ]
            for axis, binding in (facets.items() if isinstance(facets, dict) else ())
            if (refs := _facet_refs(binding))
        },
    )


def names_read(
    checks: EditChecks,
    *,
    roles: object,
    facets: object,
    aliases: Mapping[str, str],
    kept: object = None,
) -> list[str]:
    """The node names whose `typeOf` `check_graph_refs` reads for the same bindings, each
    once: the names that count as a node only by a read, and the members the role rule types
    (`role_kinds.kinds_to_read`), such as a party the code index lists on another axis than
    its role's. Empty where the check asks the graph nothing."""
    refs = _bound_refs(checks.code_index, roles=roles, facets=facets, aliases=aliases, kept=kept)
    members = {
        role: [names[0] for _, names, _ in entries] for role, entries in refs.members.items()
    }
    return list(
        dict.fromkeys([*refs.unheld(), *kinds_to_read(members, code_index=checks.code_index)])
    )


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
    code_index = checks.code_index
    refs = _bound_refs(code_index, roles=roles, facets=facets, aliases=aliases, kept=kept)
    if not any(refs.members.values()) and not any(refs.values.values()):
        return
    read_types = _types_once(checks.types, also=refs.unheld())
    try:
        types = read_types([])
    except GRAPH_ERRORS:
        raise graph_unavailable() from None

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
    for role, entries in refs.members.items():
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
            dcid=refs.members[refused.role][index][0],
            kind=refused.kind,
            allowed=refused.allowed,
            family=None,
        )
        raise ProblemError(
            "invalid_role_ref",
            detail=str(written),
            pointer=f"{pointer}/roles/{refused.role}/{index}",
        ) from None
    except GRAPH_ERRORS:
        raise graph_unavailable() from None
    for role, entries in refs.members.items():
        for index, (ref, _names, _held) in enumerate(entries):
            if (role, index) in absent:
                raise ProblemError(
                    "invalid_role_ref",
                    detail=f"{ref} is not in the graph.",
                    pointer=f"{pointer}/roles/{role}/{index}",
                )
    for axis, entries in refs.values.items():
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


def shape_slots(definition: Mapping[str, Any]) -> object:
    """The constraint slots of the shape `definition` states, or None where it states none."""
    shape = definition.get("shape")
    return shape.get("slots") if isinstance(shape, dict) else None


def _held_alone(names: tuple[str, ...], held_without_read: Callable[[str], bool]) -> bool:
    """Whether the name set `names` counts as a node without a read: it is one name, and
    `held_without_read` holds it. A set of several names is resolved by the graph alone."""
    return len(names) == 1 and held_without_read(names[0])


NODE_ID = re.compile("[!-9;-~]{1,128}")
"""What a new request can give as the id of a node that the API does not list: at most 128
characters of printable ASCII, with no space and no colon. A person's own text does not fit it, and
what a stored definition has is not checked against it."""


def check_slot_codes(
    checks: EditChecks,
    slots: object,
    *,
    pointer: str,
    rules: IdentityRules,
    kept: object = None,
    systems_only: bool = False,
) -> None:
    """Refuse the first code that `slots`, the constraint slots a request states under `pointer`,
    binds to a slot that cannot have it (`unknown_codes`) under any name of the code (`node_names`).
    A build reads no row for such a code, so a set holding one would answer a smaller figure. A
    code that the slots `kept` of the edit base bind there, or that the taxonomy records, is
    accepted, and so is any value of a property with no code system under `systems_only`, for the
    slots of a whole shape, which can be a stored one. The canonicaliser checks every slot against the definition's family.

    Raises:
        ProblemError: `422 requested_option_unavailable` at `{pointer}/<property>`.
    """
    if not isinstance(slots, dict) or not slots:
        return
    code_index = checks.code_index
    aliases = rules.aliases
    later = later_names(aliases)
    held = kept if isinstance(kept, dict) else {}
    for prop, binding in slots.items():
        if systems_only and prop not in code_index.declarations:
            continue
        bound = bound_ids(held.get(prop), aliases)
        for code in _slot_codes(binding):
            names = node_names(canonical_id(code, aliases), aliases, later)
            if names[0] in bound or not rules.recorded_codes.get(prop, frozenset()).isdisjoint(
                names
            ):
                continue
            if len(unknown_codes(names, prop, index=code_index)) == len(names):
                raise ProblemError(
                    "requested_option_unavailable",
                    detail=(
                        f"{code} is no {prop} code. GET /v2/datasets/{{id}}/options?axis="
                        f"{prop} lists the codes a dataset offers."
                        if prop in code_index.declarations
                        else f"{prop} takes an id of at most 128 characters of ASCII, with no "
                        "space and no colon."
                    ),
                    pointer=f"{pointer}/{escaped(prop)}",
                )


def unknown_codes(codes: Iterable[str], prop: str, *, index: CodeIndex) -> list[str]:
    """Those of `codes` that no constraint slot of the property `prop` can newly have. Where `index`
    has a code system for it, a slot has a code of that system or a value that states none. Where it
    has no system, a source can write a literal or a node with no type there, so a slot has any id of
    the form `NODE_ID`."""
    if (declaration := index.declarations.get(prop)) is None:
        return [code for code in codes if not NODE_ID.fullmatch(code)]
    return [
        code
        for code in codes
        if code not in declaration.not_stated
        and ((row := index.code_by_dcid(code)) is None or row.code_system != prop)
    ]


def graph_unavailable() -> ProblemError:
    return ProblemError(
        "service_unavailable",
        detail="The graph did not answer.",
        retry_after=CAPACITY_RETRY_AFTER_SECONDS,
    )


def _slot_codes(binding: object) -> list[str]:
    """The codes the public slot binding `binding` names: its value, the one an `exact` binding
    takes without its descendants, or every one of its `set`."""
    if isinstance(binding, dict) and isinstance(exact := binding.get("exact"), str):
        return [exact]
    return _facet_refs(binding)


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
    """The node refs of the public facet binding `binding`: its value, or every one of its
    `set`. A binding of another form, such as `null` or a national currency, names no node."""
    if isinstance(binding, str):
        return [binding]
    if isinstance(binding, dict) and isinstance(refs := binding.get("set"), list):
        return [ref for ref in refs if isinstance(ref, str)]
    return []
