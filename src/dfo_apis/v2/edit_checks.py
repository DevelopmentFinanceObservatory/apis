"""The checks route 5 runs on a definition and an edit against the bound release.

Routes 4 and 7 check every edit they offer the same way, inside `checking`, so that an offered edit
is one route 5 stores. `typeOf` reads are memoised for the checks' lifetime.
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
"""What the two graph clients raise when the graph does not answer."""


@dataclass(frozen=True)
class EditChecks:
    code_index: CodeIndex
    types: TypesRead

    def prime(self, dcids: Iterable[str], *, aliases: Mapping[str, str]) -> None:
        """Raises `ProblemError` (a retryable `503`) when the graph does not answer."""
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
    read = graph_types(graph)
    held: dict[str, Sequence[str] | None] = {}

    def types(dcids: list[str]) -> Mapping[str, Sequence[str] | None]:
        if missing := [dcid for dcid in dict.fromkeys(dcids) if dcid not in held]:
            held.update(read(missing))
        return {dcid: held[dcid] for dcid in dcids}

    return EditChecks(code_index=code_index, types=types)


logger = logging.getLogger(__name__)


class NodeNamesConflict(RuntimeError):
    """Two names of one node are each a graph node.

    A fault of the graph release that no request can cause, so it answers `500` and never becomes an
    offered edit's `reason`.
    """


class ChecksNotOpen(RuntimeError):
    """An offered edit is checked outside `checking` and `unchecked`."""


@dataclass
class CheckScope:
    """One `checking` scope. A `failure` fails the scope, while an `omitted` node only stops the
    edits that bind it.
    """

    subject: str
    failure: Exception | None = field(default=None)
    omitted: dict[str, Exception] = field(default_factory=dict)

    @property
    def unanswered(self) -> bool:
        """Whether an answer built in the scope can lack an edit route 5 would store."""
        return self.failure is not None or bool(self.omitted)


_UNCHECKED = object()
_CHECKS: ContextVar[tuple[EditChecks, CheckScope] | object | None] = ContextVar(
    "v2_edit_checks", default=None
)


@contextmanager
def checking(
    checks: EditChecks, *, subject: str, deadline: float | None = None
) -> Generator[CheckScope]:
    """Within it, `current` is `checks`, and the scope it yields records a failed `typeOf` read.

    A failed read fails the scope, with no further reads. The first read that omits nodes is tried
    again without them, so a scope makes at most two failed reads. Reads also run under `deadline`,
    a `time.monotonic` instant.
    """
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
    """Empty for a failure of anything but omitted nodes."""
    cause: BaseException | None = error
    while cause is not None:
        if isinstance(cause, GraphOmittedDcidsError):
            return frozenset(cause.dcids)
        cause = cause.__cause__
    return frozenset()


@contextmanager
def unchecked() -> Generator[None]:
    """Within it, edits are applied with no code index or graph check, for tests and tools that
    serve no request.
    """
    token = _CHECKS.set(_UNCHECKED)
    try:
        yield
    finally:
        _CHECKS.reset(token)


def current() -> EditChecks | None:
    """Raises `ChecksNotOpen` when neither scope is open."""
    held = _CHECKS.get()
    if held is None:
        raise ChecksNotOpen("an edit is offered outside edit_checks.checking")
    if held is _UNCHECKED:
        return None
    assert isinstance(held, tuple)
    return held[0]


def prime(dcids: Iterable[str], *, aliases: Mapping[str, str]) -> None:
    """What the graph does not answer is recorded, so the edits that need it are not offered."""
    checks = current()
    if checks is None:
        return
    # The scope records the failure.
    with contextlib.suppress(ProblemError):
        checks.prime(dcids, aliases=aliases)


def check_buildable(canonical: bytes, *, pointer: Callable[[str], str]) -> None:
    """Refuse the canonical definition where no version of it can build.

    `open_roles: ["place"]` is refused too, so that a definition naming no place, which reads every
    place, keeps one id. Raises `ProblemError` (`422`).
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
    """Refuse a graph's name for a side of a flow, such as `creditor`, among `roles`.

    Search describes a measure by provider and recipient alone, but a definition of one variable
    takes the names the variable declares. Raises `ProblemError` (`422`).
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
    """The id and canonical bytes of `edit` applied to `base`, checked as route 5 checks it.

    A code or facet value `base` binds already is accepted. Raises `ProblemError`.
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


@dataclass(frozen=True)
class _BoundRefs:
    members: dict[str, list[_NameSet]]
    values: dict[str, list[_NameSet]]

    def unheld(self) -> list[str]:
        return [
            name
            for entries in (*self.members.values(), *self.values.values())
            for _ref, names, held_without_read in entries
            if not _held_alone(names, held_without_read)
            for name in names
        ]


def is_listed_party(code_index: CodeIndex, name: str) -> bool:
    # Imported where used, so that a check of no member loads no resolvekit.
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
    """The node names whose `typeOf` `check_graph_refs` reads for the same bindings."""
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
    """Refuse the first role member or facet value a request states that is no graph node, and the
    first member whose kind its flow role does not take.

    A listed party, a known group and a declared provenance count without a read, as does a value
    the base binds already (`kept`). A ref stands for all its alias names, so an alias row does not
    change the verdict.

    Raises `ProblemError` (`422`, or a retryable `503`), and `NodeNamesConflict` when two names of
    one ref are graph nodes.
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
    shape = definition.get("shape")
    return shape.get("slots") if isinstance(shape, dict) else None


def _held_alone(names: tuple[str, ...], held_without_read: Callable[[str], bool]) -> bool:
    """A set of several names is resolved by the graph alone."""
    return len(names) == 1 and held_without_read(names[0])


NODE_ID = re.compile("[!-9;-~]{1,128}")
"""The id of a node the API does not list, in a new request. Text a person wrote does not fit it,
and a stored definition is not checked against it.
"""


def check_slot_codes(
    checks: EditChecks,
    slots: object,
    *,
    pointer: str,
    rules: IdentityRules,
    kept: object = None,
    systems_only: bool = False,
) -> None:
    """Refuse the first code bound to a slot that cannot have it under any of its names.

    A build reads no row for such a code, so a set with one would answer a smaller figure. A code
    the base binds there (`kept`) or the taxonomy records is accepted, and under `systems_only` so
    is any value of a property with no code system. Raises `ProblemError` (`422`).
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
    """A property with no code system takes any `NODE_ID`, since a source can write a literal or a
    node with no type there.
    """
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
    if isinstance(binding, dict) and isinstance(exact := binding.get("exact"), str):
        return [exact]
    return _facet_refs(binding)


def _types_once(read: TypesRead, *, also: list[str]) -> TypesRead:
    """`read`, memoised, reading `also` in the first call, so that the checks share one batch."""
    held: dict[str, Sequence[str] | None] = {}

    def types(dcids: list[str]) -> Mapping[str, Sequence[str] | None]:
        wanted = list(dict.fromkeys([*dcids, *also]))
        if missing := [dcid for dcid in wanted if dcid not in held]:
            held.update(read(missing))
        return {dcid: held[dcid] for dcid in wanted}

    return types


def _declared_provenance(code_index: CodeIndex, ref: str) -> bool:
    return (
        ref in code_index.datasets
        or code_index.dataset_of(ref) != ref
        or code_index.composite(ref) is not None
    )


def _facet_refs(binding: object) -> list[str]:
    """A binding such as `null` or a national currency names no node."""
    if isinstance(binding, str):
        return [binding]
    if isinstance(binding, dict) and isinstance(refs := binding.get("set"), list):
        return [ref for ref in refs if isinstance(ref, str)]
    return []
