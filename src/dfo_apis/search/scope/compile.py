"""Compile a base identity, its scope entries and the axis tables to one selection, with no I/O.

An explicit entry is applied or refused as posted. Entries are weighed as explicit words, then
included entries, then switches; an included entry yields by being dropped, and a switch that
conflicts is refused. A partial option applies only to explicit entries, since only the user may
change the period. Stored options rank below every entry and above defaults, and a stored dataset
compiled with its stored options alone compiles to itself. The remaining axes take the first
preferred option that is available.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from dfo_apis.search.models.spec.scope import (
    DroppedEntry,
    Entry,
    Option,
    OptionAvailability,
    ScopeChoice,
)
from dfo_apis.search.models.spec.spec_id import identity_spec_id, mint_identity
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
)
from dfo_apis.search.models.terms.vocab import (
    ChoiceProvenance,
    ScopeAxis,
)
from dfo_apis.search.scope.edits import apply_binding
from dfo_apis.search.scope.tables import AxisTable, CompileFacts, Conflict
from dfo_apis.stores.specs.issued import IdentityVersion
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.views.members import canonical_identity

RefusalCode = Literal["requested_option_unavailable", "conflicting_requested_options"]


@dataclass(frozen=True, kw_only=True)
class Compiled:
    """A compiled selection.

    `identity` is canonical, except that a stored base no option edits keeps its stored form. Choice
    ids and the scope id name `base_spec_id`, the base as posted, which may differ from the
    canonical `spec_id`.
    """

    entries: tuple[Entry, ...]
    dropped: tuple[DroppedEntry, ...]
    choices: tuple[ScopeChoice, ...]
    identity: BaseIdentity
    spec_id: str
    base_spec_id: str


@dataclass(frozen=True, kw_only=True)
class Refusal:
    """A selection compile refuses. `entry` is the index of the refused entry among those
    posted, `blocker` the index of the entry it conflicts with, None when none does, and
    `cause` names what refused it."""

    code: RefusalCode
    entry: int
    cause: str
    blocker: int | None = None


@dataclass(frozen=True)
class HeldEntry:
    axis: ScopeAxis
    option_id: str


@dataclass(frozen=True)
class _Settled:
    option_id: str
    provenance: ChoiceProvenance
    index: int | None


def _conflicts(conflicts: Sequence[Conflict]) -> Mapping[frozenset[str], str]:
    return {frozenset((c.first, c.second)): c.cause for c in conflicts}


def _unavailable(tables: Mapping[ScopeAxis, AxisTable], entry: Entry) -> str | None:
    table = tables.get(entry.axis)
    if table is None:
        return "axis_absent"
    option = table.option(entry.option_id)
    if option is None:
        return "option_unknown"
    if option.availability.status == "unavailable":
        return option.availability.code or "option_unavailable"
    if option.availability.status == "partial" and entry.provenance != "explicit":
        return option.availability.code or "option_partial"
    return None


def _first_conflict(
    option_id: str,
    settled: Mapping[ScopeAxis, _Settled],
    conflicts: Mapping[frozenset[str], str],
    *,
    axis: ScopeAxis,
) -> tuple[_Settled, str] | None:
    for other_axis, other in settled.items():
        if other_axis == axis:
            continue
        cause = conflicts.get(frozenset((option_id, other.option_id)))
        if cause is not None:
            return other, cause
    return None


def compile(
    base: BaseIdentity,
    entries: Sequence[Entry],
    facts: CompileFacts,
    *,
    identity_version: IdentityVersion,
    held: Sequence[HeldEntry] = (),
    stored: bool = False,
) -> Compiled | Refusal:
    """The selection `entries` make over `base`, or the refusal of it.

    `stored` keeps a base's spelling where nothing edits it.
    """
    tables = {table.axis: table for table in facts.axes}
    order = [table.axis for table in facts.axes]
    conflicts = _conflicts(facts.conflicts)

    explicit = [(i, e) for i, e in enumerate(entries) if e.provenance == "explicit"]
    explicit_axes = {entry.axis for _, entry in explicit}
    fixed: dict[ScopeAxis, _Settled] = {}
    for i, entry in explicit:
        if entry.read_from_text and (
            refusal := _admit_explicit(i, entry, fixed, tables, conflicts)
        ):
            return refusal

    rank = {axis: n for n, axis in enumerate(order)}
    carried = sorted(
        ((i, e) for i, e in enumerate(entries) if e.provenance == "carried"),
        key=lambda pair: (rank.get(pair[1].axis, len(rank)), pair[1].option_id, pair[0]),
    )
    dropped: list[DroppedEntry] = []
    for i, entry in carried:
        if entry.axis in explicit_axes or entry.axis in fixed:
            cause = "entry_on_axis"
        else:
            cause = _unavailable(tables, entry)
            if cause not in (None, "axis_absent", "option_unknown"):
                cause = "option_unavailable"
            if cause is None and _first_conflict(
                entry.option_id, fixed, conflicts, axis=entry.axis
            ):
                cause = "conflicts_with_entry"
        if cause is not None:
            dropped.append(DroppedEntry(entry=entry, cause=cause))
            continue
        fixed[entry.axis] = _Settled(entry.option_id, "carried", i)

    for i, entry in explicit:
        if entry.switched and (refusal := _admit_explicit(i, entry, fixed, tables, conflicts)):
            return refusal

    kept = _kept(held, tables, fixed=fixed, conflicts=conflicts)
    active: dict[ScopeAxis, _Settled] = {}
    for axis in order:
        if axis in fixed:
            active[axis] = fixed[axis]
            continue
        if axis in kept:
            active[axis] = kept[axis]
            continue
        settled = _derived_default(
            tables[axis], fixed=fixed, kept=kept, derived=active, conflicts=conflicts
        )
        if isinstance(settled, Refusal):
            return settled
        active[axis] = settled

    base_spec_id = identity_spec_id(base)
    identity, spec_id = _compiled_identity(
        base, base_spec_id, tables, order, active, stored=stored, identity_version=identity_version
    )
    choices = tuple(
        ScopeChoice(
            id=f"{base_spec_id}:{axis}",
            axis=axis,
            rule=tables[axis].rule_of(active[axis].option_id),
            provenance=active[axis].provenance,
            active=active[axis].option_id,
            options=[
                _offered(option, axis=axis, active=active[axis], fixed=fixed, conflicts=conflicts)
                for option in tables[axis].options
            ],
        )
        for axis in order
    )
    applied = tuple(
        entries[settled.index]
        for axis in order
        if (settled := fixed.get(axis)) is not None and settled.index is not None
    )
    return Compiled(
        entries=applied,
        dropped=tuple(dropped),
        choices=choices,
        identity=identity,
        spec_id=spec_id,
        base_spec_id=base_spec_id,
    )


def _admit_explicit(
    index: int,
    entry: Entry,
    fixed: dict[ScopeAxis, _Settled],
    tables: Mapping[ScopeAxis, AxisTable],
    conflicts: Mapping[frozenset[str], str],
) -> Refusal | None:
    if (prior := fixed.get(entry.axis)) is not None:
        if prior.option_id == entry.option_id:
            return None
        return Refusal(
            code="conflicting_requested_options",
            entry=index,
            cause=f"both_on_{entry.axis}",
            blocker=prior.index,
        )
    if (cause := _unavailable(tables, entry)) is not None:
        return Refusal(code="requested_option_unavailable", entry=index, cause=cause)
    if (hit := _first_conflict(entry.option_id, fixed, conflicts, axis=entry.axis)) is not None:
        other, cause = hit
        return Refusal(
            code="conflicting_requested_options", entry=index, cause=cause, blocker=other.index
        )
    fixed[entry.axis] = _Settled(entry.option_id, "explicit", index)
    return None


def _kept(
    held: Sequence[HeldEntry],
    tables: Mapping[ScopeAxis, AxisTable],
    *,
    fixed: Mapping[ScopeAxis, _Settled],
    conflicts: Mapping[frozenset[str], str],
) -> dict[ScopeAxis, _Settled]:
    kept: dict[ScopeAxis, _Settled] = {}
    for entry in held:
        table = tables.get(entry.axis)
        if (
            entry.axis in fixed
            or entry.axis in kept
            or table is None
            or table.option(entry.option_id) is None
            or _first_conflict(entry.option_id, fixed, conflicts, axis=entry.axis) is not None
        ):
            continue
        kept[entry.axis] = _Settled(entry.option_id, "default", None)
    return kept


def _derived_default(
    table: AxisTable,
    *,
    fixed: Mapping[ScopeAxis, _Settled],
    kept: Mapping[ScopeAxis, _Settled],
    derived: Mapping[ScopeAxis, _Settled],
    conflicts: Mapping[frozenset[str], str],
) -> _Settled | Refusal:
    """The first preferred option that is available and conflicts with nothing settled.

    Where every option is blocked, defaults give way first, then stored options; where entries block
    them all, the first blocking entry is refused. An axis with no available preferred option keeps
    the base's.
    """
    servable = [
        option_id
        for option_id in table.preference
        if (option := table.option(option_id)) is not None
        and option.availability.status == "available"
    ]
    if not servable:
        return _Settled(table.held, "default", None)
    for yields_to in ((fixed, kept, derived), (fixed, kept), (fixed,)):
        for option_id in servable:
            if all(
                _first_conflict(option_id, settled, conflicts, axis=table.axis) is None
                for settled in yields_to
            ):
                return _Settled(option_id, "default", None)
    hit = _first_conflict(servable[0], fixed, conflicts, axis=table.axis)
    assert hit is not None
    blocker, cause = hit
    assert blocker.index is not None
    return Refusal(
        code="conflicting_requested_options",
        entry=blocker.index,
        cause=f"blocks_every_{table.axis}_option:{cause}",
    )


def _compiled_identity(
    base: BaseIdentity,
    base_spec_id: str,
    tables: Mapping[ScopeAxis, AxisTable],
    order: Sequence[ScopeAxis],
    active: Mapping[ScopeAxis, _Settled],
    *,
    identity_version: IdentityVersion,
    stored: bool,
) -> tuple[BaseIdentity, str]:
    """`base` with every changed option applied, canonical and minted."""
    identity = base
    edited = False
    for axis in order:
        table = tables[axis]
        if active[axis].option_id == table.held:
            continue
        option = table.option(active[axis].option_id)
        assert option is not None
        identity = apply_binding(
            identity,
            option.binding,
            [o.binding for o in table.options],
            identity_version=identity_version,
        )
        edited = True
    if stored and not edited:
        return base, base_spec_id
    # A merge's posted base may not be canonical and cannot be told apart from a fresh answer's, so
    # every non-stored base is canonicalised.
    document = identity.model_dump(mode="json", exclude_none=True)
    canonical = (
        document
        if document.get("identity_version") == 2
        else canonical_identity(get_index(), document)
    )
    if not edited and canonical is document:
        return base, base_spec_id
    spec_id, minted = mint_identity(canonical)
    return minted, spec_id


def _offered(
    option: Option,
    *,
    axis: ScopeAxis,
    active: _Settled,
    fixed: Mapping[ScopeAxis, _Settled],
    conflicts: Mapping[frozenset[str], str],
) -> Option:
    if option.availability.status == "unavailable" or option.option_id == active.option_id:
        return option
    hit = _first_conflict(option.option_id, fixed, conflicts, axis=axis)
    if hit is None:
        return option
    blocker, cause = hit
    return option.model_copy(
        update={
            "availability": OptionAvailability(
                status="unavailable",
                code="conflicts_with",
                detail={"entry": blocker.option_id, "cause": cause},
            )
        }
    )
