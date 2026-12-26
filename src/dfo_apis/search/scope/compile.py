"""`compile`: a base identity, its scope entries and the axis tables to one selection.

It reads its arguments and the bound code index, and does no I/O. The rules it follows:

- An explicit entry is applied or refused as posted. One naming an absent axis, an
  option the axis does not offer, or an unavailable option refuses
  `requested_option_unavailable`; two that are incompatible cause refusal
  `conflicting_requested_options`.
- Entries are weighed in three tiers: explicit entries read from the request's words,
  then included entries, then switches (explicit entries whose origin is a choice). A
  included entry yields to every explicit entry: one the part cannot take (its axis absent,
  its option unknown or unavailable, its axis settled by an explicit or earlier included
  entry, or in conflict with an entry read from the words) is dropped and reported as
  `carried_choice_not_applied`. A switch that conflicts with an applied entry is refused,
  so a switch leaves every explicit or included entry where it is. Included entries are
  weighed in axis order, then by option id, so posting order has no effect.
- A partial option (one serving fewer years than the part asks for, with its shorter
  window) applies to an explicit entry, a switch or the request's words, over that entry's
  window. A included entry asking for it is dropped, since only the user may change the
  period asked for.
- A stored entry (`HeldEntry`) states the option a stored dataset has on one axis. Stored
  entries rank below every explicit and included entry and above defaults. One whose axis an
  entry settles, whose axis is absent or whose option the axis does not offer is left out.
  One that conflicts with an applied entry on another axis is left out too, so its axis
  is re-elected as a default would be. Any other stored entry settles its axis on its option,
  whatever its availability, with default provenance, so a stored dataset compiled with its
  stored entries and no other compiles to itself.
- Every other axis takes its derived default: the first option of its preference that is
  available and that no entry, stored option, or default derived before it, conflicts with.
- An option that would conflict with an entry on another axis is unavailable, with
  `conflicts_with` naming the entry, which is the switch compile refuses. One that
  conflicts only with a stored option or a default stays available, since that option moves.
- The identity is edited only on axes whose active option differs from the one the base
  is available, and takes its canonical form (`dfo_data_tools.indexes.code_index.views.members.canonical_identity`), as the
  identity a resubmit of it serves does (`walked_members.canonicalise_identity`). A selection
  the base already selects, a switch to the active option among them, compiles to the base's
  canonical form, the base itself and its spec_id when the base is canonical. A stored
  base with no edit compiles to itself, canonical or not, since it is read under its own id.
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

    `entries` are the entries applied, in axis order, and `dropped` the included entries
    left out. `choices` have one choice per axis with every option's availability.
    `identity` is what the active options compile to, and `spec_id` its id. It is in
    canonical form, except that a stored base no option edits keeps the form it is stored
    in. `base_spec_id` is the base identity's as posted. Each choice's id, and the scope's
    id (`PartScope.id`), name that posted base, so a base posted without its table's
    invariants keys its choices on its spec_id while `spec_id` names the canonical
    identity the part serves."""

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
    """The option `option_id` a stored dataset has on `axis` (`AxisTable.held` of the
    table read off it)."""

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
    """Why `entry` cannot apply independently, None when it can."""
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
    """The first option settled on another axis that `option_id` conflicts with, and why."""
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
    """The selection `entries` make over `base`, under `facts`, or the refusal of it.
    `held` are the options a stored `base` has, which settle every axis no entry settles
    and no entry conflicts with. `stored` says `base` is a stored dataset, which keeps its
    own spelling where nothing edits it (`_compiled_identity`)."""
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
    """Settle explicit `entry` into `fixed`, or the refusal of it. A repeat of a settled
    entry is a no-op."""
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
    """The stored entries that settle their axis: those on an axis no entry settles, whose
    table offers their option, and that conflict with no applied entry."""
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
    """The default of `table`'s axis: the first preferred option that is available and
    that no settled option conflicts with. A default yields to an entry, then to a stored
    option (`kept`), and not to another default derived earlier. When only defaults block
    every option, the first one the entries and stored options allow is taken. When stored
    options block every option too, the first one the entries allow. When entries block
    every option, the first blocking entry is refused. An axis whose every preferred option
    is unavailable keeps the option already selected by the base."""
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
    """`base` edited on every axis whose active option differs from its current value, in its
    canonical form (`canonical_identity`) and minted. `base` itself when there is no edit
    and `base` is canonical or `stored`."""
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
    # Every other base is read, edited or not: a dataset_resubmit's posted base may lack its
    # table's invariants, and compile cannot tell it from a fresh answer's canonical one.
    # The family query `canonical_identity` reads is memoised per index.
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
    """`option` as the part offers it: unavailable with `conflicts_with` when an entry on
    another axis blocks it, else as its table states it."""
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
