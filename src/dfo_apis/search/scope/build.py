"""`build_part_scope`: one part's `PartScope`, from its base identity, entries and records."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Literal

from dfo_apis.search.models.spec.scope import (
    CompiledScope,
    Component,
    DroppedEntry,
    Entry,
    Option,
    PartScope,
    ProviderBinding,
)
from dfo_apis.search.models.spec.spec_id import identity_spec_id
from dfo_apis.search.models.terms.definition import (
    SpecDefinition,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityBindingValue,
)
from dfo_apis.search.models.terms.vocab import (
    SCOPE_AXES,
    EntryProvenance,
    ScopeAxis,
)
from dfo_apis.search.runtime.errors import EngineInputError
from dfo_apis.search.scope import rules as scope_rules
from dfo_apis.search.scope.axes.basis import SERVED_DIFFERS_RULE
from dfo_apis.search.scope.axes.provider import elect_latest_window, unserved_provider_cause
from dfo_apis.search.scope.compile import Compiled, HeldEntry, Refusal, compile
from dfo_apis.search.scope.composite import composite_components
from dfo_apis.search.scope.edits import applies_in_pass, apply_binding
from dfo_apis.search.scope.rules import AxisRule
from dfo_apis.search.scope.state import AxisRecord
from dfo_apis.search.scope.tables import AxisTable, CompileFacts, Conflict, ScopeFacts
from dfo_apis.stores.specs.issued import IdentityVersion


@dataclasses.dataclass(frozen=True, kw_only=True)
class PartTables:
    """The axis tables of a part, read once over its base. `base` is the base with the options a binder
    settled that set its source applied (`_with_recorded_composites`). `records` are the records it then
    contains, and `tables` the table of every axis whose rule reads one off it, in `SCOPE_AXES`
    order."""

    base: BaseIdentity
    records: Mapping[ScopeAxis, AxisRecord]
    tables: Mapping[ScopeAxis, AxisTable]

    @property
    def held(self) -> tuple[HeldEntry, ...]:
        """The option `base` has on every axis (`AxisTable.held`), as `HeldEntry` values."""
        return tuple(HeldEntry(axis, table.held) for axis, table in self.tables.items())


def part_tables(
    *,
    base: BaseIdentity,
    records: Mapping[ScopeAxis, AxisRecord],
    facts: ScopeFacts,
    rules: Mapping[ScopeAxis, AxisRule] | None = None,
) -> PartTables:
    """The axis tables of a part whose identity is `base`. Every rule (`rules.AXIS_RULES`
    unless `rules` is given) reads `base`, its axis's record and `facts`. It reads them
    again off `base` with the composites its records settled applied, where they settled
    one."""
    rules = scope_rules.AXIS_RULES if rules is None else rules
    tables = _tables(base, records, facts, rules)
    composed, settled = _with_recorded_composites(
        base, records, tables, identity_version=facts.identity_version
    )
    if composed is not base or settled != records:
        base, records = composed, settled
        tables = _tables(base, records, facts, rules)
    return PartTables(base=base, records=records, tables=tables)


def build_part_scope(
    *,
    base: BaseIdentity,
    entries: Sequence[Entry],
    records: Mapping[ScopeAxis, AxisRecord],
    facts: ScopeFacts,
    read: Sequence[Entry] = (),
    rules: Mapping[ScopeAxis, AxisRule] | None = None,
    conflicts: tuple[Conflict, ...] | None = None,
    refuse: bool = True,
    held: Sequence[HeldEntry] = (),
    stored: bool = False,
    prepared: PartTables | None = None,
) -> PartScope | Refusal:
    """The scope of a part whose identity is `base`, or the refusal of its entries.

    Each rule (`rules.AXIS_RULES` unless `rules` is given) reads `base`, its axis's record
    and `facts`, in `SCOPE_AXES` order, and the axes whose rule returns a table are
    compiled under `conflicts` (`rules.CONFLICTS` unless given) and the conflicts each table
    declares for its part (`AxisTable.conflicts`). What compiles is
    `entries`, the entries posted for the part (a dataset_resubmit's `scope_entries`, a
    same-shape merge's members' entries), and the entry each binder applied
    (`AxisRecord.entry`) while its axis's table has the option the record settled
    (`AxisTable.held`), or the explicit entry on a partial option the record settled, which
    compile applies over the option's window (`_compiles_over_window`). An entry posted with no concept on an axis whose table was asked for
    one takes the table's concept, so the entry the scope echoes attaches only to parts of
    that concept. `read` are the entries a fresh search read for the part
    (`ScopeState.attached`), the stated entries a same-shape merge's members left out, or
    those a dataset_resubmit's posted question record holds (`AskedQuestion.stated_scope`):
    none of them compiles alone, so the choices state only what the answer serves, and
    each that compiles in none of them once compile has run is reported in
    `dropped_entries` (a stated entry as `stated_choice_not_applied`, a included one as
    `carried_choice_not_applied`) with the cause `_not_served` gives, unless the compiled
    choice on its axis has its option available, as a default can settle it (`_dropped`). With
    `refuse` false an entry compile refuses is dropped and reported the same way with the
    refusal's cause, and the rest compile without it, so the result is always a
    `PartScope`. A provider entry the request's words state is reported, on every one of
    these paths, with the cause `provider.unserved_provider_cause` gives over the scope's
    served identity and provider choice, and not at all where the part serves it
    (`_dropped`). An explicit entry is judged on `base` with the other explicit entries'
    edits applied (`_requested_tables`), so a request switching several axes compiles as
    the same switches one after the other. An option a binder settled over the identity
    it resolved that sets its source (the inclusive or bilateral provider scope, the OECD
    headline per year) is applied to `base` first (`_with_recorded_composites`), so the
    scope's base is the identity the answer serves.
    A composite asking for the latest year compiles to the one year its tables both cover,
    or keeps its `latest` window where its dataset follows the latest year
    (`provider.elect_latest_window`), while the base keeps the `latest` window. `held` are
    the options a stored `base` has (`PartTables.held`), which compile ranks below every
    entry and above defaults (`compile.HeldEntry`). A stored dataset compiled with its stored
    options alone compiles to itself, and one that conflicts with an entry moves as a
    default does. With `stored`, `base` is a stored dataset, which elects no year while its
    source stays the one it has, so a stored `latest` composite compiles to itself. It
    elects one only where its entries switch it onto another source, such as a composite
    whose mint refuses a `latest` window. A posted base elects one whenever it compiles to a
    `latest` composite, since a version 1 resubmit posts the scope's `latest` base.
    `prepared` are the part's tables read once over `base`, `records`, `facts`
    and `rules` (`part_tables`), read here when None. The scope's id is the base identity's
    spec_id. The server does not keep any ledger, so the scope's is []."""
    rules = scope_rules.AXIS_RULES if rules is None else rules
    conflicts = scope_rules.CONFLICTS if conflicts is None else conflicts
    if prepared is None:
        prepared = part_tables(base=base, records=records, facts=facts, rules=rules)
    posted_base = base
    base, records, tables = prepared.base, prepared.records, prepared.tables
    applied = [
        record.entry
        for record in records.values()
        if record.entry is not None
        and (table := tables.get(record.axis)) is not None
        and (table.held == record.active or _compiles_over_window(record, table))
    ]
    posted = [_with_concept(entry, tables) for entry in entries]
    compiling = [*posted, *(entry for entry in applied if entry not in posted)]
    popped: list[tuple[Entry, str]] = []
    while isinstance(
        compiled := compile(
            base,
            compiling,
            _compile_facts(base, compiling, tables, records, facts, rules, conflicts),
            identity_version=facts.identity_version,
            held=held,
            stored=stored,
        ),
        Refusal,
    ):
        if refuse:
            return compiled
        popped.append((compiling.pop(compiled.entry), compiled.cause))
    served = (
        compiled.identity
        if stored and compiled.identity.facets == posted_base.facets
        else elect_latest_window(compiled.identity, facts)
    )
    if served is not compiled.identity:
        compiled = dataclasses.replace(compiled, identity=served, spec_id=identity_spec_id(served))
    left = [entry for entry, _ in popped]
    unread = [
        (entry, _not_served(entry, tables, compiling))
        for n, entry in enumerate(read)
        if entry not in compiling and entry not in left and entry not in read[:n]
    ]
    refused = [
        dropped
        for entry, cause in (*unread, *popped)
        if (dropped := _dropped(entry, cause, compiled, facts)) is not None
    ]
    return _part_scope(
        base,
        compiled,
        refused,
        rule_version=scope_rules.rule_version(rules, conflicts),
        facts=facts,
    )


def _compile_facts(
    base: BaseIdentity,
    entries: Sequence[Entry],
    tables: Mapping[ScopeAxis, AxisTable],
    records: Mapping[ScopeAxis, AxisRecord],
    facts: ScopeFacts,
    rules: Mapping[ScopeAxis, AxisRule],
    conflicts: Sequence[Conflict],
) -> CompileFacts:
    """What `entries` compile under: the tables `_requested_tables` reads, and `conflicts`
    with those the tables declare for the part (`AxisTable.conflicts`)."""
    held = (*conflicts, *(c for table in tables.values() for c in table.conflicts))
    axes = _requested_tables(base, entries, tables, records, facts, rules, held)
    return CompileFacts(
        axes=axes, conflicts=(*conflicts, *(c for table in axes for c in table.conflicts))
    )


def _tables(
    base: BaseIdentity,
    records: Mapping[ScopeAxis, AxisRecord],
    facts: ScopeFacts,
    rules: Mapping[ScopeAxis, AxisRule],
) -> dict[ScopeAxis, AxisTable]:
    """The table of every axis whose rule reads one off `base`, in `SCOPE_AXES` order."""
    return {
        table.axis: table
        for axis in SCOPE_AXES
        if (rule := rules.get(axis)) is not None
        and (table := rule(base, records.get(axis), facts)) is not None
    }


def _requested_tables(
    base: BaseIdentity,
    entries: Sequence[Entry],
    tables: Mapping[ScopeAxis, AxisTable],
    records: Mapping[ScopeAxis, AxisRecord],
    facts: ScopeFacts,
    rules: Mapping[ScopeAxis, AxisRule],
    conflicts: Sequence[Conflict],
) -> tuple[AxisTable, ...]:
    """`tables` in order, the table of each axis an explicit entry names read off `base`
    with the edits of the explicit entries on the other axes applied, so each requested
    option is judged on the identity the other requested edits produce, and several edits
    in one request compile as they do one after the other. An entry edits `base` where its
    axis's table offers its option, `base` does not contain it, it is not unavailable, and it
    conflicts with no other explicit entry's option (`conflicts`), so compile's conflict
    rule decides such a pair on the tables of `base`. An axis whose rule reads no table off
    the edited identity keeps the table of `base`."""
    explicit = [entry for entry in entries if entry.provenance == "explicit"]
    pairs = {frozenset((c.first, c.second)) for c in conflicts}
    edits: dict[ScopeAxis, Option] = {}
    for entry in explicit:
        table = tables.get(entry.axis)
        if table is None or entry.axis in edits:
            continue
        option = table.option(entry.option_id)
        if (
            option is not None
            and option.option_id != table.held
            and option.availability.status != "unavailable"
            and not any(frozenset((option.option_id, e.option_id)) in pairs for e in explicit)
        ):
            edits[entry.axis] = option
    requested = dict(tables)
    for axis in {entry.axis for entry in explicit}:
        if axis not in tables or not edits.keys() - {axis}:
            continue
        edited = base
        for other, table in tables.items():
            if other != axis and (option := edits.get(other)) is not None:
                edited = apply_binding(
                    edited,
                    option.binding,
                    [o.binding for o in table.options],
                    identity_version=facts.identity_version,
                )
        if (table := rules[axis](edited, records.get(axis), facts)) is not None:
            requested[axis] = table
    return tuple(requested.values())


def _with_recorded_composites(
    base: BaseIdentity,
    records: Mapping[ScopeAxis, AxisRecord],
    tables: Mapping[ScopeAxis, AxisTable],
    *,
    identity_version: IdentityVersion,
) -> tuple[BaseIdentity, dict[ScopeAxis, AxisRecord]]:
    """`base` with the source set by each option the binder settled that has yet
    to be applied (`edits.applies_in_pass`): the inclusive or bilateral provider scope
    (`provider.settle_provider`), or the OECD headline per year
    (`phase_election._record_basis`), with the records it then contains. The base keeps its
    window: an option's window is applied when the scope compiles
    (`provider.elect_latest_window`). A partial option an explicit entry asked for is left
    to compile, which applies it over its window (`_compiles_over_window`), so the base
    keeps the years the part asked for. Any other option the part cannot serve
    (`OptionAvailability.status` not `available`) is not applied. Its axis keeps the option
    selected by `base`, settled by default, under that option's rule (`AxisTable.rule_of`),
    or `SERVED_DIFFERS_RULE` on the measure basis, since the served basis is then not the
    convention's. The scope's base is then the identity whose options the answer serves, so
    a resubmit of it keeps them."""
    settled = dict(records)
    for axis, table in tables.items():
        record = records.get(axis)
        if record is None or record.active == table.held:
            continue
        option = table.option(record.active)
        if (
            option is None
            or not applies_in_pass(option.binding)
            or _compiles_over_window(record, table)
        ):
            continue
        if option.availability.status != "available":
            settled[axis] = AxisRecord(
                axis=axis,
                rule=SERVED_DIFFERS_RULE if axis == "measure_basis" else table.rule_of(table.held),
                active=table.held,
                provenance="default",
            )
            continue
        binding = option.binding
        if isinstance(binding, ProviderBinding):
            binding = binding.model_copy(update={"window": None})
        base = apply_binding(
            base, binding, [o.binding for o in table.options], identity_version=identity_version
        )
    return base, settled


def _compiles_over_window(record: AxisRecord, table: AxisTable) -> bool:
    """Whether `record` settled a partial option of `table` on an explicit entry, which the
    scope compiles as a switch to it compiles: over the latest run of years the option
    covers, the window its binding sets."""
    option = table.option(record.active)
    return (
        record.entry is not None
        and record.entry.provenance == "explicit"
        and option is not None
        and option.availability.status == "partial"
    )


def _with_concept(entry: Entry, tables: Mapping[ScopeAxis, AxisTable]) -> Entry:
    """`entry` with the concept its axis's table was asked for, when it names none."""
    table = tables.get(entry.axis)
    if entry.concept is not None or table is None or table.concept is None:
        return entry
    return entry.model_copy(update={"concept": table.concept})


def _not_served(
    entry: Entry, tables: Mapping[ScopeAxis, AxisTable], compiling: Sequence[Entry]
) -> str:
    """Why the binders did not serve `entry`, judged after compile: an entry that compiles,
    posted or applied by a binder, settles its axis (`entry_on_axis`), the axis is absent,
    the option is unknown or unavailable (its reason when it is partial or unavailable), or
    `not_served` when it is available."""
    if any(other.axis == entry.axis for other in compiling):
        return "entry_on_axis"
    table = tables.get(entry.axis)
    if table is None:
        return "axis_absent"
    option = table.option(entry.option_id)
    if option is None:
        return "option_unknown"
    if option.availability.status != "available":
        return option.availability.code or f"option_{option.availability.status}"
    return "not_served"


def _dropped(
    entry: Entry, cause: str, compiled: Compiled, facts: ScopeFacts
) -> DroppedEntry | None:
    """The `dropped_entries` row of `entry`, which the scope `compiled` leaves out for
    `cause`, None where the scope serves it. An entry whose option the compiled choice on
    its axis holds, available, is served, whatever provenance settled the choice
    (`_held_by_choice`). A provider entry the
    request's words state (explicit, with a text origin) is reported with the cause
    `provider.unserved_provider_cause` gives over the served identity and the provider
    option the scope holds, and has no row where the part serves it. Any other entry keeps
    `cause`."""
    if _held_by_choice(entry, compiled):
        return None
    if entry.axis == "provider" and entry.provenance == "explicit" and entry.read_from_text:
        active = next((c.active for c in compiled.choices if c.axis == entry.axis), None)
        judged = unserved_provider_cause(
            entry, compiled.identity, active=active, cause=cause, facts=facts
        )
        if judged is None:
            return None
        cause = judged.cause
    return DroppedEntry(entry=entry, code=_NOT_APPLIED[entry.provenance], cause=cause)


def _held_by_choice(entry: Entry, compiled: Compiled) -> bool:
    """Whether the choice `compiled` settles on `entry`'s axis holds `entry`'s option and
    lists it available, as a binder's default or a merge's default compile can settle it."""
    return any(
        choice.axis == entry.axis
        and choice.active == entry.option_id
        and any(
            option.option_id == entry.option_id and option.availability.status == "available"
            for option in choice.options
        )
        for choice in compiled.choices
    )


_NOT_APPLIED: Mapping[
    EntryProvenance, Literal["stated_choice_not_applied", "carried_choice_not_applied"]
] = {"explicit": "stated_choice_not_applied", "carried": "carried_choice_not_applied"}


def _part_scope(
    base: BaseIdentity,
    compiled: Compiled,
    refused: Sequence[DroppedEntry],
    *,
    rule_version: str,
    facts: ScopeFacts,
) -> PartScope:
    return PartScope(
        id=compiled.base_spec_id,
        base=SpecDefinition(spec_id=compiled.base_spec_id, identity=base),
        rule_version=rule_version,
        entries=list(compiled.entries),
        dropped_entries=[*refused, *compiled.dropped],
        choices=list(compiled.choices),
        compiled=compiled_scope(compiled.spec_id, compiled.identity, facts=facts),
        ledger=[],
    )


def compiled_scope(spec_id: str, identity: BaseIdentity, *, facts: ScopeFacts) -> CompiledScope:
    """The compiled record of `identity` under `spec_id`: one component per component of a
    composite (`composite.composite_components`), with the years each serves in `facts`'
    coverage snapshot, else the plain Spec's one (`served_scope`)."""
    components = composite_components(identity, facts=facts)
    if components is None:
        return served_scope(spec_id, identity)
    return CompiledScope(spec_id=spec_id, identity=identity, components=components)


def served_scope(spec_id: str, identity: BaseIdentity) -> CompiledScope:
    """The compiled record of a plain Spec: `identity` under `spec_id`, served whole from
    the provenance it binds."""
    provenance = (identity.facets or {}).get("provenance")
    return CompiledScope(
        spec_id=spec_id,
        identity=identity,
        components=[
            Component(
                role="whole",
                provenance=(
                    provenance.ref if isinstance(provenance, IdentityBindingValue) else None
                ),
                identity=identity,
            )
        ],
    )


def refusal_error(refusal: Refusal, *, pointer: str | None) -> EngineInputError:
    """`refusal` as a 422 naming its cause and the entry blocking it, at `pointer`."""
    blocker = "" if refusal.blocker is None else f", blocked by scope entry {refusal.blocker}"
    message = f"Scope entry {refusal.entry} cannot apply to this part: {refusal.cause}{blocker}."
    return EngineInputError(message, code=refusal.code, status=422, pointer=pointer)
