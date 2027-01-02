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
    """The axis tables of a part, read once over its base.

    `base` has the options a binder settled that set its source already applied.
    """

    base: BaseIdentity
    records: Mapping[ScopeAxis, AxisRecord]
    tables: Mapping[ScopeAxis, AxisTable]

    @property
    def held(self) -> tuple[HeldEntry, ...]:
        return tuple(HeldEntry(axis, table.held) for axis, table in self.tables.items())


def part_tables(
    *,
    base: BaseIdentity,
    records: Mapping[ScopeAxis, AxisRecord],
    facts: ScopeFacts,
    rules: Mapping[ScopeAxis, AxisRule] | None = None,
) -> PartTables:
    """Every rule reads `base`, and reads it again with the composites its records settled applied."""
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

    `read` entries (a fresh search's, or merge members' left out) never compile alone: each that no
    choice serves is reported in `dropped_entries`. With `refuse` false a refused entry is dropped
    and reported too, so the result is always a `PartScope`. Explicit entries are judged with each
    other's edits applied, so several switches in one request compile as they do one after another.

    `held` are a stored base's options. With `stored`, no year is elected unless an entry switches
    the base to another source, so a stored `latest` composite compiles to itself. `prepared` is
    `part_tables` of the same arguments. The scope's id is the base identity's spec_id.
    """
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
    """`tables`, each explicitly requested axis read again with the other explicit edits applied.

    An option in conflict with another explicit one edits nothing, so compile's conflict rule judges
    the pair on the tables of `base`.
    """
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
    """`base` with the source each binder-settled option sets, and the records that then hold.

    The base keeps its window, which compile applies. A partial option an explicit entry asked for
    is left to compile. Any other unavailable option is not applied, and its axis keeps the base's
    option, so a resubmit of the scope's base serves the same options.
    """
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
    """Whether an explicit entry asked for a partial option, which compiles over the option's
    window.
    """
    option = table.option(record.active)
    return (
        record.entry is not None
        and record.entry.provenance == "explicit"
        and option is not None
        and option.availability.status == "partial"
    )


def _with_concept(entry: Entry, tables: Mapping[ScopeAxis, AxisTable]) -> Entry:
    table = tables.get(entry.axis)
    if entry.concept is not None or table is None or table.concept is None:
        return entry
    return entry.model_copy(update={"concept": table.concept})


def _not_served(
    entry: Entry, tables: Mapping[ScopeAxis, AxisTable], compiling: Sequence[Entry]
) -> str:
    """Why the binders did not serve `entry`, judged after compile."""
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
    """The `dropped_entries` row of `entry`, or None where the scope serves it."""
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
    """The compiled record of `identity`, one component per component of a composite."""
    components = composite_components(identity, facts=facts)
    if components is None:
        return served_scope(spec_id, identity)
    return CompiledScope(spec_id=spec_id, identity=identity, components=components)


def served_scope(spec_id: str, identity: BaseIdentity) -> CompiledScope:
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
