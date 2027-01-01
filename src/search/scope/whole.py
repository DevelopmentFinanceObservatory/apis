"""A part's whole: the same figure switched on one axis, every other axis fixed.

It is compiled from the part's base, so compile applies or refuses each settled choice. The returned
scope must re-post to the same Spec.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from dfo_apis.search.models.request import (
    WholeRequest,
)
from dfo_apis.search.models.spec.scope import (
    ChoiceOrigin,
    CompiledScope,
    DerivedSide,
    DerivedWhole,
    Entry,
    PartScope,
    SideBinding,
)
from dfo_apis.search.models.terms.vocab import (
    ScopeAxis,
)
from dfo_apis.search.scope import rules as scope_rules
from dfo_apis.search.scope.build import build_part_scope
from dfo_apis.search.scope.compile import HeldEntry, Refusal, RefusalCode
from dfo_apis.search.scope.rules import AxisRule
from dfo_apis.search.scope.state import AxisRecord
from dfo_apis.search.scope.tables import AxisTable, Conflict, ScopeFacts
from dfo_apis.search.scope.vocabulary import option_axis
from dfo_data_tools.platform.vocabulary.roles import (
    RoleAxis,
    role_key_axis,
)
from search.scope.side import side_rule, summed_members

SIDE_RULES: Mapping[ScopeAxis, AxisRule] = {
    "donor": side_rule("donor"),
    "recipient": side_rule("recipient"),
}


@dataclass(frozen=True)
class WholeRefusal:
    code: RefusalCode
    cause: str
    alternatives: tuple[tuple[str, str], ...] = ()


def derive_whole(
    part: PartScope,
    request: WholeRequest,
    *,
    records: Mapping[ScopeAxis, AxisRecord],
    facts: ScopeFacts,
    rules: Mapping[ScopeAxis, AxisRule] | None = None,
    conflicts: tuple[Conflict, ...] | None = None,
    held: Sequence[HeldEntry] = (),
) -> PartScope | WholeRefusal:
    """`held` options are kept on axes the whole does not set. Each candidate costs up to three
    compiles.
    """
    posted = scope_rules.AXIS_RULES if rules is None else rules
    rules = {**posted}
    if request.axis in SIDE_RULES:
        rules[request.axis] = SIDE_RULES[request.axis]
    derive = _Derive(
        part=part,
        records=records,
        facts=facts,
        rules=rules,
        posted=posted,
        conflicts=conflicts,
        held_options=tuple(held),
    )
    table = rules[request.axis](part.compiled.identity, records.get(request.axis), facts)
    if table is None:
        return WholeRefusal(code="requested_option_unavailable", cause="axis_absent")
    result = derive.whole(table, request.option_id)
    candidates = [o for o in (table.whole, *table.whole_alternatives) if o is not None]
    if isinstance(result, WholeRefusal):
        offered = [o for o in candidates if not isinstance(derive.whole(table, o), WholeRefusal)]
        return WholeRefusal(
            code=result.code, cause=result.cause, alternatives=_labelled(table, offered)
        )
    whole, asked = result
    offered = [
        o for o in candidates if o != asked and not isinstance(derive.whole(table, o), WholeRefusal)
    ]
    return whole.model_copy(
        update={"derived": derive.derived(table, whole, asked, alternatives=offered)}
    )


@dataclass(frozen=True)
class _Derive:
    part: PartScope
    records: Mapping[ScopeAxis, AxisRecord]
    facts: ScopeFacts
    rules: Mapping[ScopeAxis, AxisRule]
    posted: Mapping[ScopeAxis, AxisRule]
    conflicts: tuple[Conflict, ...] | None
    held_options: tuple[HeldEntry, ...]

    def held(self, table: AxisTable) -> str:
        return next((c.active for c in self.part.choices if c.axis == table.axis), table.held)

    def whole(
        self, table: AxisTable, option_id: str | None
    ) -> tuple[PartScope, str] | WholeRefusal:
        asked = table.whole if option_id is None else option_id
        if asked is None:
            return WholeRefusal(code="requested_option_unavailable", cause=table.whole_cause)
        if asked not in (table.whole, *table.whole_alternatives):
            return WholeRefusal(code="requested_option_unavailable", cause="not_a_whole")
        rebind = _rebind(table, asked)
        if asked == self.held(table) and rebind is None:
            return WholeRefusal(code="requested_option_unavailable", cause="part_is_whole")
        option = table.option(asked)
        assert option is not None
        rules = dict(self.rules)
        switches = [_switch(self.part, table.axis, asked)]
        roles = {_role_axis(option.binding)}
        if rebind is not None:
            side = option_axis(rebind)
            rules[side] = SIDE_RULES[side]
            switches.append(_switch(self.part, side, rebind))
            roles |= _side_roles(self.part, side, rebind, records=self.records, facts=self.facts)
        pins, dropped = self._pins(table.axis, roles - {None})
        compiled = build_part_scope(
            base=self.part.base.identity,
            entries=[*pins, *switches],
            records=self.records,
            facts=self.facts,
            rules=rules,
            conflicts=self.conflicts,
            held=self._held(table.axis, dropped),
        )
        if isinstance(compiled, Refusal):
            return WholeRefusal(code=compiled.code, cause=compiled.cause)
        if compiled.compiled.spec_id == self.part.compiled.spec_id:
            return WholeRefusal(code="requested_option_unavailable", cause="part_is_whole")
        served = next(
            o
            for c in compiled.choices
            if c.axis == table.axis
            for o in c.options
            if o.option_id == asked
        )
        if served.availability.status != "available":
            return WholeRefusal(
                code="requested_option_unavailable",
                cause=served.availability.code or f"option_{served.availability.status}",
            )
        # Compile reads every axis off the part's base, so one the whole does not have at the part's
        # option moves.
        moved = next(
            (
                choice.axis
                for choice in self.part.choices
                if choice.axis != table.axis
                and choice.axis not in dropped
                and choice.active
                != next((c.active for c in compiled.choices if c.axis == choice.axis), None)
            ),
            None,
        )
        if moved is not None:
            return WholeRefusal(code="conflicting_requested_options", cause=f"whole_moves_{moved}")
        whole = self._posted(table.axis, asked, compiled, dropped)
        if isinstance(whole, WholeRefusal):
            return whole
        return whole, asked

    def _posted(
        self, axis: ScopeAxis, asked: str, compiled: PartScope, dropped: set[ScopeAxis]
    ) -> PartScope | WholeRefusal:
        """Refuses `whole_not_restated` if the recompiled result differs."""
        entries = [e for e in self.part.entries if e.axis != axis and e.axis not in dropped]
        if axis not in SIDE_RULES:
            entries.append(_switch(self.part, axis, asked))
        held = self._held(axis, dropped)

        def build(entries: list[Entry], *, refuse: bool) -> PartScope | Refusal:
            return build_part_scope(
                base=compiled.compiled.identity,
                entries=entries,
                records=self.records,
                facts=self.facts,
                rules=self.posted,
                conflicts=self.conflicts,
                refuse=refuse,
                held=held,
            )

        trial = build(entries, refuse=False)
        assert isinstance(trial, PartScope)
        offered = {choice.axis for choice in trial.choices}
        whole = build([e for e in entries if e.axis in offered], refuse=True)
        if isinstance(whole, Refusal) or whole.compiled.spec_id != compiled.compiled.spec_id:
            return WholeRefusal(code="requested_option_unavailable", cause="whole_not_restated")
        return whole.model_copy(update={"dropped_entries": list(self.part.dropped_entries)})

    def _held(self, axis: ScopeAxis, dropped: set[ScopeAxis]) -> tuple[HeldEntry, ...]:
        return tuple(h for h in self.held_options if h.axis != axis and h.axis not in dropped)

    def _pins(
        self, axis: ScopeAxis, roles: set[RoleAxis | None]
    ) -> tuple[list[Entry], set[ScopeAxis]]:
        """A choice kept on an unavailable option is left to its default."""
        concepts = {entry.axis: entry.concept for entry in self.part.entries}
        pins: list[Entry] = []
        dropped: set[ScopeAxis] = set()
        for choice in self.part.choices:
            if choice.axis == axis:
                continue
            held = next(o for o in choice.options if o.option_id == choice.active)
            if _role_axis(held.binding) in roles:
                dropped.add(choice.axis)
                continue
            if held.availability.status == "unavailable":
                continue
            pins.append(
                Entry(
                    axis=choice.axis,
                    option_id=choice.active,
                    provenance="explicit",
                    concept=concepts.get(choice.axis),
                    origin=ChoiceOrigin(choice_id=choice.id),
                )
            )
        return pins, dropped

    def derived(
        self, table: AxisTable, whole: PartScope, asked: str, *, alternatives: Sequence[str]
    ) -> DerivedWhole:
        option = table.option(asked)
        assert option is not None
        binding = option.binding
        kind = (
            "option"
            if not isinstance(binding, SideBinding)
            else "published_total"
            if binding.refs
            else "sum_of_members"
        )
        return DerivedWhole(
            axis=table.axis,
            kind=kind,
            part=_side(self.part, table.axis, self.held(table)),
            whole=_side(whole, table.axis, asked),
            years=_shared_years(self.part.compiled, whole.compiled),
            members=summed_members(whole.compiled.identity, binding.role)
            if isinstance(binding, SideBinding) and not binding.refs
            else None,
            alternatives=list(alternatives),
            rebind=_rebind(table, asked),
        )


def _rebind(table: AxisTable, asked: str) -> str | None:
    return table.whole_rebind if asked == table.whole else None


def _role_axis(binding: object) -> RoleAxis | None:
    role = getattr(binding, "role", None)
    return role_key_axis(role) if isinstance(role, str) else None


def _side_roles(
    part: PartScope,
    axis: ScopeAxis,
    option_id: str,
    *,
    records: Mapping[ScopeAxis, AxisRecord],
    facts: ScopeFacts,
) -> set[RoleAxis | None]:
    table = SIDE_RULES[axis](part.compiled.identity, records.get(axis), facts)
    option = table.option(option_id) if table is not None else None
    return {_role_axis(option.binding)} if option is not None else set()


def _switch(part: PartScope, axis: ScopeAxis, option_id: str) -> Entry:
    return Entry(
        axis=axis,
        option_id=option_id,
        provenance="explicit",
        origin=ChoiceOrigin(choice_id=f"{part.id}:{axis}"),
    )


def _side(scope: PartScope, axis: ScopeAxis, option_id: str) -> DerivedSide:
    actives = {choice.axis: choice.active for choice in scope.choices}
    return DerivedSide(
        spec_id=scope.compiled.spec_id,
        option_id=option_id,
        provider=actives.get("provider"),
        populations={key: list(dcids) for key, dcids in scope.compiled.identity.entities.items()},
    )


def _shared_years(part: CompiledScope, whole: CompiledScope) -> list[tuple[int, int]] | None:
    """None unless both state their periods."""
    served = [
        {
            year
            for component in scope.components
            for first, last in component.periods or ()
            for year in range(first, last + 1)
        }
        for scope in (part, whole)
        if any(component.periods is not None for component in scope.components)
    ]
    if len(served) < 2:
        return None
    runs: list[tuple[int, int]] = []
    for year in sorted(set.intersection(*served)):
        if runs and runs[-1][1] == year - 1:
            runs[-1] = (runs[-1][0], year)
        else:
            runs.append((year, year))
    return runs


def _labelled(table: AxisTable, options: Sequence[str]) -> tuple[tuple[str, str], ...]:
    return tuple(
        (option_id, option.label)
        for option_id in options
        if (option := table.option(option_id)) is not None
    )
