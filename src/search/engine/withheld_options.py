"""The dataset an option beside an answer would read if it were picked.

An option of a menu can state the rows and the years of the answer a pick of it gives, and an
option of a scope choice the years. That answer is another dataset than the Spec that holds the
option, and the option does not name it. Its id is the hash of the Spec's identity with the
option bound, as the search door and `/v2/datasets` mint it when the pick is posted.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from functools import partial
from typing import Final

from dfo_apis.search.models.spec.coverage import CoverageBare
from dfo_apis.search.models.spec.options import EntityOptions, SlotOption, SlotOptions
from dfo_apis.search.models.spec.scope import (
    Option,
    PartScope,
    ScopeChoice,
    SideBinding,
    SlotBinding,
)
from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.search.models.spec.spec_id import unrecorded_spec_id
from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.search.scope.axes.provider_options import label_without_years
from dfo_apis.search.scope.edits import ScopeTableError, apply_binding
from search.engine.events import EntityOptionsEvent, PlaceOptionsEvent, SlotOptionsEvent
from search.engine.withheld_fields import log_failure

type Menu = SlotOptions | EntityOptions | SlotOptionsEvent | EntityOptionsEvent | PlaceOptionsEvent

MENU_EVENTS: Final = (SlotOptionsEvent, EntityOptionsEvent, PlaceOptionsEvent)


class Picks:
    """The datasets that picks of one answer's options read, each id worked out once.

    `shown` learns the identity of each Spec it is given. The menus sent after the answer name
    their Spec by id alone (`shown_menu`)."""

    def __init__(self) -> None:
        self._identities: dict[str, BaseIdentity] = {}
        self._ids: dict[tuple[str, str, str, str], str | None] = {}

    def shown[S: Spec](self, spec: S, withdrawn: frozenset[str] | None) -> S:
        """`spec` with no row count or years on an option whose pick reads a dataset of
        `withdrawn`, or on any option when it is None, and `spec` itself when nothing changes."""
        self._identities.setdefault(spec.spec_id, spec.definition.identity)
        resolved = spec.resolved
        update: dict[str, object] = {}
        for name in ("slot_options", "entity_options"):
            held = getattr(resolved, name)
            menus = [self.shown_menu(menu, spec.spec_id, withdrawn) for menu in held]
            if any(new is not old for new, old in zip(menus, held, strict=True)):
                update[name] = menus
        if resolved.scope_choices is not None:
            scope = _shown_scope(resolved.scope_choices, withdrawn)
            if scope is not resolved.scope_choices:
                update["scope_choices"] = scope
        if not update:
            return spec
        return spec.model_copy(update={"resolved": resolved.model_copy(update=update)})

    def shown_menu[M: Menu](self, menu: M, spec_id: str, withdrawn: frozenset[str] | None) -> M:
        """`menu` of the Spec `spec_id` as `shown` leaves it."""
        options = [
            _without_figures(option)
            if _states_figures(option) and self._withdrawn(menu, spec_id, option, withdrawn)
            else option
            for option in menu.options
        ]
        if all(new is old for new, old in zip(options, menu.options, strict=True)):
            return menu
        return menu.model_copy(update={"options": options})

    def _withdrawn(
        self, menu: Menu, spec_id: str, option: SlotOption, withdrawn: frozenset[str] | None
    ) -> bool:
        """Whether a pick of `option` reads a withdrawn dataset. One whose dataset cannot be
        told is taken to."""
        if withdrawn is None or spec_id in withdrawn:
            return True
        picked = self._picked(menu, spec_id, option)
        return picked is None or picked in withdrawn

    def _picked(self, menu: Menu, spec_id: str, option: SlotOption) -> str | None:
        """The id of the dataset a pick of `option` reads, or None when it cannot be told."""
        identity, ref = self._identities.get(spec_id), option.value.ref
        if isinstance(menu, SlotOptions | SlotOptionsEvent):
            bound = menu.key.property.ref if menu.key.property is not None else None
        else:
            bound = "observationAbout" if isinstance(menu, PlaceOptionsEvent) else menu.role
        if identity is None or ref is None or bound is None:
            return None
        binding = (
            SlotBinding(slot=bound, state="value", refs=[ref.ref])
            if isinstance(menu, SlotOptions | SlotOptionsEvent)
            else SideBinding(role=bound, refs=[ref.ref])
        )
        key = (spec_id, binding.kind, bound, ref.ref)
        if key not in self._ids:
            self._ids[key] = _id_of(lambda: apply_binding(identity, binding, ()))
        return self._ids[key]


def _id_of(edited: Callable[[], BaseIdentity]) -> str | None:
    """The id of the identity `edited` gives, or None for an edit the identity does not take."""
    try:
        return unrecorded_spec_id(edited())
    except ScopeTableError:
        return None
    except Exception as exc:
        log_failure(exc, "option_without_figures")
        return None


def _states_figures(option: SlotOption) -> bool:
    held = option.coverage
    return option.served_rows is not None or (
        held is not None and held != CoverageBare(has_data=held.has_data)
    )


def _without_figures(option: SlotOption) -> SlotOption:
    """`option` without its rows and years. Whether it has data stays, as in the answer of a
    withdrawn dataset."""
    held = option.coverage
    return option.model_copy(
        update={
            "served_rows": None,
            "served_rows_exact": None,
            "coverage": None if held is None else CoverageBare(has_data=held.has_data),
        }
    )


def _years_stated(option: Option) -> bool:
    return bool(option.availability.years) or getattr(option.binding, "window", None) is not None


def _shown_scope(scope: PartScope, withdrawn: frozenset[str] | None) -> PartScope:
    """`scope` with no years on an option whose pick reads a dataset of `withdrawn`. The years
    of the option in force are the answer's own."""
    choices = []
    for choice in scope.choices:
        options = [
            _without_years(option)
            if option.option_id != choice.active
            and _years_stated(option)
            and _switch_withdrawn(scope, choice, option, withdrawn)
            else option
            for option in choice.options
        ]
        changed = any(new is not old for new, old in zip(options, choice.options, strict=True))
        choices.append(choice.model_copy(update={"options": options}) if changed else choice)
    if all(new is old for new, old in zip(choices, scope.choices, strict=True)):
        return scope
    return scope.model_copy(update={"choices": choices})


def _without_years(option: Option) -> Option:
    update: dict[str, object] = {
        "label": label_without_years(option),
        "availability": option.availability.model_copy(update={"years": None}),
    }
    if getattr(option.binding, "window", None) is not None:
        update["binding"] = option.binding.model_copy(update={"window": None})
    return option.model_copy(update=update)


def _switch_withdrawn(
    scope: PartScope, choice: ScopeChoice, option: Option, withdrawn: frozenset[str] | None
) -> bool:
    """Whether a switch to `option` can read a withdrawn dataset. One whose dataset cannot be
    told is taken to."""
    if withdrawn is None:
        return True
    ids = {_id_of(edited) for edited in _switches(scope, choice, option)} - {None}
    return not ids or not withdrawn.isdisjoint(ids)


def _switches(
    scope: PartScope, choice: ScopeChoice, option: Option
) -> Iterator[Callable[[], BaseIdentity]]:
    """The identities a switch to `option` can compile to. The search door compiles over the
    base and `/v2/datasets` over the compiled identity, which differ where a composite asked for
    the latest year elected one. An axis settled by default can also move to another of its
    options, when its active one conflicts with `option`. The answer does not say which
    options conflict, so each move counts, and an option can lose its years over a dataset that
    a switch to it would not reach."""

    def edited(base: BaseIdentity, moved: dict[str, Option]) -> BaseIdentity:
        # In the order of the choices, as `scope.compile` edits them.
        for held in scope.choices:
            if (picked := moved.get(held.axis)) is not None:
                base = apply_binding(base, picked.binding, [o.binding for o in held.options])
        return base

    moves: list[dict[str, Option]] = [{}]
    for other in scope.choices:
        if other.axis != choice.axis and other.provenance == "default":
            moves += [
                {other.axis: moved}
                for moved in other.options
                if moved.option_id != other.active and moved.availability.status == "available"
            ]
    bases = [scope.base.identity]
    if scope.compiled.identity != scope.base.identity:
        bases.append(scope.compiled.identity)
    for base in bases:
        for move in moves:
            yield partial(edited, base, {**move, choice.axis: option})


__all__ = ["MENU_EVENTS", "Picks"]
