"""What an answer states of the datasets a pick of its options reads."""

from __future__ import annotations

from collections.abc import Iterator

from dfo_apis.search.models.spec.scope import PartScope
from dfo_apis.search.models.spec.spec import Spec

type Pick = tuple[str, str]
"""A slot's property and one of its values, or `scope` and an option's id."""


def stated_picks(spec: Spec) -> dict[Pick, tuple[object, ...]]:
    """The rows and years each option of `spec` states, by the pick, for those that state any."""
    resolved = spec.resolved
    found: dict[Pick, tuple[object, ...]] = {}
    for menu in resolved.slot_options:
        for option in menu.options:
            if option.served_rows is not None:
                assert menu.key.property is not None and option.value.ref is not None
                found[menu.key.property.ref, option.value.ref.ref] = (option.served_rows,)
    for option_id, years in _switch_years(resolved.scope_choices):
        found["scope", option_id] = years
    return found


def _switch_years(scope: PartScope | None) -> Iterator[tuple[str, tuple[object, ...]]]:
    for choice in scope.choices if scope is not None else ():
        for option in choice.options:
            years = (option.availability.years, getattr(option.binding, "window", None))
            if any(years):
                yield option.option_id, (*years, option.label)
