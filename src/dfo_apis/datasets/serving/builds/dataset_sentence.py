"""The `sentence` of a base version, which says everything that sets its dataset apart, so that two
versions whose rows differ read differently.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from dfo_apis.stores.specs.definition import ENGINE_ROLES
from dfo_apis.stores.specs.provider_scope import provider_scope_words
from dfo_data_tools.description.text.citation import join_names
from dfo_data_tools.description.words.party_lists import PartyList, party_list
from dfo_data_tools.description.words.vocabulary import Vocabulary
from dfo_data_tools.indexes.code_index.model.composites import DECLARED_COMPOSITES
from dfo_data_tools.indexes.unit_words.currency_nouns import currency_noun
from dfo_data_tools.indexes.unit_words.price_basis import PriceBasis, price_basis_phrase
from dfo_data_tools.platform.vocabulary.roles import (
    MEMBER_NOUN,
    PLACE_NOUN,
    UNNAMED,
    RoleAxis,
    RoleNoun,
    RoleWording,
    named,
    residual_members_text,
    role_key_axis,
)

_HELD_YEARS = {"partial": "partly reported", "projected": "projected"}
NO_NAME = "Data"


@dataclass(frozen=True, slots=True, kw_only=True)
class DatasetWords:
    """What the sentence of a base version is made of beside its definition.

    `unit` is `None` for several units or none, which `several_units` tells apart. `listed` has each
    role the rows list and the definition does not bind. `left_out` are residual members that a
    published group total counts and the rows lack.
    """

    title: str
    unit: str | None
    several_units: bool = False
    sources: Sequence[str]
    datasets: Sequence[str]
    years: tuple[int, int] | None
    listed: Sequence[str]
    vocabulary: Vocabulary
    wording: RoleWording
    countries_only: bool = False
    left_out: Mapping[str, Sequence[str]] = MappingProxyType({})

    def name(self, ref: str) -> str:
        """The label of node `ref`, `UNNAMED` where it has none: a definition can state any text as
        an id.
        """
        return self.vocabulary.label(ref) or UNNAMED

    def names(self, refs: Iterable[str], noun: RoleNoun | None = MEMBER_NOUN) -> list[str]:
        return named(self.vocabulary.label, refs, noun=noun)


def dataset_sentence(definition: Mapping[str, Any], words: DatasetWords) -> str:
    unit = words.unit or _asked_unit(definition, words)
    parts = [
        f"{words.title}, {period_text(definition.get('window') or {}, words.years)}",
        f"Unit: {unit}" if unit else "In several units" if words.several_units else "",
        _sources(definition, words),
        f"Counts {counted}" if (counted := provider_scope_words(definition)) else "",
        *_members(definition, words),
        *_listed(definition, words),
        *_codes(definition, words),
        *_method(definition, words),
    ]
    return " ".join(f"{part}." for part in parts if part)


def definition_refs(definition: Mapping[str, Any]) -> list[str]:
    def refs(binding: object) -> Iterable[str]:
        if isinstance(binding, str):
            yield binding
        elif isinstance(binding, Mapping):
            yield from binding.get("set", ())
            yield from (binding[key] for key in ("exact", "ref") if key in binding)

    shape = definition.get("shape") or {}
    facets = definition.get("facets") or {}
    bindings = [*(shape.get("slots") or {}).values(), shape.get("measurement_denominator")]
    bindings += [facets.get("unit"), facets.get("measurement_method")]
    named = [ref for role in (definition.get("roles") or {}).values() for ref in role]
    return list(dict.fromkeys([*named, *(ref for each in bindings for ref in refs(each))]))


def period_text(window: Mapping[str, Any], years: tuple[int, int] | None) -> str:
    start, end = window.get("from"), window.get("to")
    kind = window.get("kind", "all")
    asked: tuple[int | None, int | None] | None = None
    if kind == "latest":
        text = "latest year"
    elif start is None and end is None:
        text = "all years"
    else:
        asked = (start, end)
        if end is None:
            text = f"{start} onwards"
        elif start is None:
            text = f"up to {end}"
        else:
            text = _span(start, end)
    if included := [_HELD_YEARS[each] for each in window.get("include") or ()]:
        text += f" with {join_names(included)} years"
    if years is None:
        return f"{text} (no data)"
    if years == asked:
        return text
    return f"{text} ({'' if asked is None else 'data for '}{_span(*years)})"


def _span(start: int, end: int) -> str:
    return str(start) if start == end else f"{start} to {end}"


def plain_title(lead: str, definition: Mapping[str, Any], words: DatasetWords) -> str:
    """The title of a dataset the composer has no words for, `lead` saying what it measures."""
    phrases = [lead]
    for role, refs in (definition.get("roles") or {}).items():
        phrases.append(f"{_noun(role, words).preposition} {_party_list(role, refs, words).text}")
    shape = definition.get("shape") or {}
    codes = words.names(
        code
        for binding in (shape.get("slots") or {}).values()
        for code in ([binding] if isinstance(binding, str) else (binding or {}).get("set", ()))
    )
    if denominator := (shape.get("measurement_denominator") or {}).get("ref"):
        codes.append(f"divided by {words.name(denominator)}")
    return " ".join(phrases) + (f" ({', '.join(codes)})" if codes else "")


def _party_list(role: str, refs: Sequence[str], words: DatasetWords) -> PartyList:
    listed = party_list(
        refs,
        name=words.vocabulary.label,
        noun=_noun(role, words),
        axis=_axis(role),
        index=words.vocabulary.index,
        datasets=words.datasets,
        count_unnamed=True,
    )
    assert listed is not None, "every member has words"
    return listed


def _capitalised(text: str) -> str:
    return text[:1].upper() + text[1:]


def _sources(definition: Mapping[str, Any], words: DatasetWords) -> str:
    pinned = (definition.get("facets") or {}).get("provenance")
    composite = DECLARED_COMPOSITES.get(pinned) if isinstance(pinned, str) else None
    series = None if composite is None else composite.label
    cited = {name.casefold(): name for name in words.sources}
    names = [*([series] if series and series.casefold() not in cited else ()), *cited.values()]
    return f"Source{'s' if len(names) > 1 else ''}: {join_names(names)}" if names else ""


def _asked_unit(definition: Mapping[str, Any], words: DatasetWords) -> str:
    unit = definition.get("unit")
    native = (definition.get("facets") or {}).get("unit")
    if isinstance(unit, Mapping):
        basis = PriceBasis(prices=unit["prices"], base_year=unit.get("base_year"))
        currency = unit.get("currency")
        if isinstance(currency, Mapping):
            whose = _noun(currency["role"], words).singular
            return (
                f"The currency of each {whose}, {price_basis_phrase(basis, currency_noun='prices')}"
            )
        noun = currency_noun(currency, label=None) if isinstance(currency, str) else None
        return _capitalised(price_basis_phrase(basis, currency_noun=noun or "prices"))
    if isinstance(native, Mapping):
        if national := native.get("national_currency"):
            return f"The currency of each {_noun(national['role'], words).singular}"
        return join_names(words.names(native.get("set", ())))
    if isinstance(native, str):
        return _capitalised(words.name(native))
    return ""


def _axis(role: str) -> RoleAxis | None:
    return role_key_axis(ENGINE_ROLES.get(role, role))


def _noun(role: str, words: DatasetWords) -> RoleNoun:
    axis = _axis(role)
    return PLACE_NOUN if axis is None else words.wording.noun(axis)


def _members(definition: Mapping[str, Any], words: DatasetWords) -> Iterable[str]:
    for role, refs in (definition.get("roles") or {}).items():
        noun, axis = _noun(role, words), _axis(role)
        if unnamed := _party_list(role, refs, words).unnamed:
            names = words.names(sorted(unnamed, key=words.name), noun)
            yield f"The {noun.plural} not named above are {join_names(names)}"
        if left := words.left_out.get(role):
            assert axis is not None, "only a party has residual members"
            yield (
                f"{_capitalised(residual_members_text(axis, len(left), noun))} that the published "
                f"total also counts {'is' if len(left) == 1 else 'are'} left out: "
                f"{join_names(words.names(sorted(left, key=words.name), noun))}"
            )


def _listed(definition: Mapping[str, Any], words: DatasetWords) -> Iterable[str]:
    totals = "left out" if definition.get("party_totals") == "left_out" else "included"
    for role in words.listed:
        noun = _noun(role, words)
        if _axis(role) is not None:
            yield f"One line for each {noun.singular}, group totals {totals}"
        elif words.countries_only:
            yield "One line for each country with data, without regions and groups"
        else:
            yield f"One line for each {noun.singular}"


def _codes(definition: Mapping[str, Any], words: DatasetWords) -> Iterable[str]:
    slots = (definition.get("shape") or {}).get("slots") or {}
    for slot, binding in slots.items():
        name = _property_words(slot, words)
        if binding is None:
            yield f"Every {name} apart"
        elif isinstance(binding, Mapping) and binding.get("absent"):
            yield f"Only figures that state no {name}"
        elif isinstance(binding, Mapping) and "exact" in binding:
            code = binding["exact"]
            yield f"Only amounts recorded on {words.name(code)} itself, not on its parts"


def _property_words(slot: str, words: DatasetWords) -> str:
    label = words.vocabulary.axis_name(slot) or words.vocabulary.label(slot)
    if label is None:
        return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", slot).lower()
    return f"{label[:1].lower()}{label[1:]}" if label[1:2].islower() else label


def _method(definition: Mapping[str, Any], words: DatasetWords) -> Iterable[str]:
    method = (definition.get("facets") or {}).get("measurement_method")
    refs = method.get("set", ()) if isinstance(method, Mapping) else [method]
    if names := words.names((ref for ref in refs if ref), noun=None):
        yield f"Measurement method: {join_names(names)}"


__all__ = [
    "NO_NAME",
    "DatasetWords",
    "dataset_sentence",
    "definition_refs",
    "period_text",
    "plain_title",
]
