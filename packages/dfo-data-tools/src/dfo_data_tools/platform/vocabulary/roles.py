"""The two flow axes of role-bearing observations, the role names on them and each family's wording.

Graph role names are open and never reach prose. Only the standard library and `dfo_spec_kit` are
imported, so `search.models` and `statvar_members` stay free of materialisation dependencies.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, cast, get_args

from dfo_spec_kit.registry import FLOW_ROLE_AXES

# Identity keys are closed even though a graph can declare other role names.
type SpecRole = Literal["observationAbout", "origin", "destination"]
IDENTITY_ENTITY_ROLE_KEYS: frozenset[str] = frozenset(get_args(SpecRole.__value__))

type RoleAxis = Literal["origin", "destination"]

type FlowFamily = Literal["aid", "debt_service", "debt_stock", "debt_lending"]
"""What a role-bearing series counts, which decides how its roles read.

- `aid`: development finance from providers to recipients.
- `debt_service`: payments a debtor makes on its debt.
- `debt_stock`: debt a debtor has at a point in time.
- `debt_lending`: lending from creditors to a debtor.
"""

type FlowAccount = Literal["provider"]
"""Whose account a dataset gives; that party leads a heading."""

# Search slot axes (what, how, where, when) are separate.
ROLE_AXES: Mapping[str, RoleAxis] = FLOW_ROLE_AXES

# A role key can be an axis label itself, which `axis_for_role` cannot read back.
AXIS_LABELS: frozenset[RoleAxis] = frozenset(ROLE_AXES.values())


def axis_for_role(role_dcid: str) -> RoleAxis | None:
    """`None` for an unmapped role, which is still valid but cannot be filled from a directional
    phrase.
    """
    return ROLE_AXES.get(role_dcid)


def role_key_axis(role: str) -> RoleAxis | None:
    """Identity `entities` keys keep the caller's spelling, an axis label or a known graph role."""
    return role if role in AXIS_LABELS else axis_for_role(role)


def unstated_party_axes(definition: Mapping[str, object]) -> frozenset[RoleAxis]:
    """A definition naming no role can be of a variable observed at places, which only the code
    index tells.
    """
    if "variable" not in cast("Mapping[str, object]", definition["shape"]):
        return frozenset()
    roles = cast("Mapping[str, object]", definition.get("roles") or {})
    bound = {role_key_axis(role) for role in roles} - {None}
    return AXIS_LABELS - bound if bound or not roles else frozenset()


ROLE_PREPOSITIONS: frozenset[str] = frozenset({"from", "to"})

# The words a request's `role_text` and `open_roles` take.
ROLE_TEXT_AXES: Mapping[str, RoleAxis] = MappingProxyType(
    {
        "from": "origin",
        "origin": "origin",
        "donor": "origin",
        "provider": "origin",
        "funder": "origin",
        "source": "origin",
        "creditor": "origin",
        "lender": "origin",
        "exporter": "origin",
        "financingprovider": "origin",
        "financingextender": "origin",
        "to": "destination",
        "recipient": "destination",
        "beneficiary": "destination",
        "destination": "destination",
        "debtor": "destination",
        "borrower": "destination",
        "importer": "destination",
        "target": "destination",
        "financingrecipient": "destination",
    }
)


def role_axis_for_text(role_text: str | None) -> RoleAxis | None:
    """`None` means undirected."""
    if role_text is None:
        return None
    return ROLE_TEXT_AXES.get(role_text.casefold())


def declared_role_for(role_key: str, declared_roles: tuple[str, ...]) -> str | None:
    """`None` for unknown or ambiguous keys. Search and the mint resolve bound roles through this."""
    if role_key in declared_roles:
        return role_key
    if role_key in AXIS_LABELS:
        resolved: str | None = None
        for role in declared_roles:
            if axis_for_role(role) == role_key:
                if resolved is not None:
                    # The alias cannot choose between these roles, so resolve neither.
                    return None
                resolved = role
        return resolved
    return None


@dataclass(frozen=True, slots=True)
class RoleNoun:
    """`preposition` introduces an entity after the measure noun, unused for the possessive axis."""

    singular: str
    plural: str
    preposition: str


_CLASS_SUFFIX = "_party_class"
_TYPE_SUFFIX = "_type"
_DESCRIBED: Mapping[str, str] = {"provider": "origin", "recipient": "destination", "place": "place"}
_CLASSLESS = "untyped"


def described_party(column: str) -> str | None:
    """`None` for any other column."""
    suffix = _CLASS_SUFFIX if column.endswith(_CLASS_SUFFIX) else _TYPE_SUFFIX
    word = column.removesuffix(suffix)
    return word if word != column and word in _DESCRIBED else None


def attribute_noun(column: str, party: RoleNoun) -> RoleNoun:
    said = ("class", "classes") if column.endswith(_CLASS_SUFFIX) else ("type", "types")
    one, many = (f"{each} of {party.singular}" for each in said)
    return RoleNoun(one, many, preposition="")


def attribute_members(column: str, cell: str, party: RoleNoun) -> str:
    is_class = column.endswith(_CLASS_SUFFIX)
    if cell == _CLASSLESS:
        return f"{party.plural} of no known {'class' if is_class else 'type'}"
    if not is_class:
        return f"{party.plural} of type {cell.replace(',', ', ')}"
    return "unallocated amounts" if cell == "residual" else f"{cell} {party.plural}"


COUNTRY_NOUN = RoleNoun("country", "countries", preposition="in")
MEMBER_NOUN = RoleNoun("member", "members", preposition="")

UNNAMED = "a member with no name"
"""An id is no name, since a definition can state any text as one."""


def unnamed_text(count: int, noun: RoleNoun | None = MEMBER_NOUN) -> str:
    """`noun=None` gives "one with no name"."""
    if noun is None:
        return f"{'one' if count == 1 else f'{count:,}'} with no name"
    return f"{count:,} {noun.singular if count == 1 else noun.plural} with no name"


def named(
    label: Callable[[str], str | None], refs: Iterable[str], *, noun: RoleNoun | None
) -> list[str]:
    labels = [label(ref) for ref in refs]
    names = [each for each in labels if each]
    if unnamed := len(labels) - len(names):
        names.append(unnamed_text(unnamed, noun))
    return names


PLACE_NOUN = RoleNoun("place", "places", preposition="in")


@dataclass(frozen=True, slots=True)
class RoleWording:
    """`possessor` is the axis that leads a heading in possessive form."""

    origin: RoleNoun
    destination: RoleNoun
    possessor: RoleAxis

    def noun(self, axis: RoleAxis) -> RoleNoun:
        return self.origin if axis == "origin" else self.destination


GENERIC_ROLE_WORDING = RoleWording(
    origin=RoleNoun(singular="provider", plural="providers", preposition="from"),
    destination=RoleNoun(singular="recipient", plural="recipients", preposition="to"),
    possessor="origin",
)
"""Used when no flow family is known."""

_DEBT_OWED = RoleWording(
    origin=RoleNoun(singular="creditor", plural="creditors", preposition="owed to"),
    destination=RoleNoun(singular="debtor", plural="debtors", preposition="of"),
    possessor="destination",
)

ROLE_WORDING: Mapping[FlowFamily, RoleWording] = MappingProxyType(
    {
        "aid": RoleWording(
            origin=RoleNoun(singular="provider", plural="providers", preposition="from"),
            destination=RoleNoun(singular="recipient", plural="recipients", preposition="to"),
            possessor="origin",
        ),
        "debt_service": _DEBT_OWED,
        "debt_stock": _DEBT_OWED,
        "debt_lending": RoleWording(
            origin=RoleNoun(singular="creditor", plural="creditors", preposition="from"),
            destination=RoleNoun(singular="debtor", plural="debtors", preposition="to"),
            possessor="destination",
        ),
    }
)


def residual_members_text(axis: RoleAxis, count: int, noun: RoleNoun) -> str:
    """Residual members are lines for amounts no one party reports."""
    if axis == "destination":
        return f"{count} unallocated amount{'' if count == 1 else 's'}"
    return f"{count} unspecified {noun.singular if count == 1 else noun.plural}"


MEMBER_NOUNS = frozenset(
    {"countries", "states", "donors", "providers", "recipients", "creditors", "debtors"}
)
"""A group label ending in one already names its members."""


def members_phrase(count: int | None, label: str, *, places: str | None = None) -> str:
    """Without a `count` the number is left out."""
    size = "" if count is None else f"{count} "
    if places is not None:
        return f"the {size}{places} in {label}"
    noun = "" if label.rsplit(" ", 1)[-1].lower() in MEMBER_NOUNS else " members"
    return f"the {size}{label}{noun}"


def party_noun(word: str, family: FlowFamily | None) -> RoleNoun:
    axis = _DESCRIBED[word]
    return PLACE_NOUN if axis == "place" else role_wording(family).noun(cast("RoleAxis", axis))


def role_wording(family: FlowFamily | None) -> RoleWording:
    return GENERIC_ROLE_WORDING if family is None else ROLE_WORDING[family]
