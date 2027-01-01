"""The two closed flow axes for role-bearing observations, the role names placed on them,
and the English wording for each axis per flow family.

Graph-declared role names are open. `ROLE_AXES` maps the known ones to these axes (it is
`dfo_spec_kit.registry.FLOW_ROLE_AXES`, defined in the spec kit), and
`declared_role_for` resolves a role key against a member's declared roles. `role_wording`
gives the nouns and prepositions prose uses for each axis. Graph role names never reach
prose. This module needs only the standard library and `dfo_spec_kit`, which keeps
`dfo_apis.search.models` and `dfo_data_tools.indexes.statvar_members` free of materialisation dependencies.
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

- `aid`: development finance from providers to recipients (the OECD CRS, DAC1, DAC2a and DAC2b
  tables, ONE imputed multilateral flows).
- `debt_service`: payments a debtor makes on its debt (debt service, interest, principal).
- `debt_stock`: debt a debtor holds at a point in time (outstanding debt, arrears).
- `debt_lending`: lending from creditors to a debtor (disbursements, undisbursed debt).

`code_index.flow_family.flow_family` computes it from the account a code-index series'
datasets declare, and from the constraint values of a series outside the index.
"""

type FlowAccount = Literal["provider"]
"""Whose account of a flow a dataset gives, which names its two parties and says which one
leads a heading.

- `provider`: the provider's account, as in the aid tables a provider reports. The series
  reads in the `aid` family: the parties are provider and recipient, and the provider leads
  ("France's net disbursements to Kenya").

A dataset declares it (`code_index.types.DatasetDeclaration.account`).
"""

# The known role names and the flow axis each sits on, read from the spec kit's registry
# (`registries/flow-role-axes.json`). Search slot axes (what/how/where/when) serve a
# separate purpose.
ROLE_AXES: Mapping[str, RoleAxis] = FLOW_ROLE_AXES

# The flow-axis labels themselves, `ROLE_AXES`'s values. A caller's role
# key can be spelled as one of these (`dfo_apis.search.models.spec.spec_id.entity_role_key`
# mints `origin`/`destination`), which `axis_for_role` cannot read back, so
# the resolver checks the labels against declared roles' axes directly.
AXIS_LABELS: frozenset[RoleAxis] = frozenset(ROLE_AXES.values())


def axis_for_role(role_dcid: str) -> RoleAxis | None:
    """The flow axis for `role_dcid`, or `None` if this vocabulary has no
    mapping. Unmapped declared roles remain valid but cannot be filled from
    a directional phrase.
    """
    return ROLE_AXES.get(role_dcid)


def role_key_axis(role: str) -> RoleAxis | None:
    """The flow axis an identity's `entities` key names, either an axis label itself or the
    axis of a known graph role, since keys keep the caller's spelling (`creditor`, `debtor`)."""
    return role if role in AXIS_LABELS else axis_for_role(role)


def unstated_party_axes(definition: Mapping[str, object]) -> frozenset[RoleAxis]:
    """The axes of the parties that the public base `definition` of one statistical variable leaves
    unstated. It can open neither, so its `party_totals` speaks of these. One that names no role
    can be of a variable observed at places, which only the code index tells."""
    if "variable" not in cast("Mapping[str, object]", definition["shape"]):
        return frozenset()
    roles = cast("Mapping[str, object]", definition.get("roles") or {})
    bound = {role_key_axis(role) for role in roles} - {None}
    return AXIS_LABELS - bound if bound or not roles else frozenset()


# The prepositions that state a place's direction ("aid to Kenya", "loans from China").
ROLE_PREPOSITIONS: frozenset[str] = frozenset({"from", "to"})

# English caller role words, prepositions among them, and declared graph role names, each
# mapped to the flow axis it names (`role_axis_for_text`). A request's `role_text` and
# `open_roles` take these words.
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
    """Map recognised role text to its axis. Unknown text is undirected."""
    if role_text is None:
        return None
    return ROLE_TEXT_AXES.get(role_text.casefold())


def declared_role_for(role_key: str, declared_roles: tuple[str, ...]) -> str | None:
    """Resolves a raw declared role or its `origin`/`destination` alias.

    Returns `None` for unknown or ambiguous axis keys. This total resolver
    keeps bound-role resolution consistent between Search and the mint.
    """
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
    """How prose names one flow axis.

    `preposition` introduces an entity in this role after the measure noun ("to Kenya",
    "owed to China"). It is unused for the axis a heading names in possessive form.
    """

    singular: str
    plural: str
    preposition: str


_CLASS_SUFFIX = "_party_class"
_TYPE_SUFFIX = "_type"
_DESCRIBED: Mapping[str, str] = {"provider": "origin", "recipient": "destination", "place": "place"}
_CLASSLESS = "untyped"


def described_party(column: str) -> str | None:
    """The party or place, `provider`, `recipient` or `place`, whose class or type `column` of a
    calculation states, `None` for any other column."""
    suffix = _CLASS_SUFFIX if column.endswith(_CLASS_SUFFIX) else _TYPE_SUFFIX
    word = column.removesuffix(suffix)
    return word if word != column and word in _DESCRIBED else None


def attribute_noun(column: str, party: RoleNoun) -> RoleNoun:
    """The noun of what `column` states of each `party` (`described_party`): "class of donor"."""
    said = ("class", "classes") if column.endswith(_CLASS_SUFFIX) else ("type", "types")
    one, many = (f"{each} of {party.singular}" for each in said)
    return RoleNoun(one, many, preposition="")


def attribute_members(column: str, cell: str, party: RoleNoun) -> str:
    """What the members of one class or type of `party` are called: "official donors"."""
    is_class = column.endswith(_CLASS_SUFFIX)
    if cell == _CLASSLESS:
        return f"{party.plural} of no known {'class' if is_class else 'type'}"
    if not is_class:
        return f"{party.plural} of type {cell.replace(',', ', ')}"
    return "unallocated amounts" if cell == "residual" else f"{cell} {party.plural}"


COUNTRY_NOUN = RoleNoun("country", "countries", preposition="in")
"""The noun of places where every one is a country."""

MEMBER_NOUN = RoleNoun("member", "members", preposition="")
"""The noun of the members of a column that no other noun is known for."""


UNNAMED = "a member with no name"
"""The label of a member the graph has no name for. Its id is no name, since a definition can state
any text as an id."""


def unnamed_text(count: int, noun: RoleNoun | None = MEMBER_NOUN) -> str:
    """What a sentence calls the `count` members it has no name for: "1 provider with no name", and
    "one with no name" where `noun` is `None`, after words that say what they are."""
    if noun is None:
        return f"{'one' if count == 1 else f'{count:,}'} with no name"
    return f"{count:,} {noun.singular if count == 1 else noun.plural} with no name"


def named(
    label: Callable[[str], str | None], refs: Iterable[str], *, noun: RoleNoun | None
) -> list[str]:
    """What a sentence calls the members `refs`: the `label` of each, and after them how many
    have none (`unnamed_text`), each a `noun`."""
    labels = [label(ref) for ref in refs]
    names = [each for each in labels if each]
    if unnamed := len(labels) - len(names):
        names.append(unnamed_text(unnamed, noun))
    return names


PLACE_NOUN = RoleNoun("place", "places", preposition="in")
"""The noun of the places a series is about."""


@dataclass(frozen=True, slots=True)
class RoleWording:
    """The nouns and prepositions for both flow axes of one flow family.

    `possessor` is the axis whose entity leads a heading in possessive form, such as the
    provider in "Germany's gross ODA disbursements to Kenya" or the debtor in "Ghana's external
    debt service owed to China". The other axis follows the measure noun with its preposition.
    """

    origin: RoleNoun
    destination: RoleNoun
    possessor: RoleAxis

    def noun(self, axis: RoleAxis) -> RoleNoun:
        """The wording for `axis`."""
        return self.origin if axis == "origin" else self.destination


GENERIC_ROLE_WORDING = RoleWording(
    origin=RoleNoun(singular="provider", plural="providers", preposition="from"),
    destination=RoleNoun(singular="recipient", plural="recipients", preposition="to"),
    possessor="origin",
)
"""The wording when no flow family is known, as for a series outside every family or a
caller that reads the axis alone (a refusal naming the role, a coverage dimension label)."""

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
"""Role wording per flow family, the one declaration every role noun in prose reads."""


def residual_members_text(axis: RoleAxis, count: int, noun: RoleNoun) -> str:
    """How prose counts `count` residual members of a role on `axis`, the lines a source
    publishes for numbers no one party reports, worded by side: amounts left unallocated to
    a recipient or debtor ("10 unallocated amounts", for the DAC's "Africa, unallocated by
    country"), and providers or creditors the source does not name ("1 unspecified
    creditor", for IDS's unidentified creditors)."""
    if axis == "destination":
        return f"{count} unallocated amount{'' if count == 1 else 's'}"
    return f"{count} unspecified {noun.singular if count == 1 else noun.plural}"


MEMBER_NOUNS = frozenset(
    {"countries", "states", "donors", "providers", "recipients", "creditors", "debtors"}
)
"""The plural nouns that end a group's label where it names the members already."""


def members_phrase(count: int | None, label: str, *, places: str | None = None) -> str:
    """Name `count` members of the group with that `label`, or for a region its `places`, by their
    plural noun: "the 54 countries in Africa", "the 27 European Union members", "the 32 DAC donors". Without a `count` the number is
    left out."""
    size = "" if count is None else f"{count} "
    if places is not None:
        return f"the {size}{places} in {label}"
    noun = "" if label.rsplit(" ", 1)[-1].lower() in MEMBER_NOUNS else " members"
    return f"the {size}{label}{noun}"


def party_noun(word: str, family: FlowFamily | None) -> RoleNoun:
    """The noun of the party or place that a definition names `word` (`described_party`)."""
    axis = _DESCRIBED[word]
    return PLACE_NOUN if axis == "place" else role_wording(family).noun(cast("RoleAxis", axis))


def role_wording(family: FlowFamily | None) -> RoleWording:
    """The role wording for `family`, or `GENERIC_ROLE_WORDING` when it is `None`."""
    return GENERIC_ROLE_WORDING if family is None else ROLE_WORDING[family]
