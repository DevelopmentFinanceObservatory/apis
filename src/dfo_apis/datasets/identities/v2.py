"""Pure dataset identity over a taxonomy and node aliases."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Self
from unicodedata import category, normalize

from dfo_spec_kit import identity
from pydantic import BaseModel, Field, field_serializer, field_validator, model_validator

from dfo_apis.datasets.identities.definition import (
    PARTIES,
    ROLES,
    engine_definition,
    public_definition,
)
from dfo_apis.datasets.identities.derived import canonical_derived
from dfo_apis.stores.specs.identity import _refuse_bound_open_axes
from dfo_data_tools.platform.vocabulary.roles import role_key_axis

IDENTITY_VERSION = 2
PARTY_TOTALS_DEFAULT = "left_out"
FIVE_TUPLE_FIELDS = (
    "population_type",
    "measured_property",
    "stat_type",
    "measurement_qualifier",
    "measurement_denominator",
)


class Family(BaseModel, frozen=True):
    id: str
    five_tuple: str
    properties: frozenset[str]
    datasets: frozenset[str]
    members: Mapping[str, str] = Field(default_factory=dict, validate_default=True)
    invariants: Mapping[str, str] = Field(default_factory=dict, validate_default=True)
    dataset_invariants: Mapping[str, Mapping[str, str]] = Field(
        default_factory=dict, validate_default=True
    )
    key_sets: tuple[frozenset[str], ...] = ()

    @field_validator("dataset_invariants")
    @classmethod
    def immutable_dataset_rules(
        cls, values: Mapping[str, Mapping[str, str]]
    ) -> Mapping[str, Mapping[str, str]]:
        return MappingProxyType(
            {key: MappingProxyType(dict(value)) for key, value in values.items()}
        )

    @field_serializer("dataset_invariants")
    def dump_dataset_rules(
        self, values: Mapping[str, Mapping[str, str]]
    ) -> dict[str, dict[str, str]]:
        return {key: dict(value) for key, value in values.items()}

    @field_validator("invariants", "members")
    @classmethod
    def immutable_rules(cls, values: Mapping[str, str]) -> Mapping[str, str]:
        return MappingProxyType(dict(values))

    @field_serializer("invariants", "members")
    def dump_invariants(self, values: Mapping[str, str]) -> dict[str, str]:
        return dict(values)


class Taxonomy(BaseModel, frozen=True):
    release: str | None = None
    content_hash: str | None = None
    families: tuple[Family, ...]

    @model_validator(mode="after")
    def validate_families(self) -> Self:
        if len({family.id for family in self.families}) != len(self.families):
            raise ValueError("Family ids must be unique")
        for family in self.families:
            if not family.id or family.five_tuple.count("|") != 4:
                raise ValueError("Expected a family id and five-tuple")
            if not set(family.members.values()) <= family.datasets:
                raise ValueError("A provenance must belong to a declared dataset")
            if family.dataset_invariants and (
                family.invariants
                or family.dataset_invariants.keys() != family.datasets
                or any(
                    not values.keys() <= family.properties
                    for values in family.dataset_invariants.values()
                )
            ):
                raise ValueError("Invalid dataset-specific invariants")
            if not family.invariants.keys() <= family.properties or any(
                not keys <= family.properties for keys in family.key_sets
            ):
                raise ValueError("Family rules refer to undeclared properties")
        return self

    def check_extension(self, frozen: Taxonomy) -> None:
        """Confirm that additions preserve existing placements and invariants."""
        by_id = {family.id: family for family in self.families}
        for old in frozen.families:
            current = by_id.get(old.id)
            if (
                current is None
                or current.five_tuple != old.five_tuple
                or not old.members.items() <= current.members.items()
                # A new member could omit an explicit binding from a stored id, including
                # when several provenances now resolve to the same dataset.
                or (
                    current.members != old.members
                    and (
                        old.invariants
                        or old.dataset_invariants
                        or (current.members.keys() - old.members.keys()) & old.datasets
                    )
                )
                or current.dataset_invariants != old.dataset_invariants
                or current.invariants != old.invariants
                or current.datasets != old.datasets
                or not old.properties <= current.properties
                or not set(old.key_sets) <= set(current.key_sets)
            ):
                raise ValueError(f"Taxonomy rewrites family {old.id}")

    def families_for(self, shape: Mapping[str, Any]) -> tuple[Family, ...]:
        """Find the families of a normalised shape."""
        if shape["kind"] == "stat_var":
            return ()
        values = []
        for field in FIVE_TUPLE_FIELDS:
            value = shape.get(field)
            if isinstance(value, dict):
                value = value.get("ref", "<unresolved>")
            if value and "|" in value:
                raise _invalid("Ambiguous five-tuple member")
            values.append(value or "")
        key = "|".join(values)
        return tuple(family for family in self.families if family.five_tuple == key)


def _invalid(message: str) -> identity.IdentityError:
    return identity.IdentityError("schema_violation", message)


@dataclass(frozen=True, kw_only=True)
class IdentityRules:
    """Bind the working taxonomy to the last accepted release before any id is minted."""

    baseline: Taxonomy
    working: Taxonomy
    aliases: Mapping[str, str]

    def __post_init__(self) -> None:
        self.working.check_extension(self.baseline)
        aliases = dict(self.aliases)
        if any(
            not isinstance(value, str) or not value or normalize("NFC", value) != value
            for value in (*aliases, *aliases.values())
        ):
            raise _invalid("Node names must be nonempty NFC strings")
        if aliases.keys() & set(aliases.values()):
            raise _invalid("Aliases must point directly to first names")
        # Lookup follows aliases, so the taxonomy must use first names too.
        if aliases:
            for family in self.working.families:
                names = {
                    *family.five_tuple.split("|"),
                    *family.properties,
                    *family.datasets,
                    *family.members,
                    *family.invariants.values(),
                    *(
                        ref
                        for fixed in family.dataset_invariants.values()
                        for ref in fixed.values()
                    ),
                }
                if names & aliases.keys():
                    raise _invalid(f"Taxonomy family {family.id!r} contains a later node name")
        object.__setattr__(self, "aliases", MappingProxyType(aliases))


def _alias_ref_fields(binding: dict, aliases: Mapping[str, str]) -> None:
    if isinstance(ref := binding.get("ref"), str):
        binding["ref"] = aliases.get(ref, ref)
    if "refs" in binding:
        binding["refs"] = [aliases.get(ref, ref) for ref in binding["refs"]]


def project_v1(definition: object, rules: IdentityRules) -> dict:
    """Validate the structure and normalise node refs against their first names."""
    aliases = rules.aliases
    projection = identity.build_projection(definition)
    if aliases:
        shape = projection["shape"]
        for field in (*FIVE_TUPLE_FIELDS, "id"):
            value = shape.get(field)
            if isinstance(value, str):
                shape[field] = aliases.get(value, value)
            elif isinstance(value, dict):
                _alias_ref_fields(value, aliases)
        for slot in projection["slots"]:
            prop = slot["property"]
            slot["property"] = aliases.get(prop, prop)
            _alias_ref_fields(slot["binding"], aliases)
        for binding in projection.get("facets", {}).values():
            _alias_ref_fields(binding, aliases)
        for role, refs in projection["entities"].items():
            projection["entities"][role] = [aliases.get(ref, ref) for ref in refs]
        projection = identity.build_projection(projection)
    _refuse_bound_open_axes(projection)
    return projection


def provenance_refs(definition: Mapping[str, Any]) -> frozenset[str]:
    binding = definition.get("facets", {}).get("provenance", {})
    if isinstance(ref := binding.get("ref"), str):
        return frozenset({ref})
    return frozenset(binding.get("refs", ()))


def _v1_input(definition: Mapping[str, Any]) -> tuple[dict, list[str]]:
    """Encode absent as temporary unbound entries so validation sees every slot."""
    v1 = dict(definition, identity_version=identity.IDENTITY_VERSION)
    v1.pop("family", None)
    v1.pop("party_totals", None)
    absent = []
    slots = v1.get("slots")
    if isinstance(slots, list):
        v1["slots"] = []
        for slot in slots:
            if (
                isinstance(slot, dict)
                and isinstance(binding := slot.get("binding"), dict)
                and binding.get("state") == "absent"
            ):
                if binding.keys() != {"state"} or not isinstance(prop := slot.get("property"), str):
                    raise _invalid("An absent slot must name a property and have only state")
                absent.append(prop)
                slot = {**slot, "binding": {"state": "unbound"}}
            v1["slots"].append(slot)
    return v1, absent


def canonical_projection(definition: Mapping[str, Any], *, rules: IdentityRules) -> dict:
    """Validate and serialise a v2 base definition. Omitted family properties are unbound."""
    if (
        type(definition.get("identity_version")) is not int
        or definition["identity_version"] != IDENTITY_VERSION
    ):
        raise identity.IdentityError("unsupported_identity_version", "Expected identity version 2")
    taxonomy, aliases = rules.working, rules.aliases
    v1, absent_input = _v1_input(definition)
    projection = project_v1(v1, rules)
    projection["identity_version"] = IDENTITY_VERSION
    # The v1 projection validates and NFC-normalises every property. Match on those
    # normalised names after its duplicate check, including alias-induced duplicates.
    nfc_absent = [normalize("NFC", prop) for prop in absent_input]
    absent = {aliases.get(prop, prop) for prop in nfc_absent}
    slots: list[dict[str, Any]] = []
    for slot in projection["slots"]:
        if slot["property"] in absent:
            slots.append({"property": slot["property"], "binding": {"state": "absent"}})
        elif slot["binding"]["state"] != "unbound":
            slots.append(slot)

    if "family" in definition:
        family_id = definition["family"]
        families = taxonomy.families_for(projection["shape"])
        family = next((candidate for candidate in families if candidate.id == family_id), None)
        if family is None:
            raise _invalid(f"Unknown family {family_id!r} for this shape")
        if outside := {slot["property"] for slot in slots} - family.properties:
            raise _invalid(f"Properties outside family {family.id!r}: {sorted(outside)!r}")
        projection["family"] = family.id
        provenance = {family.members.get(ref, ref) for ref in provenance_refs(projection)}
        if len(provenance) == 1 and provenance <= family.datasets:
            fixed = family.dataset_invariants.get(next(iter(provenance)), family.invariants)
            slots = [
                slot
                for slot in slots
                if not (
                    slot["binding"]["state"] in {"value", "exact"}
                    and fixed.get(slot["property"]) == slot["binding"]["ref"]
                )
            ]
    projection["slots"] = slots

    totals = definition.get("party_totals", PARTY_TOTALS_DEFAULT)
    if totals not in ("kept", "left_out"):
        raise _invalid("party_totals must be kept or left_out")
    if projection.get("open_roles"):
        projection["party_totals"] = totals
    return projection


def _role_dcid(value: str) -> str:
    """Apply the identity core's bare DCID grammar before and after alias resolution."""
    if not isinstance(value, str) or not value or len(value) > 1024:
        raise _invalid("Invalid role name")
    name = normalize("NFC", value)
    if len(name) > 1024 or any(
        char == ":" or char.isspace() or category(char) in {"Cc", "Cf", "Cs"} for char in name
    ):
        raise _invalid("Invalid role name")
    return name


def _role_names(document: dict, rules: IdentityRules) -> dict:
    """Resolve aliases before separating graph properties from party axes."""

    def resolve(name: str, *, opened: bool) -> str:
        name = _role_dcid(name)
        if name in ROLES:
            raise _invalid("Use public role names")
        # Public axis names are grammar tokens. A bound graph role, unlike
        # an open direction, selects that exact declared role.
        if name in ROLES.values():
            return name
        name = _role_dcid(rules.aliases.get(name, name))
        if name in ROLES:
            return ROLES[name]
        axis = role_key_axis(name) if opened else None
        return ROLES[axis] if axis else name

    result = dict(document)
    if isinstance(opened := document.get("open_roles"), list):
        if len(opened) > 16:
            raise _invalid("At most 16 open roles are allowed")
        result["open_roles"] = sorted({resolve(role, opened=True) for role in opened})
    if isinstance(bound := document.get("roles"), dict):
        result["roles"] = {resolve(role, opened=False): refs for role, refs in bound.items()}
        if len(result["roles"]) != len(bound):
            raise _invalid("Several bindings name the same role")
    return result


def canonicalize(definition: Mapping[str, Any], *, rules: IdentityRules) -> bytes:
    """Return RFC 8785 bytes for a public definition."""
    if (
        not isinstance(definition, dict)
        or type(definition.get("identity_version")) is not int
        or definition["identity_version"] != 2
    ):
        raise _invalid("Expected identity version 2")
    if any(not isinstance(key, str) for key in definition):
        raise _invalid("Invalid key")
    if "inputs" in definition or "steps" in definition:
        return canonical_derived(definition, aliases=rules.aliases)
    unbound_provenance = definition.get("facets")
    null_provenance = (
        isinstance(unbound_provenance, dict) and unbound_provenance.get("provenance", False) is None
    )
    definition = _role_names(definition, rules)
    internal = engine_definition(definition)
    if internal["shape"]["kind"] == "stat_var" and definition.get("open_roles"):
        raise _invalid("Pinned variables cannot have open roles")
    if null_provenance:
        # The v1 validator only accepts null for measurement method and unit.
        del internal["facets"]["provenance"]
    # Check before family invariants remove fixed slots. A null slot stays unbound.
    opened = set(definition.get("open_roles", []))
    for slot in internal["slots"]:
        if slot["binding"]["state"] == "unbound":
            continue
        if not isinstance(slot["property"], str):
            raise _invalid("A slot must name a property")
        prop = normalize("NFC", slot["property"])
        prop = rules.aliases.get(prop, prop)
        axis = role_key_axis(prop)
        if prop in opened or ROLES.get(prop) in opened or (axis and ROLES[axis] in opened):
            raise _invalid("An open role cannot also be constrained by a slot")
    projection = canonical_projection(internal, rules=rules)
    result = public_definition(projection)
    if null_provenance:
        result.setdefault("facets", {})["provenance"] = None
    extra = opened - PARTIES
    if extra:
        if extra & result.get("roles", {}).keys():
            raise _invalid("Invalid or bound open role")
        result["open_roles"] = sorted(extra | set(result.get("open_roles", [])))
    try:
        return identity.canonicalize(result)
    except (ValueError, UnicodeError) as error:
        raise _invalid("Invalid JSON in definition") from error


def prepare_definition(
    definition: Mapping[str, Any],
    *,
    rules: IdentityRules,
    supplied_id: str | None = None,
) -> tuple[str, bytes]:
    """Apply the family requirement for new definitions, or verify a restored id."""
    canonical = canonicalize(definition, rules=rules)
    dataset_id = identity.mint_spec_id(canonical)
    if supplied_id is not None:
        if supplied_id != dataset_id:
            raise _invalid("The stated id does not match the definition")
    elif "shape" in definition and "family" not in definition:
        document = json.loads(canonical)
        families = rules.working.families_for(engine_definition(document)["shape"])
        if families:
            raise _invalid(f"Choose a family: {sorted(family.id for family in families)!r}")
    return dataset_id, canonical
