"""Pure dataset identity over a taxonomy and node aliases."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any
from unicodedata import normalize

from dfo_spec_kit import identity
from pydantic import BaseModel, Field

from dfo_apis.stores.specs.identity import MAX_IDENTITY_DOCUMENT_BYTES, _refuse_bound_open_axes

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
    invariants: dict[str, str] = Field(default_factory=dict)
    key_sets: tuple[frozenset[str], ...] = ()


class Taxonomy(BaseModel, frozen=True):
    families: tuple[Family, ...]

    def families_for(self, shape: Mapping[str, Any]) -> tuple[Family, ...]:
        """Find the families of a normalized shape."""
        if shape["kind"] == "stat_var":
            return ()
        values = []
        for field in FIVE_TUPLE_FIELDS:
            value = shape.get(field)
            if isinstance(value, dict):
                value = value.get("ref", "<unresolved>")
            values.append(value or "")
        key = "|".join(values)
        return tuple(family for family in self.families if family.five_tuple == key)


def _invalid(message: str) -> identity.IdentityError:
    return identity.IdentityError("schema_violation", message)


def _alias_ref_fields(binding: dict, aliases: Mapping[str, str]) -> None:
    if isinstance(ref := binding.get("ref"), str):
        binding["ref"] = aliases.get(ref, ref)
    if "refs" in binding:
        binding["refs"] = [aliases.get(ref, ref) for ref in binding["refs"]]


def project_v1(definition: object, aliases: Mapping[str, str]) -> dict:
    """Validate the structure and normalise node refs against their first names."""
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


def _check_size(document: Mapping[str, Any]) -> None:
    try:
        compact = json.dumps(document, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        size = len(compact.encode("utf-8"))
    except (ValueError, TypeError, RecursionError) as exc:
        raise _invalid("Identity must contain valid JSON") from exc
    if size > MAX_IDENTITY_DOCUMENT_BYTES:
        raise identity.IdentityError(
            "input_limit_exceeded", f"Identity exceeds {MAX_IDENTITY_DOCUMENT_BYTES} bytes"
        )


def canonicalize(
    definition: Mapping[str, Any], *, taxonomy: Taxonomy, aliases: Mapping[str, str]
) -> bytes:
    """Validate and serialise a v2 base definition. Omitted family properties are unbound."""
    if (
        type(definition.get("identity_version")) is not int
        or definition["identity_version"] != IDENTITY_VERSION
    ):
        raise identity.IdentityError("unsupported_identity_version", "Expected identity version 2")
    _check_size(definition)

    v1, absent_input = _v1_input(definition)
    projection = project_v1(v1, aliases)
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
        provenance = provenance_refs(projection)
        if len(provenance) == 1 and provenance <= family.datasets:
            slots = [
                slot
                for slot in slots
                if not (
                    slot["binding"]["state"] in {"value", "exact"}
                    and family.invariants.get(slot["property"]) == slot["binding"]["ref"]
                )
            ]
    projection["slots"] = slots

    totals = definition.get("party_totals", PARTY_TOTALS_DEFAULT)
    if totals not in ("kept", "left_out"):
        raise _invalid("party_totals must be kept or left_out")
    if projection.get("open_roles"):
        projection["party_totals"] = totals
    _check_size(projection)
    return identity.canonicalize(projection)


def prepare_definition(
    definition: Mapping[str, Any],
    *,
    taxonomy: Taxonomy,
    aliases: Mapping[str, str],
    supplied_id: str | None = None,
) -> tuple[str, bytes]:
    """Apply the family requirement for new definitions, or verify a restored id."""
    canonical = canonicalize(definition, taxonomy=taxonomy, aliases=aliases)
    dataset_id = identity.mint_spec_id(canonical)
    if supplied_id is not None:
        if supplied_id != dataset_id:
            raise _invalid("The stated id does not match the definition")
    elif "family" not in definition:
        document = json.loads(canonical)
        families = taxonomy.families_for(document["shape"])
        if families:
            raise _invalid(f"Choose a family: {sorted(family.id for family in families)!r}")
    return dataset_id, canonical
