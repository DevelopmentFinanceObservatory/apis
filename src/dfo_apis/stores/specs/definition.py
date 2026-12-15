"""Lossless translation between public base definitions and the engine projection."""

from collections.abc import Mapping
from typing import Any

from dfo_spec_kit.identity import IdentityError

ROLES = {"origin": "provider", "destination": "recipient", "observationAbout": "place"}
ENGINE_ROLES = {value: key for key, value in ROLES.items()}
PARTIES = {"provider", "recipient"}
SHAPE_FIELDS = {
    "measured_property": "measure",
    "population_type": "population_type",
    "stat_type": "stat_type",
    "measurement_qualifier": "measurement_qualifier",
    "measurement_denominator": "measurement_denominator",
}


def invalid(message: str) -> IdentityError:
    return IdentityError("schema_violation", message)


def _object(value: object, keys: set[str] | None = None) -> dict:
    if not isinstance(value, dict) or (keys is not None and value.keys() - keys):
        raise invalid("Invalid definition object or unexpected member")
    return value


def _currency_role(value: dict, names: dict[str, str]) -> dict:
    result = value.copy()
    for field in ("currency", "national_currency"):
        if isinstance(role := result.get(field), dict):
            _object(role, {"role"})
            if not isinstance(role.get("role"), str):
                raise invalid("Invalid currency role")
            if role["role"] not in names:
                raise invalid("Unknown currency role")
            result[field] = {"role": names[role["role"]]}
    return result


def _public_binding(binding: dict) -> Any:
    match binding["state"]:
        case "absent":
            return {"absent": True}
        case "exact":
            return {"exact": binding["ref"]}
        case "set":
            return {"set": binding["refs"]}
        case "unbound":
            return None
    if "national_currency" in binding:
        return _currency_role({"national_currency": binding["national_currency"]}, ROLES)
    return binding["ref"]


def _binding(value: Any, *, facet: bool = False) -> dict:
    if value is None and not facet:
        return {"state": "unbound"}
    if isinstance(value, str) or value is None:
        return {"state": "value", "ref": value}
    obj = _object(value)
    if obj.keys() == {"set"}:
        return {"state": "set", "refs": obj["set"]}
    if not facet and obj.keys() == {"exact"}:
        return {"state": "exact", "ref": obj["exact"]}
    if not facet and obj.keys() == {"absent"} and obj["absent"] is True:
        return {"state": "absent"}
    if facet and obj.keys() == {"national_currency"}:
        return {"state": "value", **_currency_role(obj, ENGINE_ROLES)}
    raise invalid("Invalid binding")


def public_definition(projection: dict) -> dict:
    """Write the canonical public names, dropping empty optional collections."""
    shape = projection["shape"]
    if shape["kind"] == "stat_var":
        public_shape = {"variable": shape["id"]}
    else:
        public_shape = {name: shape[key] for key, name in SHAPE_FIELDS.items() if key in shape}
        if projection["slots"]:
            public_shape["slots"] = {
                slot["property"]: _public_binding(slot["binding"]) for slot in projection["slots"]
            }
    result: dict[str, Any] = {"identity_version": 2, "shape": public_shape}
    for key in ("family", "party_totals"):
        if key in projection:
            result[key] = projection[key]
    if projection["entities"]:
        roles = {ROLES.get(key, key): refs for key, refs in projection["entities"].items()}
        if len(roles) != len(projection["entities"]):
            raise invalid("Two roles have the same public name")
        result["roles"] = roles
    if projection.get("open_roles"):
        result["open_roles"] = sorted(ROLES.get(role, role) for role in projection["open_roles"])
    window = projection["requested_window"]
    names = {"start_year": "from", "end_year": "to"}
    result["window"] = {names.get(key, key): value for key, value in window.items()}
    for axis, binding in projection.get("facets", {}).items():
        if "request" in binding:
            result["unit"] = _currency_role(binding["request"], ROLES)
        else:
            name = "measurement_method" if axis == "measurementMethod" else axis
            result.setdefault("facets", {})[name] = _public_binding(binding)
    return result


def engine_definition(doc: Mapping[str, Any]) -> dict:
    """Expand a public definition for the existing validation and sorting rules."""
    _object(
        dict(doc),
        {
            "identity_version",
            "shape",
            "family",
            "roles",
            "open_roles",
            "party_totals",
            "window",
            "unit",
            "facets",
        },
    )
    shape = _object(doc.get("shape"), {*SHAPE_FIELDS.values(), "variable", "slots"})
    if "variable" in shape:
        _object(shape, {"variable"})
        internal = {"kind": "stat_var", "id": shape["variable"]}
    else:
        internal = {"kind": "statvar_schema"}
        internal.update({key: shape[name] for key, name in SHAPE_FIELDS.items() if name in shape})
    roles = _object(doc.get("roles", {}))
    if roles.keys() & ROLES.keys():
        raise invalid("Use public role names")
    opened = doc.get("open_roles", [])
    if not isinstance(opened, list) or not all(isinstance(role, str) and role for role in opened):
        raise invalid("Invalid open roles")
    window = _object(doc.get("window", {"kind": "all"}), {"kind", "from", "to", "include"})
    names = {"from": "start_year", "to": "end_year"}
    facets = _object(doc.get("facets", {}), {"measurement_method", "unit", "provenance"})
    result = {
        "identity_version": doc["identity_version"],
        "shape": internal,
        "slots": [
            {"property": key, "binding": _binding(value)}
            for key, value in _object(shape.get("slots", {})).items()
        ],
        "entities": {ENGINE_ROLES.get(key, key): refs for key, refs in roles.items()},
        "open_roles": [ENGINE_ROLES[role] for role in opened if role in PARTIES],
        "requested_window": {
            names.get(key, key): value
            for key, value in window.items()
            if value is not None or key not in names
        },
        "facets": {
            ("measurementMethod" if axis == "measurement_method" else axis): _binding(
                value, facet=True
            )
            for axis, value in facets.items()
        },
    }
    if "unit" in doc:
        if "unit" in facets:
            raise invalid("A conversion conflicts with a unit facet")
        result["facets"]["unit"] = {
            "state": "value",
            "request": _currency_role(_object(doc["unit"]), ENGINE_ROLES),
        }
    for key in ("family", "party_totals"):
        if key in doc:
            result[key] = doc[key]
    return result
