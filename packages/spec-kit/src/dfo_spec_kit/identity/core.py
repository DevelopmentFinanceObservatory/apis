"""The spec1 identity scheme: parse, validate, normalise, canonicalise, mint. Where this module and
the vectors (`vectors/identity/`) disagree, the vectors win until resolved upstream.

Stdlib and `rfc8785` only, so it stays usable standalone. Byte size and number spelling are checked
on the bytes path alone, since parsing loses them. Schema limits apply to the input as written,
before de-duplication. Walks over parsed values are iterative, since a caller's value can be deeper
than the recursion limit.
"""

from __future__ import annotations

import hashlib
import json
import math
import unicodedata
from collections.abc import Iterator
from typing import TypeGuard, TypeVar

import rfc8785

from dfo_spec_kit.currency import is_currency_code

IDENTITY_VERSION = "spec1"

_MAX_SAFE_INTEGER = 2**53 - 1

# Every limit raises `input_limit_exceeded`.
_MAX_DEFINITION_BYTES = 65_536
_MAX_NESTING_DEPTH = 5
_MAX_STRING_LENGTH = 1_024
_MAX_NUMBER_LENGTH = 16
_MAX_SLOTS = 64
_MAX_ENTITY_ROLES = 16
_MAX_VALUES_PER_ROLE = 1_024
_MAX_SET_MEMBERS = 1_024
_MAX_FACET_AXES = 3

_T = TypeVar("_T")

_TOP_LEVEL_KEYS = frozenset(
    {
        "identity_version",
        "shape",
        "slots",
        "entities",
        "open_roles",
        "facets",
        "requested_window",
    }
)
_SLOT_KEYS = frozenset({"property", "binding"})
_SLOT_BINDING_KEYS = frozenset({"state", "ref", "refs"})
_FACET_AXES = frozenset({"provenance", "measurementMethod", "unit"})
_FACET_BINDING_KEYS = frozenset(
    {"state", "ref", "refs", "request", "national_currency"}
)
# Data Commons omits a facet's `measurementMethod` or unit when it declares none, so `"ref": null`
# selects those. Every facet has a provenance, so a null one refuses.
_NULLABLE_REF_FACET_AXES = frozenset({"measurementMethod", "unit"})
_UNIT_REQUEST_KEYS = frozenset({"currency", "prices", "base_year"})
_PRICES_VALUES = frozenset({"current", "constant"})
_CURRENCY_ROLE_KEYS = frozenset({"role"})
# Whether the shape declares the role is the consumer's check.
_CURRENCY_ROLES = frozenset({"observationAbout", "origin", "destination"})
# The set is closed, and the `entities` keys are open.
_OPEN_ROLES = frozenset({"origin", "destination"})
_WINDOW_INCLUDE_MEMBERS = frozenset({"partial", "projected"})
_WINDOW_SIMPLE_KEYS = frozenset({"kind", "include"})
_WINDOW_RANGE_KEYS = frozenset({"kind", "start_year", "end_year", "include"})
_SHAPE_STATVAR_SCHEMA_KEYS = frozenset(
    {
        "kind",
        "population_type",
        "measured_property",
        "stat_type",
        "measurement_qualifier",
        "measurement_denominator",
    }
)
_SHAPE_STATVAR_SCHEMA_STRING_MEMBERS = (
    "population_type",
    "measured_property",
    "stat_type",
    "measurement_qualifier",
)
_SHAPE_STAT_VAR_KEYS = frozenset({"kind", "id"})
_SHAPE_DENOMINATOR_KEYS = frozenset({"ref", "unresolved"})
_DCID_FORBIDDEN_CATEGORIES = frozenset({"Cc", "Cf"})


class IdentityError(ValueError):
    """`category` is one of the frozen spellings of the vector suite. A changed meaning gets a new
    spelling.
    """

    def __init__(self, category: str, message: str) -> None:
        super().__init__(message)
        self.category = category


# Stage 1: strict I-JSON parse (bytes only)


def _object_pairs_hook(pairs: list[tuple[str, object]]) -> dict[str, object]:
    seen: set[str] = set()
    for key, _ in pairs:
        if key in seen:
            raise IdentityError("duplicate_keys", f"duplicate object key: {key!r}")
        seen.add(key)
    return dict(pairs)


def _parse_constant(token: str) -> float:
    """Python's `json` otherwise accepts NaN and Infinity silently."""
    raise IdentityError("non_finite_number", f"non-finite number literal: {token}")


def _parse_int(token: str) -> int:
    if len(token) > _MAX_NUMBER_LENGTH:
        raise IdentityError(
            "input_limit_exceeded",
            f"integer literal is {len(token)} characters, exceeding the "
            f"maximum of {_MAX_NUMBER_LENGTH}: {token}",
        )
    value = int(token)
    if abs(value) > _MAX_SAFE_INTEGER:
        raise IdentityError(
            "number_out_of_range",
            f"integer literal out of representable range: {token}",
        )
    return value


def _parse_float(token: str) -> float:
    """Rejects a literal that overflows to infinity, or is outside the I-JSON safe range."""
    if len(token) > _MAX_NUMBER_LENGTH:
        raise IdentityError(
            "input_limit_exceeded",
            f"number literal is {len(token)} characters, exceeding the "
            f"maximum of {_MAX_NUMBER_LENGTH}: {token}",
        )
    value = float(token)
    if not math.isfinite(value) or abs(value) > _MAX_SAFE_INTEGER:
        raise IdentityError(
            "number_out_of_range", f"number literal out of representable range: {token}"
        )
    return value


def _walk_strings(value: object) -> Iterator[str]:
    """Every string in `value`, object keys included."""
    stack: list[object] = [value]
    while stack:
        current = stack.pop()
        if isinstance(current, str):
            yield current
        elif isinstance(current, dict):
            for key, member in current.items():
                stack.append(key)
                stack.append(member)
        elif isinstance(current, list):
            stack.extend(current)


def _reject_lone_surrogates(value: object) -> None:
    """Walk every string in a parsed JSON value, including object keys, and
    reject any containing an unpaired UTF-16 surrogate code point.

    Python's json decoder joins a valid `\\uD800\\uDC00`-style escape pair into
    one astral character during parsing, so any surrogate code point
    surviving to this point is by construction unpaired -- a plain string
    walk is enough, no explicit pairing logic is needed here.
    """
    for string in _walk_strings(value):
        if any(0xD800 <= ord(ch) <= 0xDFFF for ch in string):
            raise IdentityError(
                "lone_surrogate", "string contains an unpaired UTF-16 surrogate"
            )


def _check_definition_size(data: bytes) -> None:
    if len(data) > _MAX_DEFINITION_BYTES:
        raise IdentityError(
            "input_limit_exceeded",
            f"definition is {len(data)} bytes, exceeding the maximum of {_MAX_DEFINITION_BYTES}",
        )


def _check_nesting_depth_bytes(data: bytes) -> None:
    """Pre-scan raw definition bytes for nesting depth before `json.loads`
    runs, so a maliciously deep document refuses with `input_limit_exceeded`
    instead of crashing `json.loads` itself: Python's json decoder recurses
    one call per nesting level and raises an uncaught `RecursionError` around
    1,000 levels deep, a depth a definition far under the 65,536-byte size
    cap can already reach. Bytes-path only, mirroring `_check_definition_size`
    -- runs on the raw bytes ahead of decode, for the same reason: it exists
    to guard `json.loads` itself, so it has to run before it.

    A single linear pass over the raw bytes, counting open containers via
    `{`/`[` and closes via `}`/`]`, with the root document at depth 1 --
    matching `_check_nesting_depth`'s counting convention, and short-
    circuiting the moment depth exceeds the maximum. String-aware: a bracket
    inside a JSON string does not open or close a container, so the scan
    tracks in-string state (toggled on an unescaped `"`) and backslash
    escapes as it goes. It runs directly on the raw bytes with no UTF-8
    decode needed first -- the ASCII bytes it looks for (`"`, `\\`, `{`, `}`,
    `[`, `]`) can never appear as part of a multi-byte UTF-8 sequence, since
    every continuation and lead byte for a non-ASCII code point is >= 0x80.

    Malformed input (mismatched brackets, an unterminated string) may pass
    through this scan uncaught -- it only bounds depth, not JSON validity;
    `json.loads` still refuses malformed input right after, as
    `malformed_json`.
    """
    quote, backslash = ord('"'), ord("\\")
    open_brackets = (ord("{"), ord("["))
    close_brackets = (ord("}"), ord("]"))

    depth = 0
    in_string = False
    escaped = False
    for byte in data:
        if in_string:
            if escaped:
                escaped = False
            elif byte == backslash:
                escaped = True
            elif byte == quote:
                in_string = False
            continue
        if byte == quote:
            in_string = True
        elif byte in open_brackets:
            depth += 1
            if depth > _MAX_NESTING_DEPTH:
                raise IdentityError(
                    "input_limit_exceeded",
                    f"nesting depth exceeds the maximum of {_MAX_NESTING_DEPTH}",
                )
        elif byte in close_brackets:
            depth -= 1


def _check_nesting_depth(value: object) -> None:
    """Iterative, as this is the only depth guard on the value path."""
    stack: list[tuple[object, int]] = [(value, 1)]
    while stack:
        current, depth = stack.pop()
        if depth > _MAX_NESTING_DEPTH:
            raise IdentityError(
                "input_limit_exceeded",
                f"nesting depth {depth} exceeds the maximum of {_MAX_NESTING_DEPTH}",
            )
        if isinstance(current, dict):
            members = current.values()
        elif isinstance(current, list):
            members = current
        else:
            continue
        for member in members:
            if isinstance(member, (dict, list)):
                stack.append((member, depth + 1))


def _check_string_lengths(value: object) -> None:
    """Counted in code points, before NFC normalisation."""
    for string in _walk_strings(value):
        if len(string) > _MAX_STRING_LENGTH:
            raise IdentityError(
                "input_limit_exceeded",
                f"string of {len(string)} code points exceeds the maximum of {_MAX_STRING_LENGTH}",
            )


def parse_identity_bytes(data: bytes) -> object:
    """Strict I-JSON parse only, without the version gate or schema validation.

    Depth is pre-scanned on the raw bytes, since `json.loads` recurses and raises `RecursionError`
    well under the size cap.
    """
    _check_definition_size(data)
    _check_nesting_depth_bytes(data)

    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise IdentityError(
            "malformed_json", f"input is not valid UTF-8: {exc}"
        ) from exc

    try:
        value = json.loads(
            text,
            object_pairs_hook=_object_pairs_hook,
            parse_constant=_parse_constant,
            parse_int=_parse_int,
            parse_float=_parse_float,
        )
    except json.JSONDecodeError as exc:
        raise IdentityError("malformed_json", f"invalid JSON syntax: {exc}") from exc

    _check_nesting_depth(value)
    _reject_lone_surrogates(value)
    _check_string_lengths(value)
    return value


# Stage 2 and 3: identity_version gate, schema validation, normalisation.
#
# The gate runs before any schema check, so an unsupported version is refused first. One builder
# (`_build`) validates and normalises, so `validate_identity_core` and `build_projection` cannot
# drift apart.


def _is_object(value: object) -> TypeGuard[dict[str, object]]:
    return isinstance(value, dict)


def _require_object(value: object, description: str) -> dict[str, object]:
    if not _is_object(value):
        raise IdentityError("schema_violation", f"{description} must be a JSON object")
    return value


def _is_number(value: object) -> TypeGuard[int | float]:
    # bool is a subclass of int.
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _require_type(value: object, expected_type: type[_T], description: str) -> _T:
    wrong_type = not isinstance(value, expected_type) or (
        isinstance(value, bool) and expected_type is not bool
    )
    if wrong_type:
        raise IdentityError(
            "schema_violation",
            f"{description} must be of type {expected_type.__name__}",
        )
    return value


def _require_member(obj: dict[str, object], key: str, expected_type: type[_T]) -> _T:
    if key not in obj:
        raise IdentityError("schema_violation", f"missing required member {key!r}")
    return _require_type(obj[key], expected_type, f"member {key!r}")


def _reject_unknown_members(
    obj: dict[str, object], allowed: frozenset[str], description: str
) -> None:
    extra = set(obj) - allowed
    if extra:
        raise IdentityError(
            "unknown_member",
            f"{description} carries unknown member(s): {sorted(extra)!r}",
        )


def _require_integral_number(value: object, description: str) -> int:
    if not _is_number(value):
        raise IdentityError(
            "schema_violation", f"{description} must be an integral JSON number"
        )
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise IdentityError(
                "schema_violation", f"{description} must be an integral JSON number"
            )
        value = int(value)
    # The value path skips the parse hooks, so the range is checked here too.
    if abs(value) > _MAX_SAFE_INTEGER:
        raise IdentityError(
            "number_out_of_range", f"{description} is out of representable range"
        )
    return value


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def _sorted_unique(refs: list[str]) -> list[str]:
    return sorted({_nfc(ref) for ref in refs})


def _check_identity_version_gate(value: object) -> None:
    """A missing or wrongly typed version is left to the required-member check."""
    if _is_object(value) and "identity_version" in value:
        version = value["identity_version"]
        if isinstance(version, str) and version != IDENTITY_VERSION:
            raise IdentityError(
                "unsupported_identity_version",
                f"unsupported identity_version: {version!r}",
            )


def _build_slot_binding(binding: object) -> dict:
    binding = _require_object(binding, "slot binding")
    _reject_unknown_members(binding, _SLOT_BINDING_KEYS, "slot binding")
    state = _require_member(binding, "state", str)

    if state == "value":
        if "refs" in binding:
            raise IdentityError(
                "invalid_binding_shape", "value-state slot binding cannot carry 'refs'"
            )
        ref = _require_member(binding, "ref", str)
        return {
            "state": "value",
            "ref": _check_dcid_grammar(ref, "slot binding value ref"),
        }

    if state == "set":
        if "ref" in binding:
            raise IdentityError(
                "invalid_binding_shape", "set-state slot binding cannot carry 'ref'"
            )
        refs = _require_member(binding, "refs", list)
        if len(refs) > _MAX_SET_MEMBERS:
            raise IdentityError(
                "input_limit_exceeded",
                f"slot set binding has {len(refs)} members, exceeding the "
                f"maximum of {_MAX_SET_MEMBERS}",
            )
        if not refs:
            raise IdentityError("empty_collection", "slot set binding has zero members")
        checked = []
        for ref in refs:
            _require_type(ref, str, "slot set ref")
            checked.append(_check_dcid_grammar(ref, "slot set ref"))
        normalized = sorted(set(checked))
        if len(normalized) == 1:
            # A one-member set means the same as a value, so it collapses before hashing.
            return {"state": "value", "ref": normalized[0]}
        return {"state": "set", "refs": normalized}

    if state == "exact":
        # The bound code alone, never its descendants, unlike `value`.
        if "refs" in binding:
            raise IdentityError(
                "invalid_binding_shape", "exact-state slot binding cannot carry 'refs'"
            )
        ref = _require_member(binding, "ref", str)
        return {
            "state": "exact",
            "ref": _check_dcid_grammar(ref, "slot binding exact ref"),
        }

    if state == "unbound":
        if "ref" in binding or "refs" in binding:
            raise IdentityError(
                "invalid_binding_shape",
                "unbound-state slot binding cannot carry 'ref' or 'refs'",
            )
        return {"state": "unbound"}

    raise IdentityError(
        "schema_violation", f"unrecognised slot binding state: {state!r}"
    )


def _build_slot(slot: object) -> dict:
    slot = _require_object(slot, "slot")
    _reject_unknown_members(slot, _SLOT_KEYS, "slot")
    prop = _require_member(slot, "property", str)
    binding = _require_member(slot, "binding", dict)
    return {
        "property": _nfc(prop),
        "binding": _build_slot_binding(binding),
    }


def _build_entities(entities: object) -> dict:
    entities = _require_object(entities, "entities")
    if len(entities) > _MAX_ENTITY_ROLES:
        raise IdentityError(
            "input_limit_exceeded",
            f"entities has {len(entities)} roles, exceeding the maximum of {_MAX_ENTITY_ROLES}",
        )
    result: dict[str, list[str]] = {}
    for role_key, dcids in entities.items():
        dcids = _require_type(dcids, list, f"entities[{role_key!r}]")
        # Counted before de-duplication: validation precedes normalisation.
        if len(dcids) > _MAX_VALUES_PER_ROLE:
            raise IdentityError(
                "input_limit_exceeded",
                f"entity role {role_key!r} has {len(dcids)} members, exceeding "
                f"the maximum of {_MAX_VALUES_PER_ROLE}",
            )
        if not dcids:
            raise IdentityError(
                "empty_collection", f"entity role {role_key!r} has zero members"
            )
        for dcid in dcids:
            _require_type(dcid, str, f"entities[{role_key!r}] member")
        # Two distinct raw keys can normalise to one. That refuses, never merges.
        normalized_key = _nfc(role_key)
        if normalized_key in result:
            raise IdentityError(
                "duplicate_keys",
                f"entity role key {role_key!r} collides with an existing role "
                f"after NFC normalisation: {normalized_key!r}",
            )
        # Entities never collapse to a value.
        result[normalized_key] = _sorted_unique(dcids)
    return result


def _build_open_roles(open_roles: object, entities: dict[str, list[str]]) -> list[str]:
    """A role cannot appear in both `open_roles` and `entities`."""
    open_roles = _require_type(open_roles, list, "open_roles")
    for role in open_roles:
        role = _require_type(role, str, "open_roles member")
        if role not in _OPEN_ROLES:
            raise IdentityError(
                "schema_violation",
                f"open_roles member must be one of {sorted(_OPEN_ROLES)!r}: {role!r}",
            )
        if role in entities:
            raise IdentityError(
                "schema_violation",
                f"role {role!r} is both open and bound in entities",
            )
    return sorted(set(open_roles))


def _build_currency(currency: object) -> str | dict:
    if isinstance(currency, str):
        if not is_currency_code(currency):
            raise IdentityError(
                "invalid_unit_request",
                f"currency must be upper-case ISO 4217: {currency!r}",
            )
        return _nfc(currency)
    if _is_object(currency):
        return _build_currency_role(currency, "unit request currency role")
    raise IdentityError(
        "schema_violation",
        f"member 'currency' must be a string or object, got {type(currency).__name__}",
    )


def _build_currency_role(value: dict, where: str) -> dict:
    _reject_unknown_members(value, _CURRENCY_ROLE_KEYS, where)
    role = _require_member(value, "role", str)
    if role not in _CURRENCY_ROLES:
        raise IdentityError(
            "schema_violation",
            f"currency role must be one of {sorted(_CURRENCY_ROLES)!r}: {role!r}",
        )
    return {"role": _nfc(role)}


def _build_unit_request(request: object) -> dict:
    request = _require_object(request, "unit request")
    _reject_unknown_members(request, _UNIT_REQUEST_KEYS, "unit request")
    if "currency" not in request:
        raise IdentityError("schema_violation", "missing required member 'currency'")
    currency = _build_currency(request["currency"])
    prices = _require_member(request, "prices", str)

    if prices not in _PRICES_VALUES:
        raise IdentityError(
            "schema_violation", f"invalid 'prices' enum value: {prices!r}"
        )

    has_base_year = "base_year" in request
    base_year = (
        _require_integral_number(request["base_year"], "unit request base_year")
        if has_base_year
        else None
    )
    if prices == "constant" and not has_base_year:
        raise IdentityError(
            "invalid_unit_request", "prices='constant' requires 'base_year'"
        )
    if prices == "current" and has_base_year:
        raise IdentityError(
            "invalid_unit_request", "'base_year' is only valid when prices='constant'"
        )

    result = {"currency": currency, "prices": prices}
    if has_base_year:
        result["base_year"] = base_year
    return result


def _build_facet_binding(axis: str, binding: object) -> dict:
    binding = _require_object(binding, f"{axis} facet binding")
    _reject_unknown_members(binding, _FACET_BINDING_KEYS, f"{axis} facet binding")
    state = _require_member(binding, "state", str)
    has_ref = "ref" in binding
    has_refs = "refs" in binding
    has_request = "request" in binding
    has_national_currency = "national_currency" in binding

    # These members are known to the union, so on another axis they are a wrong shape, not an
    # unknown member.
    for member, present in (
        ("request", has_request),
        ("national_currency", has_national_currency),
    ):
        if present and axis != "unit":
            raise IdentityError(
                "invalid_binding_shape",
                f"{member!r} is only valid on the unit axis (got {axis!r})",
            )

    if state == "value":
        if has_refs:
            raise IdentityError(
                "invalid_binding_shape", "value-state facet binding cannot carry 'refs'"
            )
        if has_ref + has_request + has_national_currency > 1:
            raise IdentityError(
                "invalid_binding_shape",
                "value-state facet binding carries more than one of 'ref', "
                "'request' and 'national_currency'",
            )
        if has_ref:
            if binding["ref"] is None and axis in _NULLABLE_REF_FACET_AXES:
                return {"state": "value", "ref": None}
            ref = _require_type(binding["ref"], str, f"{axis} facet ref")
            return {"state": "value", "ref": _nfc(ref)}
        if has_request:
            request = _require_type(binding["request"], dict, f"{axis} facet request")
            return {"state": "value", "request": _build_unit_request(request)}
        if has_national_currency:
            national_currency = _require_object(
                binding["national_currency"], f"{axis} facet national_currency"
            )
            return {
                "state": "value",
                "national_currency": _build_currency_role(
                    national_currency, f"{axis} facet national_currency"
                ),
            }
        raise IdentityError(
            "schema_violation",
            "value-state facet binding requires 'ref', 'request' or "
            "'national_currency'",
        )

    if state == "set":
        # A set cannot pair an entity with its national currency, so both forms are value-only.
        if has_request or has_national_currency:
            raise IdentityError(
                "invalid_binding_shape",
                "set-state facet binding cannot carry 'request' or 'national_currency'",
            )
        if has_ref:
            raise IdentityError(
                "invalid_binding_shape", "set-state facet binding cannot carry 'ref'"
            )
        refs = _require_member(binding, "refs", list)
        if len(refs) > _MAX_SET_MEMBERS:
            raise IdentityError(
                "input_limit_exceeded",
                f"{axis} facet set binding has {len(refs)} members, exceeding "
                f"the maximum of {_MAX_SET_MEMBERS}",
            )
        if not refs:
            raise IdentityError(
                "empty_collection", f"{axis} facet set binding has zero members"
            )
        for ref in refs:
            _require_type(ref, str, f"{axis} facet set ref")
        normalized = _sorted_unique(refs)
        if len(normalized) == 1:
            return {"state": "value", "ref": normalized[0]}
        return {"state": "set", "refs": normalized}

    # A facet has no hierarchical code to narrow, so `exact` falls through as unrecognised.
    raise IdentityError(
        "schema_violation", f"unrecognised facet binding state: {state!r}"
    )


def _build_facets(facets: object) -> dict:
    facets = _require_object(facets, "facets")
    # Validity is checked before the count, reversing the usual order: an over-limit object must
    # contain an unknown axis, so it refuses as `unknown_member`. No vector can pin this case
    # (`schemas/vectors/README.md`).
    for axis in facets:
        if axis not in _FACET_AXES:
            raise IdentityError("unknown_member", f"unknown facet axis: {axis!r}")
    # Unreachable while the vocabulary has three axes. Guards an added fourth.
    if len(facets) > _MAX_FACET_AXES:
        raise IdentityError(
            "input_limit_exceeded",
            f"facets has {len(facets)} axes, exceeding the maximum of {_MAX_FACET_AXES}",
        )
    result: dict[str, dict] = {}
    for axis, binding in facets.items():
        result[axis] = _build_facet_binding(axis, binding)
    return result


def _build_window_include(include: object) -> list[str]:
    include = _require_type(include, list, "requested_window.include")
    if len(include) > _MAX_SET_MEMBERS:
        raise IdentityError(
            "input_limit_exceeded",
            f"requested_window.include has {len(include)} members, exceeding "
            f"the maximum of {_MAX_SET_MEMBERS}",
        )
    for member in include:
        member = _require_type(member, str, "requested_window.include member")
        if member not in _WINDOW_INCLUDE_MEMBERS:
            raise IdentityError(
                "schema_violation",
                "requested_window.include member must be one of "
                f"{sorted(_WINDOW_INCLUDE_MEMBERS)!r}: {member!r}",
            )
    return sorted(set(include))


def _build_requested_window(window: object) -> dict:
    window = _require_object(window, "requested_window")
    result = _build_requested_window_core(window)
    include = _build_window_include(window["include"]) if "include" in window else []
    if include:
        result["include"] = include
    return result


def _build_requested_window_core(window: dict) -> dict:
    kind = _require_member(window, "kind", str)

    if kind in ("all", "latest"):
        _reject_unknown_members(window, _WINDOW_SIMPLE_KEYS, "requested_window")
        return {"kind": kind}

    if kind == "range":
        _reject_unknown_members(window, _WINDOW_RANGE_KEYS, "requested_window")
        has_start = "start_year" in window
        has_end = "end_year" in window
        if not has_start and not has_end:
            raise IdentityError(
                "schema_violation",
                "range requested_window requires at least one of start_year/end_year",
            )
        start = (
            _require_integral_number(window["start_year"], "start_year")
            if has_start
            else None
        )
        end = (
            _require_integral_number(window["end_year"], "end_year")
            if has_end
            else None
        )
        if start is not None and end is not None and start > end:
            raise IdentityError(
                "reversed_range", f"start_year {start} is greater than end_year {end}"
            )
        result: dict[str, object] = {"kind": "range"}
        if start is not None:
            result["start_year"] = start
        if end is not None:
            result["end_year"] = end
        return result

    raise IdentityError(
        "schema_violation", f"unrecognised requested_window kind: {kind!r}"
    )


def _check_dcid_grammar(value: str, description: str) -> str:
    """Refuses whitespace, control characters and ':', so a `dcid:` prefix is refused, not stripped."""
    normalized = _nfc(value)
    if not normalized:
        raise IdentityError("schema_violation", f"{description} must not be empty")
    if len(normalized) > _MAX_STRING_LENGTH:
        raise IdentityError(
            "schema_violation",
            f"{description} exceeds the maximum length of {_MAX_STRING_LENGTH}",
        )
    for ch in normalized:
        if (
            ch == ":"
            or ch.isspace()
            or unicodedata.category(ch) in _DCID_FORBIDDEN_CATEGORIES
        ):
            raise IdentityError(
                "schema_violation", f"{description} is not a valid dcid: {value!r}"
            )
    return normalized


def _build_shape_denominator(denominator: object) -> dict:
    denominator = _require_object(denominator, "shape.measurement_denominator")
    _reject_unknown_members(
        denominator, _SHAPE_DENOMINATOR_KEYS, "shape.measurement_denominator"
    )
    has_ref = "ref" in denominator
    has_unresolved = "unresolved" in denominator

    if has_ref and has_unresolved:
        raise IdentityError(
            "invalid_binding_shape",
            "shape.measurement_denominator cannot carry both 'ref' and 'unresolved'",
        )
    if has_ref:
        ref = _require_member(denominator, "ref", str)
        return {"ref": _check_dcid_grammar(ref, "shape.measurement_denominator.ref")}
    if has_unresolved:
        unresolved = _require_member(denominator, "unresolved", bool)
        if unresolved is not True:
            raise IdentityError(
                "schema_violation",
                "shape.measurement_denominator.unresolved must be the literal true",
            )
        return {"unresolved": True}
    raise IdentityError(
        "schema_violation",
        "shape.measurement_denominator requires exactly one of 'ref' or 'unresolved'",
    )


def _build_shape_statvar_schema(shape: dict[str, object]) -> dict:
    _reject_unknown_members(shape, _SHAPE_STATVAR_SCHEMA_KEYS, "shape")
    result: dict[str, object] = {"kind": "statvar_schema"}
    for member in _SHAPE_STATVAR_SCHEMA_STRING_MEMBERS:
        if member in shape:
            dcid = _require_type(shape[member], str, f"shape.{member}")
            result[member] = _check_dcid_grammar(dcid, f"shape.{member}")
    if "measurement_denominator" in shape:
        denominator = _require_type(
            shape["measurement_denominator"], dict, "shape.measurement_denominator"
        )
        result["measurement_denominator"] = _build_shape_denominator(denominator)
    if len(result) == 1:
        # An arm describing nothing must not mint.
        raise IdentityError(
            "schema_violation",
            "shape with kind='statvar_schema' requires at least one schema member",
        )
    return result


def _build_shape_stat_var(shape: dict[str, object]) -> dict:
    _reject_unknown_members(shape, _SHAPE_STAT_VAR_KEYS, "shape")
    dcid = _require_member(shape, "id", str)
    return {"kind": "stat_var", "id": _check_dcid_grammar(dcid, "shape.id")}


def _build_shape(value: object) -> dict:
    shape = _require_object(value, "shape")
    kind = _require_member(shape, "kind", str)
    if kind == "statvar_schema":
        return _build_shape_statvar_schema(shape)
    if kind == "stat_var":
        return _build_shape_stat_var(shape)
    raise IdentityError("schema_violation", f"unrecognised shape kind: {kind!r}")


def _build(value: object) -> dict:
    # Same order as the bytes path. Depth runs first, since a value entering here has no bound on
    # it.
    _check_nesting_depth(value)
    _reject_lone_surrogates(value)
    _check_string_lengths(value)
    _check_identity_version_gate(value)
    value = _require_object(value, "identity core")
    _reject_unknown_members(value, _TOP_LEVEL_KEYS, "identity core")
    _require_member(value, "identity_version", str)
    raw_shape = _require_member(value, "shape", dict)
    raw_slots = _require_member(value, "slots", list)
    if len(raw_slots) > _MAX_SLOTS:
        raise IdentityError(
            "input_limit_exceeded",
            f"slots array has {len(raw_slots)} entries, exceeding the maximum of {_MAX_SLOTS}",
        )
    raw_entities = _require_member(value, "entities", dict)
    raw_window = _require_member(value, "requested_window", dict)
    if "facets" in value:
        _require_type(value["facets"], dict, "facets")

    shape = _build_shape(raw_shape)
    if shape["kind"] == "stat_var" and raw_slots:
        raise IdentityError(
            "schema_violation",
            "a pinned shape (kind='stat_var') requires an empty slots array",
        )

    slots = [_build_slot(slot) for slot in raw_slots]
    # The sort by property is not total over duplicates, so duplicates refuse, or input order would
    # change the id.
    seen_properties: set[str] = set()
    for slot in slots:
        prop = slot["property"]
        if prop in seen_properties:
            raise IdentityError(
                "schema_violation",
                f"slot property {prop!r} is named by more than one slot",
            )
        seen_properties.add(prop)
    slots.sort(key=lambda slot: slot["property"])

    entities = _build_entities(raw_entities)
    projection = {
        "identity_version": IDENTITY_VERSION,
        "shape": shape,
        "slots": slots,
        "entities": entities,
        "requested_window": _build_requested_window(raw_window),
    }

    if "open_roles" in value:
        open_roles = _build_open_roles(value["open_roles"], entities)
        if open_roles and shape["kind"] == "stat_var":
            # A pinned indicator fixes its roles, so an open role would spell one request two ways.
            raise IdentityError(
                "schema_violation",
                "a pinned shape (kind='stat_var') cannot carry open_roles",
            )
        # An empty list and an omitted member give identical bytes.
        if open_roles:
            projection["open_roles"] = open_roles

    if "facets" in value:
        facets = _build_facets(value["facets"])
        # `facets: {}` and an omitted member give identical bytes.
        if facets:
            projection["facets"] = facets

    return projection


def validate_identity_core(value: object) -> None:
    """Raises `IdentityError` on any violation."""
    _build(value)


def build_projection(value: object) -> dict:
    """Validate `value` and return its normalised projection."""
    return _build(value)


# Stage 4 and 5: JCS serialisation and `spec_id` minting.


def canonicalize(projection: dict) -> bytes:
    return rfc8785.dumps(projection)


def mint_spec_id(canonical: bytes) -> str:
    digest = hashlib.sha256(canonical).hexdigest()
    return f"spec_{digest[:32]}"


def spec_id_from_bytes(data: bytes) -> str:
    value = parse_identity_bytes(data)
    return spec_id_from_value(value)


def spec_id_from_value(value: object) -> str:
    projection = build_projection(value)
    canonical = canonicalize(projection)
    return mint_spec_id(canonical)
