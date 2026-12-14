"""RFC 8785 (JCS) text of recorded JSON, shared by the client-contract
validator and recorder."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from decimal import Decimal
from typing import Any


def same_request(sent: Mapping[str, Any], earlier: Mapping[str, Any]) -> bool:
    """Whether two recorded requests are the same request a client sends
    again: the same JSON text under RFC 8785 (JCS), so a body holding `1`
    differs from one holding `true`, which Python equality equates."""
    return jcs_text(sent) == jcs_text(earlier)


def jcs_text(value: Any) -> str:
    """The RFC 8785 (JCS) text of a JSON value: object members sorted by the
    UTF-16 code units of their names, no whitespace, and each number as
    ECMAScript writes it. A value that is no JSON value raises ValueError."""
    match value:
        case None:
            return "null"
        case bool():
            return "true" if value else "false"
        case int():
            return str(value)
        case float():
            return _jcs_number(value)
        case str():
            return json.dumps(value, ensure_ascii=False)
        case list():
            return "[" + ",".join(map(jcs_text, value)) + "]"
        case dict():
            names = sorted(value, key=lambda name: name.encode("utf-16-be"))
            return (
                "{"
                + ",".join(
                    f"{jcs_text(name)}:{jcs_text(value[name])}" for name in names
                )
                + "}"
            )
    raise ValueError(f"not a JSON value: {value!r}")


def _jcs_number(number: float) -> str:
    """A finite float as ECMAScript's Number::toString writes it, from the
    shortest digits that round-trip, which Python's repr also gives."""
    if not math.isfinite(number):
        raise ValueError(f"JCS has no form for {number!r}")
    if number == 0:
        return "0"
    sign = "-" if number < 0 else ""
    _, digit_tuple, exponent = Decimal(repr(abs(number))).normalize().as_tuple()
    digits = "".join(map(str, digit_tuple))
    point = len(digits) + int(exponent)
    if len(digits) <= point <= 21:
        return sign + digits + "0" * (point - len(digits))
    if 0 < point <= 21:
        return sign + digits[:point] + "." + digits[point:]
    if -6 < point <= 0:
        return sign + "0." + "0" * -point + digits
    mantissa = digits[0] + ("." + digits[1:] if len(digits) > 1 else "")
    shown = point - 1
    return f"{sign}{mantissa}e{'+' if shown > 0 else '-'}{abs(shown)}"
