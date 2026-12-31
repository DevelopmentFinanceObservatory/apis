"""The names `/v2` gives scope axes and their options.

Search's `provider` axis, whose options say which of a donor's streams of aid count, is
`flow_scope` here, because a dataset's donor is its `provider` role. Every other name is the same.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from dfo_apis.search.models.spec.scope import SCOPE_OPTION_ID_PATTERN

_ENGINE, _PUBLIC = "provider", "flow_scope"

PUBLIC_OPTION_ID_PATTERN = SCOPE_OPTION_ID_PATTERN.replace(f"|{_ENGINE}|", f"|{_PUBLIC}|")
"""The grammar of an option id on `/v2`."""


_CAUSE_AXIS = re.compile(rf"\b(both_on_|whole_moves_|blocks_every_){_ENGINE}(?=_option:|$)")


def public_axis(axis: str) -> str:
    return _PUBLIC if axis == _ENGINE else axis


def engine_axis(axis: str) -> str:
    return _ENGINE if axis == _PUBLIC else axis


def public_option(option_id: str) -> str:
    axis, colon, value = option_id.partition(":")
    return f"{public_axis(axis)}{colon}{value}"


def engine_option(option_id: str) -> str:
    axis, colon, value = option_id.partition(":")
    return f"{engine_axis(axis)}{colon}{value}"


def public_params(params: Mapping[str, Any], *members: str) -> dict[str, Any]:
    """`params` with the axis or option id each of `members` holds under its public name."""
    return {
        name: public_option(value) if name in members and isinstance(value, str) else value
        for name, value in params.items()
    }


def public_cause(cause: str) -> str:
    """The cause of a refused option or whole, with the axis it names under its public name."""
    return _CAUSE_AXIS.sub(rf"\1{_PUBLIC}", cause)
