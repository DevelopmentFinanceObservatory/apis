"""The names `/v2` gives scope axes: Search's `provider` axis is `flow_scope` here, because
`provider` is a role of a dataset.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from dfo_apis.search.models.spec.scope import SCOPE_OPTION_ID_PATTERN

_ENGINE, _PUBLIC = "provider", "flow_scope"

PUBLIC_OPTION_ID_PATTERN = SCOPE_OPTION_ID_PATTERN.replace(f"|{_ENGINE}|", f"|{_PUBLIC}|")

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
    return {
        name: public_option(value) if name in members and isinstance(value, str) else value
        for name, value in params.items()
    }


def public_cause(cause: str) -> str:
    return _CAUSE_AXIS.sub(rf"\1{_PUBLIC}", cause)
