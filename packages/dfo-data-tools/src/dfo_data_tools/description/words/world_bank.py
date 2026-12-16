"""The definition a World Development Indicators `StatVar`'s graph description gives.

The WDI import stores the World Bank note in `description` and appends the publisher's
code. Strip suffixes such as `"... (WorldBank Series Code: NY.GDP.MKTP.CD)"` and
`"... (WorldBank Series Code: CC.EST, Source: Detailed documentation of the WGI (...))"`.
WDI statistical variables use the `worldBank/` namespace. World Bank IDS variables sit
outside it. Their descriptions give abbreviated titles ("Debt buyback (current US$)")
without a definition.
"""

from __future__ import annotations

import re
from typing import Final

WORLD_BANK_NAMESPACE: Final = "worldBank/"
"""The dcid prefix of every World Development Indicators StatVar."""

_SERIES_CODE: Final = re.compile(r"\s*\(WorldBank Series Code: [^()]*(?:\([^()]*\)[^()]*)*\)\s*$")
"""The parenthesised series code that ends a WDI description, holding at most one level of
nested parentheses, as a source note's can."""


def world_bank_definition(stat_var: str, description: str | None) -> str | None:
    """The definition `description`, a `StatVar`'s graph `description`, gives `stat_var`.

    Returns:
        For a `StatVar` in the `worldBank/` namespace, trim the publisher's code suffix
        and any surrounding whitespace. Return `None` for an empty result, a variable
        outside that namespace, or a missing description.
    """
    if description is None or not stat_var.startswith(WORLD_BANK_NAMESPACE):
        return None
    return _SERIES_CODE.sub("", description).strip() or None
