"""The definition a World Development Indicators `StatVar`'s graph description gives.

The WDI import writes each observation group's World Bank note into its `StatVar`'s `description` and
appends the observation group code in parentheses, sometimes with the note's source after it:
"... (WorldBank Series Code: NY.GDP.MKTP.CD)", "... (WorldBank Observation group Code: CC.EST, Source:
Detailed documentation of the WGI (...))". The code is no part of the definition, so it is
cut. WDI statistical variables sit in the `worldBank/` namespace. World Bank IDS statistical variables sit outside it,
and their descriptions are abbreviated observation group titles ("Debt buyback (current US$)"), so they
do not give any definition.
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
        For a `StatVar` in the `worldBank/` namespace, `description` without the observation group code
        that ends it, stripped; `None` when nothing is left, as when the description holds
        only the code. `None` for any other `StatVar` and for no description.
    """
    if description is None or not stat_var.startswith(WORLD_BANK_NAMESPACE):
        return None
    return _SERIES_CODE.sub("", description).strip() or None
