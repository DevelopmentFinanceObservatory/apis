"""Source licences that restrict redistribution."""

from __future__ import annotations

import functools
import json
from collections.abc import Mapping
from pathlib import Path
from typing import cast

_LICENCE_RESTRICTIONS = Path(__file__).with_name("licence_restrictions.json")


@functools.cache
def restricted_sources() -> Mapping[str, str]:
    """The licence deny-list: each source ref whose licence does not allow redistribution, with
    the reason."""
    return cast(Mapping[str, str], json.loads(_LICENCE_RESTRICTIONS.read_text(encoding="utf-8")))
