"""Warnings on successful responses. Kept apart from `problem`, so a change here does not move
`PLATFORM_CAPABILITY_VERSION`.
"""

from __future__ import annotations

from typing import Literal

WarningSeverity = Literal["info", "warn", "degraded"]
"""Every surface's warning model constrains `severity` to this."""
