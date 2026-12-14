"""The marker a graph read puts in place of an arc target the graph cannot resolve."""

from __future__ import annotations

from typing import Final

UNRESOLVED_NODE: Final[str] = "\x00unresolved-node"
"""Marker for an arc entry with neither `dcid` nor `value`. The leading NUL distinguishes it from
real DCIDs and literal arc values.
"""
