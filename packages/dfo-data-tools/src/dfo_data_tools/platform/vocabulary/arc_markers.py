"""The marker a graph read puts in place of an arc target the graph cannot resolve."""

from __future__ import annotations

from typing import Final

UNRESOLVED_NODE: Final[str] = "\x00unresolved-node"
"""Stands for an arc with neither `dcid` nor `value`. The leading NUL keeps it apart from real
values.
"""
