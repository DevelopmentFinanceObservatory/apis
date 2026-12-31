"""The raw Search answer, read by member name.

Every function reads one dotted path under ``node``, where ``at`` is ``node``'s schema path.
It keeps the three outcomes of ``base.read_path``: the value, ``None`` when the body omits
the member or a parent, and ``Unverifiable`` when the response schema declares no such path.
"""

from __future__ import annotations

from typing import Any

from search.eval.checks.base import ScoreContext, read_path


def asked(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """``asked`` under ``node``."""
    return read_path(node, "asked", ctx, at=at)


def assumptions(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """``assumptions`` under ``node``."""
    return read_path(node, "assumptions", ctx, at=at)


def code(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """``code`` under ``node``."""
    return read_path(node, "code", ctx, at=at)


def departures(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """``departures`` under ``node``."""
    return read_path(node, "departures", ctx, at=at)


def params(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """``params`` under ``node``."""
    return read_path(node, "params", ctx, at=at)


def names(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """The native names under ``node``."""
    return read_path(node, "names", ctx, at=at)


def refusal_code(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """The native refusal code under ``node``."""
    return read_path(node, "refusal.code", ctx, at=at)


def warnings(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    """``warnings`` under ``node``."""
    return read_path(node, "warnings", ctx, at=at)
