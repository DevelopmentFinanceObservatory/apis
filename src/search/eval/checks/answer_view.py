"""Read the raw Search answer by member name. An undeclared path raises `Unverifiable`."""

from __future__ import annotations

from typing import Any

from search.eval.checks.base import ScoreContext, read_path


def asked(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    return read_path(node, "asked", ctx, at=at)


def assumptions(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    return read_path(node, "assumptions", ctx, at=at)


def code(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    return read_path(node, "code", ctx, at=at)


def departures(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    return read_path(node, "departures", ctx, at=at)


def params(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    return read_path(node, "params", ctx, at=at)


def names(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    return read_path(node, "names", ctx, at=at)


def refusal_code(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    return read_path(node, "refusal.code", ctx, at=at)


def warnings(node: Any, ctx: ScoreContext, *, at: str = "") -> Any:
    return read_path(node, "warnings", ctx, at=at)
