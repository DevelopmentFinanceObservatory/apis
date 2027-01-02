"""`exclusions`: the sources a part leaves out, its organisation warnings and the phrases its
`measure_not_applied` departures quote.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from search.eval.cases import StatusExpect
from search.eval.checks import answer_view
from search.eval.checks.base import (
    NA,
    PASS,
    PartView,
    Result,
    ScoreContext,
    fail,
    register_part,
    unconfirmed,
    unverifiable,
)

_PARAMS = ("organisations", "roles", "evidence")


def _left_out(part: PartView, ctx: ScoreContext) -> set[str]:
    names = answer_view.names(part.body, ctx, at=PartView.path) or []
    return {
        name["node"]
        for name in names
        if isinstance(name, Mapping)
        and name.get("kind") == "source"
        and name.get("origin") == "excluded"
        and isinstance(name.get("node"), str)
    }


def _organisation_warnings(part: PartView, ctx: ScoreContext) -> list[dict[str, Any]]:
    at = f"{PartView.path}.warnings[]"
    found: list[dict[str, Any]] = []
    for warning in answer_view.warnings(part.body, ctx, at=PartView.path) or []:
        params = answer_view.params(warning, ctx, at=at)
        if (
            answer_view.code(warning, ctx, at=at) == "query_qualifier_dropped"
            and isinstance(params, Mapping)
            and "organisations" in params
        ):
            found.append({key: params.get(key) for key in _PARAMS})
    return found


def _not_applied(part: PartView, ctx: ScoreContext) -> list[Any]:
    at = f"{PartView.path}.departures[]"
    return [
        answer_view.asked(departure, ctx, at=at)
        for departure in answer_view.departures(part.body, ctx, at=PartView.path) or []
        if answer_view.code(departure, ctx, at=at) == "measure_not_applied"
    ]


@register_part("exclusions")
def exclusions(
    block: StatusExpect, part: PartView, response: Mapping[str, Any], ctx: ScoreContext
) -> Result:
    expected = block.exclusions
    if expected is None:
        return NA
    problems: list[str] = []
    if expected.sources is not None:
        if unconfirmed(expected.sources):
            return unverifiable("excluded sources are unconfirmed")
        got = _left_out(part, ctx)
        want = set(map(str, expected.sources))
        if got != want:
            problems.append(f"sources left out: got {sorted(got)}, expected {sorted(want)}")
    if expected.organisation_warnings is not None:
        got_warnings = _organisation_warnings(part, ctx)
        want_warnings = [w.model_dump() for w in expected.organisation_warnings]
        if got_warnings != want_warnings:
            problems.append(f"organisation warnings: got {got_warnings}, expected {want_warnings}")
    if expected.not_applied is not None:
        got_phrases = _not_applied(part, ctx)
        if got_phrases != list(expected.not_applied):
            problems.append(f"not applied: got {got_phrases}, expected {expected.not_applied}")
    return PASS if not problems else fail("; ".join(problems))
