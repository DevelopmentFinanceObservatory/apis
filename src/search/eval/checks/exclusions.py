"""``exclusions``: the sources a part leaves out and the organisation warnings it includes.

Reads ``parts[].asked.excluded_datasets``, ``parts[].restatement.sources[].{ref,polarity}``
and ``parts[].warnings[].{code,params}``. The part leaves out each dataset its
``excluded_datasets`` records and the reference of each excluding source mention, and the
set must equal ``sources``. An organisation warning is a ``query_qualifier_dropped``
warning whose ``params`` name ``organisations``; the part's, by ``organisations``,
``roles`` and ``evidence``, must equal ``organisation_warnings`` in order, ``[]`` asserting
none. ``not_applied`` lists the phrases the part's ``measure_not_applied`` departures
quote (``parts[].departures[].{code,asked}``), in order.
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
    """The references the part leaves out."""
    if ctx.api_version == 2:
        names = answer_view.names(part.body, ctx, at=PartView.path) or []
        return {
            name["node"]
            for name in names
            if isinstance(name, Mapping)
            and name.get("kind") == "source"
            and name.get("origin") == "excluded"
            and isinstance(name.get("node"), str)
        }
    asked = answer_view.asked(part.body, ctx, at=PartView.path) or {}
    datasets = set(answer_view.excluded_datasets(asked, ctx, at=f"{PartView.path}.asked") or [])
    restatement = answer_view.restatement(part.body, ctx, at=PartView.path) or {}
    at = f"{PartView.path}.restatement.sources[]"
    mentions = answer_view.sources(restatement, ctx, at=f"{PartView.path}.restatement") or []
    return datasets | {
        ref
        for mention in mentions
        if answer_view.polarity(mention, ctx, at=at) == "exclude"
        and (ref := answer_view.ref(mention, ctx, at=at)) is not None
    }


def _organisation_warnings(part: PartView, ctx: ScoreContext) -> list[dict[str, Any]]:
    """The params of the part's warnings that name an excluded organisation as a party."""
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
    """The phrases the part's `measure_not_applied` departures quote, in order."""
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
    """The part leaves out exactly the expected sources and includes exactly the expected
    organisation warnings."""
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
