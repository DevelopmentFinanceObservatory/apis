"""``disposition``: the kind of answer, its status, and a catalogue or declined scope.

Reads the root ``kind``. For a resolution it reads the root ``status`` (``mixed`` when
parts differ), or with ``expect.parts`` the part count and each ``parts[].status``. For a
catalogue or declined answer it reads ``scope.place.ref`` when the case sets
``scope_place``, where null asserts the answer names no place.

A body with no ``kind`` that includes a string ``code`` and an integer ``status`` is an RFC
9457 problem document (``dfo_data_tools.platform.wire.problem.ProblemDetails``), the answer a door gives when it
refuses the request. Its kind is ``problem`` and its ``code`` is compared with the case's
``problem.code``. The problem document is the platform's contract, outside the Search
response schema, so its ``code`` is read without a schema lookup.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any
from urllib.parse import parse_qs, urlsplit

from search.eval.cases import Case
from search.eval.checks import answer_view
from search.eval.checks.base import (
    PASS,
    Result,
    ScoreContext,
    answer_kind,
    expected_parts,
    fail,
    problem_code,
    register,
    response_parts,
    unverifiable,
)


def _resolution(case: Case, response: Mapping[str, Any], ctx: ScoreContext) -> Result:
    expect = case.expect
    if expect.parts is not None:
        got = len(response_parts(response, ctx))
        if got != len(expect.parts):
            return fail(f"parts: got {got}, expected {len(expect.parts)}")
    for e in expected_parts(case, response, ctx):
        if e.block is None:
            return fail(f"{e.missed}, expected one of {list(e.expectation.accepted_statuses)}")
    return PASS


@register("disposition")
def disposition(case: Case, response: Mapping[str, Any], ctx: ScoreContext) -> Result:
    """The answer is an accepted kind, with an accepted status or scope place."""
    expect = case.expect
    code = problem_code(response)
    kind = answer_kind(response, ctx)
    if kind not in expect.kinds:
        detail = f" {code!r}" if code is not None else ""
        return fail(f"kind: got {kind!r}{detail}, expected one of {sorted(expect.kinds)}")
    if kind == "resolution":
        return _resolution(case, response, ctx)
    if expect.problem is not None and kind == "problem":
        if code != expect.problem.code:
            return fail(f"problem code: got {code!r}, expected {expect.problem.code!r}")
        return PASS
    if "scope_place" in expect.model_fields_set:
        if ctx.api_version == 2:
            if kind != "catalogue":
                return unverifiable("scope place is not stated by the public refusal")
            refusal = response.get("refusal")
            steps = refusal.get("next") if isinstance(refusal, Mapping) else None
            if not isinstance(steps, list) or len(steps) != 1 or not isinstance(steps[0], Mapping):
                return unverifiable("catalogue scope read is missing or ambiguous")
            step = steps[0]
            href = step.get("href")
            if step.get("method") != "GET" or not isinstance(href, str):
                return unverifiable("catalogue scope read is invalid")
            try:
                url = urlsplit(href)
                query = parse_qs(url.query, keep_blank_values=True, strict_parsing=True)
            except ValueError:
                return unverifiable("catalogue scope read is invalid")
            if url.scheme or url.netloc or url.fragment:
                return unverifiable("catalogue scope read is invalid")
            if url.path == "/v2/graph/node" and query == {"kind": ["source"]}:
                place = None
            elif (
                url.path == "/v2/graph/node/members"
                and set(query) == {"id", "relation"}
                and query["relation"] == ["variable"]
                and len(query["id"]) == 1
                and query["id"][0]
            ):
                place = query["id"][0]
            else:
                return unverifiable("catalogue scope read is invalid")
        else:
            place = answer_view.scope_place_ref(response, ctx)
        if place != expect.scope_place:
            return fail(f"scope place: got {place!r}, expected {expect.scope_place!r}")
    return PASS
