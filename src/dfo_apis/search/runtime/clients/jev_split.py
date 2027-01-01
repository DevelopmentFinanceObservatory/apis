"""Split a Jev request too large to send whole.

Jev judges each question from the state and that question alone, so chunks sharing the state ask the
same questions.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping

from typesafe_sdk import JSONContent

# Observed tokens per JSON character run 0.235 to 0.378; 0.3 errs towards more chunks.
TOKENS_PER_CHAR = 0.3
SPLIT_BUDGET = 24_000
JEV_REQUEST_TOKENS = 65_536
"""Jev's per-request input maximum, which a metered call reserves. The client never sends the
long-context header that raises it.
"""


def estimate_tokens(obj: object) -> int:
    return math.ceil(len(json.dumps(obj)) * TOKENS_PER_CHAR)


class RequestTooLarge(ValueError):
    """A state, or a state with one question, over the request budget."""


def split_questions[Q](
    state: JSONContent, questions: Mapping[str, Q], *, budget: int = SPLIT_BUDGET
) -> list[dict[str, Q]]:
    """`questions` in the fewest chunks within `budget`, balanced in size and in original order.

    Raises:
        RequestTooLarge: the state, or the state with one question, exceeds `budget`.
    """
    base = estimate_tokens({"state": state, "questions": {}})
    sizes = {qid: estimate_tokens({qid: q}) for qid, q in questions.items()}
    total = sum(sizes.values())
    if base + total <= budget:
        return [dict(questions)]
    room = budget - base
    if room <= 0 or max(sizes.values()) > room:
        raise RequestTooLarge(
            f"a Jev state of {base} estimated tokens or one of its questions exceeds the "
            f"{budget}-token request budget"
        )
    largest_first = sorted(sizes, key=sizes.__getitem__, reverse=True)
    k = math.ceil(total / room)
    while True:
        bins: list[list[str]] = [[] for _ in range(k)]
        load = [0] * k
        for qid in largest_first:
            i = load.index(min(load))
            bins[i].append(qid)
            load[i] += sizes[qid]
        if max(load) <= room:
            break
        k += 1
    order = {qid: n for n, qid in enumerate(questions)}
    return [{qid: questions[qid] for qid in sorted(b, key=order.__getitem__)} for b in bins]
