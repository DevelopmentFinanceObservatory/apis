"""The format of a stored answer follows the member paths in its body."""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from dfo_apis.datasets.analysis.runner import computing

_GOLDEN = Path(__file__).with_name("root_plan_golden.json")

# The fingerprint of the member paths in the golden's stored answer bodies, for the format
# named beside it. Re-pin both together when a body gains or loses a member. It covers the
# verbs and summary shapes the golden records; a member only another verb states leaves it
# unchanged.
_PINNED_FORMAT = "analysis_answer/16"
_PINNED_FINGERPRINT = "fea412005339852a"


def _member_paths(node: object, prefix: str = "") -> Iterator[str]:
    """The path of every JSON member in `node`: names joined by `/`, a list's entries as `[]`."""
    if isinstance(node, Mapping):
        for name, member in node.items():
            path = f"{prefix}/{name}"
            yield path
            yield from _member_paths(member, path)
    elif isinstance(node, list):
        for entry in node:
            yield from _member_paths(entry, f"{prefix}/[]")


def body_fingerprint(golden: Mapping[str, Any]) -> str:
    """A hash of the sorted member paths of each of the golden's analysis answer bodies (a 200
    body stating a `summary`), keyed by its case, names only, so a changed value leaves it alone
    and a member one case drops changes it while another case still states that member."""
    paths = {
        f"{name}:{path}"
        for name, case in golden.items()
        if isinstance(case["body"], dict) and "summary" in case["body"]
        for path in _member_paths(case["body"])
    }
    return hashlib.sha256("\n".join(sorted(paths)).encode()).hexdigest()[:16]


def test_the_answer_format_is_bumped_when_the_members_of_an_answer_body_change() -> None:
    fingerprint = body_fingerprint(json.loads(_GOLDEN.read_text()))

    assert (computing.ANSWER_FORMAT, fingerprint) == (_PINNED_FORMAT, _PINNED_FINGERPRINT), (
        "The members of a stored answer body in root_plan_golden.json changed, or the format "
        "was bumped alone. Raise `analysis.ANSWER_FORMAT` (and its comment) when the body's "
        f"members change, then set _PINNED_FORMAT to it and _PINNED_FINGERPRINT to {fingerprint!r}."
    )


def test_a_member_one_case_drops_changes_the_fingerprint_while_another_case_states_it() -> None:
    golden = json.loads(_GOLDEN.read_text())
    stating = [
        name
        for name, case in golden.items()
        if isinstance(case["body"], dict)
        and "series_points" in json.dumps(case["body"].get("summary", {}))
    ]
    assert len(stating) >= 2
    dropped = copy.deepcopy(golden)
    _drop_member(dropped[stating[0]]["body"], "series_points")

    assert body_fingerprint(dropped) != body_fingerprint(golden)


def _drop_member(node: object, name: str) -> None:
    if isinstance(node, dict):
        node.pop(name, None)
        for member in node.values():
            _drop_member(member, name)
    elif isinstance(node, list):
        for entry in node:
            _drop_member(entry, name)
