"""The members a warning names, and the shared sentence for a newer year some of them lack."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from dfo_data_tools.platform.vocabulary.roles import UNNAMED, unnamed_text

NAMED = 5
"""The most members a sentence names."""

MAX_NAMED_MEMBERS = 20
"""`count` counts every one."""


def listed(names: Sequence[str], *, total: int | None = None) -> str:
    first = names[:NAMED]
    shown = [name for name in first if name != UNNAMED]
    if unnamed := len(first) - len(shown):
        shown.append(unnamed_text(unnamed))
    if more := (len(names) if total is None else total) - len(first):
        shown.append(f"{more:,} more")
    if len(shown) < 3:
        return " and ".join(shown)
    return f"{', '.join(shown[:-1])}, and {shown[-1]}"


def members_text(params: Mapping[str, Any]) -> str:
    keys = params.get("combinations") or [[member] for member in params.get("members", ())]
    names = [" with ".join(member["label"] for member in key) for key in keys]
    return listed(names, total=params.get("count"))


def newer_period_text(params: Mapping[str, Any]) -> str:
    have = "has" if params["count"] == 1 else "have"
    return (
        f"The latest year here is {params['latest_period']}, because {members_text(params)} {have} no "
        f"figure for {params['newer_period']}."
    )


def labelled(ref: str, fields: Mapping[str, Mapping[str, str]]) -> dict[str, str]:
    return {"id": ref, "label": fields.get(ref, {}).get("label") or UNNAMED}


def key_params(
    count: int,
    keys: Sequence[tuple[str, ...]],
    members: Sequence[str],
    fields: Mapping[str, Mapping[str, str]],
) -> dict[str, object]:
    params: dict[str, object] = {}
    if members:
        params["members"] = [labelled(member, fields) for member in members]
    if keys and len(keys[0]) > 1:
        params["combinations"] = [[labelled(member, fields) for member in key] for key in keys]
    if keys:
        params["count"] = count
    return params


def newer_period_warning(
    resolved: Mapping[str, Any], *, fields: Mapping[str, Mapping[str, str]]
) -> dict[str, object]:
    newer = resolved["newer"]
    keys = newer["without"]
    shown = keys[:MAX_NAMED_MEMBERS]
    members = [member for key in shown for member in key] if len(keys[0]) == 1 else ()
    params = {
        **key_params(len(keys), shown, members, fields),
        "latest_period": resolved["period"],
        "newer_period": newer["period"],
    }
    return {
        "code": "date_coverage_partial",
        "severity": "warn",
        "detail": newer_period_text(params),
        "params": params,
    }


def newer_year_warning(
    latest: str, newer: str, places: Sequence[str], *, fields: Mapping[str, Mapping[str, str]]
) -> dict[str, object]:
    without = [(place,) for place in places]
    return newer_period_warning(
        {"period": latest, "newer": {"period": newer, "without": without}}, fields=fields
    )
