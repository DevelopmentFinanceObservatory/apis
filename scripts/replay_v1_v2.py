"""Replay the recorded bank through v1 and v2 and check every difference against the approved list.

Each eligible corpus case runs once through Search's v1 route, `POST /api/search/resolve`,
with `include_observations` set, so the departures and warnings that need the observation
read are inside the answer. The v1 response is that route's buffered body. The v2 answer comes
from the same engine response through route 4's own functions: the ambiguous names' readings
(`expand.expand_candidates`, its re-asks run by the engine with the asking request's options)
and the projection (`projection.project_named`).

    env -i HOME=<scratch> PATH=/usr/bin:/bin DFO_V2_ANSWER_MEMO=false \\
        nice -n 10 .venv/bin/python scripts/replay_v1_v2.py <extracted bank> \\
        [--case-id ID ...] [--recorded-options] [--out report.json] [--pairs pairs.json]

`--recorded-options` keeps each case's recorded options, so only the cases that asked for
observations read them. `--judge <pairs.json>` judges the pairs an earlier run wrote again,
without replaying, after an edit to the approved list.

A pair is compared through the consumer-equality register (`scripts/consumer_equality.py`):
every register row a consumer compares (not blocked, with a v2 path) under its comparator,
and the five surfaces of `offered_sets`. Rows under `parts[]` and the surfaces are judged part
by part. Each difference is checked against `scripts/v1_v2_approved_differences.csv`, whose
header documents its columns. A pair is `identical` with no difference, `approved` when every
difference matches an entry, and `unapproved` otherwise. The command exits 1 on any
unapproved pair.

A read the bank does not hold fails only its case: the case is `unreplayable`, with the reads
it missed, and counts apart. The bank holds the reads each case made when it was recorded, so
an observation read for a case that asked for none, or a re-ask of an ambiguous name, is such
a miss. Cases run one at a time; a miss by work a finished case left running counts against
the case running then.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import re
import sys
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Collection, Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from datetime import date
from pathlib import Path
from typing import Any, Never, override
from unittest.mock import patch

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
APPROVED = Path(__file__).resolve().parent / "v1_v2_approved_differences.csv"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import consumer_equality as eq  # noqa: E402
from search.eval.bank import CASE_SECONDS, Bank, BankError  # noqa: E402

Verdict = str
"""`identical`, `approved`, `unapproved` or `unreplayable`."""


# ---------------------------------------------------------------- the differences


@dataclass(frozen=True, slots=True)
class Difference:
    """One way a pair differs: a register row (`kind` `row`, `name` its member) or a surface
    (`kind` `surface`, `name` the surface), on part `part` (None for an answer-level row),
    with the surface keys only v1 or only v2 offers."""

    kind: str
    name: str
    part: int | None
    v1_only: tuple[str, ...] = ()
    v2_only: tuple[str, ...] = ()
    unpaired: bool = False


def _key(key: tuple[str, str | None]) -> str:
    return f"{key[0]}:{key[1]}"


def _compared_rows() -> list[dict[str, str]]:
    return [
        row
        for row in eq.load_register()
        if not row["blocked"] and row["v2_path"] and row["v2_path"] != eq.ROUTE_7
    ]


def _in_parts(row: Mapping[str, str]) -> bool:
    paths = eq.envelope_paths(row) + [p.strip() for p in row["v2_path"].split("|")]
    return all(p.startswith("parts[].") for p in paths)


def differences(v1: Mapping[str, Any], v2: Mapping[str, Any]) -> list[Difference]:
    """Every register row and surface on which `v1` (a v1 envelope) and `v2` (its v2 answer)
    differ. Part rows compare part by part when both have as many parts, and the pair as a
    whole otherwise, marked `unpaired`."""
    out: list[Difference] = []
    v1_parts, v2_parts = v1.get("parts") or [], v2.get("parts") or []
    paired = len(v1_parts) == len(v2_parts)
    for row in _compared_rows():
        if _in_parts(row) and paired:
            for index, (a, b) in enumerate(zip(v1_parts, v2_parts, strict=True)):
                if eq.outcome(row, {"parts": [a]}, {"parts": [b]})[0] == "different":
                    out.append(Difference("row", row["member"], index))
        elif eq.outcome(row, v1, v2)[0] == "different":
            out.append(Difference("row", row["member"], None, unpaired=_in_parts(row)))
    for surface, per_part in eq.offered_sets(v1, v2).items():
        for index, (left, right) in enumerate(per_part):
            if left != right:
                if {_key(k) for k in left} == {_key(k) for k in right}:
                    # The same keys in another order or repeated.
                    out.append(Difference("surface", surface, index, ("order",), ("order",)))
                    continue
                out.append(
                    Difference(
                        "surface",
                        surface,
                        index,
                        tuple(sorted({_key(k) for k in left} - {_key(k) for k in right})),
                        tuple(sorted({_key(k) for k in right} - {_key(k) for k in left})),
                    )
                )
    return out


# ---------------------------------------------------------------- the approved list


@dataclass(frozen=True, slots=True)
class Entry:
    """One approved class of difference (`v1_v2_approved_differences.csv`)."""

    id: str
    decision: str
    kind: str
    names: frozenset[str]
    v1_part: str
    v2_part: str
    v1_only: str
    v2_only: str
    check: str
    reason: str
    scope: frozenset[str] = frozenset({"part"})


SCOPES = frozenset({"part", "answer", "count"})
"""Where an entry approves: `part` a difference on one part of a pair with as many parts on
each side; `answer` an answer-level row, when every part of each side matches the entry's
parts and its check holds on the whole pair; `count` a part row of a pair whose sides have
different part counts."""


def load_approved(path: Path = APPROVED) -> list[Entry]:
    """The approved list's entries, in file order.

    Raises:
        ValueError: an entry names a check `CHECKS` does not hold, or a scope outside
            `SCOPES`.
    """
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line[:1] != "#"]
    entries = [
        Entry(
            id=row["id"],
            decision=row["decision"],
            kind=row["kind"],
            names=frozenset(row["names"].split()),
            v1_part=row["v1_part"],
            v2_part=row["v2_part"],
            v1_only=row["v1_only"],
            v2_only=row["v2_only"],
            check=row["check"],
            reason=row["reason"],
            scope=frozenset(row["scope"].split()),
        )
        for row in csv.DictReader(lines)
    ]
    for entry in entries:
        if entry.check and entry.check not in CHECKS:
            raise ValueError(f"{entry.id}: no check named {entry.check!r}")
        if not entry.scope or entry.scope - SCOPES:
            raise ValueError(f"{entry.id}: scope {' '.join(sorted(entry.scope))!r}")
    return entries


def part_kind(part: Mapping[str, Any] | None) -> str:
    """A part's status with its reason where it has one: `definite`,
    `no_data:entity_ambiguous`, `candidates`, `unsupported:<code>`, or `-` for no part."""
    if part is None:
        return "-"
    kind = str(part.get("status") or "-")
    reason = (
        (part.get("no_data") or {}).get("reason")
        or (part.get("refusal") or {}).get("code")
        or (part.get("unsupported") or {}).get("code")
    )
    return f"{kind}:{reason}" if reason else kind


def _matches_kind(pattern: str, kinds: Sequence[str]) -> bool:
    """`*` matches anything; otherwise one of `kinds` is one of the `|`-separated
    alternatives, `a` matching `a` and `a:<reason>`."""
    return pattern == "*" or any(
        kind == alt or kind.startswith(alt + ":") for kind in kinds for alt in pattern.split("|")
    )


def _texts(value: Mapping[str, Any], paths: Sequence[str]) -> list[str]:
    out: list[str] = []
    for path in paths:
        for _, _, leaf in eq.walk(value, path):
            out += [v for v in (leaf if isinstance(leaf, list) else [leaf]) if isinstance(v, str)]
    return out


def _contained(row: Mapping[str, str], v1: Mapping[str, Any], v2: Mapping[str, Any]) -> bool:
    """Every v1 text at the row's paths is part of a v2 text at its v2 path."""
    found = _texts(v2, [p.strip() for p in row["v2_path"].split("|")])
    return all(any(t in f for f in found) for t in _texts(v1, eq.envelope_paths(row)))


def _in_detail(row: Mapping[str, str], v1: Mapping[str, Any], v2: Mapping[str, Any]) -> bool:
    """Every v1 text at the row's paths is part of the part's refusal detail."""
    details = _texts(v2, ["parts[].refusal.detail"])
    return all(any(t in d for d in details) for t in _texts(v1, eq.envelope_paths(row)))


def _capped(row: Mapping[str, str], v1: Mapping[str, Any], v2: Mapping[str, Any]) -> bool:
    """v1 lists more sources than the contract's cap of one scope axis, and v2 lists v1's
    first sources up to that cap, in v1's order, compared by id (`Part.sources`)."""
    sources = _ROWS["Part.sources"]
    left = _texts(v1, eq.envelope_paths(sources))
    right = _texts(v2, [p.strip() for p in sources["v2_path"].split("|")])
    cap = eq.CAPS["scope"]
    return len(left) > cap and right == left[:cap]


def _over_cap(row: Mapping[str, str], v1: Mapping[str, Any], v2: Mapping[str, Any]) -> bool:
    """v1 lists more sources than the contract's cap of one scope axis."""
    return len(_texts(v1, eq.envelope_paths(_ROWS["Part.sources"]))) > eq.CAPS["scope"]


def _squeezed(text: str) -> str:
    return "".join(text.split())


def _plans(v1: Mapping[str, Any]) -> list[list[Mapping[str, Any]]]:
    """v1's sentence plans: the answer's, then each part's."""
    plans = [v1.get("sentence_plan") or []]
    plans += [part.get("sentence_plan") or [] for part in v1.get("parts") or []]
    return [[t for t in plan if isinstance(t, Mapping)] for plan in plans]


def _unquoted(text: str) -> str:
    return _squeezed(text).replace('"', "")


def _tokens(row: Mapping[str, str], v1: Mapping[str, Any], v2: Mapping[str, Any]) -> bool:
    """Spacing and quotes aside, token by token over each v2 part's tokens with a segment: a
    `text` token's text is a stretch of one v1 sentence plan (the projection merges adjacent
    text), any other token's text is a v1 plan token's text. A no_data part that names its
    elected reading (`dataset`), which v1 never names, is exempt. Each v1 heading slot's
    text is a token text of the v2 part it belongs to; a part with no dataset may state it
    inside a text token, and a no_data part with a dataset may state it in its refusal
    detail. A part's leading token compares its first character
    case-insensitively, since v2 starts each part's sentence with a capital that v1 lowers
    mid-sentence."""
    plans = _plans(v1)
    known = {_squeezed(t.get("text") or "") for plan in plans for t in plan}
    stretches = [_unquoted("".join(t.get("text") or "" for t in plan)) for plan in plans]
    parts = v2.get("parts") or []
    for part in parts:
        if part.get("status") == "no_data" and part.get("dataset"):
            continue
        leading = True
        for token in part.get("tokens") or []:
            text = _squeezed(token.get("text") or "")
            if not token.get("segment") or not text:
                continue
            forms = _initial_cases(text) if leading else {text}
            leading = False
            if token.get("kind") == "text":
                if not any(_unquoted(f) in stretch for f in forms for stretch in stretches):
                    return False
            elif not forms & known:
                return False
    slots = [(t, t.get("part_index")) for t in plans[0]]
    slots += [(t, index) for index, plan in enumerate(plans[1:]) for t in plan]
    for t, index in slots:
        slot = _squeezed(t.get("text") or "")
        if t.get("kind") != "slot" or t.get("segment") != "heading" or not slot:
            continue
        owners = parts if index is None or index >= len(parts) else [parts[index]]
        if not any(_states(part, slot) for part in owners):
            return False
    return True


def _initial_cases(text: str) -> set[str]:
    """`text` with its first character in either case."""
    return {text, text[:1].lower() + text[1:], text[:1].upper() + text[1:]}


def _states(part: Mapping[str, Any], slot: str) -> bool:
    """Whether a v2 part states a v1 heading slot: as a token's text, the part's leading
    token's text with its first character in either case, inside a text token when the
    part names no dataset, or inside the refusal detail of a no_data part that names one."""
    tokens = part.get("tokens") or []
    leading = next(
        (text for t in tokens if t.get("segment") and (text := _squeezed(t.get("text") or ""))),
        "",
    )
    if leading and slot in _initial_cases(leading):
        return True
    detail = _unquoted((part.get("refusal") or {}).get("detail") or "")
    if part.get("status") == "no_data" and part.get("dataset") and slot in detail:
        return True
    for token in tokens:
        text = _squeezed(token.get("text") or "")
        if text == slot:
            return True
        if not part.get("dataset") and token.get("kind") == "text" and slot in _unquoted(text):
            return True
    return False


def _catalogue_place(row: Mapping[str, str], v1: Mapping[str, Any], v2: Mapping[str, Any]) -> bool:
    """v1 is a catalogue answer, v2 declines it as `catalogue_question`, and each place v1
    scopes it to is a read v2's refusal names in `next`."""
    from urllib.parse import quote

    refusal = v2.get("refusal") or {}
    if v1.get("kind") != "catalogue" or refusal.get("code") != "catalogue_question":
        return False
    hrefs = [n.get("href") or "" for n in refusal.get("next") or []]
    places = _texts(v1, ["scope.place.ref"])
    return all(any(f"id={quote(ref, safe='')}" in h for h in hrefs) for ref in places)


def _declined_place(row: Mapping[str, str], v1: Mapping[str, Any], v2: Mapping[str, Any]) -> bool:
    """v1 declines the question as `requires_analysis` or `out_of_scope`, and v2 refuses it
    with that code and no parts."""
    reason = v1.get("reason")
    return (
        v1.get("kind") == "declined"
        and reason in ("requires_analysis", "out_of_scope")
        and (v2.get("refusal") or {}).get("code") == reason
        and not v2.get("parts")
    )


def _download_rows(row: Mapping[str, str], v1: Mapping[str, Any], v2: Mapping[str, Any]) -> bool:
    """Each v2 part's coverage rows are v1's download row count, or its observation count
    where the read states no download."""
    for a, b in _pairs(v1, v2):
        resolved = (a.get("spec") or {}).get("resolved") or {}
        stated = (resolved.get("download") or {}).get("rows")
        if stated is None:
            stated = (resolved.get("coverage") or {}).get("observation_count")
        if (b.get("coverage") or {}).get("rows") != stated:
            return False
    return True


def _served_provenance(
    row: Mapping[str, str], v1: Mapping[str, Any], v2: Mapping[str, Any]
) -> bool:
    """Each v2 part's source nodes at the row's v2 path (the sources the answer read, an
    excluded source left out) name the provenance of v1's served facet, and nothing else."""
    paths = [p.strip() for p in row["v2_path"].split("|")]
    pairs = _pairs(v1, v2)
    for a, b in pairs:
        facets = ((a.get("spec") or {}).get("resolved") or {}).get("facets") or {}
        served = (facets.get("provenance") or {}).get("ref")
        nodes = set(_texts({"parts": [b]}, paths))
        if served is None or nodes != {served}:
            return False
    return bool(pairs)


def _axis_capped(row: Mapping[str, str], v1: Mapping[str, Any], v2: Mapping[str, Any]) -> bool:
    """Each varying axis lists v1's values up to the contract's cap, in v1's order."""
    from dfo_apis.v2.answer.projection import OPEN_AXIS_VALUES

    for a, b in zip(v1.get("parts") or [], v2.get("parts") or [], strict=False):
        facts = ((a.get("spec") or {}).get("resolved") or {}).get("open_axis_facts") or []
        shown = {
            axis.get("axis"): [v.get("value") for v in axis.get("values") or []]
            for axis in b.get("open_axes") or []
        }
        for fact in facts:
            if not fact.get("varies"):
                continue
            refs = [r for v in fact.get("values") or [] if (r := (v.get("value") or {}).get("ref"))]
            if shown.get(fact.get("property")) != refs[:OPEN_AXIS_VALUES]:
                return False
    return True


def _pairs(v1: Mapping[str, Any], v2: Mapping[str, Any]) -> list[tuple[Mapping, Mapping]]:
    return list(zip(v1.get("parts") or [], v2.get("parts") or [], strict=False))


def _gate_code(row: Mapping[str, str], v1: Mapping[str, Any], v2: Mapping[str, Any]) -> bool:
    """Each v1 part states a gate, and the v2 part's refusal code is that gate."""
    pairs = _pairs(v1, v2)
    return bool(pairs) and all(
        (gate := (a.get("no_data") or {}).get("gate"))
        and (b.get("refusal") or {}).get("code") == gate
        for a, b in pairs
    )


def _unit_choices(row: Mapping[str, str], v1: Mapping[str, Any], v2: Mapping[str, Any]) -> bool:
    """Each v1 unit alternative in an ISO currency on a part with an elected reading is a v2
    edit setting that currency. Each other one, in a role's currency or on a part with no
    reading to edit, is a v2 `ask` alternative whose label holds the v1 label."""
    for a, b in _pairs(v1, v2):
        nd = a.get("no_data") or {}
        offered = (b.get("refusal") or {}).get("alternatives") or []
        codes = {
            (((alt.get("edit") or {}).get("set") or {}).get("unit") or {}).get("currency")
            for alt in offered
            if alt.get("edit")
        }
        asks = [alt.get("label") or "" for alt in offered if alt.get("ask")]
        for unit in nd.get("unit_alternatives") or []:
            currency = unit.get("currency")
            if isinstance(currency, str) and nd.get("flagged_match"):
                if currency not in codes:
                    return False
            elif not any(unit.get("label", "") in label for label in asks):
                return False
    return True


def _year_of(value: object) -> int | None:
    return int(value[:4]) if isinstance(value, str) and value[:4].isdigit() else None


def _years(row: Mapping[str, str], v1: Mapping[str, Any], v2: Mapping[str, Any]) -> bool:
    """The year of each v1 data date range bound, its first four characters, is the v2
    coverage's `from` or `to`."""
    for a, b in _pairs(v1, v2):
        dates = (((a.get("spec") or {}).get("resolved") or {}).get("stat_vars") or {}).get(
            "data_date_range"
        ) or {}
        coverage = b.get("coverage") or {}
        if _year_of(dates.get("start")) != coverage.get("from"):
            return False
        if _year_of(dates.get("end")) != coverage.get("to"):
            return False
    return True


def _slot_nodes(row: Mapping[str, str], v1: Mapping[str, Any], v2: Mapping[str, Any]) -> bool:
    """Each node the v2 part's Why panel offers and v1's does not is the node of a slot
    token of that part: the value a constraint slot binds, which v1 serves by route 6."""
    for (left, right), part in zip(
        eq.offered_sets(v1, v2)["why_panel"], v2.get("parts") or [], strict=False
    ):
        slots = {t.get("node") for t in part.get("tokens") or [] if t.get("kind") == "slot"}
        if any(kind == "node" and node not in slots for kind, node in set(right) - set(left)):
            return False
    return True


def _components_flagged(
    row: Mapping[str, str], v1: Mapping[str, Any], v2: Mapping[str, Any]
) -> bool:
    """Each component warning a v2 part states is a flag of the stat_vars of its v1 part's
    Spec, or of the reading its no_data refusal elected: `sums_components` a sum,
    `splices_components` a splice."""
    for a, b in _pairs(v1, v2):
        spec = a.get("spec") or (a.get("no_data") or {}).get("flagged_match") or {}
        stat_vars = (spec.get("resolved") or {}).get("stat_vars") or {}
        for warning in b.get("warnings") or []:
            code = warning.get("code")
            if code in ("sums_components", "splices_components") and not stat_vars.get(code):
                return False
    return True


CHECKS: dict[str, Callable[[Mapping[str, str], Mapping[str, Any], Mapping[str, Any]], bool]] = {
    "contained": _contained,
    "in_detail": _in_detail,
    "capped": _capped,
    "over_cap": _over_cap,
    "axis_capped": _axis_capped,
    "tokens": _tokens,
    "catalogue_place": _catalogue_place,
    "declined_place": _declined_place,
    "download_rows": _download_rows,
    "served_provenance": _served_provenance,
    "gate_code": _gate_code,
    "unit_choices": _unit_choices,
    "years": _years,
    "slot_nodes": _slot_nodes,
    "components_flagged": _components_flagged,
}
"""The checks an entry can name: on the one-part pair a row or surface differs on (the
whole pair for an answer-level row), whether the difference is the one its decision
approves."""


def _scope_of(difference: Difference) -> str:
    if difference.unpaired:
        return "count"
    return "answer" if difference.part is None else "part"


def _matches_parts(entry: Entry, v1_kinds: Sequence[str], v2_kinds: Sequence[str]) -> bool:
    """Every part on each side matches the entry's parts."""
    return all(_matches_kind(entry.v1_part, [k]) for k in v1_kinds) and all(
        _matches_kind(entry.v2_part, [k]) for k in v2_kinds
    )


def _approves_row(
    entry: Entry,
    difference: Difference,
    v1_kinds: Sequence[str],
    v2_kinds: Sequence[str],
    pair: tuple[Mapping[str, Any], Mapping[str, Any]],
) -> bool:
    if entry.kind not in ("*", "row") or not ("*" in entry.names or difference.name in entry.names):
        return False
    if _scope_of(difference) not in entry.scope:
        return False
    if not _matches_parts(entry, v1_kinds, v2_kinds):
        return False
    if entry.check:
        row = _ROWS[difference.name]
        return CHECKS[entry.check](row, *pair)
    return True


def _approving_key(
    entries: Sequence[Entry],
    difference: Difference,
    key: str,
    side: str,
    v1_kinds: Sequence[str],
    v2_kinds: Sequence[str],
    pair: tuple[Mapping[str, Any], Mapping[str, Any]],
) -> Entry | None:
    """The first surface entry that approves `key`, offered only on `side` (`v1` or `v2`)."""
    for entry in entries:
        if entry.kind not in ("*", "surface") or not (
            "*" in entry.names or difference.name in entry.names
        ):
            continue
        if _scope_of(difference) not in entry.scope:
            continue
        if not _matches_parts(entry, v1_kinds, v2_kinds):
            continue
        pattern = entry.v1_only if side == "v1" else entry.v2_only
        if not (pattern == "*" or any(key.startswith(prefix) for prefix in pattern.split())):
            continue
        if entry.check and not CHECKS[entry.check]({}, *pair):
            continue
        return entry
    return None


@dataclass(slots=True)
class Judged:
    """One pair's verdict, the entries that approved its differences, each difference with
    the entries that approve it (`approved`), and the differences no entry approves.

    An approved row difference is `{kind: row, name, part, entry}`; an approved surface
    difference maps each key only one side offers to its entry, `{kind: surface, name, part,
    v1_only: {key: entry}, v2_only: {key: entry}}`. `part` is None for an answer-level row."""

    verdict: Verdict
    entries: list[str] = field(default_factory=list)
    unapproved: list[dict[str, Any]] = field(default_factory=list)
    approved: list[dict[str, Any]] = field(default_factory=list)


_ROWS = {row["member"]: row for row in eq.load_register()}


def judge(v1: Mapping[str, Any], v2: Mapping[str, Any], entries: Sequence[Entry]) -> Judged:
    """The verdict on one pair against the approved list. A row difference needs one entry
    that approves it; a surface difference needs an entry for every key only one side
    offers. An entry approves only differences of its scope (`SCOPES`): a part's difference
    when that part matches its parts, an answer-level row when every part does."""
    found = differences(v1, v2)
    if not found:
        return Judged("identical")
    v1_parts, v2_parts = v1.get("parts") or [], v2.get("parts") or []
    judged = Judged("approved")

    def use(entry: Entry) -> None:
        if entry.id not in judged.entries:
            judged.entries.append(entry.id)

    for difference in found:
        index = difference.part
        if index is None:
            a, b = None, None
            v1_kinds = [part_kind(p) for p in v1_parts] or ["-"]
            v2_kinds = [part_kind(p) for p in v2_parts] or ["-"]
            pair = (v1, v2)
        else:
            a = v1_parts[index] if index < len(v1_parts) else None
            b = v2_parts[index] if index < len(v2_parts) else None
            v1_kinds, v2_kinds = [part_kind(a)], [part_kind(b)]
            pair = ({"parts": [a] if a else []}, {"parts": [b] if b else []})
        if difference.kind == "row":
            approved = [
                e for e in entries if _approves_row(e, difference, v1_kinds, v2_kinds, pair)
            ]
            left = [] if approved else [difference.name]
            if approved:
                use(approved[0])
                judged.approved.append(
                    {"kind": "row", "name": difference.name, "part": index}
                    | {"entry": approved[0].id}
                )
            right: list[str] = []
        else:
            left, right = [], []
            by_key: dict[str, dict[str, str]] = {"v1": {}, "v2": {}}
            for side, keys, out in (
                ("v1", difference.v1_only, left),
                ("v2", difference.v2_only, right),
            ):
                for key in keys:
                    entry = _approving_key(entries, difference, key, side, v1_kinds, v2_kinds, pair)
                    if entry is None:
                        out.append(key)
                    else:
                        use(entry)
                        by_key[side][key] = entry.id
            if not left and not right:
                judged.approved.append(
                    {"kind": "surface", "name": difference.name, "part": index}
                    | {"v1_only": by_key["v1"], "v2_only": by_key["v2"]}
                )
        if left or right:
            judged.verdict = "unapproved"
            judged.unapproved.append(
                {
                    "kind": difference.kind,
                    "name": difference.name,
                    "part": index,
                    "v1_part": "+".join(v1_kinds),
                    "v2_part": "+".join(v2_kinds),
                    "v1_only": left if difference.kind == "surface" else [],
                    "v2_only": right,
                }
            )
    return judged


# ---------------------------------------------------------------- route 4's request


def _any(_v1: object, _v2: object) -> bool:
    return True


def debt_party(role_text: str) -> str | None:
    """The debt party a role word names, or None: the one party the engine reads from a
    role word (`role_text._DEBT_PARTIES`)."""
    from dfo_apis.search.reading.words.role_text import party_for_text

    party = party_for_text(role_text)
    return party if party in ("creditor", "debtor") else None


def _same_role(v1: object, v2: object) -> bool:
    """Both words name one flow axis and one debt party, or none (`request_map._v2_role`).
    The engine reads a role word's party only as a debt party, so `recipient` and `to` ask
    the same."""
    from dfo_data_tools.platform.vocabulary.roles import role_axis_for_text

    if not (isinstance(v1, str) and isinstance(v2, str)):
        return False
    axis = role_axis_for_text(v1)
    return axis is not None and axis == role_axis_for_text(v2) and debt_party(v1) == debt_party(v2)


def _same_axis(v1: object, v2: object) -> bool:
    """Both open-role words name one flow axis (`request_map._v2_open_role`)."""
    from dfo_data_tools.platform.vocabulary.roles import role_axis_for_text

    return (
        isinstance(v1, str)
        and isinstance(v2, str)
        and role_axis_for_text(v1) is not None
        and role_axis_for_text(v1) == role_axis_for_text(v2)
    )


def _folded(_v1: object, v2: object) -> bool:
    """v2 leaves the field unset: `ParsedPart` folds it into `sources`, which the engine
    reads and the comparison holds to equality."""
    return v2 is None


MAPPING_DIFFERENCES: dict[str, tuple[str, Callable[[object, object], bool]]] = {
    "response_options": (
        "Route 4 asks every question with observations and no other option "
        "(`request_map.to_resolve_request`); the replay's run mode sets v1's options.",
        _any,
    ),
    "input.raw_query": (
        "A parts body's question is its part texts joined (`request_map.question_text`).",
        _any,
    ),
    "input.parts[].entities[].role_text": (
        "A role word is its flow axis's word, or the debt party itself (`ENTITY_FIELDS`); "
        "the engine reads no other party from it.",
        _same_role,
    ),
    "input.parts[].open_roles[]": (
        "An open-role word is its flow axis's role (`PART_FIELDS`).",
        _same_axis,
    ),
    "input.parts[].source_text": ("A source text is a `sources` mention.", _folded),
    "input.parts[].provenance": ("A source node is a `sources` mention.", _folded),
}
"""The members in which the engine request route 4 asks may differ from the v1 request it
was built from: each with the mapping's documented reason and the test a differing value
must pass. Paths write list positions as `[]`."""


def _documented(path: str, v1: object, v2: object) -> bool:
    general = re.sub(r"\[\d+\]", "[]", path)
    return any(
        (general == member or general.startswith(member + ".")) and holds(v1, v2)
        for member, (_, holds) in MAPPING_DIFFERENCES.items()
    )


def _leaves(value: object, path: str = "") -> Generator[tuple[str, object]]:
    if isinstance(value, Mapping):
        for key, item in value.items():
            yield from _leaves(item, f"{path}.{key}" if path else str(key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _leaves(item, f"{path}[{index}]")
    else:
        yield path, value


def mapping(request: Mapping[str, Any]) -> dict[str, Any]:
    """Whether route 4 asks the engine what the v1 `request` asks: the route 4 body that
    states the request (`request_map.ask_body`, with `route` and `skip_cache`), mapped
    through `request_map.to_resolve_request`, compared with the request member by member.

    `kind` is `resubmit` for a dataset resubmit (route 4 has no such door, so no check),
    `not_askable` for a request no route 4 body states, else `mapped`, with `differences`
    the members that differ outside `MAPPING_DIFFERENCES`.
    """
    from dfo_apis.search.models.doors.request import RawTextInput, ResolveRequest
    from dfo_apis.v2.answer.request_map import NotAskable, ask_body, to_resolve_request

    v1 = ResolveRequest.model_validate(request)
    if v1.input.kind == "dataset_resubmit":
        return {"kind": "resubmit"}
    try:
        body = ask_body(v1.input)
    except NotAskable as exc:
        return {"kind": "not_askable", "detail": str(exc)}
    if isinstance(v1.input, RawTextInput) and v1.input.studio_routing:
        body["route"] = True
    if v1.response_options is not None and v1.response_options.skip_cache:
        body["skip_cache"] = True
    left = dict(_leaves(v1.model_dump(mode="json")))
    mapped = to_resolve_request(body)
    assert isinstance(mapped, ResolveRequest)  # a body without `base` asks the engine
    right = dict(_leaves(mapped.model_dump(mode="json")))
    differ = sorted(
        path
        for path in left.keys() | right.keys()
        if left.get(path) != right.get(path)
        and not _documented(path, left.get(path), right.get(path))
    )
    return {"kind": "mapped", "differences": differ}


# ---------------------------------------------------------------- the replay


class CaseBank(Bank):
    """A bank whose missing reads fail only the case that makes them: each miss is kept
    under `case`, the case started last, which also takes the misses of work a finished
    case left running."""

    def __init__(self, path: Path) -> None:
        super().__init__(path, recording=False)
        self.case: str | None = None
        self.misses: dict[str, set[str]] = {}

    @override
    def upstream(
        self, request: httpx.Request, fetch: Callable[[], httpx.Response]
    ) -> httpx.Response:
        try:
            return super().upstream(request, fetch)
        except BankError as exc:
            if self.case is not None and str(exc).startswith("bank miss "):
                self.misses.setdefault(self.case, set()).add(f"{request.method} {request.url.path}")
            raise

    @override
    def fail(self, reason: str) -> Never:
        if self.case is not None and reason.startswith("bank miss "):
            if not reason.startswith("bank miss http-"):
                self.misses.setdefault(self.case, set()).add(reason.removeprefix("bank miss "))
            raise BankError(reason)
        super().fail(reason)


type Project = Callable[[Any, Callable[[Any], Awaitable[Any]], float], Awaitable[None]]
"""Given the engine response (or the exception the engine run raised), a function that
resolves one parsed re-ask as route 4 does, and the expansion deadline, projects the v2
answer, or keeps the problem route 4 answers. Route 4 reaches a dataset resubmit through a
base with text, so an engine refusal of one keeps the code that edit answers inside the
answer (`text_edit.edit_refusal_code`)."""

_PROJECT: ContextVar[Project | None] = ContextVar("v2_projection", default=None)


@contextmanager
def v2_beside_v1() -> Generator[None]:
    """Run `_PROJECT` on the engine response the v1 route is about to serve, once per
    request, inside the request's scope (its bound catalogue, release and deadline) and with
    the pipeline dependencies the route bound."""
    from search.engine import app as engine_app

    resolve_async = engine_app.resolve_async

    async def resolve_then_project(request: Any, **kwargs: Any) -> Any:
        project = _PROJECT.get()
        if project is None:
            return await resolve_async(request, **kwargs)
        _PROJECT.set(None)
        try:
            response = await resolve_async(request, **kwargs)
        except Exception as exc:
            await project(exc, _never, 0.0)
            raise
        bound = {k: v for k, v in kwargs.items() if k not in ("budget", "record")}
        options = request.response_options

        async def run(parsed: Any) -> Any:
            from dfo_apis.search.models.doors.request import ResolveRequest

            return await resolve_async(
                ResolveRequest(input=parsed, response_options=options), **bound
            )

        budget = kwargs.get("budget")
        deadline = budget.soft if budget is not None else time.monotonic() + CASE_SECONDS
        await project(response, run, deadline)
        return response

    with patch.object(engine_app, "resolve_async", resolve_then_project):
        yield


async def _never(_: Any) -> Never:
    raise AssertionError("a failed engine run has no readings to re-ask")


def _question(request: Mapping[str, Any]) -> str | None:
    inp = request["input"]
    if inp["kind"] == "raw_text":
        return inp["query"]
    return inp.get("raw_query")


async def replay(
    bank: CaseBank,
    requests: Mapping[str, dict[str, Any]],
    *,
    release: str,
    as_of: date,
    observations: bool = True,
    progress: Callable[[str], None] = lambda _: None,
) -> dict[str, dict[str, Any]]:
    """Each case's v1 body and v2 answer, or the reads it missed. With `observations` every
    case asks for observations; without, each keeps its recorded options."""
    from dfo_apis.search.runtime.errors import EngineInputError
    from dfo_apis.v2.answer.expand import expand_candidates
    from dfo_apis.v2.answer.projection import project_named, projection_context
    from dfo_apis.v2.answer.route import problem_of
    from dfo_apis.v2.answer.text_edit import edit_refusal_code
    from search.engine.deps import SEARCH_DEPS_SLOT
    from search.eval.bank_cli import serving_app
    from search.eval.runner import RESOLVE_PATH

    out: dict[str, dict[str, Any]] = {}
    async with serving_app(bank) as (app, client, deps):
        SEARCH_DEPS_SLOT.set(app, replace(deps, response_cache=None, part_memo=None))
        for case_id, request in requests.items():
            body = dict(request)
            if observations:
                body["response_options"] = {
                    **request.get("response_options", {}),
                    "include_observations": True,
                }
            context = projection_context(release=release, as_of=as_of, question=_question(request))
            resubmit = request["input"]["kind"] == "dataset_resubmit"
            projected: dict[str, Any] = {}

            async def project(
                response: Any,
                run: Callable[[Any], Awaitable[Any]],
                deadline: float,
                context: Any = context,
                resubmit: bool = resubmit,
                projected: dict[str, Any] = projected,
            ) -> None:
                if isinstance(response, BaseException):
                    projected["v2_problem"] = (
                        edit_refusal_code(response)
                        if resubmit and isinstance(response, EngineInputError)
                        else problem_of(response).code
                    )
                    return
                try:
                    expanded = await expand_candidates(response, run=run, deadline=deadline)
                    projected["v2"] = project_named(expanded, context=context).answer
                except BankError:
                    raise
                except Exception as exc:  # route 4 answers any failure here as a problem
                    projected["v2_problem"] = problem_of(exc).code

            bank.case = case_id
            _PROJECT.set(project)
            row: dict[str, Any] = {"status": "unreplayable"}
            try:
                async with asyncio.timeout(CASE_SECONDS):
                    served = await client.post(RESOLVE_PATH, json=body)
                bank.check()
                row = {
                    "status": served.status_code,
                    "v1": served.json(),
                    "request": body,
                    **projected,
                }
            except BankError:
                if case_id not in bank.misses:
                    raise
            if case_id in bank.misses:
                row = {"status": "unreplayable"}
            out[case_id] = row
            progress(f"[{len(out)}/{len(requests)}] {case_id} {row['status']}")
    for case_id, missed in bank.misses.items():
        out[case_id] = {"status": "unreplayable", "misses": sorted(missed)}
    return out


def run(
    root: Path,
    *,
    case_ids: tuple[str, ...] = (),
    observations: bool = True,
    pairs_out: Path | None = None,
) -> dict[str, Any]:
    """Replay the bank in `root` and judge every pair, writing the pairs to `pairs_out` when
    given. Run in a fresh process: Search reads its settings once."""
    import hashlib

    from search.eval.bank_cli import case_requests, configure, replay_inputs, staged_inputs

    metadata = json.loads((root / "manifest.json").read_text())
    if metadata["scope"] != "full":
        raise BankError("replay a full bank")
    if metadata["files"] != staged_inputs(root):
        raise BankError("staged release or catalogue changed")
    configure(root, metadata)
    reads = root / "reads.json.gz"
    if hashlib.sha256(reads.read_bytes()).hexdigest() != metadata["reads_sha256"]:
        raise BankError("recorded reads changed")
    bank = CaseBank(reads)
    entries = load_approved()
    with replay_inputs(bank, metadata, recording=False), v2_beside_v1():
        from dfo_data_tools.indexes.binding.release import bound_release_or_none

        requests = case_requests(case_ids)
        if requests.keys() - metadata["answers"].keys():
            raise BankError("eligible corpus changed")
        release = bound_release_or_none()
        if release is None:
            raise BankError("no bound release")
        pairs = asyncio.run(
            replay(
                bank,
                requests,
                release=release.release_id,
                as_of=date.fromisoformat(metadata["day"]),
                observations=observations,
                progress=lambda line: print(line, file=sys.stderr, flush=True),
            )
        )
        bank.check()
    if pairs_out is not None:
        pairs_out.write_text(json.dumps(pairs, sort_keys=True) + "\n")
    return report(pairs, entries)


def _v1_code(body: object) -> str | None:
    """The code of a v1 problem body: its `code`, or `error.code`."""
    if not isinstance(body, Mapping):
        return None
    error = body.get("error")
    code = body.get("code") or (error.get("code") if isinstance(error, Mapping) else None)
    return code if isinstance(code, str) else None


def report(pairs: Mapping[str, Mapping[str, Any]], entries: Sequence[Entry]) -> dict[str, Any]:
    """Counts by verdict, by approving entry (every entry, zero included) and by mapping
    kind, and each unapproved, problem or unreplayable case.

    A pair where either side answers a problem is a `problem` only when both answer one with
    the same code, and `unapproved` otherwise. A case whose route 4 request differs from its
    v1 request outside `MAPPING_DIFFERENCES`, or that no route 4 body states, is
    `unapproved` too.
    """
    verdicts: Counter[str] = Counter()
    by_entry: Counter[str] = Counter({entry.id: 0 for entry in entries})
    mappings: Counter[str] = Counter()
    cases: dict[str, Any] = {}
    for case_id, pair in pairs.items():
        if pair["status"] == "unreplayable":
            verdicts["unreplayable"] += 1
            cases[case_id] = {"verdict": "unreplayable", "misses": pair.get("misses", [])}
            continue
        mapped = mapping(pair["request"]) if "request" in pair else {"kind": "unmeasured"}
        kind = mapped["kind"]
        if kind == "mapped" and mapped["differences"]:
            kind = "differs"
        mappings[kind] += 1
        refused: list[dict[str, Any]] = []
        if kind in ("differs", "not_askable"):
            refused.append(
                {
                    "kind": "mapping",
                    "name": kind,
                    "members": mapped.get("differences", []),
                    "detail": mapped.get("detail"),
                }
            )
        v1_code = _v1_code(pair["v1"]) if pair["status"] != 200 else None
        v2_code = pair.get("v2_problem")
        if v1_code is not None or v2_code is not None or "v2" not in pair:
            if v1_code is None or v1_code != v2_code:
                refused.append({"kind": "problem", "name": "code", "v1": v1_code, "v2": v2_code})
            verdict = "unapproved" if refused else "problem"
            verdicts[verdict] += 1
            cases[case_id] = {"verdict": verdict, "code": v1_code, "differences": refused}
            continue
        judged = judge(pair["v1"], pair["v2"], entries)
        by_entry.update(judged.entries)
        verdict = "unapproved" if refused else judged.verdict
        verdicts[verdict] += 1
        if verdict == "unapproved":
            cases[case_id] = {"verdict": verdict, "differences": refused + judged.unapproved}
        elif verdict == "approved":
            cases[case_id] = {"verdict": verdict, "entries": judged.entries}
    return {
        "verdicts": dict(sorted(verdicts.items())),
        "approved_by_entry": dict(by_entry),
        "mapping": dict(sorted(mappings.items())),
        "cases": dict(sorted(cases.items())),
    }


def failures(
    result: Mapping[str, Any], *, allow_unreplayable: Collection[str], required: Sequence[str]
) -> list[str]:
    """Why a report fails the check: any unapproved pair, an unreplayable case outside
    `allow_unreplayable` (case ids), or a `required` entry that approved no pair."""
    out: list[str] = []
    verdicts = result["verdicts"]
    if verdicts.get("unapproved"):
        out.append(f"{verdicts['unapproved']} unapproved")
    unallowed = sorted(
        case_id
        for case_id, case in result["cases"].items()
        if case["verdict"] == "unreplayable" and case_id not in allow_unreplayable
    )
    if unallowed:
        out.append(f"unreplayable and not allowed: {', '.join(unallowed)}")
    by_entry = result["approved_by_entry"]
    for entry_id in required:
        if entry_id not in by_entry:
            out.append(f"{entry_id} is no entry of the list")
        elif not by_entry[entry_id]:
            out.append(f"{entry_id} judged no pair")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "staged", type=Path, help="an extracted full bank, or with --judge a pairs file"
    )
    parser.add_argument(
        "--judge",
        action="store_true",
        help="judge the pairs a previous run wrote with --pairs again, without replaying",
    )
    parser.add_argument("--case-id", action="append", default=[], help="replay only this case")
    parser.add_argument(
        "--recorded-options",
        action="store_true",
        help="keep each case's recorded options instead of asking every case for observations",
    )
    parser.add_argument(
        "--allow-unreplayable",
        action="append",
        default=[],
        metavar="ID[,ID...]",
        help="pass when this case is unreplayable (repeatable, or a comma list)",
    )
    parser.add_argument(
        "--require-entry",
        action="append",
        default=[],
        metavar="ID",
        help="fail when this approved entry judges no pair (repeatable)",
    )
    parser.add_argument("--out", type=Path, help="write the report as JSON")
    parser.add_argument("--pairs", type=Path, help="write every pair as JSON")
    args = parser.parse_args()
    if args.judge:
        result = report(json.loads(args.staged.read_text()), load_approved())
    else:
        result = run(
            args.staged,
            case_ids=tuple(args.case_id),
            observations=not args.recorded_options,
            pairs_out=args.pairs,
        )
    text = json.dumps(result, indent=1, sort_keys=True)
    if args.out:
        args.out.write_text(text + "\n")
    print(
        json.dumps({k: result[k] for k in ("verdicts", "approved_by_entry", "mapping")}, indent=1)
    )
    allowed = {i.strip() for ids in args.allow_unreplayable for i in ids.split(",") if i.strip()}
    failed = failures(result, allow_unreplayable=allowed, required=args.require_entry)
    if failed:
        print("failed: " + "; ".join(failed), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
