"""Replay the recorded bank through v1 and v2 and check every difference against the approved list.

Each eligible corpus case posts to both HTTP entry points of one app, over the same recorded
reads and with neither leg's response cache or part memo: its v1 body to Search's v1 route,
`POST /api/search/resolve`, with `include_observations` set, so the departures and warnings
that need the observation read are inside the answer, and `include_option_coverage` set, so its
option menus are counted as route 7 counts them, and the route 4 body that asks the
same question (`route_4_body`) to `POST /v2/search/resolve`. Route 4 runs whole: the request
mapping, the engine run under its own `RequestSpend`, the readings of ambiguous names, the
projection, and the emit step that writes each named dataset's definition row. Its
definition rows and spend ledger are in-memory doubles (`tests/apis/v2/answer/doubles.py`).

    env -i HOME=<scratch> PATH=/usr/bin:/bin DFO_V2_ANSWER_MEMO=false \\
        nice -n 10 .venv/bin/python scripts/replay_v1_v2.py <extracted bank> \\
        [--case-id ID ...] [--recorded-options] [--out report.json] [--pairs pairs.json]

`--recorded-options` keeps each case's recorded v1 options, so only the cases that asked for
observations or option coverage read them on v1; route 4 always reads observations and route 7
always counts options. `--judge <pairs.json> --bank
<extracted bank>` judges the pairs an earlier full run wrote again, without replaying, after
an edit to the approved list.

The run is bound to the bank's corpus: the eligible corpus must hold the case ids the bank
recorded and, by digest, the same request under each (`bound_requests`), and every pair
keeps the corpus request it answers, so a case lost, added or changed fails the check.

A pair is compared through the consumer-equality register (`scripts/consumer_equality.py`):
every register row a consumer compares (not blocked, with a v2 path) under its comparator.
Rows under `parts[]` are judged part by part. Each difference is checked against the row
entries of `scripts/v1_v2_approved_differences.csv`, whose header documents its columns:
every entry names a relation between the v1 and v2 values. A pair is `identical` with no
difference, `approved` when every difference matches an entry, and `unapproved` otherwise.
A pair where both sides answer a problem with one code is a `problem` only when the HTTP
status and the recovery (v1's `retryable`, v2's `retry` action) agree too. After a `200`
route 4 answer, the case calls route 7, `GET /v2/datasets/{id}/options`, on the same app for
the role of every option menu each v1 part prefetched and, with a unit conversion, for
`currency` and each currency's `base_year`, on the dataset route 4 answered for that part,
and keeps every page under `v2_route_7`. Route 7 rows are judged on every compared pair
against those pages by the fixture generator's route 7 comparator
(`project_consumer_fixtures.route_7_outcome`), which states each option's id, label,
coverage, row count, exactness and parent; a menu with no page differs. The command exits 1 on
any unapproved pair, and on a full run on any row entry that approved no pair. A dataset resubmit that changes its definition
runs through v1 alone and is `blocked` on route 5, which answers a structured edit. One
posted back unchanged is the `base` body of its definition on route 4. The report gives each
case's HTTP status on both routes, and counts the register's rows the pairs compared, the
rows no pair evidenced, and the blocked rows and rows with no v2 path beside the verdicts.

An ambiguous name's readings are judged one by one. The pair keeps v1's answer to each
re-ask route 4 ran (`reasks`), and each candidate of a v2 candidates part is compared, as a
one-part definite answer, with v1's answer to its reading (`reading_failures`).

A read the bank does not hold fails only its case. A case whose v1 leg misses one is
`unreplayable`, and one whose route 4 leg alone misses one is `not_evidenced`, each with
the reads it missed, and neither is compared. The bank holds the reads each case made when
it was recorded, so an observation read for a case that asked for none, or a re-ask of an
ambiguous name, is such a miss. Cases run one at a time. A miss counts against the leg whose
request started the work that read, also when the work outlives the leg (`CaseBank`).

Beside the register, each judged pair checks whether the request named its measure, on each
part where either side offers another count of the flow (`measure_named_check`). The
reference is ai's rule over the v1 part, `measure_named_by_query`. A v2 part agrees when it
names its measure `asked` exactly where that rule says the words named it. A v2 `asked`
where the rule says they did not is approved when the v1 part's `asked.measure` names, for
every other count, the value on an axis where that count differs (`set_apart_by_named`).
Every other disagreement fails the check.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import os
import re
import shutil
import sys
from collections import Counter
from collections.abc import Awaitable, Callable, Collection, Generator, Mapping, Sequence
from contextlib import closing, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Never, override
from unittest.mock import patch

import httpx

if TYPE_CHECKING:
    from dfo_data_tools.indexes.code_index.model.scope_conventions import MeasureBasis

REPO_ROOT = Path(__file__).resolve().parents[1]
APPROVED = Path(__file__).resolve().parent / "v1_v2_approved_differences.csv"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dfo_apis.search.render.parts.assumptions import CLAUSE_LEAD, CLAUSE_SEPARATOR  # noqa: E402
from dfo_apis.search.runtime.clients.spend import unmetered  # noqa: E402
from dfo_apis.v2.answer.served_warnings import DROPPED  # noqa: E402
from scripts import consumer_equality as eq  # noqa: E402
from search.eval.bank import CASE_SECONDS, Bank, BankError, canonical  # noqa: E402

Verdict = str
"""`identical`, `approved`, `unapproved`, `unreplayable` or `blocked`."""


# ---------------------------------------------------------------- the differences


@dataclass(frozen=True, slots=True)
class Difference:
    """One register row, `name` its member, on which a pair differs, on part `part` (None for
    an answer-level row)."""

    name: str
    part: int | None
    unpaired: bool = False
    candidate: bool = False


def compared_rows() -> list[dict[str, str]]:
    return [
        row
        for row in eq.load_register()
        if not row["blocked"] and row["v2_path"] and row["v2_path"] != eq.ROUTE_7
    ]


def _in_parts(row: Mapping[str, str]) -> bool:
    paths = eq.envelope_paths(row) + [p.strip() for p in row["v2_path"].split("|")]
    return all(p.startswith("parts[].") for p in paths)


def differences(v1: Mapping[str, Any], v2: Mapping[str, Any]) -> list[Difference]:
    """Every register row on which `v1` (a v1 envelope) and `v2` (its v2 answer) differ.
    Part rows compare part by part when both have as many parts, and the pair as a whole
    otherwise, marked `unpaired`."""
    out: list[Difference] = []
    v1_parts, v2_parts = v1.get("parts") or [], v2.get("parts") or []
    paired = len(v1_parts) == len(v2_parts)
    for row in compared_rows():
        if _in_parts(row) and paired:
            for index, (a, b) in enumerate(zip(v1_parts, v2_parts, strict=True)):
                if eq.outcome(row, {"parts": [a]}, {"parts": [b]})[0] == "different":
                    out.append(Difference(row["member"], index))
        elif eq.outcome(row, v1, v2)[0] == "different":
            out.append(Difference(row["member"], None, unpaired=_in_parts(row)))
    return out


# ---------------------------------------------------------------- the approved list


@dataclass(frozen=True, slots=True)
class Entry:
    """One approved class of difference (`v1_v2_approved_differences.csv`): a `row` entry
    approves a register row's difference, a `surface` entry licenses the keys a consumer
    surface may offer on one side only (`may_differ`)."""

    id: str
    kind: str
    names: frozenset[str]
    v1_part: str
    v2_part: str
    v1_only: str
    v2_only: str
    check: str
    reason: str
    scope: frozenset[str] = frozenset({"part"})


SCOPES = frozenset({"part", "answer", "count", "candidate"})
"""Where an entry approves: `part` a difference on one part of a pair with as many parts on
each side; `answer` an answer-level row, when every part of each side matches the entry's
parts and its check holds on the whole pair; `count` a part row of a pair whose sides have
different part counts; `candidate` a difference between one candidate of a name's readings
and v1's own answer to that reading (`reading_failures`)."""


def load_approved(path: Path = APPROVED) -> list[Entry]:
    """The approved list's entries, in file order.

    Raises:
        ValueError: an entry names no check, a row entry a check `CHECKS` does not hold or
            a surface entry one `KEY_RELATIONS` does not hold, names `*` as its kind or
            among its names, a surface outside `SURFACES` or a key kind outside
            `KEY_KINDS`, or a scope outside `SCOPES`.
    """
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line[:1] != "#"]
    entries = [
        Entry(
            id=row["id"],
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
        if not entry.check:
            raise ValueError(f"{entry.id}: an entry approves by a named check")
        if entry.kind not in ("row", "surface") or "*" in entry.names or not entry.names:
            raise ValueError(f"{entry.id}: an entry names its kind and its members")
        if entry.check not in (CHECKS if entry.kind == "row" else KEY_RELATIONS):
            raise ValueError(f"{entry.id}: no check named {entry.check!r}")
        if entry.kind == "surface":
            if entry.names - set(SURFACES):
                raise ValueError(f"{entry.id}: no surface {' '.join(sorted(entry.names))!r}")
            kinds = {k.partition(":")[0] for k in (entry.v1_only + " " + entry.v2_only).split()}
            if kinds - KEY_KINDS or not kinds:
                raise ValueError(f"{entry.id}: key kinds {' '.join(sorted(kinds))!r}")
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


_SPEC_SEGMENTS = frozenset({"heading", "byline", "coverage"})
"""The segments of a part's sentence that its Spec's own sentence states."""

_CLAUSE_RANK = {"departure": 1, "assumption": 2}
"""The clause segments that close a definite part's sentence, in their order."""


def _clauses(v1_part: Mapping[str, Any], v2_part: Mapping[str, Any]) -> bool:
    """The v2 part's tokens are its Spec's segments, then its departure tokens, then its
    assumption tokens, and the clause tokens state exactly the v1 part's departures and
    assumptions (`envelope.part_sentence_plan`): each distinct departure text after a space,
    then a space, `Assumed: `, the distinct assumption texts joined by `; ` and a period."""
    tokens = v2_part.get("tokens") or []
    ranks = [_CLAUSE_RANK.get(t.get("segment") or "", 0) for t in tokens]
    if ranks != sorted(ranks):
        return False

    def stated(segment: str) -> str:
        return "".join(t.get("text") or "" for t in tokens if t.get("segment") == segment)

    departures = dict.fromkeys(d.get("text") or "" for d in v1_part.get("departures") or [])
    assumed = list(dict.fromkeys(a.get("text") or "" for a in v1_part.get("assumptions") or []))
    clause = f" {CLAUSE_LEAD}{CLAUSE_SEPARATOR.join(assumed)}." if assumed else ""
    return stated("departure") == "".join(f" {text}" for text in departures) and (
        stated("assumption") == clause
    )


def _spec_sentence(row: Mapping[str, str], v1: Mapping[str, Any], v2: Mapping[str, Any]) -> bool:
    """The v2 part's sentence is the join of its tokens, every v1 text at the row's paths
    equals the join of its heading, byline and coverage tokens, and the clause tokens after
    them state exactly the v1 part's departures and assumptions (`_clauses`). The part's
    sentence is its Spec's sentence followed by the part's departures and assumptions."""
    parts, v1_parts = v2.get("parts") or [], v1.get("parts") or []
    if len(parts) != 1 or len(v1_parts) != 1 or not parts[0].get("tokens"):
        return False
    tokens = parts[0]["tokens"]
    if parts[0].get("sentence") != "".join(t.get("text") or "" for t in tokens):
        return False
    spec = "".join(t.get("text") or "" for t in tokens if t.get("segment") in _SPEC_SEGMENTS)
    texts = _texts(v1, eq.envelope_paths(row))
    return bool(texts) and all(text == spec for text in texts) and _clauses(v1_parts[0], parts[0])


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


def _squeezed(text: str) -> str:
    return "".join(text.split())


def _plans(v1: Mapping[str, Any]) -> list[list[Mapping[str, Any]]]:
    """v1's sentence plans: the answer's, then each part's, a no_data part's being the plan
    of the reading it elected where it elected one (v2 states that reading), and its own where
    it flags the nearest reading and elected none."""
    plans = [v1.get("sentence_plan") or []]
    plans += [_part_plan(part) for part in v1.get("parts") or []]
    return [[t for t in plan if isinstance(t, Mapping)] for plan in plans]


def _elected_reading(part: Mapping[str, Any]) -> Mapping[str, Any]:
    """The reading a no_data part elected and flags, empty where it elected none: a refusal
    with no `elected_count` flags the nearest reading, which v2 leaves out of the part."""
    nd = part.get("no_data") or {}
    return (nd.get("flagged_match") or {}) if nd.get("elected_count") is not None else {}


def _part_plan(part: Mapping[str, Any]) -> list[Any]:
    if elected := _elected_reading(part):
        return (elected.get("resolved") or {}).get("sentence_plan") or []
    return part.get("sentence_plan") or []


def _unquoted(text: str) -> str:
    return _squeezed(text).replace('"', "")


def _tokens(row: Mapping[str, str], v1: Mapping[str, Any], v2: Mapping[str, Any]) -> bool:
    """Spacing and quotes aside, each v2 part's tokens match v1 token by token. A `text`
    token's text is a stretch of one v1 sentence plan (the projection merges adjacent text),
    and any other token's text is a v1 plan token's text. A no_data part that elected a
    reading compares with that reading's plan (`_plans`). Each v1 heading slot's text is a
    token text or a name label of the v2 part it belongs to, and a part with no dataset may
    state it inside a text token. A part's leading token compares its first character
    case-insensitively, since v2 starts each part's sentence with a capital that v1 lowers
    mid-sentence. A definite part paired with a definite v1 part closes with its own
    departures and assumptions (`_clauses`), which a folded v1 envelope plan states once
    across the parts it folds, so its clause tokens are judged by that relation alone."""
    plans = _plans(v1)
    known = {_squeezed(t.get("text") or "") for plan in plans for t in plan}
    stretches = [_unquoted("".join(t.get("text") or "" for t in plan)) for plan in plans]
    parts, v1_parts = v2.get("parts") or [], v1.get("parts") or []
    for index, part in enumerate(parts):
        own = v1_parts[index] if len(v1_parts) == len(parts) else None
        closed = own is not None and _both_definite(own, part)
        if closed and not _clauses(own, part):
            return False
        leading = True
        for token in part.get("tokens") or []:
            if closed and token.get("segment") in _CLAUSE_RANK:
                continue
            text = _squeezed(token.get("text") or "")
            if not text:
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


def _both_definite(v1_part: Mapping[str, Any], v2_part: Mapping[str, Any]) -> bool:
    return v1_part.get("status") == "definite" and v2_part.get("status") == "definite"


def _initial_cases(text: str) -> set[str]:
    """`text` with its first character in either case."""
    return {text, text[:1].lower() + text[1:], text[:1].upper() + text[1:]}


def _states(part: Mapping[str, Any], slot: str) -> bool:
    """Whether a v2 part states a v1 heading slot: as a token's text or a name's label, the
    part's leading token's text with its first character in either case, or inside a text
    token when the part names no dataset."""
    tokens = part.get("tokens") or []
    leading = next((text for t in tokens if (text := _squeezed(t.get("text") or ""))), "")
    if leading and slot in _initial_cases(leading):
        return True
    if any(_squeezed(n.get("label") or "") == slot for n in part.get("names") or []):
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


def _unit_basis_unserved(
    row: Mapping[str, str], v1: Mapping[str, Any], v2: Mapping[str, Any]
) -> bool:
    """Each v1 price basis a part reaches that no v2 unit row's edit sets is one its binding
    cannot serve. A basis a unit request reaches is one the conversion states no year of
    in the served currency (no conversion, no such currency, no years at that basis, or at
    constant prices no base year), or an unavailable v2 unit row, labelled by that basis,
    states route 5's refusal. A basis an alternative measure reaches is an unavailable v2
    unit row with that measure's label."""
    for a, b in _pairs(v1, v2):
        resolved = _resolved_of(a)
        rows = [
            alt
            for alt in b.get("alternatives") or []
            if alt.get("relation") == "scope" and alt.get("axis") == "unit"
        ]
        set_prices = {
            (((alt.get("edit") or {}).get("set") or {}).get("unit") or {}).get("prices")
            for alt in rows
        }
        refused = {alt.get("label") or "" for alt in rows if alt.get("available") is False}
        measures = {
            m.get("label")
            for m in resolved.get("alternative_measures") or []
            if m.get("axis") == "unit"
        }
        conversion = resolved.get("unit_conversion") or {}
        code = ((resolved.get("facets") or {}).get("unit") or {}).get("currency")
        currency = next(
            (c for c in conversion.get("currencies") or [] if c.get("code") == code), {}
        )
        for route in resolved.get("price_bases") or []:
            prices, via = route.get("prices"), route.get("via")
            if via == "served" or prices in set_prices:
                continue
            if via == "alternative":
                if not measures & refused:
                    return False
                continue
            converts = currency.get(f"{prices}_years") is not None and (
                prices == "current"
                or None
                not in (
                    currency.get("base_year_min"),
                    currency.get("base_year_max"),
                    conversion.get("default_base_year"),
                )
            )
            if converts and not any(label.startswith(prices.title()) for label in refused):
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


def _v2_paths(row: Mapping[str, str]) -> list[str]:
    return [p.strip() for p in row["v2_path"].split("|") if p.strip()]


def _no_home(row: Mapping[str, str], v1: Mapping[str, Any], v2: Mapping[str, Any]) -> bool:
    """The v2 side holds nothing at any of the row's v2 paths, so the member has no home in the
    answer and v2 states nothing in its place."""
    return not any(
        value not in (None, "", [], {}) for p in _v2_paths(row) for _, _, value in eq.walk(v2, p)
    )


def _resolved_of(part: Mapping[str, Any]) -> Mapping[str, Any]:
    """The resolved Spec a v1 part states: its own, else the reading its refusal elected."""
    spec = part.get("spec") or _elected_reading(part)
    return spec.get("resolved") or {}


def _role_count_places(
    row: Mapping[str, str], v1: Mapping[str, Any], v2: Mapping[str, Any]
) -> bool:
    """Each v2 part's coverage `places` counts the recipients or places of its rows. Where the
    v1 part names one, and no group on that side, it is the v1 headline's count of the roles
    other than the provider, or 1 where v1 states no count. Elsewhere it is absent: the rows
    are of providers alone, or the headline's count is of one year and other years can hold
    more. The breadth dimensions also count providers, sources, observations and variables,
    and route 7 states the counts per role."""
    pairs = _pairs(v1, v2)
    for a, b in pairs:
        resolved = _resolved_of(a)
        entities = resolved.get("entities") or []
        named = {e["ref"] for e in entities if e.get("role") != "origin"}
        groups = set(resolved.get("entity_groups") or {}) - {"origin"}
        counts = (resolved.get("headline") or {}).get("role_counts") or {}
        counted = [n for role, n in counts.items() if role != "financingProvider"]
        stated = max(counted, default=1) if len(named) == 1 and not groups else None
        if (b.get("coverage") or {}).get("places") != stated:
            return False
    return bool(pairs)


def _active_scope(row: Mapping[str, str], v1: Mapping[str, Any], v2: Mapping[str, Any]) -> bool:
    """For each v1 scope choice, the label of its active option is the label of an active
    v2 `scope` alternative on that axis, and v2 marks no other option of the axis active."""
    pairs = _pairs(v1, v2)
    for a, b in pairs:
        active: dict[str, set[str]] = {}
        for alt in b.get("alternatives") or []:
            if alt.get("relation") == "scope" and alt.get("active"):
                active.setdefault(alt.get("axis") or "", set()).add(alt.get("label") or "")
        for choice in (_resolved_of(a).get("scope_choices") or {}).get("choices") or []:
            labels = {o.get("option_id"): o.get("label") for o in choice.get("options") or []}
            if choice.get("active") is None:
                continue
            label = labels.get(choice["active"]) or choice["active"]
            if active.get(choice.get("axis") or "") != {label}:
                return False
    return bool(pairs)


def _in_v1_order(row: Mapping[str, str], v1: Mapping[str, Any], v2: Mapping[str, Any]) -> bool:
    """Each v2 part's candidates name its v1 part's candidate Specs, in v1's order (the
    order `ordering` names), up to the candidate cap."""
    pairs = _pairs(v1, v2)
    for a, b in pairs:
        specs = [eq._spec_id(s) for s in (a.get("candidates") or {}).get("specs") or []]
        ids = [(c.get("dataset") or {}).get("id") for c in b.get("candidates") or []]
        if not specs or ids != specs[: eq.CAPS["candidates"]]:
            return False
    return bool(pairs)


def _stated_where_v1_states(
    row: Mapping[str, str], v1: Mapping[str, Any], v2: Mapping[str, Any]
) -> bool:
    """Spacing aside, each v1 text of the row is inside a v2 text at the row's v2 path
    exactly when it is inside the v1 part's words: its question or its sentence (its plan or
    its Spec's, rendered or not). v2 states the words v1 states."""
    pairs = _pairs(v1, v2)
    for a, b in pairs:
        res = _resolved_of(a)
        plans = [_part_plan(a), res.get("sentence_plan") or []]
        sentence = "|".join(
            [_squeezed("".join(t.get("text") or "" for t in plan if t)) for plan in plans]
            + [_squeezed(a.get(k) or "") for k in ("rendered_sentence", "variable_text")]
            + [_squeezed(res.get("rendered_sentence") or "")]
        )
        found = [
            _squeezed(text)
            for p in _v2_paths(row)
            for _, _, leaf in eq.walk({"parts": [b]}, p)
            for item in (leaf if isinstance(leaf, list) else [leaf])
            if (text := eq._text_of(item))
        ]
        for text in _texts({"parts": [a]}, eq.envelope_paths(row)):
            said = _squeezed(text)
            if (said in sentence) != any(said in f for f in found):
                return False
    return bool(pairs)


def _dropped_group(row: Mapping[str, str], v1: Mapping[str, Any], v2: Mapping[str, Any]) -> bool:
    """Each group the v1 part's parse names (`entry.entity_groups`) that its resolved Spec
    keeps (by ref or group id) is named in v2 as its words name it: by the group's
    published total, else the group's node (`group_node`: its graph node, else its registry
    id), else by each of the group's resolved members. Each name that states a `member_of`
    states the node of the group its entity's role resolved. A group the resolution dropped
    is no v2 name's node."""
    from dfo_apis.v2.answer.projection import group_node

    pairs = _pairs(v1, v2)
    for a, b in pairs:
        res = _resolved_of(a)
        resolved = {
            role: g
            for role, g in (res.get("entity_groups") or {}).items()
            if isinstance(g, Mapping)
        }
        nodes = {n.get("node") for n in b.get("names") or [] if n.get("node")}
        member_of = {
            e.get("ref"): group_node(resolved[e["role"]])
            for e in res.get("entities") or []
            if e.get("role") in resolved
        }
        for name in b.get("names") or []:
            if "member_of" in name and name["member_of"] != member_of.get(name.get("node")):
                return False
        for group in ((a.get("entry") or {}).get("entity_groups") or {}).values():
            if not isinstance(group, Mapping):
                continue
            ids = {ref for ref in (group.get("ref"), group.get("group_id")) if ref}
            kept = next(
                (
                    (role, g)
                    for role, g in resolved.items()
                    if ids & {g.get("ref"), g.get("group_id")}
                ),
                None,
            )
            if kept is None:
                if ids & nodes:
                    return False
                continue
            role, g = kept
            if named := g.get("total") or group_node(g):
                if named not in nodes:
                    return False
                continue
            members = {e.get("ref") for e in res.get("entities") or [] if e.get("role") == role}
            if not members or not members <= nodes:
                return False
    return bool(pairs)


def _source_edit(row: Mapping[str, str], v1: Mapping[str, Any], v2: Mapping[str, Any]) -> bool:
    """Each v1 source that posts a request is a v2 `source` scope alternative on its key,
    unless v1 lists more sources than the cap of a scope axis. The alternative carries an
    edit exactly when the request's identity for the part differs from the part's
    definition in the provenance facet alone, and that edit sets the source's key as the
    provenance of the v1 part's dataset. A request that changes more is a new question,
    which route 7's options post."""
    pairs = _pairs(v1, v2)
    for a, b in pairs:
        spec = a.get("spec") or {}
        identity = (spec.get("definition") or {}).get("identity") or {}
        offered = {
            alt.get("node"): alt
            for alt in b.get("alternatives") or []
            if alt.get("relation") == "scope" and alt.get("axis") == "source"
        }
        sources = a.get("sources") or []
        for source in sources:
            if not source.get("request") or source.get("current"):
                continue
            alt = offered.get(source.get("key"))
            if alt is None:
                if len(sources) <= eq.CAPS["scope"]:
                    return False
                continue
            entries = source["request"].get("entries") or []
            index = b.get("index") or 0
            target = (entries[index] if index < len(entries) else {}).get("identity") or {}
            edit = alt.get("edit")
            if _provenance_alone(identity, target) != (edit is not None):
                return False
            facets = ((edit or {}).get("set") or {}).get("facets") or {}
            if edit is not None and (
                edit.get("base") != spec.get("spec_id")
                or facets.get("provenance") != source.get("key")
            ):
                return False
    return bool(pairs)


def _provenance_alone(identity: Mapping[str, Any], target: Mapping[str, Any]) -> bool:
    """Whether two identities differ in their provenance facet and nothing else."""
    differ = {k for k in identity.keys() | target.keys() if identity.get(k) != target.get(k)}
    if differ != {"facets"}:
        return False
    before, after = identity.get("facets") or {}, target.get("facets") or {}
    return {k for k in before.keys() | after.keys() if before.get(k) != after.get(k)} == {
        "provenance"
    }


_FACET_KIND = {"provenance": "source", "unit": "unit", "measurementMethod": "method"}
"""The v2 name kind of each v1 facet axis."""


def _facet_basis(row: Mapping[str, str], v1: Mapping[str, Any], v2: Mapping[str, Any]) -> bool:
    """Each v1 facet's basis against the v2 names of its kind: the source facet is `bound`
    exactly when an `asked` source name holds the served provenance; a unit or method
    facet's basis maps through the row's `map` onto a role of a name of its kind, and a
    facet with no name of its kind is stated by no name."""
    table = eq.parse_map(row.get("map") or "")
    pairs = _pairs(v1, v2)
    for a, b in pairs:
        names = b.get("names") or []
        for axis, facet in (_resolved_of(a).get("facets") or {}).items():
            if not isinstance(facet, Mapping) or not facet.get("basis"):
                continue
            kind = _FACET_KIND.get(axis)
            roles = {n.get("origin") for n in names if n.get("kind") == kind}
            if kind == "source":
                asked = any(
                    n.get("kind") == "source"
                    and n.get("origin") == "asked"
                    and n.get("node") == facet.get("ref")
                    for n in names
                )
                if (facet["basis"] == "bound") != asked:
                    return False
            elif roles and not table.get(facet["basis"], frozenset()) & roles:
                return False
    return bool(pairs)


# ---------------------------------------------------------------- the readings of a name

READINGS = "reading_failures"
"""The key under which `judge` hands the reading failures to the checks, on the v1 side of
a pair: a candidates part's list on its one-part pair, every such part's list by part index
on the whole pair."""

_CANDIDATE_HOMES = (
    "parts[].dataset.",
    "parts[].sentence",
    "parts[].assumptions[]",
    "parts[].warnings[]",
)
"""The v2 paths of a definite part that a candidate states: its dataset, sentence,
assumptions and warnings."""


def _candidate_rows() -> list[dict[str, str]]:
    """The compared part rows whose v2 paths a candidate states."""
    return [
        row
        for row in compared_rows()
        if _in_parts(row) and all(p.startswith(_CANDIDATE_HOMES) for p in _v2_paths(row))
    ]


def _ambiguous_groups(part: Mapping[str, Any]) -> list[list[Mapping[str, Any]]]:
    """The re-asks of an `entity_ambiguous` v1 part, one list per ambiguous name in query
    order (`NoData.options` by `entity_choice`), each in resolver order."""
    nd = part.get("no_data") or {}
    if part.get("status") != "no_data" or nd.get("reason") != "entity_ambiguous":
        return []
    groups: dict[int, list[Mapping[str, Any]]] = {}
    for option in nd.get("options") or []:
        if option.get("entity_choice") is not None:
            groups.setdefault(option["entity_choice"], []).append(option)
    return [groups[k] for k in sorted(groups)]


def reask_key(query: Mapping[str, Any]) -> str:
    """The key of a re-ask: its parsed input as the engine reads it, without unset
    members."""
    from dfo_apis.search.models.doors.request import ParsedInput

    parsed = ParsedInput.model_validate(query).model_dump(mode="json", exclude_none=True)
    return json.dumps(parsed, sort_keys=True)


@dataclass(slots=True)
class _Readings:
    """What v1 answered to the re-asks of one ambiguous part: each definite one-part answer
    in reading order, the number of readings the names have, and whether a reading the cap
    admits has no answer (cut by the deadline, or failed)."""

    answers: list[Mapping[str, Any]] = field(default_factory=list)
    total: int = 0
    cut: bool = False


def _readings(
    part: Mapping[str, Any], reasks: Mapping[str, Mapping[str, Any]], cap: int
) -> _Readings:
    """v1's own answers to the re-asks of `part`, read as route 4 reads them: the first
    name's choices in resolver order, each with as many of the later names' readings as the
    cap leaves it, a re-ask that asks a later name again reading that name in turn."""
    groups = _ambiguous_groups(part)
    out = _Readings(total=math.prod(len(g) for g in groups))

    def read(groups: Sequence[Sequence[Mapping[str, Any]]], budget: int) -> None:
        first, rest = groups[0], groups[1:]
        per_choice = math.prod(len(g) for g in rest)
        for i, option in enumerate(first):
            share = min(per_choice, budget - i * per_choice)
            if share <= 0:
                break
            answer = reasks.get(reask_key(option.get("data_query") or {})) or {}
            body = answer.get("v1")
            if not isinstance(body, Mapping):
                out.cut = True
                continue
            parts = body.get("parts") or []
            if body.get("kind") != "resolution" or len(parts) != 1:
                continue
            if parts[0].get("status") == "definite":
                out.answers.append(body)
            elif rest and (later := _ambiguous_groups(parts[0])):
                read(later, share)

    if groups:
        read(groups, cap)
    return out


def reading_failures(
    v1: Mapping[str, Any],
    index: int,
    v2_part: Mapping[str, Any],
    reasks: Sequence[Mapping[str, Any]] | None,
    entries: Sequence[Entry],
) -> list[dict[str, Any]]:
    """How the candidates of v2 part `v2_part` fail to be v1's own answers to the re-asks of
    v1 part `index`: each candidate, as a one-part definite answer, against v1's answer to
    its reading through the register rows a candidate states (an entry of scope `candidate`
    approving a difference), the candidate count and total, and `partial`, which is set
    exactly when a reading was cut or v1 timed out. Empty when every candidate holds."""
    from dfo_apis.v2.answer.projection import MAX_CANDIDATES, MAX_CANDIDATES_ALONE

    if reasks is None:
        return [{"name": "reasks", "detail": "the pair holds no re-asks"}]
    parts = v1.get("parts") or []
    cap = MAX_CANDIDATES_ALONE if len(parts) == 1 else MAX_CANDIDATES
    by_key = {json.dumps(r["input"], sort_keys=True): r for r in reasks}
    readings = _readings(parts[index], by_key, cap)
    distinct: list[Mapping[str, Any]] = []
    seen: set[str | None] = set()
    for answer in readings.answers:
        spec_id = eq._spec_id((answer["parts"][0]).get("spec"))
        if spec_id not in seen:
            seen.add(spec_id)
            distinct.append(answer)
    expected = distinct[:cap]
    candidates = v2_part.get("candidates") or []
    out: list[dict[str, Any]] = []
    if len(candidates) != len(expected):
        out.append({"name": "candidates", "v1": len(expected), "v2": len(candidates)})
    if v2_part.get("candidates_total") != readings.total:
        out.append(
            {
                "name": "candidates_total",
                "v1": readings.total,
                "v2": v2_part.get("candidates_total"),
            }
        )
    timed_out = bool((v1.get("diagnostics") or {}).get("timed_out"))
    if bool(v2_part.get("partial")) != (readings.cut or timed_out):
        out.append(
            {"name": "partial", "v1": readings.cut or timed_out, "v2": v2_part.get("partial")}
        )
    for number, (answer, candidate) in enumerate(zip(expected, candidates, strict=False)):
        one = {"parts": [{"index": 0, "status": "definite"} | _candidate_members(candidate)]}
        for row in _candidate_rows():
            if eq.outcome(row, answer, one)[0] != "different":
                continue
            difference = Difference(row["member"], 0, candidate=True)
            if not any(
                _approves_row(e, difference, ["definite"], ["definite"], (answer, one))
                for e in entries
            ):
                out.append({"name": row["member"], "candidate": number})
    return out


def _candidate_members(candidate: Mapping[str, Any]) -> dict[str, Any]:
    return {
        k: candidate[k]
        for k in ("dataset", "sentence", "assumptions", "warnings")
        if k in candidate
    }


def _readings_judged(row: Mapping[str, str], v1: Mapping[str, Any], v2: Mapping[str, Any]) -> bool:
    """Every candidate of the part is v1's own answer to its reading (`reading_failures`),
    which `judge` found for this part."""
    return v1.get(READINGS) == []


def _partial_cut(row: Mapping[str, str], v1: Mapping[str, Any], v2: Mapping[str, Any]) -> bool:
    """Each v2 part is `partial` exactly when v1 timed out or, for a candidates part judged
    by its readings, a reading was cut (`reading_failures` finds no `partial` failure)."""
    readings = v1.get(READINGS) or {}
    timed_out = bool((v1.get("diagnostics") or {}).get("timed_out"))
    for index, part in enumerate(v2.get("parts") or []):
        if index in readings:
            if any(f["name"] in ("partial", "reasks") for f in readings[index]):
                return False
        elif bool(part.get("partial")) != timed_out:
            return False
    return True


def _answer_status(row: Mapping[str, str], v1: Mapping[str, Any], v2: Mapping[str, Any]) -> bool:
    """v2's answer status is its parts' one status, else `mixed`, and each v2 part has its
    v1 part's status except a part judged by its readings, which is `candidates`."""
    readings = v1.get(READINGS) or {}
    parts = v2.get("parts") or []
    statuses = {p.get("status") for p in parts}
    if not parts or v2.get("status") != (statuses.pop() if len(statuses) == 1 else "mixed"):
        return False
    for index, (a, b) in enumerate(_pairs(v1, v2)):
        expected = "candidates" if index in readings else a.get("status")
        if b.get("status") != expected:
            return False
    return len(parts) == len(v1.get("parts") or [])


def _problem_code(row: Mapping[str, str], v1: Mapping[str, Any], v2: Mapping[str, Any]) -> bool:
    """v1 answers a problem, and v2 answers one unsupported part refused with its code."""
    parts = v2.get("parts") or []
    return (
        bool(v1.get("code"))
        and len(parts) == 1
        and parts[0].get("status") == "unsupported"
        and (parts[0].get("refusal") or {}).get("code") == v1["code"]
    )


def _own_echo(row: Mapping[str, str], v1: Mapping[str, Any], v2: Mapping[str, Any]) -> bool:
    """Each side echoes its own posted question: every v1 text at the row's paths is v1's
    `query_echo.raw_query`, and v2's question is v1's raw query for a free-text question,
    else the v1 parts' texts joined as route 4 joins a parts body's texts
    (`request_map.question_text`), since a parts body posts no raw query."""
    from dfo_apis.v2.answer.request_map import PART_TEXT_SEPARATOR

    echo = v1.get("query_echo") or {}
    texts = _texts(v1, eq.envelope_paths(row))
    if not texts or any(text != echo.get("raw_query") for text in texts):
        return False
    if echo.get("entry_path") == "parsed":
        asked = PART_TEXT_SEPARATOR.join(
            p.get("variable_text") or "" for p in v1.get("parts") or []
        )
    else:
        asked = echo.get("raw_query")
    return v2.get("question") == asked


BASE = "route_4_base"
"""The key under which `judge` marks, on the v1 side of each pair it hands the checks, a case
route 4 answers from a `base` body: it describes the stored definition, posting no words."""

_CLOSEST = "closest_match"


def _departures(part: Mapping[str, Any], *, v1: bool) -> list[tuple[Any, Any, Any]]:
    """A part's departures as (code, served, detail): v1's `shown` and `text`, v2's `served`
    and `detail`."""
    served, detail = ("shown", "text") if v1 else ("served", "detail")
    return [(d.get("code"), d.get(served), d.get(detail)) for d in part.get("departures") or []]


def _plan_or_text(value: object) -> str | None:
    """A sentence at a v1 path: the string itself, or a sentence plan's token texts joined."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(t.get("text") or "" for t in value if isinstance(t, Mapping))
    return None


def _describe_states_no_closest_match(
    row: Mapping[str, str], v1: Mapping[str, Any], v2: Mapping[str, Any]
) -> bool:
    """On a route 4 `base` case alone (`BASE`), each v1 part states a `closest_match`
    departure that its v2 part leaves out, every other departure being the same by code,
    served value and detail. Every v1 sentence at the row's paths, the rendered sentence
    or the sentence plan's texts joined, is v2's answer sentence with each such
    departure's clause, a space and its text, added once. A part row (`Departure.*`)
    reads the departures alone."""
    pairs = _pairs(v1, v2)
    if not v1.get(BASE) or not pairs:
        return False
    clauses: list[str] = []
    for a, b in pairs:
        left, right = _departures(a, v1=True), _departures(b, v1=False)
        closest = [d for d in left if d[0] == _CLOSEST]
        if not closest or [d for d in left if d[0] != _CLOSEST] != right:
            return False
        clauses += [f" {text}" for _, _, text in closest]
    if _in_parts(row):
        return True
    sentence = v2.get("sentence") or ""
    texts = [
        text
        for path in eq.envelope_paths(row)
        for _, _, leaf in eq.walk(v1, path)
        if (text := _plan_or_text(leaf)) is not None
    ]
    for text in texts:
        for clause in clauses:
            if clause not in text:
                return False
            text = text.replace(clause, "", 1)
        if text != sentence:
            return False
    return bool(texts)


_WHOLE_TOTAL = "whole_total_read"

_OPEN_ROLES_WAY_BACK = re.compile(
    r"(?P<stated>(?:You asked for (?P<asked>.+?)\. |(?!You asked for )).+"
    r" To list each (?P<noun>[^,]+), )"
    r"search again with open_roles \['(?P=noun)'\](?(asked) in place of (?P=asked))\."
)
"""A v1 `whole_total_read` that ends with the `/api` member listing each party: `open_roles`,
in place of the words asked where the text opens with them. `stated` is all before it."""

_EDIT_WAY_BACK = "use the edit offered with this note."


def _edits_offered(v1: Mapping[str, Any], v2: Mapping[str, Any]) -> dict[str, str]:
    """Each v1 `whole_total_read` text that ends with `open_roles`, with the text v2 states at
    the same place in the part's departures: the same up to that ending, then
    `_EDIT_WAY_BACK`, on a departure that has the edit."""
    texts: dict[str, str] = {}
    for a, b in _pairs(v1, v2):
        left, right = a.get("departures") or [], b.get("departures") or []
        if len(left) != len(right):
            continue
        for old, new in zip(left, right, strict=True):
            way_back = _OPEN_ROLES_WAY_BACK.fullmatch(old.get("text") or "")
            if (
                old.get("code") == new.get("code") == _WHOLE_TOTAL
                and way_back is not None
                and new.get("detail") == way_back["stated"] + _EDIT_WAY_BACK
                and new.get("edit")
            ):
                texts[old["text"]] = new["detail"]
    return texts


def _with_edits_offered(stated: Mapping[str, Any], texts: Mapping[str, str]) -> dict[str, Any]:
    """A v1 envelope or part with each departure text in `texts` replaced in its
    `whole_total_read` departures, its sentence and its sentence plan."""

    def restated(text: str) -> str:
        for old, new in texts.items():
            text = text.replace(old, new)
        return text

    out = dict(stated)
    if out.get("rendered_sentence"):
        out["rendered_sentence"] = restated(out["rendered_sentence"])
    if out.get("sentence_plan"):
        out["sentence_plan"] = [
            {**token, "text": restated(token.get("text") or "")} for token in out["sentence_plan"]
        ]
    if out.get("departures"):
        out["departures"] = [
            {**d, "text": texts.get(d.get("text"), d.get("text"))}
            if d.get("code") == _WHOLE_TOTAL
            else d
            for d in out["departures"]
        ]
    if out.get("parts"):
        out["parts"] = [_with_edits_offered(part, texts) for part in out["parts"]]
    return out


def _whole_total_names_edit(
    row: Mapping[str, str], v1: Mapping[str, Any], v2: Mapping[str, Any]
) -> bool:
    """A `whole_total_read` departure names the edit v2 offers where v1 names `open_roles`
    (`_edits_offered`), and with that one ending replaced in v1 the row holds equal, or
    differs only as the check of its own entry approves: a part's sentence that closes with
    its clauses (`_spec_sentence`), or tokens per part (`_tokens`)."""
    texts = _edits_offered(v1, v2)
    if not texts:
        return False
    restated = _with_edits_offered(v1, texts)
    if eq.outcome(row, restated, v2)[0] != "different":
        return True
    own = {"ResolvedSpec.rendered_sentence": _spec_sentence, "SentenceToken.text": _tokens}
    check = own.get(row["member"])
    return check is not None and check(row, restated, v2)


_MEASURE_SHAPE = ("population_type", "measured_property")
"""The shape members a measure axis value states; the slots on its other axes state the rest."""


def _outside_measure(identity: Mapping[str, Any], axes: Collection[str]) -> dict[str, Any]:
    """`identity` without what its measure states: the shape's population type and measured
    property, and the slots on `axes`, the measure axes."""
    shape = {k: v for k, v in (identity.get("shape") or {}).items() if k not in _MEASURE_SHAPE}
    slots = [slot for slot in identity.get("slots") or [] if slot.get("property") not in axes]
    return {**identity, "shape": shape, "slots": slots}


def _held_basis(identity: Mapping[str, Any]) -> MeasureBasis | None:
    """The declared measure basis (`BASIS_MEASURES`) a v1 identity counts on, as
    `scope.axes.basis.held_measure` reads one: its shape's population type and measured
    property, with the netting basis its slots bind. None when it counts on none."""
    from dfo_data_tools.indexes.code_index.model.scope_conventions import (
        BASIS_MEASURES,
        NETTING_BASIS_SLOT,
    )

    shape = identity.get("shape") or {}
    netting = next(
        (
            (slot.get("binding") or {}).get("ref")
            for slot in identity.get("slots") or []
            if slot.get("property") == NETTING_BASIS_SLOT
            and (slot.get("binding") or {}).get("state") == "value"
        ),
        None,
    )
    held = (shape.get("population_type"), shape.get("measured_property"), netting)
    return next(
        (
            m.basis
            for m in BASIS_MEASURES
            if (m.population_type, m.measured_property, m.netting_basis) == held
        ),
        None,
    )


def _on_basis_alone(alternative: Mapping[str, Any], served: Mapping[str, Any]) -> str | None:
    """The measure-basis option id of v1 `alternative`, an alternative measure of the v1 Spec
    `served`, when it counts on a declared measure basis (`_held_basis`) and differs from the
    served measure's identity on its measure axes alone: entities, facets, window,
    measurement qualifier and every other slot equal. None otherwise."""
    identity = (alternative.get("definition") or {}).get("identity") or {}
    own = ((served.get("definition") or {}).get("identity")) or {}
    axes = {
        value.get("axis")
        for values in (
            alternative.get("measure_axis_values"),
            (served.get("resolved") or {}).get("measure_axis_values"),
        )
        for value in values or []
    }
    basis = _held_basis(identity)
    if basis is None or _outside_measure(identity, axes) != _outside_measure(own, axes):
        return None
    from dfo_apis.search.scope.vocabulary import measure_basis_option_id

    return measure_basis_option_id(basis)


def _names_measure(label: str, option: Mapping[str, Any]) -> bool:
    """Whether v2 scope alternative `option` names the measure a v1 alternative labelled
    `label` names: its label is that label, alone or followed by the unit after a comma."""
    stated = option.get("label") or ""
    return bool(label) and (stated == label or stated.startswith(f"{label}, "))


def _measure_as_basis(row: Mapping[str, str], v1: Mapping[str, Any], v2: Mapping[str, Any]) -> bool:
    """Each v1 alternative measure on a basis alone (`_on_basis_alone`) is the inactive v2
    `measure_basis` scope alternative whose id is its basis option and whose label names it
    (`_names_measure`), available exactly when the v1 measure serves rows (a measure whose
    rows v1 did not count fails). With those left out, the v1 part's other alternative
    measures hold the row equal to v2's measure alternatives. A described part lists its
    measure-basis choice, which a fresh answer lists too, and the choice is its one route to
    such a measure."""
    pairs = _pairs(v1, v2)
    if len(pairs) != 1:
        return False
    a, b = pairs[0]
    spec = a.get("spec") or {}
    alternatives = (spec.get("resolved") or {}).get("alternative_measures") or []
    basis = {
        index: option_id
        for index, alt in enumerate(alternatives)
        if (option_id := _on_basis_alone(alt, spec)) is not None
    }
    if not basis or len(set(basis.values())) != len(basis):
        return False
    options = {
        alt.get("id"): alt
        for alt in b.get("alternatives") or []
        if alt.get("relation") == "scope" and alt.get("axis") == "measure_basis"
    }
    for index, option_id in basis.items():
        rows = alternatives[index].get("served_rows")
        option = options.get(option_id)
        if (
            rows is None
            or option is None
            or not _names_measure(alternatives[index].get("label") or "", option)
            or option.get("active")
            or bool(option.get("available")) != (rows > 0)
        ):
            return False
    rest = [alt for index, alt in enumerate(alternatives) if index not in basis]
    resolved = {**(spec.get("resolved") or {}), "alternative_measures": rest or None}
    kept = {**a, "spec": {**spec, "resolved": resolved}}
    return eq.outcome(row, {"parts": [kept]}, {"parts": [b]})[0] != "different"


def _dropped_warnings(row: Mapping[str, str], v1: Mapping[str, Any], v2: Mapping[str, Any]) -> bool:
    """v1 states a warning whose code `served_warnings.DROPPED` names, and with every such
    warning left out of v1's parts and diagnostics the row holds equal. A v1 warning of any
    other code that v2 lacks still differs."""

    def kept(holder: Mapping[str, Any]) -> dict[str, Any]:
        warnings = holder.get("warnings") or []
        return {**holder, "warnings": [w for w in warnings if w.get("code") not in DROPPED]}

    parts = v1.get("parts") or []
    diagnostics = v1.get("diagnostics") or {}
    if not any(
        w.get("code") in DROPPED
        for holder in (*parts, diagnostics)
        for w in holder.get("warnings") or []
    ):
        return False
    served = {**v1, "parts": [kept(p) for p in parts], "diagnostics": kept(diagnostics)}
    return eq.outcome(row, served, v2)[0] != "different"


CHECKS: dict[str, Callable[[Mapping[str, str], Mapping[str, Any], Mapping[str, Any]], bool]] = {
    "contained": _contained,
    "in_detail": _in_detail,
    "spec_sentence": _spec_sentence,
    "capped": _capped,
    "axis_capped": _axis_capped,
    "tokens": _tokens,
    "catalogue_place": _catalogue_place,
    "declined_place": _declined_place,
    "download_rows": _download_rows,
    "served_provenance": _served_provenance,
    "gate_code": _gate_code,
    "unit_choices": _unit_choices,
    "unit_basis_unserved": _unit_basis_unserved,
    "years": _years,
    "no_home": _no_home,
    "role_count_places": _role_count_places,
    "active_scope": _active_scope,
    "in_v1_order": _in_v1_order,
    "stated_where_v1_states": _stated_where_v1_states,
    "dropped_group": _dropped_group,
    "source_edit": _source_edit,
    "facet_basis": _facet_basis,
    "readings": _readings_judged,
    "partial_cut": _partial_cut,
    "answer_status": _answer_status,
    "problem_code": _problem_code,
    "own_echo": _own_echo,
    "describe_states_no_closest_match": _describe_states_no_closest_match,
    "measure_as_basis": _measure_as_basis,
    "dropped_warnings": _dropped_warnings,
    "whole_total_names_edit": _whole_total_names_edit,
}
"""The checks a row entry can name: on the one-part pair a row differs on (the whole pair
for an answer-level row), whether the difference is the one the entry approves."""


def _scope_of(difference: Difference) -> str:
    if difference.candidate:
        return "candidate"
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
    if entry.kind != "row" or difference.name not in entry.names:
        return False
    if _scope_of(difference) not in entry.scope:
        return False
    if not _matches_parts(entry, v1_kinds, v2_kinds):
        return False
    return CHECKS[entry.check](_ROWS[difference.name], *pair)


@dataclass(slots=True)
class Judged:
    """One pair's verdict, the entries that approved its differences, each difference with
    the entry that approves it (`approved`), and the differences no entry approves.

    An approved difference is `{name, part, entry}`, `part` None for an answer-level row."""

    verdict: Verdict
    entries: list[str] = field(default_factory=list)
    unapproved: list[dict[str, Any]] = field(default_factory=list)
    approved: list[dict[str, Any]] = field(default_factory=list)


_ROWS = {row["member"]: row for row in eq.load_register()}


def _reading_failures_by_part(
    v1: Mapping[str, Any],
    v2: Mapping[str, Any],
    entries: Sequence[Entry],
    reasks: Sequence[Mapping[str, Any]] | None,
) -> dict[int, list[dict[str, Any]]]:
    """`reading_failures` for each v1 `entity_ambiguous` part that v2 answers with
    candidates, by part index."""
    return {
        index: reading_failures(v1, index, b, reasks, entries)
        for index, (a, b) in enumerate(_pairs(v1, v2))
        if part_kind(a) == "no_data:entity_ambiguous" and b.get("status") == "candidates"
    }


def judge(
    v1: Mapping[str, Any],
    v2: Mapping[str, Any],
    entries: Sequence[Entry],
    *,
    reasks: Sequence[Mapping[str, Any]] | None = None,
    base: bool = False,
) -> Judged:
    """The verdict on one pair against the approved list's row entries. A row difference
    needs one entry that approves it. An entry approves only differences of its scope
    (`SCOPES`): a part's difference when that part matches its parts, an answer-level row
    when every part does.

    A v1 `entity_ambiguous` part that v2 answers with candidates is judged reading by
    reading against v1's own answers to its re-asks, `reasks` (`{input, v1}` per re-ask v1
    answered, `{input, error}` per one that failed): each failure `reading_failures` finds
    is unapproved, and the `readings` check approves the part's own differences only when
    there is none. `base` marks a case route 4 answers from a `base` body, which the checks
    read under `BASE`."""
    found = differences(v1, v2)
    v1_parts, v2_parts = v1.get("parts") or [], v2.get("parts") or []
    readings = _reading_failures_by_part(v1, v2, entries, reasks)
    if not found and not any(readings.values()):
        return Judged("identical")
    judged = Judged("approved")
    for index, failed in readings.items():
        for failure in failed:
            judged.verdict = "unapproved"
            judged.unapproved.append({"kind": "reading", "part": index} | failure)

    for difference in found:
        index = difference.part
        if index is None:
            v1_kinds = [part_kind(p) for p in v1_parts] or ["-"]
            v2_kinds = [part_kind(p) for p in v2_parts] or ["-"]
            pair = ({**v1, READINGS: readings, BASE: base}, v2)
        else:
            a = v1_parts[index] if index < len(v1_parts) else None
            b = v2_parts[index] if index < len(v2_parts) else None
            v1_kinds, v2_kinds = [part_kind(a)], [part_kind(b)]
            v1_side: dict[str, Any] = {"parts": [a] if a else [], BASE: base}
            if index in readings:
                v1_side[READINGS] = readings[index]
            pair = (v1_side, {"parts": [b] if b else []})
        approved = next(
            (e for e in entries if _approves_row(e, difference, v1_kinds, v2_kinds, pair)), None
        )
        if approved is not None:
            if approved.id not in judged.entries:
                judged.entries.append(approved.id)
            judged.approved.append({"name": difference.name, "part": index, "entry": approved.id})
            continue
        judged.verdict = "unapproved"
        judged.unapproved.append(
            {
                "kind": "row",
                "name": difference.name,
                "part": index,
                "v1_part": "+".join(v1_kinds),
                "v2_part": "+".join(v2_kinds),
            }
        )
    return judged


# ---------------------------------------------------------------- the keys that may differ

SURFACES = (
    "why_panel",
    "also_available",
    "measure_menu",
    "no_data_callout",
    "digest",
    "confirmations",
)
"""The consumer surfaces a `surface` entry can name: the website's Why panel, its Also
available list, its measure menu and its no-data callout, ai's digest, and the confirmations
the SDK's `fetch` asks."""

KEY_KINDS = frozenset(
    {
        "node",
        "source",
        "assumption",
        "departure",
        "warning",
        "refusal",
        "candidate",
        "nearest",
        "alternate",
        "measure",
        "related",
        "dataset",
        "scope",
        "code",
        "served",
        "asked",
    }
)
"""The kinds of a surface key, `kind:id`: a graph node, a source option by its node, an
assumption, departure, warning or refusal by its code, a candidate or alternative dataset by
its id, an active scope option as `scope:axis:label`, a publisher code by its text, and the
years a part serves as `served:from-to`, or as `asked:from-to` where they read as the years
asked."""

Keys = tuple[list[str], list[str]]


def _asked_source_keys(a: Mapping[str, Any], b: Mapping[str, Any]) -> Keys:
    """Each v2 source name whose role is `asked` or `excluded` and whose node is the ref of
    a v1 restated source of that polarity (`include` or `exclude`), as v2's node."""
    polarity = {"asked": "include", "excluded": "exclude"}
    restated = {
        (s.get("polarity"), s.get("ref"))
        for s in (a.get("restatement") or {}).get("sources") or []
        if isinstance(s, Mapping)
    }
    nodes = {
        n["node"]
        for n in b.get("names") or []
        if n.get("kind") == "source"
        and n.get("node")
        and (polarity.get(n.get("origin") or ""), n["node"]) in restated
    }
    return [], [f"node:{n}" for n in sorted(nodes)]


def _past_the_cap_keys(a: Mapping[str, Any], b: Mapping[str, Any]) -> Keys:
    """The v1 sources past the cap of a scope axis, by key."""
    keys = [s["key"] for s in a.get("sources") or [] if s.get("key")]
    return [f"source:{k}" for k in keys[eq.CAPS["scope"] :]], []


def _derived_flag_keys(a: Mapping[str, Any], b: Mapping[str, Any]) -> Keys:
    """`loose_match` where v2 states it and v1's reading is graded `medium` or `low` with
    data at the place; `expanded_to_children` where every child each such v2 assumption
    names is one a v1 slot expansion added."""
    res = _resolved_of(a)
    out: list[str] = []
    loose = (
        res.get("confidence") in ("medium", "low") and res.get("available_at_place") is not False
    )
    if loose and any(w.get("code") == "loose_match" for w in b.get("warnings") or []):
        out.append("warning:loose_match")
    expanded = {
        g.get("ref")
        for slot in res.get("slots") or []
        for g in (slot.get("expansion") or {}).get("added") or []
    }
    stated = [
        {v.get("id") for v in x.get("value") or []}
        for x in b.get("assumptions") or []
        if x.get("code") == "expanded_to_children"
    ]
    if stated and all(values and values <= expanded for values in stated):
        out.append("assumption:expanded_to_children")
    return [], out


_GAP_DEPARTURES = {
    "measure_not_applied": "unbound",
    "measure_not_recognised": "no_vocabulary",
}


def _gap_departure_keys(a: Mapping[str, Any], b: Mapping[str, Any]) -> Keys:
    """Each departure code v2 states that is a v1 fact v1 states no departure for:
    `measure_not_applied` and `measure_not_recognised` an unbound qualifier of that
    disposition whose words v2 asks, and `stated_choice_not_applied` and
    `carried_choice_not_applied` a dropped scope entry of that code (an entry with no code
    is carried) on the axis it is about. A code is left out when any of its departures is
    no such fact."""
    nd = a.get("no_data") or {}
    qualifiers = {(q.get("disposition"), q.get("text")) for q in nd.get("unbound_qualifiers") or []}
    dropped = {
        (
            item.get("code") or "carried_choice_not_applied",
            f"{(item.get('entry') or {}).get('axis')}:",
        )
        for item in (_resolved_of(a).get("scope_choices") or {}).get("dropped_entries") or []
    }
    stated = {d.get("code") for d in a.get("departures") or []}
    facts: dict[str, bool] = {}
    for departure in b.get("departures") or []:
        code = departure.get("code")
        if code in stated:
            continue
        if code in _GAP_DEPARTURES:
            fact = (_GAP_DEPARTURES[code], departure.get("asked")) in qualifiers
        elif code in ("stated_choice_not_applied", "carried_choice_not_applied"):
            fact = (code, departure.get("about")) in dropped
        else:
            continue
        facts[code] = facts.get(code, True) and fact
    return [], [f"departure:{code}" for code, fact in sorted(facts.items()) if fact]


_COMPONENT_FLAGS = ("sums_components", "splices_components")


def _component_warning_keys(a: Mapping[str, Any], b: Mapping[str, Any]) -> Keys:
    """Each component warning v2 states whose flag v1's `stat_vars` sets:
    `sums_components` and `splices_components`. A code one side states alone gives no key."""
    flags = _resolved_of(a).get("stat_vars") or {}
    stated = {w.get("code") for w in b.get("warnings") or []}
    return [], [f"warning:{c}" for c in _COMPONENT_FLAGS if flags.get(c) is True and c in stated]


def _dropped_warning_keys(a: Mapping[str, Any], b: Mapping[str, Any]) -> Keys:
    """Each warning of the v1 part whose code `served_warnings.DROPPED` names."""
    codes = {w.get("code") for w in a.get("warnings") or []}
    return [f"warning:{code}" for code in sorted(codes & DROPPED.keys())], []


def _requested_window(part: Mapping[str, Any]) -> Mapping[str, Any]:
    """The v1 part's record of the years asked (`entry.identity.requested_window`)."""
    return ((part.get("entry") or {}).get("identity") or {}).get("requested_window") or {}


def _served_span(part: Mapping[str, Any]) -> tuple[int, int] | None:
    """The years an exact v2 coverage serves, `(from, to)`; None for any other coverage."""
    coverage = part.get("coverage") or {}
    start, end = coverage.get("from"), coverage.get("to")
    if coverage.get("kind") != "exact" or not isinstance(start, int) or not isinstance(end, int):
        return None
    return start, end


def _served_year_keys(a: Mapping[str, Any], b: Mapping[str, Any]) -> Keys:
    """The years an exact v2 coverage serves, where v1's exact coverage states no window
    because the question asked no years (no requested window, or `all`) and the years are
    v1's data date range."""
    span = _served_span(b)
    res = _resolved_of(a)
    coverage = res.get("coverage") or {}
    dates = (res.get("stat_vars") or {}).get("data_date_range") or {}
    if (
        span is None
        or coverage.get("kind") != "exact"
        or coverage.get("window")
        or _requested_window(a).get("kind", "all") != "all"
        or (_year_of(dates.get("start")), _year_of(dates.get("end"))) != span
    ):
        return [], []
    return [], [f"served:{span[0]}-{span[1]}"]


def _readings_offered_keys(a: Mapping[str, Any], b: Mapping[str, Any]) -> Keys:
    """Where every candidate is v1's own answer to its reading (`reading_failures` finds
    none), v1's ambiguity refusal and each v2 candidate's dataset."""
    if a.get(READINGS) != []:
        return [], []
    candidates = [(c.get("dataset") or {}).get("id") for c in b.get("candidates") or []]
    return ["refusal:entity_ambiguous"], [f"candidate:{i}" for i in candidates if i]


KEY_RELATIONS: dict[str, Callable[[Mapping[str, Any], Mapping[str, Any]], Keys]] = {
    "asked_sources": _asked_source_keys,
    "over_cap": _past_the_cap_keys,
    "derived_flags": _derived_flag_keys,
    "gap_departures": _gap_departure_keys,
    "readings": _readings_offered_keys,
    "component_warnings": _component_warning_keys,
    "dropped_warnings": _dropped_warning_keys,
    "served_years": _served_year_keys,
}
"""The relations a surface entry can name: from one v1 part and its v2 part, the concrete
keys a consumer surface may offer only on the v1 side and only on the v2 side. A relation
that does not hold on the pair gives no key. A v1 part judged by its readings carries its
`reading_failures` under `READINGS`."""


def _licensed(prefixes: str, keys: Sequence[str]) -> list[str]:
    return [k for k in keys if any(k.startswith(p) for p in prefixes.split())]


def may_differ(
    v1: Mapping[str, Any],
    v2: Mapping[str, Any],
    entries: Sequence[Entry],
    surfaces: Collection[str] = SURFACES,
    *,
    reasks: Sequence[Mapping[str, Any]] | None = None,
) -> list[dict[str, dict[str, dict[str, str]]]]:
    """Per part in order, per surface of `surfaces`, the keys the surface may offer only on
    the v1 side and only on the v2 side, each mapped to the id of the first surface entry
    whose relation (`KEY_RELATIONS`) gives it: `{surface: {"v1_only": {key: entry},
    "v2_only": {key: entry}}}`. An entry licenses keys on the parts its `v1_part` and
    `v2_part` match, of the kinds its `v1_only` and `v2_only` prefixes name. A part with
    no such key is `{}`, and a part only one side has licenses nothing."""
    readings = _reading_failures_by_part(v1, v2, entries, reasks)
    v1_parts, v2_parts = v1.get("parts") or [], v2.get("parts") or []
    out: list[dict[str, dict[str, dict[str, str]]]] = []
    for index in range(max(len(v1_parts), len(v2_parts))):
        found: dict[str, dict[str, dict[str, str]]] = {}
        out.append(found)
        if index >= len(v1_parts) or index >= len(v2_parts):
            continue
        a, b = v1_parts[index], v2_parts[index]
        if index in readings:
            a = {**a, READINGS: readings[index]}
        for entry in entries:
            named = [s for s in SURFACES if s in entry.names and s in surfaces]
            if entry.kind != "surface" or not named:
                continue
            if not _matches_parts(entry, [part_kind(a)], [part_kind(b)]):
                continue
            left, right = KEY_RELATIONS[entry.check](a, b)
            for side, keys in (
                ("v1_only", _licensed(entry.v1_only, left)),
                ("v2_only", _licensed(entry.v2_only, right)),
            ):
                for surface in named:
                    for key in keys:
                        found.setdefault(surface, {"v1_only": {}, "v2_only": {}})[side].setdefault(
                            key, entry.id
                        )
    return out


# ---------------------------------------------------------------- route 4's request


def _any(_v1: object, _v2: object) -> bool:
    return True


def debt_party(role_text: str) -> str | None:
    """The debt party a role word names, or None. It is the one party the engine reads from
    a role word (`role_text._DEBT_PARTIES`)."""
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
    """v2 leaves the field unset, because `ParsedPart` folds it into `sources`, which the
    engine reads and the comparison holds to equality."""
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


_ENTRY_MEMBERS = frozenset({"entry_kind", "variable_text", "identity"})
"""The members of an identity entry that state the definition alone: a resubmit setting any
other member asks a change of it."""


def unchanged_base(request: Mapping[str, Any]) -> str | None:
    """The dataset id a dataset resubmit `request` posts back unchanged, else `None`: one
    identity entry with no member set besides its identity and text echo, so the definition
    route 4 describes for a `base` body is the one v1 resolves again. Any other resubmit is a
    change, which route 5 answers."""
    from dfo_apis.search.models.doors.request import ResolveRequest, ResubmitIdentityEntry
    from dfo_apis.search.models.spec.spec_id import identity_spec_id

    v1 = ResolveRequest.model_validate(request)
    if v1.input.kind != "dataset_resubmit" or len(v1.input.entries) != 1:
        return None
    (entry,) = v1.input.entries
    if not isinstance(entry, ResubmitIdentityEntry):
        return None
    for name, info in ResubmitIdentityEntry.model_fields.items():
        if name not in _ENTRY_MEMBERS and getattr(entry, name) != info.get_default(
            call_default_factory=True
        ):
            return None
    return identity_spec_id(entry.identity)


def route_4_body(request: Mapping[str, Any]) -> dict[str, Any] | None:
    """The route 4 body that asks what the v1 `request` asks: `{"base"}` for a resubmit
    posted back unchanged (`unchanged_base`), `None` for any other resubmit, else the body
    that states the request (`request_map.ask_body`, with `route` and `skip_cache`).

    Raises:
        NotAskable: no route 4 body states the request.
    """
    from dfo_apis.search.models.doors.request import RawTextInput, ResolveRequest
    from dfo_apis.v2.answer.request_map import ask_body

    v1 = ResolveRequest.model_validate(request)
    if v1.input.kind == "dataset_resubmit":
        base = unchanged_base(request)
        return None if base is None else {"base": base}
    body = ask_body(v1.input)
    if isinstance(v1.input, RawTextInput) and v1.input.studio_routing:
        body["route"] = True
    if v1.response_options is not None and v1.response_options.skip_cache:
        body["skip_cache"] = True
    return body


def mapping(request: Mapping[str, Any]) -> dict[str, Any]:
    """Whether route 4 asks the engine what the v1 `request` asks: its route 4 body
    (`route_4_body`) mapped through `request_map.to_resolve_request`, compared with the
    request member by member.

    `kind` is `resubmit` for a dataset resubmit that changes its definition (route 5 answers
    it, so no check), `base` for one posted back unchanged (route 4 describes the stored
    definition, so no member check), `not_askable` for a request no route 4 body states,
    `refused` for a body route 4 refuses as `request_invalid` (the pair compares the
    problems), else `mapped`, with `differences` the members that differ outside
    `MAPPING_DIFFERENCES`.
    """
    from dfo_apis.search.models.doors.request import ResolveRequest
    from dfo_apis.v2.answer.request_map import NotAskable, RequestInvalid, to_resolve_request

    try:
        body = route_4_body(request)
    except NotAskable as exc:
        return {"kind": "not_askable", "detail": str(exc)}
    if body is None:
        return {"kind": "resubmit"}
    if "base" in body:
        return {"kind": "base"}
    left = dict(_leaves(ResolveRequest.model_validate(request).model_dump(mode="json")))
    try:
        mapped = to_resolve_request(body)
    except RequestInvalid as exc:
        return {"kind": "refused", "detail": str(exc)}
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


V2_PATH = "/v2/search/resolve"
_PRINCIPAL_HEADER = "x-dfo-principal"
_PRINCIPAL = "replay-first-party"
"""The principal the v2 leg posts under, which grants `publish`, so a body with
`skip_cache` is admitted as v1 admits it."""

_V2_LEG = "@v2"
"""The suffix of a case id under which `CaseBank` keeps the misses of the case's v2 leg."""

ROUTE_7_PAGE_SIZE = 500
"""The page size the replay reads route 7 at, route 7's largest."""


_LEG: ContextVar[str | None] = ContextVar("replay_leg", default=None)


class CaseBank(Bank):
    """A bank whose missing reads fail only the case that makes them: each miss is kept
    under `case`, the case or leg whose request started the work that read, which work
    carries in its context, so a read a finished leg left running counts against that leg.
    Work started outside every request counts against the case started last.

    A `top_up` bank fetches each missing read or model sample live and adds it, counting
    the live attempts in `live` (`Bank`'s top-up)."""

    def __init__(self, path: Path, *, top_up: bool = False) -> None:
        super().__init__(path, recording=top_up, top_up=top_up)
        self._started: str | None = None
        self.misses: dict[str, set[str]] = {}
        self.live: Counter[str] = Counter()

    @property
    def case(self) -> str | None:
        return _LEG.get() or self._started

    @case.setter
    def case(self, case: str | None) -> None:
        """Start `case`: the work the caller's context starts from here reads under it."""
        self._started = case
        _LEG.set(case)

    @override
    def upstream(
        self, request: httpx.Request, fetch: Callable[[], httpx.Response]
    ) -> httpx.Response:
        def counted() -> httpx.Response:
            self.live["requests"] += 1
            return fetch()

        try:
            return super().upstream(request, counted)
        except BankError as exc:
            if self.case is not None and str(exc).startswith("bank miss "):
                self.misses.setdefault(self.case, set()).add(f"{request.method} {request.url.path}")
            raise

    @override
    async def sample(self, key: str, fetch: Callable[[], Awaitable[object]]) -> Any:
        async def counted() -> object:
            self.live["model_calls"] += 1
            return await fetch()

        return await super().sample(key, counted)

    @override
    def fail(self, reason: str) -> Never:
        if self.case is not None and reason.startswith("bank miss "):
            if not reason.startswith("bank miss http-"):
                self.misses.setdefault(self.case, set()).add(reason.removeprefix("bank miss "))
            raise BankError(reason)
        super().fail(reason)


@dataclass(slots=True)
class _V2Case:
    """The doubles route 4 writes to and reads from for one case: the definition rows, the
    spend ledger, and the dataset store a `base` body's definition is read from, and the
    re-asks of the case's ambiguous names with v1's answer to each."""

    definitions: Any
    ledger: Any
    stored: Any
    reasks: list[dict[str, Any]] = field(default_factory=list)
    node_types: dict[str, Sequence[str] | None] = field(default_factory=dict)


_CASE: ContextVar[_V2Case | None] = ContextVar("v2_case", default=None)


def _uncached_cell() -> Any:
    """A `SearchDepsCell` that keeps the deps it is set without the response cache and part
    memo, so route 4 runs the engine on every case as the v1 leg does."""
    from search.engine.deps import SearchDepsCell

    class UncachedCell(SearchDepsCell):
        @override
        def set(self, deps: Any, *, request_scope: Any) -> None:
            uncached = replace(deps, response_cache=None, part_memo=None)
            super().set(uncached, request_scope=request_scope)

    return UncachedCell()


def _v2_app(cell: Any) -> Any:
    """The `/v2` app with the search group over `cell`, its definition rows, ledger and
    dataset store the current case's doubles (`_CASE`), and its edit checks over the bound
    code index and the graph `cell` holds. Every caller's minute bucket is
    full on each request, since the replay posts faster than any limit."""
    import itertools

    from dfo_apis.datasets.admission.principals import Grant, Principals
    from dfo_apis.v2.answer.route import AnswerCallers, AnswerServices
    from dfo_apis.v2.edit_checks import edit_checks
    from dfo_apis.v2.limits.minute import MinuteBuckets
    from dfo_apis.v2.mount import RouteGroup, build_v2_app
    from dfo_data_tools.indexes.code_index.model.shared import get_index
    from dfo_data_tools.platform.runtime.config import CallerSettings

    def case() -> _V2Case:
        current = _CASE.get()
        if current is None:
            raise RuntimeError("a v2 request outside a replayed case")
        return current

    def recording_checks():
        checks = edit_checks(code_index=get_index(), graph=cell.get().graph)
        observed = case().node_types

        def types(dcids: list[str]) -> Mapping[str, Sequence[str] | None]:
            values = checks.types(dcids)
            observed.update(values)
            return values

        return replace(checks, types=types)

    minutes = itertools.count(step=60 * 10**9)
    services = AnswerServices(
        callers=AnswerCallers(
            principals=Principals(header=_PRINCIPAL_HEADER, secrets=((_PRINCIPAL, Grant.publish),)),
            caller=CallerSettings(),
        ),
        ledger=lambda: case().ledger,
        definitions=lambda: case().definitions,
        buckets=MinuteBuckets(clock=lambda: next(minutes)),
    )
    # The search group reads only the runtime's store.
    stores: Any = SimpleNamespace(store=_CaseStore(case))
    return build_v2_app(
        [RouteGroup.SEARCH],
        search_deps=cell,
        search_answers=services,
        datasets=stores,
        # Routes 4 and 7 check each edit they offer against the graph the replay pins, the
        # bank's reader in the cell, so the checks' `typeOf` reads replay from the bank.
        edit_checks=recording_checks,
    )


class _CaseStore:
    """The dataset store of the current case (`_CASE`)."""

    def __init__(self, case: Callable[[], _V2Case]) -> None:
        self._case = case

    def transaction(self, *, deadline: float | None = None) -> Any:
        return self._case().stored.transaction(deadline=deadline)


def _stored(request: Mapping[str, Any]) -> dict[str, Any]:
    """The stored definition of the dataset a resubmit posts back unchanged, by id: the
    definition its `base` body names, the identity the resubmit posts."""
    from dfo_apis.search.models.doors.request import ResubmitIdentityEntry
    from dfo_apis.stores.specs.reader import StoredDefinition

    base = unchanged_base(request)
    if base is None:
        return {}
    entry = ResubmitIdentityEntry.model_validate(request["input"]["entries"][0])
    document = entry.identity.model_dump(exclude_none=True)
    return {
        base: StoredDefinition(
            spec_id=base,
            schema_version=1,
            identity=document,
            identity_bytes=json.dumps(document, sort_keys=True).encode(),
            identity_digest="sha256:replay",
            identity_version=str(document["identity_version"]),
        )
    }


@contextmanager
def recorded_reasks() -> Generator[None]:
    """Keep each re-ask route 4 runs for an ambiguous name, with the engine's answer to it,
    in the current case's `reasks`."""
    from dfo_apis.v2.answer import route

    expand = route.expand_candidates

    async def recording(response: Any, *, run: Any, deadline: float) -> Any:
        current = _CASE.get()
        if current is None:
            return await expand(response, run=run, deadline=deadline)

        async def recorded(parsed: Any) -> Any:
            asked = parsed.model_dump(mode="json", exclude_none=True)
            try:
                answer = await run(parsed)
            except BankError:
                raise
            except Exception as exc:
                current.reasks.append({"input": asked, "error": type(exc).__name__})
                raise
            current.reasks.append(
                {"input": asked, "v1": answer.model_dump(mode="json", exclude_none=True)}
            )
            return answer

        return await expand(response, run=recorded, deadline=deadline)

    with patch.object(route, "expand_candidates", recording):
        yield


async def replay(
    bank: CaseBank,
    requests: Mapping[str, dict[str, Any]],
    *,
    observations: bool = True,
    progress: Callable[[str], None] = lambda _: None,
) -> dict[str, dict[str, Any]]:
    """Each case's v1 and v2 HTTP replies, or the reads it missed. With `observations` every
    v1 request asks for observations and option coverage; without, each keeps its recorded
    options. Route 4 always asks for observations, and route 7 always describes with option
    coverage.

    Each case posts its v1 body to v1's route and its route 4 body (`route_4_body`) to
    `/v2/search/resolve` on the same app, over the same recorded reads, with neither leg's
    response cache or part memo. Route 4 writes its definition rows to a `Definitions`
    double and reserves from a `Ledger` double through its own `RequestSpend`. A `base`
    body reads its definition from a store holding the resubmit's identity. A pair keeps
    v2's status (`v2_status`), its answer (`v2`) or problem code and action (`v2_problem`,
    `v2_action`), the ids it
    wrote (`v2_written`), its reservations (`v2_reserved`) and its re-asks (`reasks`). A
    resubmit that changes its definition posts to v1 alone. A case whose v1 leg misses a
    read is `unreplayable`. A case whose v2 leg alone misses keeps the reads it missed under
    `v2_misses`. Every pair keeps the corpus request it answers (`corpus_request`), which
    `report` binds to the corpus the bank recorded.
    """
    from dfo_apis.v2.mount import mount_v2
    from search.engine.deps import SEARCH_DEPS_SLOT
    from search.eval.bank_cli import serving_app
    from search.eval.runner import RESOLVE_PATH

    out: dict[str, dict[str, Any]] = {}
    cell = _uncached_cell()
    with recorded_reasks():
        async with serving_app(
            bank, deps_cell=cell, mount=lambda app: mount_v2(app, _v2_app(cell))
        ) as (app, client, deps):
            SEARCH_DEPS_SLOT.set(app, replace(deps, response_cache=None, part_memo=None))
            for case_id, request in requests.items():
                body = dict(request)
                if observations:
                    body["response_options"] = {
                        **request.get("response_options", {}),
                        "include_observations": True,
                        "include_option_coverage": True,
                    }
                row: dict[str, Any] = {"status": "unreplayable"}
                try:
                    bank.case = case_id
                    async with asyncio.timeout(CASE_SECONDS):
                        served = await client.post(RESOLVE_PATH, json=body)
                    bank.check()
                    row = {"status": served.status_code, "v1": served.json(), "request": body}
                    row |= await _v2_leg(bank, client, case_id, request, v1=row["v1"])
                except BankError:
                    if not any(key in bank.misses for key in (case_id, case_id + _V2_LEG)):
                        raise
                if case_id in bank.misses:
                    row = {"status": "unreplayable"}
                elif case_id + _V2_LEG in bank.misses:
                    row["v2_misses"] = sorted(bank.misses[case_id + _V2_LEG])
                out[case_id] = row
                progress(
                    f"[{len(out)}/{len(requests)}] {case_id} {row['status']} "
                    f"{row.get('v2_status', '-')}"
                )
    for key, missed in bank.misses.items():
        if not key.endswith(_V2_LEG):
            out[key] = {"status": "unreplayable", "misses": sorted(missed)}
        elif key.removesuffix(_V2_LEG) in out and "v2_misses" not in out[key.removesuffix(_V2_LEG)]:
            out[key.removesuffix(_V2_LEG)]["v2_misses"] = sorted(missed)
    for case_id, row in out.items():
        if case_id in requests:
            row["corpus_request"] = requests[case_id]
    return out


async def _v2_leg(
    bank: CaseBank,
    client: httpx.AsyncClient,
    case_id: str,
    request: Mapping[str, Any],
    *,
    v1: Mapping[str, Any],
) -> dict[str, Any]:
    """Post the case's route 4 body, if it has one, under fresh doubles, and on a `200`
    read route 7's pages for the option menus of `v1`, the v1 answer
    (`_route_7_pages`)."""
    from dfo_apis.v2.answer.request_map import NotAskable
    from tests.apis.v2.answer.doubles import Definitions, Ledger
    from tests.apis.v2.options_support import StoredDatasets

    try:
        body = route_4_body(request)
    except NotAskable:
        return {}
    if body is None:
        return {}
    case = _V2Case(
        definitions=Definitions(), ledger=Ledger(), stored=StoredDatasets(_stored(request))
    )
    token = _CASE.set(case)
    bank.case = case_id + _V2_LEG
    pages: list[dict[str, Any]] = []
    try:
        async with asyncio.timeout(CASE_SECONDS):
            reply = await client.post(
                V2_PATH,
                json=body,
                headers={"accept": "application/json", _PRINCIPAL_HEADER: _PRINCIPAL},
            )
            if reply.status_code == 200:
                # Route 7 reads the definition rows route 4 wrote from the dataset store.
                case.stored.rows.update(case.definitions.rows)
                pages = await _route_7_pages(client, v1, reply.json(), case=case)
    finally:
        _CASE.reset(token)
        bank.case = case_id
    bank.check()
    out: dict[str, Any] = {
        "v2_request": body,
        "v2_status": reply.status_code,
        "v2_written": sorted(case.definitions.written),
        "v2_reserved": case.ledger.reserved,
        "reasks": case.reasks,
    }
    if reply.status_code == 200:
        out["v2"] = reply.json()
        out["v2_route_7"] = pages
    else:
        problem = reply.json()
        out["v2_problem"] = _v1_code(problem)
        out["v2_action"] = problem.get("action") if isinstance(problem, Mapping) else None
    return out


def _refused_members(role: str, observed: Mapping[str, Sequence[str] | None]) -> list[str]:
    """Judge each member with the types route 7 already read. Never query the graph again."""
    from dfo_apis.v2.edit_checks import EditChecks, check_graph_refs
    from dfo_apis.v2.problems import ProblemError
    from dfo_data_tools.indexes.code_index.model.shared import get_index

    checks = EditChecks(code_index=get_index(), types=lambda ids: {i: observed[i] for i in ids})
    refused = []
    for ref in observed:
        try:
            check_graph_refs(checks, roles={role: [ref]}, facets=None, pointer="/set", aliases={})
        except ProblemError as problem:
            if problem.code != "invalid_role_ref":
                raise
            refused.append(ref)
    return sorted(refused)


async def _route_7_pages(
    client: httpx.AsyncClient,
    v1: Mapping[str, Any],
    v2: Mapping[str, Any],
    *,
    case: _V2Case | None = None,
) -> list[dict[str, Any]]:
    """Route 7's answer to each read that judges the option menus of the v1 answer `v1`
    against the v2 answer `v2` (`project_consumer_fixtures.route_7_calls`), on the same app:
    `part`, `role` (sent as `axis`) and `currency` as called, `status`, and on a `200` the
    `items` of every page in order with `partial`, true when route 7 marked any page of the
    walk partial, or else the problem's `code`. A read that raises (an error the app does
    not answer as a problem) keeps `status` None and the `error`; a missed bank read
    raises."""
    from scripts import project_consumer_fixtures as fixtures

    headers = {"accept": "application/json", _PRINCIPAL_HEADER: _PRINCIPAL}
    pages: list[dict[str, Any]] = []
    for call in fixtures.route_7_calls(v1, v2):
        params = {"axis": call.role, "page_size": ROUTE_7_PAGE_SIZE}
        if call.currency is not None:
            params["currency"] = call.currency
        page: dict[str, Any] = {"part": call.part, "role": call.role, "currency": call.currency}
        # The actions apply to the stored dataset, even if v1 selected different members.
        if case is not None and call.role in {"provider", "recipient", "place", "currency"}:
            case.node_types.clear()
            if call.dataset in case.definitions.rows:
                page["definition"] = case.definitions.rows[call.dataset]["definition"]
        items: list[Any] = []
        partial = False
        while True:
            try:
                reply = await client.get(
                    f"/v2/datasets/{call.dataset}/options", params=params, headers=headers
                )
            except BankError:
                raise
            except Exception as exc:
                page |= {"status": None, "error": f"{type(exc).__name__}: {exc}"}
                break
            body = reply.json()
            if reply.status_code != 200:
                page |= {"status": reply.status_code, "code": _v1_code(body)}
                break
            items += body["items"]
            partial = partial or body["partial"]
            if "next_page_token" not in body:
                page |= {"status": 200, "items": items, "partial": partial}
                break
            params["page_token"] = body["next_page_token"]
        if case is not None and call.role in {"provider", "recipient", "place"} and case.node_types:
            page["refused_members"] = _refused_members(call.role, case.node_types)
        pages.append(page)
    return pages


def run(
    root: Path,
    *,
    case_ids: tuple[str, ...] = (),
    observations: bool = True,
    pairs_out: Path | None = None,
) -> dict[str, Any]:
    """Replay the bank in `root` and judge every pair, writing the pairs to `pairs_out` when
    given. Run in a fresh process, since Search reads its settings once."""
    import hashlib

    from search.eval.bank_cli import configure, reads_path, replay_inputs, staged_inputs

    metadata = json.loads((root / "manifest.json").read_text())
    if metadata["scope"] != "full":
        raise BankError("replay a full bank")
    if metadata["files"] != staged_inputs(root):
        raise BankError("staged release or catalogue changed")
    configure(root, metadata, recording=False)
    reads = reads_path(root, metadata)
    if hashlib.sha256(reads.read_bytes()).hexdigest() != metadata["reads_sha256"]:
        raise BankError("recorded reads changed")
    bank = CaseBank(reads)
    entries = load_approved()
    with replay_inputs(bank, metadata, recording=False):
        from dfo_data_tools.indexes.binding.release import bound_release_or_none

        requests = bound_requests(metadata, case_ids)
        if bound_release_or_none() is None:
            raise BankError("no bound release")
        pairs = asyncio.run(
            replay(
                bank,
                requests,
                observations=observations,
                progress=lambda line: print(line, file=sys.stderr, flush=True),
            )
        )
        bank.check()
    if pairs_out is not None:
        pairs_out.write_text(json.dumps(pairs, sort_keys=True) + "\n")
    return report(pairs, entries, corpus=requests, full=not case_ids)


def bound_requests(
    metadata: Mapping[str, Any], case_ids: tuple[str, ...]
) -> dict[str, dict[str, Any]]:
    """The corpus requests of `case_ids` (every eligible case when empty), once the whole
    eligible corpus is the one the bank in `metadata` recorded: the same case ids and, by
    digest, the same request under each.

    Raises:
        BankError: when a case id the bank recorded left the corpus or a new one joined it,
            when a case's request changed, or when a case id is unknown or ineligible.
    """
    from search.eval.bank import digest
    from search.eval.bank_cli import case_requests

    corpus = case_requests(())
    recorded = metadata["answers"].keys()
    if corpus.keys() != recorded:
        lost, added = sorted(recorded - corpus.keys()), sorted(corpus.keys() - recorded)
        raise BankError(f"eligible corpus changed: left {lost}, joined {added}")
    if digest(corpus) != metadata["requests_sha256"]:
        raise BankError("eligible corpus changed: a case's request differs from the bank's")
    if len(set(case_ids)) != len(case_ids):
        raise BankError("duplicate case id")
    if unknown := sorted(set(case_ids) - corpus.keys()):
        raise BankError(f"unknown or ineligible cases: {', '.join(unknown)}")
    return {case_id: corpus[case_id] for case_id in case_ids} if case_ids else corpus


def top_up(
    root: Path, *, case_ids: tuple[str, ...] = (), observations: bool = True
) -> dict[str, Any]:
    """Run the replay over the bank in `root`, fetching live only the reads and model
    samples it lacks, and add them to its reads, every recorded key unchanged. Returns the
    live attempts and the keys added, by kind. Run in a fresh process with the graph and
    model credentials set, and `DATACOMMONS_SERVICE_NAME` naming the mixer's Cloud Run
    service.

    Refuses before any read when the mixer serves another revision than the one the staged
    release was built from (`_serving_revision`), since live reads would then answer from
    another graph than the bank's.

    The new reads go to a file named by their digest (`reads-<sha256>.json.gz`), and the
    manifest, which names the reads file and its digest, is replaced in one step: that swap
    is the only commit point. A top-up stopped before it leaves the previous manifest and
    reads in place, and resumes from its checkpoints in `root/.recording`. The previous reads
    file and the checkpoints are removed after the swap; a top-up finding checkpoints of an
    earlier bank generation, or a reads file the manifest does not name, removes them."""
    import hashlib

    from search.eval.bank import digest
    from search.eval.bank_cli import configure, reads_path, replay_inputs, staged_inputs

    manifest = root / "manifest.json"
    metadata = json.loads(manifest.read_text())
    if metadata["scope"] != "full":
        raise BankError("top up a full bank")
    if metadata["files"] != staged_inputs(root):
        raise BankError("staged release or catalogue changed")
    reads = reads_path(root, metadata)
    if hashlib.sha256(reads.read_bytes()).hexdigest() != metadata["reads_sha256"]:
        raise BankError("recorded reads changed")
    _settle(root, reads, {"top_up": metadata["reads_sha256"]}, digest)
    configure(root, metadata, recording=True)
    bank = CaseBank(reads, top_up=True)
    bank.resume_recording({"top_up": metadata["reads_sha256"]})
    with replay_inputs(bank, metadata, recording=True):
        from dfo_data_tools.indexes.binding.release import bound_release_or_none
        from search.eval.bank_model import stage_versions

        if metadata["stages"] != stage_versions():
            raise BankError("model contract changed, re-record the bank")
        release = bound_release_or_none()
        if release is None:
            raise BankError("no bound release")
        live, staged_revision = _serving_revision(), release.manifest.dc_serving_revision
        if live != staged_revision:
            raise BankError(
                f"the mixer serves revision {live}, the staged release {staged_revision}"
            )
        requests = bound_requests(metadata, case_ids)
        asyncio.run(
            replay(
                bank,
                requests,
                observations=observations,
                progress=lambda line: print(line, file=sys.stderr, flush=True),
            )
        )
        bank.check()
    written = root / "reads.next.json.gz"
    bank.save(to=written)
    sha256 = hashlib.sha256(written.read_bytes()).hexdigest()
    topped_up = root / f"reads-{sha256}.json.gz"
    written.replace(topped_up)
    metadata["reads"] = topped_up.name
    metadata["reads_sha256"] = sha256
    staged = manifest.with_suffix(".tmp")
    staged.write_text(canonical(metadata) + "\n")
    staged.replace(manifest)
    if reads != topped_up:
        reads.unlink()
    shutil.rmtree(root / ".recording")
    return {
        "live": dict(bank.live),
        "added": dict(Counter(key.split("-", 1)[0] for key in bank.added)),
    }


def _settle(
    root: Path, reads: Path, inputs: Mapping[str, Any], digest: Callable[[object], str]
) -> None:
    """Remove what a top-up stopped after its commit point left behind: checkpoints bound to
    other inputs than `inputs`, whose reads an earlier generation already holds, and every
    reads file but `reads`, partial writes included."""
    binding = root / ".recording" / "inputs"
    if binding.exists() and binding.read_text() != digest(inputs):
        shutil.rmtree(binding.parent)
    for stale in root.glob("reads*"):
        if stale != reads:
            stale.unlink()


def _serving_revision() -> str:
    """The serving-revision token of the mixer's Cloud Run service, the one a release's
    `dc_serving_revision` records, read from `DATACOMMONS_SERVICE_NAME`."""
    from dfo_data_tools.platform.generation.serving_revision import CloudRunAdmin

    service = os.environ.get("DATACOMMONS_SERVICE_NAME")
    if not service:
        raise BankError("set DATACOMMONS_SERVICE_NAME to the mixer's Cloud Run service")
    with closing(CloudRunAdmin(service=service)) as admin:
        return admin.serving().token


def _v1_code(body: object) -> str | None:
    """The code of a v1 problem body: its `code`, or `error.code`."""
    if not isinstance(body, Mapping):
        return None
    error = body.get("error")
    code = body.get("code") or (error.get("code") if isinstance(error, Mapping) else None)
    return code if isinstance(code, str) else None


def row_counts(
    v1_answers: Sequence[Mapping[str, Any]], *, route_7: Collection[str] = ()
) -> dict[str, int]:
    """The register's rows by what the judge did with them over `v1_answers`, the v1 sides
    of the judged pairs: `compared` a row with a v2 path some v1 answer holds, so a pair
    compares it, or a route 7 row in `route_7`, those some pair evidenced
    (`route_7_differences`); `not_evidenced` any other row with a v2 path; `blocked` a row
    the register blocks; `no_v2_path` a row whose home is outside the answer."""
    counts = Counter({"compared": 0, "not_evidenced": 0, "blocked": 0, "no_v2_path": 0})
    for row in eq.load_register():
        if row["blocked"]:
            counts["blocked"] += 1
        elif row["v2_path"] == eq.ROUTE_7:
            counts["compared" if row["member"] in route_7 else "not_evidenced"] += 1
        elif not row["v2_path"]:
            counts["no_v2_path"] += 1
        elif any(eq.v1_holds(row, v1) for v1 in v1_answers):
            counts["compared"] += 1
        else:
            counts["not_evidenced"] += 1
    return dict(counts)


# ---------------------------------------------------------------- the measure the words named

TEXT_RECOGNIZED = "text_recognized"
"""The slot filter provenance of a value the question's own words named."""


def measure_named_by_query(spec: Mapping[str, Any]) -> bool:
    """Whether the question's words chose the measure a v1 part's `spec` elected, as ai's
    planner reads it from a v1 answer.

    They did when, for each other count of the flow the spec offers (each
    `resolved.alternative_measures` entry with a definition spec id, a label and the axis
    `what`, where the spec states a `measure_label`), every measure axis on which that
    count's `measure_axis_values` differ from the spec's own has its `resolved.trace.
    slot_filters` entries all of provenance `text_recognized`. An axis both counts agree
    on does not matter. A spec stating no measure label, no other count or no axis values,
    an offered count stating no axis values, and a differing axis with no filter or another
    provenance mean the words did not name it."""
    resolved = _object(spec.get("resolved"))
    offered = (
        {
            spec_id
            for m in _objects(resolved.get("alternative_measures"))
            if (spec_id := _text(_object(m.get("definition")).get("spec_id"))) is not None
            and _text(m.get("label")) is not None
            and _text(m.get("axis")) == "what"
        }
        if _text(resolved.get("measure_label")) is not None
        else set()
    )
    ours = _measure_values(resolved.get("measure_axis_values"))
    if not offered or not ours:
        return False
    provenances: dict[str, set[object]] = {}
    for entry in _objects(_object(resolved.get("trace")).get("slot_filters")):
        axis = _text(_object(_object(entry.get("key")).get("property")).get("ref"))
        if axis is not None:
            provenances.setdefault(axis, set()).add(entry.get("provenance"))
    named = {axis for axis, found in provenances.items() if found == {TEXT_RECOGNIZED}}
    for m in _objects(resolved.get("alternative_measures")):
        if _text(_object(m.get("definition")).get("spec_id")) not in offered:
            continue
        theirs = _measure_values(m.get("measure_axis_values"))
        differing = {a for a in ours.keys() | theirs.keys() if ours.get(a) != theirs.get(a)}
        if not theirs or not differing <= named:
            return False
    return True


def _object(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _objects(value: object) -> list[Mapping[str, Any]]:
    if not isinstance(value, Sequence) or isinstance(value, str):
        return []
    return [item for item in value if isinstance(item, Mapping)]


def _text(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _measure_values(values: object) -> dict[str, str | None]:
    """A `measure_axis_values` list as the value node on each axis property."""
    return {
        axis: _text(_object(entry.get("value")).get("ref"))
        for entry in _objects(values)
        if (axis := _text(entry.get("axis"))) is not None
    }


def v2_measure_named(part: Mapping[str, Any]) -> bool:
    """Whether a v2 part states that the question's words named its measure: it lists a
    `measure` alternative of axis `what`, and a measure name with a node has the role
    `asked`."""
    offers = any(
        a.get("relation") == "measure" and a.get("axis") == "what"
        for a in part.get("alternatives") or []
    )
    return offers and any(
        n.get("kind") == "measure" and n.get("node") and n.get("origin") == "asked"
        for n in part.get("names") or []
    )


def set_apart_by_named(part: Mapping[str, Any]) -> bool:
    """Whether a v1 part's `asked.measure` names, for each other count of the flow its spec
    offers (each `alternative_measures` entry of axis `what`), the part's value on an axis
    where that count's `measure_axis_values` differ: the values that set its measure apart.
    "germany adaptation disbursements" names Disbursement, which sets it apart from
    commitments. A part offering no other count is not, and nor is one offering a count
    with no `measure_axis_values`."""
    resolved = _object(_object(part.get("spec")).get("resolved"))
    others = [m for m in _objects(resolved.get("alternative_measures")) if m.get("axis") == "what"]
    named = {
        (a.get("axis"), a.get("value"))
        for a in _objects(_object(part.get("asked")).get("measure"))
        if a.get("kind") == "named"
    }
    ours = _measure_values(resolved.get("measure_axis_values"))
    return bool(others) and all(
        (theirs := _measure_values(other.get("measure_axis_values")))
        and any(
            (axis, value) in named
            for axis, value in ours.items()
            if value is not None and theirs.get(axis) != value
        )
        for other in others
    )


def measure_named_check(v1: Mapping[str, Any], v2: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Each part where either side offers another count of the flow, with v1's
    `measure_named_by_query` on the part's spec, v2's `v2_measure_named`, and the verdict:
    `agree` where they are equal, `approved` where v2 alone says named and
    `set_apart_by_named` holds on the v1 part, else `failing`. An approved part carries the
    question's words for it (`variable_text`) and the values its request named. A v1 part
    with no spec, and a part v2 does not answer, are not compared."""
    out = []
    v2_parts = v2.get("parts") or []
    for index, part in enumerate(v1.get("parts") or []):
        spec = part.get("spec")
        if not spec or index >= len(v2_parts):
            continue
        resolved = _object(spec.get("resolved"))
        offers = any(
            m.get("axis") == "what" for m in _objects(resolved.get("alternative_measures"))
        )
        theirs = v2_parts[index]
        if not offers and not any(
            a.get("relation") == "measure" and a.get("axis") == "what"
            for a in theirs.get("alternatives") or []
        ):
            continue
        named, stated = measure_named_by_query(spec), v2_measure_named(theirs)
        entry: dict[str, Any] = {"part": index, "v1": named, "v2": stated}
        if named == stated:
            entry["verdict"] = "agree"
        elif stated and set_apart_by_named(part):
            entry["verdict"] = "approved"
            entry["words"] = part.get("variable_text")
            entry["named"] = sorted(
                f"{a.get('axis')}={a.get('value')}"
                for a in _objects(_object(part.get("asked")).get("measure"))
                if a.get("kind") == "named"
            )
        else:
            entry["verdict"] = "failing"
        out.append(entry)
    return out


def report(
    pairs: Mapping[str, Mapping[str, Any]],
    entries: Sequence[Entry],
    *,
    corpus: Mapping[str, Mapping[str, Any]] | None = None,
    full: bool = False,
) -> dict[str, Any]:
    """Counts by verdict, by approving row entry (every one, zero included), by mapping kind
    and of the register's rows (`row_counts` over the judged pairs); each unapproved,
    problem, not-evidenced or unreplayable case; each case's HTTP status on both routes
    (`http`, `None` for a route not posted); the resubmits by what route 4 does with
    them (`resubmits`); and whether the request named each part's measure (`measure_named`:
    the count of parts that agree, and the approved and failing parts by case, as
    `measure_named_check` judges them).

    `corpus` is the request of each case the run replayed, bound to the bank's recorded
    corpus (`bound_requests`): `corpus` in the report lists the cases it holds that no pair
    answers (`missing`), the pairs of cases it does not hold (`extra`), and the pairs whose
    `corpus_request` is another request (`changed`); with no `corpus` it is None. With `full`,
    the pairs answer the whole corpus, and `unused` lists every row entry that approved no
    pair; otherwise it is None.

    A pair where either side answers a problem is a `problem` only when both answer one with
    the same code, the same HTTP status and the same recovery (`_problem_differences`),
    `approved` when v1 alone answers one and a row entry naming `code`
    approves it (`_problem_approved`), and `unapproved` otherwise. A case whose route 4
    request differs from its v1 request outside `MAPPING_DIFFERENCES`, or that no route 4
    body states, is `unapproved` too. A case whose route 4 leg missed a read the bank does
    not hold is `not_evidenced`, with the reads it missed, and is compared no further. A
    dataset resubmit that changes its definition is `blocked` on route 5, which answers a
    structured edit. One posted back unchanged is a `base` body on route 4 and is judged as
    any other pair. A judged pair whose route 7 rows differ (`route_7_differences`) is
    `unapproved`, and the register counts route 7 rows as it counts the answer's rows.
    """
    verdicts: Counter[str] = Counter()
    by_entry: Counter[str] = Counter({entry.id: 0 for entry in entries if entry.kind == "row"})
    mappings: Counter[str] = Counter()
    cases: dict[str, Any] = {}
    http: dict[str, dict[str, Any]] = {}
    resubmits: dict[str, list[str]] = {"base": [], "blocked": []}
    judged_v1: list[Mapping[str, Any]] = []
    route_7_evidenced: set[str] = set()
    measure_named: dict[str, Any] = {"agree": 0, "approved": {}, "failing": {}}
    for case_id, pair in pairs.items():
        if pair["status"] == "unreplayable":
            verdicts["unreplayable"] += 1
            cases[case_id] = {"verdict": "unreplayable", "misses": pair.get("misses", [])}
            continue
        http[case_id] = {"v1": pair["status"], "v2": pair.get("v2_status")}
        mapped = mapping(pair["request"]) if "request" in pair else {"kind": "unmeasured"}
        kind = mapped["kind"]
        if kind == "mapped" and mapped["differences"]:
            kind = "differs"
        mappings[kind] += 1
        if kind == "resubmit":
            resubmits["blocked"].append(case_id)
            verdicts["blocked"] += 1
            cases[case_id] = {"verdict": "blocked", "on": "route 5"}
            continue
        if kind == "base":
            resubmits["base"].append(case_id)
        if pair.get("v2_misses"):
            verdicts["not_evidenced"] += 1
            cases[case_id] = {"verdict": "not_evidenced", "misses": pair["v2_misses"]}
            continue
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
                approved = None if refused else _problem_approved(pair, entries)
                if approved is not None:
                    by_entry[approved] += 1
                    verdicts["approved"] += 1
                    cases[case_id] = {"verdict": "approved", "entries": [approved]}
                    continue
                refused.append({"kind": "problem", "name": "code", "v1": v1_code, "v2": v2_code})
            else:
                refused += _problem_differences(pair)
            verdict = "unapproved" if refused else "problem"
            verdicts[verdict] += 1
            cases[case_id] = {"verdict": verdict, "code": v1_code, "differences": refused}
            continue
        judged = judge(
            pair["v1"], pair["v2"], entries, reasks=pair.get("reasks"), base=kind == "base"
        )
        judged_v1.append(pair["v1"])
        route_7, evidenced = route_7_differences(pair["v1"], pair["v2"], pair.get("v2_route_7"))
        route_7_evidenced |= evidenced
        refused += route_7
        for entry in measure_named_check(pair["v1"], pair["v2"]):
            if entry["verdict"] == "agree":
                measure_named["agree"] += 1
            else:
                measure_named[entry["verdict"]].setdefault(case_id, []).append(entry)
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
        "unused": sorted(e for e, n in by_entry.items() if not n) if full else None,
        "corpus": None if corpus is None else _binding(pairs, corpus),
        "mapping": dict(sorted(mappings.items())),
        "register_rows": row_counts(judged_v1, route_7=route_7_evidenced),
        "resubmits": resubmits,
        "http": dict(sorted(http.items())),
        "cases": dict(sorted(cases.items())),
        "measure_named": measure_named,
    }


def judged_corpus(
    pairs: Mapping[str, Mapping[str, Any]], metadata: Mapping[str, Any]
) -> dict[str, Any]:
    """The corpus requests a full run's `pairs` answer (`corpus_request`), once they are the
    requests the bank in `metadata` recorded: the same case ids and the same digest.

    Raises:
        BankError: when the pairs answer another corpus.
    """
    from search.eval.bank import digest

    corpus = {case_id: pair.get("corpus_request") for case_id, pair in pairs.items()}
    if corpus.keys() != metadata["answers"].keys() or digest(corpus) != metadata["requests_sha256"]:
        raise BankError("the pairs answer another corpus than the bank recorded")
    return corpus


def _binding(
    pairs: Mapping[str, Mapping[str, Any]], corpus: Mapping[str, Mapping[str, Any]]
) -> dict[str, list[str]]:
    """The cases `corpus` holds that no pair answers, the pairs of cases it does not hold,
    and the pairs whose `corpus_request` is not the corpus request of their case."""
    return {
        "missing": sorted(corpus.keys() - pairs.keys()),
        "extra": sorted(pairs.keys() - corpus.keys()),
        "changed": sorted(
            case_id
            for case_id in corpus.keys() & pairs.keys()
            if canonical(pairs[case_id].get("corpus_request")) != canonical(corpus[case_id])
        ),
    }


def _recovery(retry: object) -> str | None:
    return None if retry is None else ("retry" if retry else "no_retry")


def _problem_differences(pair: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Where a pair whose sides answer a problem with one code differs: its HTTP `status`,
    and its `recovery`, `retry` where v1's problem is `retryable` and v2's action is `retry`,
    `no_retry` where neither is. A side that states no recovery differs from every other."""
    out: list[dict[str, Any]] = []
    if pair["status"] != pair.get("v2_status"):
        out.append(
            {"kind": "problem", "name": "status", "v1": pair["status"], "v2": pair.get("v2_status")}
        )
    action = pair.get("v2_action")
    v1, v2 = (
        _recovery(_v1_retryable(pair["v1"])),
        _recovery(None if action is None else action == "retry"),
    )
    if v1 is None or v1 != v2:
        out.append({"kind": "problem", "name": "recovery", "v1": v1, "v2": v2})
    return out


def _v1_retryable(body: object) -> bool | None:
    """Whether a v1 problem body is `retryable`, from its `retryable` or `error.retryable`."""
    if not isinstance(body, Mapping):
        return None
    error = body.get("error")
    found = body.get("retryable", error.get("retryable") if isinstance(error, Mapping) else None)
    return found if isinstance(found, bool) else None


def route_7_differences(
    v1: Mapping[str, Any],
    v2: Mapping[str, Any],
    pages: Sequence[Mapping[str, Any]] | None,
) -> tuple[list[dict[str, Any]], set[str]]:
    """The route 7 rows on which a judged pair differs, as differences of kind `route_7`,
    and the route 7 rows the pair evidences. A row is judged where the v1 answer holds its
    member, or, for a stream event row, the menus of the buffered list its event mirrors
    (`project_consumer_fixtures.route_7_event_lists`), by the fixture generator's route 7
    comparator (`project_consumer_fixtures.route_7_outcome`) against `pages`, route 7's
    pages the case read. A row is evidenced only by pages route 7 marked `partial: false`;
    a cut page answering `200` leaves the row unevidenced. A pair with no pages, as one
    written before the replay read route 7, has none for any menu, so it differs on every
    row a part route 4 named a dataset for holds."""
    from scripts import project_consumer_fixtures as fixtures

    pair = fixtures.Pair(id="", v1=dict(v1), v2=dict(v2), response=None, route_7=list(pages or []))
    out: list[dict[str, Any]] = []
    evidenced: set[str] = set()
    for row in eq.load_register():
        if row["v2_path"] != eq.ROUTE_7:
            continue
        if eq.envelope_paths(row):
            if not eq.v1_holds(row, v1):
                continue
            lists = fixtures.route_7_lists(row)
        else:
            lists = fixtures.route_7_event_lists(row) & fixtures.route_7_lists(row)
            if not lists:
                continue
        result = fixtures.route_7_outcome(pair, lists)
        if result != "not_evidenced":
            evidenced.add(row["member"])
        if result == "different":
            out.append({"kind": "route_7", "name": row["member"]})
    return out, evidenced


def _problem_approved(pair: Mapping[str, Any], entries: Sequence[Entry]) -> str | None:
    """The row entry naming `code` at answer scope that approves a pair where v1 answers a
    problem and v2 answers, by its parts and its check, if any."""
    if "v2" not in pair or pair["status"] == 200:
        return None
    v2_kinds = [part_kind(p) for p in pair["v2"].get("parts") or []] or ["-"]
    return next(
        (
            entry.id
            for entry in entries
            if entry.kind == "row"
            and "code" in entry.names
            and "answer" in entry.scope
            and _matches_parts(entry, ["-"], v2_kinds)
            and CHECKS[entry.check]({}, pair["v1"], pair["v2"])
        ),
        None,
    )


def failures(
    result: Mapping[str, Any], *, allow_unreplayable: Collection[str], required: Sequence[str]
) -> list[str]:
    """Why a report fails the check: pairs not bound to the corpus (no binding, or a case
    missing, extra or changed), any unapproved pair, an unreplayable or not-evidenced case
    outside `allow_unreplayable` (case ids), a part whose measure `measure_named_check`
    judges `failing`, a row entry a full run left unused, or a `required` entry that
    approved no pair."""
    out: list[str] = []
    binding = result.get("corpus")
    if binding is None:
        out.append("pairs not bound to the bank's corpus")
    else:
        out += [f"{name} cases: {', '.join(ids)}" for name, ids in binding.items() if ids]
    verdicts = result["verdicts"]
    if verdicts.get("unapproved"):
        out.append(f"{verdicts['unapproved']} unapproved")
    for verdict in ("unreplayable", "not_evidenced"):
        unallowed = sorted(
            case_id
            for case_id, case in result["cases"].items()
            if case["verdict"] == verdict and case_id not in allow_unreplayable
        )
        if unallowed:
            out.append(f"{verdict.replace('_', '-')} and not allowed: {', '.join(unallowed)}")
    if failing := sorted((result.get("measure_named") or {}).get("failing") or {}):
        out.append(f"measure named differently on v2: {', '.join(failing)}")
    if unused := result.get("unused"):
        out.append(f"approved no pair: {', '.join(unused)}")
    by_entry = result["approved_by_entry"]
    for entry_id in required:
        if entry_id not in by_entry:
            out.append(f"{entry_id} is no entry of the list")
        elif not by_entry[entry_id]:
            out.append(f"{entry_id} judged no pair")
    return out


@unmetered()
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
    parser.add_argument(
        "--bank",
        type=Path,
        help="with --judge: the extracted full bank whose corpus the pairs must answer",
    )
    parser.add_argument("--case-id", action="append", default=[], help="replay only this case")
    parser.add_argument(
        "--recorded-options",
        action="store_true",
        help="keep each case's recorded options instead of asking every case for observations "
        "and option coverage",
    )
    parser.add_argument(
        "--allow-unreplayable",
        action="append",
        default=[],
        metavar="ID[,ID...]",
        help="pass when this case is unreplayable or not evidenced (repeatable, or a comma list)",
    )
    parser.add_argument(
        "--require-entry",
        action="append",
        default=[],
        metavar="ID",
        help="fail when this approved entry judges no pair (repeatable)",
    )
    parser.add_argument(
        "--top-up",
        action="store_true",
        help="fetch live the reads and model samples the bank lacks and add them to it",
    )
    parser.add_argument("--out", type=Path, help="write the report as JSON")
    parser.add_argument("--pairs", type=Path, help="write every pair as JSON")
    args = parser.parse_args()
    # The `/v2` search group mounts in a process that may store identity version 2 alone.
    os.environ["DFO_V2_IDENTITY"] = "true"
    if args.top_up:
        added = top_up(
            args.staged, case_ids=tuple(args.case_id), observations=not args.recorded_options
        )
        print(json.dumps(added, indent=1, sort_keys=True))
        return
    if args.judge:
        if args.bank is None:
            parser.error("--judge needs --bank")
        pairs = json.loads(args.staged.read_text())
        corpus = judged_corpus(pairs, json.loads((args.bank / "manifest.json").read_text()))
        result = report(pairs, load_approved(), corpus=corpus, full=True)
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
        json.dumps(
            {
                k: result[k]
                for k in (
                    "verdicts",
                    "register_rows",
                    "approved_by_entry",
                    "mapping",
                    "resubmits",
                    "measure_named",
                )
            },
            indent=1,
        )
    )
    allowed = {i.strip() for ids in args.allow_unreplayable for i in ids.split(",") if i.strip()}
    failed = failures(result, allow_unreplayable=allowed, required=args.require_entry)
    if failed:
        print("failed: " + "; ".join(failed), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
