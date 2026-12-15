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
import sys
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Generator, Mapping, Sequence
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
    whole otherwise."""
    out: list[Difference] = []
    v1_parts, v2_parts = v1.get("parts") or [], v2.get("parts") or []
    paired = len(v1_parts) == len(v2_parts)
    for row in _compared_rows():
        if _in_parts(row) and paired:
            for index, (a, b) in enumerate(zip(v1_parts, v2_parts, strict=True)):
                if eq.outcome(row, {"parts": [a]}, {"parts": [b]})[0] == "different":
                    out.append(Difference("row", row["member"], index))
        elif eq.outcome(row, v1, v2)[0] == "different":
            out.append(Difference("row", row["member"], None))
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


def load_approved(path: Path = APPROVED) -> list[Entry]:
    """The approved list's entries, in file order.

    Raises:
        ValueError: an entry names a check `CHECKS` does not hold.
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
        )
        for row in csv.DictReader(lines)
    ]
    for entry in entries:
        if entry.check and entry.check not in CHECKS:
            raise ValueError(f"{entry.id}: no check named {entry.check!r}")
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
    """v1 lists more than the contract's cap of one scope axis, and v2 lists that many."""
    left = _texts(v1, eq.envelope_paths(row))
    right = _texts(v2, [p.strip() for p in row["v2_path"].split("|")])
    cap = eq.CAPS["scope"]
    return len(left) > cap and len(right) == cap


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


CHECKS: dict[str, Callable[[Mapping[str, str], Mapping[str, Any], Mapping[str, Any]], bool]] = {
    "contained": _contained,
    "in_detail": _in_detail,
    "capped": _capped,
    "axis_capped": _axis_capped,
    "gate_code": _gate_code,
    "unit_choices": _unit_choices,
    "years": _years,
}
"""The checks an entry can name: on the one-part pair a row differs on, whether the
difference is the one its decision approves."""


def _approves_row(
    entry: Entry,
    difference: Difference,
    v1_kinds: Sequence[str],
    v2_kinds: Sequence[str],
    pair: tuple[Mapping[str, Any], Mapping[str, Any]],
) -> bool:
    if entry.kind not in ("*", "row") or not ("*" in entry.names or difference.name in entry.names):
        return False
    if not (_matches_kind(entry.v1_part, v1_kinds) and _matches_kind(entry.v2_part, v2_kinds)):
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
) -> Entry | None:
    """The first surface entry that approves `key`, offered only on `side` (`v1` or `v2`)."""
    for entry in entries:
        if entry.kind not in ("*", "surface") or not (
            "*" in entry.names or difference.name in entry.names
        ):
            continue
        if not (_matches_kind(entry.v1_part, v1_kinds) and _matches_kind(entry.v2_part, v2_kinds)):
            continue
        pattern = entry.v1_only if side == "v1" else entry.v2_only
        if pattern == "*" or any(key.startswith(prefix) for prefix in pattern.split()):
            return entry
    return None


@dataclass(slots=True)
class Judged:
    """One pair's verdict, the entries that approved its differences, and the differences no
    entry approves."""

    verdict: Verdict
    entries: list[str] = field(default_factory=list)
    unapproved: list[dict[str, Any]] = field(default_factory=list)


_ROWS = {row["member"]: row for row in eq.load_register()}


def judge(v1: Mapping[str, Any], v2: Mapping[str, Any], entries: Sequence[Entry]) -> Judged:
    """The verdict on one pair against the approved list. A row difference needs one entry
    that approves it; a surface difference needs an entry for every key only one side
    offers. An answer-level difference matches an entry when any part matches its parts."""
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
            right: list[str] = []
        else:
            left, right = [], []
            for side, keys, out in (
                ("v1", difference.v1_only, left),
                ("v2", difference.v2_only, right),
            ):
                for key in keys:
                    entry = _approving_key(entries, difference, key, side, v1_kinds, v2_kinds)
                    if entry is None:
                        out.append(key)
                    else:
                        use(entry)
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
"""Given the engine response, a function that resolves one parsed re-ask as route 4 does,
and the expansion deadline, projects the v2 answer."""

_PROJECT: ContextVar[Project | None] = ContextVar("v2_projection", default=None)


@contextmanager
def v2_beside_v1() -> Generator[None]:
    """Run `_PROJECT` on the engine response the v1 route is about to serve, once per
    request, inside the request's scope (its bound catalogue, release and deadline) and with
    the pipeline dependencies the route bound."""
    from search.engine import app as engine_app

    resolve_async = engine_app.resolve_async

    async def resolve_then_project(request: Any, **kwargs: Any) -> Any:
        response = await resolve_async(request, **kwargs)
        project = _PROJECT.get()
        if project is None:
            return response
        _PROJECT.set(None)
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
    from dfo_apis.v2.answer.expand import expand_candidates
    from dfo_apis.v2.answer.projection import project_named, projection_context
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
            projected: dict[str, Any] = {}

            async def project(
                response: Any,
                run: Callable[[Any], Awaitable[Any]],
                deadline: float,
                context: Any = context,
                projected: dict[str, Any] = projected,
            ) -> None:
                expanded = await expand_candidates(response, run=run, deadline=deadline)
                projected["v2"] = project_named(expanded, context=context).answer

            bank.case = case_id
            _PROJECT.set(project)
            row: dict[str, Any] = {"status": "unreplayable"}
            try:
                async with asyncio.timeout(CASE_SECONDS):
                    served = await client.post(RESOLVE_PATH, json=body)
                bank.check()
                row = {"status": served.status_code, "v1": served.json(), **projected}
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


def report(pairs: Mapping[str, Mapping[str, Any]], entries: Sequence[Entry]) -> dict[str, Any]:
    """Counts by verdict and by approving entry, and each unapproved or unreplayable case."""
    verdicts: Counter[str] = Counter()
    by_entry: Counter[str] = Counter()
    cases: dict[str, Any] = {}
    for case_id, pair in pairs.items():
        if pair["status"] == "unreplayable":
            verdicts["unreplayable"] += 1
            cases[case_id] = {"verdict": "unreplayable", "misses": pair["misses"]}
            continue
        if "v2" not in pair:
            # A problem response has no answer to project; route 4 answers it as a problem.
            verdicts["problem"] += 1
            continue
        judged = judge(pair["v1"], pair["v2"], entries)
        verdicts[judged.verdict] += 1
        by_entry.update(judged.entries)
        if judged.verdict == "unapproved":
            cases[case_id] = {"verdict": "unapproved", "differences": judged.unapproved}
        elif judged.verdict == "approved":
            cases[case_id] = {"verdict": "approved", "entries": judged.entries}
    return {
        "verdicts": dict(sorted(verdicts.items())),
        "approved_by_entry": dict(sorted(by_entry.items())),
        "cases": dict(sorted(cases.items())),
    }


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
    print(json.dumps({k: result[k] for k in ("verdicts", "approved_by_entry")}, indent=1))
    if result["verdicts"].get("unapproved"):
        sys.exit(1)


if __name__ == "__main__":
    main()
