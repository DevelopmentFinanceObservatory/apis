"""Measure the house-move nouls (``split|P``, ``narrow|P``) against their labels, live.

The house move after the election asks, of each slot P the elected shape keys by and the
house rule's dataset's shape lacks, whether the query splits or narrows the measure by P
(`jev_request.move_questions`), and the answers decide the move
(`house_moves._move_verdict`). This script measures them on the labelled cases in
``tests/fixtures/house_move_labels.yaml``.

Subcommands:

- ``run`` posts each labelled case to the app in process (the corpus request for a corpus
  case, a raw-text request otherwise) and appends one JSON line per case to
  ``<out>/<arm><run>.jsonl``: the answer and the settled slots and series, the size of
  every candidate pool derivation reads (``pool_svs``, and ``seat_pool_svs`` for those the
  house move reads), each Jev bind with its request size, tokens and elected shape, each
  Gemini bind's election and ratings, and each ``house_dataset_seat`` line. An arm whose
  name starts with ``g`` runs the Gemini route, asking the decision model
  (`SearchSettings.move_decision_model`), except ``gplain``, which sets no decision model,
  so a move that needs a question keeps the elected table. Arm ``plain`` runs the Jev
  route with no move slots, so the move asks nothing; ``base`` runs the source tree
  ``--src`` names (a ``git archive`` of the base revision), which logs no seat line; any
  other name runs the Jev route as the tree is. Cases already in the file are skipped, so
  a run resumes chunk by chunk (``--limit``).
- ``report`` prints a Markdown summary and writes ``<out>/report-<arm>.json`` for a Jev
  arm: the seat answers' agreement with the labels at the 0.3 and 0.7 cuts and the
  margin, the cases whose answers share none with ``plain``'s, and the ``pool_svs`` sizes
  of each arm against ``base``.
- ``gemini-report`` prints the same agreement for the ``gemini`` arm's seat answers, the
  seats whose verdict contradicts the case's ``expect`` label (false allows and false
  refusals), the decision call's time, tokens and cost, the drift of the Gemini binds'
  answers against the noise between two ``gplain`` runs, and whether each seat moved
  and each pool kept its size, and writes ``<out>/report-gemini.json``.

Needs the Jev key, the Gemini key and the dev graph settings the corpus runs use, with
``SEARCH_BINDER=jev`` and ``SEARCH_JEV_TRAFFIC_PCT=100``.

Usage:
    uv run --no-sync python scripts/measure_house_move_nouls.py run --arm nouls --run 1 \\
        --out runs/house-move --limit 20
    uv run --no-sync python scripts/measure_house_move_nouls.py run --arm base --run 1 \\
        --out runs/house-move --src /path/to/base-export/src
    uv run --no-sync python scripts/measure_house_move_nouls.py report --out runs/house-move
"""

from __future__ import annotations

import argparse
import contextvars
import json
import logging
import re
import statistics
import sys
import time
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
LABELS = _REPO_ROOT / "tests" / "fixtures" / "house_move_labels.yaml"
CUTS = (0.3, 0.7)
KINDS = ("split", "narrow")
_MARGIN = 0.1
_REASON_RE = re.compile(r'"reason": "([a-z_]+)"')

_record: dict[str, Any] | None = None
_in_seat: contextvars.ContextVar[bool] = contextvars.ContextVar("in_seat", default=False)


def load_labels(path: Path = LABELS) -> list[dict[str, Any]]:
    """The labelled cases, each with an ``id``, a ``question``, an optional ``corpus`` case
    id, a ``source`` and ``slots`` mapping a property to its expected ``split`` and
    ``narrow``. Raises ValueError on a malformed row."""
    cases = yaml.safe_load(path.read_text())["cases"]
    seen: set[str] = set()
    for case in cases:
        if case["id"] in seen:
            raise ValueError(f"duplicate label id {case['id']}")
        seen.add(case["id"])
        if not case.get("source"):
            raise ValueError(f"{case['id']}: no source")
        for prop, label in case["slots"].items():
            if set(label) != set(KINDS) or not all(isinstance(label[k], bool) for k in KINDS):
                raise ValueError(f"{case['id']}: {prop} needs boolean split and narrow")
    return cases


def _read_jsonl(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    return {(row := json.loads(line))["id"]: row for line in path.read_text().splitlines()}


# --- run ---------------------------------------------------------------------------------


def _patch(owner: object, name: str, value: object) -> None:
    """Replace `owner`'s attribute `name` with `value`, a recording wrapper."""
    setattr(owner, name, value)


def _install_spies(arm: str) -> None:
    """Patch the engine to record into `_record`. Every patch records and calls through."""
    from dfo_apis.search.binding.binders.jev import binder as jev_module
    from dfo_apis.search.resolve.election import phase_intake
    from dfo_apis.search.resolve.election.rank_bind import house_moves, house_shapes
    from dfo_apis.search.resolve.election.rank_bind import phase as phase_rank_bind

    derive = phase_intake._derive_pool

    async def derive_pool(state, pool, *, timings):
        if _record is not None:
            key = "seat_pool_svs" if _in_seat.get() else "pool_svs"
            _record[key].append(len(list(pool)))
        return await derive(state, pool, timings=timings)

    _patch(phase_intake, "_derive_pool", derive_pool)
    if hasattr(house_shapes, "_derive_pool"):
        _patch(house_shapes, "_derive_pool", derive_pool)

    elect = jev_module.JevBinder.elect

    async def recorded_elect(self, request):
        started = time.perf_counter()
        result, call = await elect(self, request)
        if _record is not None:
            entry = {
                "variable": request.variable,
                "query": request.query_text,
                "shapes": [shape.shape_id for shape in request.shapes],
                "move_slots": [list(slot) for slot in getattr(request, "move_slots", ())],
                "input_tokens": call.input_tokens,
                "output_tokens": call.output_tokens,
                "questions": call.questions,
                "ms": round((time.perf_counter() - started) * 1000),
                "elected": None if result.output.ask else result.output.chosen_shape_index,
            }
            _record["binds"].append(entry)
        return result, call

    _patch(jev_module.JevBinder, "elect", recorded_elect)

    from dfo_apis.search.binding.binders.gemini.binder import GeminiBinder

    gemini_bind = GeminiBinder.bind

    async def recorded_gemini_bind(self, request, *, llm):
        result, usage = await gemini_bind(self, request, llm=llm)
        if _record is not None:
            output = result.output
            _record["gemini_binds"].append(
                {
                    "shapes": [shape.shape_id for shape in request.shapes],
                    "chosen": output.chosen_shape_index,
                    "ask": output.ask is not None,
                    "ratings": {str(r.index): r.rating for r in output.measuring or ()},
                }
            )
        return result, usage

    _patch(GeminiBinder, "bind", recorded_gemini_bind)

    if not hasattr(phase_rank_bind, "_house_dataset_step"):
        return
    seat = phase_rank_bind._house_dataset_step

    async def recorded_seat(*args, **kwargs):
        token = _in_seat.set(True)
        try:
            return await seat(*args, **kwargs)
        finally:
            _in_seat.reset(token)

    _patch(phase_rank_bind, "_house_dataset_step", recorded_seat)

    no_election = house_shapes._house_shapes_without_election

    async def recorded_no_election(*args, **kwargs):
        token = _in_seat.set(True)
        try:
            return await no_election(*args, **kwargs)
        finally:
            _in_seat.reset(token)

    _patch(phase_rank_bind, "_house_shapes_without_election", recorded_no_election)

    if arm == "plain":
        _patch(phase_rank_bind, "_house_move_slots", lambda pick, added: ())
        _patch(house_moves, "_house_move_slots", lambda pick, added: ())


class _SeatLines(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage()
        if _record is not None and message.startswith("house_dataset_seat "):
            _record["seats"].append(json.loads(message.split(" ", 1)[1]))


def _request_body(case: dict[str, Any], corpus: Mapping[str, Any]) -> dict:
    from dfo_apis.search.eval.run.runner import build_request
    from dfo_apis.search.models.doors.request import ResolveRequest

    if case.get("corpus"):
        return build_request(corpus[case["corpus"]])
    body = {
        "input": {"kind": "raw_text", "query": case["question"]},
        "response_options": {"include_skills": True},
    }
    return ResolveRequest.model_validate(body).model_dump(mode="json", exclude_unset=True)


def _answer(body: dict) -> dict:
    parts = []
    for part in body.get("parts") or []:
        resolved = (part.get("spec") or {}).get("resolved") or {}
        provenance = (resolved.get("facets") or {}).get("provenance") or {}
        parts.append(
            {
                "status": part.get("status"),
                "reason": next(iter(_REASON_RE.findall(json.dumps(part))), None),
                "shape": (resolved.get("shape") or {}).get("shape_id"),
                "provenance": provenance.get("ref") if isinstance(provenance, dict) else provenance,
            }
        )
    return {"status": body.get("status"), "parts": parts}


def _settled(body: dict) -> list[dict]:
    """Each part's settled answer: the slots the spec binds and its series."""
    return [
        {
            "slots": ((part.get("spec") or {}).get("resolved") or {}).get("slots"),
            "stat_vars": ((part.get("spec") or {}).get("resolved") or {}).get("stat_vars"),
        }
        for part in body.get("parts") or []
    ]


def run(args: argparse.Namespace) -> None:
    global _record
    if args.src:
        sys.path.insert(0, str(Path(args.src).resolve()))
    from fastapi.testclient import TestClient

    from dfo_apis.app import create_app
    from dfo_apis.search.eval.corpus.cases import load_cases
    from dfo_apis.search.runtime import config

    if args.arm.startswith("g"):
        model = "" if args.arm == "gplain" else "gemini-decision-1"
        update = {"binder": "gemini", "move_decision_model": model}
        _patch(config, "SETTINGS", config.settings().model_copy(update=update))
    _install_spies(args.arm)
    handler = _SeatLines(level=logging.INFO)
    logger = logging.getLogger("dfo_apis.search.resolve.election.rank_bind.quantity_reads")
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)

    out = Path(args.out) / f"{args.arm}{args.run}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = _read_jsonl(out)
    corpus = {case.id: case for case in load_cases(_REPO_ROOT / "corpus")}
    todo = [case for case in load_labels() if case["id"] not in done][: args.limit]
    print(f"{args.arm}{args.run}: {len(todo)} cases to run, {len(done)} done", flush=True)
    with TestClient(create_app()) as client, out.open("a") as sink:
        for case in todo:
            _record = {
                "id": case["id"],
                "pool_svs": [],
                "seat_pool_svs": [],
                "binds": [],
                "gemini_binds": [],
                "seats": [],
            }
            started = time.perf_counter()
            try:
                response = client.post("/api/search/resolve", json=_request_body(case, corpus))
                _record["http"] = response.status_code
                _record["answer"] = _answer(response.json())
                _record["settled"] = _settled(response.json())
            except Exception as exc:  # a failed case is recorded, and the run goes on
                _record["error"] = repr(exc)
            _record["ms"] = round((time.perf_counter() - started) * 1000)
            sink.write(json.dumps(_record) + "\n")
            sink.flush()
            print(case["id"], _record["ms"], flush=True)
            _record = None
    print(f"{args.arm}{args.run}: covered {len(todo)} cases", flush=True)
    if not todo and not done:
        raise SystemExit("no labelled case ran")


# --- report ------------------------------------------------------------------------------


def _runs(out: Path, prefix: str) -> list[dict[str, dict]]:
    return [
        _read_jsonl(path)
        for path in sorted(out.glob(f"{prefix}[0-9]*.jsonl"))
        if path.stem[len(prefix) :].isdigit()
    ]


def _seat_nouls(row: dict | None) -> dict[str, float]:
    """The move nouls every seat line of `row` logged."""
    found: dict[str, float] = {}
    for seat in (row or {}).get("seats", []):
        found.update(seat.get("nouls") or {})
    return found


def _probabilities(
    case: dict[str, Any], prop: str, kind: str, runs: list[dict[str, dict]]
) -> list[float]:
    qid = f"{kind}|{prop}"
    got = []
    for run in runs:
        row = run.get(case["id"])
        answers = _seat_nouls(row)
        if qid in answers:
            got.append(answers[qid])
    return got


def _agreement(labels: list[dict[str, Any]], runs: list[dict[str, dict]]) -> list[dict[str, Any]]:
    """One row per noul kind and slot: rows answered, agreement at each cut, the smallest
    margin and the rows short of `_MARGIN`."""
    table: dict[tuple[str, str], dict[str, Any]] = {}
    for case in labels:
        for prop, label in case["slots"].items():
            for kind in KINDS:
                got = _probabilities(case, prop, kind, runs)
                if not got:
                    continue
                truth = label[kind]
                for key in ((kind, prop), (kind, "all")):
                    cell = table.setdefault(
                        key, {"rows": 0, "answers": 0, "agree": dict.fromkeys(CUTS, 0)}
                    )
                    cell["rows"] += 1
                    cell["answers"] += len(got)
                    for cut in CUTS:
                        cell["agree"][cut] += sum((p >= cut) is truth for p in got)
                    margin = min(got) - CUTS[1] if truth else CUTS[0] - max(got)
                    cell["min_margin"] = min(cell.get("min_margin", 1.0), margin)
                    if margin < _MARGIN:
                        cell.setdefault("short", []).append(
                            {
                                "id": case["id"],
                                "prop": prop,
                                "label": truth,
                                "answers": [round(p, 3) for p in got],
                            }
                        )
    return [
        {"kind": kind, "prop": prop, **cell}
        for (kind, prop), cell in sorted(table.items(), key=lambda item: (item[0][0], item[0][1]))
    ]


def _answers_apart(nouls: list[dict[str, dict]], plain: list[dict[str, dict]]) -> list[str]:
    """The cases whose answers with the nouls share none with their answers without."""

    def answers(runs: list[dict[str, dict]], case_id: str) -> set[str]:
        return {json.dumps(run[case_id].get("answer")) for run in runs if case_id in run}

    shared = set.intersection(*(set(run) for run in (*nouls, *plain))) if nouls and plain else set()
    return sorted(c for c in shared if answers(nouls, c).isdisjoint(answers(plain, c)))


def _pool_svs(arms: Mapping[str, list[dict[str, dict]]]) -> dict[str, Any]:
    base = arms.get("base") or []
    if not base:
        return {"checked": 0, "differs": []}
    reference = {case_id: sorted(row["pool_svs"]) for case_id, row in base[0].items()}
    differs = []
    checked = 0
    for arm, runs in arms.items():
        for n, run in enumerate(runs, 1):
            for case_id, row in run.items():
                if case_id not in reference:
                    continue
                checked += 1
                if sorted(row["pool_svs"]) != reference[case_id]:
                    differs.append(
                        {
                            "arm": f"{arm}{n}",
                            "id": case_id,
                            "got": sorted(row["pool_svs"]),
                            "base": reference[case_id],
                        }
                    )
    return {"checked": checked, "differs": differs}


def _label_misses(
    labels: list[dict[str, Any]], runs: list[dict[str, dict]]
) -> dict[str, list[dict[str, Any]]]:
    """The seat verdicts that contradict their case's label (``expect``): a false allow
    is a seat that moved (verdict ``move``) on a case labelled ``refuse``, and a false
    refusal a seat that kept the elected table (``keep`` or ``refuse``) on a case labelled
    ``allow``. Each names the run, the case, the verdict and the three highest answers. A
    seat on which no shape stood gives no verdict and counts as neither."""
    expect = {case["id"]: case["expect"] for case in labels}
    misses: dict[str, list[dict[str, Any]]] = {"false_allows": [], "false_refusals": []}
    for n, run in enumerate(runs, 1):
        for case_id, row in run.items():
            for seat in row["seats"]:
                verdict = seat.get("verdict")
                if verdict is None or case_id not in expect:
                    continue
                if expect[case_id] == "refuse" and verdict == "move":
                    key = "false_allows"
                elif expect[case_id] == "allow" and verdict != "move":
                    key = "false_refusals"
                else:
                    continue
                top = sorted((seat.get("nouls") or {}).items(), key=lambda item: -item[1])[:3]
                misses[key].append({"run": n, "id": case_id, "verdict": verdict, "top": top})
    return misses


def gemini_report(args: argparse.Namespace) -> None:
    """Print, for the ``gemini`` arm's seat answers, agreement with the labels, the
    seats whose verdict contradicts the case's label (`_label_misses`), the decision
    call's time, tokens and cost, the drift of the Gemini binds' answers against the noise
    between the two ``gplain`` runs, and whether each seat moved and each pool was the
    same size as on ``gplain``."""
    out = Path(args.out)
    labels = load_labels()
    asked, plain = _runs(out, "gemini"), _runs(out, "gplain")
    rows = _agreement(labels, asked)
    misses = _label_misses(labels, asked)
    calls = [
        seat["decision"]
        for run in asked
        for row in run.values()
        for seat in row["seats"]
        if "decision" in seat
    ]
    answered = [call for call in calls if "error" not in call]
    # A reply that states no input tokens logs them, and its cost, as None.
    billed = [call for call in answered if call.get("input_tokens") is not None]
    ms = sorted(call["ms"] for call in answered)

    def bind_answers(row: dict) -> dict[str, float]:
        found: dict[str, float] = {}
        for i, bind in enumerate(row.get("gemini_binds", [])):
            found[f"{i}|chosen"] = float(bind["chosen"])
            found |= {f"{i}|rating|{k}": v for k, v in bind["ratings"].items()}
        return found

    def differences(a: dict[str, dict], b: dict[str, dict]) -> list[float]:
        values = []
        for case_id in a.keys() & b.keys():
            x, y = bind_answers(a[case_id]), bind_answers(b[case_id])
            values.extend(abs(x[k] - y[k]) for k in x.keys() & y.keys())
        return values

    def summary(values: list[float]) -> dict[str, Any]:
        if not values:
            return {"answers": 0}
        ordered = sorted(values)
        return {
            "answers": len(values),
            "mean": round(statistics.mean(values), 4),
            "p90": round(ordered[int(0.9 * (len(ordered) - 1))], 4),
            "max": round(ordered[-1], 4),
            "nonzero": sum(v > 0 for v in values),
        }

    def moved(run: dict[str, dict], case_id: str) -> list:
        return [seat.get("moved") for seat in run.get(case_id, {}).get("seats", [])]

    def pools(run: dict[str, dict], case_id: str) -> list[int]:
        return sorted(run.get(case_id, {}).get("pool_svs", []))

    pairs = [(a, p) for a in asked for p in plain]
    result = {
        "agreement": rows,
        **misses,
        "decision": {
            "calls": len(calls),
            "failed": len(calls) - len(answered),
            "ms_p50": ms[len(ms) // 2] if ms else None,
            "ms_p90": ms[int(len(ms) * 0.9)] if ms else None,
            "ms_max": ms[-1] if ms else None,
            "unbilled": len(answered) - len(billed),
            "input_tokens_mean": statistics.mean(c["input_tokens"] for c in billed)
            if billed
            else None,
            "usd_mean": statistics.mean(c["usd"] for c in billed) if billed else None,
        },
        "noise": summary(differences(plain[0], plain[1]) if len(plain) >= 2 else []),
        "drift": summary([v for a, p in pairs for v in differences(a, p)]),
        "moved_differs": sorted(
            {
                case_id
                for a, p in pairs
                for case_id in a.keys() & p.keys()
                if moved(a, case_id) != moved(p, case_id)
            }
        ),
        "moved_differs_plain": sorted(
            {
                case_id
                for case_id in (plain[0].keys() & plain[1].keys() if len(plain) >= 2 else ())
                if moved(plain[0], case_id) != moved(plain[1], case_id)
            }
        ),
        "pool_differs": sorted(
            {
                case_id
                for a, p in pairs
                for case_id in a.keys() & p.keys()
                if pools(a, case_id) != pools(p, case_id)
            }
        ),
    }
    (out / "report-gemini.json").write_text(json.dumps(result, indent=1) + "\n")
    lines = [
        "| Noul | P | Rows | Answers | Agree at 0.3 | Agree at 0.7 | Min margin | Rows under 0.1 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        agree = [f"{row['agree'][cut] / row['answers']:.0%}" for cut in CUTS]
        lines.append(
            f"| {row['kind']} | {row['prop']} | {row['rows']} | {row['answers']} | "
            f"{agree[0]} | {agree[1]} | {row['min_margin']:+.2f} | {len(row.get('short', []))} |"
        )
    for key, title in (("false_allows", "False allows"), ("false_refusals", "False refusals")):
        lines += ["", f"{title}: {len(misses[key])}"]
        lines += [f"- {miss}" for miss in misses[key]]
    for key in (
        "decision",
        "noise",
        "drift",
        "moved_differs",
        "moved_differs_plain",
        "pool_differs",
    ):
        lines.append(f"{key}: {result[key]}")
    print("\n".join(lines))


def _markdown(report: dict[str, Any]) -> Iterator[str]:
    yield "Agreement (seat answers):"
    yield ""
    yield "| Noul | P | Rows | Answers | Agree at 0.3 | Agree at 0.7 | Min margin | Rows under 0.1 |"
    yield "| --- | --- | --- | --- | --- | --- | --- | --- |"
    for row in report["agreement"]:
        agree = [f"{row['agree'][cut] / row['answers']:.0%}" for cut in CUTS]
        yield (
            f"| {row['kind']} | {row['prop']} | {row['rows']} | {row['answers']} | "
            f"{agree[0]} | {agree[1]} | {row['min_margin']:+.2f} | {len(row.get('short', []))} |"
        )
    yield ""
    yield f"Answers apart with and without the nouls: {report['answers_apart']}"
    yield f"pool_svs: checked {report['pool_svs']['checked']}, differs {report['pool_svs']['differs']}"


def report(args: argparse.Namespace) -> None:
    out = Path(args.out)
    labels = load_labels()
    nouls, plain, base = _runs(out, args.arm), _runs(out, "plain"), _runs(out, "base")
    result = {
        "runs": {args.arm: len(nouls), "plain": len(plain), "base": len(base)},
        "agreement": _agreement(labels, nouls),
        "answers_apart": _answers_apart(nouls, plain),
        "pool_svs": _pool_svs({"base": base, args.arm: nouls, "plain": plain}),
    }
    (out / f"report-{args.arm}.json").write_text(json.dumps(result, indent=1) + "\n")
    print("\n".join(_markdown(result)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run")
    run_parser.add_argument(
        "--arm",
        required=True,
        help="the run's name: plain (no move slots), base, or any other name on the Jev "
        "route, and any name starting with g on the Gemini route, gplain with no decision "
        "model",
    )
    run_parser.add_argument("--run", type=int, required=True)
    run_parser.add_argument("--out", required=True)
    run_parser.add_argument("--limit", type=int, default=None)
    run_parser.add_argument("--src", default=None)
    report_parser = commands.add_parser("report")
    report_parser.add_argument("--out", required=True)
    report_parser.add_argument("--arm", default="nouls", help="the Jev arm to report")
    gemini_parser = commands.add_parser("gemini-report")
    gemini_parser.add_argument("--out", required=True)
    args = parser.parse_args()
    {"run": run, "report": report, "gemini-report": gemini_report}[args.command](args)


if __name__ == "__main__":
    main()
