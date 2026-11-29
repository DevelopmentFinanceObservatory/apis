"""Measure the house-move nouls (``split|P``, ``narrow|P``) against their labels, live.

The house move after the election asks, of each slot P the elected shape keys by and the
house rule's dataset's shape lacks, whether the query splits or narrows the measure by P
(`jev_request.move_questions`), and the answers decide the move
(`phase_rank_bind._move_verdict`). This script measures them on the labelled cases in
``tests/fixtures/house_move_labels.yaml``; the gate and rebind records apply to trees that
still have them.

Subcommands:

- ``run`` posts each labelled case to the app in process (the corpus request for a corpus
  case, a raw-text request otherwise) and appends one JSON line per case to
  ``<out>/<arm><run>.jsonl``: the answer, the size of every candidate pool derivation
  reads (``pool_svs``), each gate verdict with the slots it would ask about, each seat
  line, and each bind over the house default with its request size, tokens and every
  answer, and each gate call's tables and readings (`phase_rank_bind._house_move_context`).
  Arms ``nouls``, ``house``, ``inline`` and ``context`` run the tree as it is under their own names,
  ``plain`` without move slots, and ``base`` the source tree ``--src`` names (a ``git
  archive`` of the base revision), which logs no gate. Cases already in the file are skipped, so a run resumes chunk by chunk
  (``--limit``).
- ``direct`` asks every labelled case's ``split|P`` nouls alone, over the variable phrase
  and query its ``nouls1`` bind read, for its labelled slots and the slots its gate calls
  named. Jev answers each question over the state and that question alone, so a direct
  answer reads as the bind's would.
- ``narrow --variant`` asks a ``narrow|P`` wording alone (`NARROW_VARIANTS`; ``inline`` is
  the one the bind asks) over the tables and readings the ``context`` arm recorded for
  each gate call, and ``variants`` compares the wordings: agreement, margin and the
  case-level verdicts with ``split|P`` from the direct runs.
- ``report`` prints a Markdown summary and writes ``<out>/report.json``: agreement with
  the labels at the 0.3 and 0.7 cuts and the margin; the gate's disagreements with the
  noul rule (allow when every noul is below 0.3, refuse when any reaches 0.7, keep the
  pick between); tokens per bind over the house default with and without the nouls; the
  drift of that bind's other answers against the noise between the two ``plain`` runs;
  and the ``pool_svs`` sizes of each arm against ``base``.

Needs the Jev key, the Gemini key and the dev graph settings the corpus runs use, with
``SEARCH_BINDER=jev`` and ``SEARCH_JEV_TRAFFIC_PCT=100``.

Usage:
    uv run --no-sync python scripts/measure_house_move_nouls.py run --arm nouls --run 1 \\
        --out runs/house-move --limit 20
    uv run --no-sync python scripts/measure_house_move_nouls.py run --arm base --run 1 \\
        --out runs/house-move --src /path/to/base-export/src
    uv run --no-sync python scripts/measure_house_move_nouls.py direct --run 1 --out runs/house-move
    uv run --no-sync python scripts/measure_house_move_nouls.py report --out runs/house-move
"""

from __future__ import annotations

import argparse
import asyncio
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
from typesafe_sdk import NoulCriteria, NoulModel

_REPO_ROOT = Path(__file__).resolve().parents[1]
LABELS = _REPO_ROOT / "tests" / "fixtures" / "house_move_labels.yaml"
CUTS = (0.3, 0.7)
KINDS = ("split", "narrow")
_MARGIN = 0.1
# The slots a DAC2a shape keys by and the CRS lacks: the questions a DAC2a-to-CRS move asks.
_REVERSE_SLOTS = ("dac2aAidType", "dacTypeOfFinance", "nettingBasis", "financialFlowType")
_REASON_RE = re.compile(r'"reason": "([a-z_]+)"')

_record: dict[str, Any] | None = None
_in_rebind: contextvars.ContextVar[bool] = contextvars.ContextVar("in_rebind", default=False)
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


GEMINI_ARMS = ("gemini", "gplain")
"""Run arms on the Gemini route, as is every arm whose name starts with ``g``: each asks
the decision model the move questions (`SearchSettings.move_decision_model`) but
``gplain``, which asks nothing."""


def _install_spies(arm: str) -> None:
    """Patch the engine to record into `_record`. Every patch records and calls through."""
    from search.engine.binders import jev as jev_module
    from search.engine.region import phase_intake, phase_rank_bind

    derive = phase_intake._derive_pool

    async def derive_pool(state, pool, *, timings):
        if _record is not None:
            key = "seat_pool_svs" if _in_seat.get() else "pool_svs"
            _record[key].append(len(list(pool)))
        return await derive(state, pool, timings=timings)

    _patch(phase_intake, "_derive_pool", derive_pool)
    if hasattr(phase_rank_bind, "_derive_pool"):
        _patch(phase_rank_bind, "_derive_pool", derive_pool)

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
            _record["rebinds" if _in_rebind.get() else "binds"].append(entry)
        return result, call

    _patch(jev_module.JevBinder, "elect", recorded_elect)

    from search.engine.binders.gemini import GeminiBinder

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

    request_fn = jev_module.JevBinder._request

    async def recorded_request(self, state, questions):
        answers, call = await request_fn(self, state, questions)
        if _record is not None and _in_rebind.get():
            _record["rebind_answers"].append(
                {"nouls": dict(answers.nouls), "choices": dict(answers.choices)}
            )
        return answers, call

    _patch(jev_module.JevBinder, "_request", recorded_request)

    if not hasattr(phase_rank_bind, "_house_dataset_seat"):
        return
    seat = phase_rank_bind._house_dataset_seat

    async def recorded_seat(*args, **kwargs):
        token = _in_seat.set(True)
        try:
            return await seat(*args, **kwargs)
        finally:
            _in_seat.reset(token)

    _patch(phase_rank_bind, "_house_dataset_seat", recorded_seat)

    no_election = phase_rank_bind._house_shapes_without_election

    async def recorded_no_election(*args, **kwargs):
        token = _in_seat.set(True)
        try:
            return await no_election(*args, **kwargs)
        finally:
            _in_seat.reset(token)

    _patch(phase_rank_bind, "_house_shapes_without_election", recorded_no_election)

    if hasattr(phase_rank_bind, "_bound_again_on_jev"):
        rebind = phase_rank_bind._bound_again_on_jev

        async def recorded_rebind(*args, **kwargs):
            token = _in_rebind.set(True)
            try:
                return await rebind(*args, **kwargs)
            finally:
                _in_rebind.reset(token)

        _patch(phase_rank_bind, "_bound_again_on_jev", recorded_rebind)
    if arm == "plain":
        _patch(phase_rank_bind, "_house_move_slots", lambda pick, added: ())
    if arm.startswith("reelect"):
        # The move states the house table by `election.reelect` on Jev as on Gemini, in
        # place of the bind over the two tables, so the settled bindings of the two can be
        # compared case by case.
        async def reelected(state, output, request, pair, reads, candidate, *, jev, series):
            moved = phase_rank_bind._moved_to_seat(state, output, request, candidate, series=series)
            return moved, None, {}

        _patch(phase_rank_bind, "_bound_again_on_jev", reelected)
    if not hasattr(phase_rank_bind, "move_keeps_reading"):
        return
    gate = phase_rank_bind.move_keeps_reading
    slots_of = phase_rank_bind._house_move_slots
    context_of = phase_rank_bind._house_move_context

    def recorded_gate(state, pick, added, bindings, *, query_text):
        verdict = gate(state, pick, added, bindings, query_text=query_text)
        if _record is not None:
            _record["gates"].append(
                {
                    "where": "seat" if _in_seat.get() else "pool",
                    "pick": pick.shape_id,
                    "added": added.shape_id,
                    "slots": [list(slot) for slot in slots_of(pick, added)],
                    "verdict": verdict,
                    "variable": state.variable,
                    "query": query_text,
                    "context": context_of(
                        state,
                        pick,
                        phase_rank_bind._HouseCandidate(
                            shape=added, read=phase_rank_bind._shape_qualifiers(state, added)
                        ),
                        bindings,
                    ),
                }
            )
        return verdict

    _patch(phase_rank_bind, "move_keeps_reading", recorded_gate)


class _SeatLines(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage()
        if _record is not None and message.startswith("house_dataset_seat "):
            _record["seats"].append(json.loads(message.split(" ", 1)[1]))


def _request_body(case: dict[str, Any], corpus: Mapping[str, Any]) -> dict:
    from search.eval.runner import build_request
    from search.models import ResolveRequest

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
    from search.engine import config
    from search.eval.cases import load_cases

    if args.arm.startswith("g"):
        model = "" if args.arm == "gplain" else "gemini-decision-1"
        update = {"binder": "gemini", "move_decision_model": model}
        _patch(config, "_SETTINGS", config.settings().model_copy(update=update))
    _install_spies(args.arm)
    handler = _SeatLines(level=logging.INFO)
    logger = logging.getLogger("search.engine.region.phase_rank_bind")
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
                "rebinds": [],
                "rebind_answers": [],
                "gemini_binds": [],
                "gates": [],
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


# --- direct ------------------------------------------------------------------------------


def _direct_slots(
    case: dict[str, Any], row: dict | None, nouns: Mapping[str, str]
) -> list[tuple[str, str]]:
    """The slots `case`'s direct request asks about: its labelled slots and those its gate
    calls named, each with the noun the bind's request names it by (`nouns`)."""
    slots = {prop: nouns[prop] for prop in case["slots"]}
    for gate in (row or {}).get("gates", []):
        for prop, noun in gate["slots"]:
            slots.setdefault(prop, noun)
    return list(slots.items())


def _slot_nouns(runs: list[dict[str, dict]]) -> dict[str, str]:
    """The noun each slot property's questions name it by, as the gate calls of `runs`
    recorded it (`phase_rank_bind._house_move_slots`)."""
    return {
        prop: noun
        for run in runs
        for row in run.values()
        for gate in row.get("gates", [])
        for prop, noun in gate["slots"]
    }


def direct(args: argparse.Namespace) -> None:
    from search.engine.binders.jev_client import ask
    from search.engine.binders.jev_request import move_questions
    from search.engine.config import settings

    out = Path(args.out)
    first = _read_jsonl(out / "nouls1.jsonl")
    nouns = _slot_nouns(_runs(out, "nouls"))
    path = out / f"direct{args.run}.jsonl"
    done = _read_jsonl(path)
    cases = [case for case in load_labels() if case["id"] not in done]
    unnamed = {prop for case in cases for prop in case["slots"]} - nouns.keys()
    if unnamed:
        raise SystemExit(f"no recorded noun for {sorted(unnamed)}; run the nouls arm first")

    async def one(case: dict[str, Any]) -> dict:
        row = first.get(case["id"])
        bind = (row or {}).get("binds") or [{}]
        variable = bind[0].get("variable") or case["question"]
        query = bind[0].get("query") or case["question"]
        slots = _direct_slots(case, row, nouns)
        response = await ask(
            {"variable_phrase": variable, "query": query},
            {
                qid: question
                for qid, question in move_questions(slots, field="query", context={}).items()
                if qid.startswith("split|")
            },
            settings=settings(),
        )
        return {
            "id": case["id"],
            "variable": variable,
            "query": query,
            "slots": [list(slot) for slot in slots],
            "nouls": dict(response.nouls),
            "input_tokens": response.usage.input_tokens,
        }

    async def every() -> list[dict]:
        return list(await asyncio.gather(*(one(case) for case in cases)))

    rows = asyncio.run(every())
    with path.open("a") as sink:
        for row in rows:
            sink.write(json.dumps(row) + "\n")
    print(f"direct{args.run}: covered {len(rows)} cases", flush=True)


# --- narrow variants ---------------------------------------------------------------------

_NARROW_TRUE_EXAMPLES = (
    "'education aid' or 'covid vaccines' where it has no sector, 'goods donations' or "
    "'budget support' where it has no modality, 'non-concessional loans' or 'concessional "
    "loans' where it has no instrument, 'other official flows' where it covers ODA alone"
)


def _worded(instructions: str, criteria: NoulCriteria) -> tuple[str, NoulCriteria]:
    return instructions, criteria


def _narrow_house(label: str, context: Mapping[str, str]) -> NoulModel:
    """The house table and its reading as state fields (``house_table``, ``house_reading``),
    the question naming them."""
    instructions, criteria = _worded(
        f"Does `query` limit the measure to one particular {label}, or to a kind only a "
        f"{label} tells apart, that the measure in `house_table` cannot state? "
        "`house_reading` is what that measure reads in the query, and what it covers when the "
        "query names none of its values.",
        {
            "true": f"The query names a {label}, a synonym or a narrower term that "
            f"`house_table` has no value for and does not cover in full ({_NARROW_TRUE_EXAMPLES}).",
            "false": f"Every {label} the words imply is one `house_reading` states or "
            "`house_table` covers in full, as 'ODA' where it reads aid type 'official "
            "development assistance'; or the words name a donor, recipient, year, channel or "
            f"exclusion and no {label}.",
        },
    )
    return NoulModel(type="noul", instructions=instructions, criteria=criteria)


def _narrow_inline(label: str, context: Mapping[str, str]) -> NoulModel:
    """The wording the bind asks, quoting the house table in the question
    (`jev_request.narrow_question`)."""
    from search.engine.binders.jev_request import narrow_question

    return narrow_question(
        label,
        field="query",
        house_table=context["house_table"],
        house_reading=context["house_reading"],
    )


def _narrow_both(label: str, context: Mapping[str, str]) -> NoulModel:
    instructions, criteria = _worded(
        f"`query` is answered from `elected_table`, which can restrict the measure by {label}, "
        f"or from `house_table`, which has no {label}. `elected_reading` and `house_reading` "
        f"are what each reads in the query. Does `query` restrict the measure by {label} in a "
        "way `house_table` loses?",
        {
            "true": f"The words name a {label} value or kind that `elected_reading` holds and "
            "`house_reading` has no counterpart for, as 'education aid' read as sector "
            "'education' against aid type 'official development assistance', or 'goods "
            "donations' or 'non-concessional loans'.",
            "false": "Both readings state what the words name, as 'ODA' read as flow 'official "
            "development assistance' and as aid type 'official development assistance'; or "
            f"`house_table` covers every {label} the words imply; or the words name no {label}.",
        },
    )
    return NoulModel(type="noul", instructions=instructions, criteria=criteria)


def _narrow_readings(label: str, context: Mapping[str, str]) -> NoulModel:
    instructions, criteria = _worded(
        f"`elected_reading` is what a table with a {label} reads in `query`, and "
        f"`house_reading` what a table without one reads. Does `query` name a {label} value "
        "or kind that only `elected_reading` states?",
        {
            "true": f"`elected_reading` holds a {label} value the words name and "
            "`house_reading` states nothing that means the same, as sector 'education' for "
            "'education aid', modality 'goods donations', instrument 'debt instrument' for "
            "'loans'.",
            "false": "Both readings state the same thing in their own words, as flow 'official "
            "development assistance' and aid type 'official development assistance' for 'ODA'; "
            f"or the words name no {label}, whatever either reading holds.",
        },
    )
    return NoulModel(type="noul", instructions=instructions, criteria=criteria)


NARROW_VARIANTS = {
    "house": (("house_table", "house_reading"), _narrow_house),
    "inline": ((), _narrow_inline),
    "both": (("elected_table", "house_table", "elected_reading", "house_reading"), _narrow_both),
    "readings": (("elected_reading", "house_reading"), _narrow_readings),
}
"""Candidate wordings of ``narrow|P`` that name the house rule's dataset: the state fields
each reads (`phase_rank_bind._house_move_context`) and its instructions and criteria."""


def _split_inline(label: str, context: Mapping[str, str]) -> NoulModel:
    """``split|P`` quoting the house table and its reading in the question: a split the
    house table can give reads false, since the move keeps it."""
    instructions, criteria = _worded(
        f"Does `query` ask for the measure split by {label}, in a way the measure "
        f"{context['house_table']} cannot give? That measure splits only by the parts it "
        f"lists as selectable, and reads the query as {context['house_reading']}.",
        {
            "true": f"It asks a separate figure for each {label}, or which {label}s rank "
            "highest ('by sector', 'per sector', 'for each type of flow', 'which sectors got "
            "the most'), and no part that measure lists gives the same split.",
            "false": "That measure lists a part giving the same split, as 'by purpose' or 'by "
            "modality' where it is selectable by CRS purpose or CRS cooperation modality; or "
            f"one figure over every {label} together ('across all sectors', 'all sectors "
            f"combined'), {label} inside another name ('the private sector'), a denied "
            "split, or no mention.",
        },
    )
    return NoulModel(type="noul", instructions=instructions, criteria=criteria)


def _split_listed(label: str, context: Mapping[str, str]) -> NoulModel:
    """``split|P`` stating that the house table has no such slot, quoting the parts it
    does list and its reading of the query, and asking for a split none of them gives."""
    instructions, criteria = _worded(
        f"The measure {context['house_table']} has no {label}; its selectable parts are the "
        f"ones it lists, and it reads the query as {context['house_reading']}. Does `query` "
        f"ask for a separate figure per {label}, or a ranking of {label}s, that none of those "
        "listed parts gives?",
        {
            "true": f"It asks a figure for each {label} or which {label}s rank highest ('by "
            "sector', 'per sector', 'for each type of flow', 'which sectors got the most'), and "
            "the listed parts are about something else, as an aid type or a netting basis is no "
            "sector.",
            "false": "A listed part names what the query splits by in other words, as 'by "
            "purpose' or 'by modality' on a measure selectable by CRS purpose or CRS "
            f"cooperation modality; or one figure over every {label} ('across all sectors', "
            f"'all sectors combined'), {label} inside another name ('the private sector'), a "
            "denied split, or no mention.",
        },
    )
    return NoulModel(type="noul", instructions=instructions, criteria=criteria)


DECISION_MODEL = "gemini-decision-1"
"""The decision model `narrow --vendor gemini` asks."""

SPLIT_VARIANTS = {"inline": ((), _split_inline), "listed": ((), _split_listed)}
"""Candidate wordings of ``split|P`` that name the house rule's dataset."""


def _variants_of(kind: str) -> Mapping[str, tuple]:
    return NARROW_VARIANTS if kind == "narrow" else SPLIT_VARIANTS


def _contexts(row: dict | None) -> list[dict[str, Any]]:
    """The distinct pairs `row`'s gate calls judged, each with its slots and context."""
    seen: dict[tuple, dict] = {}
    for gate in (row or {}).get("gates", []):
        if "context" in gate:
            seen.setdefault((gate["pick"], gate["added"]), gate)
    return list(seen.values())


def narrow(args: argparse.Namespace) -> None:
    """Ask the ``narrow|P`` or ``split|P`` (`args.kind`) variant `args.variant` alone for
    every labelled case: one request
    per pair the case's ``context`` run judged, over that pair's context, and for each
    labelled slot no pair covers, a request over the context another case recorded for a
    pair with that slot (``fallback`` true)."""
    from search.engine.binders.gemini_decision import decide
    from search.engine.binders.jev_client import ask
    from search.engine.config import settings

    out = Path(args.out)
    gemini = args.vendor == "gemini"
    decision_settings = settings().model_copy(update={"move_decision_model": DECISION_MODEL})
    limit = asyncio.Semaphore(16)
    context_rows = _read_jsonl(out / "context1.jsonl")
    first = _read_jsonl(out / "nouls1.jsonl")
    nouns = _slot_nouns(_runs(out, "nouls"))
    kind = args.kind
    keys, build = _variants_of(kind)[args.variant]
    by_slot: dict[str, dict] = {}
    for row in context_rows.values():
        for gate in _contexts(row):
            for prop, _noun in gate["slots"]:
                by_slot.setdefault(prop, gate)
    path = out / f"{kind}_{args.variant}{'_gemini' if gemini else ''}{args.run}.jsonl"
    done = _read_jsonl(path)
    cases = [case for case in load_labels() if case["id"] not in done]

    async def ask_pair(case, gate, props, fallback) -> dict:
        if fallback:
            bind = (first.get(case["id"]) or {}).get("binds") or [{}]
            variable = bind[0].get("variable") or case["question"]
            query = bind[0].get("query") or case["question"]
        else:
            variable, query = gate["variable"], gate["query"] or case["question"]
        state = {"variable_phrase": variable, "query": query}
        state.update({key: gate["context"][key] for key in keys})
        questions = {}
        for prop in props:
            questions[f"{kind}|{prop}"] = build(nouns[prop], gate["context"])
        if gemini:
            async with limit:
                answers = await decide(state, questions, settings=decision_settings)
            return {
                "nouls": answers.nouls,
                "fallback": dict.fromkeys(props, fallback),
                "input_tokens": answers.input_tokens,
                "ms": [answers.ms],
            }
        response = await ask(state, questions, settings=settings())
        return {
            "nouls": dict(response.nouls),
            "fallback": dict.fromkeys(props, fallback),
            "input_tokens": response.usage.input_tokens,
            "ms": [round(response.seconds * 1000)],
        }

    async def one(case: dict[str, Any]) -> dict:
        row = context_rows.get(case["id"])
        asks = []
        covered: set[str] = set()
        for gate in _contexts(row):
            props = [prop for prop, _noun in gate["slots"]]
            covered.update(props)
            asks.append(ask_pair(case, gate, props, False))
        missing = [prop for prop in case["slots"] if prop not in covered]
        groups: dict[int, list[str]] = {}
        for prop in missing:
            groups.setdefault(id(by_slot[prop]), []).append(prop)
        asks.extend(ask_pair(case, by_slot[props[0]], props, True) for props in groups.values())
        merged: dict[str, Any] = {
            "id": case["id"],
            "nouls": {},
            "fallback": {},
            "input_tokens": 0,
            "ms": [],
        }
        for result in await asyncio.gather(*asks):
            merged["nouls"].update(result["nouls"])
            merged["fallback"].update(result["fallback"])
            merged["input_tokens"] += result["input_tokens"] or 0
            merged["ms"] += result["ms"]
        return merged

    async def every() -> list[dict]:
        return list(await asyncio.gather(*(one(case) for case in cases)))

    rows = asyncio.run(every())
    with path.open("a") as sink:
        for row in rows:
            sink.write(json.dumps(row) + "\n")
    print(f"{path.stem}: covered {len(rows)} cases", flush=True)


def _case_verdicts(
    labels: list[dict[str, Any]], split: list[dict[str, dict]], narrow: list[dict[str, dict]]
) -> dict[str, int]:
    """Each case's verdict under the rule (refuse when any of its labelled nouls reaches 0.7
    in any run, allow when all stay below 0.3, else the middle band) against its
    ``expect``, as ``expect>verdict`` counts. A case labelling both directions of a pair
    with ``expect: allow`` counts apart, as ``mixed``."""
    counts: dict[str, int] = {}
    for case in labels:
        slots = case["slots"]
        if case["expect"] == "allow" and any(v["split"] or v["narrow"] for v in slots.values()):
            counts["mixed"] = counts.get("mixed", 0) + 1
            continue
        values = [
            run[case["id"]]["nouls"][qid]
            for prop in slots
            for kind, runs in (("split", split), ("narrow", narrow))
            for run in runs
            if case["id"] in run and (qid := f"{kind}|{prop}") in run[case["id"]]["nouls"]
        ]
        if not values:
            verdict = "unasked"
        elif max(values) >= CUTS[1]:
            verdict = "refuse"
        elif max(values) < CUTS[0]:
            verdict = "allow"
        else:
            verdict = "middle"
        key = f"{case['expect']}>{verdict}"
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def _narrow_only(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if row["kind"] == "narrow"]


def variants(args: argparse.Namespace) -> None:
    """Print, for ``narrow|P`` as asked in the direct runs and for each variant measured,
    agreement at both cuts, the margin, the rows under 0.1 margin, and the case-level
    verdicts against the labels with ``split|P`` from the direct runs."""
    out = Path(args.out)
    labels = load_labels()
    direct_runs = _runs(out, "direct")
    arms = {"v1": direct_runs}
    for name in NARROW_VARIANTS:
        if runs := _runs(out, f"narrow_{name}"):
            arms[name] = runs
    result = {}
    lines = [
        "| Variant | Rows | Answers | Agree at 0.3 | Agree at 0.7 | Min margin | Rows under 0.1 | "
        "Case verdicts |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, runs in arms.items():
        (row,) = [
            r for r in _narrow_only(_agreement(labels, runs, rebind=False)) if r["prop"] == "all"
        ]
        cases = _case_verdicts(labels, direct_runs, runs)
        result[name] = {"agreement": row, "cases": cases}
        agree = [f"{row['agree'][cut] / row['answers']:.0%}" for cut in CUTS]
        lines.append(
            f"| {name} | {row['rows']} | {row['answers']} | {agree[0]} | {agree[1]} | "
            f"{row['min_margin']:+.2f} | {len(row.get('short', []))} | {cases} |"
        )
    narrow_runs = _runs(out, "narrow_inline") or direct_runs
    split_arms = {"v1": direct_runs}
    for name in SPLIT_VARIANTS:
        if runs := _runs(out, f"split_{name}"):
            split_arms[name] = runs
    lines += ["", lines[0].replace("Variant", "Split variant"), lines[1]]
    for name, runs in split_arms.items():
        rows = [r for r in _agreement(labels, runs, rebind=False) if r["kind"] == "split"]
        (row,) = [r for r in rows if r["prop"] == "all"]
        cases = _case_verdicts(labels, runs, narrow_runs)
        reverse = [r for r in rows if r["prop"] in _REVERSE_SLOTS]
        result[f"split_{name}"] = {"agreement": row, "cases": cases, "reverse": reverse}
        agree = [f"{row['agree'][cut] / row['answers']:.0%}" for cut in CUTS]
        lines.append(
            f"| {name} | {row['rows']} | {row['answers']} | {agree[0]} | {agree[1]} | "
            f"{row['min_margin']:+.2f} | {len(row.get('short', []))} | {cases} |"
        )
        for r in reverse:
            lines.append(
                f"|   {r['prop']} | {r['rows']} | {r['answers']} | "
                + " | ".join(f"{r['agree'][cut] / r['answers']:.0%}" for cut in CUTS)
                + f" | {r['min_margin']:+.2f} | {len(r.get('short', []))} | |"
            )
    lines += [
        "",
        "| Vendor | Noul | Rows | Answers | Agree at 0.3 | Agree at 0.7 | Min margin | "
        "Rows under 0.1 | Case verdicts | ms p50 / p90 | Input tokens a case |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for vendor, suffix in (("jev", ""), ("gemini", "_gemini")):
        split_runs = _runs(out, f"split_inline{suffix}")
        narrow_runs = _runs(out, f"narrow_inline{suffix}")
        if not split_runs or not narrow_runs:
            continue
        cases = _case_verdicts(labels, split_runs, narrow_runs)
        entry: dict[str, Any] = {"cases": cases}
        for kind, runs in (("split", split_runs), ("narrow", narrow_runs)):
            rows = [r for r in _agreement(labels, runs, rebind=False) if r["kind"] == kind]
            (row,) = [r for r in rows if r["prop"] == "all"]
            ms = sorted(m for run in runs for case in run.values() for m in case.get("ms", []))
            tokens = [case["input_tokens"] for run in runs for case in run.values()]
            timing = f"{ms[len(ms) // 2]} / {ms[int(len(ms) * 0.9)]}" if ms else "-"
            entry[kind] = {
                "agreement": row,
                "reverse": [r for r in rows if r["prop"] in _REVERSE_SLOTS],
                "ms": ms,
                "input_tokens_mean": sum(tokens) / len(tokens),
            }
            agree = [f"{row['agree'][cut] / row['answers']:.0%}" for cut in CUTS]
            lines.append(
                f"| {vendor} | {kind} | {row['rows']} | {row['answers']} | {agree[0]} | "
                f"{agree[1]} | {row['min_margin']:+.2f} | {len(row.get('short', []))} | "
                f"{cases if kind == 'split' else ''} | {timing} | "
                f"{sum(tokens) / len(tokens):,.0f} |"
            )
        result[f"vendor_{vendor}"] = entry
    (out / "variants.json").write_text(json.dumps(result, indent=1) + "\n")
    print("\n".join(lines))


# --- report ------------------------------------------------------------------------------


def _runs(out: Path, prefix: str) -> list[dict[str, dict]]:
    return [
        _read_jsonl(path)
        for path in sorted(out.glob(f"{prefix}[0-9]*.jsonl"))
        if path.stem[len(prefix) :].isdigit()
    ]


def _rebind_nouls(row: dict | None) -> dict[str, float]:
    found: dict[str, float] = {}
    for seat in (row or {}).get("seats", []):
        found.update(seat.get("nouls") or {})
    return found


def _probabilities(
    case: dict[str, Any], prop: str, kind: str, runs: list[dict[str, dict]], *, rebind: bool
) -> list[float]:
    qid = f"{kind}|{prop}"
    got = []
    for run in runs:
        row = run.get(case["id"])
        answers = _rebind_nouls(row) if rebind else (row or {}).get("nouls", {})
        if qid in answers:
            got.append(answers[qid])
    return got


def _agreement(
    labels: list[dict[str, Any]], runs: list[dict[str, dict]], *, rebind: bool
) -> list[dict[str, Any]]:
    """One row per noul kind and slot: rows answered, agreement at each cut, the smallest
    margin and the rows short of `_MARGIN`."""
    table: dict[tuple[str, str], dict[str, Any]] = {}
    for case in labels:
        for prop, label in case["slots"].items():
            for kind in KINDS:
                got = _probabilities(case, prop, kind, runs, rebind=rebind)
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


def _noul_verdict(answers: list[dict[str, float]], slots: list[list[str]]) -> str:
    qids = [f"{kind}|{prop}" for prop, _noun in slots for kind in KINDS]
    values = [run[qid] for run in answers for qid in qids if qid in run]
    if not values:
        return "unasked"
    if max(values) >= CUTS[1]:
        return "refuse"
    if max(values) < CUTS[0]:
        return "allow"
    return "middle"


def _gate_disagreements(
    labels: list[dict[str, Any]], nouls: list[dict[str, dict]], direct: list[dict[str, dict]]
) -> list[dict[str, Any]]:
    rows = []
    for case in labels:
        first = nouls[0].get(case["id"]) if nouls else None
        rebinds = [_rebind_nouls(run.get(case["id"])) for run in nouls]
        seen: set[tuple] = set()
        for gate in (first or {}).get("gates", []):
            key = (gate["where"], gate["pick"], gate["added"])
            if key in seen:
                continue
            seen.add(key)
            # A seat's own bind answers its pair's questions; any other gate reads the
            # questions asked alone.
            asked = {f"{kind}|{prop}" for prop, _noun in gate["slots"] for kind in KINDS}
            from_rebind = gate["where"] == "seat" and any(asked & run.keys() for run in rebinds)
            answers = (
                rebinds
                if from_rebind
                else [d[case["id"]]["nouls"] for d in direct if case["id"] in d]
            )
            verdict = _noul_verdict(answers, gate["slots"])
            if (verdict == "allow") is gate["verdict"]:
                continue
            qids = [f"{kind}|{prop}" for prop, _noun in gate["slots"] for kind in KINDS]
            rows.append(
                {
                    "id": case["id"],
                    "question": case["question"],
                    "where": gate["where"],
                    "pick": gate["pick"],
                    "added": gate["added"],
                    "gate": "allow" if gate["verdict"] else "refuse",
                    "nouls": verdict,
                    "answers_from": "rebind" if from_rebind else "direct",
                    "highest": sorted(
                        (
                            (qid, round(max(run.get(qid, 0.0) for run in answers), 3))
                            for qid in qids
                        ),
                        key=lambda item: -item[1],
                    )[:3],
                }
            )
    return rows


def _tokens(nouls: list[dict[str, dict]], plain: list[dict[str, dict]]) -> dict[str, Any]:
    def per_case(runs: list[dict[str, dict]]) -> dict[str, list[int]]:
        found: dict[str, list[int]] = {}
        for run in runs:
            for case_id, row in run.items():
                for rebind in row.get("rebinds", []):
                    if rebind["input_tokens"] is not None:
                        found.setdefault(case_id, []).append(rebind["input_tokens"])
        return found

    with_nouls, without = per_case(nouls), per_case(plain)
    shared = sorted(with_nouls.keys() & without.keys())
    deltas = [statistics.mean(with_nouls[c]) - statistics.mean(without[c]) for c in shared]
    slots = {
        case_id: len(rebind["move_slots"])
        for run in nouls
        for case_id, row in run.items()
        for rebind in row.get("rebinds", [])
    }
    per_noul = [
        (statistics.mean(with_nouls[c]) - statistics.mean(without[c])) / (2 * slots[c])
        for c in shared
        if slots.get(c)
    ]
    return {
        "cases": len(shared),
        "with_nouls_mean": round(statistics.mean(v for c in shared for v in with_nouls[c]))
        if shared
        else None,
        "without_mean": round(statistics.mean(v for c in shared for v in without[c]))
        if shared
        else None,
        "delta_mean": round(statistics.mean(deltas)) if deltas else None,
        "delta_max": round(max(deltas)) if deltas else None,
        "per_noul_mean": round(statistics.mean(per_noul)) if per_noul else None,
    }


def _answers_of(row: dict | None) -> dict[str, float]:
    """A rebind's answers other than the move nouls: each noul, and each choice option as
    ``qid=option``."""
    found: dict[str, float] = {}
    for answers in (row or {}).get("rebind_answers", []):
        found.update(
            {
                qid: p
                for qid, p in answers["nouls"].items()
                if not qid.startswith(("split|", "narrow|"))
            }
        )
        for qid, options in answers["choices"].items():
            found.update({f"{qid}={option}": p for option, p in options.items()})
    return found


def _drift(nouls: list[dict[str, dict]], plain: list[dict[str, dict]]) -> dict[str, Any]:
    def differences(a: dict[str, dict], b: dict[str, dict]) -> list[float]:
        found = []
        for case_id in a.keys() & b.keys():
            x, y = _answers_of(a[case_id]), _answers_of(b[case_id])
            found.extend(abs(x[q] - y[q]) for q in x.keys() & y.keys())
        return found

    def summary(values: list[float]) -> dict[str, Any]:
        if not values:
            return {"answers": 0}
        ordered = sorted(values)
        return {
            "answers": len(values),
            "mean": round(statistics.mean(values), 4),
            "p90": round(ordered[int(0.9 * (len(ordered) - 1))], 4),
            "max": round(ordered[-1], 4),
        }

    noise = differences(plain[0], plain[1]) if len(plain) >= 2 else []
    drift = [v for n in nouls for p in plain for v in differences(n, p)]

    def elected(run: dict[str, dict], case_id: str) -> list:
        return [r["elected"] for r in run.get(case_id, {}).get("rebinds", [])]

    flips = sorted(
        {
            case_id
            for n in nouls
            for p in plain
            for case_id in n.keys() & p.keys()
            if elected(n, case_id)
            and elected(p, case_id)
            and elected(n, case_id) != elected(p, case_id)
        }
    )
    plain_flips = sorted(
        {
            case_id
            for case_id in (plain[0].keys() & plain[1].keys() if len(plain) >= 2 else ())
            if elected(plain[0], case_id) != elected(plain[1], case_id)
        }
    )
    return {
        "noise": summary(noise),
        "drift": summary(drift),
        "elected_differs": flips,
        "elected_differs_plain": plain_flips,
    }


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


def gemini_report(args: argparse.Namespace) -> None:
    """Print, for the ``gemini`` arm's seat answers, agreement with the labels, the gate
    disagreements, the decision call's time, tokens and cost, the drift of the Gemini
    binds' answers against the noise between the two ``gplain`` runs, and whether each
    seat moved and each pool was the same size as on ``gplain``."""
    out = Path(args.out)
    labels = load_labels()
    asked, plain = _runs(out, "gemini"), _runs(out, "gplain")
    seat_answers = [
        {
            case_id: {
                "nouls": {q: p for seat in row["seats"] for q, p in seat.get("nouls", {}).items()}
            }
            for case_id, row in run.items()
        }
        for run in asked
    ]
    rows = _agreement(labels, seat_answers, rebind=False)
    by_id = {case["id"]: case for case in labels}
    disagreements = []
    for n, run in enumerate(asked, 1):
        for case_id, row in run.items():
            for seat in row["seats"]:
                if not seat.get("move_slots") or case_id not in by_id:
                    continue
                verdict = _noul_verdict(
                    [seat.get("nouls", {})], [[prop, ""] for prop in seat["move_slots"]]
                )
                allowed = seat["gate"] if "gate" in seat else seat.get("verdict") == "move"
                gate = "allow" if allowed else "refuse"
                if verdict != gate:
                    top = sorted(seat.get("nouls", {}).items(), key=lambda item: -item[1])[:3]
                    disagreements.append(
                        {"run": n, "id": case_id, "gate": gate, "nouls": verdict, "top": top}
                    )
    calls = [
        seat["decision"]
        for run in asked
        for row in run.values()
        for seat in row["seats"]
        if "decision" in seat
    ]
    answered = [call for call in calls if "error" not in call]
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
        "gate_disagreements": disagreements,
        "decision": {
            "calls": len(calls),
            "failed": len(calls) - len(answered),
            "ms_p50": ms[len(ms) // 2] if ms else None,
            "ms_p90": ms[int(len(ms) * 0.9)] if ms else None,
            "ms_max": ms[-1] if ms else None,
            "input_tokens_mean": statistics.mean(c["input_tokens"] for c in answered)
            if answered
            else None,
            "usd_mean": statistics.mean(c["usd"] for c in answered) if answered else None,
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
    lines += ["", "Gate disagreements:"]
    lines += [f"- {d}" for d in disagreements]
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
    for source in ("rebind", "direct"):
        yield f"Agreement ({source} answers):"
        yield ""
        yield "| Noul | P | Rows | Answers | Agree at 0.3 | Agree at 0.7 | Min margin | Rows under 0.1 |"
        yield "| --- | --- | --- | --- | --- | --- | --- | --- |"
        for row in report["agreement"][source]:
            agree = [f"{row['agree'][cut] / row['answers']:.0%}" for cut in CUTS]
            yield (
                f"| {row['kind']} | {row['prop']} | {row['rows']} | {row['answers']} | "
                f"{agree[0]} | {agree[1]} | {row['min_margin']:+.2f} | {len(row.get('short', []))} |"
            )
        yield ""
    yield "Gate disagreements:"
    yield ""
    for row in report["gate_disagreements"]:
        yield (
            f"- {row['id']} ({row['where']}): gate {row['gate']}, nouls {row['nouls']} "
            f"({row['answers_from']}); highest {row['highest']}"
        )
    yield ""
    yield f"Tokens per rebind: {report['tokens']}"
    yield f"Drift: {report['drift']}"
    yield f"Answers apart with and without the nouls: {report['answers_apart']}"
    yield f"pool_svs: checked {report['pool_svs']['checked']}, differs {report['pool_svs']['differs']}"


def report(args: argparse.Namespace) -> None:
    out = Path(args.out)
    labels = load_labels()
    nouls, plain, base = _runs(out, args.arm), _runs(out, "plain"), _runs(out, "base")
    direct_runs = _runs(out, "direct")
    result = {
        "runs": {
            "nouls": len(nouls),
            "plain": len(plain),
            "base": len(base),
            "direct": len(direct_runs),
        },
        "agreement": {
            "rebind": _agreement(labels, nouls, rebind=True),
            "direct": _agreement(labels, direct_runs, rebind=False),
        },
        "gate_disagreements": _gate_disagreements(labels, nouls, direct_runs),
        "tokens": _tokens(nouls, plain),
        "drift": _drift(nouls, plain),
        "answers_apart": _answers_apart(nouls, plain),
        "pool_svs": _pool_svs({"base": base, args.arm: nouls, "plain": plain}),
    }
    name = "report.json" if args.arm == "nouls" else f"report-{args.arm}.json"
    (out / name).write_text(json.dumps(result, indent=1) + "\n")
    print("\n".join(_markdown(result)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run")
    run_parser.add_argument(
        "--arm",
        required=True,
        help="the run's name: nouls, plain (no move questions), base, context, house, inline "
        "or split on the Jev route, and any name starting with g on the Gemini route",
    )
    run_parser.add_argument("--run", type=int, required=True)
    run_parser.add_argument("--out", required=True)
    run_parser.add_argument("--limit", type=int, default=None)
    run_parser.add_argument("--src", default=None)
    direct_parser = commands.add_parser("direct")
    direct_parser.add_argument("--run", type=int, required=True)
    direct_parser.add_argument("--out", required=True)
    narrow_parser = commands.add_parser("narrow")
    narrow_parser.add_argument("--kind", choices=("narrow", "split"), default="narrow")
    narrow_parser.add_argument("--vendor", choices=("jev", "gemini"), default="jev")
    narrow_parser.add_argument(
        "--variant", choices=sorted({*NARROW_VARIANTS, *SPLIT_VARIANTS}), required=True
    )
    narrow_parser.add_argument("--run", type=int, required=True)
    narrow_parser.add_argument("--out", required=True)
    report_parser = commands.add_parser("report")
    report_parser.add_argument("--out", required=True)
    report_parser.add_argument(
        "--arm", default="nouls", help="the arm asking the nouls: nouls, house or inline"
    )
    variants_parser = commands.add_parser("variants")
    variants_parser.add_argument("--out", required=True)
    gemini_parser = commands.add_parser("gemini-report")
    gemini_parser.add_argument("--out", required=True)
    args = parser.parse_args()
    {
        "run": run,
        "direct": direct,
        "narrow": narrow,
        "report": report,
        "variants": variants,
        "gemini-report": gemini_report,
    }[args.command](args)


if __name__ == "__main__":
    main()
