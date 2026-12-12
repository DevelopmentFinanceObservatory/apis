"""Map a recorded v1 resolve response to the v2 answer of 05 section 5, and render MCP text.

`to_v2(envelope)` returns `(answer, issues)`. `issues` lists what the v2 shape could not carry
for this envelope, each as `(case_class, detail)`.

`render_mcp(answer, cut=...)` renders the text of the `search` tool under the rule of 05
section 4: the sentence, dataset id and assumptions of every part, candidates counted beyond
three per part, data text fenced. `cut=False` applies the stated rule only. `cut=True` adds the
cut rule this experiment proposes (see `CUT_STEPS`).

Placeholders, because v1 does not carry them: `release` and `read_on` are null, a dataset id is
`ds_` plus the hex of the v1 `spec_id`, and an edit's `set` names the v1 binding it clears.
"""

from __future__ import annotations

import json
from typing import Any

MAX_PARTS = 6
MAX_CANDIDATES = 6
MCP_LIMIT = 2000

AXIS_KIND = {
    "where": "place",
    "what": "measure",
    "when": "period",
    "how": "slot",
    "source": "source",
    "unit": "unit",
    "method": "method",
}
ROLE_KIND = {"origin": "provider", "destination": "recipient"}


def _ds(spec_id: str | None) -> dict[str, str] | None:
    if not spec_id:
        return None
    ident = "ds_" + spec_id.removeprefix("spec_")
    return {"id": ident, "href": f"/v2/datasets/{ident}"}


def _present(value: Any) -> bool:
    return value not in (None, "", [], {}, False)


def _tokens(plan: list[dict] | None, assumed: set[str]) -> list[dict]:
    out: list[dict] = []
    for tok in plan or []:
        if (tok.get("segment") or "heading") != "heading":
            continue
        text = tok.get("text") or ""
        if tok.get("kind") == "text" or not tok.get("axis"):
            if out and out[-1]["kind"] == "text":
                out[-1]["text"] += text
            elif text:
                out.append({"kind": "text", "text": text, "node": None, "origin": None})
            continue
        if not text:
            continue
        refs = tok.get("entity_refs") or []
        kind = ROLE_KIND.get(tok.get("role") or "", AXIS_KIND.get(tok["axis"], tok["axis"]))
        ref = tok.get("binding_ref")
        out.append(
            {
                "kind": kind,
                "text": text,
                "node": refs[0] if refs else None,
                "origin": "assumed" if ref and ref in assumed else "asked",
            }
        )
    return out


def _edit(ds: dict | None, about: str | None) -> dict:
    return {"base": ds["id"] if ds else None, "set": {about or "": None}}


def _coverage(res: dict) -> dict | None:
    cov = res.get("coverage") or {}
    dl = res.get("download") or {}
    head = res.get("headline") or {}
    sv = res.get("stat_vars") or {}
    window = dl.get("window") or cov.get("window") or {}
    dates = sv.get("data_date_range") or {}
    roles = head.get("role_counts") or {}
    missing = head.get("missing_year")
    out = {
        "places": max(roles.values()) if roles else None,
        "from": window.get("start_year") or dates.get("start"),
        "to": window.get("end_year") or dates.get("end"),
        "series": dl.get("series") or sv.get("served_count") or head.get("series"),
        "rows": dl.get("rows") or cov.get("observation_count"),
        "held_back": missing,
        "gaps_known": cov.get("kind") == "exact" if cov else None,
    }
    return out if any(v is not None for v in out.values()) else None


def _preview(res: dict) -> dict | None:
    obs = res.get("observations") or {}
    for series in obs.get("series") or []:
        points = series.get("points") or []
        if points:
            last = points[-1]
            unit = (res.get("facets") or {}).get("unit") or {}
            return {
                "label": res.get("measure_label"),
                "period": last.get("date"),
                "value": last.get("value"),
                "unit": unit.get("label") if isinstance(unit, dict) else None,
            }
    return None


def _warnings(items: list[dict] | None, spec_id: str | None, issues: list) -> list[dict]:
    out = []
    for w in items or []:
        if w.get("spec_id") and spec_id and w["spec_id"] != spec_id:
            issues.append(("warning about one candidate", w.get("code")))
            continue
        out.append({"code": w.get("code"), "detail": w.get("message")})
        if _present(w.get("params")):
            issues.append(("warning params", w.get("code")))
    return out


def _refusal_no_data(nd: dict, issues: list) -> dict:
    alternatives = []
    for opt in nd.get("options") or []:
        alt = {"label": opt.get("label"), "node": None, "edit": None}
        if opt.get("data_query"):
            issues.append(("alternative is a new question, no base", nd.get("reason")))
            alt["edit"] = {"base": None, "set": None}
        alternatives.append(alt)
    for ua in nd.get("unit_alternatives") or []:
        alternatives.append(
            {"label": ua.get("label"), "node": None, "edit": {"base": None, "set": {"unit": ua}}}
        )
        issues.append(("alternative is a new question, no base", "unit"))
    if nd.get("ambiguous_entities") or nd.get("ambiguous_sources"):
        issues.append(("name ambiguity without datasets", nd.get("reason")))
    if nd.get("data_query") and not nd.get("options"):
        issues.append(("alternative is a new question, no base", "data_query"))
    if nd.get("elected_count") is not None:
        issues.append(("no_data elected count", nd.get("reason")))
    return {
        "code": nd.get("reason"),
        "action": "fix" if alternatives else "stop",
        "detail": nd.get("message"),
        "pointer": None,
        "retry_after": None,
        "alternatives": alternatives,
        "next": None,
    }


def _part(index: int, p: dict, top_plan: list | None, issues: list) -> dict:
    status = p.get("status")
    spec = p.get("spec") or {}
    res = spec.get("resolved") or {}
    ds = _ds(spec.get("spec_id"))
    assumptions_v1 = p.get("assumptions") or []
    assumed = {a.get("binding_ref") for a in assumptions_v1 if a.get("binding_ref")}
    plan = p.get("sentence_plan") or res.get("sentence_plan")
    if plan is None and top_plan:
        plan = [t for t in top_plan if t.get("part_index") in (index, None)]
    out: dict[str, Any] = {
        "index": index,
        "question": p.get("variable_text"),
        "status": status,
        "dataset": ds,
        "sentence": p.get("rendered_sentence") or res.get("rendered_sentence"),
        "tokens": _tokens(plan, assumed),
        "assumptions": [
            {
                "code": a.get("kind"),
                "about": a.get("binding_ref"),
                "value": a.get("refs") or None,
                "edit": _edit(ds, a.get("binding_ref")),
            }
            for a in assumptions_v1
        ],
        "departures": [
            {
                "code": d.get("code"),
                "about": d.get("binding_ref"),
                "asked": d.get("asked"),
                "served": d.get("shown"),
                "edit": _edit(ds, d.get("binding_ref")),
            }
            for d in p.get("departures") or []
        ],
        "coverage": _coverage(res) if status == "definite" else None,
        "members": {"count": (res.get("stat_vars") or {}).get("member_count")}
        if (res.get("stat_vars") or {}).get("member_count") is not None
        else None,
        "candidates": None,
        "preview": _preview(res) if status == "definite" else None,
        "refusal": None,
        "warnings": _warnings(p.get("warnings"), spec.get("spec_id"), issues),
        "partial": False,
    }
    if any(_present(a.get("text")) for a in assumptions_v1):
        issues.append(("assumption display text", "assumptions[].text"))
    if any(_present(d.get("text")) for d in p.get("departures") or []):
        issues.append(("departure display text", "departures[].text"))
    if p.get("operations"):
        issues.append(
            ("part asks a computation", ",".join(o.get("verb", "") for o in p["operations"]))
        )
    if status == "definite" and not out["sentence"]:
        issues.append(("definite part without a sentence", ""))
    groups = res.get("entity_groups") or []
    if isinstance(groups, dict):
        groups = [g for v in groups.values() for g in (v if isinstance(v, list) else [v])]
    groups = [g for g in groups if isinstance(g, dict)]
    if any(_present(g.get("left_out")) or g.get("sum_differs") for g in groups):
        issues.append(("group facts", "left_out or sum_differs"))
    if _present((res.get("stat_vars") or {}).get("source_codes")):
        issues.append(("publisher series codes", "stat_vars.source_codes"))
    if status == "candidates":
        cs = p.get("candidates") or {}
        specs = cs.get("specs") or []
        out["candidates"] = [
            {
                "dataset": _ds(s.get("spec_id")),
                "sentence": (s.get("resolved") or {}).get("rendered_sentence"),
                "reason": (s.get("resolved") or {}).get("basis"),
            }
            for s in specs[:MAX_CANDIDATES]
        ]
        sentences = [c["sentence"] for c in out["candidates"]]
        if len(set(sentences)) < len(sentences):
            issues.append(("candidates share a sentence", str(len(sentences))))
        if len(specs) > MAX_CANDIDATES or cs.get("truncated"):
            issues.append(("candidates beyond the cap", str(len(specs))))
        if _present(p.get("reading_assumptions")):
            issues.append(("per-candidate assumptions", "reading_assumptions"))
    if status == "no_data":
        out["refusal"] = _refusal_no_data(p.get("no_data") or {}, issues)
    if status == "unsupported":
        u = p.get("unsupported") or {}
        out["refusal"] = {
            "code": u.get("code"),
            "action": "stop",
            "detail": u.get("detail"),
            "pointer": u.get("pointer"),
            "retry_after": None,
            "alternatives": [],
            "next": None,
        }
    return out


def to_v2(env: dict) -> tuple[dict, list[tuple[str, str]]]:
    issues: list[tuple[str, str]] = []
    echo = env.get("query_echo") or {}
    diag = env.get("diagnostics") or {}
    answer: dict[str, Any] = {
        "release": None,
        "question": echo.get("raw_query"),
        "status": None,
        "sentence": None,
        "parts": [],
        "refusal": None,
        "warnings": _warnings(diag.get("warnings"), None, issues),
        "guides": None,
        "next": [],
        "read_on": None,
    }
    kind = env.get("kind")
    if kind == "declined":
        reason = env.get("reason")
        nxt = (
            [{"action": "run_steps", "method": "POST", "href": "/v2/datasets", "body": None}]
            if reason == "requires_analysis"
            else None
        )
        answer["status"] = "declined"
        answer["refusal"] = {
            "code": reason,
            "action": "fix" if reason == "requires_analysis" else "stop",
            "detail": None,
            "pointer": None,
            "retry_after": None,
            "alternatives": [],
            "next": nxt,
        }
        return answer, issues
    if kind == "catalogue":
        answer["status"] = "declined"
        answer["refusal"] = {
            "code": "catalogue_question",
            "action": "fix",
            "detail": None,
            "pointer": None,
            "retry_after": None,
            "alternatives": [],
            "next": [{"action": "read", "method": "GET", "href": "/v2", "body": None}],
        }
        return answer, issues
    parts_v1 = env.get("parts") or []
    if len(parts_v1) > MAX_PARTS:
        issues.append(("parts beyond the cap", str(len(parts_v1))))
    top_plan = env.get("sentence_plan")
    parts = [_part(i, p, top_plan, issues) for i, p in enumerate(parts_v1)]
    if diag.get("timed_out"):
        for p in parts:
            p["partial"] = True
    statuses = {p["status"] for p in parts}
    answer["status"] = statuses.pop() if len(statuses) == 1 else "mixed"
    answer["sentence"] = env.get("rendered_sentence")
    answer["parts"] = parts
    skills = env.get("skills") or []
    answer["guides"] = (list(skills) if isinstance(skills, dict) else [x.get("id") for x in skills]) or None
    for p, p1 in zip(parts, parts_v1, strict=True):
        for op in p1.get("operations") or []:
            answer["next"].append(
                {
                    "action": "run_steps",
                    "method": "POST",
                    "href": "/v2/datasets",
                    "body": {
                        "derive": {
                            "input": (p["dataset"] or {}).get("id"),
                            "step": {k: op.get(k) for k in ("verb", "over", "target_year")},
                        }
                    },
                }
            )
    return answer, issues


# ---------------------------------------------------------------- MCP text


def _data(text: Any) -> str:
    """Fence text taken from data (F-59)."""
    return f"«{text}»"


def _assumption_line(a: dict, detail: bool) -> str:
    value = ", ".join(a["value"]) if isinstance(a.get("value"), list) else (a.get("value") or "")
    line = f"  - assumed {a.get('code')} for {a.get('about') or '?'}" + (
        f": {value}" if value else ""
    )
    return line + (f". {a['detail']}" if detail and a.get("detail") else "")


def _part_lines(p: dict, step: int = 0) -> list[str]:
    detail = step < 2
    ids_only = step >= 3
    one_line_departures = step >= 4
    sentence_cap = 160 if step >= 5 else None
    assumption_cap = 3 if step >= 6 else None
    sentence = p.get("sentence") or ""
    if sentence_cap and len(sentence) > sentence_cap:
        sentence = sentence[: sentence_cap - 1] + "…"
    head = f"Part {p['index'] + 1} ({p['status']})"
    lines = [f"{head}: {_data(sentence)}" if sentence else head]
    if p.get("dataset"):
        lines.append(f"  dataset {p['dataset']['id']}")
    assumptions = p.get("assumptions") or []
    shown = assumptions if assumption_cap is None else assumptions[:assumption_cap]
    lines += [_assumption_line(a, detail) for a in shown]
    if len(assumptions) > len(shown):
        lines.append(f"  - and {len(assumptions) - len(shown)} more assumptions")
    departures = p.get("departures") or []
    if one_line_departures and departures:
        lines.append("  - departs: " + ", ".join(d.get("code") or "?" for d in departures))
    else:
        for d in departures:
            line = f"  - departs {d.get('code')}: asked {_data(d.get('asked'))}"
            lines.append(line + (f". {d['detail']}" if detail and d.get("detail") else ""))
    cands = p.get("candidates") or []
    if ids_only and cands:
        ids = [(c.get("dataset") or {}).get("id", "?") for c in cands[:3]]
        lines.append("  - candidates " + ", ".join(ids))
    else:
        for c in cands[:3]:
            lines.append(
                f"  - {(c.get('dataset') or {}).get('id', '?')}: {_data(c.get('sentence'))}"
            )
    if len(cands) > 3:
        lines.append(f"  - and {len(cands) - 3} more candidates")
    r = p.get("refusal")
    if r:
        lines.append(
            f"  refused {r.get('code')} ({r.get('action')}): {_data(r.get('detail') or '')}"
        )
        alts = r.get("alternatives") or []
        for a in alts[:3]:
            lines.append(f"  - try {_data(a.get('label'))}")
        if len(alts) > 3:
            lines.append(f"  - and {len(alts) - 3} more alternatives")
    return lines


# The proposed cut rule, applied in order until the text fits.
CUT_STEPS = (
    "full",
    "warnings as codes",
    "assumption and departure details left to structuredContent",
    "candidates as dataset ids only",
    "departures as one line of codes",
    "sentences capped at 160 characters",
    "assumptions capped at 3 per part",
    "parts after the first that do not fit become one line each",
)
LAST = len(CUT_STEPS) - 1


def _render(answer: dict, step: int) -> str:
    lines: list[str] = []
    status = answer.get("status")
    if answer.get("refusal") and not answer.get("parts"):
        r = answer["refusal"]
        lines.append(f"Declined: {r.get('code')} ({r.get('action')}).")
        for n in r.get("next") or []:
            lines.append(f"Next: {n['action']} {n['method']} {n['href']}")
        return "\n".join(lines)
    lines.append(f"Answer ({status}), {len(answer['parts'])} part(s).")
    part_blocks = [_part_lines(p, step) for p in answer["parts"]]
    tail: list[str] = []
    warnings = answer.get("warnings") or []
    for p in answer["parts"]:
        warnings = warnings + (p.get("warnings") or [])
    if warnings:
        if step >= 1:
            tail.append("Warnings: " + ", ".join(sorted({w["code"] for w in warnings})))
        else:
            tail += [f"Warning {w['code']}: {w.get('detail')}" for w in warnings]
    for n in answer.get("next") or []:
        tail.append(f"Next: {n['action']} {n['method']} {n['href']}")
    if status != "definite":
        tail.append("Choose or confirm, then call get_data with a dataset id.")
    if step >= LAST:
        budget = MCP_LIMIT - len("\n".join(lines + tail)) - 60
        out = list(part_blocks[0])
        used = len("\n".join(out))
        for block, p in zip(part_blocks[1:], answer["parts"][1:], strict=True):
            text = "\n".join(block)
            if used + len(text) + 1 <= budget:
                out += block
                used += len(text) + 1
            else:
                n = len(p.get("candidates") or [])
                one = f"Part {p['index'] + 1} ({p['status']}) {(p.get('dataset') or {}).get('id', '')}"
                one += f" {n} candidates" if n else ""
                one += f" {len(p.get('assumptions') or [])} assumptions"
                out.append(one)
                used += len(one) + 1
        lines += out
    else:
        for block in part_blocks:
            lines += block
    return "\n".join(lines + tail)


def render_mcp(answer: dict, *, cut: bool = True) -> tuple[str, int]:
    """The MCP text and the cut step used (0 = no cut needed)."""
    if not cut:
        return _render(answer, 0), 0
    for step in range(len(CUT_STEPS)):
        text = _render(answer, step)
        if len(text) <= MCP_LIMIT:
            return text, step
    return text, len(CUT_STEPS) - 1


def size(obj: Any) -> tuple[int, int]:
    """Compact JSON bytes and the number of object keys, recursively."""

    def keys(o: Any) -> int:
        if isinstance(o, dict):
            return len(o) + sum(keys(v) for v in o.values())
        if isinstance(o, list):
            return sum(keys(v) for v in o)
        return 0

    return len(json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode()), keys(obj)
