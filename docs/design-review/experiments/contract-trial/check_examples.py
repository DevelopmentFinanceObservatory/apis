"""Check the JSON examples of 05-target-contract.md against openapi.yaml.

Run from the repository root:

    uv run python docs/design-review/experiments/contract-trial/check_examples.py
    uv run python docs/design-review/experiments/contract-trial/check_examples.py --list

Writes example-results.json next to this script. Every mapped example must be valid
against its schema, and every NEGATIVE instance must be refused by its schema. The
script exits 1 on an invalid, unparseable or unmapped example or an accepted negative. Elisions are handled so:
`{...}` and `{ ...words... }` become an empty object, `[...]` and `[...words...]`
an empty array, and `, ...` or `, ...words...` before a closing bracket is dropped.
Errors that fall on an elided object or array are reported as elision, not failure.
An elided id such as `spec_5b0e...` is padded with zeros to a valid id. Inline code
spans that hold a JSON object are checked as well as fenced blocks.
"""

from __future__ import annotations

import copy
import json
import re
import sys
from pathlib import Path

import jsonschema
import yaml
from referencing import Registry, Resource

HERE = Path(__file__).resolve().parent
DOC = HERE.parents[1] / "05-target-contract.md"
APPENDIX = HERE.parents[1] / "appendix-c-codes.md"
SPEC = HERE / "openapi.yaml"
OUT = HERE / "example-results.json"

OBJ = "__ELIDED_OBJ__"
ARR = "__ELIDED_ARR__"
REST = "__ELIDED_REST__"
ITEMS = "__ELIDED_ITEMS__"

# --------------------------------------------------------------------------
# Mapping of each example to the schema of the route it illustrates. An example is found
# by a short text anchor inside it, so the mapping survives edits to 05 that move lines.
# An anchor is a substring of the example's text. `^` in front makes it a prefix of the
# example, and `=` makes it the whole example. One anchor may match several examples (the
# five `{}` bodies of the version request); an example that two anchors match is a failure,
# and so is an anchor that matches nothing. Values: (schema name, route, note). Schema None
# means not a contract body (skipped, with the reason in the note).
# --------------------------------------------------------------------------
MAPPING: dict[str, tuple[str | None, str, str]] = {
    '={"question":"ODA from Germany to Kenya in 2022"}': (
        "AnswerRequest",
        "4 POST /v2/search/resolve request body",
        "quickstart question",
    ),
    "={}": ("VersionRequest", "8 POST versions request body", "a plain version request"),
    '"question":"ODA from Germany to Kenya in 2022","status":"definite"': (
        "Answer",
        "4 POST /v2/search/resolve 200",
        "quickstart answer",
    ),
    '^{"id":"cv_9d2a...",': ("VersionFacts", "8 POST versions 200", "quickstart, stored version"),
    '^{"id":"job_01JF2...","status":"running"': ("Job", "8 POST versions 202", "quickstart 202"),
    '^{"id":"job_01JF2...","status":"succeeded"': (
        "Job",
        "12 GET job 200",
        "quickstart job poll",
    ),
    '"name":"get_skill"': ("McpToolCallParams", "MCP tools/call", "get_skill"),
    '"name":"get_data"': ("McpToolCallParams", "MCP tools/call", "get_data"),
    '^{"result":{"structuredContent"': (
        "VersionFactsLive",
        "MCP get_data structuredContent",
        "facts with kept, permanent and expires_at, no rows_sha256 in 05's example",
    ),
    '"licence":{"label":"OECD terms': (
        "Part",
        "4 POST /v2/search/resolve 200",
        "a definite part with alternatives of three relations, open axes and licence",
    ),
    '={"question":"..."}': ("AnswerRequest", "4", "question"),
    '^{"parts":[{"text":"..."': ("AnswerRequest", "4", "parts, with open_roles"),
    '={"base":"spec_...","text":"only Kenya"}': ("AnswerRequest", "4", "text edit"),
    '^{"id":"spec_c13e...","kind":"base"': ("Dataset", "6", "dataset"),
    '^{"identity_version":2,': ("DefinitionBase", "5", "grammar, with party_totals"),
    '={"role":"sector","level":1}': ("RoleAtLevel", "5 aggregate by", "a role at a level"),
    '={"latest":-1}': ("DerivePeriod", "derive", "period"),
    '={"last":3}': ("DerivePeriod", "derive", "period"),
    '^{"derive":{"inputs":{"aid":"spec_c13e...","total"': (
        "DatasetCreateRequest",
        "5",
        "derive with a fixed input",
    ),
    '={"definition":{...}}': ("DatasetCreateRequest", "5", "definition"),
    '={"base":"spec_...","set":{...},"clear":[...]}': (
        "DatasetCreateRequest",
        "5",
        "set and clear",
    ),
    '={"id":"spec_...","definition":{...}}': ("DatasetCreateRequest", "5", "restore"),
    '={"derive":{...}}': ("DatasetCreateRequest", "5", "derive"),
    '^{"id":"cv_77ab...",': ("StoredVersionFacts", "10", "facts"),
    '^{"id":"job_01JF3...","kind":"build"': ("Job", "12", "job"),
    '={"version":"cv_...","href":"..."}': ("JobResult", "12", "result"),
    '={"id":"country/KEN","kind":"place","label":"Kenya","origin":"base"}': (
        "Node",
        "13",
        "node",
    ),
    '^{"id":"comp_01JF4...","kind":"bar","revision":2': (
        "Component",
        "18",
        "component, with history and drawn_on.since",
    ),
    '^{"kind":"page","items":': ("ComponentCreateRequest", "16", "page"),
    '^{"question":"aid from Germany to Kenya by sector 2022","route":true}': (
        "AnswerRequest",
        "4",
        "a, with route",
    ),
    '^{"release":"rel-20261212-004","trace_id"': ("SseAccepted", "4", "accepted event"),
    '^{"parts":[{"index":0,"question":"aid from': (
        "SseInterpretation",
        "4",
        "interpretation event, with route",
    ),
    '"sentence":"...","alternatives":[...]}': ("Part", "4", "part event"),
    "...the whole answer": (None, "4", "result event, elided: the whole answer"),
    '^{"items":[{"id":"country/KEN","label":"Kenya","parent":"africa"': (
        "OptionPage",
        "7",
        "b, with parent, rows and rows_exact",
    ),
    '^{"base":"spec_8e41...","set":{"roles":{"recipient"': ("DatasetCreateRequest", "5", "b"),
    '^{"id":"spec_c13e...","sentence":"Aid from Germany to Kenya and Uganda': (
        "Dataset",
        "5 201",
        "b",
    ),
    '={"base":"spec_8e41...","clear":["roles.provider"]}': (
        "DatasetCreateRequest",
        "5",
        "b, clear",
    ),
    '={"base":"spec_8e41...","text":"only Kenya"}': ("AnswerRequest", "4", "b"),
    '^{"id":"job_01JF3...","status":"running"': ("Job", "8 202", "d"),
    '^{"id":"job_01JF3...","status":"succeeded"': ("Job", "12 200", "d"),
    '^{"derive":{"inputs":{"aid":"spec_c13e..."},': ("DatasetCreateRequest", "5", "f"),
    '^{"id":"spec_d9a2...","sentence":"Top 10': ("Dataset", "5 201", "f"),
    '^{"kind":"bar","title":"German aid to Kenya and Uganda by sector"': (
        "ComponentCreateRequest",
        "16",
        "g",
    ),
    '^{"id":"comp_01JF4...","revision":1,"kind":"bar"': ("Component", "16 201", "g"),
    '={"title":"German aid by sector"}': ("ComponentPatch", "19", "g"),
    '"code":"edit_conflict"': ("Problem", "19 412", "g"),
    '^{"kind":"source","source":{"dataset":"spec_c13e...","version":"cv_51ab..."},"cite":true}': (
        "ComponentCreateRequest",
        "16",
        "h, a citation",
    ),
    '^{"id":"comp_01JF7...","kind":"source"': ("Component", "16 201", "h, a citation"),
    '^{"items":[{"version":"cv_51ab...","built_at"': (
        "VersionPage",
        "9 200",
        "h, with permanent and no expires_at",
    ),
    '"code":"version_expired"': ("Problem", "10 410", "h"),
    '^{"release":"rel-20261212-004","question":"aid to Congo"': ("Answer", "4 200", "i"),
    '^{"index":0,"status":"no_data"': (
        "Part",
        "4 200",
        "i, no_data with sentence, tokens, nearest and alternate",
    ),
    '"code":"capacity_exhausted"': ("Problem", "4 503", "i"),
    '"code":"rate_limited"': ("Problem", "4 429", "i"),
    '^{"items":[...],"next_page_token"': ("Page", "page lists", "pagination"),
}

EXTRA: dict[str, list[tuple[str, str]]] = {
    '^{"result":{"structuredContent"': [
        ("McpGetDataResult", "MCP get_data structuredContent, as exampled")
    ]
}

# The MCP examples: which part of the JSON-RPC message the schema applies to.
MCP_PARAMS = ('"name":"get_skill"', '"name":"get_data"')
MCP_RESULT = '^{"result":{"structuredContent"'

# Instances that each schema must refuse (ruling 8.2 of the external review, plus
# the retired `q` member). Each entry: (name, schema, instance).
VALID_JOB_ID = "job_01JF4ZK8Q2M7N3P5R6S8T9V0W1"
SPEC_ID = "spec_" + "0" * 32
ALT_DATASET = {"id": SPEC_ID, "href": f"/v2/datasets/{SPEC_ID}"}
NEGATIVE: list[tuple[str, str, object]] = [
    ("set with roles not an object", "DefinitionSet", {"roles": 42}),
    ("rank without its arguments", "DeriveStep", {"as": "x", "op": "rank"}),
    (
        "rank with an argument of another op",
        "DeriveStep",
        {"as": "x", "op": "rank", "input": "a", "operation": "quotient"},
    ),
    ("candidates part without candidates", "Part", {"index": 0, "status": "candidates"}),
    ("succeeded job without result", "Job", {"id": VALID_JOB_ID, "status": "succeeded"}),
    ("version request body with a member", "VersionRequest", {"typo": 1}),
    ("answer request with the retired q", "AnswerRequest", {"q": "ODA to Kenya"}),
    ("alternative without a relation", "Alternative", {"label": "x", "dataset": ALT_DATASET}),
    (
        "measure alternative with a member of another relation",
        "Alternative",
        {"relation": "measure", "label": "x", "dataset": ALT_DATASET, "reason": "r"},
    ),
    (
        "alternate alternative with an axis",
        "Alternative",
        {"relation": "alternate", "label": "x", "dataset": ALT_DATASET, "axis": "window"},
    ),
    (
        "edit alternative with neither edit nor ask",
        "Alternative",
        {"relation": "edit", "label": "x"},
    ),
    (
        "two alternate alternatives in a list",
        "AlternativeList",
        [{"relation": "alternate", "label": str(i), "dataset": ALT_DATASET} for i in range(2)],
    ),
    ("warning without a severity", "Warning", {"code": "not_kept"}),
    (
        "no_data part without sentence and tokens",
        "Part",
        {
            "index": 0,
            "status": "no_data",
            "refusal": {"code": "population_empty", "action": "stop"},
        },
    ),
    (
        "open axes on a candidates part",
        "Part",
        {
            "index": 0,
            "status": "candidates",
            "candidates": [{"dataset": ALT_DATASET}],
            "open_axes": [],
        },
    ),
    (
        "citation of a live source",
        "ComponentCreateRequest",
        {"kind": "source", "source": {"dataset": SPEC_ID}, "cite": True},
    ),
    ("party_totals of another value", "DefinitionSet", {"party_totals": "dropped"}),
]


# --------------------------------------------------------------------------


def split_strings(text: str) -> list[tuple[bool, str]]:
    """Split into (is_string, chunk) pieces on JSON string boundaries."""
    out, i, buf = [], 0, []
    while i < len(text):
        c = text[i]
        if c == '"':
            if buf:
                out.append((False, "".join(buf)))
                buf = []
            j = i + 1
            while j < len(text):
                if text[j] == "\\":
                    j += 2
                    continue
                if text[j] == '"':
                    break
                j += 1
            out.append((True, text[i : j + 1]))
            i = j + 1
        else:
            buf.append(c)
            i += 1
    if buf:
        out.append((False, "".join(buf)))
    return out


ELIDE_OBJ = re.compile(r"\{\s*\.\.\.[^{}\[\]]*?\}")
ELIDE_ARR = re.compile(r"\[\s*\.\.\.[^{}\[\]]*?\]")
ELIDE_TAIL = re.compile(r",\s*\.\.\.[^{}\[\]]*?(?=\s*[\]}])")


def normalise(text: str) -> str:
    pieces = []
    for is_str, chunk in split_strings(text):
        if not is_str:
            chunk = ELIDE_OBJ.sub(f'"{OBJ}"', chunk)
            chunk = ELIDE_ARR.sub(f'"{ARR}"', chunk)
            chunk = ELIDE_TAIL.sub(f', "{REST}"', chunk)
        pieces.append(chunk)
    return "".join(pieces)


def strip_annotations(text: str) -> str:
    lines = []
    for line in text.splitlines():
        m = re.match(r"^(.*?[,}\]])\s+(?!(?:true|false|null)\s*[,}\]])[A-Za-z(].*$", line)
        lines.append(m.group(1) if m else line)
    return "\n".join(lines)


def brace_spans(text: str) -> list[tuple[int, int]]:
    """Top-level {...} spans, string aware."""
    spans, depth, start, i = [], 0, None, 0
    in_str = False
    while i < len(text):
        c = text[i]
        if in_str:
            if c == "\\":
                i += 2
                continue
            if c == '"':
                in_str = False
        elif c == '"' and depth > 0:
            in_str = True
        elif c == "{":
            if depth == 0:
                start = i
            depth += 1
        elif c == "}" and depth > 0:
            depth -= 1
            if depth == 0:
                spans.append((start, i + 1))
        i += 1
    return spans


def fix_tail_markers(obj):
    """Turn REST markers in objects and arrays into recorded elisions."""
    elided: list[str] = []

    def walk(node, path):
        if isinstance(node, dict):
            if REST in node.values() or any(k == REST for k in node):
                pass
            for k in list(node):
                v = node[k]
                if v == OBJ:
                    node[k] = {}
                    elided.append(f"{path}/{k}")
                elif v == ARR:
                    node[k] = []
                    elided.append(f"{path}/{k}")
                else:
                    walk(v, f"{path}/{k}")
        elif isinstance(node, list):
            if REST in node:
                while REST in node:
                    node.remove(REST)
                elided.append(path)
            for idx, v in enumerate(node):
                if v == OBJ:
                    node[idx] = {}
                    elided.append(f"{path}/{idx}")
                elif v == ARR:
                    node[idx] = []
                    elided.append(f"{path}/{idx}")
                else:
                    walk(v, f"{path}/{idx}")

    walk(obj, "")
    return elided


def parse_candidate(raw: str):
    """Return (obj, elided_paths, notes) or raise ValueError."""
    notes = []
    text = normalise(raw)
    # a `, "__ELIDED_REST__"` inside an object is not valid JSON: make it a key
    text_obj = re.sub(r',\s*"' + REST + r'"(\s*})', r', "' + REST + r'": true\1', text)
    for attempt, candidate in (
        ("plain", text_obj),
        ("annotations stripped", strip_annotations(text_obj)),
    ):
        try:
            obj = json.loads(candidate)
            if attempt != "plain":
                notes.append(attempt)
            break
        except json.JSONDecodeError as exc:
            last = exc
    else:
        raise ValueError(str(last))
    # objects with a REST key
    elided = []

    def strip_rest(node, path):
        if isinstance(node, dict):
            if REST in node:
                del node[REST]
                elided.append(path)
            for k, v in node.items():
                strip_rest(v, f"{path}/{k}")
        elif isinstance(node, list):
            for i, v in enumerate(node):
                strip_rest(v, f"{path}/{i}")

    strip_rest(obj, "")
    elided += fix_tail_markers(obj)
    return obj, elided, notes


ID_PAD = [
    (re.compile(r"^(spec_[0-9a-f]*)\.\.\.$"), 32 + 5),
    (re.compile(r"^(cv_[0-9a-f]*)\.\.\.$"), 32 + 3),
    (re.compile(r"^(job_[0-9A-Z]*)\.\.\.$"), 26 + 4),
    (re.compile(r"^(comp_[0-9A-Z]*)\.\.\.$"), 26 + 5),
]


def pad_ids(node, padded):
    if isinstance(node, dict):
        return {k: pad_ids(v, padded) for k, v in node.items()}
    if isinstance(node, list):
        return [pad_ids(v, padded) for v in node]
    if isinstance(node, str):
        for rx, length in ID_PAD:
            m = rx.match(node)
            if m:
                padded.append(node)
                return m.group(1).ljust(length, "0")
    return node


def extract(md: str):
    lines = md.splitlines()
    examples = []
    unparsed = []
    in_fence, fence_start, buf = False, 0, []
    for no, line in enumerate(lines, 1):
        if line.startswith("```"):
            if not in_fence:
                in_fence, fence_start, buf = True, no, []
            else:
                in_fence = False
                block = "\n".join(buf)
                for s, e in brace_spans(block):
                    start_line = fence_start + 1 + block[:s].count("\n")
                    raw = block[s:e]
                    try:
                        obj, elided, notes = parse_candidate(raw)
                        examples.append(
                            {
                                "key": str(start_line),
                                "line": start_line,
                                "kind": "fenced",
                                "raw": raw,
                                "obj": obj,
                                "elided": elided,
                                "notes": notes,
                            }
                        )
                    except ValueError as exc:
                        unparsed.append(
                            {
                                "key": str(start_line),
                                "line": start_line,
                                "kind": "fenced",
                                "raw": raw[:300],
                                "error": str(exc),
                            }
                        )
            continue
        if in_fence:
            buf.append(line)
            continue
        for m in re.finditer(r"`(\{[^`]*\})`", line):
            raw = m.group(1)
            if '"' not in raw:
                continue
            try:
                obj, elided, notes = parse_candidate(raw)
                key = f"inline:{no}"
                while any(e["key"] == key for e in examples):
                    key += "b"
                examples.append(
                    {
                        "key": key,
                        "line": no,
                        "kind": "inline",
                        "raw": raw,
                        "obj": obj,
                        "elided": elided,
                        "notes": notes,
                    }
                )
            except ValueError as exc:
                unparsed.append(
                    {
                        "key": f"inline:{no}",
                        "line": no,
                        "kind": "inline",
                        "raw": raw[:300],
                        "error": str(exc),
                    }
                )
    return examples, unparsed


def load_spec():
    spec = yaml.safe_load(SPEC.read_text())
    schemas = spec["components"]["schemas"]
    # extra helper schemas used only by the checker
    schemas = dict(schemas)
    schemas["Page"] = {
        "type": "object",
        "additionalProperties": False,
        "required": ["items"],
        "properties": {"items": {"type": "array"}, "next_page_token": {"type": "string"}},
    }
    root = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "components": {"schemas": schemas},
    }
    resource = Resource.from_contents(root)
    registry = Registry().with_resource("urn:dfo", resource)
    return spec, schemas, registry


def validate(obj, schema_name, registry, elided):
    schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$ref": f"urn:dfo#/components/schemas/{schema_name}",
    }
    validator = jsonschema.Draft202012Validator(
        schema, registry=registry, format_checker=jsonschema.FormatChecker()
    )

    def leaf_entry(leaf):
        path = "/" + "/".join(str(p) for p in leaf.absolute_path) if leaf.absolute_path else ""
        entry = {"path": path or "/", "validator": leaf.validator, "message": leaf.message[:300]}
        is_elision = leaf.validator in ("required", "minItems") and (
            path in elided or (path == "" and "" in elided)
        )
        return entry, is_elision

    def flatten(err):
        """Leaves of an error; for oneOf/anyOf pick the branch closest to passing."""
        if not err.context:
            return [leaf_entry(err)]
        branches: dict = {}
        for sub in err.context:
            branches.setdefault(sub.relative_schema_path[0], []).append(sub)
        scored = []
        for subs in branches.values():
            leaves = [x for s in subs for x in flatten(s)]
            real = [e for e, el in leaves if not el]
            scored.append((len(real), leaves))
        scored.sort(key=lambda t: t[0])
        best = scored[0][1]
        if scored[0][0] == 0:
            return [(e, True) for e, _ in best]
        return best

    errors, elision = [], []
    for err in validator.iter_errors(obj):
        for entry, is_elision in flatten(err):
            (elision if is_elision else errors).append(entry)
    return errors, elision


# --------------------------------------------------------------------------
# Code audits
# --------------------------------------------------------------------------


def appendix_codes():
    rows = {}
    new = set()
    text = APPENDIX.read_text()
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 7 and cells[3].startswith("`"):
            code = cells[3].strip("`")
            rows.setdefault(code, set()).add((cells[4], cells[5]))
    m = re.search(r"## New in v2(.*?)## Counts", text, re.S)
    if m:
        for line in m.group(1).splitlines():
            mm = re.match(r"- `([a-z_]+)`:\s*(\d{3})?", line)
            if mm:
                new.add(mm.group(1))
                rows.setdefault(mm.group(1), set()).add((mm.group(2) or "", ""))
        for code in re.findall(r"`([a-z_]+)` \(action `(\w+)`\)", m.group(1)):
            rows.setdefault(code[0], set()).add(("200 in answer", code[1]))
    return rows, new


def audit_codes(spec, md):
    registry = {k: v for k, v in spec["x-problem-registry"].items() if isinstance(v, dict)}
    app, new = appendix_codes()
    findings = []
    for code, entry in registry.items():
        st, act = str(entry["status"]), entry["action"]
        if code not in app:
            findings.append({"code": code, "issue": "named in 05, missing from appendix C"})
            continue
        statuses = {s for s, _ in app[code]}
        actions = {a for _, a in app[code] if a}
        ok_status = any(
            s.startswith(st)
            or (st == "422" and "or 422" in s)
            or (st == "200" and s.startswith("200"))
            for s in statuses
        )
        if not ok_status:
            findings.append(
                {"code": code, "issue": f"05 status {st}, appendix C {sorted(statuses)}"}
            )
        if not actions:
            findings.append({"code": code, "issue": "appendix C gives no action"})
        elif act not in actions:
            findings.append(
                {"code": code, "issue": f"05 action {act}, appendix C {sorted(actions)}"}
            )
        if code in new and not any(s for s, _ in app[code]):
            findings.append({"code": code, "issue": "appendix C 'New in v2' gives no status"})
    # codes 05 names: backticked snake_case tokens that look like codes, plus "NNN code"
    mentioned = set(re.findall(r"`(?:\d{3} )?([a-z]+_[a-z_]+)`", md))
    known_non_codes = {
        "value_unmatched",
        "limit_exceeded",
        "version_incompatible",
        "change_value",
        "built_at",
        "expires_at",
        "latest_version",
        "series_total",
        "as_of",
        "page_size",
        "page_token",
        "retry_after",
        "trace_id",
        "resolved_periods",
        "identity_version",
        "key_number",
        "get_data",
        "get_skill",
        "run_steps",
        "export_data",
        "file_pending",
        "build_interrupted",
        "checked_at",
        "drawn_on",
        "rows_changed",
        "not_held",
        "no_data",
        "source_revision",
        "build_rule",
        "code_index",
        "refresh_date",
        "last_used_at",
        "group_by",
        "capability_version",
        "schema_version",
        "skip_cache",
        "retry_mode",
        "spec_id",
        "not_refreshed",
        "binding_folded",
        "name_ambiguous",
        # members and values that 05 now names in backticks
        "alternatives_truncated",
        "candidates_total",
        "holds_multilaterals",
        "open_axes",
        "open_roles",
        "party_kind",
        "party_totals",
        "party_totals_left_out",
        "rows_exact",
        "side_classes",
        "whole_of",
        "left_out",
        "ready_in",
        "replaced_by",
        "gaps_known",
        "held_back",
        "bytes_equal",
        "rows_equal",
        "api_key",
        "dfo_k_",
        "without_party_totals",
        "catalog_version",
        "composition_id",
        "create_component",
        # an importer's unresolved reasons and the caveat codes of a scope option
        "no_family",
        "placement_error",
        "merge_unverified",
        "pinned_variable",
        "concept_narrower",
        "overlapping_reporters",
        # warning codes, not problem codes
        "not_kept",
        "loose_match",
        # projections of a group's membership on route 15
        "other_states",
        "former_states",
        # retired codes that 05 section 10 names as retired
        "artifact_not_found",
        "frame_expired",
        "operation_failed",
        "over_ceiling",
        "shape_mismatch",
    }
    in_05 = sorted(c for c in mentioned if c not in known_non_codes)
    missing_from_registry = [c for c in in_05 if c not in registry]
    missing_from_appendix = [c for c in in_05 if c not in app and c not in known_non_codes]
    # route-level checks: every code a route lists has its status among the route's responses
    route_checks = []
    for path, item in spec["paths"].items():
        for method, op in item.items():
            if not isinstance(op, dict):
                continue
            missing = [k for k in ("x-cache-class", "x-caller", "x-problem-codes") if k not in op]
            statuses = set(op.get("responses", {}).keys())
            uncovered = []
            for code in op.get("x-problem-codes", []):
                if code not in registry:
                    uncovered.append(f"{code}: not in registry")
                    continue
                st = str(registry[code]["status"])
                if st not in statuses and "default" not in statuses:
                    uncovered.append(f"{code}: status {st} not declared")
            route_checks.append(
                {
                    "route": f"{method.upper()} {path}",
                    "x-route": op.get("x-route"),
                    "missing_extensions": missing,
                    "codes": len(op.get("x-problem-codes", [])),
                    "uncovered": uncovered,
                }
            )
    return {
        "registry_vs_appendix": findings,
        "codes_named_in_05": in_05,
        "named_in_05_not_in_registry": missing_from_registry,
        "named_in_05_not_in_appendix": missing_from_appendix,
        "routes": route_checks,
    }


def count_undefined(spec):
    hits = []

    def walk(node, path):
        if isinstance(node, dict):
            if node.get("x-undefined-in-05") is True:
                hits.append(path)
            for k, v in node.items():
                walk(v, f"{path}/{k}")
        elif isinstance(node, list):
            for i, v in enumerate(node):
                walk(v, f"{path}/{i}")

    walk(spec, "#")
    return hits


def check_negatives(registry) -> list[dict]:
    """Validate each NEGATIVE instance. Refused is the expected outcome."""
    out = []
    for name, schema_name, instance in NEGATIVE:
        errors, elision = validate(instance, schema_name, registry, [])
        found = errors + elision
        out.append(
            {
                "name": name,
                "schema": schema_name,
                "instance": instance,
                "outcome": "refused" if found else "accepted",
                "errors": found[:3],
            }
        )
    return out


def anchor_matches(anchor: str, raw: str) -> bool:
    """`=text` is the whole example, `^text` its start, any other anchor a substring."""
    if anchor.startswith("="):
        return raw == anchor[1:]
    if anchor.startswith("^"):
        return raw.startswith(anchor[1:])
    return anchor in raw


def find_anchors(raw: str) -> list[str]:
    return [a for a in MAPPING if anchor_matches(a, raw)]


def main():
    md = DOC.read_text()
    examples, unparsed = extract(md)
    if "--list" in sys.argv:
        for ex in examples:
            print(ex["key"], json.dumps(ex["obj"])[:110])
        for u in unparsed:
            print("UNPARSED", u["key"], u["error"], u["raw"][:80].replace("\n", " "))
        return 0
    spec, _schemas, registry = load_spec()
    results = []
    used: set[str] = set()
    for ex in examples:
        key = ex["key"]
        targets = []
        anchors = find_anchors(ex["raw"])
        used.update(anchors)
        if len(anchors) == 1:
            anchor = anchors[0]
            targets.append((MAPPING[anchor][0], MAPPING[anchor][1], MAPPING[anchor][2]))
            for name, note in EXTRA.get(anchor, []):
                targets.append((name, MAPPING[anchor][1], note))
        else:
            results.append(
                {
                    "key": key,
                    "line": ex["line"],
                    "outcome": "unmapped",
                    "raw": ex["raw"][:200],
                    "anchors": anchors,
                }
            )
            continue
        for schema_name, route, note in targets:
            entry = {
                "key": key,
                "line": ex["line"],
                "route": route,
                "schema": schema_name,
                "note": note,
                "elided": ex["elided"],
                "parse_notes": ex["notes"],
            }
            if schema_name is None:
                entry["outcome"] = "skipped"
                results.append(entry)
                continue
            obj = ex["obj"]
            if anchor == MCP_RESULT:  # the MCP result: check structuredContent
                obj = obj["result"]["structuredContent"]
            if anchor in MCP_PARAMS:
                obj = obj["params"]
            padded: list[str] = []
            obj = pad_ids(copy.deepcopy(obj), padded)
            errors, elision = validate(obj, schema_name, registry, ex["elided"])
            entry.update(
                {
                    "outcome": "valid" if not errors else "invalid",
                    "errors": errors,
                    "elision_only": elision,
                    "padded_ids": len(padded),
                }
            )
            results.append(entry)
    for u in unparsed:
        anchors = find_anchors(u["raw"])
        used.update(anchors)
        mapped = MAPPING[anchors[0]] if len(anchors) == 1 else None
        results.append(
            {
                "key": u["key"],
                "line": u["line"],
                "outcome": "unparseable" if not mapped or mapped[0] else "skipped",
                "route": mapped[1] if mapped else None,
                "error": u["error"],
                "raw": u["raw"][:200],
            }
        )
    results.sort(key=lambda r: r["line"])
    stale = [a for a in MAPPING if a not in used]
    negatives = check_negatives(registry)
    audit = audit_codes(spec, md)
    undefined = count_undefined(spec)
    summary = {
        "examples": len(results),
        "valid": sum(r["outcome"] == "valid" for r in results),
        "invalid": sum(r["outcome"] == "invalid" for r in results),
        "skipped": sum(r["outcome"] == "skipped" for r in results),
        "unparseable": sum(r["outcome"] == "unparseable" for r in results),
        "unmapped": sum(r["outcome"] == "unmapped" for r in results) + len(stale),
        "negative": len(negatives),
        "refused": sum(n["outcome"] == "refused" for n in negatives),
        "accepted": sum(n["outcome"] == "accepted" for n in negatives),
        "undefined_in_05_marks": len(undefined),
    }
    OUT.write_text(
        json.dumps(
            {
                "summary": summary,
                "examples": results,
                "negative": negatives,
                "code_audit": audit,
                "undefined_in_05": undefined,
                "stale_anchors": stale,
            },
            indent=1,
        )
    )
    print(json.dumps(summary, indent=1))
    for r in results:
        if r["outcome"] in ("invalid", "unparseable", "unmapped"):
            print(f"\n{r['outcome'].upper()} line {r['line']} {r.get('route')} [{r.get('schema')}]")
            if len(r.get("anchors", [])) > 1:
                print("   matched by more than one anchor:", r["anchors"])
            for e in r.get("errors", []):
                print("  ", e["path"], e["validator"], e["message"][:160])
            if "error" in r:
                print("  ", r["error"])
    for a in stale:
        print(f"\nUNMAPPED anchor matches no example in 05: {a}")
    print()
    for n in negatives:
        verdict = "refused as expected" if n["outcome"] == "refused" else "ACCEPTED, a failure"
        print(f"negative [{n['schema']}] {n['name']}: {verdict}")
    print("\nregistry vs appendix:", json.dumps(audit["registry_vs_appendix"], indent=1))
    print("named in 05 not in registry:", audit["named_in_05_not_in_registry"])
    print("named in 05 not in appendix:", audit["named_in_05_not_in_appendix"])
    for rc in audit["routes"]:
        if rc["missing_extensions"] or rc["uncovered"]:
            print("route", rc)
    failures = sum(summary[k] for k in ("invalid", "unparseable", "unmapped", "accepted"))
    print(
        f"\n{summary['valid']} valid as expected, {summary['refused']} refused as expected, "
        f"{failures} failures"
    )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
