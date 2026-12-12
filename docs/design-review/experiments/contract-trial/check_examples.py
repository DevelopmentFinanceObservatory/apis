"""Check the JSON examples of 05-target-contract.md against openapi.yaml.

Run from the repository root:

    /home/user/apis/.venv/bin/python docs/design-review/experiments/contract-trial/check_examples.py
    /home/user/apis/.venv/bin/python docs/design-review/experiments/contract-trial/check_examples.py --list

Writes example-results.json next to this script. Elisions are handled so:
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
# Mapping of each example (by the 05 line it starts on) to the schema of the
# route it illustrates. Values: (schema name, route, note). Schema None means
# not a contract body (skipped, with the reason).
# --------------------------------------------------------------------------
MAPPING: dict[int, tuple[str | None, str, str]] = {
    75: ("Answer", "3 GET /v2/answers 200", "quickstart answer"),
    94: ("VersionFacts", "8 POST versions 200", "quickstart, stored version"),
    104: ("Job", "8 POST versions 202", "quickstart, build outlasts the wait"),
    123: ("McpToolCallParams", "MCP tools/call", "get_skill call, params only"),
    124: ("McpToolCallParams", "MCP tools/call", "get_data call, params only"),
    126: (
        "VersionFacts",
        "MCP get_data structuredContent",
        "05 says structuredContent is the JSON the text was rendered from",
    ),
    255: ("Dataset", "6 GET /v2/datasets/{id} 200", "dataset example"),
    270: ("DefinitionBase", "5 POST /v2/datasets definition", "grammar with annotations stripped"),
    282: ("DatasetCreateRequest", "5 POST /v2/datasets derive", "derive example"),
    306: ("VersionFacts", "10 GET version 200", "version facts"),
    353: ("Job", "12 GET /v2/jobs/{id} 200", "job example"),
    378: ("Card", "18 GET /v2/cards/{id} 200", "card example"),
    415: ("SseAccepted", "3 stream event accepted", "stream"),
    418: ("Part", "3 stream event part", "stream"),
    421: (None, "3 stream event result", "whole payload elided"),
    441: ("OptionPage", "7 GET options 200", "journey (b)"),
    445: ("DatasetCreateRequest", "5 POST /v2/datasets set", "journey (b)"),
    449: ("Dataset", "5 POST /v2/datasets 201", "journey (b)"),
    482: ("Job", "8 POST versions 202", "journey (d)"),
    487: ("Job", "12 GET job 200", "journey (d)"),
    509: ("DatasetCreateRequest", "5 POST /v2/datasets derive", "journey (f)"),
    514: ("Dataset", "5 POST /v2/datasets 201", "journey (f)"),
    530: ("CardCreateRequest", "16 POST /v2/cards", "journey (g)"),
    536: ("Card", "16 POST /v2/cards 201", "journey (g)"),
    543: ("CardPatch", "19 PATCH /v2/cards/{id}", "journey (g)"),
    547: ("Problem", "19 PATCH 412", "journey (g)"),
    566: ("CardCreateRequest", "16 POST /v2/cards", "journey (h)"),
    579: ("Problem", "10 GET version 410", "journey (h)"),
    590: ("Answer", "3 GET /v2/answers 200", "journey (i), candidates"),
    601: ("Problem", "3 GET /v2/answers 503", "journey (i)"),
    606: ("Problem", "3 GET /v2/answers 429", "journey (i)"),
    # inline code spans
    "inline:244": ("AnswerRequest", "4 POST /v2/answers", "input form q"),
    "inline:245": ("AnswerRequest", "4 POST /v2/answers", "input form parts"),
    "inline:246": ("AnswerRequest", "4 POST /v2/answers", "input form text edit"),
    "inline:291": ("DatasetCreateRequest", "5 POST /v2/datasets", "body table, definition"),
    "inline:292": ("DatasetCreateRequest", "5 POST /v2/datasets", "body table, set"),
    "inline:293": ("DatasetCreateRequest", "5 POST /v2/datasets", "body table, derive"),
    "inline:357": ("JobResultInline", "12 job result", "result member"),
    "inline:363": ("Node", "13 node", "node"),
    "inline:388": ("CardCreateRequest", "16 POST /v2/cards", "page; also read as a card"),
    "inline:452": ("AnswerRequest", "4 POST /v2/answers", "text edit"),
    "inline:660": ("Page", "page lists", "pagination body"),
    "110": ("VersionRequestBody", "8 POST versions request body", "curl -d '{}'"),
    "inline:279": ("Period", "5 derive step period", "relative period"),
    "inline:279b": ("Period", "5 derive step period", "relative period"),
}
# keys are strings for inline spans; normalise
MAPPING = {str(k): v for k, v in MAPPING.items()}

# Extra checks: the MCP result is also checked against the schema that follows
# its own example, and the page against Card.
EXTRA: dict[str, list[tuple[str, str]]] = {
    "126": [("McpGetDataResult", "MCP get_data structuredContent, as exampled")],
    "inline:388": [("Card", "page read back as a card")],
}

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
    (re.compile(r"^(card_[0-9A-Z]*)\.\.\.$"), 26 + 5),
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
    schemas["JobResultInline"] = schemas["Job"]["properties"]["result"]["oneOf"][1]
    schemas["Period"] = schemas["DeriveStep"]["properties"]["period"]
    schemas["VersionRequestBody"] = {
        "type": "object",
        "additionalProperties": False,
        "maxProperties": 0,
    }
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
        "change_value",
        "built_at",
        "expires_at",
        "newest_version",
        "series_total",
        "read_on",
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


def main():
    md = DOC.read_text()
    examples, unparsed = extract(md)
    if "--list" in sys.argv:
        for ex in examples:
            print(ex["key"], json.dumps(ex["obj"])[:110])
        for u in unparsed:
            print("UNPARSED", u["key"], u["error"], u["raw"][:80].replace("\n", " "))
        return
    spec, schemas, registry = load_spec()
    results = []
    for ex in examples:
        key = ex["key"]
        targets = []
        if key in MAPPING:
            targets.append((MAPPING[key][0], MAPPING[key][1], MAPPING[key][2]))
            for name, note in EXTRA.get(key, []):
                targets.append((name, MAPPING[key][1], note))
        else:
            results.append(
                {"key": key, "line": ex["line"], "outcome": "unmapped", "raw": ex["raw"][:200]}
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
            if key == "126":  # the MCP result: check structuredContent
                obj = obj["result"]["structuredContent"]
            if key in ("123", "124"):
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
        mapped = MAPPING.get(u["key"])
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
    audit = audit_codes(spec, md)
    undefined = count_undefined(spec)
    summary = {
        "examples": len([r for r in results]),
        "valid": sum(r["outcome"] == "valid" for r in results),
        "invalid": sum(r["outcome"] == "invalid" for r in results),
        "skipped": sum(r["outcome"] == "skipped" for r in results),
        "unparseable": sum(r["outcome"] == "unparseable" for r in results),
        "unmapped": sum(r["outcome"] == "unmapped" for r in results),
        "undefined_in_05_marks": len(undefined),
    }
    OUT.write_text(
        json.dumps(
            {
                "summary": summary,
                "examples": results,
                "code_audit": audit,
                "undefined_in_05": undefined,
            },
            indent=1,
        )
    )
    print(json.dumps(summary, indent=1))
    for r in results:
        if r["outcome"] in ("invalid", "unparseable", "unmapped"):
            print(f"\n{r['outcome'].upper()} line {r['line']} {r.get('route')} [{r.get('schema')}]")
            for e in r.get("errors", []):
                print("  ", e["path"], e["validator"], e["message"][:160])
            if "error" in r:
                print("  ", r["error"])
    print("\nregistry vs appendix:", json.dumps(audit["registry_vs_appendix"], indent=1))
    print("named in 05 not in registry:", audit["named_in_05_not_in_registry"])
    print("named in 05 not in appendix:", audit["named_in_05_not_in_appendix"])
    for rc in audit["routes"]:
        if rc["missing_extensions"] or rc["uncovered"]:
            print("route", rc)


if __name__ == "__main__":
    main()
