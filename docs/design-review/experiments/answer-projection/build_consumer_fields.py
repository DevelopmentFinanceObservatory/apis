"""Build consumer-fields.csv: every resolve-response or stream member a consumer reads, classified.

Inputs, written to the scratchpad by the extractors in this directory:
- website_ts_reads.json and sdkts_reads.json from ts_reads.mjs (type-driven, TypeScript);
- grep_reads.json and ai_core_reads.json from grep_reads.py (name-based, Python and TypeScript).

A type-driven read names its model. A name-based read is matched to every model of today's
response that has a field of that name, and keeps the matches that fields.py classifies.
"""

from __future__ import annotations

import collections
import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fields import ALIASES, OPTIONS, classify  # noqa: E402

SCRATCH = Path("/tmp/claude-0/s/798083557427/scratchpad/answer-projection")
CLONES = Path("/home/user/developmentfinanceobservatory")

# Hand-written website types that hold wire members, and the model each member is.
SITE = {
    "Spec": {
        "spec_id": "Spec.spec_id",
        "identity": "SpecDefinition.identity",
        "definition": "Spec.definition",
        "facet_options": "ResolvedSpec.facet_options",
        "resolution": "Spec.resolved",
        "headline": "ResolvedSpec.headline",
    },
    "PartDefaults": "Part",
    "NoDataPart": "Part",
    "DefinitePart": "Part",
    "CandidatesPart": "Part",
    "PartSource": "PartSource",
    "PartSourceYears": {"first": "PartSource.years", "last": "PartSource.years"},
    "Resolution": "Resolution",
    "MissingYear": "MissingYear",
    "NoData": "NoData",
    "LateDepartures": "LateDepartures",
    "StudioRoute": "StudioRoute",
    "CandidateSet": "CandidateSet",
    "DatasetOption": {
        "measure_differs": "PartSource.measure_differs",
        "measure_label": "PartSource.measure_label",
        "years": "PartSource.years",
        "dataset": "Part.dataset_options",
        "dataset.ref": "Part.dataset_options",
        "dataset.label": "Part.dataset_options",
        "input": "Part.dataset_options",
    },
}

# Members of the website's stream union (searchClient.ts:89-244), by the v1 event they ride on.
EVENT = {
    "kind": ("A", "event name", "", "every event"),
    "variables": ("A", "`interpretation` event: parts[].question", "", "interpretation"),
    "variable_index": ("A", "`part` event: index", "", "step, sentence"),
    "step": ("A", "`part` events, counted (05 section 10, Changed: step progress)", "", "step"),
    "ran": ("A", "`part` events, counted (05 section 10, Changed: step progress)", "", "step"),
    "sentence_plan": ("A", "`part` event: sentence and tokens", "", "sentence"),
    "response": ("A", "`result` event", "", "response"),
    "route": ("A", "`interpretation` event and answer.route", "", "route"),
    "traceId": ("A", "`accepted` event: trace_id", "", "route"),
    "trace_id": ("A", "`accepted` event: trace_id; `error` event", "", "done, error"),
    "spec_id": ("A", "`part` event: dataset.id", "", "observations, options"),
    "observations": (
        "R",
        "route 10 version facts: preview, or route 11 format=json, after the answer "
        "(05 section 10, Changed: observation rows in the answer stream)",
        "",
        "observations",
    ),
    "headline": ("A", "`part` event: coverage and preview", "", "observations"),
    "late_departures": ("A", "`result`: parts[].departures (result waits for them)", "", "done"),
    "warnings": ("A", "`result`: warnings (result waits for them)", "", "done"),
    "sources": ("R", OPTIONS + " role=source, items", "", "facet_options"),
    "truncated": ("R", OPTIONS + " page_token", "", "options events"),
    "key": ("R", OPTIONS + " role=<facet>", "", "slot_options"),
    "options": ("R", OPTIONS + " items", "", "options events"),
    "entity_ref": ("R", OPTIONS + " role=", "", "entity_options"),
    "role": ("R", OPTIONS + " role=", "", "entity_options, place_options"),
    "scope": ("R", OPTIONS + " role=place", "", "place_options"),
    "anchor_ref": ("R", OPTIONS + " role=place, item.parent", "", "place_options"),
    "detail": ("A", "`error` event: detail", "", "error"),
    "code": ("A", "`error` event: code", "", "error"),
    "status": ("A", "`error` event: status", "", "error"),
    "pointer": ("A", "`error` event: pointer", "", "error"),
}

# Name-based consumers and the files that read resolve responses.
NAME_FILES = {
    "sdk-python": re.compile(
        r"sdk/python/src/dfo/(_core/parse|_search/|_datasets/(fetch|dataset|build))"
    ),
    "sdk-typescript": re.compile(
        r"sdk/typescript/src/(core/(parse|parts|candidates)|search/(?!lookup)|datasets/(fetch|convert))"
    ),
    "ai": re.compile(r"."),
}


# Name-based reads whose model the name alone does not settle, read by hand at the line.
MANUAL = {
    "added": "SlotExpansion.added",
    "availability": "ScopeOption.availability",
    "option_id": "ScopeOption.option_id",
    "choices": "ScopeChoices.choices",
    "dropped_entries": "ScopeChoices.dropped_entries",
    "served": "ScopeChoices.dropped_entries",
    "dcid": "ParsedEntity.dcid",
    "measure": "PartAsked.measure",
    "polarity": "ParsedSource.polarity",
    "provenance": "ResolvedSpec.facets",
    "relaxation": "Spec.relaxation",
    "ordering": "CandidateSet.ordering",
}
MANUAL_AI = {"alternatives": "ScopeChoice.alternatives"}
# Names that, at the line read, are not a resolve-response member: request building, a
# manifest, a problem body, a planner record or a local variable.
NOT_RESOLVE = {
    "add",
    "content_version",
    "name",
    "operation",
    "part",
    "recipe",
    "entity",
    "target",
    "carried_entries",
    "user_message",
    "compiled",
    "members",
    "question",
    "whole",
    "entries",
    "first",
    "alternatives",
}
NOT_RESOLVE_TYPED = {"ProblemIssue.alternatives"}


def v1_index() -> tuple[dict[str, str], dict[str, set[str]]]:
    """Shortest response path per Model.field, and Model.field pairs per field name."""
    shortest: dict[str, str] = {}
    by_name: dict[str, set[str]] = collections.defaultdict(set)
    with (SCRATCH / "v1_paths.csv").open() as fh:
        for row in csv.DictReader(fh):
            name = re.split(r"[.\[\]{}]+", row["path"].rstrip("[]{}"))[-1]
            key = f"{row['model']}.{name}"
            if row["surface"] == "response":
                by_name[name].add(key)
            path = (
                row["path"] if row["surface"] == "response" else f"{row['surface']}:{row['path']}"
            )
            if key not in shortest or len(path) < len(shortest[key]):
                shortest[key] = path
    return shortest, by_name


_lines: dict[str, list[str]] = {}


def code_line(path: Path, line: int) -> str:
    key = str(path)
    if key not in _lines:
        try:
            _lines[key] = path.read_text().splitlines()
        except OSError:
            _lines[key] = []
    text = _lines[key][line - 1].strip() if 0 < line <= len(_lines[key]) else ""
    return text[:110]


def main() -> None:
    shortest, by_name = v1_index()
    rows: dict[tuple, dict] = {}

    def add(consumer, key, path, cls, target, cite, ref, purpose, method):
        k = (consumer, key)
        if k not in rows:
            rows[k] = {
                "consumer": consumer,
                "field": key,
                "field_path": path,
                "file_line": [],
                "purpose": purpose,
                "class": cls,
                "v2_target": target,
                "cite": cite,
                "method": method,
                "reads": 0,
            }
        r = rows[k]
        r["reads"] += 1
        if len(r["file_line"]) < 2 and ref not in r["file_line"]:
            r["file_line"].append(ref)

    # Type-driven reads.
    for consumer, name, root, prefix in (
        ("website", "website_ts_reads.json", CLONES / "website/src", "website/src/"),
        (
            "sdk-typescript",
            "sdkts_reads.json",
            CLONES / "sdk/typescript/src",
            "sdk/typescript/src/",
        ),
    ):
        for x in json.loads((SCRATCH / name).read_text()):
            schema, member = x["schema"], x["member"]
            ref = f"{prefix}{x['file']}:{x['line']}"
            purpose = code_line(root / x["file"], x["line"])
            if schema == "site:SearchEvent":
                cls, target, cite, event = EVENT.get(member, ("?", "", "", ""))
                add(
                    consumer,
                    f"stream.{member}",
                    f"event:{event}",
                    cls,
                    target,
                    cite,
                    ref,
                    purpose,
                    "type",
                )
                continue
            if schema.startswith("site:"):
                site = SITE.get(schema[5:])
                if site is None:
                    continue
                key = site.get(member) if isinstance(site, dict) else f"{site}.{member}"
                if key is None:
                    continue
            else:
                key = f"{schema}.{member}"
            model, _, field = key.partition(".")
            cls, target, cite = classify(model, field)
            path = shortest.get(key) or shortest.get(f"{ALIASES.get(model, model)}.{field}")
            if path is None and cls == "?":
                continue  # not a resolve-response member (manifest, catalogue, other routes)
            if key in NOT_RESOLVE_TYPED:
                continue
            add(
                consumer,
                f"{ALIASES.get(model, model)}.{field}",
                path or "",
                cls,
                target,
                cite,
                ref,
                purpose,
                "type",
            )

    # Name-based reads.
    grep = json.loads((SCRATCH / "grep_reads.json").read_text())
    ai = json.loads((SCRATCH / "ai_core_reads.json").read_text())
    for x in [g for g in grep if g["consumer"] in ("sdk-python", "sdk-typescript")] + ai:
        consumer = x["consumer"]
        if not NAME_FILES[consumer].search(x["file"]):
            continue
        name = x["name"]
        manual = (MANUAL_AI if consumer == "ai" else {}).get(name) or MANUAL.get(name)
        if manual is None and name in NOT_RESOLVE:
            continue
        keys = {manual} if manual else by_name.get(name, set())
        if not keys:
            continue
        classified = []
        for k in sorted(keys):
            model, _, field = k.partition(".")
            cls = classify(model, field)
            if cls[0] != "?":
                classified.append((f"{ALIASES.get(model, model)}.{field}", *cls))
        if not classified:
            classified = [(f"?.{name}", "?", "", "")]
        ref = f"{x['file']}:{x['line']}"
        purpose = code_line(CLONES / x["file"], x["line"])
        for key, cls, target, cite in classified:
            add(consumer, key, shortest.get(key, ""), cls, target, cite, ref, purpose, "name")

    out = sorted(rows.values(), key=lambda r: (r["consumer"], r["class"], r["field"]))
    with (HERE / "consumer-fields.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["consumer", "field path", "file:line", "purpose", "field", "class", "method"])
        for r in out:
            w.writerow(
                [
                    r["consumer"],
                    r["field_path"],
                    " ".join(r["file_line"][:2]),
                    r["purpose"][:70],
                    r["field"],
                    r["class"],
                    r["method"],
                ]
            )
    per_field: dict[str, dict] = {}
    for r in out:
        f = per_field.setdefault(
            r["field"],
            {
                "class": r["class"],
                "v2_target": r["v2_target"],
                "cite": r["cite"],
                "consumers": set(),
            },
        )
        f["consumers"].add(r["consumer"])
    with (HERE / "field-classification.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["field", "class", "v2 target or smallest change", "dropped by", "read by"])
        for key in sorted(per_field, key=lambda k: (per_field[k]["class"], k)):
            f = per_field[key]
            w.writerow(
                [key, f["class"], f["v2_target"], f["cite"], " ".join(sorted(f["consumers"]))]
            )
    tally = collections.Counter((r["consumer"], r["class"]) for r in out)
    for k, v in sorted(tally.items()):
        print(k, v)
    unknown = sorted({r["field"] for r in out if r["class"] == "?"})
    print("unclassified:", unknown)
    gaps = collections.defaultdict(set)
    for r in out:
        if r["class"] in ("G", "g"):
            gaps[(r["class"], r["field"])].add(r["consumer"])
    for k, v in sorted(gaps.items()):
        print(k, sorted(v))


if __name__ == "__main__":
    main()
