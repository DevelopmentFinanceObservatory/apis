"""Prove the v1 wire is unchanged at default settings between two source trees.

    python scripts/v1_wire_gate.py <base-tree> <head-tree>

Each tree needs its own synced `.venv`. The caller computes the base commit once
(`git merge-base origin/dev HEAD` after a full fetch), prints it, and checks that sha out
as the base tree.

The gate runs `scripts/v1_wire_gate_probe.py` in each tree under `env -i` with only
`PATH`, a scratch `HOME`, and the settings in `v1_wire_gate_data/env`. The base tree
seeds one session release that both trees read. Each tree dumps its static v1 wire
(OpenAPI documents, route tables with hidden routes, middleware order, code registries,
for the deployed app and the worker app), answers `v1_wire_gate_data/corpus/probes.json`
without a lifespan, and answers each other `corpus/<leg>.json` through its module in
`scripts/v1_wire_gate_legs`, with the lifespan entered. Each tree gets a scratch
directory of its own for its leg inputs, such as its own migrated database.

The head tree is dumped a second time by a process that may store identity version 2
(`DFO_V2_IDENTITY`). `/api` issues version 1 there too, so the gate compares that dump with
the head's own.

The gate fails when:

- the environment file names a v2 setting, or the trees' shared fixture files differ;
- the negative control in `v1_wire_gate_data/control/` shows no difference;
- either tree fails to import or dump, the corpus is empty, or a leg has no request;
- a base answer is a 5xx, an exception, or misses its recorded `expect` status, unless
  a landed `strict` entry changes that status to the one the base answers;
- a value differs at a JSON pointer that `masks.json` does not list under `exact`, that
  no `value_only` pattern covers with the member on both sides, and that no entry of
  `differences.json` names with both values, or a `strict` entry matches nothing;
- the head's dump with identity version 2 on differs from its dump at default settings
  anywhere but at the masks and the setting's own value.

`pending` entries in `differences.json` belong to a named unmerged change and may match
nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

DATA = Path(__file__).resolve().parent / "v1_wire_gate_data"
PROBE = Path(__file__).resolve().parent / "v1_wire_gate_probe.py"
ABSENT = "<absent>"
# Settings that select v2 behaviour without V2 in their name.
V2_BEHAVIOUR = frozenset(
    {
        "DFO_ADMISSION",
        "DATASETS_PRINCIPAL_SOURCE",
        "DFO_SEARCH_CACHE_LAYERS",
        "DFO_EDGE_PURGE_DATASET_FILES",
        "DFO_EMIT_V2_PATHS",
    }
)
# Test support both trees import to seed the release and the catalogue. The base tree
# builds the release; the catalogue file must be the same bytes in both trees.
SHARED_FIXTURES = ("tests/data_tools/indexes/origin_catalogue/fake_catalogue.py",)
# The sample origin catalogue the Catalogue leg binds, each tree its own.
SAMPLE_CATALOGUE = Path("tests/fixtures/origin_catalogue")
SYSTEM_PATH = "/usr/bin:/bin"
PASSED = "V1_WIRE_GATE_"
HEAD_AT_2 = "head with identity version 2 on"
# The setting itself, in the settings each dump lists.
IDENTITY_2_SETTING = {
    "pointer": "/static/settings/dfo_apis.stores.specs.runtime.IdentitySettings/v2_identity",
    "base": False,
    "head": True,
    "why": "the dump sets it",
}


class GateError(Exception):
    """A precondition of the comparison failed."""


def read_env(path: Path) -> dict[str, str]:
    env = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        name, _, value = line.partition("=")
        env[name.strip()] = value.strip()
    named = sorted(n for n in env if n.startswith("DFO_V2") or n in V2_BEHAVIOUR)
    if named:
        raise GateError(f"environment file sets v2 behaviour: {', '.join(named)}")
    return env


def escape(segment: str) -> str:
    return segment.replace("~", "~0").replace("/", "~1")


def keyed_routes(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Routes keyed by methods and path, so a moved or added route names itself."""
    keyed: dict[str, Any] = {}
    for row in rows:
        key = f"{','.join(row['methods']) or row['kind']} {row['path']}"
        n = 1
        while (unique := key if n == 1 else f"{key} #{n}") in keyed:
            n += 1
        keyed[unique] = row
    return keyed


COMPONENT_ID = re.compile(r"cmp_[0-9A-HJKMNP-TV-Z]{26}")


def with_created_id_named(answers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """`answers` with the random component id the row's first answer created replaced by
    `cmp_created` wherever the row names it. An answer naming another card then differs."""
    body = answers[0].get("body") if answers else None
    created = body.get("component_id") if isinstance(body, dict) else None
    if not isinstance(created, str) or not COMPONENT_ID.fullmatch(created):
        return answers
    return json.loads(json.dumps(answers).replace(created, "cmp_created"))


def comparable(dump: Mapping[str, Any]) -> dict[str, Any]:
    """The parts of a probe dump the gate compares, with lists of named items keyed by name."""
    static = {}
    for app in ("deployed", "worker"):
        wire = dump["static"][app]
        static[app] = {
            "openapi": wire["openapi"],
            "routes": keyed_routes(wire["routes"]),
            "middleware": wire["middleware"],
        }
    static["codes"] = dump["static"]["codes"]
    static["settings"] = dump["static"].get("settings", {})
    return {
        "static": static,
        "probe": {row["id"]: row["answers"] for row in dump["probe"]},
        "replay": {
            leg: {row["id"]: with_created_id_named(row["answers"]) for row in rows}
            for leg, rows in dump["replay"].items()
        },
        "reads": dump.get("reads", {}),
    }


def same(left: Any, right: Any) -> bool:
    """`left` and `right` are one JSON value: `1`, `1.0` and `true` are three values."""
    return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


def differences(base: Any, head: Any, pointer: str = "") -> Iterator[tuple[str, Any, Any]]:
    """Each JSON pointer where `base` and `head` differ, with both values. A member present
    on one side only is reported once, at its own pointer. Leaves compare as JSON, on kind
    and value."""
    if isinstance(base, dict) and isinstance(head, dict):
        for key in sorted(base.keys() | head.keys()):
            yield from differences(
                base.get(key, ABSENT), head.get(key, ABSENT), f"{pointer}/{escape(str(key))}"
            )
    elif isinstance(base, list) and isinstance(head, list) and len(base) == len(head):
        for index, (left, right) in enumerate(zip(base, head, strict=True)):
            yield from differences(left, right, f"{pointer}/{index}")
    elif not same(base, head):
        yield pointer, base, head


def value_at(document: Any, pointer: str) -> Any:
    """The value at `pointer` in a comparable dump, or `ABSENT`."""
    for segment in pointer.lstrip("/").split("/") if pointer else []:
        segment = segment.replace("~1", "/").replace("~0", "~")
        if isinstance(document, dict) and segment in document:
            document = document[segment]
        elif isinstance(document, list) and segment.isdigit() and int(segment) < len(document):
            document = document[int(segment)]
        else:
            return ABSENT
    return document


def kind_of(value: Any) -> str:
    if isinstance(value, bool) or value is None:
        return type(value).__name__
    return "number" if isinstance(value, int | float) else type(value).__name__


def value_only_match(mask: Mapping[str, str], pointer: str, left: Any, right: Any) -> bool:
    """`pointer` fits the mask's `pattern`, a JSON pointer whose `*` segments each stand
    for one segment, both sides hold a value of one JSON kind there, and each value, as
    its text or for a non-string its JSON, matches the mask's `shape` in full. A member
    missing on one side, a number turned string, or a value that leaves its shape, such as
    a share URL moving to another path, still differs."""
    want, got = mask["pattern"].split("/"), pointer.split("/")
    if len(want) != len(got) or any(w not in ("*", g) for w, g in zip(want, got, strict=True)):
        return False
    if ABSENT in (left, right) or kind_of(left) != kind_of(right):
        return False
    return all(
        re.fullmatch(mask["shape"], value if isinstance(value, str) else json.dumps(value))
        for value in (left, right)
    )


def mask_failures(mask_file: Mapping[str, Any]) -> list[str]:
    """Each value-only mask without a `shape` that compiles as a regular expression or
    without a reason, and each exact mask without a reason."""
    failures = []
    for entry in mask_file["value_only"]:
        try:
            re.compile(entry["shape"])
        except (KeyError, TypeError, re.error):
            failures.append(f"value-only mask {entry.get('pattern')} has no valid shape")
        if not str(entry.get("why", "")).strip():
            failures.append(f"value-only mask {entry.get('pattern')} has no reason")
    failures += [
        f"exact mask {entry.get('pointer')} has no reason"
        for entry in mask_file["exact"]
        if not str(entry.get("why", "")).strip()
    ]
    return failures


def judge(
    base: Mapping[str, Any],
    head: Mapping[str, Any],
    *,
    masks: list[str],
    allowed: Mapping[str, list[dict[str, Any]]],
    value_only: Iterable[Mapping[str, str]] = (),
) -> tuple[list[str], list[str]]:
    """Compare two comparable dumps. Returns the failures and the notes.

    `masks` are exact pointers whose values, presence included, are ignored, for a member
    that exists on one side only. `value_only` masks ignore a value that differs per
    run, such as a timing or a trace id, while still requiring the member on both sides
    with one JSON kind and the mask's shape (`value_only_match`). A strict entry whose recorded head value the base tree already
    holds has landed: it is noted and ignored. A strict entry that matches nothing
    otherwise fails as stale."""
    masked = set(masks)
    patterns = list(value_only)
    failures, notes = [], []
    entries = [("strict", entry) for entry in allowed.get("strict", [])] + [
        ("pending", entry) for entry in allowed.get("pending", [])
    ]
    landed = {
        n
        for n, (kind, entry) in enumerate(entries)
        if kind == "strict" and same(value_at(base, entry["pointer"]), entry["head"])
    }
    matched: set[int] = set()
    for pointer, left, right in differences(base, head):
        if pointer in masked or any(
            value_only_match(mask, pointer, left, right) for mask in patterns
        ):
            continue
        hit = next(
            (
                n
                for n, (_, entry) in enumerate(entries)
                if n not in landed
                and entry["pointer"] == pointer
                and same(entry["base"], left)
                and same(entry["head"], right)
            ),
            None,
        )
        if hit is None:
            failures.append(
                f"difference at {pointer}\n  base: {shown(left)}\n  head: {shown(right)}"
            )
            continue
        matched.add(hit)
        notes.append(f"allowed ({entries[hit][0]}) {pointer}: {entries[hit][1]['why']}")
    for n, (kind, entry) in enumerate(entries):
        if n in landed:
            notes.append(
                f"::warning title=v1 wire gate landed entry::strict entry {entry['pointer']} "
                f"has landed: the base holds its head value. {landed_step(entry)}"
            )
        elif kind == "pending":
            if n not in matched:
                notes.append(
                    f"pending entry for {entry.get('change')} matched nothing: {entry['pointer']}"
                )
        elif n not in matched:
            held = value_at(base, entry["pointer"])
            state = (
                "still holds its recorded base value"
                if same(held, entry["base"])
                else (f"holds {shown(held)}")
            )
            failures.append(
                f"stale strict entry {entry['pointer']}: matches nothing, and the base {state}"
            )
    return failures, notes


def shown(value: Any) -> str:
    text = json.dumps(value, sort_keys=True)
    return text if len(text) <= 600 else f"{text[:600]}... ({len(text)} characters)"


EVERY_METHOD = frozenset({"DELETE", "GET", "HEAD", "OPTIONS", "PATCH", "POST", "PUT"})


def operations_of(dump: Mapping[str, Any]) -> dict[tuple[str, str], str]:
    """Each v1 operation of the deployed app's routes table, hidden routes included, keyed
    by each method and path template that reaches it. An operation is `METHOD /path`; a
    route that takes every method is one operation, `* /path`, and the HEAD a GET route
    takes is part of its GET."""
    found: dict[tuple[str, str], str] = {}
    for row in dump["static"]["deployed"]["routes"]:
        path, methods = row["path"], set(row["methods"])
        if path.startswith("/v2") or not methods:
            continue
        for method in methods:
            if methods >= EVERY_METHOD:
                operation = f"* {path}"
            elif method == "HEAD" and "GET" in methods:
                operation = f"GET {path}"
            else:
                operation = f"{method} {path}"
            found.setdefault((method, path), operation)
    return found


def coverage_failures(base_dump: Mapping[str, Any], uncovered: Mapping[str, Any]) -> list[str]:
    """Each v1 operation of the base's routes table that no base answer covers and that
    `uncovered.json` does not explain, and each `uncovered.json` entry the answers
    contradict. An answer covers the operation of the route that answered it when its
    status is 2xx. An operation reached only by other statuses is reached by misses, and
    its entry says `"reached_by": "misses"`; one nothing reaches says `"nothing"`."""
    operations = operations_of(base_dump)
    answers = [answer for row in base_dump["probe"] for answer in row["answers"]] + [
        answer for rows in base_dump["replay"].values() for row in rows for answer in row["answers"]
    ]
    covered, missed, failures = set(), set(), []
    for answer in answers:
        if answer.get("route") is None:
            continue
        method, path = answer["route"].split(" ", 1)
        if path.startswith("/v2"):
            continue
        operation = operations.get((method, path))
        if operation is None:
            if not any(known == path for _, known in operations):
                failures.append(f"an answer names route {answer['route']}, which the table lacks")
            # A method the route does not take answers 405 and reaches no operation.
        elif 200 <= answer.get("status", 0) < 300:
            covered.add(operation)
        else:
            missed.add(operation)
    for operation in sorted(set(operations.values())):
        entry = uncovered.get(operation)
        reached = "misses" if operation in missed else "nothing"
        if operation in covered:
            if entry is not None:
                failures.append(f"uncovered.json lists {operation}, which the corpus covers")
        elif entry is None:
            failures.append(
                f"v1 operation {operation} is reached only by a miss and has no reason"
                if reached == "misses"
                else f"v1 operation {operation} has no corpus request and no reason"
            )
        elif entry["reached_by"] != reached:
            failures.append(
                f"uncovered.json says {entry['reached_by']} reaches {operation}, "
                f"but {'a miss does' if reached == 'misses' else 'nothing does'}"
            )
    failures += [
        f"uncovered.json lists {operation}, which the base does not serve"
        for operation in sorted(set(uncovered) - set(operations.values()))
    ]
    return failures


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def exchange_counts(path: Path) -> str:
    import gzip

    document = json.loads(gzip.decompress(path.read_bytes()))
    return (
        f"{len(document['exchanges'])} exchanges on {', '.join(c[:9] for c in document['commits'])}"
    )


def allowances_of(data: Path) -> dict[str, str]:
    """Every entry of a gate data directory's `masks.json`, `differences.json` and
    `uncovered.json`, keyed by what it allows, as canonical JSON."""
    found: dict[str, str] = {}

    def add(name: str, entry: Any) -> None:
        n, unique = 1, name
        while unique in found:
            n += 1
            unique = f"{name} #{n}"
        found[unique] = json.dumps(entry, sort_keys=True)

    masks = read_json(data / "masks.json") or {}
    for entry in masks.get("exact", []):
        add(f"mask exact {entry['pointer']}", entry)
    for entry in masks.get("value_only", []):
        add(f"mask value-only {entry['pattern']}", entry)
    differences = read_json(data / "differences.json") or {}
    for kind in ("strict", "pending"):
        for entry in differences.get(kind, []):
            add(f"{kind} {entry['pointer']}", entry)
    for operation, entry in (
        (read_json(data / "uncovered.json") or {}).get("operations", {})
    ).items():
        add(f"uncovered {operation}", entry)
    return found


def ratchet_list_error(path: Path) -> str | None:
    """Why `path` cannot serve as the target branch's `uncovered.json`, or `None`."""
    if not path.is_file():
        return f"--ratchet-list {path} does not exist"
    try:
        listed = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return f"--ratchet-list {path} is not JSON"
    if not isinstance(listed, dict) or not isinstance(listed.get("operations"), dict):
        return f"--ratchet-list {path} holds no operations object"
    return None


def ratchet_failures(base_tree: Path, target_list: Path | None = None) -> list[str]:
    """Each operation the head's `uncovered.json` lists that the base tree's does not: the
    list only shrinks. When the base tree has no list, as a pull request into a branch
    whose merge base with dev predates the gate, the target branch's list (`target_list`)
    sets the ratchet; with neither there is none."""
    listed = base_tree / "scripts" / "v1_wire_gate_data" / "uncovered.json"
    if not listed.exists():
        if target_list is None:
            return []
        listed = target_list
    before = set(read_json(listed)["operations"])
    after = set(read_json(DATA / "uncovered.json")["operations"])
    return [
        f"uncovered.json adds {operation}, which {listed} does not hold"
        for operation in sorted(after - before)
    ]


def input_changes(base_tree: Path, head_tree: Path) -> list[str]:
    """What in the gate's own inputs the head changes against the base tree: its code and
    tests, environment file, sample catalogue, every mask, allowance and `uncovered.json`
    entry added, removed or changed (`allowances_of`), corpus rows removed or changed, and
    recordings. The head supplies all but the base's own sample, so a reviewer must see each."""
    base_data, head_data = base_tree / "scripts" / "v1_wire_gate_data", DATA
    if not base_data.exists():
        return ["the base tree has no v1 wire gate: every gate input is new in the head"]
    lines = []

    def changed(relative: Path) -> bool:
        before, after = base_tree / relative, head_tree / relative
        return not before.exists() or before.read_bytes() != after.read_bytes()

    code = sorted(
        str(path.relative_to(head_tree))
        for path in [
            *(head_tree / "scripts").glob("v1_wire_gate*.py"),
            *(head_tree / "scripts" / "v1_wire_gate_legs").glob("*.py"),
        ]
        if changed(path.relative_to(head_tree))
    )
    if code:
        lines.append(f"gate code changed: {', '.join(code)}")
    tests = Path("tests/ci/test_v1_wire_gate.py")
    if (head_tree / tests).exists() and changed(tests):
        lines.append(f"gate tests changed: {tests}")
    if changed(head_data.relative_to(head_tree) / "env"):
        lines.append("environment file changed")
    samples = {
        path.relative_to(tree)
        for tree in (base_tree, head_tree)
        for path in (tree / SAMPLE_CATALOGUE).rglob("*")
        if path.is_file()
    }
    lines += [
        f"sample catalogue changed: {path}"
        for path in sorted(samples)
        if not (head_tree / path).exists() or changed(path)
    ]

    before, after = allowances_of(base_data), allowances_of(head_data)
    lines += [
        f"allowance added: {name} = {after[name]}" for name in sorted(after.keys() - before.keys())
    ]
    lines += [
        f"allowance removed: {name} = {before[name]}"
        for name in sorted(before.keys() - after.keys())
    ]
    lines += [
        f"allowance changed: {name}: {before[name]} -> {after[name]}"
        for name in sorted(after.keys() & before.keys())
        if after[name] != before[name]
    ]

    def rows_of(data: Path) -> dict[str, str]:
        return {
            f"{path.stem}/{row['id']}": json.dumps(row, sort_keys=True)
            for path in (data / "corpus").glob("*.json")
            for row in read_json(path)
        }

    rows_before, rows_after = rows_of(base_data), rows_of(head_data)
    lines += [
        f"corpus row removed: {row}" for row in sorted(rows_before.keys() - rows_after.keys())
    ]
    lines += [
        f"corpus row changed: {row}"
        for row in sorted(rows_before.keys() & rows_after.keys())
        if rows_before[row] != rows_after[row]
    ]
    for path in sorted((head_data / "recordings").glob("*.json.gz")):
        previous = base_data / "recordings" / path.name
        if not previous.exists():
            lines.append(f"recording added: {path.name} ({exchange_counts(path)})")
        elif previous.read_bytes() != path.read_bytes():
            lines.append(
                f"recording replaced: {path.name} "
                f"({exchange_counts(previous)} -> {exchange_counts(path)})"
            )
    return lines


def new_settings_models(base: Mapping[str, Any], head: Mapping[str, Any]) -> list[str]:
    """Each settings model only the head has, with its defaults at the gate environment.
    The comparison fails on each one that no `differences.json` entry names."""
    known = base["static"].get("settings", {})
    return [
        f"settings model new in the head: {name} = {json.dumps(values, sort_keys=True)}"
        for name, values in sorted(head["static"].get("settings", {}).items())
        if name not in known
    ]


def report_input_changes(
    lines: list[str], heading: str = "the head changes the gate's own inputs"
) -> None:
    """Print each line as a warning, and into the job summary on GitHub under `heading`."""
    if not lines:
        print("v1 wire gate: the head changes none of the gate's own inputs")
        return
    for line in lines:
        print(f"::warning title=v1 wire gate::{line}")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as out:
            out.write(
                f"## v1 wire gate: {heading}\n\n" + "".join(f"- {line}\n" for line in lines) + "\n"
            )


LANDED_STATUS = re.compile(r"/(?:probe|replay/(?P<leg>[^/]+))/(?P<id>[^/]+)/(?P<n>\d+)/status")


def landed_step(entry: Mapping[str, Any]) -> str:
    """What to change once strict `entry` has landed. An entry on an answer's status also
    needs its corpus row's `expect` set to the head status, since `check_base` holds the
    base to `expect` once the entry is gone."""
    found = LANDED_STATUS.fullmatch(entry["pointer"])
    if found is None:
        return "Remove this entry."
    row = f"{found['leg'] or 'probe'}/{found['id']}"
    return (
        f"Remove this entry and set answer {found['n']} of the expect of corpus row {row} "
        f"to {entry['head']}."
    )


def check_base(
    dump: Mapping[str, Any],
    corpus: Mapping[str, Any],
    strict: Iterable[Mapping[str, Any]] = (),
) -> list[str]:
    """Each base answer meets its recorded status, and none is a 5xx or an exception. A
    status a `strict` entry changes from the recorded one meets it too: that entry has
    landed (`judge`), so the base answers as the head did when the entry was written."""
    failures = []
    changed = {entry["pointer"]: [entry["base"], entry["head"]] for entry in strict}
    expected = {("probe", row["id"]): row for row in corpus["probe"]}
    expected |= {(leg, row["id"]): row for leg, rows in corpus["replay"].items() for row in rows}
    answered = [("probe", row) for row in dump["probe"]] + [
        (leg, row) for leg, rows in dump["replay"].items() for row in rows
    ]
    for leg, row in answered:
        section = "/probe" if leg == "probe" else f"/replay/{leg}"
        want = expected[leg, row["id"]].get("expect")
        got = [answer.get("status") for answer in row["answers"]]
        for answer in row["answers"]:
            if "error" in answer:
                failures.append(f"base {leg}/{row['id']} raised: {answer['error']}")
            elif answer["status"] >= 500:
                failures.append(f"base {leg}/{row['id']} answered {answer['status']}")
        if want is None:
            failures.append(f"corpus {leg}/{row['id']} has no recorded expect status")
        elif len(got) != len(want) or any(
            status != recorded
            and changed.get(f"{section}/{row['id']}/{n}/status") != [recorded, status]
            for n, (status, recorded) in enumerate(zip(got, want, strict=True))
        ):
            failures.append(f"base {leg}/{row['id']} answered {got}, recorded {want}")
    return failures


def load_corpus(directory: Path) -> dict[str, Any]:
    """`probes.json` as the probe requests and every other file as one replay leg."""

    def rows(path: Path) -> list[dict[str, Any]]:
        return json.loads(path.read_text(encoding="utf-8"))

    legs = sorted(p for p in directory.glob("*.json") if p.stem != "probes")
    probes = directory / "probes.json"
    return {
        "probe": rows(probes) if probes.exists() else [],
        "replay": {path.stem: rows(path) for path in legs},
    }


def check_corpus(corpus: Mapping[str, Any]) -> list[str]:
    failures = []
    if not corpus.get("probe"):
        failures.append("corpus has no probe request")
    if not corpus.get("replay"):
        failures.append("corpus has no replay leg")
    for leg, rows in corpus.get("replay", {}).items():
        if not rows:
            failures.append(f"replay leg {leg} has no request")
    return failures


def negative_control(masks: list[str], value_only: Iterable[Mapping[str, str]] = ()) -> list[str]:
    """The recorded control pair differs, so a gate that reports nothing for it is broken."""
    control = DATA / "control"
    base = json.loads((control / "base.json").read_text(encoding="utf-8"))
    head = json.loads((control / "head.json").read_text(encoding="utf-8"))
    failures, _ = judge(
        comparable(base), comparable(head), masks=masks, allowed={}, value_only=value_only
    )
    if not failures:
        return ["negative control: the gate found no difference in a pair that differs"]
    return []


def fixture_digest(tree: Path, name: str) -> str:
    return hashlib.sha256((tree / name).read_bytes()).hexdigest()


def passed_through() -> dict[str, str]:
    """The `V1_WIRE_GATE_*` settings that locate the database legs' Postgres and storage
    emulator. They select no application behaviour."""
    return {name: value for name, value in os.environ.items() if name.startswith(PASSED)}


# Settings an exception names as missing when a tree's app refuses to start.
MISSING_SETTING = re.compile(
    r"\b([A-Z][A-Z0-9_]{2,}) is unset|missing required env var ([A-Z][A-Z0-9_]+)"
    r"|invalid env var ([A-Z][A-Z0-9_]+): Field required|needs ([A-Z][A-Z0-9_]{2,})\b"
)


def startup_failure(tree: Path, mode: str, code: int, stderr: str) -> str:
    """One line naming the exception that stopped the probe and any setting it names as
    missing, then the traceback tail."""
    lines = [line for line in stderr.strip().splitlines() if line.strip()]
    last = lines[-1].strip() if lines else "no output"
    named = sorted(
        {name for match in MISSING_SETTING.finditer(stderr) for name in match.groups() if name}
    )
    summary = f"probe {mode} failed in {tree} (exit {code}): {last}"
    if named:
        summary += f" [missing setting: {', '.join(named)}]"
    return f"{summary}\n{stderr}"


def recorded_day() -> str:
    """The day every recording was made on, which both trees' clocks are pinned to."""
    return (DATA / "recordings" / "DAY").read_text(encoding="utf-8").strip()


def commit_of(tree: Path) -> str:
    completed = subprocess.run(
        ["git", "-C", str(tree), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    return completed.stdout.strip() or "unknown"


def run_probe(tree: Path, env: Mapping[str, str], home: Path, *args: str) -> None:
    python = tree / ".venv" / "bin" / "python"
    if not python.exists():
        raise GateError(f"{tree} has no .venv/bin/python")
    if (tree / ".env").exists():
        # The search config loads the tree's `.env` into the environment on import,
        # past `env -i`, so a run could read real credentials and v2 settings.
        raise GateError(f"{tree / '.env'} exists; the gate reads a tree with no .env")
    env = {**env, "V1_WIRE_GATE_DAY": recorded_day()}
    command = [
        "env",
        "-i",
        f"PATH={SYSTEM_PATH}",
        f"HOME={home}",
        *(f"{name}={value}" for name, value in env.items()),
        *(f"{name}={value}" for name, value in passed_through().items()),
        str(python),
        "-B",
        str(PROBE),
        *args,
    ]
    completed = subprocess.run(command, cwd=tree, capture_output=True, text=True, check=False)
    if args[0] == "record":
        print(completed.stdout, end="")
        for line in completed.stderr.splitlines():
            if line.endswith("new exchanges"):
                print(line)
    if completed.returncode != 0:
        stderr = completed.stderr[-4000:]
        for name, value in env.items():
            if any(word in name for word in ("KEY", "TOKEN", "PASSWORD")) and len(value) >= 8:
                stderr = stderr.replace(value, f"<{name}>")
        raise GateError(startup_failure(tree, args[0], completed.returncode, stderr))


RECORD_CREDENTIALS = (
    "GEMINI_API_KEY",
    "SEARCH_GRAPH_BASE",
    "SEARCH_GRAPH_TOKEN",
    "TYPESAFE_API_KEY",
)


def record(base_tree: Path, leg: str, credentials: Path) -> int:
    """Record `leg`'s exchanges once on the base tree against the live graph and model.
    The credentials reach the probe process only, through its environment."""
    found = {}
    for line in credentials.read_text(encoding="utf-8").splitlines():
        name, _, value = line.partition("=")
        if name.strip() in RECORD_CREDENTIALS:
            found[name.strip()] = value.strip().strip("'\"")
    missing = sorted(set(RECORD_CREDENTIALS) - found.keys())
    if missing:
        raise GateError(f"credentials file lacks {', '.join(missing)}")
    env = read_env(DATA / "env") | {
        "GEMINI_API_KEY": found["GEMINI_API_KEY"],
        "SEARCH_GRAPH_TOKEN": found["SEARCH_GRAPH_TOKEN"],
        "TYPESAFE_API_KEY": found["TYPESAFE_API_KEY"],
        "V1_WIRE_GATE_RECORD_GRAPH_BASE": found["SEARCH_GRAPH_BASE"],
        "V1_WIRE_GATE_RECORD_COMMIT": commit_of(base_tree),
        # The machine's gcloud configuration holds the impersonated Application Default
        # Credentials the recorder mints Cloud Run ID tokens from.
        "CLOUDSDK_CONFIG": str(Path.home() / ".config" / "gcloud"),
        "GOOGLE_CLOUD_PROJECT": "dev-fin-observatory",
    }
    with tempfile.TemporaryDirectory(prefix="v1-wire-gate-record-") as scratch:
        work = Path(scratch)
        release, home, legs = work / "release", work / "home", work / "base"
        for directory in (release, home, legs):
            directory.mkdir()
        run_probe(base_tree, env, home, "seed", str(release))
        run_probe(base_tree, env, home, "record", str(release), str(DATA), str(legs), leg)
    print(f"recorded {leg} under {DATA / 'recordings'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if argv[:1] == ["record"]:
        parser = argparse.ArgumentParser(description="record one leg on the base tree")
        parser.add_argument("base", type=Path)
        parser.add_argument("leg")
        parser.add_argument("--credentials", type=Path, required=True)
        args = parser.parse_args(argv[1:])
        return record(args.base.resolve(), args.leg, args.credentials)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("base", type=Path, help="checkout of the base commit")
    parser.add_argument("head", type=Path, help="checkout of the head commit")
    parser.add_argument("--keep", type=Path, help="write both dumps into this directory")
    parser.add_argument(
        "--ratchet-list",
        type=Path,
        help="the target branch's uncovered.json, for a base tree that has none",
    )
    args = parser.parse_args(argv)
    if args.ratchet_list is not None and (error := ratchet_list_error(args.ratchet_list)):
        print(f"FAIL {error}")
        return 1
    base_tree, head_tree = args.base.resolve(), args.head.resolve()

    env = read_env(DATA / "env") | {"V1_WIRE_GATE_BASE_COMMIT": commit_of(base_tree)}
    corpus = load_corpus(DATA / "corpus")
    mask_file = json.loads((DATA / "masks.json").read_text(encoding="utf-8"))
    masks = [entry["pointer"] for entry in mask_file["exact"]]
    value_only = mask_file["value_only"]
    allowed = json.loads((DATA / "differences.json").read_text(encoding="utf-8"))

    report_input_changes(input_changes(base_tree, head_tree))
    failures = mask_failures(mask_file)
    if not failures:
        failures = check_corpus(corpus) + negative_control(masks, value_only)
    for name in SHARED_FIXTURES:
        if fixture_digest(base_tree, name) != fixture_digest(head_tree, name):
            failures.append(f"shared fixture differs between the trees: {name}")
    if failures:
        print("\n".join(f"FAIL {failure}" for failure in failures))
        return 1

    with tempfile.TemporaryDirectory(prefix="v1-wire-gate-") as scratch:
        work = Path(scratch)
        release = work / "release"
        release.mkdir()
        run_probe(base_tree, env, work, "seed", str(release))
        dumps = {}
        at_2 = env | {"V1_WIRE_GATE_IDENTITY_2": "true"}
        for label, name, tree, tree_env in (
            ("base", "base", base_tree, env),
            ("head", "head", head_tree, env),
            (HEAD_AT_2, "head-identity-2", head_tree, at_2),
        ):
            # Each side has its own HOME, so nothing one side caches there reaches the
            # other. Both read one release directory, since its path is a setting the
            # settings dump compares.
            out, legs, home = work / f"{name}.json", work / name, work / f"{name}-home"
            legs.mkdir()
            home.mkdir()
            run_probe(tree, tree_env, home, "dump", str(release), str(DATA), str(legs), str(out))
            dumps[label] = json.loads(out.read_text(encoding="utf-8"))
            if args.keep is not None:
                args.keep.mkdir(parents=True, exist_ok=True)
                (args.keep / out.name).write_text(out.read_text(encoding="utf-8"))

    for label, dump in dumps.items():
        legs = {leg: len(rows) for leg, rows in dump["replay"].items()}
        print(
            f"{label}: python {dump['python']}, "
            f"{len(dump['static']['deployed']['routes'])} deployed routes, "
            f"{len(dump['static']['worker']['routes'])} worker routes, "
            f"{len(dump['probe'])} probes, replay legs {legs}"
        )
    failures = [
        f"{label} leg {leg} failed: {error.strip().splitlines()[-1]}\n{error}"
        for label, dump in dumps.items()
        for leg, error in dump.get("leg_errors", {}).items()
    ]
    failures += check_base(dumps["base"], corpus, allowed["strict"])
    failures += coverage_failures(dumps["base"], read_json(DATA / "uncovered.json")["operations"])
    failures += ratchet_failures(base_tree, args.ratchet_list)
    if models := new_settings_models(dumps["base"], dumps["head"]):
        report_input_changes(models, "settings models new in the head, with their defaults")
    found, notes = judge(
        comparable(dumps["base"]),
        comparable(dumps["head"]),
        masks=masks,
        allowed=allowed,
        value_only=value_only,
    )
    failures += found
    found, noted = judge(
        comparable(dumps["head"]),
        comparable(dumps[HEAD_AT_2]),
        masks=masks,
        allowed={"strict": [IDENTITY_2_SETTING]},
        value_only=value_only,
    )
    failures += [f"with identity version 2 on, {failure}" for failure in found]
    notes += noted
    for note in notes:
        print(note)
    if failures:
        print("\n".join(f"FAIL {failure}" for failure in failures))
        print(f"v1 wire gate: FAIL ({len(failures)})")
        return 1
    print("v1 wire gate: PASS")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except GateError as error:
        print(f"FAIL {error}")
        sys.exit(1)
