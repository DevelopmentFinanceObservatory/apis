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

The gate fails when:

- the environment file names a v2 setting, or the trees' shared fixture files differ;
- the negative control in `v1_wire_gate_data/control/` shows no difference;
- either tree fails to import or dump, the corpus is empty, or a leg has no request;
- a base answer is a 5xx, an exception, or misses its recorded `expect` status;
- a value differs at a JSON pointer that `masks.json` does not list under `exact`, that
  no `value_only` pattern covers with the member on both sides, and that no entry of
  `differences.json` names with both values, or a `strict` entry matches nothing.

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
SYSTEM_PATH = "/usr/bin:/bin"
PASSED = "V1_WIRE_GATE_"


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
            leg: {row["id"]: row["answers"] for row in rows} for leg, rows in dump["replay"].items()
        },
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


def value_only_match(pattern: str, pointer: str, left: Any, right: Any) -> bool:
    """`pointer` fits `pattern`, a JSON pointer whose `*` segments each stand for one
    segment, and both sides hold a value of one JSON kind there. A member missing on
    one side, or a number turned string, still differs."""
    want, got = pattern.split("/"), pointer.split("/")
    if len(want) != len(got) or any(w not in ("*", g) for w, g in zip(want, got, strict=True)):
        return False
    return ABSENT not in (left, right) and kind_of(left) == kind_of(right)


def judge(
    base: Mapping[str, Any],
    head: Mapping[str, Any],
    *,
    masks: list[str],
    allowed: Mapping[str, list[dict[str, Any]]],
    value_only: Iterable[str] = (),
) -> tuple[list[str], list[str]]:
    """Compare two comparable dumps. Returns the failures and the notes.

    `masks` are exact pointers whose values, presence included, are ignored, for a member
    that exists on one side only. `value_only` patterns ignore a value that differs per
    run, such as a timing or a trace id, while still requiring the member on both sides
    with one JSON kind. A strict entry whose recorded head value the base tree already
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
            value_only_match(pattern, pointer, left, right) for pattern in patterns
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
            notes.append(f"landed, ignored: strict entry {entry['pointer']} is the base value")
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


HTTP_METHODS = ("get", "put", "post", "delete", "patch", "head", "options")
FILLED = re.compile(r"\{/[^{}]*\}")


def served_operations(dump: Mapping[str, Any]) -> list[str]:
    """Each v1 operation of the deployed app's OpenAPI document, as `METHOD /path`."""
    paths = dump["static"]["deployed"]["openapi"].get("paths", {})
    return sorted(
        f"{method.upper()} {path}"
        for path, item in paths.items()
        if not path.startswith("/v2")
        for method in item
        if method in HTTP_METHODS
    )


def corpus_requests(corpus: Mapping[str, Any]) -> list[tuple[str, str]]:
    """Each method and path the corpus sends, `then` reads included, with each value
    filled from an earlier answer standing for one segment."""
    rows = list(corpus["probe"]) + [row for rows in corpus["replay"].values() for row in rows]
    sent = []
    for row in rows:
        for step in [row, *row.get("then", [])]:
            if "method" in step or "fetch" in step:
                path = FILLED.sub("*", step.get("path", step.get("fetch", ""))).split("?", 1)[0]
                sent.append((step.get("method", "GET").upper(), path))
    return sent


def covers(template: str, path: str) -> bool:
    want, got = template.split("/"), path.split("/")
    return len(want) == len(got) and all(
        w == g or g == "*" or (w.startswith("{") and w.endswith("}"))
        for w, g in zip(want, got, strict=True)
    )


def coverage_failures(
    base_dump: Mapping[str, Any], corpus: Mapping[str, Any], uncovered: Mapping[str, str]
) -> list[str]:
    """Each v1 operation the base serves with neither a corpus request nor a reason in
    `uncovered.json`, and each `uncovered.json` entry the corpus covers or the base does
    not serve."""
    served = served_operations(base_dump)
    sent = corpus_requests(corpus)
    failures = []
    for operation in served:
        method, template = operation.split(" ", 1)
        hit = any(m == method and covers(template, path) for m, path in sent)
        if hit and operation in uncovered:
            failures.append(f"uncovered.json lists {operation}, which the corpus covers")
        elif not hit and operation not in uncovered:
            failures.append(f"v1 operation {operation} has no corpus request and no reason")
    failures += [
        f"uncovered.json lists {operation}, which the base does not serve"
        for operation in sorted(set(uncovered) - set(served))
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


def input_changes(base_tree: Path, head_tree: Path) -> list[str]:
    """What in the gate's own inputs the head changes against the base tree: its code,
    mask patterns, allowances, corpus rows and recordings. The head supplies all of
    them, so a reviewer must see each one."""
    base_data, head_data = base_tree / "scripts" / "v1_wire_gate_data", DATA
    if not base_data.exists():
        return ["the base tree has no v1 wire gate: every gate input is new in the head"]
    lines = []
    code = sorted(
        str(path.relative_to(head_tree))
        for path in [
            *(head_tree / "scripts").glob("v1_wire_gate*.py"),
            *(head_tree / "scripts" / "v1_wire_gate_legs").glob("*.py"),
        ]
        if not (base_tree / path.relative_to(head_tree)).exists()
        or (base_tree / path.relative_to(head_tree)).read_bytes() != path.read_bytes()
    )
    if code:
        lines.append(f"gate code changed: {', '.join(code)}")

    def masks_of(data: Path) -> set[str]:
        document = read_json(data / "masks.json") or {}
        if isinstance(document, list):
            return {f"exact {pointer}" for pointer in document}
        return {
            f"exact {e['pointer'] if isinstance(e, dict) else e}" for e in document.get("exact", [])
        } | {f"value-only {e['pattern']}" for e in document.get("value_only", [])}

    lines += [f"mask added: {mask}" for mask in sorted(masks_of(head_data) - masks_of(base_data))]

    def entries_of(data: Path) -> set[str]:
        document = read_json(data / "differences.json") or {}
        return {
            f"{kind} {json.dumps(entry, sort_keys=True)}"
            for kind in ("strict", "pending")
            for entry in document.get(kind, [])
        }

    lines += [
        f"allowance added: {entry}"
        for entry in sorted(entries_of(head_data) - entries_of(base_data))
    ]

    def rows_of(data: Path) -> set[str]:
        return {
            f"{path.stem}/{row['id']}"
            for path in (data / "corpus").glob("*.json")
            for row in read_json(path)
        }

    lines += [
        f"corpus row removed: {row}" for row in sorted(rows_of(base_data) - rows_of(head_data))
    ]
    for path in sorted((head_data / "recordings").glob("*.json.gz")):
        before = base_data / "recordings" / path.name
        if not before.exists():
            lines.append(f"recording added: {path.name} ({exchange_counts(path)})")
        elif before.read_bytes() != path.read_bytes():
            lines.append(
                f"recording replaced: {path.name} ({exchange_counts(before)} -> {exchange_counts(path)})"
            )
    return lines


def report_input_changes(lines: list[str]) -> None:
    """Print the changed inputs as warnings, and into the job summary on GitHub."""
    heading = "v1 wire gate: the head changes the gate's own inputs"
    if not lines:
        print("v1 wire gate: the head changes none of the gate's own inputs")
        return
    for line in lines:
        print(f"::warning title=v1 wire gate input changed::{line}")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as out:
            out.write(f"## {heading}\n\n" + "".join(f"- {line}\n" for line in lines) + "\n")


def check_base(dump: Mapping[str, Any], corpus: Mapping[str, Any]) -> list[str]:
    """Each base answer meets its recorded status, and none is a 5xx or an exception."""
    failures = []
    expected = {("probe", row["id"]): row for row in corpus["probe"]}
    expected |= {(leg, row["id"]): row for leg, rows in corpus["replay"].items() for row in rows}
    answered = [("probe", row) for row in dump["probe"]] + [
        (leg, row) for leg, rows in dump["replay"].items() for row in rows
    ]
    for leg, row in answered:
        want = expected[leg, row["id"]].get("expect")
        got = [answer.get("status") for answer in row["answers"]]
        for answer in row["answers"]:
            if "error" in answer:
                failures.append(f"base {leg}/{row['id']} raised: {answer['error']}")
            elif answer["status"] >= 500:
                failures.append(f"base {leg}/{row['id']} answered {answer['status']}")
        if want is None:
            failures.append(f"corpus {leg}/{row['id']} has no recorded expect status")
        elif got != want:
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


def negative_control(masks: list[str], value_only: Iterable[str] = ()) -> list[str]:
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
    print(f"recorded {leg} into {DATA / 'recordings' / (leg + '.json.gz')}")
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
    args = parser.parse_args(argv)
    base_tree, head_tree = args.base.resolve(), args.head.resolve()

    env = read_env(DATA / "env") | {"V1_WIRE_GATE_BASE_COMMIT": commit_of(base_tree)}
    corpus = load_corpus(DATA / "corpus")
    mask_file = json.loads((DATA / "masks.json").read_text(encoding="utf-8"))
    masks = [entry["pointer"] for entry in mask_file["exact"]]
    value_only = [entry["pattern"] for entry in mask_file["value_only"]]
    allowed = json.loads((DATA / "differences.json").read_text(encoding="utf-8"))

    report_input_changes(input_changes(base_tree, head_tree))
    failures = check_corpus(corpus) + negative_control(masks, value_only)
    for name in SHARED_FIXTURES:
        if fixture_digest(base_tree, name) != fixture_digest(head_tree, name):
            failures.append(f"shared fixture differs between the trees: {name}")
    if failures:
        print("\n".join(f"FAIL {failure}" for failure in failures))
        return 1

    with tempfile.TemporaryDirectory(prefix="v1-wire-gate-") as scratch:
        work = Path(scratch)
        release, home = work / "release", work / "home"
        release.mkdir()
        home.mkdir()
        run_probe(base_tree, env, home, "seed", str(release))
        dumps = {}
        for label, tree in (("base", base_tree), ("head", head_tree)):
            out, legs = work / f"{label}.json", work / label
            legs.mkdir()
            run_probe(tree, env, home, "dump", str(release), str(DATA), str(legs), str(out))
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
    failures += check_base(dumps["base"], corpus)
    failures += coverage_failures(
        dumps["base"], corpus, read_json(DATA / "uncovered.json")["operations"]
    )
    base_models = dumps["base"]["static"].get("settings", {})
    for name in sorted(set(dumps["head"]["static"].get("settings", {})) - set(base_models)):
        print(f"settings model new in the head, not compared: {name}")
        del dumps["head"]["static"]["settings"][name]
    found, notes = judge(
        comparable(dumps["base"]),
        comparable(dumps["head"]),
        masks=masks,
        allowed=allowed,
        value_only=value_only,
    )
    failures += found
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
