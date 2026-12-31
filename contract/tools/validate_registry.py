# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "jsonschema>=4.23",
# ]
# [tool.uv]
# exclude-newer = "7 days"
# ///
"""Validate registries/codes.json against schemas/registry/code-registry.schema.json.

Run with: uv run contract/tools/validate_registry.py [--baseline <git ref>]
`--write-v2` first rewrites each entry's `/v2` mappings and causes from the `/v2` document.

Beyond the schema, this checks code uniqueness, sort order, that a code has one mapping per
endpoint and channel and one HTTP status, byte-identity between the canonical registry and its
packaged mirror (`packages/spec-kit/src/dfo_spec_kit/registry/codes.json`), the `/v2` codes
against the packaged `/v2` document (check_v2_codes), and that a code published at the baseline
keeps its meaning (check_meanings).

The baseline is the git ref whose registry consumers pin: `--baseline <ref>`,
or the most recent `v*` tag reachable from HEAD when the flag is absent. With
neither, the run fails and asks for `--baseline`. A baseline whose registry has an
older format version is not compared.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import jsonschema

REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = REPO_ROOT / "schemas" / "registry" / "code-registry.schema.json"
REGISTRY_PATH = REPO_ROOT / "registries" / "codes.json"
REGISTRY_RELATIVE_PATH = "registries/codes.json"
MIRROR_PATH = REPO_ROOT.parent / "packages/spec-kit/src/dfo_spec_kit/registry/codes.json"
MIRROR_RELATIVE_PATH = "packages/spec-kit/src/dfo_spec_kit/registry/codes.json"
V2_DOCUMENT_PATH = REPO_ROOT.parent / "src/dfo_apis/v2/openapi.json"
V2_DOCUMENT_RELATIVE_PATH = "src/dfo_apis/v2/openapi.json"
V2_ENDPOINT = "v2"


class ValidationError(Exception):
    """Raised to collect a validation error for reporting; not a control-flow signal."""


def load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except FileNotFoundError as exc:
        raise ValidationError(f"{path} does not exist") from exc
    except json.JSONDecodeError as exc:
        raise ValidationError(f"{path} is not valid JSON: {exc}") from exc


def check_schema(registry: Any, schema: Any) -> list[str]:
    validator = jsonschema.Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(registry), key=lambda e: list(e.absolute_path))
    return [
        f"schema: {'/'.join(str(p) for p in e.absolute_path) or '<root>'}: {e.message}"
        for e in errors
    ]


def check_entries(entries: list[dict[str, Any]]) -> list[str]:
    problems: list[str] = []
    codes = [e["code"] for e in entries]

    seen: set[str] = set()
    duplicates = {c for c in codes if c in seen or seen.add(c)}
    if duplicates:
        problems.append(f"duplicate code(s): {', '.join(sorted(duplicates))}")

    for i, (actual, expected) in enumerate(zip(codes, sorted(codes), strict=True)):
        if actual != expected:
            problems.append(
                f"entries are not sorted by code: position {i} has {actual!r}, "
                f"expected {expected!r}"
            )
            break

    for entry in entries:
        pairs = [(m["endpoint"], m["channel"]) for m in entry["mappings"]]
        problems.extend(
            f"{entry['code']}: mapping onto {endpoint!r}/{channel!r} repeated"
            for endpoint, channel in sorted({pair for pair in pairs if pairs.count(pair) > 1})
        )
        statuses = {m["http_status"] for m in entry["mappings"] if "http_status" in m}
        if len(statuses) > 1:
            problems.append(f"{entry['code']}: has the statuses {sorted(statuses)}; a code has one")

    return problems


def check_mirror() -> list[str]:
    """`registries/codes.json` is canonical; the package mirror at
    `MIRROR_RELATIVE_PATH` must stay byte-for-byte identical (uv_build cannot
    include files from outside the package directory, so the package carries
    its own copy rather than a path reference)."""
    try:
        canonical_bytes = REGISTRY_PATH.read_bytes()
    except FileNotFoundError:
        return [f"{REGISTRY_RELATIVE_PATH} does not exist"]

    try:
        mirror_bytes = MIRROR_PATH.read_bytes()
    except FileNotFoundError:
        return [
            f"{MIRROR_RELATIVE_PATH} does not exist; copy {REGISTRY_RELATIVE_PATH} to "
            f"{MIRROR_RELATIVE_PATH} to resync"
        ]

    if canonical_bytes != mirror_bytes:
        return [
            f"{MIRROR_RELATIVE_PATH} has drifted from the canonical "
            f"{REGISTRY_RELATIVE_PATH}; copy {REGISTRY_RELATIVE_PATH} over "
            f"{MIRROR_RELATIVE_PATH} to resync (e.g. "
            f"`cp contract/{REGISTRY_RELATIVE_PATH} {MIRROR_RELATIVE_PATH}`)"
        ]
    return []


def latest_release_tag() -> str | None:
    """Return the most recent `v*` tag reachable from HEAD, or None if there isn't one."""
    try:
        result = subprocess.run(
            ["git", "describe", "--tags", "--abbrev=0", "--match", "v*"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    if result.returncode != 0:
        return None
    tag = result.stdout.strip()
    return tag or None


def resolve_baseline(requested: str | None) -> str:
    """The git ref to compare against: `requested`, or the latest release tag.

    Raises ValidationError when neither exists, since a compatibility check
    with nothing to compare against would pass without checking anything.
    """
    if requested:
        return requested
    tag = latest_release_tag()
    if tag is None:
        raise ValidationError(
            "no `v*` release tag is reachable from HEAD, so there is no default "
            "baseline; pass --baseline <git ref> naming the published release "
            "(for example `--baseline origin/v2` after `git fetch origin`)"
        )
    return tag


SPEC_KIT_URL = "https://github.com/DevelopmentFinanceObservatory/spec-kit.git"


def spec_kit_pin(ref: str, package: str = "dfo-spec-kit") -> str | None:
    project = subprocess.run(
        ["git", "show", f"{ref}:pyproject.toml"], cwd=REPO_ROOT, capture_output=True
    )
    if project.returncode:
        return None
    sources = (
        tomllib.loads(project.stdout.decode()).get("tool", {}).get("uv", {}).get("sources", {})
    )
    source = sources.get(package, {})
    if source.get("git") == SPEC_KIT_URL and re.fullmatch("[0-9a-f]{40}", source.get("rev", "")):
        return source["rev"]
    return None


def check_history(baseline: str) -> None:
    """The fold must retain both the imported history and the base branch's pin."""
    source = (REPO_ROOT / "SOURCE").read_text().strip()
    if not re.fullmatch("[0-9a-f]{40}", source):
        raise ValidationError("contract/SOURCE must name a full spec-kit commit")
    previous = subprocess.run(
        ["git", "show", f"{baseline}:contract/SOURCE"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    pin = previous.stdout.strip() if not previous.returncode else spec_kit_pin(baseline)
    if not pin or not re.fullmatch("[0-9a-f]{40}", pin):
        raise ValidationError(f"No spec-kit pin or contract/SOURCE at {baseline}")
    # Before the fold, v1 must already serve the imported client contract.
    # An ancestor alone would let this PR change v1 on the first v2 merge.
    if (
        previous.returncode
        and os.environ.get("GITHUB_EVENT_NAME") == "pull_request"
        and os.environ.get("GITHUB_BASE_REF") == "v2"
        and spec_kit_pin(baseline, "dfo-spec-kit-client-contract") != source
    ):
        raise ValidationError(
            f"Update the v1 client contract pin on dev and v2 to match contract/SOURCE "
            f"({source}) before folding spec-kit into v2."
        )
    required = [(source, "HEAD"), (pin, source)]
    # During the fold the previous v2 tree already has SOURCE. A weekly
    # merge can still bring in a newer dev pin that must be imported too.
    merged_dev = subprocess.run(
        ["git", "merge-base", "HEAD", "origin/dev"], cwd=REPO_ROOT, capture_output=True, text=True
    )
    if not merged_dev.returncode and (incoming := spec_kit_pin(merged_dev.stdout.strip())):
        required.append((incoming, source))

    for older, newer in required:
        if subprocess.run(
            ["git", "merge-base", "--is-ancestor", older, newer], cwd=REPO_ROOT
        ).returncode:
            raise ValidationError(
                f"Expected {older} to be an ancestor of {newer}. "
                "Fetch the complete history and merge the imported commits without squashing."
            )


def registry_at_ref(ref: str) -> Any:
    """The parsed registry at `ref`, or None for a ref that only pins the spec-kit repository,
    whose registry has an older format.

    Raises ValidationError when git cannot read it or it is not JSON.
    """
    path = f"{ref}:contract/{REGISTRY_RELATIVE_PATH}"
    result = subprocess.run(["git", "show", path], cwd=REPO_ROOT, capture_output=True, text=True)
    if result.returncode and spec_kit_pin(ref):
        return None
    if result.returncode:
        raise ValidationError(
            f"could not read contract/{REGISTRY_RELATIVE_PATH} at baseline {ref!r}: "
            f"{result.stderr.strip()}"
        )
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise ValidationError(
            f"contract/{REGISTRY_RELATIVE_PATH} at baseline {ref!r} is not valid JSON: {exc}"
        ) from exc


def check_meanings(
    entries: list[dict[str, Any]], old_entries: list[dict[str, Any]], *, baseline: str
) -> list[str]:
    """Same code, same meaning: an entry `baseline` has too keeps every field other than its
    `mappings` and `causes`, and the status of each mapping outside `V2_ENDPOINT`, whose statuses
    the `/v2` document gives (`check_v2_codes`). A changed meaning needs a new code. An entry may
    be deleted."""
    old_by_code = {entry["code"]: entry for entry in old_entries}
    problems: list[str] = []
    for entry in entries:
        old = old_by_code.get(entry["code"], entry)
        changed = sorted(
            field
            for field in (old.keys() | entry.keys()) - {"mappings", "causes"}
            if old.get(field) != entry.get(field)
        )
        if changed:
            problems.append(
                f"{entry['code']}: field(s) {changed} changed since baseline {baseline!r}; "
                "a changed meaning needs a new code"
            )
        old_statuses = _own_statuses(old)
        for place, status in _own_statuses(entry).items():
            if status != old_statuses.get(place, status):
                problems.append(
                    f"{entry['code']}: http_status on {place} changed from {old_statuses[place]} "
                    f"to {status} since baseline {baseline!r}; a changed meaning needs a new code"
                )
    return problems


def _own_statuses(entry: dict[str, Any]) -> dict[tuple[str, str], int | None]:
    """The status of each mapping of `entry` that the `/v2` document does not give, by its
    endpoint and channel."""
    return {
        (mapping["endpoint"], mapping["channel"]): mapping.get("http_status")
        for mapping in entry["mappings"]
        if mapping["endpoint"] != V2_ENDPOINT
    }


def v2_mappings(document: Any) -> dict[str, list[dict[str, Any]]]:
    """The `V2_ENDPOINT` mappings of each code of the `/v2` document: `problem_details` at its
    status, or `answer_refusal` for a code an answer part carries (`in_answer`), for a code of
    `x-problem-registry`, and `warning` for a code of `x-warning-codes`."""
    out: dict[str, list[dict[str, Any]]] = {}
    for code, rule in document["x-problem-registry"].items():
        if not isinstance(rule, dict):
            continue
        if rule.get("in_answer"):
            out[code] = [{"endpoint": V2_ENDPOINT, "channel": "answer_refusal"}]
        else:
            out[code] = [
                {
                    "endpoint": V2_ENDPOINT,
                    "channel": "problem_details",
                    "http_status": rule["status"],
                }
            ]
    for code, rule in document["x-warning-codes"].items():
        if isinstance(rule, dict):
            out.setdefault(code, []).append({"endpoint": V2_ENDPOINT, "channel": "warning"})
    return out


def v2_causes(document: Any) -> dict[str, list[str]]:
    """The causes each code of the `/v2` document's `x-problem-registry` lists, sorted."""
    return {
        code: sorted(rule["causes"])
        for code, rule in document["x-problem-registry"].items()
        if isinstance(rule, dict) and rule.get("causes")
    }


def check_v2_codes(entries: list[dict[str, Any]], document: Any) -> list[str]:
    """Every code of the `/v2` document has an entry, and each entry's `V2_ENDPOINT` mappings
    and causes are the document's."""
    expected, causes = v2_mappings(document), v2_causes(document)
    problems = [
        f"{code}: {V2_DOCUMENT_RELATIVE_PATH} registers it; add its entry"
        for code in sorted(expected.keys() - {entry["code"] for entry in entries})
    ]
    for entry in entries:
        code = entry["code"]
        have = [m for m in entry["mappings"] if m["endpoint"] == V2_ENDPOINT]
        if have != expected.get(code, []):
            problems.append(
                f"{code}: its /v2 mappings are {have}, the document gives "
                f"{expected.get(code, [])}; run with --write-v2"
            )
        if entry.get("causes") != causes.get(code):
            problems.append(
                f"{code}: its causes are {entry.get('causes')}, the document gives "
                f"{causes.get(code)}; run with --write-v2"
            )
    return problems


def write_v2(entries: list[dict[str, Any]], document: Any) -> list[dict[str, Any]]:
    """`entries` with the `/v2` document's `V2_ENDPOINT` mappings and causes, without those this
    leaves with no mapping."""
    expected, causes = v2_mappings(document), v2_causes(document)
    out = []
    for entry in entries:
        code = entry["code"]
        others = [m for m in entry["mappings"] if m["endpoint"] != V2_ENDPOINT]
        written = {**entry, "mappings": others + expected.get(code, [])}
        written.pop("causes", None)
        if code in causes:
            written["causes"] = causes[code]
        if written["mappings"]:
            out.append(written)
    return out


def _fail(problems: list[str]) -> int:
    for problem in problems:
        print(f"FAIL: {problem}", file=sys.stderr)
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--baseline",
        metavar="REF",
        help=(
            "git ref of the published registry to compare against; defaults "
            "to the most recent v* tag reachable from HEAD"
        ),
    )
    parser.add_argument("--check-history", action="store_true", help="verify the imported commits")
    parser.add_argument(
        "--write-v2",
        action="store_true",
        help=f"rewrite the /v2 mappings and causes from {V2_DOCUMENT_RELATIVE_PATH}",
    )
    args = parser.parse_args(argv)

    try:
        schema = load_json(SCHEMA_PATH)
        registry = load_json(REGISTRY_PATH)
        v2_document = load_json(V2_DOCUMENT_PATH)
    except ValidationError as exc:
        return _fail([str(exc)])

    if args.write_v2:
        registry["entries"] = write_v2(registry["entries"], v2_document)
        text = json.dumps(registry, indent=2, ensure_ascii=False) + "\n"
        REGISTRY_PATH.write_text(text)
        MIRROR_PATH.write_text(text)

    problems = check_schema(registry, schema)
    if problems:
        return _fail(problems)
    entries = registry["entries"]
    problems = check_entries(entries) + check_mirror() + check_v2_codes(entries, v2_document)
    if problems:
        return _fail(problems)

    try:
        baseline = resolve_baseline(args.baseline)
        if args.check_history:
            check_history(baseline)
        old_registry = registry_at_ref(baseline)
    except ValidationError as exc:
        return _fail([str(exc)])

    if old_registry is None or old_registry["format_version"] != registry["format_version"]:
        print(f"NOTE: baseline {baseline!r} has another format version; it is not compared")
    elif problems := check_meanings(entries, old_registry["entries"], baseline=baseline):
        return _fail(problems)

    print(f"OK: {len(entries)} registry entries validated against baseline {baseline!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
