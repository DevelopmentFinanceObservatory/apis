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
`--write-v2` first rewrites each entry's `/v2` mappings and the schema's `/v2` operation rule
from the `/v2` document.

Beyond schema conformance (which covers field shapes, the lower-snake-case
code pattern, and the closed endpoint/door/channel vocabulary), this checks
what a JSON Schema cannot express on its own: one operation rule per schema
endpoint, code uniqueness, sort order, classification/channel consistency,
byte-identity between the canonical registry and its packaged mirror
(`packages/spec-kit/src/dfo_spec_kit/registry/codes.json`), the sort order of
each mapping's `operations`, the operation corrections file
(`registries/operation-corrections.json`), the `/v2` codes against the packaged
`/v2` document (check_v2_codes), and immutability of every entry
published at the baseline, other than the narrow, named deletion exception in
`DELETION_ALLOWED` and a published entry's `mappings`, which may grow (see
check_mapping_growth).

The baseline is the git ref whose registry consumers pin: `--baseline <ref>`,
or the most recent `v*` tag reachable from HEAD when the flag is absent. With
neither, the run fails and asks for `--baseline`.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import re
import subprocess
import sys
import tempfile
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
CORRECTIONS_PATH = REPO_ROOT / "registries" / "operation-corrections.json"
CORRECTIONS_RELATIVE_PATH = "registries/operation-corrections.json"
CORRECTIONS_SCHEMA_PATH = REPO_ROOT / "schemas" / "registry" / "operation-corrections.schema.json"
V2_DOCUMENT_PATH = REPO_ROOT.parent / "src/dfo_apis/v2/openapi.json"
V2_DOCUMENT_RELATIVE_PATH = "src/dfo_apis/v2/openapi.json"
V2_ENDPOINT = "v2"
# A `/v2` problem code the document lists on no route answers a request no route serves, such
# as a path that has left `/v2`, so it maps where such requests do.
V2_ROUTELESS_ENDPOINT = "platform.any"
# Both the v1 documents and the `/v2` one map codes onto `V2_ROUTELESS_ENDPOINT`, so each
# mapping there names its owners in `documents`.
V1_OWNER, V2_OWNER = "v1", "v2"
V2_METHODS = ("delete", "get", "patch", "post", "put")

# One published operation a reviewed correction releases from a code's
# mapping: (code, endpoint, channel, operation).
type Correction = tuple[str, str, str, str]
# One way a code reaches a client through a route, wherever the registry
# files that route: (code, channel, operation, http_status).
type Served = tuple[str, str, str, int | None]
# One clause's operation rule: the operations it allows (None when it forbids
# `operations`) and whether it requires `operations`.
type OperationRule = tuple[frozenset[str] | None, bool]

REFUSAL_CHANNELS = {
    "problem_details",
    "no_data_reason",
    "unsupported_code",
    "flagged_match_gate",
    # A returned Spec's observations.omitted.reason, the same non-warning
    # reason-string modelling no_data_reason gives a whole response's status.
    # Also a WARNING_CHANNELS member: observations_preview_too_large,
    # observations_windowed_scope_unsupported and
    # observations_converted_scope_unsupported are warning-classified codes
    # that also ride observations.omitted.reason (see WARNING_CHANNELS below),
    # so this channel legally carries either classification depending on the
    # entry.
    "observations_omission_reason",
    # The refusal envelope of an MCP tool result, which has no HTTP status.
    "mcp_refusal",
    # A `/v2` answer part's refusal code, in a 200 answer.
    "answer_refusal",
}
WARNING_CHANNELS = {
    "diagnostics_warning",
    "done_event_warning",
    "manifest_warning",
    "skills_warning",
    # An entry in a `warnings` list of a `/v2` answer.
    "warning",
    # See the matching entry (and comment) in REFUSAL_CHANNELS above:
    # observations_preview_too_large, observations_windowed_scope_unsupported
    # and observations_converted_scope_unsupported are warning-classified
    # codes that also ride observations.omitted.reason, so their mappings need
    # this channel legal under classification == "warning" too.
    "observations_omission_reason",
}

# A published entry is otherwise immutable: a code that stops being emitted
# moves to lifecycle: retired, which keeps the spelling reserved (see
# check_immutability and schemas/registry/code-registry.schema.json). This is
# the one narrow, reviewed exception to that rule: a code named here may be
# deleted outright rather than retired, because its producing engine was
# removed before any consumer ever received an occurrence, so no spelling
# actually needs reserving. Adding a code here is a deliberate, reviewed
# change.
DELETION_ALLOWED = {
    "purpose_broadened_to_set",
    "purpose_breadth_measured",
}

# check_mapping_growth's own "doors only ever grow" rule is the door-level
# analog of the immutability check above, with the same shape of exception:
# a door the schema's own enum no longer defines (schema_legal_doors) was
# retired from the schema entirely (schemas/registry/code-registry.schema.json
# no longer lists it as a legal `doors` item on any endpoint), so a published
# mapping dropping it is the schema's own retirement propagating through, not
# a live client losing access to a code it could see before.
# schema_legal_doors derives its set structurally from the schema file
# itself, unlike DELETION_ALLOWED's curated set, because retiring a door is a
# schema change, reviewed as one when the schema is edited (see
# schemas/registry/README.md).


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


def _mapping_key(mapping: dict[str, Any]) -> tuple[Any, Any]:
    """A mapping's identity within its entry: its endpoint and channel.

    An entry's `mappings` are one per `(endpoint, channel)` pair; a code that
    surfaces on the same endpoint/channel pair through several doors names
    every door in that one mapping's `doors` list rather than repeating the
    pair. `check_immutability` matches mappings against the baseline by this same key,
    and relies on each side carrying no duplicate of it.
    """
    return (mapping.get("endpoint"), mapping.get("channel"))


def check_entries(entries: list[dict[str, Any]]) -> list[str]:
    problems: list[str] = []
    codes = [e.get("code", "") for e in entries]

    seen: set[str] = set()
    duplicates = {c for c in codes if c in seen or seen.add(c)}
    if duplicates:
        problems.append(f"duplicate code(s): {', '.join(sorted(duplicates))}")

    if codes != sorted(codes):
        for i, (actual, expected) in enumerate(zip(codes, sorted(codes), strict=True)):
            if actual != expected:
                problems.append(
                    f"entries are not sorted by code: position {i} has {actual!r}, "
                    f"expected {expected!r}"
                )
                break

    for entry in entries:
        code = entry.get("code", "<missing>")
        classification = entry.get("classification")
        mappings = entry.get("mappings", [])

        seen_keys: set[tuple[Any, Any]] = set()
        for mapping in mappings:
            key = _mapping_key(mapping)
            if key in seen_keys:
                problems.append(
                    f"{code}: mapping onto {key[0]!r}/{key[1]!r} repeated; a "
                    "code with several doors on one endpoint/channel pair "
                    "names them in one mapping's doors list"
                )
            seen_keys.add(key)

            operations = mapping.get("operations")
            if operations is not None and operations != sorted(operations):
                problems.append(
                    f"{code}: mapping onto {key[0]!r}/{key[1]!r} lists its operations "
                    "out of order; sort them"
                )

            channel = mapping.get("channel")
            if classification == "refusal" and channel not in REFUSAL_CHANNELS:
                problems.append(
                    f"{code}: refusal-classified entry uses warning channel {channel!r}"
                )
            if classification == "warning" and channel not in WARNING_CHANNELS:
                problems.append(
                    f"{code}: warning-classified entry uses refusal channel {channel!r}"
                )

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


def published_registry(revision: str) -> subprocess.CompletedProcess[str]:
    path = f"{revision}:{REGISTRY_RELATIVE_PATH}"
    local = subprocess.run(["git", "show", path], cwd=REPO_ROOT, capture_output=True, text=True)
    if not local.returncode:
        return local
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["git", "init", "--quiet", "--bare", tmp], check=True)
        fetch = subprocess.run(
            ["git", "fetch", "--depth=1", "--no-tags", SPEC_KIT_URL, revision],
            cwd=tmp,
            capture_output=True,
            text=True,
        )
        if fetch.returncode:
            raise ValidationError(
                f"Cannot fetch the published spec-kit pin {revision}: {fetch.stderr.strip()}"
            )
        return subprocess.run(["git", "show", path], cwd=tmp, capture_output=True, text=True)


def registry_at_ref(ref: str) -> Any:
    """Return the parsed registry as it existed at `ref`.

    Raises ValidationError when git cannot read it or it is not JSON.
    """
    path = f"{ref}:contract/{REGISTRY_RELATIVE_PATH}"
    result = subprocess.run(["git", "show", path], cwd=REPO_ROOT, capture_output=True, text=True)
    # The pre-fold base only has a spec-kit pin.
    if result.returncode and (revision := spec_kit_pin(ref)):
        result = published_registry(revision)
    if result.returncode != 0:
        raise ValidationError(
            f"could not read contract/{REGISTRY_RELATIVE_PATH} at baseline {ref!r}: {result.stderr.strip()}"
        )
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise ValidationError(
            f"contract/{REGISTRY_RELATIVE_PATH} at baseline {ref!r} is not valid JSON: {exc}"
        ) from exc


def _doors_set(mapping: dict[str, Any]) -> frozenset[str] | None:
    """A mapping's `doors` as a set, or None when `doors` is omitted.

    The schema documents an omitted `doors` as "applies regardless of door":
    the universal set, not the empty one.
    """
    doors = mapping.get("doors")
    return frozenset(doors) if doors is not None else None


def _doors_grew_or_held(old_doors: frozenset[str] | None, new_doors: frozenset[str] | None) -> bool:
    """True when `new_doors` covers every door `old_doors` covered.

    None (unrestricted) is a superset of any concrete door list, so a mapping
    may widen from a specific list to unrestricted, or gain doors within a
    list, but may not narrow from unrestricted to a specific list or drop a
    door from its list.
    """
    if old_doors is None:
        return new_doors is None
    if new_doors is None:
        return True
    return old_doors <= new_doors


def _schema_door_enums(schema: Any) -> tuple[frozenset[str], frozenset[str]]:
    """The schema's two sites that enumerate legal `doors` values.

    `$defs.mapping.properties.doors.items.enum` is the general vocabulary
    every mapping's `doors` are drawn from. The `allOf` clause conditioned on
    `endpoint == "search.resolve"` narrows that vocabulary further to
    `search.resolve`'s own subset (excluding `options`, legal only for
    `search.options`'s own const-doors clause). Returns (general, resolve).
    """
    mapping_schema = schema["$defs"]["mapping"]
    general = frozenset(mapping_schema["properties"]["doors"]["items"]["enum"])
    resolve_enum: frozenset[str] | None = None
    for clause in mapping_schema.get("allOf", []):
        endpoint_const = clause.get("if", {}).get("properties", {}).get("endpoint", {}).get("const")
        if endpoint_const == "search.resolve":
            resolve_enum = frozenset(clause["then"]["properties"]["doors"]["items"]["enum"])
            break
    if resolve_enum is None:
        raise ValidationError(
            "schema: could not find the search.resolve doors override in $defs.mapping.allOf"
        )
    return general, resolve_enum


def schema_legal_doors(schema: Any) -> frozenset[str]:
    """The full set of `doors` values the schema currently recognises as legal.

    Retiring a door is a schema change, reviewed as one: dropping it from the
    door enum entirely (no longer a legal `doors` item on any endpoint) is
    how a door retires (see schemas/registry/README.md). `_schema_door_enums`
    reads the schema's two enum sites; the `search.resolve`-specific site is
    always a subset of the general one, since it only ever narrows the
    general vocabulary further for that one endpoint. If it names a door the
    general site does not, the schema disagrees with itself, and this raises
    loudly rather than silently trusting one site over the other.

    check_mapping_growth uses this set to tell a schema-retired door
    (legitimately absent from a published mapping's carried-forward `doors`)
    apart from a live client losing access to a door it could see before;
    it releases every mapping that named only that door.
    """
    general, resolve_enum = _schema_door_enums(schema)
    unexpected = resolve_enum - general
    if unexpected:
        raise ValidationError(
            "schema: search.resolve's doors override names "
            f"{sorted(unexpected)}, absent from the general doors enum at "
            "$defs.mapping.properties.doors.items.enum; the schema's two "
            "door-enum sites disagree"
        )
    return general


def _operation_rules_by_endpoint(schema: Any) -> dict[str, list[OperationRule]]:
    """Every `$defs.mapping.allOf` clause that constrains `operations`, by endpoint.

    A rule pairs the frozenset of operations a clause allows its endpoint, or
    None for a clause that forbids `operations` (an endpoint that names no
    route, such as platform.any), with whether the clause requires
    `operations`. A clause conditioned on an `enum` of endpoints counts once
    for each of them.
    """
    rules: dict[str, list[OperationRule]] = {}
    for clause in schema["$defs"]["mapping"].get("allOf", []):
        endpoint_test = clause.get("if", {}).get("properties", {}).get("endpoint", {})
        endpoints = (
            [endpoint_test["const"]] if "const" in endpoint_test else endpoint_test.get("enum", [])
        )
        then = clause.get("then", {})
        required = "operations" in then.get("required", [])
        if then.get("not", {}).get("required") == ["operations"]:
            rule: OperationRule = (None, False)
        elif required or "operations" in then.get("properties", {}):
            items = then.get("properties", {}).get("operations", {}).get("items", {})
            rule = (frozenset(items.get("enum", ())), required)
        else:
            continue
        for endpoint in endpoints:
            rules.setdefault(endpoint, []).append(rule)
    return rules


def check_operation_rules(schema: Any) -> list[str]:
    """Every endpoint in the schema's vocabulary has exactly one operation rule.

    An HTTP endpoint's rule requires `operations` and lists the operations it
    allows; a routeless endpoint's rule forbids `operations`. An endpoint with
    no rule would accept a mapping with `operations` omitted or naming any
    route, so a new endpoint added to the enum alone fails here.
    """
    vocabulary = schema["$defs"]["mapping"]["properties"]["endpoint"]["enum"]
    rules = _operation_rules_by_endpoint(schema)
    problems: list[str] = []
    for endpoint in vocabulary:
        found = rules.get(endpoint, [])
        if len(found) != 1:
            problems.append(
                f"schema: endpoint {endpoint!r} has {len(found)} operation rules in "
                "$defs.mapping.allOf; it needs exactly one, requiring operations "
                "drawn from its routes or forbidding them"
            )
        elif found[0][0] is not None and not found[0][0]:
            problems.append(f"schema: endpoint {endpoint!r}'s operation rule lists no operations")
        elif found[0][0] is not None and not found[0][1]:
            problems.append(
                f"schema: endpoint {endpoint!r}'s operation rule lists operations "
                'but lacks required: ["operations"], so a mapping may omit them'
            )
    problems.extend(
        f"schema: operation rule for {endpoint!r}, which is not in the endpoint enum"
        for endpoint in sorted(set(rules) - set(vocabulary))
    )
    return problems


def schema_operation_rules(schema: Any) -> dict[str, frozenset[str] | None]:
    """Each endpoint's legal operations, or None for an endpoint that names no route.

    check_immutability uses this to tell a retired route (in no endpoint's
    rule, so a published mapping may drop it) from a live one. Raises
    ValidationError when check_operation_rules finds a gap, since a missing
    rule would read as every route of that endpoint being retired.
    """
    problems = check_operation_rules(schema)
    if problems:
        raise ValidationError("; ".join(problems))
    return {
        endpoint: found[0][0] for endpoint, found in _operation_rules_by_endpoint(schema).items()
    }


def load_corrections(document: Any, schema: Any) -> tuple[frozenset[Correction], list[str]]:
    """Parse the operation corrections file and check it.

    Each correction names a published operation that a code's mapping on one
    endpoint and channel listed in error, and the reason, so
    check_mapping_growth lets that mapping drop it. The file is validated
    against its schema and must be sorted by (code, endpoint, channel,
    operation) with no repeats. Returns the corrections and the problems
    found.
    """
    problems = [
        problem.replace("schema:", f"{CORRECTIONS_RELATIVE_PATH}:", 1)
        for problem in check_schema(document, schema)
    ]
    if problems:
        return frozenset(), problems

    keys: list[Correction] = [
        (c["code"], c["endpoint"], c["channel"], c["operation"]) for c in document["corrections"]
    ]
    if keys != sorted(keys):
        problems.append(
            f"{CORRECTIONS_RELATIVE_PATH}: corrections are not sorted by code, "
            "endpoint, channel and operation"
        )
    repeated = sorted({key for i, key in enumerate(keys) if key in keys[:i]})
    problems.extend(f"{CORRECTIONS_RELATIVE_PATH}: correction {key} repeated" for key in repeated)
    return frozenset(keys), problems


def check_corrections_applied(
    corrections: frozenset[Correction], entries: list[dict[str, Any]]
) -> list[str]:
    """A correction's operation is gone from the working mapping it corrects.

    A correction that names an operation the code's mapping on that endpoint
    and channel still lists contradicts the registry, so one of the two is
    wrong.
    """
    listed: set[Correction] = {
        (
            entry.get("code", ""),
            mapping.get("endpoint", ""),
            mapping.get("channel", ""),
            operation,
        )
        for entry in entries
        for mapping in entry.get("mappings", [])
        for operation in mapping.get("operations") or ()
    }
    return [
        f"{CORRECTIONS_RELATIVE_PATH}: correction {key} names an operation that "
        f"{key[0]}'s mapping on {key[1]!r}/{key[2]!r} still lists"
        for key in sorted(corrections & listed)
    ]


def served_operations(entries: list[dict[str, Any]]) -> frozenset[Served]:
    """Every (code, channel, operation, http_status) the registry lists, on any endpoint."""
    return frozenset(
        (
            entry.get("code", ""),
            mapping.get("channel", ""),
            operation,
            mapping.get("http_status"),
        )
        for entry in entries
        for mapping in entry.get("mappings", [])
        for operation in mapping.get("operations") or ()
    )


_OPERATION_RULE = (
    "a published operation leaves a mapping only when no endpoint's operation "
    "rule in schemas/registry/code-registry.schema.json lists its route, when "
    "another mapping of the code serves the route on the same channel and "
    f"http_status, or when {CORRECTIONS_RELATIVE_PATH} lists the correction"
)


def _operations_released(
    operations: set[str],
    *,
    code: str,
    endpoint: str,
    channel: str,
    status: int | None,
    live_operations: frozenset[str],
    served: frozenset[Served],
    corrections: frozenset[Correction],
) -> set[str]:
    """The published `operations` a mapping on `endpoint` may drop.

    An operation is released when it is retired (no endpoint's operation rule
    in the working schema lists it), when it moved (the working registry
    still serves `(code, channel, operation, status)` under some endpoint),
    or when it is corrected (the corrections file names `(code, endpoint,
    channel, operation)`).
    """
    return {
        operation
        for operation in operations
        if operation not in live_operations
        or (code, channel, operation, status) in served
        or (code, endpoint, channel, operation) in corrections
    }


def check_mapping_growth(
    code: str,
    old_mappings: list[dict[str, Any]],
    new_mappings: list[dict[str, Any]],
    *,
    classification: str | None,
    baseline: str,
    legal_doors: frozenset[str],
    baseline_format_version: int,
    live_operations: frozenset[str],
    served: frozenset[Served],
    corrections: frozenset[Correction],
) -> list[str]:
    """Check one entry's `mappings` growth against its counterpart at the baseline.

    Mappings are matched by `(endpoint, channel)`. A matched pair keeps the
    same `http_status`, and its `doors` and `operations` only ever grow. A
    key present only at the baseline is a removal. A key present only in the
    working copy is new growth, permitted exactly when its channel is legal
    for `classification` under the REFUSAL_CHANNELS/WARNING_CHANNELS coupling
    `check_entries` already enforces on the full registry.

    Two kinds of retirement release a published value, each a reviewed
    schema change. A door the schema's door enum no longer lists (see
    schema_legal_doors) is discounted from the baseline side. An operation
    leaves a mapping only when it is retired from every endpoint's operation
    rule (`live_operations`, from schema_operation_rules), when `served` (the
    working registry's served_operations) still holds it for the code under
    another endpoint with the same channel and http_status, or when the
    corrections file names the code, endpoint, channel and operation; a
    mapping whose published operations are all released this way may
    disappear. A renamed endpoint or a route moved to another endpoint thus
    keeps every published (code, channel, operation, status). Operations are not
    compared when `baseline_format_version` is 1: that format bound a code
    to every operation of its endpoint, and the first per-operation listing
    narrows it once.
    """
    problems: list[str] = []
    old_by_key = {_mapping_key(m): m for m in old_mappings}
    new_by_key = {_mapping_key(m): m for m in new_mappings}
    allowed_channels = (
        REFUSAL_CHANNELS
        if classification == "refusal"
        else WARNING_CHANNELS
        if classification == "warning"
        else set()
    )
    compare_operations = baseline_format_version != 1

    for key, old_mapping in old_by_key.items():
        endpoint, channel = key
        new_mapping = new_by_key.get(key)
        old_doors = _doors_set(old_mapping)
        old_doors_live = None if old_doors is None else old_doors & legal_doors
        old_operations: set[str] = set(old_mapping.get("operations") or ())
        old_status = old_mapping.get("http_status")

        released = functools.partial(
            _operations_released,
            code=code,
            endpoint=endpoint,
            channel=channel,
            status=old_status,
            live_operations=live_operations,
            served=served,
            corrections=corrections,
        )

        if new_mapping is None:
            if old_doors is not None and not old_doors_live:
                # Every door this mapping published has since been retired
                # from the schema's own enum (schema_legal_doors) -- its
                # removal is that retirement propagating through, not a
                # live client losing a code it could see before.
                continue
            held = sorted(old_operations - released(old_operations)) if compare_operations else []
            if compare_operations and old_operations and not held:
                continue
            detail = (
                f" with live, uncorrected operation(s) {held}; {_OPERATION_RULE}" if held else ""
            )
            problems.append(
                f"{code}: mapping onto {endpoint!r}/{channel!r} removed "
                f"(present at baseline {baseline!r}){detail}"
            )
            continue

        new_status = new_mapping.get("http_status")
        if old_status != new_status:
            problems.append(
                f"{code}: mapping onto {endpoint!r}/{channel!r} http_status "
                f"changed from {old_status!r} to {new_status!r}"
            )

        if compare_operations:
            dropped: set[str] = old_operations - set(new_mapping.get("operations") or ())
            refused = sorted(dropped - released(dropped))
            if refused:
                problems.append(
                    f"{code}: mapping onto {endpoint!r}/{channel!r} dropped "
                    f"operation(s) {refused} present at baseline {baseline!r}; "
                    f"{_OPERATION_RULE}"
                )

        new_doors = _doors_set(new_mapping)
        if not _doors_grew_or_held(old_doors_live, new_doors):
            if old_doors_live is None:
                problems.append(
                    f"{code}: mapping onto {endpoint!r}/{channel!r} doors "
                    f"restricted to {sorted(new_doors or ())}; unrestricted at "
                    f"baseline {baseline!r}"
                )
            else:
                dropped_doors = sorted(old_doors_live - (new_doors or frozenset()))
                problems.append(
                    f"{code}: mapping onto {endpoint!r}/{channel!r} dropped "
                    f"door(s) {dropped_doors} present at baseline {baseline!r}"
                )

    for key in new_by_key:
        if key in old_by_key:
            continue
        endpoint, channel = key
        if channel not in allowed_channels:
            problems.append(
                f"{code}: new mapping onto {endpoint!r}/{channel!r} is not "
                f"permitted for a {classification!r}-classified entry"
            )

    return problems


def check_immutability(
    entries: list[dict[str, Any]],
    old_registry: Any,
    *,
    baseline: str,
    legal_doors: frozenset[str],
    operation_rules: dict[str, frozenset[str] | None],
    corrections: frozenset[Correction],
) -> list[str]:
    """Compare the working registry against the entries published at `baseline`.

    Every published field is frozen, other than `lifecycle`, `mappings` and `causes`, which
    may only grow.
    `mappings` is allowed to grow; check_mapping_growth defines what growth
    means, which retirements, moves and corrections release a published
    value, and what still counts as a violation. Returns the violations, each
    of which fails the run.
    """
    live_operations = frozenset(
        operation for rule in operation_rules.values() if rule is not None for operation in rule
    )
    served = served_operations(entries)
    old_by_code = {e["code"]: e for e in old_registry.get("entries", []) if "code" in e}
    new_by_code = {e["code"]: e for e in entries if "code" in e}

    problems: list[str] = []
    for code, old_entry in old_by_code.items():
        new_entry = new_by_code.get(code)
        if new_entry is None:
            if code not in DELETION_ALLOWED:
                problems.append(
                    f"{code}: published entry was deleted (present at baseline {baseline!r})"
                )
            continue

        grows = ("lifecycle", "mappings", "causes")
        old_rest = {k: v for k, v in old_entry.items() if k not in grows}
        new_rest = {k: v for k, v in new_entry.items() if k not in grows}
        dropped = set(old_entry.get("causes", [])) - set(new_entry.get("causes", []))
        if dropped:
            problems.append(
                f"{code}: causes {sorted(dropped)} dropped since baseline {baseline!r}; "
                "causes only grow"
            )
        if old_rest != new_rest:
            changed = sorted(
                k for k in old_rest.keys() | new_rest.keys() if old_rest.get(k) != new_rest.get(k)
            )
            problems.append(
                f"{code}: published field(s) {changed} other than lifecycle or "
                f"mappings changed since baseline {baseline!r}"
            )

        problems.extend(
            check_mapping_growth(
                code,
                old_entry.get("mappings", []),
                new_entry.get("mappings", []),
                classification=new_entry.get("classification"),
                baseline=baseline,
                legal_doors=legal_doors,
                baseline_format_version=old_registry.get("format_version", 1),
                live_operations=live_operations,
                served=served,
                corrections=corrections,
            )
        )

        old_lifecycle = old_entry.get("lifecycle")
        new_lifecycle = new_entry.get("lifecycle")
        if old_lifecycle == "retired" and new_lifecycle != "retired":
            problems.append(
                f"{code}: lifecycle moved from retired to {new_lifecycle!r}; retired is terminal"
            )

    return problems


def _v2_operations(document: Any) -> dict[str, Any]:
    """Every operation of the `/v2` document, keyed `"POST /v2/datasets"`."""
    return {
        f"{method.upper()} {path}": operation
        for path, item in document["paths"].items()
        for method, operation in item.items()
        if method in V2_METHODS
    }


def _answers(operation: Any) -> bool:
    """Whether `operation`'s 200 response is an `Answer`."""
    ok = operation.get("responses", {}).get("200", {})
    return '"#/components/schemas/Answer"' in json.dumps(ok)


def _refs(node: Any) -> set[str]:
    return set(re.findall(r'"\$ref": "(#/[^"]+)"', json.dumps(node)))


def _carries_warnings(operation: Any, document: Any) -> bool:
    """Whether a response of `operation` holds a `Warning`, at any depth."""
    seen: set[str] = set()
    pending = _refs(operation.get("responses", {}))
    while pending:
        ref = pending.pop()
        seen.add(ref)
        node = document
        for name in ref.removeprefix("#/").split("/"):
            node = node[name.replace("~1", "/").replace("~0", "~")]
        pending |= _refs(node) - seen
    return "#/components/schemas/Warning" in seen


def v2_mappings(document: Any) -> dict[str, list[dict[str, Any]]]:
    """The registry mappings each code of the `/v2` document's `x-problem-registry` and
    `x-warning-codes` has.

    A problem code maps onto `V2_ENDPOINT` as `problem_details` at its registered status, with
    every operation whose `x-problem-codes` lists it, or onto `V2_ROUTELESS_ENDPOINT` where
    none does. A code an answer part carries (`in_answer`) maps onto `V2_ENDPOINT` as
    `answer_refusal` on every operation that answers with an `Answer`. A warning code maps onto
    `V2_ENDPOINT` as `warning` on every operation whose response holds a `Warning`, since the
    document does not say which operations send which warning.
    """
    operations = _v2_operations(document)
    answering = sorted(key for key, operation in operations.items() if _answers(operation))
    out: dict[str, list[dict[str, Any]]] = {}
    for code, rule in document["x-problem-registry"].items():
        if not isinstance(rule, dict):
            continue
        if rule.get("in_answer"):
            out[code] = [
                {"endpoint": V2_ENDPOINT, "operations": answering, "channel": "answer_refusal"}
            ]
            continue
        listed = sorted(
            key
            for key, operation in operations.items()
            if code in operation.get("x-problem-codes", ())
        )
        mapping: dict[str, Any] = {"endpoint": V2_ENDPOINT, "operations": listed}
        if not listed:
            mapping = {"endpoint": V2_ROUTELESS_ENDPOINT}
        mapping |= {"channel": "problem_details", "http_status": rule["status"]}
        out[code] = [mapping]
    warning = sorted(
        key for key, operation in operations.items() if _carries_warnings(operation, document)
    )
    for code, rule in document["x-warning-codes"].items():
        if isinstance(rule, dict):
            out.setdefault(code, []).append(
                {"endpoint": V2_ENDPOINT, "operations": warning, "channel": "warning"}
            )
    return out


def v2_causes(document: Any) -> dict[str, list[str]]:
    """The causes each code of the `/v2` document's `x-problem-registry` lists, sorted."""
    return {
        code: sorted(rule["causes"])
        for code, rule in document["x-problem-registry"].items()
        if isinstance(rule, dict) and rule.get("causes")
    }


def _is_v2_mapping(mapping: dict[str, Any]) -> bool:
    """Whether the `/v2` document owns `mapping`, alone or with v1: it is on `V2_ENDPOINT`, or
    its `documents` name `V2_OWNER`."""
    return mapping.get("endpoint") == V2_ENDPOINT or V2_OWNER in mapping.get("documents", ())


def _unowned(mapping: dict[str, Any]) -> dict[str, Any]:
    """`mapping` without its owners, the form `v2_mappings` gives."""
    return {key: value for key, value in mapping.items() if key != "documents"}


def _without_v2(mappings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """`mappings` as v1 alone owns them: those `V2_OWNER` alone owns are left out, and it
    leaves the `documents` of those v1 owns too."""
    kept = []
    for mapping in mappings:
        if _is_v2_mapping(mapping):
            owners = [owner for owner in mapping.get("documents", ()) if owner != V2_OWNER]
            if not owners:
                continue
            mapping = {**mapping, "documents": owners}
        kept.append(mapping)
    return kept


def _with_v2(mappings: list[dict[str, Any]], wanted: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """`mappings` with the `/v2` ones `wanted`. One v1 has too, the same but for its owners,
    gains `V2_OWNER`."""
    out = list(mappings)
    for mapping in wanted:
        if mapping["endpoint"] != V2_ROUTELESS_ENDPOINT:
            out.append(mapping)
            continue
        shared = next((i for i, held in enumerate(out) if _unowned(held) == mapping), None)
        if shared is None:
            out.append({**mapping, "documents": [V2_OWNER]})
        else:
            out[shared] = {**mapping, "documents": [V1_OWNER, V2_OWNER]}
    return out


def check_v2_codes(entries: list[dict[str, Any]], document: Any, schema: Any) -> list[str]:
    """Every `/v2` code has an active entry whose `/v2` mappings are `v2_mappings`' for it and
    whose causes are the document's (`v2_causes`), no other entry has a mapping the document
    owns (`_is_v2_mapping`), and the schema's operation rule for `V2_ENDPOINT` lists every
    operation of the document."""
    expected = v2_mappings(document)
    by_code = {entry.get("code"): entry for entry in entries}
    problems: list[str] = []
    for code, wanted in sorted(expected.items()):
        entry = by_code.get(code)
        if entry is None:
            problems.append(f"{code}: {V2_DOCUMENT_RELATIVE_PATH} registers it; add its entry")
            continue
        if entry.get("lifecycle") != "active":
            problems.append(f"{code}: {V2_DOCUMENT_RELATIVE_PATH} registers it; it is retired")
        have = [_unowned(m) for m in entry.get("mappings", []) if _is_v2_mapping(m)]
        if sorted(map(json.dumps, have)) != sorted(map(json.dumps, wanted)):
            problems.append(
                f"{code}: its /v2 mappings are {have}, the document gives {wanted}; "
                "run with --write-v2"
            )
    causes = v2_causes(document)
    for code in sorted(expected):
        entry = by_code.get(code)
        if entry is not None and entry.get("causes") != causes.get(code):
            problems.append(
                f"{code}: its causes are {entry.get('causes')}, the document gives "
                f"{causes.get(code)}; run with --write-v2"
            )
    for code, entry in by_code.items():
        owned = [m["endpoint"] for m in entry.get("mappings", []) if _is_v2_mapping(m)]
        if code not in expected and owned:
            problems.append(
                f"{code}: has a /v2 mapping onto {owned}, which the document does not list; "
                "run with --write-v2"
            )
    allowed = schema_operation_rules(schema).get(V2_ENDPOINT) or frozenset()
    if allowed != set(_v2_operations(document)):
        problems.append(
            f"schema: the operation rule for {V2_ENDPOINT!r} lists {sorted(allowed)}, the "
            f"document has {sorted(_v2_operations(document))}"
        )
    return problems


def write_v2_mappings(entries: list[dict[str, Any]], document: Any) -> list[str]:
    """Replace each entry's `/v2` mappings with `v2_mappings`' for it, and its causes with the
    document's, in place. A mapping v1 owns stays, and only its `V2_OWNER` mark follows the
    document. A code the document registers with no entry is left for a hand-written entry and
    returned."""
    expected = v2_mappings(document)
    causes = v2_causes(document)
    for entry in entries:
        wanted = expected.get(entry["code"], [])
        entry["mappings"] = _with_v2(_without_v2(entry["mappings"]), wanted)
        entry.pop("causes", None)
        if entry["code"] in causes:
            entry["causes"] = causes[entry["code"]]
    known = {entry["code"] for entry in entries}
    return sorted(set(expected) - known)


def write_v2_operations(schema: Any, document: Any) -> None:
    """Set the schema's operation rule for `V2_ENDPOINT` to every operation of the document,
    in place."""
    for clause in schema["$defs"]["mapping"]["allOf"]:
        endpoint = clause.get("if", {}).get("properties", {}).get("endpoint", {})
        if endpoint.get("const") == V2_ENDPOINT:
            items = clause["then"]["properties"]["operations"]["items"]
            items["enum"] = sorted(_v2_operations(document))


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
        help=(
            f"rewrite the /v2 mappings and the schema's /v2 operations from "
            f"{V2_DOCUMENT_RELATIVE_PATH}"
        ),
    )
    args = parser.parse_args(argv)

    try:
        schema = load_json(SCHEMA_PATH)
        registry = load_json(REGISTRY_PATH)
        corrections_schema = load_json(CORRECTIONS_SCHEMA_PATH)
        corrections_document = load_json(CORRECTIONS_PATH)
        v2_document = load_json(V2_DOCUMENT_PATH)
    except ValidationError as exc:
        return _fail([str(exc)])

    if args.write_v2:
        write_v2_operations(schema, v2_document)
        SCHEMA_PATH.write_text(json.dumps(schema, indent=2, ensure_ascii=False) + "\n")
        missing = write_v2_mappings(registry["entries"], v2_document)
        text = json.dumps(registry, indent=2, ensure_ascii=False) + "\n"
        REGISTRY_PATH.write_text(text)
        MIRROR_PATH.write_text(text)
        if missing:
            return _fail([f"{code}: no entry; write one" for code in missing])

    problems = check_operation_rules(schema)
    if problems:
        return _fail(problems)

    entries = registry.get("entries", []) if isinstance(registry, dict) else []
    for check in (
        lambda: check_schema(registry, schema),
        lambda: check_entries(entries),
        check_mirror,
        lambda: check_v2_codes(entries, v2_document, schema),
    ):
        problems = check()
        if problems:
            return _fail(problems)

    corrections, problems = load_corrections(corrections_document, corrections_schema)
    problems += check_corrections_applied(corrections, entries)
    if problems:
        return _fail(problems)

    try:
        legal_doors = schema_legal_doors(schema)
        operation_rules = schema_operation_rules(schema)
        baseline = resolve_baseline(args.baseline)
        if args.check_history:
            check_history(baseline)
        old_registry = registry_at_ref(baseline)
    except ValidationError as exc:
        return _fail([str(exc)])

    baseline_format_version = old_registry.get("format_version", 1)
    if baseline_format_version == 1:
        print(
            f"NOTE: baseline {baseline!r} is at format version 1, which lists no "
            "operations; the operation comparison is skipped"
        )
    problems = check_immutability(
        entries,
        old_registry,
        baseline=baseline,
        legal_doors=legal_doors,
        operation_rules=operation_rules,
        corrections=corrections,
    )
    if problems:
        return _fail(problems)

    print(f"OK: {len(entries)} registry entries validated against baseline {baseline!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
