# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "jsonschema>=4.23",
#     "pyarrow>=15",
# ]
# [tool.uv]
# exclude-newer = "7 days"
# ///
"""Validate the client contract under
`packages/client-contract/src/dfo_client_contract/`.

Usage:
    uv run contract/tools/validate_client_contract.py

Checks that every packaged schema is valid draft 2020-12 and that every
document validates against its schema, then what the schemas cannot express:

- `actions.json` lists codes in order, each once. Every active refusal code in
  `registries/codes.json` with a `problem_details`, `no_data_reason` or
  `answer_refusal` mapping
  that a `/v2`, `/v` or platform reply can carry has a row, and no row names
  another code. A row carries `gap_kind` exactly when its code has a `no_data_reason` mapping. The `choose` action goes with
  the `choice` gap kind and only with it. A code with a `problem_details`
  mapping takes an action a problem document can carry.
- `client-codes.json` lists codes in order, each once. A code it shares with
  `registries/codes.json` means the same there (`meaning_differs`). Each row's
  class is one of `client-codes.schema.json`'s error classes, other than a
  warning's, and only
  `refusal_without_code` takes the class its status maps to, and its
  retryable flag `by_status`. Each reason the key-lookup rule raises is a
  row of class `AuthenticationError`.
- `proxy-codes.json` and `warning-codes.json` list codes in order, each once.
  No warning code is a code another table or `registries/codes.json` holds,
  and no proxy code a client code. A proxy code it shares with
  `registries/codes.json` means the same there: every problem document the
  registry code reaches carries the proxy row's status, the statuses are
  retryable exactly when the proxy row is, and the code's `actions.json`
  action raises the class the proxy row's status gives. The warning codes are those the client rules issue:
  `ref_digest_changed`, `name_deprecated`,
  `route_deprecated`, `server_warning`, one `key_<reason>` per key-format
  reason, and each warning the series-left-out rule's vectors name.
- `route-tombstones.json` holds patterns of its groups that no two rows share
  on one method, and each recovery request names a local `/v2` request the
  path's parameters fill and, in an apis checkout, an operation of the
  packaged v2 document.
- Each ref example's file name matches its `name` and gets the verdict it
  states: from `dataset-ref.schema.json`, then from the rules that each
  dataset member's definition carries its own `spec_id` and that members hold
  distinct `spec_id`s.
- Each saved-file example's file name matches its `name` and gets the verdict
  it states: from `saved-file.schema.json`, each key's JSON text included,
  then from the rules of `_saved_file_rule`.
- Each provenance example's file name matches its `name` and gets the
  verdict it states: from `provenance.schema.json`, then from the rules that
  `fetched_at` and every `held_until` name a time and a date that exist, that
  `ref` follows the ref rules, that `members` holds one entry per member
  of `ref`, none when it is null, each naming its ref member's `spec_id`,
  `content_version`, artifact digest, `parts` and `sentence`, that the
  record's `pinned` and `held_until` are what its members' give, members or
  none (`_retention_agrees`), and that its `complete` is true exactly when
  `missing` is empty.
- The derived members of the ref examples the schema accepts and of the
  output-comparison vectors agree wherever DERIVED_IDENTITY_RULES says one
  identity fixes another, so one `ocv_` names one op-spec and one output.
- Each rule file under `rules/` validates against `rules.schema.json`, names
  the rule its file name names, and names each vector once, each
  reading-order vector's `columns` and `rows` are what `presented_rows`
  gives, each file-selector vector's `query` is what `selector_query`
  gives, each output-digest vector's document holds its frame's rows, each
  operation's variable read as the name its `variables` give it, and
  its digest hashes that document, each minted name hashes its name
  document and each name it or a name document holds has one, and each
  growth vector's window starts before it ends. A missing or unreadable
  `rules/reading-order.json` or `rules/file-selector.json` is a problem.

It does not import `dfo_client_contract`, whose tests replay the rule vectors.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from functools import lru_cache
from itertools import pairwise
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import jsonschema
import pyarrow as pa
from client_contract_jcs import jcs_text
from referencing import Registry, Resource

REPO_ROOT = Path(__file__).resolve().parent.parent
IN_APIS = (REPO_ROOT.parent / "packages" / "client-contract").is_dir()
PACKAGE_DIR = (
    REPO_ROOT.parent / "packages" if IN_APIS else REPO_ROOT / "python"
) / "client-contract/src/dfo_client_contract"
REGISTRY_PATH = REPO_ROOT / "registries" / "codes.json"
V2_OPENAPI_PATH = REPO_ROOT.parent / "src" / "dfo_apis" / "v2" / "openapi.json"
_ACTION_CHANNELS = {"problem_details", "no_data_reason", "answer_refusal"}
# The registry endpoints whose replies a client reads: `/v2` and `/v` (`v2`), and the
# platform's own refusals and code lookup.
_CLIENT_ENDPOINTS = {"v2", "platform.any", "platform.codes"}
_ANSWER_ONLY_ACTIONS = {"choose", "ask_data_question"}


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    keys = [key for key, _ in pairs]
    duplicates = sorted({key for key in keys if keys.count(key) > 1})
    if duplicates:
        raise ValueError(f"duplicate keys {duplicates}")
    return dict(pairs)


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_reject_duplicate_keys)


def _where(error: jsonschema.ValidationError) -> str:
    return "/".join(str(part) for part in error.absolute_path) or "<root>"


# --- remembered schema findings ----------------------------------------------
#
# What a schema finds in a document depends only on the schema, the schemas
# its `$ref`s reach, and the document. This module keeps each list of
# findings under a digest of those inputs for the life of the process, so a
# second `validate()` checks again only the documents and schemas that
# changed. The tests run `validate()` hundreds of times over a contract with
# one file edited, and each run would otherwise spend about 3 s in
# jsonschema. A run from the command line validates once and pays about
# 0.1 s for the digests. The maps grow with every distinct input a process
# meets, which for the tests is one entry per edited file.


def _digest(value: Any) -> str:
    """A digest of `value`'s `repr`. For values read from JSON, `repr` keeps
    key order and tells `1`, `1.0`, `True` and `"1"` apart, so two values
    with one digest have the same structure, types and order, and a schema
    reports the same errors on both, in the same order."""
    return hashlib.sha256(repr(value).encode()).hexdigest()


# The validators built for each set of contract schemas, by the digest of the
# set. Each one stays referenced from this map, so no other object can take
# its `id()`, and `_VALIDATOR_KEYS` maps that `id()` to its set and name.
_CONTRACT_VALIDATORS: dict[str, dict[str, jsonschema.Draft202012Validator]] = {}
_VALIDATOR_KEYS: dict[int, str] = {}
# `_schema_problems` findings by validator key and document digest.
_SCHEMA_FINDINGS: dict[tuple[str, str], tuple[str, ...]] = {}

_CONTRACT_SCHEMAS = (
    "actions.schema.json",
    "client-codes.schema.json",
    "proxy-codes.schema.json",
    "route-tombstones.schema.json",
    "warning-codes.schema.json",
    "dataset-ref.schema.json",
    "stored-versions.schema.json",
    "saved-file.schema.json",
    "provenance.schema.json",
    "rules/rules.schema.json",
)


def _schema_findings(validator: jsonschema.Draft202012Validator, document: Any) -> tuple[str, ...]:
    return tuple(
        f"{_where(error)}: {error.message}"
        for error in sorted(validator.iter_errors(document), key=lambda e: list(e.absolute_path))
    )


def _schema_problems(
    label: str, validator: jsonschema.Draft202012Validator, document: Any
) -> list[str]:
    """`validator`'s errors in `document`, sorted by where they occur. The
    findings of a validator `_contract_validators` remembers are kept; any
    other validator runs every time."""
    validator_key = _VALIDATOR_KEYS.get(id(validator))
    if validator_key is None:
        findings = _schema_findings(validator, document)
    else:
        key = (validator_key, _digest(document))
        findings = _SCHEMA_FINDINGS.get(key)
        if findings is None:
            findings = _SCHEMA_FINDINGS[key] = _schema_findings(validator, document)
    return [f"{label}: schema: {finding}" for finding in findings]


def _contract_validators() -> dict[str, jsonschema.Draft202012Validator]:
    """One validator per packaged schema, sharing a registry so the saved-file
    and provenance schemas' `$ref`s to `dataset-ref.schema.json` and
    `actions.schema.json` resolve by `$id`. A set of schemas met
    before gets the validators built for it then. A validator's schema is
    never changed once it is built, as jsonschema's registry already
    requires."""
    schemas = {name: _load(PACKAGE_DIR / name) for name in _CONTRACT_SCHEMAS}
    key = _digest(schemas)
    built = _CONTRACT_VALIDATORS.get(key)
    if built is None:
        built = _CONTRACT_VALIDATORS[key] = _build_validators(schemas)
        for name, validator in built.items():
            _VALIDATOR_KEYS[id(validator)] = f"{key}/{name}"
    return dict(built)


def _build_validators(
    schemas: dict[str, Any],
) -> dict[str, jsonschema.Draft202012Validator]:
    for schema in schemas.values():
        jsonschema.Draft202012Validator.check_schema(schema)
    registry = Registry().with_resources(
        (schema["$id"], Resource.from_contents(schema)) for schema in schemas.values()
    )
    return {
        name: jsonschema.Draft202012Validator(
            schema,
            registry=registry,
            format_checker=jsonschema.Draft202012Validator.FORMAT_CHECKER,
        )
        for name, schema in schemas.items()
    }


# --- actions ----------------------------------------------------------------


def _check_actions(document: dict[str, Any], registry: dict[str, Any]) -> list[str]:
    rows = document["codes"]
    codes = [row["code"] for row in rows]
    problems = [
        f"actions.json: code {code!r} is listed twice"
        for code in sorted({c for c in codes if codes.count(c) > 1})
    ]
    if codes != sorted(codes):
        problems.append("actions.json: codes are not sorted")

    entries = {entry["code"]: entry for entry in registry["entries"]}
    channels = {
        code: {mapping["channel"] for mapping in entry["mappings"]}
        for code, entry in entries.items()
    }
    expected = {
        code
        for code, entry in entries.items()
        if entry["lifecycle"] == "active"
        and entry["classification"] == "refusal"
        and channels[code] & _ACTION_CHANNELS
        and _CLIENT_ENDPOINTS & {mapping["endpoint"] for mapping in entry["mappings"]}
    }
    problems.extend(
        f"actions.json: active code {code!r} has no row" for code in sorted(expected - set(codes))
    )
    for row in rows:
        code = row["code"]
        entry = entries.get(code)
        if entry is None:
            problems.append(f"actions.json: {code!r} is not in the registry")
            continue
        if code not in expected:
            problems.append(
                f"actions.json: {code!r} is {entry['lifecycle']} "
                f"{entry['classification']} on {sorted(channels[code])}, outside "
                "the active refusals on problem_details, no_data_reason and answer_refusal that a "
                "/v2, /v or platform reply carries"
            )
            continue
        on_no_data = "no_data_reason" in channels[code]
        if on_no_data != ("gap_kind" in row):
            problems.append(
                f"actions.json: {code!r} must carry gap_kind exactly when it maps to no_data_reason"
            )
        if (row["action"] == "choose") != (row.get("gap_kind") == "choice"):
            problems.append(
                f"actions.json: {code!r} pairs action {row['action']!r} with "
                f"gap_kind {row.get('gap_kind')!r}; choose goes with choice only"
            )
        if "problem_details" in channels[code] and row["action"] in (_ANSWER_ONLY_ACTIONS):
            problems.append(
                f"actions.json: {code!r} reaches problem documents, which cannot "
                f"carry action {row['action']!r}"
            )
    return problems


# --- client codes -----------------------------------------------------------


def error_classes(client_codes_schema: Mapping[str, Any]) -> list[str]:
    """The classes of the errors a client raises, and of the two warnings a strict call raises."""
    return client_codes_schema["$defs"]["error_class"]["enum"]


def _check_client_codes(
    document: dict[str, Any],
    actions: dict[str, Any],
    registry: dict[str, Any],
    classes: Sequence[str],
    lookup_reasons: Sequence[str],
) -> list[str]:
    codes = [row["code"] for row in document["codes"]]
    problems = [
        f"client-codes.json: code {code!r} is listed twice"
        for code in sorted({c for c in codes if codes.count(c) > 1})
    ]
    if codes != sorted(codes):
        problems.append("client-codes.json: codes are not sorted")
    problems.extend(
        _shared_with_another_meaning(
            "client-codes.json", document["codes"], _client_meaning, registry, actions
        )
    )
    # A warning raised under strict carries the server's code.
    known = {*classes, BY_STATUS} - set(WARNING_CLASSES)
    problems.extend(
        f"client-codes.json: {row['code']!r} raises {row['class']!r}, a class no client code raises"
        for row in document["codes"]
        if row["class"] not in known
    )
    by_status = [row["code"] for row in document["codes"] if row["class"] == BY_STATUS]
    if by_status != [REFUSAL_WITHOUT_CODE]:
        problems.append(
            f"client-codes.json: {by_status} take the class {BY_STATUS}, where "
            f"{REFUSAL_WITHOUT_CODE!r} alone does"
        )
    problems.extend(
        f"client-codes.json: {row['code']!r} takes its retryable flag "
        f"{BY_STATUS} exactly when it takes its class {BY_STATUS}"
        for row in document["codes"]
        if (row["retryable"] == BY_STATUS) != (row["class"] == BY_STATUS)
    )
    classes_by_code = {row["code"]: row["class"] for row in document["codes"]}
    for reason in lookup_reasons:
        found = classes_by_code.get(reason)
        if found is None:
            problems.append(
                f"client-codes.json: no row for {reason!r}, an error the key-lookup rule raises"
            )
        elif found != KEY_LOOKUP_CLASS:
            problems.append(
                f"client-codes.json: {reason!r}, an error the key-lookup rule "
                f"raises, takes {found!r}, not {KEY_LOOKUP_CLASS!r}"
            )
    return problems


def _sorted_once(label: str, codes: Sequence[str]) -> list[str]:
    problems = [
        f"{label}: code {code!r} is listed twice"
        for code in sorted({c for c in codes if codes.count(c) > 1})
    ]
    if list(codes) != sorted(codes):
        problems.append(f"{label}: codes are not sorted")
    return problems


def meaning_differs(
    code: str,
    *,
    status: int | None,
    retryable: bool,
    error: str,
    registry: Mapping[str, Any],
    actions: Mapping[str, Any],
) -> str | None:
    """Why a client table's `code` means something else than the registry's entry of the same
    spelling, or `None` when a client meeting it raises one class from either side.

    The meaning is the same when the entry is an active refusal, every problem document it
    reaches carries `status` (when the table row has one), the statuses' retryable value is
    `retryable`, and its `actions.json` row, when it has one, gives the class `error`. An
    entry carried only in MCP tool results reaches no problem document, so only its kind is
    compared.
    """
    entry = next((e for e in registry["entries"] if e["code"] == code), None)
    if entry is None:
        return None
    if entry["lifecycle"] != "active" or entry["classification"] != "refusal":
        return f"the registry has it as a {entry['lifecycle']} {entry['classification']}"
    statuses = {
        mapping["http_status"]
        for mapping in entry["mappings"]
        if mapping["channel"] == "problem_details"
    }
    if status is not None and statuses - {status}:
        return f"the registry answers it with {sorted(statuses)}, the table with {status}"
    if statuses and {s in RETRYABLE_STATUSES for s in statuses} != {retryable}:
        return f"the registry's statuses {sorted(statuses)} are not retryable {retryable}"
    row = next((r for r in actions["codes"] if r["code"] == code), None)
    if row is not None and ACTION_CLASSES[row["action"]] != error:
        return f"its action {row['action']!r} raises {ACTION_CLASSES[row['action']]}, not {error}"
    return None


def _shared_with_another_meaning(
    label: str,
    rows: Sequence[Mapping[str, Any]],
    meaning: Callable[[Mapping[str, Any]], tuple[int | None, bool, str]],
    registry: Mapping[str, Any],
    actions: Mapping[str, Any],
) -> list[str]:
    """A problem for each of `rows` whose code is a registry code with another meaning
    (`meaning_differs`). `meaning` gives a row's status, retryable value and class."""
    problems = []
    for row in rows:
        status, retryable, error = meaning(row)
        why = meaning_differs(
            row["code"],
            status=status,
            retryable=retryable,
            error=error,
            registry=registry,
            actions=actions,
        )
        if why is not None:
            problems.append(
                f"{label}: {row['code']!r} is also a code in registries/codes.json and "
                f"actions.json with another meaning: {why}"
            )
    return problems


def _proxy_meaning(row: Mapping[str, Any]) -> tuple[int | None, bool, str]:
    status = row["status"]
    fallback = "ServerError" if status >= 500 else "InvalidRequestError"
    error = row.get("class", STATUS_CLASSES.get(status, fallback))
    return status, row["code"] not in PROXY_NOT_RETRYABLE, error


def _unraised_proxy_classes(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """A problem for each proxy row naming a `class` that no `actions.json` action raises."""
    raised = set(ACTION_CLASSES.values())
    return [
        f"proxy-codes.json: {row['code']!r} names the class {row['class']!r}, which no action raises"
        for row in rows
        if "class" in row and row["class"] not in raised
    ]


def _client_meaning(row: Mapping[str, Any]) -> tuple[int | None, bool, str]:
    return None, row["retryable"] is True, row["class"]


def _check_other_codes(
    label: str, codes: Sequence[str], taken: Mapping[str, set[str]]
) -> list[str]:
    """A code table's codes are sorted, listed once, and none is a code in
    `taken`, the code sets the table may not share."""
    problems = _sorted_once(label, codes)
    for source, others in taken.items():
        problems.extend(
            f"{label}: {code!r} is also a code in {source}" for code in sorted(set(codes) & others)
        )
    return problems


def _check_warning_codes(
    document: dict[str, Any],
    taken: Mapping[str, set[str]],
    rules_schema: Mapping[str, Any],
) -> list[str]:
    """As `_check_other_codes`, and the codes are those a client's rules
    issue: `ref_digest_changed`, `name_deprecated`, each header warning, one `key_<reason>`
    warning per key-format reason, and each warning the series-left-out
    rule issues."""
    codes = [row["code"] for row in document["codes"]]
    problems = _check_other_codes("warning-codes.json", codes, taken)
    wanted = {
        REF_DIGEST_CHANGED,
        NAME_DEPRECATED,
        ROUTE_DEPRECATED,
        SERVER_WARNING,
        *(f"key_{r}" for r in key_format_reasons(rules_schema)),
        *series_left_out_warnings(rules_schema),
    }
    problems.extend(
        f"warning-codes.json: no row for {code!r}, a warning a client issues"
        for code in sorted(wanted - set(codes))
    )
    problems.extend(
        f"warning-codes.json: {code!r} is a warning no rule issues"
        for code in sorted(set(codes) - wanted)
    )
    return problems


def key_format_reasons(rules_schema: Mapping[str, Any]) -> list[str]:
    """The reasons the key-format rule warns with."""
    vectors = rules_schema["$defs"]["key_format"]["properties"]["vectors"]
    return vectors["items"]["properties"]["reason"]["enum"]


def series_left_out_warnings(rules_schema: Mapping[str, Any]) -> set[str]:
    """The warnings the series-left-out rule issues, or raises under strict."""
    vectors = rules_schema["$defs"]["series_left_out"]["properties"]["vectors"]
    members = vectors["items"]["properties"]
    return {*members["warnings"]["items"]["enum"], *members["raises"]["enum"]}


# The class of every error the key-lookup rule raises.
KEY_LOOKUP_CLASS = "AuthenticationError"


def key_lookup_reasons(rules_schema: Mapping[str, Any]) -> list[str]:
    """The reasons the key-lookup rule raises an error with."""
    vectors = rules_schema["$defs"]["key_lookup"]["properties"]["vectors"]
    error = vectors["items"]["properties"]["error"]
    return error["properties"]["reason"]["enum"]


# --- route tombstones -------------------------------------------------------


class _Routes:
    """An OpenAPI document's routes, matched against concrete paths."""

    def __init__(self, openapi: dict[str, Any]) -> None:
        self.openapi = openapi
        self._templates = [(t, t.split("/")) for t in openapi["paths"]]

    def template(self, path: str) -> str | None:
        """The route template matching `path`, preferring a literal segment
        over a parameter, as the server's router does."""
        segments = path.split("/")
        matches = [
            template
            for template, parts in self._templates
            if len(parts) == len(segments)
            and all(
                part == segment or (part.startswith("{") and bool(segment))
                for part, segment in zip(parts, segments, strict=True)
            )
        ]
        return min(matches, key=lambda t: t.count("{"), default=None)

    def operation(self, method: str, path: str) -> dict[str, Any] | None:
        """The operation `method` serves on the route `path` matches, or None."""
        template = self.template(path)
        return None if template is None else self.openapi["paths"][template].get(method.lower())


# A proxy code whose problem document is `retryable: false`, because the same
# call refused again gets the same answer. Every other proxy code is retryable.
PROXY_NOT_RETRYABLE = frozenset({"invalid_api_key", "origin_not_allowed", "route_removed"})


_ROUTE_PARAMETER = re.compile(r"\{([a-z][a-z0-9]*)(\+)?\}")
_ROUTE_LITERAL = re.compile(r"[A-Za-z0-9_-]+")
_ROUTE_GROUPS = {
    "datasets": "datasets",
    "graph": "graph",
    "components": "presentation",
    "share-writes": "presentation",
    "share-slots": "presentation",
    "search": "search",
}


def _route_parts(path: str, patterns: Mapping[str, str]) -> tuple[str, ...] | None:
    parts = tuple(path.split("/")[1:])
    parameters: set[str] = set()
    for part in parts:
        if _ROUTE_LITERAL.fullmatch(part):
            continue
        match = _ROUTE_PARAMETER.fullmatch(part)
        if match is None:
            return None
        name, greedy = match.groups()
        if name not in patterns or name in parameters or (greedy and name != "ref"):
            return None
        parameters.add(name)
    return parts


def _route_segment_accepts(pattern: str, segment: str, patterns: Mapping[str, str]) -> bool:
    parameter = _ROUTE_PARAMETER.fullmatch(pattern)
    if parameter is None:
        return pattern == segment
    return segment not in {".", ".."} and re.fullmatch(patterns[parameter[1]], segment) is not None


def _route_at_depth(parts: tuple[str, ...], depth: int) -> tuple[str, ...] | None:
    if depth < len(parts):
        return None
    if "{ref+}" not in parts:
        return parts if len(parts) == depth else None
    at = parts.index("{ref+}")
    return (*parts[:at], *("{ref}",) * (depth - len(parts) + 1), *parts[at + 1 :])


def _route_overlap(
    left: tuple[str, ...],
    right: tuple[str, ...],
    excluding: Collection[str],
    patterns: Mapping[str, str],
) -> str | None:
    # Each pattern has at most one variable-width segment. After the fixed prefixes
    # and suffixes fit without overlap, growing a shared width cannot create a new case.
    for depth in range(max(len(left), len(right)), len(left) + len(right) + 1):
        a = _route_at_depth(left, depth)
        b = _route_at_depth(right, depth)
        if a is None or b is None:
            continue
        witness: list[str] = []
        for i, (part, other) in enumerate(zip(a, b, strict=True)):
            excluded = excluding if i == depth - 1 else ()
            candidates = [part, other]
            for seed in range(len(excluded) + 1):
                candidates.extend(
                    (
                        f"node{seed}",
                        str(seed),
                        f"spec_{seed:032x}",
                        f"ops_{seed:032x}",
                        f"cv_{seed:032x}",
                        f"ocv_{seed:032x}",
                        f"{seed:064x}",
                    )
                )
            common = next(
                (
                    candidate
                    for candidate in candidates
                    if candidate not in excluded
                    and _route_segment_accepts(part, candidate, patterns)
                    and _route_segment_accepts(other, candidate, patterns)
                ),
                None,
            )
            if common is None:
                break
            witness.append(common)
        else:
            return "/" + "/".join(witness)
    return None


def _route_next_problem(
    request: dict[str, str], captures: set[str], v2: _Routes | None
) -> str | None:
    href = request["href"]
    names = set(re.findall(r"\{([a-z0-9]+)\}", href))
    if names - captures:
        return f"next uses a parameter absent from the legacy path: {sorted(names - captures)}"
    target = re.sub(r"\{[a-z0-9]+\}", "node", href)
    parsed = urlsplit(target)
    if (
        parsed.scheme
        or parsed.netloc
        or re.search(r"[\s\\#%{}]", target)
        or parsed.path.split("/")[1:2] != ["v2"]
        or any(part in {"", ".", ".."} for part in parsed.path.split("/")[2:])
    ):
        return "next must name a local /v2 request"
    if v2 is not None and v2.operation(request["method"], parsed.path) is None:
        return f"next {request['method']} {href} matches no v2 operation"
    return None


@lru_cache(maxsize=4)
def _v2_recovery_routes(contents: bytes) -> _Routes:
    return _Routes(json.loads(contents, object_pairs_hook=_reject_duplicate_keys))


def _check_route_tombstones(document: dict[str, Any], schema: Mapping[str, Any]) -> list[str]:
    """Check the website's pattern overlaps and the available recovery operations."""
    patterns = schema["x-segment-patterns"]
    v2 = _v2_recovery_routes(V2_OPENAPI_PATH.read_bytes()) if IN_APIS else None
    if v2 is None:
        print(
            "route-tombstones.json: the v2 document is not in this checkout, so no next request "
            "is checked against a v2 operation",
            file=sys.stderr,
        )
    problems: list[str] = []
    prior: list[tuple[dict[str, Any], tuple[str, ...]]] = []
    for row in document["routes"]:
        path = row["path"]
        label = f"route-tombstones.json: {path}"
        parts = _route_parts(path, patterns)
        if parts is None or parts[:2] != ("api", _ROUTE_GROUPS[row["group"]]):
            problems.append(f"{label}: malformed route pattern for its group")
            continue
        captures = {match[1] for part in parts if (match := _ROUTE_PARAMETER.fullmatch(part))}
        problems.extend(
            f"{label}: {fault}"
            for request in row["next"]
            if (fault := _route_next_problem(request, captures, v2))
        )
        for earlier, before in prior:
            methods = sorted(set(earlier["methods"]) & set(row["methods"]))
            if methods and (
                witness := _route_overlap(
                    parts,
                    before,
                    set(row.get("except_last", ())) | set(earlier.get("except_last", ())),
                    patterns,
                )
            ):
                problems.append(
                    f"{label}: overlaps {earlier['path']} on {', '.join(methods)} {witness}"
                )
        prior.append((row, parts))
    return problems


# --- error classes ----------------------------------------------------------

# The class each action in actions.json maps to, as the contract README states.
ACTION_CLASSES = {
    "fix_request": "InvalidRequestError",
    "check_id": "NotFoundError",
    "choose": "IncompleteAnswerError",
    "ask_data_question": "IncompleteAnswerError",
    "take_newest_version": "VersionUnavailableError",
    "log_in": "AuthenticationError",
    "request_scope": "PermissionDeniedError",
    "stop": "PermissionDeniedError",
    "wait": "RateLimitError",
    "wait_for_reset": "QuotaExceededError",
    "report": "ServerError",
    "upgrade": "ContractError",
    "extend_deadline": "DfoTimeoutError",
}
# The class of a refusal whose code has no row, by HTTP status. Any other 5xx
# is a ServerError and any other 4xx an InvalidRequestError.
STATUS_CLASSES = {
    400: "InvalidRequestError",
    401: "AuthenticationError",
    403: "PermissionDeniedError",
    404: "NotFoundError",
    408: "DfoTimeoutError",
    410: "NotFoundError",
    422: "InvalidRequestError",
    429: "RateLimitError",
}
# The statuses a refusal is retried on when its body does not say.
RETRYABLE_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
# The warning a client issues when a ref's file digest has changed.
REF_DIGEST_CHANGED = "ref_digest_changed"
# The warning a client issues when a caller uses one of its deprecated names.
NAME_DEPRECATED = "name_deprecated"
# The warnings a client issues for a response header.
ROUTE_DEPRECATED = "route_deprecated"
SERVER_WARNING = "server_warning"


# The class of a client code that takes the class its refusal's HTTP status
# maps to, and the client code of a refusal whose body carries no code.
BY_STATUS = "by_status"
REFUSAL_WITHOUT_CODE = "refusal_without_code"


# The warnings a client raises as errors under strict, which carry the
# server's code.
WARNING_CLASSES = ("SearchWarning", "DataWarning")


# --- reading members ---------------------------------------------------------
#
# A member that holds a JSON type other than the one its rule reads, reads as
# absent. So does every
# member of a holder that is not an object. Each read of such a member goes
# through one of these.


def read_object(holder: Any, name: str) -> dict[str, Any] | None:
    """`holder`'s member `name` when it is an object, else None."""
    value = holder.get(name) if isinstance(holder, dict) else None
    return value if isinstance(value, dict) else None


def read_list(holder: Any, name: str) -> list[Any] | None:
    """`holder`'s member `name` when it is a list, else None."""
    value = holder.get(name) if isinstance(holder, dict) else None
    return value if isinstance(value, list) else None


def read_objects(holder: Any, name: str) -> list[dict[str, Any]]:
    """The object items of `holder`'s list member `name`: an absent list, or
    one of another type, holds none, and an item of another type reads as
    absent."""
    return [item for item in read_list(holder, name) or [] if isinstance(item, dict)]


def read_string(holder: Any, name: str) -> str | None:
    """`holder`'s member `name` when it is a string, else None."""
    value = holder.get(name) if isinstance(holder, dict) else None
    return value if isinstance(value, str) else None


# --- party totals and renderings ----------------------------------------------


def _kept_series_order(item: Any) -> tuple[tuple[str, int, str], ...] | None:
    """The order of a `kept_in` item, or None when the item is malformed: an
    object of exactly a `series` object whose values are each a string, null
    or an object, and `time_periods`, a non-empty list of non-empty strings
    sorted by code point, each once. Items order by their series cells in
    column-name order, each null first, then a string by code point, then an
    object by the code points of its JCS text."""
    if not isinstance(item, dict) or set(item) != {"series", "time_periods"}:
        return None
    series, periods = item["series"], item["time_periods"]
    if (
        not isinstance(series, dict)
        or not isinstance(periods, list)
        or not periods
        or not all(isinstance(period, str) and period for period in periods)
        or any(a >= b for a, b in pairwise(periods))
    ):
        return None
    order: list[tuple[str, int, str]] = []
    for name in sorted(series):
        match series[name]:
            case None:
                order.append((name, 0, ""))
            case str() as text:
                order.append((name, 1, text))
            case dict() as unit:
                order.append((name, 2, jcs_text(unit)))
            case _:
                return None
    return tuple(order)


def _kept_in(value: Any) -> bool:
    """Whether a party-totals entry's `kept_in` reads: a non-empty list of
    well-formed items (`_kept_series_order`), in that order, no two with the
    same series."""
    if not isinstance(value, list) or not value:
        return False
    previous = None
    for item in value:
        order = _kept_series_order(item)
        if order is None or (previous is not None and order <= previous):
            return False
        previous = order
    return True


def _party_totals_entry_reads(item: Any) -> bool:
    """Whether a served party-totals entry reads: an object with a non-empty
    string `role`, a list of non-empty string `entities`, a `provenance`
    absent, a string or null, and a `kept_in` absent or as `_kept_in` reads
    it."""
    if not isinstance(item, dict):
        return False
    role, entities = item.get("role"), item.get("entities")
    return (
        isinstance(role, str)
        and bool(role)
        and isinstance(entities, list)
        and all(isinstance(entity, str) and entity for entity in entities)
        and isinstance(item.get("provenance"), str | None)
        and ("kept_in" not in item or _kept_in(item["kept_in"]))
    )


# The rendering member a served rendering and a ref carry as true for the cut
# that leaves out the group totals of the identity's open party roles, and the
# request member a fetch posts as false for that cut unless the caller keeps
# party totals. A ref may carry either, and a plain rendering carries neither.
WITHOUT_PARTY_TOTALS = "without_party_totals"
PARTY_TOTALS = "party_totals"
# The column a client presents last, the column a stacked dataset puts
# first, the measure no row sorts by, and the sort key that comes last.
STAT_VAR = "stat_var"
PART = "part"
VALUE = "value"
TIME_PERIOD = "time_period"


def party_totals_cut(rendering: Mapping[str, Any]) -> bool | None:
    """Whether `rendering`, posted options or a ref's or a served rendering,
    leaves out party totals. `party_totals: false` or `without_party_totals:
    true` says so, alone or together, and neither key says it keeps them.
    None when a present key holds any other value, `party_totals: true` and
    `without_party_totals: false` included, alone or beside the other key."""
    cut = {PARTY_TOTALS: False, WITHOUT_PARTY_TOTALS: True}
    present = [key for key in cut if key in rendering]
    if any(rendering[key] is not cut[key] for key in present):
        return None
    return bool(present)


def served_rendering(options: Any) -> Any:
    """A ref's rendering in the spelling a ref compares on: its members, with
    the cut, from either key, as `without_party_totals: true`. Anything that is
    not an object, and options `party_totals_cut` finds invalid, stay as they
    stand."""
    if not isinstance(options, dict):
        return options
    cut = party_totals_cut(options)
    if cut is None:
        return options
    rendering = {k: v for k, v in options.items() if k not in (PARTY_TOTALS, WITHOUT_PARTY_TOTALS)}
    if cut:
        rendering[WITHOUT_PARTY_TOTALS] = True
    return rendering


@dataclass(frozen=True, slots=True)
class ServedTable:
    """A served table as the reading-order rule reads it: its columns in the
    order the server wrote them, its row count, and the value of each column
    that holds one value in every row. A column `same` leaves out varies.
    `nested` names the columns holding lists or structs, which no row is
    sorted by."""

    columns: tuple[str, ...]
    rows: int
    same: Mapping[str, Any]
    nested: frozenset[str] = frozenset()


def same_value(left: Any, right: Any) -> bool:
    """Whether two cells hold the same value, as the reading-order rule
    judges it: numbers by value, so 1 and 1.0 are the same, booleans apart
    from numbers, NaN the same as NaN, null the same as null, lists item by
    item in order, and structs field by field in any order."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, float) and isinstance(right, float):
        return left == right or (math.isnan(left) and math.isnan(right))
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(same_value, left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            same_value(value, right[key]) for key, value in left.items()
        )
    return left == right


def _one_value(values: Sequence[Any]) -> bool:
    """Whether `values` hold one value as `same_value` judges it."""
    return all(same_value(value, values[0]) for value in values[1:])


def table_from_rows(columns: Sequence[str], rows: Sequence[Sequence[Any]]) -> ServedTable:
    """The `ServedTable` of a table given as rows, as a vector gives one."""
    same = {
        name: rows[0][index]
        for index, name in enumerate(columns)
        if rows and _one_value([row[index] for row in rows])
    }
    nested = frozenset(
        name
        for index, name in enumerate(columns)
        if any(isinstance(row[index], list | dict) for row in rows)
    )
    return ServedTable(tuple(columns), len(rows), same, nested)


def filled_slots(columns: Collection[str], reading: Sequence[Sequence[str]]) -> list[str]:
    """The reading slots `columns` fill, in slot order: each slot's first name
    the columns hold."""
    return [
        name
        for names in reading
        if (name := next((n for n in names if n in columns), None)) is not None
    ]


def _varies(name: str, tables: Sequence[ServedTable]) -> bool:
    """Whether column `name` holds more than one value over the rows of
    `tables` stacked, a table without the column holding null in it."""
    values = []
    for table in tables:
        if not table.rows:
            continue
        if name in table.columns and name not in table.same:
            return True
        values.append(table.same.get(name))
    return not _one_value(values)


@dataclass(frozen=True, slots=True)
class ColumnGroups:
    """A dataset's columns in the reading-order rule's groups: `part` when
    there are several members, the filled reading slots in slot order, the
    other columns whose values differ between the stacked rows and those
    that hold one value in every row, each in served order, and `stat_var`
    with whether it varies."""

    part: tuple[str, ...]
    first: tuple[str, ...]
    varying: tuple[str, ...]
    same: tuple[str, ...]
    last: tuple[str, ...]
    last_varies: bool
    nested: frozenset[str] = frozenset()

    @property
    def columns(self) -> list[str]:
        return [*self.part, *self.first, *self.varying, *self.same, *self.last]

    @property
    def sort_keys(self) -> list[str]:
        """The columns a client sorts each member's rows by: the filled
        reading slots in slot order without `value`, a measure, and without
        the time period, then the varying columns in presented order,
        `stat_var` among them when it varies, then the time period, so each
        series' years read together. A column of lists or structs is no
        key."""
        keys = [c for c in self.first if c not in (VALUE, TIME_PERIOD)]
        keys += [*self.varying, *(self.last if self.last_varies else ())]
        keys += [TIME_PERIOD] * (TIME_PERIOD in self.first)
        return [key for key in keys if key not in self.nested]


def column_groups(tables: Sequence[ServedTable], reading: Sequence[Sequence[str]]) -> ColumnGroups:
    """The reading-order rule's column groups for a dataset whose members
    serve `tables`. The served order gathers the members' columns in member
    order, each once."""
    gathered = list(dict.fromkeys(c for table in tables for c in table.columns))
    first = filled_slots(gathered, reading)
    rest = [c for c in gathered if c not in first and c != STAT_VAR]
    varying = [c for c in rest if _varies(c, tables)]
    return ColumnGroups(
        part=(PART,) if len(tables) > 1 else (),
        first=tuple(first),
        varying=tuple(varying),
        same=tuple(c for c in rest if c not in varying),
        last=(STAT_VAR,) if STAT_VAR in gathered else (),
        last_varies=STAT_VAR in gathered and _varies(STAT_VAR, tables),
        nested=frozenset().union(*(table.nested for table in tables)),
    )


def presented_rows(
    members: Sequence[tuple[str | None, Sequence[str], Sequence[Sequence[Any]]]],
    reading: Sequence[Sequence[str]],
) -> tuple[list[str], list[list[Any]]]:
    """The columns and rows a client presents for members given as their
    `part` value, served columns and served rows. Each member's rows are
    sorted by `ColumnGroups.sort_keys`, ascending with nulls last and ties in served
    order, and the members follow in member order. A row of a stacked
    dataset holds null in a column its member lacks."""
    tables = [table_from_rows(columns, rows) for _, columns, rows in members]
    groups = column_groups(tables, reading)
    columns, keys = groups.columns, groups.sort_keys
    presented = []
    for part, served, rows in members:
        at = {name: index for index, name in enumerate(served)}
        cells = [{**{name: row[index] for name, index in at.items()}, PART: part} for row in rows]
        ordered = sorted(
            cells,
            key=lambda cell: [(cell.get(key) is None, cell.get(key)) for key in keys],
        )
        presented.extend([cell.get(name) for name in columns] for cell in ordered)
    return columns, presented


def load_reading_columns(package_dir: Path) -> list[list[str]] | None:
    """The reading slots `rules/reading-order.json` lists, or None when the
    file does not hold them, which the validator reports."""
    try:
        reading = _load(package_dir / "rules" / "reading-order.json")["reading_columns"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if isinstance(reading, list) and all(
        isinstance(names, list) and all(isinstance(n, str) for n in names) for names in reading
    ):
        return reading
    return None


def load_selector_keys(package_dir: Path) -> list[str] | None:
    """The query keys `rules/file-selector.json` lists, or None when the file
    does not hold them, which the validator reports."""
    try:
        keys = _load(package_dir / "rules" / "file-selector.json")["query_keys"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if isinstance(keys, list) and keys and all(isinstance(k, str) for k in keys):
        return keys
    return None


def selector_query(rendering: Mapping[str, Any], keys: Sequence[str]) -> str:
    """The file selector's query for `rendering`, as the file-selector rule
    builds it: each of `keys` the rendering holds, in that order."""
    return "&".join(f"{key}={_query_value(rendering[key])}" for key in keys if key in rendering)


def _query_value(value: Any) -> str:
    """A query value, a boolean written `true` or `false`."""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


# --- refs -------------------------------------------------------------------


def _ref_rule(ref: dict[str, Any]) -> str | None:
    """The first ref rule `ref` breaks, or None."""
    seen: set[str] = set()
    for member in ref["members"]:
        if _version_member(member):
            spec_id = member["dataset"]
        else:
            spec = member["spec"]
            if "definition" in spec and spec["definition"]["spec_id"] != spec["spec_id"]:
                return "definition_spec_id_mismatch"
            spec_id = spec["spec_id"]
        if spec_id in seen:
            return "repeated_spec_id"
        seen.add(spec_id)
    return None


def _version_member(member: Any) -> bool:
    """Whether a ref member is a version member, a /v2 dataset version named by
    its `dataset` and `version` ids alone."""
    return isinstance(member, dict) and "dataset" in member


def _derived(member: Any) -> bool:
    """Whether a ref member is a derived member, which names its roots."""
    return isinstance(member, dict) and "roots" in member


def _check_refs(validator: jsonschema.Draft202012Validator) -> list[str]:
    paths = sorted((PACKAGE_DIR / "refs").glob("*.json"))
    problems = [] if paths else ["refs: no ref examples found"]
    verdicts: set[str] = set()
    for path in paths:
        label = f"refs/{path.name}"
        record = _load(path)
        if not isinstance(record, dict) or record.get("name") != path.stem:
            problems.append(f"{label}: name does not match the file name")
            continue
        error = record.get("error")
        if ("expect" in record) == isinstance(error, dict):
            problems.append(f"{label}: carries neither or both of expect and error")
            continue
        valid = validator.is_valid(record.get("ref"))
        by = error.get("by") if isinstance(error, dict) else None
        verdicts.add(by or "accept")
        if by == "schema":
            if valid:
                problems.append(f"{label}: the schema accepts a ref it should reject")
            continue
        if not valid:
            first = next(validator.iter_errors(record.get("ref")))
            problems.append(f"{label}: ref fails the schema at {_where(first)}")
            continue
        broken = _ref_rule(record["ref"])
        wanted = error.get("reason") if by == "rule" else None
        if broken != wanted:
            problems.append(f"{label}: breaks rule {broken!r}, expected {wanted!r}")
    problems.extend(
        f"refs: no {verdict} example"
        for verdict in ("accept", "schema", "rule")
        if paths and verdict not in verdicts
    )
    return problems


# --- saved files ------------------------------------------------------------

JSON_MEDIA = "application/json"


def _no_constant(name: str) -> Any:
    raise ValueError(f"{name} is not JSON")


def _decoded_metadata(
    validator: jsonschema.Draft202012Validator, metadata: Mapping[str, Any]
) -> tuple[dict[str, Any], list[str]]:
    """Each key of a saved file's metadata the schema gives as JSON text,
    decoded, and where a value breaks its key's `contentSchema`. JSON
    Schema treats `contentSchema` as an annotation, so the check applies it.
    JSON text that does not decode, NaN and Infinity included, breaks it."""
    schema = validator.schema
    decoded: dict[str, Any] = {}
    problems = []
    for key, entry in schema["properties"].items():
        text = metadata.get(key)
        if entry.get("contentMediaType") != JSON_MEDIA or not isinstance(text, str):
            continue
        try:
            value = json.loads(text, parse_constant=_no_constant)
        except ValueError:
            problems.append(f"{key}: not JSON")
            continue
        content = validator.evolve(
            schema={"$ref": f"{schema['$id']}#/properties/{key}/contentSchema"}
        )
        problems.extend(
            f"{key}: {_where(error)}: {error.message}" for error in content.iter_errors(value)
        )
        decoded[key] = value
    return decoded, problems


def _calendar_dates_exist(decoded: Mapping[str, Any]) -> bool:
    """Whether a saved file's `dfo.fetched_at` and every `held_until`, in
    `dfo.dataset` and in `dfo.retention`, which the schema checks by pattern,
    name a time and a date that exist."""
    held = [decoded["dfo.dataset"].get("held_until")] + [
        entry["held_until"] for entry in decoded.get("dfo.retention", [])
    ]
    try:
        if (fetched := decoded.get("dfo.fetched_at")) is not None:
            datetime.fromisoformat(fetched)
        for day in held:
            if day is not None:
                date.fromisoformat(day)
    except ValueError:
        return False
    return True


def _retention_agrees(
    pinned: bool, held_until: str | None, members: Sequence[Mapping[str, Any]]
) -> bool:
    """Whether a dataset's `pinned` and `held_until` are what its members'
    retention, each `{pinned, held_until}`, gives: `pinned` true exactly when
    there are members and every member's is, and `held_until` null when every
    member is pinned and otherwise the earliest `held_until` of the members not
    pinned, or null when none has one. A member whose `pinned` is null counts
    as not pinned, and a dataset with no member is not pinned and has no
    `held_until`, so a reader takes what the record states."""
    if members and all(member["pinned"] is True for member in members):
        return pinned is True and held_until is None
    days = [
        member["held_until"]
        for member in members
        if member["pinned"] is not True and member["held_until"] is not None
    ]
    return pinned is False and held_until == (min(days) if days else None)


def _saved_file_rule(version: str, decoded: Mapping[str, Any]) -> str | None:
    """The first rule a saved file that meets its schema breaks, or None:
    a `dfo.fetched_at` or `held_until` that is no real time or date, as both
    loaders read them; `dfo.ref`'s ref rules; `dfo.format_version` "3"
    when a `dfo.steps` item holds `per`, which only a derived member's recipe
    has and which names no role the item's `by` names, "2" or "3" when
    `dfo.ref` holds a derived member and none does, "4" when it holds /v2
    version members, whose `dfo.version_files` holds one entry each and which a
    file without them leaves without the key, and "1" when it is absent; one
    `dfo.version_parts` entry per version member when the key is present;
    one member citation and
    one row count per member of `dfo.ref`, none when it is absent; one
    `dfo.retention` entry per member when the key is present; the members'
    retention, as `dfo.retention` gives it or as a file without it reads
    (`_retention_before_key`), agreeing with `dfo.dataset`'s `pinned` and
    `held_until` (`_retention_agrees`); `dfo.dataset`'s `complete` true
    exactly when its `missing` is empty; and each
    `dfo.party_totals_left_out` entry reading as a served entry reads
    (`_party_totals_entry_reads`) and naming a dataset member of `dfo.ref` or
    a root of a derived member, in member order and then in the member's root
    order."""
    if not _calendar_dates_exist(decoded):
        return "format_invalid"
    ref = decoded.get("dfo.ref")
    if ref is not None and (broken := _ref_rule(ref)) is not None:
        return broken
    members = ref["members"] if ref is not None else []
    derived = any(map(_derived, members))
    versions = sum(map(_version_member, members))
    if len(decoded.get("dfo.version_files", [])) != versions:
        return "format_invalid"
    if "dfo.version_parts" in decoded and len(decoded["dfo.version_parts"]) != versions:
        return "format_invalid"
    steps = decoded.get("dfo.steps", [])
    partitioned = [step for step in steps if "per" in step]
    if partitioned and not derived:
        return "format_invalid"
    if any(set(step["per"]) & set(step["by"]) for step in partitioned):
        return "format_invalid"
    allowed = ("4",) if versions else ("3",) if partitioned else ("2", "3") if derived else ("1",)
    if version not in allowed:
        return "format_invalid"
    dataset = decoded["dfo.dataset"]
    if (len(dataset["member_citations"]), len(dataset["member_rows"])) != (
        len(members),
        len(members),
    ):
        return "format_invalid"
    retention = decoded.get("dfo.retention", _retention_before_key(dataset, members))
    if len(retention) != len(members) or not _retention_agrees(
        dataset["pinned"], dataset["held_until"], retention
    ):
        return "format_invalid"
    if dataset["complete"] == bool(dataset["missing"]):
        return "format_invalid"
    entries = decoded.get("dfo.party_totals_left_out", [])
    if not all(map(_party_totals_entry_reads, entries)):
        return "format_invalid"
    return None if _party_totals_in_order(members, entries) else "format_invalid"


def _retention_before_key(
    dataset: Mapping[str, Any], members: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """The members' retention a file without `dfo.retention` reads: each
    member pinned when `dfo.dataset`'s `pinned` is true, and otherwise with
    `pinned` null and `dfo.dataset`'s `held_until`."""
    entry = (
        {"pinned": True, "held_until": None}
        if dataset["pinned"]
        else {"pinned": None, "held_until": dataset["held_until"]}
    )
    return [entry] * len(members)


def _party_totals_in_order(
    members: Sequence[Mapping[str, Any]], entries: Sequence[Mapping[str, Any]]
) -> bool:
    """Whether each party-totals entry names a dataset member or a root of a
    derived member, in member order and then in the member's root order. A
    derived member's entries name its roots only, since its totals are what
    each root's read left out. A spec_id can name more than one of these, so
    each entry takes the first one at or after the one the entry before it
    took, which finds an order whenever one exists."""
    named = [
        spec_id
        for member in members
        for spec_id in (
            [root["spec_id"] for root in member["roots"]]
            if _derived(member)
            else [member["dataset"] if _version_member(member) else member["spec"]["spec_id"]]
        )
    ]
    position = 0
    for entry in entries:
        try:
            position = named.index(entry["spec_id"], position)
        except ValueError:
            return False
    return True


def _check_saved_files(validator: jsonschema.Draft202012Validator) -> list[str]:
    paths = sorted((PACKAGE_DIR / "saved-files").glob("*.json"))
    problems = [] if paths else ["saved-files: no saved-file examples found"]
    verdicts: set[str] = set()
    for path in paths:
        label = f"saved-files/{path.name}"
        record = _load(path)
        if not isinstance(record, dict) or record.get("name") != path.stem:
            problems.append(f"{label}: name does not match the file name")
            continue
        error = record.get("error")
        if ("expect" in record) == isinstance(error, dict):
            problems.append(f"{label}: carries neither or both of expect and error")
            continue
        metadata = record.get("metadata")
        found = _schema_problems(label, validator, metadata)
        decoded: dict[str, Any] = {}
        if isinstance(metadata, dict):
            decoded, content = _decoded_metadata(validator, metadata)
            found.extend(f"{label}: schema: {problem}" for problem in content)
        by = error.get("by") if isinstance(error, dict) else None
        verdicts.add(by or "accept")
        if by == "schema":
            if not found:
                problems.append(f"{label}: the schema accepts a saved file it should reject")
            continue
        if found:
            problems.extend(found)
            continue
        broken = _saved_file_rule(metadata["dfo.format_version"], decoded)
        wanted = error.get("reason") if by == "rule" else None
        if broken != wanted:
            problems.append(f"{label}: breaks rule {broken!r}, expected {wanted!r}")
    problems.extend(
        f"saved-files: no {verdict} example"
        for verdict in ("accept", "schema", "rule")
        if paths and verdict not in verdicts
    )
    return problems


# --- provenance -------------------------------------------------------------

# The keys of a provenance member that name its ref member.
_PROVENANCE_NAMED_KEYS = ("spec_id", "content_version", "digest", "parts", "sentence")


def _provenance_rule(provenance: Mapping[str, Any]) -> str | None:
    """The first rule a provenance record that meets its schema breaks, or
    None: a `fetched_at` or any `held_until` that is no real time or date;
    `ref`'s ref rules; one `members` entry per member of `ref`, none when it
    is null, each naming its ref member's `spec_id`, `content_version`,
    artifact digest, `parts` and `sentence`, a version member's `spec_id` being
    its `dataset`, its `content_version` its `version`, and
    its `digest`, `parts` and `sentence` the entry's own; the record's `pinned` and
    `held_until` agreeing with its members' (`_retention_agrees`); and
    `complete` true exactly when `missing` is empty. A key the format does not
    name is ignored, at the top level and in a member."""
    held = [provenance["held_until"]] + [entry["held_until"] for entry in provenance["members"]]
    try:
        if (fetched := provenance["fetched_at"]) is not None:
            datetime.fromisoformat(fetched)
        for day in held:
            if day is not None:
                date.fromisoformat(day)
    except ValueError:
        return "format_invalid"
    ref = provenance["ref"]
    if ref is not None and (broken := _ref_rule(ref)) is not None:
        return broken
    members = ref["members"] if ref is not None else []
    if len(members) != len(provenance["members"]):
        return "format_invalid"
    for member, entry in zip(members, provenance["members"], strict=True):
        if _version_member(member):
            # The ref names the dataset and version alone, so the entry holds the
            # member's digest, parts and sentence.
            named = {
                "spec_id": member["dataset"],
                "content_version": member["version"],
                "digest": entry["digest"],
                "parts": entry["parts"],
                "sentence": entry["sentence"],
            }
            if not re.fullmatch(r"sha256:[0-9a-f]{64}", str(entry["digest"])):
                return "format_invalid"
        else:
            named = {
                "spec_id": member["spec"]["spec_id"],
                "content_version": member["content_version"],
                "digest": member["artifact"]["digest"],
                "parts": member["parts"],
                "sentence": member["sentence"],
            }
        if {key: entry[key] for key in _PROVENANCE_NAMED_KEYS} != named:
            return "format_invalid"
    agrees = _retention_agrees(
        provenance["pinned"], provenance["held_until"], provenance["members"]
    )
    if not agrees or provenance["complete"] == bool(provenance["missing"]):
        return "format_invalid"
    return None


def _check_provenance(validator: jsonschema.Draft202012Validator) -> list[str]:
    paths = sorted((PACKAGE_DIR / "provenance").glob("*.json"))
    problems = [] if paths else ["provenance: no provenance examples found"]
    verdicts: set[str] = set()
    for path in paths:
        label = f"provenance/{path.name}"
        record = _load(path)
        if not isinstance(record, dict) or record.get("name") != path.stem:
            problems.append(f"{label}: name does not match the file name")
            continue
        error = record.get("error")
        if ("expect" in record) == isinstance(error, dict):
            problems.append(f"{label}: carries neither or both of expect and error")
            continue
        found = _schema_problems(label, validator, record.get("provenance"))
        by = error.get("by") if isinstance(error, dict) else None
        verdicts.add(by or "accept")
        if by == "schema":
            if not found:
                problems.append(f"{label}: the schema accepts a provenance it should reject")
            continue
        if found:
            problems.extend(found)
            continue
        broken = _provenance_rule(record["provenance"])
        wanted = error.get("reason") if by == "rule" else None
        if broken != wanted:
            problems.append(f"{label}: breaks rule {broken!r}, expected {wanted!r}")
    problems.extend(
        f"provenance: no {verdict} example"
        for verdict in ("accept", "schema", "rule")
        if paths and verdict not in verdicts
    )
    return problems


# --- derived identities -----------------------------------------------------

# What fixes what among a derived member's identities. Two members that agree
# on every field of a key agree on every field it determines: `ocv_` hashes
# the `ops_` id, the root versions and the execution identity, and names one
# output; `rpk_` hashes the normal form, the root versions and the execution
# identities, so one replay computes one op-spec, version and output; the
# normal form, the root versions and the execution identity give one `rpk_`;
# and one file holds one output in one format. `roots` holds each root's
# version with the rendering it was read with, since a root read summed
# under a groupby is another input.
DERIVED_IDENTITY_RULES: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (
        ("content_version",),
        ("spec_id", "roots", "execution_identity", "output_digest"),
    ),
    (
        ("replay_key",),
        (
            "normal_form_hash",
            "roots",
            "execution_identity",
            "spec_id",
            "content_version",
            "output_digest",
            "resolved_periods",
        ),
    ),
    (("normal_form_hash", "roots", "execution_identity"), ("replay_key",)),
    (("artifact_digest",), ("artifact_format", "output_digest")),
)


def derived_identities(member: Mapping[str, Any]) -> dict[str, str | None]:
    """The identities of a derived member that `DERIVED_IDENTITY_RULES` read,
    each as text, None where the member lacks it."""
    spec = read_object(member, "spec")
    recipe = read_object(spec, "recipe")
    artifact = read_object(member, "artifact")
    roots = [
        [
            read_string(root, "spec_id"),
            read_string(root, "content_version"),
            served_rendering(read_object(root, "rendering")),
        ]
        for root in read_objects(member, "roots")
    ]
    periods = member.get("resolved_periods")
    return {
        "spec_id": read_string(spec, "spec_id"),
        "normal_form_hash": read_string(recipe, "normal_form_hash"),
        "replay_key": read_string(recipe, "replay_key"),
        "content_version": read_string(member, "content_version"),
        "output_digest": read_string(member, "output_digest"),
        "roots": json.dumps(roots, sort_keys=True),
        "execution_identity": read_string(member, "execution_identity"),
        "resolved_periods": None if periods is None else json.dumps(periods, sort_keys=True),
        "artifact_digest": read_string(artifact, "digest"),
        "artifact_format": read_string(read_object(artifact, "rendering"), "format"),
    }


def derived_identity_problems(
    members: Sequence[tuple[str, Mapping[str, Any]]],
) -> list[str]:
    """Where two labelled derived members agree on a key of
    `DERIVED_IDENTITY_RULES` but differ in a field it determines."""
    identities = [(label, derived_identities(member)) for label, member in members]
    problems = []
    for key, determined in DERIVED_IDENTITY_RULES:
        first: dict[tuple[str | None, ...], tuple[str, dict[str, str | None]]] = {}
        for label, facts in identities:
            values = tuple(facts[name] for name in key)
            if None in values:
                continue
            if values not in first:
                first[values] = (label, facts)
                continue
            other_label, other = first[values]
            problems.extend(
                f"{label} and {other_label} share {' and '.join(key)} but differ in {name}"
                for name in determined
                if facts[name] != other[name]
            )
    return problems


def _check_derived_identities() -> list[str]:
    """Every derived member of a ref example the schema accepts and of the
    output-comparison vectors, checked together, since the examples name one
    computation in several places."""
    members: list[tuple[str, Mapping[str, Any]]] = []
    for path in sorted((PACKAGE_DIR / "refs").glob("*.json")):
        record = _load(path)
        if not isinstance(record, dict) or read_object(record, "error") == {"by": "schema"}:
            continue
        members.extend(
            (f"refs/{path.name} member {index}", member)
            for index, member in enumerate(read_objects(read_object(record, "ref"), "members"))
            if _derived(member)
        )
    comparison = _load(PACKAGE_DIR / "rules" / "output-comparison.json")
    for vector in read_objects(comparison, "vectors"):
        for side in ("left", "right"):
            members.extend(
                (
                    f"rules/output-comparison.json {vector.get('name')} {side} member {index}",
                    member,
                )
                for index, member in enumerate(read_objects(read_object(vector, side), "members"))
                if _derived(member)
            )
    return derived_identity_problems(members)


# --- rules ------------------------------------------------------------------


# The frame columns that name no role (docs/frame-grammar-v1.md).
FRAME_FIXED_COLUMNS = frozenset(
    {
        "stat_var",
        "time_period",
        "value",
        "unit",
        "measurementMethod",
        "provenance",
        "status",
    }
)


def _without_recipe(unit: Any) -> Any:
    """A unit cell with `recipe` dropped from every unit-request object."""
    if not isinstance(unit, dict):
        return unit
    if "numerator" in unit or "denominator" in unit:
        return {side: _without_recipe(part) for side, part in unit.items()}
    return {name: item for name, item in unit.items() if name != "recipe"}


def output_digest_problems(label: str, vector: Mapping[str, Any]) -> list[str]:
    """Where an output-digest vector's `document` is not its frame's, read as
    JSON, or its `digest` is not the document's: the columns `stat_var`, the
    role columns, `time_period`, `value` and `unit`, each frame row once in
    those columns with no unit `recipe` and a `stat_var` of `dcid:` and an
    `ops_` id its `variables` names read as that name, digest version `out2`,
    and `out_` and 32 hex digits of the document's SHA-256. The JCS bytes
    themselves are the reference implementation's to check."""
    frame = vector["frame"]
    variables = vector.get("variables", {})
    roles = [name for name in frame["columns"] if name not in FRAME_FIXED_COLUMNS]
    columns = ["stat_var", *roles, "time_period", "value", "unit"]
    rows = []
    for row in frame["rows"]:
        cells = dict(zip(frame["columns"], row, strict=True))
        cells["unit"] = _without_recipe(cells.get("unit"))
        stat_var = cells["stat_var"]
        cells["stat_var"] = variables.get(stat_var.removeprefix("dcid:"), stat_var)
        rows.append([cells.get(name) for name in columns])
    document = json.loads(vector["document"])
    problems = []
    wanted = {"digest_version": "out2", "columns": columns}
    unmatched = list(document.get("rows", []))
    for row in rows:
        if row in unmatched:
            unmatched.remove(row)
        else:
            unmatched.append(None)
    if {key: document.get(key) for key in wanted} != wanted or unmatched:
        problems.append(f"{label}: vector {vector['name']!r} document is not its frame's")
    hashed = "out_" + hashlib.sha256(vector["document"].encode()).hexdigest()[:32]
    if vector["digest"] != hashed:
        problems.append(
            f"{label}: vector {vector['name']!r} digest is not its document's, {hashed}"
        )
    return problems + name_document_problems(label, vector)


def name_document_problems(label: str, vector: Mapping[str, Any]) -> list[str]:
    """Where an output-digest vector's `name_documents` misname a minted
    variable: a name that is not `mv_` and 32 hex digits of its document's
    SHA-256, or a name in `variables` or in a document's slots with no
    document of its own. So a nested step's document holds its input's
    `mv_` name, which has its own document."""
    documents = vector.get("name_documents", {})
    problems = [
        f"{label}: vector {vector['name']!r} name {name} is not its document's"
        for name, text in documents.items()
        if name != "mv_" + hashlib.sha256(text.encode()).hexdigest()[:32]
    ]
    named = set(vector.get("variables", {}).values())
    for name, text in documents.items():
        try:
            document = json.loads(text)
        except ValueError:
            document = None
        slots = (
            [items for slot, items in document.items() if slot != "verb"]
            if isinstance(document, dict) and isinstance(document.get("verb"), str)
            else None
        )
        if slots is None or not all(isinstance(items, list) for items in slots):
            problems.append(
                f"{label}: vector {vector['name']!r} name {name} document is not "
                f"a verb and its slots"
            )
            continue
        named.update(
            held
            for items in slots
            for held in items
            if isinstance(held, str) and held.startswith("mv_")
        )
    problems.extend(
        f"{label}: vector {vector['name']!r} name {name} has no name document"
        for name in sorted(named - set(documents))
    )
    return problems


def _json_type(value: Any) -> str:
    if isinstance(value, bool):
        return "boolean"
    return "number" if isinstance(value, int | float) else type(value).__name__


def _unorderable(members: Sequence[Mapping[str, Any]]) -> str | None:
    """Why a reading-order vector's members cannot be ordered, or None: a
    row whose cells do not match its member's columns, a member's column
    whose cells cannot form one Arrow column, as a served Parquet file holds
    them, or a column whose cells, nulls aside, mix JSON types across the
    stacked members, which the rule gives no order."""
    types: dict[str, set[str]] = {}
    for index, member in enumerate(members):
        columns = member["columns"]
        for row in member["rows"]:
            if len(row) != len(columns):
                return f"member {index} has a row of {len(row)} cells for {len(columns)} columns"
            for name, cell in zip(columns, row, strict=True):
                if cell is not None:
                    types.setdefault(name, set()).add(_json_type(cell))
        for position, name in enumerate(columns):
            try:
                pa.array([row[position] for row in member["rows"]])
            except pa.ArrowException as exc:
                return f"member {index} column {name!r} is no Arrow column: {exc}"
    mixed = sorted(name for name, found in types.items() if len(found) > 1)
    if mixed:
        return f"mixes JSON types in column {mixed[0]!r}"
    return None


def _check_rules(validator: jsonschema.Draft202012Validator) -> list[str]:
    paths = sorted(
        p for p in (PACKAGE_DIR / "rules").glob("*.json") if p.name != "rules.schema.json"
    )
    problems = [] if paths else ["rules: no rule files found"]
    for path in paths:
        label = f"rules/{path.name}"
        document = _load(path)
        errors = _schema_problems(label, validator, document)
        problems.extend(errors)
        if errors:
            continue
        if document["rule"] != path.stem:
            problems.append(f"{label}: rule {document['rule']!r} differs")
        names = [vector["name"] for vector in document["vectors"]]
        problems.extend(
            f"{label}: vector {name!r} repeats"
            for name in sorted({n for n in names if names.count(n) > 1})
        )
        problems.extend(
            f"{label}: vector {vector['name']!r} has a window that does not start before it ends"
            for vector in document["vectors"]
            if document["rule"] == "operation-outputs"
            and (window := vector["arguments"].get("window")) is not None
            and int(window[0]) >= int(window[1])
        )
        if document["rule"] == "output-digest":
            for vector in document["vectors"]:
                problems.extend(output_digest_problems(label, vector))
        if document["rule"] == "reading-order":
            for vector in document["vectors"]:
                unfit = _unorderable(vector["members"])
                if unfit is not None:
                    problems.append(f"{label}: vector {vector['name']!r} {unfit}")
                elif presented_rows(
                    [
                        (member.get("part"), member["columns"], member["rows"])
                        for member in vector["members"]
                    ],
                    document["reading_columns"],
                ) != (vector["columns"], vector["rows"]):
                    problems.append(
                        f"{label}: vector {vector['name']!r} orders its columns or "
                        f"rows otherwise than presented_rows"
                    )
        if document["rule"] == "file-selector":
            problems.extend(
                f"{label}: vector {vector['name']!r} gives a query other than selector_query's"
                for vector in document["vectors"]
                if selector_query(vector["rendering"], document["query_keys"]) != vector["query"]
            )
    return problems


def validate() -> list[str]:
    validators = _contract_validators()
    registry = _load(REGISTRY_PATH)
    problems: list[str] = []

    actions = _load(PACKAGE_DIR / "actions.json")
    errors = _schema_problems("actions.json", validators["actions.schema.json"], actions)
    problems.extend(errors or _check_actions(actions, registry))

    client_codes = _load(PACKAGE_DIR / "client-codes.json")
    client_codes_schema = validators["client-codes.schema.json"]
    errors = _schema_problems("client-codes.json", client_codes_schema, client_codes)
    rules_schema = validators["rules/rules.schema.json"].schema
    problems.extend(
        errors
        or _check_client_codes(
            client_codes,
            actions,
            registry,
            error_classes(client_codes_schema.schema),
            key_lookup_reasons(rules_schema),
        )
    )
    client_rows = [] if errors else client_codes["codes"]

    taken = {
        "registries/codes.json": {entry["code"] for entry in registry["entries"]},
        "actions.json": {row["code"] for row in actions["codes"]},
        "client-codes.json": {row["code"] for row in client_rows},
    }
    proxy_codes = _load(PACKAGE_DIR / "proxy-codes.json")
    errors = _schema_problems(
        "proxy-codes.json", validators["proxy-codes.schema.json"], proxy_codes
    )
    problems.extend(
        errors
        or [
            *_check_other_codes(
                "proxy-codes.json",
                [row["code"] for row in proxy_codes["codes"]],
                {"client-codes.json": taken["client-codes.json"]},
            ),
            *_shared_with_another_meaning(
                "proxy-codes.json", proxy_codes["codes"], _proxy_meaning, registry, actions
            ),
            *_unraised_proxy_classes(proxy_codes["codes"]),
        ]
    )
    proxy_rows = [] if errors else proxy_codes["codes"]
    tombstones = _load(PACKAGE_DIR / "route-tombstones.json")
    tombstone_errors = _schema_problems(
        "route-tombstones.json", validators["route-tombstones.schema.json"], tombstones
    )
    problems.extend(
        tombstone_errors
        or _check_route_tombstones(tombstones, validators["route-tombstones.schema.json"].schema)
    )
    if proxy_rows and not any(
        row["code"] == "route_removed" and row["status"] == 410 for row in proxy_rows
    ):
        problems.append("proxy-codes.json: retired routes need route_removed with status 410")
    warning_codes = _load(PACKAGE_DIR / "warning-codes.json")
    errors = _schema_problems(
        "warning-codes.json", validators["warning-codes.schema.json"], warning_codes
    )
    problems.extend(
        errors
        or _check_warning_codes(
            warning_codes,
            {**taken, "proxy-codes.json": {row["code"] for row in proxy_rows}},
            rules_schema,
        )
    )

    if load_reading_columns(PACKAGE_DIR) is None:
        problems.append(
            "rules/reading-order.json: missing or unreadable, or holds no "
            "reading_columns list of column-name lists"
        )
    if load_selector_keys(PACKAGE_DIR) is None:
        problems.append(
            "rules/file-selector.json: missing or unreadable, or holds no query_keys list of names"
        )
    problems.extend(_check_refs(validators["dataset-ref.schema.json"]))
    problems.extend(_check_saved_files(validators["saved-file.schema.json"]))
    problems.extend(_check_provenance(validators["provenance.schema.json"]))
    problems.extend(_check_rules(validators["rules/rules.schema.json"]))
    problems.extend(_check_derived_identities())
    return problems


def main() -> int:
    problems = validate()
    for problem in problems:
        print(problem, file=sys.stderr)
    if problems:
        print(f"{len(problems)} problem(s) in {PACKAGE_DIR}", file=sys.stderr)
        return 1
    records = sum(
        len(list((PACKAGE_DIR / name).glob("*.json")))
        for name in ("refs", "saved-files", "provenance")
    )
    print(
        f"client contract valid: {len(_load(PACKAGE_DIR / 'actions.json')['codes'])} "
        "action rows, "
        f"{len(_load(PACKAGE_DIR / 'client-codes.json')['codes'])} client codes, "
        f"{records} ref, saved-file and provenance examples"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
