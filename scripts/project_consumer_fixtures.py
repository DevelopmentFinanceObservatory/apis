"""Project each consumer's recorded v1 search answers onto v2 answers.

Every consumer of Search (the SDK, the website, ai and the contract client scenarios in this
repo) holds recorded v1 `/api/search/resolve` responses in its test fixtures. This script
parses each one as a `ResolveResponse`, projects it with the production projection
(`dfo_apis.v2.answer.projection.project`) under one fixed context, validates the result
against the packaged contract's `Answer` schema, and writes the v2 answer and a manifest row.
A consumer commits the output beside its v1 fixtures and tests that its v2 path shows the
same entries as its v1 path on the same recorded answer.

    uv run python scripts/project_consumer_fixtures.py --out <dir> \\
        --repo sdk=<sdk checkout> --ref sdk=origin/<branch> [--consumer sdk] [--check]

`--repo NAME=PATH` names the checkout of a consumer's repo (`apis` defaults to this repo).
With `--ref NAME=REF` the files are read with `git show REF:<path>` from that checkout, so
nothing is read from its working tree. Every write goes under `--out`: consumer `NAME` writes
to `<out>/<consumers.NAME.out>/`, and that directory holds its `manifest.json` and one file
per projected answer, and its `equality.json`. `--check` writes nothing and exits 1 when any
file would change or a file the old manifest lists would be left stale. Any run exits 1,
writing nothing, when a pair
differs in a way the approved list does not cover (see Same entries). A run of every consumer
of the built-in manifest writes nothing when a surface entry of the approved list licenses
no key for any consumer that names one of its surfaces (`unused_surface_entries`). That
returns 1 on generation, or 3 if it is the only issue in a check. The same inputs give
byte-identical output.

Input manifest
==============

`DEFAULT_MANIFEST` below, or a JSON file given with `--manifest`:

    {
      "release": "<64 hex>",        the release id every answer states
      "as_of": "YYYY-MM-DD",        the UTC day every answer was read against
      "consumers": {
        "<name>": {
          "repo": "<repo key>",     matched by --repo and --ref
          "out": "<dir>",           under --out; the consumer's own path for its v2 copies
          "readers": ["<name>", ...], the register's `read_by` names whose rows it reads
          "surfaces": ["<surface>", ...], the consumer surfaces its equality.json licenses
                                    keys for (`replay_v1_v2.SURFACES`)
          "indent": 1 | 2 | null,   JSON indent of the outputs (null: compact)
          "imports": ["<path glob>", ...],  files whose identity version 1 definitions get
                                    route 5's import answer in imports.json (see Imports)
          "unrecorded": ["<path glob>[#<pointer pattern>]", ...],  hand-written envelopes:
                                    every one in a matching file, or those the pattern reaches
          "sources": [{
            "glob": "<path glob>",  from the repo root; `*` within a segment, `**` any depth
            "reader": "json" | "ts",
            "ts_root": "<dir>",     ts only: the subtree a module's imports stay inside
            "envelopes": ["<pointer pattern>", ...],
            "recorded": {"pointer": "<RFC 6901 pointer>", "equals": <value>}
                                    a document is recorded only when the value at `pointer` is `equals`
          }]
        }
      }
    }

A `json` source is parsed as JSON. A `ts` source is a TypeScript module, imported by Node
(type stripping, Node 23.6 or later), and read as the object of its exports, keyed by export
name. A pointer pattern is an RFC 6901 pointer whose segment `*` matches any one key or index
and `**` any run of segments; `""` is the document itself. A value it matches is an envelope
when it is an object whose `kind` is `resolution`, `declined` or `catalogue` and that holds
`query_echo`; any other value is not search output and makes no row.

The question an answer states is the envelope's `query_echo.raw_query`, or its part texts
joined for the parsed door. The projection reads licence terms pages from the
bound origin catalogue, which is the committed dev build in `tests/fixtures/origin_catalogue_eval`
unless `--catalogue` names another build directory. Every scope option compiles over the
recorded coverage in `tests/fixtures/projection_coverage` unless `--coverage` names another
snapshot: the series coverage of the release the recordings were made on, for the variables and
entities their projection reads (`scripts/record_projection_coverage.py`), so an option is
available where that release serves it.

Output manifest
===============

`<out>/<consumer out>/manifest.json`, sorted keys, indented as the consumer's outputs:

    {
      "format": 3,
      "consumer": "<name>",
      "release": "...", "as_of": "...", "catalogue_build": "<build id>",
      "contract_sha256": "<sha256 of the packaged contract>",
      "apis_commit": "<40 hex>",  the apis commit generated from; absent for a consumer
                                    whose repo is apis, whose copies live in the commit itself
      "outputs": {"<file name>": "<sha256 of the file's bytes>", ...},  every file written
                                    beside the manifest, the manifest excluded
      "equality": {"<member>": {...}},  see Same entries
      "counts": {"<status>": n, ...},
      "unrecorded": n,              valid pairs from hand-written sources, left out of judging
      "rows": [{
        "source": "<path from the repo root>",
        "pointer": "<RFC 6901 pointer of the envelope in the source document>",
        "source_sha256": "<sha256 of the source file's bytes>",
        "v1_sha256": "<sha256 of the envelope as compact JSON with sorted keys>",  absent
                                                               when the source is unreadable
        "status": "valid" | "pending_contract_amendment" | "schema_failed" | "not_projected",
        "v2": "<file name in the consumer's out dir>",       absent when not_projected
        "errors": ["<instance path>: <message>", ...],         schema statuses only
        "reason": "source_unreadable" | "v1_invalid" | "not_askable" | "projection_error",
                                                               not_projected only
        "recorded": false,                                     a hand-written source only
        "detail": "<first line of the cause>"                  not_projected only
      }]
    }

Rows are sorted by source and pointer. `v1_sha256` lets a consumer check that its fixture is
still the one projected, whatever the file's formatting: hash the loaded envelope as
`json.dumps(envelope, sort_keys=True, separators=(",", ":"), ensure_ascii=False)` encoded as
UTF-8, or the JavaScript equivalent with keys sorted at every depth. `valid` answers pass the
contract. `pending_contract_amendment` answers fail it only in an `ask` (the request body of
an alternative), whose `parts` shape the contract has yet to adopt: with every `ask` replaced
by a one-question body they pass. `schema_failed`
answers fail it elsewhere. A consumer's equality tests read `valid` rows and may read
`pending_contract_amendment` rows; every other row names why it has no usable answer.

Same entries
============

`scripts/consumer_equality_register.csv` holds one row per v1 answer member a consumer reads:
its class, its v2 home, the path of that home in the answer, the comparator that decides
equality (`id`, `value`, `sequence`, `text`, `map` or `keyed`) and, for a row not compared,
why. Its header documents every column. A consumer's manifest entry names the reader names
of that register (`readers`), and its out dir gets `equality.json`: the register rows those
readers read. On every `valid` pair the manifest counts each row under `equality`, by member:
`equal`, `different` and `not_evidenced`, `text_differs` where a label beside an equal id
differs, and `different_pairs`, the v2 file names of the differences; a blocked row or one whose
home is outside the answer counts `v1_present` instead. A row whose path is `route 7` is judged
against the pages route 7 serves for each option menu a v1 part prefetched, which the replay
reads (`scripts/replay_v1_v2.py`, `route_7_outcome`); a projected pair calls no route 7, so it
counts that row `not_evidenced`. A consumer's equality test reads `equality.json` and holds no exceptions of its own;
text is compared only where no id exists.

Each `valid` pair from a recorded source is judged with the replay's judge
(`scripts/replay_v1_v2.judge`) against the row entries of the approved list,
`scripts/v1_v2_approved_differences.csv`, over the rows the consumer reads. A consumer's own
views (the website's Why panel, ai's digest, the SDK's confirmations) are the consumer's to
compute, on both sides, from the functions that render them; apis models none of them. For each
pair it states instead which keys each of the consumer's surfaces may offer on one side only:
the concrete `kind:id` keys the list's surface entries give from the pair by their relations
(`scripts/replay_v1_v2.may_differ`), each tied to the entry that licenses it. A consumer
asserts that every key its surface offers on one side only is in `may_differ` on that side.

`equality.json`, sorted keys, indented as the consumer's outputs:

    {
      "format": 3, "consumer": "<name>",
      "contract_sha256": "...", "approved_list_sha256": "<sha256 of the approved list>",
      "entries": {"<entry id>": "<reason>"},   each entry a difference or a key cites, once
      "differences": {
        "<v2 file name>": [{"name": "<member>", "part": 0 | null, "entry": "<entry id>"}]
      },
      "may_differ": {
        "<v2 file name>": [                      one object per part, in part order
          {"<surface>": {"v1_only": {"<kind:id>": "<entry id>"},
                         "v2_only": {"<kind:id>": "<entry id>"}}}
        ]
      },
      "rows": [<register row>, ...]
    }

A pair with no row difference has no key under `differences`, and `part` is null for an
answer-level row. A consumer asserts that its own row comparison differs exactly where
`differences` says. A pair with no licensed key has no key under `may_differ`, and a part
with none is `{}`. A surface appears only when the consumer names it (`surfaces` in the
input manifest). A key kind is one of `replay_v1_v2.KEY_KINDS`: `node:<dcid>`,
`source:<node>`, `assumption:<code>`, `departure:<code>`, `warning:<code>`,
`refusal:<code>`, `candidate:<dataset id>`, `nearest:`, `alternate:`, `measure:` and
`related:<dataset id>`, `dataset:<id>`, `scope:<axis>:<label>` and `code:<text>`.

A difference no entry approves makes the run exit 1 and name it, with nothing written. Pairs
from a path the input manifest lists under `unrecorded` (or from the envelopes its `#` pointer
pattern reaches there, as in a registry module that re-exports a hand-written fixture beside
recorded ones), or from a document whose value at its source's `recorded` pointer differs
from `equals`, are hand-written, not recorded answers; their rows say `recorded: false`, they
are left out of the counts, `differences` and `may_differ`, and the manifest counts them under
`unrecorded`.

Recorded imports
================

A consumer with `imports` gets `imports.json` in its out dir: route 5's answer to
`POST /v2/datasets {"import": <definition>}` for every identity version 1 definition the
matched files hold, each member `identity` that is an object with an object `shape` and an
`identity_version` of `spec1` or none. The answers come from the import route 5 runs
(`dfo_apis.v2.definitions.imported_definition`) under the packaged rules, for a store whose id
map and held records have no entry for the definition's version 1 id. Sorted keys, indented as
the consumer's outputs:

    {
      "format": 1, "contract_sha256": "...",
      "imports": {"<v1 id>": {"status": 201, "dataset": "<v2 id>"}
                           | {"status": 422, "code": "<problem code>"}},
      "datasets": {"<v2 id>": <canonical definition>},
      "invalid": [{"source": "<path>", "pointer": "<RFC 6901 pointer>",
                   "status": 400, "code": "request_invalid"}]
    }

`datasets` holds each dataset's definition once, the `definition` of the route 6 body route 5
answers with: `{"id", "kind": "base", "definition", "latest_version": null, "links":
{"versions": "/v2/datasets/<id>/versions"}}` for a dataset the store has no version of.
`invalid` lists the definitions whose version 1 id the identity core cannot compute, so no id
keys them. The manifest's `imports` entry names the file, the globs, every file that holds a
definition (`sources`), every matched file that cannot be read as JSON (`unreadable`, by
`source` with its `detail`, as a projection row records `source_unreadable`), and the answers
counted as `imported` and by problem code. Definitions written inline in other files, such as
Python test modules, are outside it.

`contract_sha256` is the sha256 of the packaged contract, `src/dfo_apis/v2/openapi.json`, every
answer was validated against, so a consumer can check that its copy of the contract is the same.
`approved_list_sha256` names the approved list the differences were judged against, so a
consumer's copy made before a list edit is visibly stale.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
from collections import Counter
from collections.abc import Callable, Collection, Generator, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime
from functools import cache
from pathlib import Path, PurePosixPath
from time import monotonic
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from dfo_apis.search.models.response import ResolveResponse
    from dfo_apis.v2.answer.candidates import Expanded

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CATALOGUE = REPO_ROOT / "tests" / "fixtures" / "origin_catalogue_eval"
"""The committed dev origin catalogue build the projection reads licences from."""

DEFAULT_MANIFEST: Mapping[str, Any] = {
    "release": "5d3c1f0e9a8b7c6d5e4f3a2b1c0d9e8f7a6b5c4d3e2f1a0b9c8d7e6f5a4b3c2d",
    "as_of": "2026-12-14",
    "consumers": {
        "sdk": {
            "repo": "sdk",
            "out": "python/tests/data-v2",
            "readers": ["sdk-python", "sdk-typescript"],
            "surfaces": ["confirmations"],
            "indent": 1,
            "sources": [{"glob": "python/tests/data/*.json", "envelopes": [""]}],
        },
        "website": {
            "repo": "website",
            "out": "src/lib/search/v2/test/fixtures/generated",
            "readers": ["website"],
            "surfaces": ["why_panel", "also_available", "measure_menu", "no_data_callout"],
            "indent": 2,
            "unrecorded": [
                "src/lib/search/test/fixtures/definite-explain-operation.ts",
                "src/lib/search/test/fixtures/index.ts#/definiteExplainOperation",
                "src/lib/search/test/fixtures/index.ts#/definiteExplainEdited",
            ],
            "sources": [
                {
                    "glob": "src/lib/search/test/fixtures/*.ts",
                    "reader": "ts",
                    "ts_root": "src",
                    "envelopes": ["/*"],
                }
            ],
        },
        "ai": {
            "repo": "ai",
            "out": "services/data-mcp/tests/fixtures-v2",
            "readers": ["ai"],
            "surfaces": ["digest"],
            "indent": 2,
            "imports": [
                "evals/**/*.json",
                "packages/common/tests/**/*.json",
                "packages/testkit/**/*.json",
                "services/data-mcp/tests/fixtures/**/*.json",
                "services/data-mcp/tests/fixtures-v2/v1/*.json",
                "services/harness/tests/**/*.json",
            ],
            "sources": [
                {
                    "glob": "services/data-mcp/tests/fixtures-v2/v1/*.json",
                    "envelopes": [""],
                },
            ],
        },
        "contract": {
            "repo": "apis",
            "out": "contract/client/scenarios-v2",
            "readers": ["ai", "sdk-python", "sdk-typescript", "website"],
            "surfaces": [
                "why_panel",
                "also_available",
                "measure_menu",
                "no_data_callout",
                "digest",
                "confirmations",
            ],
            "indent": 1,
            "sources": [
                {
                    "glob": "contract/client/scenarios/*.json",
                    "envelopes": ["/exchanges/*/response/json"],
                    "recorded": {"pointer": "/origin/kind", "equals": "recorded"},
                },
                {
                    "glob": "tests/fixtures/consumer_surface_recordings/*.json",
                    "envelopes": ["/v1"],
                    "recorded": {"pointer": "/origin/kind", "equals": "recorded"},
                    "recorded_reasks": True,
                },
            ],
        },
    },
}
"""Where each consumer's recorded v1 answers live and where its v2 copies go."""

MANIFEST_NAME = "manifest.json"
EQUALITY_NAME = "equality.json"
IMPORTS_NAME = "imports.json"
IMPORTS_FORMAT = 1
UNUSED_APPROVALS = 3
IDENTITY_POINTER = "**/identity"
"""Where an import source holds its identity version 1 definitions: any member `identity`."""
MANIFEST_FORMAT = 3
EQUALITY_FORMAT = 3
ENVELOPE_KINDS = frozenset({"resolution", "declined", "catalogue"})
PENDING_SEGMENT = "ask"
"""The member that holds a route 4 body, whose `parts` shape the contract has yet to adopt."""

_NODE_EXPORTS = """
import { pathToFileURL } from 'node:url';
const out = {};
for (const file of process.argv.slice(1)) {
  try {
    out[file] = { exports: { ...(await import(pathToFileURL(file).href)) } };
  } catch (error) {
    out[file] = { error: String(error) };
  }
}
process.stdout.write(JSON.stringify(out));
"""


# ---------------------------------------------------------------- reading sources


@dataclass(frozen=True, slots=True)
class Unreadable:
    """A source file that could not be read as a document, and why."""

    detail: str


@dataclass(frozen=True, slots=True)
class RepoReader:
    """Reads files of one repo: from its working tree, or from `ref` with `git show`."""

    root: Path
    ref: str | None = None

    def paths(self, glob: str) -> list[str]:
        """Paths from the repo root that match `glob`, sorted."""
        pattern = _glob_regex(glob)
        if self.ref is not None:
            listed = self._git("ls-tree", "-r", "--name-only", self.ref, "--", _static_prefix(glob))
            paths = listed.decode().splitlines()
        else:
            base = self.root / _static_prefix(glob)
            paths = [p.relative_to(self.root).as_posix() for p in base.rglob("*") if p.is_file()]
        return sorted(p for p in paths if pattern.fullmatch(p))

    def read(self, path: str) -> bytes:
        if self.ref is not None:
            return self._git("show", f"{self.ref}:{path}")
        return (self.root / path).read_bytes()

    def documents(self, paths: Sequence[str], source: Mapping[str, Any]) -> dict[str, Any]:
        """The document of each path of `source`, or `Unreadable` with the cause."""
        if source.get("reader", "json") == "ts":
            return self.ts_exports(paths, source["ts_root"])
        out: dict[str, Any] = {}
        for path in paths:
            try:
                out[path] = json.loads(self.read(path))
            except ValueError as exc:
                out[path] = Unreadable(_first_line(f"{type(exc).__name__}: {exc}"))
        return out

    def ts_exports(self, paths: Sequence[str], ts_root: str) -> dict[str, Any]:
        """The exports of each TypeScript module in `paths`, keyed by path, through Node, or
        `Unreadable` with the import error."""
        if not paths:
            return {}
        if self.ref is None:
            return _node_exports(self.root, paths)
        with tempfile.TemporaryDirectory() as scratch:
            archive = self._git("archive", "--format=tar", self.ref, "--", ts_root)
            tar_path = Path(scratch) / "tree.tar"
            tar_path.write_bytes(archive)
            with tarfile.open(tar_path) as tar:
                tar.extractall(Path(scratch) / "tree", filter="data")
            return _node_exports(Path(scratch) / "tree", paths)

    def _git(self, *args: str) -> bytes:
        return subprocess.run(
            ["git", "-C", str(self.root), *args], check=True, capture_output=True
        ).stdout


def _node_exports(root: Path, paths: Sequence[str]) -> dict[str, Any]:
    files = [str(root / p) for p in paths]
    done = subprocess.run(
        ["node", "--no-warnings", "--input-type=module", "-e", _NODE_EXPORTS, *files],
        check=True,
        capture_output=True,
    )
    by_file = json.loads(done.stdout)
    out: dict[str, Any] = {}
    for path, file in zip(paths, files, strict=True):
        result = by_file[file]
        if "error" in result:
            # The error names the temporary tree; the row names the module from its repo root.
            error = result["error"]
            for prefix in sorted({f"{root}/", f"{root.resolve()}/"}, key=len, reverse=True):
                error = error.replace(prefix, "")
            out[path] = Unreadable(_first_line(error))
        else:
            out[path] = result["exports"]
    return out


def _static_prefix(glob: str) -> str:
    """The directories of `glob` before its first wildcard."""
    parts = PurePosixPath(glob).parts
    fixed = []
    for part in parts[:-1]:
        if any(c in part for c in "*?["):
            break
        fixed.append(part)
    return "/".join(fixed) or "."


def _glob_regex(glob: str) -> re.Pattern[str]:
    """`glob` as a regex: `*` and `?` within one segment, `**/` any run of directories."""
    tokens = re.split(r"(\*\*/|\*|\?)", glob)
    wild = {"**/": "(?:[^/]+/)*", "*": "[^/]*", "?": "[^/]"}
    return re.compile("".join(wild.get(t, re.escape(t)) for t in tokens))


# ---------------------------------------------------------------- finding envelopes


def _segments(pattern: str) -> list[str]:
    if pattern in ("", "**"):
        return [] if pattern == "" else ["**"]
    return [s.replace("~1", "/").replace("~0", "~") for s in pattern.lstrip("/").split("/")]


def _pointer(steps: Sequence[str | int]) -> str:
    return "".join("/" + str(s).replace("~", "~0").replace("/", "~1") for s in steps)


def _children(value: Any) -> Iterator[tuple[str | int, Any]]:
    if isinstance(value, dict):
        yield from value.items()
    elif isinstance(value, list):
        yield from enumerate(value)


def _matches(value: Any, segments: Sequence[str], at: tuple) -> Iterator[tuple[tuple, Any]]:
    """Every value under `value` that `segments` reaches, with its path."""
    if not segments:
        yield at, value
        return
    head, rest = segments[0], segments[1:]
    if head == "**":
        yield from _matches(value, rest, at)
        for key, child in _children(value):
            yield from _matches(child, segments, (*at, key))
        return
    for key, child in _children(value):
        if head in ("*", str(key)):
            yield from _matches(child, rest, (*at, key))


def _recorded(document: Any, rule: Mapping[str, Any] | None) -> bool:
    """Whether `document` is a recorded answer under its source's `recorded` rule: its value
    at the rule's pointer equals the rule's value. A source with no rule is recorded."""
    if rule is None:
        return True
    found = [value for _, value in _matches(document, _segments(rule["pointer"]), ())]
    return found == [rule["equals"]]


def _unrecorded_rule(entry: str) -> tuple[re.Pattern[str], list[str]]:
    """An `unrecorded` entry, `<path glob>` or `<path glob>#<pointer pattern>`, as the path
    regex and the pointer patterns of the hand-written envelopes in a matching document."""
    glob, _, pattern = entry.partition("#")
    return _glob_regex(glob), [pattern if pattern else "**"]


def is_envelope(value: Any) -> bool:
    """Whether `value` is a v1 `/api/search/resolve` response body."""
    return isinstance(value, dict) and value.get("kind") in ENVELOPE_KINDS and "query_echo" in value


def envelopes(document: Any, patterns: Sequence[str]) -> list[tuple[str, dict[str, Any]]]:
    """The envelopes `patterns` reach in `document`, by pointer, each once, in pointer order."""
    found: dict[str, dict[str, Any]] = {}
    for pattern in patterns:
        for steps, value in _matches(document, _segments(pattern), ()):
            if is_envelope(value):
                found.setdefault(_pointer(steps), value)
    return sorted(found.items())


# ---------------------------------------------------------------- projecting


@dataclass(frozen=True, slots=True)
class Projected:
    """One projected envelope: its manifest row, and its v2 answer when it has one."""

    row: dict[str, Any]
    answer: dict[str, Any] | None
    response: Any = None
    """The parsed v1 response, when it parsed."""


@cache
def _engine() -> tuple[Any, ...]:
    """The projection modules, imported once the search settings can build offline."""
    # The search settings are built at import and require a graph base. The projection
    # reads no graph.
    os.environ.setdefault("SEARCH_GRAPH_BASE", "https://graph.invalid")
    import jsonschema

    from dfo_apis import contract
    from dfo_apis.search.models.response import RESOLVE_RESPONSE_ADAPTER
    from dfo_apis.v2.answer.projection import ProjectionContext, project
    from dfo_apis.v2.answer.request_map import NotAskable

    document = contract.document()
    root = {"$ref": "#/components/schemas/Answer", "components": document["components"]}
    validator = jsonschema.Draft202012Validator(
        root, format_checker=jsonschema.Draft202012Validator.FORMAT_CHECKER
    )
    return RESOLVE_RESPONSE_ADAPTER, project, ProjectionContext, NotAskable, validator


def schema_errors(answer: Mapping[str, Any]) -> list[str]:
    """Every way `answer` breaks the packaged contract's `Answer` schema, one line each: the
    instance path and message of the most relevant error under each failing member."""
    from jsonschema.exceptions import best_match

    out = []
    for error in _engine()[4].iter_errors(answer):
        leaf = best_match([error]) or error
        path = "/".join(map(str, leaf.absolute_path))
        out.append(_first_line(f"/{path}: {leaf.message}"))
    return sorted(out)


def without_asks(value: Any) -> Any:
    """`value` with every `ask` body replaced by a one-question body, which the contract's
    request schema accepts whatever shape its `parts` take."""
    if isinstance(value, dict):
        return {
            k: {"question": PENDING_SEGMENT} if k == PENDING_SEGMENT else without_asks(v)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [without_asks(v) for v in value]
    return value


def _first_line(text: str, limit: int = 300) -> str:
    return (text.strip().splitlines() or [""])[0][:limit]


_RESUBMIT_MEMBERS = ("entry", "origin", "reading_entries")
"""The members of a recorded v1 part that only a client posted back, which the engine's parts
lack."""


def engine_answer(envelope: Mapping[str, Any]) -> dict[str, Any]:
    """The recorded v1 answer `envelope` as the engine answers it. A part's `entry`, `origin`
    and `reading_entries` go, a refused part's form moves off its entry to `form`, what its
    question asked keeps the members the engine records (`PartAsked`), and each source row
    states the identity its recorded request posts for the part."""
    from dfo_apis.search.models.parts.asked import PartAsked

    answer = copy.deepcopy(dict(envelope))
    for index, part in enumerate(answer.get("parts") or []):
        if part.get("status") == "no_data" and (form := (part.get("entry") or {}).get("form")):
            part["form"] = form
        for member in _RESUBMIT_MEMBERS:
            part.pop(member, None)
        if asked := part.get("asked"):
            sides = (asked.get("question") or {}).get("whole_sides") or []
            part["asked"] = {k: v for k, v in asked.items() if k in PartAsked.model_fields}
            part["asked"].setdefault("whole_sides", sides)
        for source in part.get("sources") or []:
            entries = (source.pop("request", None) or {}).get("entries") or []
            if index < len(entries) and (identity := entries[index].get("identity")):
                source.setdefault("identity", identity)
    return answer


def restore_base_years(response: ResolveResponse) -> None:
    """Restore the engine's list of base years in each currency of a recorded answer: every
    year from `base_year_min` to `base_year_max`, a run without gaps
    (`ConversionCurrency.base_years`)."""
    from dfo_apis.search.models.response import DefinitePart, Resolution

    if not isinstance(response, Resolution):
        return
    for part in response.parts:
        conversion = part.spec.resolved.unit_conversion if isinstance(part, DefinitePart) else None
        for currency in conversion.currencies if conversion is not None else ():
            low, high = currency.base_year_min, currency.base_year_max
            if low is not None and high is not None and not currency.base_years:
                currency.base_years = list(range(low, high + 1))


def _expand_recorded(response: ResolveResponse, reasks: Sequence[Mapping[str, Any]]) -> Expanded:
    """Run the production expansion against the recorded replies to its parsed requests."""
    from dfo_apis.search.models.request import ParsedInput
    from dfo_apis.search.models.response import RESOLVE_RESPONSE_ADAPTER
    from dfo_apis.v2.answer.expand import expand_candidates

    replies: dict[str, ResolveResponse] = {}
    for reask in reasks:
        key = _replay().reask_key(reask["input"])
        if key in replies:
            raise ValueError("a re-ask was recorded twice")
        reply = RESOLVE_RESPONSE_ADAPTER.validate_python(engine_answer(reask["v1"]))
        restore_base_years(reply)
        replies[key] = reply

    read: set[str] = set()
    missing: set[str] = set()

    async def recorded(request: ParsedInput) -> ResolveResponse:
        key = _replay().reask_key(request.model_dump(mode="json", exclude_none=True))
        if key not in replies:
            missing.add(key)
            raise ValueError("no recorded reply to this re-ask")
        read.add(key)
        return replies[key]

    expanded = asyncio.run(expand_candidates(response, run=recorded, deadline=monotonic() + 10))
    if missing or replies.keys() - read:
        raise ValueError("recorded replies do not match the re-asks")
    return expanded


def project_envelope(
    envelope: Mapping[str, Any],
    *,
    release: str,
    as_of: date,
    reasks: Sequence[Mapping[str, Any]] | None = None,
) -> Projected:
    """Project one v1 envelope and validate it; a failure is a row with its reason."""
    adapter, project, context_type, not_askable, _ = _engine()
    from pydantic import ValidationError

    context = context_type(release=release, as_of=as_of)
    try:
        response = adapter.validate_python(engine_answer(envelope))
    except ValidationError as exc:
        first = exc.errors()[0]
        location = "/".join(map(str, first["loc"]))
        detail = f"{exc.error_count()} errors; {location}: {first['msg']}"
        return Projected(
            {"status": "not_projected", "reason": "v1_invalid", "detail": detail}, None
        )
    from dfo_apis.stores.specs.issued import admitting
    from dfo_apis.v2 import edit_checks

    try:
        # The fixtures carry each edit as the projection builds it, unchecked by route 5, with
        # the identities `/v2` issues.
        with admitting(2), edit_checks.unchecked():
            restore_base_years(response)
            expanded = _expand_recorded(response, reasks) if reasks is not None else response
            answer = project(expanded, context=context)
    except not_askable as exc:
        return Projected(
            {"status": "not_projected", "reason": "not_askable", "detail": _first_line(str(exc))},
            None,
        )
    except Exception as exc:  # every failure becomes a row that names its cause
        detail = _first_line(f"{type(exc).__name__}: {exc}")
        return Projected(
            {"status": "not_projected", "reason": "projection_error", "detail": detail}, None
        )
    errors = schema_errors(answer)
    if not errors:
        status = "valid"
    elif not schema_errors(without_asks(answer)):
        status = "pending_contract_amendment"
    else:
        status = "schema_failed"
    row: dict[str, Any] = {"status": status}
    if errors:
        row["errors"] = errors
    return Projected(row, answer, response)


@contextmanager
def bound_build(build_dir: Path, *, coverage: Any) -> Generator[str]:
    """Bind the graph release the offline test suite serves, the origin catalogue build in
    `build_dir` (a format root's contents) and `coverage`, a `CoverageSnapshot` served in
    place of the release's coverage view, and yield the catalogue's build id.

    The projection reads licence terms pages through the release and the catalogue. The
    release's code index names a dataset's member provenances and the catalogue their
    licences. The release is published into a temporary directory by
    `tests.data_tools.release.support.build_session_release`. Every scope option compiles over
    `coverage` (`projection_coverage`).
    """
    _engine()
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
    from dfo_data_tools.indexes.binding.release import URI_ENV_VAR, bound_served_release
    from dfo_data_tools.indexes.origin_catalogue.serving.artifact import load_catalogue
    from dfo_data_tools.indexes.origin_catalogue.tables.schema import FORMAT_ROOT
    from dfo_data_tools.indexes.series_coverage.shared import bound_coverage
    from dfo_data_tools.release.serving.service import get_release_service, reset_release_service
    from tests.data_tools.release.support import build_session_release

    previous = os.environ.get(URI_ENV_VAR)
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        (root / FORMAT_ROOT).symlink_to(build_dir.resolve(strict=True), target_is_directory=True)
        snapshot = load_catalogue(root.as_uri())
        os.environ[URI_ENV_VAR] = (root / "releases").as_uri()
        build_session_release(os.environ[URI_ENV_VAR])
        reset_release_service()
        try:
            with (
                bound_served_release(get_release_service()),
                bound_catalogue(snapshot),
                bound_coverage(coverage),
            ):
                yield snapshot.build_id
        finally:
            reset_release_service()
            if previous is None:
                del os.environ[URI_ENV_VAR]
            else:
                os.environ[URI_ENV_VAR] = previous


PROJECTION_COVERAGE = REPO_ROOT / "tests" / "fixtures" / "projection_coverage"
"""The recorded coverage every scope option compiles over (`projection_coverage`), written by
`scripts/record_projection_coverage.py`."""

COVERAGE_TABLES = ("series", "edges", "facets")
"""The release parts a coverage snapshot holds rows of, one Parquet file each."""


def projection_coverage(snapshot_dir: Path = PROJECTION_COVERAGE) -> Any:
    """The `CoverageSnapshot` of the recorded coverage in `snapshot_dir`: the `series`,
    `edges` and `facets` rows of one published release for the variables the consumers'
    recordings read, indexed as that release's coverage view indexes them (its role axes, the
    year it was read in and the providers its code index leaves out, from `snapshot.json`).
    The snapshot's stamp is that release's id, the `coverage_stamp` a part recorded on it
    carries."""
    import pyarrow.parquet as pq

    from dfo_data_tools.release.serving.views import coverage_index

    meta = json.loads((snapshot_dir / "snapshot.json").read_text(encoding="utf-8"))
    tables = {name: pq.read_table(snapshot_dir / f"{name}.parquet") for name in COVERAGE_TABLES}
    index = coverage_index(
        **tables,
        role_axes=meta["role_axes"],
        build_year=datetime.fromisoformat(meta["read_timestamp"]).astimezone(UTC).year,
        exclusions=meta["exclusions"],
    )
    return coverage_snapshot(index, meta)


def coverage_snapshot(index: Any, meta: Mapping[str, Any]) -> Any:
    """`index` as the `CoverageSnapshot` of the release `meta` describes (`snapshot.json`),
    stamped with that release's id."""
    from dfo_data_tools.indexes.series_coverage.schema import CoverageManifest
    from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
    from dfo_data_tools.platform.publication.jobs import Ingestion

    release_id = meta["release_id"]
    manifest = CoverageManifest(
        stamp=release_id,
        build_id=release_id,
        built_at=meta["read_timestamp"],
        horizon=index.horizon,
        ingestion=Ingestion(
            workflow_execution_id=meta["import_execution_id"],
            creation_timestamp=meta["import_completed_at"],
        ),
    )
    return CoverageSnapshot(index=index, manifest=manifest, stamp=release_id)


# ---------------------------------------------------------------- rendering


def dump(value: Any, indent: int | None) -> bytes:
    """`value` as a consumer's fixture: sorted keys, its indent, one trailing newline."""
    if indent is None:
        text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    else:
        text = json.dumps(value, sort_keys=True, indent=indent, ensure_ascii=False)
    return (text + "\n").encode()


def v1_sha256(envelope: Any) -> str:
    """The hash a manifest row gives an envelope: compact JSON with sorted keys."""
    text = json.dumps(envelope, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def _output_name(source: str, prefix: str, pointer: str) -> str:
    stem = source[len(prefix) :].lstrip("/") if prefix != "." else source
    stem = stem.rsplit(".", 1)[0].replace("/", "--")
    if pointer:
        stem += "." + re.sub(r"[^A-Za-z0-9_-]+", "_", pointer.strip("/"))
    return stem + ".json"


def consumer_outputs(
    name: str,
    consumer: Mapping[str, Any],
    reader: RepoReader,
    *,
    release: str,
    as_of: date,
    catalogue_build: str,
    apis_commit: str | None = None,
) -> dict[str, bytes]:
    """Every file consumer `name` gets in its out dir, by file name, manifest included.

    `apis_commit`, when given, is recorded in the manifest beside the sha256 of every other file.
    """
    indent = consumer.get("indent")
    files: dict[str, bytes] = {}
    rows: list[dict[str, Any]] = []
    pairs: list[Pair] = []
    unrecorded = [_unrecorded_rule(entry) for entry in consumer.get("unrecorded") or ()]
    hand_written = 0
    read = []
    for source in consumer["sources"]:
        paths = reader.paths(source["glob"])
        read.append((source, paths, reader.documents(paths, source)))
    for source, paths, documents in read:
        prefix = _static_prefix(source["glob"])
        for path in paths:
            source_hash = hashlib.sha256(reader.read(path)).hexdigest()
            document = documents[path]
            if isinstance(document, Unreadable):
                rows.append(
                    {
                        "source": path,
                        "pointer": "",
                        "source_sha256": source_hash,
                        "status": "not_projected",
                        "reason": "source_unreadable",
                        "detail": document.detail,
                    }
                )
                continue
            from_recording = _recorded(document, source.get("recorded"))
            reasks = document["reasks"] if source.get("recorded_reasks") else None
            written = {
                pointer
                for glob, patterns in unrecorded
                if glob.fullmatch(path)
                for pointer, _ in envelopes(document, patterns)
            }
            for pointer, envelope in envelopes(document, source["envelopes"]):
                recorded = from_recording and pointer not in written
                projected = project_envelope(envelope, release=release, as_of=as_of, reasks=reasks)
                row = {
                    "source": path,
                    "pointer": pointer,
                    "source_sha256": source_hash,
                    "v1_sha256": v1_sha256(envelope),
                    **projected.row,
                }
                if not recorded:
                    row["recorded"] = False
                if projected.answer is not None:
                    file_name = _output_name(path, prefix, pointer)
                    if file_name in files or file_name in (
                        MANIFEST_NAME,
                        EQUALITY_NAME,
                        IMPORTS_NAME,
                    ):
                        raise ValueError(f"{name}: two envelopes would write {file_name}")
                    files[file_name] = dump(projected.answer, indent)
                    row["v2"] = file_name
                    if projected.row["status"] == "valid" and not recorded:
                        hand_written += 1
                    elif projected.row["status"] == "valid":
                        pairs.append(
                            Pair(
                                file_name,
                                envelope,
                                projected.answer,
                                projected.response,
                                reasks=reasks,
                            )
                        )
                rows.append(row)
    rows.sort(key=lambda r: (r["source"], r["pointer"]))
    pairs.sort(key=lambda p: p.id)
    register = register_rows(consumer.get("readers") or ())
    judged = judge_pairs(register, pairs, consumer.get("surfaces") or ())
    if judged.unapproved:
        raise UnapprovedDifferences(name, judged.unapproved)
    manifest = {
        "format": MANIFEST_FORMAT,
        "consumer": name,
        "release": release,
        "as_of": as_of.isoformat(),
        "catalogue_build": catalogue_build,
        "contract_sha256": contract_sha256(),
        "counts": dict(Counter(r["status"] for r in rows)),
        "unrecorded": hand_written,
        "equality": equality_counts(register, pairs),
        "rows": rows,
    }
    equality = {
        "format": EQUALITY_FORMAT,
        "consumer": name,
        "contract_sha256": manifest["contract_sha256"],
        "approved_list_sha256": approved_list_sha256(),
        "entries": judged.entries,
        "differences": judged.differences,
        "may_differ": judged.may_differ,
        "rows": register,
    }
    files[EQUALITY_NAME] = dump(equality, indent)
    if "imports" in consumer:
        imports, manifest["imports"] = import_answers(reader, consumer["imports"])
        files[IMPORTS_NAME] = dump(imports, indent)
    manifest["outputs"] = {
        file_name: hashlib.sha256(content).hexdigest()
        for file_name, content in sorted(files.items())
    }
    if apis_commit is not None:
        manifest["apis_commit"] = apis_commit
    files[MANIFEST_NAME] = dump(manifest, indent)
    return files


# ---------------------------------------------------------------- route 5 imports


def v1_definitions(document: Any) -> list[tuple[str, dict[str, Any]]]:
    """The identity version 1 definitions `document` holds, by pointer: each member
    `identity` that is an object with an object `shape` and an `identity_version` of `spec1`
    or none."""
    return [
        (_pointer(steps), value)
        for steps, value in _matches(document, _segments(IDENTITY_POINTER), ())
        if isinstance(value, dict)
        and isinstance(value.get("shape"), dict)
        and value.get("identity_version", "spec1") == "spec1"
    ]


def import_answers(
    reader: RepoReader, globs: Sequence[str]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Route 5's answer to `{"import": <definition>}` for each identity version 1 definition
    the files `globs` match hold (`v1_definitions`), and the manifest's `imports` entry.

    Each answer is the one `definitions.imported_definition` gives, the import route 5 runs,
    under the packaged rules (`runtime.runtime_rules`), for a store whose id map and held
    records have no entry for the version 1 id, so a definition that imports answers `201`
    with a new dataset. The file keys each answer by version 1 id: `status` and `dataset`,
    the id of the dataset it stores, or `status` and `code` the problem's. `datasets` holds
    the canonical definition of each dataset once, the `definition` of its route 6 body. A
    definition whose version 1 id the identity core cannot compute is listed under `invalid`
    by `source` and `pointer`, with `status` and `code`. The manifest entry lists the files
    that hold a definition, the matched files that cannot be read as JSON (`unreadable`), and
    counts the answers, `imported` and each problem code."""
    _engine()
    from dfo_apis.contract import code_rules
    from dfo_apis.stores.specs.runtime import runtime_rules
    from dfo_apis.v2.definitions import imported_definition, v1_id
    from dfo_apis.v2.problems import ProblemError

    rules = runtime_rules()
    answers: dict[str, dict[str, Any]] = {}
    datasets: dict[str, Any] = {}
    invalid: list[dict[str, Any]] = []
    unreadable: dict[str, str] = {}
    sources: set[str] = set()
    done: set[str] = set()
    for glob in globs:
        paths = reader.paths(glob)
        for path, document in reader.documents(paths, {"reader": "json"}).items():
            if isinstance(document, Unreadable):
                unreadable[path] = document.detail
                continue
            for pointer, definition in v1_definitions(document):
                sources.add(path)
                key = json.dumps(definition, sort_keys=True, separators=(",", ":"))
                try:
                    old_id = v1_id(definition)
                except ProblemError as exc:
                    status = code_rules()[exc.code].status
                    invalid.append(
                        {"source": path, "pointer": pointer, "status": status, "code": exc.code}
                    )
                    continue
                if key in done:
                    continue
                done.add(key)
                try:
                    _, dataset_id, canonical = imported_definition(definition, rules=rules)
                except ProblemError as exc:
                    answer: dict[str, Any] = {
                        "status": code_rules()[exc.code].status,
                        "code": exc.code,
                    }
                else:
                    answer = {"status": 201, "dataset": dataset_id}
                    datasets[dataset_id] = json.loads(canonical)
                if answers.setdefault(old_id, answer) != answer:
                    raise ValueError(f"{old_id}: two definitions of one id import differently")
    invalid.sort(key=lambda row: (row["source"], row["pointer"]))
    imports = {
        "format": IMPORTS_FORMAT,
        "contract_sha256": contract_sha256(),
        "imports": dict(sorted(answers.items())),
        "datasets": dict(sorted(datasets.items())),
        "invalid": invalid,
    }
    counts = Counter(a.get("code", "imported") for a in answers.values())
    counts.update(row["code"] for row in invalid)
    entry: dict[str, Any] = {"file": IMPORTS_NAME, "globs": list(globs), "sources": sorted(sources)}
    if unreadable:
        entry["unreadable"] = [
            {"source": path, "detail": detail} for path, detail in sorted(unreadable.items())
        ]
    return imports, entry | {"counts": dict(sorted(counts.items()))}


# ---------------------------------------------------------------- equality


@dataclass(frozen=True, slots=True)
class Pair:
    """One valid pair: the v2 answer's file name, the v1 envelope, the v2 answer, the
    parsed v1 response, and the route 7 pages the replay read for it (`route_7_calls`), each
    `{"part", "role", "currency", "status", "items"}`, or None where no route 7 was called."""

    id: str
    v1: dict[str, Any]
    v2: dict[str, Any]
    response: Any
    route_7: Sequence[Mapping[str, Any]] | None = None
    reasks: Sequence[Mapping[str, Any]] | None = None


def _equality() -> Any:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from scripts import consumer_equality

    return consumer_equality


def _replay() -> Any:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from scripts import replay_v1_v2

    return replay_v1_v2


class UnapprovedDifferences(Exception):
    """Pairs of consumer `consumer` differ in ways no approved entry covers, one line each."""

    def __init__(self, consumer: str, lines: Sequence[str]) -> None:
        super().__init__(f"{consumer}: {len(lines)} unapproved differences")
        self.consumer = consumer
        self.lines = list(lines)


@dataclass(frozen=True, slots=True)
class JudgedPairs:
    """The approved row differences and the keys that may differ, by v2 file name, the
    reasons of the entries they cite, and one line per difference no entry approves."""

    differences: dict[str, list[dict[str, Any]]]
    may_differ: dict[str, list[dict[str, Any]]]
    entries: dict[str, str]
    unapproved: list[str]


def judge_pairs(
    register: Sequence[Mapping[str, str]], pairs: Sequence[Pair], surfaces: Sequence[str]
) -> JudgedPairs:
    """Judge every pair with the replay's judge and approved list, keeping the differences of
    the rows in `register` (the rows the consumer reads), and give each pair's keys that may
    differ on `surfaces`."""
    replay = _replay()
    entries = replay.load_approved()
    reasons = {entry.id: entry.reason for entry in entries}
    members = {row["member"] for row in register}
    unknown = set(surfaces) - set(replay.SURFACES)
    if unknown:
        raise ValueError(f"no consumer surface {' '.join(sorted(unknown))!r}")

    differences: dict[str, list[dict[str, Any]]] = {}
    may_differ: dict[str, list[dict[str, Any]]] = {}
    used: set[str] = set()
    unapproved: list[str] = []
    for pair in pairs:
        judged = replay.judge(pair.v1, pair.v2, entries, reasks=pair.reasks)
        approved = [d for d in judged.approved if d["name"] in members]
        used.update(d["entry"] for d in approved)
        if approved:
            differences[pair.id] = approved
        keys = (
            replay.may_differ(pair.v1, pair.v2, entries, surfaces, reasks=pair.reasks)
            if surfaces
            else []
        )
        for part in keys:
            for sides in part.values():
                used.update(sides["v1_only"].values(), sides["v2_only"].values())
        if any(keys):
            may_differ[pair.id] = keys
        unapproved += [
            f"{pair.id}: {d['kind']} {d['name']} part {d['part']}"
            for d in judged.unapproved
            if d["name"] in members
        ]
    return JudgedPairs(differences, may_differ, {i: reasons[i] for i in sorted(used)}, unapproved)


def unused_surface_entries(used: Collection[str], surfaces: Collection[str]) -> list[str]:
    """The surface entries of the approved list that name one of `surfaces` and are not in
    `used`, the entries the consumers' `equality.json` files cite: each a licence no
    consumer fixture applies."""
    return sorted(
        entry.id
        for entry in _replay().load_approved()
        if entry.kind == "surface" and set(entry.names) & set(surfaces) and entry.id not in used
    )


def approved_list_sha256() -> str:
    """The sha256 of the approved list, `scripts/v1_v2_approved_differences.csv`."""
    return hashlib.sha256(_replay().APPROVED.read_bytes()).hexdigest()


def register_rows(readers: Sequence[str]) -> list[dict[str, str]]:
    """The register rows a consumer with these reader names reads, in register order."""
    wanted = set(readers)
    return [r for r in _equality().load_register() if wanted & set(r["read_by"].split())]


def contract_sha256() -> str:
    """The sha256 of the packaged contract, `src/dfo_apis/v2/openapi.json`, every answer is
    validated against."""
    return hashlib.sha256(
        (REPO_ROOT / "src" / "dfo_apis" / "v2" / "openapi.json").read_bytes()
    ).hexdigest()


# The route 7 lists a register row compares, by the v1 menu its v1 paths read.
_ROUTE_7_LISTS = {
    "unit_conversion": "conversion",
    "entity_options": "entity",
    "place_options": "entity",
    "facet_options": "facet",
    "slot_options": "slot",
}

_MENUS = {"entity": "entity_options", "facet": "facet_options", "slot": "slot_options"}
"""The member of a v1 part's resolved spec that holds each menu list."""

_ITEM_KEYS = ("id", "label", "coverage", "rows", "rows_exact", "parent")
"""The members of a route 7 item a v1 option states (`_stated_item`)."""


def route_7_lists(row: Mapping[str, str]) -> frozenset[str]:
    """The route 7 lists register row `row` compares: `conversion` for a v1 path in the unit
    conversion, `entity`, `facet` or `slot` for one in that option menu or its stream event.

    Raises:
        ValueError: when no v1 path of `row` reads one of them.
    """
    lists = frozenset(kind for key, kind in _ROUTE_7_LISTS.items() if key in row["v1_paths"])
    if not lists:
        raise ValueError(f"{row['member']}: no route 7 list holds {row['v1_paths']!r}")
    return lists


def route_7_event_lists(row: Mapping[str, str]) -> frozenset[str]:
    """The menu lists whose stream events register row `row` reads (`event:<list>_options`
    v1 paths) and that the buffered v1 answer also holds, in its parts' resolved specs.
    `event:place_options` has no buffered counterpart, so it names none."""
    events = {
        path.strip().removeprefix("event:").split(":", 1)[0]
        for path in row["v1_paths"].split()
        if path.strip().startswith("event:")
    }
    return frozenset(kind for kind, member in _MENUS.items() if member in events)


@dataclass(frozen=True, slots=True)
class Route7Call:
    """One route 7 read the judge needs: `role` (with `currency` for `base_year`) on the
    dataset route 4 answered for v1 part `part`."""

    part: int
    dataset: str
    role: str
    currency: str | None = None


def route_7_calls(v1: Mapping[str, Any], v2: Mapping[str, Any]) -> list[Route7Call]:
    """The route 7 reads that judge the option menus each v1 part prefetched, once each, in
    part order: for every part whose v2 counterpart states a dataset, the role of each facet,
    constraint-slot and entity menu (`provider` for `origin`, `recipient` for
    `destination`), and with a unit conversion `currency` and `base_year` for each of its
    currencies. A part route 4 answered with no dataset has no route 7 to call; its answer
    rows judge it."""
    from dfo_apis.stores.specs.definition import ROLES
    from dfo_apis.v2.options import FACET_ROLES

    facets = {axis: role for role, axis in FACET_ROLES.items()}
    v2_parts = v2.get("parts") or []
    calls: list[Route7Call] = []
    for index, raw in enumerate(v1.get("parts") or []):
        dataset = _v2_dataset(v2_parts, index)
        resolved = (raw.get("spec") or {}).get("resolved") or {}
        if dataset is None or not resolved:
            continue
        roles = [facets.get(m.get("axis")) for m in resolved.get("facet_options") or []]
        roles += [_slot_role(m) for m in resolved.get("slot_options") or []]
        roles += [ROLES.get(m.get("role") or "") for m in resolved.get("entity_options") or []]
        calls += [
            Route7Call(index, dataset, role)
            for role in dict.fromkeys(r for r in roles if r is not None)
        ]
        if conversion := resolved.get("unit_conversion"):
            calls.append(Route7Call(index, dataset, "currency"))
            calls += [
                Route7Call(index, dataset, "base_year", c["code"])
                for c in conversion.get("currencies") or []
            ]
    return calls


def _v2_dataset(v2_parts: Sequence[Mapping[str, Any]], index: int) -> str | None:
    part = v2_parts[index] if index < len(v2_parts) else {}
    found = (part.get("dataset") or {}).get("id")
    return found if isinstance(found, str) and found else None


def _slot_role(menu: Mapping[str, Any]) -> str | None:
    return ((menu.get("key") or {}).get("property") or {}).get("ref")


def route_7_outcome(pair: Pair, lists: frozenset[str]) -> str:
    """Whether the route 7 pages the replay read (`Pair.route_7`) list what the v1 parts
    state, judged on `lists` alone (`route_7_lists`).

    For `facet`, `slot` and `entity`, the page of each option menu's role (`route_7_calls`)
    must list the menu's options in order, each item stating the option's id, label and
    coverage, and for a slot its row count, whether that count is exact, and its parent
    (`_stated_item`). An entity page lists only options with data, so a v1 option whose
    coverage finds none is left out of the menu. Each entity action must replace, add or
    remove the named member on the part's dataset. A truncated v1 menu must be the start of
    the page. For `conversion`, the `currency` and `base_year` pages must state the part's
    unit conversion and the edits to each unit (`_conversion_equal`). A page missing for a
    menu, or a problem in place of one, is `different`. A part route 4 answered with no
    dataset is not judged here.

    A `200` page is complete evidence only when route 7 marked it `partial: false`: a menu
    or conversion judged on a page that is partial, or that states no `partial`, is
    `not_evidenced` unless an offered action is wrong or another complete list differs.

    With no pages (`route_7` None, as for a projected fixture, which calls no route 7)
    every list is `not_evidenced`."""
    if pair.route_7 is None:
        return "not_evidenced"
    pages = {
        (page["part"], page["role"], page.get("currency")): page
        for page in pair.route_7
        if isinstance(page, Mapping)
    }
    called = {call.part for call in route_7_calls(pair.v1, pair.v2)}
    outcomes: set[str] = set()
    partial: list[bool] = []
    for index, raw in enumerate(pair.v1.get("parts") or []):
        if index not in called:
            continue
        resolved = (raw.get("spec") or {}).get("resolved") or {}

        def items(role: str | None, currency: str | None = None, part: int = index) -> Any:
            page = pages.get((part, role, currency))
            if page is None or page.get("status") != 200:
                return None
            partial.append(page.get("partial") is not False)
            return page.get("items")

        for kind in ("facet", "slot", "entity"):
            if kind not in lists:
                continue
            for menu in resolved.get(_MENUS[kind]) or []:
                partial.clear()
                role = _menu_role(kind, menu)
                page = items(role)
                if kind == "entity" and page:
                    dataset = _v2_dataset(pair.v2["parts"], index)
                    walk = pages[index, role, None]
                    identity = walk.get("definition") or (raw["spec"].get("definition") or {}).get(
                        "identity"
                    )
                    if not _entity_actions_match(
                        identity,
                        menu,
                        page,
                        dataset,
                        role,
                        refused=set(walk.get("refused_members", [])),
                        partial=any(partial),
                    ):
                        return "different"
                if any(partial):
                    outcomes.add("not_evidenced")
                    continue
                stated = [
                    _stated_item(o, with_counts=kind == "slot")
                    for o in menu.get("options") or []
                    if kind != "entity" or (o.get("coverage") or {}).get("has_data") is not False
                ]
                served = None if page is None else [_page_item(i) for i in page]
                if served is not None and menu.get("truncated"):
                    served = served[: len(stated)]
                if served and kind == "entity" and role in {"provider", "recipient"}:
                    # The v1 menu often omits the years. Validate the v2 span above
                    # and compare the years only when v1 gave a window.
                    for old, new in zip(stated, served, strict=False):
                        if "coverage" not in old:
                            new.pop("coverage", None)
                outcomes.add("equal" if served == stated else "different")
        if "conversion" in lists and (conversion := resolved.get("unit_conversion")):
            partial.clear()
            walk = pages.get((index, "currency", None)) or {}
            equal = _conversion_equal(
                conversion,
                items,
                dataset=_v2_dataset(pair.v2["parts"], index),
                base=_public_base(
                    walk.get("definition") or (raw["spec"].get("definition") or {}).get("identity")
                ),
            )
            outcomes.add("not_evidenced" if any(partial) else "equal" if equal else "different")
    if "different" in outcomes:
        return "different"
    return "equal" if outcomes == {"equal"} else "not_evidenced"


def _entity_actions_match(
    identity: Mapping[str, Any] | None,
    menu: Mapping[str, Any],
    page: Sequence[Mapping[str, Any]],
    dataset: str | None,
    role: str | None,
    *,
    refused: set[str],
    partial: bool,
) -> bool:
    """Check selection and the website's toggle against the dataset route 4 wrote.
    Older replays only have the v1 identity. Route 7 supplies years for every
    provider and recipient, even when v1 did not. Place coverage can be unknown."""
    from dfo_apis.stores.specs.runtime import runtime_rules
    from dfo_apis.v2.edits import edited_definition
    from dfo_apis.v2.problems import ProblemError

    if not partial and role in {"provider", "recipient"}:
        for item in page:
            span = item.get("coverage")
            if not isinstance(span, Mapping):
                return False
            start, end = span.get("from"), span.get("to")
            if type(start) is not int or type(end) is not int or start > end:
                return False

    covered = {
        _stated_item(option, with_counts=False)["id"]
        for option in menu.get("options") or []
        if (option.get("coverage") or {}).get("has_data")
    }
    base = _public_base(identity)
    if not base or not dataset or not role:
        return all(
            (partial or (item.get("id") not in covered and "coverage" not in item))
            and not item.get("edits")
            for item in page
        )
    members = set(base.get("roles", {}).get(role, []))
    rules = runtime_rules()

    def binding(refs: list[str]) -> dict[str, Any]:
        edit: dict[str, Any] = {"base": dataset, "set": {"roles": {role: refs}}}
        if role in base.get("open_roles", []):
            edit["clear"] = [f"open_roles.{role}"]
        return edit

    for item in page:
        ref = item.get("id")
        if not isinstance(ref, str):
            return False
        member = rules.aliases.get(ref, ref)
        expected = {"set": binding([ref])}
        if member not in members:
            expected["add"] = binding(sorted(members | {member}))
        elif len(members) > 1:
            expected["remove"] = binding(sorted(members - {member}))
        offered = {offer["change"]: offer["edit"] for offer in item.get("edits", [])}
        if any(expected.get(change) != edit for change, edit in offered.items()):
            return False
        required = not partial and (ref in covered or "coverage" in item or bool(offered))
        for change, edit in expected.items():
            if not required and change not in offered:
                continue
            refs = edit["set"]["roles"][role]
            eligible = not any(rules.aliases.get(r, r) in refused for r in refs)
            if eligible:
                try:
                    edited_definition(base, edit, base_id=dataset, rules=rules)
                except ProblemError:
                    eligible = False
            if eligible != (change in offered):
                return False
    return True


def _public_base(identity: Mapping[str, Any] | None) -> Mapping[str, Any] | None:
    """The public definition an edit of the dataset `identity` defines applies to."""
    from dfo_apis.v2.answer.edits import public_of

    # Route 4 already stored the canonical public definition. Revalidating it
    # through the live registry would depend on the mint switch during replay.
    if not identity or identity.get("identity_version") == 2:
        return identity
    return public_of(identity)


def _menu_role(kind: str, menu: Mapping[str, Any]) -> str | None:
    """The route 7 role of a v1 menu of `kind`."""
    from dfo_apis.stores.specs.definition import ROLES
    from dfo_apis.v2.options import FACET_ROLES

    if kind == "facet":
        return next((r for r, axis in FACET_ROLES.items() if axis == menu.get("axis")), None)
    if kind == "slot":
        return _slot_role(menu)
    return ROLES.get(menu.get("role") or "")


def _page_item(item: Mapping[str, Any]) -> dict[str, Any]:
    """A route 7 item's members a v1 option states, without its edits and `active`."""
    return {key: item[key] for key in _ITEM_KEYS if key in item}


def _stated_item(option: Mapping[str, Any], *, with_counts: bool) -> dict[str, Any]:
    """The route 7 item a v1 option states: `id` and `label` from its node, `coverage` from
    its coverage window, and with `with_counts` (a constraint slot's option) `rows`,
    `rows_exact` and `parent`, each where the option states it."""
    ref = (option.get("value") or {}).get("ref") or {}
    item: dict[str, Any] = {"id": ref.get("ref"), "label": ref.get("label")}
    coverage = option.get("coverage") or {}
    if coverage.get("window") is not None:
        window = coverage["window"]
        low, high = window.get("start_year"), window.get("end_year")
        item["coverage"] = None if low is None or high is None else {"from": low, "to": high}
    if with_counts:
        for key, member in (
            ("rows", "served_rows"),
            ("rows_exact", "served_rows_exact"),
            ("parent", "parent"),
        ):
            if option.get(member) is not None:
                item[key] = option[member]
    return item


def _conversion_equal(
    conversion: Mapping[str, Any],
    items: Callable[..., Sequence[Mapping[str, Any]] | None],
    *,
    dataset: str | None,
    base: Mapping[str, Any] | None,
) -> bool:
    """Whether route 7's `currency` page lists each currency of the v1 part's
    `unit_conversion` in order, with its noun as label, its current and constant years as
    coverage, its base years, the default base year within them, and the roles whose national
    currency it is, and whether each currency's `base_year` page lists its base years.
    v1 states no edits, so each price basis and base year is held to the edit of `dataset`,
    whose public definition is `base`, that states its unit (`_unit_edit_matches`).
    `items(role, currency)` gives a page's items, or None where route 7 served none."""
    from dfo_apis.stores.specs.definition import ROLES

    def span(window: Mapping[str, Any] | None) -> dict[str, int] | None:
        low, high = (window or {}).get("start_year"), (window or {}).get("end_year")
        return None if low is None or high is None else {"from": low, "to": high}

    roles: dict[str, list[str]] = {}
    for role, code in (conversion.get("role_currencies") or {}).items():
        roles.setdefault(code, []).append(ROLES[role])
    default = conversion["default_base_year"]
    served_items = items("currency")
    currencies = conversion.get("currencies") or []
    if served_items is None or [item["id"] for item in served_items] != [
        c["code"] for c in currencies
    ]:
        return False
    for item, currency in zip(served_items, currencies, strict=True):
        low, high = currency.get("base_year_min"), currency.get("base_year_max")
        constant = None
        if span(currency.get("constant_years")) and low is not None and high is not None:
            constant = {
                "coverage": span(currency.get("constant_years")),
                "base_years": [{"from": low, "to": high}],
                "base_year": min(max(default, low), high),
            }
        current = span(currency.get("current_years"))
        stated = {
            "label": currency.get("noun"),
            "roles": sorted(roles.get(currency["code"], [])) or None,
            "current": {"coverage": current} if current else None,
            "constant": constant,
        }
        # v1 states neither the unit in force nor an edit: `active` is left out, and the
        # `edits` are judged below.
        served = {key: _v1_members(item.get(key)) for key in stated}
        if served != stated:
            return False
        years = items("base_year", currency["code"])
        expected = [] if low is None or high is None else list(range(low, high + 1))
        if years is None or [int(year["id"]) for year in years] != expected:
            return False
        at_constant = {"currency": currency["code"], "prices": "constant"}
        units = [(year["edits"], at_constant | {"base_year": int(year["id"])}) for year in years]
        by_prices = {
            prices: [offer for offer in item["edits"] if offer["prices"] == prices]
            for prices in ("current", "constant")
        }
        if current:
            at_current = {"currency": currency["code"], "prices": "current"}
            units.append((by_prices["current"], at_current))
        if constant:
            base_year = {"base_year": constant["base_year"]}
            units.append((by_prices["constant"], at_constant | base_year))
        if not all(_unit_edit_matches(o, unit, dataset=dataset, base=base) for o, unit in units):
            return False
    return True


def _unit_edit_matches(
    offers: Sequence[Mapping[str, Any]],
    unit: Mapping[str, Any],
    *,
    dataset: str | None,
    base: Mapping[str, Any] | None,
) -> bool:
    """Whether `offers` is the edit of `dataset` that states `unit`, or rightly empty: with
    no public definition `base`, for the unit `base` states, or where route 5 refuses it."""
    from dfo_apis.stores.specs.runtime import runtime_rules
    from dfo_apis.v2.edits import edited_definition
    from dfo_apis.v2.problems import ProblemError

    stated = base is not None and base.get("unit") == unit
    edit = {"base": dataset, "set": {"unit": unit}}
    if offers:
        return [offer["edit"] for offer in offers] == [edit] and not stated
    if base is None or dataset is None or stated:
        return True
    try:
        edited_id, _ = edited_definition(base, edit, base_id=dataset, rules=runtime_rules())
    except ProblemError:
        return True
    return edited_id == dataset


def _v1_members(value: Any) -> Any:
    """`value` without `active`, which v1 does not state, where it is a mapping."""
    if isinstance(value, Mapping):
        return {key: member for key, member in value.items() if key != "active"}
    return value


def equality_counts(register: Sequence[Mapping[str, str]], pairs: Sequence[Pair]) -> dict[str, Any]:
    """Per register row: on every valid pair, equal, different or not evidenced, with the
    pair ids of the differences; for a row with no answer path or a blocked one, the pairs
    whose v1 side holds the member."""
    eq = _equality()
    out: dict[str, Any] = {}
    for row in register:
        counts: dict[str, Any] = {}
        if row["blocked"] or not row["v2_path"]:
            counts["v1_present"] = sum(eq.v1_holds(row, p.v1) for p in pairs)
            out[row["member"]] = counts
            continue
        tally: Counter[str] = Counter()
        different: list[str] = []
        for pair in pairs:
            if row["v2_path"] == eq.ROUTE_7:
                result, text_differs = (
                    route_7_outcome(pair, route_7_lists(row))
                    if eq.v1_holds(row, pair.v1)
                    else "not_evidenced",
                    False,
                )
            else:
                result, text_differs = eq.outcome(row, pair.v1, pair.v2)
            tally[result] += 1
            tally["text_differs"] += text_differs
            if result == "different":
                different.append(pair.id)
        counts = {k: tally[k] for k in ("equal", "different", "not_evidenced")}
        if tally["text_differs"]:
            counts["text_differs"] = tally["text_differs"]
        if different:
            counts["different_pairs"] = different
        out[row["member"]] = counts
    return out


def _listed(directory: Path) -> set[str]:
    """The files the manifest already in `directory` names, itself included."""
    path = directory / MANIFEST_NAME
    if not path.exists():
        return set()
    manifest = json.loads(path.read_text(encoding="utf-8"))
    imports = {manifest["imports"]["file"]} if "imports" in manifest else set()
    rows = manifest.get("rows", [])
    return {MANIFEST_NAME, EQUALITY_NAME} | imports | {r["v2"] for r in rows if "v2" in r}


def changes(directory: Path, files: Mapping[str, bytes]) -> list[str]:
    """What writing `files` into `directory` would change, one line per file."""
    out = []
    for file_name, content in sorted(files.items()):
        path = directory / file_name
        if not path.exists():
            out.append(f"new      {path}")
        elif path.read_bytes() != content:
            out.append(f"changed  {path}")
    out += [f"stale    {directory / f}" for f in sorted(_listed(directory) - files.keys())]
    return out


def write(directory: Path, files: Mapping[str, bytes]) -> None:
    """Write `files` into `directory` and remove the files the old manifest lists and these drop."""
    stale = _listed(directory) - files.keys()
    directory.mkdir(parents=True, exist_ok=True)
    for file_name in stale:
        (directory / file_name).unlink(missing_ok=True)
    for file_name, content in files.items():
        (directory / file_name).write_bytes(content)


# ---------------------------------------------------------------- command line


def _pairs(values: Sequence[str] | None, flag: str) -> dict[str, str]:
    out = {}
    for value in values or ():
        key, sep, rest = value.partition("=")
        if not sep or not key or not rest:
            raise SystemExit(f"{flag} takes NAME=VALUE; got {value!r}")
        out[key] = rest
    return out


def apis_commit(*, allow_dirty: bool, echo: Callable[[str], None]) -> str:
    """The commit `REPO_ROOT` is at; `allow_dirty` lets a tree with changes through, with a
    warning, since the fixtures then differ from the commit.

    Raises:
        SystemExit: the tree is dirty and `allow_dirty` is false.
    """

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(REPO_ROOT), *args], check=True, capture_output=True, text=True
        ).stdout.strip()

    commit = git("rev-parse", "HEAD")
    if not git("status", "--porcelain"):
        return commit
    if not allow_dirty:
        raise SystemExit("the apis tree has uncommitted changes; commit them or pass --allow-dirty")
    echo(f"warning: the apis tree has uncommitted changes; fixtures are not exactly {commit}")
    return commit


def summary(name: str, manifest_bytes: bytes) -> str:
    """One consumer's counts by status and its not-projected rows grouped by reason."""
    manifest = json.loads(manifest_bytes)
    rows = manifest["rows"]
    lines = [
        f"{name}: {len(rows)} envelopes, "
        + ", ".join(f"{status} {n}" for status, n in sorted(manifest["counts"].items()))
        + f"; {manifest['unrecorded']} valid hand-written, not judged"
    ]
    reasons = Counter((r["reason"], r["detail"]) for r in rows if r["status"] == "not_projected")
    lines += [f"  {n:4d}  {reason}: {detail}" for (reason, detail), n in sorted(reasons.items())]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None, *, echo: Callable[[str], None] = print) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="the only directory written")
    parser.add_argument("--manifest", type=Path, help="input manifest (default: built in)")
    parser.add_argument("--consumer", action="append", help="consumers to run (default: all)")
    parser.add_argument("--repo", action="append", help="NAME=PATH: a repo's checkout")
    parser.add_argument("--ref", action="append", help="NAME=REF: read the repo at REF")
    parser.add_argument(
        "--catalogue", type=Path, default=DEFAULT_CATALOGUE, help="origin catalogue build dir"
    )
    parser.add_argument(
        "--coverage", type=Path, default=PROJECTION_COVERAGE, help="recorded coverage snapshot dir"
    )
    parser.add_argument("--check", action="store_true", help="exit 1 when any output changes")
    parser.add_argument(
        "--check-producer",
        action="append",
        metavar="NAME=REV",
        help="expect this API commit in the named consumer manifest during --check",
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="generate from an uncommitted apis tree, with a warning",
    )
    args = parser.parse_args(argv)
    if args.check_producer and not args.check:
        parser.error("--check-producer is only valid with --check")

    spec = (
        json.loads(args.manifest.read_text(encoding="utf-8")) if args.manifest else DEFAULT_MANIFEST
    )
    repos = {"apis": str(REPO_ROOT), **_pairs(args.repo, "--repo")}
    refs = _pairs(args.ref, "--ref")
    names = args.consumer or sorted(spec["consumers"])
    unknown = sorted(set(names) - spec["consumers"].keys())
    if unknown:
        raise SystemExit(f"unknown consumers: {', '.join(unknown)}")

    commit = (
        apis_commit(allow_dirty=args.allow_dirty, echo=echo)
        if any(spec["consumers"][name]["repo"] != "apis" for name in names)
        else None
    )
    producers = _pairs(args.check_producer, "--check-producer")
    for name, revision in producers.items():
        if name not in names or spec["consumers"][name]["repo"] == "apis":
            parser.error(f"unexpected --check-producer consumer: {name}")
        producers[name] = subprocess.check_output(
            [
                "git",
                "-C",
                str(REPO_ROOT),
                "rev-parse",
                "--verify",
                "--end-of-options",
                f"{revision}^{{commit}}",
            ],
            text=True,
        ).strip()
        echo(f"Expected {name} fixture producer: {producers[name]}")
    outputs: list[tuple[Path, dict[str, bytes]]] = []
    unapproved: list[str] = []
    used: set[str] = set()
    coverage = projection_coverage(args.coverage)
    with bound_build(args.catalogue, coverage=coverage) as catalogue_build:
        for name in names:
            try:
                files = _outputs(
                    name,
                    spec,
                    repos=repos,
                    refs=refs,
                    build=catalogue_build,
                    commit=producers.get(name, commit),
                )
            except UnapprovedDifferences as exc:
                unapproved += [str(exc), *(f"  {line}" for line in exc.lines)]
                continue
            echo(summary(name, files[MANIFEST_NAME]))
            used.update(json.loads(files[EQUALITY_NAME])["entries"])
            outputs.append((args.out / spec["consumers"][name]["out"], files))
    if unapproved:
        echo("\n".join(unapproved))
        return 1
    # Show stale copies even if a separate approval has no recorded example.
    changed = [line for directory, files in outputs for line in changes(directory, files)]
    if args.check:
        echo("\n".join(changed) if changed else "All projected files match.")
    if args.manifest is None and not args.consumer:
        surfaces = {s for name in names for s in spec["consumers"][name].get("surfaces") or ()}
        if unused := unused_surface_entries(used, surfaces):
            echo(f"surface entries that licensed no key: {', '.join(unused)}")
            return UNUSED_APPROVALS if args.check and not changed else 1
    if args.check:
        return int(bool(changed))
    for directory, files in outputs:
        write(directory, files)
    return 0


def _outputs(
    name: str,
    spec: Mapping[str, Any],
    *,
    repos: Mapping[str, str],
    refs: Mapping[str, str],
    build: str,
    commit: str | None,
) -> dict[str, bytes]:
    """Consumer `name`'s outputs.

    Raises:
        UnapprovedDifferences: a pair differs in a way no approved entry covers.
    """
    release, as_of = spec["release"], date.fromisoformat(spec["as_of"])
    consumer = spec["consumers"][name]
    repo = consumer["repo"]
    if repo not in repos:
        raise SystemExit(f"consumer {name} needs --repo {repo}=PATH")
    reader = RepoReader(Path(repos[repo]), refs.get(repo))
    return consumer_outputs(
        name,
        consumer,
        reader,
        release=release,
        as_of=as_of,
        catalogue_build=build,
        apis_commit=None if repo == "apis" else commit,
    )


if __name__ == "__main__":
    sys.exit(main())
