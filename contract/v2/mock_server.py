"""Fixture-backed mock of the DFO /v2 contract (openapi.yaml) for the contract trial.

Run: python mock_server.py --port 8765 [--capture-bodies]

Every path starts with a world prefix, `/w/<task>-<label>/v2/...`. The task id picks the
fixture in fixtures/, the whole world string keys the state (version reads, jobs, components,
counts), so runs never share state. Hrefs in bodies and Location headers carry the prefix.
Files are served under `/w/<world>/storage/...`, GET only, with a signature over the method.
Every request is appended to runs/<world>/http.jsonl. With --capture-bodies the log also
holds the response headers and the JSON body (validate_mock.py and replay_journeys.py use it).
A request the world has no fixture for answers 501 with code mock_miss.
A fixture with `"apply_edits": true` applies an edit (set, clear or both) to its base definition
when no `set_edits` rule matches, so roles merge by key as the contract design section 5 says. Route 4 answers
the problem named in an `X-Mock-Fault` header (capacity_exhausted or model_unavailable) so a
replay can see the two 503s of journey (i), which the mock has no load or model to cause.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import hmac
import io
import json
import re
import struct
import time
import zipfile
import zlib
from collections import Counter, deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import jsonschema
import yaml
from fastapi import FastAPI, Request
from fastapi.responses import Response
from referencing import Registry, Resource

from dfo_apis.datasets.serving.builds.files import droppable_columns
from dfo_apis.search.models.request import PARSED_MAX_CODE_PARTS
from dfo_apis.search.models.terms.vocab import SCOPE_OPTION_ID_PATTERN
from dfo_apis.stores.specs import runtime
from dfo_apis.stores.specs.v2 import IdentityRules, Taxonomy, prepare_definition

HERE = Path(__file__).resolve().parent
FIXTURES = HERE / "fixtures"
TAXONOMY = Taxonomy.model_validate_json(
    (HERE.parent / "identity-v2/taxonomy.fixture.json").read_bytes()
)
RULES = IdentityRules(baseline=TAXONOMY, working=TAXONOMY, aliases={})
FIXTURE_FAMILIES = frozenset(family.id for family in TAXONOMY.families)


def rules_for(definition: dict) -> IdentityRules:
    """The fixture taxonomy's rules, or the service's packaged rules
    (`runtime.runtime_rules`) for a definition naming a family the fixture does not hold: one
    the offline app served (`scripts/contract_examples.py`)."""
    family = definition.get("family")
    return RULES if family is None or family in FIXTURE_FAMILIES else runtime.runtime_rules()


RUNS = HERE / "runs"
SPEC = yaml.safe_load((HERE / "openapi.yaml").read_text())
SCHEMAS = SPEC["components"]["schemas"]
REGISTRY = SPEC["x-problem-registry"]
REGISTRY["mock_miss"] = {"status": 501, "action": "stop"}
# A derive step its input rules out answers derive_step_invalid, with the reason as cause.
DERIVE_CAUSES = frozenset(REGISTRY["derive_step_invalid"]["causes"])
SCHEMA_REGISTRY = Registry().with_resource(
    "urn:dfo",
    Resource.from_contents({"$schema": "https://json-schema.org/draft/2020-12/schema", **SPEC}),
)
RELEASE = "4dcb3e917e70ff659a37e00d544cb1f6e4086fb9acef3613d10849ccf57aa5f8"
COMMIT = "contract-trial-mock"  # x-dfo-commit, on every response (the contract design section 7)
NOW = datetime(2026, 12, 12, 12, 0, 0)
FRESH_BUILD = timedelta(hours=1)
CACHE = {
    "stored": "public, max-age=86400",
    "short": "public, max-age=0, must-revalidate, s-maxage=60",
    "no-store": "no-store",
}
IDEMPOTENCY_KEY = re.compile(
    SPEC["components"]["parameters"]["IdempotencyKey"]["schema"]["pattern"]
)
COMPONENT_STORED_CACHE = SPEC["components"]["headers"]["ComponentCacheStored"]["schema"]["const"]
SIGNING_KEY = b"contract-trial-storage"
PROBLEM_TYPE = "application/problem+json"
# WWW-Authenticate of a guest or a caller without a token over what it may do (RFC 6750).
BUILDS_CHALLENGE = 'Bearer realm="dfo", error="insufficient_scope", scope="builds"'
COMPONENTS_CHALLENGE = 'Bearer realm="dfo", error="insufficient_scope", scope="components"'
ANON_ROWS, ANY_ROWS, XLSX_ROWS = 300_000, 2_000_000, 1_048_576
ANON_REQUESTS = 150
CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
CAPTURE = False

ID_GRAMMAR = {
    "spec": re.compile(r"^spec_[0-9a-f]{32}$"),
    "cv": re.compile(r"^cv_[0-9a-f]{32}$"),
    "job": re.compile(r"^job_[0-9A-HJKMNP-TV-Z]{26}$"),
    "component": re.compile(r"^comp_[0-9A-HJKMNP-TV-Z]{26}$"),
}


# ------------------------------------------------------------------ helpers


def num(v: Any) -> Any:
    """Whole floats print as integers, as a stored frame would hold them."""
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, float):
        return round(v, 6)
    return v


def iso(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_iso(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ")


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def by_value(obj: Any) -> Any:
    """JSON numbers of one value in one form, so `10.0` and `10` compare equal."""
    if isinstance(obj, float) and obj.is_integer():
        return int(obj)
    if isinstance(obj, dict):
        return {k: by_value(v) for k, v in obj.items()}
    return [by_value(v) for v in obj] if isinstance(obj, list) else obj


def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest_tag(content: bytes) -> str:
    """A component's ETag for a reader other than the owner: the quoted hex digest of the
    response body."""
    return f'"{hashlib.sha256(content).hexdigest()}"'


STATE_HEX = 16
CURATOR_TOKEN = "trial-curator"
REFRESH_PRINCIPAL = "trial-refresh"
ENVELOPE_BYTES = 2 * 1024 * 1024
PAGE_BYTES = 8 * 1024 * 1024
OWNER_TAG = re.compile(rf'"([0-9a-f]{{{STATE_HEX}}})(?:[0-9a-f]{{64}})?"')


def state_part(component: dict) -> str:
    """The stored-state part of the validators of who may write a component: a digest of the id and the count of
    stored writes, which a drawing that changes leaves as it is."""
    seq = component.get("state_seq", 1)
    return sha(f"withdraw|{component['id']}|{seq}")[:STATE_HEX]


def withdrawal_validator(component: dict) -> str:
    """The withdrawal validator, the stored-state part alone as one strong tag."""
    return f'"{state_part(component)}"'


def stored_write(component: dict) -> None:
    """Count one stored write, which moves the stored-state part."""
    component["state_seq"] = component.get("state_seq", 1) + 1


def ulid(prefix: str, seed: str) -> str:
    digest = int(sha(seed), 16)
    tail = "".join(CROCKFORD[(digest >> (5 * i)) & 31] for i in range(22))
    return f"{prefix}01JF{tail}"


def schema_errors(instance: Any, name: str) -> str | None:
    """None when valid, else the JSON pointer of the first offending member."""
    validator = jsonschema.Draft202012Validator(
        {"$ref": f"urn:dfo#/components/schemas/{name}"}, registry=SCHEMA_REGISTRY
    )
    error = jsonschema.exceptions.best_match(_faults(validator.iter_errors(instance)))
    if error is None:
        return None
    return _written_pointer(error)


def _faults(errors: Iterable[jsonschema.ValidationError]) -> list[jsonschema.ValidationError]:
    """`errors` without those that follow from another. A fault in a member that a body shares with
    others (`allOf`) also makes every shared member an unevaluated one."""
    branches: dict[object, list[jsonschema.ValidationError]] = {}
    for error in errors:
        if error.context:
            error.context = _faults(error.context)
        branch = error.relative_schema_path[0] if error.parent is not None else None
        branches.setdefault(branch, []).append(error)
    return [
        error
        for found in branches.values()
        for error in [each for each in found if each.validator != "unevaluatedProperties"] or found
    ]


def _written_pointer(error: jsonschema.ValidationError) -> str:
    """The pointer of the member the caller wrote. `best_match` stops at a `oneOf` or `anyOf`
    whose branches' errors tie in depth, as a derive step's union does, since each other branch
    refuses the step's `op`. When exactly one branch accepts the written `op`, the refusal
    points at the step's member that branch refuses, as the routes do (`/derive/steps/0/period`),
    or, for a member the branch does not declare, at that member."""
    if error.validator not in ("oneOf", "anyOf") or not error.context:
        return pointer_of(error)
    branches: dict[object, list[jsonschema.ValidationError]] = {}
    for sub in error.context:
        branches.setdefault(sub.relative_schema_path[0], []).append(sub)
    written = [
        errors
        for errors in branches.values()
        if not any(sub.validator == "const" and list(sub.relative_path) == ["op"] for sub in errors)
    ]
    if len(written) != 1 or (found := jsonschema.exceptions.best_match(written[0])) is None:
        return pointer_of(error)
    depth = len(error.absolute_path)
    if len(found.absolute_path) == depth:
        return pointer_of(found)
    return pointer_of(error) + f"/{found.absolute_path[depth]}"


def pointer_of(error: jsonschema.ValidationError) -> str:
    path = "".join(f"/{p}" for p in error.absolute_path)
    if error.validator == "additionalProperties" and isinstance(error.instance, dict):
        allowed = set(error.schema.get("properties", {}))
        extra = sorted(set(error.instance) - allowed)
        if extra:
            return f"{path}/{extra[0]}"
    return path


def tiny_png(seed: str) -> bytes:
    """A real 8x8 PNG, its colour taken from the seed."""
    r, g, b = bytes.fromhex(sha(seed)[:6])
    raw = b"".join(b"\x00" + bytes([r, g, b]) * 8 for _ in range(8))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        )

    header = struct.pack(">IIBBBBB", 8, 8, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


# ------------------------------------------------------------------ world state


@dataclass
class World:
    name: str
    task: str
    fixture: dict
    file_cache: dict[tuple[str, str], bytes] = field(default_factory=dict)
    issued_pages: set[tuple[str, str]] = field(default_factory=set)
    reads: Counter = field(default_factory=Counter)
    jobs: dict = field(default_factory=dict)
    built: set = field(default_factory=set)
    stored: set = field(default_factory=set)
    derived: dict = field(default_factory=dict)
    derived_versions: dict = field(default_factory=dict)
    components: dict = field(default_factory=dict)
    cited: set = field(default_factory=set)
    component_seq: int = 0
    creates: dict[tuple[str | None, str], tuple[str, str]] = field(default_factory=dict)
    """(owner, Idempotency-Key) -> (canonical body, component id)."""
    writes: dict[tuple, str] = field(default_factory=dict)
    """(subject, method, component id, If-Match, canonical body) of each stored PATCH and DELETE
    -> the stored-state part it wrote."""
    conflicted: bool = False
    answer_times: deque = field(default_factory=deque)
    answers_today: int = 0
    builds_today: int = 0
    components_today: int = 0
    component_writes: Counter = field(default_factory=Counter)
    """The component writes of each signed-in subject that count by the day."""

    def dataset(self, sid: str) -> dict | None:
        return self.fixture["datasets"].get(sid) or self.derived.get(sid)

    def version(self, vid: str) -> dict | None:
        return self.fixture["versions"].get(vid) or self.derived_versions.get(vid)


WORLDS: dict[str, World] = {}
SHARED_NODES = json.loads((FIXTURES / "nodes.json").read_text())
SERVICE = json.loads((FIXTURES / "service.json").read_text())


def world_for(name: str) -> World | None:
    if name in WORLDS:
        return WORLDS[name]
    task = name.split("-", 1)[0]
    path = FIXTURES / f"{task}.json"
    if not re.fullmatch(r"[A-Z][0-9]{0,2}", task) or not path.exists():
        return None
    WORLDS[name] = World(name=name, task=task, fixture=json.loads(path.read_text()))
    return WORLDS[name]


# ------------------------------------------------------------------ request context


@dataclass
class Ctx:
    world: World
    request: Request
    query: dict
    multi: dict
    body: bytes
    trace_id: str
    log_code: str | None = None

    @property
    def prefix(self) -> str:
        return f"/w/{self.world.name}"

    @property
    def token(self) -> bool:
        headers = self.request.headers
        return "x-api-key" in headers or headers.get("authorization", "").lower().startswith(
            "bearer "
        )

    @property
    def curator(self) -> bool:
        """Whether the token has the `listed` scope, as `Bearer <CURATOR_TOKEN>` has here."""
        sent = self.request.headers.get("authorization", "").partition(" ")
        return self.token and sent[2].strip() == CURATOR_TOKEN

    @property
    def subject(self) -> str | None:
        """Who the token names, the owner of the components it creates."""
        return ("curator_trial" if self.curator else "user_trial") if self.token else None

    def rewrite(self, obj: Any) -> Any:
        """Give every /v2 href the world prefix."""
        if isinstance(obj, dict):
            return {k: self.rewrite(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self.rewrite(v) for v in obj]
        if isinstance(obj, str) and (
            obj == "/v2" or obj.startswith("/v2/") or obj.startswith("/v2?")
        ):
            return self.prefix + obj
        return obj

    def headers(self, cache: str, extra: dict | None = None) -> dict:
        out = {
            "Cache-Control": CACHE[cache],
            "x-dfo-trace-id": self.trace_id,
            "X-Robots-Tag": "noindex",
            "Server-Timing": "total;dur=1",
            "x-dfo-commit": COMMIT,
        }
        for k, v in (extra or {}).items():
            out[k] = (
                self.prefix + v
                if k in ("Location", "Content-Location") and v.startswith("/v2")
                else str(v)
            )
        return out

    def json(
        self,
        body: Any,
        *,
        status: int = 200,
        cache: str = "no-store",
        headers: dict | None = None,
        etag: str | None = None,
        digest: bool = False,
        state: str | None = None,
    ) -> Response:
        """`digest` sets the ETag to the digest of the body sent, as a component read has it,
        after the stored-state part `state` on an owner's response."""
        content = json.dumps(self.rewrite(body), ensure_ascii=False).encode()
        extra = dict(headers or {})
        if digest:
            etag = digest_tag(content)
            if state is not None:
                etag = f'"{state}{etag[1:]}'
            extra["Cache-Control"] = (
                COMPONENT_STORED_CACHE if cache == "stored" else f"{CACHE[cache]}, no-transform"
            )
            if (
                self.request.method == "GET"
                and self.request.headers.get("if-none-match", "").removeprefix("W/") == etag
            ):
                extra["ETag"] = etag
                return Response(status_code=304, headers=self.headers(cache, extra))
        if cache in ("stored", "short"):
            tag = etag or f'"{hashlib.sha256(content).hexdigest()[:20]}"'
            extra["ETag"] = tag
            if self.request.headers.get("if-none-match") == tag:
                return Response(status_code=304, headers=self.headers(cache, extra))
        elif etag:
            extra["ETag"] = etag
            if (
                self.request.method == "GET"
                and self.request.headers.get("if-none-match", "").removeprefix("W/") == etag
            ):
                return Response(status_code=304, headers=self.headers(cache, extra))
        return Response(
            content,
            status_code=status,
            media_type="application/json",
            headers=self.headers(cache, extra),
        )

    def problem(
        self,
        code: str,
        detail: str | None = None,
        *,
        challenge: str = 'Bearer realm="dfo", error="invalid_token"',
        **members: Any,
    ) -> Response:
        """A problem response. `challenge` is the WWW-Authenticate of a 401 (RFC 6750)."""
        if code in DERIVE_CAUSES:
            code, members["cause"] = "derive_step_invalid", code
        reg = REGISTRY.get(code, {"status": 500, "action": "retry"})
        status = members.pop("status", None) or reg["status"]
        body: dict = {
            "type": f"https://developmentfinance.org/codes/{code}",
            "title": code.replace("_", " ").capitalize(),
            "status": status,
            "code": code,
            "action": members.pop("action", None) or reg["action"],
        }
        if detail:
            body["detail"] = detail
        body.update({k: v for k, v in members.items() if v not in (None, [], {})})
        body["trace_id"] = self.trace_id
        extra = {}
        if "current" in body:
            extra.update(
                {"Cache-Control": f"{CACHE['no-store']}, no-transform", "ETag": body["current"]}
            )
        if "retry_after" in body:
            extra["Retry-After"] = str(body["retry_after"])
        if status == 401:
            extra["WWW-Authenticate"] = challenge
        self.log_code = code
        content = json.dumps(self.rewrite(body), ensure_ascii=False).encode()
        return Response(
            content,
            status_code=status,
            media_type=PROBLEM_TYPE,
            headers=self.headers("no-store", extra),
        )

    def miss(self, detail: str) -> Response:
        return self.problem(
            "mock_miss",
            f"The mock has no fixture for this request in world {self.world.name}: {detail}",
        )

    def body_json(self) -> tuple[Any, Response | None]:
        try:
            return json.loads(self.body or b"null"), None
        except json.JSONDecodeError:
            return None, self.problem("request_invalid", "The body is not JSON.", pointer="")


# ------------------------------------------------------------------ facts


def series_of(label: str, points: list[list], unit: str) -> dict:
    pts = [(p, num(v)) for p, v in points]
    first, latest = pts[0], pts[-1]
    lowest = min(pts, key=lambda t: t[1])
    highest = max(pts, key=lambda t: t[1])
    change_value = num(round(latest[1] - first[1], 6))
    change = round((latest[1] - first[1]) / first[1], 3) if first[1] > 0 else None
    return {
        "label": label,
        "unit": unit,
        "first": {"period": first[0], "value": first[1]},
        "latest": {"period": latest[0], "value": latest[1]},
        "lowest": {"period": lowest[0], "value": lowest[1]},
        "highest": {"period": highest[0], "value": highest[1]},
        "change": change,
        "change_value": change_value,
    }


def frame_rows(entry: dict) -> list[dict]:
    return [
        {"period": p, "series": label, "value": num(v)}
        for label, pts in entry["points"].items()
        for p, v in pts
    ]


def csv_text(entry: dict) -> str:
    if entry.get("csv"):
        return entry["csv"]
    lines = ["series,time_period,value,unit,provenance"]
    for row in frame_rows(entry):
        label = '"' + row["series"].replace('"', '""') + '"'
        lines.append(f"{label},{row['period']},{row['value']},{entry['unit']},{entry['source']}")
    return "\n".join(lines) + "\n"


def stored_definition(ds: dict) -> dict:
    if "derive" in ds:
        return {"identity_version": 2, **ds["derive"]}
    return ds["definition"]


def file_bytes(world: World, vid: str, entry: dict, fmt: str) -> bytes:
    key = (vid, fmt)
    # A bundle carries the dataset's own restore document, even for shared row bytes.
    if fmt == "frame":
        # The world has one table of a version's rows, so its two Parquet files are one.
        return file_bytes(world, vid, entry, "parquet")
    if fmt != "bundle" and key in world.file_cache:
        return world.file_cache[key]
    rows = frame_rows(entry)
    if fmt == "csv":
        data = csv_text(entry).encode()
    elif fmt == "parquet":
        import pyarrow as pa
        import pyarrow.parquet as pq

        table = pa.table(
            {
                "series": [r["series"] for r in rows],
                "time_period": [r["period"] for r in rows],
                "value": [float(r["value"]) for r in rows],
            }
        )
        buf = io.BytesIO()
        pq.write_table(table, buf)
        data = buf.getvalue()
    elif fmt == "xlsx":
        from openpyxl import Workbook

        book = Workbook()
        sheet = book.active
        sheet.append(["series", "time_period", "value", "unit", "provenance"])
        for r in rows:
            sheet.append([r["series"], r["period"], r["value"], entry["unit"], entry["source"]])
        buf = io.BytesIO()
        book.save(buf)
        data = buf.getvalue()
    else:  # bundle
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            dataset = world.dataset(entry["dataset"])
            restore = {"id": entry["dataset"], "definition": stored_definition(dataset)}
            # ZipInfo uses a fixed timestamp so repeating a download preserves its digest.
            z.writestr(zipfile.ZipInfo("definition.json"), json.dumps(restore, ensure_ascii=False))
            z.writestr(zipfile.ZipInfo(f"{vid}.csv"), csv_text(entry))
            z.writestr(
                zipfile.ZipInfo("CITATION.cff"), f"cff-version: 1.2.0\ntitle: {entry['sentence']}\n"
            )
            z.writestr(
                zipfile.ZipInfo("SOURCES.md"),
                f"# Sources\n\n- {entry['source']} ({entry['licence']})\n",
            )
            z.writestr(
                zipfile.ZipInfo("datapackage.json"),
                json.dumps({"name": vid, "resources": [{"path": f"{vid}.csv"}]}),
            )
        data = buf.getvalue()
    if fmt != "bundle":
        world.file_cache[key] = data
    return data


def rows_sha256(entry: dict) -> str:
    """The SHA-256 of the canonical row bytes alone, so it ignores ids and labels."""
    rows = sorted((r["period"], r["series"], str(r["value"])) for r in frame_rows(entry))
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def data_href(sid: str, vid: str, fmt: str) -> str:
    return f"/v2/datasets/{sid}/versions/{vid}/data?format={fmt}"


def dataset_ref(sid: str) -> dict:
    """A dataset as a response names it (DatasetRef)."""
    return {"id": sid, "href": f"/v2/datasets/{sid}"}


def next_request(
    method: str, href: str, *, body: dict | None = None, body_schema: str | None = None
) -> dict:
    """One `next` item (NextRequest): a POST or PATCH has exactly one of body and body_schema,
    and any other method has neither."""
    item: dict = {"method": method, "href": href}
    if method in ("POST", "PATCH"):
        if (body is None) == (body_schema is None):
            raise ValueError(f"a next {method} has one of body and body_schema: {href}")
        item.update({"body": body} if body is not None else {"body_schema": body_schema})
    elif body is not None or body_schema is not None:
        raise ValueError(f"a next {method} has no body: {href}")
    return item


# A dataset the caller writes, as dataset_unknown and the facts name it.
STORE_DEFINITION = next_request("POST", "/v2/datasets", body_schema="DatasetCreateRequest")


def wire_rows(world: World, entry: dict) -> list[dict]:
    """A version's rows as route 11's format=json and a component payload serve them
    (FrameRow): stat_var bare, with its name, the unit's and the source's, each null where the
    world names no such node, beside the line's label."""
    ds = world.dataset(entry["dataset"]) or {}
    definition = ds.get("definition") or {}
    stat_var = definition.get("variable") or (definition.get("shape") or {}).get(
        "measure", "Derived_Value"
    )
    stat_var = stat_var.removeprefix("dcid:")
    labels = world.fixture.get("labels", {})
    return [
        {
            "stat_var": stat_var,
            "stat_var_label": labels.get(stat_var),
            "time_period": r["period"],
            "value": r["value"],
            "unit": entry["unit"],
            "provenance": entry["source"],
            "unit_label": labels.get(entry["unit"]),
            "provenance_label": labels.get(entry["source"]),
            "series": r["series"],
        }
        for r in frame_rows(entry)
    ]


def files_of(world: World, vid: str, entry: dict) -> dict:
    """The version's files by format (Files)."""
    sid, rows = entry["dataset"], frame_rows(entry)
    declared = entry.get("rows", len(rows))
    files: dict = {}
    # Every version with a Parquet file has the canonical frame it is written from.
    formats = [*entry["files"], *(["frame"] if "parquet" in entry["files"] else [])]
    for fmt in formats:
        if fmt in ("csv", "parquet", "frame"):
            data = file_bytes(world, vid, entry, fmt)
            files[fmt] = {
                "href": data_href(sid, vid, fmt),
                # A world may declare more rows than its fixture holds. The size follows the declared count.
                "bytes": len(data) * max(1, declared // max(1, len(rows))),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        else:
            files[fmt] = {"href": data_href(sid, vid, fmt)}
    # Every file has a state. A fresh build writes its xlsx after a few reads.
    recent = NOW - parse_iso(entry["built_at"]) <= FRESH_BUILD
    for fmt, f in files.items():
        pending = (
            fmt == "xlsx" and recent and world.reads[vid] < entry.get("xlsx_ready_after_reads", 0)
        )
        f["state"] = "pending" if pending else "stored"
        if pending:
            f["ready_in"] = 20
    return files


def cite_as(vid: str) -> str:
    """The link to cite a version by."""
    return f"https://developmentfinance.org/v/{vid}"


def facts(world: World, vid: str, entry: dict) -> dict:
    sid = entry["dataset"]
    series = [series_of(label, pts, entry["unit"]) for label, pts in entry["points"].items()]
    periods = sorted({p for pts in entry["points"].values() for p, _ in pts})
    rows = frame_rows(entry)
    coverage = {
        "places": entry.get("places", 1),
        "from": int(periods[0][:4]),
        "to": int(periods[-1][-4:]),
        "series": len(series),
        "rows": entry.get("rows", len(rows)),
        "gaps_known": False,
    }
    if entry.get("held_back"):
        coverage["held_back"] = entry["held_back"]
    out = {
        "id": vid,
        "dataset": dataset_ref(sid),
        "cite_as": cite_as(vid),
        "built_at": entry["built_at"],
        "release": RELEASE,
        "sentence": entry["sentence"],
        "rows_sha256": rows_sha256(entry),
        "coverage": coverage,
        "series": series[:500],
        "series_total": len(series),
        "preview": [
            {"period": r["period"], "place": r["series"], "value": r["value"]} for r in rows[:50]
        ],
        "citation": [
            {"source": entry["source"], "level": entry["level"], "licence": entry["licence"]}
        ],
        "files": files_of(world, vid, entry),
        "dimensions": [{"name": "series", "count": len(series)}],
        "trace": {
            "release": RELEASE,
            "sources": [{"source": entry["source"], "revision": "2026-11", "known_by": "release"}],
            "facets": [],
        },
        "warnings": entry.get("warnings", []),
        "next": [STORE_DEFINITION],
        **retention_of(world, vid, entry),
    }
    if len(series) > 500:
        out["next_page_token"] = "500"
    if entry.get("inputs"):
        out["inputs"] = entry["inputs"]
        if entry.get("resolved_periods"):
            out["resolved_periods"] = entry["resolved_periods"]
    return out


def series_chunk(world: World, vid: str, entry: dict, token: str) -> dict:
    """The series of a version beyond the first 500, as route 10 pages them with page_token."""
    body = facts(world, vid, entry)
    start = int(token)
    series = [series_of(label, pts, entry["unit"]) for label, pts in entry["points"].items()]
    body["series"] = series[start : start + 500]
    if start + 500 < len(series):
        body["next_page_token"] = str(start + 500)
    else:
        body.pop("next_page_token", None)
    return body


def retention_of(world: World, vid: str, entry: dict) -> dict:
    """retention, and expires_at exactly when it is temporary (Retention, RetentionRule). A
    citation makes a version permanent, and it stays when the citation is withdrawn. A
    component keeps the version it draws. The mock's day has no kept versions left for a caller
    without a token, whose component keeps nothing."""
    if entry.get("permanent", False) or vid in world.cited:
        return {"retention": "permanent"}
    held = any(
        c.get("owner")
        and c["revs"][-1].get("drawn_on", {}).get("version") == vid
        and not c.get("withdrawn")
        for c in world.components.values()
    )
    if entry.get("kept", False) or held:
        return {"retention": "kept"}
    return {"retention": "temporary", "expires_at": entry["expires_at"]}


def version_ref(world: World, vid: str, entry: dict) -> dict:
    """The dataset's latest_version and one item of route 9 (VersionRef)."""
    ds = world.dataset(entry["dataset"]) or {}
    return {
        "id": vid,
        "built_at": entry["built_at"],
        "release": RELEASE,
        "stale": bool(ds.get("stale")) and newest_of(world, entry["dataset"]) == vid,
        **retention_of(world, vid, entry),
        "href": f"/v2/datasets/{entry['dataset']}/versions/{vid}",
    }


def newest_of(world: World, sid: str) -> str | None:
    ds = world.dataset(sid)
    if ds is None:
        return None
    if ds.get("newest"):
        return ds["newest"]
    req = ds.get("request", {})
    if sid in world.built and req.get("version"):
        return req["version"]
    return None


# ------------------------------------------------------------------ answers


def matches(entry: dict, text: str) -> bool:
    groups = entry.get("match")
    if not groups:
        return True
    text = text.lower()
    hits = sum(any(w.lower() in text for w in group) for group in groups)
    return hits >= entry.get("min", len(groups))


def rate_limit(ctx: Ctx) -> Response | None:
    world = ctx.world
    now = time.monotonic()
    while world.answer_times and now - world.answer_times[0] > 60:
        world.answer_times.popleft()
    limit = 60 if ctx.token else 20
    if len(world.answer_times) >= limit:
        wait = int(60 - (now - world.answer_times[0])) + 1
        who = "callers with a token" if ctx.token else "callers without a token"
        return ctx.problem("rate_limited", f"{limit} answers a minute for {who}.", retry_after=wait)
    world.answer_times.append(now)
    world.answers_today += 1
    return None


def answer_for(ctx: Ctx, q: str) -> dict | None:
    for entry in ctx.world.fixture["answers"]:
        if matches(entry, q):
            body = copy.deepcopy(entry["answer"])
            return {"release": RELEASE, "question": q, **body}
    return None


def answer_status(parts: list[dict]) -> str:
    """The part status when every part agrees, else `mixed`. Parts keep their own."""
    statuses = {p["status"] for p in parts}
    return statuses.pop() if len(statuses) == 1 else "mixed"


STUDIO_OFFER = {"mode": "offer", "probability": 0.41}


def answer_response(ctx: Ctx, body: dict, *, route: bool = False) -> Response:
    """The answer, buffered or as the five-event stream. `route` is the request's `"route": true`,
    which adds the Studio offer to the answer and to the `interpretation` event."""
    if body["status"] != "declined" and body["status"] != answer_status(body["parts"]):
        raise ValueError(f"answer status {body['status']!r} does not follow its parts")
    if route:
        body = {**body, "route": STUDIO_OFFER}
    if "text/event-stream" not in ctx.request.headers.get("accept", ""):
        return ctx.json(body)
    body = ctx.rewrite(body)
    interpretation: dict = {
        "parts": [
            {"index": p["index"], "question": p.get("question", body["question"])}
            for p in body["parts"]
        ]
    }
    if route:
        interpretation["route"] = STUDIO_OFFER
    events = [
        ("accepted", {"release": RELEASE, "trace_id": ctx.trace_id}),
        ("interpretation", interpretation),
    ]
    events += [("part", p) for p in body["parts"]]
    events.append(("result", body))
    text = "".join(
        f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n" for name, data in events
    )
    return Response(text.encode(), media_type="text/event-stream", headers=ctx.headers("no-store"))


FAULTS = {
    "capacity_exhausted": ("Interpretation capacity is full.", 4),
    "model_unavailable": ("The model that reads questions is unavailable.", 30),
}


def post_answers(ctx: Ctx) -> Response:
    if fault := FAULTS.get(ctx.request.headers.get("x-mock-fault", "")):
        code = ctx.request.headers["x-mock-fault"]
        return ctx.problem(code, fault[0], retry_after=fault[1])
    data, bad = ctx.body_json()
    if bad:
        return bad
    if (pointer := schema_errors(data, "AnswerRequest")) is not None:
        return ctx.problem(
            "request_invalid", "The body does not match the answer request schema.", pointer=pointer
        )
    # `skip_cache` is for first-party callers, and v2 refuses it from any other caller with
    # 403 forbidden. The mock knows only whether a token was sent, not the caller's tier, and
    # serves fixed answers with no cache, so it accepts the flag and ignores it.
    if "base" in data:
        if not ctx.world.dataset(data["base"]):
            return dataset_unknown(ctx, data["base"])
        if limited := rate_limit(ctx):
            return limited
        ds = ctx.world.dataset(data["base"])
        # A dataset route 6 serves without a sentence is described by its id, as route 4 does.
        sentence = ds.get("sentence", data["base"])
        return answer_response(
            ctx,
            {
                "release": RELEASE,
                "question": sentence,
                "status": "definite",
                "parts": [
                    {
                        "index": 0,
                        "status": "definite",
                        "question": sentence,
                        "dataset": {
                            "id": data["base"],
                            "href": f"/v2/datasets/{data['base']}",
                        },
                        "sentence": sentence,
                    }
                ],
                "guides": ["dfo"],
                "as_of": "2026-12-12",
            },
            route=False,
        )
    if limited := rate_limit(ctx):
        return limited
    if "question" in data:
        body = answer_for(ctx, data["question"])
        return (
            answer_response(ctx, body, route=bool(data.get("route")))
            if body
            else ctx.miss(f"no answer matches question={data['question']!r}")
        )
    parts = []
    for i, asked in enumerate(data["parts"]):
        found = next(
            (e for e in ctx.world.fixture.get("part_answers", []) if matches(e, asked["text"])),
            None,
        )
        if found is None:
            single = answer_for(ctx, asked["text"])
            if single is None or len(single["parts"]) != 1:
                return ctx.miss(f"no part answer matches {asked['text']!r}")
            found = {"part": single["parts"][0]}
        parts.append({**copy.deepcopy(found["part"]), "index": i, "question": asked["text"]})
    status = answer_status(parts)
    body = {
        "release": RELEASE,
        "question": " / ".join(p["text"] for p in data["parts"]),
        "status": status,
        "parts": parts,
        "guides": ["dfo"],
        "as_of": "2026-12-12",
    }
    if status == "definite" and len(parts) == 1:
        body["next"] = [
            next_request("POST", f"/v2/datasets/{parts[0]['dataset']['id']}/versions", body={})
        ]
    return answer_response(ctx, body, route=False)


# ------------------------------------------------------------------ datasets


def dataset_unknown(ctx: Ctx, sid: str) -> Response:
    return ctx.problem(
        "dataset_unknown",
        f"No stored definition has the id {sid}. Store the definition again to get the same id.",
        next=[STORE_DEFINITION],
    )


def version_unknown(ctx: Ctx, sid: str, cv: str) -> Response:
    return ctx.problem("version_unknown", f"No version {cv} of {sid}.")


def dataset_body(ctx: Ctx, sid: str) -> dict:
    ds = ctx.world.dataset(sid)
    body: dict = {
        "id": sid,
        "kind": "derived" if "derive" in ds else "base",
        "definition": stored_definition(ds),
    }
    if "sentence" in ds:
        body["sentence"] = ds["sentence"]
    newest = newest_of(ctx.world, sid)
    entry = ctx.world.version(newest) if newest else None
    body["latest_version"] = version_ref(ctx.world, newest, entry) if entry else None
    body["expires_at"] = iso(NOW + timedelta(days=365))
    body["links"] = {
        "versions": f"/v2/datasets/{sid}/versions",
        "options": f"/v2/datasets/{sid}/options",
    }
    return body


def check_spec(ctx: Ctx, sid: str) -> Response | None:
    if not ID_GRAMMAR["spec"].match(sid):
        return ctx.problem("not_found", f"{sid} is not a dataset id (spec_ and 32 hex).")
    if not ctx.world.dataset(sid):
        return dataset_unknown(ctx, sid)
    return None


def get_dataset(ctx: Ctx, id: str) -> Response:
    if bad := check_spec(ctx, id):
        return bad
    return ctx.json(dataset_body(ctx, id), cache="short")


OPTION_ROLES = (
    "provider",
    "recipient",
    "place",
    "source",
    "unit",
    "method",
    "currency",
    "base_year",
)


# The kind of each option (OptionItem); any other role is a constraint slot.
OPTION_KINDS = {
    **dict.fromkeys(("provider", "recipient", "place"), "entity"),
    **dict.fromkeys(("source", "unit", "method"), "facet"),
    "currency": "currency",
    "base_year": "base_year",
}


def get_options(ctx: Ctx, id: str) -> Response:
    if bad := check_spec(ctx, id):
        return bad
    role = ctx.query.get("axis")
    if not role:
        return ctx.problem("request_invalid", "axis is required.", parameter="axis")
    currency = ctx.query.get("currency")
    if role == "base_year" and currency is None:
        return ctx.problem(
            "request_invalid",
            "axis=base_year lists the base years of one currency, named by currency.",
            parameter="currency",
        )
    if role != "base_year" and currency is not None:
        return ctx.problem(
            "request_invalid", "currency goes with axis=base_year only.", parameter="currency"
        )
    ds = ctx.world.dataset(id)
    if "derive" in ds:
        return ctx.problem("not_found", "This dataset kind lists no options yet.")
    options = ds.get("options", {})
    valid = sorted({*OPTION_ROLES, *options})
    if role not in valid:
        return ctx.problem(
            "request_invalid",
            f"axis {role!r} is not one this dataset takes. Use one of: {', '.join(valid)}.",
            parameter="axis",
        )
    # A fixture lists base_year items by currency, as axis=base_year lists one currency's.
    items = options.get(role, {} if role == "base_year" else [])
    if role == "base_year":
        if currency not in items:
            return ctx.problem(
                "request_invalid",
                f"This dataset does not convert to {currency}. axis=currency lists the "
                "currencies it converts to.",
                parameter="currency",
            )
        items = items[currency]
    size = int(ctx.query.get("page_size", 50))
    start = int(ctx.query.get("page_token") or 0)
    kind = OPTION_KINDS.get(role, "slot")
    # No mock read is cut, so every page is complete.
    page: dict = {
        "items": [{"kind": kind, "edits": [], **item} for item in items[start : start + size]],
        "partial": False,
    }
    if start + size < len(items):
        page["next_page_token"] = str(start + size)
    return ctx.json(page, cache="short")


def set_matches(rule: dict, set_: dict) -> bool:
    for path, want in rule.items():
        value: Any = set_
        for key in path.split("."):
            value = value.get(key) if isinstance(value, dict) else None
        if value is None:
            return False
        if want == "*":
            continue
        if isinstance(want, dict) and "min" in want:
            if not isinstance(value, (int, float)) or value < want["min"]:
                return False
        elif value != want:
            return False
    return True


def store(ctx: Ctx, sid: str) -> Response:
    status = 200 if sid in ctx.world.stored else 201
    ctx.world.stored.add(sid)
    headers = {"Location": f"/v2/datasets/{sid}"} if status == 201 else None
    return ctx.json(dataset_body(ctx, sid), status=status, headers=headers)


def post_datasets(ctx: Ctx) -> Response:
    data, bad = ctx.body_json()
    if bad:
        return bad
    if (pointer := schema_errors(data, "DatasetCreateRequest")) is not None:
        return ctx.problem(
            "request_invalid",
            "The body does not match the dataset request schema.",
            pointer=pointer,
        )
    if "definition" in data:
        definition = data["definition"]
        # Scripted trial records predate v2 and have fixed ids. New records use the shared grammar.
        for sid, ds in ctx.world.fixture["datasets"].items():
            if data.get("id", sid) == sid and canonical(ds["definition"]) == canonical(definition):
                return store(ctx, sid)
        try:
            sid, raw = prepare_definition(
                definition, rules=rules_for(definition), supplied_id=data.get("id")
            )
        except ValueError as exc:
            return ctx.problem(
                "request_invalid", str(exc), pointer="/id" if "id" in data else "/definition"
            )
        if not ctx.world.dataset(sid):
            stored = json.loads(raw)
            if "steps" in stored:
                del stored["identity_version"]
                ctx.world.derived[sid] = {
                    "derive": stored,
                    "sentence": "Restored derived dataset.",
                    "request": {"kind": "derive"},
                }
            else:
                ctx.world.derived[sid] = {
                    "definition": stored,
                    "sentence": "Stored dataset.",
                    "request": {"kind": "stored"},
                }
        return store(ctx, sid)
    if "base" in data:
        if not ctx.world.dataset(data["base"]):
            return dataset_unknown(ctx, data["base"])
        for rule in ctx.world.fixture.get("set_edits", []):
            if (
                rule["base"] == data["base"]
                and sorted(rule.get("clear", [])) == sorted(data.get("clear", []))
                and set_matches(rule["match"], data.get("set", {}))
            ):
                if "problem" in rule:
                    p = dict(rule["problem"])
                    return ctx.problem(p.pop("code"), p.pop("detail", None), **p)
                return store(ctx, rule["result"])
        if ctx.world.fixture.get("apply_edits"):
            return store_edit(ctx, data)
        return ctx.miss(f"no edit of {data['base']} matches {canonical(data)}")
    return store_derive(ctx, data["derive"])


def apply_edit(definition: dict, edit: dict) -> dict:
    """The definition after an edit. roles and facets merge by key, window, unit and open_roles
    are replaced whole, and clear returns the paths it names to unstated (the contract design section 5)."""
    out = copy.deepcopy(definition)
    for key, value in edit.get("set", {}).items():
        if key in ("roles", "facets"):
            out.setdefault(key, {}).update(value)
        else:
            out[key] = value
    for path in edit.get("clear", []):
        group, _, name = path.partition(".")
        if group == "open_roles":
            out["open_roles"] = [r for r in out.get("open_roles", []) if r != name]
            if not out["open_roles"]:
                del out["open_roles"]
        else:
            out.get(group, {}).pop(name, None)
            if group in out and not out[group]:
                del out[group]
    return out


def store_edit(ctx: Ctx, edit: dict) -> Response:
    base = ctx.world.dataset(edit["base"])
    if "definition" not in base:
        return ctx.miss("the fixture supports edits of base datasets only")
    definition = apply_edit(base["definition"], edit)
    try:
        sid, raw = prepare_definition(definition, rules=rules_for(definition))
    except ValueError as exc:
        return ctx.problem("request_invalid", str(exc), pointer="/set")
    definition = json.loads(raw)
    if sid not in ctx.world.derived:
        labels = ctx.world.fixture.get("labels", {})
        roles = definition.get("roles", {})
        members = [
            {"id": node_id, "label": labels.get(node_id, node_id.rsplit("/", 1)[-1])}
            for role in ("provider", "recipient", "place")
            for node_id in roles.get(role, [])
        ]
        wording = "; ".join(
            f"{role} {', '.join(i['label'] for i in members if i['id'] in ids)}"
            for role, ids in roles.items()
        )
        ctx.world.derived[sid] = {
            "definition": definition,
            "sentence": f"Edit of {base.get('sentence', edit['base']).rstrip('.')}: {wording}.",
            "request": {"kind": "stored"},
        }
    return store(ctx, sid)


# ------------------------------------------------------------------ derive


OPS_SERVED = {"rank", "growth", "share", "aggregate", "filter"}
COMPARISONS = {
    ">": lambda a, b: a > b,
    ">=": lambda a, b: a >= b,
    "<": lambda a, b: a < b,
    "<=": lambda a, b: a <= b,
    "=": lambda a, b: a == b,
    "!=": lambda a, b: a != b,
}


def check_derive(ctx: Ctx, derive: dict) -> Response | None:
    """Check trial inputs and operations, including definitions restored without a build."""
    names = set(derive["inputs"])
    for inp in derive["inputs"].values():
        sid = inp if isinstance(inp, str) else inp["dataset"]
        if not ctx.world.dataset(sid):
            return dataset_unknown(ctx, sid)
    for i, step in enumerate(derive["steps"]):
        if step.get("input") not in names:
            return ctx.problem(
                "request_invalid",
                f"Step {step['as']} reads {step.get('input')!r}, which is no "
                "input and no earlier step.",
                pointer=f"/derive/steps/{i}/input",
            )
        if step["op"] == "share" and step.get("of") not in names:
            return ctx.problem(
                "request_invalid",
                "share needs `of`, an input or an earlier step.",
                pointer=f"/derive/steps/{i}/of",
            )
        if step["op"] == "aggregate" and step.get("operation", "sum") != "sum":
            return ctx.miss("the mock only computes sums for aggregate")
        if step["op"] not in OPS_SERVED:
            return ctx.miss(
                f"the mock computes rank, growth, share, aggregate and filter, not {step['op']}"
            )
        if step["op"] == "aggregate":
            # These fixtures carry one label per entity, with no hierarchy for rollups.
            by = step["by"]
            if isinstance(by, list) and len(by) == 1:
                by = by[0]
            if not isinstance(by, str):
                return ctx.miss("No hierarchy or multiple role columns in this fixture")
        if step["op"] == "filter":
            where = step["where"]
            column = where["column"]
            if column not in ("series", "period", "value"):
                return ctx.problem(
                    "request_invalid",
                    "Choose series, period or value.",
                    pointer=f"/derive/steps/{i}/where/column",
                )
            if "place_level" in where:
                return ctx.problem(
                    "filter_predicate_type_mismatch",
                    "Keep a level of place, provider or recipient.",
                    pointer=f"/derive/steps/{i}/where",
                )
            numeric = isinstance(where.get("value"), (float, int))
            if numeric != (column == "value"):
                return ctx.problem(
                    "filter_predicate_type_mismatch",
                    "Compare value with a number, or series and period with text codes.",
                    pointer=f"/derive/steps/{i}/where",
                )
        names.add(step["as"])
    return None


def store_derive(ctx: Ctx, derive: dict) -> Response:
    if refusal := check_derive(ctx, derive):
        return refusal
    try:
        sid, raw = prepare_definition({"identity_version": 2, **derive}, rules=RULES)
    except ValueError as exc:
        return ctx.problem("request_invalid", str(exc), pointer="/derive")
    derive = json.loads(raw)
    del derive["identity_version"]
    if sid not in ctx.world.derived:
        ctx.world.derived[sid] = {
            "derive": derive,
            "sentence": derive_sentence(ctx.world, derive),
            "request": {"kind": "derive"},
        }
    return store(ctx, sid)


def filter_matches(where: dict, cell: Any) -> bool:
    if cell is None:
        return False
    if "in" in where:
        return cell in where["in"]
    return COMPARISONS[where["comparison"]](cell, where["value"])


def derive_sentence(world: World, derive: dict) -> str:
    def source(name: str) -> str:
        inp = derive["inputs"].get(name)
        if inp is None:
            return phrases.get(name, name)
        sid = inp if isinstance(inp, str) else inp["dataset"]
        return world.dataset(sid).get("sentence", sid).rstrip(".")

    phrases: dict[str, str] = {}
    for step in derive["steps"]:
        base = source(step["input"])
        op = step["op"]
        if op == "rank":
            word = "Top" if step.get("order", "desc") == "desc" else "Bottom"
            phrase = f"{word} {step.get('limit', 10)} by value, {step.get('period', 'latest')}, of: {base}"
        elif op == "growth":
            how = "Relative change" if step.get("operation") == "relative" else "Change"
            span = step.get("period", {})
            start = span.get("from", "the first year")
            end = span.get("to", "the latest year")
            phrase = f"{how} from {start} to {end} of: {base}"
        elif op == "filter":
            w = step["where"]
            predicate = (
                "in " + ", ".join(w["in"]) if "in" in w else f"{w['comparison']} {w['value']}"
            )
            phrase = f"Rows where {w['column']} {predicate} of: {base}"
        elif op == "share":
            how = "divided by" if step.get("operation") == "quotient" else "as a share of"
            phrase = f"{base}, {how} {source(step['of'])}, in percent"
        else:
            phrase = f"Total of: {base}"
        phrases[step["as"]] = phrase
    return phrases[derive["steps"][-1]["as"]] + "."


def half1(frames: dict[str, dict]) -> tuple[str | None, list[dict]]:
    """The rule half1: the newest period that at least half of the series of every input
    hold, and the series that hold no value at it."""
    held: set[str] | None = None
    for frame in frames.values():
        series = frame["points"]
        counts: dict[str, int] = {}
        for pts in series.values():
            for period in {pt[0] for pt in pts}:
                counts[period] = counts.get(period, 0) + 1
        mine = {period for period, n in counts.items() if 2 * n >= len(series)}
        held = mine if held is None else held & mine
    if not held:
        return None, []
    period = max(held, key=lambda p: (len(p), p))
    left_out = [
        {"input": name, "label": label}
        for name, frame in frames.items()
        for label, pts in frame["points"].items()
        if all(pt[0] != period for pt in pts)
    ]
    return period, left_out


def is_relative(period: Any) -> bool:
    return period == "latest" or (
        isinstance(period, dict) and ("latest" in period or "last" in period)
    )


def point_at(points: list[list], period: Any, anchor: str | None = None) -> list | None:
    """A relative period counts from the tree's anchor when there is one."""
    if not points:
        return None
    if period in (None, "latest"):
        if anchor is None:
            return points[-1]
        period = anchor
    elif isinstance(period, dict) and "latest" in period:
        if anchor is None:
            k = -1 + period["latest"]
            return points[k] if -len(points) <= k else None
        period = str(int(anchor) + period["latest"])
    for p in points:
        if p[0] == str(period):
            return p
    return None


def run_derive(ctx: Ctx, sid: str) -> tuple[dict | None, Response | None]:
    """Compute a derived version entry from its inputs' newest versions."""
    derive = ctx.world.derived[sid]["derive"]
    if refusal := check_derive(ctx, derive):
        return None, refusal
    frames: dict[str, dict] = {}
    inputs: dict[str, str] = {}
    places = 1
    for name, inp in derive["inputs"].items():
        dsid = inp if isinstance(inp, str) else inp["dataset"]
        vid = inp["version"] if isinstance(inp, dict) else newest_of(ctx.world, dsid)
        vid = vid or ctx.world.dataset(dsid).get("request", {}).get("version")
        entry = ctx.world.version(vid) if vid else None
        if entry is None:
            return None, ctx.miss(f"input {name} has no version to build on")
        if entry["dataset"] != dsid:
            return None, version_unknown(ctx, dsid, vid)
        if entry["state"] != "available":
            return None, version_gone(ctx, dsid, vid, entry)
        frames[name] = {
            "roles": ctx.world.dataset(dsid).get("definition", {}).get("open_roles", []),
            "points": entry["points"],
            "unit": entry["unit"],
            "source": entry["source"],
        }
        inputs[name] = vid
        places = max(places, entry.get("places", 1))
    anchor, left_out = half1(frames)
    uses_anchor = False
    for i, step in enumerate(derive["steps"]):
        src = frames[step["input"]]
        op = step["op"]
        if op == "rank":
            uses_anchor |= step.get("period") is None or is_relative(step["period"])
            # RankStep.by selects the metric. Fixture labels already identify each entity.
            if step["by"] != "value":
                return None, ctx.problem(
                    "request_invalid", "Rank by value.", pointer=f"/derive/steps/{i}/by"
                )
            if isinstance(step.get("period"), dict) and "last" in step["period"]:
                return None, ctx.miss(
                    "A multi-period ranking needs an aggregation the fixture does not model."
                )
            scored = []
            for label, pts in src["points"].items():
                if (pt := point_at(pts, step.get("period"), anchor)) is not None:
                    scored.append((label, pt))
            scored.sort(key=lambda t: t[1][1], reverse=step.get("order", "desc") == "desc")
            out = {label: [pt] for label, pt in scored[: step.get("limit", 10)]}
            frames[step["as"]] = {**src, "points": out}
        elif op == "growth":
            out, unit = {}, src["unit"]
            relative = step.get("operation") == "relative"
            span = step.get("period") or {}
            uses_anchor |= is_relative(span.get("from")) or is_relative(span.get("to", "latest"))
            for label, pts in src["points"].items():
                first = point_at(pts, span["from"], anchor) if "from" in span else pts[0]
                last = point_at(pts, span.get("to", "latest"), anchor)
                if first is None or last is None:
                    return None, ctx.problem(
                        "growth_gap_year",
                        f"Missing growth endpoint for {label}.",
                        pointer=f"/derive/steps/{i}/period",
                    )
                if relative and not first[1]:
                    return None, ctx.problem(
                        "non_finite_result",
                        "Relative change requires a nonzero starting value.",
                        pointer=f"/derive/steps/{i}",
                    )
                change = (last[1] - first[1]) / first[1] if relative else last[1] - first[1]
                out[label] = [[last[0], num(round(change, 6))]]
                unit = f"{src['unit']}, {'relative ' if relative else ''}change from {first[0]} to {last[0]}"
            frames[step["as"]] = {**src, "points": out, "unit": "ratio" if relative else unit}
        elif op == "filter":
            where = step["where"]
            column = {"value": 1, "period": 0}.get(where["column"])
            out = {}
            for label, pts in src["points"].items():
                if where["column"] == "series":
                    kept = pts if filter_matches(where, label) else []
                else:
                    kept = [p for p in pts if filter_matches(where, p[column])]
                if kept:
                    out[label] = kept
            frames[step["as"]] = {**src, "points": out}
        elif op == "share":
            of = frames[step["of"]]
            if "by" in step:
                role = step["by"]
                if role not in src["roles"] or role not in of["roles"]:
                    return None, ctx.problem(
                        "request_invalid",
                        "Choose a shared open role for by. To divide by a single "
                        "series without matching labels, omit by and use operation quotient.",
                        pointer=f"/derive/steps/{i}/by",
                    )
                if src["roles"] != [role] or of["roles"] != [role]:
                    return None, ctx.miss("No multi-role matching in this fixture")
            quotient = step.get("operation") == "quotient"
            out = {}
            for label, pts in src["points"].items():
                if label in of["points"]:
                    denominator = of["points"][label]
                elif quotient and len(of["points"]) == 1:
                    denominator = next(iter(of["points"].values()))
                else:
                    break
                d = dict(denominator)
                if any(p not in d for p, _ in pts):
                    break
                if any(not d[p] for p, _ in pts):
                    return None, ctx.miss("No defined share for a zero denominator")
                out[label] = [[p, round(v / d[p] * 100, 4)] for p, v in pts]
            if len(out) != len(src["points"]):
                single = dict(next(iter(of["points"].values()))) if len(of["points"]) == 1 else {}
                if quotient or not all(
                    single.get(period) for pts in src["points"].values() for period, _ in pts
                ):
                    return None, ctx.problem(
                        "share_of_key_unmatched",
                        "Align the series and periods of both inputs, or narrow the denominator "
                        "to one nonzero series covering every requested period.",
                        pointer=f"/derive/steps/{i}",
                    )
                body = copy.deepcopy(derive)
                body["steps"][i]["operation"] = "quotient"
                body["steps"][i].pop("by", None)
                return None, ctx.problem(
                    "share_of_key_unmatched",
                    f"Step {step['as']} could not match every key of {step['input']} to "
                    f"{step['of']}. To divide one by the other, use operation quotient.",
                    pointer=f"/derive/steps/{i}",
                    next=[next_request("POST", "/v2/datasets", body={"derive": body})],
                )
            frames[step["as"]] = {**src, "points": out, "unit": "percent"}
        else:  # aggregate
            by = step["by"]
            role = by[0] if isinstance(by, list) else by
            if role not in src["roles"]:
                return None, ctx.problem(
                    "request_invalid",
                    "Choose an open role from the input.",
                    pointer=f"/derive/steps/{i}/by",
                )
            if len(src["roles"]) != 1:
                return None, ctx.miss("No role mapping for this aggregation")
            # With one label per member there are no other roles to reduce.
            frames[step["as"]] = src
        if not frames[step["as"]]["points"]:
            return None, ctx.problem("population_empty", "The step returned no matching rows.")
    last = frames[derive["steps"][-1]["as"]]
    entry = {
        "dataset": sid,
        "sentence": ctx.world.derived[sid]["sentence"],
        "points": last["points"],
        "unit": last["unit"],
        "source": "DFO (derived)",
        "level": "derived",
        "licence": "as inputs",
        "built_at": iso(NOW),
        "expires_at": iso(NOW + timedelta(days=30)),
        "state": "available",
        "kept": False,
        "places": min(places, len(last["points"])),
        "files": ["csv", "parquet"],
        "inputs": inputs,
    }
    if uses_anchor and anchor is not None:
        entry["resolved_periods"] = {
            "period": anchor,
            "rule": "half1",
            "left_out": left_out,
        }
    identity = [sid, inputs, entry.get("resolved_periods"), last["points"]]
    vid = "cv_" + sha(canonical(identity))[:32]
    ctx.world.derived_versions[vid] = entry
    return {"vid": vid, **entry}, None


# ------------------------------------------------------------------ versions


def prefer_wait(ctx: Ctx, default: int) -> int:
    m = re.match(r"wait=(\d+)", ctx.request.headers.get("prefer", ""))
    return min(int(m.group(1)), 60) if m else default


def version_gone(ctx: Ctx, sid: str, vid: str, entry: dict) -> Response:
    state = entry["state"]
    if state == "expired":
        return ctx.problem(
            "version_expired",
            f"This version expired on {entry['expires_at'][:10]}.",
            next=[next_request("POST", f"/v2/datasets/{sid}/versions", body={"rebuild": vid})],
        )
    if state == "replaced":
        new = entry["replaced_by"]
        return ctx.problem(
            "version_replaced",
            "This version was corrected.",
            next=[next_request("GET", f"/v2/datasets/{sid}/versions/{new}")],
        )
    return ctx.problem("version_withdrawn", "This version was withdrawn. It cannot be served.")


def new_job(ctx: Ctx, sid: str, req: dict, rows: int) -> dict:
    jid = ulid("job_", f"{ctx.world.name}/{sid}/{len(ctx.world.jobs)}")
    job = {
        "id": jid,
        "kind": "build",
        "dataset": sid,
        "status": "running",
        "reads": 0,
        "finish_on_read": req.get("finish_on_read", 2),
        "version": req.get("version"),
        "result_extra": req.get("result_extra", {}),
        "rows_estimated": rows,
        "created_at": iso(NOW),
        "retry_after": req.get("retry_after", 3),
    }
    ctx.world.jobs[jid] = job
    return job


def job_body(world: World, job: dict) -> dict:
    """A job (Job): done on every one, and a succeeded job's result (JobResult)."""
    done = job["status"] == "succeeded"
    share = 1 if done else min(job["reads"] / job["finish_on_read"], 0.9)
    body = {
        "id": job["id"],
        "kind": "build",
        "dataset": dataset_ref(job["dataset"]),
        "status": job["status"],
        "done": done,
        "progress": {
            "rows_written": int(job["rows_estimated"] * share),
            "rows_estimated": job["rows_estimated"] or None,
        },
        "created_at": job["created_at"],
    }
    if done:
        body["result"] = {
            "kind": "version",
            "version": job["version"],
            "files": files_of(world, job["version"], world.version(job["version"])),
            "href": f"/v2/datasets/{job['dataset']}/versions/{job['version']}",
            **job.get("result_extra", {}),
        }
    return body


def job_accepted(ctx: Ctx, job: dict, wait: int) -> Response:
    return ctx.json(
        job_body(ctx.world, job),
        status=202,
        headers={
            "Location": f"/v2/jobs/{job['id']}",
            "Retry-After": job["retry_after"],
            "Preference-Applied": f"wait={wait}",
        },
    )


def rebuild_members(world: World, requested: str, vid: str) -> dict:
    """requested, rows_changed and changed: only a rebuild that lands on another cv_ has them."""
    if requested == vid:
        return {}
    out: dict = {"requested": requested}
    if (old := world.version(requested)) and "points" in old:
        out["rows_changed"] = rows_sha256(old) != rows_sha256(world.version(vid))
    out["changed"] = world.version(vid).get("changed", [])
    return out


def post_versions(ctx: Ctx, id: str) -> Response:
    data, bad = ctx.body_json()
    if bad:
        return bad
    if (pointer := schema_errors(data, "VersionRequest")) is not None:
        return ctx.problem("request_invalid", "Send the JSON body {}.", pointer=pointer)
    if bad := check_spec(ctx, id):
        return bad
    fmt = ctx.query.get("format")
    if fmt is not None and fmt not in ("csv", "parquet", "xlsx", "bundle"):
        return ctx.problem(
            "request_invalid",
            f"format {fmt!r} is not csv, parquet, xlsx or bundle.",
            parameter="format",
        )
    world, ds = ctx.world, ctx.world.dataset(id)
    wait = prefer_wait(ctx, 25)
    req = ds.get("request", {"kind": "stored"})
    rebuild = data.get("rebuild")
    if rebuild and (not world.version(rebuild) or world.version(rebuild)["dataset"] != id):
        return dataset_unknown(ctx, id)
    if rebuild and req.get("version"):
        req = {**req, "result_extra": rebuild_members(world, rebuild, req["version"])}
    world.builds_today += 1
    if req["kind"] == "problem":
        p = dict(req["problem"])
        return ctx.problem(p.pop("code"), p.pop("detail", None), **p)
    rows = ds.get("rows_estimated", 0)
    if rows > ANY_ROWS:
        return ctx.problem(
            "too_many_rows",
            f"This build is about {rows:,} rows. Every build stops at 2,000,000 "
            "rows or 800 source requests.",
        )
    requests = ds.get("requests_estimated", 0)
    over: dict[str, int] = {}
    if rows > ANON_ROWS:
        over |= {"rows_estimated": rows, "cap": ANON_ROWS}
    if requests > ANON_REQUESTS:
        over |= {"requests_estimated": requests, "requests_cap": ANON_REQUESTS}
    if over and not ctx.token:
        return ctx.problem(
            "unauthenticated",
            f"This build is about {rows:,} rows and {requests:,} source requests. A build without a token stops at "
            "300,000 rows or 150 source requests. Sign in on developmentfinance.org and send its token.",
            challenge=BUILDS_CHALLENGE,
            cause="build_over_anonymous_cap",
            params=over,
            next=[STORE_DEFINITION],
        )
    if data.get("priority") == "background":
        # The trial job advances by polling. It can only return a scripted version.
        version = req.get("version") or newest_of(world, id)
        if not version or not world.version(version):
            return ctx.miss("this trial has no background build result for the dataset")
        job = new_job(ctx, id, {**req, "version": version, "finish_on_read": 2}, rows)
        return job_accepted(ctx, job, 0)

    status = 200
    if req["kind"] == "derive":
        entry, bad = run_derive(ctx, id)
        if bad:
            return bad
        vid = entry.pop("vid")
        status = 200 if id in world.built else 201
        world.built.add(id)
    elif req["kind"] == "job" and id not in world.built:
        running = next(
            (
                j
                for j in world.jobs.values()
                if j["dataset"] == id
                and j["status"] == "running"
                and j["result_extra"] == req.get("result_extra", {})
            ),
            None,
        )
        return job_accepted(ctx, running or new_job(ctx, id, req, rows), wait)
    elif req["kind"] == "build" and id not in world.built:
        world.built.add(id)
        vid, status = req["version"], 201
    else:
        vid = newest_of(world, id)
        if vid is None:
            return ctx.miss(f"dataset {id} has no stored version in this world")
    entry = world.version(vid)
    if entry["state"] != "available":
        return version_gone(ctx, id, vid, entry)
    world.reads[vid] += 1
    href = f"/v2/datasets/{id}/versions/{vid}"
    body = {
        **facts(world, vid, entry),
        **(rebuild_members(world, rebuild, vid) if rebuild else {}),
    }
    if fmt:
        return Response(
            status_code=303,
            headers=ctx.headers("no-store", {"Location": f"{href}/data?format={fmt}"}),
        )
    if body.get("next_page_token"):
        world.issued_pages.add((vid, body["next_page_token"]))
    if status == 201:
        return ctx.json(
            body,
            status=201,
            headers={"Location": href, "Preference-Applied": f"wait={wait}"},
        )
    return ctx.json(body, headers={"Content-Location": href})


def list_versions(ctx: Ctx, id: str) -> Response:
    if bad := check_spec(ctx, id):
        return bad
    ds = ctx.world.dataset(id)
    vids = list(ds.get("versions", []))
    vids += [v for v, e in ctx.world.derived_versions.items() if e["dataset"] == id]
    if (
        (req := ds.get("request", {})).get("version")
        and id in ctx.world.built
        and req["version"] not in vids
    ):
        vids.append(req["version"])
    entries = [(v, ctx.world.version(v)) for v in vids]
    entries = [
        (v, e)
        for v, e in entries
        if e
        and e["state"] == "available"
        and (
            v != ds.get("request", {}).get("version")
            or id in ctx.world.built
            or ds.get("newest") == v
        )
    ]
    since = ctx.query.get("since")
    if since:
        base = ctx.world.version(since)
        if base is None:
            return version_unknown(ctx, id, since)
        entries = [(v, e) for v, e in entries if e["built_at"] > base["built_at"]]
    entries.sort(key=lambda t: t[1]["built_at"], reverse=True)
    return ctx.json({"items": [version_ref(ctx.world, v, e) for v, e in entries]}, cache="short")


def version_or_problem(ctx: Ctx, id: str, cv: str) -> tuple[dict | None, Response | None]:
    if not ID_GRAMMAR["spec"].match(id) or not ID_GRAMMAR["cv"].match(cv):
        return None, ctx.problem(
            "not_found", "The dataset or version id does not follow its grammar."
        )
    entry = ctx.world.version(cv)
    if entry is None or entry["dataset"] != id:
        return None, version_unknown(ctx, id, cv)
    if entry["state"] != "available":
        return None, version_gone(ctx, id, cv, entry)
    return entry, None


def get_version(ctx: Ctx, id: str, cv: str) -> Response:
    entry, bad = version_or_problem(ctx, id, cv)
    if bad:
        return bad
    ctx.world.reads[cv] += 1
    token = ctx.query.get("page_token")
    if token is not None and (cv, token) not in ctx.world.issued_pages:
        return ctx.problem(
            "request_invalid", "page_token is not one this version gave.", parameter="page_token"
        )
    body = series_chunk(ctx.world, cv, entry, token) if token else facts(ctx.world, cv, entry)
    if body.get("next_page_token"):
        ctx.world.issued_pages.add((cv, body["next_page_token"]))
    return ctx.json(
        body,
        cache="short",
        etag=digest_tag(canonical(body).encode()),
        headers={"Cache-Tag": cv},
    )


def sign(world: str, name: str, expires: int) -> str:
    return hmac.new(
        SIGNING_KEY, f"GET\n/w/{world}/storage/{name}\n{expires}".encode(), "sha256"
    ).hexdigest()[:32]


def storage_url(ctx: Ctx, name: str) -> str:
    expires = int(time.time()) + 300
    query = urlencode({"expires": expires, "signature": sign(ctx.world.name, name, expires)})
    return f"{ctx.prefix}/storage/{name}?{query}"


def chosen_columns(ctx: Ctx, cv: str, entry: dict, fmt: str, asked: list[str]) -> Response:
    header, *rows = csv.reader(io.StringIO(csv_text(entry)))
    if fmt != "csv" or not set(asked) <= set(header):
        detail = f"columns goes with format=csv and takes {', '.join(header)}."
        return ctx.problem("request_invalid", detail, parameter="columns")
    left_out = droppable_columns(header) - set(asked)
    written = io.StringIO()
    csv.writer(written).writerows(
        [cell for name, cell in zip(header, row, strict=True) if name not in left_out]
        for row in (header, *rows)
    )
    name = f'attachment; filename="{cv}-selected-columns.csv"'
    headers = ctx.headers("no-store", {"Content-Disposition": name})
    return Response(written.getvalue(), media_type="text/csv", headers=headers)


def newest_first(row: dict) -> tuple:
    value = row["value"]
    period = row["time_period"].split("/")
    return period[-1], period[0], value is not None, value or 0


def get_data_file(ctx: Ctx, id: str, cv: str) -> Response:
    entry, bad = version_or_problem(ctx, id, cv)
    if bad:
        return bad
    fmt = ctx.query.get("format", "csv")
    if fmt not in ("csv", "parquet", "frame", "xlsx", "bundle", "json"):
        return ctx.problem("request_invalid", f"format {fmt!r} is not offered.", parameter="format")
    if (columns := ctx.query.get("columns")) is not None:
        return chosen_columns(ctx, cv, entry, fmt, columns.split(","))
    order = ctx.query.get("order", "file")
    if order not in ("file", "newest") or (order != "file" and fmt != "json"):
        return ctx.problem(
            "request_invalid", "order is file, or newest with format=json.", parameter="order"
        )
    if fmt == "json":
        rows = wire_rows(ctx.world, entry)
        if order == "newest":
            rows = sorted(rows, key=newest_first, reverse=True)
        size = min(int(ctx.query.get("page_size", 50)), 500)
        start = int(ctx.query.get("page_token") or 0)
        page: dict = {"items": rows[start : start + size]}
        if start + size < len(rows):
            page["next_page_token"] = str(start + size)
        return ctx.json(page, cache="short")
    total = entry.get("rows", len(frame_rows(entry)))
    if fmt == "xlsx" and total > XLSX_ROWS:
        return ctx.problem(
            "too_many_rows",
            f"This version has {total:,} rows, over the 1,048,576 rows of a sheet.",
            next=[next_request("GET", data_href(id, cv, "parquet"))],
        )
    if fmt == "xlsx" and ctx.world.reads[cv] < entry.get("xlsx_ready_after_reads", 0):
        return ctx.problem(
            "service_unavailable",
            "The xlsx file is still being written.",
            cause="file_pending",
            retry_after=20,
        )
    return Response(
        status_code=302,
        headers=ctx.headers("no-store", {"Location": storage_url(ctx, f"{cv}.{fmt}")}),
    )


# ------------------------------------------------------------------ jobs and nodes


def get_job(ctx: Ctx, id: str) -> Response:
    job = ctx.world.jobs.get(id)
    if not ID_GRAMMAR["job"].match(id) or job is None:
        return ctx.problem("not_found", f"No job has the id {id}.")
    job["reads"] += 1
    if job["status"] == "running" and job["reads"] >= job["finish_on_read"]:
        job["status"] = "succeeded"
        ctx.world.built.add(job["dataset"])
    extra = (
        {"Preference-Applied": f"wait={prefer_wait(ctx, 0)}"}
        if "prefer" in ctx.request.headers
        else None
    )
    return ctx.json(job_body(ctx.world, job), headers=extra)


def node(ctx: Ctx, nid: str) -> dict | None:
    return ctx.world.fixture.get("nodes", {}).get(nid) or SHARED_NODES.get(nid)


def all_nodes(ctx: Ctx) -> dict:
    return {**SHARED_NODES, **ctx.world.fixture.get("nodes", {})}


def short_node(n: dict) -> dict:
    return {k: n[k] for k in ("id", "kind", "label", "origin")}


def get_nodes(ctx: Ctx) -> Response:
    """Route 13 in its three modes: batch by id (NodeBatch), lookup by name (NameLookup) and
    browse by kind (NodePage). An id or name the fixture does not hold is not_held."""
    modes = [m for m in ("id", "name", "kind") if m in ctx.multi]
    if len(modes) != 1:
        return ctx.problem(
            "request_invalid", "Pass exactly one of id, name or kind.", parameter="id"
        )
    mode = modes[0]
    values = ctx.multi[mode]
    if mode == "id":
        items = [
            short_node(n) if (n := node(ctx, v)) else {"id": v, "status": "not_held"}
            for v in values
        ]
        return ctx.json({"mode": "batch", "items": items}, cache="short")
    if mode == "name":
        items = []
        for name in values:
            hits = [n for n in all_nodes(ctx).values() if name.lower() in n["label"].lower()]
            if not hits:
                items.append({"name": name, "status": "not_held"})
            elif len(hits) == 1:
                items.append({"name": name, "status": "found", "node": short_node(hits[0])})
            else:
                items.append(
                    {"name": name, "status": "ambiguous", "choices": [short_node(n) for n in hits]}
                )
        return ctx.json({"mode": "lookup", "items": items}, cache="short")
    kind = values[0]
    if kind == "indicator" and ctx.query.get("format") == "parquet":
        return Response(
            status_code=302,
            headers=ctx.headers("no-store", {"Location": storage_url(ctx, "indicators.parquet")}),
        )
    items = [short_node(n) for n in all_nodes(ctx).values() if n["kind"] == kind]
    return ctx.json({"mode": "browse", "kind": kind, "items": items}, cache="short")


def get_node_detail(ctx: Ctx) -> Response:
    """Route 14 (NodeDetail). An indicator read with place= has the observed years of that
    place as its coverage, and every other read has coverage null."""
    nid = ctx.query.get("id")
    if not nid:
        return ctx.problem("request_invalid", "id is required.", parameter="id")
    n = node(ctx, nid)
    if n is None:
        return ctx.problem("not_found", f"No node has the id {nid}.")
    body = short_node(n)
    if "documentation" in n:
        body["documentation"] = n["documentation"]
    place, span = ctx.query.get("place"), n.get("coverage")
    body["coverage"] = (
        {"place": place, "years": list(range(span["from"], span["to"] + 1)), "complete": True}
        if place and span and n["kind"] == "indicator"
        else None
    )
    if "neighbours" in n:
        body["neighbours"] = n["neighbours"]
    return ctx.json(body, cache="short")


PROJECTIONS = (
    "places",
    "countries",
    "other_states",
    "territories",
    "former_states",
    "institutions",
)


def get_node_members(ctx: Ctx) -> Response:
    nid, relation = ctx.query.get("id"), ctx.query.get("relation")
    if not nid or relation not in ("includes", "child", "code", "variable", "dataset"):
        return ctx.problem(
            "request_invalid", "id and a relation are required.", parameter="relation"
        )
    for name in ("as_of", "projection"):
        if name in ctx.query and relation != "includes":
            return ctx.problem(
                "request_invalid", f"{name} goes with relation=includes only.", parameter=name
            )
    if ctx.query.get("projection", "places") not in PROJECTIONS:
        return ctx.problem(
            "request_invalid", "That projection is not offered.", parameter="projection"
        )
    if "as_of" in ctx.query:
        # No fixture authority records membership dates.
        return ctx.problem(
            "request_invalid",
            "This node's authority records no membership dates.",
            parameter="as_of",
        )
    n = node(ctx, nid)
    if n is None or relation not in n.get("members", {}):
        return ctx.miss(f"node {nid} has no {relation} members in the fixture")
    return ctx.json({"items": n["members"][relation]}, cache="short")


# ------------------------------------------------------------------ components


def component_view(world: World, component: dict, revision: int | None = None) -> dict:
    body = copy.deepcopy(component["revs"][(revision or component["revision"]) - 1])
    pins = body.pop("_pins", {})
    if "source" in body:
        body["source"] = {**body["source"], "dataset": dataset_ref(body["source"]["dataset"])}
    if (drawn := body.get("drawn_on")) and (entry := world.version(drawn["version"])):
        # Retention is read when the component is, as the version's is.
        drawn |= retention_of(world, drawn["version"], entry)
    if body["kind"] == "page":
        body["live"] = has_live_item(world, body.get("items", []), pins)
    body["revisions"] = [
        {"revision": r["revision"], "created_at": r["created_at"]}
        | ({"version": r["drawn_on"]["version"]} if "drawn_on" in r else {})
        for r in component["revs"][: body["revision"]]
    ]
    return body


def draw(ctx: Ctx, req: dict) -> tuple[dict | None, Response | None]:
    """The drawn part of a component: drawn_on, payload, links."""
    src = req.get("source")
    if not src:
        return {}, None
    sid = src["dataset"]
    if not ctx.world.dataset(sid):
        return None, dataset_unknown(ctx, sid)
    vid = src.get("version") or newest_of(ctx.world, sid)
    if vid is None:
        return None, ctx.problem(
            "dataset_unknown",
            f"Dataset {sid} has no stored version to draw on. Get its data first.",
            next=[next_request("POST", f"/v2/datasets/{sid}/versions", body={})],
        )
    entry, bad = version_or_problem(ctx, sid, vid)
    if bad:
        return None, bad
    limit = (req.get("select") or {}).get("limit", 10)
    labels = list(entry["points"])[:limit]
    rows = [r for r in wire_rows(ctx.world, entry) if r["series"] in labels][:50]
    drawn_on = {"version": vid, "since": iso(NOW), "fallback": None}
    return {
        "drawn_on": drawn_on,
        **({} if req.get("kind") == "citation" else {"payload": {"rows": rows}}),
        "links": {"version_data": data_href(sid, vid, "csv")},
        "_expires": entry["expires_at"],
    }, None


def view_refusal(ctx: Ctx, kind: str, data: dict) -> Response | None:
    """The refusal of a view on a kind other than line and bar."""
    fault = view_fault({**data, "kind": kind})
    return ctx.problem(**fault) if fault else None


def layout_refusal(ctx: Ctx, body: dict) -> Response | None:
    """The refusal of a layout on another kind than a page, or that does not match its items."""
    if (layout := body.get("layout")) is None:
        return None
    if body["kind"] != "page":
        return ctx.problem("request_invalid", "Only a page has a layout.", pointer="/layout")
    if len(layout) != len(body.get("items", [])):
        return ctx.problem(
            "request_invalid", "Give the layout one entry per page item.", pointer="/layout"
        )
    return None


def stored(ctx: Ctx, component: dict, **kwargs: Any) -> Response:
    """The answer to a write: the component as stored, without its drawing."""
    view = component_view(ctx.world, component)
    for name in ("payload", "warnings", "links", "cite_as"):
        view.pop(name, None)
    if drawn := view.get("drawn_on"):
        view["drawn_on"] = {name: drawn[name] for name in ("version", "since", "fallback")}
    if component.get("withdrawn"):
        view["withdrawn"] = True
    kwargs["headers"] = {
        "ETag": withdrawal_validator(component),
        "Cache-Control": f"{CACHE['no-store']}, no-transform",
        **kwargs.get("headers", {}),
    }
    return ctx.json(view, **kwargs)


def new_component(ctx: Ctx, data: dict, drawn: dict) -> dict:
    """Store the component `data` asks for, drawn as `drawn`."""
    owner = ctx.subject
    ctx.world.component_seq += 1
    cid = ulid("comp_", f"{ctx.world.name}/{ctx.world.component_seq}")
    expires = drawn.pop("_expires", None)
    body = {
        "id": cid,
        "kind": data["kind"],
        "revision": 1,
        **{
            k: data[k]
            for k in ("view", "title", "text", "source", "select", "items", "layout", "_pins")
            if k in data
        },
        **drawn,
        "published": data.get("published", True),
        "listed": data.get("listed", False),
        "created_at": iso(NOW),
    }
    if data["kind"] != "page":
        body.setdefault("links", {})["image"] = f"/v2/components/{cid}?format=png"
    else:
        body["share_code"] = hashlib.sha256(cid.encode()).hexdigest()[:8]
    if data["kind"] == "citation":
        vid = drawn["drawn_on"]["version"]
        body["cite_as"] = cite_as(vid)
        body["links"]["version"] = f"/v2/datasets/{data['source']['dataset']}/versions/{vid}"
        ctx.world.cited.add(vid)
    if not owner and drawn:
        until = parse_iso(expires)
        body["warnings"] = [
            {
                "code": "not_kept",
                "severity": "info",
                "detail": f"The data shown here is kept until {until.day} {until:%B %Y}.",
                "params": {"version": drawn["drawn_on"]["version"], "expires_at": expires},
            }
        ]
    component = {"id": cid, "owner": owner, "revision": 1, "revs": [body]}
    ctx.world.components[cid] = component
    if not owner:
        ctx.world.components_today += 1
    return component


def post_components(ctx: Ctx) -> Response:
    data, bad = ctx.body_json()
    if bad:
        return bad
    if (pointer := schema_errors(data, "ComponentCreateRequest")) is not None:
        return ctx.problem(
            "request_invalid", "The body does not match the component schema.", pointer=pointer
        )
    if bad := view_refusal(ctx, data["kind"], data) or layout_refusal(ctx, data):
        return bad
    owner = ctx.subject
    if refused := listed_refusal(ctx, data):
        return refused
    citation = data["kind"] == "citation"
    if citation and not owner:
        return ctx.problem(
            "unauthenticated",
            "A citation needs a signed-in caller's token with scope components.",
            challenge=COMPONENTS_CHALLENGE,
        )
    keys = ctx.request.headers.getlist("idempotency-key")
    if len(keys) != 1 or not IDEMPOTENCY_KEY.fullmatch(keys[0]):
        return ctx.problem(
            "request_invalid",
            "Send one Idempotency-Key header of 16 to 128 letters, digits, hyphens or underscores. "
            "Use a new random value for each create, and repeat it when you retry that create.",
        )
    sent = canonical(
        by_value(
            {"published": True} | {k: v for k, v in data.items() if k != "listed" or v is not False}
        )
    )
    # The mock's clock stands still, so a key lasts as long as its component does.
    made_from, made = ctx.world.creates.get((owner, keys[0]), (None, None))
    if made is not None and not ctx.world.components[made].get("withdrawn"):
        if made_from != sent:
            return ctx.problem(
                "idempotency_key_reused",
                "This Idempotency-Key is bound to the other body you sent it with. "
                "Send a new key to create another component.",
            )
        replayed = ctx.world.components[made]
        return stored(ctx, replayed, headers={"Location": f"/v2/components/{made}"})
    public = data.get("published", True)
    drafts, drawings, faults = [], [], {}
    for place, item in enumerate(data.get("items", [])):
        draft, saved, fault = page_draft(ctx, item, public=public)
        if fault is None and isinstance(draft, dict):
            drawn, bad = draw(ctx, draft)
            fault = json.loads(bad.body) if bad else None
            drawings.append(drawn)
        if fault is not None:
            faults[place] = fault
        drafts.append((draft, saved))
    if bad := items_refused(ctx, faults):
        return bad
    inline = sum(isinstance(draft, dict) for draft, _ in drafts)
    if not owner and ctx.world.components_today + inline >= 50:
        return ctx.problem(
            "allowance_exhausted",
            "50 components a day for callers without a token.",
            retry_after=43200,
            params={"allowance": "component_writes"},
        )
    drawn, bad = draw(ctx, data)
    if bad:
        return bad
    if owner and (bad := daily_write(ctx, 1 + len(drawings))):
        return bad
    if "items" in data:
        made_items = iter(drawings)
        items = [
            draft if isinstance(draft, str) else new_component(ctx, draft, next(made_items))["id"]
            for draft, _ in drafts
        ]
        data["items"] = items
        data["_pins"] = {
            item: ctx.world.components[item]["revision"]
            for item, (_, saved) in zip(items, drafts, strict=True)
            if saved
        }
    component = new_component(ctx, data, drawn)
    component["made_items"] = [
        item
        for item, (draft, _) in zip(data.get("items", []), drafts, strict=True)
        if isinstance(draft, dict)
    ]
    cid, body = component["id"], component["revs"][0]
    ctx.world.creates[(owner, keys[0])] = (sent, cid)
    response = stored(ctx, component, status=201, headers={"Location": f"/v2/components/{cid}"})
    if (
        ctx.world.fixture.get("components", {}).get("conflict_once")
        and not ctx.world.conflicted
        and owner
    ):
        # Another session of the same owner revises the component once, so the next PATCH meets 412.
        ctx.world.conflicted = True
        later = {**copy.deepcopy(body), "revision": 2, "text": "Edited in another session."}
        component["revs"].append(later)
        component["revision"] = 2
        stored_write(component)
    return response


def items_refused(ctx: Ctx, faults: dict[int, dict]) -> Response | None:
    """The refusal of a page for the `faults` of its items by place: the first that a repeat would
    not clear, or else the first, with an ItemProblem for each in params.items."""
    if not faults:
        return None
    listed = [
        {
            "pointer": f"/items/{place}{fault.get('pointer', '')}",
            "code": fault["code"],
            "action": REGISTRY[fault["code"]]["action"],
        }
        | {name: fault[name] for name in ("cause", "detail", "params", "next") if name in fault}
        for place, fault in faults.items()
    ]
    lead = next((at for at, item in enumerate(listed) if item["action"] != "retry"), 0)
    fault = [*faults.values()][lead]
    kept = ("code", "detail", "cause", "alternatives", "next")
    return ctx.problem(
        **{name: fault[name] for name in kept if name in fault},
        pointer=listed[lead]["pointer"],
        params={**fault.get("params", {}), "items": listed},
    )


def item_fault(detail: str, **members: str) -> dict:
    """A request_invalid of a page item, as `items_refused` takes it."""
    return {"code": "request_invalid", "detail": detail, **members}


UNPUBLISHED = item_fault("A published page takes only published items.", cause="item_unpublished")


def page_draft(ctx: Ctx, item: str | dict, *, public: bool) -> tuple[str | dict, bool, dict | None]:
    """What an item of a new page is: the id of a component or the draft of one to make, whether
    the page saves it, and the fault of an item that a page, `public` or not, cannot take."""
    if isinstance(item, dict) and "from" not in item:
        draft = {k: v for k, v in item.items() if k != "saved"}
        if public and not draft.get("published", True):
            return draft, False, UNPUBLISHED
        return draft, "saved" in item, view_fault(draft)
    named = item if isinstance(item, str) else item["from"]
    component = ctx.world.components.get(named)
    if (
        component is None
        or component.get("withdrawn")
        or not (component["revs"][-1]["published"] or owns(ctx, component))
    ):
        return named, False, {"code": "not_found", "detail": "A page item is unavailable."}
    body = component["revs"][-1]
    if public and not body["published"]:
        return named, False, UNPUBLISHED
    if isinstance(item, str):
        return named, False, None
    if item["revision"] != component["revision"]:
        fault = item_fault("The item changed. Read it again.", cause="item_changed")
        return named, False, fault
    saved = "saved" in item
    if saved and "drawn_on" not in body and body["kind"] not in {"note", "page"}:
        fault = item_fault("The item has no drawing to save.", cause="item_undrawn")
        return named, False, fault
    own = {"title": "", "text": "", "view": body["kind"], **body}
    stated = {k: item[k] for k in ("title", "text", "view") if k in item}
    if "note" in item:
        stated["text"] = "\n\n".join(part for part in (own["text"], item["note"]) if part)
        if schema_errors(stated["text"], "ComponentText") is not None:
            detail = "The component's text and the note are too long together."
            return named, False, item_fault(detail, pointer="/note")
    changes = {k: v for k, v in stated.items() if v != own[k]}
    if (invalid := schema_errors(changes, "ComponentPatch")) is not None:
        return named, False, item_fault("The change does not match its schema.", pointer=invalid)
    if "live" in item:
        if "source" not in body:
            fault = item_fault("The item has no dataset to follow.", pointer="/live")
            return named, False, fault
        if "version" in body["source"]:
            changes["source"] = {"dataset": body["source"]["dataset"]}
    if not changes and (not saved or owns(ctx, component)):
        return named, saved, None
    if body["kind"] in {"page", "citation"}:
        detail = "A page or a citation cannot be copied. Give its id to show it as it is."
        return named, False, item_fault(detail)
    copied = ("kind", "view", "title", "text", "source", "select", "published")
    draft = {k: copy.deepcopy(body[k]) for k in copied if k in body} | changes
    if saved and "drawn_on" in body:
        draft["source"]["version"] = body["drawn_on"]["version"]
    if draft.get("view") == draft["kind"]:
        del draft["view"]
    return draft, saved, view_fault(draft)


def view_fault(body: dict) -> dict | None:
    """The fault of a view on a kind other than line and bar."""
    if body.get("view") is None or body["kind"] in {"line", "bar"}:
        return None
    return item_fault("Only a line or bar component takes a view.", pointer="/view")


def unpublished_items(ctx: Ctx, page: dict, shown: list[str]) -> dict[int, dict]:
    """The items of a published page that its readers cannot see, by place. An item `shown`
    already, or withdrawn, keeps its place."""
    if not page.get("published", True):
        return {}
    return {
        place: UNPUBLISHED
        for place, item in enumerate(page.get("items", []))
        if item not in shown
        and (component := ctx.world.components.get(item)) is not None
        and not component.get("withdrawn")
        and not component["revs"][-1]["published"]
    }


def daily_write(ctx: Ctx, writes: int = 1) -> Response | None:
    """Count the component writes of a signed-in subject by the day, or refuse them at the limit.
    The curator's token is first-party, which has no daily limit."""
    if ctx.curator:
        return None
    limit = SPEC["x-limits"]["signed-in"]["component_writes"]["day"]
    if ctx.world.component_writes[ctx.subject] + writes > limit:
        return ctx.problem(
            "allowance_exhausted",
            f"{limit} component writes a day.",
            retry_after=43200,
            params={"allowance": "component_writes"},
        )
    ctx.world.component_writes[ctx.subject] += writes
    return None


def component_or_problem(ctx: Ctx, id: str) -> tuple[dict | None, Response | None]:
    component = ctx.world.components.get(id)
    if not ID_GRAMMAR["component"].match(id) or component is None:
        return None, ctx.problem("not_found", f"No component has the id {id}.")
    if component.get("withdrawn"):
        return None, ctx.problem("component_withdrawn", "The component was withdrawn.")
    return component, None


def get_component(ctx: Ctx, id: str) -> Response:
    component, bad = component_or_problem(ctx, id)
    if bad:
        return bad
    rev = ctx.query.get("revision")
    revision = int(rev) if rev and rev.isdigit() else None
    if revision is not None and not 1 <= revision <= component["revision"]:
        return ctx.problem("not_found", f"The component has no revision {rev}.")
    body = component_view(ctx.world, component, revision)
    published = body.get("published", True)
    if not published and not owns(ctx, component):
        return ctx.problem("not_found", f"No component has the id {id}.")
    expand = ctx.query.get("expand") == "items"
    historical = revision is not None and revision != component["revision"]
    # An older revision's PNG of a chart or table draws its rows, whose labels are live.
    rows = ctx.query.get("format") == "png" and body.get("kind") in {
        "line",
        "bar",
        "table",
        "key_number",
    }
    state = owner_state(ctx, component)
    # A tag with a stored-state part is for who may write the component, so no cache shares it.
    cache = (
        "no-store"
        if not published or state is not None
        else ("stored" if historical and not expand and not rows else "short")
    )
    if ctx.query.get("format") == "png":
        image = tiny_png(f"{id}/{body['revision']}")
        tag = digest_tag(image) if state is None else f'"{state}{digest_tag(image)[1:]}'
        headers = ctx.headers(
            cache, {"ETag": tag, "Cache-Control": f"{CACHE[cache]}, no-transform"}
        )
        return Response(image, media_type="image/png", headers=headers)
    if expand and body.get("items"):
        pins = component["revs"][body["revision"] - 1].get("_pins", {})
        body["items"], problems = expanded(ctx, body["items"], pins)
        if problems:
            body["problems"] = problems
    return ctx.json(body, cache=cache, digest=True, state=state)


def expanded(ctx: Ctx, items: list[str], pins: dict[str, int]) -> tuple[list, list[dict]]:
    """Each item drawn in place, or its id where no anonymous caller could read it or its drawing
    exceeds `ENVELOPE_BYTES`, or `PAGE_BYTES` with those before it, and the problem of each that
    stays an id."""
    out: list = []
    problems = []
    drawn = 0
    for place, item in enumerate(items):
        component = ctx.world.components[item]
        view = component_view(ctx.world, component, pins.get(item))
        size = len(json.dumps(view, ensure_ascii=False).encode())
        if not component["revs"][-1]["published"]:
            code, action = "not_found", "stop"
        elif component.get("withdrawn"):
            code, action = "component_withdrawn", "stop"
        elif size > ENVELOPE_BYTES or drawn + size > PAGE_BYTES:
            code, action = "select_limit_exceeded", "fix"
        else:
            drawn += size
            out.append(view)
            continue
        out.append(item)
        problems.append({"pointer": f"/items/{place}", "code": code, "action": action})
    return out, problems


def owns(ctx: Ctx, component: dict) -> bool:
    return component["owner"] is not None and component["owner"] == ctx.subject


def may_write(ctx: Ctx, component: dict) -> bool:
    """The owner, or a curator of a component published now."""
    return owns(ctx, component) or (ctx.curator and component["revs"][-1]["published"])


def owner_state(ctx: Ctx, component: dict) -> str | None:
    """The stored-state part that starts the ETag of a response to who may write `component`;
    None for another reader."""
    return state_part(component) if may_write(ctx, component) else None


def listed_refusal(ctx: Ctx, data: dict) -> Response | None:
    if "listed" in data and not ctx.curator:
        return ctx.problem("forbidden", "The listed scope is required.", pointer="/listed")
    return None


def token_refusal(ctx: Ctx) -> Response | None:
    if ctx.token:
        return None
    return ctx.problem(
        "unauthenticated",
        "Revising or withdrawing a component needs its owner's token.",
        challenge=COMPONENTS_CHALLENGE,
    )


def write_key(ctx: Ctx, id: str, patch: dict | None = None) -> tuple:
    """What makes a PATCH, fix or DELETE the same request as an earlier one."""
    match = ctx.request.headers.get("if-match")
    return ctx.subject, ctx.request.method, id, match, canonical(by_value(patch or {}))


def writable(ctx: Ctx, id: str, *, curated: bool = False) -> tuple[dict | None, Response | None]:
    """The component a write names, for its owner, or with `curated` for a curator."""
    component = ctx.world.components.get(id)
    if component is None or not (owns(ctx, component) or (curated and may_write(ctx, component))):
        return None, ctx.problem("not_found", f"No component of yours has the id {id}.")
    return component, None


def withdrawn(ctx: Ctx, component: dict) -> Response | None:
    if component.get("withdrawn"):
        return ctx.problem("component_withdrawn", "The component was withdrawn.")
    return None


def unconditional(ctx: Ctx) -> Response | None:
    """The refusal of a write with no If-Match."""
    if ctx.request.headers.get("if-match"):
        return None
    return ctx.problem(
        "precondition_required", "Send If-Match with the ETag of the revision you change."
    )


def edit_conflict(ctx: Ctx, component: dict) -> Response:
    return ctx.problem(
        "edit_conflict",
        "The component changed since you read it. Read it again, then send the change.",
        current=withdrawal_validator(component),
        next=[next_request("GET", f"/v2/components/{component['id']}")],
    )


def stale(ctx: Ctx, component: dict) -> Response | None:
    """The refusal of a write whose tag names another state. Only the stored-state part counts,
    so a write never draws the component to compare."""
    named = OWNER_TAG.fullmatch(ctx.request.headers["if-match"].strip())
    if named is not None and named.group(1) == state_part(component):
        return None
    return edit_conflict(ctx, component)


def is_live(body: dict) -> bool:
    return bool(body.get("source") and body.get("drawn_on") and "version" not in body["source"])


def fix_source(body: dict) -> None:
    """Fix a live revision body on the version it draws."""
    if is_live(body):
        body["source"] = {**body["source"], "version": body["drawn_on"]["version"]}


def fixed_pins(ctx: Ctx, body: dict, owner: str) -> dict[str, int]:
    """The revision each page item has after a fix. The fix pins the owner's items and leaves
    another's item, and a withdrawn one, as it is. A live item gets a new revision."""
    pins = dict(body.get("_pins", {}))
    for item in body.get("items", []):
        component = ctx.world.components.get(item)
        if item in pins or not component or component["owner"] != owner:
            continue
        if not component.get("withdrawn"):
            pins[item] = component["revision"] + is_live(component["revs"][-1])
    return pins


def has_live_item(world: World, items: list[str], pins: dict[str, int]) -> bool:
    """Whether an item of a page, or of a page inside it, has no fixed revision. An empty page
    has none."""
    seen: set[tuple[str, int]] = set()
    queue = deque([(items, pins)])
    while queue:
        items, pins = queue.popleft()
        for item in items:
            revision = pins.get(item)
            if revision is None:
                return True
            if (item, revision) in seen:
                continue
            seen.add((item, revision))
            # A revision this fix would add has no items of its own.
            for child in world.components[item]["revs"][revision - 1 : revision]:
                queue.append((child.get("items", []), child.get("_pins", {})))
    return False


def patch_component(ctx: Ctx, id: str) -> Response:
    return change_component(ctx, id, "ComponentPatch")


def fix_component(ctx: Ctx, id: str) -> Response:
    return change_component(ctx, id, "ComponentFixRequest")


def change_component(ctx: Ctx, id: str, schema: str) -> Response:
    if bad := token_refusal(ctx):
        return bad
    data, bad = ctx.body_json()
    if bad:
        return bad
    if (pointer := schema_errors(data, schema)) is not None:
        return ctx.problem(
            "request_invalid",
            f"The body does not match {schema}.",
            pointer=pointer,
        )
    if bad := listed_refusal(ctx, data):
        return bad
    component, bad = writable(ctx, id, curated=data.keys() == {"listed"})
    if bad or (bad := withdrawn(ctx, component)):
        return bad
    kind = component["revs"][-1]["kind"]
    if kind == "citation":
        return ctx.problem("request_invalid", "A citation is not revised. DELETE removes it.")
    fix = schema == "ComponentFixRequest"
    if data.get("require_snapshot") and kind != "page":
        return ctx.problem(
            "request_invalid", "Use require_snapshot on a page.", pointer="/require_snapshot"
        )
    if fix and kind == "note":
        return ctx.problem("request_invalid", "A note has no frame to fix.")
    if bad := unconditional(ctx):
        return bad
    key = (*write_key(ctx, id, data), schema)
    if (wrote := ctx.world.writes.get(key)) is not None:
        # The first request stored this change. It is confirmed only while it still stands.
        if wrote != state_part(component):
            return edit_conflict(ctx, component)
        return stored(ctx, component)
    if bad := stale(ctx, component):
        return bad
    body = copy.deepcopy(component["revs"][-1])
    takedown = data == {"published": False} and body["published"]
    if data.get("kind", body["kind"]) != body["kind"]:
        return ctx.problem(
            "request_invalid", "A revise cannot change the kind of a component.", pointer="/kind"
        )
    if bad := view_refusal(ctx, body["kind"], data):
        return bad
    strict = data.pop("require_snapshot", False)
    if fix:
        fix_source(body)
    for k, v in data.items():
        if v is None:
            body.pop(k, None)
        elif k == "select":
            # A select merges into the prior one, and an intent on either side replaces it.
            prior = body.get(k, {})
            body[k] = v if "intent" in v or "intent" in prior else {**prior, **v}
        else:
            body[k] = v
    prior = component["revs"][-1]
    if "layout" not in data and body.get("items") != prior.get("items"):
        body.pop("layout", None)
    if bad := layout_refusal(ctx, body):
        return bad
    shown = prior.get("items", []) if prior["published"] else []
    if bad := items_refused(ctx, unpublished_items(ctx, body, shown)):
        return bad
    changed = any(body.get(k) != prior.get(k) for k in ("source", "select"))
    if changed and ("source" in data or "select" in data):
        drawn, bad = draw(ctx, body)
        if bad:
            return bad
        drawn.pop("_expires", None)
        body.update(drawn)
    elif "source" in body and (changed or body.get("published", True)):
        # An unpublish that keeps source and select is stored whatever the version's state.
        dataset, version = body["source"]["dataset"], body["drawn_on"]["version"]
        _, bad = version_or_problem(ctx, dataset, version)
        if bad:
            return bad
    if body["kind"] == "page":
        kept = body.get("items", [])
        body["_pins"] = {i: r for i, r in body.get("_pins", {}).items() if i in kept}
        if fix:
            fixed = fixed_pins(ctx, body, component["owner"])
            for item in fixed.keys() - body["_pins"].keys():
                latest = ctx.world.components[item]["revs"][-1]
                if is_live(latest):
                    drawn_on = latest["drawn_on"]["version"]
                    _, bad = version_or_problem(ctx, latest["source"]["dataset"], drawn_on)
                    if bad:
                        return bad
            body["_pins"] = fixed
        if strict and has_live_item(ctx.world, kept, body["_pins"]):
            return ctx.problem(
                "request_invalid",
                "Every page item must have a fixed revision.",
                pointer="/require_snapshot",
            )
    if not takedown and (bad := daily_write(ctx)):
        return bad
    body["revision"] = component["revision"] + 1
    body["created_at"] = iso(NOW)
    for item, revision in body.get("_pins", {}).items():
        member = ctx.world.components[item]
        if revision > member["revision"]:
            later = {**copy.deepcopy(member["revs"][-1]), "revision": revision}
            later["created_at"] = iso(NOW)
            fix_source(later)
            member["revs"].append(later)
            member["revision"] = revision
    component["revs"].append(body)
    component["revision"] = body["revision"]
    stored_write(component)
    ctx.world.writes[key] = state_part(component)
    return stored(ctx, component)


def shown_elsewhere(world: World, item: str) -> bool:
    """Whether a revision of a component that is not withdrawn shows `item`."""
    return any(
        item in rev.get("items", [])
        for component in world.components.values()
        if not component.get("withdrawn")
        for rev in component["revs"]
    )


def delete_component(ctx: Ctx, id: str) -> Response:
    if bad := token_refusal(ctx):
        return bad
    component, bad = writable(ctx, id)
    if bad or (bad := unconditional(ctx)):
        return bad
    key = write_key(ctx, id)
    if key not in ctx.world.writes:
        if bad := withdrawn(ctx, component) or stale(ctx, component):
            return bad
        component["withdrawn"] = True
        stored_write(component)
        for item in component.get("made_items", []):
            made = ctx.world.components[item]
            if (
                made["owner"] == component["owner"]
                and not made.get("withdrawn")
                and not shown_elsewhere(ctx.world, item)
            ):
                made["withdrawn"] = True
                stored_write(made)
        ctx.world.writes[key] = state_part(component)
    return stored(ctx, component)


def list_components(ctx: Ctx) -> Response:
    if ctx.query.get("owner") == "me":
        if not ctx.token:
            return ctx.problem("unauthenticated", "owner=me needs a token.")
        items = [
            component_view(ctx.world, c)
            for c in ctx.world.components.values()
            if owns(ctx, c) and not c.get("withdrawn")
        ]
        body = {"items": items}
        return ctx.json(body, etag=digest_tag(json.dumps(ctx.rewrite(body)).encode()))
    if ctx.query.get("listed") == "true":
        items = [
            component_view(ctx.world, c)
            for c in ctx.world.components.values()
            if c["revs"][-1]["listed"] and c["revs"][-1]["published"] and not c.get("withdrawn")
        ]
        return ctx.json({"items": items}, cache="short")
    return ctx.problem("request_invalid", "Pass owner=me or listed=true.", parameter="owner")


# ------------------------------------------------------------------ citation links, first party


def cited_version(ctx: Ctx, cv: str) -> tuple[dict | None, Response | None]:
    """The version a citation link names, wherever its dataset is."""
    if not ID_GRAMMAR["cv"].match(cv):
        return None, ctx.problem("not_found", "The version id does not follow its grammar.")
    entry = ctx.world.version(cv)
    if entry is None:
        return None, ctx.problem("version_unknown", f"No version {cv}.")
    if entry["state"] != "available":
        return None, version_gone(ctx, entry["dataset"], cv, entry)
    return entry, None


def get_citation(ctx: Ctx, cv: str) -> Response:
    """/v/{cv}: the landing page for a browser, which for a withdrawn version is a 410 page, else
    303 to the version's facts."""
    entry, bad = cited_version(ctx, cv)
    vary = {"Vary": "Accept"}
    html = "text/html" in ctx.request.headers.get("accept", "")
    if bad:
        if html and json.loads(bad.body)["code"] in ("version_withdrawn", "version_replaced"):
            page = f"<!doctype html><title>{cv}</title><h1>Version withdrawn</h1>"
            headers = ctx.headers("no-store", vary)
            return Response(page, status_code=410, media_type="text/html", headers=headers)
        return bad
    if html:
        page = f"<!doctype html><title>{cv}</title><h1>{entry['sentence']}</h1>"
        return Response(page, media_type="text/html", headers=ctx.headers("short", vary))
    location = f"/v2/datasets/{entry['dataset']}/versions/{cv}"
    return Response(status_code=303, headers=ctx.headers("short", vary | {"Location": location}))


CITATION_FORMATS = tuple(
    next(
        p["schema"]["enum"]
        for p in SPEC["paths"]["/v/{cv}/data"]["get"]["parameters"]
        if p.get("name") == "format"
    )
)


def get_citation_data(ctx: Ctx, cv: str) -> Response:
    """/v/{cv}/data: 303 to the version's data link in the same format, and 400 for a format
    the data link does not serve."""
    fmt = ctx.query.get("format", "csv")
    if fmt not in CITATION_FORMATS:
        return ctx.problem(
            "request_invalid",
            f"format is one of {', '.join(CITATION_FORMATS)}.",
            parameter="format",
        )
    entry, bad = cited_version(ctx, cv)
    if bad:
        return bad
    location = data_href(entry["dataset"], cv, fmt)
    return Response(
        status_code=303, headers=ctx.headers("short", {"Vary": "Accept", "Location": location})
    )


def first_party(ctx: Ctx, **_: str) -> Response:
    """A missing proof answers 401 and an insufficient proof answers 403."""
    if "x-dfo-principal" in ctx.request.headers or "x-dfo-service-token" in ctx.request.headers:
        return ctx.problem("forbidden", "The proof lacks the required grant.")
    return ctx.problem("unauthenticated", "A first-party operation needs a principal proof.")


def stored_share(ctx: Ctx, id: str) -> Response:
    if ctx.request.headers.getlist("x-dfo-principal") != [REFRESH_PRINCIPAL]:
        return first_party(ctx)
    if id != "Saved001":
        return ctx.problem("not_found", "No visible share has that ID.")
    dataset = next(iter(ctx.world.fixture["datasets"]))
    return ctx.json(
        {
            "id": id,
            "kind": "search",
            "mode": "live",
            "title": None,
            "revision": 1,
            "created_at": iso(NOW),
            "slots": [],
            "payload": {"query": "Aid", "parts": [{"part_index": 0, "spec_id": dataset}]},
        }
    )


def saved_frame_reference(ctx: Ctx, id: str, cv: str) -> Response:
    """Resolve only a canonical, available pair that the mock holds."""
    if ctx.request.headers.getlist("x-dfo-principal") != [REFRESH_PRINCIPAL]:
        return first_party(ctx)
    entry = (
        ctx.world.version(cv)
        if ID_GRAMMAR["spec"].fullmatch(id) and ID_GRAMMAR["cv"].fullmatch(cv)
        else None
    )
    if entry is None or entry["dataset"] != id or entry["state"] != "available":
        return ctx.problem("version_unknown", "No saved frame is available.")
    return ctx.json({"dataset": id, "version": cv})


# ------------------------------------------------------------------ service, mcp


def get_search_catalogue(ctx: Ctx) -> Response:
    if ctx.request.headers.getlist("x-dfo-principal") != [REFRESH_PRINCIPAL]:
        return first_party(ctx)
    query = ctx.request.query_params
    if query and list(query.multi_items()) != [("place", "country/KEN")]:
        return ctx.problem(
            "request_invalid", "The sample catalogue holds only Kenya.", parameter=next(iter(query))
        )
    empty = {"indicators": 0, "datasets": 0, "publishers": 0}
    aid = {"donors": 0, "recipients": 0, "years": None}
    sample = {"indicators": 1, "datasets": 1, "publishers": 1}
    counts = (
        {"publishers": 1, "variables": 1, "aid": aid}
        if query
        else {
            **sample,
            "countries": 1,
            "aid": aid,
            "by_origin": {"dfo": sample, "data_commons": empty, "un": empty},
        }
    )
    return ctx.json({"catalogue_version": "sample", "counts": counts, "examples": []})


def stated_scope(ctx: Ctx) -> Response:
    if ctx.request.headers.getlist("x-dfo-principal") != [REFRESH_PRINCIPAL]:
        return ctx.problem("unauthenticated", "This operation needs a first-party principal proof.")
    return ctx.problem("forbidden", "The sample caller has no publish grant.")


def get_service(ctx: Ctx) -> Response:
    """The service document (ServiceDocument), as the service builds it: caps are the
    contract's x-input-bounds and the question length, and limits its x-limits by tier beside
    the response caps."""
    caps = {k: v for k, v in SPEC["x-input-bounds"].items() if isinstance(v, int)}
    limits = {k: v for k, v in SPEC["x-limits"].items() if isinstance(v, dict)}
    limits |= {
        "answer_parts": PARSED_MAX_CODE_PARTS,
        "series_page": 500,
        "scope_option_id": SCOPE_OPTION_ID_PATTERN,
    }
    body = {"release": RELEASE, **SERVICE, "caps": caps | {"question_characters": 2000}}
    return ctx.json(body | {"limits": limits, "deprecations": []}, cache="short")


def get_openapi(ctx: Ctx) -> Response:
    return ctx.json(SPEC, cache="short")


def post_mcp(ctx: Ctx) -> Response:
    """One JSON-RPC message per POST. dfo_tool.py stands in for the tools, so the mock answers
    ping alone."""
    data, bad = ctx.body_json()
    if bad:
        return bad
    if isinstance(data, list):
        return ctx.problem("request_invalid", "Send one JSON-RPC message per POST.", pointer="")
    if isinstance(data, dict) and data.get("method") == "ping":
        return ctx.json({"jsonrpc": "2.0", "id": data.get("id"), "result": {}})
    return ctx.miss("MCP is stood in for by dfo_tool.py in this trial")


ID = r"(?P<id>[^/]+)"
ROUTES: list[tuple[str, re.Pattern, Any]] = [
    (m, re.compile(p if p.startswith(("v/", "internal/")) else "v2" + p), h)
    for m, p, h in [
        ("GET", r"", get_service),
        ("GET", r"/openapi\.json", get_openapi),
        ("GET", r"internal/search/catalogue", get_search_catalogue),
        ("POST", r"/search/resolve", post_answers),
        ("POST", r"/datasets", post_datasets),
        ("GET", rf"/datasets/{ID}", get_dataset),
        ("GET", rf"/datasets/{ID}/options", get_options),
        ("POST", rf"/datasets/{ID}/versions", post_versions),
        ("GET", rf"/datasets/{ID}/versions", list_versions),
        ("GET", rf"/datasets/{ID}/versions/(?P<cv>[^/]+)", get_version),
        ("GET", rf"/datasets/{ID}/versions/(?P<cv>[^/]+)/data", get_data_file),
        ("GET", rf"/jobs/{ID}", get_job),
        ("GET", r"/graph/node", get_nodes),
        ("GET", r"/graph/node/detail", get_node_detail),
        ("GET", r"/graph/node/members", get_node_members),
        ("POST", r"/components", post_components),
        ("GET", r"/components", list_components),
        ("GET", rf"/components/{ID}", get_component),
        ("PATCH", rf"/components/{ID}", patch_component),
        ("DELETE", rf"/components/{ID}", delete_component),
        ("POST", rf"/components/{ID}/fix", fix_component),
        ("POST", r"/mcp", post_mcp),
        ("GET", r"v/(?P<cv>[^/]+)", get_citation),
        ("GET", r"v/(?P<cv>[^/]+)/data", get_citation_data),
        ("GET", r"internal/presentation/catalogue", first_party),
        ("GET", rf"internal/presentation/components/{ID}/drawing", first_party),
        ("GET", rf"internal/presentation/components/{ID}/legacy", first_party),
        (
            "GET",
            rf"internal/presentation/datasets/{ID}/versions/(?P<cv>[^/]+)/drawing",
            first_party,
        ),
        (
            "GET",
            rf"internal/presentation/datasets/{ID}/versions/(?P<cv>[^/]+)/reference",
            saved_frame_reference,
        ),
        ("GET", r"internal/graph/schema", first_party),
        ("GET", r"internal/graph/schema/terms", first_party),
        ("GET", r"internal/graph/schema/terms/un_system", first_party),
        ("GET", r"internal/graph/schema/usage", first_party),
        ("GET", r"internal/graph/schema/usage/base", first_party),
        ("GET", r"internal/graph/schema/usage/un_system", first_party),
        ("GET", r"internal/graph/schema/node", first_party),
        ("POST", r"internal/graph/schema/check", first_party),
        ("GET", r"internal/graph/schema/search", first_party),
        ("GET", r"internal/graph/nodes", first_party),
        ("GET", r"internal/graph/names", first_party),
        ("GET", r"internal/graph/codes", first_party),
        ("POST", r"internal/search/stated-scope", stated_scope),
        ("POST", r"internal/search/restore", first_party),
        ("GET", rf"internal/presentation/shares/{ID}", stored_share),
        ("POST", r"internal/presentation/shares", first_party),
        ("DELETE", rf"internal/presentation/shares/{ID}", first_party),
        ("POST", rf"internal/presentation/shares/{ID}/snapshot", first_party),
        ("GET", rf"internal/presentation/shares/{ID}/history", first_party),
        ("GET", rf"internal/presentation/shares/{ID}/slots/[0-9]+", first_party),
        ("GET", rf"internal/presentation/shares/{ID}/slots/[0-9]+/data", first_party),
        ("GET", rf"internal/presentation/components/{ID}/legacy/data", first_party),
        ("GET", rf"internal/presentation/datasets/{ID}/versions/[^/]+/recipe", first_party),
        ("GET", rf"internal/datasets/records/{ID}/members", first_party),
        ("GET", rf"internal/datasets/records/{ID}/versions/[^/]+/inputs", first_party),
        ("POST", rf"internal/datasets/records/{ID}/versions/[^/]+/verify", first_party),
        ("POST", r"internal/datasets/imports", first_party),
        ("GET", rf"internal/presentation/datasets/{ID}/versions/[^/]+/download", first_party),
        ("GET", rf"internal/presentation/datasets/{ID}/versions/[^/]+/files/[^/]+", first_party),
    ]
]


# x-request-checks: the routes that refuse a foreign Origin, the media type each body route
# takes, and the query parameters each operation lists.
FIRST_PARTY_ORIGINS = frozenset({"https://developmentfinance.org"})
ORIGIN_CHECKED = frozenset(
    {"post_answers", "post_versions", "post_components", "patch_component", "delete_component"}
    | {"fix_component", "post_mcp"}
)
BODY_MEDIA = {
    "post_answers": "application/json",
    "post_datasets": "application/json",
    "post_versions": "application/json",
    "post_components": "application/json",
    "fix_component": "application/json",
    "post_mcp": "application/json",
    "patch_component": "application/merge-patch+json",
}
# The routes that read a credential, by handler. Any other ignores X-API-Key and Authorization.
READS_CREDENTIAL = frozenset(
    handler.__name__
    for path, item in SPEC["paths"].items()
    for method, operation in item.items()
    if isinstance(operation, dict) and "Authorization" in operation.get("x-reads-headers", ())
    for verb, pattern, handler in ROUTES
    if verb == method.upper() and pattern.fullmatch(re.sub(r"\{\w+\}", "x", path).lstrip("/"))
)


def listed_query(verb: str, pattern: re.Pattern) -> dict[str, bool]:
    """Each query parameter the operation at `pattern` lists, and whether it is an array."""
    shared = SPEC["components"]["parameters"]
    for path, item in SPEC["paths"].items():
        plain = re.sub(r"\{\w+\}", "1", path).lstrip("/")
        if verb.lower() in item and pattern.fullmatch(plain):
            listed = item[verb.lower()].get("parameters", ())
            stated = [shared[p["$ref"].rpartition("/")[2]] if "$ref" in p else p for p in listed]
            return {
                p["name"]: p["schema"].get("type") == "array" for p in stated if p["in"] == "query"
            }
    raise LookupError(f"the contract has no {verb} {pattern.pattern}")


# The citation links ignore a parameter they do not list.
QUERY_TAKEN = {
    (verb, pattern): listed_query(verb, pattern)
    for verb, pattern, _ in ROUTES
    if not pattern.pattern.startswith("v/")
}
BODY_KIB = SPEC["x-input-bounds"]["body_kib"]


def query_check(ctx: Ctx, taken: dict[str, bool] | None) -> Response | None:
    if taken is None:
        return None
    for name in ctx.query:
        if name not in taken:
            accepted = ", ".join(taken) or "no query parameter"
            detail = f"This operation does not take {name!r}. It takes {accepted}."
            return ctx.problem("request_invalid", detail, parameter=name)
        if not taken[name] and len(ctx.request.query_params.getlist(name)) > 1:
            return ctx.problem("request_invalid", f"State {name} once.", parameter=name)
    return None


def request_checks(ctx: Ctx, handler: Any) -> Response | None:
    """The checks a request meets before its route reads it: Origin, the credential header,
    then Content-Type, then the body's size."""
    headers, name = ctx.request.headers, handler.__name__
    origin = headers.get("origin")
    if name in ORIGIN_CHECKED and origin is not None and origin not in FIRST_PARTY_ORIGINS:
        return ctx.problem("forbidden", "This route answers first-party origins only.")
    reads_credential = name in READS_CREDENTIAL
    if reads_credential and "x-api-key" in headers:
        if len(headers.getlist("x-api-key")) > 1:
            return ctx.problem(
                "request_invalid", "Send one X-API-Key header.", parameter="X-API-Key"
            )
        key = headers["x-api-key"].strip()
        sent = headers.get("authorization")
        if sent is not None and sent.partition(" ")[2].strip() != key:
            return ctx.problem(
                "request_invalid",
                "X-API-Key and Authorization hold different credentials. Send one.",
                parameter="X-API-Key",
            )
        if not key.startswith("dfo_"):
            return ctx.problem("invalid_api_key", "The API key is not valid.")
    if reads_credential and len(headers.getlist("authorization")) > 1:
        return ctx.problem(
            "request_invalid", "Send one Authorization header.", parameter="Authorization"
        )
    media = BODY_MEDIA.get(name)
    sent = headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if media is not None and sent != media:
        accept = "Accept-Patch" if ctx.request.method == "PATCH" else "Accept-Post"
        response = ctx.problem("unsupported_media_type", f"Send {media}.")
        response.headers[accept] = media
        return response
    if len(ctx.body) > BODY_KIB * 1024:
        return ctx.problem("payload_too_large", f"A body is at most {BODY_KIB} KiB.")
    return None


def dispatch(ctx: Ctx, method: str, rest: str) -> Response:
    if "page_size" in ctx.query:
        raw = ctx.query["page_size"]
        if not re.fullmatch(r"[0-9]{1,3}", raw) or not 1 <= int(raw) <= 500:
            return ctx.problem(
                "request_invalid", "Use a page size from 1 to 500.", parameter="page_size"
            )
    if "page_token" in ctx.query and not re.fullmatch(r"[0-9]{1,10}", ctx.query["page_token"]):
        return ctx.problem("request_invalid", "Use the issued token.", parameter="page_token")
    allowed = []
    for m, pattern, handler in ROUTES:
        hit = pattern.fullmatch(rest)
        if hit:
            if m == method:
                refused = query_check(ctx, QUERY_TAKEN.get((m, pattern)))
                return refused or request_checks(ctx, handler) or handler(ctx, **hit.groupdict())
            allowed.append(m)
    if allowed:
        response = ctx.problem(
            "method_not_allowed", f"{method} is not allowed here. Allowed: {', '.join(allowed)}."
        )
        response.headers["Allow"] = ", ".join(allowed)
        return response
    return ctx.problem("not_found", f"No route at /{rest}.")


def storage(world: World, request: Request, name: str) -> Response:
    expires = request.query_params.get("expires", "0")
    good = hmac.compare_digest(
        request.query_params.get("signature", ""), sign(world.name, name, int(expires or 0))
    )
    if request.method != "GET" or not good or int(expires or 0) < time.time():
        xml = (
            "<?xml version='1.0' encoding='UTF-8'?><Error><Code>SignatureDoesNotMatch</Code><Message>The request "
            "signature we calculated does not match the signature you provided. The signature covers the method "
            f"(GET); this request used {request.method}.</Message></Error>"
        )
        return Response(xml, status_code=403, media_type="application/xml")
    if name == "indicators.parquet":
        return Response(b"PAR1-indicator-list-PAR1", media_type="application/vnd.apache.parquet")
    vid, fmt = name.rsplit(".", 1)
    entry = world.version(vid)
    if entry is None:
        return Response(
            "<Error><Code>NoSuchKey</Code></Error>", status_code=404, media_type="application/xml"
        )
    media = {
        "csv": "text/csv",
        "parquet": "application/vnd.apache.parquet",
        "frame": "application/vnd.apache.parquet",
        "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "bundle": "application/zip",
    }
    data = file_bytes(world, vid, entry, fmt)
    return Response(
        data,
        media_type=media[fmt],
        headers={
            "Content-Disposition": f'attachment; filename="{name}"',
            "x-goog-hash": "md5="
            + __import__("base64").b64encode(hashlib.md5(data).digest()).decode(),
        },
    )


# ------------------------------------------------------------------ app and log

app = FastAPI(title="DFO /v2 contract-trial mock", docs_url=None, redoc_url=None, openapi_url=None)
LOGGED_HEADERS = (
    "prefer",
    "if-match",
    "idempotency-key",
    "if-none-match",
    "content-type",
    "accept",
    "authorization",
)


def log(
    world_name: str,
    request: Request,
    path: str,
    response: Response,
    code: str | None,
    started: float,
) -> None:
    folder = RUNS / world_name
    folder.mkdir(parents=True, exist_ok=True)
    headers = {h: request.headers[h] for h in LOGGED_HEADERS if h in request.headers}
    if "authorization" in headers:
        headers["authorization"] = "Bearer (present)"
    record = {
        "time": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z",
        "method": request.method,
        "path": path,
        "query": request.url.query,
        "headers": headers,
        "status": response.status_code,
        "code": code,
        "response_bytes": len(response.body or b""),
        "ms": round((time.perf_counter() - started) * 1000, 1),
    }
    if "location" in response.headers:
        record["location"] = response.headers["location"]
    if CAPTURE:
        record["response_headers"] = dict(response.headers)
        media = response.headers.get("content-type", "")
        if "json" in media and response.body:
            record["body"] = json.loads(response.body)
    with (folder / "http.jsonl").open("a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


@app.api_route(
    "/w/{world}/{rest:path}", methods=["GET", "POST", "PATCH", "DELETE", "PUT", "HEAD", "OPTIONS"]
)
async def handle(world: str, rest: str, request: Request) -> Response:
    started = time.perf_counter()
    body = await request.body()
    state = world_for(world)
    trace_id = sha(f"{world}/{time.time_ns()}")[:32]
    if state is None:
        response = Response(
            json.dumps(
                {
                    "type": "https://developmentfinance.org/codes/mock_miss",
                    "status": 501,
                    "code": "mock_miss",
                    "action": "stop",
                    "detail": f"No fixture for world {world!r}.",
                    "trace_id": trace_id,
                }
            ),
            status_code=501,
            media_type=PROBLEM_TYPE,
        )
        return response
    if rest.startswith("storage/"):
        response = storage(state, request, rest.removeprefix("storage/"))
        log(world, request, "/" + rest, response, None, started)
        return response
    multi: dict[str, list[str]] = {}
    for k, v in request.query_params.multi_items():
        multi.setdefault(k, []).append(v)
    ctx = Ctx(
        world=state,
        request=request,
        query=dict(request.query_params),
        multi=multi,
        body=body,
        trace_id=trace_id,
    )
    try:
        response = dispatch(ctx, request.method, rest)
    except Exception as e:  # a mock bug answers as the contract's 500, and is logged
        response = ctx.problem("internal_error", f"The mock failed: {type(e).__name__}: {e}")
    log(world, request, "/" + rest, response, ctx.log_code, started)
    return response


def main() -> None:
    global CAPTURE
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--fd", type=int)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--capture-bodies", action="store_true")
    args = parser.parse_args()
    CAPTURE = args.capture_bodies
    import uvicorn

    if args.fd is not None:
        import socket

        with socket.socket(fileno=args.fd) as listener:
            uvicorn.Server(uvicorn.Config(app, log_level="warning")).run(sockets=[listener])
    else:
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
