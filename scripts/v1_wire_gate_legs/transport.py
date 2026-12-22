"""Record and replay the HTTP exchanges a leg's app makes through httpx and httpx2.

`exchanges(path, mode="record")` sends each request on and stores the exchange, keyed by
method, URL and body. `mode="replay"` answers each request from the stored exchanges. A
one-page `/v2/node` read is also answered node by node from the recorded reads, because
concurrent reads (the schema build, the Skills index, the code walks) group nodes into
batches by timing, while each node's entry is the same in any batch. A `/v2/observation`
read of facets alone is answered pair by pair, a variable at an entity, for the same
reason: the client leaves out the pairs its small cache holds, and the order in which
parallel reads land decides which those are. A request it cannot answer, one reading a
node or pair no recorded request read included, is a miss; `raise_for_misses` turns the misses into one line per request naming
the recording's commit, the base tree's commit and the command that re-records the leg.

Both libraries' transports are patched with the same handlers, and each response is built
in the library of its request. httpx2 is optional: a tree without it records httpx alone.

Request headers are never stored, so credentials sent as headers stay out of the file. A
recording is one gzip file, `recordings/<leg>.json.gz`, written deterministically (sorted
keys, mtime 0, level 9) and holding the commits it was recorded on and the pinned day.
`leg_recording` is the whole cycle a leg enters: replay and fail on misses, or record,
answering what the recording already holds without sending it, and merge what it sent.
`save` and `load` refuse a recording whose uncompressed URL, body or response carries a
key, a token, a bearer value or a JWT, or any of the secret values the recorder passes,
because the recordings are committed to a public repository.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import gzip
import hashlib
import io
import json
import os
import random
import re
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, Literal
from unittest.mock import patch

import httpx

try:
    import httpx2
except ImportError:  # a tree without httpx2 records httpx alone
    httpx2 = None

# Credential shapes refused in a stored URL, body or response.
SECRET_PATTERNS = (
    re.compile(r"[?&](?:key|api_?key|access_?token|id_?token|token|sig|signature)=", re.I),
    re.compile(r"\"(?:api_?key|access_?token|id_?token|refresh_?token|client_secret)\"\s*:", re.I),
    re.compile(r"\bbearer\s+[A-Za-z0-9._~+/=-]{8,}", re.I),
    re.compile(r"\bAIza[0-9A-Za-z_-]{30,}"),
    re.compile(r"\bya29\.[0-9A-Za-z_-]+"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\."),
)
KEPT_RESPONSE_HEADERS = ("content-type",)
OFFLINE_GRAPH = "https://graph.offline.invalid"
NODE_PATH = "/v2/node"
OBSERVATION_PATH = "/v2/observation"
# Largest committed recording, compressed.
MAX_RECORDING_BYTES = 5 * 1024 * 1024


class RecordingRefused(Exception):
    """A recording carries a credential, or was made on another pinned day."""


class ExchangeMiss(httpx.TransportError):
    """A replayed httpx request has no stored exchange."""


if httpx2 is not None:

    class Httpx2ExchangeMiss(ExchangeMiss, httpx2.TransportError):
        """A replayed httpx2 request has no stored exchange."""


def library_of(request: Any) -> ModuleType:
    """httpx or httpx2, whichever built `request`."""
    if httpx2 is not None and isinstance(request, httpx2.Request):
        return httpx2
    return httpx


def miss_error(request: Any, message: str) -> ExchangeMiss:
    if library_of(request) is httpx:
        return ExchangeMiss(message, request=request)
    return Httpx2ExchangeMiss(message, request=request)


def encode(content: bytes) -> dict[str, str]:
    try:
        return {"text": content.decode("utf-8")}
    except UnicodeDecodeError:
        return {"base64": base64.b64encode(content).decode("ascii")}


def decode(stored: dict[str, str]) -> bytes:
    if "text" in stored:
        return stored["text"].encode("utf-8")
    return base64.b64decode(stored["base64"])


def key(method: str, url: str, body: bytes) -> str:
    return f"{method} {url} {hashlib.sha256(body).hexdigest()}"


def recording_path(data: Path, leg: str) -> Path:
    return data / "recordings" / f"{leg}.json.gz"


def node_read(method: str, url: str, body: bytes) -> tuple[str, list[str]] | None:
    """A one-page `/v2/node` read as its batch-free key (URL and every body field but
    `nodes`) and its nodes, or `None` for any other request."""
    if method != "POST" or not url.endswith(NODE_PATH):
        return None
    try:
        fields = json.loads(body)
    except ValueError:
        return None
    if not isinstance(fields, dict) or not isinstance(fields.get("nodes"), list):
        return None
    if fields.get("nextToken"):
        return None
    nodes = fields.pop("nodes")
    return f"{url} {json.dumps(fields, sort_keys=True)}", nodes


def node_entries(rows: Iterable[dict[str, Any]]) -> dict[tuple[str, str], Any]:
    """Each node's entry in a recorded one-page `/v2/node` answer, keyed by the read's
    batch-free key and the node. A node the answer leaves out is kept as `None`."""
    entries: dict[tuple[str, str], Any] = {}
    for row in rows:
        read = node_read(row["method"], row["url"], decode(row["body"]))
        if read is None or row["status"] != 200 or "text" not in row["response"]:
            continue
        answer = json.loads(row["response"]["text"])
        if not isinstance(answer, dict) or answer.get("nextToken") or set(answer) - {"data"}:
            continue
        batch, nodes = read
        for node in nodes:
            entries.setdefault((batch, node), answer.get("data", {}).get(node))
    return entries


def facet_read(method: str, url: str, body: bytes) -> tuple[str, list[str], list[str]] | None:
    """A `/v2/observation` read of facets alone as its method and URL without the query, its
    variables and its entities. `None` for any other request: one that selects a date or a
    value, or carries any parameter but the select, the variables and the entities."""
    from urllib.parse import parse_qs, urlsplit

    parts = urlsplit(url)
    if not parts.path.endswith(OBSERVATION_PATH):
        return None
    if method == "GET" and not body:
        query = parse_qs(parts.query, keep_blank_values=True)
        if set(query) != {"select", "variable.dcids", "entity.dcids"}:
            return None
        select, variables, entities = (
            query[name] for name in ("select", "variable.dcids", "entity.dcids")
        )
    elif method == "POST" and not parts.query:
        try:
            read = json.loads(body)
        except ValueError:
            return None
        if not isinstance(read, dict) or set(read) != {"select", "variable", "entity"}:
            return None
        if any(set(read[name]) != {"dcids"} for name in ("variable", "entity")):
            return None
        select, variables, entities = (
            read["select"],
            read["variable"]["dcids"],
            read["entity"]["dcids"],
        )
    else:
        return None
    if sorted(select) != ["entity", "facet", "variable"] or not variables or not entities:
        return None
    return f"{method} {parts.scheme}://{parts.netloc}{parts.path}", variables, entities


@dataclass(frozen=True)
class FacetPair:
    """One variable at one entity in a recorded facet read: its entry, `None` where the
    answer holds none, and the facets the entry names."""

    entry: Any
    facets: dict[str, Any]


def facet_pairs(rows: Iterable[dict[str, Any]]) -> dict[tuple[str, str, str], FacetPair | None]:
    """Each pair the recorded facet reads asked for, keyed by `facet_read`'s first member,
    the variable and the entity. `None` marks a pair no answer may be built from: two
    recorded answers differ on it, or one that read it is paged or has an unknown member."""
    pairs: dict[tuple[str, str, str], FacetPair | None] = {}
    for row in rows:
        read = facet_read(row["method"], row["url"], decode(row["body"]))
        if read is None or row["status"] != 200:
            continue
        answer = json.loads(decode(row["response"]))
        whole = not set(answer) - {"byVariable", "facets"}
        held, facets = answer.get("byVariable", {}), answer.get("facets", {})
        where, variables, entities = read
        for variable in variables:
            by_entity = held.get(variable, {}).get("byEntity", {})
            for entity in entities:
                entry = by_entity.get(entity)
                named = [facet["facetId"] for facet in (entry or {}).get("orderedFacets", [])]
                pair = FacetPair(entry, {name: facets.get(name) for name in named})
                at = (where, variable, entity)
                pairs[at] = pair if whole and pairs.get(at, pair) == pair else None
    return pairs


SUBCLASS_LISTING = "<-subClassOf"
"""The `/v2/node` property the Graph schema build lists subclasses with. Which classes it
lists depends on answer timing (`count`), so `record` lists every class those listings
reach (`complete_subclass_closures`)."""

COMPLETION_CHUNK = 12
"""Classes per completion listing: the schema build's own `NODE_READ_CHUNK`, which keeps
each answer inside one page."""


class RecordingIncomplete(RuntimeError):
    """A subclass listing in a recording is cut short, so the recording cannot answer
    every listing a replay may send."""


def subclass_closures(rows: Iterable[dict[str, Any]]) -> dict[str, tuple[set[str], set[str]]]:
    """Per node-read URL, the classes the recorded `<-subClassOf` listings list and the
    subclasses they find.

    Raises:
        RecordingIncomplete: a listing was not answered 200 in one page with every class
            it names, or asked for a later page.
    """
    closures: dict[str, tuple[set[str], set[str]]] = {}
    for row in rows:
        if row["method"] != "POST" or not row["url"].endswith(NODE_PATH):
            continue
        try:
            fields = json.loads(decode(row["body"]))
        except ValueError:
            continue
        if not isinstance(fields, dict) or fields.get("property") != SUBCLASS_LISTING:
            continue
        nodes = fields.get("nodes") or []
        where = f"{SUBCLASS_LISTING} listing of {', '.join(nodes)[:200]}"
        if row["status"] != 200 or "text" not in row["response"]:
            raise RecordingIncomplete(f"{where} answered {row['status']}")
        answer = json.loads(row["response"]["text"])
        data = answer.get("data") if isinstance(answer, dict) else None
        if fields.get("nextToken") or not isinstance(data, dict) or answer.get("nextToken"):
            raise RecordingIncomplete(f"{where} is paged")
        if left_out := [node for node in nodes if node not in data]:
            raise RecordingIncomplete(f"{where} leaves out {', '.join(left_out)}")
        listed, found = closures.setdefault(row["url"], (set(), set()))
        listed.update(nodes)
        for entry in data.values():
            for arc in entry.get("arcs", {}).values():
                found.update(node["dcid"] for node in arc.get("nodes", []))
    return closures


def complete_subclass_closures(
    rows: Callable[[], Iterable[dict[str, Any]]], send: Callable[[str, list[str]], None]
) -> int:
    """List the `<-subClassOf` subjects of every class the listings in `rows()` find and
    do not list, through `send(url, classes)`, until no new class appears, and return how
    many listings were sent. The per-node assembly in `Exchanges.lookup` then answers any
    grouping of those classes.

    Raises:
        RecordingIncomplete: a listing, recorded or sent, is cut short.
    """
    sent = 0
    previous: dict[str, list[str]] = {}
    while True:
        fresh = {
            url: sorted(found - listed)
            for url, (listed, found) in subclass_closures(rows()).items()
            if found - listed
        }
        if not fresh:
            return sent
        if fresh == previous:
            raise RecordingIncomplete(f"sent listings stored nothing for {fresh}"[:300])
        previous = fresh
        for url, classes in fresh.items():
            for start in range(0, len(classes), COMPLETION_CHUNK):
                send(url, classes[start : start + COMPLETION_CHUNK])
                sent += 1


# The replayed reads of this process, by read item (`read_items`), as `count` records
# them. The gate compares them between the trees.
READS: Counter[str] = Counter()

# A batched read names its items in a list under one of these keys: `nodes` in a JSON
# body, and any `dcids`, as the query parameters `variable.dcids` and `entity.dcids` or
# the body objects `{"variable": {"dcids": [...]}}`.
BATCH_KEYS = frozenset({"nodes", "dcids"})


def read_items(method: str, url: str, body: bytes) -> tuple[list[str], bool]:
    """The items one upstream request reads, each a key that does not depend on how the
    caller grouped its reads, and whether the request is a batched read. A batched read,
    one whose query or JSON body lists dcids or nodes (`BATCH_KEYS`), reads one item per
    combination of its listed values, keyed by those values and by every other parameter,
    query parameters sorted and JSON keys sorted. Any other request, such as a model call,
    is one item keyed by its URL and the digest of its body."""
    from urllib.parse import parse_qsl, urlsplit

    parts = urlsplit(url)
    base = f"{method} {parts.scheme}://{parts.netloc}{parts.path}"
    query = parse_qsl(parts.query, keep_blank_values=True)
    dimensions: dict[str, list[str]] = {}
    rest = []
    for name, value in query:
        if name.rsplit(".", 1)[-1] in BATCH_KEYS:
            dimensions.setdefault(f"query {name}", []).append(value)
        else:
            rest.append((name, value))
    fields: Any = None
    if body:
        try:
            fields = json.loads(body)
        except ValueError:
            fields = None

    def strip(value: Any, path: str) -> Any:
        if isinstance(value, dict):
            kept = {}
            for name, item in value.items():
                where = f"{path}.{name}" if path else name
                if (
                    name in BATCH_KEYS
                    and isinstance(item, list)
                    and all(isinstance(entry, str) for entry in item)
                ):
                    dimensions.setdefault(f"body {where}", []).extend(item)
                else:
                    kept[name] = strip(item, where)
            return kept
        return value

    whole = f"{base}?{parts.query} {hashlib.sha256(body).hexdigest()}"
    if body and fields is None:
        return [whole], False
    remainder = strip(fields, "") if fields is not None else None
    if not dimensions:
        return [whole], False
    shared = f"{base} {json.dumps(sorted(rest))} {json.dumps(remainder, sort_keys=True)}"
    items = [shared]
    for name in sorted(dimensions):
        items = [f"{item} {name}={value}" for item in items for value in dimensions[name]]
    return items, True


def count(request: Any) -> None:
    """Record one replayed request in `READS`. A request that is not a batched read counts
    each send, so a repeated model call or health read shows. A batched read marks each
    item it reads as read, with the count held at 1: on one tree a dcid is read once or
    twice depending on how concurrent callers batch it, while whether it is read at all
    does not change. A one-page `/v2/node` read is left out: the Graph schema build
    (`build_schema` in `dfo_apis.graph.schema.schema_document`) lists `<-subClassOf`
    subjects in landing order and stops a range once its closure passes a cap, so which
    nodes it reads, and how often, depends on timing."""
    method, url, body = request.method, str(request.url), request.content
    if node_read(method, url, body) is not None:
        return
    items, batched = read_items(method, url, body)
    for item in items:
        READS[item] = 1 if batched else READS[item] + 1


# A seeded delay before each replayed answer, off unless set: `V1_WIRE_GATE_REPLAY_JITTER`
# holds an integer seed, and each answer waits a draw of 0 to 5 ms, so concurrent
# callers group their batched reads differently from run to run.
_JITTER = os.environ.get("V1_WIRE_GATE_REPLAY_JITTER")
_JITTER_DRAWS = None if _JITTER is None else random.Random(int(_JITTER))
_JITTER_LOCK = threading.Lock()


def jitter() -> float:
    if _JITTER_DRAWS is None:
        return 0.0
    with _JITTER_LOCK:
        return _JITTER_DRAWS.uniform(0.0, 0.005)


@dataclass
class Exchanges:
    """The stored exchanges of one leg, and the replayed requests it could not answer."""

    mode: Literal["record", "replay"]
    stored: dict[str, dict[str, Any]] = field(default_factory=dict)
    misses: list[str] = field(default_factory=list)
    commits: tuple[str, ...] = ()
    day: str = "unknown"
    _nodes: dict[tuple[str, str], Any] | None = None
    _pairs: dict[tuple[str, str, str], FacetPair | None] | None = None

    def lookup(self, request: Any) -> Any:
        """The recorded answer to `request` in its own library, or `None`."""
        library = library_of(request)
        url = str(request.url)
        name = key(request.method, url, request.content)
        found = self.stored.get(name)
        if found is not None:
            return library.Response(
                found["status"],
                headers=found["headers"],
                content=decode(found["response"]),
                request=request,
            )
        body = self._node_answer(request.method, url, request.content)
        if body is None:
            body = self._facet_answer(request.method, url, request.content)
        if body is None:
            return None
        return library.Response(
            200,
            headers={"content-type": "application/json"},
            content=json.dumps(body).encode("utf-8"),
            request=request,
        )

    def _node_answer(self, method: str, url: str, body: bytes) -> dict[str, Any] | None:
        """A one-page node read's answer from each node's recorded entry, or `None`."""
        read = node_read(method, url, body)
        if read is None:
            return None
        if self._nodes is None:
            self._nodes = node_entries(self.stored.values())
        batch, nodes = read
        if any((batch, node) not in self._nodes for node in nodes):
            return None
        held = {node: self._nodes[batch, node] for node in nodes}
        return {"data": {node: entry for node, entry in held.items() if entry is not None}}

    def _facet_answer(self, method: str, url: str, body: bytes) -> dict[str, Any] | None:
        """A facet read's answer from each pair's recorded entry, in the graph's shape: `{}`
        for a variable with no data at any entity, and no `facets` when none is named. `None`
        when a pair is not recorded or not usable (`facet_pairs`), or when two pairs give one
        facet id different facets."""
        read = facet_read(method, url, body)
        if read is None:
            return None
        if self._pairs is None:
            self._pairs = facet_pairs(self.stored.values())
        where, variables, entities = read
        by_variable: dict[str, Any] = {}
        facets: dict[str, Any] = {}
        for variable in variables:
            by_variable[variable] = {}
            for entity in entities:
                pair = self._pairs.get((where, variable, entity))
                if pair is None:
                    return None
                if pair.entry is not None:
                    by_variable[variable].setdefault("byEntity", {})[entity] = pair.entry
                for name, facet in pair.facets.items():
                    if facets.setdefault(name, facet) != facet:
                        return None
        return {"byVariable": by_variable} | ({"facets": facets} if facets else {})

    def _refused_pair(self, method: str, url: str, body: bytes) -> str:
        """The end of a miss line that names the first recorded pair `facet_pairs` refuses."""
        read = facet_read(method, url, body)
        if read is None or self._pairs is None:
            return ""
        where, variables, entities = read
        for variable in variables:
            for entity in entities:
                if self._pairs.get((where, variable, entity), ()) is None:
                    return (
                        f" | recorded answers for {variable} at {entity} differ, "
                        "or one is paged or has an unknown member"
                    )
        return ""

    def answer(self, request: Any) -> Any:
        found = self.lookup(request)
        if found is not None:
            count(request)
        if found is None:
            body = shown_body(request.content.decode("utf-8", "replace"))
            refused = self._refused_pair(request.method, str(request.url), request.content)
            self.misses.append(f"{request.method} {request.url} {body}".rstrip() + refused)
            raise miss_error(request, f"no recorded exchange for {request.method} {request.url}")
        return found

    def keep(self, request: Any, response: Any) -> Any:
        headers = {
            name: response.headers[name]
            for name in KEPT_RESPONSE_HEADERS
            if name in response.headers
        }
        self.stored.setdefault(
            key(request.method, str(request.url), request.content),
            {
                "method": request.method,
                "url": str(request.url),
                "body": encode(request.content),
                "status": response.status_code,
                "headers": headers,
                "response": encode(response.content),
            },
        )
        self._nodes = self._pairs = None
        return library_of(request).Response(
            response.status_code, headers=headers, content=response.content, request=request
        )


def credential_findings(stored: Iterable[dict[str, Any]], secrets: Iterable[str] = ()) -> list[str]:
    """Each stored exchange whose uncompressed URL, body or response carries a credential
    shape or one of `secrets`."""
    values = [secret for secret in secrets if len(secret) >= 8]
    findings = []
    for exchange in stored:
        parts = {
            "url": exchange["url"],
            "body": decode(exchange["body"]).decode("utf-8", "replace"),
            "response": decode(exchange["response"]).decode("utf-8", "replace"),
        }
        for part, text in parts.items():
            if any(pattern.search(text) for pattern in SECRET_PATTERNS) or any(
                value in text for value in values
            ):
                findings.append(f"{exchange['method']} {exchange['url'][:80]}: {part}")
    return findings


def compressed(document: Any) -> bytes:
    """`document` as deterministic gzip: sorted keys, mtime 0, level 9, no file name."""
    text = json.dumps(document, indent=1, sort_keys=True) + "\n"
    buffer = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buffer, compresslevel=9, mtime=0) as out:
        out.write(text.encode("utf-8"))
    return buffer.getvalue()


def save(
    exchanges: Exchanges,
    path: Path,
    *,
    secrets: Iterable[str] = (),
    commits: Iterable[str] = (),
    day: str | None = None,
) -> None:
    rows = [exchanges.stored[name] for name in sorted(exchanges.stored)]
    findings = credential_findings(rows, secrets)
    if findings:
        raise RecordingRefused("recording carries a credential: " + "; ".join(findings))
    document = {
        "commits": sorted(set(commits) | set(exchanges.commits)),
        "day": day or os.environ.get("V1_WIRE_GATE_DAY", "unknown"),
        "exchanges": rows,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(compressed(document))


def load(path: Path, *, day: str | None = None) -> Exchanges:
    """The recording at `path`, refused when it carries a credential or was recorded on
    another day than the pinned `day`."""
    document = json.loads(gzip.decompress(path.read_bytes()))
    rows = document["exchanges"]
    if credential_findings(rows):
        raise RecordingRefused(f"{path} carries a credential")
    pinned = day or os.environ.get("V1_WIRE_GATE_DAY")
    if pinned is not None and document["day"] != pinned:
        raise RecordingRefused(
            f"{path.name} was recorded on {document['day']} but the clock is pinned to "
            f"{pinned}; re-record every leg on one day and set recordings/DAY to it"
        )
    return Exchanges(
        mode="replay",
        stored={key(row["method"], row["url"], decode(row["body"])): row for row in rows},
        commits=tuple(document["commits"]),
        day=document["day"],
    )


MISS_BODY_CHARS = 400
"""The most characters of a missed request's body a miss line shows: enough to name the
nodes or query a read asks for."""


def shown_body(body: str) -> str:
    """`body` cut to `MISS_BODY_CHARS`, saying how many characters were cut."""
    if len(body) <= MISS_BODY_CHARS:
        return body
    return f"{body[:MISS_BODY_CHARS]} ({len(body) - MISS_BODY_CHARS} characters cut)"


def raise_for_misses(exchanges: Exchanges, leg: str) -> None:
    """Fail a replayed leg with one line per missed request."""
    if not exchanges.misses:
        return
    base = os.environ.get("V1_WIRE_GATE_BASE_COMMIT", "unknown")[:12]
    recorded = ", ".join(commit[:12] for commit in exchanges.commits) or "no commit"
    lines = [
        f"{leg}: replay missed {miss} | recorded on {recorded}, base tree at "
        f"{base} | re-record: python3 scripts/v1_wire_gate.py record <base-tree> {leg} "
        "--credentials <env-file>"
        for miss in sorted(set(exchanges.misses))
    ]
    raise ExchangeMiss(f"{len(lines)} replay misses\n" + "\n".join(lines))


def forwarded(request: Any) -> Any:
    """While recording, send a request for the offline graph base to the live base named
    by `V1_WIRE_GATE_RECORD_GRAPH_BASE`, with a Cloud Run ID token minted from Application
    Default Credentials when that base is a Cloud Run service. The stored exchange keeps
    the offline URL."""
    url = str(request.url)
    live = os.environ.get("V1_WIRE_GATE_RECORD_GRAPH_BASE")
    if live is None or not url.startswith(OFFLINE_GRAPH):
        return request
    target = live.rstrip("/") + url.removeprefix(OFFLINE_GRAPH)
    headers = [(k, v) for k, v in request.headers.raw if k.lower() != b"host"]
    sent = library_of(request).Request(
        request.method, target, headers=headers, content=request.content
    )
    host = sent.url.host.removesuffix(".")
    if host.endswith(".run.app"):
        # The app's own Cloud Run auth saw the offline host and added no token. The
        # recording keeps no request header, so the token stays out of it.
        from dfo_data_tools.platform.cloud_run_auth import TOKEN_HEADER, id_token_minter

        token = id_token_minter().token(f"https://{host}", request=sent)
        sent.headers[TOKEN_HEADER] = f"Bearer {token}"
    return sent


def libraries() -> list[ModuleType]:
    return [httpx] if httpx2 is None else [httpx, httpx2]


class Activity:
    """When the process last sent or finished an upstream request, and how many are open."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.open = 0
        self.last = time.monotonic()

    @contextlib.contextmanager
    def request(self) -> Iterator[None]:
        with self.lock:
            self.open += 1
            self.last = time.monotonic()
        try:
            yield
        finally:
            with self.lock:
                self.open -= 1
                self.last = time.monotonic()

    def settle(self, *, quiet: float, limit: float) -> bool:
        """Wait until no request has been open for `quiet` seconds, at most `limit`
        seconds. The app's background startup reads (schema, Skills index, code walks)
        run to the end, so a replay reaches the reads its recording reached."""
        deadline = time.monotonic() + limit
        while time.monotonic() < deadline:
            with self.lock:
                if self.open == 0 and time.monotonic() - self.last >= quiet:
                    return True
            time.sleep(0.1)
        return False


ACTIVITY = Activity()
# Sends of one request while recording. The live graph drops some pooled connections
# with RemoteProtocolError where a fresh send of the same request answers 200.
RECORD_ATTEMPTS = 4


@contextlib.contextmanager
def exchanges(
    path: Path, *, mode: Literal["record", "replay"], known: Exchanges | None = None
) -> Iterator[Exchanges]:
    """Route every httpx and httpx2 request of this process through the recording at
    `path`. While recording, a request `known` can answer is answered from it and not
    sent. The caller saves a recording with `save` once the leg has run."""
    current = load(path) if mode == "replay" else Exchanges(mode="record")

    def patched(library: ModuleType) -> list[Any]:
        sync_send = library.HTTPTransport.handle_request
        async_send = library.AsyncHTTPTransport.handle_async_request

        def handle(transport: Any, request: Any) -> Any:
            with ACTIVITY.request():
                request.read()
                if mode == "replay":
                    if delay := jitter():
                        time.sleep(delay)
                    return current.answer(request)
                if known is not None and (found := known.lookup(request)) is not None:
                    return found
                for attempt in range(RECORD_ATTEMPTS):
                    try:
                        response = sync_send(transport, forwarded(request))
                        response.read()
                        break
                    except library.RemoteProtocolError:
                        if attempt + 1 == RECORD_ATTEMPTS:
                            raise
                        time.sleep(0.5 * (attempt + 1))
                return current.keep(request, response)

        async def handle_async(transport: Any, request: Any) -> Any:
            with ACTIVITY.request():
                await request.aread()
                if mode == "replay":
                    if delay := jitter():
                        await asyncio.sleep(delay)
                    return current.answer(request)
                if known is not None and (found := known.lookup(request)) is not None:
                    return found
                for attempt in range(RECORD_ATTEMPTS):
                    try:
                        response = await async_send(transport, forwarded(request))
                        await response.aread()
                        break
                    except library.RemoteProtocolError:
                        if attempt + 1 == RECORD_ATTEMPTS:
                            raise
                        await asyncio.sleep(0.5 * (attempt + 1))
                return current.keep(request, response)

        return [
            patch.object(library.HTTPTransport, "handle_request", handle),
            patch.object(library.AsyncHTTPTransport, "handle_async_request", handle_async),
        ]

    with contextlib.ExitStack() as stack:
        for library in libraries():
            for patcher in patched(library):
                stack.enter_context(patcher)
        yield current


@contextlib.contextmanager
def leg_recording(data: Path, leg: str, *, recording: bool) -> Iterator[Exchanges]:
    """Replay `leg` from its recording and fail on any miss, or record it on this tree's
    commit (`V1_WIRE_GATE_RECORD_COMMIT`), answering each request the recording already
    holds from it and merging in the ones sent. A recording run repeats until it sends
    nothing new; it prints the count."""
    path = recording_path(data, leg)
    if not recording:
        with exchanges(path, mode="replay") as seen:
            yield seen
        raise_for_misses(seen, leg)
        return
    known = load(path) if path.exists() else Exchanges(mode="replay")
    with exchanges(path, mode="record", known=known) as seen:
        yield seen
        listings = complete_subclass_closures(
            lambda: [*known.stored.values(), *seen.stored.values()], send_listing
        )
        print(f"{leg}: sent {listings} subclass completion listings", file=sys.stderr)
    fresh = {name: row for name, row in seen.stored.items() if name not in known.stored}
    print(f"{leg}: recorded {len(fresh)} new exchanges", file=sys.stderr)
    merged = Exchanges(mode="record", stored=known.stored | fresh, commits=known.commits)
    commit = os.environ.get("V1_WIRE_GATE_RECORD_COMMIT", "unknown")
    live = os.environ.get("V1_WIRE_GATE_RECORD_GRAPH_BASE", "")
    save(merged, path, secrets=[*secret_values(), live], commits=[commit])


def send_listing(url: str, classes: list[str]) -> None:
    """Send one `<-subClassOf` listing of `classes` to `url` through the patched
    transport, so the recorder stores it."""
    body = json.dumps({"nodes": classes, "property": SUBCLASS_LISTING}).encode("utf-8")
    with httpx.Client(timeout=120.0) as client:
        client.post(url, content=body, headers={"content-type": "application/json"})


def secret_values() -> list[str]:
    """Values of this process's settings named like credentials, which a recording must
    never contain."""
    return [
        value
        for name, value in os.environ.items()
        if re.search(r"KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL", name) and len(value) >= 8
    ]
