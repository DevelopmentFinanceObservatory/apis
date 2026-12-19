"""Record and replay the HTTP exchanges a leg's app makes through httpx and httpx2.

`exchanges(path, mode="record")` sends each request on and stores the exchange, keyed by
method, URL and body. `mode="replay"` answers each request from the stored exchanges. A
one-page `/v2/node` read is also answered node by node from the recorded reads, because
concurrent reads (the schema build, the Skills index, the code walks) group nodes into
batches by timing, while each node's entry is the same in any batch. A request it cannot
answer is a miss; `raise_for_misses` turns the misses into one line per request naming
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
import re
import sys
import threading
import time
from collections import Counter
from collections.abc import Iterable, Iterator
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


# How many times each recorded exchange other than a one-page `/v2/node` read was read in
# this process, by exchange key (`count`). The gate compares them through `read_counts`.
READS: Counter[str] = Counter()


def count(name: str, read: tuple[str, list[str]] | None) -> None:
    """Count one replayed read in `READS`. A one-page `/v2/node` read is not counted: the
    graph leg's background schema walk reads a different set of nodes from run to run on
    one tree."""
    if read is None:
        READS[name] += 1


@dataclass
class Exchanges:
    """The stored exchanges of one leg, and the replayed requests it could not answer."""

    mode: Literal["record", "replay"]
    stored: dict[str, dict[str, Any]] = field(default_factory=dict)
    misses: list[str] = field(default_factory=list)
    commits: tuple[str, ...] = ()
    day: str = "unknown"
    _nodes: dict[tuple[str, str], Any] | None = None

    def lookup(self, request: Any) -> Any:
        """The recorded answer to `request` in its own library, or `None`."""
        library = library_of(request)
        url = str(request.url)
        name = key(request.method, url, request.content)
        found = self.stored.get(name)
        read = node_read(request.method, url, request.content)
        if found is not None:
            if self.mode == "replay":
                count(name, read)
            return library.Response(
                found["status"],
                headers=found["headers"],
                content=decode(found["response"]),
                request=request,
            )
        if read is None:
            return None
        if self._nodes is None:
            self._nodes = node_entries(self.stored.values())
        if any((read[0], node) not in self._nodes for node in read[1]):
            return None
        if self.mode == "replay":
            count(name, read)
        data = {
            node: self._nodes[read[0], node]
            for node in read[1]
            if self._nodes[read[0], node] is not None
        }
        return library.Response(
            200,
            headers={"content-type": "application/json"},
            content=json.dumps({"data": data}).encode("utf-8"),
            request=request,
        )

    def answer(self, request: Any) -> Any:
        found = self.lookup(request)
        if found is None:
            body = request.content.decode("utf-8", "replace")[:300]
            self.misses.append(f"{request.method} {request.url} {body}".rstrip())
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
        self._nodes = None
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


def raise_for_misses(exchanges: Exchanges, leg: str) -> None:
    """Fail a replayed leg with one line per missed request."""
    if not exchanges.misses:
        return
    base = os.environ.get("V1_WIRE_GATE_BASE_COMMIT", "unknown")[:12]
    recorded = ", ".join(commit[:12] for commit in exchanges.commits) or "no commit"
    lines = [
        f"{leg}: replay missed {miss[:200]} | recorded on {recorded}, base tree at "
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
    fresh = {name: row for name, row in seen.stored.items() if name not in known.stored}
    print(f"{leg}: recorded {len(fresh)} new exchanges", file=sys.stderr)
    merged = Exchanges(mode="record", stored=known.stored | fresh, commits=known.commits)
    commit = os.environ.get("V1_WIRE_GATE_RECORD_COMMIT", "unknown")
    live = os.environ.get("V1_WIRE_GATE_RECORD_GRAPH_BASE", "")
    save(merged, path, secrets=[*secret_values(), live], commits=[commit])


def secret_values() -> list[str]:
    """Values of this process's settings named like credentials, which a recording must
    never contain."""
    return [
        value
        for name, value in os.environ.items()
        if re.search(r"KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL", name) and len(value) >= 8
    ]
