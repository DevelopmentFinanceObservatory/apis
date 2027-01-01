"""Content-addressed inputs for the Search app eval. The bank excludes serialised Python objects."""

from __future__ import annotations

import asyncio
import base64
import gzip
import hashlib
import itertools
import json
import time
from collections.abc import Awaitable, Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from typing import Any, Never
from unittest.mock import patch

import httpx

# Lets the watchdog fire before Search's internal cutoffs, and still bounds workers after
# cancellation.
CASE_SECONDS = 600
READ_SECONDS = CASE_SECONDS + 10


def _recoverable_refusal(request: httpx.Request, response: httpx.Response) -> bool:
    from dfo_data_tools.datacommons.graph.transport import NODE_PATH, is_front_door_refusal

    path = request.url.path
    if not response.headers.get("content-type", "").startswith("text/html") or not (
        (request.method == "POST" and path.endswith(NODE_PATH))
        or (request.method == "GET" and path.endswith("/v2/observation"))
    ):
        return False
    response.read()
    return is_front_door_refusal(
        status=response.status_code,
        content_type=response.headers.get("content-type"),
        body=response.text,
    )


def canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value: object) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def _unordered(value: object) -> object:
    if isinstance(value, dict):
        return {key: _unordered(item) for key, item in value.items()}
    if isinstance(value, list):
        return sorted(map(_unordered, value), key=canonical)
    return value


def read_key(request: httpx.Request) -> str:
    """Key the representation, never storing the request, its headers or URL."""
    content = request.read()
    try:
        body = _unordered(json.loads(content)) if content else None
    except ValueError:
        body = hashlib.sha256(content).hexdigest()
    url = request.url
    return "http-" + digest(
        [
            request.method,
            url.scheme,
            url.host,
            url.port,
            url.path,
            # The SDMX mixer reads each c[...] filter as a comma-separated OR, so order does not
            # matter.
            sorted(
                (name, sorted(value.split(",")) if name.startswith("c[") else [value])
                for name, value in url.params.multi_items()
            ),
            request.headers.get("accept"),
            body,
        ]
    )


def neutral(value: object) -> object:
    if isinstance(value, dict):
        return {
            key: neutral(item)
            for key, item in value.items()
            if key not in {"trace_id", "timing_ms"}
        }
    if isinstance(value, list):
        return [neutral(item) for item in value]
    return value


class BankError(RuntimeError):
    """A missing or unusable input, even if an engine fallback swallows the error."""


class _CaptureStream(httpx.SyncByteStream):
    def __init__(self, stream: httpx.SyncByteStream, check: Callable[[], None]) -> None:
        self.stream = stream
        self.check = check

    def __iter__(self) -> Generator[bytes]:
        for chunk in self.stream:
            self.check()
            yield chunk

    def close(self) -> None:
        self.stream.close()


class Bank:
    """The first recorded response for a key serves repeats too.

    A `top_up` bank fetches only the keys it lacks and leaves earlier recordings unchanged.
    """

    def __init__(self, path: Path, *, recording: bool, top_up: bool = False) -> None:
        if top_up and not recording:
            raise BankError("a top-up records")
        self.path = path
        self.recording = recording
        self.top_up = top_up
        self._lock = Lock()
        self._faults: set[str] = set()
        self._journal: Path | None = None
        self._samples: dict[str, asyncio.Lock] = {}
        self._requests: dict[str, Lock] = {}
        self._reads: dict[str, Any] = (
            json.loads(gzip.decompress(path.read_bytes())) if top_up or not recording else {}
        )
        self._recorded = frozenset(self._reads)

    @property
    def added(self) -> list[str]:
        with self._lock:
            return sorted(self._reads.keys() - self._recorded)

    def fail(self, reason: str) -> Never:
        with self._lock:
            self._faults.add(reason)
        raise BankError(reason)

    def check(self) -> None:
        with self._lock:
            if self._faults:
                raise BankError(", ".join(sorted(self._faults)))

    def lookup(self, key: str) -> Any:
        with self._lock:
            if key in self._reads:
                return self._reads[key]
        if not self.recording:
            self.fail(f"bank miss {key}")
        return None

    def resume_recording(self, inputs: dict[str, Any]) -> None:
        """Reuse only captured inputs after an interruption, and recompute answers."""
        if not self.recording:
            raise BankError("cannot resume a replay")
        folder = self.path.parent / ".recording"
        folder.mkdir(mode=0o700, exist_ok=True)
        binding = folder / "inputs"
        fingerprint = digest(inputs)
        if binding.exists():
            if binding.read_text() != fingerprint:
                raise BankError("recording inputs changed, stage a fresh bank")
            for path in folder.glob("*.json.gz"):
                key, value = json.loads(gzip.decompress(path.read_bytes()))
                if path.name != digest(key) + ".json.gz":
                    raise BankError("invalid recording checkpoint")
                self._reads.setdefault(key, value)
        else:
            binding.write_text(fingerprint)
        self._journal = folder

    def remember(self, key: str, value: object) -> Any:
        if not self.recording:
            self.fail("attempted write during replay")
        if self._journal is not None:
            path = self._journal / (digest(key) + ".json.gz")
            payload = gzip.compress(canonical([key, value]).encode(), compresslevel=1, mtime=0)
            with self._lock:
                if key not in self._reads:
                    tmp = path.with_suffix(".tmp")
                    tmp.write_bytes(payload)
                    tmp.replace(path)
                    self._reads[key] = value
                return self._reads[key]
        with self._lock:
            return self._reads.setdefault(key, value)

    def snapshot(self, key: str, value: object) -> None:
        saved = self.remember(key, value) if self.recording else self.lookup(key)
        if canonical(saved) != canonical(value):
            self.fail(f"derived input changed: {key}")

    async def sample(self, key: str, fetch: Callable[[], Awaitable[object]]) -> Any:
        """Serialise identical model calls. If the owner is cancelled before the sample arrives, the
        next waiter takes over.
        """
        if not self.recording:
            return self.lookup(key)
        async with self._samples.setdefault(key, asyncio.Lock()):
            saved = self.lookup(key)
            if saved is not None:
                return saved
            try:
                value = await fetch()
            except Exception as exc:
                with self._lock:
                    self._faults.add(
                        f"model failure on {key} ({type(exc.__cause__ or exc).__name__})"
                    )
                raise
            return self.remember(key, value)

    def save(self, to: Path | None = None) -> None:
        """A recording writes a new file. A top-up replaces `to` whole."""
        self.check()
        target = self.path if to is None else to
        payload = gzip.compress(canonical(self._reads).encode(), mtime=0)
        if not self.top_up:
            with target.open("xb") as stream:
                stream.write(payload)
            return
        tmp = target.with_suffix(".tmp")
        tmp.write_bytes(payload)
        tmp.replace(target)

    def upstream(
        self, request: httpx.Request, fetch: Callable[[], httpx.Response]
    ) -> httpx.Response:
        key = read_key(request)
        if self.recording:
            from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline

            stop = bounded_deadline(time.monotonic() + READ_SECONDS)
            assert stop is not None

            def check() -> None:
                if time.monotonic() >= stop:
                    self.fail(f"capture deadline on {key}")

            with self._lock:
                flight = self._requests.setdefault(key, Lock())
            if not flight.acquire(timeout=max(0, stop - time.monotonic())):
                self.fail(f"capture deadline on {key}")
            try:
                check()
                saved = self.lookup(key)
                if saved is None:
                    captured = self._capture(key, request, fetch, check)
                    check()
                    saved = self.remember(key, captured)
            finally:
                flight.release()
        else:
            saved = self.lookup(key)
        return httpx.Response(
            saved["status"],
            headers=saved["headers"],
            stream=httpx.ByteStream(base64.b64decode(saved["body"], validate=True)),
        )

    def _capture(
        self,
        key: str,
        request: httpx.Request,
        fetch: Callable[[], httpx.Response],
        check: Callable[[], None],
    ) -> dict[str, object]:
        # Reads are idempotent, so a transient failure is retried and never archived.
        for delay in (0, 1, 3):
            check()
            if delay:
                time.sleep(delay)
                check()
            try:
                response = fetch()
                try:
                    if response.is_server_error:
                        failure = f"upstream HTTP {response.status_code} on {key}"
                        continue
                    if response.status_code in {401, 429}:
                        self.fail(f"upstream HTTP {response.status_code} on {key}")
                    assert isinstance(response.stream, httpx.SyncByteStream)
                    response.stream = _CaptureStream(response.stream, check)
                    check()
                    if response.status_code == 403:
                        try:
                            if not _recoverable_refusal(request, response):
                                self.fail(f"upstream HTTP 403 on {key}")
                        except httpx.HTTPError:
                            self.fail(f"unreadable HTTP 403 on {key}")
                    body = response.read()
                    break
                finally:
                    response.close()
            except httpx.HTTPError:
                failure = f"transport failure on {key}"
        else:
            self.fail(failure)
        # Do not copy auth, cookies or request ids.
        return {
            "status": response.status_code,
            "headers": {
                name: response.headers[name]
                for name in ("content-type", "etag", "last-modified")
                if name in response.headers
            },
            "body": base64.b64encode(body).decode("ascii"),
        }


@contextmanager
def data_reads(bank: Bank) -> Generator[None]:
    """Capture sync Data Commons traffic. Install only inside the isolated eval process."""
    import cachetools

    from dfo_apis.search.retrieval.clients import sdmx_cache
    from dfo_apis.search.retrieval.clients.graph_client import LiveGraphClient
    from dfo_apis.search.runtime.errors import GraphInfraError
    from dfo_data_tools.datacommons.graph.client import GraphClient
    from dfo_data_tools.datacommons.graph.errors import GraphCapExceededError, GraphReadError
    from dfo_data_tools.datacommons.graph.reads import node_arcs
    from dfo_data_tools.indexes.entity_resolution import admission, resolver
    from dfo_data_tools.materialise.reads import default_presence, place_scope
    from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline, request_deadline
    from dfo_data_tools.platform.single_flight_cache import SingleFlightCache

    # Shared caches would make a batch a race-dependent subset of its items, so identical whole
    # requests are cached in the bank instead.
    init = GraphClient.__init__

    def uncached(client: GraphClient, **options: Any) -> None:
        options.update(label_cache_size=0, type_cache_size=0, arcs_cache_size=0, obs_cache_size=0)
        init(client, **options)

    search_init = LiveGraphClient.__init__

    def uncached_subjects(client: LiveGraphClient, **options: Any) -> None:
        search_init(client, **options)
        client._subjects_cache = cachetools.TLRUCache(  # noqa: SLF001 - isolated eval process only
            maxsize=1, ttu=lambda _key, _page, now: now
        )

    def whole_batches(**options: Any) -> SingleFlightCache:
        # `NodeArcReads` clamps capacity to one, so that whole batches are recorded.
        options["maxsize"] = 0
        return SingleFlightCache(**options)

    def expire(_key: object, _value: object, now: float) -> float:
        return now

    # Overlapping probes stay in separate batches.
    place_checks = cachetools.TLRUCache(maxsize=1, ttu=expire)
    scopes = cachetools.TLRUCache(maxsize=1, ttu=expire)
    batches = itertools.count()

    def batch_scope(scope: frozenset[str] | None) -> str:
        # Separate batches so that timing cannot change which variables fit under the cap.
        return f"{place_scope.scope_digest(scope)}:{next(batches)}"

    every_place = default_presence.every_place

    def capture_places(*args: Any, deadline: float, **kwargs: Any) -> place_scope.Outcome:
        # The settle pool detaches from the request, so forward the settle deadline to the recorder.
        with request_deadline(deadline):
            return every_place(*args, deadline=deadline, **kwargs)

    await_outcomes = default_presence.await_outcomes
    check_lists = default_presence.check_lists
    probe_outcome = place_scope._probe_outcome  # noqa: SLF001 - isolated eval process only
    read_errors = (GraphInfraError, GraphReadError, GraphCapExceededError, TimeoutError)

    def bounded_probe(*args: Any, window: float, **kwargs: Any) -> frozenset[str] | None:
        bound = bounded_deadline(window)
        assert bound is not None
        return probe_outcome(*args, window=bound, **kwargs)

    def complete_listings(*args: Any, **kwargs: Any) -> dict[str, place_scope.Outcome]:
        try:
            outcomes = await_outcomes(*args, **kwargs)
        except read_errors:
            bank.fail("incomplete place listing")
        # Probes beyond the cap use countries and are absent from this mapping.
        if place_scope.Fallback.TRANSIENT in outcomes.values():
            bank.fail("incomplete place listing")
        return outcomes

    def complete_checks(*args: Any, **kwargs: Any) -> dict[str, frozenset[str] | None]:
        deadline = bounded_deadline(kwargs.get("deadline"))
        try:
            if deadline is None:
                checks = check_lists(*args, **kwargs)
            else:
                with request_deadline(deadline):
                    checks = check_lists(*args, **kwargs)
        except read_errors:
            bank.fail("incomplete place node check")
        if None in checks.values():
            bank.fail("incomplete place node check")
        return checks

    live = httpx.HTTPTransport.handle_request

    def handle(transport: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
        return bank.upstream(request, lambda: live(transport, request))

    with (
        patch.object(httpx.HTTPTransport, "handle_request", handle),
        patch.object(GraphClient, "__init__", uncached),
        patch.object(LiveGraphClient, "__init__", uncached_subjects),
        patch.object(node_arcs, "SingleFlightCache", whole_batches),
        patch.object(sdmx_cache, "SingleFlightCache", whole_batches),
        patch.object(admission, "ttu", expire),
        patch.object(resolver, "ttu", expire),
        patch.object(place_scope, "_checks", place_checks),
        patch.object(place_scope, "memo", scopes),
        patch.object(default_presence, "memo", scopes),
        # A late availability list changes every later typeOf chunk, so both phases join under the
        # case watchdog.
        patch.object(default_presence, "scope_digest", batch_scope),
        patch.object(
            default_presence, "every_place", capture_places if bank.recording else every_place
        ),
        patch.object(default_presence, "MAX_QUEUED_SETTLES", 0),
        patch.object(default_presence, "await_outcomes", complete_listings),
        patch.object(default_presence, "check_lists", complete_checks),
        patch.object(place_scope, "_probe_outcome", bounded_probe),
        patch.object(default_presence, "EVERY_PLACE_SECONDS", READ_SECONDS),
        patch.object(place_scope, "PLACE_CHECK_SECONDS", READ_SECONDS),
    ):
        yield
