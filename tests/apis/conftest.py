"""Checks every `/v2` response a test under `tests/apis` receives against the strict contract, by
wrapping the `TestClient` and `httpx.ASGITransport` transports. A streamed body is checked once
the test has read it all.

`DFO_V2_CONFORMANCE` is `off`, `report` or `enforce` (the default). `report` appends violations to
`DFO_V2_CONFORMANCE_REPORT` and fails nothing; `enforce` also fails the test at teardown.

A test whose app is not the service carries `@pytest.mark.conformance_exempt("<reason>")`,
optionally with `paths=(...)` to exempt those request paths alone.
"""

from __future__ import annotations

import gzip
import json
import os
import zlib
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from starlette import testclient
from starlette.testclient import _TestClientTransport

from dfo_apis.datasets.admission.classes import ClassAdmission
from tests.apis._inline_reads import InlineReads
from tests.apis.v2 import conformance
from tests.class_admission import class_admission

_REPORT = os.environ.get("DFO_V2_CONFORMANCE_REPORT", "")
try:
    MODE = conformance.mode(os.environ)
except ValueError as error:
    raise pytest.UsageError(str(error)) from None

MARKER = "conformance_exempt"

_collected: list[conformance.Violation] = []
_counts = {"checked": 0, "exempted": 0}
ALL = "*"
_exempt: set[str] = set()


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        f"{MARKER}(reason, paths=()): the test's app is not the service; leave its responses, "
        "or those to the exact request paths given, out of the served-answer conformance check",
    )


def _worker_report() -> Path:
    worker = os.environ.get("PYTEST_XDIST_WORKER")
    return Path(f"{_REPORT}.{worker}") if worker else Path(_REPORT)


def _decoded(response: httpx.Response, body: bytes | None) -> bytes | None:
    encoding = response.headers.get("content-encoding", "identity").strip().lower()
    if body is None or encoding == "identity":
        return body
    if encoding == "gzip":
        return gzip.decompress(body)
    if encoding == "deflate":
        return zlib.decompress(body)
    return None


def _record(
    method: str, path: str, response: httpx.Response, body: bytes | None, *, composed: bool
) -> None:
    if ALL in _exempt or path in _exempt:
        _counts["exempted"] += 1
        return
    _counts["checked"] += 1
    body = _decoded(response, body)
    _collected.extend(
        conformance.check_parts(
            method, path, response.status_code, response.headers, body, composed=composed
        )
    )


# `TestClient` runs on the `httpx2` fork when installed, so its streams subclass that module's base.
class _CheckedStream(testclient.httpx.SyncByteStream):
    def __init__(
        self, inner: Any, request: httpx.Request, response: httpx.Response, *, composed: bool
    ) -> None:
        self._inner, self._request, self._response = inner, request, response
        self._composed = composed
        self._done = False

    def __iter__(self) -> Iterator[bytes]:
        chunks = []
        for chunk in self._inner:
            chunks.append(chunk)
            yield chunk
        self._finish(b"".join(chunks))

    def _finish(self, body: bytes | None) -> None:
        if not self._done:
            self._done = True
            _record(
                self._request.method,
                self._request.url.path,
                self._response,
                body,
                composed=self._composed,
            )

    def close(self) -> None:
        self._finish(None)
        self._inner.close()


class _AsyncCheckedStream(httpx.AsyncByteStream):
    def __init__(
        self, inner: Any, request: httpx.Request, response: httpx.Response, *, composed: bool
    ) -> None:
        self._inner, self._request, self._response = inner, request, response
        self._composed = composed
        self._done = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        chunks = []
        async for chunk in self._inner:
            chunks.append(chunk)
            yield chunk
        self._finish(b"".join(chunks))

    def _finish(self, body: bytes | None) -> None:
        if not self._done:
            self._done = True
            _record(
                self._request.method,
                self._request.url.path,
                self._response,
                body,
                composed=self._composed,
            )

    async def aclose(self) -> None:
        self._finish(None)
        await self._inner.aclose()


def _wrapped(
    request: httpx.Request, response: httpx.Response, *, app: object, sync: bool
) -> httpx.Response:
    if not conformance.in_scope(request.url.path):
        return response
    stream = _CheckedStream if sync else _AsyncCheckedStream
    response.stream = stream(
        response.stream, request, response, composed=conformance.is_composed(app)
    )
    return response


if MODE != "off":
    _sync_handle = _TestClientTransport.handle_request
    _async_handle = httpx.ASGITransport.handle_async_request

    def _handle_request(self: _TestClientTransport, request: httpx.Request) -> httpx.Response:
        return _wrapped(request, _sync_handle(self, request), app=self.app, sync=True)

    async def _handle_async_request(
        self: httpx.ASGITransport, request: httpx.Request
    ) -> httpx.Response:
        return _wrapped(request, await _async_handle(self, request), app=self.app, sync=False)

    _TestClientTransport.handle_request = _handle_request
    httpx.ASGITransport.handle_async_request = _handle_async_request


@pytest.fixture(autouse=True)
def _served_conformance(request: pytest.FixtureRequest) -> Iterator[None]:
    _collected.clear()
    _counts.update(checked=0, exempted=0)
    _exempt.clear()
    if MODE != "off" and (marker := request.node.get_closest_marker(MARKER)) is not None:
        reason = marker.args[0] if marker.args else marker.kwargs.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            pytest.fail(f"{MARKER} needs a reason string", pytrace=False)
        paths = marker.kwargs.get("paths", ())
        _exempt.update(paths if paths else (ALL,))
    yield
    if MODE == "off":
        return
    found, counts = list(_collected), dict(_counts)
    _collected.clear()
    _exempt.clear()
    if _REPORT and (counts["checked"] or counts["exempted"]):
        with _worker_report().open("a", encoding="utf-8") as report:
            report.write(json.dumps({"test": request.node.nodeid, **counts}) + "\n")
            for violation in found:
                line = {"test": request.node.nodeid, **violation.record()}
                report.write(json.dumps(line) + "\n")
    if MODE == "enforce" and found:
        lines = "\n".join(
            f"{v.method} {v.path} -> {v.status} [{v.operation}] {v.kind}: {v.detail}" for v in found
        )
        pytest.fail(f"{len(found)} contract violations:\n{lines}", pytrace=False)


def pytest_sessionfinish(session: pytest.Session) -> None:
    if MODE == "off" or not _REPORT or os.environ.get("PYTEST_XDIST_WORKER"):
        return
    target = Path(_REPORT)
    parts = sorted(target.parent.glob(f"{target.name}.gw*"))
    if not parts:
        return
    with target.open("a", encoding="utf-8") as merged:
        for part in parts:
            merged.write(part.read_text(encoding="utf-8"))
            part.unlink()


@pytest.fixture(autouse=True)
def bound_classes() -> Iterator[ClassAdmission]:
    with class_admission() as admission:
        yield admission


@pytest.fixture
def _related_reads_inline(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch):
    """A related read on a separate thread can miss its 1 s deadline when garbage collection pauses
    the worker. A test marked `related_read_threads` keeps the threads.
    """
    if request.node.get_closest_marker("related_read_threads") is None:
        from search.engine.region import related_read

        monkeypatch.setattr(related_read, "read_runner", InlineReads())
