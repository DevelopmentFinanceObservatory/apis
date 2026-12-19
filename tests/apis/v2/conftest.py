"""Checks every response a test here receives from a contract route against the strict contract.

The hook wraps the two transports that carry every in-process request: Starlette's
`TestClient` transport, under every `TestClient` and subclass, and `httpx.ASGITransport`, under
`httpx.AsyncClient`. Status, content type and headers are checked when the response arrives;
the body when the test has read the whole of it, so streamed responses keep streaming.

`DFO_V2_CONFORMANCE` selects the mode: `off`; `report`, which appends each violation as a JSON
line to the file `DFO_V2_CONFORMANCE_REPORT` names (one file per xdist worker, merged into it
when the session ends) and fails nothing; `enforce`, which also fails each test with
violations at teardown. Unset, the mode is `report` when the report variable is set and `off`
otherwise.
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

from tests.apis.v2 import conformance

_REPORT = os.environ.get("DFO_V2_CONFORMANCE_REPORT", "")
MODE = os.environ.get("DFO_V2_CONFORMANCE", "report" if _REPORT else "off")
if MODE not in {"off", "report", "enforce"}:
    raise pytest.UsageError(f"DFO_V2_CONFORMANCE must be off, report or enforce, not {MODE!r}")

# The violations and checked-response count of the running test.
_collected: list[conformance.Violation] = []
_checked = [0]


def _worker_report() -> Path:
    worker = os.environ.get("PYTEST_XDIST_WORKER")
    return Path(f"{_REPORT}.{worker}") if worker else Path(_REPORT)


def _decoded(response: httpx.Response, body: bytes | None) -> bytes | None:
    """The body as the client reads it; None for an encoding the check does not decode."""
    encoding = response.headers.get("content-encoding", "identity").strip().lower()
    if body is None or encoding == "identity":
        return body
    if encoding == "gzip":
        return gzip.decompress(body)
    if encoding == "deflate":
        return zlib.decompress(body)
    return None


def _record(method: str, path: str, response: httpx.Response, body: bytes | None) -> None:
    _checked[0] += 1
    body = _decoded(response, body)
    _collected.extend(
        conformance.check_parts(method, path, response.status_code, response.headers, body)
    )


# `TestClient` runs on the `httpx2` fork when it is installed, so its streams subclass that
# module's base.
class _CheckedStream(testclient.httpx.SyncByteStream):
    def __init__(self, inner: Any, request: httpx.Request, response: httpx.Response) -> None:
        self._inner, self._request, self._response = inner, request, response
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
            _record(self._request.method, self._request.url.path, self._response, body)

    def close(self) -> None:
        self._finish(None)
        self._inner.close()


class _AsyncCheckedStream(httpx.AsyncByteStream):
    def __init__(self, inner: Any, request: httpx.Request, response: httpx.Response) -> None:
        self._inner, self._request, self._response = inner, request, response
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
            _record(self._request.method, self._request.url.path, self._response, body)

    async def aclose(self) -> None:
        self._finish(None)
        await self._inner.aclose()


def _wrapped(request: httpx.Request, response: httpx.Response, *, sync: bool) -> httpx.Response:
    if not conformance.in_scope(request.url.path):
        return response
    stream = _CheckedStream if sync else _AsyncCheckedStream
    response.stream = stream(response.stream, request, response)
    return response


if MODE != "off":
    _sync_handle = _TestClientTransport.handle_request
    _async_handle = httpx.ASGITransport.handle_async_request

    def _handle_request(self: _TestClientTransport, request: httpx.Request) -> httpx.Response:
        return _wrapped(request, _sync_handle(self, request), sync=True)

    async def _handle_async_request(
        self: httpx.ASGITransport, request: httpx.Request
    ) -> httpx.Response:
        return _wrapped(request, await _async_handle(self, request), sync=False)

    _TestClientTransport.handle_request = _handle_request
    httpx.ASGITransport.handle_async_request = _handle_async_request


@pytest.fixture(autouse=True)
def _served_conformance(request: pytest.FixtureRequest) -> Iterator[None]:
    """Collects the test's violations; writes them in `report` mode and fails in `enforce`."""
    _collected.clear()
    _checked[0] = 0
    yield
    if MODE == "off":
        return
    found, checked = list(_collected), _checked[0]
    _collected.clear()
    if _REPORT and checked:
        with _worker_report().open("a", encoding="utf-8") as report:
            report.write(json.dumps({"test": request.node.nodeid, "checked": checked}) + "\n")
            for violation in found:
                line = {"test": request.node.nodeid, **violation.record()}
                report.write(json.dumps(line) + "\n")
    if MODE == "enforce" and found:
        lines = "\n".join(
            f"{v.method} {v.path} -> {v.status} [{v.operation}] {v.kind}: {v.detail}" for v in found
        )
        pytest.fail(f"{len(found)} contract violations:\n{lines}", pytrace=False)


def pytest_sessionfinish(session: pytest.Session) -> None:
    """Merges the per-worker report files into the named one, on the controlling process."""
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
