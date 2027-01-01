"""Tests the publish door's `Content-Encoding` handling through HTTP.

`_admit_publish_content_encoding` refuses unaccepted encodings in middleware.
The publish door checks a gzip request's principal, takes a work seat, reads the
body, and on the seat's thread measures, reserves and decodes it, refusing corrupt,
truncated, trailing, or oversized gzip data.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import functools
import gc
import gzip
import io
import json
import logging
import random
import threading
import time
import tracemalloc
import types
import weakref
import zlib
from collections.abc import Awaitable, Callable
from typing import Any

import pyarrow.parquet as pq
import pytest
from fastapi import APIRouter, FastAPI, Request
from fastapi.testclient import TestClient
from starlette.types import ASGIApp, Message

from dfo_apis.datasets.admission import admission
from dfo_apis.datasets.admission.admission import bounded_materialise_slot
from dfo_apis.datasets.admission.ledger import (
    ByteLedger,
    CallerClass,
    CapacityOverCeiling,
    Reservation,
    held_reservation,
)
from dfo_apis.datasets.admission.pricing import Price, PriceKind, stored_frame_compare
from dfo_apis.datasets.analysis import published
from dfo_apis.datasets.analysis.published import (
    PublishResult,
)
from dfo_apis.datasets.doors.computed import publish, publish_body
from dfo_apis.datasets.doors.computed.publish import (
    INFLATE_STEP_BYTES,
    PublishBodyEncodingInvalid,
    build_publish_door,
    publish_body_over_cap,
    publish_charge,
    publish_decoded_cap,
)
from dfo_apis.datasets.execution.deps import Deps, build_ledger
from dfo_apis.datasets.render import renditions
from dfo_apis.datasets.render.renditions import CANONICAL_FRAME_RENDERING
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.versions.storage.version_store import LiveVersionRecordWriter
from dfo_apis.datasets.wire.codes.catalogue import DATASETS_CODE_CATALOGUE
from dfo_apis.datasets.wire.models.publish import PublishFrameRequest, PublishFrameResponse
from dfo_apis.datasets.wire.records.versions import ArtifactRecord, VersionRecord
from dfo_apis.datasets.wire.version import DATASETS_CAPABILITY_VERSION
from dfo_apis.stores.artifacts.inventory import LiveArtifactInventory
from dfo_apis.stores.artifacts.store import LiveArtifactStore, Tier
from dfo_apis.stores.dataset_records.snapshot import EVERY_FACTS_ROW, LiveSnapshotReader
from dfo_apis.stores.dataset_records.version_facts import FrameLineage
from dfo_data_tools.materialise.frames.frame_build import build_frame
from dfo_data_tools.materialise.output.formats import (
    CANONICAL_FRAME_MEDIA_TYPE,
    FRAME1_MEDIA_TYPE,
    write_frame1,
)
from dfo_data_tools.platform.web.app import Surface, create_app
from dfo_data_tools.platform.web.doors import endpoint_exemplars
from tests.apis.datasets._deps_doubles import fake_deps_cell, settings_with
from tests.apis.datasets._snapshot_doubles import make_client_for_door
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore
from tests.apis.stores.artifacts.conftest import FakeGCSClient

# The admission checks run before the request scope binds a release, so the tests bind none of their own.
pytestmark = pytest.mark.usefixtures("release_from_request_scope")

_PUBLISH_ROUTE = "/api/datasets/frames/publish"
_PRINCIPAL = "publisher-principal"
_AUTH_HEADERS = {"x-dfo-principal": _PRINCIPAL}
_JSON = {"content-type": "application/json"}
_GZIP = {**_JSON, "content-encoding": "gzip"}
_MIB = 2**20


def _client(
    *, pool_size: int | None = None, ledger: ByteLedger | None = None, **settings_update: object
) -> TestClient:
    """Wires shared SQLite stores so a publish succeeds and a replay compares stored bytes.
    `ledger` replaces the surface's byte ledger, and `settings_update` replaces settings
    fields, as the ledger tests size the ledger."""
    return _client_and_deps(pool_size=pool_size, ledger=ledger, **settings_update)[0]


def _client_and_deps(
    *, pool_size: int | None = None, ledger: ByteLedger | None = None, **settings_update: object
) -> tuple[TestClient, Deps]:
    """`_client`, with the `Deps` its door serves from."""
    store = FakeVersionRecordDatasetStore()
    artifact_store = LiveArtifactStore(
        buckets={Tier.working: "working-bucket", Tier.pinned: "pinned-bucket"},
        inventory=LiveArtifactInventory(store=store),
        client=FakeGCSClient(),
    )
    settings = DatasetsBuildSettings.from_env()
    if pool_size is not None:
        settings = settings_with(settings, update={"work_max_concurrency": pool_size})
    if settings_update:
        settings = settings_with(settings, update=settings_update)
    cell = fake_deps_cell(
        settings=settings,
        artifact_store=artifact_store,
        snapshot_reader=LiveSnapshotReader(store=store, facts_stamp=EVERY_FACTS_ROW),
        version_writer=LiveVersionRecordWriter(store=store),
        **({} if ledger is None else {"materialise_ledger": ledger}),
    )
    door = build_publish_door(
        deps=cell, settings=settings, allowed_principals=frozenset({_PRINCIPAL})
    )
    return make_client_for_door(door), cell.bundle()


def _body_bytes() -> bytes:
    rows = [
        {
            "stat_var": "dcid:Exemplar",
            "time_period": str(2000 + offset),
            "value": float(offset),
            "recipient": "country/KEN",
        }
        for offset in range(50)
    ]
    return json.dumps(
        {
            "schema_version": 1,
            "spec_id": "ops_abc123",
            "content_version": "ocv_abc123",
            "role_keys": ["recipient"],
            "rows": rows,
            "input_content_versions": ["cv_00000000000000000000000000abc123"],
        }
    ).encode()


def _encoded(body: bytes, encoding: str) -> bytes:
    return gzip.compress(body) if encoding == "gzip" else body


async def _asgi_post(
    app: FastAPI,
    receive: Callable[[], Awaitable[Message]],
    *,
    content_length: int,
    encoding: str,
    principal: str | None = _PRINCIPAL,
) -> tuple[int, dict[str, object]]:
    """POST through the app's ASGI stack with a caller-driven `receive`, returning the status and JSON."""
    headers = [
        (b"content-type", b"application/json"),
        (b"content-length", str(content_length).encode()),
        (b"content-encoding", encoding.encode()),
    ]
    if principal is not None:
        headers.append((b"x-dfo-principal", principal.encode()))
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": _PUBLISH_ROUTE,
        "raw_path": _PUBLISH_ROUTE.encode(),
        "root_path": "",
        "query_string": b"",
        "headers": headers,
        "client": ("127.0.0.1", 1),
        "server": ("testserver", 80),
        "state": {},
    }
    sent: list[Message] = []

    async def send(message: Message) -> None:
        sent.append(message)

    await app(scope, receive, send)
    [status] = [message["status"] for message in sent if message["type"] == "http.response.start"]
    body = b"".join(
        message.get("body", b"") for message in sent if message["type"] == "http.response.body"
    )
    return status, json.loads(body)


@pytest.fixture
def inflations(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    """Records every decompressor the door creates, so a test can assert it never inflated."""
    created: list[object] = []

    def recording_decompressobj(*args: object, **kwargs: object) -> object:
        decompressor = zlib.decompressobj(*args, **kwargs)
        created.append(decompressor)
        return decompressor

    monkeypatch.setattr(
        publish,
        "zlib",
        types.SimpleNamespace(decompressobj=recording_decompressobj, error=zlib.error),
    )
    return created


def _zero_bomb(decoded_bytes: int) -> bytes:
    """Gzip `decoded_bytes` zero bytes without holding them, about 1,000 to 1 compressed."""
    compressor = zlib.compressobj(level=9, wbits=31)
    step = b"\0" * INFLATE_STEP_BYTES
    parts = [compressor.compress(step) for _ in range(decoded_bytes // len(step))]
    parts.append(compressor.flush())
    return b"".join(parts)


@pytest.mark.parametrize("encoding", ["gzip", "GZIP", " gzip "])
def test_gzip_body_publishes_the_same_frame_as_its_identity_form(encoding: str) -> None:
    """A gzip replay of an identity publish is idempotent, so the door stored identical bytes."""
    client = _client()
    body = _body_bytes()

    identity = client.post(_PUBLISH_ROUTE, content=body, headers={**_JSON, **_AUTH_HEADERS})
    assert identity.status_code == 200, identity.text
    assert identity.json()["published"]["created"] is True

    gzipped = client.post(
        _PUBLISH_ROUTE,
        content=gzip.compress(body, compresslevel=1),
        headers={**_JSON, "content-encoding": encoding, **_AUTH_HEADERS},
    )
    assert gzipped.status_code == 200, gzipped.text
    assert gzipped.json()["published"]["created"] is False
    assert (
        gzipped.json()["published"]["artifact_digest"]
        == identity.json()["published"]["artifact_digest"]
    )


def test_gzip_body_publishes_on_a_fresh_pair() -> None:
    client = _client()

    response = client.post(
        _PUBLISH_ROUTE, content=gzip.compress(_body_bytes()), headers={**_GZIP, **_AUTH_HEADERS}
    )

    assert response.status_code == 200, response.text
    assert response.json()["published"]["created"] is True


def test_explicit_identity_encoding_publishes() -> None:
    client = _client()

    response = client.post(
        _PUBLISH_ROUTE,
        content=_body_bytes(),
        headers={**_JSON, "content-encoding": "identity", **_AUTH_HEADERS},
    )

    assert response.status_code == 200, response.text
    assert response.json()["published"]["created"] is True


@pytest.mark.parametrize("encoding", ["br", "deflate", "x-gzip", "gzip, identity", "gzip, gzip"])
def test_unaccepted_encoding_refuses_before_reading_the_body(encoding: str) -> None:
    """The refusal comes from middleware: no principal is sent and the body is not valid gzip."""
    client = _client()

    response = client.post(
        _PUBLISH_ROUTE,
        content=b"irrelevant -- never read",
        headers={**_JSON, "content-encoding": encoding},
    )

    assert response.status_code == 400
    body = response.json()
    assert body["code"] == "request_invalid"
    assert body["retryable"] is False
    assert f"Content-Encoding {encoding.lower()!r} is not accepted" in body["detail"]


def test_repeated_content_encoding_headers_refuse() -> None:
    client = _client()

    response = client.post(
        _PUBLISH_ROUTE,
        content=gzip.compress(_body_bytes()),
        headers=[
            ("content-type", "application/json"),
            ("content-encoding", "gzip"),
            ("content-encoding", "gzip"),
            ("x-dfo-principal", _PRINCIPAL),
        ],
    )

    assert response.status_code == 400
    assert "is not accepted" in response.json()["detail"]


@pytest.mark.parametrize(
    ("content", "detail"),
    [
        (b"{not gzip at all}", "not valid gzip data"),
        (gzip.compress(b'{"spec_id": "ops_abc123"}')[:-12], "truncated"),
        (gzip.compress(b'{"spec_id": "ops_abc123"}') + b"trailing", "after the end of its gzip"),
        (gzip.compress(b"{}") + gzip.compress(b"{}"), "after the end of its gzip"),
    ],
    ids=["corrupt", "truncated", "trailing-bytes", "second-member"],
)
def test_invalid_gzip_refuses_request_invalid(content: bytes, detail: str) -> None:
    client = _client()

    response = client.post(_PUBLISH_ROUTE, content=content, headers={**_GZIP, **_AUTH_HEADERS})

    assert response.status_code == 400
    body = response.json()
    assert body["code"] == "request_invalid"
    assert body["retryable"] is False
    assert detail in body["detail"]


class _CountingDecompressor:
    """Wraps a real decompressor and counts the decoded bytes it hands the door."""

    def __init__(self, inner: zlib._Decompress) -> None:
        self._inner = inner
        self.decoded = 0
        self.largest_piece = 0

    def _count(self, piece: bytes) -> bytes:
        self.decoded += len(piece)
        self.largest_piece = max(self.largest_piece, len(piece))
        return piece

    def decompress(self, data: bytes, max_length: int = 0) -> bytes:
        return self._count(self._inner.decompress(data, max_length))

    def flush(self) -> bytes:
        return self._count(self._inner.flush())

    def __getattr__(self, name: str) -> object:
        return getattr(self._inner, name)


def test_gzip_bomb_refuses_without_decoding_past_the_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A body that inflates 256-fold past the bound stops within one step of it and refuses
    `over_ceiling` at the bound, counting the bytes decoded when it stopped."""
    limit = 2 * INFLATE_STEP_BYTES
    decoded_size = 256 * limit
    bomb = _zero_bomb(decoded_size)
    assert len(bomb) < limit  # passes the Content-Length check, so only inflation can refuse

    decompressors: list[_CountingDecompressor] = []

    def counting_decompressobj(*args: object, **kwargs: object) -> _CountingDecompressor:
        decompressor = _CountingDecompressor(zlib.decompressobj(*args, **kwargs))
        decompressors.append(decompressor)
        return decompressor

    monkeypatch.setattr(publish, "MAX_PUBLISH_BODY_BYTES", limit)
    monkeypatch.setattr(
        publish,
        "zlib",
        types.SimpleNamespace(decompressobj=counting_decompressobj, error=zlib.error),
    )
    client = _client()

    response = client.post(_PUBLISH_ROUTE, content=bomb, headers={**_GZIP, **_AUTH_HEADERS})

    assert response.status_code == 422
    body = response.json()
    assert (body["code"], body["ceiling_kind"], body["cap"]) == (
        "over_ceiling",
        "publish_body_decoded_bytes",
        limit,
    )

    [decompressor] = decompressors
    assert body["count"] == decompressor.decoded
    assert limit < decompressor.decoded <= limit + INFLATE_STEP_BYTES
    assert decompressor.largest_piece <= INFLATE_STEP_BYTES
    assert decompressor.decoded * 64 < decoded_size


def test_gzip_body_at_exactly_the_bound_is_decoded(monkeypatch: pytest.MonkeyPatch) -> None:
    """The bound is inclusive: a body decoding to exactly the limit reaches JSON decoding."""
    limit = 2 * INFLATE_STEP_BYTES
    monkeypatch.setattr(publish, "MAX_PUBLISH_BODY_BYTES", limit)
    client = _client()
    body = _body_bytes()
    padded = body + b" " * (limit - len(body))

    response = client.post(
        _PUBLISH_ROUTE, content=gzip.compress(padded), headers={**_GZIP, **_AUTH_HEADERS}
    )

    assert response.status_code == 200, response.text

    over = client.post(
        _PUBLISH_ROUTE, content=gzip.compress(padded + b" "), headers={**_GZIP, **_AUTH_HEADERS}
    )
    assert over.status_code == 422
    assert (over.json()["code"], over.json()["cap"]) == ("over_ceiling", limit)


@pytest.mark.parametrize(
    "principal_headers",
    [{}, {"x-dfo-principal": "someone-else"}],
    ids=["missing", "unlisted"],
)
def test_unauthorized_gzip_body_refuses_before_inflating(
    principal_headers: dict[str, str], inflations: list[object]
) -> None:
    """The door decodes nothing for a caller it will refuse, even when the gzip body is valid."""
    client = _client()

    response = client.post(
        _PUBLISH_ROUTE,
        content=gzip.compress(_body_bytes()),
        headers={**_GZIP, **principal_headers},
    )

    assert response.status_code == 403
    assert response.json()["code"] == "publish_not_permitted"
    assert inflations == []


def test_gzip_body_with_content_length_over_the_bound_refuses_in_middleware(
    inflations: list[object],
) -> None:
    client, deps = _client_and_deps()
    cap = publish_decoded_cap(deps.materialise_ledger, caller=CallerClass.outside)

    response = client.post(
        _PUBLISH_ROUTE,
        content=gzip.compress(_body_bytes()),
        headers={**_GZIP, **_AUTH_HEADERS, "content-length": str(cap + 1)},
    )

    assert response.status_code == 422
    body = response.json()
    assert (body["code"], body["ceiling_kind"], body["count"], body["cap"]) == (
        "over_ceiling",
        "publish_body_decoded_bytes",
        cap + 1,
        cap,
    )
    assert inflations == []


@pytest.mark.parametrize("encoding", ["identity", "gzip"])
def test_client_disconnect_mid_body_refuses_request_invalid_without_an_error_log(
    encoding: str, caplog: pytest.LogCaptureFixture
) -> None:
    """A gzip read answers a disconnect with the 400 FastAPI gives an identity read."""
    app = _client().app
    body = _encoded(_body_bytes(), encoding)
    messages: list[Message] = [
        {"type": "http.request", "body": body[:20], "more_body": True},
        {"type": "http.disconnect"},
    ]

    async def receive() -> Message:
        return messages.pop(0) if messages else {"type": "http.disconnect"}

    with caplog.at_level(logging.ERROR):
        status, problem = asyncio.run(
            _asgi_post(app, receive, content_length=len(body), encoding=encoding)
        )

    assert status == 400
    assert problem["code"] == "request_invalid"
    assert problem["detail"] == "There was an error parsing the body"
    assert [record for record in caplog.records if record.levelno >= logging.ERROR] == []


def _second_publish_while_first_holds_the_permit(
    *,
    encoding: str,
    first_holds_permit_in: str,
    second_principal: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[int, dict[str, object], int]:
    """Sends a second publish while the first holds the door's only permit, mid-body or mid-build.

    Returns the second publish's status, problem, and how often it read its body.
    """
    # Two threads seat one outside caller (`DatasetsBuildSettings.work_outside_seats`).
    app = _client(pool_size=2).app
    body = _encoded(_body_bytes(), encoding)
    build_started = threading.Event()
    finish_build = threading.Event()

    def stalled_publish_frame(**kwargs: object) -> PublishResult:
        build_started.set()
        finish_build.wait(timeout=10)
        return PublishResult(
            spec_id="ops_abc123",
            content_version="ocv_abc123",
            artifact_digest="sha256:" + "0" * 64,
            created=True,
        )

    if first_holds_permit_in == "build":
        _stub_publish(monkeypatch, store=stalled_publish_frame)

    async def scenario() -> tuple[int, int, dict[str, object], int]:
        first_reading = asyncio.Event()
        finish_body = asyncio.Event()
        first_messages: list[Message] = [{"type": "http.request", "body": body, "more_body": False}]

        async def first_receive() -> Message:
            first_reading.set()
            if first_holds_permit_in == "body":
                await finish_body.wait()
            if first_messages:
                return first_messages.pop()
            await asyncio.Event().wait()  # no further client message
            raise AssertionError("unreachable")

        second_reads = 0

        async def second_receive() -> Message:
            nonlocal second_reads
            second_reads += 1
            return {"type": "http.request", "body": body, "more_body": False}

        first = asyncio.create_task(
            _asgi_post(app, first_receive, content_length=len(body), encoding=encoding)
        )
        reading = asyncio.create_task(first_reading.wait())
        await asyncio.wait({first, reading}, return_when=asyncio.FIRST_COMPLETED)
        assert first_reading.is_set(), f"the first publish answered unread: {first.result()}"
        if first_holds_permit_in == "build":
            assert await asyncio.to_thread(build_started.wait, 10)
        second_status, second_problem = await _asgi_post(
            app,
            second_receive,
            content_length=len(body),
            encoding=encoding,
            principal=second_principal,
        )
        finish_body.set()
        finish_build.set()
        first_status, _ = await first
        return first_status, second_status, second_problem, second_reads

    first_status, second_status, second_problem, second_reads = asyncio.run(scenario())
    assert first_status == 200
    return second_status, second_problem, second_reads


@pytest.mark.parametrize("encoding", ["identity", "gzip"])
@pytest.mark.parametrize("first_holds_permit_in", ["body", "build"])
def test_publish_without_a_free_permit_refuses_before_reading_its_body(
    encoding: str, first_holds_permit_in: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    status, problem, reads = _second_publish_while_first_holds_the_permit(
        encoding=encoding,
        first_holds_permit_in=first_holds_permit_in,
        second_principal=_PRINCIPAL,
        monkeypatch=monkeypatch,
    )

    assert status == 503
    assert problem["code"] == "service_unavailable"
    assert problem["retryable"] is True
    assert reads == 0


@pytest.mark.parametrize("encoding", ["identity", "gzip"])
@pytest.mark.parametrize("principal", [None, "someone-else"], ids=["missing", "unlisted"])
def test_unauthorized_publish_refuses_without_taking_a_permit_or_reading_its_body(
    encoding: str, principal: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the only permit held, an unauthorized caller gets 403 rather than the 503 a permit would give."""
    status, problem, reads = _second_publish_while_first_holds_the_permit(
        encoding=encoding,
        first_holds_permit_in="body",
        second_principal=principal,
        monkeypatch=monkeypatch,
    )

    assert status == 403
    assert problem["code"] == "publish_not_permitted"
    assert reads == 0


class _StepLimitedDecompressor:
    """Wraps a real decompressor and fails the test once the door calls it too often.

    A decode loop that stalls spins without awaiting, so no timeout can interrupt it.
    The call limit turns that spin into a failure.
    """

    def __init__(self, inner: zlib._Decompress, *, max_calls: int) -> None:
        self._inner = inner
        self._calls_left = max_calls

    def decompress(self, data: bytes, max_length: int = 0) -> bytes:
        self._calls_left -= 1
        if self._calls_left < 0:
            pytest.fail("the gzip decode loop did not terminate")
        return self._inner.decompress(data, max_length)

    def __getattr__(self, name: str) -> object:
        return getattr(self._inner, name)


def test_trailing_bytes_after_a_member_larger_than_one_step_refuse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A member that outgrows one inflate step, then trailing bytes, refuses instead of spinning."""
    monkeypatch.setattr(
        publish,
        "zlib",
        types.SimpleNamespace(
            decompressobj=lambda *a, **k: _StepLimitedDecompressor(
                zlib.decompressobj(*a, **k), max_calls=10
            ),
            error=zlib.error,
        ),
    )
    sent = gzip.compress(b"x" * (INFLATE_STEP_BYTES + 1)) + b"trailing"

    with pytest.raises(PublishBodyEncodingInvalid, match="after the end of its gzip"):
        publish.inflate_gzip(sent, limit=4 * INFLATE_STEP_BYTES)


_KIB = 1024


def _rows_body(rows: int) -> bytes:
    """A publish body of `rows` distinct rows, which gzip compresses about tenfold."""
    return json.dumps(
        {
            "schema_version": 1,
            "spec_id": "ops_abc123",
            "content_version": "ocv_abc123",
            "role_keys": ["recipient"],
            "rows": [
                {
                    "stat_var": "dcid:Exemplar",
                    "time_period": str(1900 + offset % 120),
                    "value": offset * 1.37,
                    "recipient": f"country/K{offset:06d}",
                }
                for offset in range(rows)
            ],
            "input_content_versions": ["cv_00000000000000000000000000abc123"],
        }
    ).encode()


class _ReserveLog:
    """Records each ledger ask and its caller class, then defers to the ledger."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.asks: list[tuple[int, CallerClass]] = []
        reserve, try_reserve = ByteLedger.reserve, ByteLedger.try_reserve

        def logged(ledger, ask, *, caller, **kwargs):
            self.asks.append((ask, caller))
            return reserve(ledger, ask, caller=caller, **kwargs)

        def logged_try(ledger, ask, *, caller):
            self.asks.append((ask, caller))
            return try_reserve(ledger, ask, caller=caller)

        monkeypatch.setattr(ByteLedger, "reserve", logged)
        monkeypatch.setattr(ByteLedger, "try_reserve", logged_try)


def _seats_held(deps: Deps) -> dict[CallerClass, int]:
    """The work seats each caller class holds."""
    seats = deps.work_executor.seats
    assert seats is not None
    return seats.held()


def _stub_publish_frame(**kwargs: object) -> PublishResult:
    return PublishResult(
        spec_id="ops_abc123",
        content_version="ocv_abc123",
        artifact_digest="sha256:" + "0" * 64,
        created=True,
    )


def _stub_publish(
    monkeypatch: pytest.MonkeyPatch, *, store: Callable[..., object] = _stub_publish_frame
) -> None:
    """Run `store` in place of the publish's store, inside its reservation
    (`publish.store_published_frame`), and record nothing after it, answering
    `_stub_publish_frame()` (`publish.record_published_frame`)."""
    monkeypatch.setattr(publish, "store_published_frame", store)
    monkeypatch.setattr(
        publish, "record_published_frame", lambda stored, **kwargs: _stub_publish_frame()
    )


@pytest.mark.parametrize("trailer", ["true", "overstated"])
def test_a_gzip_publish_reserves_its_charge_per_measured_byte(
    trailer: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The door measures a gzip body by inflating it before it asks the ledger, and asks
    `publish_charge` of the size it measured. A body of about 77 KiB whose
    trailer states 11,000,000 bytes, a size deflate could decode from that length and the
    outside cap admits, refuses as invalid gzip with no ask made, so no outside ask waits behind
    it."""
    log = _ReserveLog(monkeypatch)
    _stub_publish(monkeypatch)
    client, deps = _client_and_deps()
    decoded = _rows_body(9_500)
    honest = gzip.compress(decoded)
    stated = 11_000_000
    assert stated <= len(honest) * 1032
    assert publish_charge(stated) <= deps.materialise_ledger.cap(CallerClass.outside)
    sent = honest if trailer == "true" else honest[:-4] + stated.to_bytes(4, "little")

    response = client.post(_PUBLISH_ROUTE, content=sent, headers={**_GZIP, **_AUTH_HEADERS})

    if trailer == "true":
        assert response.status_code == 200, response.text
        assert log.asks == [(publish_charge(len(decoded)), CallerClass.outside)]
    else:
        assert response.status_code == 400, response.text
        assert response.json()["code"] == "request_invalid"
        assert log.asks == []
    assert deps.materialise_ledger.queued() == 0
    assert sum(deps.materialise_ledger.held_by_class().values()) == 0


def test_a_gzip_publish_keeps_inflated_bytes_only_inside_its_reservation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The measuring inflation keeps nothing, stops at the cap and runs with nothing reserved.
    The inflation that keeps the bytes runs inside the reservation, under the publish's work
    seat, and keeps no more than the measured size."""
    decoded = _body_bytes()
    seen: list[tuple[bool, int, dict[CallerClass, int], dict[CallerClass, int]]] = []
    inflate = publish.inflate_gzip
    client, deps = _client_and_deps()

    def watched_inflate(body: bytes, *, limit: int, keep: bool = True, see=None):
        seen.append(
            (
                keep,
                limit,
                deps.materialise_ledger.held_by_class(),
                _seats_held(deps),
            )
        )
        return inflate(body, limit=limit, keep=keep, see=see)

    monkeypatch.setattr(publish, "inflate_gzip", watched_inflate)

    response = client.post(
        _PUBLISH_ROUTE, content=gzip.compress(decoded), headers={**_GZIP, **_AUTH_HEADERS}
    )

    assert response.status_code == 200, response.text
    seat = {CallerClass.studio: 0, CallerClass.outside: 1, CallerClass.background: 0}
    held = publish_charge(len(decoded))
    cap = publish_decoded_cap(deps.materialise_ledger, caller=CallerClass.outside)
    assert seen == [
        (False, cap, dict.fromkeys(CallerClass, 0), seat),
        (True, len(decoded), {**dict.fromkeys(CallerClass, 0), CallerClass.outside: held}, seat),
    ]


_LEDGER_400 = {
    "materialise_budget_bytes": 1_350 * _MIB,
    "materialise_build_charge_bytes": 400 * _MIB,
    "materialise_flat_charge_bytes": 400 * _MIB,
    "materialise_studio_reserve_bytes": 400 * _MIB,
}


@pytest.mark.parametrize(
    ("settings_update", "held_asks"),
    [
        # Default settings: an outside build and a 10 MB publish hold 665 of the 960 MiB the
        # outside class may hold, so no build or flat charge fits beside them.
        ({}, ("build", publish_charge(10_000_000))),
        # Builds of 400 MiB: two hold 800 of the 950 MiB outside cap, and a third cannot fit.
        (_LEDGER_400, ("build", "build")),
    ],
    ids=["build-and-publish-on-defaults", "two-builds-fill-the-outside-cap"],
)
def test_a_small_publish_is_admitted_at_once_while_builds_hold_the_outside_cap(
    settings_update: dict[str, int],
    held_asks: tuple[str | int, ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A publish of about 20 KB asks its charge per decoded byte and no more, so it is granted
    within a wait of a tenth of a second while the outside class holds all but a few MiB of
    its cap, with no build charge free beside the holders."""
    log = _ReserveLog(monkeypatch)
    _stub_publish(monkeypatch)
    client, deps = _client_and_deps(materialise_wait_seconds=0.1, **settings_update)
    ledger = deps.materialise_ledger
    held = [
        ledger.try_reserve(
            ledger.build_charge if ask == "build" else ask, caller=CallerClass.outside
        )
        for ask in held_asks
    ]
    decoded = _rows_body(180)
    assert 15_000 < len(decoded) < 25_000
    try:
        assert all(reservation is not None for reservation in held)
        free = ledger.cap(CallerClass.outside) - ledger.held_by_class()[CallerClass.outside]
        assert free < ledger.flat_charge
        assert ledger.try_reserve(ledger.build_charge, caller=CallerClass.outside) is None

        response = client.post(
            _PUBLISH_ROUTE, content=gzip.compress(decoded), headers={**_GZIP, **_AUTH_HEADERS}
        )
    finally:
        for reservation in held:
            if reservation is not None:
                reservation.release()

    assert response.status_code == 200, response.text
    assert log.asks[-1] == (publish_charge(len(decoded)), CallerClass.outside)


# What presentation-mcp sends for a Studio conversation's publish: the caller principal that
# vouches for it and the conversation as its caller.
_CALLER_PRINCIPAL = "presentation-caller-secret"
_STUDIO_CALLER = {
    "x-dfo-caller-principal": _CALLER_PRINCIPAL,
    "x-dfo-caller": "conversation:" + "ab" * 16,
}


@pytest.mark.parametrize(
    ("caller_headers", "caller"),
    [
        ({}, CallerClass.outside),
        (_STUDIO_CALLER, CallerClass.studio),
        (
            {
                "x-dfo-caller-principal": _CALLER_PRINCIPAL,
                "x-dfo-caller": "ip:203.0.113.7",
                "x-dfo-surface": "studio",
            },
            CallerClass.outside,
        ),
    ],
    ids=["outside", "vouched-studio", "vouched-address-naming-studio"],
)
def test_a_publish_past_its_class_cap_refuses_over_ceiling_before_it_asks(
    caller_headers: dict[str, str], caller: CallerClass, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a ledger whose class caps leave room for the charge of a 35,000-byte publish for
    Studio and a 23,350-byte one for other callers (`publish_charge`), a publish may decode to
    its class's room: a body between the two is admitted for a vouched Studio conversation and
    refused `over_ceiling` for the others, as an identity body before its stream is read. A
    gzip body past the Studio room refuses at each class's own cap once its inflation counts
    past it. No refusal asks for bytes, and an admitted publish charges its caller's class."""
    monkeypatch.setenv("DFO_CALLER_PRINCIPAL", _CALLER_PRINCIPAL)
    log = _ReserveLog(monkeypatch)
    _stub_publish(monkeypatch)
    reserve = publish_charge(11_650) - publish_charge(0)
    client, deps = _client_and_deps(
        materialise_budget_bytes=publish_charge(35_000),
        materialise_build_charge_bytes=reserve,
        materialise_flat_charge_bytes=reserve,
        materialise_studio_reserve_bytes=reserve,
        materialise_background_cap_bytes=reserve,
        # Charges this small admit about 1,900 holders, which the pool must serve.
        store_pool_size=4_000,
    )
    cap = publish_decoded_cap(deps.materialise_ledger, caller=caller)
    assert cap == (35_000 if caller is CallerClass.studio else 23_350)
    headers = {**_AUTH_HEADERS, **caller_headers}
    between = _rows_body(280)
    assert 23_350 < len(between) <= 35_000
    over = _rows_body(450)
    assert len(over) > 35_000

    middle = client.post(_PUBLISH_ROUTE, content=between, headers={**_JSON, **headers})
    past = client.post(_PUBLISH_ROUTE, content=gzip.compress(over), headers={**_GZIP, **headers})

    problem = past.json()
    assert (past.status_code, problem["code"], problem["ceiling_kind"], problem["cap"]) == (
        422,
        "over_ceiling",
        "publish_body_decoded_bytes",
        cap,
    )
    if caller is CallerClass.studio:
        assert middle.status_code == 200, middle.text
        assert log.asks == [(publish_charge(len(between)), caller)]
    else:
        assert (middle.status_code, middle.json()["cap"]) == (422, cap), middle.text
        assert log.asks == []


@pytest.mark.parametrize("sent", [b"", b"{}"], ids=["empty", "small"])
def test_a_class_whose_cap_holds_no_publish_charge_refuses_every_publish(
    sent: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a 120 MiB ledger every class cap is below `publish_charge(0)`, the 128 MiB an empty
    body reserves, so a publish of any length, none included, refuses `over_ceiling` with a
    cap of 0 before it is read, and asks the ledger nothing."""
    log = _ReserveLog(monkeypatch)
    client, deps = _client_and_deps(
        materialise_budget_bytes=120 * _MIB,
        materialise_build_charge_bytes=100 * _MIB,
        materialise_flat_charge_bytes=100 * _MIB,
        materialise_studio_reserve_bytes=0,
        materialise_background_cap_bytes=100 * _MIB,
    )
    assert deps.materialise_ledger.cap(CallerClass.outside) < publish_charge(0)

    response = client.post(_PUBLISH_ROUTE, content=sent, headers={**_JSON, **_AUTH_HEADERS})

    problem = response.json()
    assert (response.status_code, problem["code"], problem["ceiling_kind"], problem["cap"]) == (
        422,
        "over_ceiling",
        "publish_body_decoded_bytes",
        0,
    ), response.text
    assert log.asks == []


def test_a_publish_refused_by_its_class_cap_is_refused_for_capacity() -> None:
    """A class whose cap holds no publish, or holds less than the largest body any instance
    admits, refuses for capacity (`CapacityOverCeiling`), which no comparison reads as a
    verdict. A body past `MAX_PUBLISH_BODY_BYTES` refuses for its size on every instance."""
    none_fits = ByteLedger(
        budget_bytes=120 * _MIB,
        studio_reserve_bytes=0,
        background_cap_bytes=100 * _MIB,
        build_charge=100 * _MIB,
        flat_charge=100 * _MIB,
    )
    with pytest.raises(CapacityOverCeiling):
        publish_decoded_cap(none_fits, caller=CallerClass.outside)

    room = publish.MAX_PUBLISH_BODY_BYTES - 1
    refused = {
        cap: publish_body_over_cap(count=cap + 1, cap=cap, measured=True)
        for cap in (room, publish.MAX_PUBLISH_BODY_BYTES)
    }
    assert isinstance(refused[room], CapacityOverCeiling)
    assert not isinstance(refused[publish.MAX_PUBLISH_BODY_BYTES], CapacityOverCeiling)


def test_a_background_publish_is_held_to_the_outside_cap() -> None:
    """A background caller's publish is admitted up to the room the outside class's cap leaves
    (`pricing.class_cap`), here `MAX_PUBLISH_BODY_BYTES`, though its own class's cap holds the
    charge of a smaller body: its reservation declines what its class cannot hold, since a
    foreground caller could publish it."""
    ledger = build_ledger(DatasetsBuildSettings.from_env())
    background = publish_decoded_cap(ledger, caller=CallerClass.background)

    assert background == publish_decoded_cap(ledger, caller=CallerClass.outside)
    assert background == publish.MAX_PUBLISH_BODY_BYTES
    assert publish_charge(background) > ledger.cap(CallerClass.background)


@pytest.mark.parametrize(
    ("character", "per_byte"), [("e", 1), ("\u00e9", 1), ("\u20ac", 2), ("\U0001f600", 4)]
)
@pytest.mark.parametrize("encoding", ["identity", "gzip"])
def test_a_publish_is_charged_the_bytes_its_decoded_text_takes(
    character: str, per_byte: int, encoding: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A body whose text holds a character past Latin-1 decodes to two bytes a character, and
    one past the Basic Multilingual Plane to four, so its publish asks `publish_charge` with
    that many text bytes a body byte. On a ledger whose outside cap holds the body's charge as
    if its text took one byte a character and no more, such a body refuses `over_ceiling`
    before it asks, and the rest publish."""
    log = _ReserveLog(monkeypatch)
    _stub_publish(monkeypatch)
    decoded = _body_bytes().replace(b"country/KEN", f"country/K{character}N".encode(), 1)
    sent = _encoded(decoded, encoding)
    headers = {**(_GZIP if encoding == "gzip" else _JSON), **_AUTH_HEADERS}
    reserve = publish_charge(1_000) - publish_charge(0)
    tight, _ = _client_and_deps(
        materialise_budget_bytes=publish_charge(len(decoded)) + reserve,
        materialise_build_charge_bytes=reserve,
        materialise_flat_charge_bytes=reserve,
        materialise_studio_reserve_bytes=reserve,
        materialise_background_cap_bytes=reserve,
        store_pool_size=200_000,
    )

    charged = _client().post(_PUBLISH_ROUTE, content=sent, headers=headers)
    fitted = tight.post(_PUBLISH_ROUTE, content=sent, headers=headers)

    assert charged.status_code == 200, charged.text
    ask = publish_charge(len(decoded), text_bytes_per_byte=per_byte)
    if per_byte == 1:
        assert fitted.status_code == 200, fitted.text
        assert log.asks == [(ask, CallerClass.outside)] * 2
    else:
        problem = fitted.json()
        assert (fitted.status_code, problem["code"], problem["ceiling_kind"]) == (
            422,
            "over_ceiling",
            "publish_body_decoded_bytes",
        ), fitted.text
        assert problem["count"] == len(decoded)
        assert problem["cap"] < len(decoded)
        assert log.asks == [(ask, CallerClass.outside)]


class _FrameSink:
    def __init__(self) -> None:
        self.data = b""

    def write(self, data: bytes, /) -> int:
        self.data += bytes(data)
        return len(data)


def _stored_frame_bytes(media: str) -> bytes:
    """`_body_bytes()`'s frame as a frame1 document, or as a canonical frame in Parquet."""
    frame = build_frame(role_keys=["recipient"], rows=json.loads(_body_bytes())["rows"])
    if media == "frame1":
        sink = _FrameSink()
        write_frame1((frame,), sink=sink)
        return sink.data
    buffer = io.BytesIO()
    pq.write_table(frame.table, buffer)
    return buffer.getvalue()


def _record_hashless_pair(deps: Deps, *, media: str) -> str:
    """Record `_body_bytes()`'s pair with no frame hash, its only stored frame in `media`, and
    return that frame's digest."""
    stored = deps.artifact_store.put(_stored_frame_bytes(media), tier=Tier.working)
    deps.version_writer.record_version(
        VersionRecord(
            subject_id="ops_abc123",
            subject_kind="spec",
            content_version="ocv_abc123",
            schema_version=1,
            facts=FrameLineage(input_content_versions=["cv_00000000000000000000000000abc123"]),
            artifacts=(
                ArtifactRecord(
                    artifact_digest=stored.digest,
                    rendering=(
                        {"format": "frame1"}
                        if media == "frame1"
                        else dict(CANONICAL_FRAME_RENDERING)
                    ),
                    media_type=FRAME1_MEDIA_TYPE
                    if media == "frame1"
                    else CANONICAL_FRAME_MEDIA_TYPE,
                ),
            ),
            frame_sha256=None,
        )
    )
    return stored.digest


@pytest.mark.parametrize("media", ["frame1", "canonical"])
@pytest.mark.parametrize("outcome", ["priced", "past-the-cap", "not-free"])
def test_a_hashless_republish_reads_the_stored_frame_under_a_reservation_of_its_own(
    media: str, outcome: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A republish of a pair recording no frame hash reads the stored frame once the publish's
    own reservation has ended, under a reservation of its own priced on the pair's links
    before any is read (`pricing.stored_frame_compare`), and never beside another. When the
    price passes the class's cap it refuses `over_ceiling` (`bytes`), and when the bytes do not
    come free within the wait retryable `service_unavailable`, before any stored frame is
    requested. Every byte goes back when the publish ends."""
    sent = _body_bytes()
    charge = publish_charge(len(sent))
    wait = {"materialise_wait_seconds": 0.2}
    if outcome == "past-the-cap":
        reserve = 64 * _MIB
        client, deps = _client_and_deps(
            materialise_budget_bytes=charge + 32 * _MIB + reserve,
            materialise_build_charge_bytes=reserve,
            materialise_flat_charge_bytes=reserve,
            materialise_studio_reserve_bytes=reserve,
            materialise_background_cap_bytes=reserve,
            **wait,
        )
    else:
        client, deps = _client_and_deps(**wait)
    ledger = deps.materialise_ledger
    cap = ledger.cap(CallerClass.outside)
    digest = _record_hashless_pair(deps, media=media)
    links = deps.snapshot_reader.read_artifact_locations("ops_abc123", "ocv_abc123")
    compare = stored_frame_compare(links, rows=published.PUBLISH_MAX_ROWS, ledger=None).bytes
    log = _ReserveLog(monkeypatch)
    held_at: dict[str, int] = {}
    get, read = LiveArtifactStore.get, renditions.read_stored_frame

    def watched_get(store: LiveArtifactStore, *, artifact_digest: str, tier: Tier) -> bytes:
        if artifact_digest == digest:
            held_at["get"] = ledger.held_by_class()[CallerClass.outside]
        return get(store, artifact_digest=artifact_digest, tier=tier)

    def watched_read(data: bytes, *, media_type: str, digest: str) -> object:
        held_at["decode"] = ledger.held_by_class()[CallerClass.outside]
        return read(data, media_type=media_type, digest=digest)

    monkeypatch.setattr(LiveArtifactStore, "get", watched_get)
    monkeypatch.setattr(renditions, "read_stored_frame", watched_read)
    held = None
    if outcome == "not-free":
        held = ledger.try_reserve(cap - charge - 32 * _MIB, caller=CallerClass.outside)
        assert held is not None
        log.asks.clear()
    try:
        response = client.post(_PUBLISH_ROUTE, content=sent, headers={**_JSON, **_AUTH_HEADERS})
    finally:
        if held is not None:
            held.release()

    problem = response.json()
    if outcome == "priced":
        assert response.status_code == 200, response.text
        assert problem["published"]["created"] is False
        assert held_at == {"get": compare, "decode": compare}
        assert log.asks == [(charge, CallerClass.outside), (compare, CallerClass.outside)]
    elif outcome == "past-the-cap":
        assert compare > cap
        assert (response.status_code, problem["code"], problem["ceiling_kind"]) == (
            422,
            "over_ceiling",
            "bytes",
        ), response.text
        assert (problem["count"], problem["cap"]) == (compare, cap)
        assert log.asks == [(charge, CallerClass.outside)]
    else:
        assert (response.status_code, problem["code"], problem["retryable"]) == (
            503,
            "service_unavailable",
            True,
        ), response.text
        assert log.asks == [(charge, CallerClass.outside), (compare, CallerClass.outside)]
    if outcome != "priced":
        assert held_at == {}
        # The pair keeps the one link it was recorded with.
        assert len(deps.snapshot_reader.read_artifact_locations("ops_abc123", "ocv_abc123")) == 1
    assert ledger.queued() == 0
    assert sum(ledger.held_by_class().values()) == 0


# Resident bytes above the idle process that one publish of `_sparse_ceiling_body`, 27,546,449
# bytes, peaked at: 219.9 MiB, published through this door in a fresh process on Linux with the
# image's allocator settings.
_SPARSE_CEILING_PEAK_BYTES = 220 * _MIB


@functools.cache
def _sparse_ceiling_body() -> bytes:
    """A publish body at the row ceiling whose rows each start a series, about 27.5 MB."""
    return _rows_body(published.PUBLISH_MAX_ROWS)


@pytest.mark.parametrize("caller", [CallerClass.outside, CallerClass.studio])
def test_three_sparse_ceiling_publishes_and_a_studio_mint_fit_the_budget(
    caller: CallerClass, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Three publishes of 250,000 rows, each row its own series, sent at once on the default
    settings, are each charged at least their measured peak (`publish_charge`), all three are
    admitted together, and a Studio mint's build charge is then granted at once beside them.
    Each publish is held inside its reservation until the Studio mint has been granted."""
    monkeypatch.setenv("DFO_CALLER_PRINCIPAL", _CALLER_PRINCIPAL)
    entered, release = threading.Semaphore(0), threading.Event()

    def held_publish(**kwargs: object) -> PublishResult:
        entered.release()
        assert release.wait(30)
        return _stub_publish_frame()

    _stub_publish(monkeypatch, store=held_publish)
    client, deps = _client_and_deps()
    ledger = deps.materialise_ledger
    sent = _sparse_ceiling_body()
    assert publish_charge(len(sent)) >= _SPARSE_CEILING_PEAK_BYTES
    headers = {**_JSON, **_AUTH_HEADERS, **(_STUDIO_CALLER if caller is CallerClass.studio else {})}
    statuses: list[int] = []

    def post() -> None:
        statuses.append(client.post(_PUBLISH_ROUTE, content=sent, headers=headers).status_code)

    # Each thread runs in a copy of this context, which binds the suite's graph release.
    posts = [
        threading.Thread(target=contextvars.copy_context().run, args=(post,)) for _ in range(3)
    ]
    for thread in posts:
        thread.start()
    try:
        admitted = sum(entered.acquire(timeout=60) for _ in posts)
        held = ledger.held_by_class()
        studio = ledger.reserve(ledger.build_charge, caller=CallerClass.studio, timeout=0)
    finally:
        release.set()
        for thread in posts:
            thread.join(60)

    assert admitted == 3
    assert held[caller] == 3 * publish_charge(len(sent))
    assert studio is not None
    studio.release()
    assert statuses == [200, 200, 200]


def _series_body(rows: int, *, periods: int) -> bytes:
    """A publish body of `rows` rows of about 131 bytes, in series of `periods` periods each."""
    return json.dumps(
        {
            "schema_version": 1,
            "spec_id": f"ops_{periods:06d}",
            "content_version": f"ocv_{periods:06d}",
            "role_keys": ["provider", "recipient"],
            "rows": [
                {
                    "stat_var": "dcid:Amount_Flow",
                    "time_period": str(2020 - offset % periods),
                    "value": offset + 0.25,
                    "provider": f"country/P{offset // periods // 500:04d}",
                    "recipient": f"country/R{offset // periods % 500:04d}",
                }
                for offset in range(rows)
            ],
            "input_content_versions": ["cv_00000000000000000000000000abc123"],
        }
    ).encode()


def test_equal_byte_sparse_and_dense_publishes_peak_alike() -> None:
    """A publish of 20,000 rows that each start a series allocates at most 1.25 times what one
    of the same bytes in series of 50 periods allocates at its peak. The door decodes and
    builds the rows a slice at a time and takes their series statistics a chunk at a time, so
    its Python objects grow with the bytes, whatever the series. Traced by `tracemalloc`, the two
    peak at 11.3 MiB each, where the whole-body decode and one statistics table peaked at 33.4
    and 16.1 MiB. Resident peaks on Linux with the image's allocator settings are in
    `doors.publish`'s pricing note."""
    client = _client()
    sparse, dense = _series_body(20_000, periods=1), _series_body(20_000, periods=50)
    assert abs(len(sparse) - len(dense)) < 0.02 * len(dense)
    peaks = []
    for sent in (sparse, dense):
        gc.collect()
        tracemalloc.start()
        try:
            response = client.post(_PUBLISH_ROUTE, content=sent, headers={**_JSON, **_AUTH_HEADERS})
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert response.status_code == 200, response.text
        peaks.append(peak)

    assert peaks[0] <= 1.25 * peaks[1], peaks


@pytest.mark.parametrize("ends", ["wait-expires", "release-replaced"])
def test_a_publish_whose_ledger_wait_ends_refuses_retryable_and_holds_nothing(
    ends: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A publish that cannot have its bytes, because its wait runs out behind other holders or
    the graph release bound to it is replaced while it waits, answers retryable
    `service_unavailable`, the answer presentation-mcp retries with the same bytes, and leaves
    the ledger and the work seats as it found them."""
    if ends == "release-replaced":
        monkeypatch.setattr(admission, "bound_release_served", lambda: lambda: False)
    client, deps = _client_and_deps(materialise_wait_seconds=0.1)
    ledger = deps.materialise_ledger
    blocker = ledger.try_reserve(ledger.cap(CallerClass.outside), caller=CallerClass.outside)
    assert blocker is not None
    before = ledger.held_by_class()
    try:
        response = client.post(
            _PUBLISH_ROUTE,
            content=gzip.compress(_body_bytes()),
            headers={**_GZIP, **_AUTH_HEADERS},
        )
        after = ledger.held_by_class()
    finally:
        blocker.release()

    assert response.status_code == 503, response.text
    problem = response.json()
    assert (problem["code"], problem["retryable"]) == ("service_unavailable", True)
    assert problem["detail"] == publish.PublishBackpressure.detail
    assert after == before
    assert ledger.queued() == 0
    assert _seats_held(deps) == dict.fromkeys(CallerClass, 0)


class _TrackedDict(dict):
    """A parsed body a test can hold a weak reference to."""


def _body_held_by(exc: BaseException | None, *, size: int) -> list[str]:
    """What in `exc` and the exceptions it chains could hold a body of `size` bytes: a string,
    bytes or byte array at least half that long, or a parsed body (a mapping holding `rows`),
    among its arguments and attributes."""
    held: list[str] = []
    seen: set[int] = set()
    pending = [exc]
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        values = [*current.args, *vars(current).values()]
        values += [getattr(current, name) for name in ("object", "doc") if hasattr(current, name)]
        for value in values:
            if isinstance(value, str | bytes | bytearray) and len(value) >= size // 2:
                held.append(f"{type(current).__name__}: {type(value).__name__}")
            if isinstance(value, dict) and "rows" in value:
                held.append(f"{type(current).__name__}: parsed body")
        pending.extend((current.__cause__, current.__context__))
    return held


_FAILED_BODIES = {
    "validation": (_body_bytes()[:-1] + b', "unexpected_field": true}', 400),
    "publish": (_body_bytes(), 409),
    "undecodable": (_body_bytes().replace(b"Exemplar", b"Exempl\xffr", 1), 400),
    "json-invalid": (_body_bytes()[:-1], 400),
}


@pytest.mark.parametrize("fails_in", list(_FAILED_BODIES))
def test_a_failed_publish_frees_its_body_before_its_bytes_go_back(
    fails_in: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A publish whose body fails validation, does not decode or is not JSON, or whose publish
    raises, frees its parsed members, its decoded request and frame and what the publish held,
    and leaves
    the slot with an exception that holds none of the body, before the ledger takes its bytes
    back. So none of them waits on the event loop for the refusal to render while the ledger
    grants those bytes again."""
    sent, status = _FAILED_BODIES[fails_in]
    tracked: list[weakref.ref[object]] = []
    at_release: list[tuple[list[bool], list[str]]] = []
    walk, decode, leave = publish_body.walk_body, publish.decode_publish_body, Reservation.__exit__

    def tracking_walk(text: str, *, ceiling: int) -> tuple[object, object, int]:
        top, rows, start = walk(text, ceiling=ceiling)
        parsed = _TrackedDict(top)
        tracked.append(weakref.ref(parsed))
        return parsed, rows, start

    def tracking_decode(texts, *, validate, ceiling):
        decoded = decode(texts, validate=validate, ceiling=ceiling)
        tracked.append(weakref.ref(decoded))
        return decoded

    def failing_publish(**kwargs: object) -> PublishResult:
        held = _TrackedDict(rows=kwargs["frame"])
        tracked.append(weakref.ref(held))
        raise published.PublishBytesDiverge(spec_id="ops_abc123", content_version="ocv_abc123")

    def checking_exit(self: Reservation, exc_type, exc, tb) -> None:
        gc.collect()
        at_release.append(
            ([ref() is not None for ref in tracked], _body_held_by(exc, size=len(sent)))
        )
        leave(self, exc_type, exc, tb)

    monkeypatch.setattr(publish_body, "walk_body", tracking_walk)
    monkeypatch.setattr(publish, "decode_publish_body", tracking_decode)
    _stub_publish(monkeypatch, store=failing_publish)
    monkeypatch.setattr(Reservation, "__exit__", checking_exit)

    response = _client().post(
        _PUBLISH_ROUTE, content=gzip.compress(sent), headers={**_GZIP, **_AUTH_HEADERS}
    )

    assert response.status_code == status, response.text
    assert len(tracked) == {"validation": 1, "publish": 3}.get(fails_in, 0)
    assert at_release == [([False] * len(tracked), [])]


def test_measuring_a_gzip_body_copies_no_more_than_one_slice_of_it() -> None:
    """The measuring inflation hands the decompressor the body a slice at a time, so it keeps
    one decoded step and one slice's tail."""
    sent = gzip.compress(random.Random(7).randbytes(8 * _MIB), compresslevel=1)

    tracemalloc.start()
    try:
        measured, kept = publish.inflate_gzip(sent, limit=16 * _MIB, keep=False)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert (measured, kept) == (8 * _MIB, b"")
    assert peak < 2 * INFLATE_STEP_BYTES, peak


def test_a_publish_body_is_read_into_one_buffer_of_its_length() -> None:
    """The door reads a body into one buffer of its `Content-Length`, so while it reads, and
    once read, it holds the body once."""
    piece, pieces = b"x" * _MIB, 8
    content_length = len(piece) * pieces
    messages: list[Message] = [
        {"type": "http.request", "body": piece, "more_body": index < pieces - 1}
        for index in range(pieces)
    ]

    async def receive() -> Message:
        return messages.pop(0)

    scope = {"type": "http", "method": "POST", "path": _PUBLISH_ROUTE, "headers": []}

    async def read() -> bytearray:
        return await publish.read_sent(Request(scope, receive), content_length=content_length)

    tracemalloc.start()
    try:
        sent = asyncio.run(read())
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert sent == piece * pieces
    assert peak < 1.25 * content_length, peak


def test_a_publish_that_runs_out_of_memory_parsing_answers_a_server_fault(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A parse that runs out of memory answers the 500 a server fault gets."""

    def exhausted_decode(texts: list[str], **kwargs: object) -> object:
        raise MemoryError

    monkeypatch.setattr(publish, "decode_publish_body", exhausted_decode)

    response = _client().post(
        _PUBLISH_ROUTE, content=gzip.compress(_body_bytes()), headers={**_GZIP, **_AUTH_HEADERS}
    )

    assert response.status_code == 500, response.text
    assert response.json()["code"] == "internal_error"


def test_an_identity_publish_over_the_cap_refuses_with_its_stream_never_read() -> None:
    """An identity body one byte past the row ceiling's byte bound, which binds on the default
    ledger, refuses `over_ceiling` on its `Content-Length` before the door reads a byte of it."""
    client, deps = _client_and_deps()
    cap = publish_decoded_cap(deps.materialise_ledger, caller=CallerClass.outside)
    content_length = publish.MAX_PUBLISH_BODY_BYTES + 1
    assert cap == publish.MAX_PUBLISH_BODY_BYTES
    reads = 0

    async def receive() -> Message:
        nonlocal reads
        reads += 1
        return {"type": "http.request", "body": b"{}", "more_body": False}

    status, problem = asyncio.run(
        _asgi_post(client.app, receive, content_length=content_length, encoding="identity")
    )

    assert status == 422
    assert (problem["code"], problem["ceiling_kind"], problem["count"], problem["cap"]) == (
        "over_ceiling",
        "publish_body_decoded_bytes",
        content_length,
        cap,
    )
    assert reads == 0


def test_a_publish_body_still_arriving_at_the_read_deadline_refuses_retryable(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A sender that stops partway through its body is answered retryable
    `service_unavailable` at the read deadline, its seat comes free, and the refusal logs the
    publish door's `datasets.timings` line."""
    monkeypatch.setattr(publish, "PUBLISH_READ_SECONDS", 0.05)
    client, deps = _client_and_deps()
    body = _body_bytes()
    messages: list[Message] = [{"type": "http.request", "body": body[:20], "more_body": True}]

    async def receive() -> Message:
        if messages:
            return messages.pop()
        await asyncio.Event().wait()  # the sender never sends the rest
        raise AssertionError("unreachable")

    with caplog.at_level(logging.INFO, logger=publish.logger.name):
        status, problem = asyncio.run(
            _asgi_post(client.app, receive, content_length=len(body), encoding="identity")
        )

    assert status == 503
    assert (problem["code"], problem["retryable"]) == ("service_unavailable", True)
    assert _seats_held(deps) == dict.fromkeys(CallerClass, 0)
    [line] = [r.message for r in caplog.records if r.message.startswith("datasets.timings")]
    assert " door=publish " in line and " outcome=PublishBodyReadTimedOut " in line, line


def test_a_publish_stream_past_its_content_length_refuses_request_invalid() -> None:
    client = _client()
    body = _body_bytes()
    messages: list[Message] = [
        {"type": "http.request", "body": body, "more_body": True},
        {"type": "http.request", "body": b" ", "more_body": False},
    ]

    async def receive() -> Message:
        return messages.pop(0)

    status, problem = asyncio.run(
        _asgi_post(client.app, receive, content_length=len(body), encoding="identity")
    )

    assert status == 400
    assert problem["code"] == "request_invalid"


def test_a_cancelled_publish_keeps_its_bytes_until_its_job_returns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A publish cancelled while its body inflates leaves its reservation and seat held until
    the job on its thread ends, so no other holder is granted bytes the job still allocates."""
    client, deps = _client_and_deps()
    ledger = deps.materialise_ledger
    decoded = _body_bytes()
    sent = gzip.compress(decoded)
    inflating, finish = threading.Event(), threading.Event()
    inflate = publish.inflate_gzip

    def stalled_inflate(body: bytes, *, limit: int, keep: bool = True, see=None):
        if keep:
            inflating.set()
            assert finish.wait(10)
        return inflate(body, limit=limit, keep=keep, see=see)

    monkeypatch.setattr(publish, "inflate_gzip", stalled_inflate)
    _stub_publish(monkeypatch)

    async def scenario() -> dict[CallerClass, int]:
        delivered = False

        async def receive() -> Message:
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": sent, "more_body": False}
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

        request = asyncio.create_task(
            _asgi_post(client.app, receive, content_length=len(sent), encoding="gzip")
        )
        assert await asyncio.to_thread(inflating.wait, 10)
        request.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await request
        return ledger.held_by_class()

    held_after_cancel = asyncio.run(scenario())
    assert held_after_cancel[CallerClass.outside] == publish_charge(len(decoded))
    assert _seats_held(deps)[CallerClass.outside] == 1

    finish.set()
    deadline = time.monotonic() + 10
    while _seats_held(deps)[CallerClass.outside] and time.monotonic() < deadline:
        time.sleep(0.01)
    assert ledger.held_by_class()[CallerClass.outside] == 0
    assert _seats_held(deps)[CallerClass.outside] == 0


def test_a_failed_publish_empties_the_list_that_held_its_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The list a job takes its body from outlives a failed job, so the door empties it before
    the refusal renders."""
    lists: list[list[bytearray]] = []

    def failing_job(sent: list[bytearray], **_: object) -> PublishResult:
        assert sent
        lists.append(sent)
        raise published.PublishBytesDiverge(spec_id="ops_abc123", content_version="ocv_abc123")

    monkeypatch.setattr(publish, "publish_job", failing_job)

    response = _client().post(_PUBLISH_ROUTE, content=_body_bytes(), headers=_AUTH_HEADERS)

    assert response.status_code == 409, response.text
    assert [list(sent) for sent in lists] == [[]]


def test_the_fastapi_adapter_reads_the_installed_fastapi() -> None:
    """The door's three uses of `fastapi._compat` work against the installed FastAPI: the
    route's body field validates a good body, returns located errors for a bad one, binds the
    field for a refusal's pointer, and a missing body has the error FastAPI raises."""
    router = APIRouter()

    @router.post("/probe")
    def probe(body: PublishFrameRequest) -> None: ...

    [route] = router.routes
    field = route.dependant.body_params[0]  # type: ignore[attr-defined]

    value, errors = publish.validate_body_field(field, json.loads(_body_bytes()))
    assert errors == []
    assert isinstance(value, PublishFrameRequest)

    _, errors = publish.validate_body_field(field, {})
    assert errors
    assert all(error["loc"][0] == "body" for error in errors)

    binding = publish.body_field_binding(field)
    assert field.alias in binding.by_name
    assert binding.embedded is False

    assert publish.missing_body_error()["loc"] == ("body",)


def test_the_event_loop_serves_other_requests_while_a_publish_parses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A publish decodes and validates its body on its seat's thread, so a request that
    arrives while a publish parses is answered before the parse ends."""
    client = _client()
    parsing, answered = threading.Event(), threading.Event()
    decode = publish.decode_publish_body

    def held_decode(texts: list[str], **kwargs: Any) -> object:
        parsing.set()
        assert answered.wait(10), "the other request was not answered while the body parsed"
        return decode(texts, **kwargs)

    monkeypatch.setattr(publish, "decode_publish_body", held_decode)
    _stub_publish(monkeypatch)
    body = _body_bytes()

    async def scenario() -> int:
        async def receive() -> Message:
            return {"type": "http.request", "body": body, "more_body": False}

        publishing = asyncio.create_task(
            _asgi_post(client.app, receive, content_length=len(body), encoding="identity")
        )
        assert await asyncio.to_thread(parsing.wait, 10)
        status = await _asgi_get(client.app, "/codes/request_invalid")
        answered.set()
        publish_status, _ = await publishing
        assert publish_status == 200
        return status

    assert asyncio.run(scenario()) == 200


def test_the_event_loop_answers_other_requests_while_a_ceiling_sized_publish_parses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A publish inflates, decodes, validates and builds its body on its seat's thread, so
    cheap requests sent back to back while a body at the row ceiling is parsed keep being
    answered, and the slowest waits for one call that holds the GIL (a slice's validation or
    build). If the parse ran on the event loop, the requests sent during it would wait for all
    of it. The publish after the build is stubbed, so the publish's time is its inflation,
    parse and build."""
    _stub_publish(monkeypatch)
    client = _client()
    sent = gzip.compress(_sparse_ceiling_body(), compresslevel=1)

    async def scenario() -> tuple[float, list[float]]:
        async def receive() -> Message:
            return {"type": "http.request", "body": sent, "more_body": False}

        started = time.perf_counter()
        publishing = asyncio.create_task(
            _asgi_post(client.app, receive, content_length=len(sent), encoding="gzip")
        )
        await asyncio.sleep(0)
        waits: list[float] = []
        while not publishing.done():
            asked = time.perf_counter()
            assert await _asgi_get(client.app, "/codes/request_invalid") == 200
            waits.append(time.perf_counter() - asked)
        status, problem = await publishing
        assert status == 200, problem
        return time.perf_counter() - started, waits

    took, waits = asyncio.run(scenario())
    # On an M-series Mac this answers about 240 requests, the slowest taking about 0.13 s of the
    # publish's 3 s. The bounds keep a margin of ten times on the count, and a parse on the loop
    # would hold the requests sent during it for most of the publish.
    assert len(waits) >= 20, (took, len(waits), max(waits))
    assert max(waits) < 0.75 * took, (took, len(waits), max(waits))


async def _asgi_get(app: ASGIApp, path: str) -> int:
    """GET `path` through the app's ASGI stack and return the status."""
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "root_path": "",
        "query_string": b"",
        "headers": [],
        "client": ("127.0.0.1", 1),
        "server": ("testserver", 80),
        "state": {},
    }
    statuses: list[int] = []

    async def receive() -> Message:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: Message) -> None:
        if message["type"] == "http.response.start":
            statuses.append(message["status"])

    await app(scope, receive, send)
    [status] = statuses
    return status


def test_a_publish_build_marks_its_reservation_held(monkeypatch: pytest.MonkeyPatch) -> None:
    """The build a publish runs carries its reservation in context, so a slot entered in it
    raises in place of waiting on bytes its own publish holds, and the ledger holds the
    publish's bytes alone."""
    outcomes: list[tuple[int, str | None]] = []

    ledger = build_ledger(DatasetsBuildSettings.from_env())

    def nested_publish(**kwargs):
        held = ledger.held_by_class()[CallerClass.outside]
        reservation = held_reservation()
        with (
            pytest.raises(RuntimeError),
            bounded_materialise_slot(
                ledger, charge=Price(ledger.flat_charge, PriceKind.render), wait_seconds=0
            ),
        ):
            pass
        assert ledger.held_by_class()[CallerClass.outside] == held
        outcomes.append((held, None if reservation is None else reservation.kind))
        raise RuntimeError("stop after the nested slot")

    _stub_publish(monkeypatch, store=nested_publish)
    client = _client(ledger=ledger)

    client.post(
        _PUBLISH_ROUTE, content=gzip.compress(_body_bytes()), headers={**_GZIP, **_AUTH_HEADERS}
    )

    [(publish_held, held_kind)] = outcomes
    assert publish_held > 0
    assert held_kind == "publish"


def test_a_publish_records_its_ledger_wait_as_permit_wait_ms() -> None:
    """A publish that waits for ledger bytes behind another holder reports the wait in its
    `Server-Timing` counts, as every other frame holder does."""
    ledger = build_ledger(DatasetsBuildSettings.from_env())
    client = _client(ledger=ledger)
    held = ledger.try_reserve(ledger.cap(CallerClass.outside), caller=CallerClass.outside)
    assert held is not None
    timer = threading.Timer(0.3, held.release)
    timer.start()
    try:
        response = client.post(
            _PUBLISH_ROUTE,
            content=gzip.compress(_body_bytes()),
            headers={**_GZIP, **_AUTH_HEADERS},
        )
    finally:
        timer.join()

    assert response.status_code == 200, response.text
    counts = dict(
        part.strip().split(";desc=")
        for part in response.headers["server-timing"].split(",")
        if ";desc=" in part
    )
    assert int(counts["permit_wait_ms"]) >= 250


def test_a_publish_timings_line_carries_the_ledger_grant(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The publish's `datasets.timings` line labels the bytes each class held at its grant and
    the resident set, as every other grant line does."""
    with caplog.at_level(logging.INFO, logger=publish.logger.name):
        response = _client().post(
            _PUBLISH_ROUTE,
            content=gzip.compress(_body_bytes()),
            headers={**_GZIP, **_AUTH_HEADERS},
        )

    assert response.status_code == 200, response.text
    [line] = [r.message for r in caplog.records if r.message.startswith("datasets.timings")]
    for field in (
        "ledger_held_studio_bytes",
        "ledger_held_outside_bytes",
        "ledger_held_background_bytes",
        "rss_bytes",
        "permit_wait_ms",
    ):
        assert f" {field}=" in line, (field, line)


def _fastapi_reference_client() -> TestClient:
    """The publish path served by FastAPI's own body handling, under the same surface, codes and
    classifier as the door, for comparing validation answers."""
    door = build_publish_door(
        deps=fake_deps_cell(), settings=DatasetsBuildSettings.from_env(), allowed_principals=None
    )
    router = APIRouter()

    @router.post(_PUBLISH_ROUTE, response_model=PublishFrameResponse)
    async def post_publish(body: PublishFrameRequest) -> dict[str, object]:
        raise AssertionError("every reference case fails validation")

    surface = Surface(
        name="datasets",
        prefix="/api/datasets",
        router=router,
        capability_version=DATASETS_CAPABILITY_VERSION,
        codes=DATASETS_CODE_CATALOGUE,
        classify=door.classify,
        exception_types=door.exception_types,
        exception_exemplars=endpoint_exemplars((door,)),
    )
    return TestClient(create_app([surface]), raise_server_exceptions=False)


def _with(**fields: object) -> bytes:
    return json.dumps({**json.loads(_body_bytes()), **fields}).encode()


_ROW = {"stat_var": "dcid:Exemplar", "time_period": "2020", "value": 1.0, "recipient": "x"}


@pytest.mark.parametrize(
    ("content", "content_type"),
    [
        (b"{not valid json", "application/json"),
        (b"", "application/json"),
        (b"\xff\xfe\x00{", "application/json"),
        (b"[]", "application/json"),
        (b'{"schema_version": 1}', "application/json"),
        (_with(schema_version=2), "application/json"),
        (_with(rows="not a list"), "application/json"),
        (_with(rows=[{**_ROW, "unit": {"numerator": {"stat_var": 3}}}]), "application/json"),
        (_with(steps=[{"op": ""}]), "application/json"),
        (_with(extra_field=True), "application/problem+json"),
        (_body_bytes(), "text/plain"),
        (_body_bytes(), None),
    ],
    ids=[
        "bad-json",
        "empty",
        "bad-utf8",
        "array",
        "missing-fields",
        "schema-version",
        "wrong-type",
        "unit-union",
        "steps",
        "extra-field",
        "text-plain",
        "no-content-type",
    ],
)
def test_the_door_answers_an_invalid_body_as_fastapi_does(
    content: bytes, content_type: str | None
) -> None:
    """The door decodes and validates its body on a work thread, and answers a body that fails
    exactly as FastAPI's own body handling answers it on the same surface."""
    headers = {"x-dfo-principal": _PRINCIPAL}
    if content_type is not None:
        headers["content-type"] = content_type
    reference = _fastapi_reference_client().post(_PUBLISH_ROUTE, content=content, headers=headers)
    door = _client().post(_PUBLISH_ROUTE, content=content, headers=headers)

    assert reference.status_code in {400, 422}, reference.text
    assert door.status_code == reference.status_code
    assert door.headers["content-type"] == reference.headers["content-type"]
    expected, answered = reference.json(), door.json()
    expected.pop("trace_id")
    answered.pop("trace_id")
    assert answered == expected


def test_a_failed_resident_read_leaves_its_labels_out_and_fails_nothing(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The grant and release labels read the resident set. Where that read fails, the publish
    succeeds and its timings line carries the ledger labels without the resident ones."""

    def unreadable() -> int:
        raise OSError("no /proc/self/statm")

    monkeypatch.setattr(admission, "rss_bytes", unreadable)
    with caplog.at_level(logging.INFO, logger=publish.logger.name):
        response = _client().post(
            _PUBLISH_ROUTE,
            content=gzip.compress(_body_bytes()),
            headers={**_GZIP, **_AUTH_HEADERS},
        )

    assert response.status_code == 200, response.text
    [line] = [r.message for r in caplog.records if r.message.startswith("datasets.timings")]
    assert " ledger_held_outside_bytes=" in line
    assert " rss_bytes=" not in line
    assert " rss_release_bytes=" not in line
