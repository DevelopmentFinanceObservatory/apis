"""Pin the real GCS V4 URL construction while stubbing ADC and IAM `signBlob` calls."""

from __future__ import annotations

import base64
import json
import threading
import time
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import cast
from urllib.parse import parse_qs, unquote, urlsplit

import google.auth
import pytest
from google.api_core.exceptions import PermissionDenied
from google.auth import iam
from google.auth.credentials import AnonymousCredentials
from google.cloud import storage

from dfo_apis.stores.artifacts import signing
from dfo_apis.stores.artifacts.errors import ArtifactSigningError, StorageEmulatorRefused
from dfo_apis.stores.artifacts.inventory import ArtifactInventory
from dfo_apis.stores.artifacts.signing import (
    LOCAL_STACK_ENV,
    SIGNED_URL_TTL_CEILING,
    SIGNED_URL_TTL_FLOOR,
    STORAGE_EMULATOR_ENV,
    STORAGE_EMULATOR_LINK_BASE_ENV,
    sign_get_url,
)
from dfo_apis.stores.artifacts.store import LiveArtifactStore, Tier

_SA_EMAIL = "runtime-sa@dev-fin-observatory.iam.gserviceaccount.com"


class _FakeCredentials:
    """Provide the token and service-account email used by IAM signing.

    The token is absent until the first refresh. Setting `expired` makes the credential invalid
    until the next refresh, as `google.auth.credentials.Credentials.valid` reports.
    """

    def __init__(self) -> None:
        self.service_account_email = _SA_EMAIL
        self.token: str | None = None
        self.expired = False
        self.refresh_count = 0

    @property
    def refreshed(self) -> bool:
        return self.refresh_count > 0

    @property
    def valid(self) -> bool:
        return self.token is not None and not self.expired

    def refresh(self, request) -> None:
        self.refresh_count += 1
        time.sleep(0.02)  # long enough for signings on other threads to meet the refresh
        self.token = f"fake-access-token-{self.refresh_count}"
        self.expired = False


@pytest.fixture
def gcs_client() -> storage.Client:
    # Avoid ADC discovery at client construction; signing receives fake credentials below.
    return storage.Client(credentials=AnonymousCredentials(), project="dev-fin-observatory")


@pytest.fixture
def stub_signing(monkeypatch):
    """Stub credential discovery and IAM signing, leaving GCS URL construction real."""
    fake_credentials = _FakeCredentials()
    monkeypatch.setattr(google.auth, "default", lambda: (fake_credentials, "dev-fin-observatory"))
    monkeypatch.setattr(iam.Signer, "sign", lambda _signer, _message: b"fake-signature-bytes")
    return fake_credentials


class _SignBlob(ThreadingHTTPServer):
    """IAM's `signBlob` on a loopback port. It counts its connections and keeps each request's
    `Authorization` header and payload. With `drop_reused` set it closes a connection's second
    request unanswered. With `together` set each request waits there before its answer."""

    daemon_threads = True
    request_queue_size = 128  # a burst connects faster than the default queue of 5 empties

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _SignBlobHandler)
        self.connections = 0
        self.requests: list[tuple[str | None, bytes]] = []
        self.drop_reused = False
        self.together: threading.Barrier | None = None

    def process_request(self, request, client_address) -> None:
        self.connections += 1
        super().process_request(request, client_address)


class _SignBlobHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: _SignBlob

    def setup(self) -> None:
        super().setup()
        self.answered = 0

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.server.drop_reused and self.answered:
            self.close_connection = True
            return
        if self.server.together is not None:
            self.server.together.wait()
        self.server.requests.append(
            (self.headers["Authorization"], base64.b64decode(body["payload"]))
        )
        answer = json.dumps({"signedBlob": base64.b64encode(b"signed").decode()}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(answer)))
        self.end_headers()
        self.wfile.write(answer)
        self.answered += 1

    def log_message(self, format: str, *args: object) -> None:
        pass


@pytest.fixture
def sign_blob(monkeypatch) -> Generator[_SignBlob]:
    """A loopback `signBlob` that `iam.Signer` calls, with credential discovery stubbed."""
    monkeypatch.setattr(google.auth, "default", lambda: (_FakeCredentials(), "p"))
    with _SignBlob() as server:
        root = f"http://127.0.0.1:{server.server_port}"
        monkeypatch.setattr(iam, "_IAM_SIGN_ENDPOINT", root + "/{}:signBlob")
        # The kept transport is mounted for https; the loopback server speaks plain http.
        session = signing.process_credentials.signing_request.session
        session.mount(root, session.get_adapter("https://"))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        yield server
        session.close()
        server.shutdown()
        thread.join()


@pytest.mark.parametrize(
    ("drop_reused", "connections"),
    [pytest.param(False, 1, id="kept"), pytest.param(True, 2, id="closed-by-the-peer")],
)
def test_two_signatures_use_one_connection_while_the_peer_keeps_it(
    gcs_client, sign_blob, monkeypatch, drop_reused, connections
):
    # Without the slower outer retry, a dropped connection is resent by the transport or fails.
    monkeypatch.setattr(signing, "DEFAULT_RETRY", lambda call: call)
    sign_blob.drop_reused = drop_reused

    urls = [
        sign_get_url(
            client=gcs_client,
            bucket="b",
            object_name=name,
            digest="sha256:deadbeef",
            ttl=timedelta(minutes=5),
            response_type="text/csv",
            response_disposition="attachment",
        )
        for name in ("one", "two")
    ]

    assert sign_blob.connections == connections
    assert [parse_qs(urlsplit(url).query)["X-Goog-Signature"] for url in urls] == [
        [b"signed".hex()]
    ] * 2
    assert [token for token, _ in sign_blob.requests] == ["Bearer fake-access-token-1"] * 2
    assert all(payload.startswith(b"GOOG4-RSA-SHA256\n") for _, payload in sign_blob.requests)


def test_a_second_burst_of_signatures_opens_no_connection(gcs_client, sign_blob):
    burst = signing.SIGNINGS_PER_INSTANCE
    sign_blob.together = threading.Barrier(burst, timeout=5)

    def sign(name: str) -> str:
        return sign_get_url(
            client=gcs_client,
            bucket="b",
            object_name=name,
            digest="sha256:deadbeef",
            ttl=timedelta(minutes=5),
            response_type="text/csv",
            response_disposition="attachment",
        )

    with ThreadPoolExecutor(max_workers=burst) as signers:
        for _ in range(2):
            list(signers.map(sign, map(str, range(burst))))

    assert sign_blob.connections == burst


def test_signed_url_is_v4_single_object_and_carries_the_expected_params(gcs_client, stub_signing):
    url = sign_get_url(
        client=gcs_client,
        bucket="dev-fin-observatory-datasets-working",
        object_name="sha256:deadbeef",
        digest="sha256:deadbeef",
        ttl=timedelta(minutes=5),
        response_type="text/csv",
        response_disposition='attachment; filename="deadbeef.csv"',
    )

    parsed = urlsplit(url)
    assert unquote(parsed.path) == "/dev-fin-observatory-datasets-working/sha256:deadbeef"
    params = parse_qs(parsed.query)
    assert params["X-Goog-Algorithm"] == ["GOOG4-RSA-SHA256"]
    assert params["X-Goog-Credential"][0].startswith(f"{_SA_EMAIL}/")
    assert params["X-Goog-Expires"] == ["300"]
    assert "X-Goog-Signature" in params
    assert stub_signing.refreshed is True


def test_signed_url_carries_response_type_and_disposition_in_the_signed_query_string(
    gcs_client, stub_signing
):
    url = sign_get_url(
        client=gcs_client,
        bucket="dev-fin-observatory-datasets-working",
        object_name="sha256:deadbeef",
        digest="sha256:deadbeef",
        ttl=timedelta(minutes=5),
        response_type="text/csv",
        response_disposition='attachment; filename="deadbeef.csv"',
    )

    params = parse_qs(urlsplit(url).query)
    assert params["response-content-type"] == ["text/csv"]
    assert params["response-content-disposition"] == ['attachment; filename="deadbeef.csv"']


def test_ttl_at_the_ceiling_is_accepted(gcs_client, stub_signing):
    url = sign_get_url(
        client=gcs_client,
        bucket="dev-fin-observatory-datasets-working",
        object_name="sha256:atceiling",
        digest="sha256:atceiling",
        ttl=SIGNED_URL_TTL_CEILING,
        response_type="text/csv",
        response_disposition='attachment; filename="atceiling.csv"',
    )
    params = parse_qs(urlsplit(url).query)
    assert params["X-Goog-Expires"] == [str(int(SIGNED_URL_TTL_CEILING.total_seconds()))]


@pytest.mark.parametrize(
    ("link_base", "origin"),
    [
        pytest.param(None, "http://127.0.0.1:54443", id="on-the-emulator"),
        pytest.param("http://127.0.0.1:58083/", "http://127.0.0.1:58083", id="on-the-link-base"),
    ],
)
def test_emulator_host_returns_the_media_link_without_credential_work(
    gcs_client, monkeypatch, link_base, origin
):
    def _boom():
        raise AssertionError("google.auth.default() must not run against the emulator")

    monkeypatch.setattr(google.auth, "default", _boom)
    monkeypatch.setenv(STORAGE_EMULATOR_ENV, "http://127.0.0.1:54443/")
    monkeypatch.setenv(LOCAL_STACK_ENV, "1")
    if link_base is None:
        monkeypatch.delenv(STORAGE_EMULATOR_LINK_BASE_ENV, raising=False)
    else:
        monkeypatch.setenv(STORAGE_EMULATOR_LINK_BASE_ENV, link_base)

    url = sign_get_url(
        client=gcs_client,
        bucket="dfo-local-working",
        object_name="sha256:deadbeef",
        digest="sha256:deadbeef",
        ttl=timedelta(minutes=5),
        response_type="text/csv",
        response_disposition='attachment; filename="deadbeef.csv"',
    )

    assert url == (
        f"{origin}/download/storage/v1/b/dfo-local-working/o/sha256%3Adeadbeef?alt=media"
        "&response-content-type=text%2Fcsv"
        "&response-content-disposition=attachment%3B%20filename%3D%22deadbeef.csv%22"
    )


def test_ttl_past_the_ceiling_is_refused_before_any_credential_work(gcs_client, monkeypatch):
    def _boom():
        raise AssertionError("google.auth.default() must not run for an out-of-bounds ttl")

    monkeypatch.setattr(google.auth, "default", _boom)

    with pytest.raises(ValueError, match="ceiling"):
        sign_get_url(
            client=gcs_client,
            bucket="dev-fin-observatory-datasets-working",
            object_name="sha256:toolong",
            digest="sha256:toolong",
            ttl=SIGNED_URL_TTL_CEILING + timedelta(seconds=1),
            response_type="text/csv",
            response_disposition='attachment; filename="toolong.csv"',
        )


@pytest.mark.parametrize("ttl", [timedelta(0), timedelta(seconds=-1)])
def test_non_positive_ttl_is_refused(gcs_client, ttl):
    with pytest.raises(ValueError, match="positive"):
        sign_get_url(
            client=gcs_client,
            bucket="dev-fin-observatory-datasets-working",
            object_name="sha256:zero",
            digest="sha256:zero",
            ttl=ttl,
            response_type="text/csv",
            response_disposition='attachment; filename="zero.csv"',
        )


def test_ttl_below_one_second_is_refused_before_any_credential_work(gcs_client, monkeypatch):
    # A ttl that would serialize to X-Goog-Expires=0 (google-cloud-storage
    # truncates with int(ttl.total_seconds())) must never reach signing.
    def _boom():
        raise AssertionError("google.auth.default() must not run for a sub-floor ttl")

    monkeypatch.setattr(google.auth, "default", _boom)

    with pytest.raises(ValueError, match="floor"):
        sign_get_url(
            client=gcs_client,
            bucket="dev-fin-observatory-datasets-working",
            object_name="sha256:subsecond",
            digest="sha256:subsecond",
            ttl=timedelta(milliseconds=999),
            response_type="text/csv",
            response_disposition='attachment; filename="subsecond.csv"',
        )


def test_ttl_at_exactly_the_floor_is_accepted(gcs_client, stub_signing):
    url = sign_get_url(
        client=gcs_client,
        bucket="dev-fin-observatory-datasets-working",
        object_name="sha256:atfloor",
        digest="sha256:atfloor",
        ttl=SIGNED_URL_TTL_FLOOR,
        response_type="text/csv",
        response_disposition='attachment; filename="atfloor.csv"',
    )
    params = parse_qs(urlsplit(url).query)
    assert params["X-Goog-Expires"] == [str(int(SIGNED_URL_TTL_FLOOR.total_seconds()))]


def test_signing_failure_is_wrapped_without_chaining_the_driver_exception(
    gcs_client, stub_signing, monkeypatch
):
    # The driver message contains a signature; the typed error must omit it and leave context unset.
    def _boom(*args, **kwargs):
        raise RuntimeError("IAM signBlob call failed: ...&X-Goog-Signature=deadbeefcafebabe1234")

    monkeypatch.setattr(iam.Signer, "sign", _boom)

    with pytest.raises(ArtifactSigningError) as excinfo:
        sign_get_url(
            client=gcs_client,
            bucket="dev-fin-observatory-datasets-working",
            object_name="sha256:deadbeef",
            digest="sha256:deadbeef",
            ttl=timedelta(minutes=5),
            response_type="text/csv",
            response_disposition='attachment; filename="deadbeef.csv"',
        )

    assert excinfo.value.bucket == "dev-fin-observatory-datasets-working"
    assert excinfo.value.object_name == "sha256:deadbeef"
    assert excinfo.value.__cause__ is None
    assert excinfo.value.__context__ is None
    assert "X-Goog-Signature" not in str(excinfo.value)


def test_signing_failure_carries_the_failing_class_name_and_status_code(
    gcs_client, stub_signing, monkeypatch
):
    # Preserve the safe error class and HTTP status, while withholding the driver message.
    def _boom(*args, **kwargs):
        raise PermissionDenied("caller does not have permission to sign this exact url")

    monkeypatch.setattr(iam.Signer, "sign", _boom)

    with pytest.raises(ArtifactSigningError) as excinfo:
        sign_get_url(
            client=gcs_client,
            bucket="dev-fin-observatory-datasets-working",
            object_name="sha256:deadbeef",
            digest="sha256:deadbeef",
            ttl=timedelta(minutes=5),
            response_type="text/csv",
            response_disposition='attachment; filename="deadbeef.csv"',
        )

    assert excinfo.value.error_class_name == "PermissionDenied"
    assert excinfo.value.status_code == 403
    assert "caller does not have permission" not in str(excinfo.value)
    assert excinfo.value.__cause__ is None
    assert excinfo.value.__context__ is None


def test_signing_failure_with_no_status_code_still_carries_the_class_name(
    gcs_client, stub_signing, monkeypatch
):
    def _boom(*args, **kwargs):
        raise RuntimeError("a plain programming defect, no status code at all")

    monkeypatch.setattr(iam.Signer, "sign", _boom)

    with pytest.raises(ArtifactSigningError) as excinfo:
        sign_get_url(
            client=gcs_client,
            bucket="dev-fin-observatory-datasets-working",
            object_name="sha256:deadbeef",
            digest="sha256:deadbeef",
            ttl=timedelta(minutes=5),
            response_type="text/csv",
            response_disposition='attachment; filename="deadbeef.csv"',
        )

    assert excinfo.value.error_class_name == "RuntimeError"
    assert excinfo.value.status_code is None
    assert "programming defect" not in str(excinfo.value)


def test_signings_in_one_process_discover_adc_once_and_refresh_only_on_expiry(
    gcs_client, monkeypatch
):
    monkeypatch.setattr(iam.Signer, "sign", lambda _signer, _message: b"fake-signature-bytes")
    credentials = _FakeCredentials()
    discoveries: list[None] = []

    def _default():
        discoveries.append(None)
        return credentials, "dev-fin-observatory"

    monkeypatch.setattr(google.auth, "default", _default)

    def _sign() -> None:
        sign_get_url(
            client=gcs_client,
            bucket="dev-fin-observatory-datasets-working",
            object_name="sha256:deadbeef",
            digest="sha256:deadbeef",
            ttl=timedelta(minutes=5),
            response_type="text/csv",
            response_disposition='attachment; filename="deadbeef.csv"',
        )

    def _sign_at_once(times: int) -> None:
        with ThreadPoolExecutor(times) as pool:
            for signed in [pool.submit(_sign) for _ in range(times)]:
                signed.result()

    _sign_at_once(5)
    assert (len(discoveries), credentials.refresh_count) == (1, 1)

    credentials.expired = True
    _sign_at_once(3)
    assert (len(discoveries), credentials.refresh_count) == (1, 2)


@pytest.mark.parametrize("local_stack", [None, "0"], ids=["unset", "not-one"])
def test_an_emulator_outside_the_local_stack_refuses_the_store_and_every_link(
    gcs_client, monkeypatch, local_stack
):
    monkeypatch.setenv(STORAGE_EMULATOR_ENV, "http://127.0.0.1:54443/")
    if local_stack is None:
        monkeypatch.delenv(LOCAL_STACK_ENV, raising=False)
    else:
        monkeypatch.setenv(LOCAL_STACK_ENV, local_stack)

    with pytest.raises(StorageEmulatorRefused):
        LiveArtifactStore(
            buckets={Tier.working: "w", Tier.pinned: "p"},
            inventory=cast("ArtifactInventory", object()),
            client=gcs_client,
        )
    with pytest.raises(StorageEmulatorRefused):
        sign_get_url(
            client=gcs_client,
            bucket="dfo-local-working",
            object_name="sha256:deadbeef",
            digest="sha256:deadbeef",
            ttl=timedelta(minutes=5),
            response_type="text/csv",
            response_disposition='attachment; filename="deadbeef.csv"',
        )
