"""An API key sent to `/v2`: its signed tag, the website's answer for it, and the caller it names.

`SITE_KEY` was made by the website's own `src/lib/auth/keyTag.ts` under `SECRET`, so a change to
either side's key format fails here.
"""

from __future__ import annotations

import asyncio
import logging
import threading

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from dfo_apis.datasets.admission.principals import Principals
from dfo_apis.v2.api_keys import (
    INTROSPECTION_PATH,
    ApiKeySettings,
    ApiKeyVerifier,
    HttpKeyIssuer,
    IssuerUnavailable,
    KeyedAccount,
    VerifyApiKey,
    key_checksum,
    key_hash,
    key_tag,
    tag_holds,
    verifier_from,
)
from dfo_apis.v2.callers import Credential, component_caller, v2_caller
from dfo_apis.v2.mount import RouteGroup, build_v2_app
from dfo_apis.v2.problems import install_problem_handlers
from dfo_data_tools.platform.cloud_run_auth import CloudRunAuthError
from dfo_data_tools.platform.runtime.config import CallerSettings
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR
from tests.apis.v2.token_support import install_signer

SECRET = "s" * 32
SITE_KEY = "dfo_k_AbCdEfGhAbCdEfGhAbCdEfGhAbCdEfGhizY2JrRp3HSNzT"
ACCOUNT = KeyedAccount(key_id="key-1", account="website-user", daily_limit=5)


def make_key(letters: str, secret: str = SECRET) -> str:
    signed = "dfo_k_" + letters * 32
    tag = key_tag(signed, secret)
    return signed + tag + key_checksum(letters * 32 + tag)


class Issuer:
    """A website that answers `reply`, or fails while it is `None`-less and `down`."""

    def __init__(self, reply: KeyedAccount | None = ACCOUNT) -> None:
        self.reply = reply
        self.down = False
        self.asked: list[str] = []
        self.closed = 0

    def introspect(self, key_hash: str) -> KeyedAccount | None:
        self.asked.append(key_hash)
        if self.down:
            raise IssuerUnavailable
        return self.reply

    def close(self) -> None:
        self.closed += 1


class Clock:
    now = 1000.0

    def __call__(self) -> float:
        return self.now


def _verifier(issuer: Issuer, clock: Clock | None = None) -> ApiKeyVerifier:
    return ApiKeyVerifier((SECRET,), issuer, clock=clock or Clock())


def _ask(verifier: ApiKeyVerifier, key: str = SITE_KEY) -> KeyedAccount | None:
    return asyncio.run(verifier.account(key))


def test_a_key_the_website_made_has_a_tag_that_holds() -> None:
    assert tag_holds(SITE_KEY, ["r" * 32, SECRET])
    assert not tag_holds(SITE_KEY, ["r" * 32])


@pytest.mark.parametrize(
    "key",
    [
        SITE_KEY[:-1] + "U",  # its checksum
        SITE_KEY[:6] + "B" + SITE_KEY[7:],  # its letters
        SITE_KEY + "a",
        SITE_KEY + "\n",
        "dfo_k_",
        make_key("a", "x" * 32),  # a checksum that holds over a tag of another secret
    ],
)
def test_a_forged_key_is_refused_without_a_call_to_the_website(key: str) -> None:
    issuer = Issuer()
    assert _ask(_verifier(issuer), key) is None
    assert issuer.asked == []


def test_a_revoked_key_stops_within_a_minute() -> None:
    issuer, clock = Issuer(), Clock()
    verifier = _verifier(issuer, clock)
    assert _ask(verifier) == ACCOUNT
    issuer.reply = None
    clock.now += 59
    assert _ask(verifier) == ACCOUNT
    clock.now += 1
    assert _ask(verifier) is None
    assert _ask(verifier) is None
    assert issuer.asked == [key_hash(SITE_KEY)] * 2


def test_an_outage_keeps_a_confirmed_key_for_ten_minutes_and_no_other() -> None:
    issuer, clock = Issuer(), Clock()
    verifier = _verifier(issuer, clock)
    _ask(verifier)
    issuer.down = True
    clock.now += 60
    assert _ask(verifier) == ACCOUNT
    with pytest.raises(IssuerUnavailable):
        _ask(verifier, make_key("b"))
    clock.now += 539
    assert _ask(verifier) == ACCOUNT
    clock.now += 1
    with pytest.raises(IssuerUnavailable):
        _ask(verifier)


def test_a_failed_check_is_remembered_per_key_and_asked_again_after_five_seconds() -> None:
    issuer, clock = Issuer(), Clock()
    issuer.down = True
    verifier = _verifier(issuer, clock)
    other = make_key("b")
    for key in (SITE_KEY, SITE_KEY, other, SITE_KEY):
        with pytest.raises(IssuerUnavailable):
            _ask(verifier, key)
    assert issuer.asked == [key_hash(SITE_KEY), key_hash(other)]
    issuer.down = False
    clock.now += 4.9
    with pytest.raises(IssuerUnavailable):
        _ask(verifier)
    clock.now += 0.1
    assert _ask(verifier) == ACCOUNT


def test_the_failed_checks_kept_are_bounded_and_displace_no_answer() -> None:
    issuer = Issuer()
    verifier = ApiKeyVerifier((SECRET,), issuer, clock=Clock(), max_answers=1)
    _ask(verifier)
    issuer.down = True
    failing = [make_key("b"), make_key("c"), make_key("b")]
    for key in failing:
        with pytest.raises(IssuerUnavailable):
            _ask(verifier, key)
    assert _ask(verifier) == ACCOUNT
    assert issuer.asked == [key_hash(key) for key in (SITE_KEY, *failing)]


def test_a_slow_website_does_not_hold_the_next_request_with_an_unconfirmed_key() -> None:
    issuer = _Stuck(SITE_KEY)
    verifier = ApiKeyVerifier((SECRET,), issuer, clock=Clock(), answer_seconds=0.05)

    async def ask() -> None:
        try:
            with pytest.raises(IssuerUnavailable):
                await verifier.account(SITE_KEY)
            verifier.answer_seconds = 5
            async with asyncio.timeout(1):
                with pytest.raises(IssuerUnavailable):
                    await verifier.account(SITE_KEY)
        finally:
            await _late_answer(verifier, issuer)

    asyncio.run(ask())


def test_an_unknown_key_is_not_known_through_an_outage() -> None:
    issuer, clock = Issuer(None), Clock()
    verifier = _verifier(issuer, clock)
    assert _ask(verifier) is None
    issuer.down = True
    clock.now += 60
    with pytest.raises(IssuerUnavailable):
        _ask(verifier)


def test_requests_with_one_key_share_one_call_and_survive_a_cancelled_one() -> None:
    release = threading.Event()

    class Slow(Issuer):
        def introspect(self, key_hash: str) -> KeyedAccount | None:
            assert release.wait(5)
            return super().introspect(key_hash)

    issuer = Slow()
    verifier = _verifier(issuer)

    async def ask() -> list[object]:
        waiting = [asyncio.create_task(verifier.account(SITE_KEY)) for _ in range(3)]
        await asyncio.sleep(0.05)
        waiting[0].cancel()
        await asyncio.sleep(0)
        release.set()
        return await asyncio.gather(*waiting, return_exceptions=True)

    first, *others = asyncio.run(ask())
    assert isinstance(first, asyncio.CancelledError)
    assert others == [ACCOUNT, ACCOUNT]
    assert len(issuer.asked) == 1


class _Stuck(Issuer):
    """A website that holds each call for a key in `stuck` until `release` is set."""

    def __init__(self, *stuck: str) -> None:
        super().__init__()
        self.stuck = {key_hash(key) for key in stuck}
        self.release = threading.Event()

    def introspect(self, key_hash: str) -> KeyedAccount | None:
        if key_hash in self.stuck:
            assert self.release.wait(5)
        return super().introspect(key_hash)


async def _late_answer(verifier: ApiKeyVerifier, issuer: _Stuck) -> None:
    """Let the held calls end and their answers be kept."""
    issuer.release.set()
    while verifier._asking:
        await asyncio.sleep(0.01)


def test_a_slow_website_holds_a_request_to_the_deadline_and_its_late_answer_is_kept() -> None:
    issuer = _Stuck(SITE_KEY)
    verifier = ApiKeyVerifier((SECRET,), issuer, clock=Clock(), answer_seconds=0.05)

    async def ask() -> KeyedAccount | None:
        try:
            async with asyncio.timeout(2):
                with pytest.raises(IssuerUnavailable):
                    await verifier.account(SITE_KEY)
        finally:
            await _late_answer(verifier, issuer)
        return await verifier.account(SITE_KEY)

    assert asyncio.run(ask()) == ACCOUNT
    assert len(issuer.asked) == 1


def test_the_deadline_covers_the_wait_for_a_thread() -> None:
    stuck = [make_key(letter) for letter in "abcdefgh"]
    issuer = _Stuck(*stuck)
    verifier = ApiKeyVerifier((SECRET,), issuer, clock=Clock(), answer_seconds=0.05)

    async def ask() -> None:
        try:
            async with asyncio.timeout(2):
                asked = [verifier.account(key) for key in (*stuck, SITE_KEY)]
                refused = await asyncio.gather(*asked, return_exceptions=True)
                assert [type(outcome) for outcome in refused] == [IssuerUnavailable] * 9
                assert issuer.asked == []
        finally:
            await _late_answer(verifier, issuer)

    asyncio.run(ask())


def test_a_slow_website_keeps_a_confirmed_key_and_is_not_waited_on_again_at_once() -> None:
    issuer, clock = _Stuck(SITE_KEY), Clock()
    issuer.release.set()
    verifier = ApiKeyVerifier((SECRET,), issuer, clock=clock, answer_seconds=0.05)
    assert _ask(verifier) == ACCOUNT
    issuer.release.clear()
    issuer.reply = None
    clock.now += 60

    async def ask() -> None:
        try:
            async with asyncio.timeout(2):
                assert await verifier.account(SITE_KEY) == ACCOUNT
            verifier.answer_seconds = 0
            assert await verifier.account(SITE_KEY) == ACCOUNT
            verifier.answer_seconds = 0.05
        finally:
            await _late_answer(verifier, issuer)
        # The late answer is the revocation, which takes the confirmed answer's place.
        assert await verifier.account(SITE_KEY) is None

    asyncio.run(ask())


def test_one_keys_failure_does_not_refuse_another() -> None:
    class Failing(Issuer):
        def introspect(self, key_hash: str) -> KeyedAccount | None:
            self.down = key_hash != healthy
            return super().introspect(key_hash)

    healthy = key_hash(SITE_KEY)
    verifier = _verifier(Failing())
    with pytest.raises(IssuerUnavailable):
        _ask(verifier, make_key("b"))
    assert _ask(verifier) == ACCOUNT


def test_the_answers_kept_are_bounded() -> None:
    issuer = Issuer()
    verifier = ApiKeyVerifier((SECRET,), issuer, clock=Clock(), max_answers=1)
    for key in (SITE_KEY, make_key("b"), SITE_KEY):
        _ask(verifier, key)
    assert len(issuer.asked) == 3


class _Minter:
    def __init__(self, *, fails: bool = False) -> None:
        self.fails = fails

    def token(self, audience: str, *, request: httpx.Request) -> str:
        if self.fails:
            raise CloudRunAuthError("no token", request=request)
        return f"token-for-{audience}"


def _issuer(
    answer: httpx.Response | Exception,
    sent: list[httpx.Request],
    *,
    origin: str = "https://site.test",
    **minter: bool,
):
    def handle(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        if isinstance(answer, Exception):
            raise answer
        return answer

    return HttpKeyIssuer(
        origin,
        minter=_Minter(**minter),  # type: ignore[arg-type]  # a double of IdTokenMinter's one method
        transport=httpx.MockTransport(handle),
    )


def test_a_closed_issuer_gives_no_answer() -> None:
    issuer = _issuer(httpx.Response(200, json={"known": False}), [])
    issuer.close()
    with pytest.raises(IssuerUnavailable):
        issuer.introspect("digest")


def test_the_website_is_asked_with_the_hash_and_this_services_identity() -> None:
    sent: list[httpx.Request] = []
    reply = {"known": True, "key_id": "key-1", "account": "website-user", "rate_limit": 900}
    account = _issuer(httpx.Response(200, json=reply), sent).introspect("digest")
    assert account == KeyedAccount(key_id="key-1", account="website-user", rate_limit=900)
    (request,) = sent
    assert str(request.url) == f"https://site.test{INTROSPECTION_PATH}"
    assert request.headers["x-dfo-service-token"] == "token-for-https://site.test"
    assert request.headers.keys().isdisjoint({"authorization", "x-serverless-authorization"})
    assert request.read() == b'{"hash":"digest"}'


def test_a_cloud_run_website_is_also_sent_the_token_in_the_header_cloud_run_checks() -> None:
    sent: list[httpx.Request] = []
    origin = "https://site.a.run.app"
    _issuer(httpx.Response(200, json={"known": False}), sent, origin=origin).introspect("digest")
    (request,) = sent
    assert request.headers["x-dfo-service-token"] == f"token-for-{origin}"
    assert request.headers["x-serverless-authorization"] == f"Bearer token-for-{origin}"


@pytest.mark.parametrize(
    "answer",
    [
        httpx.Response(401, json={"known": False}),
        httpx.Response(302, headers={"Location": "https://elsewhere.test"}),
        httpx.Response(200, text="<html>"),
        httpx.Response(200, text="[" * 10_000),
        httpx.Response(200, json=[]),
        httpx.Response(200, json={"known": "false"}),
        httpx.Response(200, json={"known": True, "key_id": "k"}),
        httpx.Response(200, json={"known": True, "key_id": "k", "account": "website"}),
        httpx.Response(200, json={"known": True, "key_id": "k", "account": "guest_" + "a" * 26}),
        httpx.Response(200, json={"known": True, "key_id": "k", "account": "u", "daily_limit": 0}),
        httpx.ConnectTimeout("slow"),
    ],
    ids=lambda answer: str(getattr(answer, "status_code", "timeout")),
)
def test_an_answer_that_cannot_be_read_is_an_outage(answer) -> None:
    with pytest.raises(IssuerUnavailable):
        _issuer(answer, []).introspect("digest")


def test_no_call_is_made_without_this_services_identity() -> None:
    sent: list[httpx.Request] = []
    with pytest.raises(IssuerUnavailable):
        _issuer(httpx.Response(200, json={"known": False}), sent, fails=True).introspect("digest")
    assert sent == []


@pytest.mark.parametrize(
    "env",
    [
        {"API_KEY_TAG_SECRETS": SECRET},
        {"DFO_API_KEY_ISSUER_URL": "https://site.test"},
        {"API_KEY_TAG_SECRETS": "short", "DFO_API_KEY_ISSUER_URL": "https://site.test"},
        {"API_KEY_TAG_SECRETS": SECRET, "DFO_API_KEY_ISSUER_URL": "http://site.test"},
        {"API_KEY_TAG_SECRETS": SECRET, "DFO_API_KEY_ISSUER_URL": "https://site.test/path"},
    ],
)
def test_a_half_or_unsafe_configuration_stops_the_start(monkeypatch, env) -> None:
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match="API_KEY") as refused:
        verifier_from(ApiKeySettings())
    assert SECRET not in str(refused.value)


def test_the_settings_are_read_under_the_websites_names(monkeypatch) -> None:
    assert verifier_from(ApiKeySettings()) is None
    monkeypatch.setenv("API_KEY_TAG_SECRETS", f" {'o' * 32}, {SECRET} ")
    monkeypatch.setenv("DFO_API_KEY_ISSUER_URL", "https://site.test/")
    verifier = verifier_from(ApiKeySettings())
    assert verifier is not None
    assert verifier.secrets == ("o" * 32, SECRET)


def _app(issuer: Issuer) -> TestClient:
    app = FastAPI()
    install_problem_handlers(app)
    app.add_middleware(VerifyApiKey, verifier=_verifier(issuer))
    named = {
        "principals": Principals(header="x-dfo-principal", secrets=()),
        "caller": CallerSettings.model_construct(),
    }

    def shown(caller) -> dict[str, object]:
        return {
            "tier": caller.tier,
            "keys": [caller.key, caller.address],
            "subject": caller.subject,
            "scopes": sorted(caller.scopes),
            "token": caller.token,
            "credential": caller.credential,
        }

    @app.get("/route")
    def route(request: Request):
        return shown(v2_caller(request, **named))

    @app.get("/component")
    def component(request: Request):
        return shown(component_caller(request, **named))

    @app.get("/public")
    def public():
        return "served"

    return TestClient(app)


@pytest.mark.parametrize(
    "headers",
    [
        {"Authorization": f"Bearer {SITE_KEY}"},
        {"Authorization": f"bearer  {SITE_KEY}"},
        {"X-API-Key": SITE_KEY},
        {"X-API-Key": SITE_KEY, "Authorization": f"Bearer {SITE_KEY}"},
    ],
)
@pytest.mark.parametrize("path", ["/route", "/component"])
def test_a_key_is_the_caller_its_accounts_user_token_is(
    tmp_path, monkeypatch, path, headers
) -> None:
    client = _app(Issuer())
    signed_in = client.get(path, headers=install_signer(tmp_path, monkeypatch)()).json()
    assert signed_in["credential"] == Credential.USER_TOKEN
    keyed = client.get(path, headers=headers).json()
    assert keyed == {**signed_in, "credential": Credential.API_KEY}


@pytest.mark.parametrize(
    ("headers", "status", "code"),
    [
        ([("X-API-Key", make_key("a", "x" * 32))], 401, "invalid_api_key"),
        ([("X-API-Key", "another-service")], 401, "invalid_api_key"),
        ([("X-API-Key", "")], 401, "invalid_api_key"),
        ([("X-API-Key", SITE_KEY), ("X-API-Key", SITE_KEY)], 400, "request_invalid"),
        ([("X-API-Key", SITE_KEY), ("Authorization", "Bearer a.b.c")], 400, "request_invalid"),
        ([("X-API-Key", SITE_KEY), ("Authorization", "Basic a")], 400, "request_invalid"),
        (
            [("X-API-Key", SITE_KEY), ("Authorization", f"Bearer {make_key('b')}")],
            400,
            "request_invalid",
        ),
        ([("Authorization", f"Bearer {SITE_KEY}")] * 2, 400, "request_invalid"),
        ([("Authorization", SITE_KEY)], 401, "invalid_api_key"),
    ],
)
def test_a_bad_key_is_refused_where_a_credential_is_read_and_nowhere_else(
    headers, status, code
) -> None:
    client = _app(Issuer())
    for path in ("/route", "/component"):
        refused = client.get(path, headers=headers)
        assert (refused.status_code, refused.json()["code"]) == (status, code)
    assert client.get("/public", headers=headers).text == '"served"'


def test_a_key_sent_without_bearer_is_told_how_to_send_it_and_not_repeated() -> None:
    refused = _app(Issuer()).get("/route", headers={"Authorization": SITE_KEY}).json()
    unknown = _app(Issuer(None)).get("/route", headers={"X-API-Key": SITE_KEY}).json()
    assert refused["code"] == unknown["code"] == "invalid_api_key"
    assert "Authorization: Bearer" in refused["detail"]
    assert "X-API-Key" in refused["detail"]
    assert SITE_KEY not in str(refused)


@pytest.mark.parametrize("on", [True, False])
def test_the_app_logs_whether_it_checks_keys_and_closes_the_issuer(caplog, on) -> None:
    issuer = Issuer()
    verifier = _verifier(issuer) if on else None
    app = build_v2_app([RouteGroup.SERVICE], release_id=lambda: None, api_keys=verifier)
    caplog.set_level(logging.INFO, logger="dfo_apis.v2.mount")
    with TestClient(app):
        assert issuer.closed == 0
    assert issuer.closed == int(on)
    logged = [getattr(record, JSON_FIELDS_ATTR, {}) for record in caplog.records]
    (line,) = [fields for fields in logged if fields.get("event") == "v2_api_key_checks"]
    assert line == {"event": "v2_api_key_checks", "api_key_checks": "on" if on else "off"}
    assert SECRET not in caplog.text


def test_a_closed_issuer_has_no_open_connection() -> None:
    issuer = _issuer(httpx.Response(200, json={"known": False}), [])
    ApiKeyVerifier((SECRET,), issuer).close()
    assert issuer._client.is_closed


def test_a_key_that_cannot_be_checked_is_not_served_as_anonymous() -> None:
    issuer = Issuer()
    issuer.down = True
    client = _app(issuer)
    refused = client.get("/route", headers={"X-API-Key": SITE_KEY})
    assert (refused.status_code, refused.json()["code"]) == (503, "upstream_unavailable")
    assert refused.headers["Retry-After"] == str(refused.json()["retry_after"])
    assert client.get("/public", headers={"X-API-Key": SITE_KEY}).status_code == 200


def test_neither_a_key_nor_its_hash_is_logged(caplog) -> None:
    caplog.set_level(logging.DEBUG)
    failing = _issuer(httpx.Response(500, text=SITE_KEY), [])
    verifier = ApiKeyVerifier((SECRET,), failing)
    with pytest.raises(IssuerUnavailable):
        _ask(verifier)
    assert caplog.records
    for secret in (SITE_KEY, key_hash(SITE_KEY)):
        assert secret not in caplog.text
    assert SECRET not in repr(verifier)
