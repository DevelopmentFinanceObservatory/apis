"""`parser_service.parse` over an injected `httpx.MockTransport`: the request it sends, its
one attempt, the 422, model mismatch and other refusals, the ceiling, the circuit breaker on
a fake clock, and the Cloud Run ID token an https URL gets."""

from __future__ import annotations

import asyncio
import base64
import json
from typing import get_args

import httpx
import pytest

from dfo_apis.search.runtime import config
from dfo_apis.search.runtime.clients.parser_contract import Target
from dfo_apis.search.runtime.clients.parser_service import (
    _HEALTH,
    ParserBreaker,
    ParserErrorKind,
    ParserReply,
    ParserUnavailable,
    _client,
    parse,
)
from dfo_data_tools.platform.cloud_run_auth import TOKEN_HEADER, CloudRunAuthError, IdTokenMinter

_MODEL = "exp8-test"
_TARGET: dict[str, object] = {"kind": "resolution", "parts": [{"measure": "GDP"}]}
_OK = {
    "parsed": {"kind": "parsed", "parts": [{"variable_text": "GDP"}]},
    "target": _TARGET,
    "route": "fast",
    "model": _MODEL,
    "ms": {"total": 41.5, "generate": 30},
}


@pytest.fixture(autouse=True)
def _service(monkeypatch: pytest.MonkeyPatch) -> None:
    update = {
        "parser_service_url": "http://parser.test/",
        "parser_service_timeout_s": 0.5,
        "parser_service_model": _MODEL,
        "parser_breaker_failures": 3,
        "parser_breaker_open_s": 30.0,
    }
    monkeypatch.setattr(config, "SETTINGS", config.settings().model_copy(update=update))


def _parse(
    *replies: httpx.Response | type[httpx.TransportError] | None,
    sent: list[httpx.Request] | None = None,
    minter: IdTokenMinter | None = None,
    calls: int = 1,
    breaker: ParserBreaker | None = None,
    ceiling_s: float | None = None,
) -> ParserReply:
    """Run `parse` against a service answering `replies` in turn: a response, a transport
    error class it raises, or None to hang past the ceiling."""
    queue = list(replies)

    async def handler(request: httpx.Request) -> httpx.Response:
        if sent is not None:
            sent.append(request)
        reply = queue.pop(0)
        if isinstance(reply, httpx.Response):
            return reply
        if reply is None:
            await asyncio.sleep(5)
            raise AssertionError("the ceiling cuts a hanging call")
        raise reply("refused", request=request)

    async def run() -> ParserReply:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            reply = None
            for _ in range(calls):
                reply = await parse(
                    "aid to Kenya",
                    year=2026,
                    client=client,
                    minter=minter,
                    breaker=breaker or ParserBreaker(),
                    ceiling_s=ceiling_s,
                )
            assert reply is not None
            return reply

    return asyncio.run(run())


def test_a_reading_returns_the_target_and_sends_query_and_year() -> None:
    sent: list[httpx.Request] = []
    reply = _parse(httpx.Response(200, json=_OK), sent=sent)
    assert reply == ParserReply(
        target=Target.model_validate(_TARGET), model=_MODEL, route="fast", service_ms=41.5
    )
    assert [str(r.url) for r in sent] == ["http://parser.test/parse"]
    assert json.loads(sent[0].content) == {"query": "aid to Kenya", "year": 2026}


@pytest.mark.parametrize(
    ("reply", "kind"),
    [
        (httpx.Response(422, json={"error": "unparsable", "raw": "{"}), "unparsable"),
        (httpx.Response(422, json={"error": "too_long", "tokens": 900, "limit": 512}), "too_long"),
        (httpx.Response(503), "server"),
        (httpx.Response(500), "server"),
        (httpx.ConnectError, "connection"),
        (httpx.Response(404), "rejected"),
        (httpx.Response(401), "auth"),
        (httpx.Response(403), "auth"),
        (httpx.Response(200, json={**_OK, "target": None}), "invalid_response"),
        (httpx.Response(200, json={**_OK, "target": {"kind": "resolution"}}), "invalid_response"),
        (httpx.Response(200, text="not json"), "invalid_response"),
        (httpx.Response(200, content=b'{"target": "\xff"}'), "invalid_response"),
        (httpx.Response(422, content=b'{"error": "\xff"}'), "invalid_response"),
        (
            httpx.Response(
                200, headers={"content-encoding": "gzip"}, stream=httpx.ByteStream(b"junk")
            ),
            "invalid_response",
        ),
        (httpx.Response(429), "overloaded"),
        (httpx.Response(200, json={**_OK, "model": "another-model"}), "model_mismatch"),
        (
            httpx.Response(200, json={k: v for k, v in _OK.items() if k != "model"}),
            "model_mismatch",
        ),
        (None, "timeout"),
        (httpx.ReadTimeout, "timeout"),
    ],
    ids=[
        "422",
        "422-too-long",
        "503",
        "500",
        "connect-error",
        "404",
        "401",
        "403",
        "no-target",
        "invalid-target",
        "not-json",
        "200-not-utf8",
        "422-not-utf8",
        "corrupt-gzip",
        "429",
        "another-model",
        "no-model",
        "ceiling",
        "read-timeout",
    ],
)
def test_a_failed_call_raises_its_kind_after_one_attempt(reply, kind) -> None:
    """The client never retries: the service retries fast to full itself, and the caller
    falls back on any failure."""
    sent: list[httpx.Request] = []
    with pytest.raises(ParserUnavailable) as raised:
        _parse(reply, sent=sent)
    assert raised.value.kind == kind
    assert len(sent) == 1


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _outcomes(breaker: ParserBreaker, *replies: httpx.Response | None) -> list[str]:
    """The outcome of one call per reply through `breaker`: ``ok`` or the failure kind."""
    outcomes = []
    for reply in replies:
        try:
            _parse(reply, breaker=breaker)
        except ParserUnavailable as exc:
            outcomes.append(exc.kind)
        else:
            outcomes.append("ok")
    return outcomes


def test_the_breaker_opens_after_consecutive_failures_and_probes_once_open_time_passes() -> None:
    """Three failures in a row open the breaker (`parser_breaker_failures`); for 30 s every
    call fails as breaker_open without a request; then one probe goes through, and a
    failed probe opens it again while a good one closes it."""
    clock = _Clock()
    breaker = ParserBreaker(clock=clock)
    down, ok = httpx.Response(503), httpx.Response(200, json=_OK)
    assert (
        _outcomes(breaker, down, down, ok, down, down) == ["server"] * 2 + ["ok"] + ["server"] * 2
    )
    assert breaker.admits()
    assert _outcomes(breaker, down) == ["server"]
    assert not breaker.admits()
    sent: list[httpx.Request] = []
    with pytest.raises(ParserUnavailable) as raised:
        _parse(ok, sent=sent, breaker=breaker)
    assert (raised.value.kind, sent) == ("breaker_open", [])
    clock.now += 29.9
    assert _outcomes(breaker, ok) == ["breaker_open"]
    clock.now += 0.2
    assert breaker.admits()
    assert _outcomes(breaker, down) == ["server"]
    assert _outcomes(breaker, ok) == ["breaker_open"]
    clock.now += 30.1
    assert _outcomes(breaker, ok, down, ok) == ["ok", "server", "ok"]
    assert breaker.admits()


def test_a_refusal_of_one_query_does_not_count_toward_the_breaker() -> None:
    """A 422 or 404 says the service answered: it resets the run of failures."""
    breaker = ParserBreaker(clock=_Clock())
    down = httpx.Response(503)
    unparsable = httpx.Response(422, json={"error": "unparsable"})
    _outcomes(breaker, down, down, unparsable, down, down, httpx.Response(404), down, down)
    assert breaker.admits()


@pytest.mark.parametrize(
    "replies",
    [
        (httpx.Response(503), httpx.Response(429), httpx.Response(503)),
        (httpx.Response(429),) * 3,
        (httpx.Response(200, content=b"\x80\x81"),) * 3,
        (httpx.Response(422, content=b"\x80\x81"),) * 3,
    ],
    ids=["503-429-503", "429", "200-not-utf8", "422-not-utf8"],
)
def test_capacity_rejections_and_unreadable_bodies_open_the_breaker(replies) -> None:
    """Cloud Run answers 429 when no instance can take the request, so it counts with the
    5xx; a body that is not UTF-8 JSON is a service fault, whatever its status."""
    breaker = ParserBreaker(clock=_Clock())
    _outcomes(breaker, *replies)
    assert not breaker.admits()


@pytest.mark.parametrize(
    ("reply", "ceiling_s", "calls"),
    [(httpx.Response(200, json=_OK), 0.0, 0), (None, 0.05, 1)],
    ids=["spent-before", "spent-during"],
)
def test_a_spent_caller_budget_fails_without_counting_toward_the_breaker(
    reply, ceiling_s, calls
) -> None:
    """The caller's deadline says nothing about the service's health: a call it cuts fails
    as deadline_cut, and a run of them leaves the breaker closed and its count unchanged."""
    breaker = ParserBreaker(clock=_Clock())
    down = httpx.Response(503)
    _outcomes(breaker, down, down)
    for _ in range(3):
        sent: list[httpx.Request] = []
        with pytest.raises(ParserUnavailable) as raised:
            _parse(reply, sent=sent, breaker=breaker, ceiling_s=ceiling_s)
        assert (raised.value.kind, len(sent)) == ("deadline_cut", calls)
    assert breaker.admits()
    assert _outcomes(breaker, down) == ["server"]
    assert not breaker.admits()


def test_every_failure_kind_says_what_it_means_for_the_breaker() -> None:
    """`parse` looks each failure up in `_HEALTH`; a kind left out would escape as KeyError
    and skip the fallback."""
    assert set(_HEALTH) == set(get_args(ParserErrorKind.__value__))


def test_only_one_probe_runs_while_the_breaker_is_open() -> None:
    clock = _Clock()
    breaker = ParserBreaker(clock=clock)
    for _ in range(3):
        breaker.leave(False, probe=breaker.enter())
    clock.now += 31
    assert breaker.enter() is True
    assert not breaker.admits()
    with pytest.raises(ParserUnavailable):
        breaker.enter()
    breaker.leave(None, probe=True)
    assert breaker.enter() is True


def _jwt(exp: float) -> str:
    payload = base64.urlsafe_b64encode(json.dumps({"exp": exp}).encode()).decode().rstrip("=")
    return f"header.{payload}.signature"


class _Fetcher:
    """Mints a token expiring an hour after `now`, recording each audience asked for, or
    raises when `fails`."""

    def __init__(self, *, fails: bool = False) -> None:
        self.audiences: list[str] = []
        self.fails = fails

    def __call__(self, audience: str) -> str:
        self.audiences.append(audience)
        if self.fails:
            raise CloudRunAuthError("no service account")
        return _jwt(1_000_000 + 3600)


def _https(monkeypatch: pytest.MonkeyPatch) -> None:
    update = {"parser_service_url": "https://parser-abc.run.app"}
    monkeypatch.setattr(config, "SETTINGS", config.settings().model_copy(update=update))


def test_an_https_service_gets_an_id_token_minted_once_for_its_origin(monkeypatch) -> None:
    _https(monkeypatch)
    fetcher = _Fetcher()
    minter = IdTokenMinter(fetch_token=fetcher, clock=lambda: 1_000_000)
    sent: list[httpx.Request] = []
    ok = httpx.Response(200, json=_OK)
    _parse(ok, ok, sent=sent, minter=minter, calls=2)
    assert fetcher.audiences == ["https://parser-abc.run.app"]
    assert [r.headers[TOKEN_HEADER] for r in sent] == [f"Bearer {_jwt(1_000_000 + 3600)}"] * 2


def test_an_http_service_gets_no_token() -> None:
    fetcher = _Fetcher(fails=True)
    sent: list[httpx.Request] = []
    _parse(httpx.Response(200, json=_OK), sent=sent, minter=IdTokenMinter(fetch_token=fetcher))
    assert TOKEN_HEADER not in sent[0].headers
    assert fetcher.audiences == []


def test_a_token_that_cannot_be_minted_fails_as_auth_before_any_request(monkeypatch) -> None:
    _https(monkeypatch)
    sent: list[httpx.Request] = []
    with pytest.raises(ParserUnavailable) as raised:
        _parse(sent=sent, minter=IdTokenMinter(fetch_token=_Fetcher(fails=True)))
    assert raised.value.kind == "auth"
    assert sent == []


def test_the_shared_client_leaves_the_ceiling_as_the_only_bound() -> None:
    """httpx's default would cut every read at 5 s, past a ceiling of up to 10 s."""

    async def timeout() -> httpx.Timeout:
        return _client().timeout

    assert asyncio.run(timeout()) == httpx.Timeout(None)
