"""`parser_service.parse` over an injected `httpx.MockTransport`: the request it sends, the
one retry on a failed connection or a 5xx, the 422 and other refusals, the ceiling, and the
Cloud Run ID token an https URL gets."""

from __future__ import annotations

import asyncio
import base64
import json

import httpx
import pytest

from dfo_apis.search.runtime import config
from dfo_apis.search.runtime.clients.parser_service import (
    ParserReply,
    ParserUnavailable,
    _client,
    parse,
)
from dfo_data_tools.platform.cloud_run_auth import TOKEN_HEADER, CloudRunAuthError, IdTokenMinter

_PARSED: dict[str, object] = {
    "kind": "parsed",
    "raw_query": "q",
    "parts": [{"variable_text": "GDP"}],
}
_OK = {"parsed": _PARSED, "target": {}, "route": "fast", "ms": {"total": 41.5, "generate": 30}}


@pytest.fixture(autouse=True)
def _service(monkeypatch: pytest.MonkeyPatch) -> None:
    update = {"parser_service_url": "http://parser.test/", "parser_service_timeout_s": 0.5}
    monkeypatch.setattr(config, "SETTINGS", config.settings().model_copy(update=update))


def _parse(
    *replies: httpx.Response | type[httpx.TransportError] | None,
    sent: list[httpx.Request] | None = None,
    minter: IdTokenMinter | None = None,
    calls: int = 1,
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
                reply = await parse("aid to Kenya", year=2026, client=client, minter=minter)
            assert reply is not None
            return reply

    return asyncio.run(run())


def test_a_reading_returns_the_parsed_request_and_sends_query_and_year() -> None:
    sent: list[httpx.Request] = []
    reply = _parse(httpx.Response(200, json=_OK), sent=sent)
    assert reply == ParserReply(parsed=_PARSED, route="fast", service_ms=41.5)
    assert [str(r.url) for r in sent] == ["http://parser.test/parse"]
    assert json.loads(sent[0].content) == {"query": "aid to Kenya", "year": 2026}


@pytest.mark.parametrize(
    "first",
    [httpx.Response(503), httpx.Response(500), httpx.ConnectError],
    ids=["503", "500", "connect-error"],
)
def test_one_retry_follows_a_5xx_or_a_failed_connection(first) -> None:
    sent: list[httpx.Request] = []
    assert _parse(first, httpx.Response(200, json=_OK), sent=sent).parsed == _PARSED
    assert len(sent) == 2


@pytest.mark.parametrize(
    ("replies", "kind", "calls"),
    [
        ([httpx.Response(422, json={"error": "unparsable", "raw": "{"})], "unparsable", 1),
        ([httpx.Response(503), httpx.Response(502)], "server", 2),
        ([httpx.ConnectError, httpx.ConnectError], "connection", 2),
        ([httpx.Response(404)], "rejected", 1),
        ([httpx.Response(401)], "auth", 1),
        ([httpx.Response(403)], "auth", 1),
        ([httpx.Response(200, json={"route": "fast"})], "invalid_response", 1),
        ([httpx.Response(200, text="not json")], "invalid_response", 1),
        ([None], "timeout", 1),
        ([httpx.ReadTimeout], "timeout", 1),
    ],
    ids=[
        "422",
        "5xx-twice",
        "connect-twice",
        "404",
        "401",
        "403",
        "no-parsed",
        "not-json",
        "ceiling",
        "read-timeout",
    ],
)
def test_a_failed_call_raises_its_kind_without_a_further_retry(replies, kind, calls) -> None:
    sent: list[httpx.Request] = []
    with pytest.raises(ParserUnavailable) as raised:
        _parse(*replies, sent=sent)
    assert raised.value.kind == kind
    assert len(sent) == calls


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
    update = {"parser_service_url": "https://parser-abc.run.app", "parser_service_timeout_s": 0.5}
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
    """httpx's default would cut every read at 5 s, under an 8 s ceiling."""

    async def timeout() -> httpx.Timeout:
        return _client().timeout

    assert asyncio.run(timeout()) == httpx.Timeout(None)
