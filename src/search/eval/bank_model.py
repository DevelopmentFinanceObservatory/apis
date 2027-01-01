"""Model recorders injected into the app in the eval process."""

from __future__ import annotations

from collections.abc import Generator, Mapping
from contextlib import contextmanager
from functools import cache
from typing import Any, override
from unittest.mock import patch

import httpx
from pydantic import BaseModel, TypeAdapter

from dfo_apis.search.binding.bind import (
    _MEASURING_BIND_SYSTEM_PROMPT,
    _UniversalBindOutput,
    bind_schema,
)
from dfo_apis.search.binding.binders.gemini.decision import DecisionAnswers, decide, decision_body
from dfo_apis.search.binding.binders.jev.request import move_questions
from dfo_apis.search.binding.stated_words_read import STATED_WORDS_SYSTEM_PROMPT, StatedWordsOutput
from dfo_apis.search.runtime.clients import parser_service, spend
from dfo_apis.search.runtime.clients.jev_client import JevQuestion
from dfo_apis.search.runtime.clients.llm import LLM, _input_bound
from dfo_apis.search.runtime.clients.llm_clients import schema_digest
from dfo_apis.search.runtime.clients.parser_contract import Target
from dfo_apis.search.runtime.clients.parser_fallback import SYSTEM_PROMPT as FALLBACK_PROMPT
from dfo_apis.search.runtime.clients.parser_fallback import fallback_reader
from dfo_apis.search.runtime.config import SearchSettings, settings
from dfo_data_tools.platform.cloud_run_auth import id_token_minter
from search.eval.bank import Bank, BankError, digest

_STAGES = {
    "bind": (_MEASURING_BIND_SYSTEM_PROMPT, _UniversalBindOutput),
    "stated_words": (STATED_WORDS_SYSTEM_PROMPT, StatedWordsOutput),
}


def stage_versions() -> dict[str, str]:
    """The bind menu changes the schema, including the empty menu's omitted field."""
    versions = {
        name: digest({"system": system, "schema": schema_digest(schema)})
        for name, (system, schema) in _STAGES.items()
    }
    versions["bind"] = digest(
        [versions["bind"], schema_digest(bind_schema(0)), schema_digest(bind_schema(1))]
    )
    template = move_questions([("property", "label")], field="query", context={})
    versions["decision"] = digest(
        [decision_body({}, template, model="model"), TypeAdapter(DecisionAnswers).json_schema()]
    )
    # A banked reply contains the service's `target`, which `parser_reply` reads.
    versions["parser"] = digest(
        {
            "path": parser_service.PARSE_PATH,
            "model": settings().parser_service_model,
            "value": "target",
        }
    )
    versions["fallback"] = digest({"system": FALLBACK_PROMPT, "schema": schema_digest(Target)})
    return versions


def parser_key(*, model: str, query: str, year: int) -> str:
    """The bank key of the parser service's reply to `query`, asked in `year`, from
    `model`. Greedy decoding makes the reply a function of the three."""
    return f"parser-{model}-" + digest([query, year])


def fallback_key(*, message: str, sampling: Mapping[str, object]) -> str:
    reader = fallback_reader(str(sampling["model"]))
    return f"fallback-{reader}-" + digest([message, schema_digest(Target), dict(sampling)])


@cache
def _stage(system: str) -> tuple[str, str]:
    for name, (template, _) in _STAGES.items():
        if template == system:
            return name, stage_versions()[name]
    raise BankError("unregistered model stage")


def model_key(
    *, system: str, prompt: str, schema: type[BaseModel], sampling: dict[str, object]
) -> str:
    if system == FALLBACK_PROMPT:
        if schema is not Target:
            raise BankError("the fallback prompt with another schema")
        return fallback_key(message=prompt, sampling=sampling)
    name, version = _stage(system)
    return f"{name}-{version}-" + digest([prompt, schema_digest(schema), sampling])


class BankModel(LLM):
    """Records raw samples before validation. A metered replay settles the recorded usage, so that
    it runs the spend scope.
    """

    def __init__(self, bank: Bank) -> None:
        super().__init__()
        self.bank = bank

    @override
    async def _fetch_text(self, *, prompt: str, config: Any) -> tuple[str, dict | None]:
        try:
            key = model_key(
                system=config.system_instruction,
                prompt=prompt,
                schema=config.response_schema,
                sampling=self.sampling_identity(),
            )
        except BankError as exc:
            self.bank.fail(str(exc))
        live = super()._fetch_text
        scope = spend.active_scope()
        if scope is None or self.bank.recording:
            saved = await self.bank.sample(key, lambda: live(prompt=prompt, config=config))
            return saved[0], saved[1]
        hold = await scope.reserve(
            model=self._model, input_tokens=_input_bound(prompt, config), capped=True
        )
        saved = await self.bank.sample(key, lambda: live(prompt=prompt, config=config))
        usage = saved[1] or {}
        await scope.settle(
            hold,
            input_tokens=usage.get("input_tokens", 0),
            output_tokens=usage.get("output_tokens", 0),
            calls=1,
        )
        return saved[0], saved[1]


# A recording is not latency bound, and a cold service loads its models first.
_RECORD_PARSE_SECONDS = 120.0


async def fetch_parser_reply(query: str, *, year: int, model: str) -> dict[str, Any]:
    """Raises:
    BankError: no service is configured, the call failed, or another model replied.
    """
    base = settings().parser_service_url.rstrip("/")
    if not base:
        raise BankError("SEARCH_PARSER_SERVICE_URL is not set")
    url = httpx.URL(base + parser_service.PARSE_PATH)
    try:
        headers = await parser_service._auth_headers(url, minter=id_token_minter())  # noqa: SLF001
        async with httpx.AsyncClient(timeout=_RECORD_PARSE_SECONDS) as client:
            response = await client.post(url, json={"query": query, "year": year}, headers=headers)
    except (parser_service.ParserUnavailable, httpx.HTTPError) as exc:
        raise BankError(f"parser service unreachable ({type(exc).__name__})") from exc
    if response.status_code == 422:
        return {"status": 422}
    if response.status_code != 200:
        raise BankError(f"parser service HTTP {response.status_code}")
    body = response.json()
    if body.get("model") != model:
        raise BankError(f"parser service serves {body.get('model')!r}, expected {model!r}")
    if not isinstance(body.get("target"), dict):
        raise BankError("parser service reply has no target")
    return {"status": 200, "model": model, "route": body["route"], "target": body["target"]}


def parser_reply(saved: Mapping[str, Any]) -> parser_service.ParserReply:
    """Raises:
    ParserUnavailable: the service answered 422, as the live client raises.
    """
    if saved["status"] == 422:
        raise parser_service.ParserUnavailable("unparsable", status=422)
    return parser_service.ParserReply(
        target=Target.model_validate(saved["target"]),
        model=saved["model"],
        route=saved["route"],
        service_ms=0.0,
    )


@contextmanager
def parser_reads(bank: Bank) -> Generator[None]:
    async def parse(query: str, *, year: int, **_: object) -> parser_service.ParserReply:
        model = settings().parser_service_model
        saved = await bank.sample(
            parser_key(model=model, query=query, year=year),
            lambda: fetch_parser_reply(query, year=year, model=model),
        )
        return parser_reply(saved)

    with patch.object(parser_service, "parse", parse):
        yield


@contextmanager
def decision_reads(bank: Bank) -> Generator[None]:
    version = stage_versions()["decision"]

    async def read(
        state: Mapping[str, str],
        questions: Mapping[str, JevQuestion],
        *,
        settings: SearchSettings,
        deadline: float | None = None,
    ) -> DecisionAnswers:
        key = f"decision-{version}-" + digest([settings.move_decision_model, state, questions])

        async def fetch() -> tuple[dict[str, float], int | None]:
            result = await decide(state, questions, settings=settings, deadline=deadline)
            return result.nouls, result.input_tokens

        saved = await bank.sample(key, fetch)
        return DecisionAnswers(nouls=saved[0], input_tokens=saved[1], ms=0)

    with patch("search.engine.region.phase_rank_bind.decide", read):
        yield
