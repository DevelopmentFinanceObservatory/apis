"""Model recorders injected into the app in the eval process.

`BankModel` records and replays every Gemini stage, the parser's Gemini fallback among
them, and `parser_reads` the parser service's replies. Each recorded sample sits in the
bank under a key that names its stage and reader:

- ``parser-<model>-<digest>``: a `/parse` reply, keyed on the parser model id
  (`Settings.parser_service_model`) and a digest of the query and the year.
- ``fallback-<model>@<prompt digest>-<digest>``: the fallback's raw Gemini sample, keyed on
  its reader id (`parser_fallback.fallback_reader`) and a digest of its user message, which
  holds the query and the year, the `Target` schema and the sampling.
- ``<stage>-<version>-<digest>`` for the other stages, whose version digests the system
  prompt and schema.
"""

from __future__ import annotations

import asyncio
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
from dfo_apis.search.reading.matches.exclusion_admission import ExclusionRead
from dfo_apis.search.reading.matches.quantity import QuantityOutput
from dfo_apis.search.reading.model_reads.exclusion_read import EXCLUSION_READ_SYSTEM_PROMPT
from dfo_apis.search.reading.model_reads.extract import _EXTRACTION_SYSTEM_PROMPT, Extraction
from dfo_apis.search.reading.model_reads.quantity_read import _QUANTITY_SYSTEM_PROMPT
from dfo_apis.search.runtime.clients import parser_service
from dfo_apis.search.runtime.clients.jev_client import JevQuestion
from dfo_apis.search.runtime.clients.llm import LLM, SecondSamples, schema_digest
from dfo_apis.search.runtime.clients.parser_contract import PROMPT as FALLBACK_PROMPT
from dfo_apis.search.runtime.clients.parser_contract import Target
from dfo_apis.search.runtime.clients.parser_fallback import fallback_reader
from dfo_apis.search.runtime.config import SearchSettings, settings
from dfo_data_tools.platform.cloud_run_auth import id_token_minter
from search.eval.bank import Bank, BankError, digest

_STAGES = {
    "extract": (_EXTRACTION_SYSTEM_PROMPT, Extraction),
    "exclusion_read": (EXCLUSION_READ_SYSTEM_PROMPT, ExclusionRead),
    "bind": (_MEASURING_BIND_SYSTEM_PROMPT, _UniversalBindOutput),
    "quantity": (_QUANTITY_SYSTEM_PROMPT, QuantityOutput),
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
    # A banked reply holds the service's `target`, which `parser_reply` reads.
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
    """The bank key of the fallback's Gemini sample for its user `message`
    (`parser_contract.fallback_message`, the query and the year) under `sampling`."""
    reader = fallback_reader(str(sampling["model"]))
    return f"fallback-{reader}-" + digest([message, schema_digest(Target), dict(sampling)])


@cache
def _stage(system: str) -> tuple[str, str]:
    prefix, _, suffix = _EXTRACTION_SYSTEM_PROMPT.partition("[[YEAR]]")
    year = system[len(prefix) : len(prefix) + 4]
    if year.isdigit() and system == prefix + year + suffix:
        system = _EXTRACTION_SYSTEM_PROMPT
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
    """Record raw samples before schema validation, including a refused answer.

    The engine shallow-copies this client for stage thinking and the second seed.
    Both copies intentionally share the bank.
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
        saved = await self.bank.sample(key, lambda: live(prompt=prompt, config=config))
        return saved[0], saved[1]


# Seconds a recording waits for one parser reply. A recording is not latency bound, and a
# cold service loads its models first.
_RECORD_PARSE_SECONDS = 120.0


async def fetch_parser_reply(query: str, *, year: int, model: str) -> dict[str, Any]:
    """The service at `Settings.parser_service_url` reading `query`, asked in `year`, as a
    bank value: ``{"status": 200, "model", "route", "target"}``, or ``{"status": 422}``
    for a query the service cannot parse, which the app answers through the fallback.

    Raises:
        BankError: No service is configured, the call failed, or the reply came from a
            model other than `model`.
    """
    base = settings().parser_service_url.rstrip("/")
    if not base:
        raise BankError("SEARCH_PARSER_SERVICE_URL is not set")
    url = httpx.URL(base + parser_service.PARSE_PATH)
    try:
        # The app's own Cloud Run auth, so a recording reaches a deployed service.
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
    """The client's reading of a banked reply, as `parser_service.parse` returns it.

    Raises:
        ParserUnavailable: The service answered 422, as the live client raises.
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
    """Serve `parser_service.parse` from the bank, recording a miss from the live service
    when the bank records."""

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
    """The house move asks Gemini Decisions outside the structured model client."""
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


@contextmanager
def finish_samples(bank: Bank | None = None) -> Generator[None]:
    """Join model work in the isolated bank process before request cleanup."""
    from search.engine.entry.raw_text import _discarded_usage

    close = SecondSamples.aclose

    async def settle(holder: SecondSamples) -> None:
        # A second sample waits for its first to supply a judge. Only join
        # pairs whose first succeeded, leaving abandoned pairs to cleanup.
        try:
            # Inspect the isolated holder here to keep the live engine API unchanged.
            pairs = [
                pair
                for pair in holder._started  # noqa: SLF001
                if pair._judge.done() and not pair._judge.cancelled()  # noqa: SLF001
            ]
            if pairs:
                await asyncio.wait([pair.task for pair in pairs])
            for pair in pairs:
                if pair.ending().outcome in {"cut", "failed"}:
                    reason = f"incomplete second sample for {pair.stage}"
                    if bank is not None:
                        bank.fail(reason)
                    raise BankError(reason)
        finally:
            await close(holder)

    async def finish_extraction(task: asyncio.Task, samples: SecondSamples | None) -> dict | None:
        # An exclusion can replace the speculative extraction. Its usage
        # still enters the answer, so finish the first sample before discard.
        await asyncio.wait([task])
        return await _discarded_usage(task, samples)

    with (
        patch.object(SecondSamples, "aclose", settle),
        patch("search.engine.entry.raw_text._discarded_usage", finish_extraction),
    ):
        yield
