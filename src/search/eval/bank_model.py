"""Gemini recorder injected into the app's SearchDeps in the eval process."""

from __future__ import annotations

import asyncio
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from functools import cache
from typing import Any, override
from unittest.mock import patch

from pydantic import BaseModel, TypeAdapter

from dfo_apis.search.binding.bind import (
    _MEASURING_BIND_SYSTEM_PROMPT,
    _UniversalBindOutput,
    bind_schema,
)
from dfo_apis.search.binding.binders.gemini.decision import DecisionAnswers, decide, decision_body
from dfo_apis.search.binding.binders.jev.request import move_questions
from dfo_apis.search.binding.stated_words_read import STATED_WORDS_SYSTEM_PROMPT, StatedWordsOutput
from dfo_apis.search.reading.model_reads.exclusion_read import (
    EXCLUSION_READ_SYSTEM_PROMPT,
    ExclusionRead,
)
from dfo_apis.search.reading.model_reads.extract import _EXTRACTION_SYSTEM_PROMPT, Extraction
from dfo_apis.search.reading.model_reads.quantity_read import (
    _QUANTITY_SYSTEM_PROMPT,
    QuantityOutput,
)
from dfo_apis.search.runtime.clients import spend
from dfo_apis.search.runtime.clients.jev_client import JevQuestion
from dfo_apis.search.runtime.clients.llm import LLM, SecondSamples, _input_bound, schema_digest
from dfo_apis.search.runtime.config import SearchSettings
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
    return versions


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
    name, version = _stage(system)
    return f"{name}-{version}-" + digest([prompt, schema_digest(schema), sampling])


class BankModel(LLM):
    """Record raw samples before schema validation, including a refused answer.

    The engine shallow-copies this client for stage thinking and the second seed.
    Both copies intentionally share the bank.

    A replayed sample under a metered spend scope reserves and settles as the live call does
    (`LLM._fetch_text`), its settlement the recorded usage, so a replay of the `/v2` answer
    route runs its spend scope. A recording reserves in the live call itself.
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
