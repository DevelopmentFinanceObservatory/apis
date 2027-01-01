"""The `binder_part` log line, one per bind call.

Log-based metrics read it, and `jev_error` counts each failed Jev request once.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping
from typing import TYPE_CHECKING, Literal

from dfo_apis.search.binding.binders.base import (
    BindRequest,
    BindResult,
    StatedWordsRequest,
)

if TYPE_CHECKING:
    from dfo_apis.search.binding.binders.base import Binder
    from dfo_apis.search.binding.binders.jev.binder import JevCall, JevFailure
    from dfo_apis.search.runtime.clients.llm_clients import SupportsLLM

logger = logging.getLogger(__name__)

type Call = Literal["bind", "stated"]


def elapsed_ms(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)


def log_binder_part(
    *,
    call: Call,
    binder: str,
    served_by: str,
    ms: int,
    jev: JevCall | None = None,
    failure: JevFailure | None = None,
    inherited: bool = False,
) -> None:
    """`inherited` marks a call that sent no request because an earlier one of its part failed."""
    sent = None if inherited else failure.call if failure is not None else jev
    counts = (
        ("-",) * 6
        if sent is None
        else tuple(
            "-" if n is None else str(n)
            for n in (
                sent.ms,
                sent.questions,
                sent.chunks,
                sent.input_tokens,
                sent.output_tokens,
                sent.span_questions,
            )
        )
    )
    inferred = ",".join(sent.inferred) if sent is not None and sent.inferred else "-"
    fell_back = failure is not None and call != "stated"
    fallback = "inherited" if inherited else failure.reason if fell_back else "-"
    logger.info(
        "binder_part call=%s binder=%s served_by=%s fallback=%s jev_error=%s ms=%d jev_ms=%s "
        "questions=%s chunks=%s jev_input_tokens=%s jev_output_tokens=%s span_questions=%s "
        "inferred=%s",
        call,
        binder,
        served_by,
        fallback,
        "-" if failure is None or inherited else failure.kind,
        ms,
        *counts,
        inferred,
    )


class DirectBinder:
    def __init__(self, binder: Binder) -> None:
        self.binder = binder

    @property
    def name(self) -> str:
        return self.binder.name

    @property
    def model(self) -> str:
        return self.binder.model

    @property
    def reads_query_text(self) -> bool:
        return self.binder.reads_query_text

    async def bind(
        self, request: BindRequest, *, llm: SupportsLLM
    ) -> tuple[BindResult, dict | None]:
        started = time.perf_counter()
        answer = await self.binder.bind(request, llm=llm)
        log_binder_part(call="bind", binder=self.name, served_by=self.name, ms=elapsed_ms(started))
        return answer

    async def rate_words_stated(
        self, request: StatedWordsRequest, *, llm: SupportsLLM
    ) -> tuple[Mapping[str, float], dict | None]:
        return await self.binder.rate_words_stated(request, llm=llm)
