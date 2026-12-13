"""Offline gate. Each case starts cold even when several share a question."""

from __future__ import annotations

from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

from search.eval.bank import BankError, canonical


@dataclass
class _Case:
    rows: dict[str, bytes] = field(default_factory=dict)
    answer: str | None = None
    hit: bool = False


class ReplayStore:
    def __init__(self) -> None:
        self.case: ContextVar[_Case] = ContextVar("memo_case")
        self.hits = 0

    def begin(self) -> None:
        self.case.set(_Case())

    async def observe(self, versions: dict[str, str], *, expected: dict[str, str]) -> bool:
        raise BankError("recorded model replies do not supply revisions")

    async def candidates(
        self, keys: tuple[str, ...], *, models: tuple[str, ...] = ()
    ) -> tuple[list[bytes], int, dict[str, str]]:
        case = self.case.get()
        if case.answer in keys:
            case.hit = True
        return [case.rows[k] for k in keys if k in case.rows], 0, {}

    async def put(self, key: str, payload: bytes, **metadata: Any) -> None:
        case = self.case.get()
        case.rows[key] = payload
        if metadata["kind"] == "answer":
            case.answer = key

    def stored(self) -> bool:
        return self.case.get().answer is not None

    def verify(self, case_id: str, cold: dict, warm: dict) -> None:
        # Keep the original bank comparison intact. A v1 hit explicitly reports
        # that extraction was skipped and that no model tokens were spent.
        expected = deepcopy(cold)
        expected["answer"]["query_echo"]["extract_skipped"] = True
        expected["answer"]["diagnostics"]["llm_usage"] = {
            "input_tokens": 0,
            "output_tokens": 0,
            "cached_tokens": 0,
        }
        if not self.case.get().hit or canonical(warm) != canonical(expected):
            raise BankError(f"{case_id}: memo hit differs from computed answer")
        self.hits += 1
