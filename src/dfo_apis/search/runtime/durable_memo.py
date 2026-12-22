"""One memo per app and one record of the inputs observed by a resolve."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import uuid
import weakref
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime
from time import monotonic
from typing import Literal, Protocol

import rfc8785
from pydantic import BaseModel

from dfo_data_tools.indexes.binding.release import bound_release_or_none
from dfo_data_tools.indexes.skills_index.types import SkillsIndex
from dfo_data_tools.platform.generation.stamp import UNKNOWN_KEY
from dfo_data_tools.platform.memo import memo_deadline, normalise_query
from dfo_data_tools.platform.telemetry.request_metrics import current_metrics

_log = logging.getLogger(__name__)
active_request: ContextVar[MemoRequest | None] = ContextVar("memo_request", default=None)
request_day: ContextVar[date | None] = ContextVar("request_day", default=None)
"""The UTC day the search pipeline read for the request it runs, set for the whole request."""


def current() -> MemoRequest | None:
    return active_request.get()


def note_sample_refused() -> None:
    """Mark the running request's answer as resting on a refused model sample
    (`MemoRequest.sample_refused`). Tasks and threads that copied the request's context share
    its one `MemoRequest`, so a mark made in any of them reaches the request. Does nothing
    without an active memo."""
    if (memo := current()) is not None:
        memo.sample_refused = True


def today() -> date:
    """The UTC day a search request reads as today: its memo's day when one is active, else
    the day the pipeline read for the request (`request_day`), else the UTC day now. Every
    reader of today goes through here, so one request reads one day whatever the host's
    time zone."""
    if (memo := current()) is not None:
        return date.fromisoformat(memo.today)
    if (day := request_day.get()) is not None:
        return day
    return datetime.now(UTC).date()


class Store(Protocol):
    async def candidates(self, keys: tuple[str, ...]) -> tuple[list[bytes], int]: ...
    async def put(
        self,
        key: str,
        payload: bytes,
        *,
        question: str,
        datasets: tuple[str, ...],
        kind: Literal["answer", "extraction"] = "answer",
        generation: int | None = None,
    ) -> None: ...


class _Header(BaseModel):
    key: str


@dataclass
class Memo:
    store: Store

    offline: bool = False
    failures: int = 0
    last_generation: int | None = field(default=None, init=False)
    _retry_at: float = 0.0
    _epoch: str | None = None
    outage_requests: weakref.WeakValueDictionary[int, MemoRequest] = field(
        default_factory=weakref.WeakValueDictionary
    )
    timeout: float = 0.1
    _skills: SkillsIndex | None = None
    _digest: str | None = None

    def outage(self) -> str | None:
        """During a short backoff, single-flight requests without another database wait."""
        return self._epoch if monotonic() < self._retry_at else None

    def back_off(self) -> str:
        if self.outage() is None:
            # A failed retry must not split an overlapping model or answer flight.
            if not self.outage_requests:
                self._epoch = uuid.uuid4().hex
            self._retry_at = monotonic() + 1.0
        assert self._epoch is not None
        return self._epoch

    def recovered(self) -> None:
        if self._epoch is not None:
            self._epoch = None
            self._retry_at = 0
            self.outage_requests.clear()

    def skills_digest(self, index: SkillsIndex | None) -> str | None:
        if index is None:
            return None
        if self._skills is not index:
            encoded = json.dumps(asdict(index), sort_keys=True).encode()
            self._digest = hashlib.sha256(encoded).hexdigest()
            self._skills = index
        return self._digest

    def start(
        self, material: dict | None, *, query: str, today: str, mixer_verified: bool
    ) -> MemoRequest | None:
        """`mixer_verified` says whether the live mixer serves the revision the stamp names
        (`GraphGeneration.verify_mixer_serves_release`, which the caller awaits)."""
        if material is None:
            return None
        # A stale stamp, split traffic or an unverified mixer cannot identify the mixer that
        # served a value. Only a fixed, network-free bank can safely lack a live token.
        token = material["graph_generation"]
        if not self.offline and (
            not mixer_verified or not token or token == UNKNOWN_KEY or "+" in token
        ):
            return None
        release = bound_release_or_none()
        if release is not None:
            _report(memo_release=release.release_id, memo_content=release.content_key)
        return MemoRequest(self, material, normalise_query(query), today)


def _report(**fields: object) -> None:
    metrics = current_metrics.get()
    if metrics is not None:
        metrics.fields.update(fields)


@dataclass
class MemoRequest:
    memo: Memo
    scope: dict
    query: str
    today: str
    dated: bool = True
    read_day: bool = False
    # Whether the run had a model sample refused (`note_sample_refused`): the fallback's one
    # reading of the query (`parser_read.QueryRead.request`), or the bind reply of any pass of
    # a part, whether or not that pass answers. Another sample may be accepted, so neither
    # the shared memo nor layer 2 keeps the answer (`CacheScope._publish`).
    sample_refused: bool = False
    failed: bool = False
    outage_epoch: str | None = None
    outage_generation: int | None = None
    generation: int | None = None

    @property
    def year(self) -> int:
        return int(self.today[:4])

    @property
    def unavailable(self) -> bool:
        return self.outage_epoch is not None

    @property
    def local_generation(self) -> int | str | None:
        return self.outage_epoch if self.unavailable else self.generation

    @property
    def can_share(self) -> bool:
        if self.unavailable:
            # A healthy probe retires the epoch. Existing waiters may still
            # finish together if it confirmed their original purge counter.
            return id(self) in self.memo.outage_requests or (
                self.outage_generation is not None
                and self.outage_generation == self.memo.last_generation
            )
        latest = self.memo.last_generation
        return not self.failed and (
            latest is None or self.generation is None or self.generation >= latest
        )

    def _join_outage(self, epoch: str) -> None:
        self.outage_epoch = epoch
        self.outage_generation = self.memo.last_generation
        self.memo.outage_requests[id(self)] = self

    def clock_day(self) -> date:
        """A reader of current membership depends on the full UTC date."""
        self.read_day = True
        return date.fromisoformat(self.today)

    def fault(self) -> None:
        self.failed = True
        self.memo.failures += 1

    def _key(self, day: str | None) -> str:
        return memo_key(scope=self.scope, query=self.query, as_of=day)

    async def load(self) -> bytes | None:
        if self.failed:
            return None
        started = monotonic()
        # Cancellation propagates through finally before a lookup completes.
        result = "fault"
        try:
            if (epoch := self.memo.outage()) is not None:
                self.failed = True
                self._join_outage(epoch)
                result = "backoff"
                return None
            keys = tuple(self._key(day) for day in (None, self.today))
            async with asyncio.timeout(self.memo.timeout):
                rows, generation = await self.memo.store.candidates(keys)
            result = "miss"
            # Reads can complete out of order. A purge only advances the sequence.
            if self.memo.last_generation is not None and generation < self.memo.last_generation:
                self.failed = True
                return None
            self.memo.last_generation = generation
            self.memo.recovered()
            if self.generation is not None and generation != self.generation:
                self.failed = True
                return None
            self.generation = generation
            for row in rows:
                raw, payload = row.split(b"\n", 1)
                header = _Header.model_validate_json(raw)
                if header.key not in keys:
                    continue
                result = "hit"
                return payload
            return None
        except Exception:
            self.fault()
            if not self.memo.offline:
                self._join_outage(self.memo.back_off())
            result = "fault"
            _log.warning("Memo read failed, continuing without the memo")
            return None
        finally:
            elapsed = round(1000 * (monotonic() - started), 3)
            if result == "backoff":
                _report(memo_result=result)
            else:
                _report(memo_result=result, memo_lookup_ms=elapsed)

    def invalid_answer(self) -> None:
        self.fault()
        _report(memo_result="fault")

    async def publish(self, answer: bytes | None) -> None:
        if self.unavailable or not self.can_share or answer is None:
            return
        deadline = min(memo_deadline.get(), monotonic() + self.memo.timeout)
        token = memo_deadline.set(deadline)
        try:
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError
            async with asyncio.timeout(remaining):
                datasets = await asyncio.to_thread(_answer_datasets, answer)
                if not self.can_share:
                    return
                # UN has no serving revision, so an answer read from it belongs to today.
                dated = self.dated or self.read_day or self.scope.get("un_system_enabled")
                key = self._key(self.today if dated else None)
                header = _Header(key=key).model_dump_json().encode()
                if monotonic() >= deadline:
                    raise TimeoutError
                await self.memo.store.put(
                    key,
                    header + b"\n" + answer,
                    question=self.query,
                    datasets=datasets,
                    generation=self.generation,
                )
        except Exception:
            # Publication can fail under contention while generation reads still
            # succeed. Only a failed read should isolate the local caches.
            self.memo.failures += 1
            _report(memo_write="fault")
            _log.warning("Memo write failed, serving the computed answer")
        finally:
            memo_deadline.reset(token)


def _answer_datasets(answer: bytes) -> tuple[str, ...]:
    """The datasets a stored answer names. The answer is the entry's first line, before what
    the renderer reads of its Specs (`search.engine.response_cache_keys`)."""
    return _datasets(json.loads(answer.partition(b"\n")[0]))


def _datasets(value: object) -> tuple[str, ...]:
    """Collect all named specs, including alternatives and trailing events."""
    ids: set[str] = set()

    def visit(item: object) -> None:
        if isinstance(item, dict):
            for member in item.values():
                visit(member)
        elif isinstance(item, list):
            for member in item:
                visit(member)
        elif isinstance(item, str) and re.fullmatch(r"spec_[0-9a-f]{32}", item):
            ids.add(item)

    visit(value)
    return tuple(sorted(ids))


def memo_key(*, scope: dict, query: str, as_of: str | None) -> str:
    """Key a complete answer, dated only when a day is supplied."""
    document = {"scope": scope, "query": normalise_query(query), "as_of": as_of}
    return hashlib.sha256(rfc8785.dumps(document)).hexdigest()
