"""One memo per app and one record of the inputs observed by a resolve."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import uuid
import weakref
from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from datetime import date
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


def current() -> MemoRequest | None:
    return active_request.get()


class Store(Protocol):
    async def candidates(
        self, keys: tuple[str, ...], *, models: tuple[str, ...] = ()
    ) -> tuple[list[bytes], int, dict[str, str]]: ...
    async def observe(self, versions: dict[str, str], *, expected: dict[str, str]) -> bool: ...
    async def put(
        self,
        key: str,
        payload: bytes,
        *,
        question: str,
        datasets: tuple[str, ...],
        kind: Literal["answer", "extraction"] = "answer",
        versions_hash: str = "",
        generation: int | None = None,
        versions: dict[str, str] | None = None,
    ) -> None: ...


class _Header(BaseModel):
    versions: dict[str, str]
    key: str
    as_of: str | None


@dataclass
class Memo:
    store: Store
    versions: dict[str, str] = field(default_factory=dict)

    offline: bool = False
    failures: int = 0
    _retry_at: float = 0.0
    _epoch: str | None = None
    outage_requests: weakref.WeakValueDictionary[int, MemoRequest] = field(
        default_factory=weakref.WeakValueDictionary
    )
    outage_revision: int = 0
    unconfirmed: dict[str, frozenset[str]] = field(default_factory=dict)
    pending_versions: dict[str, tuple[str | None, str]] = field(default_factory=dict)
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
    versions: dict[str, str] = field(default_factory=dict)
    pending: dict[str, bytes] = field(default_factory=dict)
    failed: bool = False
    mixed: bool = False
    outage_epoch: str | None = None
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
        return not self.mixed and (self.unavailable or (not self.failed and self._current()))

    def _current(self) -> bool:
        """A conflicting outage reply invalidates older in-flight snapshots."""
        return self._outage_revision == self.memo.outage_revision

    def clock_day(self) -> date:
        """A reader of current membership depends on the full UTC date."""
        self.read_day = True
        return date.fromisoformat(self.today)

    def fault(self) -> None:
        self.failed = True
        self.memo.failures += 1

    def models(self) -> tuple[str, ...]:
        return tuple(
            sorted(
                {
                    self.scope[k]
                    for k in ("engine_model", "move_decision_model", "model", "router_model")
                    if self.scope.get(k)
                }
            )
        )

    def known_versions(self) -> dict[str, str]:
        names = self.models()
        return {
            k: v
            for k, v in self.memo.versions.items()
            if k in names or k in self.versions or not self.scope
        }

    def __post_init__(self) -> None:
        self.versions = self.known_versions()
        self._initial = self.versions.copy()
        self._outage_revision = self.memo.outage_revision
        self._outage_versions = self.memo.unconfirmed.copy()
        self._shared: dict[str, str] = {}
        self._observed: dict[str, str] = {}

    def note_model(self, model: str, version: str, *, cached: bool = False) -> None:
        if not version:
            return
        # Pin the first revision the request consumed. A concurrent caller can
        # advance the process cache while an earlier extraction is still in use.
        pinned = self.versions.get(model)
        known = self.memo.versions.get(model)
        if pinned not in (None, version) or known not in (None, version):
            self.failed = self.mixed = True
        if self.unavailable:
            # There is no shared snapshot to compare and swap. A conflicting
            # revision after recovery needs a fresh live read before reuse.
            if not cached:
                # Response order does not establish revision order. Retain
                # disagreement until a post-recovery live call resolves it.
                seen = self.memo.unconfirmed.get(model, frozenset())
                if version not in seen:
                    self.memo.unconfirmed[model] = seen.union((version,))
                    self.memo.outage_revision += 1
            if self._observed.setdefault(model, version) != version:
                self.failed = self.mixed = True
            return
        if not self._current():
            self.failed = True
            return
        if known not in (None, version) and (cached or known != self._initial.get(model)):
            return
        if not cached:
            self._observed[model] = version
            if self.memo.unconfirmed.get(model) is self._outage_versions.get(model):
                self.memo.unconfirmed.pop(model, None)
            if version != self._shared.get(model):
                self.memo.pending_versions[model] = (self._shared.get(model), version)
        self.memo.versions[model] = version
        if pinned is None:
            self.versions[model] = version

    def _key(self, reading: str | None, day: str | None, versions: dict[str, str]) -> str:
        return memo_key(
            scope=self.scope,
            query=self.query,
            provider_versions=versions,
            as_of=day,
            reading=reading,
        )

    async def reading(self, key: str) -> bytes | None:
        return await self.load(key)

    async def load(self, reading: str | None = None) -> bytes | None:
        if self.failed:
            return None
        started = monotonic()
        # Cancellation propagates through finally before a lookup completes.
        result = "fault"
        try:
            if (epoch := self.memo.outage()) is not None:
                self.failed = True
                self.outage_epoch = epoch
                self.memo.outage_requests[id(self)] = self
                result = "backoff"
                return None
            # The version returned by the provider is unknown to a cold instance.
            # Locate by configured inputs, then verify the full key before decoding.
            keys = tuple(self._key(reading, day, {}) for day in (None, self.today))
            pending_at_lookup = self.memo.pending_versions.copy()
            async with asyncio.timeout(self.memo.timeout):
                rows, generation, shared = await self.memo.store.candidates(
                    keys, models=self.models()
                )
            result = "miss"
            self.memo.recovered()
            if not self._current():
                self.failed = True
                return None
            # The first read pins the shared revisions. A concurrent flip invalidates
            # this request's ability to combine old and new readings or publish.
            if self.generation is None:
                self._shared = shared
                # A live reply can precede its database observation. Never let
                # an older snapshot roll this process back in that interval.
                for model in self.models():
                    unconfirmed = self.memo.unconfirmed.get(model) or self._outage_versions.get(
                        model
                    )
                    if unconfirmed is not None:
                        if unconfirmed != {shared.get(model)}:
                            self.failed = True
                            return None
                        self.memo.unconfirmed.pop(model, None)
                    pending = self.memo.pending_versions.get(model) or pending_at_lookup.get(model)
                    if pending is None:
                        continue
                    previous, observed = pending
                    if shared.get(model) == previous:
                        self._observed[model] = observed
                        self.failed = True
                        return None
                    self.memo.pending_versions.pop(model, None)
                for model, version in shared.items():
                    if (
                        self.memo.versions.get(model) != self._initial.get(model)
                        and self.memo.versions.get(model) != version
                    ):
                        self.failed = True
                        return None
                    self.memo.versions[model] = self.versions[model] = version
                self._initial = self.versions.copy()
            elif shared != self._shared:
                self.failed = True
                return None
            if self.generation is not None and generation != self.generation:
                self.failed = True
                return None
            self.generation = generation
            for row in rows:
                raw, payload = row.split(b"\n", 1)
                header = _Header.model_validate_json(raw)
                if header.as_of not in (None, self.today) or header.versions != shared:
                    continue
                if self.known_versions() != shared or header.key != self._key(
                    reading, header.as_of, header.versions
                ):
                    continue
                result = "hit"
                return payload
            return None
        except Exception:
            self.fault()
            if not self.memo.offline:
                self.outage_epoch = self.memo.back_off()
                self.memo.outage_requests[id(self)] = self
            result = "fault"
            _log.warning("Memo read failed, continuing without the memo")
            return None
        finally:
            elapsed = round(1000 * (monotonic() - started), 3)
            if reading is None:
                if result == "backoff":
                    _report(memo_result=result)
                else:
                    _report(memo_result=result, memo_lookup_ms=elapsed)
            else:
                _report(memo_reading=result)

    def invalid_answer(self) -> None:
        self.fault()
        _report(memo_result="fault")

    def stage_reading(self, key: str, payload: bytes) -> None:
        self.pending[key] = payload

    async def publish(self, answer: bytes | None) -> None:
        if self.unavailable or not self._current():
            return
        day = self.today if self.dated or self.read_day else None
        deadline = min(memo_deadline.get(), monotonic() + self.memo.timeout)
        token = memo_deadline.set(deadline)
        pending_store_calls = 0
        try:

            async def write(reading: str | None, payload: bytes) -> None:
                nonlocal pending_store_calls
                if not self._current():
                    return
                # UN has no serving revision. Match its daily freshness boundary
                # for answers while retaining independent extraction readings.
                as_of = (
                    self.today if reading is None and self.scope.get("un_system_enabled") else day
                )
                header = _Header(
                    versions=self.versions,
                    as_of=as_of,
                    key=self._key(reading, as_of, self.versions),
                )
                key = self._key(reading, as_of, {})
                data = header.model_dump_json().encode() + b"\n" + payload
                if monotonic() >= deadline:
                    raise TimeoutError
                # Only failed or interrupted store calls justify shared backoff.
                pending_store_calls += 1
                await self.memo.store.put(
                    key,
                    data,
                    question=self.query,
                    datasets=datasets,
                    versions_hash=header.key,
                    generation=self.generation,
                    versions=self.versions,
                    kind="answer" if reading is None else "extraction",
                )
                pending_store_calls -= 1

            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError
            async with asyncio.timeout(remaining), asyncio.TaskGroup() as tasks:
                # A live call can discover a new revision even when we cannot store
                # its answer. A slow call must preserve any newer observation.
                changed = {m: v for m, v in self._observed.items() if self._shared.get(m) != v}
                if changed:
                    if monotonic() >= deadline:
                        raise TimeoutError
                    pending_store_calls += 1
                    if not await self.memo.store.observe(changed, expected=self._shared):
                        return
                    pending_store_calls -= 1
                for model, version in changed.items():
                    if self.memo.pending_versions.get(model) == (self._shared.get(model), version):
                        self.memo.pending_versions.pop(model)
                if self.failed or self.versions != self.known_versions():
                    return
                # A busy index executor can exhaust the local budget even
                # while the database is healthy. Keep other lookups enabled.
                datasets = (
                    await asyncio.to_thread(_answer_datasets, answer) if answer is not None else ()
                )
                if monotonic() >= deadline:
                    raise TimeoutError
                if self.failed or self.versions != self.known_versions():
                    return
                if answer is not None:
                    tasks.create_task(write(None, answer))
                for key, payload in self.pending.items():
                    tasks.create_task(write(key, payload))
        except Exception:
            self.memo.failures += 1
            if pending_store_calls and not self.memo.offline:
                self.memo.back_off()
            _report(memo_write="fault")
            _log.warning("Memo write failed, serving the computed answer")
        finally:
            memo_deadline.reset(token)


def _answer_datasets(answer: bytes) -> tuple[str, ...]:
    return _datasets(json.loads(answer))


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


def memo_key(
    *,
    scope: dict,
    query: str,
    provider_versions: Mapping[str, str],
    as_of: str | None,
    reading: str | None = None,
) -> str:
    """Key a complete answer or one reading, dated only when a day is supplied."""
    document = {
        "scope": scope,
        "query": normalise_query(query),
        "provider_versions": dict(provider_versions),
        "as_of": as_of,
        "reading": reading,
    }
    return hashlib.sha256(rfc8785.dumps(document)).hexdigest()
