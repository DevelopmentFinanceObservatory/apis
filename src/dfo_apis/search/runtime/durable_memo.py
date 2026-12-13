"""One memo per app and one record of the inputs observed by a resolve."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from time import monotonic
from typing import Literal, Protocol

import rfc8785
from pydantic import BaseModel

from dfo_data_tools.indexes.binding.release import bound_release_or_none
from dfo_data_tools.indexes.skills_index.types import SkillsIndex
from dfo_data_tools.platform.memo import normalise_query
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

    failures: int = 0
    timeout: float = 0.1
    _skills: SkillsIndex | None = None
    _digest: str | None = None

    def skills_digest(self, index: SkillsIndex | None) -> str | None:
        if index is None:
            return None
        if self._skills is not index:
            encoded = json.dumps(asdict(index), sort_keys=True).encode()
            self._digest = hashlib.sha256(encoded).hexdigest()
            self._skills = index
        return self._digest

    def start(self, material: dict | None, *, query: str, today: str) -> MemoRequest | None:
        if material is None:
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
    versions: dict[str, str] = field(default_factory=dict)
    pending: dict[str, bytes] = field(default_factory=dict)
    failed: bool = False
    generation: int | None = None

    @property
    def year(self) -> int:
        return int(self.today[:4])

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
        self._shared: dict[str, str] = {}
        self._observed: dict[str, str] = {}

    def note_model(self, model: str, version: str, *, cached: bool = False) -> None:
        if not version:
            return
        known = self.memo.versions.get(model)
        if known not in (None, version) and (cached or known != self._initial.get(model)):
            self.failed = True
            return
        if known is not None and known != version:
            # This run may already have consumed a reading from the previous model.
            self.failed = True
        self.memo.versions[model] = self.versions[model] = version
        if not cached:
            self._observed[model] = version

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
        result = "miss"
        try:
            # The version returned by the provider is unknown to a cold instance.
            # Locate by configured inputs, then verify the full key before decoding.
            keys = tuple(self._key(reading, day, {}) for day in (None, self.today))
            async with asyncio.timeout(self.memo.timeout):
                rows, generation, shared = await self.memo.store.candidates(
                    keys, models=self.models()
                )
            # The first read pins the shared revisions. A concurrent flip invalidates
            # this request's ability to combine old and new readings or publish.
            if self.generation is None:
                self._shared = shared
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
            result = "fault"
            _log.warning("Memo read failed, continuing without the memo")
            return None
        finally:
            elapsed = round(1000 * (monotonic() - started), 3)
            if reading is None:
                _report(memo_result=result, memo_lookup_ms=elapsed)
            else:
                _report(memo_reading=result)

    def invalid_answer(self) -> None:
        self.fault()
        _report(memo_result="fault")

    def stage_reading(self, key: str, payload: bytes) -> None:
        self.pending[key] = payload

    async def publish(self, answer: bytes | None) -> None:
        day = self.today if self.dated else None
        try:
            datasets = _datasets(json.loads(answer)) if answer is not None else ()

            async def write(reading: str | None, payload: bytes) -> None:
                header = _Header(
                    versions=self.versions, as_of=day, key=self._key(reading, day, self.versions)
                )
                await self.memo.store.put(
                    self._key(reading, day, {}),
                    header.model_dump_json().encode() + b"\n" + payload,
                    question=self.query,
                    datasets=datasets,
                    versions_hash=header.key,
                    generation=self.generation,
                    versions=self.versions,
                    kind="answer" if reading is None else "extraction",
                )

            async with asyncio.timeout(self.memo.timeout), asyncio.TaskGroup() as tasks:
                # A live call can discover a new revision even when its own
                # answer cannot be stored. Fence slow calls against newer observations.
                changed = {m: v for m, v in self._observed.items() if self._shared.get(m) != v}
                if changed and not await self.memo.store.observe(changed, expected=self._shared):
                    return
                if self.failed or self.versions != self.known_versions():
                    return
                if answer is not None:
                    tasks.create_task(write(None, answer))
                for key, payload in self.pending.items():
                    tasks.create_task(write(key, payload))
        except Exception:
            self.fault()
            _report(memo_write="fault")
            _log.warning("Memo write failed, serving the computed answer")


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
