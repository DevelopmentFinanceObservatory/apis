"""The described-part cache under the request's cache policy (`described.described_part`)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any, cast

import pytest

from dfo_apis.v2.answer import described


class _Parts(described.DescribedParts):
    """A cache that records each lookup and keep."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[str] = []

    def lookup(self, *args: Any, **kwargs: Any) -> described.DescribedPart | None:
        self.calls.append("lookup")
        return super().lookup(*args, **kwargs)

    def keep(self, *args: Any, **kwargs: Any) -> None:
        self.calls.append("keep")
        super().keep(*args, **kwargs)


@pytest.mark.parametrize(
    ("skip_cache", "calls"), [(False, ["lookup", "keep"]), (True, [])], ids=["cached", "skip"]
)
def test_skip_cache_neither_reads_nor_writes_the_described_parts(
    monkeypatch: pytest.MonkeyPatch, skip_cache: bool, calls: list[str]
) -> None:
    stored = SimpleNamespace(spec_id="ds1", identity_digest="d1", identity={})
    resolution = SimpleNamespace(parts=[object()])

    async def describe(*_: Any, **__: Any) -> Any:
        return resolution

    monkeypatch.setattr(described, "_stored_definition", lambda _store, _id, *, deadline: stored)
    monkeypatch.setattr(described, "served_content_key", lambda: "release")
    monkeypatch.setattr(described, "base_definition", lambda _stored: None)
    monkeypatch.setattr(described, "describe_entry", lambda _stored: SimpleNamespace(identity=None))
    monkeypatch.setattr(described, "describe_resolution", describe)
    monkeypatch.setattr(described, "_cut", lambda _resolution: False)
    deps = SimpleNamespace(generation=SimpleNamespace(stamp=lambda: SimpleNamespace(key="s1")))
    parts = _Parts()

    part = asyncio.run(
        described.described_part(
            "ds1",
            coverage=False,
            deps=cast(Any, deps),
            store=cast(Any, None),
            skip_cache=skip_cache,
            parts=parts,
        )
    )

    assert part.resolution is resolution
    assert parts.calls == calls
