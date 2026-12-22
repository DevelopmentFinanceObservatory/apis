"""The described-part cache under the request's cache policy (`described.described_part`)."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, cast

import pytest

from dfo_apis.search.models.doors.response import DefinitePart, NoDataPart, Resolution
from dfo_apis.v2.answer import described
from dfo_data_tools.platform.generation.fake import FakeGeneration
from tests.apis.v2.answer.test_projection import _definite_wire, _fell_back, _offline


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


def _fell_back_definite() -> Resolution:
    _, response = _definite_wire()
    part = response.parts[0]
    assert isinstance(part, DefinitePart)
    cut = part.model_copy(update={"spec": _fell_back(part.spec)})
    return response.model_copy(update={"parts": [cut]})


def _unfinished_refusal() -> Resolution:
    response = _offline("ent-congo-ambiguous")
    assert isinstance(response, Resolution)
    (part,) = response.parts
    assert isinstance(part, NoDataPart)
    no_data = part.no_data.model_copy(update={"search_unfinished": True})
    return response.model_copy(update={"parts": [part.model_copy(update={"no_data": no_data})]})


@pytest.mark.parametrize(
    ("resolution", "cut"),
    [
        (lambda: _definite_wire()[1], False),
        (_fell_back_definite, True),
        (_unfinished_refusal, True),
    ],
    ids=["settled", "fell-back", "unfinished-refusal"],
)
def test_a_part_whose_place_check_did_not_settle_counts_as_cut(
    resolution: Callable[[], Resolution], cut: bool
) -> None:
    """`DescribedParts.keep` keeps no cut part, so the next read checks the places again."""
    assert described._cut(resolution()) is cut


@pytest.mark.parametrize(
    ("kept", "asked", "serves"),
    [
        ((False, True), (False, True), True),
        ((False, True), (False, False), False),
        ((True, True), (False, False), True),
        ((True, False), (False, False), True),
        ((True, False), (False, True), False),
    ],
)
def test_an_answers_part_without_coverage_serves_no_ask_that_lists_its_options(
    kept: tuple[bool, bool], asked: tuple[bool, bool], serves: bool
) -> None:
    """A part described for a route 4 answer without coverage lacks the option menus. Each pair
    is the coverage and answer flags."""
    stored = cast(Any, SimpleNamespace(spec_id="ds1", identity_digest="d1"))
    part = cast(Any, SimpleNamespace(cut=False, coverage=kept[0], answer=kept[1]))
    parts = described.DescribedParts()
    stamp = FakeGeneration(token="t").stamp().key
    parts.keep(stamp, stored, part, release="r")

    found = parts.lookup(stamp, stored, release="r", coverage=asked[0], answer=asked[1])

    assert (found is part) == serves
