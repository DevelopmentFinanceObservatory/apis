"""The described-part cache under the request's cache policy (`described.described_part`)."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from datetime import date
from types import SimpleNamespace
from typing import Any, cast

import pytest

from dfo_apis.search.models.request import ParsedInput, ParsedPart, ResolveRequest
from dfo_apis.search.models.response import DefinitePart, NoDataPart, Resolution
from dfo_apis.search.runtime.answer_profile import V2, answering
from dfo_apis.search.runtime.errors import EngineInputError
from dfo_apis.stores.specs.identity import recompute_identity
from dfo_apis.stores.specs.issued import admitting
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_apis.v2.answer import described
from dfo_apis.v2.answer.projection import project
from dfo_data_tools.platform.generation.fake import FakeGeneration
from dfo_data_tools.platform.runtime.executor import holding_threads
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline, until_deadline
from search.engine.app import search_documents
from search.engine.core import RequestBudget
from search.engine.deps import search_deps
from tests.apis.search.support._harness import offline_resolve
from tests.apis.search.test_place_scope_default import (
    _U_FEMALE,
    _U_OVER65,
    DETECT_QUERY,
    FixedBindLLM,
    _two_members,
    run,
)
from tests.apis.v2.answer.conftest import CONTEXT
from tests.apis.v2.answer.test_projection import _definite_wire, _fell_back, _offline
from tests.fixtures import make_resolver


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


def _describing(monkeypatch: pytest.MonkeyPatch, describe: Any, *, cut: bool = False) -> Any:
    """The dependencies of a describe `describe` stands in for, of the one stored dataset."""
    stored = SimpleNamespace(spec_id="ds1", identity_digest="d1", identity={})
    monkeypatch.setattr(described, "_stored_definition", lambda _store, _id, *, deadline: stored)
    monkeypatch.setattr(described, "served_content_key", lambda: "release")
    monkeypatch.setattr(described, "base_definition", lambda _stored: None)
    monkeypatch.setattr(described, "describe_entry", lambda _stored: SimpleNamespace(identity=None))
    monkeypatch.setattr(described, "index_decides_membership", lambda _identity: False)
    monkeypatch.setattr(described, "describe_resolution", describe)
    monkeypatch.setattr(described, "_cut", lambda _resolution: cut)
    monkeypatch.setattr(described, "_cut_menus", lambda _resolution: None)
    return SimpleNamespace(generation=SimpleNamespace(stamp=lambda: SimpleNamespace(key="s1")))


@pytest.mark.parametrize(
    ("skip_cache", "calls"), [(False, ["lookup", "keep"]), (True, [])], ids=["cached", "skip"]
)
def test_skip_cache_neither_reads_nor_writes_the_described_parts(
    monkeypatch: pytest.MonkeyPatch, skip_cache: bool, calls: list[str]
) -> None:
    resolution = SimpleNamespace(parts=[object()])

    async def describe(*_: Any, **__: Any) -> Any:
        return resolution

    deps = _describing(monkeypatch, describe)
    parts = _Parts()

    part = asyncio.run(
        described.described_part(
            "ds1",
            coverage=False,
            deps=deps,
            store=cast(Any, None),
            skip_cache=skip_cache,
            parts=parts,
        )
    )

    assert part.resolution is resolution
    assert parts.calls == calls


@pytest.mark.parametrize(
    ("ending", "describes", "ends"),
    [
        ("kept", 1, ["part", "part", "part"]),
        ("cut", 1, ["part", "part", "part"]),
        ("refused", 1, ["NotDescribed", "NotDescribed", "NotDescribed"]),
        ("first_gone", 1, ["CancelledError", "part", "part"]),
        ("late_in_budget", 3, ["part", "part", "part"]),
        ("late_in_deadline", 3, ["part", "part", "part"]),
        ("one_for_an_answer", 2, ["part", "part", "part"]),
        ("skip_cache", 3, ["part", "part", "part"]),
    ],
)
def test_asks_at_once_share_one_describe(
    monkeypatch: pytest.MonkeyPatch, ending: str, describes: int, ends: list[str]
) -> None:
    async def ask_at_once() -> tuple[int, list[Any]]:
        finish, runs = asyncio.Event(), 0

        async def describe(*_: Any, **__: Any) -> Any:
            nonlocal runs
            runs += 1
            reads_until = bounded_deadline(None)
            assert reads_until is not None
            assert reads_until <= time.monotonic() + 60  # the starting ask's deadline
            await finish.wait()
            if ending == "refused":
                raise EngineInputError("refused")
            return SimpleNamespace(parts=[object()])

        deps = _describing(monkeypatch, describe, cut=ending == "cut")
        if ending == "late_in_budget":  # each run has 30 of its 45 seconds left to read
            now = time.monotonic()
            budget = RequestBudget(start_ms=0, soft=now + 30, hard=now + 77, day=date(2026, 1, 1))
            monkeypatch.setattr(described, "request_budget", lambda *, kind: budget)
        parts = _Parts()

        async def ask(*, answer: bool = False) -> described.DescribedPart:
            async with until_deadline(
                time.monotonic() + (30 if ending == "late_in_deadline" else 60)
            ):
                return await described.described_part(
                    "ds1",
                    coverage=False,
                    answer=answer,
                    deps=deps,
                    store=cast(Any, None),
                    skip_cache=ending == "skip_cache",
                    parts=parts,
                )

        held: list[Any] = []
        errors: list[Any] = []
        asyncio.get_running_loop().set_exception_handler(lambda _, error: errors.append(error))
        async with asyncio.timeout(30):
            with holding_threads(held.append):
                asks = [asyncio.create_task(ask())]
            while not runs:
                await asyncio.sleep(0.001)
            with holding_threads(held.append):
                asks += [
                    asyncio.create_task(ask()),
                    asyncio.create_task(ask(answer=ending == "one_for_an_answer")),
                ]
            # An ask that has looked in the cache runs or waits by the next turn of the loop.
            while max(runs, parts.calls.count("lookup")) < len(asks):
                await asyncio.sleep(0.001)
            if ending == "first_gone":
                asks[0].cancel()
                await asyncio.wait([asks[0]])
                assert not held[0].done()  # the first ask's permit outlasts it
            finish.set()
            answers = await asyncio.gather(*asks, return_exceptions=True)
        assert not parts._running
        assert not errors  # an ended run left the entry of the one that replaced it
        assert len(held) == (0 if ending == "skip_cache" else describes)
        assert parts.calls.count("keep") == (
            0 if ending in {"refused", "skip_cache"} else describes
        )
        kept = {
            "kept": 1,
            "first_gone": 1,
            "late_in_budget": 1,
            "late_in_deadline": 1,
            "one_for_an_answer": 2,
        }.get(ending, 0)
        assert len(parts._entries) == kept
        return runs, answers

    runs, answers = asyncio.run(ask_at_once())

    assert runs == describes
    assert [
        "part" if isinstance(a, described.DescribedPart) else type(a).__name__ for a in answers
    ] == ends


def _fell_back_definite() -> Resolution:
    _, response = _definite_wire()
    part = response.parts[0]
    assert isinstance(part, DefinitePart)
    cut = part.model_copy(update={"spec": _fell_back(part.spec)})
    return response.model_copy(update={"parts": [cut]})


def _unfinished_definite() -> Resolution:
    _, response = _definite_wire()
    part = response.parts[0]
    assert isinstance(part, DefinitePart)
    return response.model_copy(
        update={"parts": [part.model_copy(update={"search_unfinished": True})]}
    )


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
        (_unfinished_definite, True),
        (_unfinished_refusal, True),
    ],
    ids=["settled", "fell-back", "unfinished-definite", "unfinished-refusal"],
)
def test_a_part_that_a_later_read_may_change_counts_as_cut(
    resolution: Callable[[], Resolution], cut: bool
) -> None:
    """`DescribedParts.keep` keeps no cut part, so the next read asks again."""
    assert described._cut(resolution()) is cut


@pytest.mark.parametrize(
    ("kept", "asked", "serves"),
    [
        ((False, True), (False, True, True), True),
        ((False, True), (False, False, True), False),
        ((False, True), (False, False, False), True),
        ((True, True), (False, False, True), True),
        ((True, False), (False, False, True), True),
        ((True, False), (False, True, True), False),
        ((False, False), (False, False, True), True),
        ((False, False), (True, False, True), False),
    ],
)
def test_a_kept_part_serves_an_ask_for_no_more_than_it_has(
    kept: tuple[bool, bool], asked: tuple[bool, bool, bool], serves: bool
) -> None:
    """A part described for a route 4 answer without coverage lacks the unit and method menus.
    `kept` is the coverage and answer flags, and `asked` those and `menus`."""
    stored = cast(Any, SimpleNamespace(spec_id="ds1", identity_digest="d1"))
    part = cast(Any, SimpleNamespace(cut=False, coverage=kept[0], answer=kept[1]))
    parts = described.DescribedParts()
    stamp = FakeGeneration(token="t").stamp().key
    parts.keep(stamp, stored, part, release="r")

    found = parts.lookup(
        stamp, stored, release="r", coverage=asked[0], answer=asked[1], menus=asked[2]
    )

    assert (found is part) == serves


def test_a_part_kept_in_one_year_does_not_serve_the_next(monkeypatch: pytest.MonkeyPatch) -> None:
    stored = cast(Any, SimpleNamespace(spec_id="ds1", identity_digest="d1"))
    part = cast(Any, SimpleNamespace(cut=False, coverage=True, answer=True))
    parts = described.DescribedParts()
    stamp = FakeGeneration(token="t").stamp().key
    found = []
    monkeypatch.setattr(described, "current_year", lambda: 2026)
    parts.keep(stamp, stored, part, release="r")
    for year in (2026, 2027):
        monkeypatch.setattr(described, "current_year", lambda year=year: year)
        found.append(parts.lookup(stamp, stored, release="r", coverage=True))

    assert found == [part, None]


@pytest.mark.parametrize("fell_back", [False, True])
def test_a_part_that_lost_a_member_to_a_fallback_is_partial_and_not_kept(
    monkeypatch: pytest.MonkeyPatch, fell_back: bool
) -> None:
    """A member whose place check timed out and whose one place is a city has no row, so the
    part does not name it. The part is `partial`, asked or described, and the next describe
    checks the places again."""
    city = "wikidataId/Q64"
    with admitting("spec1"):
        answered = run(**_two_members(city, fell_back=False))
    minted = recompute_identity(
        answered.spec.definition.identity.model_dump(mode="json", exclude_none=True)
    )
    stored = StoredDefinition(
        spec_id=minted.spec_id,
        schema_version=1,
        identity=minted.identity,
        identity_bytes=minted.identity_bytes,
        identity_digest=minted.identity_digest,
    )
    monkeypatch.setattr(described, "_stored_definition", lambda _store, _id, *, deadline: stored)
    clients = _two_members(city, fell_back=fell_back)
    deps = search_deps(
        resolver=make_resolver(clients["graph"]),
        llm=FixedBindLLM(),
        documents=search_documents(),
        generation=FakeGeneration(token="t"),
        **clients,
    )
    parts = described.DescribedParts()

    with admitting(2):
        part = asyncio.run(
            described.described_part(
                stored.spec_id, coverage=False, deps=deps, store=cast(Any, None), parts=parts
            )
        )

    assert isinstance(part.part, DefinitePart)
    members = [sv.ref.ref for sv in part.part.spec.resolved.members]
    assert members == ([_U_FEMALE] if fell_back else [_U_FEMALE, _U_OVER65])
    assert (not parts._entries) is fell_back
    with admitting(2), answering(V2):
        asked = offline_resolve(
            ResolveRequest(input=ParsedInput(parts=[ParsedPart(variable_text=DETECT_QUERY)])),
            identity_version=2,
            llm=FixedBindLLM(),
            **_two_members(city, fell_back=fell_back),
        )
    for resolution in (part.resolution, asked):
        (projected,) = project(resolution, context=CONTEXT)["parts"]
        assert projected.get("partial", False) is fell_back
