"""`ResolveState.fork`: a copy of a part that a phase can run on without reaching the part."""

from __future__ import annotations

from concurrent.futures import Future
from dataclasses import fields, is_dataclass

import pytest
from pydantic import BaseModel

from dfo_apis.search.resolve.grounding import state as state_module
from dfo_apis.search.resolve.grounding.state import ResolveState
from tests.apis.search.service.entry import test_aid_dataset_bind_e2e as aid

# The aid fixtures' coverage and recorded exclusion reads, applied to every question here.
from tests.apis.search.service.entry.test_aid_dataset_bind_e2e import (  # noqa: F401 (autouse fixtures)
    _coverage,
    _read_recorded_exclusions,
)
from tests.apis.search.support._alternate_replay import observed
from tests.apis.search.support._binders import ReplyBinder

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_coverage",
    "_read_recorded_exclusions",
)


def _answered_state(monkeypatch: pytest.MonkeyPatch) -> ResolveState:
    """The state of "aid to Kenya" once it answers: the CRS disbursements elected with
    imputed aid nominated beside them."""
    run, _response = observed(
        monkeypatch,
        lambda: aid.resolve_scripted(
            f"{aid.E} to Kenya",
            aid.ScriptedLLM(aid.E, also_plausible=[1]),
            graph=aid.aid_graph(aid.E, members=(aid.CRS_MEMBER, aid.IMPUTED_MEMBER)),
            binder=ReplyBinder(),
        ),
    )
    assert run.state is not None
    return run.state


class _Mark:
    """A value no stage writes, which marks what the test wrote to the fork."""


def _mutable(value: object) -> bool:
    if isinstance(value, list | dict | set):
        return True
    if isinstance(value, BaseModel):
        return not value.model_config.get("frozen")
    return (
        is_dataclass(value)
        and not isinstance(value, type)
        and not type(value).__dataclass_params__.frozen  # ty: ignore[unresolved-attribute]
    )


def _write_through(fork: object, original: object, path: str, written: list) -> None:
    """Walk `fork` beside `original`, which it copies, and write `_Mark` into every list,
    dict, set, mutable model and mutable dataclass of the fork, recording where in
    `written`. Each mutable value the fork holds must be another object than the
    original's."""
    if not _mutable(fork):
        return
    assert fork is not original, f"the fork shares {path}"
    if isinstance(fork, list):
        assert isinstance(original, list)
        for i, (item, was) in enumerate(zip(fork, original, strict=True)):
            _write_through(item, was, f"{path}[{i}]", written)
        fork.append(_Mark)
    elif isinstance(fork, dict):
        assert isinstance(original, dict)
        for key, item in fork.items():
            _write_through(item, original[key], f"{path}[{key!r}]", written)
        fork[_Mark] = _Mark
    elif isinstance(fork, set):
        fork.add(_Mark)
    else:
        names = type(fork).model_fields if isinstance(fork, BaseModel) else fields(fork)
        for name in (n if isinstance(n, str) else n.name for n in names):
            _write_through(getattr(fork, name), getattr(original, name), f"{path}.{name}", written)
            object.__setattr__(fork, name, _Mark)
    written.append((path, original))


def test_a_fork_shares_nothing_a_stage_mutates(monkeypatch: pytest.MonkeyPatch):
    """Writing into every list, dict, set and mutable model a fork of an answered part
    holds leaves the part as it was, while the request's clients and caches stay one
    object (`_SHARED_ON_FORK`) and the memos closing over the part start empty
    (`_EMPTIED_ON_FORK`). The part kept its pre-election snapshot."""
    state = _answered_state(monkeypatch)
    assert state.pre_election is not None and state.pre_election.elected_index == -1
    names = {item.name for item in fields(ResolveState)}
    assert names >= state_module._SHARED_ON_FORK | state_module._EMPTIED_ON_FORK

    fork = state.fork()
    written: list[tuple[str, object]] = []
    for item in fields(ResolveState):
        if item.name in state_module._SHARED_ON_FORK:
            assert getattr(fork, item.name) is getattr(state, item.name)
            continue
        if item.name in state_module._EMPTIED_ON_FORK:
            emptied, original = getattr(fork, item.name), getattr(state, item.name)
            assert not emptied and emptied is not original
            emptied.append(_Mark)
            written.append((item.name, original))
            continue
        _write_through(getattr(fork, item.name), getattr(state, item.name), item.name, written)

    assert {path for path, _ in written} >= {"bind_result", "scope_selection", "warnings"}
    for path, original in written:
        if isinstance(original, list | dict | set):
            assert _Mark not in original, path
        else:
            names = (
                type(original).model_fields if isinstance(original, BaseModel) else fields(original)
            )
            for name in (n if isinstance(n, str) else n.name for n in names):
                assert getattr(original, name) is not _Mark, f"{path}.{name}"


class _Opaque:
    """A mutable type the fork has no rule for."""


@pytest.mark.parametrize(
    ("field_name", "value"),
    [("var_usage", _Opaque()), ("inferred_facts", [_Opaque()])],
    ids=["field", "list-item"],
)
def test_a_fork_refuses_a_value_of_a_type_it_has_no_rule_for(
    monkeypatch: pytest.MonkeyPatch, field_name: str, value: object
):
    """A field holding a mutable type the fork does not know, or a list holding one, makes
    the fork raise rather than share it."""
    state = _answered_state(monkeypatch)
    setattr(state, field_name, value)
    with pytest.raises(TypeError, match=field_name):
        state.fork()


def test_an_adopted_fork_s_reads_replace_the_part_s_and_the_rest_are_cancelled(
    monkeypatch: pytest.MonkeyPatch,
):
    """A part that adopts a fork's reading takes the reads the fork started, and cancels
    each read of its own the adopted reading holds none of: a member walk, the alternates'
    presence read and listing, and a listing of Earth's countries."""
    state = _answered_state(monkeypatch)
    fork = state.fork()
    shared = Future()
    own = {name: Future() for name in ("walk", "presence", "listing")}
    state.alternate_walks = {("shared",): shared, ("own",): own["walk"]}
    state.alternates_presence = own["presence"]
    state.alternates_listing = own["listing"]
    fork.alternate_walks = {("shared",): shared, ("fork",): Future()}
    fork.alternates_presence = taken = Future()
    fork.alternates_listing = None

    state.adopt(fork)

    assert all(read.cancelled() for read in own.values())
    assert not shared.cancelled()
    assert state.alternate_walks == fork.alternate_walks
    assert state.alternates_presence is taken


def test_an_adopting_part_keeps_its_own_election_unpinned(monkeypatch: pytest.MonkeyPatch):
    """The fork's `replayed_index` pins the fork's own election to the stand-in; the part
    that adopts its reading keeps its own, so a later election of the part ranks its menu."""
    state = _answered_state(monkeypatch)
    fork = state.fork()
    fork.replayed_index = 1

    state.adopt(fork)

    assert state.replayed_index is None
