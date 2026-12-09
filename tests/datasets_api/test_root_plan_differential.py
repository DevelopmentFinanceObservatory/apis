"""Analysis root reads over the recorded rigs, held to a golden (`root_plan_golden.json`).

Each case answers one analysis, anchor or verification request over a root read from a file,
a stored frame, a recorded sum, a sum the planner implies, a party-totals cut or a recorded
version whose rendering is not served, pinned and unpinned, after the change the case makes to
the records. It records the status, the body, the refusal code, the distinct files the reads
fetched and the writes the roots' reads made, each with its key and each made once: a read
marked for render ahead (`mark_root_read`, `mark_recorded_read`), a file renewed
(`renew_if_expiring`), a version's StatVars or a refused sum recorded
(`record_frame_stat_vars`, `record_sum_refused`), a move facts refill offered
(`LiveRootSource._offer_refills`), with how many times the refill was offered, which is once a
request, and the read of the listed frame files offered (`LiveRootSource._offer_reads`).

Set `ROOT_PLAN_GOLDEN=write` to record the golden again from the code as it stands.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest

from assembler.ports import FrameRef
from datasets_api import analysis_roots
from datasets_api.analysis import DatasetRoot
from datasets_api.analysis_roots import LiveRootSource, Needs
from datasets_api.deps import DepsCell
from datasets_api.doors.analysis import RunningAnalyses
from datasets_api.version_store import LiveVersionLister
from presentation_api.newest_frames import DatasetsNewestFrames

from . import test_analysis_root_pins as root_pins
from . import test_definition_door as definition_tests
from .test_analysis_root_pins import (
    _COLUMNS,
    _CUT,
    _CUT_GRAIN,
    _PLAIN,
    _SUMMED,
    _SUMMED_FRAME,
    _cut_rig,
    _pinned,
    _recorded_sum,
    _revoke,
    _Rig,
)
from .test_analysis_summed_roots import (
    _aggregate,
    _code_index_no_summable_axis,
    _derived_version,
    _filter,
    _lose_frame_object,
)
from .test_analysis_summed_roots import _old_trace as old_traces
from .test_analysis_summed_roots import _rig as summed_rig
from .test_definition_door_groupby_collapse import _RenderableArtifactStore
from .test_serve_groupby_collapse import _CSV_BODY

_GOLDEN = Path(__file__).with_name("root_plan_golden.json")
_RECORD = os.environ.get("ROOT_PLAN_GOLDEN") == "write"

# Body members that differ between two runs of one case: the request's trace, and the time a
# run took or answered at.
_VOLATILE = re.compile(r"^trace_id$|(^|_)(at|ms|seconds|timings|duration)$")

type _Request = Callable[[], Any]
type _Case = Callable[[pytest.MonkeyPatch], _Request]


def _root(rig: _Rig, rendering: dict[str, Any], pin: str | None) -> dict[str, Any]:
    root: dict[str, Any] = {
        "spec_id": rig.spec_id,
        "content_version": rig.content_version,
        "rendering": rendering,
    }
    if pin is not None:
        root["artifact_digest"] = pin
    return root


def _file_read(
    rendering: dict[str, Any],
    *,
    read: str = "version",
    group_by: tuple[str, ...] = ("stat_var", "time_period"),
    pinned: bool,
    change: str | None = None,
    traces: str = "new",
) -> _Case:
    """A step by `group_by` over the root of `rendering`, which a first step by `stat_var`
    read, so the step reads the root again where no stored answer serves it, after `change`:
    the pinned file's link replaced, the file or the version's stored frame aged out, the
    version taken down, or the file's move facts row dropped. Under old traces the StatVars
    the first step recorded are dropped, so the step counts them again."""

    def case(monkeypatch: pytest.MonkeyPatch) -> _Request:
        if traces == "old":
            old_traces(monkeypatch)
        rig = _Rig()
        pin = _pinned(rig, rendering)
        if traces == "old":
            _forget_stat_vars(rig)
        if change == "replace-link":
            rig.replace_in_place(pin)
        elif change == "age-file":
            rig.expire(pin)
        elif change == "age-frame":
            rig.expire(rig.linked({"format": "frame"}))
        elif change == "revoke":
            _revoke(rig, rig.content_version)
        elif change == "facts-unread":
            with rig.store.transaction() as tx:
                tx.execute("DELETE FROM datasets.move_facts WHERE artifact_digest = %s", (pin,))
        return lambda: rig.run(rendering, pin=pin if pinned else None, read=read, group_by=group_by)

    return case


def _forget_stat_vars(rig: Any) -> None:
    """Drop every version's recorded StatVars (`VersionLister.record_frame_stat_vars`)."""
    with rig.store.transaction() as tx:
        tx.execute("DELETE FROM datasets.version_stat_vars")


def _recorded(
    rendering: dict[str, Any], *, read: str = "version", pinned: bool, change: str | None = None
) -> _Case:
    """A step over a stated sum of `rendering`, which a first read recorded as a version of
    its own, read again after `change`: its stored frame aged out."""

    def case(monkeypatch: pytest.MonkeyPatch) -> _Request:
        rig = _Rig()
        assert rig.run(rendering, read=read, group_by=("time_period",)).status_code == 200
        _, pin, frame = _recorded_sum(rig, rendering)
        if change == "age-frame":
            rig.expire(frame)
        return lambda: rig.run(
            rendering, pin=pin if pinned else None, read=read, group_by=("recipient",)
        )

    return case


def _old_trace_recorded(*, pinned: bool, anchor: bool = False) -> _Case:
    """A stated sum over a version minted before traces counted observations, keyed while its
    StatVars wait on a count, then run or anchored on a source of its own."""

    def case(monkeypatch: pytest.MonkeyPatch) -> _Request:
        old_traces(monkeypatch)
        rig = _Rig()
        assert rig.run(_SUMMED, group_by=("time_period",)).status_code == 200
        _, pin, _ = _recorded_sum(rig, _SUMMED)
        _forget_stat_vars(rig)
        monkeypatch.setattr(analysis_roots, "read_recently", lambda *_, **__: False)
        if not anchor:
            return lambda: rig.run(_SUMMED, pin=pin if pinned else None)
        root = {
            "spec_id": rig.spec_id,
            "rendering": _SUMMED,
            **({"artifact_digest": pin} if pinned else {}),
        }
        return lambda: rig.client.post(
            "/api/datasets/analysis/anchor",
            json={"roots": [root], "populations": [{"spec_id": rig.spec_id, "bindings": {}}]},
        )

    return case


def _anchor(*, pinned: bool) -> _Case:
    def case(monkeypatch: pytest.MonkeyPatch) -> _Request:
        rig = _Rig()
        pin = _pinned(rig, _COLUMNS)
        root = {
            "spec_id": rig.spec_id,
            "rendering": _COLUMNS,
            **({"artifact_digest": pin} if pinned else {}),
        }
        return lambda: rig.client.post(
            "/api/datasets/analysis/anchor",
            json={"roots": [root], "populations": [{"spec_id": rig.spec_id, "bindings": {}}]},
        )

    return case


def _verification(*, pinned: bool, change: str | None = None) -> _Case:
    def case(monkeypatch: pytest.MonkeyPatch) -> _Request:
        rig = _Rig(verifies=True)
        pin = _pinned(rig, _COLUMNS)
        if change == "replace-link":
            rig.replace_in_place(pin)
        return lambda: rig.run(
            _COLUMNS, pin=pin if pinned else None, group_by=("recipient",), verify=True
        )

    return case


def _cut_from_base(*, pinned: bool, traces: str = "new") -> _Case:
    """A rank whose sum reads a party-totals cut's rows from the cut's base. Under old traces
    no version's StatVars are recorded, so the cut's and the base's are counted."""

    def case(monkeypatch: pytest.MonkeyPatch) -> _Request:
        if traces == "old":
            old_traces(monkeypatch)
        rig = _cut_rig()
        if traces == "old":
            _forget_stat_vars(rig)
        with rig.store.transaction() as tx:
            (pin,) = [
                row["artifact_digest"]
                for row in tx.fetch_all(
                    "SELECT artifact_digest, rendering FROM datasets.version_artifact "
                    "WHERE content_version = %s",
                    (rig.content_version,),
                )
                if row["rendering"].get("without_party_totals") is True
            ]
        root = {
            "spec_id": rig.spec_id,
            "content_version": rig.content_version,
            "rendering": {"columns": [], "without_party_totals": True},
            **({"artifact_digest": pin} if pinned else {}),
        }
        tree = {
            "verb": "rank",
            "arguments": {"rank_by": ["provider"], "aggregation": "sum"},
            "inputs": {"data": root},
        }
        return lambda: rig.client.post("/api/datasets/analysis", json={"tree": tree})

    return case


def _two_roots(*, pinned: bool) -> _Case:
    """A step over an unpinned recorded sum and a second root of the same version pinned to a
    file whose link was replaced since, so the second root refuses for its pin after the first
    resolved."""

    def case(monkeypatch: pytest.MonkeyPatch) -> _Request:
        rig = _Rig()
        assert rig.run(_SUMMED, group_by=("time_period",)).status_code == 200
        old = _pinned(rig, _COLUMNS)
        rig.replace_in_place(old)
        tree = {
            "verb": "sum_of",
            "arguments": {"on": ["recipient"]},
            "inputs": {
                "data": _root(rig, _PLAIN, None),
                "other": _root(rig, _COLUMNS, old if pinned else None),
            },
        }
        return lambda: rig.client.post("/api/datasets/analysis", json={"tree": tree})

    return case


def _sum_refused(*, again: bool) -> _Case:
    """A sum the planner implies that the door refuses, with no summable axis declared, so the
    root is read unsummed: met for the first time, or read from the refusal a first request
    recorded (`again`)."""

    def case(monkeypatch: pytest.MonkeyPatch) -> _Request:
        client, _, root = summed_rig(code_index=_code_index_no_summable_axis())
        tree = _aggregate(root, group_by=["recipient"])
        if again:
            assert client.post("/api/datasets/analysis", json={"tree": tree}).status_code == 422
        return lambda: client.post("/api/datasets/analysis", json={"tree": tree})

    return case


def _sum_refused_then_rendered() -> _Case:
    """A sum the planner implies over a root cutting party totals, which the door refuses, so
    the root is read unsummed in a cut no record serves, rendered after the refusal."""

    def case(monkeypatch: pytest.MonkeyPatch) -> _Request:
        client, _, root = summed_rig(code_index=_code_index_no_summable_axis())
        root = {**root, "rendering": {"columns": [], "without_party_totals": True}}
        tree = _aggregate(root, group_by=["recipient"])
        return lambda: client.post("/api/datasets/analysis", json={"tree": tree})

    return case


class _Answered:
    """What `newest_spec_version` returns, read as a response is."""

    def __init__(self, body: dict[str, Any]) -> None:
        self.status_code = 200
        self._body = body

    def json(self) -> dict[str, Any]:
        return self._body


def _spec_head_settled() -> _Case:
    """The version a bare Spec root reads (`newest_spec_version`, as a frames read, a
    component create and an export resolve it), whose head's records serve no version, so its
    plan waits on a settle of the head."""

    def case(monkeypatch: pytest.MonkeyPatch) -> _Request:
        client, _, root = summed_rig(two_axes=True)
        spec_root = {"spec_id": root["spec_id"], "rendering": root["rendering"]}
        wired: list[tuple[Any, Any]] = []
        init = LiveRootSource.__init__

        def wiring(self: Any, *, deps: Any, recipes: Any, **kw: Any) -> None:
            wired.append((deps, recipes))
            init(self, deps=deps, recipes=recipes, **kw)

        monkeypatch.setattr(LiveRootSource, "__init__", wiring)
        posted = client.post("/api/datasets/analysis", json={"tree": _filter(spec_root)})
        assert posted.status_code == 200
        monkeypatch.setattr(LiveRootSource, "__init__", init)
        deps, recipes = wired[0]
        monkeypatch.setattr(analysis_roots, "fresh_head_version", lambda *_, **__: None)

        def read() -> _Answered:
            ref = analysis_roots.newest_spec_version(
                root["spec_id"], deps=deps, recipes=recipes, trace_id=None
            )
            return _Answered({"spec_id": ref.spec_id, "content_version": ref.content_version})

        return read

    return case


def _head_settled_again() -> _Case:
    """A live share slot's check of a derived frame (`DatasetsNewestFrames.newest`), on a
    source that settles heads itself, over a fresh head whose stored frame object is gone,
    read in a sum whose files have aged out: the render settles the head once more with that
    frame unusable, the head rebuilds at the same version, and the sum renders again."""

    def case(monkeypatch: pytest.MonkeyPatch) -> _Request:
        cell, running = DepsCell(), RunningAnalyses()
        make = definition_tests.make_client
        monkeypatch.setattr(
            definition_tests,
            "make_client",
            lambda **kwargs: make(**kwargs, deps_cell=cell, running_analyses=running),
        )
        client, store, root = summed_rig()
        spec_root = {"spec_id": root["spec_id"], "rendering": root["rendering"]}
        tree = _aggregate(spec_root, group_by=["recipient"])
        stored = client.post("/api/datasets/analysis", json={"tree": tree})
        assert stored.status_code == 200, stored.text
        member = stored.json()["ref"]["members"][0]
        frame = FrameRef(
            spec_id=member["spec"]["spec_id"], content_version=member["content_version"]
        )
        summed = _derived_version(store)["content_version"]
        with store.transaction() as tx:
            tx.execute(
                "UPDATE datasets.artifact_location SET stored_at = %s WHERE artifact_digest IN ("
                "SELECT artifact_digest FROM datasets.version_artifact "
                "WHERE content_version = %s)",
                ("2000-01-01T00:00:00+00:00", summed),
            )
        _lose_frame_object(monkeypatch, store, root)

        def read() -> _Answered:
            newest = DatasetsNewestFrames(cell, running=running, budget_seconds=30).newest(
                frame, rendering=None
            )
            assert isinstance(newest, FrameRef), newest
            return _Answered({"spec_id": newest.spec_id, "content_version": newest.content_version})

        return read

    return case


def _cut_refusal_held(*, sum_file_aged: bool = False, pinned: bool = True) -> _Case:
    """A rank summing a party-totals cut from its base, pinned to a file the cut version does
    not link, where a refusal recorded for the sum at the base leaves it unsummed, so the
    refusal held for the pin stands. With `sum_file_aged`, a first unpinned rank recorded the
    sum at the base, and its file has aged out of retention while its stored frame is served,
    so the sum's record is read and not served. Unpinned (`pinned` false), the root reads the
    cut unsummed from the base."""

    def case(monkeypatch: pytest.MonkeyPatch) -> _Request:
        rig = _cut_rig()
        root: dict[str, Any] = {
            "spec_id": rig.spec_id,
            "content_version": rig.content_version,
            "rendering": {"columns": _CUT_GRAIN, "without_party_totals": True},
        }
        tree = {
            "verb": "rank",
            "arguments": {"rank_by": ["provider"], "aggregation": "sum"},
            "inputs": {"data": root},
        }
        if sum_file_aged:
            assert rig.client.post("/api/datasets/analysis", json={"tree": tree}).status_code == 200
            with rig.store.transaction() as tx:
                (summed,) = [
                    row["artifact_digest"]
                    for row in tx.fetch_all(
                        "SELECT artifact_digest, rendering FROM datasets.version_artifact"
                    )
                    if "groupby" in row["rendering"]
                ]
                tx.execute(
                    "UPDATE datasets.artifact_location SET stored_at = %s "
                    "WHERE artifact_digest = %s",
                    (datetime.now(UTC) - timedelta(days=31), summed),
                )
        recorded = LiveRootSource._recorded_refusal

        def refused_at_the_base(self: Any, spec_id: str, version: str, options: Any) -> Any:
            if version != rig.content_version:
                return {"axis": "testAxis", "precondition": "summable"}
            return recorded(self, spec_id, version, options)

        monkeypatch.setattr(LiveRootSource, "_recorded_refusal", refused_at_the_base)
        if pinned:
            root["artifact_digest"] = "sha256:" + "0" * 64
        return lambda: rig.client.post("/api/datasets/analysis", json={"tree": tree})

    return case


# `_CSV_BODY`'s two StatVars observed again in 2021, so a growth has a window to run over.
_TWO_YEAR_CSV_BODY = _CSV_BODY + _CSV_BODY.replace(",2020,1000,", ",2021,1100,").replace(
    ",2020,500,", ",2021,600,"
)


def _growth() -> _Case:
    """A growth over one of the version's two StatVars, observed in 2020 and 2021, filtered to
    it from the version's root, so the golden holds a growth's answer body."""

    def case(monkeypatch: pytest.MonkeyPatch) -> _Request:
        monkeypatch.setattr(
            root_pins,
            "_sdmx_transport",
            lambda: httpx.MockTransport(
                lambda request: httpx.Response(
                    200,
                    text=_TWO_YEAR_CSV_BODY,
                    headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
                )
            ),
        )
        rig = _Rig()
        narrowed = {
            "verb": "filter",
            "arguments": {
                "predicates": [
                    {
                        "kind": "category_match",
                        "column": "stat_var",
                        "values": ["dcid:FamilyMemberA"],
                    }
                ]
            },
            "inputs": {"data": _root(rig, _PLAIN, None)},
        }
        tree = {
            "verb": "growth",
            "arguments": {
                "window_start": "2020",
                "window_end": "2021",
                "entity_by": ["recipient"],
            },
            "inputs": {"data": narrowed},
        }
        return lambda: rig.client.post("/api/datasets/analysis", json={"tree": tree})

    return case


_CASES: dict[str, _Case] = {}


def _add(name: str, case: _Case) -> None:
    _CASES[name] = case


for _pinned_root in (False, True):
    _p = "pinned" if _pinned_root else "unpinned"
    for _read in ("version", "spec", "latest", "stored"):
        _add(f"columns-{_read}-{_p}", _file_read(_COLUMNS, read=_read, pinned=_pinned_root))
    _add(f"plain-{_p}", _file_read(_PLAIN, pinned=_pinned_root))
    _add(
        f"implied-sum-{_p}",
        _file_read(_COLUMNS, group_by=("recipient",), pinned=_pinned_root),
    )
    _add(
        f"implied-sum-old-trace-{_p}",
        _file_read(_COLUMNS, group_by=("recipient",), pinned=_pinned_root, traces="old"),
    )
    _add(f"cut-implied-sum-{_p}", _file_read(_CUT, group_by=("recipient",), pinned=_pinned_root))
    for _change in ("replace-link", "age-file", "age-frame", "revoke"):
        _add(
            f"columns-{_change}-{_p}",
            _file_read(_COLUMNS, pinned=_pinned_root, change=_change),
        )
    _add(f"plain-age-frame-{_p}", _file_read(_PLAIN, pinned=_pinned_root, change="age-frame"))
    _add(
        f"columns-facts-unread-{_p}",
        _file_read(_COLUMNS, pinned=_pinned_root, change="facts-unread"),
    )
    for _read in ("version", "stored"):
        _add(f"recorded-sum-{_read}-{_p}", _recorded(_SUMMED, read=_read, pinned=_pinned_root))
        _add(
            f"recorded-sum-frame-aged-{_read}-{_p}",
            _recorded(_SUMMED, read=_read, pinned=_pinned_root, change="age-frame"),
        )
    _add(f"stored-frame-sum-{_p}", _recorded(_SUMMED_FRAME, pinned=_pinned_root))
    _add(f"old-trace-recorded-sum-{_p}", _old_trace_recorded(pinned=_pinned_root))
    _add(
        f"old-trace-recorded-sum-anchor-{_p}",
        _old_trace_recorded(pinned=_pinned_root, anchor=True),
    )
    _add(f"anchor-{_p}", _anchor(pinned=_pinned_root))
    _add(f"verification-{_p}", _verification(pinned=_pinned_root))
    _add(
        f"verification-replace-link-{_p}",
        _verification(pinned=_pinned_root, change="replace-link"),
    )
    _add(f"cut-from-base-{_p}", _cut_from_base(pinned=_pinned_root))
    _add(f"two-roots-{_p}", _two_roots(pinned=_pinned_root))
    _add(
        f"columns-stored-age-file-{_p}",
        _file_read(_COLUMNS, read="stored", pinned=_pinned_root, change="age-file"),
    )
    _add(f"cut-from-base-old-trace-{_p}", _cut_from_base(pinned=_pinned_root, traces="old"))
_add("sum-refused", _sum_refused(again=False))
_add("sum-refused-then-rendered", _sum_refused_then_rendered())
_add("spec-head-settled", _spec_head_settled())
_add("cut-refusal-held", _cut_refusal_held())
_add("cut-refusal-held-sum-file-aged", _cut_refusal_held(sum_file_aged=True))
_add(
    "cut-refused-sum-file-aged-unpinned",
    _cut_refusal_held(sum_file_aged=True, pinned=False),
)
_add("newest-head-settled-again", _head_settled_again())
_add("sum-refused-recorded", _sum_refused(again=True))
_add("growth", _growth())


def _key(value: object) -> object:
    """`value` as JSON a write's key holds."""
    if isinstance(value, (list, tuple, set, frozenset)):
        items = [_key(item) for item in value]
        return sorted(items, key=json.dumps) if isinstance(value, (set, frozenset)) else items
    if isinstance(value, dict):
        return {str(k): _key(v) for k, v in sorted(value.items())}
    return value


def _spied(monkeypatch: pytest.MonkeyPatch) -> tuple[list[list[object]], list[str]]:
    """Record every write the roots' reads make, with its key, and every file fetched."""
    writes: list[list[object]] = []

    def marked_root(*args: Any, _write: Any = analysis_roots.mark_root_read, **kw: Any) -> Any:
        manifest = kw["manifest"]
        writes.append(
            [
                "mark_root_read",
                kw["subject_id"],
                kw["head_content_version"],
                manifest.content_version,
                sorted(a.artifact_digest for a in manifest.artifacts),
            ]
        )
        return _write(*args, **kw)

    def marked_recorded(
        *args: Any, _write: Any = analysis_roots.mark_recorded_read, **kw: Any
    ) -> Any:
        writes.append(
            [
                "mark_recorded_read",
                kw["subject_id"],
                kw["head_content_version"],
                kw["recorded"].content_version,
                sorted(kw["rendering_keys"]),
            ]
        )
        return _write(*args, **kw)

    def renewed(*args: Any, _write: Any = analysis_roots.renew_if_expiring, **kw: Any) -> Any:
        writes.append(
            ["renew_if_expiring", kw["subject_id"], kw["content_version"], args[1].artifact_digest]
        )
        return _write(*args, **kw)

    monkeypatch.setattr(analysis_roots, "mark_root_read", marked_root)
    monkeypatch.setattr(analysis_roots, "mark_recorded_read", marked_recorded)
    monkeypatch.setattr(analysis_roots, "renew_if_expiring", renewed)

    record_stat_vars = LiveVersionLister.record_frame_stat_vars

    def recorded_stat_vars(self: Any, spec_id: str, content_version: str, **kw: Any) -> Any:
        writes.append(["record_frame_stat_vars", spec_id, content_version, sorted(kw["stat_vars"])])
        return record_stat_vars(self, spec_id, content_version, **kw)

    record_refused = LiveVersionLister.record_sum_refused

    def recorded_refused(self: Any, spec_id: str, content_version: str, **kw: Any) -> Any:
        writes.append(
            [
                "record_sum_refused",
                spec_id,
                content_version,
                kw["options_sha256"],
                _key(kw["refused"]),
            ]
        )
        return record_refused(self, spec_id, content_version, **kw)

    monkeypatch.setattr(LiveVersionLister, "record_frame_stat_vars", recorded_stat_vars)
    monkeypatch.setattr(LiveVersionLister, "record_sum_refused", recorded_refused)

    offer = LiveRootSource._offer_refills

    def offered(self: Any, spec_id: str, content_version: str, artifacts: Any) -> None:
        writes.append(
            [
                "offer_refills",
                spec_id,
                content_version,
                sorted(a.artifact_digest for a in artifacts),
            ]
        )
        offer(self, spec_id, content_version, artifacts)

    monkeypatch.setattr(LiveRootSource, "_offer_refills", offered)

    offer_reads = LiveRootSource._offer_reads

    def offered_reads(self: Any, spec_id: str, content_version: str, artifacts: Any) -> None:
        writes.append(
            [
                "offer_reads",
                spec_id,
                content_version,
                sorted(a.artifact_digest for a in artifacts),
            ]
        )
        offer_reads(self, spec_id, content_version, artifacts)

    monkeypatch.setattr(LiveRootSource, "_offer_reads", offered_reads)

    fetched: list[str] = []
    get = _RenderableArtifactStore.get

    # Every rig's artifact store is a `_RenderableArtifactStore`, and every read fetches
    # through its `get`.
    def fetching(self: Any, *, artifact_digest: str, **kw: Any) -> bytes:
        fetched.append(artifact_digest)
        return get(self, artifact_digest=artifact_digest, **kw)

    monkeypatch.setattr(_RenderableArtifactStore, "get", fetching)
    return writes, fetched


def _steady(body: object) -> object:
    """`body` without the members that differ between two runs of one request."""
    if isinstance(body, dict):
        return {k: _steady(v) for k, v in body.items() if not _VOLATILE.search(str(k))}
    if isinstance(body, list):
        return [_steady(item) for item in body]
    return body


def _observed(name: str, monkeypatch: pytest.MonkeyPatch) -> tuple[dict[str, Any], dict[str, int]]:
    """What case `name` answers, fetches and writes, and each write made more than once with
    how many times it was made."""
    request = _CASES[name](monkeypatch)
    writes, fetched = _spied(monkeypatch)

    response = request()
    try:
        body = response.json()
    except ValueError:
        body = response.text
    made = Counter(json.dumps(w) for w in writes)
    distinct = sorted(made)
    offers = Counter(json.dumps(w) for w in writes if w[0] == "offer_refills")
    observed: dict[str, Any] = {
        "status": response.status_code,
        "code": body.get("code") if isinstance(body, dict) else None,
        "body": _steady(body),
        "fetched": sorted(set(fetched)),
        "writes": [json.loads(w) for w in distinct],
        "refill_offers": max(offers.values(), default=0),
    }
    return observed, {write: count for write, count in made.items() if count > 1}


def _golden() -> dict[str, Any]:
    return json.loads(_GOLDEN.read_text()) if _GOLDEN.exists() else {}


@pytest.mark.parametrize("name", list(_CASES))
def test_a_root_read_answers_fetches_and_writes_as_the_golden_records(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each write the roots' reads make is made once. Slow: a fresh rig per case."""
    observed, repeated = _observed(name, monkeypatch)
    assert not repeated, repeated
    if _RECORD:
        golden = _golden()
        golden[name] = observed
        _GOLDEN.write_text(json.dumps(golden, indent=2, sort_keys=True) + "\n")
        return
    assert observed == _golden()[name]


def test_a_request_offers_each_refill_once() -> None:
    """The golden holds every case, and no request offers one refill more than once, though
    the lookup that decides a pinned root's verdict and the read of it both list the file;
    some case offers one, so the rule is checked over a refill."""
    golden = _golden()
    assert set(golden) == set(_CASES)
    offers = {name: observed["refill_offers"] for name, observed in golden.items()}
    assert max(offers.values()) == 1, offers


# What resolving a root learns besides records beyond what its plans wait on (`Needs`), by
# the `LiveRootSource` method that learns it and the arguments naming the fact: a sum the
# fold refused (version and options), and a head settled again after its frame was found
# gone (version).
_LEARNED = {
    "sum_refused": ("_record_refusal", 3),
    "head_settled": ("_settle_unreadable_head", 2),
}
# The cases whose roots acquire while they resolve, each with what they acquire, so the bound
# below is never checked over a corpus that acquires nothing. A verification makes its
# in-memory renderings once resolution has ended (`RenderNeeded.read`), outside the bound.
_ACQUIRES = {
    "implied-sum-unpinned": {"render"},
    "implied-sum-old-trace-pinned": {"render", "stat_vars"},
    "old-trace-recorded-sum-anchor-unpinned": {"stat_vars"},
    "sum-refused": {"render"},
    "sum-refused-then-rendered": {"render"},
    "cut-from-base-old-trace-unpinned": {"stat_vars"},
    "spec-head-settled": {"head"},
    "newest-head-settled-again": {"render"},
}
_LEARNS = {
    "newest-head-settled-again": {"head_settled"},
    "sum-refused": {"sum_refused"},
    "sum-refused-then-rendered": {"sum_refused"},
}

type _Fact = tuple[object, ...]


def _fact(needs: Needs) -> _Fact:
    """The fact `needs` waits on: a head by the definition it settles, a version's StatVars by
    the version, and a rendering by the version and its options."""
    if needs.kind == "head":
        assert needs.served is not None
        return ("head", needs.served.spec_id)
    plan = needs.plan
    assert plan is not None
    version = (plan.named.spec_id, plan.named.content_version)
    if needs.kind == "stat_vars":
        return ("stat_vars", *version)
    return ("render", *version, json.dumps(_key(dict(plan.options))))


def _acquiring(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Counter[tuple[object, ...]], Counter[tuple[object, ...]], list[dict[str, Any]]]:
    """Count each fact acquired (`LiveRootSource._acquire`, by `_fact`, a deferral raised in
    its place not counted) and each fact learned (`_LEARNED`), by the source and the request
    root resolving it, and each resolution's plans beside the facts acquired in it and whether
    it ended in a plan (`_final`)."""
    acquired: Counter[tuple[object, ...]] = Counter()
    learned: Counter[tuple[object, ...]] = Counter()
    resolutions: list[dict[str, Any]] = []
    stack: list[dict[str, Any]] = []
    resolve_root = LiveRootSource._resolve_root

    def resolving(self: Any, root: Any, **kw: Any) -> Any:
        frame = {
            "source": id(self),
            "root": repr(root),
            "plans": 0,
            "acquired": 0,
            "ended_in_plan": False,
        }
        stack.append(frame)
        try:
            return resolve_root(self, root, **kw)
        finally:
            stack.pop()
            resolutions.append(frame)

    planned = LiveRootSource._planned

    def planning(self: Any, *args: Any, **kw: Any) -> Any:
        if stack:
            stack[-1]["plans"] += 1
        return planned(self, *args, **kw)

    final = LiveRootSource._final

    def finishing(self: Any, plan: Any) -> Any:
        if stack:
            stack[-1]["ended_in_plan"] = True
        return final(self, plan)

    acquire = LiveRootSource._acquire

    def acquiring(self: Any, needs: Needs, **kw: Any) -> Any:
        fact = _fact(needs)
        resolved = acquire(self, needs, **kw)
        if stack:
            acquired[(stack[-1]["source"], stack[-1]["root"], *fact)] += 1
            stack[-1]["acquired"] += 1
        return resolved

    monkeypatch.setattr(LiveRootSource, "_resolve_root", resolving)
    monkeypatch.setattr(LiveRootSource, "_planned", planning)
    monkeypatch.setattr(LiveRootSource, "_final", finishing)
    monkeypatch.setattr(LiveRootSource, "_acquire", acquiring)
    for kind, (name, named_by) in _LEARNED.items():
        method = getattr(LiveRootSource, name)

        def learning(
            self: Any,
            *args: Any,
            _method: Any = method,
            _kind: str = kind,
            _by: int = named_by,
            **kw: Any,
        ) -> Any:
            if stack:
                fact = (_kind, *(json.dumps(_key(arg)) for arg in args[:_by]))
                learned[(stack[-1]["source"], stack[-1]["root"], *fact)] += 1
            return _method(self, *args, **kw)

        monkeypatch.setattr(LiveRootSource, name, learning)
    return acquired, learned, resolutions


@pytest.mark.parametrize("name", list(_CASES))
def test_a_root_acquires_each_fact_at_most_once_and_plans_once_more_than_it_acquires(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each source resolving a root acquires and learns each fact at most once for it, a fact
    being its kind with the version and options it is of (`_fact`), and a resolution that ends
    in a plan made exactly one plan more than the facts it acquired, so resolution ends
    whatever the records hold. Slow: a fresh rig per case."""
    request = _CASES[name](monkeypatch)
    acquired, learned, resolutions = _acquiring(monkeypatch)

    request()

    assert resolutions
    assert all(count == 1 for count in acquired.values()), acquired
    assert all(count == 1 for count in learned.values()), learned
    assert all(r["plans"] <= 1 + r["acquired"] for r in resolutions), resolutions
    ended = [r for r in resolutions if r["ended_in_plan"]]
    assert all(r["plans"] == 1 + r["acquired"] for r in ended), ended
    assert {fact[2] for fact in acquired} >= _ACQUIRES.get(name, set())
    assert {fact[2] for fact in learned} >= _LEARNS.get(name, set())


def test_a_root_whose_plans_never_stop_waiting_refuses_after_the_most_plans(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A root whose every plan waits on a fact, each acquired, is planned `_MOST_PLANS` times
    and then fails, where an unbounded loop would never return."""
    plans: list[object] = []

    def waiting(self: Any, root: Any, **_: Any) -> Needs:
        plans.append(root)
        return Needs(kind="stat_vars")

    monkeypatch.setattr(LiveRootSource, "_planned", waiting)
    monkeypatch.setattr(LiveRootSource, "_acquire", lambda self, needs, **_: None)
    source = LiveRootSource(deps=object(), recipes=object())  # ty: ignore[invalid-argument-type]

    with pytest.raises(RuntimeError, match="still waits"):
        source.resolve(
            DatasetRoot(spec_id="spec_" + "a" * 32, content_version="cv_" + "b" * 32),
            latest=False,
            trace_id=None,
        )
    assert len(plans) == analysis_roots._MOST_PLANS
