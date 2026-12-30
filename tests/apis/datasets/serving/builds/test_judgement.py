"""What each caller of `staleness.judge` does with a stored version: route 8, a calculation that
follows its dataset, and the daily refresh. One row per state of the version, one table per caller.
"""

import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any, cast

import pytest

from dfo_analysis_engine.kernel.memberships import SHARED_AMOUNTS_RULES
from dfo_apis.datasets.execution import v2_jobs
from dfo_apis.datasets.serving.builds import admission, staleness
from dfo_apis.datasets.serving.builds.refusals import Refusal
from dfo_apis.datasets.serving.operations.amounts_check import AmountsCheck
from dfo_apis.maintenance import upkeep
from dfo_apis.stores.database import dataset_blocks, v2_versions
from dfo_apis.stores.database.errors import PoolTimeoutError
from dfo_apis.stores.database.stored_facts import BUILD_RULES, BuildFacts, CheckFacts
from dfo_apis.stores.database.v2_versions import Dataset, Head, Version, VersionSource, Withdrawal
from dfo_apis.v2 import builds
from dfo_apis.v2.problems import ProblemError
from tests.apis.v2.support import facts_of

_READ = datetime(2026, 12, 1, tzinfo=UTC)
_NOW = _READ + timedelta(hours=1)
_DATASET, _INPUT = "spec_" + "a" * 32, "spec_" + "b" * 32
_LATEST, _OF_INPUT, _TAKEN_DOWN = ("cv_" + digit * 32 for digit in "abc")
_UNDER = "cv_" + "d" * 32
_SOURCES = (VersionSource(source="dfo/crs", revision="crs-1", known_by="release"),)
_REFUSAL = Refusal(
    problem={"code": "derive_step_invalid", "cause": "stock_added_over_years"},
    inputs={"aid": _OF_INPUT},
    activation=1,
    read_at=_READ,
)


def _dataset(dataset_id: str, version_id: str) -> Dataset:
    return Dataset(
        dataset_id=dataset_id,
        identity_version="2",
        latest_version=version_id,
        head_release_read_at=_READ,
        head_read_at=_READ,
        checked_at=_READ,
        last_used_at=_READ,
        stale_at=None,
        created_at=_READ,
        head_sources_read_at=_READ,
        head_activation=1,
        head_activation_read_at=_READ,
        head_scope_unsettled_read_at=None,
        head_kept_at=None,
    )


def _version(dataset_id: str, version_id: str, *, facts: dict[str, Any], **fields: Any) -> Version:
    return Version(
        version_id=version_id,
        dataset_id=dataset_id,
        built_at=_READ,
        read_at=_READ,
        release=None,
        release_read_at=_READ,
        facts=facts,
        files={},
        **fields,
    )


def _stored(kind: str) -> tuple[Dataset, Version]:
    """A dataset and its latest version, a calculation, that is stale as `kind` says. One that is
    `short-of-places` is so by its input."""
    dataset = _dataset(_DATASET, _LATEST)
    rules, checked = BUILD_RULES, SHARED_AMOUNTS_RULES
    read: dict[str, str] = {}
    match kind:
        case "marked":
            dataset = replace(dataset, stale_at=_READ)
        case "earlier-rules":
            rules -= 1
        case "to-check":
            checked -= 1
        case "input-restated":
            read = {_OF_INPUT: "the digest of other cautions"}
        case "refused" | "refused-to-check":
            dataset = replace(dataset, stale_at=_READ, head_refused=_REFUSAL.document)
            checked -= kind == "refused-to-check"
    build = BuildFacts(check=CheckFacts(rules=checked), input_cautions=read)
    facts = facts_of(rules=rules, build=build)
    return dataset, _version(_DATASET, _LATEST, facts=facts, inputs={"aid": _OF_INPUT})


_KINDS = (
    "fresh",
    "marked",
    "earlier-rules",
    "short-of-places",
    "to-check",
    "refused",
    "refused-to-check",
    "input-restated",
)
_STATES: dict[str, dict[str, tuple[str, ...]]] = {
    # By the state of the version, what the caller does for each of `_KINDS`.
    "readable": {
        "route": (
            "serves",
            "builds",
            "builds",
            "serves, queues latest",
            "serves, queues check",
            "refused",
            "refused, queues check",
            "serves, queues check",
        ),
        "worker": ("reads", "builds", "builds", "builds", "checks", "refused", "refused", "checks"),
        "upkeep": ("-", "latest", "latest", "latest", "check", "-", "check", "check"),
    },
    "kept": {
        "route": ("serves",) * 8,
        "worker": ("reads", "reads", "reads", "reads", "checks", "reads", "checks", "checks"),
        "upkeep": ("-",) * 8,
    },
    "blocked": {
        "route": ("serves", "gone", "gone", "serves", "serves", "gone", "gone", "serves"),
        "worker": ("reads", "gone", "gone", "reads", "checks", "gone", "gone", "checks"),
        "upkeep": ("-",) * 8,
    },
    "withdrawn": {
        "route": ("builds",) * 5 + ("refused",) * 2 + ("builds",),
        "worker": ("builds",) * 5 + ("refused",) * 2 + ("builds",),
        "upkeep": ("-", *("latest",) * 4, "-", "-", "latest"),
    },
    "withdrawn, kept": {
        "route": ("gone",) * 8,
        "worker": ("gone",) * 8,
        "upkeep": ("-",) * 8,
    },
    "expired": {
        "route": ("builds",) * 5 + ("refused",) * 2 + ("builds",),
        "worker": ("builds",) * 5 + ("refused",) * 2 + ("builds",),
        "upkeep": ("-", *("latest",) * 4, "-", "-", "latest"),
    },
    "blocked, withdrawn": {
        "route": ("gone",) * 8,
        "worker": ("gone",) * 8,
        "upkeep": ("-",) * 8,
    },
    "blocked, expired": {
        "route": ("gone",) * 8,
        "worker": ("gone",) * 8,
        "upkeep": ("-",) * 8,
    },
}


class _Store:
    """A store whose transactions read the rows that `monkeypatch` gives, and add how each ended to
    `log`."""

    def __init__(self, log: list[str] | None = None) -> None:
        self.log = [] if log is None else log

    def transaction(self, **_: Any) -> Any:
        return self

    def __enter__(self) -> object:
        return None

    def __exit__(self, failed: object, *_: object) -> None:
        self.log.append("commit" if failed is None else "rollback")


@pytest.mark.parametrize("state", _STATES)
@pytest.mark.parametrize("kind", _KINDS)
def test_each_caller_acts_on_the_one_judgement_of_a_stored_version(monkeypatch, kind, state):
    dataset, version = _stored(kind)
    of_input = _dataset(_INPUT, _OF_INPUT)
    if kind == "short-of-places":
        of_input = replace(of_input, head_scope_unsettled_read_at=_READ)
    if "kept" in state:
        dataset = replace(dataset, head_kept_at=_NOW - timedelta(minutes=1))
    if "expired" in state:
        version = replace(version, expires_at=_READ)
    withdrawal = (
        Withdrawal(_LATEST, "admin", "wrong", _READ, None) if "withdrawn" in state else None
    )
    block = SimpleNamespace(version_id=_TAKEN_DOWN) if "blocked" in state else None
    heads = {each.dataset_id: Head(each, _SOURCES) for each in (dataset, of_input)}
    versions = {_LATEST: version, _OF_INPUT: _version(_INPUT, _OF_INPUT, facts=facts_of())}
    definition = SimpleNamespace(identity_bytes=json.dumps({"inputs": {"aid": _INPUT}}))
    reads: list[str] = []

    def read(rows: dict[str, Any]) -> Any:
        return lambda _tx, key: reads.append(key) or rows[key]

    monkeypatch.setattr(v2_versions, "get_head", read(heads))
    monkeypatch.setattr(v2_versions, "get_version", read(versions))
    monkeypatch.setattr(v2_versions, "get_withdrawal", lambda _tx, _id: withdrawal)
    monkeypatch.setattr(v2_versions, "database_now", lambda _tx: _NOW)
    log: list[str] = []
    monkeypatch.setattr(v2_versions, "touch_dataset", lambda *_, **__: log.append("used"))
    monkeypatch.setattr(v2_versions, "newest_activation", lambda _tx: 1)
    monkeypatch.setattr(admission, "build_block", lambda *_, **__: block)
    monkeypatch.setattr(dataset_blocks, "refusing_block", lambda *_, **__: block)
    monkeypatch.setattr(staleness, "resolved_datasets", lambda _tx, followed: followed)
    monkeypatch.setattr(
        staleness,
        "read_stored_definitions",
        lambda _tx, ids: (None, {each: reads.append("definition") or definition for each in ids}),
    )
    release = SimpleNamespace(activation=1, source_revision=lambda _source: "crs-1")
    monkeypatch.setattr(v2_jobs, "current_release", lambda: release)
    monkeypatch.setattr(builds, "_standing", lambda *_: object())
    monkeypatch.setattr(
        builds, "serving_release", lambda _runtime: staleness.ServingRelease.of(cast(Any, release))
    )
    queued: list[str] = []
    monkeypatch.setattr(builds, "_queue_repair", lambda *_, mode, **__: queued.append(_NAMES[mode]))
    monkeypatch.setattr(upkeep, "emit", lambda *_, **__: None)
    runtime = cast(Any, SimpleNamespace(store=_Store(log), request_scope=_Store))

    def answered() -> str:
        try:
            served = builds._stored_state(runtime, dataset_id=_DATASET, rebuild=None)
        except ProblemError as problem:
            return _REFUSED[problem.code]
        return "builds" if served is None else "serves"

    route = answered() + "".join(f", queues {mode}" for mode in queued)
    # One transaction, whose record of the use commits also where the request is refused.
    assert log == ["used", "commit"]
    # The dataset and the version it follows, their versions and the one definition.
    assert sorted(reads) == sorted({*reads})
    _, mode, failed = v2_jobs._latest_to_read(_DATASET, store=cast(Any, _Store()))
    due = upkeep.stale_live_datasets(cast(Any, _Store()), lambda _tx: [_DATASET])

    at = _KINDS.index(kind)
    assert {
        "route": route,
        "worker": _REFUSED[str(failed.problem["code"])]
        if failed
        else {None: "reads", "latest": "builds"}.get(mode, "checks"),
        "upkeep": _NAMES[due[0][1]] if due else "-",
    } == {caller: does[at] for caller, does in _STATES[state].items()}


@pytest.mark.parametrize(
    ("kind", "due"),
    [
        ("fresh", False),
        ("input-restated", True),
        ("left-open", True),
        ("left-open-by-its-build", True),
        ("under-restated", True),
    ],
)
def test_a_version_that_is_not_the_latest_is_stated_again_by_the_same_rule(monkeypatch, kind, due):
    """As an input that a calculation is fixed to, and as one that a card, a share or a citation
    keeps. The input of one `under-restated` is a calculation that is due itself."""
    dataset, version = _stored(kind)
    if kind.startswith("left-open"):
        at = _READ if kind == "left-open" else None
        failed = AmountsCheck(rules=SHARED_AMOUNTS_RULES, tries=1, tried_at=at)
        build = BuildFacts(check=failed.stated, input_cautions={})
        version = replace(version, facts=facts_of(build=build))
    dataset = replace(dataset, latest_version=_TAKEN_DOWN)
    rows = {_LATEST: version, _OF_INPUT: _version(_INPUT, _OF_INPUT, facts=facts_of())}
    if kind == "under-restated":
        read = {_UNDER: "the digest of other cautions"}
        build = BuildFacts(check=CheckFacts(rules=SHARED_AMOUNTS_RULES), input_cautions=read)
        rows |= {
            _OF_INPUT: _version(
                _INPUT, _OF_INPUT, facts=facts_of(build=build), inputs={"aid": _UNDER}
            ),
            _UNDER: _version("spec_" + "c" * 32, _UNDER, facts=facts_of()),
        }
    reads: list[str] = []

    def heads(_tx: object, ids: Any) -> dict[str, Head]:
        reads.append("heads")
        return {each: Head(dataset, _SOURCES) for each in ids}

    def versions(_tx: object, ids: Any) -> dict[str, Version]:
        reads.append("versions")
        return {each: rows[each] for each in ids}

    monkeypatch.setattr(v2_versions, "get_head", lambda _tx, _id: Head(dataset, _SOURCES))
    monkeypatch.setattr(v2_versions, "get_heads", heads)
    monkeypatch.setattr(v2_versions, "get_statements", versions)
    monkeypatch.setattr(v2_versions, "database_now", lambda _tx: _NOW)
    monkeypatch.setattr(v2_versions, "kept_calculations", lambda _tx: [_LATEST])
    monkeypatch.setattr(upkeep, "refused_among", lambda _tx, _ids: set())

    kept = upkeep.pinned_checks_due(cast(Any, _Store()))

    assert kept == ([(_DATASET, f"rebuild:{_LATEST}")] if due else [])
    # The batch, each level of inputs and the datasets, each in one read.
    assert sorted(reads) == ["heads", *["versions"] * len(rows)]
    reads.clear()
    # The light rows again, a level of the inputs of the calculation at a time.
    fixed_to = v2_jobs._checks_due([_LATEST, _OF_INPUT], store=cast(Any, _Store()))
    assert (_LATEST in fixed_to) is due
    assert reads == ["versions"] * (2 if kind == "under-restated" else 1)


@pytest.mark.parametrize("free", [0, 1])
def test_a_full_pool_is_a_retryable_503_in_either_transaction_of_the_stored_state(
    monkeypatch, free
):
    class _FullStore(_Store):
        def transaction(self, **_: Any) -> Any:
            if len(self.log) == free:
                raise PoolTimeoutError("no free connection")
            return self

    monkeypatch.setattr(builds, "serving_release", lambda _runtime: None)
    monkeypatch.setattr(builds, "_standing", lambda *_: None)
    monkeypatch.setattr(builds, "_promoted", lambda *_: None)
    runtime = cast(Any, SimpleNamespace(store=_FullStore(), request_scope=_Store))

    with pytest.raises(ProblemError) as raised:
        builds._stored_state(runtime, dataset_id=_DATASET, rebuild=None)

    assert (raised.value.code, raised.value.retry_after is None) == ("service_unavailable", False)


_REFUSED = {"version_withdrawn": "gone", "derive_step_invalid": "refused"}
_NAMES = {"latest": "latest", f"rebuild:{_LATEST}": "check"}
