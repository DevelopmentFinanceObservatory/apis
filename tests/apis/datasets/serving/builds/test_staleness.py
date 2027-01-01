"""`staleness`: whether a dataset's head is stale, and why, and whether a build of it is due. What
each caller does about it is in `test_judgement`."""

import contextlib
import json
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any, cast

import pytest

from dfo_analysis_engine.kernel.memberships import SHARED_AMOUNTS_RULES
from dfo_apis.datasets.frames.left_out import member_covers
from dfo_apis.datasets.serving.builds import publication, staleness
from dfo_apis.datasets.serving.builds.refusals import Refusal
from dfo_apis.datasets.serving.builds.staleness import (
    ServingRelease,
    StaleReason,
    VersionReads,
    dataset_stale_reason,
    dataset_stale_reasons,
    holds_under,
    judge,
    judged_under,
    lacks_only_newer_data,
    restating_reason,
    rows_of_release,
    stale_reason,
)
from dfo_apis.datasets.serving.operations.amounts_check import (
    AmountsCheck,
    cautions_read,
    record_unmade_check,
)
from dfo_apis.datasets.versions.manifests import excluded_series
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.store import Transaction
from dfo_apis.stores.database.stored_facts import (
    BUILD_RULES,
    CALCULATION_RULES,
    LABELS_UNREAD,
    BuildFacts,
    CheckFacts,
    FindingFacts,
    FindingKind,
    LeftOutFacts,
    Statement,
    TriedFacts,
    cautions_digest,
)
from dfo_apis.stores.database.v2_versions import Dataset, Head, Version, VersionSource
from tests.apis.datasets.analysis.builds.test_leave_out import _ONE_BODY, _TWO_BODIES
from tests.apis.v2.support import facts_of

_READ = datetime(2026, 12, 1, tzinfo=UTC)
_RELEASE = _READ - timedelta(hours=1)
_ACTIVATION = 1_000
_DFO = VersionSource(source="dfo/crs", revision="crs-1", known_by="release")
_DAC1 = VersionSource(source="dfo/dac1", revision="dac1-1", known_by="release")
_DATED = VersionSource(source="dc/wdi", revision="2026-11-30", known_by="refresh_date")
_AGED = VersionSource(source="un/sdg", revision="", known_by="age")
_SAME = {"dfo/crs": "crs-1", "dfo/dac1": "dac1-1"}
_CRS_MOVED = {**_SAME, "dfo/crs": "crs-2"}
_DAC1_MOVED = {**_SAME, "dfo/dac1": "dac1-2"}


def _dataset(
    *,
    stale_at: datetime | None = None,
    observed: bool = True,
    activation_read_at: datetime | None = _READ,
    unsettled_read_at: datetime | None = None,
    kept_at: datetime | None = None,
) -> Dataset:
    return Dataset(
        dataset_id="spec_" + "a" * 32,
        identity_version="2",
        latest_version="cv_" + "b" * 32,
        head_release_read_at=_RELEASE if observed else None,
        head_read_at=_READ if observed else None,
        checked_at=_READ,
        last_used_at=_READ,
        stale_at=stale_at,
        created_at=_READ,
        head_sources_read_at=_READ if observed else None,
        head_activation=_ACTIVATION if observed and activation_read_at is not None else None,
        head_activation_read_at=activation_read_at if observed else None,
        head_scope_unsettled_read_at=unsettled_read_at,
        head_kept_at=kept_at,
    )


_FRESH = _dataset()
_MARKED = _dataset(stale_at=_READ)
_UNOBSERVED = _dataset(observed=False)
# A writer without the activation columns moved the head after the observation that recorded one.
_UNPAIRED = _dataset(activation_read_at=_READ - timedelta(minutes=1))
_NO_ACTIVATION = _dataset(activation_read_at=None)
_SHORT = _dataset(unsettled_read_at=_READ)
# A writer without the scope column moved the head after the observation that recorded one.
_SHORT_BEFORE = _dataset(unsettled_read_at=_READ - timedelta(minutes=1))
_KEPT_AT = _READ + timedelta(days=9)
_RETRY = timedelta(minutes=15)
_SECOND = timedelta(seconds=1)
_DFO_WINDOW = StaleReason.DFO_WINDOW
_BASE_WINDOW = StaleReason.BASE_WINDOW
_ON_RELEASE = StaleReason.RELEASE
_HOUR = timedelta(hours=1)
_DAY = timedelta(days=1)


def _serving(
    revisions: dict[str, str] | None, *, activation: int | None = _ACTIVATION + 1
) -> ServingRelease | None:
    """The serving release giving each source its revision in `revisions`, activated after the
    head's release unless `activation` says otherwise."""
    return None if revisions is None else ServingRelease(activation, revisions.__getitem__)


@pytest.fixture(autouse=True)
def _nothing_is_taken_down_or_declared(monkeypatch):
    monkeypatch.setattr(v2_versions, "get_withdrawal", lambda _tx, _version_id: None)
    monkeypatch.setattr(v2_versions, "get_versions", lambda _tx, _version_ids: {})
    monkeypatch.setattr(staleness, "build_refusal", lambda _tx, _dataset_id, **_: None)


@pytest.mark.parametrize(
    ("dataset", "sources", "serving", "after", "reason"),
    [
        pytest.param(_FRESH, (_DFO,), _serving(_SAME), 6 * _DAY, None, id="dfo-within-7-days"),
        pytest.param(_FRESH, (_DFO,), _serving(_SAME), 7 * _DAY, _DFO_WINDOW, id="dfo-at-7-days"),
        pytest.param(
            _FRESH, (_DFO,), _serving(_CRS_MOVED), _HOUR, _ON_RELEASE, id="dfo-own-revision"
        ),
        pytest.param(
            _FRESH, (_DFO,), _serving(_DAC1_MOVED), _HOUR, None, id="dfo-another-revision"
        ),
        pytest.param(
            _FRESH,
            (_DFO,),
            _serving(_CRS_MOVED, activation=_ACTIVATION - 1),
            _HOUR,
            None,
            id="dfo-earlier-activation",
        ),
        pytest.param(
            _FRESH,
            (_DFO,),
            _serving(_CRS_MOVED, activation=_ACTIVATION),
            _HOUR,
            None,
            id="dfo-same-activation",
        ),
        pytest.param(
            _FRESH,
            (_DFO,),
            _serving(_CRS_MOVED, activation=None),
            _HOUR,
            None,
            id="dfo-serving-no-activation",
        ),
        pytest.param(
            _FRESH, (_DFO, _DAC1), _serving(_DAC1_MOVED), _HOUR, _ON_RELEASE, id="dfo-one-of-two"
        ),
        pytest.param(_FRESH, (_DFO,), None, _HOUR, None, id="dfo-no-serving-release"),
        pytest.param(
            _FRESH, (_DATED,), _serving(_CRS_MOVED), 23 * _HOUR, None, id="dated-within-a-day"
        ),
        pytest.param(_FRESH, (_DATED,), _serving(_SAME), 8 * _DAY, _BASE_WINDOW, id="dated-8-days"),
        pytest.param(_FRESH, (_AGED,), _serving(_SAME), _DAY, _BASE_WINDOW, id="aged-at-a-day"),
        pytest.param(
            _FRESH, (_DFO, _DATED), _serving(_SAME), 2 * _DAY, _BASE_WINDOW, id="mixed-window"
        ),
        pytest.param(
            _FRESH, (_DFO, _DATED), _serving(_CRS_MOVED), _HOUR, _ON_RELEASE, id="mixed-release"
        ),
        pytest.param(
            _FRESH, (), _serving(_CRS_MOVED), 23 * _HOUR, None, id="no-source-within-a-day"
        ),
        pytest.param(
            _FRESH, (), _serving(_SAME), 2 * _DAY, _BASE_WINDOW, id="no-source-after-a-day"
        ),
        pytest.param(_MARKED, (_DFO,), _serving(_SAME), _HOUR, StaleReason.MARKED, id="marked"),
        pytest.param(
            _MARKED, (_DFO,), _serving(_CRS_MOVED), 8 * _DAY, StaleReason.MARKED, id="marked-first"
        ),
        pytest.param(
            _UNOBSERVED, None, _serving(_SAME), _HOUR, StaleReason.UNOBSERVED, id="unobserved"
        ),
        pytest.param(
            _FRESH, None, _serving(_SAME), _HOUR, StaleReason.UNOBSERVED, id="sources-unrecorded"
        ),
        pytest.param(
            _UNPAIRED, (_DFO,), _serving(_SAME), _HOUR, StaleReason.UNOBSERVED, id="unpaired"
        ),
        pytest.param(
            _NO_ACTIVATION,
            (_DFO,),
            _serving(_SAME),
            _HOUR,
            StaleReason.UNOBSERVED,
            id="no-activation",
        ),
        pytest.param(_SHORT, (_DFO,), None, _RETRY - _SECOND, None, id="short-scope-within-retry"),
        pytest.param(
            _SHORT, (_DFO,), None, _RETRY, StaleReason.SCOPE_UNSETTLED, id="short-scope-at-retry"
        ),
        pytest.param(_SHORT, (_DFO,), None, 7 * _DAY, _DFO_WINDOW, id="short-scope-window-first"),
        pytest.param(_SHORT_BEFORE, (_DFO,), None, _DAY, None, id="short-scope-of-another-head"),
    ],
)
def test_stale_reason(dataset, sources, serving, after, reason):
    assert stale_reason(dataset, sources, serving=serving, now=_READ + after) is reason


@pytest.mark.parametrize(
    ("dataset", "stale"),
    [
        pytest.param(_dataset(stale_at=_READ, kept_at=_KEPT_AT), StaleReason.MARKED, id="marked"),
        pytest.param(_dataset(kept_at=_KEPT_AT), _DFO_WINDOW, id="window"),
    ],
)
def test_a_kept_head_stays_stale_while_its_next_build_waits(monkeypatch, dataset, stale):
    monkeypatch.setattr(v2_versions, "get_version", lambda _tx, _version_id: None)
    tx = cast(Transaction, None)
    head = Head(dataset=dataset, sources=(_DFO,))

    def reasons(after: timedelta) -> tuple[StaleReason | None, StaleReason | None]:
        now = _KEPT_AT + after
        return (
            dataset_stale_reason(tx, head, serving=None, now=now),
            judge(tx, head, serving=None, now=now).reason,
        )

    assert reasons(_RETRY - _SECOND) == (stale, None)
    assert reasons(_RETRY) == (stale, stale)


def _version(version_id: str, *, trace: dict | None = None, inputs: dict | None = None) -> Version:
    return Version(
        version_id=version_id,
        dataset_id="spec_" + "a" * 32,
        built_at=_READ,
        read_at=_READ,
        release=None,
        release_read_at=_READ,
        facts=facts_of(),
        files={},
        inputs=inputs or {},
        manifest=None if trace is None else {"trace": trace},
    )


@pytest.mark.parametrize("derived", [False, True], ids=["read", "derived"])
def test_a_head_with_rows_of_an_excluded_series_is_due_a_build_at_once(monkeypatch, derived):
    """Neither its window nor a build that kept it a minute ago holds back the next one."""
    monkeypatch.setattr(
        excluded_series, "base_series_exclusions", lambda: {"Series": frozenset({"dc/base/Source"})}
    )
    dataset = _dataset(kept_at=_READ)
    trace = {
        "resolved_stat_vars": [{"ref": "Series", "observation_count": 1}],
        "facets": [{"axis": "provenance", "ref": "dc/base/Source"}],
    }
    latest = dataset.latest_version
    assert latest is not None
    versions = {latest: _version(latest, trace=trace)}
    if derived:
        versions = {
            latest: _version(latest, inputs={"a": "cv_input"}),
            "cv_input": _version("cv_input", trace=trace),
        }
    monkeypatch.setattr(v2_versions, "get_version", lambda _tx, version_id: versions[version_id])
    monkeypatch.setattr(VersionReads, "followed", lambda _reads, _dataset_id: {"a": "spec_in"})
    tx = cast(Transaction, None)
    head = Head(dataset=dataset, sources=(_DFO,))
    now = _READ + _SECOND

    assert dataset_stale_reason(tx, head, serving=None, now=now) is StaleReason.EXCLUDED_SERIES
    assert judge(tx, head, serving=None, now=now).reason is StaleReason.EXCLUDED_SERIES
    assert staleness.serves_excluded_head(tx, dataset)


_RULES = facts_of(build=BuildFacts(check=CheckFacts(rules=SHARED_AMOUNTS_RULES)))


def _open(tries: int) -> dict[str, Any]:
    return facts_of(build=BuildFacts(check=CheckFacts(rules=SHARED_AMOUNTS_RULES, tries=tries)))


def _tried(tries: int) -> dict[str, Any]:
    """A check under earlier rules, with tries under today's of which the last failed at `_RETRY`."""
    before = AmountsCheck(rules=SHARED_AMOUNTS_RULES - 1, tries=tries, tried_at=_READ + _RETRY)
    return facts_of(build=BuildFacts(check=before.stated))


@pytest.mark.parametrize(
    ("facts", "kept", "after", "stale", "due"),
    [
        (_tried(1), None, 2 * _RETRY - _SECOND, None, None),
        (_tried(1), None, 2 * _RETRY, StaleReason.AMOUNTS_RULES, StaleReason.AMOUNTS_RULES),
        (_open(1), None, _RETRY - _SECOND, None, None),
        (_open(1), None, _RETRY, StaleReason.AMOUNTS_OPEN, StaleReason.AMOUNTS_OPEN),
        (_open(2), None, _RETRY, StaleReason.AMOUNTS_OPEN, StaleReason.AMOUNTS_OPEN),
        (_open(1), _READ + _RETRY, _RETRY + _SECOND, None, None),
        (_open(3), None, _DAY - _SECOND, None, None),
        (_open(3), None, _DAY, StaleReason.AMOUNTS_OPEN, StaleReason.AMOUNTS_OPEN),
        (_open(3), _READ + _DAY, _DAY + _RETRY, None, None),
        (_RULES, None, _DAY, None, None),
        (facts_of(), None, _SECOND, StaleReason.AMOUNTS_RULES, StaleReason.AMOUNTS_RULES),
        (
            facts_of(build=BuildFacts(check=CheckFacts(rules=SHARED_AMOUNTS_RULES - 1, tries=1))),
            None,
            _SECOND,
            StaleReason.AMOUNTS_RULES,
            StaleReason.AMOUNTS_RULES,
        ),
    ],
    ids=[
        "tried-under-todays",
        "tried-under-todays-a-while-ago",
        "within-retry",
        "at-retry",
        "second-try",
        "tried-a-second-ago",
        "tried-enough",
        "tried-enough-a-day-ago",
        "tried-again-lately",
        "settled",
        "no-rules",
        "earlier-rules",
    ],
)
def test_a_calculation_is_due_a_build_by_how_its_amounts_were_checked(
    monkeypatch, facts, kept, after, stale, due
):
    dataset = _dataset(kept_at=kept)
    latest = dataset.latest_version
    assert latest is not None
    version = replace(_version(latest, inputs={"a": "cv_input"}), facts=facts)
    versions = {latest: version, "cv_input": _version("cv_input")}
    monkeypatch.setattr(v2_versions, "get_version", lambda _tx, version_id: versions[version_id])
    monkeypatch.setattr(VersionReads, "followed", lambda _reads, _dataset_id: {})
    monkeypatch.setattr(staleness, "read_stored_definitions", lambda _tx, _ids: (None, {}))
    tx, head, now = cast(Any, None), Head(dataset=dataset, sources=()), _READ + after

    assert dataset_stale_reason(tx, head, serving=None, now=now) is stale
    assert judge(tx, head, serving=None, now=now).reason is due


@pytest.mark.parametrize(
    ("facts", "of_input", "moved", "reason", "mode"),
    [
        (_RULES, facts_of(), False, StaleReason.AMOUNTS_RULES, "rebuild:"),
        (_RULES, _open(1), False, StaleReason.AMOUNTS_OPEN, "rebuild:"),
        (facts_of(), _RULES, False, StaleReason.AMOUNTS_RULES, "rebuild:"),
        (facts_of(), _RULES, True, StaleReason.INPUT, "latest"),
    ],
    ids=["input-of-earlier-rules", "input-left-open", "its-own-rules", "its-own-and-input-moved"],
)
def test_a_check_due_of_a_calculation_or_its_input_rebuilds_a_version_with_current_inputs(
    monkeypatch, facts, of_input, moved, reason, mode
):
    dataset = _dataset()
    latest = dataset.latest_version
    assert latest is not None
    input_dataset = replace(dataset, dataset_id="spec_in", latest_version="cv_input")
    versions = {
        latest: replace(_version(latest, inputs={"a": "cv_input"}), facts=facts),
        "cv_input": replace(
            _version("cv_input", inputs={"b": "cv_base"}), dataset_id="spec_in", facts=of_input
        ),
        "cv_base": _version("cv_base"),
        "cv_newer": replace(_version("cv_newer"), facts=_RULES),
    }
    if moved:
        input_dataset = replace(input_dataset, latest_version="cv_newer")
    monkeypatch.setattr(v2_versions, "get_version", lambda _tx, version_id: versions[version_id])
    monkeypatch.setattr(
        v2_versions, "get_head", lambda _tx, _id: Head(dataset=input_dataset, sources=(_DFO,))
    )
    monkeypatch.setattr(
        VersionReads,
        "followed",
        lambda _reads, dataset_id: {} if dataset_id == "spec_in" else {"a": "spec_in"},
    )
    monkeypatch.setattr(staleness, "read_stored_definitions", lambda _tx, _ids: (None, {}))
    head = Head(dataset=dataset, sources=())

    found = judge(cast(Any, None), head, serving=None, now=_READ + _RETRY)

    assert found.reason is reason
    assert found.due is not None and found.due.startswith(mode)


@pytest.mark.parametrize(
    ("rules", "stale_at", "sources", "reason"),
    [
        # A base dataset is not built again for a change of the rules of calculations alone.
        (BUILD_RULES, None, (_DFO,), None),
        (BUILD_RULES + 1, None, (_DFO,), None),
        (BUILD_RULES - 1, None, (_DFO,), StaleReason.RULES),
        (BUILD_RULES - 1, _READ, (_DFO,), StaleReason.MARKED),
        (BUILD_RULES - 1, None, None, StaleReason.UNOBSERVED),
    ],
    ids=["todays", "of-a-later-image", "earlier", "earlier-and-marked", "earlier-and-unobserved"],
)
def test_a_version_of_earlier_build_rules_is_stale(monkeypatch, rules, stale_at, sources, reason):
    dataset = _dataset(stale_at=stale_at)
    latest = dataset.latest_version
    assert latest is not None
    version = replace(_version(latest), facts=facts_of(rules=rules))
    monkeypatch.setattr(v2_versions, "get_version", lambda _tx, _version_id: version)
    head = Head(dataset=dataset, sources=sources)

    found = dataset_stale_reason(cast(Any, None), head, serving=None, now=_READ + _SECOND)

    assert found is reason


def _defined(steps: list[dict[str, Any]]) -> tuple[None, dict[str, Any]]:
    """What the registry answers for the one derived dataset of `_calculated`, of `steps`."""
    stored = SimpleNamespace(identity_bytes=json.dumps({"inputs": {}, "steps": steps}).encode())
    return None, {"spec_" + "a" * 32: stored}


def _calculated(monkeypatch, facts: dict[str, Any], steps: list[dict[str, Any]]) -> Head:
    """The head of a calculation of `steps` over one base version."""
    dataset = _dataset()
    latest = dataset.latest_version
    assert latest is not None
    base = {
        "facets": [{"axis": "provenance", "ref": "dataset/InternationalAidTransparencyInitiative"}]
    }
    versions = {
        latest: replace(_version(latest, inputs={"a": "cv_base"}), facts=facts),
        "cv_base": _version("cv_base", trace=base),
    }
    monkeypatch.setattr(v2_versions, "get_version", lambda _tx, version_id: versions[version_id])
    monkeypatch.setattr(
        v2_versions, "get_versions", lambda _tx, ids: {each: versions[each] for each in ids}
    )
    monkeypatch.setattr(staleness, "read_stored_definitions", lambda _tx, _ids: _defined(steps))
    return Head(dataset=dataset, sources=())


@pytest.mark.parametrize(
    ("stated", "input_name", "reason"),
    [
        ({}, "total", StaleReason.RULES),
        ({"one_year_members": []}, "total", None),
        ({"one_year_members": None}, "total", None),
        ({}, "a", None),
    ],
    ids=["says-nothing", "none", "not-known", "a-change-over-no-sum"],
)
def test_a_change_over_a_sum_that_says_nothing_of_its_members_is_due_a_build(
    monkeypatch, stated, input_name, reason
):
    total = {"as": "total", "op": "aggregate", "input": "a", "operation": "sum", "by": ["period"]}
    change = {"as": "change", "op": "growth", "input": input_name}
    facts = facts_of(build=BuildFacts(check=CheckFacts(rules=SHARED_AMOUNTS_RULES)), **stated)
    head = _calculated(monkeypatch, facts, [total, change])

    found = dataset_stale_reason(cast(Any, None), head, serving=None, now=_READ + _SECOND)

    assert found is reason


@pytest.mark.parametrize(
    ("index", "activation", "reason"),
    [
        (_TWO_BODIES, _ACTIVATION + 1, None),
        (_ONE_BODY, _ACTIVATION + 1, StaleReason.RULES),
        (_ONE_BODY, _ACTIVATION - 1, None),
    ],
    ids=["covers-the-same", "covers-another-body", "an-earlier-release"],
)
def test_a_sum_whose_left_out_name_covers_something_else_is_due_a_build(
    monkeypatch, index, activation, reason
):
    left_out = LeftOutFacts(
        versions=("cv_base",),
        column="financingProvider",
        member="country/GBR",
        refs=("UKOfficeA", "UKOfficeB"),
    )
    build = BuildFacts(check=CheckFacts(rules=SHARED_AMOUNTS_RULES), left_out=(left_out,))
    head = _calculated(monkeypatch, facts_of(build=build), [])
    serving = ServingRelease(activation, _SAME.__getitem__, codes=lambda: index)

    found = dataset_stale_reason(cast(Any, None), head, serving=serving, now=_READ + _SECOND)

    assert found is reason


def test_a_list_without_a_group_is_judged_with_the_groups_own_total(monkeypatch):
    group = "groups/OECD.DAC"
    covered = member_covers(_TWO_BODIES, "financingProvider", group, datasets=None)
    own_total = covered.held_by
    assert covered.group and own_total.isdisjoint(covered.refs)
    recorded = LeftOutFacts(
        versions=("cv_base",),
        column="financingProvider",
        member=group,
        refs=tuple(sorted((covered.refs | own_total) - {group})),
        group=True,
        listed=True,
    )
    serving = ServingRelease(_ACTIVATION + 1, _SAME.__getitem__, codes=lambda: _TWO_BODIES)

    def reason(left_out: LeftOutFacts) -> StaleReason | None:
        build = BuildFacts(check=CheckFacts(rules=SHARED_AMOUNTS_RULES), left_out=(left_out,))
        head = _calculated(monkeypatch, facts_of(build=build), [])
        return dataset_stale_reason(cast(Any, None), head, serving=serving, now=_READ + _SECOND)

    assert reason(recorded) is None
    earlier = recorded.model_copy(update={"refs": tuple(sorted(covered.refs - {group}))})
    assert reason(earlier) is StaleReason.RULES


@pytest.mark.parametrize(
    ("of_input", "after", "moved", "lacks"),
    [
        (_FRESH, 8 * _DAY, False, True),
        (_MARKED, 8 * _DAY, False, False),
        (_FRESH, _HOUR, True, False),
    ],
    ids=["input-past-its-window", "input-marked", "input-moved-on"],
)
def test_a_calculation_lacks_only_newer_data_while_its_inputs_do(
    monkeypatch, of_input, after, moved, lacks
):
    dataset = _dataset()
    latest = dataset.latest_version
    assert latest is not None
    versions = {
        latest: replace(
            _version(latest, inputs={"a": "cv_input"}),
            facts=_RULES,
        ),
        "cv_input": _version("cv_input"),
        "cv_newer": _version("cv_newer"),
    }
    input_dataset = replace(
        of_input, dataset_id="spec_in", latest_version="cv_newer" if moved else "cv_input"
    )
    monkeypatch.setattr(v2_versions, "get_version", lambda _tx, version_id: versions[version_id])
    monkeypatch.setattr(
        v2_versions, "get_head", lambda _tx, _id: Head(dataset=input_dataset, sources=(_DFO,))
    )
    monkeypatch.setattr(
        VersionReads,
        "followed",
        lambda _reads, dataset_id: {} if dataset_id == "spec_in" else {"a": "spec_in"},
    )
    monkeypatch.setattr(staleness, "read_stored_definitions", lambda _tx, _ids: (None, {}))
    tx, head, now = cast(Any, None), Head(dataset=dataset, sources=()), _READ + after

    assert dataset_stale_reason(tx, head, serving=None, now=now) is StaleReason.INPUT
    assert lacks_only_newer_data(tx, head, serving=None, now=now) is lacks


@pytest.mark.parametrize("derived", [False, True], ids=["base", "calculation"])
@pytest.mark.parametrize("activation", [_ACTIVATION - 1, _ACTIVATION + 1], ids=["before", "after"])
@pytest.mark.parametrize(
    ("dataset", "revisions", "after", "holds"),
    [
        (_FRESH, _SAME, _HOUR, True),
        (_FRESH, _SAME, 30 * _DAY, True),
        (_SHORT, _SAME, _HOUR, True),
        (_FRESH, _CRS_MOVED, _HOUR, False),
        (_FRESH, _CRS_MOVED, 30 * _DAY, False),
        (_MARKED, _SAME, _HOUR, False),
        (_UNOBSERVED, _SAME, _HOUR, False),
    ],
    ids=["fresh", "aged", "short", "moved", "moved-and-aged", "marked", "unobserved"],
)
def test_a_head_holds_under_another_release_that_gives_its_sources_the_same_revisions(
    monkeypatch, dataset, revisions, after, holds, activation, derived
):
    base, calculation = _chain(monkeypatch, _RULES, _RULES)
    base = replace(
        base,
        dataset=replace(
            dataset,
            dataset_id=base.dataset.dataset_id,
            latest_version=base.dataset.latest_version,
        ),
    )
    heads = {each.dataset.dataset_id: each for each in (base, calculation)}
    monkeypatch.setattr(v2_versions, "get_head", lambda _tx, dataset_id: heads[dataset_id])
    serving = _serving(revisions, activation=activation)
    assert serving is not None
    head = calculation if derived else base

    assert holds_under(cast(Any, None), head, serving=serving, now=_READ + after) is holds


_UN = VersionSource(source="un/sdg", revision="", known_by="age")
_CRS_LATER = replace(_DFO, revision="crs-2")


@pytest.mark.parametrize(
    ("built", "latest", "activation", "own"),
    [
        ((_DFO,), (_DFO,), _ACTIVATION + 1, True),
        ((_DFO,), (_CRS_LATER,), _ACTIVATION + 1, True),
        ((_CRS_LATER,), (_DFO,), _ACTIVATION + 1, True),
        ((_CRS_LATER,), (_CRS_LATER,), _ACTIVATION + 1, False),
        ((_CRS_LATER,), (_CRS_LATER,), _ACTIVATION - 1, False),
        ((_CRS_LATER,), None, _ACTIVATION + 1, False),
        ((_DFO,), None, _ACTIVATION + 1, True),
        ((_DFO, _UN), (_DFO, _UN), _ACTIVATION + 1, False),
        ((_DFO, _UN), (_DFO, _UN), _ACTIVATION, True),
        ((), (), _ACTIVATION + 1, False),
    ],
    ids=[
        "same",
        "same-when-built",
        "found-the-same-later",
        "moved",
        "of-a-later-release",
        "replaced-and-moved",
        "replaced",
        "source-of-no-release",
        "under-that-release",
        "no-source",
    ],
)
def test_the_rows_of_a_version_are_those_of_a_release_by_what_either_read(
    monkeypatch, built, latest, activation, own
):
    """`built` are the sources as the version was built, `latest` as the head found its rows last,
    `None` where the dataset has another version by now. The release has `crs-1`."""
    dataset = _dataset()
    version = replace(_version("cv_read"), dataset_id=dataset.dataset_id)
    if latest is not None:
        dataset = replace(dataset, latest_version=version.version_id)
    monkeypatch.setattr(v2_versions, "sources_of_versions", lambda _tx, _ids: built)
    monkeypatch.setattr(v2_versions, "get_head", lambda _tx, _id: Head(dataset, latest or built))
    serving = _serving(_SAME, activation=activation)
    assert serving is not None

    assert rows_of_release(cast(Any, None), version, serving=serving) is own


_PARTIAL = {"code": "years_not_final", "severity": "warn", "detail": "2025 is partial."}
_SHORT_OF_PLACES = {"code": "coverage_below_scope", "severity": "warn", "detail": "Some places."}
_UNLABELLED = {"code": LABELS_UNREAD, "severity": "info", "detail": "Some labels are missing."}


def _cautioned(*warnings: dict[str, Any], **build: Any) -> dict[str, Any]:
    """The facts of a version with `warnings`, passed on where the `build` is of a calculation."""
    check = CheckFacts(rules=SHARED_AMOUNTS_RULES)
    return facts_of(build=BuildFacts(check=check, **build), warnings=list(warnings))


def _over(*inputs: dict[str, Any], warnings: tuple[dict[str, Any], ...] = ()) -> dict[str, Any]:
    """The facts of a calculation that read an input with each of `inputs` as its facts, and passes
    `warnings` on. The inputs are `cv_0`, `cv_1` and so on."""
    read = {f"cv_{at}": cautions_digest(facts) for at, facts in enumerate(inputs)}
    passed = tuple(FindingFacts(kind=FindingKind.CODED, passed_on=True) for _ in warnings)
    return _cautioned(
        *warnings,
        findings=passed,
        input_cautions={each: digest for each, digest in read.items() if digest},
    )


def _chain(monkeypatch, *facts: dict[str, Any]) -> list[Head]:
    """The heads of a chain of datasets, the base first, each at the version with its `facts` and
    each calculation following the one before it."""
    heads, versions = {}, {}
    for at, stored in enumerate(facts):
        dataset = replace(_dataset(), dataset_id=f"spec_{at}", latest_version=f"cv_{at}")
        inputs = {"a": f"cv_{at - 1}"} if at else None
        heads[dataset.dataset_id] = Head(dataset=dataset, sources=() if at else (_DFO,))
        versions[f"cv_{at}"] = replace(
            _version(f"cv_{at}", inputs=inputs), dataset_id=dataset.dataset_id, facts=stored
        )

    def definitions(_tx: object, ids: list[str]) -> tuple[None, dict[str, Any]]:
        inputs = {each: {"a": f"spec_{int(each[5:]) - 1}"} for each in ids}
        return None, {
            each: SimpleNamespace(identity_bytes=json.dumps({"inputs": named, "steps": []}))
            for each, named in inputs.items()
        }

    monkeypatch.setattr(v2_versions, "get_version", lambda _tx, each: versions[each])
    monkeypatch.setattr(
        v2_versions,
        "get_versions",
        lambda _tx, ids: {each: versions[each] for each in ids if each in versions},
    )
    monkeypatch.setattr(v2_versions, "get_head", lambda _tx, each: heads[each])
    monkeypatch.setattr(
        v2_versions, "get_heads", lambda _tx, ids: {each: heads[each] for each in ids}
    )
    monkeypatch.setattr(staleness, "read_stored_definitions", definitions)
    monkeypatch.setattr(staleness, "resolved_datasets", lambda _tx, followed: followed)
    return list(heads.values())


def _reasons(heads: list[Head]) -> list[StaleReason | None]:
    """Why each calculation of a chain is stale, as the walk of one head and that of many say."""
    tx, now = cast(Any, None), _READ + _SECOND
    alone = [dataset_stale_reason(tx, head, serving=None, now=now) for head in heads[1:]]
    together = dataset_stale_reasons(tx, heads[1:], serving=None, now=now)
    assert list(together.values()) == alone
    return alone


@pytest.mark.parametrize(
    ("read", "states", "reason"),
    [
        ([_PARTIAL], [_PARTIAL], None),
        ([_PARTIAL, _SHORT_OF_PLACES], [_SHORT_OF_PLACES, _PARTIAL], None),
        ([], [_UNLABELLED], None),
        ([], [_PARTIAL], StaleReason.INPUT_RESTATED),
        ([_PARTIAL], [], StaleReason.INPUT_RESTATED),
        ([_PARTIAL], [{**_PARTIAL, "detail": "2024 is partial."}], StaleReason.INPUT_RESTATED),
    ],
    ids=["same", "other-order", "labels-alone", "gained", "lost", "other-words"],
)
@pytest.mark.parametrize("fixed", [False, True], ids=["followed", "fixed"])
def test_a_calculation_is_stale_once_an_input_at_the_same_version_states_other_cautions(
    monkeypatch, read, states, reason, fixed
):
    heads = _chain(monkeypatch, _cautioned(*states), _over(_cautioned(*read)))
    if fixed:
        monkeypatch.setattr(staleness, "resolved_datasets", lambda _tx, _followed: {})
        stored = SimpleNamespace(
            identity_bytes=json.dumps({"inputs": {"a": {"version": "cv_0"}}, "steps": []})
        )
        monkeypatch.setattr(
            staleness,
            "read_stored_definitions",
            lambda _tx, ids: (None, dict.fromkeys(ids, stored)),
        )

    assert _reasons(heads) == [reason]


@pytest.mark.parametrize("states", [(_PARTIAL,), ()], ids=["still-stated", "stated-no-more"])
def test_a_calculation_that_passes_cautions_on_and_records_no_input_is_stale(monkeypatch, states):
    unrecorded = _over(warnings=(_PARTIAL,))
    del unrecorded["build"]["input_cautions"]

    assert _reasons(_chain(monkeypatch, _cautioned(*states), unrecorded)) == [
        StaleReason.INPUT_RESTATED
    ]


def test_a_changed_caution_reaches_each_calculation_above_it_by_one_build_of_each(monkeypatch):
    base, before = _cautioned(_PARTIAL), _cautioned()
    middle, top = _over(before), _over(before, before)
    assert _reasons(_chain(monkeypatch, before, middle, top)) == [None, None]
    assert _reasons(_chain(monkeypatch, base, middle, top)) == [StaleReason.INPUT_RESTATED] * 2

    middle = _over(base, warnings=(_PARTIAL,))
    assert _reasons(_chain(monkeypatch, base, middle, top)) == [None, StaleReason.INPUT_RESTATED]

    top = _over(before, middle, warnings=(_PARTIAL,))
    assert _reasons(_chain(monkeypatch, base, middle, top)) == [None, None]


def _restating(top: str, *, after: timedelta) -> StaleReason | None:
    """Why the version `top` of a `_chain` is to be stated again."""
    versions = VersionReads(cast(Any, None))
    version = versions.many([top])[0]
    return restating_reason(version, versions=versions, now=_READ + after)


_FAILED = TriedFacts(tries=1, tried_at=_READ)


@pytest.mark.parametrize(
    ("tried", "after", "due"),
    [
        ((None, None, None), _SECOND, (True, True, True)),
        ((_FAILED, None, None), _RETRY - _SECOND, (False, False, False)),
        ((_FAILED, None, None), _RETRY, (True, True, True)),
        ((None, _FAILED, None), _RETRY - _SECOND, (True, False, False)),
        ((None, _FAILED, None), _RETRY, (True, True, True)),
    ],
    ids=["none-tried", "lowest-waits", "lowest-waited", "middle-waits", "middle-waited"],
)
def test_a_calculation_is_due_while_one_anywhere_under_it_is_and_none_between_waits(
    monkeypatch, tried, after, due
):
    """Three calculations over a base that states other cautions since. Each one above the lowest
    still agrees with the one it reads."""
    read = _cautioned()
    calculations = [_over(read), _over(read, read), _over(read, read, read)]
    for facts, record in zip(calculations, tried, strict=True):
        if record is not None:
            facts["build"]["cautions_tried"] = record.document
    heads = _chain(monkeypatch, _cautioned(_PARTIAL), *calculations)
    expected = [StaleReason.INPUT_RESTATED if each else None for each in due]

    assert [_restating(f"cv_{at}", after=after) for at in (1, 2, 3)] == expected
    judged = [judge(cast(Any, None), head, serving=None, now=_READ + after) for head in heads[1:]]
    assert [each.due for each in judged] == [
        f"rebuild:cv_{at}" if each else None for at, each in enumerate(due, 1)
    ]


@pytest.mark.parametrize("settled", [True, False], ids=["restated", "its-check-left-open"])
def test_a_calculation_rebuilt_to_equal_rows_is_fresh_and_states_the_new_caution(
    monkeypatch, settled
):
    """Its row takes the statement of the build, or where the build left the check of the amounts
    open, the settled one with what the inputs pass on now, which a later build states again."""
    own = {"code": "amounts_overlap", "severity": "warn", "detail": "Counted twice."}
    gone = {**_PARTIAL, "detail": "2024 is partial."}
    findings = (
        FindingFacts(kind=FindingKind.CODED),
        FindingFacts(kind=FindingKind.CODED, passed_on=True),
    )
    base = _cautioned(_PARTIAL)
    stored = _cautioned(
        own, gone, findings=findings, input_cautions={"cv_0": cautions_digest(_cautioned(gone))}
    )
    built = _cautioned(
        own if settled else {**own, "detail": "Not checked."},
        _PARTIAL,
        findings=findings,
        input_cautions={"cv_0": cautions_digest(base)},
    )
    assert _reasons(_chain(monkeypatch, base, stored)) == [StaleReason.INPUT_RESTATED]

    statement = (
        Statement.of(built) if settled else publication._settled_with(stored, built, at=_READ)
    )
    row = statement.over(stored)

    assert row["warnings"] == [own, _PARTIAL]
    _chain(monkeypatch, base, row)
    later = None if settled else StaleReason.INPUT_RESTATED
    assert [_restating("cv_1", after=each) for each in (_SECOND, _RETRY)] == [None, later]
    assert AmountsCheck.of(row) == AmountsCheck.of(stored)


def test_a_build_that_left_its_check_open_adds_no_caution_where_no_input_states_others():
    """The settled check ruled out the caution that the build repeats."""
    read = {"cv_0": cautions_digest(_cautioned(_PARTIAL))}
    passed = (FindingFacts(kind=FindingKind.CODED, passed_on=True),)
    stored = _cautioned(input_cautions=read)
    built = _cautioned(_PARTIAL, findings=passed, input_cautions=read)

    assert publication._settled_with(stored, built, at=_READ) == Statement.of(stored)


@pytest.mark.parametrize("left_open", [False, True], ids=["settled", "left-open"])
@pytest.mark.parametrize(
    ("stored_names", "built_names"),
    [(True, False), (False, True), (True, True)],
    ids=["stored-one-does", "build-does", "both-do"],
)
def test_a_caution_is_passed_on_unless_the_calculation_that_is_kept_states_it_itself(
    monkeypatch, stored_names, built_names, left_open
):
    """The build passes on an overlap of its input. Where it left its check open, the row keeps the
    own cautions of the stored version, and none that the build states itself."""
    params = {"check": "series", "members": [{"id": "a"}, {"id": "b"}]}
    overlap = {"code": "amounts_overlap", "severity": "warn", "detail": "Own.", "params": params}
    findings = (FindingFacts(kind=FindingKind.SERIES_FAULT),)
    passed = (FindingFacts(kind=FindingKind.SERIES_FAULT, passed_on=True),)
    of_input = {**overlap, "detail": "Passed on.", "inputs": ["a"]}
    stored = _cautioned(
        *[overlap] * stored_names, findings=findings * stored_names, input_cautions={}
    )
    built = _cautioned(
        *[overlap] * built_names,
        of_input,
        findings=(*findings * built_names, *passed),
        input_cautions={"cv_0": "the digest of its overlap"},
    )

    stored["build"]["check"] = CheckFacts(rules=_TODAY).document
    built["build"]["check"] = CheckFacts(rules=_TODAY, tries=int(left_open)).document

    stated = _written_over(monkeypatch, stored, built)

    kept = overlap if (stored_names if left_open else built_names) else of_input
    assert [each.warning for each in stated.cautions] == [kept]


def test_a_version_given_again_with_its_check_open_records_when(monkeypatch):
    """Its row keeps its `built_at`."""
    left_open = _cautioned(input_cautions={})
    left_open["build"]["check"] = CheckFacts(rules=_TODAY, tries=1).document

    stated = _written_over(monkeypatch, left_open, left_open)

    assert (stated.check.tries, stated.check.tried_at) == (1, _READ + _DAY)


def _written_over(monkeypatch, stored: dict[str, Any], built: dict[str, Any]) -> Statement:
    """What publication states a day later of the row with the `stored` facts, whose rows a build
    with the facts `built` gave again."""
    row = replace(_version("cv_0"), facts=stored, release="release")
    stated: list[Statement] = []
    for name, answer in {
        "get_withdrawal": None,
        "insert_version": False,
        "lock_version": (row, None),
        "refresh_expired_version": False,
    }.items():
        monkeypatch.setattr(v2_versions, name, lambda *_, answer=answer: answer)
    monkeypatch.setattr(
        v2_versions, "restate", lambda _tx, _row, statement, **_: stated.append(statement)
    )
    monkeypatch.setattr(publication, "_working_expiry", lambda *_, **__: None)
    version = publication.BuiltVersion(
        dataset_id=row.dataset_id,
        version_id="cv_0",
        read_at=_READ,
        release="release",
        release_read_at=_READ,
        activation=None,
        files={},
        facts=built,
        sources=(),
    )
    publication._write_version(
        cast(Any, None),
        job=cast(Any, SimpleNamespace(id="job")),
        built=version,
        now=_READ + _DAY,
        copied=False,
        lost=None,
    )
    [statement] = stated
    return statement


@pytest.mark.parametrize(
    ("check", "tried", "after", "due"),
    [
        (AmountsCheck(rules=SHARED_AMOUNTS_RULES), TriedFacts(), timedelta(0), True),
        (AmountsCheck(rules=SHARED_AMOUNTS_RULES, tries=3), TriedFacts(), timedelta(0), True),
        (
            AmountsCheck(rules=SHARED_AMOUNTS_RULES, tries=1, tried_at=_READ),
            TriedFacts(),
            timedelta(0),
            True,
        ),
        (AmountsCheck(rules=SHARED_AMOUNTS_RULES), _FAILED, _RETRY - _SECOND, False),
        (AmountsCheck(rules=SHARED_AMOUNTS_RULES), _FAILED, _RETRY, True),
        (
            AmountsCheck(rules=SHARED_AMOUNTS_RULES),
            TriedFacts(tries=3, tried_at=_READ),
            _DAY - _SECOND,
            False,
        ),
        (
            AmountsCheck(rules=SHARED_AMOUNTS_RULES),
            TriedFacts(tries=3, tried_at=_READ),
            _DAY,
            True,
        ),
    ],
    ids=[
        "settled",
        "check-left-open",
        "check-failed",
        "failed",
        "failed-a-while-ago",
        "failed-thrice",
        "a-day-ago",
    ],
)
def test_a_calculation_over_a_restated_input_waits_only_after_a_rebuild_that_did_not_state_it(
    monkeypatch, check, tried, after, due
):
    build = BuildFacts(check=check.stated, input_cautions={}, cautions_tried=tried)
    [_, head] = _chain(monkeypatch, _cautioned(_PARTIAL), facts_of(build=build))

    reason = dataset_stale_reason(cast(Any, None), head, serving=None, now=_READ + after)

    assert reason is (StaleReason.INPUT_RESTATED if due else None)


@pytest.mark.parametrize("recorded", [True, False])
def test_a_calculation_is_judged_by_the_inputs_that_still_have_a_row(monkeypatch, recorded):
    """It repeats a caution of the input whose row is gone."""
    stored = _over(_cautioned(_PARTIAL), warnings=(_PARTIAL,))
    if not recorded:
        del stored["build"]["input_cautions"]
    [_, head] = _chain(monkeypatch, _cautioned(), stored)
    rows = {"cv_1": v2_versions.get_version(cast(Any, None), "cv_1")}
    monkeypatch.setattr(v2_versions, "get_version", lambda _tx, each: rows.get(each))
    monkeypatch.setattr(v2_versions, "get_versions", lambda _tx, _ids: {})
    monkeypatch.setattr(staleness, "resolved_datasets", lambda _tx, _followed: {})
    monkeypatch.setattr(
        staleness,
        "read_stored_definitions",
        lambda _tx, ids: (
            None,
            dict.fromkeys(ids, SimpleNamespace(identity_bytes='{"inputs": {}, "steps": []}')),
        ),
    )

    now = _READ + _SECOND
    assert dataset_stale_reason(cast(Any, None), head, serving=None, now=now) is None


def test_the_digest_of_cautions_counts_a_member_that_this_instance_does_not_know():
    facts = _cautioned(_PARTIAL, findings=(FindingFacts(kind=FindingKind.CODED, passed_on=True),))
    later = json.loads(json.dumps(facts))
    later["build"]["findings"][0]["of_a_later_image"] = True

    assert cautions_digest(later) == cautions_digest(json.loads(json.dumps(later)))
    assert cautions_digest(later) != cautions_digest(facts)


_TODAY = SHARED_AMOUNTS_RULES


def _rows_of_a_job(
    monkeypatch, *facts: dict[str, Any], now: Callable[[], datetime]
) -> dict[str, Version]:
    """The rows of a `_chain`, which the end of a job locks and states again."""
    _chain(monkeypatch, *facts)
    tx = cast(Any, None)
    rows = {f"cv_{at}": v2_versions.get_version(tx, f"cv_{at}") for at in range(len(facts))}
    found = cast("dict[str, Version]", rows)
    monkeypatch.setattr(
        v2_versions, "get_versions", lambda _tx, ids: {i: found[i] for i in ids if i in found}
    )
    monkeypatch.setattr(v2_versions, "lock_version", lambda _tx, each: (found[each], None))
    monkeypatch.setattr(v2_versions, "database_now", lambda _tx: now())
    monkeypatch.setattr(
        v2_versions,
        "restate",
        lambda _tx, row, statement: found.update(
            {row.version_id: replace(row, facts=statement.over(row.facts))}
        ),
    )
    return found


_QUEUED = _READ + _HOUR
_ENDED = _QUEUED + _SECOND


@pytest.mark.parametrize(
    ("state", "ends", "tried"),
    [
        ("input-stuck", True, TriedFacts(tries=1, tried_at=_ENDED)),
        ("input-stuck-again", True, TriedFacts(tries=2, tried_at=_ENDED)),
        ("input-waits", True, TriedFacts()),
        ("input-not-tried", True, TriedFacts(tries=1, tried_at=_ENDED)),
        ("input-given-again", False, None),
        ("open-check", False, None),
        ("input-restated", False, None),
        ("amounts-rules", False, None),
        ("build-rules", False, None),
        ("declared-tables", False, None),
        ("expired", False, None),
        ("no-release", False, None),
        ("withdrawn", False, None),
        ("refused", False, None),
        ("row-named-since", False, None),
    ],
)
def test_a_rebuild_ends_with_the_stored_version_where_only_one_under_it_is_stuck(
    monkeypatch, state, ends, tried
):
    """The top of two calculations, once its inputs were taken. The one under it is stuck where the
    base states a caution that its rebuild did not state."""
    base = _cautioned() if state == "input-given-again" else _cautioned(_PARTIAL)
    middle = _over(_cautioned())
    failed = {"input-waits": _QUEUED - _SECOND, "input-not-tried": _READ}.get(state, _QUEUED)
    middle["build"]["cautions_tried"] = TriedFacts(tries=1, tried_at=failed).document
    top = _over(_cautioned(), middle)
    build = top["build"]
    match state:
        case "input-stuck-again":
            build["cautions_tried"] = _FAILED.document
        case "open-check":
            build["check"] = CheckFacts(rules=_TODAY, tries=1).document
        case "input-restated":
            build["input_cautions"] = {"cv_1": "the digest of other cautions"}
        case "amounts-rules":
            build["check"] = CheckFacts(rules=_TODAY - 1).document
        case "build-rules":
            build["rules"] = CALCULATION_RULES - 1
        case "declared-tables":
            build["declared"] = "the digest of other tables"
    rows = _rows_of_a_job(monkeypatch, base, middle, top, now=lambda: _ENDED)
    release = None if state == "no-release" else "release"
    rows["cv_2"] = replace(rows["cv_2"], release=release)
    if state == "expired":
        rows["cv_2"] = replace(rows["cv_2"], expires_at=_ENDED)
    if state == "withdrawn":
        monkeypatch.setattr(v2_versions, "lock_version", lambda _tx, each: (rows[each], object()))
    refused = object() if state == "refused" else None
    monkeypatch.setattr(publication, "build_refusal", lambda *_, **__: refused)
    monkeypatch.setattr(v2_versions, "lock_retention", lambda _tx: None)
    completed: list[str] = []
    job = cast(
        Any, SimpleNamespace(id="job", attempt_count=1, dataset="spec_2", created_at=_QUEUED)
    )
    job.claimed_at = _QUEUED
    monkeypatch.setattr(publication, "fence_job", lambda *_, **__: job)
    monkeypatch.setattr(
        publication,
        "complete_job",
        lambda *_, version_id, **__: completed.append(version_id) or job,
    )
    store = cast(Any, SimpleNamespace(transaction=lambda **_: contextlib.nullcontext()))
    before = rows["cv_2"].facts

    named = object() if state == "row-named-since" else None
    monkeypatch.setattr(publication.withheld_rows, "set_since", lambda *_, **__: named)

    ended = publication.finish_as_stored(
        store, job=job, version_id="cv_2", rows_checked=cast(Any, None), read_at=_QUEUED
    )

    assert (ended is not None, completed) == (ends, ["cv_2"] * ends)
    if tried is None:
        assert rows["cv_2"].facts == before
    else:
        assert BuildFacts.model_validate(rows["cv_2"].facts["build"]).cautions_tried == tried


def test_the_heads_of_tried_versions_that_inputs_are_fixed_to_are_read_with_the_others(monkeypatch):
    read = _cautioned()
    calculations = [_over(read), _over(read, read), _over(read, read, read)]
    for facts in calculations[:2]:
        facts["build"]["cautions_tried"] = _FAILED.document
    heads = _chain(monkeypatch, _cautioned(_PARTIAL), *calculations)
    monkeypatch.setattr(staleness, "resolved_datasets", lambda _tx, _followed: {})
    fixed = SimpleNamespace(identity_bytes=json.dumps({"inputs": {"a": {}}, "steps": []}))
    monkeypatch.setattr(
        staleness, "read_stored_definitions", lambda _tx, ids: (None, dict.fromkeys(ids, fixed))
    )
    by_id = {each.dataset.dataset_id: each for each in heads}
    reads: list[set[str]] = []
    monkeypatch.setattr(
        v2_versions,
        "get_heads",
        lambda _tx, ids: reads.append({*ids}) or {each: by_id[each] for each in ids},
    )
    monkeypatch.setattr(v2_versions, "get_head", lambda _tx, each: pytest.fail(f"read {each}"))

    found = dataset_stale_reasons(cast(Any, None), heads[3:], serving=None, now=_READ + _SECOND)

    assert (found, reads) == ({"spec_3": None}, [{"spec_1", "spec_2"}])


@pytest.mark.parametrize(
    ("check", "retryable", "ends", "unmade"),
    [
        (CheckFacts(rules=_TODAY), False, CheckFacts(rules=_TODAY), False),
        (CheckFacts(rules=_TODAY), True, CheckFacts(rules=_TODAY), False),
        (CheckFacts(rules=_TODAY - 1), False, CheckFacts(rules=_TODAY), True),
        (CheckFacts(rules=_TODAY, tries=1), False, CheckFacts(rules=_TODAY), True),
        (
            CheckFacts(rules=_TODAY, tries=1),
            True,
            CheckFacts(rules=_TODAY, tries=2, tried_under=_TODAY, tried_at=_READ),
            False,
        ),
    ],
    ids=["settled-lasting", "settled-passing", "earlier-lasting", "open-lasting", "open-passing"],
)
def test_a_rebuild_that_fails_ends_the_check_by_its_cause_and_the_cautions_are_tried_again(
    monkeypatch, check, retryable, ends, unmade
):
    """Its input states a caution since. A settled check stays settled, and one that cannot be made
    says so. The cautions are never given up, since an operator can lift what refused the
    rebuild."""
    stored = facts_of(build=BuildFacts(check=check, input_cautions={}))
    failed_at = [_READ]
    rows = _rows_of_a_job(monkeypatch, _cautioned(_PARTIAL), stored, now=lambda: failed_at[-1])
    tx = cast(Any, None)

    assert _restating("cv_1", after=timedelta(0)) is not None
    # Two jobs that ran at the same time count once.
    for _ in range(2):
        record_unmade_check(tx, "cv_1", retryable=retryable, began=_READ)

    build = BuildFacts.model_validate(rows["cv_1"].facts["build"])
    assert (build.check, build.cautions_tried) == (ends, _FAILED)
    assert [each.kind for each in build.findings] == [FindingKind.AMOUNTS_NOT_CHECKED] * unmade
    found = [_restating("cv_1", after=each) for each in (_RETRY - _SECOND, _RETRY)]
    assert found == [None, StaleReason.INPUT_RESTATED]
    for _ in range(2):
        failed_at.append(failed_at[-1] + _RETRY)
        record_unmade_check(tx, "cv_1", retryable=retryable, began=failed_at[-1])
    last = failed_at[-1] - _READ
    found = [_restating("cv_1", after=last + each) for each in (_DAY - _SECOND, _DAY)]
    assert found == [None, StaleReason.INPUT_RESTATED]


def test_a_refusal_stands_while_the_inputs_state_what_the_refused_build_read():
    read = replace(_version("cv_0"), facts=_cautioned(_PARTIAL))
    refusal = Refusal(
        problem={},
        inputs={"a": "cv_0"},
        activation=1,
        read_at=_READ,
        build_rules=CALCULATION_RULES,
        input_cautions=cautions_read([read]),
    )
    stored = Refusal.of(replace(_dataset(), head_refused=refusal.document))
    assert stored is not None
    for activation, latest in ((_ACTIVATION - 1, _ACTIVATION), (_ACTIVATION + 1, _ACTIVATION + 1)):
        refused = replace(refusal, activation=activation)
        assert judged_under(replace(_dataset(), head_refused=refused.document)) == latest

    def stands(*inputs: Version) -> bool:
        return stored.stands(_dataset(), activation=1, declared="", read=inputs)

    assert stands(read) and stands()
    assert not stands(replace(read, facts=_cautioned()))


@pytest.mark.parametrize(
    ("inputs", "rules", "stands"),
    [
        ({}, BUILD_RULES, True),
        ({}, BUILD_RULES - 1, False),
        ({"a": "cv_0"}, CALCULATION_RULES, True),
        ({"a": None}, CALCULATION_RULES, True),
        ({"a": "cv_0"}, CALCULATION_RULES - 1, False),
    ],
)
def test_a_refusal_stands_under_the_rules_of_its_kind_of_build(inputs, rules, stands):
    refusal = Refusal(problem={}, inputs=inputs, activation=1, read_at=_READ, build_rules=rules)

    assert refusal.stands(_dataset(), activation=1, declared="", read=()) is stands
