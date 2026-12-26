"""`staleness`: whether a dataset's head is stale, and why, and whether a build of it is due."""

import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any, cast

import pytest

from dfo_analysis_engine.kernel.memberships import SHARED_AMOUNTS_RULES
from dfo_apis.datasets.serving.builds import staleness
from dfo_apis.datasets.serving.builds.staleness import (
    ServingRelease,
    StaleReason,
    dataset_build_reason,
    dataset_stale_reason,
    stale_reason,
)
from dfo_apis.datasets.serving.operations.amounts_check import AmountsCheck
from dfo_apis.datasets.versions.manifests import excluded_series
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.store import Transaction
from dfo_apis.stores.database.stored_facts import BuildFacts, CheckFacts
from dfo_apis.stores.database.v2_versions import Dataset, Head, Version, VersionSource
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
            dataset_build_reason(tx, head, serving=None, now=now),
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
    monkeypatch.setattr(staleness, "_followed_inputs", lambda _tx, _dataset_id: {"a": "spec_in"})
    tx = cast(Transaction, None)
    head = Head(dataset=dataset, sources=(_DFO,))
    now = _READ + _SECOND

    assert dataset_stale_reason(tx, head, serving=None, now=now) is StaleReason.EXCLUDED_SERIES
    assert dataset_build_reason(tx, head, serving=None, now=now) is StaleReason.EXCLUDED_SERIES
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
    monkeypatch.setattr(staleness, "_followed_inputs", lambda _tx, _dataset_id: {})
    monkeypatch.setattr(staleness, "read_stored_definitions", lambda _tx, _ids: (None, {}))
    tx, head, now = cast(Any, None), Head(dataset=dataset, sources=()), _READ + after

    assert dataset_stale_reason(tx, head, serving=None, now=now) is stale
    assert dataset_build_reason(tx, head, serving=None, now=now) is due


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
        staleness,
        "_followed_inputs",
        lambda _tx, dataset_id: {} if dataset_id == "spec_in" else {"a": "spec_in"},
    )
    monkeypatch.setattr(staleness, "read_stored_definitions", lambda _tx, _ids: (None, {}))
    head = Head(dataset=dataset, sources=())

    found = dataset_stale_reason(cast(Any, None), head, serving=None, now=_READ + _RETRY)

    assert found is reason
    assert staleness.due_mode(found, dataset).startswith(mode)


_BOUND = {"roles": {"provider": ["country/DEU"]}}
_ADDED = {"op": "aggregate", "period": "all", "operation": "sum"}


@pytest.mark.parametrize(
    ("facts", "definition", "reason"),
    [
        (facts_of(), {"roles": {"recipient": ["country/KEN"]}}, StaleReason.PARTY_TOTALS),
        (facts_of(party_totals_left_out=[]), {"roles": {"recipient": ["country/KEN"]}}, None),
        (facts_of(), {"roles": {"provider": ["DACCountries", "country/DEU"]}}, None),
        (facts_of(), {"open_roles": ["provider"], "party_totals": "left_out"}, None),
        (facts_of(), {**_BOUND, "steps": [{"operation": "mean"}]}, StaleReason.ABSENT_YEARS),
        (
            facts_of(build=BuildFacts(years_reported={})),
            {**_BOUND, "steps": [{"operation": "mean"}]},
            None,
        ),
        (facts_of(), {**_BOUND, "steps": [{"operation": "min"}]}, StaleReason.ABSENT_YEARS),
        (facts_of(), {**_BOUND, "steps": [{"op": "growth"}]}, StaleReason.ABSENT_YEARS),
        (facts_of(), {**_BOUND, "steps": [{**_ADDED, "period": "each"}]}, None),
        (
            facts_of(build=BuildFacts(years_reported={})),
            {**_BOUND, "steps": [_ADDED]},
            StaleReason.ABSENT_YEARS,
        ),
        (
            facts_of(build=BuildFacts(years_reported={})),
            {**_BOUND, "steps": [{"op": "rank"}]},
            StaleReason.ABSENT_YEARS,
        ),
        (facts_of(build=BuildFacts(sums_cover_years=True)), {**_BOUND, "steps": [_ADDED]}, None),
    ],
    ids=[
        "every-row",
        "marked",
        "bound",
        "opened",
        "mean",
        "mean-of-reported-years",
        "lowest",
        "change",
        "sum-of-each-year",
        "sum-over-years",
        "ranked-sum",
        "sum-that-covers-years",
    ],
)
def test_a_derived_head_computed_under_an_earlier_rule_is_due_a_build(
    monkeypatch, facts, definition, reason
):
    """The input is fixed, so no input of the head is followed. The head has the same definition
    as its input here, of which it reads the steps alone."""
    dataset = _dataset()
    latest = dataset.latest_version
    assert latest is not None
    base = "spec_" + "c" * 32
    dimensions = [{"name": "financingProvider", "count": 2}]
    versions = {
        latest: replace(
            _version(latest, inputs={"a": "cv_input"}),
            facts={**facts, "build": {**_RULES["build"], **facts["build"]}},
        ),
        "cv_input": replace(
            _version("cv_input"), dataset_id=base, facts=facts_of(dimensions=dimensions)
        ),
    }
    monkeypatch.setattr(v2_versions, "get_version", lambda _tx, version_id: versions[version_id])
    monkeypatch.setattr(staleness, "_followed_inputs", lambda _tx, _dataset_id: {})
    stored = dict.fromkeys(
        (base, dataset.dataset_id), SimpleNamespace(identity_bytes=json.dumps(definition))
    )
    monkeypatch.setattr(staleness, "read_stored_definitions", lambda _tx, _ids: (None, stored))
    head = Head(dataset=dataset, sources=())

    found = dataset_stale_reason(cast(Any, None), head, serving=None, now=_READ + _SECOND)

    assert found is reason
