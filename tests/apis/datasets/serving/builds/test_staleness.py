"""`staleness.stale_reason`: whether a dataset's head is stale, and why."""

from datetime import UTC, datetime, timedelta

import pytest

from dfo_apis.datasets.serving.builds.staleness import StaleReason, stale_reason
from dfo_apis.stores.database.v2_versions import Dataset, VersionSource

_READ = datetime(2026, 12, 1, tzinfo=UTC)
_RELEASE = _READ - timedelta(hours=1)
_DFO = VersionSource(source="dfo/crs", revision="digest-1", known_by="release")
_DATED = VersionSource(source="dc/wdi", revision="2026-11-30", known_by="refresh_date")
_AGED = VersionSource(source="un/sdg", revision="", known_by="age")
_LATER = _RELEASE + timedelta(days=1)
_EARLIER = _RELEASE - timedelta(days=1)


def _dataset(*, stale_at: datetime | None = None, observed: bool = True) -> Dataset:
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
    )


_FRESH = _dataset()
_MARKED = _dataset(stale_at=_READ)
_UNOBSERVED = _dataset(observed=False)
_DFO_WINDOW = StaleReason.DFO_WINDOW
_BASE_WINDOW = StaleReason.BASE_WINDOW
_ON_RELEASE = StaleReason.RELEASE
_HOUR = timedelta(hours=1)
_DAY = timedelta(days=1)


@pytest.mark.parametrize(
    ("dataset", "sources", "serving", "after", "reason"),
    [
        pytest.param(_FRESH, (_DFO,), _RELEASE, 6 * _DAY, None, id="dfo-within-7-days"),
        pytest.param(_FRESH, (_DFO,), _RELEASE, 7 * _DAY, _DFO_WINDOW, id="dfo-at-7-days"),
        pytest.param(_FRESH, (_DFO,), _LATER, _HOUR, _ON_RELEASE, id="dfo-later-release"),
        pytest.param(_FRESH, (_DFO,), None, _HOUR, None, id="dfo-no-serving-release"),
        pytest.param(_FRESH, (_DFO,), _EARLIER, _DAY, None, id="dfo-earlier-release"),
        pytest.param(_FRESH, (_DATED,), _LATER, 23 * _HOUR, None, id="dated-within-a-day"),
        pytest.param(_FRESH, (_DATED,), _RELEASE, 8 * _DAY, _BASE_WINDOW, id="dated-8-days"),
        pytest.param(_FRESH, (_AGED,), _RELEASE, _DAY, _BASE_WINDOW, id="aged-at-a-day"),
        pytest.param(_FRESH, (_DFO, _DATED), _RELEASE, 2 * _DAY, _BASE_WINDOW, id="mixed-window"),
        pytest.param(_FRESH, (_DFO, _DATED), _LATER, _HOUR, _ON_RELEASE, id="mixed-release"),
        pytest.param(_FRESH, (), _LATER, 23 * _HOUR, None, id="no-source-within-a-day"),
        pytest.param(_FRESH, (), _RELEASE, 2 * _DAY, _BASE_WINDOW, id="no-source-after-a-day"),
        pytest.param(_MARKED, (_DFO,), _RELEASE, _HOUR, StaleReason.MARKED, id="marked"),
        pytest.param(_MARKED, (_DFO,), _LATER, 8 * _DAY, StaleReason.MARKED, id="marked-first"),
        pytest.param(
            _UNOBSERVED, (_DFO,), _RELEASE, _HOUR, StaleReason.UNOBSERVED, id="unobserved"
        ),
    ],
)
def test_stale_reason(dataset, sources, serving, after, reason):
    assert (
        stale_reason(dataset, sources, serving_release_read_at=serving, now=_READ + after) is reason
    )
