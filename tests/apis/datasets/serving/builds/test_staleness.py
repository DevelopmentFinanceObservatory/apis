"""`staleness.stale_reason`: whether a dataset's head is stale, and why."""

from datetime import UTC, datetime, timedelta

import pytest

from dfo_apis.datasets.serving.builds.staleness import ServingRelease, StaleReason, stale_reason
from dfo_apis.stores.database.v2_versions import Dataset, VersionSource

_READ = datetime(2026, 12, 1, tzinfo=UTC)
_RELEASE = _READ - timedelta(hours=1)
_DFO = VersionSource(source="dfo/crs", revision="crs-1", known_by="release")
_DAC1 = VersionSource(source="dfo/dac1", revision="dac1-1", known_by="release")
_DATED = VersionSource(source="dc/wdi", revision="2026-11-30", known_by="refresh_date")
_AGED = VersionSource(source="un/sdg", revision="", known_by="age")
_SAME = {"dfo/crs": "crs-1", "dfo/dac1": "dac1-1"}
_CRS_MOVED = {**_SAME, "dfo/crs": "crs-2"}
_DAC1_MOVED = {**_SAME, "dfo/dac1": "dac1-2"}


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
        head_sources_read_at=_READ if observed else None,
    )


_FRESH = _dataset()
_MARKED = _dataset(stale_at=_READ)
_UNOBSERVED = _dataset(observed=False)
_DFO_WINDOW = StaleReason.DFO_WINDOW
_BASE_WINDOW = StaleReason.BASE_WINDOW
_ON_RELEASE = StaleReason.RELEASE
_HOUR = timedelta(hours=1)
_DAY = timedelta(days=1)


def _serving(
    revisions: dict[str, str] | None, *, read_at: datetime = _READ
) -> ServingRelease | None:
    """The serving release giving each source its revision in `revisions`, read after the head's
    release unless `read_at` says otherwise."""
    return None if revisions is None else ServingRelease(read_at, revisions.__getitem__)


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
            _serving(_CRS_MOVED, read_at=_RELEASE - _HOUR),
            _HOUR,
            None,
            id="dfo-earlier-release",
        ),
        pytest.param(
            _FRESH,
            (_DFO,),
            _serving(_CRS_MOVED, read_at=_RELEASE),
            _HOUR,
            None,
            id="dfo-same-release-read",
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
    ],
)
def test_stale_reason(dataset, sources, serving, after, reason):
    assert stale_reason(dataset, sources, serving=serving, now=_READ + after) is reason
