"""`builds.head_is_fresh`: whether route 8 serves a dataset's head without a build."""

from datetime import UTC, datetime, timedelta

import pytest

from dfo_apis.stores.database.v2_versions import Observation, VersionSource
from dfo_apis.v2.builds import head_is_fresh

_READ = datetime(2026, 12, 1, tzinfo=UTC)
_RELEASE = _READ - timedelta(hours=1)
_OBSERVED = Observation(release_read_at=_RELEASE, read_at=_READ)
_DFO = VersionSource(source="dfo/crs", revision="digest-1", known_by="release")
_DATED = VersionSource(source="dc/wdi", revision="2026-11-30", known_by="refresh_date")
_AGED = VersionSource(source="un/sdg", revision="", known_by="age")
_LATER = _RELEASE + timedelta(days=1)
_EARLIER = _RELEASE - timedelta(days=1)


@pytest.mark.parametrize(
    ("sources", "serving", "after", "fresh"),
    [
        pytest.param((_DFO,), _RELEASE, timedelta(days=6), True, id="dfo-within-7-days"),
        pytest.param((_DFO,), _RELEASE, timedelta(days=7), False, id="dfo-at-7-days"),
        pytest.param((_DFO,), _LATER, timedelta(minutes=1), False, id="dfo-later-release"),
        pytest.param((_DFO,), _EARLIER, timedelta(days=1), True, id="dfo-earlier-release"),
        pytest.param((_DATED,), _LATER, timedelta(hours=23), True, id="dated-within-a-day"),
        pytest.param((_DATED,), _RELEASE, timedelta(days=8), False, id="dated-eight-days"),
        pytest.param((_AGED,), _RELEASE, timedelta(hours=24), False, id="aged-at-a-day"),
        pytest.param((_DFO, _DATED), _RELEASE, timedelta(days=2), False, id="mixed-base-window"),
        pytest.param((), _LATER, timedelta(hours=23), True, id="no-source-within-a-day"),
        pytest.param((), _RELEASE, timedelta(days=2), False, id="no-source-after-a-day"),
    ],
)
def test_every_source_must_be_fresh(sources, serving, after, fresh):
    assert (
        head_is_fresh(_OBSERVED, sources, serving_release_read_at=serving, now=_READ + after)
        is fresh
    )


def test_a_head_with_no_observation_is_never_fresh():
    assert not head_is_fresh(None, (_DFO,), serving_release_read_at=_RELEASE, now=_READ)
