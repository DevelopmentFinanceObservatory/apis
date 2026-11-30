"""Two instances replaying one narrowed card at once against a real Postgres, each run on its
own connection (`_replay_cases.replay_twice_at_once`). Skipped unless
DFO_DATASET_STORE_LIVE_DSN is set, as `tests/dataset_store/test_live.py` is."""

from __future__ import annotations

import pytest

from dataset_store import LiveDatasetStore
from tests.dataset_store.live_database import live_database  # noqa: F401  (a fixture)
from tests.dataset_store.test_live import _DSN, _pool

from ._analysis_doubles import Stores
from ._replay_cases import replay_twice_at_once

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(
        not _DSN, reason="set DFO_DATASET_STORE_LIVE_DSN to run live dataset_store tests"
    ),
]


def test_two_instances_replaying_one_narrowed_card_at_once_store_one_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool = _pool(size=4)
    try:
        replay_twice_at_once(Stores(LiveDatasetStore(connections=pool)), monkeypatch)
    finally:
        pool.close_all()
