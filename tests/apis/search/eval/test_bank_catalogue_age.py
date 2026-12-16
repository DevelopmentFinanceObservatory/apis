"""Both stale warnings and walk-table eligibility follow the recorded day."""

from datetime import timedelta
from unittest.mock import patch

from dfo_apis.search.eval.bank_cli import fixed_day
from dfo_data_tools.indexes.origin_catalogue.serving import catalogue
from dfo_data_tools.indexes.origin_catalogue.serving.artifact import candidate_catalogue
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import STALE_AFTER
from tests.data_tools.indexes.origin_catalogue.support import BUILT_AT, encode_sample


def test_replay_preserves_catalogue_age_across_the_stale_boundary():
    snapshot = candidate_catalogue(encode_sample(), un_system_enabled=True)
    last_fresh = (BUILT_AT + STALE_AFTER).date()
    # Hold the independent ingestion check constant while advancing only age.
    with (
        patch.object(catalogue, "release_walk_current", return_value=True),
        fixed_day(last_fresh + timedelta(days=1)),
    ):
        assert snapshot.is_stale()
        assert not snapshot.walk_current()
        with fixed_day(last_fresh):
            assert not snapshot.is_stale()
            assert snapshot.walk_current()
        assert snapshot.is_stale()
