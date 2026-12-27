"""Rank partitions and unchanged recipe IDs through the legacy analysis route."""

from __future__ import annotations

from tests.apis.datasets.analysis.runner.test_analysis_rank_partition import (
    _rank,
)
from tests.apis.datasets.test_analysis_summed_roots import _aggregate
from tests.apis.datasets.test_legacy_analysis_summed_roots import _post, _rig


def test_a_partition_naming_a_ranked_column_refuses() -> None:
    client, _, root = _rig(sole=True)

    response = _post(client, _rank(root, rank_by=["recipient"], partition_by=["recipient"]))

    assert response.status_code == 422, response.text
    assert response.json()["code"] == "op_spec_invalid"


def test_an_aggregate_and_rank_setting_no_new_parameter_keep_their_recipe_ids() -> None:
    """A rank over an aggregate that sets neither `partition_by` nor `allow_sparse_breakdowns`
    leaves both out of its op-spec preimages (`HASHED_WHEN_SET`), so its ids are `_RANK_IDS`."""
    client, _, root = _rig(sole=True)
    tree = _rank(_aggregate(root, group_by=["recipient", "time_period"]), rank_by=["recipient"])

    response = _post(client, tree)

    assert response.status_code == 200, response.text
    (member,) = response.json()["ref"]["members"]
    assert (member["spec"], member["content_version"]) == _RANK_IDS


_RANK_IDS = (
    {
        "spec_id": "ops_87564ef560c1d9ace7e0a17c6269c1ed",
        "recipe": {
            "normal_form_hash": "rnf_6631d4431b29d528ac56a82cfe662fce",
            "replay_key": "rpk_10763a1114d9b803f931c5017522d0e2",
        },
    },
    "ocv_d07a518591d2def5fb3303e18acbb727",
)
