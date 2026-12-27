"""Rollback coverage for the version 1 Dataset and Presentation doors."""

from __future__ import annotations

import pytest

from tests._json_fields import json_fields
from tests.apis.datasets._analysis_doubles import (
    Stores,
)
from tests.apis.datasets.analysis.runner.test_normalise_recipes import (
    _ROUTE_WRITES,
    _hold_aid,
    _inner_anchored,
    _routed_after,
)
from tests.apis.datasets.doors.computed.test_legacy_recipe_door import _Deps as _DoorDeps
from tests.apis.datasets.doors.computed.test_recipe_door import _AUTH_HEADERS as _DOOR_HEADERS
from tests.apis.datasets.doors.computed.test_recipe_door import (
    _CONTENT_VERSION as _DOOR_CONTENT_VERSION,
)
from tests.apis.datasets.doors.computed.test_recipe_door import _SPEC_ID as _DOOR_SPEC_ID


@pytest.mark.parametrize("fence", [False, True])
@pytest.mark.parametrize("route", ["publish", "recipe"])
def test_a_written_recipe_whose_hoist_moves_its_period_is_kept_at_version_1(
    route: str, fence: bool, caplog: pytest.LogCaptureFixture
):
    """A version 1 recipe whose anchor hoist changes the roots its latest period is taken over,
    which the sweep writes only under `--allow-moved-periods`, is stored as sent by a publish
    and by the recipe route, logged with `periods_moved`. With the write fence on it is
    refused naming that reason, and nothing is written."""
    stores = Stores()
    _hold_aid(stores)
    routed = _routed_after(stores, _ROUTE_WRITES["rolling-over-derived-rolling"])
    # A posted recipe states no `left_out`, which only the run computing the frame derives.
    legacy = {
        key: value for key, value in _inner_anchored(routed, [0]).items() if key != "left_out"
    }
    if route == "publish":
        pair = (_DOOR_SPEC_ID, _DOOR_CONTENT_VERSION)
    else:
        pair = (routed["subject_id"], routed["content_version"])
    # The route's own row would stand as the stored twin of the write.
    with stores.store.transaction() as tx:
        tx.execute(
            "DELETE FROM datasets.frame_recipe WHERE subject_id = %s AND content_version = %s",
            (routed["subject_id"], routed["content_version"]),
        )
    door = _DoorDeps(store=stores.store, write_fence=fence)
    client = door.client()

    with caplog.at_level("WARNING"):
        if route == "publish":
            response = door.publish(client, recipe=legacy)
        else:
            response = client.put(
                f"/api/datasets/frames/{pair[0]}/{pair[1]}/recipe",
                json=legacy,
                headers=_DOOR_HEADERS,
            )

    stored = door.recipe_store.read_recipe(spec_id=pair[0], content_version=pair[1])
    if fence:
        assert (response.status_code, response.json()["code"]) == (400, "request_invalid")
        assert "periods_moved" in response.json()["detail"], response.text
        assert stored is None
        assert (stores.snapshot_reader.read_version(*pair) is None) is (route == "publish")
        return
    assert response.status_code == 200, response.text
    assert stored is not None
    assert stored.body["schema_version"] == 1
    assert (stored.normal_form_hash, stored.replay_key) == (
        legacy["normal_form_hash"],
        legacy["replay_key"],
    )
    (logged,) = [
        line
        for line in json_fields(caplog, "event")
        if line["event"] == "datasets_recipe_stored_unnormalised"
    ]
    assert (logged["reasons"], logged["route"]) == (["periods_moved"], route)
