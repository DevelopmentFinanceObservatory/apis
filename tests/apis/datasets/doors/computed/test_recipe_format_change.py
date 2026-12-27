"""A stored recipe recorded before a render format change, read as a derived root after it:
its root re-renders in the current format (`versions.RENDER_FORMAT`) and the analysis answers.
The replay key names the root's dataset version, so the run replays to the stored pair when
its output is the same and gives up the key when it differs (`analysis._replayed`)."""

from __future__ import annotations

from typing import Any

import pytest

from dfo_apis.datasets.analysis.roots import frame_refs
from dfo_apis.datasets.versions.storage import version_store
from dfo_apis.datasets.wire.records import versions
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore
from tests.apis.datasets.test_analysis_summed_roots import _aggregate
from tests.apis.datasets.test_legacy_analysis_summed_roots import _filter, _post, _rig

_EARLIER_FORMAT = "axis_dcid"
"""The render format frame-layout files were written in before `RENDER_FORMAT`."""


def _frame_layout_keys(store: FakeVersionRecordDatasetStore) -> set[str]:
    """The link keys of every frame-layout file the store holds."""
    with store.transaction() as tx:
        rows = tx.fetch_all("SELECT rendering, rendering_key FROM datasets.version_artifact")
    return {row["rendering_key"] for row in rows if versions.holds_frame_cells(row["rendering"])}


def _keys_under(store: FakeVersionRecordDatasetStore, render_format: str) -> set[str]:
    with store.transaction() as tx:
        rows = tx.fetch_all("SELECT rendering FROM datasets.version_artifact")
    return {
        version_store.rendering_key_under(
            row["rendering"],
            None,
            render_format=render_format,
            sum_rule=versions.SUM_RULE,
            party_roles=None,
        )
        for row in rows
        if versions.holds_frame_cells(row["rendering"])
    }


@pytest.mark.parametrize("columns", [["recipient_type"], []])
def test_a_recipe_recorded_under_an_earlier_format_replays_in_the_current_one(
    monkeypatch: pytest.MonkeyPatch, columns: list[str]
) -> None:
    """A root with `columns` reads a frame-layout file, which renders again in the current
    format. One without reads its version's stored frame, which names no format."""
    client, store, root = _rig()
    with monkeypatch.context() as earlier:
        for module in (versions, version_store, frame_refs):
            earlier.setattr(module, "RENDER_FORMAT", _EARLIER_FORMAT)
        stored = _post(
            client,
            _aggregate(
                {**root, "rendering": {"columns": columns}}, group_by=["recipient", "stat_var"]
            ),
        )
    assert stored.status_code == 200, stored.text
    summary: dict[str, Any] = stored.json()["summary"]
    before = _frame_layout_keys(store)

    replayed = _post(
        client,
        _filter({"spec_id": summary["spec_id"], "content_version": summary["content_version"]}),
    )

    assert replayed.status_code == 200, replayed.text
    rendered = _frame_layout_keys(store) - before
    assert bool(rendered) is bool(columns)
    assert rendered <= _keys_under(store, versions.RENDER_FORMAT)
