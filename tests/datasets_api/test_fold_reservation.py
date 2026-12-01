"""Every groupby fold on a process with a ledger runs under a reservation priced for it.

The byte ledger prices a fold where a render folds (`pricing.stored_render_charge`), so a
collapse (`render._reshape_groupby_collapse`) must run inside a reservation whose price included
it: a render from a stored frame (`current._render_read_frame`, kind `render`), a
verification's in-memory rendering (`current.render_unstored`, kind `verification`), or a
maintenance task's serial hold (kind `serial`). Recipe replay renders nothing, so no serial path
reaches a collapse today. `datasets-maintenance backfill-frame-summed` folds on a process that
builds no ledger, one version at a time.
"""

from __future__ import annotations

import pytest

from artifact_store import LiveArtifactInventory
from datasets_api import render
from datasets_api.config import DatasetsBuildSettings
from datasets_api.ledger import held_reservation
from datasets_api.recipe_store import LiveRecipeStore
from datasets_api.version_store import LiveVersionLister

from ._deps_doubles import settings_with
from ._version_record_store import FakeVersionRecordDatasetStore
from .test_definition_door import _client
from .test_definition_door_groupby_collapse import (
    _hierarchical_code_index,
    _RenderableArtifactStore,
)
from .test_serve_groupby_collapse import (
    _coverage_service,
    _graph,
    _mint,
    _sdmx_transport,
    _spec_id_and_sidecar,
)

_BARE = {"format": "parquet", "bundle": False, "layout": "frame"}
_STAT_VARS_SUM = {"by": ["time_period"], "op": "sum"}


def test_every_collapse_runs_under_a_reservation_that_priced_its_fold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A verification renders a root's groupby in memory, and a run renders it from the stored
    frame. Each collapse finds the reservation of its render held."""
    held: list[str | None] = []
    collapse = render._reshape_groupby_collapse

    def recorded(*args, **kwargs):
        reservation = held_reservation()
        held.append(None if reservation is None else reservation.kind)
        return collapse(*args, **kwargs)

    monkeypatch.setattr(render, "_reshape_groupby_collapse", recorded)
    store = FakeVersionRecordDatasetStore()
    client = _client(
        graph=_graph(),
        sdmx_transport=_sdmx_transport(),
        version_store=store,
        artifact_store=_RenderableArtifactStore(inventory=LiveArtifactInventory(store=store)),
        code_index=_hierarchical_code_index(),
        coverage=_coverage_service(),
        recipe_store=LiveRecipeStore(store=store),
        version_lister=LiveVersionLister(store=store),
        settings=settings_with(
            DatasetsBuildSettings.from_env(), update={"verify_principal": "probe-secret"}
        ),
    )
    spec_id, sidecar = _spec_id_and_sidecar()
    raw = _mint(client, spec_id=spec_id, sidecar=sidecar, options=_BARE)["content_version"]
    root = {
        "spec_id": spec_id,
        "content_version": raw,
        "rendering": {"columns": [], "groupby": _STAT_VARS_SUM},
    }
    tree = {
        "verb": "aggregate",
        "arguments": {"aggregation": "sum", "group_by": ["stat_var"]},
        "inputs": {"data": root},
    }
    probe = {"x-dfo-principal": "probe-secret"}

    verified = client.post(
        "/api/datasets/analysis", json={"tree": tree, "verify": True}, headers=probe
    )
    ran = client.post("/api/datasets/analysis", json={"tree": tree})

    assert (verified.status_code, ran.status_code) == (200, 200), (verified.text, ran.text)
    assert set(held) == {"verification", "render"}
