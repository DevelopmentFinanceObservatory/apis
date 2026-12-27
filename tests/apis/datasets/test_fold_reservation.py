"""Every groupby fold on a process with a ledger runs under a reservation priced for it.

The byte ledger prices a fold where a render folds (`pricing.stored_render_charge`), so a
collapse (`render._reshape_groupby_collapse`) must run inside a reservation whose price included
it: a render from a stored frame (`current._render_read_frame`, kind `render`), a
verification's in-memory rendering (`current.render_unstored`, kind `verification`), or a
maintenance task's serial hold (kind `serial`). Recipe replay renders nothing, so no serial path
reaches a collapse today. `datasets-maintenance backfill-frame-summed` folds on a process that
builds no ledger, one version at a time.

Folds are admitted by their reservations alone: a fold whose charge does not fit beside another
fold's waits at its reservation and answers retryable 503 when the wait ends.
"""

from __future__ import annotations

import contextvars
import threading

import pytest

from dfo_apis.datasets.admission.ledger import held_reservation
from dfo_apis.datasets.analysis.recipes.store import LiveRecipeStore
from dfo_apis.datasets.render import reshape as render
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.versions.storage.version_lister import LiveVersionLister
from dfo_apis.stores.artifacts.inventory import LiveArtifactInventory
from tests.apis.datasets._deps_doubles import settings_with
from tests.apis.datasets._groupby_doubles import (
    _coverage_service,
    _graph,
    _sdmx_transport,
    _spec_id_and_sidecar,
)
from tests.apis.datasets._groupby_index_doubles import _hierarchical_code_index
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore
from tests.apis.datasets.doors.minting.test_definition_door import _client
from tests.apis.datasets.doors.minting.test_definition_door_groupby_collapse import (
    _RenderableArtifactStore,
)
from tests.apis.datasets.serving.reads.test_serve_groupby_collapse import _mint

_BARE = {"format": "parquet", "bundle": False, "layout": "frame"}
_STAT_VARS_SUM = {"by": ["time_period"], "op": "sum"}
_MIB = 2**20


def test_every_collapse_runs_under_a_reservation_that_priced_its_fold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A verification renders a root's groupby in memory, and a run renders it from the stored
    frame. Each collapse finds the reservation of its render held."""
    held: list[str | None] = []
    collapse = render.reshape_groupby_collapse

    def recorded(*args, **kwargs):
        reservation = held_reservation()
        held.append(None if reservation is None else reservation.kind)
        return collapse(*args, **kwargs)

    monkeypatch.setattr(render, "reshape_groupby_collapse", recorded)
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


def test_a_fold_that_does_not_fit_beside_another_waits_at_its_reservation_and_answers_503(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On a ledger with room for one render that folds, a second groupby render of the same
    version waits at its reservation while the first folds, answers retryable 503 when its wait
    ends without folding, and renders once the first has finished."""
    settings = settings_with(
        DatasetsBuildSettings.from_env(),
        update={
            "materialise_budget_bytes": 150 * _MIB,
            "materialise_studio_reserve_bytes": 0,
            "materialise_build_charge_bytes": 100 * _MIB,
            "materialise_flat_charge_bytes": 100 * _MIB,
            "materialise_background_cap_bytes": 100 * _MIB,
            "materialise_wait_seconds": 0.2,
        },
    )
    entered, gate = threading.Event(), threading.Event()
    folds: list[str | None] = []
    collapse = render.reshape_groupby_collapse

    def held_open(*args, **kwargs):
        reservation = held_reservation()
        folds.append(None if reservation is None else reservation.kind)
        if len(folds) == 1:
            entered.set()
            assert gate.wait(timeout=10), "the test never let the first fold finish"
        return collapse(*args, **kwargs)

    monkeypatch.setattr(render, "reshape_groupby_collapse", held_open)
    store = FakeVersionRecordDatasetStore()
    client = _client(
        graph=_graph(),
        sdmx_transport=_sdmx_transport(),
        version_store=store,
        artifact_store=_RenderableArtifactStore(inventory=LiveArtifactInventory(store=store)),
        code_index=_hierarchical_code_index(),
        coverage=_coverage_service(),
        settings=settings,
    )
    spec_id, sidecar = _spec_id_and_sidecar()
    _mint(client, spec_id=spec_id, sidecar=sidecar, options={"bundle": False})

    def body(by: str) -> dict:
        return {
            "schema_version": 1,
            "input": {"kind": "spec_id", "spec_id": spec_id, "definition": sidecar},
            "options": {"bundle": False, "groupby": {"by": [by], "op": "sum"}},
        }

    first: list = []
    thread = threading.Thread(
        target=contextvars.copy_context().run,
        args=(lambda: first.append(client.post("/api/datasets", json=body("recipient"))),),
    )
    thread.start()
    assert entered.wait(timeout=10), "the first render never reached its fold"
    queued = client.post("/api/datasets", json=body("time_period"))
    folds_while_held = len(folds)
    gate.set()
    thread.join(timeout=10)
    retried = client.post("/api/datasets", json=body("time_period"))

    assert queued.status_code == 503, queued.text
    assert (queued.json()["code"], queued.json()["retryable"]) == ("service_unavailable", True)
    assert folds_while_held == 1
    assert first[0].status_code == 200, first[0].text
    assert retried.status_code == 200, retried.text
    assert folds == ["render", "render"]
