"""The refresh a refill queues for each derived frame computed from the version it refilled
(`operations.derived_facts_refresh`), over `LiveRootSource` and the real doors and stores:
`test_analysis_stored_roots`'s fixture, a cut root whose frame-layout file's facts a render
deferred."""

from __future__ import annotations

import dataclasses
import logging
from typing import Any

import pytest

import datasets_api.analysis_roots as analysis_roots
import datasets_api.operations.derived_facts_refresh as refresh
from datasets_api.analysis import derived_facts_stamp
from datasets_api.current import DefinitionDeps
from datasets_api.manifest_models import deferred_move_facts
from datasets_api.move_facts import facts_stamp
from datasets_api.operations.move_facts_refill import (
    RefillOutcome,
    RefillTarget,
    refill_move_facts,
)
from datasets_api.recipe_store import LiveRecipeStore

from .test_analysis_cut_sums import _code_index
from .test_analysis_stored_roots import (
    _derived,
    _evaluations,
    _pair_link,
    _post,
    _Rig,
    _root_link,
    _states_one_record,
    _store_link,
)

_LOGGER = "datasets_api.operations.derived_facts_refresh"


def _captured(monkeypatch: pytest.MonkeyPatch) -> list[DefinitionDeps]:
    """The retrieval deps of every `LiveRootSource` a request builds from here on."""
    seen: list[DefinitionDeps] = []
    init = analysis_roots.LiveRootSource.__init__

    def capturing(self: Any, *, deps: DefinitionDeps, **kwargs: Any) -> None:
        seen.append(deps)
        init(self, deps=deps, **kwargs)

    monkeypatch.setattr(analysis_roots.LiveRootSource, "__init__", capturing)
    return seen


def _deferred_root(rig: _Rig) -> dict[str, Any]:
    """Store a deferred read of the cut file's facts on its link, as a render that skipped them
    does, and return the link as it was."""
    root = _root_link(rig)
    _store_link(
        rig,
        root,
        deferred_move_facts(
            artifact_digest=root["artifact_digest"],
            stamp=facts_stamp(_code_index()),
            attempts=0,
            graph=False,
        ),
    )
    return root


def _refresh_rows(rig: _Rig) -> list[dict[str, Any]]:
    """The request identity of each refresh operation on record."""
    with rig.store.transaction() as tx:
        rows = tx.fetch_all("SELECT request_identity FROM datasets.operation", ())
    return [
        dict(row["request_identity"])
        for row in rows
        if refresh.REFRESH_MARKER in row["request_identity"]
    ]


def _outcomes(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage().split()[1]
        for record in caplog.records
        if record.name == _LOGGER and record.getMessage().startswith("datasets_derived_facts")
    ]


def test_a_refill_refreshes_each_derived_frame_computed_from_its_version(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A pair computed while its root's facts were deferred records them unknown. The refill
    that reads the root's facts queues one refresh of the pair; until it runs the GET states the
    record as it was. The refresh computes the pair again, so the GET states the facts a repeat
    states, and the repeat, finding the record standing, computes nothing."""
    caplog.set_level(logging.INFO, logger=_LOGGER)
    rig = _Rig(monkeypatch)
    seen = _captured(monkeypatch)
    root = _deferred_root(rig)
    first = _post(rig)
    stale = _states_one_record(rig, first)
    assert stale is not None and stale["dimensionless"] is None
    member = first.json()["ref"]["members"][0]
    pair = {"subject_id": member["spec"]["spec_id"], "content_version": member["content_version"]}
    deps = dataclasses.replace(seen[-1], recipe_reader=LiveRecipeStore(store=rig.store))
    stamp = derived_facts_stamp(deps.code_index)

    refilled = refill_move_facts(
        subject_id=rig.spec_id,
        content_version=rig.cut,
        target=RefillTarget(
            rendering_key=root["rendering_key"],
            artifact_digest=root["artifact_digest"],
            stamp=facts_stamp(deps.code_index),
        ),
        deps=deps,
        final=False,
    )

    assert refilled is RefillOutcome.STORED
    assert _root_link(rig)["move_facts"]["facts"]["dimensionless"] is False
    assert _refresh_rows(rig) == [{**pair, refresh.REFRESH_MARKER: stamp}]
    assert _outcomes(caplog) == ["outcome=queued"]
    assert _derived(rig, member).json()["move_facts"] == stale

    outcome = refresh.refresh_derived_facts(**pair, stamp=stamp, deps=deps)

    assert outcome is refresh.RefreshOutcome.REFRESHED
    assert _outcomes(caplog)[-1] == "outcome=refreshed"
    fresh = _derived(rig, member).json()["move_facts"]
    assert fresh["dimensionless"] is False
    evaluations = _evaluations(monkeypatch)
    assert _states_one_record(rig, _post(rig)) == fresh
    assert evaluations == []


def test_the_refresh_queue_dedupes_by_pair_and_stops_at_its_cap(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A pair already queued shares its live row, logged `live`; a pair past the cap is left,
    logged `over_cap`, and queues nothing."""
    caplog.set_level(logging.INFO, logger=_LOGGER)
    rig = _Rig(monkeypatch)
    seen = _captured(monkeypatch)
    assert _post(rig).status_code == 200
    deps = seen[-1]

    refresh.queue_derived_refreshes(deps, spec_id=rig.spec_id, content_version=rig.cut)
    refresh.queue_derived_refreshes(deps, spec_id=rig.spec_id, content_version=rig.cut)
    monkeypatch.setattr(refresh, "REFRESH_MAX_PAIRS", 0)
    with rig.store.transaction() as tx:
        tx.execute("DELETE FROM datasets.operation", ())
    refresh.queue_derived_refreshes(deps, spec_id=rig.spec_id, content_version=rig.cut)

    assert _outcomes(caplog) == ["outcome=queued", "outcome=live", "outcome=over_cap"]
    assert _refresh_rows(rig) == []


def test_a_refresh_of_a_frame_no_run_computed_writes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pair holding no recipe, as one a client published, computes nothing and its link is
    left as it is."""
    rig = _Rig(monkeypatch)
    seen = _captured(monkeypatch)
    first = _post(rig)
    member = first.json()["ref"]["members"][0]
    with rig.store.transaction() as tx:
        tx.execute("DELETE FROM datasets.frame_recipe", ())
    link = _pair_link(rig, member)
    deps = dataclasses.replace(seen[-1], recipe_reader=LiveRecipeStore(store=rig.store))

    outcome = refresh.refresh_derived_facts(
        subject_id=member["spec"]["spec_id"],
        content_version=member["content_version"],
        stamp=derived_facts_stamp(deps.code_index),
        deps=deps,
    )

    assert outcome is refresh.RefreshOutcome.NO_RECIPE
    assert _pair_link(rig, member) == link
