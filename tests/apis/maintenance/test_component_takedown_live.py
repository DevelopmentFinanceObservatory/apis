"""Takedown reaches components and parent pages when a writer is in flight."""

from __future__ import annotations

import os

import pytest

from dfo_apis.datasets.serving.builds import keeping
from dfo_apis.datasets.serving.builds.takedown import take_down
from dfo_apis.presentation.components import write
from dfo_apis.presentation.components.withdraw import withdraw_drawn_on
from dfo_apis.presentation.components.write import Edit, PageItem, recover_component_writes
from dfo_apis.presentation.store.v2_components import Owner
from dfo_apis.stores.artifacts.store import Tier
from tests.apis.datasets import test_component_retention_live as dataset_fixtures
from tests.apis.datasets.test_component_retention_live import (
    _DATASET,
    _DERIVED,
    _INPUT,
    _OTHER,
    _counts,
    _holders,
)
from tests.apis.presentation.components import test_component_write_crash_live as writer_fixtures
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    live_database,  # noqa: F401 (fixture)
)

copies = dataset_fixtures.copies
store = dataset_fixtures.store
presentation = writer_fixtures.presentation

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(
        not SERVER_DSN or not os.environ.get("DFO_PRESENTATION_STORE_LIVE_DSN"),
        reason="set both live store DSNs",
    ),
]

_SOURCE = writer_fixtures._SOURCE
_write = writer_fixtures._write


def _takedown(store, copies, presentation):
    outcome = take_down(
        store,
        {Tier.working: copies.source, Tier.pinned: copies.target},
        version_id=_INPUT,
        reason="withdrawn",
        withdrawn_by="operator",
    )
    versions = [*outcome.withdrawn, *outcome.already]
    assert set(versions) == {_INPUT, _DERIVED}
    return withdraw_drawn_on(
        presentation=presentation,
        datasets=store,
        versions=versions,
        cause=f"takedown:{_INPUT}",
        by="operator",
    )


def test_takedown_withdraws_history_but_leaves_a_separate_clean_card(presentation, store, copies):
    source = _SOURCE.model_copy(update={"cite": None, "counts": ()})
    original = _write(presentation, store, copies, source)
    edited = _write(
        presentation,
        store,
        copies,
        writer_fixtures._patch(
            original,
            editing_state=source.editing_state,
            source_dataset=_DATASET,
            source_version=_OTHER,
        ),
    )
    assert edited.revision > original.revision
    assert ("component", original.component_id) in _holders(store, _OTHER)
    clean = _write(
        presentation,
        store,
        copies,
        source.model_copy(update={"dedup_key": "independent", "source_version": _OTHER}),
    )
    for _ in range(2):
        impact = _takedown(store, copies, presentation)
        assert not impact.failed
        assert impact.components == (original.component_id,)
    assert writer_fixtures._component(presentation, original.component_id)["withdrawn_at"]
    assert writer_fixtures._component(presentation, clean.component_id)["withdrawn_at"] is None
    assert _holders(store, _OTHER) == {("component", clean.component_id)}


def test_takedown_reaches_derived_guest_and_tokenless_draws_and_tags_parent_pages(
    presentation, store, copies
):
    account = _write(presentation, store, copies, _SOURCE)
    guest = _write(
        presentation,
        store,
        copies,
        _SOURCE.model_copy(
            update={
                "actor_key": "guest:visitor",
                "owner": Owner(kind="guest", subject="visitor"),
                "cite": None,
                "counts": (),
            }
        ),
    )
    tokenless = _write(
        presentation,
        store,
        copies,
        _SOURCE.model_copy(
            update={
                "actor_key": "mcp:ip",
                "owner": None,
                "address_key": "ip",
                "cite": None,
                "counts": (),
            }
        ),
    )
    page = _write(
        presentation,
        store,
        copies,
        Edit(
            actor_key="user:account",
            dedup_key="snapshot",
            owner=_SOURCE.owner,
            editing_state={"kind": "page", "items": [account.component_id]},
            items=(
                PageItem(
                    id=account.component_id,
                    revision=account.revision,
                    frame_spec_id=_DATASET,
                    frame_content_version=_DERIVED,
                ),
            ),
            versions=(_DERIVED,),
        ),
    )
    component_ids = {row.component_id for row in (account, guest, tokenless)}
    impact = _takedown(store, copies, presentation)
    assert set(impact.components) == component_ids
    assert impact.pages == (page.component_id,)
    assert set(impact.tags) == {_INPUT, _DERIVED, page.component_id, *component_ids}
    assert _takedown(store, copies, presentation) == impact
    assert writer_fixtures._component(presentation, page.component_id)["withdrawn_at"] is None
    with presentation.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT component_id, released_at, purge_tags FROM presentation.component_withdrawal"
        )
    assert {row["component_id"] for row in rows} == component_ids
    assert all(row["released_at"] is not None for row in rows)
    saved = next(row for row in rows if row["component_id"] == account.component_id)
    assert page.component_id in saved["purge_tags"]


@pytest.mark.parametrize(
    "stage", ["before_reserve", "after_reserve", "after_commit", "interrupted"]
)
def test_writers_racing_takedown_cannot_acknowledge_a_citation(
    presentation, store, copies, monkeypatch, stage
):
    commit = write._commit_batch

    def parked_commit(*args):
        if stage == "after_reserve":
            assert _takedown(store, copies, presentation).components == ()
            return commit(*args)
        result = commit(*args)
        if stage == "interrupted":
            raise writer_fixtures.WriterStopped
        assert len(_takedown(store, copies, presentation).components) == 1
        return result

    if stage == "before_reserve":
        _takedown(store, copies, presentation)
    else:
        monkeypatch.setattr(write, "_commit_batch", parked_commit)
    if stage == "interrupted":
        with pytest.raises(writer_fixtures.WriterStopped):
            _write(presentation, store, copies, _SOURCE)
        assert len(_takedown(store, copies, presentation).components) == 1
        assert recover_component_writes(presentation=presentation, datasets=store).settled == 1
    else:
        with pytest.raises(keeping.VersionWithdrawn):
            _write(presentation, store, copies, _SOURCE)
    with presentation.transaction() as tx:
        rows = tx.fetch_all("SELECT withdrawn_at FROM presentation.v2_component")
    assert len(rows) == (0 if stage == "before_reserve" else 1)
    assert all(row["withdrawn_at"] is not None for row in rows)
    assert _counts(store).get(("account", "cite"), 0) == (0 if stage == "before_reserve" else 1)


def test_command_repeats_the_same_dataset_tag_purge_on_a_takedown_rerun(
    presentation, store, copies, monkeypatch, capsys
):
    from types import SimpleNamespace

    from dfo_apis.maintenance import upkeep
    from dfo_apis.stores.database.pinned_map import PinnedMapping, insert_pinned_mapping

    legacy = "cv_" + "f" * 32
    with store.transaction() as tx:
        insert_pinned_mapping(tx, PinnedMapping(_DATASET, legacy, _DATASET, _DERIVED, "rows_equal"))
    card = _write(presentation, store, copies, _SOURCE)

    class Artifacts:
        def __init__(self, **kwargs):
            pass

        def named_objects(self, tier):
            return copies.source if tier == Tier.working else copies.target

    seen = []

    def purge(tags, *, config):
        seen.append(tags)
        return len(tags)

    monkeypatch.setenv("DFO_TAKEDOWN_COMPONENTS", "true")
    monkeypatch.setenv("DFO_EDGE_PURGE_DATASET_FILES", "true")
    monkeypatch.setenv("CLOUDFLARE_ZONE_ID", "a" * 32)
    monkeypatch.setenv("CLOUDFLARE_PURGE_API_TOKEN", "local-test-token")
    monkeypatch.setattr(
        upkeep,
        "MaintenanceSettings",
        lambda: SimpleNamespace(
            artifact_bucket_working="working",
            artifact_bucket_pinned="pinned",
        ),
    )
    monkeypatch.setattr(upkeep, "shared_pool", lambda: store.connections)
    monkeypatch.setattr(upkeep, "close_shared_pool", lambda: None)
    monkeypatch.setattr(upkeep, "presentation_shared_pool", lambda: presentation.connections)
    monkeypatch.setattr(upkeep, "close_presentation_pool", lambda: None)
    monkeypatch.setattr(upkeep, "LiveArtifactStore", Artifacts)
    monkeypatch.setattr(upkeep, "purge_dataset_files", purge)
    for _ in range(2):
        result = upkeep.takedown_command(
            version=_INPUT, reason="withdrawn", by="operator", replaced_by=None
        )
        assert result in {0, upkeep.TAKEDOWN_WITHDRAWING}
    assert seen == [[legacy], [legacy]]
    result = capsys.readouterr().out
    assert card.component_id in result
    assert "purge_tags" in result


def test_operator_withdraw_finishes_once_and_uses_its_own_audit_tags(
    presentation, store, copies, monkeypatch, capsys
):
    from dfo_apis.maintenance import upkeep

    card = _write(presentation, store, copies, _SOURCE)
    monkeypatch.setenv("DFO_TAKEDOWN_COMPONENTS", "true")
    monkeypatch.setattr(upkeep, "shared_pool", lambda: store.connections)
    monkeypatch.setattr(upkeep, "close_shared_pool", lambda: None)
    monkeypatch.setattr(upkeep, "presentation_shared_pool", lambda: presentation.connections)
    monkeypatch.setattr(upkeep, "close_presentation_pool", lambda: None)
    for _ in range(2):
        assert (
            upkeep.withdraw_component_command(
                component_id=card.component_id, reason="owner requested", by="operator"
            )
            == 0
        )
    with presentation.transaction() as tx:
        events = tx.fetch_all("SELECT cause, released_at FROM presentation.component_withdrawal")
    assert len(events) == 1
    assert events[0]["cause"] == "admin:owner requested"
    assert events[0]["released_at"] is not None
    assert card.component_id in capsys.readouterr().out
