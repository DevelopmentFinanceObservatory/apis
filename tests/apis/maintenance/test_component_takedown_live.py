"""Takedown reaches components and parent pages when a writer is in flight."""

from __future__ import annotations

import hashlib
import os
from dataclasses import replace

import pytest

from dfo_apis.datasets.serving.builds import component_retention, keeping
from dfo_apis.datasets.serving.builds.takedown import take_down
from dfo_apis.presentation.components import mapping, write
from dfo_apis.presentation.components.withdraw import withdraw_drawn_on
from dfo_apis.presentation.components.write import Edit, PageItem, recover_component_writes
from dfo_apis.presentation.store.shares import LiveShareStore
from dfo_apis.presentation.store.v2_components import Owner, fence_subject
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import v2_versions
from tests.apis.datasets import test_component_retention_live as dataset_fixtures
from tests.apis.datasets.serving.builds._support import grant_for
from tests.apis.datasets.test_component_retention_live import (
    _DATASET,
    _DERIVED,
    _INPUT,
    _OTHER,
    _counts,
    _holders,
)
from tests.apis.presentation.components import test_component_write_crash_live as writer_fixtures
from tests.apis.presentation.store import test_v2_component_map as map_fixtures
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
_SECOND_INPUT = "cv_" + "4" * 32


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


def _add_second_input(store, copies):
    name = f"{_SECOND_INPUT}/job_1.1/csv"
    data = (_SECOND_INPUT + "\n").encode()
    with copies.source.create(
        name, grant=grant_for(copies.source, name), content_type="text/csv"
    ) as sink:
        sink.write(data)
    with store.transaction() as tx:
        seed = v2_versions.get_version(tx, _INPUT)
        assert seed is not None
        v2_versions.insert_version(
            tx,
            replace(
                seed,
                version_id=_SECOND_INPUT,
                files={
                    "csv": v2_versions.RecordedFile(
                        name, len(data), hashlib.sha256(data).hexdigest()
                    )
                },
            ),
        )
        tx.execute(
            "UPDATE datasets.v2_version SET inputs = %s WHERE id = %s",
            ({"member": _INPUT, "second": _SECOND_INPUT}, _DERIVED),
        )


@pytest.mark.parametrize("transition", ["mapped-edit", "guest-move"])
@pytest.mark.parametrize("crash", [False, True])
@pytest.mark.parametrize("save_input", [False, True], ids=["orphan-input", "saved-input"])
def test_page_settles_surviving_holds_when_an_item_is_withdrawn_after_commit(
    presentation, store, copies, monkeypatch, transition, crash, save_input
):
    _add_second_input(store, copies)
    owner = Owner(kind="user", subject="account")
    survivor = _write(
        presentation,
        store,
        copies,
        _SOURCE.model_copy(update={"source_version": _OTHER, "cite": None, "counts": ()}),
    )
    survivor_ref = PageItem(
        id=survivor.component_id,
        revision=survivor.revision,
        frame_spec_id=_DATASET,
        frame_content_version=_OTHER,
    )
    survivor_refs = (survivor_ref,)
    roots = (_DERIVED, _OTHER)
    second_input_holders = set()
    if save_input:
        second = _write(
            presentation,
            store,
            copies,
            _SOURCE.model_copy(
                update={
                    "dedup_key": "saved-input",
                    "source_version": _SECOND_INPUT,
                    "cite": None,
                    "counts": (),
                }
            ),
        )
        survivor_refs += (
            PageItem(
                id=second.component_id,
                revision=second.revision,
                frame_spec_id=_DATASET,
                frame_content_version=_SECOND_INPUT,
            ),
        )
        roots += (_SECOND_INPUT,)
        second_input_holders.add(("component", second.component_id))
    old_id = "oldOneAb"
    if transition == "mapped-edit":
        map_fixtures._card_revision(presentation, 1, _DERIVED)
        map_fixtures._share(presentation, old_id)
        assert map_fixtures._map(presentation, store, copies).deferred == 0
        page_id = mapping.mapped_component_id(presentation, old_id)
        assert page_id is not None
        edit = Edit(
            actor_key="user:account",
            dedup_key="mapped-replacement",
            component_id=page_id,
            base_seq=1,
            owner=owner,
            expected_owner=owner,
            editing_state={"kind": "page", "items": [item.id for item in survivor_refs]},
            items=survivor_refs,
            versions=roots,
        )
    else:
        guest = Owner(kind="guest", subject="visitor")
        archived = _write(presentation, store, copies, _SOURCE)
        archived_ref = PageItem(
            id=archived.component_id,
            revision=archived.revision,
            frame_spec_id=_DATASET,
            frame_content_version=_DERIVED,
        )
        page = _write(
            presentation,
            store,
            copies,
            Edit(
                actor_key="guest:visitor",
                dedup_key="guest-snapshot",
                owner=guest,
                editing_state={
                    "kind": "page",
                    "items": [archived.component_id, *(item.id for item in survivor_refs)],
                },
                items=(archived_ref, *survivor_refs),
                versions=roots,
            ),
        )
        page_id = page.component_id
        with presentation.transaction() as tx:
            fence_subject(tx, guest, moved_to=owner)
        edit = Edit(
            actor_key="system:guest-move",
            dedup_key="page-move",
            component_id=page_id,
            base_seq=page.state_seq,
            operation="move",
            owner=owner,
            expected_owner=guest,
            versions=roots,
        )

    commit = write._commit_batch

    def withdraw_after_commit(*args):
        committed = commit(*args)
        impact = _takedown(store, copies, presentation)
        assert page_id in impact.pages and page_id not in impact.components
        if crash:
            raise writer_fixtures.WriterStopped
        return committed

    with monkeypatch.context() as patch:
        patch.setattr(write, "_commit_batch", withdraw_after_commit)
        if crash:
            with pytest.raises(writer_fixtures.WriterStopped):
                _write(presentation, store, copies, edit)
        else:
            assert _write(presentation, store, copies, edit).component_id == page_id
    if crash:
        repaired = recover_component_writes(presentation=presentation, datasets=store)
        assert repaired.settled == 1 and repaired.failed == 0
    assert _write(presentation, store, copies, edit).replayed
    assert recover_component_writes(presentation=presentation, datasets=store).settled == 0
    page_row = writer_fixtures._component(presentation, page_id)
    assert page_row["withdrawn_at"] is None and page_row["owner"] == owner.subject
    if transition == "mapped-edit":
        assert mapping.mapped_component_id(presentation, old_id) == page_id
        assert LiveShareStore(store=presentation).read_share(share_id=old_id).id == old_id
    assert _holders(store, _INPUT) == _holders(store, _DERIVED) == set()
    assert _holders(store, _OTHER) == {("component", page_id), ("component", survivor.component_id)}
    if save_input:
        second_input_holders.add(("component", page_id))
    assert _holders(store, _SECOND_INPUT) == second_input_holders
    with store.transaction() as tx:
        retained = tx.fetch_one(
            "SELECT drawn FROM datasets.component_hold WHERE component_id = %s", (page_id,)
        )
    assert retained == {"drawn": [_OTHER, _SECOND_INPUT] if save_input else [_OTHER]}


@pytest.mark.parametrize("mapped", [False, True], ids=["native", "mapped"])
@pytest.mark.parametrize("save_input", [False, True], ids=["orphan-input", "saved-input"])
def test_takedown_prunes_settled_page_holds(
    presentation, store, copies, monkeypatch, mapped, save_input
):
    _add_second_input(store, copies)
    roots = (_DERIVED, _OTHER, _SECOND_INPUT) if save_input else (_DERIVED, _OTHER)
    legacy = "oldOneAb"
    if mapped:
        for revision, version in enumerate(roots, start=1):
            map_fixtures._card_revision(presentation, revision, version)
            map_fixtures._share(
                presentation, legacy, revision=revision, card_revision=revision, version=version
            )
            assert map_fixtures._map(presentation, store, copies).deferred == 0
        page_id = mapping.mapped_component_id(presentation, legacy)
        assert page_id is not None
    else:
        page_id = _write(
            presentation,
            store,
            copies,
            Edit(
                actor_key="user:account",
                dedup_key="settled-page",
                owner=_SOURCE.owner,
                editing_state={"kind": "page"},
                versions=roots,
            ),
        ).component_id

    assert ("component", page_id) in _holders(store, _SECOND_INPUT)
    if mapped:

        def fail_reconciliation(*args, **kwargs):
            raise RuntimeError("reconciliation interrupted")

        with monkeypatch.context() as patch:
            patch.setattr(component_retention, "reconcile_page_holds", fail_reconciliation)
            assert _takedown(store, copies, presentation).failed == (page_id,)
        assert ("component", page_id) in _holders(store, _SECOND_INPUT)
    impact = _takedown(store, copies, presentation)
    assert page_id in impact.pages and not impact.failed
    assert _takedown(store, copies, presentation) == impact
    assert ("component", page_id) in _holders(store, _OTHER)
    assert (("component", page_id) in _holders(store, _SECOND_INPUT)) is save_input
    assert _holders(store, _INPUT) == _holders(store, _DERIVED) == set()
    assert writer_fixtures._component(presentation, page_id)["withdrawn_at"] is None
    if mapped:
        assert LiveShareStore(store=presentation).read_share(share_id=legacy).id == legacy


def test_takedown_preserves_a_pending_edit_hold(presentation, store, copies, monkeypatch):
    _add_second_input(store, copies)
    owner = _SOURCE.owner
    page = _write(
        presentation,
        store,
        copies,
        Edit(
            actor_key="user:account",
            dedup_key="settled-page",
            owner=owner,
            editing_state={"kind": "page"},
            versions=(_DERIVED, _OTHER),
        ),
    )
    commit = write._commit_batch

    def withdraw_before_commit(*args):
        impact = _takedown(store, copies, presentation)
        assert impact.pages == (page.component_id,) and not impact.failed
        (hold,) = _holders(store, _SECOND_INPUT)
        assert hold[0] == "component_attempt"
        return commit(*args)

    with monkeypatch.context() as patch:
        patch.setattr(write, "_commit_batch", withdraw_before_commit)
        _write(
            presentation,
            store,
            copies,
            Edit(
                actor_key="user:account",
                dedup_key="save-the-input",
                component_id=page.component_id,
                base_seq=page.state_seq,
                owner=owner,
                expected_owner=owner,
                editing_state={"kind": "page"},
                versions=(_OTHER, _SECOND_INPUT),
            ),
        )
    assert _holders(store, _SECOND_INPUT) == {("component", page.component_id)}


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


@pytest.mark.parametrize(
    ("components", "exit_code"),
    [("off", 4), ("on-with-the-edge-purge-off", 0)],
)
def test_a_takedown_exits_4_only_while_a_drawn_component_is_left_unwithdrawn(
    presentation, store, copies, monkeypatch, capsys, components, exit_code
):
    """A card draws on the version. With component takedown off, the run counts it, leaves it
    drawn and exits `TAKEDOWN_AFTERMATH_NOT_RUN`. With component takedown on and the edge purge
    off, as a deployment with no edge cache sets it, the run withdraws the card and exits 0."""
    import json
    from types import SimpleNamespace

    from dfo_apis.maintenance import upkeep

    _write(presentation, store, copies, _SOURCE)

    class Artifacts:
        def __init__(self, **kwargs):
            pass

        def named_objects(self, tier):
            return copies.source if tier == Tier.working else copies.target

    if components == "off":
        monkeypatch.delenv("DFO_TAKEDOWN_COMPONENTS", raising=False)
        monkeypatch.setenv("PRESENTATION_STORE_RUNTIME_DB_USER", "presentation-runtime")
    else:
        monkeypatch.setenv("DFO_TAKEDOWN_COMPONENTS", "true")
        monkeypatch.setenv("DFO_EDGE_PURGE_DATASET_FILES", "false")
    monkeypatch.setattr(
        upkeep,
        "MaintenanceSettings",
        lambda: SimpleNamespace(artifact_bucket_working="working", artifact_bucket_pinned="pinned"),
    )
    monkeypatch.setattr(upkeep, "shared_pool", lambda: store.connections)
    monkeypatch.setattr(upkeep, "close_shared_pool", lambda: None)
    monkeypatch.setattr(upkeep, "presentation_shared_pool", lambda: presentation.connections)
    monkeypatch.setattr(upkeep, "close_presentation_pool", lambda: None)
    monkeypatch.setattr(upkeep, "LiveArtifactStore", Artifacts)

    result = upkeep.takedown_command(
        version=_INPUT, reason="withdrawn", by="operator", replaced_by=None
    )

    assert result == exit_code
    [line] = [
        json.loads(line)
        for line in capsys.readouterr().out.splitlines()
        if '"datasets_version_taken_down"' in line
    ]
    assert (line["state"], line["severity"]) == ("purged", "WARNING" if exit_code else "INFO")
    if components == "off":
        assert line["drawn_components"] >= 1
    else:
        assert line["components_withdrawn"]
