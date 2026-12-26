"""Takedown reaches components and parent pages when a writer is in flight."""

from __future__ import annotations

import hashlib
import io
import json
import os
import threading
import time
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from dfo_frame_grammar import Frame, mint_content_version
from fastapi.testclient import TestClient
from pydantic import SecretStr

from dfo_apis.datasets.admission.live_refresh import LiveRefreshPrincipal
from dfo_apis.datasets.render.renditions import frame_file_location
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.serving.builds import component_retention, keeping
from dfo_apis.datasets.serving.builds.takedown import lift_block, take_down
from dfo_apis.datasets.serving.operations.jobs import LiveJobStore
from dfo_apis.datasets.versions.storage.description_store import (
    LiveDescriptionStore,
    insert_description,
)
from dfo_apis.datasets.versions.storage.export_store import LiveExportStore
from dfo_apis.datasets.versions.storage.reference_store import LiveArtifactReferenceWriter
from dfo_apis.datasets.versions.storage.version_lister import LiveVersionLister
from dfo_apis.maintenance.descriptions import run_remint_card_descriptions
from dfo_apis.presentation.app import presentation_surface
from dfo_apis.presentation.components import component_pass, mapping, write
from dfo_apis.presentation.components.selection import SelectionRejected
from dfo_apis.presentation.components.withdraw import withdraw_component, withdraw_drawn_on
from dfo_apis.presentation.components.write import Edit, PageItem, recover_component_writes
from dfo_apis.presentation.doors import components as components_door
from dfo_apis.presentation.frames.frame_store import LiveFrameStore
from dfo_apis.presentation.reads import retention
from dfo_apis.presentation.reads.withdrawn import refusing_withdrawn
from dfo_apis.presentation.shares import mapped_titles, slot_pass, withdrawn_cards
from dfo_apis.presentation.shares import operations as share_operations
from dfo_apis.presentation.shares.door import SHARES_DEPS_SLOT
from dfo_apis.presentation.shares.mapped_titles import without_withdrawn_titles
from dfo_apis.presentation.store.revisions import LivePresentationStore
from dfo_apis.presentation.store.shares import LiveShareStore, ShareCard, SlotCheck
from dfo_apis.presentation.store.v2_component_reads import component_revision
from dfo_apis.presentation.store.v2_components import Owner, fence_subject
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database import same_data, takedown_causes, v2_versions
from dfo_apis.stores.database.definition_rows import DeadlinePassed
from dfo_apis.stores.dataset_records.snapshot import EVERY_FACTS_ROW, NO_FACTS, LiveSnapshotReader
from dfo_apis.stores.specs.reader import LiveSpecReader
from dfo_apis.stores.specs.registry import LiveSpecRegistry
from dfo_apis.v2.component_edits import merged_state
from dfo_apis.v2.component_render import LegacyFrames
from dfo_apis.v2.mount import RouteGroup, build_v2_app
from dfo_apis.v2.page_items import visible_members
from dfo_apis.v2.problems import ProblemError
from dfo_data_tools.assembler.catalogue import BakedReleaseRegistry
from dfo_data_tools.assembler.core.ports import FrameRef, FrameUnavailable
from dfo_data_tools.assembler.core.write_token import write_token_digest
from dfo_data_tools.assembler.testing.fakes import FakeFrameStore, FakeRevisionStore
from dfo_data_tools.materialise.output.formats import (
    CANONICAL_FRAME_MEDIA_TYPE,
    write_canonical_frame,
)
from dfo_data_tools.platform.runtime.config import CallerSettings
from dfo_data_tools.platform.runtime.request_deadline import request_deadline
from dfo_data_tools.platform.telemetry.job_output import key_digest
from dfo_data_tools.platform.web.app import create_app
from tests.apis.datasets import _analysis_doubles as analysis_doubles
from tests.apis.datasets import test_component_retention_live as dataset_fixtures
from tests.apis.datasets._app_factories import make_client
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets.analysis import test_derived as derived_fixtures
from tests.apis.datasets.doors.computed import test_exports as exports_fixtures
from tests.apis.datasets.doors.stored import test_description_route as description_fixtures
from tests.apis.datasets.serving.builds._support import grant_for
from tests.apis.datasets.serving.builds.test_takedown_live import leave_rows_uncompared
from tests.apis.datasets.test_component_retention_live import (
    _DATASET,
    _DERIVED,
    _INPUT,
    _OTHER,
    _counts,
    _holders,
)
from tests.apis.presentation.components import test_component_write_crash_live as writer_fixtures
from tests.apis.presentation.components.test_component_pass_live import PASS_LABELS
from tests.apis.presentation.frames.test_frame_store import FakeGraphReader, FakeReferenceWriter
from tests.apis.presentation.shares.test_shares_door import Allowances
from tests.apis.presentation.store import test_v2_component_map as map_fixtures
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    connect_live,
    live_database,  # noqa: F401 (fixture)
)
from tests.apis.v2.support import ComponentClient, facts_of
from tests.apis.v2.test_component_write_routes_live import (
    SavedFrames,
    saved_card_reader,  # noqa: F401 (fixture)
)
from tests.apis.v2.test_versions_live import _rig
from tests.apis.v2.token_support import install_signer
from tests.data_tools.assembler.pipeline import test_export_component as exports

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
_HEAD = "cv_" + "5" * 32


# The commit of the image that runs a takedown and serves.
_COMMIT = "a" * 40


@pytest.fixture
def no_shared_rows(monkeypatch) -> None:
    leave_rows_uncompared(monkeypatch)


@pytest.fixture(autouse=True)
def build_commit(monkeypatch):
    monkeypatch.setenv("DFO_BUILD_COMMIT", _COMMIT)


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


def test_operator_can_take_down_a_share_after_a_v2_edit(presentation, store, copies, monkeypatch):
    from dfo_apis.maintenance import references
    from dfo_apis.presentation.store import provider, v2_components
    from dfo_apis.presentation.store.shares import ShareNotFound
    from dfo_data_tools.assembler.core.ports import EditConflict

    old_id = "oldOneAb"
    map_fixtures._card_revision(presentation, 1, _DERIVED)
    map_fixtures._share(presentation, old_id)
    assert map_fixtures._map(presentation, store, copies).deferred == 0
    page = mapping.mapped_component_id(presentation, old_id)
    assert page is not None
    with presentation.transaction() as tx:
        v2_components.claim_legacy_authority(tx, [page])
    legacy = LiveShareStore(store=presentation)
    with pytest.raises(EditConflict):
        legacy.delete_share(share_id=old_id)
    assert legacy.read_share(share_id=old_id).id == old_id

    monkeypatch.setattr(provider, "shared_pool", lambda: presentation.connections)
    monkeypatch.setattr(provider, "close_shared_pool", lambda: None)
    monkeypatch.setattr(references, "shared_pool", lambda: store.connections)
    monkeypatch.setattr(references, "close_shared_pool", lambda: None)
    for _ in range(2):
        assert references.take_down_share(old_id) == 0
        with pytest.raises(ShareNotFound):
            legacy.read_share(share_id=old_id)
        with presentation.transaction() as tx:
            assert tx.fetch_one(
                "SELECT 1 FROM presentation.v2_component c "
                "JOIN presentation.component_withdrawal w ON w.component_id = c.id "
                "JOIN presentation.share s ON s.id = %s "
                "WHERE c.id = %s AND c.withdrawn_at IS NOT NULL AND s.deleted_at IS NOT NULL "
                "AND w.released_at IS NOT NULL AND w.withdrawn_by = 'operator'",
                (old_id, page),
            )
        assert ("component", page) not in _holders(store, _DERIVED)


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
    presentation, store, copies, monkeypatch
):
    from dfo_apis.maintenance import upkeep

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
    assert _holders(store, _DERIVED) >= {("component", held) for held in component_ids}
    impact = _takedown(store, copies, presentation)
    assert not _holders(store, _DERIVED) & {("component", held) for held in component_ids}
    assert set(impact.components) == component_ids
    assert impact.pages == (page.component_id,)
    assert set(impact.tags) == {_INPUT, _DERIVED, page.component_id, *component_ids}
    # The page still draws on the version, and a takedown withdraws no page.
    monkeypatch.setenv("PRESENTATION_STORE_RUNTIME_DB_USER", "presentation-runtime")
    monkeypatch.setattr(upkeep, "presentation_shared_pool", lambda: presentation.connections)
    monkeypatch.setattr(upkeep, "close_presentation_pool", lambda: None)
    assert upkeep.unfinished_takedowns(store) == []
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


@pytest.mark.usefixtures("no_shared_rows")
def test_command_repeats_the_same_dataset_tag_purge_on_a_takedown_rerun(
    presentation, store, copies, monkeypatch, capsys
):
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
    # The version map names `legacy`, and no record does, so there is nothing of it to close.
    for dry_run in (True, False, False):
        result = upkeep.takedown_command(
            version=_INPUT,
            reason="withdrawn",
            by="operator",
            replaced_by=None,
            serving=_COMMIT,
            dry_run=dry_run,
        )
        assert result == 0
    expected = sorted({_INPUT, _DERIVED, legacy})
    assert seen == [expected, expected]
    result = capsys.readouterr().out
    assert card.component_id in result
    assert "purge_tags" in result


def test_operator_withdraw_finishes_once_and_uses_its_own_audit_tags(
    presentation, store, copies, monkeypatch, capsys
):
    from dfo_apis.maintenance import upkeep

    card = _write(presentation, store, copies, _SOURCE)
    monkeypatch.setenv("DFO_TAKEDOWN_COMPONENTS", "false")
    refused = upkeep.withdraw_component_command(
        component_id=card.component_id, reason="owner requested", by="operator"
    )
    last = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert (refused, last["event"]) == (1, "datasets_maintenance_failed")
    assert last["command"] == (
        f"datasets-maintenance admin withdraw {card.component_id} --reason 'owner requested' "
        "--by operator"
    )
    assert last["hidden"] and last["not_done"] and last["next"]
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
    [
        ("off", 4),
        ("off-count-unread", 4),
        ("off-without-a-presentation-user", 1),
        ("on-with-the-edge-purge-off", 0),
    ],
)
@pytest.mark.usefixtures("no_shared_rows")
def test_a_takedown_exits_4_only_while_a_drawn_component_is_left_unwithdrawn(
    presentation, store, copies, monkeypatch, capsys, components, exit_code
):
    """A card draws on the version. With component takedown off, the run counts it, leaves it
    drawn and exits `TAKEDOWN_AFTERMATH_NOT_RUN`, and so it does when the count cannot be read.
    A job with no Presentation database user cannot read the shares either, and exits 1. Its last
    line then has the command to repeat, which `recover` names too until the card is withdrawn.
    With component takedown on and the edge purge off, as a deployment with no edge cache sets
    it, the run withdraws the card and exits 0."""
    import json
    from types import SimpleNamespace

    from dfo_apis.maintenance import upkeep

    _write(presentation, store, copies, _SOURCE)
    _record_rows(store, {_INPUT: "a", _DERIVED: "b", _OTHER: "c"})

    class Artifacts:
        def __init__(self, **kwargs):
            pass

        def named_objects(self, tier):
            return copies.source if tier == Tier.working else copies.target

    if components == "off-without-a-presentation-user":
        monkeypatch.delenv("DFO_TAKEDOWN_COMPONENTS", raising=False)
        monkeypatch.delenv("PRESENTATION_STORE_RUNTIME_DB_USER", raising=False)
    elif components.startswith("off"):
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
    if components == "off-count-unread":

        def unread(store, versions):
            raise RuntimeError("the presentation database refused the connection")

        monkeypatch.setattr(upkeep, "drawn_components", unread)

    serving = "b" * 40
    result = upkeep.takedown_command(
        version=_INPUT,
        reason="wrong rows",
        by="operator",
        replaced_by=_OTHER,
        serving=serving,
        accept_other_image=True,
    )

    assert result == exit_code
    lines = [
        json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")
    ]
    [line] = [line for line in lines if line["event"] == "datasets_version_taken_down"]
    assert (line["image_commit"], line["serving_commit"]) == (_COMMIT, serving)
    assert line["other_image_accepted"] is True
    command = (
        f"datasets-maintenance admin takedown {_INPUT} --reason 'wrong rows' --by operator "
        f"--replaced-by {_OTHER} --serving "
    )
    unfinished = upkeep.unfinished_takedowns(store)
    if components.startswith("off"):
        last = lines[-1]
        assert last["event"] == "datasets_takedown_unfinished"
        assert (last["version"], set(last["versions"])) == (_INPUT, {_INPUT, _DERIVED})
        assert last["command"] == f"{command}{serving} --accept-other-image"
        assert last["done"] and last["not_done"] and last["next"]
    else:
        assert "datasets_takedown_unfinished" not in {line["event"] for line in lines}
    if components in ("off", "off-count-unread"):
        # The card draws on `_DERIVED`, whose withdrawal came with the one of `_INPUT`.
        assert unfinished == [upkeep.UnfinishedTakedown(_INPUT, 1, False, command + "COMMIT")]
        monkeypatch.setattr(upkeep, "UNPURGED_ERROR_AFTER", timedelta(0))
        assert [each.overdue for each in upkeep.unfinished_takedowns(store)] == [True]
    elif components == "off-without-a-presentation-user":
        assert unfinished is None
    else:
        assert unfinished == []
    severity = {0: "INFO", 1: "ERROR", 4: "WARNING"}[exit_code]
    assert (line["state"], line["severity"]) == (
        "unfinished" if exit_code else "purged",
        severity,
    )
    if components == "off":
        assert line["drawn_components"] >= 1
    elif components == "off-count-unread":
        assert line["drawn_components"] is None
        assert line["drawn_components_unread"].startswith("RuntimeError")
    elif components == "off-without-a-presentation-user":
        assert line["drawn_components"] is None
        assert "PRESENTATION_STORE_RUNTIME_DB_USER" in line["drawn_components_unread"]
        assert "PRESENTATION_STORE_RUNTIME_DB_USER" in line["shares_unread"]
    else:
        assert line["components_withdrawn"]


@pytest.mark.parametrize("reason", ["wrong rows", "-wrong", "- it's\n$HOME wrong"])
def test_the_printed_command_gives_the_parser_the_same_arguments(monkeypatch, reason):
    import shlex

    from dfo_apis.maintenance import cli, upkeep

    given = {"reason": reason, "by": "-operator", "replaced_by": _OTHER, "accept_unnamed": 2}
    given |= {"source_corrected": True, "withdraw_live_slots": True, "time_limit": 90}
    given |= {"serving": _COMMIT, "accept_other_image": True, "again": True}
    analysis, version = "ops_" + "a" * 32, "ocv_" + "b" * 32
    given |= {"accept_standing": [_OTHER, f"{_DATASET}@{_OTHER}", _DATASET]}
    given["accept_standing"] += [f"{analysis}@{version}", analysis, version]
    given |= {"accept_uncovered": [_DATASET], "search_limit": 120}
    command = upkeep._command_line("admin", "takedown", _INPUT, **given)
    parsed = {}
    monkeypatch.setattr(cli, "takedown_command", lambda **options: parsed.update(options) or 0)
    assert cli.main(shlex.split(command)[1:]) == 0
    assert parsed == {**given, "version": _INPUT, "dry_run": False}


def _serve(presentation, version, minute):
    """Record that slot 1 of the live share `liveOneA` served `version`."""
    with presentation.transaction() as tx:
        tx.execute(
            "INSERT INTO presentation.served_frame (share_id, slot, component_id, "
            "component_revision, frame_spec_id, frame_content_version, first_served_at) "
            "VALUES ('liveOneA', 1, %s, 1, %s, %s, %s)",
            (map_fixtures._CARD, _DATASET, version, f"2026-03-01T00:{minute:02}:00Z"),
        )


@pytest.mark.parametrize("mapped", ["before", "after", "edited"])
@pytest.mark.usefixtures("saved_card_reader")
@pytest.mark.usefixtures("no_shared_rows")
def test_no_takedown_withdraws_a_live_slot_that_shows_clean_data_now(
    presentation, store, copies, tmp_path, monkeypatch, capsys, mapped
):
    """The slot served `_DERIVED` once and shows `_OTHER` now. It is mapped before or after the
    takedown runs with components off, or mapped on `_DERIVED` and edited since. The repeat with
    components on leaves it up, and a slot that still shows `_DERIVED` goes. The revision that
    drew `_DERIVED` gives no rows. A slot mapped `before` or `edited` has `_DERIVED` among its
    versions, so `STILL_DRAWS` alone keeps it up. One mapped `after` has no withdrawn version in
    its history (`slot_history`)."""
    from dfo_apis.maintenance import upkeep

    run = _takedown_lines(monkeypatch, capsys, store, copies, presentation)
    map_fixtures._card_revision(presentation, 1, _OTHER)
    first = _DERIVED if mapped == "edited" else _OTHER
    map_fixtures._share(presentation, "liveOneA", version=first, mode="live")
    _serve(presentation, _DERIVED, 1)
    _serve(presentation, _OTHER, 2)
    if mapped == "before":
        map_fixtures._share(presentation, "liveTwoA", version=_DERIVED, mode="live")
        assert map_fixtures._map(presentation, store, copies).deferred == 0
    if mapped == "edited":
        assert map_fixtures._map(presentation, store, copies).deferred == 0
        map_fixtures._share(presentation, "liveOneA", revision=2, version=_OTHER, mode="live")
        assert map_fixtures._map(presentation, store, copies).deferred == 0
    monkeypatch.setenv("DFO_TAKEDOWN_COMPONENTS", "false")
    status, lines = run()
    stale = mapped == "before"
    [line] = [line for line in lines if line["event"] == "datasets_version_taken_down"]
    # A page saved with a slot on `_DERIVED` still draws on it, and no takedown withdraws a page.
    # With components off the copies at the edge are left too, so each run exits 4.
    left = {"before": (4, 2), "after": (4, 0), "edited": (4, 1)}
    assert (status, line["drawn_components"]) == left[mapped]
    assert map_fixtures._map(presentation, store, copies).deferred == 0
    assert [each.components for each in upkeep.unfinished_takedowns(store)] == [1] * stale

    monkeypatch.setenv("DFO_TAKEDOWN_COMPONENTS", "true")
    status, lines = run()
    assert status == 0
    clean = mapping.mapped_component_id(presentation, "liveOneA:1")
    assert writer_fixtures._component(presentation, clean)["withdrawn_at"] is None
    assert upkeep.unfinished_takedowns(store) == []
    client = TestClient(
        build_v2_app(
            [RouteGroup.COMPONENTS],
            datasets=_rig(store, tmp_path).runtime,
            component_store=presentation,
            legacy_frames=SavedFrames(),
        )
    )
    if mapped == "after":
        history = writer_fixtures._component(presentation, clean)["history"]
        assert [entry["version"] for entry in history] == [_OTHER]
    shown = client.get(f"/v2/components/{clean}")
    assert (shown.status_code, shown.json()["drawn_on"]["version"]) == (200, _OTHER)
    if mapped == "edited":
        earlier = f"/v2/components/{clean}?revision=1"
        assert "payload" not in client.get(earlier).json()
        rows = client.get(f"{earlier}&format=csv")
        assert rows.status_code == 410, rows.text
    if stale:
        gone = mapping.mapped_component_id(presentation, "liveTwoA:1")
        assert writer_fixtures._component(presentation, gone)["withdrawn_at"] is not None


@pytest.mark.usefixtures("no_shared_rows")
def test_a_live_slot_that_moves_while_the_takedown_runs_stays_up(
    presentation, store, copies, monkeypatch, capsys
):
    """The slot shows `_DERIVED` when the run lists what draws on it, and `_OTHER` by the time the
    run locks its component."""
    from dfo_apis.presentation.components import withdraw

    run = _takedown_lines(monkeypatch, capsys, store, copies, presentation)
    map_fixtures._card_revision(presentation, 1, _DERIVED)
    for share_id in ("liveOneA", "liveTwoA"):
        map_fixtures._share(presentation, share_id, version=_DERIVED, mode="live")
    assert map_fixtures._map(presentation, store, copies).deferred == 0
    moving, still = (
        mapping.mapped_component_id(presentation, f"{share_id}:1")
        for share_id in ("liveOneA", "liveTwoA")
    )

    def moved_first(**options):
        if options["component_id"] == moving:
            with presentation.transaction() as tx:
                tx.execute(
                    "UPDATE presentation.v2_component SET drawn_on = %s WHERE id = %s",
                    (_OTHER, moving),
                )
        return withdraw_component(**options)

    monkeypatch.setattr(withdraw, "withdraw_component", moved_first)
    status, lines = run()

    assert status == 0
    [line] = [line for line in lines if line["event"] == "datasets_version_taken_down"]
    assert still in line["components_withdrawn"]
    assert moving not in line["components_withdrawn"]
    assert writer_fixtures._component(presentation, moving)["withdrawn_at"] is None
    assert writer_fixtures._component(presentation, still)["withdrawn_at"] is not None


_OLD_CARDS_LEFT = "old cards (cmp_) that draw on these versions are not withdrawn"
_COMPONENTS_LEFT = "components and pages that draw on these versions are not withdrawn"


def _claimed(line, member, sentence):
    """The count of the one sentence of `line[member]` that is a count and `sentence`, or 0."""
    found = [each.split(" ", 1)[0] for each in line[member] if each.split(" ", 1)[1] == sentence]
    assert len(found) <= 1, line[member]
    return int(found[0]) if found else 0


@pytest.mark.usefixtures("no_shared_rows")
def test_the_last_line_claims_what_the_stores_and_routes_hold(
    presentation, store, copies, monkeypatch, capsys
):
    """Each count on the last line of a takedown is compared with what the routes serve and the
    databases hold, first with components off, then on, then with nothing left."""
    import shlex

    from dfo_apis.maintenance import cli
    from dfo_apis.presentation.store import provider

    run = _takedown_lines(monkeypatch, capsys, store, copies, presentation)
    monkeypatch.setattr(provider, "shared_pool", lambda: presentation.connections)
    monkeypatch.setattr(provider, "close_shared_pool", lambda: None)
    _record_rows(store, {_INPUT: "a", _DERIVED: "b", _OTHER: "c"})
    frames = FakeFrameStore()
    old = _stored_card(presentation, store, frames, monkeypatch, _INPUT).component_id
    drawn = _write(
        presentation, store, copies, _SOURCE.model_copy(update={"cite": None, "counts": ()})
    ).component_id
    analysis = ("ops_" + "c" * 32, "ocv_" + "c" * 32)
    untraced = ("ops_" + "d" * 32, "ocv_" + "d" * 32)
    with store.transaction() as tx:
        _hold_v1_version(tx, *analysis, roots=[(_DATASET, _INPUT)])

    def components():
        """The components that draw on the versions, by whether they are withdrawn."""
        with presentation.transaction() as tx:
            rows = tx.fetch_all(
                "SELECT DISTINCT c.id, c.withdrawn_at IS NOT NULL AS gone "
                "FROM presentation.v2_component c JOIN presentation.v2_component_version v "
                "ON v.comp_id = c.id WHERE v.version_id = ANY(%s)",
                ([_INPUT, _DERIVED],),
            )
        return {gone: {row["id"] for row in rows if row["gone"] is gone} for gone in (True, False)}

    def withdrawn_versions():
        with store.transaction() as tx:
            return {row["version_id"] for row in tx.fetch_all("SELECT * FROM datasets.withdrawal")}

    with _shares_client(presentation, store, frames) as client:

        def rows_of(share_id, card):
            reply = client.get(f"/api/presentation/shares/{share_id}")
            return reply.status_code == 200 and f"rows of {card}" in reply.text

        shares = {
            name: _create_share(client, _conversation(_chat_card(name, frame)))
            for name, frame in (
                ("stored", (_DATASET, _INPUT)),
                ("computed", analysis),
                ("untraced", untraced),
                ("unnamed", None),
            )
        }

        def check(lines, *, public, withdrawn, left):
            last = lines[-1]
            assert last["event"] == "datasets_takedown_unfinished"
            assert withdrawn_versions() == set(last["versions"])
            assert _claimed(last, "done", "versions are withdrawn") == len(last["versions"])
            withheld = _claimed(
                last, "done", "shares that show these versions withhold them when read"
            )
            assert withheld == [
                rows_of(shares[name], name) for name in ("stored", "computed")
            ].count(False)
            still = _claimed(
                last,
                "not_done",
                "shares that have a card no takedown can withhold are still public",
            )
            assert still == [rows_of(shares[name], name) for name in ("untraced", "unnamed")].count(
                True
            )
            assert still == public
            assert components() == {True: withdrawn, False: left}
            named = [line for line in lines if line["event"] == "datasets_takedown_old_cards"]
            cards = {card for line in named for card in line["component_ids"]}
            assert _claimed(last, "not_done", _OLD_CARDS_LEFT) == len(cards)
            assert cards == {old}
            # No sentence speaks for the API as a whole.
            assert not any("API" in each for each in (*last["done"], *last["not_done"]))
            return last

        monkeypatch.setenv("DFO_TAKEDOWN_COMPONENTS", "false")
        status, lines = run()
        last = check(lines, public=2, withdrawn=set(), left={drawn})
        assert status == 4
        assert _claimed(last, "not_done", _COMPONENTS_LEFT) == 1

        monkeypatch.setenv("DFO_TAKEDOWN_COMPONENTS", "true")
        status, lines = run()
        last = check(lines, public=2, withdrawn={drawn}, left=set())
        assert status == 4
        assert _claimed(last, "done", "components that draw on these versions are withdrawn") == 1

        [loud] = [line for line in lines if line["event"] == "datasets_takedown_share_still_public"]
        assert (loud["share_id"], loud["state"]) == (shares["untraced"], "still public")
        assert loud["frames"] == ["@".join(untraced)]
        assert cli.main(shlex.split(loud["command"])[1:]) == 0
        assert not rows_of(shares["untraced"], "untraced")
        status, lines = run(accept_unnamed=1)
        last = lines[-1]
        # The accepted share is still public, as the line says, and the old card is left.
        assert status == 4
        assert (
            _claimed(
                last,
                "done",
                "shares that have a card no takedown can withhold are still public, as accepted",
            )
            == 1
        )
        assert rows_of(shares["unnamed"], "unnamed")
        assert len(last["not_done"]) == 1

        # The step named withdraws the old card, which closes its read and leaves nothing undone.
        [step] = last["next"]
        monkeypatch.setattr(
            cli,
            "map_components_command",
            lambda **_: map_fixtures._map(presentation, store, copies).deferred,
        )
        assert cli.main(shlex.split(step.split("`")[1])[1:]) == 0
        assert client.get(f"/api/presentation/components/{old}").status_code == 404
        status, lines = run(accept_unnamed=1)
        assert (status, lines[-1]["event"]) == (0, "datasets_version_taken_down")
        assert lines[-1]["old_cards"] == 0


def _publish_head(store, copies):
    """Store `_HEAD`, a version with no inputs, as the newest version of `_DATASET`."""
    name = f"{_HEAD}/job_1.1/csv"
    data = (_HEAD + "\n").encode()
    with copies.source.create(
        name, grant=grant_for(copies.source, name), content_type="text/csv"
    ) as sink:
        sink.write(data)
    with store.transaction() as tx:
        seed = v2_versions.get_version(tx, _OTHER)
        assert seed is not None
        recorded = v2_versions.RecordedFile(name, len(data), hashlib.sha256(data).hexdigest())
        v2_versions.insert_version(tx, replace(seed, version_id=_HEAD, files={"csv": recorded}))
        tx.execute(
            "UPDATE datasets.v2_dataset SET latest_version = %s WHERE dataset_id = %s",
            (_HEAD, _DATASET),
        )


def _component_pass_deps(presentation, store, copies, frames):
    worker = component_pass.LiveComponentPass()
    worker._presentation = presentation
    worker._legacy_frames = SimpleNamespace(frame_store=frames)
    return component_pass.PassDeps(
        presentation, store, copies, {}, legacy_draw=worker._draw_legacy, definition=PASS_LABELS
    )


def _slot_pass_deps(monkeypatch, presentation, store, copies, frames):
    monkeypatch.setattr(slot_pass, "PresentationSettings", MagicMock())
    monkeypatch.setattr(slot_pass, "presentation_shared_pool", lambda: presentation.connections)
    monkeypatch.setattr(
        slot_pass,
        "build_live_frame_store",
        lambda **_: SimpleNamespace(
            keeping=keeping.KeepingDeps(store=store, copies=copies, objects={}),
            frame_store=frames,
        ),
    )
    return replace(slot_pass.LiveSlotPass()._open(), vocabulary_source=None, draws=None)


_FIGURE = "Aid rose to 812"


@pytest.mark.parametrize("draws", [True, False, None], ids=["moved", "fell-back", "unscheduled"])
@pytest.mark.usefixtures("saved_card_reader")
def test_a_takedown_leaves_a_live_slot_to_the_component_pass_that_will_move_it(
    presentation, store, copies, tmp_path, monkeypatch, capsys, draws
):
    """The slot pass has moved the share to `_HEAD` and the component pass has not run when
    `_DERIVED` is taken down. The takedown queues that pass and leaves the slot up, closed at its
    own address and absent from the public list. The repeat finds it moved, or withdraws it when
    the pass could not draw `_HEAD`. With no pass scheduled the takedown refuses with the
    dry run's count and writes nothing, until the flag accepts the slot's withdrawal.

    A pass job that failed did not try the slot, so the repeat queues it again. The share and its
    card have a title stating a figure, which the share's page and the slot's two addresses give
    until the takedown."""
    from dfo_apis.maintenance import upkeep

    share_id = "liveOneA"
    monkeypatch.setitem(
        exports._INTENTS, "bar_chart", {**exports._INTENTS["bar_chart"], "title": _FIGURE}
    )
    frames = FakeFrameStore()
    run = _takedown_lines(monkeypatch, capsys, store, copies, presentation)
    card = exports._create(
        member="bar_chart",
        frame_store=frames,
        revision_store=LivePresentationStore(store=presentation, check=refusing_withdrawn(store)),
        release_registry=BakedReleaseRegistry(),
        frame_ref=FrameRef(_DATASET, _DERIVED),
    )
    frames.put(resolved_frame=exports._frame(FrameRef(_DATASET, _HEAD)))
    monkeypatch.setattr(map_fixtures, "_CARD", card.component_id)
    map_fixtures._share(presentation, share_id, version=_DERIVED, mode="live")
    with presentation.transaction() as tx:
        tx.execute("UPDATE presentation.share SET title = %s WHERE id = %s", (_FIGURE, share_id))
    assert map_fixtures._map(presentation, store, copies).deferred == 0
    slot = mapping.mapped_component_id(presentation, f"{share_id}:1")
    page = mapping.mapped_component_id(presentation, share_id)

    def planned():
        _, lines = run(dry_run=True)
        [plan] = [line for line in lines if line["event"] == "datasets_takedown_planned"]
        assert ("live_slots_lost_next" in plan) is (plan["live_slots_lost"] > 0)
        assert (plan["serving_commit"], plan["other_image_accepted"]) == (_COMMIT, False)
        return plan

    plan = planned()
    assert (plan["live_slots_lost"], plan["live_slots_unscheduled"]) == (1, 0)
    _publish_head(store, copies)
    slot_deps = _slot_pass_deps(monkeypatch, presentation, store, copies, frames)
    assert slot_pass.switch_slot(share_id, 1, _HEAD, slot_deps) is slot_pass.Switch.SWITCHED
    assert writer_fixtures._component(presentation, slot)["drawn_on"] == _DERIVED

    def taken_down(**accepted):
        _, lines = run(**accepted)
        [line] = [line for line in lines if line["event"] == "datasets_version_taken_down"]
        return line

    for writes, count in (("true", 0), ("false", 1)):
        monkeypatch.setenv("DFO_V2_COMPONENT_WRITES", writes)
        plan = planned()
        assert (plan["live_slots_lost"], plan["live_slots_unscheduled"]) == (0, count)
        assert ("live_slots_unscheduled_next" in plan) is (count > 0)
    if draws is None:
        status, [refused] = run(source_corrected=True, time_limit=90)
        assert (status, refused["event"]) == (1, "datasets_maintenance_failed")
        assert refused["live_slots_unscheduled"] == 1
        assert refused["live_slots_unscheduled_next"] == plan["live_slots_unscheduled_next"]
        # The command keeps every choice the refused run was given.
        assert " --source-corrected " in refused["command"]
        assert " --time-limit 90 " in refused["command"]
        assert refused["command"].endswith(" --withdraw-live-slots")
        with store.transaction() as tx:
            assert not tx.fetch_all("SELECT 1 FROM datasets.withdrawal")
        with monkeypatch.context() as broken:
            broken.setattr(upkeep, "_drawn_rows", MagicMock(side_effect=OSError))
            status, [unread] = run()
        assert (status, unread["live_slots_unscheduled"]) == (1, None)
        with store.transaction() as tx:
            assert not tx.fetch_all("SELECT 1 FROM datasets.withdrawal")

        # The slot could be moved only after the check had let the run go on.
        with monkeypatch.context() as late:
            late.setattr(upkeep, "_refuses_live_slots", lambda *_, **__: False)
            status, lines = run()
        [left] = [line for line in lines if line["event"] == "datasets_version_taken_down"]
        assert (status, left["live_slots_unscheduled"]) == (1, 1)
        assert left["failed_component_withdrawals"] == [slot]
        [unfinished] = [line for line in lines if line["event"] == "datasets_takedown_unfinished"]
        assert plan["live_slots_unscheduled_next"] in unfinished["next"]
        assert writer_fixtures._component(presentation, slot)["withdrawn_at"] is None

        line = taken_down(withdraw_live_slots=True)
        assert (line["live_slots_unscheduled"], line["components_moving"]) == (1, [])
        assert slot in line["components_withdrawn"]
        assert writer_fixtures._component(presentation, slot)["withdrawn_at"] is not None
        assert taken_down()["live_slots_unscheduled"] == 0

    with store.transaction() as tx:
        assert not tx.fetch_all("SELECT 1 FROM datasets.operation WHERE kind = 'component_pass'")
    if draws is None:
        return

    monkeypatch.setenv("DFO_V2_COMPONENT_WRITES", "true")
    with presentation.transaction() as tx:
        tx.execute("UPDATE presentation.v2_component SET listed = true WHERE id = %s", (page,))
    client = _component_client(store, presentation, tmp_path)

    def listed_titles():
        listing = client.get("/v2/components", params={"listed": "true"})
        assert listing.status_code == 200, listing.text
        return {item["id"]: item.get("title") for item in listing.json()["items"]}

    for component in (page, slot):
        assert client.get(f"/v2/components/{component}").json()["title"] == _FIGURE
    assert listed_titles() == {page: _FIGURE}
    line = taken_down()
    assert (line["live_slots_unscheduled"], line["components_moving"]) == (0, [slot])
    assert slot not in line["components_withdrawn"]
    assert line["failed_component_withdrawals"] == []
    assert writer_fixtures._component(presentation, slot)["withdrawn_at"] is None
    assert upkeep.unfinished_takedowns(store) == []
    assert "title" not in client.get(f"/v2/components/{page}").json()
    closed = client.get(f"/v2/components/{slot}")
    assert (closed.status_code, closed.json()["code"]) == (410, "version_withdrawn")
    assert listed_titles() == {page: None}

    jobs = LiveJobStore(store=store, backlog_max=20)

    def claimed():
        with store.transaction() as tx:
            [queued] = tx.fetch_all(
                "SELECT id FROM datasets.operation "
                "WHERE kind = 'component_pass' AND state = 'pending'"
            )
        job = jobs.claim(queued["id"], submission_count=jobs.get(queued["id"]).submission_count)
        assert job is not None and job.pass_version == _HEAD
        return job

    failing = claimed()
    problem = {"code": "internal_error", "action": "retry"}
    assert jobs.fail(failing.id, attempt=failing.attempt_count, problem=problem)
    assert [each.components for each in upkeep.unfinished_takedowns(store)] == [1]
    line = taken_down()
    assert (line["components_moving"], slot in line["components_withdrawn"]) == ([slot], False)
    job = claimed()
    assert job.id != failing.id

    def refuses(state, target):
        raise SelectionRejected("version_incompatible", "The frame cannot be drawn.")

    deps = _component_pass_deps(presentation, store, copies, frames)
    if not draws:
        deps = replace(deps, legacy_draw=refuses)
    assert component_pass.run_component_pass(job=job, deps=deps)
    assert [each.components for each in upkeep.unfinished_takedowns(store)] == [1] * (not draws)

    line = taken_down()
    assert line["components_moving"] == []
    assert (slot in line["components_withdrawn"]) is not draws
    after = writer_fixtures._component(presentation, slot)
    assert (after["withdrawn_at"] is None) is draws
    assert after["drawn_on"] == (_HEAD if draws else _DERIVED)
    if draws:
        moved = client.get(f"/v2/components/{slot}")
        assert (moved.status_code, moved.json()["drawn_on"]["version"]) == (200, _HEAD)
        with _shares_client(presentation, store, frames) as v1:
            old = v1.get(f"/api/presentation/shares/{share_id}/slots/1")
        assert (old.status_code, old.json()["frame"]["content_version"]) == (200, _HEAD)
        shown = [moved.text, old.text, client.get(f"/v2/components/{page}?expand=items").text]
        assert not [body for body in shown if _FIGURE in body]


def test_a_second_takedown_names_the_slot_that_waited_for_the_version_it_withdraws(
    presentation, store, copies, tmp_path, monkeypatch, capsys
):
    """`_INPUT` is taken down and its slot has a job to move to `_HEAD`, which is then taken down
    too. The slot answers 410 throughout, both the dry run and the run name it, and `recover`
    names the first takedown."""
    from dfo_apis.maintenance import upkeep

    monkeypatch.setenv("DFO_V2_COMPONENT_WRITES", "true")
    share_id = "liveOneA"
    run = _takedown_lines(monkeypatch, capsys, store, copies, presentation)
    map_fixtures._card_revision(presentation, 1, _DERIVED)
    map_fixtures._share(presentation, share_id, version=_DERIVED, mode="live")
    assert map_fixtures._map(presentation, store, copies).deferred == 0
    slot = mapping.mapped_component_id(presentation, f"{share_id}:1")
    _publish_head(store, copies)
    client = _component_client(store, presentation, tmp_path)

    def waiting(event, **options):
        _, lines = run(**options)
        [line] = [line for line in lines if line["event"] == event]
        assert ("live_slots_waiting_next" in line) is bool(line["live_slots_waiting"])
        return line["live_slots_waiting"]

    def closed():
        reply = client.get(f"/v2/components/{slot}")
        assert (reply.status_code, reply.json()["code"]) == (410, "version_withdrawn")

    assert waiting("datasets_version_taken_down") == []
    closed()
    assert upkeep.unfinished_takedowns(store) == []

    assert waiting("datasets_takedown_planned", version=_HEAD, dry_run=True) == [slot]
    assert waiting("datasets_version_taken_down", version=_HEAD) == [slot]
    closed()
    assert writer_fixtures._component(presentation, slot)["withdrawn_at"] is None
    assert [each.version for each in upkeep.unfinished_takedowns(store)] == [_INPUT]


@pytest.mark.usefixtures("saved_card_reader")
def test_slots_on_a_clean_revision_outlive_the_takedown_of_the_cards_first_version(
    presentation, store, copies, tmp_path, monkeypatch
):
    """A card drawn on `_DERIVED` at revision 1 and on `_OTHER` at revision 2 is withdrawn when
    `_DERIVED` is taken down. Its own v1 routes close, and the slots on revision 2 keep working."""
    old_id = "liveOneA"
    frames = FakeFrameStore()
    revisions = LivePresentationStore(store=presentation, check=refusing_withdrawn(store))
    registry = BakedReleaseRegistry()
    first, second, third = (FrameRef(_DATASET, version) for version in (_DERIVED, _OTHER, _HEAD))
    card = exports._create(
        member="bar_chart",
        frame_store=frames,
        revision_store=revisions,
        release_registry=registry,
        frame_ref=first,
    )
    for ref in (second, third):
        frames.put(resolved_frame=exports._frame(ref))
    intent = {
        "frame_ref": {"spec_id": _DATASET, "content_version": _OTHER},
        "window": {"start": "2020", "end": "2023"},
    }
    with presentation.transaction() as tx:
        tx.execute(
            """
            INSERT INTO presentation.component_revision (component_id, revision, stored_intent,
                resolved_payload, catalog_version, schema_version, formatter_profile,
                series_coordinates, frame_rendering)
            SELECT component_id, 2, stored_intent || %s::jsonb,
                resolved_payload || '{"revision": 2}', catalog_version, schema_version,
                formatter_profile, series_coordinates, frame_rendering
            FROM presentation.component_revision WHERE component_id = %s
            """,
            (json.dumps(intent), card.component_id),
        )
    monkeypatch.setattr(map_fixtures, "_CARD", card.component_id)
    map_fixtures._share(presentation, old_id, card_revision=2, version=_OTHER, mode="live")
    map_fixtures._share(presentation, "withdrwn", card_revision=1, version=_DERIVED)
    assert map_fixtures._map(presentation, store, copies).deferred == 0
    slot = mapping.mapped_component_id(presentation, f"{old_id}:1")
    mapped_card = mapping.mapped_component_id(presentation, card.component_id)
    assert slot is not None and mapped_card is not None

    _takedown(store, copies, presentation)
    assert writer_fixtures._component(presentation, mapped_card)["withdrawn_at"] is not None
    assert writer_fixtures._component(presentation, slot)["withdrawn_at"] is None

    surface = presentation_surface(
        frame_store=frames,
        revision_store=revisions,
        release_registry=registry,
        snapshot_reader=LiveSnapshotReader(store=store, facts_stamp=NO_FACTS),
        live_refresh=LiveRefreshPrincipal(header="x-dfo-principal", principal="refresh"),
        share_store=LiveShareStore(store=presentation),
        allowances=Allowances(limit=50),
        caller_settings=CallerSettings(caller_hmac_key=SecretStr("takedown-test-key")),
    )
    share_path = f"/api/presentation/shares/{old_id}"
    token = "shw_" + "a" * 43
    with presentation.transaction() as tx:
        tx.execute(
            "UPDATE presentation.share SET write_token_sha256 = %s WHERE id = %s",
            (write_token_digest(token), old_id),
        )
    with TestClient(
        create_app([surface]),
        headers={"x-forwarded-for": "203.0.113.7", "x-dfo-write-token": token},
        raise_server_exceptions=False,
    ) as v1:
        path = f"/api/presentation/components/{card.component_id}"
        render = f"{path}/revisions/2/render"
        frame = {"spec_id": _DATASET, "content_version": _OTHER}
        principal = {"x-dfo-principal": "refresh"}
        refused = {
            "read": v1.get(path),
            "read revision": v1.get(path, params={"revision": 2}),
            "data": v1.get(f"{path}/revisions/2/data"),
            "render": v1.post(render, json={"frame": frame}, headers=principal),
            "render data": v1.get(f"{render}/data", params=frame, headers=principal),
            "revise": v1.patch(
                path,
                json={"intent": {"title": "Later"}},
                headers={"x-dfo-write-token": card.write_token},
            ),
            "share": v1.post(
                "/api/presentation/shares",
                json={
                    "cards": [{"component_id": card.component_id, "revision": 2}],
                    "latest": True,
                },
            ),
        }
        assert {door: reply.status_code for door, reply in refused.items()} == {
            **dict.fromkeys(refused, 404),
            "render": 409,
            "render data": 409,
        }, {door: reply.text for door, reply in refused.items()}
        assert {
            (reply.json()["code"], reply.json()["cause"]["code"]) for reply in refused.values()
        } == {("frame_unavailable", "revoked")}

        for route in ("/slots/1", "/slots/1/data"):
            served = v1.get(share_path + route)
            assert served.status_code == 200, served.text
            assert served.json()["frame"]["content_version"] == _OTHER
        replaced = v1.put(
            share_path, json={"cards": [{"component_id": card.component_id, "revision": 2}]}
        )
        assert replaced.status_code == 200, replaced.text
        assert map_fixtures._map(presentation, store, copies).deferred == 0

        v2 = TestClient(
            build_v2_app(
                [RouteGroup.COMPONENTS],
                datasets=_rig(store, tmp_path).runtime,
                component_store=presentation,
                legacy_frames=LegacyFrames(frames, presentation),
            )
        )
        drawn = v2.get(f"/v2/components/{slot}")
        assert drawn.status_code == 200, drawn.text
        assert drawn.json()["payload"]["rows"]

        _publish_head(store, copies)
        outcome = component_pass.switch_component(
            deps=_component_pass_deps(presentation, store, copies, frames),
            component_id=slot,
            dataset_id=_DATASET,
            target=_HEAD,
        )
        assert outcome == "switched"
        assert writer_fixtures._component(presentation, slot)["drawn_on"] == _HEAD

        pass_deps = _slot_pass_deps(monkeypatch, presentation, store, copies, frames)
        assert slot_pass.switch_slot(old_id, 1, _HEAD, pass_deps) is slot_pass.Switch.SWITCHED

        converted = v1.post(f"{share_path}/snapshot")
        assert converted.status_code == 200, converted.text
        kept = LiveShareStore(store=presentation).read_share(share_id=old_id)
        assert (kept.mode, kept.slots[0].card.frame) == ("snapshot", third)

        # A slot whose own version is withdrawn does not serve its stored card.
        shown = v1.get("/api/presentation/shares/withdrwn/slots/1")
        assert (shown.status_code, shown.json()["code"]) == (404, "frame_unavailable")


class _CountedStore:
    """`store`, counting its transactions, or failing each one while `down`."""

    def __init__(self, store):
        self.store, self.opened, self.down = store, 0, False

    def transaction(self, **kwargs):
        self.opened += 1
        if self.down:
            raise OSError("no connection")
        return self.store.transaction(**kwargs)


_ANALYSIS = ("ops_" + "7" * 32, "ocv_" + "7" * 32)
_LATER_ANALYSIS = ("ops_" + "8" * 32, "ocv_" + "8" * 32)
_LISTED_ANALYSIS = ("ops_" + "9" * 32, "ocv_" + "9" * 32)


def test_an_analysis_is_judged_by_every_version_it_was_computed_from(store, copies, presentation):
    """The versions come from the recipe, from the record's inputs, or from both, at any depth.
    An analysis with neither is refused, for another cause than a withdrawal. A recorded sum among
    them is judged by the version it sums, so revoking the sum alone withdraws nothing, also when
    the recipe names it by the id its dataset was posted under. That id can be bound to two
    datasets that hold one sum with different bases, and revoking either base withdraws it."""
    posted, second = "spec_" + "9" * 32, "spec_" + "8" * 32
    old = (_OLD_DATASET, _OLD_VERSION)
    summed = (_OLD_DATASET, "cv_" + "9" * 32)
    base, standing, first_sum, second_sum = ("cv_" + c * 32 for c in "8765")
    frames = {
        name: ("ops_" + c * 32, "ocv_" + c * 32)
        for name, c in {
            "listed": "a",
            "listed old": "b",
            "over listed": "c",
            "standing": "d",
            "untraced": "e",
            "over untraced": "f",
            "unnamed root": "0",
            "sum listed": "1",
            "sum named": "2",
            "sum posted": "3",
            "first base": "4",
            "second base": "5",
            "standing bases": "7",
        }.items()
    }
    with store.transaction() as tx:
        _hold_v1_version(tx, *old)
        _hold_v1_version(tx, *summed, base=_OLD_VERSION)
        _hold_v1_version(tx, *frames["sum listed"], inputs=[summed[1]])
        _hold_v1_version(tx, *frames["sum named"], roots=[summed])
        _hold_v1_version(tx, *frames["sum posted"], roots=[(posted, summed[1])])
        for dataset in (_OLD_DATASET, second):
            _hold_v1_version(tx, dataset, standing)
        _hold_v1_version(tx, second, base)
        _hold_v1_version(tx, _OLD_DATASET, first_sum, base=_OLD_VERSION)
        _hold_v1_version(tx, second, first_sum, base=standing)
        _hold_v1_version(tx, _OLD_DATASET, second_sum, base=standing)
        _hold_v1_version(tx, second, second_sum, base=base)
        _hold_v1_version(tx, *frames["first base"], roots=[(posted, first_sum)])
        _hold_v1_version(tx, *frames["second base"], roots=[(posted, second_sum)])
        _hold_v1_version(tx, *frames["standing bases"], roots=[(posted, standing)])
        for dataset in (posted, _OLD_DATASET, second):
            tx.execute(
                "INSERT INTO datasets.spec_registry (spec_id, identity_version, identity_bytes, "
                "identity_digest) VALUES (%s, 'spec1', %s, '')",
                (dataset, dataset.encode()),
            )
        for served in (_OLD_DATASET, second):
            tx.execute(
                "INSERT INTO datasets.spec_alias (posted_spec_id, served_spec_id) VALUES (%s, %s)",
                (posted, served),
            )
        _hold_v1_version(tx, *frames["listed"], inputs=[_OTHER, _DERIVED])
        _hold_v1_version(tx, *frames["listed old"], inputs=[_OLD_VERSION])
        _hold_v1_version(tx, *frames["over listed"], inputs=[frames["listed"][1]])
        _hold_v1_version(tx, *frames["standing"], inputs=[_OTHER])
        _hold_v1_version(tx, *frames["untraced"])
        _hold_v1_version(tx, *frames["over untraced"], inputs=[frames["untraced"][1]])
        _hold_v1_version(tx, *frames["unnamed root"], roots=[(_DATASET, _OTHER), (_DATASET, None)])
    check = refusing_withdrawn(store)

    def refusals():
        found = {}
        for name, frame in frames.items():
            try:
                check(FrameRef(*frame))
            except FrameUnavailable as exc:
                found[name] = exc.reason
        return found

    unknown = dict.fromkeys(("untraced", "over untraced", "unnamed root"), "unknown")

    def revoke(pair):
        with store.transaction() as tx:
            tx.execute(
                "INSERT INTO datasets.version_revocation (subject_id, content_version, reason, "
                "revoked_at) VALUES (%s, %s, 'withdrawn', now())",
                pair,
            )

    revoke(summed)
    assert refusals() == unknown
    _takedown(store, copies, presentation)
    revoke(old)
    computed = ("listed", "listed old", "over listed", "sum listed", "sum named", "sum posted")
    refused = unknown | dict.fromkeys((*computed, "first base"), "revoked")
    assert refusals() == refused
    revoke((second, base))
    assert refusals() == refused | {"second base": "revoked"}


@pytest.mark.parametrize("cause", ["withdrawn", "revoked", "revoked two deep"])
def test_an_analysis_frame_gives_nothing_at_its_own_addresses_after_a_takedown(
    store, monkeypatch, cause
):
    """Each address of a stored analysis frame: its manifest, its files, its description, its
    export and Presentation's frame. A frame computed from no withdrawn version still answers, one
    with no record of its inputs never does, and a store that cannot be read refuses each address
    for a retry."""
    counted = _CountedStore(store)
    stores = analysis_doubles.Stores(store)
    stores.snapshot_reader = LiveSnapshotReader(store=counted, facts_stamp=EVERY_FACTS_ROW)
    monkeypatch.setattr(
        stores.artifact_store, "signed_location_url", lambda digest, **_: f"https://x.test/{digest}"
    )
    monkeypatch.setenv("DFO_CALLER_HMAC_KEY", "takedown-test-key")
    for root in exports_fixtures._DERIVED_ROOTS:
        exports_fixtures._store_root(store, *root)
    member = derived_fixtures._stored(stores)
    computed = (member["spec"]["spec_id"], member["content_version"])
    unnamed = ("ops_" + "6" * 32, "ocv_" + "6" * 32)
    frame = derived_fixtures._aid()
    for (ops, ocv), inputs in (
        (_LATER_ANALYSIS, [computed[1]]),
        (_LISTED_ANALYSIS, [analysis_doubles.AID_V2]),
        (unnamed, []),
    ):
        analysis_doubles.record_frame(
            stores, spec_id=ops, content_version=ocv, frame=frame, inputs=inputs
        )
    with store.transaction() as tx:
        for each in (computed, _LATER_ANALYSIS, _LISTED_ANALYSIS, unnamed):
            insert_description(
                tx,
                description_fixtures._record(*each, dimensions=None),
                recorded_at=description_fixtures._RECORDED,
            )
    withdrawn = _LATER_ANALYSIS if cause == "revoked two deep" else computed
    datasets = make_client(
        registry=LiveSpecRegistry(store=store),
        spec_reader=LiveSpecReader(store=store),
        settings=DatasetsBuildSettings.from_env(),
        graph=FakeMintGraphReader(),
        reference_writer=LiveArtifactReferenceWriter(store=store),
        artifact_store=stores.artifact_store,
        snapshot_reader=stores.snapshot_reader,
        version_writer=stores.version_writer,
        recipe_store=stores.recipe_store,
        version_lister=LiveVersionLister(store=store),
        export_store=LiveExportStore(store=store),
        description_store=LiveDescriptionStore(store=store),
        now=lambda: stores.now,
    )
    surface = presentation_surface(
        frame_store=LiveFrameStore(
            snapshots=stores.snapshot_reader,
            artifacts=stores.artifact_store,
            graph=FakeGraphReader(labels={}),
            reference_writer=FakeReferenceWriter(),
            allowances=None,
            now=lambda: stores.now,
        ),
        revision_store=FakeRevisionStore(),
        release_registry=BakedReleaseRegistry(),
    )

    def ask(pair, headers=None):
        """The reply of each route that serves the frame `pair`, the exports only for a frame
        with a recipe, which is what an export cites its sources from."""
        ops, ocv = pair
        links = LiveSnapshotReader(
            store=store, facts_stamp=EVERY_FACTS_ROW
        ).read_artifact_locations(ops, ocv)
        digest = frame_file_location(links, site=stores.analysis().site).artifact_digest
        derived = f"/api/datasets/derived/{ops}/{ocv}"
        described = f"/api/datasets/{ops}/{ocv}/description"
        replies = {
            "manifest": datasets.get(derived),
            "file": datasets.get(f"{derived}/file?format=csv&bundle=false"),
            "file by digest": datasets.get(f"{derived}/files/{digest}", follow_redirects=False),
            "description": datasets.get(described, headers=headers),
            "frame": presentation.get(f"/api/presentation/frames/{ops}/{ocv}"),
        }
        if pair == computed:
            body = {
                "frame": {"spec_id": ops, "content_version": ocv},
                "format": "csv",
                "bundle": False,
            }
            caller = {"x-forwarded-for": "198.51.100.1, 203.0.113.7"}
            replies["export"] = datasets.post("/api/datasets/exports", json=body, headers=caller)
            if exported:
                replies["export file"] = datasets.get(
                    f"/api/datasets/exports/{exported[0]}", follow_redirects=False
                )
        return replies

    def statuses(replies):
        return {name: reply.status_code for name, reply in replies.items()}

    exported = []
    with (
        datasets,
        TestClient(create_app([surface]), raise_server_exceptions=False) as presentation,
    ):
        first = ask(computed)
        exported.append(first["export"].json()["export_id"])
        served = {"manifest": 200, "file": 200, "file by digest": 302, "description": 200}
        served |= {"frame": 200}
        for pair in (withdrawn, _LISTED_ANALYSIS):
            before = ask(pair)
            assert statuses(before) == served | (
                {"export": 200, "export file": 302} if pair == computed else {}
            ), {name: reply.text for name, reply in before.items()}
        etag = {"if-none-match": ask(withdrawn)["description"].headers["etag"]}
        assert ask(withdrawn, etag)["description"].status_code == 304

        for name, reply in ask(unnamed).items():
            code = "frame_unavailable" if name == "frame" else "snapshot_not_found"
            assert (reply.status_code, reply.json()["code"]) == (404, code), (name, reply.text)
            if name == "frame":
                assert reply.json()["cause"]["code"] == "unknown"

        counted.down = True
        for name, reply in ask(withdrawn, etag).items():
            assert (reply.status_code, reply.json()["code"], reply.json()["retryable"]) == (
                503,
                "service_unavailable",
                True,
            ), (name, reply.text)
        counted.down = False

        with store.transaction() as tx:
            if cause == "withdrawn":
                v2_versions.insert_withdrawal(
                    tx, version_id=analysis_doubles.AID_V1, withdrawn_by="operator", reason="wrong"
                )
            else:
                tx.execute(
                    "INSERT INTO datasets.version_revocation "
                    "(subject_id, content_version, reason, trace_id, revoked_at) "
                    "VALUES (%s, %s, 'wrong', NULL, now())",
                    (analysis_doubles.POPULATION, analysis_doubles.POPULATION_V1),
                )
        for name, reply in ask(withdrawn, etag).items():
            expected = (404, "frame_unavailable") if name == "frame" else (410, "snapshot_revoked")
            assert (reply.status_code, reply.json()["code"]) == expected, (name, reply.text)
            assert reply.headers["cache-control"] == "no-store"
            if name == "frame":
                assert reply.json()["cause"]["code"] == "revoked"
        assert statuses(ask(_LISTED_ANALYSIS)) == served


@pytest.mark.parametrize(
    ("frame", "shown"),
    [
        ((_DATASET, _DERIVED), False),
        (_ANALYSIS, False),
        (_LATER_ANALYSIS, False),
        (_LISTED_ANALYSIS, False),
        ((_DATASET, _OTHER), True),
    ],
    ids=["version", "analysis", "analysis-of-an-analysis", "analysis-with-no-recipe", "standing"],
)
def test_an_unmapped_card_gives_nothing_from_a_withdrawn_version(
    presentation, store, copies, monkeypatch, frame, shown
):
    """The frame store here serves every frame, so each refusal is of the stored revision."""
    with store.transaction() as tx:
        _hold_v1_version(tx, *_ANALYSIS, roots=[(_DATASET, _OTHER), (_DATASET, _DERIVED)])
        _hold_v1_version(tx, *_LATER_ANALYSIS, roots=[_ANALYSIS])
        _hold_v1_version(tx, *_LISTED_ANALYSIS, inputs=[_OTHER, _DERIVED])
    ref = FrameRef(*frame)
    if ref.content_version.startswith("ocv_"):
        # The analysis has a stored frame as far as its retention goes, which a read naming the
        # frame needs. Nothing withdraws an analysis itself.
        monkeypatch.setattr(retention, "frame_retention", lambda *_, **__: {"pinned": True})
    frames = FakeFrameStore()
    frames.put(resolved_frame=exports._frame(ref))
    withdrawals = _CountedStore(store)
    cards = LivePresentationStore(store=presentation, check=refusing_withdrawn(withdrawals))
    token = "cmw_" + "a" * 22
    body = {"spec_id": ref.spec_id, "content_version": ref.content_version}
    create = {
        "intent": {**exports._INTENTS["bar_chart"], "frame_ref": body},
        "write_token": token,
    }
    path = "/api/presentation/components"
    render = {"frame": body}

    with _shares_client(presentation, store, frames, cards=cards) as client:
        created = client.post(path, json=create)
        assert created.status_code == 201, created.text
        card_id = created.json()["component_id"]
        path = f"{path}/{card_id}"
        headers = {"x-dfo-write-token": token, "x-dfo-principal": "refresh"}
        titled = client.patch(path, json={"intent": {"title": "Later"}}, headers=headers)
        assert titled.status_code == 200, titled.text
        map_fixtures._share(presentation, "oldOneAb", version=ref.content_version)
        with presentation.transaction() as tx:
            tx.execute(
                "UPDATE presentation.share_slot SET component_id = %s, frame_spec_id = %s "
                "WHERE share_id = 'oldOneAb'",
                (card_id, ref.spec_id),
            )

        slot = "/api/presentation/shares/oldOneAb/slots/1"

        def ask():
            replies, reads = {}, {}
            for name, request in {
                "read": lambda: client.get(path),
                "older": lambda: client.get(path, params={"revision": 1}),
                "data": lambda: client.get(f"{path}/revisions/1/data"),
                "render": lambda: client.post(
                    f"{path}/revisions/1/render", json=render, headers=headers
                ),
                "render data": lambda: client.get(
                    f"{path}/revisions/1/render/data", params=body, headers=headers
                ),
                "replay": lambda: client.post("/api/presentation/components", json=create),
                "unchanged": lambda: client.patch(
                    path, json={"intent": {"title": "Later"}}, headers=headers
                ),
                "slot": lambda: client.get(slot),
                "slot data": lambda: client.get(f"{slot}/data"),
                **{
                    f"slot {kind}": lambda kind=kind: client.get(
                        f"{slot}/data", params={"format": kind}
                    )
                    for kind in ("csv", "xlsx", "parquet")
                },
                "slot bundle": lambda: client.get(
                    f"{slot}/data", params={"format": "csv", "bundle": "true"}
                ),
            }.items():
                withdrawals.opened = 0
                replies[name] = request()
                reads[name] = withdrawals.opened
            assert set(reads.values()) == {1}, reads
            return replies

        def ask_again(first):
            """Each slot route as a reader that kept the first reply asks: with its ETag, and
            naming the frame it served, with and without that."""
            return [
                [
                    client.get(slot + route, params=params, headers=headers)
                    for name, route in (("slot", ""), ("slot data", "/data"))
                    for headers in ({}, {"if-none-match": first[name].headers["etag"]})
                    if params or headers
                ]
                for params in ({}, body)
            ]

        before = ask()
        assert {reply.status_code for reply in before.values()} == {200, 201}, {
            name: reply.text for name, reply in before.items()
        }
        assert before["read"].headers["cache-control"] == "private, no-cache"
        assert {before[name].headers["cache-control"] for name in ("slot", "slot data")} == {
            "no-cache"
        }
        kept, named = ask_again(before)
        assert [reply.status_code for reply in kept] == [304, 304]
        assert {reply.headers["cache-control"] for reply in kept} == {"no-cache"}
        assert [reply.status_code for reply in named] == [200, 304, 200, 304]
        _takedown(store, copies, presentation)
        after = ask()
        kept, named = ask_again(before)
        withdrawals.down = True
        unread = ask()
        kept_unread, named_unread = ask_again(before)

    if shown:
        for name in ("read", "older", "replay", "unchanged", "slot", "slot data", "slot csv"):
            assert after[name].content == before[name].content
        assert {reply.status_code for reply in after.values()} == {200, 201}
        assert [reply.status_code for reply in kept] == [304, 304]
        assert [reply.status_code for reply in named] == [200, 304, 200, 304]
    else:
        assert {n: (reply.status_code, reply.json()["code"]) for n, reply in after.items()} == {
            "read": (404, "frame_unavailable"),
            "older": (404, "frame_unavailable"),
            "data": (404, "frame_unavailable"),
            "render": (409, "frame_unavailable"),
            "render data": (409, "frame_unavailable"),
            "replay": (404, "frame_unavailable"),
            "unchanged": (404, "frame_unavailable"),
            **{name: (404, "frame_unavailable") for name in after if name.startswith("slot")},
        }
        assert {(r.status_code, r.json()["code"]) for r in (*kept, *named)} == {
            (404, "frame_unavailable")
        }
        refused = (*after.values(), *kept, *named)
        assert {r.json()["cause"]["code"] for r in refused} == {"revoked"}
    unread = (*unread.values(), *kept_unread, *named_unread)
    assert {(reply.status_code, reply.json()["code"]) for reply in unread} == {
        (503, "service_unavailable")
    }


_SLOT_STATES = {
    # The share's mode, and the frame its card and its slot are on.
    "clean": ("snapshot", "standing", "standing"),
    "withdrawn": ("snapshot", "gone", "gone"),
    "live clean": ("live", "standing", "standing"),
    "live withdrawn": ("live", "gone", "gone"),
    "moved to clean": ("live", "gone", "standing"),
    "moved to withdrawn": ("live", "standing", "gone"),
    # Snapshots made of slots that had moved.
    "kept after a move": ("snapshot", "gone", "standing"),
    "kept on withdrawn": ("snapshot", "standing", "gone"),
}
_MOVED = ("moved to clean", "kept after a move")


@pytest.mark.parametrize("kind", ["version", "slot pass", "recipe", "listed", "untraced"])
def test_each_slot_route_answers_for_the_frame_it_shows(
    presentation, store, copies, monkeypatch, kind
):
    """Each route is asked plainly, with the ETag a reader kept from before any check, naming the
    frame the slot showed then, and with both. Each kind of frame has one on standing data and one
    on data the takedown withdraws. `untraced` analyses name no inputs, so none is shown. Under
    `slot pass` the pass keeps the live slots, whose reads then run no check of their own.

    Each card has a title stating a figure. A slot that shows another frame than the card's drops
    it once the card's is withdrawn, from the reply, the file name and the bundle."""
    monkeypatch.setitem(
        exports._INTENTS, "bar_chart", {**exports._INTENTS["bar_chart"], "title": _FIGURE}
    )
    analysis = "ops_" + "7" * 32
    frames = {
        "standing": FrameRef(analysis, "ocv_" + "7" * 32),
        "gone": FrameRef(analysis, "ocv_" + "8" * 32),
    }
    if kind in ("version", "slot pass"):
        frames = {"standing": FrameRef(_DATASET, _OTHER), "gone": FrameRef(_DATASET, _DERIVED)}
    else:
        with store.transaction() as tx:
            for name, version in (("standing", _OTHER), ("gone", _DERIVED)):
                inputs = {
                    "recipe": {"roots": [(_DATASET, version)]},
                    "listed": {"inputs": [version]},
                    "untraced": {},
                }[kind]
                _hold_v1_version(tx, analysis, frames[name].content_version, **inputs)
        # The analysis has a stored frame as far as its retention goes.
        monkeypatch.setattr(retention, "frame_retention", lambda *_, **__: {"pinned": True})

    drawn = FakeFrameStore()
    unchecked = LivePresentationStore(store=presentation, check=lambda *frames: None)
    checked = LivePresentationStore(store=presentation, check=refusing_withdrawn(store))
    cards = {
        name: exports._create(
            member="bar_chart",
            frame_store=drawn,
            revision_store=unchecked,
            release_registry=BakedReleaseRegistry(),
            frame_ref=ref,
        ).component_id
        for name, ref in frames.items()
    }
    shares, shown = {}, {}
    for number, (state, (mode, card, slot)) in enumerate(_SLOT_STATES.items()):
        share_id = shares[state] = f"slotOne{number}"
        shown[state] = frames[slot]
        monkeypatch.setattr(map_fixtures, "_CARD", cards[card])
        held = frames[slot if mode == "snapshot" else card]
        map_fixtures._share(presentation, share_id, mode=mode, version=held.content_version)
        with presentation.transaction() as tx:
            tx.execute(
                "UPDATE presentation.share_slot SET frame_spec_id = %s WHERE share_id = %s",
                (held.spec_id, share_id),
            )
        if mode == "live":
            now = datetime.now(UTC)
            assert LiveShareStore(store=presentation).set_slot_check(
                share_id=share_id,
                slot=1,
                card=ShareCard(component_id=cards[card], revision=1, frame=frames[card]),
                check=SlotCheck(
                    frame=frames[slot],
                    freshness="current",
                    checked_at=now,
                    next_check_at=now + timedelta(days=1),
                ),
                read=None,
            )

    def ask(client, kept=None):
        """Each route of each slot, plain and naming its frame, with the ETags of `kept`."""
        return {
            (state, route, named): client.get(
                f"/api/presentation/shares/{share_id}/slots/1{route}",
                params=exports._frame_ref_body(shown[state]) if named else {},
                headers={"if-none-match": kept[state, route, named].headers.get("etag", "")}
                if kept
                else {},
            )
            for state, share_id in shares.items()
            for route in ("", "/data")
            for named in (False, True)
        }

    def answers(replies):
        """What each state answers, the same on both routes."""
        found = {}
        for (state, _, named), reply in replies.items():
            answer = reply.status_code
            if answer == 200:
                answer = reply.json()["frame"]["content_version"]
            elif answer != 304:
                answer = (answer, reply.json()["code"], reply.json()["cause"]["code"])
            found.setdefault((state, named), set()).add(answer)
        assert {len(each) for each in found.values()} == {1}, found
        return {key: each.pop() for key, each in found.items()}

    def titled(client):
        """The slots that give out the figure, where a slot gives it in every place or in none."""
        found = set()
        for state, share_id in shares.items():
            slot = f"/api/presentation/shares/{share_id}/slots/1"
            card = client.get(slot)
            if card.status_code != 200:
                continue
            bundle = client.get(f"{slot}/data", params={"format": "csv", "bundle": "true"})
            plain = client.get(f"{slot}/data", params={"format": "csv"})
            assert (bundle.status_code, plain.status_code) == (200, 200)
            members = b"".join(exports._unzip(bundle.content).values()).decode()
            places = {
                _FIGURE in card.text,
                _FIGURE in members,
                "812" in bundle.headers["content-disposition"],
                "812" in plain.headers["content-disposition"],
            }
            assert len(places) == 1, state
            assert card.json()["resolved_payload"]["component"]["title"]["text"]
            if places.pop():
                found.add(state)
        return found

    every = [(state, named) for state in _SLOT_STATES for named in (False, True)]
    with _shares_client(presentation, store, drawn, cards=unchecked) as client:
        kept = ask(client)
    assert answers(kept) == {(state, named): shown[state].content_version for state, named in every}

    with _shares_client(presentation, store, drawn, cards=checked) as client:
        if kind == "slot pass":
            deps = getattr(client.app.state, SHARES_DEPS_SLOT.name)
            deps.slot_pass = SimpleNamespace(keeping=SimpleNamespace(store=store))
            monkeypatch.setenv("DFO_V2_KEEPING", "1")
            monkeypatch.setenv("DFO_V2_LIVE_SLOT_PASS", "1")
        if kind != "untraced":
            assert answers(ask(client, kept)) == dict.fromkeys(every, 304)
            assert titled(client) == set(_SLOT_STATES)
        _takedown(store, copies, presentation)
        first, second = ask(client), ask(client, kept)
        fresh, again = answers(first), answers(second)
        still_titled = titled(client)
        settled = answers(ask(client, ask(client))) if kind != "untraced" else {}

    if kind == "untraced":
        refused = dict.fromkeys(every, (404, "frame_unavailable", "unknown"))
        assert (fresh, again) == (refused, refused)
        return
    revoked = (404, "frame_unavailable", "revoked")
    standing = frames["standing"].content_version
    changed = {
        **{
            (state, named): revoked
            for state in ("withdrawn", "live withdrawn", "kept on withdrawn")
            for named in (False, True)
        },
        # The slot goes back to its card's own frame, which stands.
        ("moved to withdrawn", False): standing,
        ("moved to withdrawn", True): revoked,
    }
    assert fresh == dict.fromkeys(every, standing) | changed
    # A reply kept from before has the title a moved slot no longer gives.
    redrawn = {(state, named): standing for state in _MOVED for named in (False, True)}
    assert again == dict.fromkeys(every, 304) | redrawn | changed
    assert first["moved to withdrawn", "", False].json()["freshness"] == "stale"
    assert {
        reply.headers["cache-control"]
        for (_, _, named), reply in second.items()
        if reply.status_code == 304 and not named
    } == {"no-cache"}
    assert still_titled == {"clean", "live clean", "moved to withdrawn"}
    assert {key for key, answer in settled.items() if answer == 304} == {
        key for key, answer in fresh.items() if answer == standing
    }


def test_the_shares_door_a_deployment_builds_refuses_withdrawn_data(
    presentation, store, copies, monkeypatch
):
    """No revision store is given, so the door builds its own over the shared pools."""
    frames = FakeFrameStore()
    _stored_card(presentation, store, frames, monkeypatch, _DERIVED)
    map_fixtures._share(presentation, "oldOneAb", version=_DERIVED)
    for module in (share_operations, components_door):
        monkeypatch.setattr(module, "presentation_shared_pool", lambda: presentation.connections)
        monkeypatch.setattr(module, "close_presentation_pool", lambda: None)
        monkeypatch.setattr(module, "dataset_shared_pool", lambda: store.connections)
        monkeypatch.setattr(module, "close_dataset_pool", lambda: None)
    surface = presentation_surface(
        frame_store=frames,
        release_registry=BakedReleaseRegistry(),
        snapshot_reader=LiveSnapshotReader(store=store, facts_stamp=NO_FACTS),
        allowances=Allowances(limit=50),
        caller_settings=CallerSettings(caller_hmac_key=SecretStr("takedown-test-key")),
    )
    slot = "/api/presentation/shares/oldOneAb/slots/1"
    with TestClient(create_app([surface]), raise_server_exceptions=False) as client:
        before = [client.get(slot + route) for route in ("", "/data")]
        assert [reply.status_code for reply in before] == [200, 200]
        _takedown(store, copies, presentation)
        after = [client.get(slot + route) for route in ("", "/data")]
    assert [(reply.status_code, reply.json()["cause"]["code"]) for reply in after] == [
        (404, "revoked")
    ] * 2


def test_a_share_reads_the_standing_of_all_its_new_cards_at_once(presentation, store, copies):
    withdrawals, drawn = _CountedStore(store), FakeFrameStore()
    cards = LivePresentationStore(store=presentation, check=refusing_withdrawn(withdrawals))
    named = [
        {
            "component_id": exports._create(
                member="bar_chart",
                frame_store=drawn,
                revision_store=cards,
                release_registry=BakedReleaseRegistry(),
                frame_ref=FrameRef(_DATASET, version),
            ).component_id,
            "revision": 1,
        }
        for version in (_OTHER, _HEAD, _DERIVED)
    ]
    path = "/api/presentation/shares"

    def send(client, method, path, cards, **headers):
        withdrawals.opened = 0
        body = {"cards": cards} | ({"latest": True} if method == "POST" else {})
        reply = client.request(method, path, json=body, headers=headers)
        return reply, withdrawals.opened

    with _shares_client(presentation, store, drawn, cards=cards) as client:
        made, reads = send(client, "POST", path, named)
        assert (made.status_code, reads) == (201, 1), made.text
        _takedown(store, copies, presentation)
        refused, reads = send(client, "POST", path, named)
        assert (refused.json()["cause"]["code"], reads) == ("revoked", 1)
        own = f"{path}/{made.json()['id']}"
        token = {"x-dfo-write-token": made.json()["write_token"]}
        # A card the share shows already stays, and is not asked about. Its slot is.
        kept, reads = send(client, "PUT", own, named[::-1], **token)
        assert (kept.status_code, reads) == (200, 0), kept.text
        withdrawn = [client.get(f"{own}/slots/1{route}") for route in ("", "/data")]
    assert [(reply.status_code, reply.json()["cause"]["code"]) for reply in withdrawn] == [
        (404, "revoked")
    ] * 2


_SECOND_CARD = "cmp_second"


def _two_card_share(presentation, old_id, *, mode, owner, revision=1):
    """Record a share revision with `_CARD` on `_DERIVED` and `_SECOND_CARD` on `_OTHER`."""
    map_fixtures._share(
        presentation, old_id, mode=mode, owner=owner, kind="canvas", revision=revision
    )
    with presentation.transaction() as tx:
        tx.execute(
            "INSERT INTO presentation.share_slot (share_id, revision, slot, component_id, "
            "component_revision, frame_spec_id, frame_content_version) VALUES (%s, %s, 2, %s, 1, %s, %s)",
            (old_id, revision, _SECOND_CARD, _DATASET, _OTHER),
        )


def _expire(store, version):
    """Expire a version no one holds any more."""
    with store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.hold SET released_at = now() "
            "WHERE version_id = %s AND released_at IS NULL",
            (version,),
        )
        tx.execute(
            "UPDATE datasets.v2_version SET kept_at = NULL, "
            "expires_at = now() - interval '1 day' WHERE id = %s",
            (version,),
        )


def _shares_client(presentation, store, frames, *, cards=None):
    surface = presentation_surface(
        frame_store=frames,
        dataset_store=store,
        revision_store=cards
        or LivePresentationStore(store=presentation, check=refusing_withdrawn(store)),
        release_registry=BakedReleaseRegistry(),
        snapshot_reader=LiveSnapshotReader(store=store, facts_stamp=NO_FACTS),
        live_refresh=LiveRefreshPrincipal(header="x-dfo-principal", principal="refresh"),
        share_store=LiveShareStore(store=presentation),
        allowances=Allowances(limit=50),
        caller_settings=CallerSettings(caller_hmac_key=SecretStr("takedown-test-key")),
    )
    return TestClient(
        create_app([surface]),
        headers={"x-forwarded-for": "203.0.113.7"},
        raise_server_exceptions=False,
    )


def _stored_card(presentation, store, frames, monkeypatch, version):
    """Store a bar chart on `version` and make it the card that `_share` shows."""
    card = exports._create(
        member="bar_chart",
        frame_store=frames,
        revision_store=LivePresentationStore(store=presentation, check=refusing_withdrawn(store)),
        release_registry=BakedReleaseRegistry(),
        frame_ref=FrameRef(_DATASET, version),
    )
    monkeypatch.setattr(map_fixtures, "_CARD", card.component_id)
    return card


def _set_payload(presentation, share_id, payload):
    with presentation.transaction() as tx:
        tx.execute(
            "UPDATE presentation.share SET payload = %s WHERE id = %s",
            (json.dumps(payload), share_id),
        )


# A card in the first slot, and what a person called it and another card.
_HELD = {
    "widgets": [{"id": "held", "kind": "chart", "turn": 1, "slot": 0}],
    "titles": {"held": "55.3 million", "typed": "Mine"},
    "notes": {"held": "It rose to 55.3 million", "typed": "Mine"},
}
_HELD_UNNAMED = _HELD | {"titles": {"typed": "Mine"}, "notes": {"typed": "Mine"}}


_RUNTIME_ROLE = "presentation-runtime-placeholder@ci.dev"


def _withdrawal_of(presentation, component):
    with presentation.transaction() as tx:
        return tx.fetch_all(
            "SELECT * FROM presentation.component_withdrawal WHERE component_id = %s", (component,)
        )


def _withdraw_lines(capsys, component):
    from dfo_apis.maintenance import upkeep

    capsys.readouterr()
    status = upkeep.withdraw_component_command(
        component_id=component, reason="the title is wrong", by="operator"
    )
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    named = {}
    for line in lines:
        if line["event"] == "datasets_component_withdrawal_shares":
            named[line["shown_in"]] = set(line["share_ids"])
    return status, lines[-1], named


@pytest.mark.parametrize("target", ["card", "slot"])
def test_a_v1_share_stops_showing_what_an_operator_withdrew(
    presentation, store, copies, monkeypatch, capsys, target
):
    """An operator withdraws the component of a card, or of one slot that shows it."""
    _takedown_lines(monkeypatch, capsys, store, copies, presentation)
    frames = FakeFrameStore()
    card = _stored_card(presentation, store, frames, monkeypatch, _OTHER)
    live, fixed, turned = "liveOneA", "oldOneAb", "oldTwoAb"
    map_fixtures._share(presentation, live, version=_OTHER, mode="live")
    map_fixtures._share(presentation, fixed, version=_OTHER)
    map_fixtures._share(presentation, turned, version=_OTHER, mode="live")
    assert map_fixtures._map(presentation, store, copies).deferred == 0
    # v1 retires the slot's component when its share becomes a snapshot, which hides nothing.
    LiveShareStore(store=presentation).snapshot_share(
        share_id=turned,
        revision=1,
        frames={1: FrameRef(_DATASET, _OTHER)},
        renderings={},
    )
    token = "shw_" + "a" * 43
    with presentation.transaction() as tx:
        tx.execute(
            "UPDATE presentation.share SET write_token_sha256 = %s WHERE id = %s",
            (write_token_digest(token), live),
        )
        tx.execute("UPDATE presentation.share SET title = 'Aid rose to 55.3 million'")
    # `fixed` has no page of its own, so its title alone states the figure.
    held = {live: _HELD, fixed: None, turned: _HELD}
    for share, payload in held.items():
        _set_payload(presentation, share, payload)
    old_id = card.component_id if target == "card" else f"{live}:1"
    component = mapping.mapped_component_id(presentation, old_id)
    assert component is not None

    def read(client, headers=None):
        return {
            (share, route): client.get(
                f"/api/presentation/shares/{share}/slots/1{route}",
                headers=(headers or {}).get((share, route)),
            )
            for share in (live, fixed, turned)
            for route in ("", "/data")
        }

    def page(client, share_id):
        return client.get(f"/api/presentation/shares/{share_id}").json()["payload"]

    clean = _chat_card("clean", (_DATASET, _OTHER))
    stored = _conversation(
        _chat_card("by-component", (_DATASET, _OTHER), ref={"component_id": component}),
        _chat_card(
            "by-card", (_DATASET, _OTHER), ref={"component_id": card.component_id, "revision": 1}
        ),
        clean,
    )
    made = _conversation(clean, made=component)
    with _shares_client(presentation, store, frames) as client:
        before = read(client)
        assert {reply.status_code for reply in before.values()} == {200}, before
        ids = {name: _create_share(client, each) for name, each in (("s", stored), ("m", made))}
        assert [page(client, each) for each in ids.values()] == [stored, made]

        reached = {live, fixed, turned} if target == "card" else {live}
        named = {
            "cards": {ids["s"]},
            "slots": reached,
            "text": {*ids.values(), *reached},
        }
        for changed in (True, False):
            status, line, shares = _withdraw_lines(capsys, component)
            assert (status, line["changed"], shares) == (0, changed, named)
            assert line["shares_affected"] == len(named["text"])
        # A client that kept the card from before the withdrawal gets no 304 either.
        kept = {key: {"if-none-match": reply.headers["etag"]} for key, reply in before.items()}
        for headers in (None, kept):
            for (share, route), reply in read(client, headers).items():
                if share in reached:
                    assert (reply.status_code, reply.json()["code"]) == (404, "not_found"), (
                        share,
                        route,
                    )
                else:
                    assert reply.status_code == (200 if headers is None else 304)
        for share, payload in held.items():
            shown = client.get(f"/api/presentation/shares/{share}").json()
            assert (shown["title"] is None) is (share in reached)
            assert shown["payload"] == (_HELD_UNNAMED if payload and share in reached else payload)
        replaced = client.put(
            f"/api/presentation/shares/{live}",
            json={"cards": [{"component_id": card.component_id, "revision": 1}]},
            headers={"x-dfo-write-token": token},
        )
        assert replaced.status_code == (404 if target == "card" else 200), replaced.text

        lost = ["by-component", "by-card"][: 2 if target == "card" else 1]
        shown = page(client, ids["s"])
        _withheld_words(shown)
        texts = [widget["id"] for widget in shown["widgets"] if widget["kind"] == "text"]
        assert texts == lost
        assert not any(f"rows of {each}" in json.dumps(shown) for each in lost)
        assert shown["titles"].keys() == shown["notes"].keys() == stored["titles"].keys() - {*lost}
        _withheld_words(page(client, ids["m"]))
        for payload, issues in (
            (stored, [(f"/payload/widgets/{n}", each) for n, each in enumerate(lost)]),
            (made, [("/payload", None)]),
        ):
            refused = client.post(
                "/api/presentation/shares",
                json={"cards": [], "latest": False, "kind": "conversation", "payload": payload},
            )
            assert (refused.status_code, refused.json()["code"]) == (404, "frame_unavailable")
            assert [
                (issue["pointer"], issue.get("member")) for issue in refused.json()["issues"]
            ] == issues


def test_a_card_in_a_share_shows_again_once_its_version_is_issued_again(
    presentation, store, copies, monkeypatch, capsys
):
    """A stored card has no withdrawal of its own, and a chart that the takedown withdrew does."""
    run = _takedown_lines(monkeypatch, capsys, store, copies, presentation)
    frames = FakeFrameStore()
    _stored_card(presentation, store, frames, monkeypatch, _INPUT)
    map_fixtures._share(presentation, "oldOneAb", version=_INPUT)
    assert map_fixtures._map(presentation, store, copies).deferred == 0
    stored = _conversation(_chat_card("held", (_DATASET, _INPUT)))
    with _shares_client(presentation, store, frames) as client:
        share = _create_share(client, stored)

        def shown():
            return client.get(f"/api/presentation/shares/{share}").json()["payload"]

        assert shown() == stored
        _, lines = run()
        [taken] = [line for line in lines if line["event"] == "datasets_version_taken_down"]
        charts = taken["components_withdrawn"]
        assert charts
        for _ in range(2):
            _withheld_words(shown())
            assert "stored rows of held" not in json.dumps(shown())
            lift_block(
                store,
                _DATASET,
                lifted_by="operator",
                reason="the rows are right",
                serving=None,
                apply=True,
                reissue=[_INPUT],
            )
        with store.transaction() as tx:
            v2_versions.lock_retention(tx)
            began = datetime.now(UTC) + timedelta(seconds=1)
            assert takedown_causes.end(tx, _INPUT, read_at=began, job="build")

        assert shown() == stored
    for chart in charts:
        assert writer_fixtures._component(presentation, chart)["withdrawn_at"] is not None


@pytest.mark.parametrize("cause", ["owner_withdrawn", f"takedown:{_INPUT}"])
def test_an_operator_takes_over_a_withdrawal_and_stored_shares_withhold_the_card(
    presentation, store, copies, monkeypatch, capsys, cause
):
    """An owner's withdrawal, or a takedown's, leaves a stored share as it was. The operator's
    replaces it once and keeps the first cause, through a function that is the one way the
    runtime role can change a cause."""
    _takedown_lines(monkeypatch, capsys, store, copies, presentation)
    drawn = _write(
        presentation, store, copies, _SOURCE.model_copy(update={"cite": None, "counts": ()})
    ).component_id
    payload = _conversation(_chat_card("w1", (_DATASET, _OTHER), ref={"component_id": drawn}))
    with _shares_client(presentation, store, FakeFrameStore()) as client:
        share_id = _create_share(client, payload)
        assert withdraw_component(
            presentation=presentation, datasets=store, component_id=drawn, cause=cause, by="someone"
        )
        assert client.get(f"/api/presentation/shares/{share_id}").json()["payload"] == payload
        [first] = _withdrawal_of(presentation, drawn)
        for changed in (True, False):
            status, line, named = _withdraw_lines(capsys, drawn)
            assert (status, line["changed"], line["earlier_cause"]) == (0, changed, cause)
            assert named == {"cards": {share_id}, "text": {share_id}}
            [raised] = _withdrawal_of(presentation, drawn)
            assert raised == first | {
                "cause": "admin:the title is wrong",
                "withdrawn_by": "operator",
                "earlier_cause": cause,
                "earlier_withdrawn_by": "someone",
                "raised_at": raised["raised_at"],
            }
            assert raised["raised_at"] >= first["withdrawn_at"]
        _withheld_words(client.get(f"/api/presentation/shares/{share_id}").json()["payload"])

    raising = "presentation.raise_withdrawal_to_operator(text, text, text)"
    with presentation.transaction() as tx:
        [allowed] = tx.fetch_all(
            "SELECT has_function_privilege(%s, %s, 'EXECUTE') AS runs, "
            "has_function_privilege('public', %s, 'EXECUTE') AS anyone, "
            "has_column_privilege(%s, 'presentation.component_withdrawal', 'cause', 'UPDATE') "
            "AS writes",
            (_RUNTIME_ROLE, raising, raising, _RUNTIME_ROLE),
        )
    assert allowed == {"runs": True, "anyone": False, "writes": False}


@pytest.mark.parametrize("gone", ["withdrawn", "withdrawn-and-deleted", "expired", "deleted"])
def test_a_slot_card_refuses_only_a_frame_that_was_taken_down(
    presentation, store, copies, monkeypatch, gone
):
    """The card has no v2 component, as on a deployment with the component features off."""
    frames = FakeFrameStore()
    _stored_card(presentation, store, frames, monkeypatch, _OTHER)
    map_fixtures._share(presentation, "oldOneAb", version=_OTHER)
    path = "/api/presentation/shares/oldOneAb/slots/1"
    with _shares_client(presentation, store, frames) as client:
        before = client.get(path)
        assert before.status_code == 200, before.text
        with store.transaction() as tx:
            if gone.startswith("withdrawn"):
                v2_versions.insert_withdrawal(
                    tx, version_id=_OTHER, withdrawn_by="operator", reason="wrong values"
                )
        if gone == "expired":
            _expire(store, _OTHER)
        if gone.endswith("deleted"):
            connection = connect_live()
            connection.cursor().execute("DELETE FROM datasets.v2_version WHERE id = %s", (_OTHER,))
            connection.commit()
            connection.close()
        after = client.get(path)
        unkept = {key: value for key, value in before.json().items() if key != "retention"}
        if gone.startswith("withdrawn"):
            assert (after.status_code, after.json()["code"]) == (404, "frame_unavailable")
            assert after.json()["cause"]["code"] == "revoked"
        else:
            assert after.status_code == 200, after.text
            assert {k: v for k, v in after.json().items() if k != "retention"} == unkept


def _component_client(store, presentation, tmp_path):
    return ComponentClient(
        build_v2_app(
            [RouteGroup.COMPONENTS],
            datasets=_rig(store, tmp_path).runtime,
            component_store=presentation,
            component_writes=True,
            legacy_frames=SavedFrames(),
        )
    )


@pytest.mark.parametrize("mode", ["snapshot", "live"])
@pytest.mark.parametrize("gone", ["withdrawn", "expired", "input-expired"])
@pytest.mark.parametrize("change", ["revision", "owner", "first-map"])
@pytest.mark.usefixtures("saved_card_reader")
def test_a_share_with_an_unavailable_frame_maps_and_stays_editable(
    presentation, store, copies, tmp_path, monkeypatch, change, gone, mode
):
    old_id = "oldOneAb"
    map_fixtures._card_revision(presentation, 1, _DERIVED)
    with monkeypatch.context() as patch:
        patch.setattr(map_fixtures, "_CARD", _SECOND_CARD)
        map_fixtures._card_revision(presentation, 1, _OTHER)
    _two_card_share(presentation, old_id, mode=mode, owner=None if change == "owner" else "account")
    if change != "first-map":
        assert map_fixtures._map(presentation, store, copies).deferred == 0
    page = mapping.mapped_component_id(presentation, old_id)

    if gone == "withdrawn":
        assert not _takedown(store, copies, presentation).failed
    else:
        _expire(store, _INPUT if gone == "input-expired" else _DERIVED)
    if change == "revision":
        _two_card_share(presentation, old_id, mode=mode, owner="account", revision=2)
    elif change == "owner":
        assert mapping.reconcile_owners(presentation, {old_id: "account"}) == 1

    assert map_fixtures._map(presentation, store, copies).deferred == 0
    assert map_fixtures._map(presentation, store, copies) == mapping.Mapped(0, 0, None)
    mapped = mapping.mapped_component_id(presentation, old_id)
    assert mapped is not None and page in (None, mapped)
    card = mapping.mapped_component_id(presentation, map_fixtures._CARD)
    assert card is not None
    withdrawn_at = writer_fixtures._component(presentation, card)["withdrawn_at"]
    assert (withdrawn_at is not None) == (gone == "withdrawn")

    headers = install_signer(tmp_path, monkeypatch)(sub="account")
    with _component_client(store, presentation, tmp_path) as client:
        shown = client.get(f"/v2/components/{old_id}?expand=items", headers=headers)
        assert shown.status_code == 200, shown.text
        first, available = shown.json()["items"]
        if gone == "input-expired":
            # The saved frame is readable, so the page shows it and holds it.
            assert first["drawn_on"]["version"] == _DERIVED
            first = first["id"]
        assert isinstance(first, str)
        assert available["drawn_on"]["version"] == _OTHER
        path = f"/v2/components/{mapped}"
        etag = client.get(path, headers=headers).headers["etag"]
        edited = client.patch(
            path,
            json={"title": "Edited"},
            headers={
                **headers,
                "If-Match": etag,
                "Content-Type": "application/merge-patch+json",
            },
        )
        assert edited.status_code == 200, edited.text
        assert edited.json()["title"] == "Edited"
        assert edited.json()["items"] == [first, available["id"]]
    assert ("component", mapped) in _holders(store, _OTHER)
    held = gone == "input-expired"
    assert (("component", mapped) in _holders(store, _DERIVED)) == held
    with store.transaction() as tx:
        saved = v2_versions.get_version(tx, _DERIVED)
    assert (saved.expires_at is None) == held or gone == "withdrawn"
    assert gone != "input-expired" or _holders(store, _INPUT) == set()


def test_an_owner_edits_a_component_whose_frame_outlives_an_input(
    presentation, store, copies, tmp_path, monkeypatch
):
    headers = install_signer(tmp_path, monkeypatch)(sub="account")
    body = {"kind": "source", "source": {"dataset": _DATASET, "version": _DERIVED}}
    with _component_client(store, presentation, tmp_path) as client:
        created = _write(
            presentation,
            store,
            copies,
            _SOURCE.model_copy(
                update={"cite": None, "counts": (), "editing_state": {**body, "published": True}}
            ),
        )
        holder = ("component", created.component_id)
        _expire(store, _INPUT)
        path = f"/v2/components/{created.component_id}"
        shown = client.get(path, headers=headers)
        assert shown.status_code == 200, shown.text
        merge = {"Content-Type": "application/merge-patch+json"}
        edited = client.patch(
            path,
            json={"title": "Edited"},
            headers={**headers, **merge, "If-Match": shown.headers["etag"]},
        )
        assert edited.status_code == 200, edited.text
        assert _holders(store, _DERIVED) == {holder}

        # A new component, and a citation, still need every input.
        new = client.post("/v2/components", json={**body, "title": "New"}, headers=headers)
        cited = client.post("/v2/components", json={**body, "kind": "citation"}, headers=headers)
        assert {(reply.status_code, reply.json()["code"]) for reply in (new, cited)} == {
            (410, "version_expired")
        }
    assert _holders(store, _DERIVED) == {holder}


@pytest.mark.parametrize("mapped_first", [True, False])
@pytest.mark.usefixtures("saved_card_reader")
def test_a_page_maps_a_later_revision_of_a_withdrawn_card_as_its_id(
    presentation, store, copies, tmp_path, monkeypatch, mapped_first
):
    from dfo_apis.maintenance import upkeep

    monkeypatch.setenv("PRESENTATION_STORE_RUNTIME_DB_USER", "presentation-runtime")
    monkeypatch.setattr(upkeep, "presentation_shared_pool", lambda: presentation.connections)
    monkeypatch.setattr(upkeep, "close_presentation_pool", lambda: None)
    map_fixtures._card_revision(presentation, 1, _DERIVED)
    if mapped_first:
        assert map_fixtures._map(presentation, store, copies).deferred == 0
    map_fixtures._card_revision(presentation, 2, _OTHER)
    for old_id, mode in (("oldOneAb", "snapshot"), ("liveOneA", "live")):
        map_fixtures._share(presentation, old_id, card_revision=2, version=_OTHER, mode=mode)
    _takedown(store, copies, presentation)

    assert map_fixtures._map(presentation, store, copies).deferred == 0
    assert map_fixtures._map(presentation, store, copies) == mapping.Mapped(0, 0, None)
    assert upkeep.unfinished_takedowns(store) == []
    with presentation.transaction() as tx:
        card = tx.fetch_one(
            "SELECT m.comp_id, c.withdrawn_at FROM presentation.v2_component_map m "
            "JOIN presentation.v2_component c ON c.id = m.comp_id WHERE m.old_id = %s",
            (map_fixtures._CARD,),
        )
    assert card["withdrawn_at"] is not None
    with _component_client(store, presentation, tmp_path) as client:
        saved = client.get("/v2/components/oldOneAb?expand=items")
        assert saved.status_code == 200, saved.text
        assert saved.json()["items"] == [card["comp_id"]]
        (slot,) = client.get("/v2/components/liveOneA?expand=items").json()["items"]
        assert slot["drawn_on"]["version"] == _OTHER


@pytest.mark.parametrize("mapped", [True, False])
def test_remint_skips_a_card_withdrawn_by_a_takedown(presentation, store, copies, capsys, mapped):
    map_fixtures._card_revision(presentation, 1, _DERIVED)
    with presentation.transaction() as tx:
        tx.execute(
            "UPDATE presentation.component_revision SET resolved_payload = resolved_payload || %s",
            (json.dumps({"description": {"title": "Aid"}}),),
        )
    if mapped:
        assert map_fixtures._map(presentation, store, copies).deferred == 0
    _takedown(store, copies, presentation)
    capsys.readouterr()

    failed = run_remint_card_descriptions(
        presentation=presentation,
        revision_store=LivePresentationStore(store=presentation, check=refusing_withdrawn(store)),
        frame_store=FakeFrameStore(),
        release_registry=BakedReleaseRegistry(),
        vocabulary_source=MagicMock(),
        descriptions=MagicMock(),
        apply=True,
        every=True,
    )
    assert failed == 0
    skipped, counts = map(json.loads, capsys.readouterr().out.splitlines())
    assert skipped["event"] == "presentation_card_remint_skipped"
    assert skipped["component_digest"] == key_digest("component", map_fixtures._CARD)
    assert {key: counts[key] for key in ("selected", "revised", "skipped", "failed")} == {
        "selected": 1,
        "revised": 0,
        "skipped": 1,
        "failed": 0,
    }


_OLD_DATASET = "spec_" + "b" * 32
_OLD_VERSION = "cv_" + "e" * 32


def _chat_card(card_id, frame=None, **members):
    """A card as the website stores one with no slot: its values beside the frame it drew."""
    named = {"frame": {"spec_id": frame[0], "content_version": frame[1]}} if frame else {}
    data = {"rows": [{"year": 2020, "value": f"stored rows of {card_id}"}]}
    return {"id": card_id, "kind": "chart", "turn": 1, "data": data, **named, **members}


_ASKED = {"role": "user", "text": "How did it change?", "turn": 1, "harnessTurn": 0}
_ANSWERED = {"role": "user", "text": "Since 2010", "answer": True, "turn": 2}
_CLICKED = "assistant: why 55.3 million?"
_TYPED = {"id": "typed", "kind": "text", "title": "Mine", "body": "What I make of it"}


def _conversation(*widgets, made="cmp_unstored", **members):
    """The payload of a "Chat + Canvas" share, in the members the website stores. Each text the
    assistant wrote says so."""
    return {
        "title": "How did it change?",
        "messages": [
            _ASKED,
            {
                "role": "bot",
                "text": "assistant: it rose to 55.3 million",
                "followups": [_CLICKED],
                "chips": [{"kind": "apply_choice", "label": "assistant: per 55.3 million"}],
                "plan": {"summary": "assistant: compare 55.3 million"},
            },
            {**_ANSWERED, "asked": "assistant: since when did it reach 55.3 million?"},
            {"role": "user", "text": _CLICKED, "turn": 3},
            {"role": "user", "text": "assistant: per 55.3 million", "turn": 4},
        ],
        "activity": [
            {
                "turn": 1,
                "prompt": _ASKED["text"],
                "tools": [
                    {"id": "s1", "name": "Reading data", "state": "complete"},
                    {"id": "s2", "name": "Drawing", "summary": "assistant: 55.3 million"},
                    {"id": "s3", "name": "assistant: at 55.3 million", "widgetId": made},
                ],
            },
            {"turn": 3, "prompt": _CLICKED, "tools": []},
        ],
        "textCards": [_TYPED],
        "widgets": list(widgets),
        "titles": {widget["id"]: f"title of {widget['id']}" for widget in widgets},
        "notes": {widget["id"]: f"note of {widget['id']}" for widget in widgets},
        **members,
    }


@pytest.mark.parametrize("by", ["takedown", "operator"])
def test_a_page_loses_the_words_about_a_card_its_slot_was_given_before(
    presentation, store, copies, monkeypatch, capsys, by
):
    """Two slots were given `_CARD` on `_DERIVED` at first: a change put another card in one and
    emptied the other. A third was given the other card, on clean data, and served `_DERIVED`
    later, so its title goes and the words about the card as shared stay."""
    run = _takedown_lines(monkeypatch, capsys, store, copies, presentation)
    replaced, emptied, later = "liveOneA", "oldOneAb", "liveTwoA"
    map_fixtures._card_revision(presentation, 1, _DERIVED)
    map_fixtures._share(presentation, replaced, version=_DERIVED, mode="live", kind="conversation")
    map_fixtures._share(presentation, emptied, version=_DERIVED, kind="conversation")
    component = None
    if by == "operator":
        assert map_fixtures._map(presentation, store, copies).deferred == 0
        component = mapping.mapped_component_id(presentation, map_fixtures._CARD)
    with pytest.MonkeyPatch.context() as other:
        other.setattr(map_fixtures, "_CARD", _SECOND_CARD)
        map_fixtures._share(presentation, replaced, revision=2, version=_OTHER)
        map_fixtures._share(presentation, later, version=_OTHER, mode="live", kind="conversation")
    map_fixtures._share(presentation, emptied, revision=2, card_revision=None)
    with presentation.transaction() as tx:
        tx.execute(
            "INSERT INTO presentation.served_frame (share_id, slot, component_id, "
            "component_revision, frame_spec_id, frame_content_version) "
            "VALUES (%s, 1, %s, 1, %s, %s)",
            (later, _SECOND_CARD, _DATASET, _DERIVED),
        )
    payload = _conversation({"id": "held", "kind": "chart", "turn": 1, "slot": 0})
    for share_id in (replaced, emptied, later):
        _set_payload(presentation, share_id, payload)

    with _shares_client(presentation, store, FakeFrameStore()) as client:

        def page(share_id):
            return client.get(f"/api/presentation/shares/{share_id}").json()["payload"]

        assert all(page(share_id) == payload for share_id in (replaced, emptied, later))
        if by == "takedown":
            _, named = _reported(run()[1], "datasets_version_taken_down")
            assert named == {"text": {replaced, emptied, later}}
            assert page(later) == payload | {"titles": {}, "notes": {}}
        else:
            _, line, named = _withdraw_lines(capsys, component)
            assert (line["shares_affected"], named) == (
                2,
                {"text": {replaced, emptied}},
            )
            assert page(later) == payload
        for share_id in (replaced, emptied):
            _withheld_words(shown := page(share_id))
            assert shown["titles"] == shown["notes"] == {}


def test_an_operator_who_withdraws_one_slot_leaves_the_same_card_elsewhere(
    presentation, store, copies, monkeypatch, capsys
):
    """The share shows one card in two slots and keeps a stored copy of it."""
    _takedown_lines(monkeypatch, capsys, store, copies, presentation)
    frames = FakeFrameStore()
    card = _stored_card(presentation, store, frames, monkeypatch, _OTHER)
    share_id = "liveOneA"
    # The mapping gives slots a component only in a `card` or `canvas` share.
    map_fixtures._share(presentation, share_id, version=_OTHER, mode="live", kind="canvas")
    with presentation.transaction() as tx:
        tx.execute(
            "INSERT INTO presentation.share_slot (share_id, revision, slot, component_id, "
            "component_revision, frame_spec_id, frame_content_version) "
            "VALUES (%s, 1, 2, %s, 1, %s, %s)",
            (share_id, card.component_id, _DATASET, _OTHER),
        )
    assert map_fixtures._map(presentation, store, copies).deferred == 0
    stored = _chat_card(
        "stored", (_DATASET, _OTHER), ref={"component_id": card.component_id, "revision": 1}
    )
    slots = [{"id": f"slot{n}", "kind": "chart", "turn": 1, "slot": n - 1} for n in (1, 2)]
    _set_payload(presentation, share_id, _conversation(*slots, stored))

    component = mapping.mapped_component_id(presentation, f"{share_id}:1")
    assert component is not None
    status, _, named = _withdraw_lines(capsys, component)
    assert (status, named) == (
        0,
        {each: {share_id} for each in ("slots", "text")},
    )
    with _shares_client(presentation, store, frames) as client:
        path = f"/api/presentation/shares/{share_id}"
        assert [client.get(f"{path}/slots/{n}").status_code for n in (1, 2)] == [404, 200]
        page = client.get(path).json()["payload"]
    _withheld_words(page)
    assert page["widgets"] == [*slots, stored]
    assert page["titles"].keys() == page["notes"].keys() == {"slot2", "stored"}


def _title_card(presentation, title):
    """Give every revision of the card `_share` shows the title `title`."""
    with presentation.transaction() as tx:
        tx.execute(
            "UPDATE presentation.component_revision SET stored_intent = stored_intent || %s "
            "WHERE component_id = %s",
            (json.dumps({"title": title}), map_fixtures._CARD),
        )


def _edit_selection(presentation, component_id, version):
    """Store the revision that an edit of the selection makes, now drawn on `version`."""
    with presentation.transaction() as tx:
        current = component_revision(tx, component_id)
        state = merged_state(current, {"select": {"limit": 1}})
        assert "legacy_component_id" not in state
        tx.execute(
            "INSERT INTO presentation.v2_component_revision "
            "(component_id, revision, editing_state, drawn_version) VALUES (%s, %s, %s, %s)",
            (component_id, current.revision + 1, json.dumps(state), version),
        )
        tx.execute(
            "UPDATE presentation.v2_component SET current_revision = current_revision + 1, "
            "state_seq = state_seq + 1, drawn_on = %s WHERE id = %s",
            (version, component_id),
        )


@pytest.mark.parametrize("edited", [False, True])
@pytest.mark.usefixtures("saved_card_reader")
def test_withdrawing_a_card_closes_its_live_slot_under_v2(
    presentation, store, copies, tmp_path, monkeypatch, capsys, edited
):
    """The slot has a component of its own, which stays open in the store. No address gives its
    rows or its title, whether or not its owner has changed the selection since."""
    share_id = "liveOneA"
    _takedown_lines(monkeypatch, capsys, store, copies, presentation)
    map_fixtures._card_revision(presentation, 1, _OTHER)
    _title_card(presentation, _FIGURE)
    map_fixtures._share(presentation, share_id, version=_OTHER, mode="live")
    with presentation.transaction() as tx:
        tx.execute("UPDATE presentation.share SET title = %s WHERE id = %s", (_FIGURE, share_id))
    assert map_fixtures._map(presentation, store, copies).deferred == 0
    card, page, slot = (
        mapping.mapped_component_id(presentation, old_id)
        for old_id in (map_fixtures._CARD, share_id, f"{share_id}:1")
    )
    with presentation.transaction() as tx:
        tx.execute("UPDATE presentation.v2_component SET listed = true WHERE id = %s", (slot,))
    mint = install_signer(tmp_path, monkeypatch)
    headers = mint(sub="account")
    client = _component_client(store, presentation, tmp_path)
    before = client.get(f"/v2/components/{slot}")
    assert (before.status_code, before.json()["title"]) == (200, _FIGURE)
    assert "payload" in before.json()
    [item] = client.get(f"/v2/components/{page}?expand=items").json()["items"]
    assert (item["id"], item["title"]) == (slot, _FIGURE)
    if edited:
        _edit_selection(presentation, slot, _OTHER)
    with presentation.transaction() as tx:
        assert set(visible_members(tx, None, {slot: 0}, page_id=page)) == {slot}

    status, line, _ = _withdraw_lines(capsys, card)
    assert (status, {card, page, slot} <= set(line["purge_tags"])) == (0, True)
    assert writer_fixtures._component(presentation, slot)["withdrawn_at"] is None
    for query in ("", "?revision=1", "?format=csv", "?format=png"):
        closed = client.get(
            f"/v2/components/{slot}{query}", headers={"if-none-match": before.headers["etag"]}
        )
        assert (closed.status_code, closed.json()["code"]) == (404, "not_found"), query
    shown = client.get(f"/v2/components/{page}?expand=items")
    assert (shown.status_code, shown.json()["items"]) == (200, [slot])
    assert _FIGURE not in shown.text
    assert client.get("/v2/components", params={"listed": "true"}).json()["items"] == []
    with presentation.transaction() as tx:
        assert visible_members(tx, None, {slot: 0}, page_id=page) == {}

    def patch(component, change, caller, etag):
        merge = {"If-Match": etag, "Content-Type": "application/merge-patch+json"}
        return client.patch(f"/v2/components/{component}", json=change, headers={**caller, **merge})

    curator = mint(tier="first-party", sub="curator", scope="components listed")
    for component, change, caller, answer in (
        (slot, {"select": {"limit": 2}}, headers, (404, "not_found")),
        (card, {"listed": True}, curator, (410, "component_withdrawn")),
    ):
        refused = patch(component, change, caller, before.headers["etag"])
        assert (refused.status_code, refused.json()["code"]) == answer
    revision = writer_fixtures._component(presentation, slot)["current_revision"]
    etag = client.get(f"/v2/components/{page}", headers=headers).headers["etag"]
    fixed = client.post(
        f"/v2/components/{page}/fix", json={}, headers={**headers, "If-Match": etag}
    )
    assert fixed.status_code == 200, fixed.text
    assert writer_fixtures._component(presentation, slot)["current_revision"] == revision


def _count_transactions(monkeypatch, store):
    """Every transaction opened on a store of this type from now on, as a list that grows."""
    opened = []
    transaction = type(store).transaction

    def counted(self, *args, **kwargs):
        opened.append(self)
        return transaction(self, *args, **kwargs)

    monkeypatch.setattr(type(store), "transaction", counted)
    return opened


def _listed_titles(client):
    listing = client.get("/v2/components", params={"listed": "true"})
    assert listing.status_code == 200, listing.text
    return {item["id"]: item.get("title") for item in listing.json()["items"]}


@pytest.mark.parametrize(
    ("kind", "title"), [("card", _FIGURE), ("canvas", _FIGURE), ("canvas", "Mine")]
)
def test_the_public_list_reads_as_often_for_many_pages_as_for_one(
    presentation, store, copies, tmp_path, monkeypatch, kind, title
):
    """The title of a `canvas` share can be its card's or the editor's own."""
    map_fixtures._card_revision(presentation, 1, _DERIVED)
    _title_card(presentation, _FIGURE)
    with monkeypatch.context() as patch:
        patch.setattr(map_fixtures, "_CARD", _SECOND_CARD)
        map_fixtures._card_revision(presentation, 1, _OTHER)
    shares = [f"liveOne{n}" for n in range(5)]
    for share_id in shares:
        if kind == "card":
            map_fixtures._share(presentation, share_id, version=_DERIVED, mode="live")
        else:
            _two_card_share(presentation, share_id, mode="live", owner="account")
    with presentation.transaction() as tx:
        tx.execute("UPDATE presentation.share SET title = %s", (title,))
    assert map_fixtures._map(presentation, store, copies).deferred == 0
    pages = [mapping.mapped_component_id(presentation, share_id) for share_id in shares]
    client = _component_client(store, presentation, tmp_path)
    opened = _count_transactions(monkeypatch, presentation)

    def reads(listed):
        with presentation.transaction() as tx:
            tx.execute(
                "UPDATE presentation.v2_component SET listed = true WHERE id = ANY(%s)", (listed,)
            )
        opened.clear()
        assert _listed_titles(client) == dict.fromkeys(listed, title)
        return len(opened)

    assert reads(pages[:1]) == reads(pages) > 0


def test_the_public_list_asks_for_a_bounded_amount_of_payload_at_a_time(
    presentation, store, copies, tmp_path, monkeypatch
):
    """Each statement asks for payloads of at most the bound together, or for one larger one, and
    every payload is still read: the last share names a withdrawn version."""
    bound = 1000
    monkeypatch.setattr(mapped_titles, "_PAYLOAD_BYTES", bound, raising=False)
    map_fixtures._card_revision(presentation, 1, _OTHER)
    _title_card(presentation, _FIGURE)
    texts = dict.fromkeys((f"liveOne{n}" for n in range(6)), "x" * 300)
    texts |= {"liveOne2": "x" * 3000, "liveOne5": _DERIVED}
    for share_id, text in texts.items():
        map_fixtures._share(presentation, share_id, version=_OTHER, mode="live")
        _set_payload(presentation, share_id, {"about": text})
    with presentation.transaction() as tx:
        tx.execute("UPDATE presentation.share SET title = %s", (_FIGURE,))
    assert map_fixtures._map(presentation, store, copies).deferred == 0
    _takedown(store, copies, presentation)
    pages = {share: mapping.mapped_component_id(presentation, share) for share in texts}
    with presentation.transaction() as tx:
        tx.execute(
            "UPDATE presentation.v2_component SET listed = true WHERE id = ANY(%s)",
            (list(pages.values()),),
        )
    client = _component_client(store, presentation, tmp_path)
    asked = []
    transaction = type(presentation).transaction

    class Spy:
        def __init__(self, tx):
            self.tx = tx

        def __getattr__(self, name):
            return getattr(self.tx, name)

        def fetch_all(self, sql, args=()):
            rows = self.tx.fetch_all(sql, args)
            if sizes := [len(json.dumps(row["payload"])) for row in rows if row.get("payload")]:
                asked.append(sizes)
            return rows

    @contextmanager
    def spied(self, *args, **kwargs):
        with transaction(self, *args, **kwargs) as tx:
            yield Spy(tx)

    monkeypatch.setattr(type(presentation), "transaction", spied)
    assert _listed_titles(client) == {
        page: None if share == "liveOne5" else _FIGURE for share, page in pages.items()
    }
    assert sum(map(len, asked)) == len(texts)
    assert all(sum(sizes) <= bound or len(sizes) == 1 for sizes in asked), asked
    assert len(asked) < len(texts)


@pytest.mark.parametrize("by", ["takedown", "operator"])
def test_a_list_leaves_out_the_titles_that_the_shares_routes_leave_out(
    presentation, store, copies, tmp_path, monkeypatch, capsys, by
):
    """The shares show a clean card and a withdrawn one, each alone or in a `canvas` share with its
    title, and one share names the withdrawn version outside its cards. Each page is judged beside
    the others as it is alone, and as its share is."""
    run = _takedown_lines(monkeypatch, capsys, store, copies, presentation)
    map_fixtures._card_revision(presentation, 1, _DERIVED)
    _title_card(presentation, _FIGURE)
    clean, gone, first, second, own, whole = shares = [f"liveOne{n}" for n in range(6)]
    for share_id in (gone, whole):
        map_fixtures._share(presentation, share_id, version=_DERIVED, mode="live")
    for share_id in (first, second, own):
        _two_card_share(presentation, share_id, mode="live", owner="account")
    with monkeypatch.context() as patch:
        patch.setattr(map_fixtures, "_CARD", _SECOND_CARD)
        map_fixtures._card_revision(presentation, 1, _OTHER)
        _title_card(presentation, "Clean")
        map_fixtures._share(presentation, clean, version=_OTHER, mode="live")
    titles = {gone: _FIGURE, whole: _FIGURE, first: _FIGURE, own: "Mine"}
    with presentation.transaction() as tx:
        for share_id in shares:
            tx.execute(
                "UPDATE presentation.share SET title = %s WHERE id = %s",
                (titles.get(share_id, "Clean"), share_id),
            )
    _set_payload(presentation, whole, {"about": f"{_DATASET}@{_DERIVED}", "version": _DERIVED})
    assert map_fixtures._map(presentation, store, copies).deferred == 0
    pages = {share: mapping.mapped_component_id(presentation, share) for share in shares}
    with presentation.transaction() as tx:
        tx.execute(
            "UPDATE presentation.v2_component SET listed = true WHERE id = ANY(%s)",
            (list(pages.values()),),
        )
    client = _component_client(store, presentation, tmp_path)
    given = {share: titles.get(share, "Clean") for share in shares}
    assert _listed_titles(client) == {pages[share]: given[share] for share in shares}

    if by == "takedown":
        run(withdraw_live_slots=True)
    else:
        _withdraw_lines(capsys, mapping.mapped_component_id(presentation, map_fixtures._CARD))
    listed = _listed_titles(client)
    kept = {clean: "Clean", second: "Clean", own: "Mine"}
    assert listed == {page: kept.get(share) for share, page in pages.items()}
    with _shares_client(presentation, store, FakeFrameStore()) as v1:
        for share, page in pages.items():
            assert client.get(f"/v2/components/{page}").json().get("title") == listed[page]
            reply = v1.get(f"/api/presentation/shares/{share}")
            if share == whole and by == "takedown":
                assert reply.status_code == 404, reply.text
            else:
                assert (reply.status_code, reply.json()["title"]) == (200, listed[page])


def test_a_slot_whose_selection_was_edited_loses_the_title_of_a_withdrawn_card(
    presentation, store, copies
):
    """The edit drops the card from the slot's state and leaves the card's title. The slot draws
    clean data when the version the card was written on is taken down."""
    map_fixtures._card_revision(presentation, 1, _DERIVED)
    _title_card(presentation, _FIGURE)
    map_fixtures._share(presentation, "liveOneA", version=_DERIVED, mode="live")
    assert map_fixtures._map(presentation, store, copies).deferred == 0
    slot = mapping.mapped_component_id(presentation, "liveOneA:1")
    assert slot is not None
    _edit_selection(presentation, slot, _OTHER)

    def title():
        with presentation.transaction() as tx:
            current = component_revision(tx, slot)
        [shown] = without_withdrawn_titles([current], presentation=presentation, datasets=store)
        return shown.editing_state.get("title")

    assert title() == _FIGURE
    _takedown(store, copies, presentation)
    assert title() is None


def test_a_copy_of_a_card_takes_no_title_that_its_reads_leave_out(
    presentation, store, copies, tmp_path, monkeypatch
):
    """A copy is made in v2, so nothing takes its title away later."""
    from dfo_apis.v2 import component_edits, component_writes

    map_fixtures._card_revision(presentation, 1, _DERIVED)
    _title_card(presentation, _FIGURE)
    map_fixtures._share(presentation, "liveOneA", version=_DERIVED, mode="live")
    assert map_fixtures._map(presentation, store, copies).deferred == 0
    card = mapping.mapped_component_id(presentation, "liveOneA:1")
    assert card is not None
    _edit_selection(presentation, card, _OTHER)
    with presentation.transaction() as tx:
        # A share edited in v2 leaves its cards to any page.
        tx.execute("UPDATE presentation.v2_component_map SET authority = 'v2'")
    _takedown(store, copies, presentation)
    owner = install_signer(tmp_path, monkeypatch)(sub="account")
    client = _component_client(store, presentation, tmp_path)
    # The fixture's versions have no files, so the write stops at what it would store.
    stored = []

    def stop(*, edits, **_kwargs):
        stored.extend(edits)
        raise ProblemError("service_unavailable")

    monkeypatch.setattr(component_edits, "_check_selection", lambda *args, **kwargs: None)
    monkeypatch.setattr(component_writes, "write_components", stop)
    with presentation.transaction() as tx:
        current = component_revision(tx, card)
    assert current.editing_state["title"] == _FIGURE
    item = {"from": card, "revision": current.revision, "saved": True, "text": "Mine"}
    client.post(
        "/v2/components",
        json={"kind": "page", "items": [item]},
        headers=owner | {"Idempotency-Key": "a" * 16},
    )
    copy, _page = stored
    assert copy.editing_state["text"] == "Mine" and "title" not in copy.editing_state


def test_a_card_loses_its_title_to_a_takedown_during_the_payload_reads(
    presentation, store, copies, monkeypatch
):
    map_fixtures._card_revision(presentation, 1, _DERIVED)
    _title_card(presentation, _FIGURE)
    map_fixtures._share(presentation, "liveOneA", version=_DERIVED, mode="live")
    assert map_fixtures._map(presentation, store, copies).deferred == 0
    slot = mapping.mapped_component_id(presentation, "liveOneA:1")
    with presentation.transaction() as tx:
        current = component_revision(tx, slot)
    judge_pages = mapped_titles._without_title

    def judged_then_taken_down(*args, **kwargs):
        lost = judge_pages(*args, **kwargs)
        _takedown(store, copies, presentation)
        return lost

    monkeypatch.setattr(mapped_titles, "_without_title", judged_then_taken_down)
    [shown] = without_withdrawn_titles([current], presentation=presentation, datasets=store)
    assert "title" not in shown.editing_state


def test_a_payload_read_ends_at_the_deadline_and_gives_its_connection_back(presentation):
    """Another transaction holds the table, so the first statement waits until its timeout."""
    share = {"id": "liveOneA", "kind": "card", "title": _FIGURE}
    free = threading.Event()
    held = threading.Event()

    def hold():
        with presentation.transaction() as tx:
            tx.execute("LOCK TABLE presentation.share IN ACCESS EXCLUSIVE MODE")
            held.set()
            free.wait(20)

    holder = threading.Thread(target=hold)
    holder.start()
    try:
        assert held.wait(10)
        started = time.monotonic()
        with request_deadline(started + 0.5), pytest.raises(DeadlinePassed):
            mapped_titles._readings(presentation, [share])
        assert time.monotonic() - started < 5
        # The cancelled statement left the connection usable and its timeout behind.
        with presentation.transaction(deadline=time.monotonic() + 5) as tx:
            assert tx.fetch_one("SHOW statement_timeout")["statement_timeout"] == "0"
    finally:
        free.set()
        holder.join(20)


@pytest.mark.parametrize("by", ["takedown", "operator"])
@pytest.mark.parametrize("title", [_FIGURE, "Mine"])
def test_a_share_given_more_cards_loses_a_title_copied_from_a_withdrawn_one(
    presentation, store, copies, tmp_path, monkeypatch, capsys, by, title
):
    """A live share of one card on `_DERIVED` was given a second one on `_OTHER`, which makes it a
    `canvas` share and leaves its title. A title of the editor's own stays."""
    share_id = "liveOneA"
    run = _takedown_lines(monkeypatch, capsys, store, copies, presentation)
    map_fixtures._card_revision(presentation, 1, _DERIVED)
    _title_card(presentation, _FIGURE)
    with monkeypatch.context() as patch:
        patch.setattr(map_fixtures, "_CARD", _SECOND_CARD)
        map_fixtures._card_revision(presentation, 1, _OTHER)
        _title_card(presentation, "Another figure")
    map_fixtures._share(presentation, share_id, version=_DERIVED, mode="live")
    with presentation.transaction() as tx:
        tx.execute("UPDATE presentation.share SET title = %s WHERE id = %s", (title, share_id))
    _two_card_share(presentation, share_id, mode="live", owner="account", revision=2)
    with presentation.transaction() as tx:
        row = tx.fetch_one("SELECT kind FROM presentation.share WHERE id = %s", (share_id,))
    assert row == {"kind": "canvas"}
    assert map_fixtures._map(presentation, store, copies).deferred == 0
    page = mapping.mapped_component_id(presentation, share_id)
    client = _component_client(store, presentation, tmp_path)

    def titles():
        with _shares_client(presentation, store, FakeFrameStore()) as v1:
            old = v1.get(f"/api/presentation/shares/{share_id}")
        new = client.get(f"/v2/components/{page}")
        assert (old.status_code, new.status_code) == (200, 200), (old.text, new.text)
        return old.json()["title"], new.json().get("title")

    assert titles() == (title, title)
    if by == "takedown":
        _, lines = run(withdraw_live_slots=True)
        named = {
            share
            for line in lines
            if line["event"] == "datasets_takedown_shares" and line["shown_in"] == "text"
            for share in line["share_ids"]
        }
    else:
        card = mapping.mapped_component_id(presentation, map_fixtures._CARD)
        named = _withdraw_lines(capsys, card)[2].get("text", set())
    copied = title == _FIGURE
    assert titles() == ((None, None) if copied else (title, title))
    assert named == ({share_id} if copied else set())


def _takedown_lines(monkeypatch, capsys, store, copies, presentation):
    """Run `admin takedown` of `_INPUT` over the test's stores, giving its exit status and lines."""
    from dfo_apis.maintenance import upkeep

    buckets = {Tier.working: copies.source, Tier.pinned: copies.target}
    monkeypatch.setenv("DFO_TAKEDOWN_COMPONENTS", "true")
    monkeypatch.setenv("DFO_EDGE_PURGE_DATASET_FILES", "false")
    monkeypatch.setenv("PRESENTATION_STORE_RUNTIME_DB_USER", "presentation-runtime")
    monkeypatch.setattr(
        upkeep,
        "MaintenanceSettings",
        lambda: SimpleNamespace(artifact_bucket_working="working", artifact_bucket_pinned="pinned"),
    )
    monkeypatch.setattr(upkeep, "shared_pool", lambda: store.connections)
    monkeypatch.setattr(upkeep, "close_shared_pool", lambda: None)
    monkeypatch.setattr(upkeep, "presentation_shared_pool", lambda: presentation.connections)
    monkeypatch.setattr(upkeep, "close_presentation_pool", lambda: None)
    monkeypatch.setattr(
        upkeep,
        "LiveArtifactStore",
        lambda **kwargs: SimpleNamespace(
            named_objects=buckets.__getitem__,
            get=lambda *, artifact_digest, tier: buckets[tier].read(artifact_digest),
        ),
    )

    def run(*, version=_INPUT, dry_run=False, **accepted):
        capsys.readouterr()
        status = upkeep.takedown_command(
            version=version,
            reason="withdrawn",
            by="operator",
            replaced_by=None,
            serving=_COMMIT,
            dry_run=dry_run,
            **accepted,
        )
        out = capsys.readouterr().out
        # No line quotes a payload or a driver's message.
        assert "stored rows of" not in out
        return status, [json.loads(line) for line in out.splitlines() if line.startswith("{")]

    return run


def _hold_v1_version(tx, dataset, version, *, base=None, roots=None, inputs=None):
    """Record a v1 version, one that groups `base`, or an analysis frame: `roots` go in its recipe
    and `inputs` are the versions its record lists."""
    tx.execute(
        "INSERT INTO datasets.version_record (subject_id, subject_kind, content_version, "
        "schema_version, immutable_body, recorded_at, base_content_version) "
        "VALUES (%s, 'spec', %s, 1, %s, now(), %s)",
        (dataset, version, {"input_content_versions": inputs}, base),
    )
    if roots is not None:
        recipe = {"roots": [{"dataset": {"spec_id": s, "content_version": v}} for s, v in roots]}
        tx.execute(
            "INSERT INTO datasets.frame_recipe (subject_id, content_version, normal_form_hash, "
            "replay_key, recipe, recorded_at) VALUES (%s, %s, %s, %s, %s, now())",
            (dataset, version, version, version, recipe),
        )


def _withheld_words(page):
    """Assert `page` has none of the assistant's words and all of the person's."""
    assert "assistant:" not in json.dumps(page)
    asked, reply, answered, *clicked = page["messages"]
    assert [message["turn"] for message in clicked] == [3, 4]
    assert (asked, answered) == (_ASKED, _ANSWERED)
    assert reply.keys() == {"role", "text"}
    assert page["textCards"] == [_TYPED]
    entry, _ = page["activity"]
    assert entry["prompt"] == _ASKED["text"]
    assert [tool["name"] for tool in entry["tools"][:2]] == ["Reading data", "Drawing"]


def _reported(lines, event):
    """The share counts of the `event` line and the share ids named, by where they show it."""
    [line] = [line for line in lines if line.get("event") == event]
    named = {}
    for each in lines:
        if each.get("event") == "datasets_takedown_shares":
            named.setdefault(each["shown_in"], []).extend(each["share_ids"])
    counts = [line[f"shares_{name}"] for name in ("text_withheld", "unnamed", "computed")]
    assert counts == [len(named.get(name, ())) for name in ("text", "unnamed", "computed")]
    return line["shares_affected"], {
        shown_in: set(share_ids) for shown_in, share_ids in named.items()
    }


@pytest.mark.usefixtures("no_shared_rows")
def test_a_takedown_withholds_and_names_what_stored_payloads_show_of_its_versions(
    presentation, store, copies, monkeypatch, capsys
):
    """Each share is stored before the takedown, all but two with their rows in their payload and
    no slot. The run takes down `_INPUT`, from which `_DERIVED` is derived."""
    from dfo_apis.stores.database.pinned_map import PinnedMapping, insert_pinned_mapping

    posted = "spec_" + "d" * 32
    grouped = (_OLD_DATASET, "cv_" + "9" * 32)
    step, computed, elsewhere, lost_step, untraced = (
        ("ops_" + c * 32, "ocv_" + c * 32) for c in "78956"
    )
    with store.transaction() as tx:
        insert_pinned_mapping(
            tx, PinnedMapping(_OLD_DATASET, _OLD_VERSION, _DATASET, _DERIVED, "rows_equal")
        )
        for dataset in (_OLD_DATASET, posted):
            tx.execute(
                "INSERT INTO datasets.spec_registry (spec_id, identity_version, identity_bytes, "
                "identity_digest) VALUES (%s, 'spec1', %s, '')",
                (dataset, dataset.encode()),
            )
        tx.execute(
            "INSERT INTO datasets.spec_alias (posted_spec_id, served_spec_id) VALUES (%s, %s)",
            (posted, _OLD_DATASET),
        )
        _hold_v1_version(tx, _OLD_DATASET, _OLD_VERSION)
        _hold_v1_version(tx, *grouped, base=_OLD_VERSION)
        _hold_v1_version(tx, *step, roots=[grouped])
        _hold_v1_version(tx, *computed, roots=[(_DATASET, _OTHER), step])
        _hold_v1_version(tx, *elsewhere, roots=[(_DATASET, _OTHER)])
        # A recipe is stored for this frame and not for the one it reads.
        _hold_v1_version(tx, *untraced, roots=[(_DATASET, _OTHER), lost_step])
    map_fixtures._card_revision(presentation, 1, _DERIVED)
    drawn = _write(
        presentation, store, copies, _SOURCE.model_copy(update={"cite": None, "counts": ()})
    )
    ref_v1 = {"component_id": map_fixtures._CARD, "revision": 1}
    ref_v2 = {"component_id": drawn.component_id, "revision": drawn.revision}
    zero = {"id": "zero", "kind": "key_number", "turn": 1, "value": 0}
    withdrawn = [
        _chat_card("named", (_DATASET, _INPUT)),
        _chat_card("derived", (_DATASET, _DERIVED)),
        _chat_card("mapped", (_OLD_DATASET, _OLD_VERSION)),
        _chat_card("posted", (posted, _OLD_VERSION)),
        _chat_card("grouped", grouped),
        _chat_card("posted-grouped", (posted, grouped[1])),
        _chat_card("ref-v1", ref=ref_v1),
        # A v1 version in a link has no dataset beside it, so the component revision decides.
        _chat_card("ref-linked", ref=ref_v1, info={"url": f"https://x.test/{_OLD_VERSION}"}),
        _chat_card("ref-v2", ref=ref_v2),
        # A card that shows a 0 names its version as any other does.
        {**zero, "ref": ref_v1},
        _chat_card("computed", computed),
    ]
    clean = [
        _chat_card("clean", (_DATASET, _OTHER)),
        # An old version id names a version only beside its dataset.
        _chat_card("same-id", ("spec_" + "c" * 32, _OLD_VERSION)),
        _chat_card("elsewhere", elsewhere),
        # One with no value shows nothing.
        {"id": "empty", "kind": "table", "turn": 1, "rows": [], "value": None},
        {"id": "note", "kind": "text", "turn": 1, "title": "Note", "body": "assistant: 55.3"},
    ]
    payloads = {
        "cards": _conversation(*withdrawn, *clean),
        "loose": _conversation(clean[0], drafts=[{"version": _DERIVED, "rows": [1]}]),
        "no-widgets": [{"frame": withdrawn[2]["frame"], "rows": [1]}],
        "clean": _conversation(*clean),
        "unnamed": _conversation(_chat_card("unnamed")),
        "zero": _conversation({**zero, "frame": {"spec_id": None, "content_version": None}}),
        "computed-loose": _conversation(
            clean[0], drafts=[{"id": computed[0], "content_version": computed[1], "rows": [1]}]
        ),
        "untraced": _conversation(_chat_card("untraced", untraced)),
        "no-recipe": _conversation(_chat_card("no-recipe", lost_step)),
        # The card shown drew on a clean version, and one the page once showed on a withdrawn one.
        "replaced": _conversation({**clean[0], "replaced": [drawn.component_id]}),
        "remade": _conversation(clean[0], made=map_fixtures._CARD),
    }
    # One share to a payload search, two to a listing, so the run pages through all of them.
    monkeypatch.setattr(withdrawn_cards, "_PAGE_SHARES", 2)
    monkeypatch.setattr(withdrawn_cards, "_BATCH_BYTES", 1)
    run = _takedown_lines(monkeypatch, capsys, store, copies, presentation)

    with _shares_client(presentation, store, FakeFrameStore()) as client:

        def post(payload):
            return client.post(
                "/api/presentation/shares",
                json={"cards": [], "latest": False, "kind": "conversation", "payload": payload},
            )

        def create(payload):
            made = post(payload)
            assert made.status_code == 201, made.text
            return made.json()["id"]

        def read(share_id):
            return client.get(f"/api/presentation/shares/{share_id}")

        ids = {name: create(payload) for name, payload in payloads.items()}
        # The card of each is in a slot, and one of the two has words about it.
        slotted, talked = "oldOneAb", "oldTwoAb"
        map_fixtures._share(presentation, slotted, version=_DERIVED)
        map_fixtures._share(presentation, talked, version=_DERIVED, kind="conversation")
        payloads["talked"] = _conversation({"id": "held", "kind": "chart", "turn": 1, "slot": 0})
        ids["talked"] = talked
        _set_payload(presentation, talked, payloads["talked"])
        # A live slot named while it showed a withdrawn version, which shows a clean one now.
        moved, steady = "liveOneA", "liveTwoA"
        # Its slot shows an analysis computed from a withdrawn version.
        analysed = "oldTwoAc"
        map_fixtures._share(
            presentation, analysed, dataset=computed[0], version=computed[1], kind="canvas"
        )
        for share_id in (moved, steady):
            map_fixtures._share(presentation, share_id, version=_OTHER, mode="live", kind="canvas")
            _set_payload(presentation, share_id, _HELD)
        _serve(presentation, _DERIVED, 1)
        _serve(presentation, _OTHER, 2)
        expected = (
            10,
            {
                "cards": {ids["cards"]},
                "whole": {ids["loose"], ids["no-widgets"], ids["computed-loose"]},
                "slots": {slotted, talked, analysed},
                "text": {ids["cards"], talked, ids["replaced"], ids["remade"], moved},
                "unnamed": {ids[each] for each in ("unnamed", "zero", "untraced", "no-recipe")},
                "computed": {ids["cards"], ids["computed-loose"], analysed},
            },
        )

        status, lines = run(dry_run=True)
        assert status == 4
        assert _reported(lines, "datasets_takedown_planned") == expected
        with store.transaction() as tx:
            assert tx.fetch_one("SELECT 1 FROM datasets.withdrawal") is None
        for name, payload in payloads.items():
            assert read(ids[name]).json()["payload"] == payload

        # The old records closed have no digest, which gives exit 4 by itself.
        [planned] = [each for each in lines if each["event"] == "datasets_takedown_planned"]
        assert set(planned["standing_versions"].values()) == {"not_searched:digest"}
        not_searched = list(planned["standing_versions"])

        # Only the exact counts settle the shares no run can clear, and the old card is left then.
        for accepted, not_done in (
            ({}, 3),
            ({"accept_unnamed": 3}, 3),
            ({"accept_unnamed": 4, "accept_standing": not_searched}, 1),
        ):
            status, lines = run(**accepted)
            assert (status, len(lines[-1]["not_done"])) == (4, not_done)
            assert _claimed(lines[-1], "not_done", _OLD_CARDS_LEFT) == 1
            assert _reported(lines, "datasets_version_taken_down") == expected
            loud = {
                each["share_id"]: each["frames"]
                for each in lines
                if each["event"] == "datasets_takedown_share_still_public"
            }
            assert loud == {
                ids["untraced"]: ["@".join(untraced)],
                ids["no-recipe"]: ["@".join(lost_step)],
            }

        # A create refuses what a read withholds, by the same rule, and names the cards.
        lost = [widget["id"] for widget in withdrawn]
        kept = [widget["id"] for widget in clean]
        elsewhere = [("/payload", None)]
        for name, issues in (
            ("cards", [(f"/payload/widgets/{n}", card) for n, card in enumerate(lost)]),
            ("loose", elsewhere),
            ("no-widgets", elsewhere),
            ("computed-loose", elsewhere),
            ("replaced", elsewhere),
            ("remade", elsewhere),
        ):
            refused = post(payloads[name])
            assert (refused.status_code, refused.json()["code"]) == (404, "frame_unavailable")
            named = [(issue["pointer"], issue.get("member")) for issue in refused.json()["issues"]]
            assert named == issues, name
        # An expired version is not a withdrawn one.
        with store.transaction() as tx:
            tx.execute(
                "UPDATE datasets.v2_version SET expires_at = now() - interval '1 day' "
                "WHERE id = %s",
                (_OTHER,),
            )
        create(payloads["clean"])
        page = read(ids["cards"]).json()["payload"]
        assert [widget["id"] for widget in page["widgets"]] == lost + kept
        assert {widget["kind"] for widget in page["widgets"][: len(lost)]} == {"text"}
        assert not any(f"rows of {card}" in json.dumps(page) for card in lost)
        assert page["widgets"][len(lost) : -1] == clean[:-1]
        _withheld_words(page)
        assert set(page["titles"]) == set(page["notes"]) == set(kept)
        for share_id in (ids["loose"], ids["no-widgets"], ids["computed-loose"]):
            refused = read(share_id)
            assert (refused.status_code, refused.json()["code"]) == (404, "frame_unavailable")
            assert refused.json()["cause"]["code"] == "revoked"
        page = read(talked).json()["payload"]
        _withheld_words(page)
        assert page["widgets"] == payloads["talked"]["widgets"]
        for name in ("replaced", "remade"):
            page = read(ids[name]).json()["payload"]
            _withheld_words(page)
            assert page["widgets"] == payloads[name]["widgets"]
        for name in ("clean", "unnamed", "zero", "untraced", "no-recipe"):
            assert read(ids[name]).json()["payload"] == payloads[name]
        assert read(moved).json()["payload"] == _HELD_UNNAMED
        assert read(steady).json()["payload"] == _HELD


@pytest.mark.usefixtures("no_shared_rows")
def test_a_takedown_that_cannot_read_the_shares_exits_1_and_a_rerun_names_them(
    presentation, store, copies, monkeypatch, capsys
):
    drawn = _write(
        presentation, store, copies, _SOURCE.model_copy(update={"cite": None, "counts": ()})
    )
    run = _takedown_lines(monkeypatch, capsys, store, copies, presentation)
    with _shares_client(presentation, store, FakeFrameStore()) as client:
        payload = _conversation(_chat_card("named", (_DATASET, _INPUT)))
        share_id = client.post(
            "/api/presentation/shares",
            json={"cards": [], "latest": False, "kind": "conversation", "payload": payload},
        ).json()["id"]

    withdrawn_first = []

    def broken(tx, share_id):
        row = tx.fetch_one(
            "SELECT withdrawn_at FROM presentation.v2_component WHERE id = %s",
            (drawn.component_id,),
        )
        withdrawn_first.append(row["withdrawn_at"] is not None)
        raise RuntimeError("a driver message with stored rows of named")

    with monkeypatch.context() as failing:
        failing.setattr(withdrawn_cards, "_stored_reading", broken)
        for dry_run in (True, False):
            status, lines = run(dry_run=dry_run)
            assert status == 1
            assert [line["shares_unread"] for line in lines if "shares_unread" in line] == [
                "RuntimeError"
            ]
    # The run withdraws the components before it reads the shares, which can take long.
    assert withdrawn_first == [False, True]

    status, lines = run()
    assert status == 0
    assert _reported(lines, "datasets_version_taken_down") == (
        1,
        {"cards": {share_id}, "text": {share_id}},
    )


def _others(lines, event):
    """The `event` line, each other version named with why, whether its rows are the same and its
    counts, and the ids that draw on each."""
    [line] = [line for line in lines if line.get("event") == event]
    assert line["undo"]
    named, draws = {}, {}
    for each in lines:
        if each.get("event") == "datasets_takedown_other_version":
            counts = tuple(each[kind] for kind in ("shares", "live_slots", "components"))
            named[each["other_version"]] = (each["why"], each["same_rows"], *counts)
        elif each.get("event") == "datasets_takedown_other_version_draws":
            draws[each["other_version"], each["drawn_by"]] = set(each["ids"])
    return line, named, draws


_SLEEP = "SELECT pg_sleep(5)"


def _create_share(client, payload, kind="conversation"):
    made = client.post(
        "/api/presentation/shares",
        json={"cards": [], "latest": False, "kind": kind, "payload": payload},
    )
    assert made.status_code == 201, made.text
    return made.json()["id"]


@pytest.mark.usefixtures("no_shared_rows")
def test_a_takedown_names_the_other_versions_of_its_data_and_what_draws_on_them(
    presentation, store, copies, monkeypatch, capsys
):
    """The run takes down `_INPUT`, and `_DERIVED` with it. `_OTHER` has the same dataset and
    rows, and a share, a live slot and components are on it."""
    from dfo_apis.maintenance import upkeep
    from dfo_apis.stores.database.pinned_map import PinnedMapping, insert_pinned_mapping

    twin_dataset = "spec_" + "7" * 32
    twin, twin_derived, unrelated, gone = ("cv_" + c * 32 for c in "7896")
    v1_twin, analysis = "cv_" + "c" * 32, ("ops_" + "c" * 32, "ocv_" + "c" * 32)
    expired = "cv_" + "d" * 32
    with store.transaction() as tx:
        for dataset in (twin_dataset, _OLD_DATASET):
            tx.execute(
                "INSERT INTO datasets.spec_registry (spec_id, identity_version, identity_bytes, "
                "identity_digest) VALUES (%s, 'spec2', %s, '')",
                (dataset, dataset.encode()),
            )
        v2_versions.insert_dataset(tx, dataset_id=twin_dataset, identity_version="spec2")
        seed = replace(v2_versions.get_version(tx, _OTHER), files={}, inputs={})
        for version, dataset, rows, inputs in (
            (twin, twin_dataset, "a", {}),
            (twin_derived, twin_dataset, "b", {"member": twin}),
            (unrelated, twin_dataset, "b", {}),
            (gone, _DATASET, "a", {}),
        ):
            facts = facts_of(rows_sha256=rows * 64)
            copy = replace(seed, version_id=version, dataset_id=dataset, facts=facts, inputs=inputs)
            v2_versions.insert_version(tx, copy)
        tx.execute(
            "UPDATE datasets.v2_version SET facts = %s WHERE id = ANY(%s)",
            (json.dumps(facts_of(rows_sha256="a" * 64)), [_INPUT, _DERIVED, _OTHER]),
        )
        tx.execute(
            "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason) "
            "VALUES (%s, 'operator', 'before')",
            (gone,),
        )
        insert_pinned_mapping(
            tx, PinnedMapping(_OLD_DATASET, _OLD_VERSION, _DATASET, _OTHER, "rows_equal")
        )
        _hold_v1_version(tx, _OLD_DATASET, _OLD_VERSION)
        _hold_v1_version(tx, _OLD_DATASET, v1_twin)
        _hold_v1_version(tx, *analysis, roots=[(_DATASET, _OTHER)])
    replaced = _write(
        presentation,
        store,
        copies,
        _SOURCE.model_copy(update={"cite": None, "counts": (), "source_version": _OTHER}),
    )
    slot_share = "liveOneA"
    map_fixtures._card_revision(presentation, 1, _DERIVED)
    map_fixtures._card_revision(presentation, 2, _OTHER)
    map_fixtures._share(presentation, slot_share, version=_DERIVED, mode="live")
    with presentation.transaction() as tx:
        tx.execute(
            "INSERT INTO presentation.share_slot_check (share_id, slot, component_id, "
            "component_revision, frame_spec_id, frame_content_version, freshness, checked_at) "
            "VALUES (%s, 1, %s, 1, %s, %s, 'current', now())",
            (slot_share, map_fixtures._CARD, _DATASET, _OTHER),
        )
    run = _takedown_lines(monkeypatch, capsys, store, copies, presentation)
    with _shares_client(presentation, store, FakeFrameStore()) as client:
        shown = _chat_card("shown", (_DATASET, _INPUT), replaced=[replaced.component_id])
        browser = _create_share(client, _conversation(shown))
        old_pair = _create_share(
            client, _conversation(_chat_card("old", (_OLD_DATASET, _OLD_VERSION)))
        )
        on_expired = _create_share(client, _conversation(_chat_card("late", (_DATASET, expired))))
        computed = _create_share(client, _conversation(_chat_card("computed", analysis)))
        search = _create_share(client, {"parts": [{"version": twin_derived}]}, kind="search")
        _create_share(client, _conversation(_chat_card("apart", (twin_dataset, unrelated))))

    expected = (
        {
            _OTHER: ("same_dataset", True, 3, 1, 2),
            twin: ("equal_rows", True, 0, 0, 0),
            twin_derived: ("derived", False, 1, 0, 0),
            v1_twin: ("same_dataset", None, 0, 0, 0),
            expired: ("named_by_share", None, 1, 0, 0),
        },
        {
            (_OTHER, "shares"): {browser, slot_share, old_pair},
            (_OTHER, "live_slots"): {f"{slot_share}:1"},
            (_OTHER, "components"): {replaced.component_id, map_fixtures._CARD},
            (twin_derived, "shares"): {search},
            (expired, "shares"): {on_expired},
            (None, "computed"): {computed},
        },
    )
    for dry_run, event in (
        (True, "datasets_takedown_planned"),
        (False, "datasets_version_taken_down"),
    ):
        status, lines = run(dry_run=dry_run)
        line, *found = _others(lines, event)
        # The versions with the digest of the rows are for a person to read. The old record has none,
        # and the version map says that it has the rows of `_OTHER`.
        assert (status, line["standing_versions"]) == (
            4,
            dict.fromkeys((_OTHER, twin, f"{_OLD_DATASET}@{_OLD_VERSION}"), "equal_digest"),
        )
        assert tuple(found) == expected
        counts = ("other_versions", "other_versions_listed", "other_versions_drawn_on")
        assert [line[name] for name in counts] == [5, 5, 3]
        assert (line["other_versions_cut"], line["severity"]) == (False, "WARNING")
        assert not {"other_versions_unsearched", "other_versions_no_rows_digest"} & line.keys()
    with store.transaction() as tx:
        rows = tx.fetch_all("SELECT version_id FROM datasets.withdrawal")
    assert {row["version_id"] for row in rows} == {_INPUT, _DERIVED, gone}

    # A search that runs past its limit loses its own versions alone. The list says so by name,
    # and the run ends in exit 4.
    with monkeypatch.context() as slow:
        slow.setattr(same_data, "SEARCH_LIMIT", timedelta(milliseconds=50))
        slow.setattr(same_data, "_equal_rows", lambda tx, *_, **__: tx.fetch_all(_SLEEP))
        status, lines = run()
        line, named, _ = _others(lines, "datasets_version_taken_down")
    assert (status, line["severity"]) == (4, "WARNING")
    assert line["other_versions_incomplete"] == {"equal_rows": "timed_out"}
    assert (line["other_versions"], set(named)) == (None, {_OTHER, v1_twin, expired})

    # A cut list says so, and keeps the versions still drawn on.
    monkeypatch.setattr(upkeep, "_OTHER_VERSIONS_LISTED", 3)
    line, named, _ = _others(run()[1], "datasets_version_taken_down")
    assert set(named) == {_OTHER, twin_derived, expired}
    assert (line["other_versions"], line["other_versions_listed"]) == (5, 3)
    assert line["other_versions_cut"]


def _record_rows(store, rows):
    """Record the rows digest of each version, given as the character it repeats."""
    with store.transaction() as tx:
        for version, digit in rows.items():
            tx.execute(
                "UPDATE datasets.v2_version SET facts = %s WHERE id = %s",
                (json.dumps(facts_of(rows_sha256=digit * 64)), version),
            )


@pytest.mark.usefixtures("no_shared_rows")
def test_a_takedown_names_v1_versions_however_their_record_is_kept(
    presentation, store, copies, monkeypatch, capsys
):
    """Four datasets have v1 records: the v2 dataset itself, with no row in a map, the id it was
    posted for, another one with equal rows whose record has no digest, and one whose recorded sum
    has equal rows while the version it sums has others. An analysis of that sum shows them, and
    one of the version it sums does not."""
    foreign, served, summing = (f"spec_{c * 32}" for c in "789")
    analysis, of_base = (("ops_" + c * 32, "ocv_" + c * 32) for c in "cd")
    own, old, cut = ("cv_" + c * 32 for c in "cde")
    twin = mint_content_version(frame_sha256="a" * 64)
    _record_rows(store, {_INPUT: "a", _DERIVED: "b", _OTHER: "c"})
    with store.transaction() as tx:
        for dataset in (foreign, served):
            tx.execute(
                "INSERT INTO datasets.spec_registry (spec_id, identity_version, identity_bytes, "
                "identity_digest) VALUES (%s, 'spec1', %s, '')",
                (dataset, dataset.encode()),
            )
        tx.execute(
            "INSERT INTO datasets.spec_alias (posted_spec_id, served_spec_id) VALUES (%s, %s)",
            (_DATASET, served),
        )
        _hold_v1_version(tx, _DATASET, own)
        _hold_v1_version(tx, served, old)
        _hold_v1_version(tx, foreign, twin)
        _hold_v1_version(tx, foreign, cut, base=twin)
        _hold_v1_version(tx, summing, "cv_" + "f" * 32)
        _hold_v1_version(tx, summing, twin, base="cv_" + "f" * 32)
        _hold_v1_version(tx, *analysis, roots=[(summing, twin)])
        _hold_v1_version(tx, *of_base, roots=[(summing, "cv_" + "f" * 32)])
        tx.execute(
            "UPDATE datasets.version_record SET frame_sha256 = %s WHERE content_version = ANY(%s)",
            ("9" * 64, [own, old, cut]),
        )
    # The card draws on the v1 record and no share names it.
    map_fixtures._card_revision(presentation, 1, own)
    run = _takedown_lines(monkeypatch, capsys, store, copies, presentation)
    typed = "a sentence where a version belongs"
    with _shares_client(presentation, store, FakeFrameStore()) as client:
        shown = _create_share(client, _conversation(_chat_card("cut", (foreign, cut))))
        computed = _create_share(client, _conversation(_chat_card("computed", analysis)))
        _create_share(client, _conversation(_chat_card("of base", of_base)))
        _create_share(client, _conversation(_chat_card("typed", (_DATASET, typed))))

    status, lines = run(dry_run=True)
    line, named, draws = _others(lines, "datasets_takedown_planned")
    assert named == {
        _OTHER: ("same_dataset", False, 0, 0, 0),
        own: ("same_dataset", False, 0, 0, 1),
        old: ("same_dataset", False, 0, 0, 0),
        twin: ("equal_rows", True, 0, 0, 0),
        cut: ("derived", False, 1, 0, 0),
    }
    assert draws == {
        (own, "components"): {map_fixtures._CARD},
        (cut, "shares"): {shown},
        (None, "computed"): {computed},
    }
    assert (status, line["other_versions"]) == (4, 6)
    # Neither record says what its rows are, and each has a digest that ties it to them.
    assert {f"{foreign}@{twin}", f"{summing}@{twin}"} <= line["standing_versions"].keys()
    assert set(line["standing_versions"].values()) == {"equal_digest"}
    assert typed not in json.dumps(lines)


@pytest.mark.usefixtures("no_shared_rows")
def test_a_takedown_of_a_derived_version_names_the_inputs_it_leaves_served(
    presentation, store, copies, monkeypatch, capsys
):
    _record_rows(store, {_INPUT: "a", _DERIVED: "b", _OTHER: "c"})
    run = _takedown_lines(monkeypatch, capsys, store, copies, presentation)
    with _shares_client(presentation, store, FakeFrameStore()) as client:
        shown = _create_share(client, _conversation(_chat_card("input", (_DATASET, _INPUT))))

    status, lines = run(version=_DERIVED)
    _, named, draws = _others(lines, "datasets_version_taken_down")
    assert (status, named[_INPUT]) == (0, ("input", False, 1, 0, 0))
    assert draws == {(_INPUT, "shares"): {shown}}
    served = {
        line["other_version"]: line["still_served"] for line in lines if "still_served" in line
    }
    assert served == {_INPUT: True, _OTHER: None}
    with store.transaction() as tx:
        rows = tx.fetch_all("SELECT version_id FROM datasets.withdrawal")
    assert [row["version_id"] for row in rows] == [_DERIVED]


def test_a_takedown_tells_no_other_version_from_a_search_that_failed(
    presentation, store, copies, monkeypatch, capsys
):
    from dfo_apis.maintenance import upkeep

    with store.transaction() as tx:
        tx.execute("UPDATE datasets.v2_version SET facts = %s", (json.dumps(facts_of()),))
    run = _takedown_lines(monkeypatch, capsys, store, copies, presentation)

    def broken(*args, **kwargs):
        raise RuntimeError("a driver message with stored rows of a card")

    event = "datasets_takedown_planned"
    with monkeypatch.context() as failing:
        failing.setattr(upkeep, "find_drawings", broken)
        status, lines = run(dry_run=True)
        line, named, _ = _others(lines, event)
        assert (status, line["other_version_draws_unread"]) == (1, "RuntimeError")
        assert named == {_OTHER: ("same_dataset", None, None, None, None)}
        assert line["other_versions_drawn_on"] is None
        failing.setattr(upkeep.same_data, "find_same_data", broken)
        status, lines = run(dry_run=True)
        line, named, _ = _others(lines, event)
        assert (status, line["other_versions_unread"]) == (1, "RuntimeError")
        assert (line["other_versions"], named) == (None, {})

    with store.transaction() as tx:
        tx.execute("DELETE FROM datasets.v2_version WHERE id = %s", (_OTHER,))
    # No rows digest is recorded, so equal rows elsewhere were not searched and the empty list is no
    # answer.
    status, lines = run(dry_run=True)
    line, named, _ = _others(lines, event)
    assert (status, line["standing_versions"]) == (
        4,
        {_INPUT: "not_searched:digest", _DERIVED: "not_searched:digest"},
    )
    assert (line["other_versions"], line["other_versions_found"], named) == (None, 0, {})
    assert set(line["other_versions_no_rows_digest"]) == {_INPUT, _DERIVED}

    _record_rows(store, {_INPUT: "a", _DERIVED: "b"})
    status, lines = run()
    line, named, draws = _others(lines, "datasets_version_taken_down")
    assert (status, line["other_versions"], named, draws) == (0, 0, {}, {})
    # The fixture's files hold no table, so an empty list is no answer here either.
    assert line["overlaps"] == 0
    assert "found nothing" not in line["other_versions_result"]
    unfinished = ("unread", "incomplete", "unsearched", "no_rows_digest")
    assert not {f"other_versions_{name}" for name in unfinished} & line.keys()

    # With its version rows gone, a rerun cannot tell which dataset to search.
    with store.transaction() as tx:
        tx.execute("DELETE FROM datasets.v2_version WHERE id = ANY(%s)", ([_DERIVED, _INPUT],))
    line, named, _ = _others(run()[1], "datasets_version_taken_down")
    assert set(line["other_versions_unsearched"]) == {_INPUT, _DERIVED}
    assert (line["severity"], named) == ("WARNING", {})


_POPULATION, _GDP = "dcid:Count_Person", "dcid:Amount_GDP"


def _frame_file(places, *, variable=_POPULATION, scale=1.0, column="observationAbout"):
    """The stored frame of nine years of `variable` for each of `places`."""
    rows = [
        {
            "stat_var": variable,
            column: f"dcid:country/{place}",
            "time_period": str(year),
            "value": scale * year * len(place) + ord(place[0]),
            "unit": "dcid:Person",
            "measurementMethod": "dcid:Census",
            "provenance": "dcid:Source",
        }
        for place in places
        for year in range(2010, 2019)
    ]
    sink = io.BytesIO()
    write_canonical_frame((Frame.build(role_keys=[column], rows=rows),), sink=sink)
    return sink.getvalue()


def _traced(variable):
    return {"resolved_stat_vars": [{"ref": variable}]}


def _store_v2_frame(store, copies, dataset, version, data, *, variable=_POPULATION):
    """Give `version` of `dataset` the canonical frame `data`, with a named copy of it that no
    comparison may read, or no file with `None`."""
    files = {}
    stored = {} if data is None else {"parquet": data, "data": b"the named copy"}
    for key, contents in stored.items():
        name = f"{version}/job_2.1/{key}"
        with copies.source.create(
            name, grant=grant_for(copies.source, name), content_type=""
        ) as sink:
            sink.write(contents)
        files[key] = v2_versions.RecordedFile(
            name, len(contents), hashlib.sha256(contents).hexdigest()
        )
    with store.transaction() as tx:
        seed = v2_versions.get_version(tx, _OTHER)
        tx.execute("DELETE FROM datasets.v2_version WHERE id = %s", (version,))
        v2_versions.insert_version(
            tx,
            replace(
                seed,
                version_id=version,
                dataset_id=dataset,
                files=files,
                inputs={},
                facts=facts_of(rows_sha256=hashlib.sha256(version.encode()).hexdigest()),
                manifest={"trace": _traced(variable)},
            ),
        )


def _store_v1_frame(store, copies, version, data, *datasets):
    """Give `version`, the same v1 id under each of `datasets`, the canonical frame `data`."""
    digest = f"sha256:{hashlib.sha256(data).hexdigest()}"
    with copies.source.create(
        digest, grant=grant_for(copies.source, digest), content_type=""
    ) as sink:
        sink.write(data)
    with store.transaction() as tx:
        for dataset in datasets:
            _hold_v1_version(tx, dataset, version)
        tx.execute(
            "UPDATE datasets.version_record SET trace = %s WHERE content_version = %s",
            (json.dumps(_traced(_POPULATION)), version),
        )
        tx.execute(
            "INSERT INTO datasets.artifact_inventory (artifact_digest, size_bytes, created_at) "
            "VALUES (%s, %s, now())",
            (digest, len(data)),
        )
        tx.execute(
            "INSERT INTO datasets.artifact_location (artifact_digest, tier, bucket, object_name) "
            "VALUES (%s, 'working', 'working', %s)",
            (digest, digest),
        )
        rendering = json.dumps({"format": "frame"})
        for dataset in datasets:
            tx.execute(
                "INSERT INTO datasets.version_artifact (subject_id, content_version, "
                "artifact_digest, rendering_key, rendering, media_type) "
                "VALUES (%s, %s, %s, 'frame', %s, %s)",
                (dataset, version, digest, rendering, CANONICAL_FRAME_MEDIA_TYPE),
            )


def _contents(*stores):
    """Every table of the two schemas in `stores`, as its row count and a digest of its rows, but
    for the record of applied migrations, which the runtime role of a run cannot read or write."""
    found = {}
    for at, each in enumerate(stores):
        with each.transaction() as tx:
            tables = tx.fetch_all(
                "SELECT schemaname || '.' || tablename AS name FROM pg_tables "
                "WHERE schemaname IN ('datasets', 'presentation') "
                "AND right(tablename, 18) <> '_schema_migrations'"
            )
            for table in tables:
                found[at, table["name"]] = tx.fetch_one(
                    "SELECT count(*) AS rows, md5(string_agg(t::text, '|' ORDER BY t::text)) "
                    f"AS digest FROM {table['name']} t"
                )
    return found


def _overlaps(lines):
    """Each version the overlap search named, with its verdict, how many withdrawn rows it holds
    of its own, and why it was not compared, and the ids that show each."""
    named, draws = {}, {}
    for each in lines:
        if each.get("event") == "datasets_takedown_overlap":
            counts = each["withdrawn_rows_in_it"], each["rows"]
            named[each["other_version"]] = (each["overlap"], *counts, each["not_compared"])
        elif each.get("event") == "datasets_takedown_overlap_draws":
            draws[each["other_version"], each["drawn_by"]] = set(each["ids"])
    return named, draws


def test_a_takedown_names_a_wider_dataset_that_still_shows_the_withdrawn_rows(
    presentation, store, copies, monkeypatch, capsys
):
    """The run takes down nine rows for Kenya. Another dataset has them beside nine for Uganda:
    the share that shows the withdrawn card names it, and so does a component no share leads to."""
    from dfo_apis.maintenance import overlaps

    twin_dataset, v1_dataset = "spec_" + "7" * 32, "spec_" + "8" * 32
    wide, revised, other_variable, beside, unread, wide_v1 = ("cv_" + c * 32 for c in "6789ab")
    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.spec_registry (spec_id, identity_version, identity_bytes, "
            "identity_digest) VALUES (%s, 'spec2', %s, '')",
            (twin_dataset, twin_dataset.encode()),
        )
        v2_versions.insert_dataset(tx, dataset_id=twin_dataset, identity_version="spec2")
        tx.execute("DELETE FROM datasets.v2_version WHERE id = %s", (_DERIVED,))
    both = _frame_file(["KEN", "UGA"], column="recipient")
    _store_v2_frame(store, copies, _DATASET, _INPUT, _frame_file(["KEN"]))
    for version, data, variable in (
        (wide, both, _POPULATION),
        (revised, _frame_file(["KEN"], scale=2.0), _POPULATION),
        (other_variable, _frame_file(["KEN"], variable=_GDP), _GDP),
        (beside, _frame_file(["KEN"], variable=_GDP), _GDP),
        (unread, None, _POPULATION),
    ):
        _store_v2_frame(store, copies, twin_dataset, version, data, variable=variable)
    _store_v1_frame(store, copies, wide_v1, both, v1_dataset)
    drawn = _write(
        presentation,
        store,
        copies,
        _SOURCE.model_copy(
            update={
                "cite": None,
                "counts": (),
                "source_dataset": twin_dataset,
                "source_version": wide,
            }
        ),
    )
    run = _takedown_lines(monkeypatch, capsys, store, copies, presentation)
    with _shares_client(presentation, store, FakeFrameStore()) as client:

        def share(*frames):
            cards = [_chat_card(f"card{at}", frame) for at, frame in enumerate(frames)]
            return _create_share(client, _conversation(*cards))

        browser = share((_DATASET, _INPUT), (twin_dataset, wide), (twin_dataset, beside))
        old = share((v1_dataset, wide_v1))
        on_unread = share((twin_dataset, unread))
        on_revised = share((twin_dataset, revised))
        share((twin_dataset, other_variable))

    expected = {
        wide: ("overlaps", 9, 18, None),
        wide_v1: ("overlaps", 9, 18, None),
        # A corrected table has another value for each withdrawn one.
        revised: ("may_overlap", 0, 9, "same_series_and_period"),
        unread: ("may_overlap", None, None, "no_file"),
    }
    shown_by = {
        (wide, "shares"): {browser},
        (wide, "components"): {drawn.component_id},
        (wide_v1, "shares"): {old},
        (revised, "shares"): {on_revised},
        (unread, "shares"): {on_unread},
    }
    with monkeypatch.context() as limited:
        limited.setattr(overlaps, "COMPARED", 2)
        named, _ = _overlaps(run(dry_run=True)[1])
        # The versions beside the withdrawn one come first, and no other is dropped unsaid.
        assert named.keys() == {wide, wide_v1, revised, unread}
        assert {row[3] for version, row in named.items() if version != wide} == {"version_limit"}
    before = _contents(store, presentation)
    assert {name for _, name in before} >= {"datasets.withdrawal", "presentation.share"}
    for dry_run, event in (
        (True, "datasets_takedown_planned"),
        (False, "datasets_version_taken_down"),
    ):
        status, lines = run(dry_run=dry_run)
        # Only the run that is no dry run writes to a store.
        assert (_contents(store, presentation) == before) is dry_run
        standing = {
            wide: "some_rows",
            f"{v1_dataset}@{wide_v1}": "some_rows",
            revised: "not_compared:rows",
            unread: "not_compared:rows",
            # It is of the dataset, and nothing public shows it.
            _OTHER: "not_compared:rows",
        }
        assert status == 4
        assert _overlaps(lines) == (expected, shown_by)
        line, *_ = _others(lines, event)
        counts = ("withdrawn_rows", "overlaps", "may_overlap", "overlaps_other_variables")
        assert [line[name] for name in counts] == [9, 2, 2, 1]
        assert line["standing_versions"] == standing
        assert line["versions_with_other_values"] == {revised: 9}
        assert line["severity"] == "WARNING"
        assert "found nothing" not in line["other_versions_result"]

    # The run overwrote the withdrawn file, so a rerun can compare nothing and says so.
    line, *_ = _others(lines := run()[1], "datasets_version_taken_down")
    named, _ = _overlaps(lines)
    assert {row[0] for row in named.values()} == {"may_overlap"}
    assert line["withdrawn_rows_unread"] == {_INPUT: "no_file"}
    assert named.keys() == {wide, wide_v1, revised, beside, unread}
    assert set(line["standing_versions"].values()) == {"not_compared:rows"}
    assert run(accept_standing=list(line["standing_versions"]))[0] == 0


def test_a_takedown_counts_the_withdrawn_rows_in_a_sibling_and_in_its_twin(
    presentation, store, copies, monkeypatch, capsys
):
    """The dataset taken down has a v2 and a v1 version with a wider table. Another dataset has
    the same rows as the v1 one, and so the same id, and only a share on that dataset shows it."""
    twin_dataset, sibling = "spec_" + "8" * 32, "cv_" + "b" * 32
    with store.transaction() as tx:
        tx.execute("DELETE FROM datasets.v2_version WHERE id = %s", (_DERIVED,))
    _store_v2_frame(store, copies, _DATASET, _INPUT, _frame_file(["KEN"]))
    _store_v2_frame(store, copies, _DATASET, _OTHER, _frame_file(["KEN", "TZA"]))
    wide = _frame_file(["KEN", "UGA"])
    _store_v1_frame(store, copies, sibling, wide, _DATASET, twin_dataset)
    run = _takedown_lines(monkeypatch, capsys, store, copies, presentation)
    with _shares_client(presentation, store, FakeFrameStore()) as client:
        on_twin = _create_share(client, _conversation(_chat_card("a", (twin_dataset, sibling))))

    lines = run(dry_run=True)[1]
    tied = {
        each["other_version"]: [
            each[name] for name in ("withdrawn_rows_in_it", "rows", "not_compared", "shares")
        ]
        for each in lines
        if each["event"] == "datasets_takedown_other_version"
    }
    assert tied == {_OTHER: [9, 18, None, 0], sibling: [9, 18, None, 0]}
    assert _overlaps(lines) == (
        {sibling: ("overlaps", 9, 18, None)},
        {(sibling, "shares"): {on_twin}},
    )
    [line] = [each for each in lines if each["event"] == "datasets_takedown_overlap"]
    assert line["dataset"] == twin_dataset

    def result():
        line, *_ = _others(run(dry_run=True)[1], "datasets_takedown_planned")
        return line["shares_unnamed"], line["other_versions_result"]

    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason) "
            "VALUES (%s, 'operator', 'before')",
            (_OTHER,),
        )
        for dataset in (_DATASET, twin_dataset):
            tx.execute(
                "INSERT INTO datasets.version_revocation (subject_id, content_version, revoked_at) "
                "VALUES (%s, %s, now())",
                (dataset, sibling),
            )
    limit = "uses that version"
    unnamed, said = result()
    assert (unnamed, "found nothing" in said, said.endswith(limit)) == (0, True, True)
    # A public version left out because its record names another variable is counted there.
    third_dataset, other_variable = "spec_" + "7" * 32, "cv_" + "8" * 32
    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.spec_registry (spec_id, identity_version, identity_bytes, "
            "identity_digest) VALUES (%s, 'spec2', %s, '')",
            (third_dataset, third_dataset.encode()),
        )
        v2_versions.insert_dataset(tx, dataset_id=third_dataset, identity_version="spec2")
    gdp = _frame_file(["KEN"], variable=_GDP)
    _store_v2_frame(store, copies, third_dataset, other_variable, gdp, variable=_GDP)
    with _shares_client(presentation, store, FakeFrameStore()) as client:
        _create_share(client, _conversation(_chat_card("c", (third_dataset, other_variable))))
    unnamed, said = result()
    assert (unnamed, "found nothing, and 1 public version" in said) == (0, True)
    # A card that names no version may show the rows, and no search can tell.
    with _shares_client(presentation, store, FakeFrameStore()) as client:
        _create_share(client, _conversation(_chat_card("unnamed")))
    unnamed, said = result()
    assert (unnamed, "found nothing" in said, said.endswith(limit)) == (1, False, True)
