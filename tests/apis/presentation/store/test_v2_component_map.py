"""The legacy mapper preserves the original card revision and saved frame."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Event
from urllib.parse import urlsplit

import pg8000.exceptions
import pg8000.legacy
import pytest
from fastapi.testclient import TestClient

from dfo_analysis_engine.spec.recipe import normal_form, normal_form_hash
from dfo_apis.datasets.serving.builds import keeping
from dfo_apis.datasets.serving.builds.share_holds import slot_holder
from dfo_apis.presentation.components import mapping, withdraw
from dfo_apis.presentation.components import write as write_module
from dfo_apis.presentation.components.component_pass import PassDeps, switch_component
from dfo_apis.presentation.components.saved_on import ORIGINAL_VALUES
from dfo_apis.presentation.components.share_layout import shows_more
from dfo_apis.presentation.components.withdraw import withdraw_component
from dfo_apis.presentation.components.write import Edit, recover_component_writes, write_component
from dfo_apis.presentation.reads.withdrawn import refusing_withdrawn
from dfo_apis.presentation.shares.withdrawn_cards import find_drawings
from dfo_apis.presentation.store import v2_component_reads, v2_components
from dfo_apis.presentation.store.migrate import MIGRATIONS_DIR
from dfo_apis.presentation.store.revisions import LivePresentationStore
from dfo_apis.presentation.store.shares import LiveShareStore, ShareCard, ShareNotFound
from dfo_apis.presentation.store.store_errors import PresentationStoreUnavailable
from dfo_apis.presentation.store.v2_component_reads import (
    component_revision,
    sample_components,
    stored_revisions,
)
from dfo_apis.presentation.store.v2_components import Owner
from dfo_apis.stores.database import dataset_blocks
from dfo_apis.stores.database.errors import PoolTimeoutError
from dfo_apis.stores.database.migrate import migration_manifest, verify_compatible
from dfo_apis.stores.database.pinned_map import PinnedMapping, insert_pinned_mapping
from dfo_apis.stores.database.v2_versions import get_version, insert_version, insert_withdrawal
from dfo_apis.v2.component_compatibility import _same_frame, saved_card_record
from dfo_apis.v2.components import saved_drawing
from dfo_apis.v2.mount import RouteGroup, build_v2_app
from dfo_apis.v2.problems import ProblemError
from dfo_data_tools.assembler.core.ports import (
    DraftNotFound,
    EditConflict,
    FrameRef,
    FrameUnavailable,
)
from dfo_data_tools.assembler.core.write_token import (
    SHARE_WRITE_TOKEN_PREFIX,
    mint_write_token,
    write_token_digest,
)
from dfo_data_tools.assembler.testing.fakes import FakeFrameStore
from dfo_data_tools.platform.telemetry.job_output import JobRefusal, key_digest
from tests.apis.datasets import test_component_retention_live as dataset_fixtures
from tests.apis.datasets.analysis.builds.test_ops_proof import _LEGACY_CV, _sibling
from tests.apis.datasets.test_component_retention_live import (
    _DATASET,
    _DERIVED,
    _INPUT,
    _OTHER,
    _holders,
)
from tests.apis.maintenance._holder_guide import holder_queries
from tests.apis.presentation.components import test_component_write_crash_live as writer_fixtures
from tests.apis.presentation.components import test_share_slots as share_slot_cases
from tests.apis.presentation.components.test_component_pass_live import PASS_LABELS
from tests.apis.presentation.shares.operation_support import serving_shares
from tests.apis.stores.database.live_database import (
    SERVER_DSN,
    live_database,  # noqa: F401 (fixture)
)
from tests.apis.v2.test_component_write_routes_live import (
    SAVED_FRAME_ROW,
    SavedFrames,
    _writer_client,
    saved_card_reader,  # noqa: F401 (fixture)
    saved_frame_read,
)
from tests.apis.v2.test_components_routes import _client
from tests.apis.v2.token_support import install_signer

copies = dataset_fixtures.copies
store = dataset_fixtures.store
presentation = writer_fixtures.presentation

pg = pytest.mark.skipif(
    not SERVER_DSN or not os.environ.get("DFO_PRESENTATION_STORE_LIVE_DSN"),
    reason="set both live store DSNs",
)
_CARD = "cmp_legacy"


def test_periodic_mapping_is_off_by_default(monkeypatch):
    monkeypatch.delenv("DFO_V2_MOUNT_COMPONENTS", raising=False)
    assert not mapping.mapping_enabled()
    monkeypatch.setenv("DFO_V2_MOUNT_COMPONENTS", "true")
    assert mapping.mapping_enabled()


def _card_revision(
    presentation,
    revision,
    version,
    *,
    dataset=_DATASET,
    kind="bar_chart",
    intent=None,
    drawn=None,
    card=None,
):
    # `_CARD` is read at the call, since tests replace it to make a second card.
    card = card or _CARD
    with presentation.transaction() as tx:
        tx.execute(
            "INSERT INTO presentation.component (component_id) VALUES (%s) ON CONFLICT DO NOTHING",
            (card,),
        )
        tx.execute(
            "INSERT INTO presentation.component_revision "
            "(component_id, revision, stored_intent, resolved_payload, schema_version, catalog_version, formatter_profile) "
            "VALUES (%s, %s, %s, %s, 1, 'legacy', '{}')",
            (
                card,
                revision,
                {
                    "type": kind,
                    **(intent or {}),
                    "frame_ref": {"spec_id": dataset, "content_version": version},
                },
                {"component": drawn or {"type": kind, "chart_data": [revision]}},
            ),
        )


def _share(
    presentation,
    old_id,
    *,
    revision=1,
    card_revision=1,
    version=_DERIVED,
    mode="snapshot",
    owner="account",
    kind="card",
    dataset=_DATASET,
    payload=None,
):
    with presentation.transaction() as tx:
        tx.execute(
            "INSERT INTO presentation.share (id, kind, mode, owner, payload) "
            "VALUES (%s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
            (old_id, kind, mode, owner, payload),
        )
        tx.execute(
            "INSERT INTO presentation.share_revision (share_id, revision) VALUES (%s, %s)",
            (old_id, revision),
        )
        tx.execute(
            "INSERT INTO presentation.share_slot "
            "(share_id, revision, slot, component_id, component_revision, frame_spec_id, frame_content_version) "
            "VALUES (%s, %s, 1, %s, %s, %s, %s)",
            (
                old_id,
                revision,
                _CARD if card_revision else None,
                card_revision,
                dataset if card_revision else None,
                version if card_revision else None,
            ),
        )


def draws_alike(*_, **__):
    """A `CardCheck` that passes every card, for versions stored without a Parquet frame."""
    return frozenset()


def _no_originals(_record):
    """An `Originals` for cards that no calculation made."""
    return None


def _map(presentation, store, copies, *, check=draws_alike, originals=_no_originals, **options):
    return mapping.map_components(
        presentation=presentation,
        datasets=store,
        copies=copies,
        check=check,
        originals=originals,
        **options,
    )


_TABLE = "presentation.presentation_store_schema_migrations"
_WITHDRAWALS = ("component_withdrawals_present", "1003_component_withdrawal.sql")
# The mapper writes a component with its write intent and subject fence.
_MAPPED = [
    ("v2_components_present", "1000_v2_component.sql"),
    ("component_writes_present", "1001_component_write.sql"),
    ("component_subjects_present", "1001_component_write.sql"),
]


def _connect_as_migrator(presentation):
    with presentation.transaction() as tx:
        database = tx.fetch_one("SELECT current_database() AS name")["name"]
    dsn = urlsplit(os.environ["DFO_PRESENTATION_STORE_LIVE_DSN"])
    return pg8000.legacy.connect(
        database=database,
        host=dsn.hostname,
        port=dsn.port or 5432,
        user=dsn.username,
        password=dsn.password,
        timeout=5,
    )


def _preflight_legacy_reader(presentation) -> list[tuple[str, str]]:
    """`verify_compatible`'s refusals, as `(code, subject)`, for the image before 1000."""
    other = {
        name: digest for name, digest in migration_manifest(MIGRATIONS_DIR).items() if name < "1000"
    }
    refusals = [
        (r.code, r.subject)
        for r in verify_compatible(
            connect=lambda: _connect_as_migrator(presentation),
            other=other,
            migrations_dir=MIGRATIONS_DIR,
            bookkeeping_table=_TABLE,
        )
    ]
    return refusals


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
def test_saved_pages_keep_two_exact_revisions_and_frames(presentation, store, copies):
    _card_revision(presentation, 1, _DERIVED)
    _share(presentation, "oldOneAb")
    assert _map(presentation, store, copies).deferred == 0
    first = mapping.mapped_component_id(presentation, "oldOneAb")
    assert first
    assert _share_codes(presentation) == {first: "oldOneAb"}

    _card_revision(presentation, 2, _OTHER)
    _share(presentation, "oldTwoAb", card_revision=2, version=_OTHER)
    assert mapping.mapped_component_id(presentation, _CARD) is None
    assert _map(presentation, store, copies).deferred == 0
    second = mapping.mapped_component_id(presentation, "oldTwoAb")
    assert second
    mapped_card = mapping.mapped_component_id(presentation, _CARD)
    assert mapped_card

    with presentation.transaction() as tx:
        items = tx.fetch_all(
            "SELECT page_id, item_id, item_revision, frame_content_version FROM presentation.v2_page_item "
            "ORDER BY item_revision"
        )
        stored = tx.fetch_all(
            "SELECT editing_state, drawn_version FROM presentation.v2_component_revision "
            "WHERE component_id = %s ORDER BY revision",
            (mapped_card,),
        )
    assert items == [
        {
            "page_id": first,
            "item_id": mapped_card,
            "item_revision": 1,
            "frame_content_version": _DERIVED,
        },
        {
            "page_id": second,
            "item_id": mapped_card,
            "item_revision": 2,
            "frame_content_version": _OTHER,
        },
    ]
    assert [
        row["editing_state"]["legacy_payload"]["component"]["chart_data"] for row in stored
    ] == [[1], [2]]
    assert [row["drawn_version"] for row in stored] == [_DERIVED, _OTHER]
    assert ("component", first) in _holders(store, _DERIVED)
    assert ("component", second) in _holders(store, _OTHER)
    codes = _share_codes(presentation)
    assert codes == {first: "oldOneAb", second: "oldTwoAb"}
    assert _map(presentation, store, copies).mapped == 0
    assert _share_codes(presentation) == codes


def _share_codes(presentation):
    with presentation.transaction() as tx:
        rows = tx.fetch_all("SELECT id, kind, share_code FROM presentation.v2_component")
    assert all((row["share_code"] is None) == (row["kind"] != "page") for row in rows)
    return {row["id"]: row["share_code"] for row in rows if row["kind"] == "page"}


def _states(presentation):
    with presentation.transaction() as tx:
        return tx.fetch_all(
            "SELECT c.id, c.kind, c.state_seq, r.revision, r.editing_state "
            "FROM presentation.v2_component c JOIN presentation.v2_component_revision r "
            "ON r.component_id = c.id ORDER BY c.id, r.revision"
        )


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
def test_a_card_v2_draws_differently_stays_on_v1_with_its_code(presentation, store, copies):
    _card_revision(presentation, 1, _DERIVED)
    _share(presentation, "liveOneA", mode="live")
    _share(presentation, "snapOneA")
    _share(presentation, "textOneA", kind="canvas", card_revision=None)
    checked = []

    def check(record, *, kind, intent, frame, version, values, live):
        assert not live
        checked.append((record.revision, kind, dict(intent), frame, version.version_id))
        raise mapping.MappingDeferred("values_differ", "a value differs")

    planned = _map(presentation, store, copies, check=check, dry_run=True)
    assert _states(presentation) == []
    assert checked == [(1, "bar", {}, FrameRef(_DATASET, _DERIVED), _DERIVED)]
    result = _map(presentation, store, copies, check=check)
    assert result.outcomes == planned.outcomes
    assert [(o.old_id, o.kind, o.mode, o.result, o.code) for o in result.outcomes] == [
        (_CARD, "bar", "card", "deferred", "values_differ"),
        ("liveOneA", "bar", "live", "deferred", "values_differ"),
        ("snapOneA", "bar", "snapshot", "deferred", "values_differ"),
        ("textOneA", "canvas", "snapshot", "mapped", None),
    ]
    assert mapping.outcome_counts(result.outcomes)[0] == {
        "result": "deferred",
        "code": "values_differ",
        "kind": "bar",
        "mode": "card",
        "count": 1,
    }
    assert mapping.mapped_component_id(presentation, "liveOneA") is None

    # The same ids map once the drawings agree.
    assert _map(presentation, store, copies).deferred == 0
    assert {row["kind"]: row["editing_state"].get("select") for row in _states(presentation)} == {
        "bar": {"intent": {}},
        "page": None,
    }


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
def test_a_card_mapped_without_an_intent_gets_one_in_place_once(presentation, store, copies):
    _card_revision(presentation, 1, _DERIVED, intent={"scale": "log"})
    _card_revision(presentation, 2, _OTHER)
    _share(presentation, "liveOneA", mode="live")
    _share(presentation, "snapOneA", card_revision=2, version=_DERIVED)
    assert _map(presentation, store, copies).deferred == 0
    complete = _states(presentation)
    slot = mapping.mapped_component_id(presentation, "liveOneA:1")
    connection = _connect_as_migrator(presentation)
    connection.cursor().execute(
        "UPDATE presentation.v2_component_revision SET editing_state = editing_state - 'select'"
    )
    connection.commit()
    connection.close()
    with presentation.transaction() as tx:
        # A refresh since the map moved the live slot to a newer version.
        tx.execute(
            "UPDATE presentation.v2_component SET drawn_on = %s WHERE id = %s",
            (_OTHER, slot),
        )
    before = _states(presentation)
    checked = set()

    def check(record, *, version, **_):
        checked.add((record.revision, version.version_id))
        return frozenset()

    planned = _map(presentation, store, copies, check=check, dry_run=True)
    assert _states(presentation) == before
    # Each revision is checked on its own frame, on the one a snapshot pins it with, and on the
    # one a refresh has moved it to.
    assert checked == {(1, _DERIVED), (1, _OTHER), (2, _OTHER), (2, _DERIVED)}

    def refuse(*_, **__):
        raise mapping.MappingDeferred("drawing_refused", "no")

    refused = _map(presentation, store, copies, check=refuse).outcomes
    assert [(o.old_id, o.result) for o in refused] == [
        (_CARD, "deferred"),
        ("liveOneA", "deferred"),
        ("snapOneA", "deferred"),
    ]
    assert _states(presentation) == before

    def refresh(*_, **__):
        """A live refresh moves the component while its drawing is compared."""
        with presentation.transaction() as tx:
            tx.execute("UPDATE presentation.v2_component SET state_seq = state_seq + 1")
        return frozenset()

    moved = _map(presentation, store, copies, check=refresh).outcomes
    assert {(o.result, o.code) for o in moved} == {("deferred", "changed_during_map")}
    assert not any("select" in row["editing_state"] for row in _states(presentation))

    result = _map(presentation, store, copies)
    assert result.outcomes == planned.outcomes
    assert [(o.old_id, o.kind, o.mode, o.result) for o in result.outcomes] == [
        (_CARD, "bar", "card", "repaired"),
        ("liveOneA", "bar", "live", "repaired"),
    ]
    after = _states(presentation)
    assert [row["editing_state"] for row in after] == [row["editing_state"] for row in complete]
    assert [row["revision"] for row in after] == [row["revision"] for row in before]
    with presentation.transaction() as tx:
        assert tx.fetch_one(
            "SELECT drawn_on FROM presentation.v2_component WHERE id = %s",
            (slot,),
        ) == {"drawn_on": _OTHER}
    assert _map(presentation, store, copies) == mapping.Mapped(0, 0, None)
    assert _states(presentation) == after


def _expire(store, version, *, back=False):
    with store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.v2_version SET expires_at = now() + %s::interval WHERE id = %s",
            ("30 days" if back else "-1 day", version),
        )


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
def test_a_card_gets_its_intent_only_once_every_frame_it_is_shown_on_is_checked(
    presentation, store, copies
):
    _card_revision(presentation, 1, _DERIVED)
    _share(presentation, "snapOneA", version=_OTHER)
    _expire(store, _OTHER)
    checked = []

    def check(record, *, version, **_):
        checked.append(version.version_id)
        return frozenset()

    planned = _map(presentation, store, copies, check=check, dry_run=True)
    result = _map(presentation, store, copies, check=check)
    assert result.outcomes == planned.outcomes
    gone = [(_CARD, "frame_gone"), ("snapOneA", "frame_gone")]
    assert [(o.old_id, o.code) for o in result.outcomes if o.result == "mapped"] == gone
    # Each later run lists them again, and counts them as neither mapped nor deferred.
    for dry_run in (True, False):
        again = _map(presentation, store, copies, check=check, dry_run=dry_run)
        assert again == mapping.Mapped(0, 0, None)
        assert [(o.old_id, o.code) for o in again.outcomes if o.result == "unchanged"] == gone
    assert checked == []
    assert not any("select" in row["editing_state"] for row in _states(presentation))

    _expire(store, _OTHER, back=True)
    repaired = _map(presentation, store, copies, check=check)
    assert [(o.old_id, o.result, o.code) for o in repaired.outcomes] == [(_CARD, "repaired", None)]
    assert checked == [_DERIVED, _OTHER]


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
def test_a_later_share_on_a_frame_that_is_gone_waits_until_its_drawing_is_checked(
    presentation, store, copies
):
    """The card has its intent already, so a page that pinned it there would draw unchecked."""
    _card_revision(presentation, 1, _DERIVED)
    assert _map(presentation, store, copies).deferred == 0
    _share(presentation, "snapOneA", version=_OTHER)
    _expire(store, _OTHER)
    for dry_run in (True, False):
        (outcome,) = _map(presentation, store, copies, dry_run=dry_run).outcomes
        assert (outcome.old_id, outcome.result, outcome.code) == (
            "snapOneA",
            "deferred",
            "frame_gone",
        )
    assert mapping.mapped_component_id(presentation, "snapOneA") is None

    _expire(store, _OTHER, back=True)
    (mapped,) = _map(presentation, store, copies).outcomes
    assert (mapped.old_id, mapped.result, mapped.code) == ("snapOneA", "mapped", None)

    # Both frames are checked now, so a later share revision on either maps after it is gone.
    for revision, version in ((2, _OTHER), (3, _DERIVED)):
        _share(presentation, "snapOneA", revision=revision, version=version)
        _expire(store, version)
        (later,) = _map(presentation, store, copies).outcomes
        assert (later.old_id, later.result) == ("snapOneA", "mapped")


_NAMED = {"widgets": [{"id": "c1", "kind": "bar", "turn": 1, "slot": 0}]}
_TAKEN_OFF = {**_NAMED, "removedIds": ["c1"]}


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
@pytest.mark.parametrize("mode", ["snapshot", "live"])
def test_a_share_with_a_slot_its_page_never_draws_stays_on_v1(presentation, store, copies, mode):
    """The rule itself is `share_slots.json`'s. Here a hidden slot in an earlier revision keeps
    the share back as well, since a page's earlier revisions can be read."""
    _card_revision(presentation, 1, _DERIVED)
    assert _map(presentation, store, copies).deferred == 0
    _share(presentation, "hiddenAA", mode=mode, kind="canvas", payload=_TAKEN_OFF)
    _share(presentation, "namedAAA", mode=mode, kind="canvas", payload=_NAMED)
    _share(presentation, "olderAAA", mode=mode, kind="canvas", payload=_TAKEN_OFF)
    _share(presentation, "olderAAA", mode=mode, revision=2, card_revision=None)
    _share(presentation, "plainAAA", mode=mode, kind="canvas")

    planned = _map(presentation, store, copies, dry_run=True)
    result = _map(presentation, store, copies)
    assert planned.outcomes == result.outcomes
    assert {o.old_id: (o.result, o.code) for o in result.outcomes} == {
        "hiddenAA": ("deferred", "slot_not_shown"),
        "namedAAA": ("mapped", None),
        "olderAAA": ("deferred", "slot_not_shown"),
        "plainAAA": ("mapped", None),
    }
    assert result.deferred == 2
    assert "slot 1" in result.outcomes[0].detail
    for old_id in ("hiddenAA", "hiddenAA:1", "olderAAA"):
        assert mapping.mapped_component_id(presentation, old_id) is None
    # A checked share is not read again.
    again = _map(presentation, store, copies)
    assert {o.old_id for o in again.outcomes} == {"hiddenAA", "olderAAA"}


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
def test_a_mapped_share_with_a_slot_its_page_never_draws_is_named_and_left_as_it_is(
    presentation, store, copies, monkeypatch
):
    _card_revision(presentation, 1, _DERIVED)
    for old_id, payload in (("hiddenAA", _TAKEN_OFF), ("namedAAA", _NAMED)):
        _share(presentation, old_id, mode="live", kind="canvas", payload=payload)
    with monkeypatch.context() as earlier:
        # An image without the rule.
        earlier.setattr(mapping, "unshown_slots", lambda *_: ())
        earlier.setattr(mapping, "_SLOTS_CHECKED", "legacy_unknown")
        assert _map(presentation, store, copies).deferred == 0
    page = mapping.mapped_component_id(presentation, "hiddenAA")
    before = _states(presentation)
    for dry_run in (True, False, False):
        result = _map(presentation, store, copies, dry_run=dry_run)
        (named,) = result.outcomes
        assert (named.old_id, named.result, named.code) == (
            "hiddenAA",
            "unchanged",
            "slot_not_shown",
        )
        assert result.deferred == 0
    assert _states(presentation) == before
    assert mapping.mapped_component_id(presentation, "hiddenAA") == page

    # Its deletion still reaches the page.
    with presentation.transaction() as tx:
        tx.execute("UPDATE presentation.share SET deleted_at = now() WHERE id = 'hiddenAA'")
    (deleted,) = _map(presentation, store, copies).outcomes
    assert (deleted.old_id, deleted.result) == ("hiddenAA", "mapped")
    slot = mapping.mapped_component_id(presentation, "hiddenAA:1")
    assert slot is None or writer_fixtures._component(presentation, slot)["withdrawn_at"]


_ARRANGED = {**_NAMED, "layout": {"c1": {"col": 0, "row": 0, "w": 26, "h": 14}}}
_NOTED = {**_ARRANGED, "textCards": [{"id": "n1", "kind": "text", "body": "A note"}]}
_LAYOUT = [{"place": "new_line", "width": 26, "height": 14}]


def _served(client, presentation, old_id):
    page = mapping.mapped_component_id(presentation, old_id)
    answer = client.get(f"/v2/components/{page}")
    assert answer.status_code == 200, answer.text
    return answer.json()


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
@pytest.mark.parametrize("mode", ["snapshot", "live"])
def test_a_page_has_the_layout_its_share_saved(presentation, store, copies, tmp_path, mode):
    _card_revision(presentation, 1, _DERIVED)
    for old_id, kind, payload in (
        ("canvasAA", "canvas", _ARRANGED),
        ("cardAAAA", "card", _ARRANGED),
        ("notedAAA", "canvas", _NOTED),
        ("plainAAA", "card", _NAMED),
    ):
        _share(presentation, old_id, mode=mode, kind=kind, payload=payload)

    planned = _map(presentation, store, copies, dry_run=True)
    result = _map(presentation, store, copies)
    assert planned.outcomes == result.outcomes
    assert {o.old_id: (o.result, o.layout) for o in result.outcomes if o.mode == mode} == {
        "canvasAA": ("mapped", "stored"),
        "cardAAAA": ("mapped", "stored"),
        "notedAAA": ("mapped", "cards_unlike_items"),
        "plainAAA": ("mapped", None),
    }
    assert mapping.layout_counts(result.outcomes) == [
        {"layout": "cards_unlike_items", "kind": "canvas", "mode": mode, "count": 1},
        {"layout": "stored", "kind": "bar", "mode": mode, "count": 1},
        {"layout": "stored", "kind": "canvas", "mode": mode, "count": 1},
    ]
    client, _ = _writer_client(store, presentation, tmp_path)
    layouts = {
        old_id: _served(client, presentation, old_id).get("layout")
        for old_id in ("canvasAA", "cardAAAA", "notedAAA", "plainAAA")
    }
    assert layouts == {
        "canvasAA": _LAYOUT,
        "cardAAAA": _LAYOUT,
        "notedAAA": None,
        "plainAAA": None,
    }
    assert _map(presentation, store, copies) == mapping.Mapped(0, 0, None)


_CARDS = ["cmp_first", "cmp_second", "cmp_third"]


def _put(presentation, share, revision, cards, *, version=_DERIVED):
    """V1's record of a `PUT` that gives the live share `cards`, with the slots before it kept."""
    with presentation.transaction() as tx:
        tx.execute(
            "INSERT INTO presentation.share_revision (share_id, revision) VALUES (%s, %s)",
            (share, revision),
        )
        for place, card in enumerate(cards, 1):
            tx.execute(
                "INSERT INTO presentation.share_slot (share_id, revision, slot, component_id, "
                "component_revision, frame_spec_id, frame_content_version) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s)",
                (share, revision, place, card, card and 1, card and _DATASET, card and version),
            )


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
@pytest.mark.parametrize("code", ["slot_not_shown", "frame_gone"])
@pytest.mark.parametrize(
    ("left", "withdrawn"),
    [
        pytest.param([_CARDS[0], None, None], [2], id="the last one is removed"),
        # The later card moves up into its slot.
        pytest.param([_CARDS[1], None, None], [1, 2], id="the first one is removed"),
    ],
)
def test_a_card_taken_off_a_refused_share_leaves_its_page(
    presentation, store, copies, code, left, withdrawn
):
    """A refusal stops what a mapped share gains. A card its owner removes is withdrawn anyway,
    from the live page and from the page of the snapshot the share becomes."""
    for card in _CARDS:
        _card_revision(presentation, 1, _DERIVED, card=card)
    widget = _NAMED["widgets"][0]
    payload = {"widgets": [widget, {**widget, "id": "c2", "slot": 1}]}
    if code == "frame_gone":
        payload = None
    with presentation.transaction() as tx:
        tx.execute(
            "INSERT INTO presentation.share (id, kind, mode, payload) "
            "VALUES ('livePage', 'canvas', 'live', %s)",
            (payload,),
        )
    _put(presentation, "livePage", 1, _CARDS[:2])
    assert _map(presentation, store, copies).deferred == 0
    page = mapping.mapped_component_id(presentation, "livePage")
    slots = [mapping.mapped_component_id(presentation, f"livePage:{n}") for n in (1, 2)]

    def mapped():
        (outcome,) = [
            one for one in _map(presentation, store, copies).outcomes if one.old_id == "livePage"
        ]
        assert (outcome.result, outcome.code) == ("deferred", code)

    def closed():
        return [
            n
            for n, slot in enumerate(slots, 1)
            if writer_fixtures._component(presentation, slot)["withdrawn_at"]
        ]

    if code == "frame_gone":
        _expire(store, _OTHER)
    _put(presentation, "livePage", 2, _CARDS, version=_OTHER)
    mapped()
    assert closed() == []

    _put(presentation, "livePage", 3, left, version=_OTHER)
    planned = _map(presentation, store, copies, dry_run=True)
    assert [one.code for one in planned.outcomes if one.old_id == "livePage"] == [code]
    assert closed() == []
    mapped()
    assert closed() == withdrawn
    mapped()

    with presentation.transaction() as tx:
        tx.execute("UPDATE presentation.share SET mode = 'snapshot' WHERE id = 'livePage'")
    mapped()
    with presentation.transaction() as tx:
        shown = component_revision(tx, page)
        [read] = stored_revisions(tx, [shown])
        cards = [_current_card(tx, item.item_id) for item in read.items if item.available]
    assert not shown.withdrawn
    assert cards == [left[0]]


def _current_card(tx, component_id):
    return component_revision(tx, component_id).editing_state["legacy_component_id"]


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
def test_a_mapped_card_keeps_the_version_of_every_revision(presentation, store, copies):
    """A live slot shows the revision it was shared with, and v1's rules for a later version read
    the one that revision was made on, after the card has a newer revision too."""
    with store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.v2_version SET kept_at = now(), expires_at = NULL WHERE id = ANY(%s)",
            ([_INPUT, _DERIVED, _OTHER],),
        )
    _card_revision(presentation, 1, _DERIVED)
    _share(presentation, "liveOneA", mode="live")
    assert _map(presentation, store, copies).deferred == 0
    _card_revision(presentation, 2, _OTHER)
    assert _map(presentation, store, copies).deferred == 0
    card = mapping.mapped_component_id(presentation, _CARD)
    with store.transaction() as tx:
        held = tx.fetch_all("SELECT version_id FROM datasets.hold WHERE holder_id = %s", (card,))
    assert {_DERIVED, _OTHER} <= {row["version_id"] for row in held}


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
def test_a_dry_run_counts_as_the_real_run_does_when_a_share_is_in_a_later_batch(
    presentation, store, copies
):
    _card_revision(presentation, 1, _DERIVED)
    _card_revision(presentation, 2, _OTHER)
    _share(presentation, "snapOneA", card_revision=2, version=_OTHER)
    _expire(store, _DERIVED)

    def drained(**options):
        outcomes, after = [], ""
        while after is not None:
            batch = _map(presentation, store, copies, limit=1, after=after, **options)
            outcomes += batch.outcomes
            after = batch.next_after
        return outcomes

    planned = drained(dry_run=True)
    # The frame of the card's first revision is gone, and no link shows that revision.
    assert [(o.old_id, o.result, o.code) for o in planned] == [
        (_CARD, "mapped", None),
        ("snapOneA", "mapped", None),
    ]
    assert drained() == planned


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
def test_a_live_page_with_a_refused_card_stores_none_of_its_slots(presentation, store, copies):
    _card_revision(presentation, 1, _DERIVED)
    _share(presentation, "liveOneA", mode="live", kind="canvas")
    _card_revision(presentation, 1, _OTHER, card="cmp_second")
    with presentation.transaction() as tx:
        tx.execute(
            "INSERT INTO presentation.share_slot (share_id, revision, slot, component_id, "
            "component_revision, frame_spec_id, frame_content_version) "
            "VALUES ('liveOneA', 1, 2, 'cmp_second', 1, %s, %s)",
            (_DATASET, _OTHER),
        )

    def check(record, **_):
        if record.component_id == "cmp_second":
            raise mapping.MappingDeferred("values_differ", "a value differs")
        return frozenset()

    result = _map(presentation, store, copies, check=check)
    assert [(o.old_id, o.result) for o in result.outcomes] == [
        (_CARD, "mapped"),
        ("cmp_second", "deferred"),
        ("liveOneA", "deferred"),
    ]
    with presentation.transaction() as tx:
        stored = tx.fetch_all("SELECT old_id FROM presentation.v2_component_map")
    assert stored == [{"old_id": _CARD}]


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
def test_a_live_page_keeps_its_slots_while_a_later_head_is_refused(presentation, store, copies):
    """The head's card draws alike on the share's frame and differs on its own."""
    _card_revision(presentation, 1, _DERIVED)
    _share(presentation, "liveOneA", mode="live")
    assert _map(presentation, store, copies).deferred == 0
    items = _page_items(presentation, "liveOneA")
    _share(presentation, "liveOneA", revision=2)
    _card_revision(presentation, 2, _OTHER)
    _share(presentation, "liveOneA", revision=3, card_revision=2)

    def differs(_record, *, version, **_):
        if version.version_id == _OTHER:
            raise mapping.MappingDeferred("values_differ", "a value differs")
        return frozenset()

    assert _outcome(presentation, store, copies, check=differs) == ("deferred", "values_differ")
    with presentation.transaction() as tx:
        page = mapping._current(tx, "liveOneA")
        shown = tx.fetch_all(
            "SELECT item_id FROM presentation.v2_page_item WHERE page_id = %s AND page_revision = %s",
            (page["id"], page["current_revision"]),
        )
    assert page["legacy_revision"] == 1
    assert [row["item_id"] for row in shown] == items == [_slot_component(presentation)]


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
def test_the_runtime_login_can_add_a_missing_intent_to_a_mapped_card_and_nothing_else(
    presentation, store, copies
):
    _card_revision(presentation, 1, _DERIVED)
    _share(presentation, "snapOneA")
    assert _map(presentation, store, copies).deferred == 0
    before = _states(presentation)
    card = next(row["id"] for row in before if row["kind"] == "bar")
    page = next(row["id"] for row in before if row["kind"] == "page")

    def fill(component_id, intent, revision=1):
        with presentation.transaction() as tx:
            return tx.fetch_one(
                "SELECT presentation.fill_component_intent(%s, %s, %s::jsonb) AS filled",
                (component_id, revision, json.dumps(intent)),
            )["filled"]

    # A revision with an intent, a page, and a revision that does not exist.
    assert [fill(card, {"scale": "log"}), fill(page, {}), fill(card, {}, 2)] == [None] * 3
    assert _states(presentation) == before
    connection = _connect_as_migrator(presentation)
    cursor = connection.cursor()
    cursor.execute(
        "UPDATE presentation.v2_component_revision SET editing_state = editing_state - 'select'"
    )
    connection.commit()
    assert [fill(card, value) for value in (None, [], "text")] == [None] * 3
    # The same state without the v1 card is a native component's.
    cursor.execute(
        "UPDATE presentation.v2_component_revision "
        "SET editing_state = editing_state - 'legacy_component_id' WHERE component_id = %s",
        (card,),
    )
    connection.commit()
    connection.close()
    assert fill(card, {}) is None
    assert not any("select" in row["editing_state"] for row in _states(presentation))


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
def test_the_scan_reads_the_revisions_without_an_intent_from_their_index(presentation):
    with presentation.transaction() as tx:
        tx.execute("SET LOCAL enable_seqscan = off")
        plan = tx.fetch_all(
            "EXPLAIN SELECT 1 FROM presentation.v2_component_revision r "
            f"WHERE {mapping._WITHOUT_INTENT}"
        )
    assert "v2_component_revision_without_intent" in str(plan)


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
def test_the_deploy_guide_finds_a_share_a_card_and_a_page_from_their_digests(
    presentation, store, copies
):
    """The share's row shows the card of its latest revision and the frame its check serves. What
    a line of the map gives fills the same queries."""
    _card_revision(presentation, 1, _DERIVED)
    _card_revision(presentation, 2, _OTHER)
    _share(presentation, "oldOneAb", mode="live")
    _share(presentation, "oldTwoAb", kind="canvas")
    result = _map(presentation, store, copies)
    assert result.deferred == 0
    lines = {outcome.old_id: outcome.named() for outcome in result.outcomes}
    assert lines.keys() == {_CARD, "oldOneAb", "oldTwoAb"}
    for old_id, line in lines.items():
        table = "presentation.component" if line["mode"] == "card" else "presentation.share"
        with presentation.transaction() as tx:
            queries = holder_queries(digest=line["digest"], slot=line.get("slot", 1))
            (row,) = tx.fetch_all(queries[table])
        assert row.get("id", row["component_id"]) == old_id
        assert line.get("card_digest") in (None, key_digest("component", row["component_id"]))
        assert ("card_digest" in line) == (line["mode"] != "card")
    page = mapping.mapped_component_id(presentation, "oldOneAb")
    assert page
    _share(presentation, "oldOneAb", revision=2, card_revision=2, version=_OTHER)
    with presentation.transaction() as tx:
        tx.execute(
            "INSERT INTO presentation.share_slot_check (share_id, slot, component_id, "
            "component_revision, frame_spec_id, frame_content_version, freshness, checked_at) "
            "VALUES ('oldOneAb', 1, %s, 2, %s, %s, 'stale', now())",
            (_CARD, _DATASET, _DERIVED),
        )
        tx.execute("INSERT INTO presentation.composition (composition_id) VALUES ('cps_a')")

    def found(table, digest):
        with presentation.transaction() as tx:
            return tx.fetch_all(holder_queries(digest=digest)[table])

    (share,) = found("presentation.share", key_digest("share", "oldOneAb"))
    assert (share["id"], share["component_id"], share["deleted_at"]) == ("oldOneAb", _CARD, None)
    assert (share["frame_spec_id"], share["frame_content_version"]) == (_DATASET, _OTHER)
    assert (share["served_spec_id"], share["served_version"]) == (_DATASET, _DERIVED)
    for kind, old_or_new in (("component", _CARD), ("page", page)):
        assert found("presentation.component", key_digest(kind, old_or_new)) == [
            {"component_id": old_or_new}
        ]
    assert found("presentation.composition", key_digest("composition", "cps_a")) == [
        {"composition_id": "cps_a"}
    ]


_LONG = "Not read with a page. " * 50
_HOUSE_THEME = {"preset": "default", "overrides": {}}
_SHOWS_WHAT_ITS_PAGE_DOES = (
    None,
    {"notes": {"c1": "On no card"}},
    _ARRANGED,
    {**_ARRANGED, "notes": {}, "textCards": [], "titles": None, "views": {}, "theme": None},
    {**_ARRANGED, "theme": _HOUSE_THEME, "pads": {"c1": 2}, "ratios": {"c1": 1.5}},
    # What the owner took off the canvas is not shown.
    {
        "widgets": [*_NAMED["widgets"], {"id": "c2", "kind": "bar", "turn": 1, "rows": []}],
        "textCards": [{"id": "n1", "kind": "text", "body": "A note"}],
        "notes": {"c2": "Read with care"},
        "removedIds": ["c2", "n1"],
    },
)
_SHOWS_MORE = (
    _NOTED,
    {"widgets": [], "textCards": [{"id": "n1", "kind": "text", "body": "A note"}]},
    {"widgets": [*_NAMED["widgets"], {"id": "c2", "kind": "bar", "turn": 1, "slot": None}]},
    {**_ARRANGED, "notes": {"c1": "Read with care"}},
    {**_ARRANGED, "titles": {"c1": "My title"}},
    {**_ARRANGED, "views": {"c1": "table"}},
    {**_ARRANGED, "theme": {"preset": "ocean", "overrides": {}}},
    {**_ARRANGED, "theme": {**_HOUSE_THEME, "overrides": {"card": "#ffffff"}}},
    {"widgets": [*_NAMED["widgets"], {"id": "c2", "kind": "bar", "turn": 1, "rows": []}]},
    {"widgets": [*_NAMED["widgets"], {"id": "n1", "kind": "text", "turn": 1, "slot": 1}]},
    {
        "widgets": [{**card, "rows": [_LONG]} for card in _NAMED["widgets"]],
        "textCards": [{"id": "n1", "kind": "text", "body": _LONG}],
        **{name: {"c1": _LONG} for name in ("notes", "titles", "views", "messages")},
    },
)


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
def test_a_page_states_its_code_only_where_it_holds_all_its_share_shows(
    presentation, store, copies
):
    _card_revision(presentation, 1, _DERIVED)
    payloads = {
        f"share{index:03}": payload
        for index, payload in enumerate((*_SHOWS_WHAT_ITS_PAGE_DOES, *_SHOWS_MORE))
    }
    for old_id, payload in payloads.items():
        _share(presentation, old_id, kind="canvas", payload=payload)
    assert _map(presentation, store, copies).deferred == 0
    client = _client(presentation)

    def stated():
        return {
            old_id: _served(client, presentation, old_id).get("share_code") for old_id in payloads
        }

    expected = {
        old_id: old_id if index < len(_SHOWS_WHAT_ITS_PAGE_DOES) else None
        for index, old_id in enumerate(payloads)
    }
    assert stated() == expected
    with presentation.transaction() as tx:
        rows = tx.fetch_all("SELECT id, current_revision FROM presentation.v2_component")
        read = v2_component_reads.component_revisions(
            tx, [(row["id"], row["current_revision"]) for row in rows]
        )
    shares = [page.code_share for page in read.values() if page.code_share is not None]
    assert len(shares) >= len(_SHOWS_MORE)
    assert _LONG not in json.dumps(shares)
    # An edit to the page leaves the share's content out of it, so the code stays with the share.
    with presentation.transaction() as tx:
        tx.execute("UPDATE presentation.v2_component_map SET authority = 'v2'")
    assert stated() == expected
    # Its old id still finds the page.
    assert client.get("/v2/components/share006", follow_redirects=False).status_code == 308


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
def test_a_page_read_leaves_out_the_rows_of_its_share_and_decides_the_same(presentation):
    """The payload a read takes from the store decides as the whole one does, on each case of
    `share_slots.json` with a note on one card at a time, and holds no card's rows or note."""
    cases = json.loads(Path(share_slot_cases.__file__).with_name("share_slots.json").read_text())
    payloads = [*_SHOWS_WHAT_ITS_PAGE_DOES, *_SHOWS_MORE, [], "text", 3]
    payloads += [{"widgets": wrong, "notes": wrong, "textCards": wrong} for wrong in (None, 1, "c")]
    for case in cases:
        payload = case["payload"]
        payloads.append(payload)
        widgets = payload.get("widgets") if isinstance(payload, dict) else None
        ids = [
            w["id"] for w in widgets or () if isinstance(w, dict) and isinstance(w.get("id"), str)
        ]
        payloads += [{**payload, "notes": {card_id: _LONG}} for card_id in ids]
        if ids:
            rows = [{**w, "rows": [_LONG]} if isinstance(w, dict) else w for w in widgets]
            payloads.append({**payload, "widgets": rows, "messages": [_LONG]})
    with presentation.transaction() as tx:
        read = [
            tx.fetch_one(
                f"SELECT {v2_component_reads._SHOWN_PAYLOAD} AS part "
                "FROM (SELECT %s::jsonb AS payload) AS s",
                (json.dumps(payload),),
            )["part"]
            for payload in payloads
        ]
    decided = [[shows_more(kind, part) for kind in ("canvas", "card")] for part in read]
    assert decided == [
        [shows_more(kind, whole) for kind in ("canvas", "card")] for whole in payloads
    ]
    assert {True, False} <= {decision for pair in decided for decision in pair}
    assert _LONG not in json.dumps(read)


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
def test_v1_replace_is_reconciled_before_handoff_and_delete_is_fenced(presentation, store, copies):
    _card_revision(presentation, 1, _DERIVED)
    _share(presentation, "oldOneAb", mode="live")
    assert _map(presentation, store, copies).deferred == 0
    first = mapping.mapped_component_id(presentation, "oldOneAb")
    assert first
    codes = _share_codes(presentation)
    assert codes == {first: "oldOneAb"}
    client = _client(presentation)
    old = "/v2/components/oldOneAb"
    alias = client.get(old + "?revision=1&expand=items", follow_redirects=False)
    assert alias.status_code == 308, alias.text
    assert alias.headers["cache-control"] == "no-store"
    assert alias.headers["location"] == f"/v2/components/{first}?expand=items&revision=1"
    legacy = LiveShareStore(store=presentation)
    legacy.replace_share(
        share_id="oldOneAb",
        revision=1,
        cards=[ShareCard(component_id=_CARD, revision=1, frame=FrameRef(_DATASET, _DERIVED))],
        renderings={},
    )
    assert mapping.mapped_component_id(presentation, "oldOneAb") is None
    assert client.get(old, follow_redirects=False).status_code == 404
    page = f"/v2/components/{first}"
    # The old id leads to the share until the change is mapped, so the page does not state it.
    assert "share_code" not in client.get(page).json()
    assert _map(presentation, store, copies).deferred == 0
    assert mapping.mapped_component_id(presentation, "oldOneAb") == first
    assert _share_codes(presentation) == codes
    assert client.get(page).json()["share_code"] == "oldOneAb"
    assert (
        client.get(old + "?revision=1", follow_redirects=False).headers["location"]
        == f"/v2/components/{first}?revision=1"
    )
    assert client.get(old + "?revision=3", follow_redirects=False).status_code == 404
    with presentation.transaction() as tx:
        row = tx.fetch_one(
            "SELECT state_seq FROM presentation.v2_component WHERE id = %s", (first,)
        )
    owner = Owner(kind="user", subject="account")
    write_component(
        presentation=presentation,
        datasets=store,
        copies=copies,
        edit=Edit(
            actor_key="user:account",
            dedup_key="take-authority",
            component_id=first,
            base_seq=row["state_seq"],
            owner=owner,
            expected_owner=owner,
            editing_state={"kind": "page", "published": True},
        ),
    )
    # The old id is the page's code, so it finds the revision the edit made.
    edited = client.get(old + "?revision=3", follow_redirects=False)
    assert (edited.status_code, edited.headers["location"]) == (308, page + "?revision=3")
    assert client.get(page).json()["share_code"] == "oldOneAb"
    assert client.get(old + "?revision=4", follow_redirects=False).status_code == 404
    with pytest.raises(EditConflict, match=first):
        legacy.delete_share(share_id="oldOneAb")


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
def test_the_author_of_an_ownerless_share_deletes_it_after_a_curator_listed_it(
    presentation, store, copies
):
    _card_revision(presentation, 1, _DERIVED)
    _share(presentation, "anonShrA", owner=None, mode="live")
    assert _map(presentation, store, copies).deferred == 0
    page = mapping.mapped_component_id(presentation, "anonShrA")
    assert page
    with presentation.transaction() as tx:
        rows = tx.fetch_all("SELECT id, kind, state_seq FROM presentation.v2_component")
    for row in rows:
        write_component(
            presentation=presentation,
            datasets=store,
            copies=copies,
            edit=Edit(
                actor_key="user:curator",
                dedup_key=f"list-{row['id']}",
                component_id=row["id"],
                base_seq=row["state_seq"],
                editing_state={"kind": row["kind"], "published": True},
                listed=True,
            ),
        )

    LiveShareStore(store=presentation).delete_share(share_id="anonShrA")

    with presentation.transaction() as tx:
        left = tx.fetch_all(
            "SELECT m.old_id FROM presentation.v2_component c "
            "LEFT JOIN presentation.v2_component_map m ON m.comp_id = c.id "
            "WHERE c.withdrawn_at IS NULL"
        )
    assert len(rows) == 3
    # The card is a component of its own, not the share's.
    assert [row["old_id"] for row in left] == [_CARD]


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
@pytest.mark.parametrize("mode", ["snapshot", "live"])
def test_legacy_store_deletion_updates_the_map_and_releases_the_page(
    presentation, store, copies, mode
):
    _card_revision(presentation, 1, _DERIVED)
    _share(presentation, "oldOneAb", mode=mode)
    assert _map(presentation, store, copies).deferred == 0
    first = mapping.mapped_component_id(presentation, "oldOneAb")
    LiveShareStore(store=presentation).delete_share(share_id="oldOneAb")
    assert mapping.mapped_component_id(presentation, "oldOneAb") == first
    assert recover_component_writes(presentation=presentation, datasets=store).failed == 0
    with presentation.transaction() as tx:
        row = tx.fetch_one(
            "SELECT released_at FROM presentation.component_withdrawal WHERE component_id = %s",
            (first,),
        )
    assert row["released_at"] is not None
    assert ("component", first) not in _holders(store, _DERIVED)
    assert _preflight_legacy_reader(presentation) == [*_MAPPED, _WITHDRAWALS]


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
def test_live_slot_import_indexes_all_drawings_under_the_share_revision(
    presentation, store, copies
):
    _card_revision(presentation, 1, _DERIVED)
    _share(presentation, "oldOneAb", mode="live")
    _share(presentation, "oldOneAb", revision=2, mode="live")
    with presentation.transaction() as tx:
        for version, since in [(_OTHER, "2026-03-01"), (_DERIVED, "2026-03-03")]:
            tx.execute(
                "INSERT INTO presentation.served_frame (share_id, slot, component_id, "
                "component_revision, frame_spec_id, frame_content_version, first_served_at) "
                "VALUES ('oldOneAb', 1, %s, 1, %s, %s, %s)",
                (_CARD, _DATASET, version, since + "T00:00:00Z"),
            )
    assert _map(presentation, store, copies).deferred == 0
    slot = mapping.mapped_component_id(presentation, "oldOneAb:1")
    assert slot
    with presentation.transaction() as tx:
        row = tx.fetch_one("SELECT history FROM presentation.v2_component WHERE id = %s", (slot,))
        indexed = tx.fetch_all(
            "SELECT version_id FROM presentation.v2_component_version "
            "WHERE comp_id = %s AND revision = 2 AND role = 'drawn_on'",
            (slot,),
        )
    assert row["history"] == [
        {"version": _DERIVED, "revision": 2, "since": "2026-03-03T00:00:00+00:00"},
        {"version": _OTHER, "revision": 2, "since": "2026-03-01T00:00:00+00:00"},
    ]
    assert {entry["version_id"] for entry in indexed} == {_OTHER, _DERIVED}


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
def test_recovery_releases_legacy_holds_after_deletion_was_recorded(
    presentation, store, copies, monkeypatch
):
    _card_revision(presentation, 1, _DERIVED)
    _share(presentation, "oldOneAb", mode="live")
    _map(presentation, store, copies)
    page = mapping.mapped_component_id(presentation, "oldOneAb")
    slot = mapping.mapped_component_id(presentation, "oldOneAb:1")
    assert page is not None
    assert slot and ("component", slot) in _holders(store, _DERIVED)
    legacy_holder = slot_holder("oldOneAb", 1)
    keeping.keep(store, copies, version_id=_DERIVED, holder=legacy_holder)
    LiveShareStore(store=presentation).delete_share(share_id="oldOneAb")

    def interrupt(*args, **kwargs):
        raise RuntimeError("interrupted before slot cleanup")

    with monkeypatch.context() as patch:
        patch.setattr(withdraw, "release_share_slots", interrupt)
        assert recover_component_writes(presentation=presentation, datasets=store).failed == 1
    assert ("component", page) in _holders(store, _DERIVED)
    assert legacy_holder in _holders(store, _DERIVED)
    assert _client(presentation).get(f"/v2/components/{slot}").status_code == 410
    assert recover_component_writes(presentation=presentation, datasets=store).failed == 0
    assert ("component", slot) not in _holders(store, _DERIVED)
    assert legacy_holder not in _holders(store, _DERIVED)
    with presentation.transaction() as tx:
        assert (
            tx.fetch_one(
                "SELECT released_at FROM presentation.component_withdrawal WHERE component_id = %s",
                (slot,),
            )["released_at"]
            is not None
        )


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
def test_a_mapped_live_page_can_readd_its_own_slot(
    presentation, store, copies, tmp_path, monkeypatch
):
    _card_revision(presentation, 1, _DERIVED)
    _share(presentation, "oldOneAb", mode="live")
    assert _map(presentation, store, copies).deferred == 0
    page = mapping.mapped_component_id(presentation, "oldOneAb")
    slot = mapping.mapped_component_id(presentation, "oldOneAb:1")
    assert page and slot
    headers = install_signer(tmp_path, monkeypatch)(sub="account")
    headers["Content-Type"] = "application/merge-patch+json"
    client, _ = _writer_client(store, presentation, tmp_path)
    path = f"/v2/components/{page}"
    initial = client.get(path, headers=headers)
    assert initial.status_code == 200, initial.text
    removed = client.patch(
        path, json={"items": []}, headers={**headers, "If-Match": initial.headers["etag"]}
    )
    assert removed.status_code == 200, removed.text
    assert removed.json()["items"] == []
    restored = client.patch(
        path, json={"items": [slot]}, headers={**headers, "If-Match": removed.headers["etag"]}
    )
    assert restored.status_code == 200, restored.text
    assert restored.json()["items"] == [slot]


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
def test_stale_empty_slot_read_cannot_withdraw_a_refilled_drawing(
    presentation, store, copies, monkeypatch
):
    _card_revision(presentation, 1, _DERIVED)
    _share(presentation, "oldOneAb", mode="live")
    assert _map(presentation, store, copies).deferred == 0
    slot = mapping.mapped_component_id(presentation, "oldOneAb:1")
    assert slot
    _share(presentation, "oldOneAb", revision=2, card_revision=None)

    withdraw = mapping._Mapper.withdraw_empty_slot
    refilled = False

    def refill_then_withdraw(mapper, old_slot, *, revision):
        nonlocal refilled
        if revision == 2 and not refilled:
            refilled = True
            _share(presentation, "oldOneAb", revision=3)
            assert _map(presentation, store, copies).deferred == 0
            assert mapping.mapped_component_id(presentation, "oldOneAb:1") == slot
            assert ("component", slot) in _holders(store, _DERIVED)
        withdraw(mapper, old_slot, revision=revision)

    monkeypatch.setattr(mapping._Mapper, "withdraw_empty_slot", refill_then_withdraw)
    stale = _map(presentation, store, copies)
    assert refilled
    assert mapping.mapped_component_id(presentation, "oldOneAb:1") == slot
    assert ("component", slot) in _holders(store, _DERIVED)
    assert stale.deferred == 1
    assert _map(presentation, store, copies).deferred == 0


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
def test_a_refilled_v1_slot_keeps_the_new_component_and_leaves_the_old_one_withdrawn(
    presentation, store, copies
):
    _card_revision(presentation, 1, _DERIVED)
    _share(presentation, "oldOneAb", mode="live")
    assert _map(presentation, store, copies).deferred == 0
    old_slot = mapping.mapped_component_id(presentation, "oldOneAb:1")
    assert old_slot
    _share(presentation, "oldOneAb", revision=2, card_revision=None)
    assert _map(presentation, store, copies).deferred == 0
    assert mapping.mapped_component_id(presentation, "oldOneAb:1") is None
    assert ("component", old_slot) not in _holders(store, _DERIVED)
    assert _preflight_legacy_reader(presentation) == [*_MAPPED, _WITHDRAWALS]

    _share(presentation, "oldOneAb", revision=3)
    assert _map(presentation, store, copies).deferred == 0
    new_slot = mapping.mapped_component_id(presentation, "oldOneAb:1")
    assert new_slot and new_slot != old_slot
    assert ("component", new_slot) in _holders(store, _DERIVED)
    assert _preflight_legacy_reader(presentation) == [*_MAPPED, _WITHDRAWALS]


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
@pytest.mark.parametrize(
    ("version", "expired"),
    [(_OTHER, None), (_DERIVED, _INPUT), (_OTHER, _OTHER)],
    ids=["current", "input-expired", "expired"],
)
def test_a_new_v1_drawing_replaces_a_slot_withdrawn_for_takedown(
    presentation, store, copies, version, expired
):
    _card_revision(presentation, 1, _OTHER)
    _share(presentation, "oldOneAb", mode="live")
    assert _map(presentation, store, copies).deferred == 0
    old_slot = mapping.mapped_component_id(presentation, "oldOneAb:1")
    assert old_slot
    assert withdraw_component(
        presentation=presentation,
        datasets=store,
        component_id=old_slot,
        cause="takedown:cv_removed",
        by="operator",
    )
    if expired:
        _expire(store, expired)
    _share(presentation, "oldOneAb", revision=2, version=version)
    assert _map(presentation, store, copies).deferred == 0
    new_slot = mapping.mapped_component_id(presentation, "oldOneAb:1")
    assert new_slot and new_slot != old_slot
    assert writer_fixtures._component(presentation, new_slot)["drawn_on"] == version
    assert (("component", new_slot) in _holders(store, version)) == (version != expired)
    assert writer_fixtures._component(presentation, old_slot)["withdrawn_at"] is not None


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
def test_a_page_takes_no_revision_that_shows_a_withdrawn_version(presentation, store, copies):
    _card_revision(presentation, 1, _DERIVED)
    _share(presentation, "oldOneAb", mode="live")
    assert _map(presentation, store, copies).deferred == 0
    page = mapping.mapped_component_id(presentation, "oldOneAb")
    slot = mapping.mapped_component_id(presentation, "oldOneAb:1")
    assert page and slot
    with store.transaction() as tx:
        # The slot draws `_DERIVED`, whose input is the withdrawn version.
        insert_withdrawal(tx, version_id=_INPUT, withdrawn_by="operator", reason="takedown")
    # The saved card closes too, and a page can still show it closed.
    for closed in (slot, mapping.mapped_component_id(presentation, _CARD)):
        assert withdraw_component(
            presentation=presentation,
            datasets=store,
            component_id=closed,
            cause=f"takedown:{_INPUT}",
            by="operator",
        )

    _share(presentation, "oldOneAb", revision=2)
    [waiting] = _map(presentation, store, copies, after="cmp_z").outcomes
    assert (waiting.result, waiting.code) == ("deferred", "version_withdrawn")
    assert writer_fixtures._component(presentation, page)["current_revision"] == 1

    _share(presentation, "oldOneAb", revision=3, version=_OTHER)
    assert _map(presentation, store, copies).deferred == 0
    replaced = mapping.mapped_component_id(presentation, "oldOneAb:1")
    assert replaced and replaced != slot
    assert writer_fixtures._component(presentation, replaced)["drawn_on"] == _OTHER


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
def test_the_old_shares_check_passes_only_a_listing_held_here_in_full(
    presentation, monkeypatch, capsys, tmp_path
):
    from dfo_apis.maintenance import upkeep

    monkeypatch.setattr(upkeep, "presentation_shared_pool", lambda: presentation.connections)
    monkeypatch.setattr(upkeep, "close_presentation_pool", lambda: None)
    with presentation.transaction() as tx:
        tx.execute(
            "INSERT INTO presentation.share (id, kind, mode, created_at, deleted_at) VALUES "
            "('oldOneAb', 'search', 'live', '2026-09-01T10:00:00.000001Z', NULL), "
            "('goneOneA', 'canvas', 'live', '2026-09-02T10:00:00Z', now())"
        )
    copied = {
        "oldOneAb": "2026-09-01T10:00:00.000001Z",
        "goneOneA": "2026-09-02T10:00:00.000000Z",
    }

    def check(rows):
        text = json.dumps(rows).encode()
        (tmp_path / "old.json").write_bytes(text)
        code = upkeep.check_old_shares(str(tmp_path / "old.json"))
        lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
        assert lines[-1]["checked"] == (None if code else hashlib.sha256(text).hexdigest())
        named = {line["digest"]: line["result"] for line in lines[:-1]}
        return code, {key: lines[-1][key] for key in ("shares", "copied", "taken_down")}, named

    assert check(copied) == (0, {"shares": 2, "copied": 1, "taken_down": 1}, {})
    assert check(copied | {"neverWas": copied["oldOneAb"]}) == (
        1,
        {"shares": 3, "copied": 1, "taken_down": 1},
        {key_digest("share", "neverWas"): "missing"},
    )
    assert check(copied | {"oldOneAb": "2026-09-01T10:00:00.000002Z"}) == (
        1,
        {"shares": 2, "copied": 0, "taken_down": 1},
        {key_digest("share", "oldOneAb"): "different"},
    )
    (tmp_path / "torn.json").write_text('{"oldOneAb": "yesterday"}')
    with pytest.raises(JobRefusal) as refused:
        upkeep.check_old_shares(str(tmp_path / "torn.json"))
    assert "oldOneAb" not in str(refused.value)


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
def test_owner_export_advances_the_current_mapping_without_replacing_its_revision(
    presentation, store, copies
):
    _card_revision(presentation, 1, _DERIVED)
    _share(presentation, "oldOneAb", owner=None)
    assert _map(presentation, store, copies).deferred == 0
    page = mapping.mapped_component_id(presentation, "oldOneAb")
    assert mapping.reconcile_owners(presentation, {"oldOneAb": "account"}) == {"named": 1}
    assert mapping.reconcile_owners(presentation, {"oldOneAb": "account"}) == {"page_waits": 1}
    assert _map(presentation, store, copies).deferred == 0
    with presentation.transaction() as tx:
        assert tx.fetch_one(
            "SELECT owner, current_revision FROM presentation.v2_component WHERE id = %s", (page,)
        ) == {"owner": "account", "current_revision": 1}
    with presentation.transaction() as tx:
        tx.execute(
            "INSERT INTO presentation.component_subject (owner_kind, owner, state) "
            "VALUES ('user', 'closed', 'deleted')"
        )
    exported = {"oldOneAb": "closed", "neverWas": "account"}
    assert mapping.reconcile_owners(presentation, exported) == {"account_closed": 1, "absent": 1}
    assert mapping.reconcile_owners(presentation, {"oldOneAb": "account"}) == {"kept": 1}


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
@pytest.mark.parametrize(
    ("cause", "refusal"),
    [(f"takedown:{_DERIVED}", FrameUnavailable), ("admin:wrong title", DraftNotFound)],
    ids=["takedown", "operator"],
)
def test_withdrawing_a_mapped_card_closes_its_legacy_revision_reads(
    presentation, store, copies, cause, refusal
):
    """The version still stands, so the refusal is of the component's own withdrawal."""
    _card_revision(presentation, 1, _DERIVED)
    assert _map(presentation, store, copies).deferred == 0
    card = mapping.mapped_component_id(presentation, _CARD)
    assert card is not None
    legacy = LivePresentationStore(store=presentation, check=refusing_withdrawn(store))
    assert legacy.read_current(component_id=_CARD).revision == 1
    assert legacy.read_revision(component_id=_CARD, revision=1).revision == 1

    assert withdraw_component(
        presentation=presentation,
        datasets=store,
        component_id=card,
        cause=cause,
        by="operator",
    )

    with pytest.raises(refusal):
        legacy.read_current(component_id=_CARD)
    with pytest.raises(refusal):
        legacy.read_revision(component_id=_CARD, revision=1)
    with (
        pytest.raises(refusal),
        legacy.begin_write(component_id=_CARD, is_create=False, composition_id=None),
    ):
        pytest.fail("the withdrawn legacy card accepted a write")


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
@pytest.mark.parametrize("existing_inferred_owner", [False, True])
def test_the_share_owner_has_no_write_authority_over_its_legacy_card(
    presentation, store, copies, tmp_path, monkeypatch, existing_inferred_owner
):
    _card_revision(presentation, 1, _DERIVED)
    _share(presentation, "oldOneAb", mode="live")
    assert _map(presentation, store, copies).deferred == 0
    card = mapping.mapped_component_id(presentation, _CARD)
    page = mapping.mapped_component_id(presentation, "oldOneAb")
    slot = mapping.mapped_component_id(presentation, "oldOneAb:1")
    assert card and page and slot

    if existing_inferred_owner:
        with presentation.transaction() as tx:
            tx.execute(
                "UPDATE presentation.v2_component SET owner_kind = 'user', owner = 'account' "
                "WHERE id = %s",
                (card,),
            )
            tx.execute(
                "UPDATE presentation.v2_component_map SET legacy_owner = 'account' WHERE old_id = %s",
                (_CARD,),
            )
        assert mapping.mapped_component_id(presentation, _CARD) is None
        assert _map(presentation, store, copies).mapped == 1
        assert mapping.mapped_component_id(presentation, _CARD) == card

    headers = install_signer(tmp_path, monkeypatch)(sub="account")
    client, _ = _writer_client(store, presentation, tmp_path)
    refused = client.delete(f"/v2/components/{card}", headers=headers)
    assert refused.status_code == 404, refused.text
    assert refused.json()["code"] == "not_found"
    with presentation.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT id, owner FROM presentation.v2_component WHERE id = ANY(%s)",
            ([card, page, slot],),
        )
    assert {row["id"]: row["owner"] for row in rows} == {
        card: None,
        page: "account",
        slot: "account",
    }


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
def test_scheduled_mapping_continues_past_an_unexpected_error(
    presentation, store, copies, monkeypatch, caplog
):
    _share(presentation, "oldOneAb", card_revision=None, kind="canvas")
    _share(presentation, "oldTwoAb", card_revision=None, kind="canvas")
    original = mapping._Mapper.share

    def map_share(mapper, old_id):
        if old_id == "oldOneAb":
            raise RuntimeError("an invalid stored projection")
        return original(mapper, old_id)

    monkeypatch.setattr(mapping._Mapper, "share", map_share)
    result = mapping.map_scheduled_components(
        presentation=presentation,
        datasets=store,
        copies=copies,
        check=draws_alike,
        originals=_no_originals,
    )
    assert result == mapping.Mapped(1, 1, None)
    [failure] = [record for record in caplog.records if record.exc_info]
    assert (
        failure.getMessage()
        == f"component_mapping_failed kind=share digest={key_digest('share', 'oldOneAb')}"
    )
    assert str(failure.exc_info[1]) == "an invalid stored projection"
    assert mapping.mapped_component_id(presentation, "oldTwoAb") is not None


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
@pytest.mark.parametrize(
    ("error", "outage"),
    [
        (pg8000.exceptions.InterfaceError("network error"), True),
        (PoolTimeoutError("no connection came free"), True),
        (pg8000.exceptions.DatabaseError({"C": "57P01"}), True),
        (pg8000.exceptions.DatabaseError({"C": "57014"}), False),
        (pg8000.exceptions.DatabaseError({"C": "22P02"}), False),
        (pg8000.exceptions.InterfaceError("network error"), False),
        (pg8000.exceptions.DatabaseError({"C": "53200"}), False),
    ],
    ids=[
        "broken",
        "pool",
        "shutdown",
        "cancelled-statement",
        "invalid-data",
        "broken-once",
        "out-of-memory-on-one-id",
    ],
)
def test_a_store_outage_stops_the_scan_and_leaves_its_cursor(
    presentation, store, copies, monkeypatch, error, outage
):
    _share(presentation, "oldOneAb", card_revision=None, kind="canvas")
    _share(presentation, "oldTwoAb", card_revision=None, kind="canvas")
    original = mapping._Mapper.share
    visited = []

    def map_share(mapper, old_id):
        visited.append(old_id)
        if old_id == "oldOneAb":
            if outage:
                patched.setattr(store, "transaction", unreachable)
            raise error
        return original(mapper, old_id)

    def unreachable(**_: object):
        raise error

    def scan():
        return mapping.map_scheduled_components(
            presentation=presentation,
            datasets=store,
            copies=copies,
            check=draws_alike,
            originals=_no_originals,
        )

    with monkeypatch.context() as patched:
        patched.setattr(mapping._Mapper, "share", map_share)
        if not outage:
            assert scan() == mapping.Mapped(1, 1, None)
            return
        with pytest.raises(type(error)):
            scan()
    assert visited == ["oldOneAb"]
    assert scan() == mapping.Mapped(2, 0, None)


def _calculation(store, digit, *, form=None):
    """A v1 frame, `ops_` and `ocv_`, of one calculation on `_INPUT`. Each refresh of a v1 share
    makes such a pair. `form` is its normal form where the recipe has another."""
    frame = "ops_" + digit * 32, "ocv_" + digit * 32
    recipe = _recipe()
    form = form or _form(recipe)
    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.version_record (subject_id, subject_kind, content_version, "
            "schema_version, immutable_body, recorded_at) VALUES (%s, 'spec', %s, 1, '{}', now())",
            frame,
        )
        tx.execute(
            "INSERT INTO datasets.frame_recipe (subject_id, content_version, normal_form_hash, "
            "replay_key, recipe, recorded_at) VALUES (%s, %s, %s, %s, %s, now())",
            (*frame, form, digit, recipe),
        )
    return frame


def _recipe():
    return json.loads(json.dumps(_sibling(lambda _: None).body).replace(_LEGACY_CV, _INPUT))


def _form(recipe):
    return normal_form_hash(normal_form(recipe["tree"], recipe["roots"]))


def _prove(store, form=None):
    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.ops_proof (normal_form_hash, dataset_id, release, out_digest, "
            "input_versions) VALUES (%s, %s, 'rel-20261201-001', %s, '{}')",
            (form or _form(_recipe()), _DATASET, "out_" + "a" * 32),
        )


def _latest(store, version):
    with store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.v2_dataset SET latest_version = %s WHERE dataset_id = %s",
            (version, _DATASET),
        )


def _serve(presentation, share, frame, *, card_revision=1):
    """The check of v1's daily refresh, which moved the share's first slot to `frame`."""
    with presentation.transaction() as tx:
        tx.execute(
            "INSERT INTO presentation.share_slot_check (share_id, slot, component_id, "
            "component_revision, frame_spec_id, frame_content_version, freshness, checked_at) "
            "VALUES (%s, 1, %s, %s, %s, %s, 'current', now())",
            (share, _CARD, card_revision, *frame),
        )


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
def test_a_live_share_of_a_proven_calculation_follows_its_dataset(
    presentation, store, copies, tmp_path
):
    saved, served = _calculation(store, "1"), _calculation(store, "2")
    _card_revision(presentation, 1, saved[1], dataset=saved[0])
    _share(presentation, "liveOneA", mode="live", dataset=saved[0], version=saved[1])
    _share(presentation, "snapOneA", dataset=saved[0], version=saved[1])
    _serve(presentation, "liveOneA", served)
    checked = []

    def check(_record, *, frame, version, **_):
        checked.append((frame.spec_id, frame.content_version, version.version_id))
        return frozenset()

    def run(**options):
        values = {"columns": ["recipient"], "rows": [["country/KEN"]], "labels": {}}
        result = _map(
            presentation, store, copies, check=check, originals=lambda _: values, **options
        )
        return {o.old_id: (o.result, o.code) for o in result.outcomes}, result.awaited

    unmapped = ("deferred", "frame_unmapped")
    assert run() == (dict.fromkeys((_CARD, "liveOneA", "snapOneA"), unmapped), frozenset())
    _prove(store)
    unbuilt = {_CARD: unmapped, "liveOneA": ("deferred", "calculation_unbuilt")}
    assert run() == (unbuilt | {"snapOneA": unmapped}, {_DATASET})
    assert _states(presentation) == checked == []

    _latest(store, _OTHER)
    mapped = {_CARD: unmapped, "liveOneA": ("mapped", None), "snapOneA": unmapped}
    assert run(dry_run=True)[0] == mapped
    assert run()[0] == mapped
    # Only what the share shows now is compared, with the version it is drawn on from now on.
    assert checked == [(*served, _OTHER)] * 2
    slot, card = _bars(presentation)
    assert slot["editing_state"]["source"] == {"dataset": _DATASET}
    assert slot["editing_state"]["select"] == {"intent": {}}
    assert slot["drawn_on"] == _OTHER
    assert slot["editing_state"][ORIGINAL_VALUES]["rows"] == [["country/KEN"]]
    assert ORIGINAL_VALUES not in card["editing_state"]
    assert not {"source", "select"} & card["editing_state"].keys() and card["drawn_on"] is None
    page = mapping.mapped_component_id(presentation, "liveOneA")
    assert run()[0].get("liveOneA") is None
    assert mapping.mapped_component_id(presentation, "liveOneA") == page
    assert mapping.mapped_component_id(presentation, "snapOneA") is None
    with presentation.transaction() as tx:
        selected, record = saved_card_record(tx, _CARD, 1)
    assert _same_frame(store, selected, record.stored_intent["frame_ref"])

    # The share as it was saved keeps v1's figures.
    _put(presentation, "liveOneA", 2, [])
    assert run()[0]["liveOneA"] == ("mapped", None)
    _, rig = _writer_client(store, presentation, tmp_path)
    client = TestClient(
        build_v2_app(
            [RouteGroup.COMPONENTS],
            datasets=rig.runtime,
            component_store=presentation,
            legacy_frames=SavedFrames(),
        )
    )
    first = client.get(f"/v2/components/{page}?revision=1&expand=items")
    assert first.status_code == 200, first.text
    (item,) = first.json()["items"]
    assert saved_frame_read(item["payload"]["rows"]) == (1.0, saved[1])

    # The card has no version on `/v2`, and a takedown of its input finds and closes it.
    with store.transaction() as tx:
        insert_withdrawal(tx, version_id=_INPUT, withdrawn_by="test", reason="test")
    assert not _same_frame(store, selected, record.stored_intent["frame_ref"])
    with pytest.raises(ProblemError) as refused:
        saved_drawing(store=presentation, component_id=selected.id, revision=1, runtime=rig.runtime)
    assert refused.value.code == "component_withdrawn"
    found = find_drawings(presentation, {saved}, datasets={saved[0]})
    assert found.components == {saved: {_CARD}}


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
@pytest.mark.parametrize("kind", ["bar_chart", "source_card"])
def test_a_moved_calculation_stays_moved_when_v1_and_the_dataset_part(
    presentation, store, copies, kind
):
    saved = _calculation(store, "1")
    _prove(store)
    _latest(store, _OTHER)
    _card_revision(presentation, 1, saved[1], dataset=saved[0], kind=kind)
    _share(presentation, "liveOneA", mode="live", dataset=saved[0], version=saved[1])
    values = {"columns": [], "rows": [], "labels": {}}
    _map(presentation, store, copies, originals=lambda _: values)
    page = mapping.mapped_component_id(presentation, "liveOneA")
    _latest(store, _DERIVED)
    with presentation.transaction() as tx:
        tx.execute("UPDATE presentation.share SET owner = 'another' WHERE id = 'liveOneA'")
    _share(presentation, "liveOneA", revision=2, mode="live", dataset=saved[0], version=saved[1])

    def differs(*_, **__):
        raise mapping.MappingDeferred("values_differ", "a value differs")

    result = _map(presentation, store, copies, check=differs, after="cmp_z")
    assert [(o.old_id, o.result) for o in result.outcomes] == [("liveOneA", "mapped")]
    assert result.awaited == frozenset()
    assert mapping.mapped_component_id(presentation, "liveOneA") == page
    slot = _bars(presentation)[0]
    assert slot["drawn_on"] == _OTHER
    # V1's frame can be gone by then.
    assert slot["editing_state"][ORIGINAL_VALUES] == values


@contextmanager
def _stopping_at_the_page(monkeypatch):
    """Runs that stop once they have stored the slots of a share's head and before they store its
    page."""
    commit = mapping._Mapper.commit

    def stop(mapper, source, **values):
        if source.kind == "share" and values["revision"] == source.head:
            raise RuntimeError("the run stopped before the page")
        commit(mapper, source, **values)

    with monkeypatch.context() as patched:
        patched.setattr(mapping._Mapper, "commit", stop)
        yield


@contextmanager
def _stopping_inside_the_write(monkeypatch, kind):
    """Runs that stop once they have opened the write of a share's page or slot (`kind`), which
    stays pending."""
    commit_batch = write_module._commit_batch

    def stop(presentation, batch_id, *args):
        with presentation.transaction() as tx:
            row = tx.fetch_one(
                "SELECT request->'legacy'->>'kind' AS kind FROM presentation.component_write "
                "WHERE batch_id = %s",
                (batch_id,),
            )
        if row["kind"] == kind:
            raise RuntimeError(f"the run stopped inside the write of the {kind}")
        return commit_batch(presentation, batch_id, *args)

    with monkeypatch.context() as patched:
        patched.setattr(write_module, "_commit_batch", stop)
        yield


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
@pytest.mark.parametrize("calculated", [True, False], ids=["calculation", "dataset"])
def test_a_slot_that_an_interrupted_move_left_is_compared_again(
    presentation, store, copies, monkeypatch, calculated
):
    if calculated:
        saved, served = _calculation(store, "1"), _calculation(store, "2")
        _prove(store)
        _latest(store, _OTHER)
    else:
        saved, served = (_DATASET, _OTHER), (_DATASET, _DERIVED)
    _card_revision(presentation, 1, saved[1], dataset=saved[0])
    _share(presentation, "liveOneA", mode="live", dataset=saved[0], version=saved[1])

    def run(**options):
        found = _map(presentation, store, copies, after="cmp_z", **options).outcomes
        return [(outcome.result, outcome.code) for outcome in found]

    def slot():
        with presentation.transaction() as tx:
            return tx.fetch_one(
                "SELECT c.drawn_on, c.current_revision FROM presentation.v2_component_map m "
                "JOIN presentation.v2_component c ON c.id = m.comp_id WHERE m.kind = 'slot'"
            )

    with _stopping_at_the_page(monkeypatch):
        assert run() == run() == [("deferred", "failed")]
    assert slot() == {"drawn_on": _OTHER, "current_revision": 1}
    assert mapping.mapped_component_id(presentation, "liveOneA") is None

    _serve(presentation, "liveOneA", served)

    def differs(_record, *, frame, **_):
        if (frame.spec_id, frame.content_version) == served:
            raise mapping.MappingDeferred("values_differ", "a value differs")
        return frozenset()

    assert run(check=differs) == [("deferred", "values_differ")]
    assert mapping.mapped_component_id(presentation, "liveOneA") is None

    if calculated:
        _latest(store, _DERIVED)
    assert run() == [("mapped", None)]
    assert mapping.mapped_component_id(presentation, "liveOneA") is not None
    assert slot() == {"drawn_on": _DERIVED, "current_revision": 1}

    # So is a slot of the moved page that a stopped run gave another card, and one that got its
    # card back from a second stopped run.
    _card_revision(presentation, 2, served[1], dataset=served[0])

    def give(card_revision, *, revision):
        _share(
            presentation,
            "liveOneA",
            revision=revision,
            card_revision=card_revision,
            mode="live",
            dataset=served[0],
            version=served[1],
        )
        with _stopping_at_the_page(monkeypatch):
            assert run() == [("deferred", "failed")]
        assert slot() == {"drawn_on": _DERIVED, "current_revision": revision}

    give(2, revision=2)
    assert run(check=differs) == [("deferred", "values_differ")]
    assert run() == [("mapped", None)]
    give(1, revision=3)
    give(2, revision=4)
    assert run(check=differs) == [("deferred", "values_differ")]
    assert run() == [("mapped", None)]


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
@pytest.mark.parametrize("moved", [False, True], ids=["first-move", "moved-page"])
@pytest.mark.parametrize("calculated", [True, False], ids=["calculation", "dataset"])
@pytest.mark.parametrize("opened", [False, True], ids=["before-the-page", "inside-the-page"])
def test_a_slot_withdrawn_after_an_interrupted_move_is_replaced_on_its_page(
    presentation, store, copies, monkeypatch, opened, calculated, moved
):
    if calculated:
        saved, served = _calculation(store, "1"), _calculation(store, "2")
        _prove(store)
        _latest(store, _OTHER)
    else:
        saved, served = (_DATASET, _OTHER), (_DATASET, _DERIVED)
    _card_revision(presentation, 1, saved[1], dataset=saved[0])
    shared = {"mode": "live", "dataset": saved[0], "version": saved[1]}
    _share(presentation, "liveOneA", **shared)
    if moved:
        assert _map(presentation, store, copies, after="cmp_z").deferred == 0
        _share(presentation, "liveOneA", revision=2, **shared)
    with (
        _stopping_inside_the_write(monkeypatch, "share")
        if opened
        else _stopping_at_the_page(monkeypatch)
    ):
        assert _map(presentation, store, copies, after="cmp_z").deferred == 1
    stopped = mapping.mapped_component_id(presentation, "liveOneA:1")
    assert stopped
    with store.transaction() as tx:
        insert_withdrawal(tx, version_id=_OTHER, withdrawn_by="operator", reason="takedown")
    assert withdraw_component(
        presentation=presentation,
        datasets=store,
        component_id=stopped,
        cause=f"takedown:{_OTHER}",
        by="operator",
    )
    if not calculated:
        _latest(store, _DERIVED)
    # Until v1 refreshes the card, a page stored now would keep the withdrawn slot.
    [waiting] = _map(presentation, store, copies, after="cmp_z").outcomes
    code = "calculation_unbuilt" if calculated else "version_withdrawn"
    assert (waiting.result, waiting.code) == ("deferred", code)
    _serve(presentation, "liveOneA", served)
    if calculated:
        _latest(store, _DERIVED)

    assert _map(presentation, store, copies, after="cmp_z").deferred == 0
    slot = mapping.mapped_component_id(presentation, "liveOneA:1")
    assert slot and slot != stopped
    assert writer_fixtures._component(presentation, slot)["drawn_on"] == _DERIVED
    assert _page_items(presentation, "liveOneA") == [slot]


def _page_items(presentation, share):
    page = mapping.mapped_component_id(presentation, share)
    with presentation.transaction() as tx:
        return tx.fetch_one(
            "SELECT r.editing_state->'items' AS items FROM presentation.v2_component c "
            "JOIN presentation.v2_component_revision r "
            "ON r.component_id = c.id AND r.revision = c.current_revision WHERE c.id = %s",
            (page,),
        )["items"]


def _take_down(store, version, *, blocked):
    with store.transaction() as tx:
        insert_withdrawal(tx, version_id=version, withdrawn_by="operator", reason="takedown")
        if blocked:
            dataset_blocks.set_blocks(
                tx, [(_DATASET, version)], set_by="operator", names={_DATASET: []}
            )


def _outcome(presentation, store, copies, **options):
    """What a run does with the one share that is due."""
    [outcome] = _map(presentation, store, copies, after="cmp_z", **options).outcomes
    return outcome.result, outcome.code


def _slot_component(presentation):
    """The slot's component, whether or not the share's head is past it."""
    with presentation.transaction() as tx:
        return mapping._current(tx, "liveOneA:1")["id"]


def _slot(presentation):
    slot = mapping.mapped_component_id(presentation, "liveOneA:1")
    assert slot
    return slot


def _pass(presentation, store, copies, slot, version):
    """Move the slot to `version` as the component pass does."""
    owner = Owner(kind="user", subject="account")
    write_component(
        presentation=presentation,
        datasets=store,
        copies=copies,
        edit=Edit(
            actor_key="system:component-pass",
            dedup_key="switch",
            component_id=slot,
            base_seq=writer_fixtures._component(presentation, slot)["state_seq"],
            operation="switch",
            owner=owner,
            expected_owner=owner,
            source_dataset=_DATASET,
            drawn_on=version,
        ),
    )


def _page_revision(presentation):
    """The share revision that the page of the live share has, or `None` without a page."""
    with presentation.transaction() as tx:
        page = mapping._current(tx, "liveOneA")
    return page and page["legacy_revision"]


def _subscriptions(store):
    """The version that each component follows its dataset from (`component_live`)."""
    with store.transaction() as tx:
        rows = tx.fetch_all(
            "SELECT component_id, drawn_on FROM datasets.component_live_subscription"
        )
    return {row["component_id"]: row["drawn_on"] for row in rows}


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
@pytest.mark.parametrize(
    ("before", "saved_again"),
    [
        ("first-move", 0),
        ("slot-closed", 0),
        ("slot-closed", 1),
        ("slot-open", 0),
        ("slot-open", 1),
        ("page-closed", 1),
        ("page-closed", 2),
        ("page-open", 1),
        ("page-emptied", 1),
        ("page-behind-open", 0),
    ],
)
def test_a_share_waits_with_a_withdrawn_card_until_v1_refreshes_it(
    presentation, store, copies, monkeypatch, before, saved_again
):
    """V1 shows the card on the version taken down. The share did not move `before`, or its move
    stopped at the page with the slot open, which the takedown closed or left open, or the share
    has a page, whose slot can be empty since, or ahead of it. Its owner then saved it again
    `saved_again` times."""
    _card_revision(presentation, 1, _OTHER)
    _share(presentation, "liveOneA", mode="live", version=_OTHER)

    if before.startswith("slot"):
        with _stopping_at_the_page(monkeypatch):
            assert _map(presentation, store, copies, after="cmp_z").deferred == 1
        first = _slot(presentation)
    if before.startswith("page"):
        assert _map(presentation, store, copies, after="cmp_z").deferred == 0
        first = _slot(presentation)
    if before == "page-emptied":
        _share(presentation, "liveOneA", revision=2, card_revision=None)
        assert _map(presentation, store, copies, after="cmp_z").deferred == 0
    if before == "page-behind-open":
        _share(presentation, "liveOneA", revision=2, version=_OTHER)
        with _stopping_at_the_page(monkeypatch):
            assert _map(presentation, store, copies, after="cmp_z").deferred == 1
    _take_down(store, _OTHER, blocked=True)
    if before.endswith("closed"):
        assert withdraw_component(
            presentation=presentation,
            datasets=store,
            component_id=first,
            cause=f"takedown:{_OTHER}",
            by="operator",
        )
    head = 2 if before == "page-emptied" else 1
    for revision in range(head + 1, head + 1 + saved_again):
        _share(presentation, "liveOneA", revision=revision, version=_OTHER)
    page = _page_revision(presentation)

    waits = ("deferred", "version_withdrawn")
    assert _outcome(presentation, store, copies, dry_run=True) == waits
    assert [_outcome(presentation, store, copies) for _ in range(2)] == [waits] * 2
    assert _page_revision(presentation) == page
    if before.endswith("open"):
        assert writer_fixtures._component(presentation, first)["withdrawn_at"] is None
    _serve(presentation, "liveOneA", (_DATASET, _DERIVED))
    assert _map(presentation, store, copies, after="cmp_z").deferred == 0
    [slot] = _page_items(presentation, "liveOneA")
    component = writer_fixtures._component(presentation, slot)
    assert (component["drawn_on"], component["withdrawn_at"]) == (_DERIVED, None)
    assert _subscriptions(store) == {slot: _DERIVED}


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
def test_a_closed_slot_that_its_owner_edited_on_v2_does_not_hold_the_page(
    presentation, store, copies, monkeypatch
):
    """No v1 drawing replaces the slot, so a page that waited for one would wait for good."""
    _card_revision(presentation, 1, _OTHER)
    _share(presentation, "liveOneA", mode="live", version=_OTHER)
    with _stopping_at_the_page(monkeypatch):
        assert _map(presentation, store, copies, after="cmp_z").deferred == 1
    slot = _slot(presentation)
    with presentation.transaction() as tx:
        tx.execute(
            "UPDATE presentation.v2_component_map SET authority = 'v2' WHERE comp_id = %s", (slot,)
        )
    _take_down(store, _OTHER, blocked=False)
    assert withdraw_component(
        presentation=presentation,
        datasets=store,
        component_id=slot,
        cause=f"takedown:{_OTHER}",
        by="operator",
    )
    assert _outcome(presentation, store, copies) == ("mapped", "frame_gone")
    assert _page_items(presentation, "liveOneA") == [slot]


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
@pytest.mark.parametrize("overlapped", [False, True])
@pytest.mark.parametrize("moved", [False, True], ids=["first-move", "moved-page"])
def test_a_takedown_between_a_slot_and_its_page_keeps_the_closed_slot_off_the_page(
    presentation, store, copies, monkeypatch, moved, overlapped
):
    """Where the run is `overlapped`, another one gives the slot a new component before the page
    is stored."""
    _card_revision(presentation, 1, _OTHER)
    _share(presentation, "liveOneA", mode="live", version=_OTHER)
    if moved:
        assert _map(presentation, store, copies, after="cmp_z").deferred == 0
        _share(presentation, "liveOneA", revision=2, version=_OTHER)
    commit = mapping._Mapper.commit

    def take_down_first(mapper, source, **values):
        if source.kind == "share":
            closed = _slot(presentation)
            withdraw_component(
                presentation=presentation,
                datasets=store,
                component_id=closed,
                cause=f"takedown:{_OTHER}",
                by="operator",
            )
            if overlapped:
                _serve(presentation, "liveOneA", (_DATASET, _DERIVED))
                with _stopping_at_the_page(monkeypatch):
                    assert _outcome(presentation, store, copies) == ("deferred", "failed")
                assert _slot(presentation) != closed
        commit(mapper, source, **values)

    with monkeypatch.context() as patched:
        patched.setattr(mapping._Mapper, "commit", take_down_first)
        outcome = _outcome(presentation, store, copies)
    assert outcome == ("deferred", "version_withdrawn")
    with presentation.transaction() as tx:
        pages = tx.fetch_all(
            "SELECT legacy_revision FROM presentation.v2_component_map WHERE kind = 'share'"
        )
    assert pages == ([{"legacy_revision": 1}] if moved else [])


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
@pytest.mark.parametrize(
    ("held", "drawing", "taken"),
    [(_DERIVED, _OTHER, _OTHER), (_OTHER, _DERIVED, _INPUT)],
    ids=["version", "input"],
)
def test_a_takedown_once_a_drawing_is_chosen_leaves_the_slot_on_the_card_it_held(
    presentation, store, copies, monkeypatch, held, drawing, taken
):
    _card_revision(presentation, 1, held)
    _share(presentation, "liveOneA", mode="live", version=held)
    assert _map(presentation, store, copies, after="cmp_z").deferred == 0
    _card_revision(presentation, 2, drawing)
    _share(presentation, "liveOneA", revision=2, card_revision=2, version=drawing)
    slot_drawing = mapping._Mapper.slot_drawing
    drawn = []

    def then_take_down(*args):
        drawn.append(slot_drawing(*args))
        # The first drawing is the check before any slot is stored.
        if len(drawn) == 2:
            _take_down(store, taken, blocked=False)
        return drawn[-1]

    with monkeypatch.context() as patched:
        patched.setattr(mapping._Mapper, "slot_drawing", then_take_down)
        assert _outcome(presentation, store, copies) == ("deferred", "version_withdrawn")
    with presentation.transaction() as tx:
        assert mapping._current(tx, "liveOneA")["legacy_revision"] == 1
    slot = _bars(presentation)[0]
    assert (slot["editing_state"]["legacy_revision"], slot["drawn_on"]) == (1, held)
    # The slot still draws a sound version, which the next run draws the new card on.
    assert _outcome(presentation, store, copies) == ("mapped", None)
    slot = _bars(presentation)[0]
    assert (slot["editing_state"]["legacy_revision"], slot["drawn_on"]) == (2, held)


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
@pytest.mark.parametrize("stopped", [False, True])
def test_a_share_waits_with_a_withdrawn_calculation(
    presentation, store, copies, monkeypatch, stopped
):
    """The dataset of the calculation still has a sound version where no slot was stored. Where a
    stopped run stored one, the version that it draws is withdrawn too."""
    saved = _calculation(store, "1")
    _prove(store)
    _latest(store, _OTHER)
    _card_revision(presentation, 1, saved[1], dataset=saved[0])
    _share(presentation, "liveOneA", mode="live", dataset=saved[0], version=saved[1])
    if stopped:
        with _stopping_at_the_page(monkeypatch):
            assert _map(presentation, store, copies, after="cmp_z").deferred == 1
    for version in (_INPUT, _OTHER) if stopped else (_INPUT,):
        _take_down(store, version, blocked=stopped)
    waits = ("deferred", "version_withdrawn")
    assert _outcome(presentation, store, copies, dry_run=True) == waits
    assert _outcome(presentation, store, copies) == waits
    assert mapping.mapped_component_id(presentation, "liveOneA") is None


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
@pytest.mark.parametrize(
    ("card_revision", "passed"),
    [(1, False), (2, False), (1, True)],
    ids=["same-card", "saved-again", "moved-by-the-pass"],
)
@pytest.mark.parametrize("on_page", [False, True])
def test_a_slot_on_a_sound_version_stays_when_its_calculation_is_withdrawn(
    presentation, store, copies, monkeypatch, on_page, card_revision, passed
):
    saved = _calculation(store, "1")
    _prove(store)
    _latest(store, _DERIVED if passed else _OTHER)
    _card_revision(presentation, 1, saved[1], dataset=saved[0])
    shared = {"mode": "live", "dataset": saved[0], "version": saved[1]}
    _share(presentation, "liveOneA", **shared)
    with nullcontext() if on_page else _stopping_at_the_page(monkeypatch):
        assert _map(presentation, store, copies, after="cmp_z").deferred == (not on_page)
    slot = _slot(presentation)
    if passed:
        _latest(store, _OTHER)
        _pass(presentation, store, copies, slot, _OTHER)
    _take_down(store, _INPUT, blocked=False)
    if card_revision == 2:
        _card_revision(presentation, 2, saved[1], dataset=saved[0])
    _share(presentation, "liveOneA", revision=2, card_revision=card_revision, **shared)

    def states_differently(*_, **__):
        return frozenset({"warnings_differ"})

    [outcome] = _map(presentation, store, copies, after="cmp_z", check=states_differently).outcomes
    assert (outcome.result, outcome.code) == ("mapped", None)
    # A card is compared that the slot has not shown, or that no run compared on this version
    # before the page was stored.
    compared = card_revision == 2 or (passed and not on_page)
    assert outcome.stated == (("warnings_differ",) if compared else ())
    assert _page_items(presentation, "liveOneA") == [slot]
    component = writer_fixtures._component(presentation, slot)
    assert (component["drawn_on"], component["withdrawn_at"]) == (_OTHER, None)
    assert _subscriptions(store) == {slot: _OTHER}


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
@pytest.mark.parametrize("on_page", [False, True])
def test_a_slot_that_a_takedown_left_to_the_component_pass_waits_for_it_and_stays_where_it_moves(
    presentation, store, copies, monkeypatch, on_page
):
    _card_revision(presentation, 1, _OTHER)
    _share(presentation, "liveOneA", mode="live", version=_OTHER)
    with nullcontext() if on_page else _stopping_at_the_page(monkeypatch):
        assert _map(presentation, store, copies, after="cmp_z").deferred == (not on_page)
    slot = _slot(presentation)
    _latest(store, _DERIVED)
    _take_down(store, _OTHER, blocked=True)
    _share(presentation, "liveOneA", revision=2, version=_OTHER)

    def differs(_record, *, frame, version, **_):
        assert (frame.content_version, version.version_id) == (_DERIVED, _DERIVED)
        raise mapping.MappingDeferred("values_differ", "the drawings differ")

    waits = ("deferred", "version_withdrawn")
    assert _outcome(presentation, store, copies, dry_run=True) == waits
    assert _outcome(presentation, store, copies) == waits
    current = writer_fixtures._component(presentation, slot)
    assert current["withdrawn_at"] is None
    assert _subscriptions(store) == {slot: _OTHER}

    # The pass moves the slot, and v1 cannot refresh its own card while the dataset is blocked.
    _pass(presentation, store, copies, slot, _DERIVED)
    assert _subscriptions(store) == {slot: _DERIVED}
    differ = ("deferred", "values_differ")
    assert _outcome(presentation, store, copies, dry_run=True, check=differs) == differ
    mapped = ("mapped", None)
    assert _outcome(presentation, store, copies, dry_run=True) == mapped
    assert _outcome(presentation, store, copies) == mapped
    component = writer_fixtures._component(presentation, slot)
    assert (component["drawn_on"], component["withdrawn_at"]) == (_DERIVED, None)
    assert _page_items(presentation, "liveOneA") == [slot]
    assert _subscriptions(store) == {slot: _DERIVED}


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
def test_a_withdrawn_slot_is_replaced_only_until_its_page_is_stored(
    presentation, store, copies, monkeypatch
):
    """The slot had moved to a version that a takedown withdrew, so its replacement draws the
    version that the slot was made on."""
    _card_revision(presentation, 1, _DERIVED)
    _share(presentation, "liveOneA", mode="live", owner=None)
    with _stopping_at_the_page(monkeypatch):
        assert _map(presentation, store, copies, after="cmp_z").deferred == 1

    def withdraw_slot():
        slot = mapping.mapped_component_id(presentation, "liveOneA:1")
        assert slot
        assert withdraw_component(
            presentation=presentation,
            datasets=store,
            component_id=slot,
            cause=f"takedown:{_OTHER}",
            by="operator",
        )
        return slot

    stopped = withdraw_slot()
    assert _map(presentation, store, copies, after="cmp_z").deferred == 0
    replacement = withdraw_slot()
    assert replacement != stopped
    assert writer_fixtures._component(presentation, replacement)["drawn_on"] == _DERIVED

    # The page shows the replacement, so a later run on the same revision leaves it closed.
    assert mapping.reconcile_owners(presentation, {"liveOneA": "account"}) == {"named": 1}
    assert _map(presentation, store, copies, after="cmp_z").deferred == 0
    with presentation.transaction() as tx:
        assert tx.fetch_one(
            "SELECT comp_id FROM presentation.v2_component_map WHERE old_id = 'liveOneA:1'"
        ) == {"comp_id": replacement}


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
def test_a_pending_slot_write_of_a_stopped_run_is_not_stored_for_a_later_drawing(
    presentation, store, copies, monkeypatch
):
    _card_revision(presentation, 1, _OTHER)
    _share(presentation, "liveOneA", mode="live", version=_OTHER)
    with _stopping_inside_the_write(monkeypatch, "slot"):
        assert _map(presentation, store, copies, after="cmp_z").deferred == 1
    with presentation.transaction() as tx:
        left = tx.fetch_all(
            "SELECT request->'legacy'->>'kind' AS kind FROM presentation.component_write "
            "WHERE state = 'pending'"
        )
    assert left == [{"kind": "slot"}]
    _serve(presentation, "liveOneA", (_DATASET, _DERIVED))
    assert _map(presentation, store, copies, after="cmp_z").deferred == 0
    with presentation.transaction() as tx:
        row = tx.fetch_one(
            "SELECT c.drawn_on FROM presentation.v2_component_map m "
            "JOIN presentation.v2_component c ON c.id = m.comp_id WHERE m.kind = 'slot'"
        )
    assert row == {"drawn_on": _DERIVED}


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
@pytest.mark.parametrize("moved_on", [True, False])
def test_settling_a_stopped_slot_write_closes_the_slot_only_while_it_draws_that_version(
    presentation, store, copies, monkeypatch, moved_on
):
    _card_revision(presentation, 1, _OTHER)
    _share(presentation, "liveOneA", mode="live", version=_OTHER)

    close_batch = write_module._close_batch

    def stop(presentation, datasets, intents, **options):
        if intents[0].edit.legacy.kind == "slot":
            raise RuntimeError("the run stopped before the slot's write was settled")
        return close_batch(presentation, datasets, intents, **options)

    with monkeypatch.context() as patched:
        patched.setattr(write_module, "_close_batch", stop)
        assert _map(presentation, store, copies, after="cmp_z").deferred == 1
    slot = _slot(presentation)
    _take_down(store, _OTHER, blocked=False)
    if moved_on:
        _serve(presentation, "liveOneA", (_DATASET, _DERIVED))
        assert _outcome(presentation, store, copies) == ("mapped", None)
        assert _page_items(presentation, "liveOneA") == [slot]

    recovered = recover_component_writes(presentation=presentation, datasets=store)
    assert (recovered.settled, recovered.failed) == (1, 0)
    component = writer_fixtures._component(presentation, slot)
    assert component["drawn_on"] == (_DERIVED if moved_on else _OTHER)
    assert (component["withdrawn_at"] is None) == moved_on
    assert _subscriptions(store) == ({slot: _DERIVED} if moved_on else {})


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
def test_an_ownerless_live_share_keeps_the_version_its_calculation_is_drawn_on(
    presentation, store, copies
):
    saved = _calculation(store, "1")
    _prove(store)
    _latest(store, _OTHER)
    with store.transaction() as tx:
        assert get_version(tx, _OTHER).kept_at is None
    _card_revision(presentation, 1, saved[1], dataset=saved[0])
    _share(presentation, "liveOneA", mode="live", owner=None, dataset=saved[0], version=saved[1])
    _map(presentation, store, copies)
    slot = mapping.mapped_component_id(presentation, "liveOneA:1")
    assert ("component", slot) in _holders(store, _OTHER)
    with store.transaction() as tx:
        assert get_version(tx, _OTHER).kept_at is not None


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
@pytest.mark.parametrize("mode", [None, "snapshot", "live"])
def test_a_mapped_card_holds_a_version_that_nothing_kept_before(presentation, store, copies, mode):
    with store.transaction() as tx:
        assert get_version(tx, _OTHER).kept_at is None
    _card_revision(presentation, 1, _OTHER)
    if mode:
        _share(presentation, "shareOne", mode=mode, owner=None, version=_OTHER)
    assert _map(presentation, store, copies).deferred == 0
    with presentation.transaction() as tx:
        mapped = tx.fetch_all("SELECT comp_id FROM presentation.v2_component_map")
    holders = set(_holders(store, _OTHER))
    assert {("component", row["comp_id"]) for row in mapped} <= holders


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
def test_every_revision_of_a_card_that_moved_on_an_earlier_one_stays_readable(
    presentation, store, copies, tmp_path, monkeypatch
):
    monkeypatch.setattr(sys.modules[__name__], "_CARD", "cmp_" + "0" * 26)
    saved, later = _calculation(store, "1"), _calculation(store, "2")
    _prove(store)
    _latest(store, _OTHER)
    _card_revision(presentation, 1, saved[1], dataset=saved[0])
    _card_revision(presentation, 2, later[1], dataset=later[0])
    _share(presentation, "liveOneA", mode="live", dataset=saved[0], version=saved[1])
    _map(presentation, store, copies)
    assert mapping.mapped_component_id(presentation, _CARD) is None
    assert mapping.mapped_component_id(presentation, "liveOneA") is not None

    def read(revision):
        with presentation.transaction() as tx:
            return saved_card_record(tx, _CARD, revision)[1].revision

    assert [read(1), read(2)] == [1, 2]
    for unknown in (3, None):
        with pytest.raises(ProblemError) as refused:
            read(unknown)
        assert refused.value.code == "not_found"

    # A takedown of an input closes the revisions made on it.
    _, rig = _writer_client(store, presentation, tmp_path)
    with store.transaction() as tx:
        insert_withdrawal(tx, version_id=_INPUT, withdrawn_by="test", reason="test")
    for revision in (1, 2):
        with pytest.raises(ProblemError) as refused:
            saved_drawing(
                store=presentation, component_id=_CARD, revision=revision, runtime=rig.runtime
            )
        assert refused.value.code == "component_withdrawn"

    with presentation.transaction() as tx:
        (behind,) = tx.fetch_all(
            "SELECT comp_id FROM presentation.v2_component_map WHERE old_id = %s", (_CARD,)
        )
    withdraw_component(
        presentation=presentation,
        datasets=store,
        component_id=behind["comp_id"],
        cause="admin:wrong title",
        by="operator",
    )
    for revision in (1, 2):
        with pytest.raises(ProblemError) as refused:
            read(revision)
        assert refused.value.code == "component_withdrawn"


def _bars(presentation):
    """The live slot's component and the saved card's."""
    with presentation.transaction() as tx:
        return tx.fetch_all(
            "SELECT r.editing_state, c.drawn_on FROM presentation.v2_component_map m "
            "JOIN presentation.v2_component c ON c.id = m.comp_id "
            "JOIN presentation.v2_component_revision r ON r.component_id = c.id "
            "WHERE m.kind IN ('slot', 'component') ORDER BY m.kind DESC, r.revision DESC"
        )


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
def test_a_live_share_whose_calculation_draws_differently_now_stores_nothing(
    presentation, store, copies
):
    saved, served = _calculation(store, "1"), _calculation(store, "2")
    _prove(store)
    _latest(store, _OTHER)
    _card_revision(presentation, 1, saved[1], dataset=saved[0])
    # Both shares show one card on one version. Only the first shows the figures of that version.
    _share(presentation, "liveOneA", mode="live", dataset=saved[0], version=saved[1])
    _share(presentation, "liveTwoA", mode="live", dataset=saved[0], version=saved[1])
    _serve(presentation, "liveTwoA", served)

    def check(_record, *, frame, **_):
        if frame.spec_id == served[0]:
            raise mapping.MappingDeferred("values_differ", "a value differs")
        return frozenset()

    result = _map(presentation, store, copies, check=check, after="liveOneA")
    assert [(o.old_id, o.code) for o in result.outcomes] == [("liveTwoA", "values_differ")]
    # The dataset can be older than v1's data, so it is refreshed if it is due.
    assert result.awaited == {_DATASET}
    assert _states(presentation) == []
    result = _map(presentation, store, copies, check=check)
    assert [(o.old_id, o.code) for o in result.outcomes] == [
        (_CARD, "frame_unmapped"),
        ("liveOneA", None),
        ("liveTwoA", "values_differ"),
    ]

    # The normal form is proven, and this recipe is not of it.
    odd = _calculation(store, "3", form="rnf_" + "a" * 32)
    _prove(store, "rnf_" + "a" * 32)
    _share(presentation, "liveZedA", mode="live", dataset=odd[0], version=odd[1])
    result = _map(presentation, store, copies, after="liveTwoA")
    assert [o.code for o in result.outcomes] == ["frame_unmapped"]

    # A calculation of withdrawn rows never moves to a version without them.
    with store.transaction() as tx:
        insert_withdrawal(tx, version_id=_INPUT, withdrawn_by="test", reason="test")
    result = _map(presentation, store, copies, after="liveOneA")
    assert [o.code for o in result.outcomes] == ["version_withdrawn", "frame_unmapped"]


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
def test_unmapped_legacy_frames_and_search_shares_keep_the_legacy_reader(
    presentation, store, copies
):
    missing = "cv_" + "9" * 32
    _card_revision(presentation, 1, missing)
    _share(presentation, "oldOneAb", version=missing)
    _share(presentation, "searchAb", card_revision=None, kind="search")
    result = _map(presentation, store, copies)
    assert result.mapped == 0
    assert result.deferred == 2
    assert mapping.mapped_component_id(presentation, _CARD) is None
    assert mapping.mapped_component_id(presentation, "oldOneAb") is None
    assert mapping.mapped_component_id(presentation, "searchAb") is None


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
def test_replay_sample_preserves_saved_frames_and_excludes_private_items(
    presentation, store, copies
):
    _card_revision(presentation, 1, _DERIVED)
    _share(presentation, "oldOneAb")
    _share(presentation, "oldTwoAb", mode="live")
    assert _map(presentation, store, copies).deferred == 0
    _card_revision(presentation, 2, _OTHER)
    assert _map(presentation, store, copies).deferred == 0
    card = mapping.mapped_component_id(presentation, _CARD)
    with presentation.transaction() as tx:

        def pages():
            return {
                row["mode"]: row
                for row in sample_components(
                    tx, limit=20, created_after=None, created_before=None, pages_only=True
                )
            }

        rows = pages()
        assert rows.keys() == {"live", "fixed"}
        assert rows["fixed"]["items"] == [card]
        assert rows["fixed"]["frames"] == [
            {"id": card, "revision": 1, "spec_id": _DATASET, "content_version": _DERIVED}
        ]
        assert all(
            "frames" not in row
            for row in sample_components(tx, limit=20, created_after=None, created_before=None)
        )
        tx.execute("UPDATE presentation.v2_component SET published=false WHERE id=%s", (card,))
        assert "frames" not in pages()["fixed"]
        slot = rows["live"]["items"][0]
        tx.execute("UPDATE presentation.v2_component SET published=false WHERE id=%s", (slot,))
        hidden = sample_components(
            tx, limit=20, created_after=None, created_before=None, pages_only=True
        )
        assert len(hidden) == 2
        assert all(row["mode"] == "fixed" and "frames" not in row for row in hidden)


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
def test_admin_withdrawal_blocks_legacy_reader_rollback_after_release(presentation, store, copies):
    _card_revision(presentation, 1, _DERIVED)
    _share(presentation, "oldOneAb")
    assert _map(presentation, store, copies).deferred == 0
    page = mapping.mapped_component_id(presentation, "oldOneAb")
    assert page is not None
    assert _preflight_legacy_reader(presentation) == _MAPPED

    assert withdraw_component(
        presentation=presentation,
        datasets=store,
        component_id=page,
        cause="admin:operator withdrawal",
        by="operator",
    )
    with presentation.transaction() as tx:
        assert tx.fetch_one(
            """
            SELECT m.authority, w.released_at IS NOT NULL AS released,
                s.deleted_at IS NOT NULL AS deleted
            FROM presentation.v2_component_map m
            JOIN presentation.component_withdrawal w ON w.component_id = m.comp_id
            JOIN presentation.share s ON s.id = m.old_id
            WHERE m.old_id = 'oldOneAb'
            """
        ) == {"authority": "v1", "released": True, "deleted": True}
    assert ("component", page) not in _holders(store, _DERIVED)
    assert _preflight_legacy_reader(presentation) == [
        ("precondition_rows", "1003_component_withdrawal.sql"),
        *_MAPPED,
        _WITHDRAWALS,
        ("operator_withdrawals_present", "withdrawn_components_and_inputs_in_shares"),
    ]


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
@pytest.mark.parametrize("admin", [False, True])
def test_mapped_withdrawal_closes_original_share_and_slot_reads(
    presentation, store, copies, tmp_path, monkeypatch, admin
):
    old_id = "oldOneAb"
    _card_revision(presentation, 1, _DERIVED)
    _share(presentation, old_id, mode="live")
    assert _map(presentation, store, copies).deferred == 0
    page = mapping.mapped_component_id(presentation, old_id)
    slot = mapping.mapped_component_id(presentation, f"{old_id}:1")
    assert page is not None and slot is not None
    legacy_holder = slot_holder(old_id, 1)
    keeping.keep(store, copies, version_id=_DERIVED, holder=legacy_holder)
    with serving_shares(share_store=LiveShareStore(store=presentation)) as original:
        assert original.read(old_id).status_code == 200
        if admin:
            assert withdraw_component(
                presentation=presentation,
                datasets=store,
                component_id=page,
                cause="admin:operator withdrawal",
                by="operator",
            )
        else:
            headers = install_signer(tmp_path, monkeypatch)(sub="account")
            client, _ = _writer_client(store, presentation, tmp_path)
            path = f"/v2/components/{page}"
            etag = client.get(path, headers={**headers, "Accept-Encoding": "identity"}).headers[
                "etag"
            ]
            deleted = client.delete(path, headers={**headers, "If-Match": etag})
            assert deleted.status_code == 200, deleted.text
            assert client.delete(path, headers={**headers, "If-Match": etag}).status_code == 200
        for read in (original.read, original.slot_card, original.data, original.history):
            with pytest.raises(ShareNotFound):
                read(old_id)
    client = _client(presentation)
    assert client.get(f"/v2/components/{slot}").status_code == 410
    alias = client.get(f"/v2/components/{old_id}", follow_redirects=False)
    assert (alias.status_code, alias.json()["code"]) == (410, "component_withdrawn")
    holders = _holders(store, _DERIVED)
    assert {legacy_holder, ("component", page), ("component", slot)}.isdisjoint(holders)


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
def test_native_revisions_of_a_mapped_page_keep_their_own_items(
    presentation, store, copies, tmp_path, monkeypatch
):
    _card_revision(presentation, 1, _DERIVED)
    old_id = "oldOneAb"
    _share(presentation, old_id, mode="live", kind="canvas")
    assert _map(presentation, store, copies).deferred == 0
    page = mapping.mapped_component_id(presentation, old_id)
    assert page is not None
    headers = install_signer(tmp_path, monkeypatch)(sub="account")
    client, _ = _writer_client(store, presentation, tmp_path)
    path = f"/v2/components/{page}"
    note = client.post(
        "/v2/components", json={"kind": "note", "text": "Replacement"}, headers=headers
    )
    assert note.status_code == 201, note.text
    replacement = note.json()["id"]
    for change in ({"items": [replacement]}, {"title": "New title"}):
        etag = client.get(path, headers={**headers, "Accept-Encoding": "identity"}).headers["etag"]
        result = client.patch(
            path,
            json=change,
            headers={
                **headers,
                "If-Match": etag,
                "Content-Type": "application/merge-patch+json",
            },
        )
        assert result.status_code == 200, result.text
    assert ("component", page) in _holders(store, _DERIVED)
    saved = client.get(path + "?revision=2&expand=items")
    assert saved.status_code == 200, saved.text
    (item,) = saved.json()["items"]
    assert item["id"] == replacement
    assert item["text"] == "Replacement"
    assert client.get(path + "?revision=1").json()["items"] != [replacement]


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
def test_unpublished_v2_page_stays_private_on_legacy_reader(presentation, store, copies):
    _card_revision(presentation, 1, _DERIVED)
    _share(presentation, "oldOneAb")
    assert _map(presentation, store, copies).deferred == 0
    page = mapping.mapped_component_id(presentation, "oldOneAb")
    assert page is not None
    owner = Owner(kind="user", subject="account")
    write_component(
        presentation=presentation,
        datasets=store,
        copies=copies,
        edit=Edit(
            actor_key="user:account",
            dedup_key="unpublish",
            component_id=page,
            base_seq=1,
            expected_owner=owner,
            owner=owner,
            editing_state={"kind": "page", "published": False},
        ),
    )
    with pytest.raises(ShareNotFound):
        LiveShareStore(store=presentation).read_share(share_id="oldOneAb")
    client = _client(presentation)
    alias = client.get("/v2/components/oldOneAb", follow_redirects=False)
    assert (alias.status_code, alias.json()["code"]) == (404, "not_found")
    assert "cache-tag" not in alias.headers
    assert client.get(f"/v2/components/{page}").status_code == 404


@pytest.mark.live
@pytest.mark.usefixtures("live_database", "saved_card_reader")
@pg
@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("first_projection", ["before", "after", "older-mapper"])
def test_historical_live_page_draws_its_saved_card_after_legacy_replace(
    presentation, store, copies, tmp_path, monkeypatch, empty, first_projection
):
    old_id = "oldOneAb"
    _card_revision(presentation, 1, _DERIVED)
    # A legacy slot can save a frame different from the one on the card's original intent.
    _share(presentation, old_id, mode="live", kind="canvas", version=_OTHER)
    if first_projection == "older-mapper":
        commit = mapping._Mapper.commit

        def without_saved_items(self, source, *, state, **kwargs):
            state.pop("legacy_saved_items", None)
            return commit(self, source, state=state, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(mapping._Mapper, "commit", without_saved_items)
            assert _map(presentation, store, copies).deferred == 0
    elif first_projection == "before":
        assert _map(presentation, store, copies).deferred == 0
    _card_revision(presentation, 2, _DERIVED)
    _share(
        presentation,
        old_id,
        revision=2,
        card_revision=None if empty else 2,
        version=_DERIVED,
    )
    assert _map(presentation, store, copies).deferred == 0
    page = mapping.mapped_component_id(presentation, old_id)
    assert page is not None
    assert ("component", page) in _holders(store, _OTHER)

    frames = SavedFrames()
    _, rig = _writer_client(store, presentation, tmp_path)
    client = TestClient(
        build_v2_app(
            [RouteGroup.COMPONENTS],
            datasets=rig.runtime,
            component_store=presentation,
            legacy_frames=frames,
        )
    )
    historical = client.get(f"/v2/components/{old_id}?revision=1&expand=items")
    assert historical.status_code == 200, historical.text
    (item,) = historical.json()["items"]
    assert saved_frame_read(item["payload"]["rows"]) == (1.0, _OTHER)
    assert item["drawn_on"] == {"version": _OTHER, "retention": "kept"}
    assert "legacy_saved_items" not in historical.json()
    # The page reads as it was recorded. The map records a revision v1 replaced as fixed.
    assert historical.json()["live"] is (first_projection != "after")
    head = client.get(f"/v2/components/{page}?expand=items")
    assert head.status_code == 200, head.text
    if empty:
        assert head.json()["items"] == []
    else:
        (replacement,) = head.json()["items"]
        assert saved_frame_read(replacement["payload"]["rows"]) == (2.0, _DERIVED)


@pytest.mark.live
@pytest.mark.usefixtures("live_database", "saved_card_reader")
@pg
@pytest.mark.parametrize(
    "transition",
    [
        "legacy-before-map",
        "legacy-after-map",
        "snapshot",
        "native",
        "switch-replace",
        "switch-title-edit",
        "switch-snapshot",
        "switch-withdraw",
    ],
)
def test_historical_live_page_keeps_refreshes_from_its_own_revision(
    presentation, store, copies, tmp_path, transition
):
    old_id = "oldOneAb"
    start = "2026-03-01T00:00:00+00:00"
    refreshed = "2026-03-02T00:00:00+00:00"
    end = "2026-03-03T00:00:00+00:00"
    revision = 2 if transition == "legacy-before-map" else 1
    _card_revision(presentation, 1, _OTHER)
    _share(presentation, old_id, mode="live", kind="canvas", version=_OTHER)

    def served(version, at):
        with presentation.transaction() as tx:
            tx.execute(
                "INSERT INTO presentation.served_frame (share_id, slot, component_id, "
                "component_revision, frame_spec_id, frame_content_version, first_served_at) "
                "VALUES (%s, 1, %s, 1, %s, %s, %s)",
                (old_id, _CARD, _DATASET, version, at),
            )

    def page_time(number, at):
        with presentation.transaction() as tx:
            tx.execute(
                "UPDATE presentation.share_revision SET created_at = %s "
                "WHERE share_id = %s AND revision = %s",
                (at, old_id, number),
            )

    if revision == 2:
        # A kept slot carries forward without a new served_frame entry.
        prior = "2026-02-28T00:00:00+00:00"
        page_time(1, prior)
        served(_OTHER, prior)
        _share(presentation, old_id, revision=revision, version=_OTHER)
    else:
        served(_OTHER, start)
    page_time(revision, start)
    page = None
    if transition != "legacy-before-map":
        assert _map(presentation, store, copies).deferred == 0
        page = mapping.mapped_component_id(presentation, old_id)
        assert page is not None
    slot = None
    if transition.startswith("switch-"):
        slot = mapping.mapped_component_id(presentation, f"{old_id}:1")
        assert slot is not None
        if transition == "switch-title-edit":
            with presentation.transaction() as tx:
                current = tx.fetch_one(
                    "SELECT c.*, r.editing_state FROM presentation.v2_component c "
                    "JOIN presentation.v2_component_revision r ON r.component_id = c.id "
                    "AND r.revision = c.current_revision WHERE c.id = %s",
                    (slot,),
                )
            owner = v2_components.owner_of(current)
            write_component(
                presentation=presentation,
                datasets=store,
                copies=copies,
                edit=Edit(
                    actor_key="user:account",
                    dedup_key="edit-live-slot-title",
                    component_id=slot,
                    base_seq=current["state_seq"],
                    owner=owner,
                    expected_owner=owner,
                    editing_state={**current["editing_state"], "title": "A new title"},
                    source_dataset=_DATASET,
                    drawn_on=_OTHER,
                    versions=(_OTHER,) if owner is not None else (),
                ),
            )
        with store.transaction() as tx:
            tx.execute(
                "UPDATE datasets.v2_dataset SET latest_version = %s WHERE dataset_id = %s",
                (_DERIVED, _DATASET),
            )
        deps = PassDeps(
            presentation,
            store,
            copies,
            {},
            legacy_draw=lambda *_: [dict(SAVED_FRAME_ROW)],
            definition=PASS_LABELS,
        )
        assert (
            switch_component(deps=deps, component_id=slot, dataset_id=_DATASET, target=_DERIVED)
            == "switched"
        )
        with presentation.transaction() as tx:
            stamp = tx.fetch_one(
                "SELECT drawn_since FROM presentation.v2_component WHERE id = %s", (slot,)
            )
            assert stamp is not None
            refreshed = stamp["drawn_since"].astimezone(UTC).isoformat()
            end = tx.fetch_one("SELECT clock_timestamp() AS now")["now"]
            assert tx.fetch_one("SELECT count(*) AS count FROM presentation.served_frame") == {
                "count": 1
            }
        if transition == "switch-withdraw":
            assert withdraw_component(
                presentation=presentation,
                datasets=store,
                component_id=slot,
                cause="admin:editor withdrawal",
                by="operator",
            )
    elif transition == "legacy-before-map":
        legacy_refresh = "cv_" + "4" * 32
        with store.transaction() as tx:
            insert_pinned_mapping(
                tx, PinnedMapping(_DATASET, legacy_refresh, _DATASET, _DERIVED, "rows_equal")
            )
        served(legacy_refresh, refreshed)
    else:
        served(_DERIVED, refreshed)

    if transition == "native":
        assert page is not None
        owner = Owner(kind="user", subject="account")
        write_component(
            presentation=presentation,
            datasets=store,
            copies=copies,
            edit=Edit(
                actor_key="user:account",
                dedup_key="end-live-membership",
                component_id=page,
                base_seq=1,
                owner=owner,
                expected_owner=owner,
                editing_state={"kind": "page", "published": True, "items": []},
            ),
        )
        with presentation.transaction() as tx:
            end = tx.fetch_one(
                "SELECT created_at FROM presentation.v2_component_revision "
                "WHERE component_id = %s AND revision = 2",
                (page,),
            )["created_at"]
    elif transition in {"snapshot", "switch-snapshot", "switch-withdraw"}:
        LiveShareStore(store=presentation).snapshot_share(
            share_id=old_id,
            revision=revision,
            frames={1: FrameRef(spec_id=_DATASET, content_version=_INPUT)},
            renderings={},
        )
        page_time(revision + 1, end)
    else:
        _share(presentation, old_id, revision=revision + 1, version=_INPUT)
        page_time(revision + 1, end)
    # Keep the same card revision so only the page membership boundary excludes this draw.
    served(_INPUT, end)
    if transition not in {"native", "switch-snapshot"}:
        assert _map(presentation, store, copies).deferred == 0
        page = mapping.mapped_component_id(presentation, old_id)
    assert page is not None

    frames = SavedFrames()
    _, rig = _writer_client(store, presentation, tmp_path)
    with TestClient(
        build_v2_app(
            [RouteGroup.COMPONENTS],
            datasets=rig.runtime,
            component_store=presentation,
            legacy_frames=frames,
        )
    ) as client:
        if transition == "switch-snapshot":
            stale = client.get(f"/v2/components/{page}?revision={revision}&expand=items")
            assert stale.status_code == 200, stale.text
            assert stale.json()["items"][0]["history"][0]["version"] == _DERIVED
            assert _map(presentation, store, copies).deferred == 0
        result = client.get(f"/v2/components/{page}?revision={revision}&expand=items")

    assert result.status_code == 200, result.text
    (item,) = result.json()["items"]
    assert saved_frame_read(item["payload"]["rows"])[1] == _OTHER
    assert item["drawn_on"] == {"version": _OTHER, "retention": "kept"}
    baseline = {"version": _OTHER, "revision": 1, "since": start}
    if transition == "switch-withdraw":
        assert item["history"] == [baseline]
    else:
        assert item["history"] == [
            {"version": _DERIVED, "revision": 1, "since": refreshed},
            baseline,
        ]
    if slot is not None and transition != "switch-withdraw":
        assert slot in result.headers["cache-tag"].split(",")
    assert _OTHER in result.headers["cache-tag"].split(",")
    assert _INPUT not in result.headers["cache-tag"].split(",")


@pytest.mark.live
@pytest.mark.usefixtures("live_database", "saved_card_reader")
@pg
@pytest.mark.parametrize("count", [30, 55])
def test_mapped_slot_history_counts_each_draw_once_and_marks_later_withdrawals(
    presentation, store, copies, tmp_path, count
):
    old_id = "oldOneAb"
    _card_revision(presentation, 1, _OTHER)
    _share(presentation, old_id, mode="live", kind="canvas", version=_OTHER)
    pairs = [("cv_" + "8" * 32, _OTHER), ("cv_" + "9" * 32, _DERIVED)]
    with store.transaction() as tx:
        for old, current in pairs:
            insert_pinned_mapping(tx, PinnedMapping(_DATASET, old, _DATASET, current, "rows_equal"))
    start = datetime(2026, 3, 1, tzinfo=UTC)
    with presentation.transaction() as tx:
        tx.execute(
            "UPDATE presentation.share_revision SET created_at=%s WHERE share_id=%s",
            (start, old_id),
        )
        for index in range(count):
            tx.execute(
                "INSERT INTO presentation.served_frame (share_id, slot, component_id, "
                "component_revision, frame_spec_id, frame_content_version, first_served_at) "
                "VALUES (%s, 1, %s, 1, %s, %s, %s)",
                (old_id, _CARD, _DATASET, pairs[index % 2][0], start + timedelta(minutes=index)),
            )
    assert _map(presentation, store, copies).deferred == 0
    page = mapping.mapped_component_id(presentation, old_id)
    LiveShareStore(store=presentation).snapshot_share(
        share_id=old_id,
        revision=1,
        frames={1: FrameRef(spec_id=_DATASET, content_version=_INPUT)},
        renderings={},
    )
    assert _map(presentation, store, copies).deferred == 0
    _, rig = _writer_client(store, presentation, tmp_path)
    with TestClient(
        build_v2_app(
            [RouteGroup.COMPONENTS],
            datasets=rig.runtime,
            component_store=presentation,
            legacy_frames=SavedFrames(),
        )
    ) as client:
        path = f"/v2/components/{page}?revision=1&expand=items"
        history = client.get(path).json()["items"][0]["history"]
        assert [h["version"] for h in history] == [pairs[i % 2][1] for i in reversed(range(count))][
            :50
        ]
        with store.transaction() as tx:
            insert_withdrawal(tx, version_id=_DERIVED, withdrawn_by="operator", reason="withdrawn")
        visible = client.get(path).json()["items"][0]
        assert visible["drawn_on"]["version"] == _OTHER
        # Each draw keeps its place; the withdrawn version's draws carry the mark.
        keys = ("version", "revision", "since", "withdrawn")
        assert [
            {key: entry[key] for key in keys if key in entry} for entry in visible["history"]
        ] == [
            {
                "version": pairs[i % 2][1],
                "revision": 1,
                "since": (start + timedelta(minutes=i)).isoformat(),
            }
            | ({"withdrawn": True} if pairs[i % 2][1] == _DERIVED else {})
            for i in list(reversed(range(count)))[:50]
        ]


@pytest.mark.live
@pytest.mark.usefixtures("live_database", "saved_card_reader")
@pg
@pytest.mark.parametrize(
    ("bound", "entries"), [(None, 50), (45, 45)], ids=["whole-timeline", "bounded-read"]
)
def test_saved_history_keeps_withdrawn_draws_in_place_and_marked(
    presentation, store, copies, tmp_path, monkeypatch, bound, entries
):
    """60 frames were served and the newest 20 are withdrawn. A read of the whole timeline shows
    the newest 50, the withdrawn 20 marked. A read that stops at 45 frames shows those 45 and
    adds no starting entry."""
    if bound is not None:
        monkeypatch.setattr(v2_component_reads, "MAX_SLOT_DRAWINGS", bound)
    old_id = "oldOneAb"
    _card_revision(presentation, 1, _OTHER)
    _share(presentation, old_id, mode="live", kind="canvas", version=_OTHER)
    served = [f"cv_{index:032x}" for index in range(1, 61)]
    start = datetime(2026, 3, 1, tzinfo=UTC)
    with store.transaction() as tx:
        seed = get_version(tx, _OTHER)
        assert seed is not None
        for version in served:
            insert_version(tx, replace(seed, version_id=version))
    with presentation.transaction() as tx:
        tx.execute(
            "UPDATE presentation.share_revision SET created_at = %s WHERE share_id = %s",
            (start, old_id),
        )
        for index, version in enumerate(served):
            tx.execute(
                "INSERT INTO presentation.served_frame (share_id, slot, component_id, "
                "component_revision, frame_spec_id, frame_content_version, first_served_at) "
                "VALUES (%s, 1, %s, 1, %s, %s, %s)",
                (old_id, _CARD, _DATASET, version, start + timedelta(minutes=index)),
            )
    LiveShareStore(store=presentation).snapshot_share(
        share_id=old_id,
        revision=1,
        frames={1: FrameRef(spec_id=_DATASET, content_version=_OTHER)},
        renderings={},
    )
    assert _map(presentation, store, copies).deferred == 0
    with store.transaction() as tx:
        for version in served[40:]:
            insert_withdrawal(tx, version_id=version, withdrawn_by="operator", reason="takedown")
    _, rig = _writer_client(store, presentation, tmp_path)
    with TestClient(
        build_v2_app(
            [RouteGroup.COMPONENTS],
            datasets=rig.runtime,
            component_store=presentation,
            legacy_frames=SavedFrames(),
        )
    ) as client:
        result = client.get(f"/v2/components/{old_id}?revision=1&expand=items")
    assert result.status_code == 200, result.text
    (item,) = result.json()["items"]
    withdrawn = set(served[40:])
    assert [
        {key: entry[key] for key in ("version", "withdrawn") if key in entry}
        for entry in item["history"]
    ] == [
        {"version": version, "withdrawn": True} if version in withdrawn else {"version": version}
        for version in served[60 - entries :][::-1]
    ]


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
def test_scheduled_mapping_reaches_later_ids_after_full_batch_of_deferrals(
    presentation, store, copies
):
    with presentation.transaction() as tx:
        tx.execute(
            """
            WITH shares AS (
                INSERT INTO presentation.share (id, kind, mode)
                SELECT 'aa' || lpad(n::text, 6, '0'), 'canvas', 'snapshot'
                FROM generate_series(1, 501) n
                RETURNING id
            ), revisions AS (
                INSERT INTO presentation.share_revision (share_id, revision)
                SELECT id, 1 FROM shares RETURNING share_id, revision
            )
            INSERT INTO presentation.share_slot
                (share_id, revision, slot, component_id, component_revision)
            SELECT share_id, revision, 1, 'cmp_missing', 1 FROM revisions
            """
        )
    _share(presentation, "zzzzzzzz", card_revision=None, kind="canvas")
    runtime = {
        "presentation": presentation,
        "datasets": store,
        "copies": copies,
        "check": draws_alike,
        "originals": _no_originals,
    }
    assert mapping.map_scheduled_components(**runtime) == mapping.Mapped(0, 500, "aa000500")
    assert mapping.map_components(**runtime, limit=1) == mapping.Mapped(0, 1, "aa000001")
    assert mapping.map_scheduled_components(**runtime) == mapping.Mapped(1, 1, None)
    assert mapping.mapped_component_id(presentation, "zzzzzzzz") is not None
    assert mapping.map_scheduled_components(**runtime) == mapping.Mapped(0, 500, "aa000500")


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
def test_scheduled_mapping_excludes_overlapping_runner_and_recovers_expired_lease(
    presentation, store, copies, monkeypatch
):
    entered, resume = Event(), Event()
    runtime = {
        "presentation": presentation,
        "datasets": store,
        "copies": copies,
        "check": draws_alike,
        "originals": _no_originals,
    }

    def mapped(*, after, **kwargs):
        assert after == "resumeFrom"
        entered.set()
        assert resume.wait(8)
        return mapping.Mapped(0, 500, "nextBatch")

    with presentation.transaction() as tx:
        tx.execute(
            """
            UPDATE presentation.component_mapping_cursor
            SET resume_after = 'resumeFrom', lease_id = gen_random_uuid(),
                lease_until = now() - interval '1 minute'
            """
        )
    monkeypatch.setattr(mapping, "map_components", mapped)
    with ThreadPoolExecutor(max_workers=1) as threads:
        future = threads.submit(mapping.map_scheduled_components, **runtime)
        try:
            assert entered.wait(5)
            assert mapping.map_scheduled_components(**runtime) == mapping.Mapped(0, 0, None)
        finally:
            resume.set()
        assert future.result(10) == mapping.Mapped(0, 500, "nextBatch")
    with presentation.transaction() as tx:
        assert tx.fetch_one(
            "SELECT resume_after, lease_id, lease_until FROM presentation.component_mapping_cursor"
        ) == {"resume_after": "nextBatch", "lease_id": None, "lease_until": None}


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
def test_legacy_delete_withdraws_stale_page_and_live_slot_before_the_mapper(
    presentation, store, copies, tmp_path, monkeypatch
):
    legacy_id = "oldOneAb"
    _card_revision(presentation, 1, _DERIVED)
    _share(presentation, legacy_id, mode="live")
    token = mint_write_token(prefix=SHARE_WRITE_TOKEN_PREFIX)
    with presentation.transaction() as tx:
        tx.execute(
            "UPDATE presentation.share SET write_token_sha256 = %s WHERE id = %s",
            (write_token_digest(token), legacy_id),
        )
    assert _map(presentation, store, copies).deferred == 0
    page = mapping.mapped_component_id(presentation, legacy_id)
    slot = mapping.mapped_component_id(presentation, f"{legacy_id}:1")
    assert page is not None and slot is not None
    holder = slot_holder(legacy_id, 1)
    keeping.keep(store, copies, version_id=_DERIVED, holder=holder)
    client = _client(presentation)
    old = f"/v2/components/{legacy_id}"
    assert client.get(old, follow_redirects=False).status_code == 308

    # A legacy edit makes the projection stale without removing either public id.
    LiveShareStore(store=presentation).replace_share(
        share_id=legacy_id,
        revision=1,
        cards=[ShareCard(component_id=_CARD, revision=1, frame=FrameRef(_DATASET, _DERIVED))],
        renderings={},
    )
    assert client.get(old, follow_redirects=False).status_code == 404
    assert client.get(f"/v2/components/{page}").status_code == 200

    def interrupt(*args, **kwargs):
        raise RuntimeError("interrupted during tombstone")

    with serving_shares(share_store=LiveShareStore(store=presentation)) as original:
        with monkeypatch.context() as patch:
            patch.setattr(v2_components, "_record_legacy_slot_withdrawals", interrupt)
            with pytest.raises(PresentationStoreUnavailable):
                original.delete(legacy_id, token=token)
        assert original.read(legacy_id).status_code == 200
        assert client.get(f"/v2/components/{page}").status_code == 200
        deleted = original.delete(legacy_id, token=token)
        assert deleted.status_code == 204, deleted.text
        with pytest.raises(ShareNotFound):
            original.read(legacy_id)
        assert original.delete(legacy_id, token=token).status_code == 204

    for url in (
        f"/v2/components/{page}",
        f"/v2/components/{page}?revision=1&expand=items",
        f"/v2/components/{slot}?revision=1",
        old,
    ):
        result = client.get(url, follow_redirects=False)
        assert result.status_code == 410, result.text
        assert result.json()["code"] == "component_withdrawn", url
    with presentation.transaction() as tx:
        pending = tx.fetch_all(
            "SELECT component_id, withdrawn_by, released_at FROM presentation.component_withdrawal"
        )
    assert {row["component_id"] for row in pending} == {page, slot}
    assert all(row["withdrawn_by"] == "v1" and row["released_at"] is None for row in pending)
    assert holder in _holders(store, _DERIVED)
    assert recover_component_writes(presentation=presentation, datasets=store).failed == 0
    assert {holder, ("component", page), ("component", slot)}.isdisjoint(_holders(store, _DERIVED))
    assert _preflight_legacy_reader(presentation) == [*_MAPPED, _WITHDRAWALS]


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
def test_legacy_delete_recovers_slot_holds_when_projection_has_no_page(presentation, store, copies):
    legacy_id = "oldOneAb"
    _card_revision(presentation, 1, _DERIVED)
    _share(presentation, legacy_id, mode="live")
    mapper = mapping._Mapper(presentation, store, copies, draws_alike, _no_originals)
    _, (row,) = mapper.read_share_revision(legacy_id, 1)
    slot = mapper.slot(f"{legacy_id}:1", 1, _CARD, 1, row)
    holder = slot_holder(legacy_id, 1)
    keeping.keep(store, copies, version_id=_DERIVED, holder=holder)
    assert mapping.mapped_component_id(presentation, legacy_id) is None

    LiveShareStore(store=presentation).delete_share(share_id=legacy_id)
    assert _client(presentation).get(f"/v2/components/{slot}").status_code == 410
    assert holder in _holders(store, _DERIVED)
    assert recover_component_writes(presentation=presentation, datasets=store).failed == 0
    assert {holder, ("component", slot)}.isdisjoint(_holders(store, _DERIVED))


@pytest.mark.live
@pytest.mark.usefixtures("live_database", "saved_card_reader")
@pg
@pytest.mark.parametrize("missed", [False, True])
def test_legacy_snapshot_retires_v2_live_slots_without_losing_saved_page(
    presentation, store, copies, tmp_path, monkeypatch, missed
):
    legacy_id = "oldOneAb"
    _card_revision(presentation, 1, _DERIVED)
    _share(presentation, legacy_id, mode="live")
    token = mint_write_token(prefix=SHARE_WRITE_TOKEN_PREFIX)
    with presentation.transaction() as tx:
        tx.execute(
            "UPDATE presentation.share SET write_token_sha256 = %s WHERE id = %s",
            (write_token_digest(token), legacy_id),
        )
    assert _map(presentation, store, copies).deferred == 0
    page = mapping.mapped_component_id(presentation, legacy_id)
    slot = mapping.mapped_component_id(presentation, f"{legacy_id}:1")
    assert page is not None and slot is not None
    assert ("component", slot) in _holders(store, _DERIVED)
    with store.transaction() as tx:
        assert tx.fetch_one(
            "SELECT component_id FROM datasets.component_live_subscription WHERE component_id = %s",
            (slot,),
        ) == {"component_id": slot}

    frames = SavedFrames()
    _, rig = _writer_client(store, presentation, tmp_path)
    client = TestClient(
        build_v2_app(
            [RouteGroup.COMPONENTS],
            datasets=rig.runtime,
            component_store=presentation,
            legacy_frames=frames,
        )
    )
    with monkeypatch.context() as patch:
        patch.setenv("DFO_CALLER_HMAC_KEY", "local-mapping-test")
        patch.setattr(FakeFrameStore, "pin", lambda *args, **kwargs: True)
        patch.setattr(
            "dfo_apis.presentation.shares.operations.renderings", lambda *args, **kwargs: {}
        )
        patch.setattr(
            "dfo_apis.presentation.shares.operations.serving_frame",
            lambda **kwargs: FrameRef(_DATASET, _OTHER),
        )
        if missed:
            # Simulate both a previous conversion and its already-current page projection.
            patch.setattr(
                "dfo_apis.presentation.store.shares.record_legacy_snapshot_slots",
                lambda *args: None,
            )
            patch.setattr(v2_components, "record_legacy_snapshot_slots", lambda *args: None)
        with serving_shares(share_store=LiveShareStore(store=presentation)) as original:
            response = original.snapshot(legacy_id, token=token)
            assert response.status_code == 200, response.text
            assert response.json()["revision"] == 2 and response.json()["latest"] is False
            assert original.read(legacy_id).json()["mode"] == "snapshot"
        if missed:
            assert _map(presentation, store, copies).deferred == 0
            assert writer_fixtures._component(presentation, slot)["withdrawn_at"] is None
            assert writer_fixtures._component(presentation, page)["current_revision"] == 2

    if missed:
        # No page revision is missing, but the live slot still needs retirement.
        assert _map(presentation, store, copies) == mapping.Mapped(1, 0, None)
    else:
        # The canonical page can still read its saved drawing while its alias is stale.
        prior = client.get(f"/v2/components/{page}?revision=1&expand=items")
        assert prior.status_code == 200, prior.text
        (item,) = prior.json()["items"]
        assert saved_frame_read(item["payload"]["rows"])[1] == _DERIVED

    withdrawn = client.get(f"/v2/components/{slot}?revision=1")
    assert withdrawn.status_code == 410, withdrawn.text
    assert withdrawn.json()["code"] == "component_withdrawn"
    with presentation.transaction() as tx:
        pending = tx.fetch_one(
            "SELECT cause, released_at FROM presentation.component_withdrawal WHERE component_id = %s",
            (slot,),
        )
    assert pending == {"cause": "legacy_share_snapshotted", "released_at": None}
    assert recover_component_writes(presentation=presentation, datasets=store).failed == 0
    assert ("component", slot) not in _holders(store, _DERIVED)
    with store.transaction() as tx:
        assert (
            tx.fetch_one(
                "SELECT component_id FROM datasets.component_live_subscription WHERE component_id = %s",
                (slot,),
            )
            is None
        )

    assert _map(presentation, store, copies).deferred == 0
    assert _map(presentation, store, copies) == mapping.Mapped(0, 0, None)
    for revision, version in ((1, _DERIVED), (2, _OTHER)):
        result = client.get(f"/v2/components/{legacy_id}?revision={revision}&expand=items")
        assert result.status_code == 200, result.text
        (item,) = result.json()["items"]
        assert saved_frame_read(item["payload"]["rows"])[1] == version
        assert ("component", page) in _holders(store, version)
    assert _preflight_legacy_reader(presentation) == [*_MAPPED, _WITHDRAWALS]


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
@pytest.mark.parametrize("grouped", [False, True], ids=["calculation", "grouping"])
def test_a_live_share_follows_the_dataset_an_operator_named_for_its_slot(
    presentation, store, copies, grouped, monkeypatch
):
    if grouped:
        saved, served = [(_DATASET, "cv_" + digit * 32) for digit in "89"]
        with store.transaction() as tx:
            for _, rendered in (saved, served):
                tx.execute(
                    "INSERT INTO datasets.rendering_name (spec_id, frame_version, content_version, "
                    "rendering, created_at) VALUES (%s, %s, %s, %s, now())",
                    (_DATASET, rendered, _DERIVED, {"groupby": {"by": ["TIME_PERIOD"]}}),
                )
    else:
        saved, served = _calculation(store, "1"), _calculation(store, "2")
    # An earlier revision of the card, which no name covers, keeps v1's figures too.
    earlier = _calculation(store, "6", form="rnf_" + "6" * 32)
    _card_revision(presentation, 1, earlier[1], dataset=earlier[0])
    _card_revision(presentation, 2, saved[1], dataset=saved[0])
    shown = {"card_revision": 2, "dataset": saved[0], "version": saved[1]}
    _share(presentation, "liveOneA", mode="live", **shown)
    _share(presentation, "snapOneA", **shown)
    _serve(presentation, "liveOneA", served, card_revision=2)
    _latest(store, _OTHER)
    values = {"columns": ["recipient"], "rows": [["country/KEN"]], "labels": {}}
    checked = []

    def check(_record, *, frame, version, live, **_):
        checked.append((frame.spec_id, frame.content_version, version.version_id, live))
        return frozenset({"codes_unnamed"} if live else ())

    def differs(*_, **__):
        raise mapping.MappingDeferred("values_differ", "another figure")

    def run(*, check=check, originals=lambda _: values, **options):
        result = _map(presentation, store, copies, check=check, originals=originals, **options)
        return {o.old_id: o.code if o.result == "deferred" else o.result for o in result.outcomes}

    follow = {"follow": {"liveOneA:1": _DATASET}}
    unmapped = dict.fromkeys((_CARD, "liveOneA", "snapOneA"), "frame_unmapped")
    assert run() == unmapped
    assert run(check=differs, **follow) == unmapped | {"liveOneA": "values_differ"}
    assert run(originals=_no_originals, **follow) == unmapped | {"liveOneA": "frame_gone"}
    checked.clear()
    for unknown in ({"snapOneA:1": _DATASET}, {"liveOneA:1": "spec_" + "0" * 32}):
        with pytest.raises(JobRefusal):
            mapping.check_follow(presentation, store, unknown)
    mapping.check_follow(presentation, store, follow["follow"])
    assert _states(presentation) == checked == []

    named = {"check": check, "originals": lambda _: values, **follow}
    planned = _map(presentation, store, copies, dry_run=True, **named).outcomes
    assert [o.stated for o in planned if o.old_id == "liveOneA"] == [("codes_unnamed",)]
    checked.clear()
    assert run(**follow) == unmapped | {"liveOneA": "mapped"}
    assert checked == [(*served, _OTHER, True)]
    slot, card, _ = _bars(presentation)
    assert slot["editing_state"]["source"] == {"dataset": _DATASET}
    assert slot["editing_state"][ORIGINAL_VALUES] == values
    assert slot["drawn_on"] == _OTHER
    # The card as it was saved keeps v1's figures, and the share stays moved without the word.
    assert not {"source", "select"} & card["editing_state"].keys()
    assert run() == dict.fromkeys((_CARD, "snapOneA"), "frame_unmapped")

    def follows_already():
        with pytest.raises(JobRefusal, match="follows"):
            mapping.check_follow(presentation, store, {"liveOneA:1": "spec_" + "9" * 32})

    follows_already()
    # Its page gains an owner, and the share maps again on what its slot stored.
    page = mapping.mapped_component_id(presentation, "liveOneA")
    with presentation.transaction() as tx:
        tx.execute("UPDATE presentation.share SET owner = 'other' WHERE id = 'liveOneA'")
    assert run(originals=_no_originals)["liveOneA"] == "mapped"
    assert mapping.mapped_component_id(presentation, "liveOneA") == page
    # A run stores the slot's next revision and stops before the page's.
    _share(presentation, "liveOneA", revision=2, mode="live", **shown)
    with _stopping_at_the_page(monkeypatch):
        assert run(originals=_no_originals)["liveOneA"] == "failed"
    follows_already()
    assert run(originals=_no_originals)["liveOneA"] == "mapped"
    # Its card moves to another slot.
    with presentation.transaction() as tx:
        tx.execute(
            "INSERT INTO presentation.share_revision (share_id, revision) VALUES ('liveOneA', 3)"
        )
        tx.execute(
            "INSERT INTO presentation.share_slot (share_id, revision, slot, component_id, "
            "component_revision, frame_spec_id, frame_content_version) "
            "VALUES ('liveOneA', 3, 2, %s, 2, %s, %s)",
            (_CARD, *saved),
        )
    assert run(originals=_no_originals)["liveOneA"] == "mapped"

    _share(presentation, "liveTwoA", mode="live", **shown)
    with presentation.transaction() as tx:
        selected, record = saved_card_record(tx, _CARD, 2)
    assert _same_frame(store, selected, record.stored_intent["frame_ref"])
    with store.transaction() as tx:
        read = _DERIVED if grouped else _INPUT
        insert_withdrawal(tx, version_id=read, withdrawn_by="test", reason="test")
    assert run(follow={"liveTwoA:1": _DATASET})["liveTwoA"] == "version_withdrawn"
    assert not _same_frame(store, selected, record.stored_intent["frame_ref"])


@pytest.mark.live
@pytest.mark.usefixtures("live_database")
@pg
def test_two_slots_with_one_card_each_follow_the_dataset_named_for_them(
    presentation, store, copies, tmp_path, monkeypatch
):
    second = "spec_" + "7" * 32
    with store.transaction() as tx:
        for table, key in (("spec_registry", "spec_id"), ("v2_dataset", "dataset_id")):
            tx.execute(
                f"INSERT INTO datasets.{table} SELECT (jsonb_populate_record(row, %s)).* "
                f"FROM datasets.{table} row",
                ({key: second},),
            )
        tx.execute("UPDATE datasets.v2_version SET dataset_id = %s WHERE id = %s", (second, _OTHER))
        tx.execute(
            "UPDATE datasets.v2_dataset SET latest_version = %s WHERE dataset_id = %s",
            (_OTHER, second),
        )
    _latest(store, _DERIVED)
    _card_revision(presentation, 1, _DERIVED)
    _share(presentation, "liveOneA", mode="live", kind="canvas")
    _serve(presentation, "liveOneA", _calculation(store, "1"))
    follow = {"liveOneA:1": _DATASET, "liveOneA:2": second}
    values = {"columns": ["recipient"], "rows": [["country/KEN"]], "labels": {}}

    def deferred():
        mapping.check_follow(presentation, store, {s: d for s, d in follow.items() if s in slots})
        return _map(presentation, store, copies, originals=lambda _: values, follow=follow).deferred

    def only_these():
        mapping.check_follow(presentation, store, follow)
        for slot, other in (("liveOneA:1", second), ("liveOneA:2", _DATASET)):
            with pytest.raises(JobRefusal, match="follows"):
                mapping.check_follow(presentation, store, {slot: other})

    slots = {"liveOneA:1"}
    assert deferred() == 0
    # The card is added a second time, and a run stops between the new slot and the page.
    _share(presentation, "liveOneA", revision=2, mode="live", kind="canvas")
    with presentation.transaction() as tx:
        for table, frame, match in (
            ("share_slot", (_DATASET, _DERIVED), {"revision": 2}),
            ("share_slot_check", _calculation(store, "2"), {}),
        ):
            tx.execute(
                f"INSERT INTO presentation.{table} SELECT (jsonb_populate_record(row, %s)).* "
                f"FROM presentation.{table} row WHERE to_jsonb(row) @> %s",
                ({"slot": 2, "frame_spec_id": frame[0], "frame_content_version": frame[1]}, match),
            )
    slots = follow.keys()
    with _stopping_at_the_page(monkeypatch):
        assert deferred() == 1
    only_these()

    def serve(frame):
        with presentation.transaction() as tx:
            tx.execute(
                "UPDATE presentation.share_slot_check SET frame_spec_id = %s, "
                "frame_content_version = %s WHERE slot = 2",
                frame,
            )

    # V1 moves the stored slot to a version of another dataset, and then back.
    serve((_DATASET, _DERIVED))
    assert deferred() == 1
    only_these()
    serve(_calculation(store, "3"))
    # A proof that arrives later leaves each slot on the dataset named for it.
    _prove(store)
    assert deferred() == 0

    only_these()
    # Its owner edits a title, which numbers the slot past its page.
    headers = install_signer(tmp_path, monkeypatch)(sub="account")
    headers["Content-Type"] = "application/merge-patch+json"
    client, _ = _writer_client(store, presentation, tmp_path)
    path = f"/v2/components/{mapping.mapped_component_id(presentation, 'liveOneA:1')}"
    etag = client.get(path, headers=headers).headers["etag"]
    edited = client.patch(path, json={"title": "Aid"}, headers={**headers, "If-Match": etag})
    assert edited.status_code == 200, edited.text
    only_these()
    # An edit of what the slot draws drops the card it came from.
    connection = _connect_as_migrator(presentation)
    connection.cursor().execute(
        "UPDATE presentation.v2_component_revision SET editing_state = editing_state "
        "- 'legacy_component_id' - 'legacy_revision' WHERE component_id = %s",
        (path.rsplit("/", 1)[1],),
    )
    connection.commit()
    connection.close()
    only_these()
