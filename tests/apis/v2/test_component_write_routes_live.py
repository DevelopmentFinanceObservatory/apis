"""Component mutations over both migrated stores and the real intent ledger."""

import functools
import hashlib
import json
import logging
import operator
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import copy_context
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from io import BytesIO
from threading import Barrier
from types import SimpleNamespace

import pytest
from dfo_spec_kit.identity import IdentityError
from fastapi import FastAPI

from dfo_analysis_engine.kernel.memberships import SHARED_AMOUNTS_RULES
from dfo_apis.datasets.admission.principals import Grant
from dfo_apis.datasets.execution.deps import DepsCell
from dfo_apis.datasets.serving.builds import build as base_build
from dfo_apis.datasets.serving.builds import expiry
from dfo_apis.datasets.serving.builds.price_basis import NativePrices, stored_amounts
from dfo_apis.datasets.shared_amounts import STORED_FAULTS
from dfo_apis.datasets.wire.warnings import stored_fault_caution
from dfo_apis.presentation.components import chart, component_pass, row_projection
from dfo_apis.presentation.components import selection as selection_bounds
from dfo_apis.presentation.components.saved_on import OriginalBusy
from dfo_apis.presentation.components.selection import FrameDiffers, FrameUnread
from dfo_apis.presentation.store import v2_components
from dfo_apis.presentation.store.shares import LiveShareStore, ShareIdTaken
from dfo_apis.stores.artifacts.named import ObjectMissing
from dfo_apis.stores.artifacts.store import LiveArtifactStore, Tier
from dfo_apis.stores.database import provider, v2_versions
from dfo_apis.stores.database.pinned_map import PinnedMapping, insert_pinned_mapping
from dfo_apis.stores.database.stored_facts import BUILD_RULES
from dfo_apis.stores.database.v2_versions import (
    RecordedFile,
    get_version,
    insert_version,
    insert_withdrawal,
)
from dfo_apis.stores.specs.registry import store_v2_definition
from dfo_apis.v2 import component_render, component_writes, components
from dfo_apis.v2.api_keys import ApiKeyVerifier, KeyedAccount
from dfo_apis.v2.component_access import STATE_HEX
from dfo_apis.v2.component_export import component_png
from dfo_apis.v2.components import DRAWING_PATH, LEGACY_PATH
from dfo_apis.v2.datasets import drawing_router
from dfo_apis.v2.mount import RouteGroup, build_v2_app, mount_v2
from dfo_apis.v2.problems import ProblemError, include_routes
from dfo_apis.v2.runtime import RuntimeCell
from dfo_data_tools.assembler.testing.fakes import FakeFrameStore
from dfo_data_tools.datacommons.graph.errors import GraphDeadlineExceededError, GraphReadError
from dfo_data_tools.indexes.origin_catalogue.tables.series_prices import SeriesAmount
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline
from dfo_data_tools.platform.telemetry.job_output import key_digest
from dfo_data_tools.platform.web.compression import BufferedGzipMiddleware
from dfo_data_tools.platform.web.static_response import strong_etag
from tests.apis.datasets.serving.builds._support import grant_for
from tests.apis.presentation.components import test_component_write_crash_live as write_fixtures
from tests.apis.stores.database.live_database import SERVER_DSN, live_database  # noqa: F401
from tests.apis.v2 import test_versions_live as version_fixtures
from tests.apis.v2.support import ComponentClient, schema_errors
from tests.apis.v2.test_api_keys import SECRET, SITE_KEY, Issuer
from tests.apis.v2.test_versions_live import _rig, _sql
from tests.apis.v2.token_support import ADDRESS, GUEST, install_signer
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import FakeCatalogue
from tests.service_accounts import granting, service_headers

presentation = write_fixtures.presentation
store = version_fixtures.store

pytestmark = [
    pytest.mark.live,
    pytest.mark.usefixtures("live_database"),
    pytest.mark.skipif(
        not SERVER_DSN or not os.environ.get("DFO_PRESENTATION_STORE_LIVE_DSN"),
        reason="set both local database DSNs",
    ),
]
_PATH = "/v2/components"

# One row a saved v1 card shows, in the Parquet's row form `component_render.LegacyFrames.rows`
# returns (`row_projection.saved_card_rows`): the variable's `dcid:` id, the period, the value and the
# unit's canonical struct.
SAVED_FRAME_ROW = {
    "stat_var": "dcid:Amount_ODA",
    "time_period": "2024",
    "value": 1.0,
    "unit": {"ref": "USD", "request": None, "composed": None},
}


class SavedFrames:
    """Stands in for `component_render.LegacyFrames`: each read answers `SAVED_FRAME_ROW` with
    the saved card revision it read as its `value` and the frame content version as its
    `status`, so the served row proves which drawing was read. `reads` records both."""

    def __init__(self) -> None:
        self.reads: list[tuple[int | None, str]] = []

    def rows(self, component, frame) -> list[dict[str, object]]:
        revision = component.editing_state.get("legacy_revision")
        self.reads.append((revision, frame.content_version))
        return [{**SAVED_FRAME_ROW, "value": float(revision or 0), "status": frame.content_version}]


def saved_frame_read(rows) -> tuple[float, str]:
    """The saved card revision and the frame content version the one row `rows` was read
    from (`SavedFrames`)."""
    (row,) = rows
    return row["value"], row["status"]


@pytest.fixture
def saved_card_reader(monkeypatch):
    """Draws every mapped card through v1's saved-card reader, whose double `SavedFrames` names
    the revision and frame it read, for versions stored without a Parquet frame."""
    for module in (component_render, component_pass):
        monkeypatch.setattr(
            module, "draws_saved_card", lambda state: "legacy_component_id" in state
        )


def _writer_client(store, presentation, tmp_path, *, open_pins=2_000, api_keys=None):
    rig = _rig(store, tmp_path)
    settings = rig.runtime.settings.model_copy(update={"pin_open_daily_max": open_pins})
    rig = replace(rig, runtime=replace(rig.runtime, settings=settings))
    app = build_v2_app(
        [RouteGroup.COMPONENTS],
        datasets=rig.runtime,
        component_store=presentation,
        allowed_origins=["https://site.test"],
        api_keys=api_keys,
    )
    app.add_middleware(BufferedGzipMiddleware)
    return ComponentClient(app), rig


_REFRESH = "refresh-secret"
_PIN = "pin-secret"
_FIRST_PARTY = service_headers(_REFRESH)


def _drawing_client(presentation, rig, *, legacy_frames=None):
    """A components app over `rig` that also serves the first-party component drawing and
    legacy drawing, whose principals hold `_REFRESH` with the `refresh` grant."""
    runtime = replace(
        rig.runtime,
        principals=granting({_REFRESH: Grant.refresh}),
    )
    app = build_v2_app(
        [RouteGroup.COMPONENTS],
        datasets=runtime,
        component_store=presentation,
        legacy_frames=legacy_frames,
    )
    return ComponentClient(app)


def _dataset_drawing_client(rig):
    """A `/v2` app over `rig`'s runtime, admitting `_REFRESH` as the `refresh` grant and
    `_PIN` as the `pin` grant, with the dataset drawing operation (`datasets.drawing_router`)
    mounted."""
    runtime = replace(
        rig.runtime,
        principals=granting({_REFRESH: Grant.refresh, _PIN: Grant.pin}),
    )
    app = build_v2_app([RouteGroup.COMPONENTS], datasets=runtime)
    include_routes(app, drawing_router(RuntimeCell(runtime), principals=lambda: runtime.principals))
    return ComponentClient(app)


def _legacy(component_id, revision=None):
    query = "" if revision is None else f"?revision={revision}"
    return LEGACY_PATH.format(component_id=component_id) + query


def _components(presentation):
    with presentation.transaction() as tx:
        rows = tx.fetch_all("SELECT id FROM presentation.v2_component")
    return {row["id"] for row in rows}


def _component_holds(version):
    rows = _sql(
        "SELECT holder_id FROM datasets.hold WHERE version_id = %s AND released_at IS NULL "
        "AND holder_kind = 'component'",
        version,
    )
    return {row[0] for row in rows}


def _component_count():
    return _sql(
        "SELECT COALESCE(sum(count), 0) FROM datasets.daily_count WHERE class = 'component'"
    )[0][0]


def test_a_current_read_states_freshness_on_what_follows_its_dataset(
    store, presentation, tmp_path, monkeypatch
):
    headers = install_signer(tmp_path, monkeypatch)()
    client, rig = _writer_client(store, presentation, tmp_path)
    version = rig.post().json()["id"]

    def create(name, body):
        made = client.post(
            _PATH,
            json={**body, "published": True},
            headers=headers | {"Idempotency-Key": name * 16},
        )
        assert made.status_code == 201, made.text
        assert "stale" not in made.json().get("drawn_on", {})
        return made.headers["location"], made.json()["id"]

    following = {"kind": "table", "source": {"dataset": rig.dataset}}
    live, first = create("a", following)
    _, second = create("b", {**following, "title": "Second"})
    pinned, fixed = create(
        "c", {**following, "source": {"dataset": rig.dataset, "version": version}}
    )
    note, words = create("d", {"kind": "note", "text": "Words"})
    page, _ = create("e", {"kind": "page", "items": [first, second, fixed, words]})

    made = client.get(live, headers=headers)
    revised = _patch(client, live, {"title": "Revised"}, headers, etag=made.headers["etag"])
    assert revised.status_code == 200, revised.text
    assert revised.json()["drawn_on"]["version"] == version
    assert "stale" not in revised.json()["drawn_on"]

    fresh = client.get(live)
    assert fresh.json()["drawn_on"]["stale"] is False
    _sql("UPDATE datasets.v2_dataset SET stale_at = now() WHERE dataset_id = %s", rig.dataset)
    read_heads = []
    get_heads = v2_versions.get_heads
    monkeypatch.setattr(
        v2_versions, "get_heads", lambda tx, keys: read_heads.extend(keys) or get_heads(tx, keys)
    )

    behind = client.get(live)
    assert behind.json()["drawn_on"]["stale"] is True
    assert behind.headers["etag"] != fresh.headers["etag"]
    assert schema_errors("Component", behind.json()) == []
    assert "stale" not in client.get(pinned).json()["drawn_on"]
    assert "drawn_on" not in client.get(note).json()

    assert "stale_reason" not in behind.json()["drawn_on"]
    refusal = {
        "problem": {"cause": "stock_added_over_years", "detail": "Adds years."},
        "inputs": {},
        "activation": None,
        "read_at": _sql("SELECT clock_timestamp()")[0][0].isoformat(),
        "rules": SHARED_AMOUNTS_RULES,
        "build_rules": BUILD_RULES,
        "of_a_later_image": True,
    }
    _sql(
        "UPDATE datasets.v2_dataset SET head_refused = %s::jsonb WHERE dataset_id = %s",
        json.dumps(refusal),
        rig.dataset,
    )
    for cause, reason in (
        ("stock_added_over_years", "stock_added_over_years"),
        ("unit_heterogeneous", "unlike_units"),
        ("composed_unit_sum_unsupported", "ratio_added_over_years"),
    ):
        _sql(
            "UPDATE datasets.v2_dataset SET head_refused = "
            "jsonb_set(head_refused, '{problem,cause}', to_jsonb(%s::text)) WHERE dataset_id = %s",
            cause,
            rig.dataset,
        )
        held = client.get(live).json()
        assert held["drawn_on"]["stale_reason"] == reason
        assert schema_errors("Component", held) == []
    # A build is due again, and nothing is known of how it ends.
    _sql("UPDATE datasets.v2_dataset SET stale_at = now() WHERE dataset_id = %s", rig.dataset)
    behind = client.get(live)
    assert behind.json()["drawn_on"]["stale"] is True
    assert "stale_reason" not in behind.json()["drawn_on"]

    # A walk that outlasts its limit costs the reader the member alone.
    walk = components.dataset_stale_reasons
    with monkeypatch.context() as slow:
        slow.setattr(components, "_FRESHNESS_SECONDS", 0.3)
        slow.setattr(
            components,
            "dataset_stale_reasons",
            lambda tx, *args, **kwargs: (
                tx.execute("SELECT pg_sleep(2)") or walk(tx, *args, **kwargs)
            ),
        )
        late = client.get(live)
    assert late.status_code == 200, late.text
    assert late.json()["payload"] == behind.json()["payload"]
    assert "stale" not in late.json()["drawn_on"]

    def unreadable(*args: object, **kwargs: object) -> None:
        raise IdentityError("schema_violation", "a stored definition that no longer reads")

    with monkeypatch.context() as broken:
        broken.setattr(components, "dataset_stale_reasons", unreadable)
        unread = client.get(live)
    assert unread.status_code == 200, unread.text
    assert "stale" not in unread.json()["drawn_on"]

    read_heads.clear()
    expanded = client.get(page + "?expand=items").json()
    assert "drawn_on" not in expanded
    stated = [item.get("drawn_on", {}).get("stale") for item in expanded["items"]]
    assert stated == [True, True, None, None]
    assert read_heads == [rig.dataset]

    # A newer head that is fresh: the drawing is behind it until the pinned map names the drawn
    # version as that head.
    _sql("UPDATE datasets.v2_dataset SET stale_at = NULL WHERE dataset_id = %s", rig.dataset)
    newer = "cv_" + "6" * 32
    _publish_countries(store, rig, version, newer, ("country/KEN",))
    assert client.get(live).json()["drawn_on"]["stale"] is True
    with store.transaction() as tx:
        assert insert_pinned_mapping(
            tx, PinnedMapping(rig.dataset, version, rig.dataset, newer, support="rows_equal")
        )
    assert client.get(live).json()["drawn_on"]["stale"] is False


def test_a_create_replays_by_caller_and_key_and_can_be_read_while_writes_are_off(
    store, presentation, tmp_path, monkeypatch
):
    mint = install_signer(tmp_path, monkeypatch)
    headers, key = mint(), {"Idempotency-Key": "a" * 16}
    client, rig = _writer_client(store, presentation, tmp_path)
    assert rig.post().status_code == 201
    body = {"kind": "note", "title": "Saved"}
    first = client.post(_PATH, json=body, headers=headers | key)
    assert first.status_code == 201, first.text
    path = first.headers["location"]
    assert first.headers["x-ratelimit-limit"] == "60"
    edited = _patch(client, path, {"text": "Later"}, headers, etag=first.headers["etag"])
    assert edited.status_code == 200, edited.text
    replay = client.post(_PATH, json={**body, "published": True}, headers=headers | key)
    assert (replay.status_code, replay.json()) == (200, edited.json())
    assert _component_count() == 2

    reused = client.post(_PATH, json={**body, "title": "Other"}, headers=headers | key)
    assert (reused.status_code, reused.json()["code"]) == (422, "idempotency_key_reused")
    assert reused.json()["action"] == "fix" and path not in reused.text
    assert _component_count() == 2 and _components(presentation) == {first.json()["id"]}

    sized = {"kind": "table", "source": {"dataset": rig.dataset}}
    sizes = headers | {"Idempotency-Key": "limit-by-its-value"}
    replies = [
        client.post(_PATH, json={**sized, "select": {"limit": limit}}, headers=sizes)
        for limit in (10, 10.0, 11)
    ]
    assert [reply.status_code for reply in replies] == [201, 200, 422], replies[1].text

    second = client.post(_PATH, json=body, headers=headers | {"Idempotency-Key": "A-_" + "z" * 125})
    assert second.status_code == 201, second.text
    guest = "guest_" + "a" * 26
    for caller in (
        mint(sub="other"),
        mint(tier="guest", sub=guest, scope="components", adr=ADDRESS),
        {"x-dfo-caller-principal": "caller-secret", "x-dfo-caller": ADDRESS},
    ):
        theirs = {**body, "title": "Theirs"}
        replies = [client.post(_PATH, json=theirs, headers=caller | key) for _ in range(2)]
        assert [reply.status_code for reply in replies] == [201, 200], replies[0].text
        assert replies[0].json()["id"] == replies[1].json()["id"]
    assert len(_components(presentation)) == 6
    again = client.post(_PATH, json=body, headers=headers | key)
    assert again.status_code == 200 and again.json()["id"] == first.json()["id"], again.text

    assert client.get(path).json()["title"] == "Saved"


@pytest.mark.parametrize("ended", ["moved", "deleted"])
def test_a_create_replays_only_for_an_active_owner(
    store, presentation, tmp_path, monkeypatch, ended
):
    from dfo_apis.presentation.components.accounts import delete_account, move_guest

    mint = install_signer(tmp_path, monkeypatch)
    client, rig = _writer_client(store, presentation, tmp_path)
    owner = mint()
    if ended == "moved":
        owner = mint(tier="guest", sub=GUEST, scope="components", adr=ADDRESS)
        owner["x-dfo-caller-principal"] = "caller-secret"
    bodies = {
        "public-note-0001": {"kind": "note", "text": "Public"},
        "private-note-001": {"kind": "note", "text": "Private", "published": False},
    }
    for key, body in bodies.items():
        made = client.post(_PATH, json=body, headers=owner | {"Idempotency-Key": key})
        assert made.status_code == 201, made.text
    if ended == "moved":
        copies = rig.runtime.build_services.copies
        assert copies is not None
        move_guest(
            presentation=presentation, datasets=store, copies=copies, guest=GUEST, user="account"
        )
    else:
        delete_account(presentation=presentation, datasets=store, user="website-user")
    before = _components(presentation)
    for key, body in bodies.items():
        for sent in (body, {**body, "text": "Other"}):
            gone = client.post(_PATH, json=sent, headers=owner | {"Idempotency-Key": key})
            assert (gone.status_code, gone.json()["code"]) == (410, "subject_inactive"), sent
    assert _components(presentation) == before


def test_a_retry_that_overlaps_the_withdrawal_of_its_component_makes_a_new_one(
    store, presentation, tmp_path, monkeypatch
):
    from dfo_apis.presentation.components import write

    owner = install_signer(tmp_path, monkeypatch)()
    create = owner | {"Idempotency-Key": "a" * 16}
    client, _ = _writer_client(store, presentation, tmp_path)
    body = {"kind": "note", "title": "Saved"}
    first = client.post(_PATH, json=body, headers=create)
    read, reads = write.stored_component, []

    def withdraw_then_read(tx, component_id):
        reads.append(component_id)
        if len(reads) == 1:
            gone = client.delete(
                first.headers["location"], headers=owner | {"If-Match": first.headers["etag"]}
            )
            assert gone.status_code == 200, gone.text
        return read(tx, component_id)

    monkeypatch.setattr(write, "stored_component", withdraw_then_read)
    retried = client.post(_PATH, json=body, headers=create)
    assert retried.status_code == 201, retried.text
    assert reads == [first.json()["id"], first.json()["id"], retried.json()["id"]]
    assert _component_count() == len(_components(presentation)) == 2


def test_a_create_needs_one_well_formed_idempotency_key(store, presentation, tmp_path, monkeypatch):
    headers = install_signer(tmp_path, monkeypatch)()
    client, _ = _writer_client(store, presentation, tmp_path)
    good = "a" * 16
    for keys in ((), ("a" * 15,), ("a" * 129,), ("a" * 16 + ".",), (good, good)):
        sent = [*headers.items(), *(("Idempotency-Key", key) for key in keys)]
        refused = client.request("POST", _PATH, json={"kind": "note"}, headers=sent)
        assert (refused.status_code, refused.json()["code"]) == (400, "request_invalid"), keys
        assert "Idempotency-Key" in refused.json()["detail"]
    assert _components(presentation) == set() and _component_count() == 0


def test_concurrent_creates_under_one_key_with_different_bodies_write_one_component(
    store, presentation, tmp_path, monkeypatch
):
    from dfo_apis.v2 import component_writes

    headers = install_signer(tmp_path, monkeypatch)() | {"Idempotency-Key": "a" * 16}
    client, _ = _writer_client(store, presentation, tmp_path)
    replay, both = component_writes.replay_component_write, Barrier(2)

    def replay_then_wait(**kwargs):
        found = replay(**kwargs)
        assert found is None
        both.wait(5)
        return found

    monkeypatch.setattr(component_writes, "replay_component_write", replay_then_wait)
    with ThreadPoolExecutor(max_workers=2) as threads:
        requests = {
            title: threads.submit(
                copy_context().run,
                client.post,
                _PATH,
                json={"kind": "note", "title": title},
                headers=headers,
            )
            for title in ("One", "Two")
        }
        replies = {title: request.result(10) for title, request in requests.items()}
    won, lost = sorted(replies, key=lambda title: replies[title].status_code)
    assert (replies[won].status_code, replies[won].json()["title"]) == (201, won)
    assert (replies[lost].status_code, replies[lost].json()["code"]) == (
        422,
        "idempotency_key_reused",
    )
    assert _components(presentation) == {replies[won].json()["id"]} and _component_count() == 1


def test_an_idempotency_key_lasts_24_hours(store, presentation, tmp_path, monkeypatch):
    headers = install_signer(tmp_path, monkeypatch)() | {"Idempotency-Key": "a" * 16}
    client, _ = _writer_client(store, presentation, tmp_path)
    body = {"kind": "note", "title": "Saved"}
    first = client.post(_PATH, json=body, headers=headers).json()["id"]
    replies = []
    for hours in (23, 25):
        with presentation.transaction() as tx:
            tx.execute(
                "UPDATE presentation.component_write SET created_at = now() - make_interval(hours => %s)",
                (hours,),
            )
        replies.append(client.post(_PATH, json=body, headers=headers))
    assert [reply.status_code for reply in replies] == [200, 201]
    assert replies[0].json()["id"] == first != replies[1].json()["id"]


def test_a_deleted_accounts_token_is_refused_as_inactive_and_a_missing_scope_as_forbidden(
    store, presentation, tmp_path, monkeypatch
):
    from dfo_apis.presentation.components.accounts import delete_account

    mint = install_signer(tmp_path, monkeypatch)
    client, _ = _writer_client(store, presentation, tmp_path)
    delete_account(presentation=presentation, datasets=store, user="website-user")
    gone = client.post(_PATH, json={"kind": "note"}, headers=mint())
    assert (gone.status_code, gone.json()["code"], gone.json()["action"]) == (
        410,
        "subject_inactive",
        "stop",
    )
    unscoped = client.post(_PATH, json={"kind": "note"}, headers=mint(sub="other", scope="builds"))
    assert (unscoped.status_code, unscoped.json()["code"]) == (403, "forbidden")
    assert _components(presentation) == set()


def test_closing_an_account_ends_public_access_to_its_components_before_they_are_withdrawn(
    store, presentation, tmp_path, monkeypatch
):
    """What the account made and what its guest made are both gone for a reader, by id, by revision,
    in the Library and on another account's page, while every withdrawal fails."""
    from dfo_apis.presentation.components import accounts

    mint = install_signer(tmp_path, monkeypatch)
    client, _ = _writer_client(store, presentation, tmp_path)
    guest = mint(tier="guest", sub=GUEST, scope="components", adr=ADDRESS)
    guest["x-dfo-caller-principal"] = "caller-secret"
    curator = mint(tier="first-party", sub="curator", scope="components listed")
    paths = []
    for place, maker in enumerate((mint(), guest, mint(sub="another"))):
        key = {"Idempotency-Key": f"account-note-{place:04}"}
        made = client.post(_PATH, json={"kind": "note", "text": "Words"}, headers=maker | key)
        assert made.status_code == 201, made.text
        paths.append(made.headers["location"])
        etag = client.get(paths[-1], headers=curator).headers["etag"]
        listed = _patch(client, paths[-1], {"listed": True}, curator, etag=etag)
        assert listed.status_code == 200, listed.text
    ids = [path.rpartition("/")[2] for path in paths]
    page = client.post(_PATH, json={"kind": "page", "items": ids}, headers=mint(sub="another"))
    assert page.status_code == 201, page.text
    user = v2_components.Owner(kind="user", subject="website-user")
    with presentation.transaction() as tx:
        v2_components.fence_subject(
            tx, v2_components.Owner(kind="guest", subject=GUEST), moved_to=user
        )
    assert [client.get(path).status_code for path in paths] == [200, 200, 200]

    def fail(**kwargs):
        raise OSError("the database is unavailable")

    monkeypatch.setattr(accounts, "withdraw_component", fail)
    closed = accounts.delete_account(presentation=presentation, datasets=store, user="website-user")

    assert not closed.erased
    for path in paths[:2]:
        for address in (path, f"{path}?revision=1"):
            gone = client.get(address)
            assert (gone.status_code, gone.json()["code"]) == (410, "component_withdrawn")
    assert client.get(paths[2]).status_code == 200
    library = client.get(f"{_PATH}?listed=true")
    assert library.status_code == 200, library.text
    assert [item["id"] for item in library.json()["items"]] == ids[2:]
    items = client.get(page.headers["location"] + "?expand=items").json()["items"]
    assert [item if isinstance(item, str) else item["text"] for item in items] == [
        *ids[:2],
        "Words",
    ]


def test_live_runtime_keeps_component_files_and_accepts_edit_validators_for_a_gzip_client(
    store, presentation, tmp_path, monkeypatch, serve_catalogue
):
    owner = {**install_signer(tmp_path, monkeypatch)(), "Accept-Encoding": "gzip"}
    rig = _rig(store, tmp_path)
    built = rig.post()
    assert built.status_code == 201, built.text
    version = built.json()["id"]
    files = rig.runtime.files
    artefacts = LiveArtifactStore(
        buckets={Tier.working: "working", Tier.pinned: "pinned"},
        client=object(),
        inventory=object(),
    )

    def named_copies(*, source, target):
        assert (source, target) == (Tier.working, Tier.pinned)
        return rig.runtime.build_services.copies

    monkeypatch.setattr(artefacts, "named_copies", named_copies)
    monkeypatch.setattr(provider, "shared_pool", lambda: store.connections)
    monkeypatch.setattr(provider, "close_shared_pool", lambda: None)
    deps = DepsCell(
        SimpleNamespace(
            artifact_store=artefacts,
            settings=rig.runtime.settings,
            task_client=rig.tasks,
            enrichment=None,
        )
    )

    def live_client():
        serve_catalogue(FakeCatalogue())
        app = FastAPI()
        app.add_middleware(BufferedGzipMiddleware)
        mount_v2(
            app,
            build_v2_app(
                [RouteGroup.COMPONENTS],
                datasets_deps=deps,
                component_store=presentation,
            ),
        )
        return ComponentClient(app)

    body = {
        "kind": "source",
        "source": {"dataset": rig.dataset, "version": version},
        "text": "Full component description. " * 35,
    }
    with live_client() as client:
        created = client.post(_PATH, json=body, headers=owner)
        assert created.status_code == 201, created.text
        path = created.headers["location"]
        assert len(created.content) > 1024
        assert list(files.pinned.root.rglob("*.parquet"))
        saved = client.get(path, headers=owner)
        etag = saved.headers["etag"]
        assert created.headers["etag"] == _state_of(etag)
        assert _body_of(etag) == strong_etag(saved.content)
        weak = _patch(client, path, {"title": "Edited"}, owner, etag=f"W/{etag}")
        assert (weak.status_code, weak.json()["code"], weak.headers["etag"]) == (
            412,
            "edit_conflict",
            _state_of(etag),
        )
        revised = _patch(client, path, {"title": "Edited"}, owner, etag=etag)
        assert revised.status_code == 200 and revised.json()["title"] == "Edited", revised.text
        etag = revised.headers["etag"]

    with live_client() as client:
        assert _state_of(client.get(path, headers=owner).headers["etag"]) == etag
        stale = client.delete(path, headers={**owner, "If-Match": '"stale"'})
        assert (stale.status_code, stale.json()["code"], stale.headers["etag"]) == (
            412,
            "edit_conflict",
            _state_of(etag),
        )
        assert stale.headers["cache-control"] == "no-store, no-transform"
        assert client.delete(path, headers={**owner, "If-Match": etag}).status_code == 200
        assert client.get(path).json()["code"] == "component_withdrawn"


def test_relayed_tokenless_create_is_published_ownerless_and_counted_by_address(
    store, presentation, tmp_path, monkeypatch
):
    curator = install_signer(tmp_path, monkeypatch)(
        tier="first-party", sub="curator", scope="components listed"
    )
    client, _ = _writer_client(store, presentation, tmp_path)
    forwarded = {"x-dfo-caller-principal": "caller-secret", "x-dfo-caller": ADDRESS}
    first = client.post(_PATH, json={"kind": "note", "title": "Relay"}, headers=forwarded)
    assert first.status_code == 201, first.text
    # A note draws no version, so it has none to keep.
    assert first.json()["published"] and "warnings" not in first.json()
    # A public read's ETag is the digest alone, so the curator's first write meets the conflict
    # and takes the validator from it.
    public = client.get(first.headers["location"]).headers["etag"]
    first_try = _patch(client, first.headers["location"], {"listed": True}, curator, etag=public)
    assert first_try.status_code == 412
    listed = _patch(
        client,
        first.headers["location"],
        {"listed": True},
        curator,
        etag=first_try.json()["current"],
    )
    assert listed.status_code == 200 and listed.json()["listed"] is True
    with presentation.transaction() as tx:
        row = tx.fetch_one("SELECT owner, address_key FROM presentation.v2_component")
    assert row == {"owner": None, "address_key": ADDRESS}
    counted = (
        "SELECT caller_key, class, count FROM datasets.daily_count WHERE class <> 'read-heavy'"
    )
    assert _sql(counted) == [(ADDRESS, "component", 1)]


def test_owner_delete_validates_then_commits_a_durable_withdrawal(
    store, presentation, tmp_path, monkeypatch
):
    headers = install_signer(tmp_path, monkeypatch)()
    client, _ = _writer_client(store, presentation, tmp_path)
    headers["Accept-Encoding"] = "gzip"
    created = client.post(
        _PATH, json={"kind": "note", "text": "A long note. " * 75}, headers=headers
    )
    assert created.status_code == 201, created.text
    path = created.headers["location"]
    read = client.get(path, headers=headers)
    etag = read.headers["etag"]
    assert len(created.content) > 1024 and created.headers["etag"] == _state_of(etag)
    assert _body_of(etag) == strong_etag(read.content)
    weak = client.delete(path, headers={**headers, "If-Match": f"W/{etag}"})
    assert (weak.status_code, weak.json()["code"]) == (412, "edit_conflict")
    assert client.delete(path, headers=headers).status_code == 428
    stale = client.delete(path, headers={**headers, "If-Match": '"bad"'})
    current = _state_of(etag)
    assert (stale.status_code, stale.json()["current"], stale.headers["etag"]) == (
        412,
        current,
        current,
    )
    expected = {**headers, "If-Match": etag}
    for _ in range(2):
        gone = client.delete(path, headers=expected)
        assert gone.status_code == 200, gone.text
        assert gone.json() == created.json() | {"withdrawn": True}
        assert schema_errors("ComponentStored", gone.json()) == []
    assert client.get(path).status_code == 410
    with presentation.transaction() as tx:
        row = tx.fetch_one("SELECT cause, released_at FROM presentation.component_withdrawal")
    assert row and row["released_at"] is not None
    assert _sql("SELECT count FROM datasets.daily_count WHERE class = 'component'") == [(1,)]


_SCOTLAND = "\U0001f3f4\U000e0067\U000e0062\U000e0073\U000e0063\U000e0074\U000e007f"


def test_notes_accept_multilingual_text_but_refuse_characters_a_page_does_not_show(
    store, presentation, tmp_path, monkeypatch
):
    owner = install_signer(tmp_path, monkeypatch)()
    client, _ = _writer_client(store, presentation, tmp_path)
    # Marks of direction, a joiner of a script and of an emoji, a selector, and the flag of Scotland.
    original = {
        "kind": "note",
        "title": f"«Afrique\u00a0» \u200f\u05e9\u05dc\u05d5\u05dd\u200e \u061c {_SCOTLAND}",
        "text": f"First.\n\nSecond. 👨‍👩‍👧‍👦 \u2764\ufe0f \u2764\ufe0f\u200d\U0001f525 \u0645\u06cc\u200c\u062e\u0648\u0627\u0647\u0645 {_SCOTLAND}{_SCOTLAND}"
        # Emoji before marks of direction, Mongolian, Hebrew with a grapheme joiner, and old Hangul.
        " \u2764\ufe0f\u200f\u200e\u061c \u182c\u180e\u1820 \u05d0\u05b8\u034f\u05b4 \u115f\u1160\u11a8",
    }
    created = client.post(_PATH, json=original, headers=owner)
    assert created.status_code == 201, created.text
    assert {key: created.json()[key] for key in original} == original
    path, etag = created.headers["location"], created.headers["etag"]
    for unseen, named in (
        ("\x1b", "U+001B"),
        ("\U000e0041", "U+E0041"),
        (_SCOTLAND[:-1], "U+E0067"),
        ("\U0001f3f4" + "\U000e0061" * 20 + "\U000e007f", "U+E0061"),
        ("\U000e0100", "U+E0100"),
        ("\U000e01ef", "U+E01EF"),
        ("\ufe0f\ufe0e", "U+FE0E"),
        ("\u2060", "U+2060"),
        ("\u2062", "U+2062"),
        ("\u3164", "U+3164"),
        ("\uffa0", "U+FFA0"),
        ("\U000e0fff", "U+E0FFF"),
        ("\u200c\u200d\u200c", "U+200C"),
        ("\u034f\u115f\u180e", "U+180E"),
        ("\u200d\u200e\u200d\u200f\u061c", "U+061C"),
        ("\u2028", "U+2028"),
        ("\u2029", "U+2029"),
    ):
        title, text = ({member: f"Invalid{unseen}"} for member in ("title", "text"))
        for denied, pointer in (
            (client.post(_PATH, json={"kind": "note", **title}, headers=owner), "/title"),
            (_patch(client, path, text, owner, etag=etag), "/text"),
        ):
            problem = denied.json()
            assert (denied.status_code, problem["code"]) == (400, "request_invalid"), problem
            assert problem["pointer"] == pointer
            assert named in problem["detail"]


def test_a_component_is_stored_without_characters_that_reorder_or_pad_its_text(
    store, presentation, tmp_path, monkeypatch
):
    owner = install_signer(tmp_path, monkeypatch)()
    client, _ = _writer_client(store, presentation, tmp_path)
    dropped = "\u00ad\u200b\ufeff\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069\u206a\u206f"
    marked = {"title": "A" + "\u202e".join("id"), "text": "Net" + dropped + " aid"}

    created = client.post(_PATH, json={"kind": "note", **marked}, headers=owner)

    assert created.status_code == 201, created.text
    assert (created.json()["title"], created.json()["text"]) == ("Aid", "Net aid")
    path, etag = created.headers["location"], created.headers["etag"]
    edited = _patch(client, path, {"text": f"{dropped}Gross aid"}, owner, etag=etag)
    assert (edited.status_code, edited.json()["text"]) == (200, "Gross aid"), edited.text
    for member in ("title", "text"):
        for unseen in (dropped, " \u200f", "\ufe0f"):
            blank = client.post(_PATH, json={"kind": "note", member: unseen}, headers=owner)
            assert (blank.status_code, blank.json()["pointer"]) == (400, f"/{member}")
    page = {"kind": "page", "items": [{"kind": "note", "text": f"{dropped}New"}]}
    made = client.post(_PATH, json=page, headers=owner)
    assert made.status_code == 201, made.text
    (item,) = client.get(made.headers["location"] + "?expand=items").json()["items"]
    assert item["text"] == "New"
    # Words that are stored as the component has them state no change, so the page shows it.
    shown = {"from": path.rsplit("/", 1)[-1], "revision": 2, "title": "A\u200bid"}
    same = client.post(_PATH, json={"kind": "page", "items": [shown]}, headers=owner)
    assert same.status_code == 201, same.text
    (item,) = client.get(same.headers["location"] + "?expand=items").json()["items"]
    assert item["id"] == shown["from"]


def test_a_page_notes_a_component_whose_stored_text_a_request_could_not_state(
    store, presentation, tmp_path, monkeypatch
):
    from tests.apis.presentation.store.test_v2_component_map import _connect_as_migrator

    owner = install_signer(tmp_path, monkeypatch)()
    client, _ = _writer_client(store, presentation, tmp_path)
    (note,) = _notes(client, owner, 1)
    stored = "Old\u2060 text\u202e"
    connection = _connect_as_migrator(presentation)
    connection.cursor().execute(
        "UPDATE presentation.v2_component_revision SET editing_state = "
        "jsonb_set(editing_state, '{text}', to_jsonb(%s::text)) WHERE component_id = %s",
        (stored, note.json()["id"]),
    )
    connection.commit()

    def page(**changes):
        body = {"kind": "page", "items": [{"from": note.json()["id"], "revision": 1, **changes}]}
        return client.post(_PATH, json=body, headers=owner)

    noted = page(note="Mine\u200b.")
    assert noted.status_code == 201, noted.text
    (item,) = client.get(noted.headers["location"] + "?expand=items").json()["items"]
    assert item["text"] == f"{stored}\n\nMine."
    # The text sent back as it is stored states no change.
    assert page(text=stored, title="Named").status_code == 201
    for changes, pointer in (
        ({"note": "A\u2060"}, "/note"),
        ({"note": "\u200e"}, "/note"),
        ({"text": "A\u2060"}, "/text"),
    ):
        refused = page(**changes)
        assert (refused.status_code, refused.json()["pointer"]) == (400, f"/items/0{pointer}")


def test_recreating_a_withdrawn_component_starts_one_new_component_even_with_two_requests(
    store, presentation, tmp_path, monkeypatch
):
    from dfo_apis.datasets.serving.builds import component_retention

    owner = install_signer(tmp_path, monkeypatch)() | {"Idempotency-Key": "a" * 16}
    client, _ = _writer_client(store, presentation, tmp_path)
    payload = {"kind": "note", "title": "Same body"}
    first = client.post(_PATH, json=payload, headers=owner)
    assert first.status_code == 201
    original_path = first.headers["location"]
    assert (
        client.delete(
            original_path, headers={**owner, "If-Match": first.headers["etag"]}
        ).status_code
        == 200
    )
    reserve = component_retention.reserve
    concurrent = Barrier(2)

    def paired_reserve(*args, **kwargs):
        concurrent.wait(5)
        return reserve(*args, **kwargs)

    monkeypatch.setattr(component_retention, "reserve", paired_reserve)
    with ThreadPoolExecutor(max_workers=2) as threads:
        requests = [
            threads.submit(copy_context().run, client.post, _PATH, json=payload, headers=owner)
            for _ in range(2)
        ]
        responses = [request.result(10) for request in requests]
    assert sorted(response.status_code for response in responses) == [200, 201]
    ids = {response.json()["id"] for response in responses}
    assert len(ids) == 1 and first.json()["id"] not in ids
    assert client.get(original_path).json()["code"] == "component_withdrawn"
    assert _sql("SELECT count FROM datasets.daily_count WHERE class = 'component'") == [(2,)]

    monkeypatch.setattr(component_retention, "reserve", reserve)
    second = next(response for response in responses if response.status_code == 201)
    withdrawn = client.delete(
        second.headers["location"], headers={**owner, "If-Match": second.headers["etag"]}
    )
    assert withdrawn.status_code == 200, withdrawn.text
    other = client.post(_PATH, json={**payload, "title": "Other body"}, headers=owner)
    assert other.status_code == 201 and other.json()["title"] == "Other body", other.text


def test_an_owner_can_withdraw_an_expired_drawing_with_a_fresh_validator(
    store, presentation, tmp_path, monkeypatch
):
    from tests.apis.v2.token_support import GUEST

    mint = install_signer(tmp_path, monkeypatch)
    owner = {
        **mint(tier="guest", sub=GUEST, scope="components", adr=ADDRESS),
        "x-dfo-caller-principal": "caller-secret",
    }
    client, rig = _writer_client(store, presentation, tmp_path)
    version = rig.post().json()["id"]
    component = client.post(
        _PATH,
        json={"kind": "table", "source": {"dataset": rig.dataset, "version": version}},
        headers=owner,
    )
    assert component.status_code == 201, component.text
    path, old_etag = component.headers["location"], component.headers["etag"]
    assert _component_holds(version) == {component.json()["id"]}
    with store.transaction() as tx:
        tx.execute(
            "UPDATE datasets.v2_version SET expires_at = now() - interval '1 day' WHERE id = %s",
            (version,),
        )
    unavailable = client.get(path, headers=owner)
    assert (unavailable.status_code, unavailable.json()["code"]) == (410, "version_expired")
    etag = unavailable.headers["etag"]
    # The expired drawing leaves the stored state, which the earlier ETag leads with, alone.
    assert etag == unavailable.json()["current"] == _state_of(old_etag)
    assert "etag" not in client.get(path).headers
    stale = client.delete(path, headers={**owner, "If-Match": f"W/{etag}"})
    assert (stale.status_code, stale.json()["code"], stale.headers["etag"]) == (
        412,
        "edit_conflict",
        etag,
    )
    assert client.delete(path, headers={**owner, "If-Match": old_etag}).status_code == 200
    assert client.get(path, headers=owner).json()["code"] == "component_withdrawn"
    assert _component_holds(version) == set()


@pytest.mark.parametrize("tier", ["guest", "address"])
def test_a_published_component_without_an_account_is_read_past_thirty_days(
    store, presentation, tmp_path, monkeypatch, tier
):
    """A live and a fixed one hold their version, whose one pinned copy spends one unit of each
    pin limit. An unpublish lets the guest's hold go."""
    caller = {"x-dfo-caller-principal": "caller-secret", "x-dfo-caller": ADDRESS}
    if tier == "guest":
        mint = install_signer(tmp_path, monkeypatch)
        caller |= mint(tier="guest", sub=GUEST, scope="components", adr=ADDRESS)
    client, rig = _writer_client(store, presentation, tmp_path)
    version = rig.post().json()["id"]
    live, fixed = (
        client.post(_PATH, json={"kind": "table", "source": source}, headers=caller)
        for source in ({"dataset": rig.dataset}, {"dataset": rig.dataset, "version": version})
    )
    assert live.status_code == fixed.status_code == 201, (live.text, fixed.text)
    assert _component_holds(version) == {live.json()["id"], fixed.json()["id"]}
    spent = _sql("SELECT caller_key, kind, count FROM datasets.caller_allowance ORDER BY kind")
    assert spent == [("all", "open_pin_budget", 1), (ADDRESS, "pin", 1), ("all", "pin_budget", 1)]

    _sql(
        "UPDATE datasets.v2_version SET built_at = built_at - interval '31 days', "
        "kept_at = kept_at - interval '31 days', expires_at = expires_at - interval '31 days' "
        "WHERE id = %s",
        version,
    )
    assert expiry.mark_expired(store) == 0
    for made in (live, fixed):
        read = client.get(made.headers["location"])
        assert read.status_code == 200, read.text
        assert read.json()["drawn_on"]["version"] == version
        assert "not_kept" not in {one["code"] for one in read.json().get("warnings", [])}
    if tier == "guest":
        hidden = _patch(
            client,
            live.headers["location"],
            {"published": False},
            caller,
            etag=live.headers["etag"],
        )
        assert hidden.status_code in (200, 204), hidden.text
        assert _component_holds(version) == {fixed.json()["id"]}


def test_an_owner_revises_an_unavailable_drawing_with_its_withdrawal_validator(
    store, presentation, tmp_path, monkeypatch
):
    from dfo_apis.v2 import component_page

    drawn = component_page.attach_drawing

    def unbindable(body, *args, **kwargs):
        if body.get("select") == {"limit": 1}:
            raise ProblemError("binding_invalid", detail="The selection no longer binds.")
        return drawn(body, *args, **kwargs)

    owner = install_signer(tmp_path, monkeypatch)()
    client, rig = _writer_client(store, presentation, tmp_path)
    version = rig.post().json()["id"]
    source = {"dataset": rig.dataset, "version": version}
    component = client.post(
        _PATH, json={"kind": "table", "source": source, "select": {"limit": 1}}, headers=owner
    )
    assert component.status_code == 201, component.text
    path, old_etag = component.headers["location"], component.headers["etag"]
    monkeypatch.setattr(component_page, "attach_drawing", unbindable)
    unavailable = client.get(path, headers=owner)
    assert (unavailable.status_code, unavailable.json()["code"]) == (422, "binding_invalid")
    etag = unavailable.headers["etag"]

    # The validator names the stored state, which the failed drawing left as it was.
    assert etag == _state_of(old_etag)
    # A title edit stores, since a write draws nothing it did not change.
    retitled = _patch(client, path, {"title": "Renamed"}, owner, etag=old_etag)
    assert retitled.status_code == 200
    assert retitled.headers["etag"] != etag
    stale = _patch(client, path, {"select": {"limit": 5}}, owner, etag=etag)
    assert (stale.status_code, stale.json()["current"]) == (412, retitled.headers["etag"])
    etag = retitled.headers["etag"]
    resourced = _patch(
        client, path, {"source": {**source, "version": "cv_" + "9" * 32}}, owner, etag=etag
    )
    assert (resourced.status_code, resourced.json()["code"]) == (404, "version_unknown")
    revised = _patch(client, path, {"select": {"limit": 5}}, owner, etag=etag)
    assert revised.status_code == 200, revised.text
    assert (revised.json()["revision"], revised.json()["select"]) == (3, {"limit": 5})
    assert revised.headers["etag"] == _state_of(client.get(path, headers=owner).headers["etag"])


def test_a_write_refuses_a_selection_whose_projected_rows_its_read_would_refuse(
    store, presentation, tmp_path, monkeypatch
):
    """A create or a revise whose stored rows fit but whose rows as the read sends them, with
    labels, pass the 2 MiB row envelope is refused with the read's code and stores nothing."""
    owner = install_signer(tmp_path, monkeypatch)()
    client, rig = _writer_client(store, presentation, tmp_path)
    version = rig.post().json()["id"]
    table = {"kind": "table", "source": {"dataset": rig.dataset, "version": version}}
    kept = client.post(_PATH, json={**table, "select": {"limit": 1}}, headers=owner)
    assert kept.status_code == 201, kept.text
    path = kept.headers["location"]
    before = _components(presentation)

    deps = rig.runtime.definition_deps()
    monkeypatch.setattr(
        deps,
        "enrichment",
        SimpleNamespace(lookup=lambda refs, **_: {ref: {"label": "K" * 2_200_000} for ref in refs}),
    )
    created = client.post(_PATH, json={**table, "select": {"limit": 2}}, headers=owner)
    # The read of the kept card now refuses too, and offers the owner its current validator.
    current = client.get(path, headers=owner)
    assert current.json()["code"] == "select_limit_exceeded"
    revised = _patch(client, path, {"select": {"limit": 2}}, owner, etag=current.headers["etag"])

    for refused in (created, revised):
        assert (refused.status_code, refused.json()["code"]) == (422, "select_limit_exceeded")
    assert _components(presentation) == before
    with presentation.transaction() as tx:
        row = tx.fetch_one(
            "SELECT current_revision FROM presentation.v2_component WHERE id = %s",
            (kept.json()["id"],),
        )
    assert row["current_revision"] == 1


class _GraphDown:
    """A label reader every read of which fails with `error`, and that counts its reads."""

    def __init__(self, error: Exception) -> None:
        self.error = error
        self.reads = 0

    def lookup(self, refs, *, deadline=None):
        self.reads += 1
        raise self.error


@pytest.mark.parametrize(
    "error",
    [GraphReadError("the graph is down"), GraphDeadlineExceededError("the graph timed out")],
    ids=["failing", "timing_out"],
)
def test_an_owner_takes_a_component_down_while_its_label_read_fails(
    store, presentation, tmp_path, monkeypatch, error
):
    """With the label read failing, a DELETE or an unpublish sent the ETag of an earlier
    good read commits without projecting or reading a label, and a replay of either answers
    the same. The owner's read answers its 503 with the withdrawal validator, which a
    takedown also takes; a change of state the owner did not make conflicts with `current`,
    and a retry with it commits. Anyone else's read answers the 503 without a validator."""
    owner = install_signer(tmp_path, monkeypatch)()
    client, rig = _writer_client(store, presentation, tmp_path)
    version = rig.post().json()["id"]
    table = {"kind": "table", "source": {"dataset": rig.dataset, "version": version}}
    made = [
        client.post(_PATH, json={**table, "select": {"limit": 1}}, headers=owner) for _ in range(4)
    ]
    assert all(created.status_code == 201 for created in made), made[0].text
    deleted, unpublished, read_first, moved = made
    labels = _GraphDown(error)
    monkeypatch.setattr(rig.runtime.definition_deps(), "enrichment", labels)
    projections: list[object] = []
    project = row_projection.projected_rows

    def spy(*args, **kwargs):
        projections.append(args)
        return project(*args, **kwargs)

    monkeypatch.setattr(row_projection, "projected_rows", spy)

    def drawless(write, created, etag):
        before = (labels.reads, len(projections))
        answer = write(created, etag)
        assert (labels.reads, len(projections)) == before, "a takedown drew the component"
        return answer

    def unpublish(created, etag):
        path = created.headers["location"]
        return _patch(client, path, {"published": False}, owner, etag=etag)

    def delete(created, etag):
        return client.delete(created.headers["location"], headers={**owner, "If-Match": etag})

    for write, created in ((delete, deleted), (unpublish, unpublished)):
        answer = drawless(write, created, created.headers["etag"])
        assert answer.status_code == 200, answer.text
        replay = drawless(write, created, created.headers["etag"])
        assert (replay.status_code, replay.headers.get("etag")) == (
            200,
            answer.headers.get("etag"),
        )
    assert unpublish(unpublished, "x").status_code == 412
    with presentation.transaction() as tx:
        rows = {
            row["id"]: row
            for row in tx.fetch_all(
                "SELECT c.id, c.withdrawn_at, r.editing_state FROM presentation.v2_component c "
                "JOIN presentation.v2_component_revision r ON r.component_id = c.id "
                "AND r.revision = c.current_revision WHERE c.id = ANY(%s)",
                ([deleted.json()["id"], unpublished.json()["id"]],),
            )
        }
    assert rows[deleted.json()["id"]]["withdrawn_at"] is not None
    assert rows[unpublished.json()["id"]]["editing_state"]["published"] is False

    read = client.get(read_first.headers["location"], headers=owner)
    assert (read.status_code, read.json()["code"]) == (503, "service_unavailable")
    assert read.headers["etag"] == read.json()["current"] == _state_of(read_first.headers["etag"])
    assert read.headers["retry-after"]
    public = client.get(read_first.headers["location"])
    assert (public.status_code, public.json()["code"]) == (503, "service_unavailable")
    assert "etag" not in public.headers and "current" not in public.json()
    assert drawless(delete, read_first, read.headers["etag"]).status_code == 200

    # The component pass switching a drawing raises the stored state_seq.
    with presentation.transaction() as tx:
        tx.execute(
            "UPDATE presentation.v2_component SET state_seq = state_seq + 1 WHERE id = %s",
            (moved.json()["id"],),
        )
    stale = drawless(delete, moved, moved.headers["etag"])
    assert (stale.status_code, stale.json()["code"]) == (412, "edit_conflict")
    assert stale.headers["etag"] == stale.json()["current"] != _state_of(moved.headers["etag"])
    assert drawless(delete, moved, stale.json()["current"]).status_code == 200


@pytest.mark.parametrize(
    "error",
    [GraphReadError("the graph is down"), GraphDeadlineExceededError("the graph timed out")],
    ids=["labels_failing", "labels_timing_out"],
)
def test_a_new_selection_whose_labels_cannot_be_read_stores_nothing(
    store, presentation, tmp_path, monkeypatch, error
):
    """A patch that changes `select` projects the new rows before it stores them, so with the
    label read failing it answers an uncached 503 without a validator, and the owner's next
    read serves the component unchanged under its old ETag."""
    owner = install_signer(tmp_path, monkeypatch)()
    client, rig = _writer_client(store, presentation, tmp_path)
    version = rig.post().json()["id"]
    table = {"kind": "table", "source": {"dataset": rig.dataset, "version": version}}
    created = client.post(_PATH, json={**table, "select": {"limit": 1}}, headers=owner)
    assert created.status_code == 201, created.text
    path, etag = created.headers["location"], created.headers["etag"]
    before = client.get(path, headers=owner)
    with monkeypatch.context() as down:
        down.setattr(rig.runtime.definition_deps(), "enrichment", _GraphDown(error))
        refused = _patch(client, path, {"select": {"limit": 2}}, owner, etag=etag)
    assert (refused.status_code, refused.json()["code"]) == (503, "service_unavailable")
    assert refused.headers["cache-control"] == "no-store"
    assert "etag" not in refused.headers and "current" not in refused.json()
    after = client.get(path, headers=owner)
    assert after.status_code == 200 and _state_of(after.headers["etag"]) == etag
    assert after.json() == before.json()


def test_a_hidden_change_of_state_leaves_a_public_etag_alone(
    store, presentation, tmp_path, monkeypatch
):
    """A public read's ETag is the body's digest alone, so a change of the stored state the
    body does not show leaves it alone, while the owner's ETag leads with the new state."""
    owner = install_signer(tmp_path, monkeypatch)()
    client, _ = _writer_client(store, presentation, tmp_path)
    created = client.post(_PATH, json={"kind": "note", "title": "Kept"}, headers=owner)
    path = created.headers["location"]
    public, owned = client.get(path), client.get(path, headers=owner)
    assert public.headers["etag"] == strong_etag(public.content) == _body_of(owned.headers["etag"])
    with presentation.transaction() as tx:
        tx.execute(
            "UPDATE presentation.v2_component SET state_seq = state_seq + 1 WHERE id = %s",
            (created.json()["id"],),
        )
    assert client.get(path).headers["etag"] == public.headers["etag"]
    after = client.get(path, headers=owner).headers["etag"]
    assert _body_of(after) == _body_of(owned.headers["etag"])
    assert _state_of(after) != _state_of(owned.headers["etag"])


class _HangingGraph:
    """A label reader that sleeps to the deadline bound where it is called, then `late` seconds
    more, before it fails."""

    def __init__(self, late: float = 0.0) -> None:
        self.late = late

    def lookup(self, refs, *, deadline=None):
        time.sleep(max(0.0, bounded_deadline(deadline) - time.monotonic()) + self.late)
        raise GraphDeadlineExceededError("the graph timed out")


def test_a_stored_change_reads_no_label(store, presentation, tmp_path, monkeypatch):
    """A title edit answers what it stored, whatever the state of the label read."""

    owner = install_signer(tmp_path, monkeypatch)()
    client, rig = _writer_client(store, presentation, tmp_path)
    version = rig.post().json()["id"]
    table = {"kind": "table", "source": {"dataset": rig.dataset, "version": version}}
    created = client.post(_PATH, json=table, headers=owner)
    path, etag = created.headers["location"], created.headers["etag"]
    labels = _GraphDown(GraphReadError("the graph is down"))
    monkeypatch.setattr(rig.runtime.definition_deps(), "enrichment", labels)
    answer = _patch(client, path, {"title": "Stored"}, owner, etag=etag)
    assert (answer.status_code, answer.json()["title"]) == (200, "Stored"), answer.text
    fixed = _fix(client, path, owner, etag=answer.headers["etag"])
    assert (fixed.status_code, fixed.json()["revision"]) == (200, 3), fixed.text
    assert labels.reads == 0
    for written in (created, answer, fixed):
        assert schema_errors("ComponentStored", written.json()) == []
        assert written.json()["drawn_on"].keys() == {"version", "since"}
        assert {"payload", "links", "warnings", "history"}.isdisjoint(written.json())


@pytest.mark.parametrize("late", [0.0, 1.0], ids=["at_its_deadline", "past_the_request"])
def test_an_owners_read_that_times_out_has_the_validator_a_takedown_needs(
    store, presentation, tmp_path, monkeypatch, late
):
    """Every form of an owner's read whose label read hangs answers 503 with the withdrawal
    validator, whichever of the read and the request gives up first."""

    owner = install_signer(tmp_path, monkeypatch)()
    client, rig = _writer_client(store, presentation, tmp_path)
    version = rig.post().json()["id"]
    table = {"kind": "table", "source": {"dataset": rig.dataset, "version": version}}
    created = client.post(_PATH, json=table, headers=owner)
    path, current = created.headers["location"], _state_of(created.headers["etag"])
    monkeypatch.setattr(rig.runtime.definition_deps(), "enrichment", _HangingGraph(late))
    with monkeypatch.context() as short:
        short.setattr(components, "PRESENTATION_COMPONENTS_TIMEOUT_SECONDS", 0.5)
        for query in ("", "?format=csv", "?format=png", "?expand=items"):
            read = client.get(path + query, headers=owner)
            assert (read.status_code, read.json()["code"]) == (503, "service_unavailable")
            assert read.headers["etag"] == read.json()["current"] == current, query
        public = client.get(path)
        assert public.status_code == 503 and "etag" not in public.headers
    taken = client.delete(path, headers={**owner, "If-Match": current})
    assert taken.status_code == 200, taken.text


def test_no_failure_after_the_commit_turns_a_stored_write_into_an_error(
    store, presentation, tmp_path, monkeypatch, caplog
):
    """When the settlement fails once a write has committed, each write answers the state it
    stored, and the log names the component by its digest."""
    owner = install_signer(tmp_path, monkeypatch)()
    client, _ = _writer_client(store, presentation, tmp_path)
    created = client.post(_PATH, json={"kind": "note", "title": "First"}, headers=owner)
    path, etag = created.headers["location"], created.headers["etag"]

    def fails(*_args, **_kwargs):
        raise RuntimeError("the store failed")

    caplog.set_level(logging.WARNING, logger="dfo_apis.v2.component_writes")
    with monkeypatch.context() as broken:
        broken.setattr("dfo_apis.datasets.serving.builds.component_retention.settle", fails)
        for change in ({"title": "Second"}, {"published": False}):
            answer = _patch(client, path, change, owner, etag=etag)
            assert answer.status_code == 200, answer.text
            assert _current_state(presentation, created.json()["id"]).items() >= change.items()
            assert answer.json().items() >= change.items()
            etag = answer.headers["etag"]
        assert client.delete(path, headers={**owner, "If-Match": etag}).status_code == 200
    lines = [r.getMessage() for r in caplog.records if "answered_unsettled" in r.getMessage()]
    assert len(lines) == 3 and created.json()["id"] not in "".join(lines)
    assert all(key_digest("component", created.json()["id"]) in line for line in lines)
    assert client.get(path, headers=owner).json()["code"] == "component_withdrawn"


def test_a_replayed_edit_is_confirmed_only_while_its_state_stands(
    store, presentation, tmp_path, monkeypatch
):
    """An identical unpublish answers as the first did while the state it stored stands, 412
    with the current validator once the owner has republished, and 410 once the component is
    withdrawn. A replayed DELETE still answers 200."""
    owner = install_signer(tmp_path, monkeypatch)()
    client, _ = _writer_client(store, presentation, tmp_path)
    created = client.post(_PATH, json={"kind": "note", "title": "Kept"}, headers=owner)
    path, first = created.headers["location"], created.headers["etag"]

    def unpublish():
        return _patch(client, path, {"published": False}, owner, etag=first)

    hidden, again = unpublish(), unpublish()
    assert (hidden.status_code, again.status_code) == (200, 200)
    assert again.headers["etag"] == hidden.headers["etag"]
    shown = _patch(client, path, {"published": True}, owner, etag=hidden.headers["etag"])
    assert shown.status_code == 200, shown.text
    replay = unpublish()
    assert (replay.status_code, replay.json()["code"]) == (412, "edit_conflict")
    current = _state_of(shown.headers["etag"])
    assert replay.headers["etag"] == replay.json()["current"] == current
    for _ in range(2):
        assert client.delete(path, headers={**owner, "If-Match": current}).status_code == 200
    gone = unpublish()
    assert (gone.status_code, gone.json()["code"]) == (410, "component_withdrawn")


def test_a_retry_of_an_unsettled_write_answers_from_the_stored_state(
    store, presentation, tmp_path, monkeypatch
):
    """A retry of a write that committed and has yet to settle answers 200 with the same tag
    when the settlement fails again, and 412 once another write has changed the state."""
    from dfo_apis.datasets.serving.builds import component_retention

    owner = install_signer(tmp_path, monkeypatch)()
    client, _ = _writer_client(store, presentation, tmp_path)
    created = client.post(_PATH, json={"kind": "note", "title": "First"}, headers=owner)
    path, etag = created.headers["location"], created.headers["etag"]

    def fails(*_args, **_kwargs):
        raise RuntimeError("the store failed")

    monkeypatch.setattr(component_retention, "settle", fails)
    first, retry = (_patch(client, path, {"title": "Second"}, owner, etag=etag) for _ in range(2))
    assert (first.status_code, retry.status_code) == (200, 200), retry.text
    assert retry.headers["etag"] == first.headers["etag"]
    later = _patch(client, path, {"title": "Third"}, owner, etag=first.headers["etag"])
    assert later.status_code == 200, later.text
    stale = _patch(client, path, {"title": "Second"}, owner, etag=etag)
    assert (stale.status_code, stale.json()["code"]) == (412, "edit_conflict")
    assert stale.headers["etag"] == stale.json()["current"] == later.headers["etag"]


def test_a_takedown_that_reaches_the_settlement_of_an_edit_is_not_answered_as_stored(
    store, presentation, tmp_path, monkeypatch
):
    """A version withdrawn between an edit's commit and its settlement withdraws the component,
    so the edit answers 410 and the next read finds the component withdrawn."""
    from dfo_apis.datasets.serving.builds import component_retention

    owner = install_signer(tmp_path, monkeypatch)()
    client, rig = _writer_client(store, presentation, tmp_path)
    version = rig.post().json()["id"]
    table = {"kind": "table", "source": {"dataset": rig.dataset, "version": version}}
    created = client.post(_PATH, json=table, headers=owner)
    path, component = created.headers["location"], created.json()["id"]
    settle = component_retention.settle

    def after_a_takedown(*args, **kwargs):
        assert _current_state(presentation, component)["title"] == "Stored"
        with store.transaction() as tx:
            insert_withdrawal(tx, version_id=version, withdrawn_by="operator", reason="takedown")
        return settle(*args, **kwargs)

    with monkeypatch.context() as raced:
        raced.setattr(component_retention, "settle", after_a_takedown)
        answer = _patch(client, path, {"title": "Stored"}, owner, etag=created.headers["etag"])
    assert (answer.status_code, answer.json()["code"]) == (410, "version_withdrawn")
    read = client.get(path, headers=owner)
    assert (read.status_code, read.json()["code"]) == (410, "component_withdrawn")


@pytest.mark.parametrize(
    ("takes", "status", "code"),
    [("unpublish", 404, "not_found"), ("delete", 410, "component_withdrawn")],
)
def test_a_curator_who_loses_a_race_to_a_takedown_gets_no_validator(
    store, presentation, tmp_path, monkeypatch, takes, status, code
):
    from dfo_apis.v2 import component_writes

    mint = install_signer(tmp_path, monkeypatch)
    owner = mint()
    curator = mint(tier="first-party", sub="curator", scope="components listed")
    client, _ = _writer_client(store, presentation, tmp_path)
    created = client.post(_PATH, json={"kind": "note", "title": "Public"}, headers=owner)
    path, etag = created.headers["location"], created.headers["etag"]
    write = component_writes.write_components
    raced: list[bool] = []

    def after_the_owner(**kwargs):
        if not raced:
            raced.append(True)
            taken = (
                _patch(client, path, {"published": False}, owner, etag=etag)
                if takes == "unpublish"
                else client.delete(path, headers={**owner, "If-Match": etag})
            )
            assert taken.status_code == 200, taken.text
        return write(**kwargs)

    monkeypatch.setattr(component_writes, "write_components", after_the_owner)
    lost = _patch(client, path, {"listed": True}, curator, etag=etag)
    assert raced and (lost.status_code, lost.json()["code"]) == (status, code)
    assert "etag" not in lost.headers and "current" not in lost.json()


@pytest.mark.parametrize(
    "value",
    [
        '"0123456789abcde"',
        '"{state}0"',
        '"{state}", "{state}"',
        "*",
        ["{tag}", "{tag}"],
    ],
    ids=["short", "long", "list", "star", "two_lines"],
)
def test_a_write_takes_one_strong_tag_with_an_exact_state_part(
    store, presentation, tmp_path, monkeypatch, value
):
    owner = install_signer(tmp_path, monkeypatch)()
    client, _ = _writer_client(store, presentation, tmp_path)
    created = client.post(_PATH, json={"kind": "note", "title": "Kept"}, headers=owner)
    path, tag = created.headers["location"], created.headers["etag"]
    current = _state_of(tag)
    lines = [
        ("If-Match", line.format(state=current.strip('"'), tag=tag))
        for line in ([value] if isinstance(value, str) else value)
    ]
    headers = [*owner.items(), *lines]
    merge = ("Content-Type", "application/merge-patch+json")
    for refused in (
        client.patch(path, json={"title": "Changed"}, headers=[*headers, merge]),
        client.delete(path, headers=headers),
    ):
        assert (refused.status_code, refused.json()["code"]) == (412, "edit_conflict")
        assert refused.headers["etag"] == refused.json()["current"] == current
    assert _state_of(client.get(path, headers=owner).headers["etag"]) == tag


@pytest.mark.parametrize(
    ("kind", "published", "change", "counted"),
    [
        ("note", True, {"published": False}, 0),
        ("note", False, {"published": False}, 1),
        ("note", True, {"published": False, "text": "Edited"}, 1),
        ("page", True, {"published": False}, 0),
        ("page", True, None, 1),
    ],
    ids=["takedown", "already_private", "with_text", "page_takedown", "page_fix"],
)
def test_only_a_bare_takedown_of_a_published_component_is_not_counted(
    store, presentation, tmp_path, monkeypatch, kind, published, change, counted
):
    """`{"published": false}` alone on a published component is not in the daily count. The
    same patch on a private one counts, and so do an unpublish with any other member and a
    fix."""
    owner = install_signer(tmp_path, monkeypatch)()
    client, rig = _writer_client(store, presentation, tmp_path)
    body = {"kind": "note", "text": "First"}
    if kind == "page":
        source = {"dataset": rig.dataset, "version": rig.post().json()["id"]}
        card = client.post(_PATH, json={"kind": "source", "source": source}, headers=owner)
        body = {"kind": "page", "items": [card.json()["id"]]}
    created = client.post(_PATH, json={**body, "published": published}, headers=owner)
    assert created.status_code == 201, created.text

    def count() -> int:
        ((value,),) = _sql("SELECT count FROM datasets.daily_count WHERE class = 'component'")
        return value

    before = count()
    path, etag = created.headers["location"], created.headers["etag"]
    if change is None:
        answer = _fix(client, path, owner, etag=etag)
    else:
        answer = _patch(client, path, change, owner, etag=etag)
    assert answer.status_code == 200, answer.text
    assert count() - before == counted


def test_an_account_at_its_daily_calls_can_still_withdraw(store, presentation, tmp_path):
    """A DELETE and a takedown patch are neither counted as daily calls nor refused by the
    account's limit or the key's cap. Every other write is, one with a refused body and a
    repeat that takes nothing down included."""
    account = KeyedAccount(key_id="k", account="website-user", daily_limit=5, key_daily_limit=4)
    client, _ = _writer_client(
        store,
        presentation,
        tmp_path,
        api_keys=ApiKeyVerifier((SECRET,), Issuer(account)),
    )
    owner = {"X-API-Key": SITE_KEY}

    def calls() -> list[tuple[int]]:
        return _sql(
            "SELECT count FROM datasets.daily_count WHERE class = 'call' ORDER BY caller_key"
        )

    def refused(answer) -> None:
        assert (answer.status_code, answer.json()["code"]) == (429, "allowance_exhausted")
        assert answer.json()["params"] == {"allowance": "call"}

    made = [
        client.post(_PATH, json={"kind": "note", "text": text}, headers=owner)
        for text in ("One", "Two")
    ]
    (first, etag), (second, second_etag) = [
        (one.headers["location"], one.headers["etag"]) for one in made
    ]
    bad = _patch(client, first, {"published": "no"}, owner, etag=etag)
    assert (bad.status_code, bad.json()["code"]) == (400, "request_invalid")
    edited = _patch(client, first, {"text": "Edited"}, owner, etag=etag)
    assert edited.status_code == 200, edited.text
    # The four calls are one key's cap.
    assert calls() == [(4,), (4,)]

    refused(_patch(client, first, {"text": "Again"}, owner, etag=edited.headers["etag"]))
    hidden = _patch(client, first, {"published": False}, owner, etag=edited.headers["etag"])
    assert hidden.status_code == 200 and hidden.json()["published"] is False, hidden.text
    # The same request sent again confirms the takedown, and a new one takes nothing down.
    again = _patch(client, first, {"published": False}, owner, etag=edited.headers["etag"])
    assert again.status_code == 200, again.text
    refused(_patch(client, first, {"published": False}, owner, etag=hidden.headers["etag"]))
    gone = client.delete(second, headers={**owner, "If-Match": second_etag})
    assert gone.status_code == 200 and gone.json()["withdrawn"] is True, gone.text
    assert calls() == [(4,), (4,)]


def test_the_listed_scope_alone_curates_a_public_component(
    store, presentation, tmp_path, monkeypatch
):
    """A token with `listed` and without `components` gets the two-part tag on a read, and its
    patch of `listed` alone takes that tag. Any other write of it answers 403."""
    mint = install_signer(tmp_path, monkeypatch)
    owner = mint()
    curator = mint(tier="first-party", sub="curator", scope="listed")
    client, _ = _writer_client(store, presentation, tmp_path)
    created = client.post(_PATH, json={"kind": "note", "title": "Public"}, headers=owner)
    path = created.headers["location"]
    read = client.get(path, headers=curator)
    assert _state_of(read.headers["etag"]) == _state_of(created.headers["etag"])
    tag = read.headers["etag"]
    for refused in (
        _patch(client, path, {"title": "Changed"}, curator, etag=tag),
        _patch(client, path, {"listed": True, "title": "Changed"}, curator, etag=tag),
        client.delete(path, headers={**curator, "If-Match": tag}),
    ):
        assert (refused.status_code, refused.json()["code"]) == (403, "forbidden")
    listed = _patch(client, path, {"listed": True}, curator, etag=tag)
    assert listed.status_code == 200 and listed.json()["listed"] is True, listed.text
    hidden = _patch(client, path, {"published": False}, owner, etag=listed.headers["etag"])
    assert hidden.status_code == 200, hidden.text
    private = _patch(client, path, {"listed": True}, curator, etag=hidden.headers["etag"])
    assert (private.status_code, private.json()["code"]) == (404, "not_found")


@pytest.mark.parametrize(
    ("shape", "status"),
    [
        ("live component", 410),
        ("page of a live item", 410),
        ("page of a fixed item", 200),
        ("page pinned already", 200),
    ],
)
def test_a_fix_is_refused_only_for_what_it_fixes(
    store, presentation, tmp_path, monkeypatch, shape, status
):
    """On an expired version, a fix of a private component is refused when it fixes a live
    component or a live item. An item that already names its version, or that the page has
    pinned, leaves nothing to fix, so the fix stores."""
    owner = install_signer(tmp_path, monkeypatch)()
    client, rig = _writer_client(store, presentation, tmp_path)
    version = rig.post().json()["id"]
    live = shape in ("live component", "page of a live item")
    source = {"dataset": rig.dataset} | ({} if live else {"version": version})
    target = client.post(_PATH, json={"kind": "source", "source": source}, headers=owner)
    if shape != "live component":
        body = {"kind": "page", "items": [target.json()["id"]]}
        if shape == "page pinned already":
            body["items"] = [{"from": body["items"][0], "revision": 1, "saved": True}]
        target = client.post(_PATH, json=body, headers=owner)
    assert target.status_code == 201, target.text
    _sql(
        "UPDATE datasets.v2_version SET expires_at = now() - interval '1 day' WHERE id = %s",
        version,
    )
    path = target.headers["location"]
    hidden = _patch(client, path, {"published": False}, owner, etag=target.headers["etag"])
    assert hidden.status_code == 200, hidden.text
    stored = _current_state(presentation, target.json()["id"])
    answer = _fix(client, path, owner, etag=hidden.headers["etag"])
    assert answer.status_code == status, answer.text
    after = _current_state(presentation, target.json()["id"])
    if status == 410:
        assert answer.json()["code"] == "version_expired" and after == stored
        assert answer.json().get("pointer") == ("/items/0" if "page" in shape else None)
    else:
        assert after["published"] is False and answer.json()["revision"] == 3


@pytest.mark.parametrize("shape", ["note", "table", "intent"])
def test_an_empty_title_is_refused_and_a_null_one_removes_the_title(
    store, presentation, tmp_path, monkeypatch, shape
):
    """No component takes an empty title, which a chart built from an intent could not draw.
    The refusal comes before the source is read, so one naming an unknown dataset answers the
    same, and it stores nothing."""
    owner = install_signer(tmp_path, monkeypatch)()
    client, rig = _writer_client(store, presentation, tmp_path)
    body = {"kind": "note"}
    unread = dict(body)
    if shape != "note":
        source = {"dataset": rig.dataset, "version": version_fixtures._built(rig)["id"]}
        body = {"kind": "table", "source": source}
        if shape == "intent":
            body["select"] = {"intent": {}}
        unread = {**body, "source": {"dataset": "spec_" + "0" * 32}}
    empty = client.post(_PATH, json={**unread, "title": ""}, headers=owner)
    assert client.get(f"{_PATH}?owner=me", headers=owner).json()["items"] == []
    created = client.post(_PATH, json={**body, "title": "Kept"}, headers=owner)
    assert created.status_code == 201, created.text
    path, etag = created.headers["location"], created.headers["etag"]
    for refused in (empty, _patch(client, path, {"title": ""}, owner, etag=etag)):
        assert (refused.status_code, refused.json()["code"], refused.json()["pointer"]) == (
            400,
            "request_invalid",
            "/title",
        )
    assert _state_of(client.get(path, headers=owner).headers["etag"]) == etag
    removed = _patch(client, path, {"title": None}, owner, etag=etag)
    assert removed.status_code == 200 and "title" not in removed.json(), removed.text


@pytest.mark.parametrize(
    "window",
    [None, {"start": {"anchor": "latest", "offset": -1}, "end": {"anchor": "latest", "offset": 0}}],
    ids=["every-year", "relative-years"],
)
def test_a_card_and_its_drawings_have_one_description(
    store, presentation, tmp_path, monkeypatch, window
):
    """The public read, the drawing and the drawing of a saved revision each state it once, beside
    the payload. Neither has it once the version is withdrawn. A card over relative years states
    the years it draws."""
    owner = install_signer(tmp_path, monkeypatch)()
    client, rig = _writer_client(store, presentation, tmp_path)
    version = version_fixtures._built(rig)["id"]
    source = {"dataset": rig.dataset, "version": version}
    intent = {} if window is None else {"window": window}
    body = {"kind": "line", "source": source, "select": {"intent": intent}}
    made = client.post(_PATH, json=body, headers=owner)
    assert made.status_code == 201, made.text
    enrichment = rig.runtime.definition_deps().enrichment
    rig = SimpleNamespace(runtime=replace(rig.runtime, enrichment=enrichment))
    reader = _drawing_client(presentation, rig)
    drawing = DRAWING_PATH.format(component_id=made.json()["id"])
    reads = [made.headers["location"], drawing, f"{drawing}?revision=1"]

    _sql(
        "UPDATE datasets.v2_version SET description = jsonb_set(jsonb_set(description, "
        "'{record,schema_version}', '7'), '{record,caveats}', %s::jsonb)",
        json.dumps([{"kind": "reporters_combined", "count": 2}]),
    )
    warning = {"code": "reporters_combined", "severity": "warn", "detail": "Side by side."}
    ratios = stored_fault_caution(STORED_FAULTS["composed_unit_sum_unsupported"])
    _sql(
        "UPDATE datasets.v2_version SET facts = jsonb_set(facts, '{warnings}', %s::jsonb)",
        json.dumps([warning, ratios]),
    )

    bodies = [reader.get(path, headers=_FIRST_PARTY).json() for path in reads]

    first = bodies[0]["description"]["caveats"][0]
    assert first == {
        "kind": "unit_not_as_stated",
        "text": ratios["detail"],
        "severity": ratios["severity"],
    }
    repeated = {"kind": "reporters_combined", "text": "Side by side.", "severity": "warn"}
    assert repeated in bodies[0]["description"]["caveats"]
    assert not schema_errors("Description", bodies[0]["description"])
    assert bodies[0]["description"]["describes"]["component_id"] == made.json()["id"]
    period = bodies[0]["description"]["about"]["drawn"]["period"]
    assert (period["start"], period["end"]) == ("2015", "2016")
    assert all(each["description"] == bodies[0]["description"] for each in bodies)
    assert not any("description" in each["payload"] for each in bodies)
    with store.transaction() as tx:
        v2_versions.insert_withdrawal(tx, version_id=version, withdrawn_by="t", reason="Down")
    for path in reads:
        assert "description" not in reader.get(path, headers=_FIRST_PARTY).json()


def test_the_cards_of_a_page_share_one_wait_for_their_descriptions(
    store, presentation, tmp_path, monkeypatch
):
    """A stored description is on every card, however long the drawings take. Where none is stored
    and the graph does not answer the reads that make one, the page waits for it once and draws
    every card, those after the wait without a description."""
    owner = install_signer(tmp_path, monkeypatch)()
    client, rig = _writer_client(store, presentation, tmp_path)
    source = {"dataset": rig.dataset, "version": version_fixtures._built(rig)["id"]}

    def create(body):
        made = client.post(_PATH, json={**body, "published": True}, headers=owner)
        assert made.status_code == 201, made.text
        return made.json()["id"]

    line = {"kind": "line", "source": source, "select": {"intent": {}}}
    cards = [create({**line, "title": f"Card {number}"}) for number in range(4)]
    page = create({"kind": "page", "items": cards})

    draw = chart.draw_chart

    def slowly(*args, **kwargs):
        time.sleep(0.2)
        return draw(*args, **kwargs)

    with monkeypatch.context() as slow:
        slow.setattr(component_render, "_DESCRIPTION_READ_SECONDS", 0.1)
        slow.setattr(chart, "draw_chart", slowly)
        named = SimpleNamespace(
            runtime=replace(rig.runtime, enrichment=rig.runtime.definition_deps().enrichment)
        )
        answer = _drawing_client(presentation, named).get(f"{_PATH}/{page}?expand=items")
    assert answer.status_code == 200, answer.text
    assert all("description" in item for item in answer.json()["items"])

    # A version built before descriptions were stored.
    _sql("UPDATE datasets.v2_version SET description = NULL")
    monkeypatch.setattr(component_render, "_DESCRIPTION_READ_SECONDS", 1.0)
    waits = []

    class Hangs:
        def lookup(self, refs, *, deadline=None):
            if deadline is None or deadline > time.monotonic() + 1:
                return {}
            waits.append(deadline)
            time.sleep(max(0.0, deadline - time.monotonic()))
            raise GraphReadError("no answer")

    rig = SimpleNamespace(runtime=replace(rig.runtime, enrichment=Hangs()))
    answer = _drawing_client(presentation, rig).get(f"{_PATH}/{page}?expand=items")

    assert answer.status_code == 200, answer.text
    items = answer.json()["items"]
    assert [item["id"] for item in items] == cards
    assert all(item["payload"]["rows"] for item in items)
    assert ["description" in item for item in items] == [True, False, False, False]
    assert len(waits) == 1


def test_the_image_of_an_untitled_chart_has_the_title_of_its_dataset(
    store, presentation, tmp_path, monkeypatch
):
    owner = install_signer(tmp_path, monkeypatch)()
    client, rig = _writer_client(store, presentation, tmp_path)
    version = version_fixtures._built(rig)
    line = {"kind": "line", "source": {"dataset": rig.dataset}}
    path = client.post(_PATH, json=line, headers=owner).headers["location"]
    titles = []

    def draw(body, *, dataset_title, **drawing):
        titles.append(dataset_title)
        return component_png(body, dataset_title=dataset_title, **drawing)

    monkeypatch.setattr(components, "component_png", draw)
    image = client.get(f"{path}?format=png")

    assert image.status_code == 200, image.text
    assert titles == [version["title"]] and version["title"]


def test_a_chart_keeps_the_view_it_is_shown_by(store, presentation, tmp_path, monkeypatch):
    """The view is part of the editing state alone. The rows, the drawing, the CSV and the image
    stay those of the kind, and a component without a view reads as if none existed."""
    owner = install_signer(tmp_path, monkeypatch)()
    client, rig = _writer_client(store, presentation, tmp_path)
    drawing = _drawing_client(presentation, rig)
    version = version_fixtures._built(rig)["id"]
    line = {
        "kind": "line",
        "source": {"dataset": rig.dataset},
        "select": {"intent": {}},
        "title": "Kept",
    }

    def chart(path):
        drawn = drawing.get(
            DRAWING_PATH.format(component_id=path.rsplit("/", 1)[1]), headers=_FIRST_PARTY
        ).json()
        return drawn.get("view"), drawn["payload"]["chart"]["resolved_payload"]["component"]

    def files(path):
        return [client.get(f"{path}?format={form}").content for form in ("csv", "png")]

    plain = client.post(_PATH, json=line, headers=owner)
    assert plain.status_code == 201 and "view" not in plain.json(), plain.text
    path = plain.headers["location"]
    assert "view" not in _current_state(presentation, plain.json()["id"])
    drawn, shown = chart(path), files(path)
    rows = client.get(path).json()["payload"]

    etag = plain.headers["etag"]
    for view in ("table", "bar", "line"):
        patched = _patch(client, path, {"view": view}, owner, etag=etag)
        assert patched.status_code == 200, patched.text
        assert (patched.json()["kind"], patched.json()["view"]) == ("line", view)
        assert not schema_errors("Component", patched.json())
        assert client.get(path).json()["payload"] == rows
        assert chart(path) == (view, drawn[1])
        assert files(path) == shown
        etag = patched.headers["etag"]
    renamed = _patch(client, path, {"title": "Renamed"}, owner, etag=etag)
    assert (renamed.json()["title"], renamed.json()["view"]) == ("Renamed", "line")
    removed = _patch(
        client, path, {"title": "Kept", "view": None}, owner, etag=renamed.headers["etag"]
    )
    assert removed.status_code == 200, removed.text
    changing = {"revision", "revisions", "created_at"}
    before, after = plain.json(), removed.json()
    assert list(after) == list(before)
    assert {k: v for k, v in after.items() if k not in changing} == {
        k: v for k, v in before.items() if k not in changing
    }

    # A copy made of what the read gives, live on a page, then fixed there.
    copy = client.post(_PATH, json={**line, "view": "table"}, headers=owner)
    assert copy.status_code == 201 and copy.json()["view"] == "table", copy.text
    # No patch changes the kind, so a component of another kind never holds a view.
    path, stored = copy.headers["location"], _current_state(presentation, copy.json()["id"])
    for patch in ({"kind": "key_number"}, {"kind": "key_number", "view": None}):
        refused = _patch(client, path, patch, owner, etag=copy.headers["etag"])
        assert (refused.status_code, refused.json()["code"], refused.json()["pointer"]) == (
            400,
            "request_invalid",
            "/kind",
        )
    kept = client.get(path, headers=owner).json()
    assert (kept["kind"], kept["view"], kept["revision"]) == ("line", "table", 1)
    assert _current_state(presentation, kept["id"]) == stored
    page = {"kind": "page", "items": [copy.json()["id"]]}
    live = client.post(_PATH, json=page, headers=owner)
    saved_item = {"from": copy.json()["id"], "revision": 1, "saved": True}
    snapshot = client.post(_PATH, json={**page, "items": [saved_item]}, headers=owner)
    assert (live.status_code, snapshot.status_code) == (201, 201), snapshot.text
    fixed = _fix(client, live.headers["location"], owner, etag=live.headers["etag"])
    assert fixed.status_code == 200, fixed.text
    current = client.get(copy.headers["location"], headers=owner)
    again = _patch(
        client, copy.headers["location"], {"view": "bar"}, owner, etag=current.headers["etag"]
    )
    assert again.json()["view"] == "bar", again.text
    for saved in (live, snapshot):
        (item,) = client.get(saved.headers["location"] + "?expand=items").json()["items"]
        assert (item["view"], item["drawn_on"]["version"]) == ("table", version)
    mine = client.get(f"{_PATH}?owner=me", headers=owner).json()["items"]
    assert {item["id"]: item.get("view") for item in mine if item["kind"] == "line"} == {
        plain.json()["id"]: None,
        copy.json()["id"]: "bar",
    }


@pytest.mark.parametrize(
    ("kind", "view"),
    [("table", "table"), ("key_number", "table"), ("note", "bar"), ("line", "pie"), ("line", None)],
)
def test_a_view_a_component_cannot_have_is_refused(
    store, presentation, tmp_path, monkeypatch, kind, view
):
    owner = install_signer(tmp_path, monkeypatch)()
    client, rig = _writer_client(store, presentation, tmp_path)
    body = {"kind": kind}
    if kind != "note":
        version_fixtures._built(rig)
        body["source"] = {"dataset": rig.dataset}
    created = client.post(_PATH, json=body, headers=owner)
    assert created.status_code == 201, created.text
    refused = [client.post(_PATH, json={**body, "view": view}, headers=owner)]
    # A null view is a removal, which only a patch has.
    if view is not None:
        path, etag = created.headers["location"], created.headers["etag"]
        refused.append(_patch(client, path, {"view": view}, owner, etag=etag))
    for answer in refused:
        assert (answer.status_code, answer.json()["code"], answer.json()["pointer"]) == (
            400,
            "request_invalid",
            "/view",
        )
    assert _components(presentation) == {created.json()["id"]}


_LAYOUT = [
    {"place": "new_line", "width": 22, "plot_ratio": 1.6},
    {"place": "beside", "width": 14, "height": 6, "spare_height": 2},
    {"place": "below", "width": 16, "height": 31, "rows_shown": 20, "bar_pitch": 1.25},
]
"""A line of a chart beside a stack of two cards, each entry of another size."""


def _notes(client, owner, count):
    made = [
        client.post(_PATH, json={"kind": "note", "text": f"Note {n}"}, headers=owner)
        for n in range(count)
    ]
    assert {note.status_code for note in made} == {201}
    return made


def test_a_page_has_a_code_that_its_reads_state_and_its_old_address_form_answers(
    store, presentation, tmp_path, monkeypatch
):
    owner = install_signer(tmp_path, monkeypatch)()
    client, _unused = _writer_client(store, presentation, tmp_path)
    first, second = _notes(client, owner, 2)
    shares = LiveShareStore(store=presentation, mint_id=lambda: "aB3dE5gH")
    v1 = shares.create_share(
        kind="search",
        mode="snapshot",
        title=None,
        write_token_sha256=None,
        cards=[],
        renderings={},
    )
    codes = iter([v1.id, "zY9xW7vU", "zY9xW7vU", "k3Qx8vTa"])
    monkeypatch.setattr(v2_components, "mint_share_id", lambda: next(codes))

    def page(item):
        made = client.post(
            _PATH, json={"kind": "page", "items": [item.json()["id"]]}, headers=owner
        )
        assert made.status_code == 201, made.text
        return made

    # A code passes over the id of a v1 share and the code of another page.
    made, other = page(first), page(second)
    assert [made.json()["share_code"], other.json()["share_code"]] == ["zY9xW7vU", "k3Qx8vTa"]
    assert not schema_errors("Component", made.json()) and "share_code" not in first.json()

    path, code = made.headers["location"], made.json()["share_code"]
    edited = _patch(client, path, {"title": "Renamed"}, owner, etag=made.headers["etag"])
    assert edited.json()["share_code"] == code
    for query in ("", "?revision=1"):
        moved = client.get(f"{_PATH}/{code}{query}", follow_redirects=False)
        assert (moved.status_code, moved.headers["location"]) == (308, path + query)
    assert client.get(f"{_PATH}/{code.swapcase()}").status_code == 404

    # A v1 share passes over the code of a page.
    minted = iter([code, "Qq1Ww2Ee"])
    shares = LiveShareStore(store=presentation, mint_id=lambda: next(minted))
    assert (
        shares.create_share(
            kind="search",
            mode="snapshot",
            title=None,
            write_token_sha256=None,
            cards=[],
            renderings={},
        ).id
        == "Qq1Ww2Ee"
    )
    with pytest.raises(ShareIdTaken):
        shares.create_share(
            kind="search",
            mode="snapshot",
            title=None,
            write_token_sha256=None,
            cards=[],
            renderings={},
            share_id=code,
        )

    gone = client.delete(path, headers=owner | {"If-Match": edited.headers["etag"]})
    assert gone.status_code == 200, gone.text
    assert client.get(f"{_PATH}/{code}", follow_redirects=False).status_code == 410


def test_a_page_keeps_its_layout_until_its_items_change(store, presentation, tmp_path, monkeypatch):
    owner = install_signer(tmp_path, monkeypatch)()
    client, _unused = _writer_client(store, presentation, tmp_path)
    first, second, third = (note.json()["id"] for note in _notes(client, owner, 3))
    items = [first, second, third]
    page = client.post(
        _PATH, json={"kind": "page", "items": items, "layout": _LAYOUT}, headers=owner
    )
    assert page.status_code == 201 and page.json()["layout"] == _LAYOUT, page.text
    assert not schema_errors("Component", page.json())
    path, etag = page.headers["location"], page.headers["etag"]

    def edit(patch):
        nonlocal etag
        answer = _patch(client, path, patch, owner, etag=etag)
        assert answer.status_code == 200, answer.text
        etag = answer.headers["etag"]
        return answer.json()

    assert edit({"title": "Renamed"})["layout"] == _LAYOUT
    assert edit({"items": items})["layout"] == _LAYOUT
    turned = [third, first, second]
    assert "layout" not in edit({"items": turned})
    assert "layout" not in edit({"items": items})
    edit({"items": turned})
    assert edit({"layout": _LAYOUT})["items"] == turned
    # A patch of an older revision's members brings that revision's layout back.
    older = client.get(f"{path}?revision=1").json()
    assert (older["items"], older["layout"]) == (items, _LAYOUT)
    back = edit({"items": older["items"], "layout": older["layout"]})
    assert (back["items"], back["layout"]) == (items, _LAYOUT)
    assert edit({"items": [first], "layout": _LAYOUT[:1]})["layout"] == _LAYOUT[:1]
    assert "layout" not in edit({"layout": None})
    assert "layout" not in _current_state(presentation, page.json()["id"])


def test_a_live_page_made_a_snapshot_keeps_its_layout_and_a_withdrawn_cards_place(
    store, presentation, tmp_path, monkeypatch
):
    owner = install_signer(tmp_path, monkeypatch)()
    client, rig = _writer_client(store, presentation, tmp_path)
    version_fixtures._built(rig)
    chart = client.post(
        _PATH, json={"kind": "line", "source": {"dataset": rig.dataset}}, headers=owner
    )
    assert chart.status_code == 201, chart.text
    notes = _notes(client, owner, 2)
    items = [made.json()["id"] for made in (chart, *notes)]
    page = client.post(
        _PATH, json={"kind": "page", "items": items, "layout": _LAYOUT}, headers=owner
    )
    path = page.headers["location"]
    assert page.json()["live"] is True, page.text
    gone = client.delete(
        notes[0].headers["location"], headers={**owner, "If-Match": notes[0].headers["etag"]}
    )
    assert gone.status_code == 200, gone.text
    live = client.get(path + "?expand=items").json()
    assert (live["items"][1], live["layout"]) == (items[1], _LAYOUT)

    fixed = _fix(client, path, owner, etag=page.headers["etag"])
    assert fixed.status_code == 200, fixed.text
    saved = client.get(path + "?expand=items").json()
    assert (saved["revision"], saved["items"][1], saved["layout"]) == (2, items[1], _LAYOUT)
    assert saved["items"][0]["source"]["version"] == chart.json()["drawn_on"]["version"]


def test_a_page_inside_a_page_keeps_a_layout_of_its_own(store, presentation, tmp_path, monkeypatch):
    owner = install_signer(tmp_path, monkeypatch)()
    client, _unused = _writer_client(store, presentation, tmp_path)
    notes = [note.json()["id"] for note in _notes(client, owner, 3)]
    inner = client.post(
        _PATH, json={"kind": "page", "items": notes, "layout": _LAYOUT}, headers=owner
    )
    outer = client.post(
        _PATH,
        json={"kind": "page", "items": [inner.json()["id"], notes[0]], "layout": _LAYOUT[1:]},
        headers=owner,
    )
    assert outer.status_code == 201, outer.text
    path = outer.headers["location"]

    def layouts():
        page = client.get(path + "?expand=items").json()
        return page["layout"], page["items"][0]["layout"]

    assert layouts() == (_LAYOUT[1:], _LAYOUT)
    fixed = _fix(client, path, owner, etag=outer.headers["etag"])
    assert fixed.status_code == 200, fixed.text
    # The fixed page holds the inner page at the revision it was fixed on.
    current = client.get(inner.headers["location"], headers=owner)
    turned = _patch(
        client,
        inner.headers["location"],
        {"layout": _LAYOUT[::-1]},
        owner,
        etag=current.headers["etag"],
    )
    assert turned.json()["layout"] == _LAYOUT[::-1], turned.text
    assert layouts() == (_LAYOUT[1:], _LAYOUT)


def test_a_layout_carried_over_changed_items_by_a_writer_that_does_not_know_it_is_not_served(
    store, presentation, tmp_path, monkeypatch
):
    """Such a writer copies the members of the revision before, so the stored layout names the
    items it was made for beside another order."""
    from dfo_apis.v2 import component_edits

    owner = install_signer(tmp_path, monkeypatch)()
    client, _unused = _writer_client(store, presentation, tmp_path)
    items = [note.json()["id"] for note in _notes(client, owner, 3)]
    page = client.post(
        _PATH, json={"kind": "page", "items": items, "layout": _LAYOUT}, headers=owner
    )
    path = page.headers["location"]
    with monkeypatch.context() as unknowing:
        unknowing.setattr(component_edits, "_tie_layout", lambda *_: None)
        turned = _patch(client, path, {"items": items[::-1]}, owner, etag=page.headers["etag"])
    assert turned.status_code == 200 and turned.json()["items"] == items[::-1], turned.text
    assert _current_state(presentation, page.json()["id"])["layout"]["items"] == items
    assert "layout" not in turned.json()


@pytest.mark.parametrize(
    ("kind", "layout", "pointer"),
    [
        ("page", _LAYOUT[:2], "/layout"),
        ("page", [*_LAYOUT, _LAYOUT[0]], "/layout"),
        ("note", _LAYOUT, "/layout"),
        ("page", [*_LAYOUT[:2], {**_LAYOUT[2], "colour": "red"}], "/layout/2"),
        ("page", [{**_LAYOUT[0], "width": 101}, *_LAYOUT[1:]], "/layout/0/width"),
        ("page", [{**_LAYOUT[0], "place": "above"}, *_LAYOUT[1:]], "/layout/0/place"),
    ],
    ids=["fewer", "more", "other_kind", "unknown_member", "too_wide", "unknown_place"],
)
def test_a_layout_that_does_not_fit_its_page_is_refused(
    store, presentation, tmp_path, monkeypatch, kind, layout, pointer
):
    owner = install_signer(tmp_path, monkeypatch)()
    client, _unused = _writer_client(store, presentation, tmp_path)
    body = {"kind": kind}
    if kind == "page":
        body["items"] = [note.json()["id"] for note in _notes(client, owner, 3)]
    made = client.post(_PATH, json=body, headers=owner)
    stored = _components(presentation)
    path, etag = made.headers["location"], made.headers["etag"]
    for refused in (
        client.post(_PATH, json={**body, "layout": layout}, headers=owner),
        _patch(client, path, {"layout": layout}, owner, etag=etag),
    ):
        assert (refused.status_code, refused.json()["code"], refused.json()["pointer"]) == (
            400,
            "request_invalid",
            pointer,
        )
    assert _components(presentation) == stored
    assert _state_of(client.get(path, headers=owner).headers["etag"]) == etag


def _written(presentation) -> tuple[int, ...]:
    """The number of components, revisions, page items and write intents stored."""
    with presentation.transaction() as tx:
        return tuple(
            tx.fetch_one(f"SELECT count(*) AS n FROM presentation.{table}")["n"]
            for table in (
                "v2_component",
                "v2_component_revision",
                "v2_page_item",
                "component_write",
            )
        )


def test_a_repeated_page_create_makes_one_page_with_one_set_of_items(
    store, presentation, tmp_path, monkeypatch
):
    owner = install_signer(tmp_path, monkeypatch)()
    client, rig = _writer_client(store, presentation, tmp_path)
    version = rig.post().json()["id"]
    kept = client.post(_PATH, json={"kind": "note", "text": "Before"}, headers=owner)
    table = {"kind": "table", "source": {"dataset": rig.dataset, "version": version}}
    table["saved"] = True
    words = {"kind": "note", "text": "Words", "saved": True}
    page = {
        "kind": "page",
        "title": "Aid",
        "items": [table, {"from": kept.json()["id"], "revision": 1, "saved": True}, words],
        "layout": _LAYOUT,
    }
    key = {"Idempotency-Key": "a-page-and-its-cards"}
    made = client.post(_PATH, json=page, headers=owner | key)
    assert made.status_code == 201, made.text
    assert schema_errors("ComponentStored", made.json()) == []
    assert (made.json()["live"], made.json()["layout"]) == (False, _LAYOUT)
    assert "payload" not in made.json() and made.json()["items"][1] == kept.json()["id"]
    written, counted = _written(presentation), _component_count()
    assert written[:3] == (4, 4, 3) and counted == 4

    again = client.post(_PATH, json=page, headers=owner | key)
    assert (again.status_code, again.json()) == (200, made.json())
    changed = {**page, "items": [{**table, "title": "Other"}, *page["items"][1:]]}
    reused = client.post(_PATH, json=changed, headers=owner | key)
    assert (reused.status_code, reused.json()["code"]) == (422, "idempotency_key_reused")
    assert (_written(presentation), _component_count()) == (written, counted)

    first, _, note = client.get(made.headers["location"] + "?expand=items").json()["items"]
    assert first["payload"]["rows"] and first["revision"] == 1 and note["text"] == "Words"

    # Another key asks for another page with items of its own, and so does the same key once its
    # page is withdrawn.
    path, etag = made.headers["location"], made.headers["etag"]
    assert client.delete(path, headers=owner | {"If-Match": etag}).status_code == 200
    chart, itself, words_made = made.json()["items"]
    assert [
        client.get(f"{_PATH}/{item}", headers=owner).status_code
        for item in (chart, itself, words_made)
    ] == [410, 200, 410]
    seen = set(made.json()["items"])
    for sent in ({"Idempotency-Key": "b" * 16}, key):
        other = client.post(_PATH, json=page, headers=owner | sent)
        assert other.status_code == 201, other.text
        assert set(other.json()["items"]) & seen == {kept.json()["id"]}
        seen |= set(other.json()["items"])


@pytest.mark.parametrize("open_pins", [2, 1, 0])
def test_a_guests_page_of_new_cards_keeps_the_versions_the_day_still_pays_for(
    store, presentation, tmp_path, monkeypatch, open_pins
):
    """Each version that the cards draw spends one unit, however many cards draw it. A card on a
    version that is not paid for says `not_kept`, and the page is made. Neither a repeat of the
    request nor a fix keeps or spends more."""
    guest = install_signer(tmp_path, monkeypatch)(
        tier="guest", sub=GUEST, scope="components", adr=ADDRESS
    )
    client, rig = _writer_client(store, presentation, tmp_path, open_pins=open_pins)
    base = version_fixtures._built(rig)["id"]
    versions = ["cv_" + "6" * 32, "cv_" + "7" * 32]
    for version in versions:
        _publish_countries(store, rig, base, version, ["country/KEN"])
    older, newer = (
        {"kind": "table", "source": {"dataset": rig.dataset, "version": version}}
        for version in versions
    )
    live = {"kind": "table", "source": {"dataset": rig.dataset}}
    page = {"kind": "page", "items": [older, {**older, "saved": True}, newer, live]}

    def held():
        return {version for version in versions if _component_holds(version)}

    def spent():
        rows = _sql("SELECT count FROM datasets.caller_allowance WHERE kind = 'open_pin_budget'")
        return sum(count for (count,) in rows)

    key = {"Idempotency-Key": "a-guests-page-of-cards"}
    made = client.post(_PATH, json=page, headers=guest | key)
    assert made.status_code == 201, made.text
    path = made.headers["location"]
    kept = held()
    assert (len(kept), spent()) == (open_pins, open_pins)

    def check_cards():
        items = client.get(path + "?expand=items").json()["items"]
        assert [item["drawn_on"]["version"] for item in items] == [versions[0]] * 2 + (
            [versions[1]] * 2
        )
        for item in items:
            codes = {one["code"] for one in item.get("warnings", [])}
            assert ("not_kept" in codes) == (item["drawn_on"]["version"] not in kept)

    check_cards()
    again = client.post(_PATH, json=page, headers=guest | key)
    assert (again.status_code, again.json()) == (200, made.json())
    fixed = client.post(path + "/fix", json={}, headers=guest | {"If-Match": made.headers["etag"]})
    assert (fixed.status_code, fixed.json().get("live")) == (200, False), fixed.text
    assert (held(), spent()) == (kept, open_pins)
    check_cards()


def test_a_guests_page_keeps_its_paid_version_when_the_allowance_is_spent(
    store, presentation, tmp_path, monkeypatch
):
    """The page takes a card on a new version after the day's one unit is spent, and is fixed. It
    still holds the version it paid for, and the new card says `not_kept`."""
    guest = install_signer(tmp_path, monkeypatch)(
        tier="guest", sub=GUEST, scope="components", adr=ADDRESS
    )
    client, rig = _writer_client(store, presentation, tmp_path, open_pins=1)
    base = version_fixtures._built(rig)["id"]
    paid, unpaid = "cv_" + "6" * 32, "cv_" + "7" * 32

    def card(version):
        _publish_countries(store, rig, base, version, ["country/KEN"])
        return {"kind": "table", "source": {"dataset": rig.dataset, "version": version}}

    page = {"kind": "page", "items": [{**card(paid), "saved": True}]}
    made = client.post(_PATH, json=page, headers=guest)
    assert made.status_code == 201, made.text
    path, (first,), page_id = made.headers["location"], made.json()["items"], made.json()["id"]
    assert _component_holds(paid) == {first, page_id}

    second = client.post(_PATH, json=card(unpaid), headers=guest).json()["id"]
    edited = _patch(client, path, {"items": [first, second]}, guest, etag=made.headers["etag"])
    assert edited.status_code == 200, edited.text
    fixed = client.post(
        path + "/fix", json={}, headers=guest | {"If-Match": edited.headers["etag"]}
    )
    assert fixed.status_code == 200, fixed.text
    assert (_component_holds(paid), _component_holds(unpaid)) == ({first, page_id}, set())
    codes = [
        [one["code"] for one in item.get("warnings", [])]
        for item in client.get(path + "?expand=items").json()["items"]
    ]
    assert codes == [[], ["not_kept"]]


@pytest.mark.parametrize("fails", ["item", "reserve", "commit"])
def test_a_page_create_that_fails_leaves_no_item(store, presentation, tmp_path, monkeypatch, fails):
    """A refused item, a refused count and a commit that fails after its first insert each leave
    no component and no count, and the same request sent again makes the page."""
    from dfo_apis.presentation.components import write

    owner = install_signer(tmp_path, monkeypatch)()
    client, rig = _writer_client(store, presentation, tmp_path)
    assert rig.post().status_code == 201
    table = {"kind": "table", "source": {"dataset": rig.dataset}}
    page = {"kind": "page", "items": [table, {"kind": "note", "text": "Words"}]}
    headers = owner | {"Idempotency-Key": "a" * 16}
    if fails == "item":
        unknown = {**table, "source": {"dataset": "spec_" + "0" * 32}}
        for item, pointer in (
            (unknown, None),
            ({"kind": "table"}, "/items/1"),
            ({"kind": "page", "items": []}, "/items/1/kind"),
            ({"kind": "note", "text": "Invalid\x1b"}, "/items/1/text"),
            ({**table, "view": "bar"}, "/items/1/view"),
        ):
            refused = client.post(_PATH, json={**page, "items": [table, item]}, headers=headers)
            assert refused.status_code in {400, 404}, refused.text
            if pointer is not None:
                assert refused.json()["pointer"] == pointer
    elif fails == "reserve":
        _sql(
            "INSERT INTO datasets.daily_count (caller_key, class, day, count) "
            "VALUES ('website-user', 'component', (now() AT TIME ZONE 'UTC')::date, 498)"
        )
        refused = client.post(_PATH, json=page, headers=headers)
        assert (refused.status_code, refused.json()["code"]) == (429, "allowance_exhausted")
        assert refused.json()["params"] == {"allowance": "component_writes"}
        assert _component_count() == 498
        _sql("UPDATE datasets.daily_count SET count = 497 WHERE class = 'component'")
    else:
        insert, inserted = write._apply_edit, []

        def fail_after_the_first(*args, **kwargs):
            if inserted:
                raise RuntimeError("the store failed")
            inserted.append(True)
            return insert(*args, **kwargs)

        with monkeypatch.context() as broken:
            broken.setattr(write, "_apply_edit", fail_after_the_first)
            with pytest.raises(RuntimeError):
                client.post(_PATH, json=page, headers=headers)
        assert inserted
    assert _written(presentation)[:3] == (0, 0, 0)
    made = client.post(_PATH, json=page, headers=headers)
    assert made.status_code in {200, 201}, made.text
    assert _written(presentation)[:3] == (3, 3, 2)
    assert _component_count() == (500 if fails == "reserve" else 3)


def _current_state(presentation, component_id: str) -> dict:
    with presentation.transaction() as tx:
        row = tx.fetch_one(
            "SELECT r.editing_state FROM presentation.v2_component c "
            "JOIN presentation.v2_component_revision r ON r.component_id = c.id "
            "AND r.revision = c.current_revision WHERE c.id = %s",
            (component_id,),
        )
    assert row is not None
    return row["editing_state"]


def _retention_of(version: str) -> tuple[list[tuple], list[tuple]]:
    return (
        _sql("SELECT to_jsonb(v) FROM datasets.v2_version v WHERE id = %s", version),
        _sql("SELECT to_jsonb(h) FROM datasets.hold h WHERE version_id = %s ORDER BY id", version),
    )


_LABELS = pytest.mark.parametrize(
    "error",
    [None, GraphReadError("the graph is down"), GraphDeadlineExceededError("the graph timed out")],
    ids=["labels_read", "labels_failing", "labels_timing_out"],
)


@_LABELS
@pytest.mark.parametrize(
    ("unavailable", "code"),
    [
        (
            lambda version: _sql(
                "UPDATE datasets.v2_version SET expires_at = now() - interval '1 day' "
                "WHERE id = %s",
                version,
            ),
            "version_expired",
        ),
        (
            lambda version: _sql(
                "INSERT INTO datasets.withdrawal (version_id, withdrawn_by, reason) "
                "VALUES (%s, 'operator', 'takedown')",
                version,
            ),
            "version_withdrawn",
        ),
    ],
    ids=["expired", "withdrawn"],
)
def test_an_unpublish_stores_whatever_the_state_of_its_version(
    store, presentation, tmp_path, monkeypatch, error, unavailable, code
):
    """The retention check on the kept version applies to a published result only. An
    unpublish on an expired or withdrawn version stores and answers 200 with the new
    validator, a title beside it included, with the label read up, failing or timing out, and
    leaves the version's row and `hold` rows as they were. A title edit that leaves the
    component published is refused with nothing stored."""
    owner = install_signer(tmp_path, monkeypatch)()
    client, rig = _writer_client(store, presentation, tmp_path)
    version = rig.post().json()["id"]
    table = {"kind": "table", "source": {"dataset": rig.dataset, "version": version}}
    hidden, renamed, refused = (client.post(_PATH, json=table, headers=owner) for _ in range(3))
    assert hidden.status_code == renamed.status_code == refused.status_code == 201
    unavailable(version)
    if error is not None:
        monkeypatch.setattr(rig.runtime.definition_deps(), "enrichment", _GraphDown(error))

    def patch(created, change):
        return _patch(
            client, created.headers["location"], change, owner, etag=created.headers["etag"]
        )

    kept = _current_state(presentation, refused.json()["id"])
    retitled = patch(refused, {"title": "Renamed"})
    assert (retitled.status_code, retitled.json()["code"]) == (410, code)
    assert _current_state(presentation, refused.json()["id"]) == kept
    retention = _retention_of(version)
    for created, change in (
        (hidden, {"published": False}),
        (renamed, {"published": False, "title": "Renamed"}),
    ):
        answer = patch(created, change)
        assert answer.status_code == 200, answer.text
        assert answer.headers["etag"] != _state_of(created.headers["etag"])
        assert _current_state(presentation, created.json()["id"]).items() >= change.items()
        assert client.get(created.headers["location"]).status_code == 404
    assert _retention_of(version) == retention


@_LABELS
@pytest.mark.parametrize("published", [True, False], ids=["published", "unpublished"])
def test_a_title_edit_of_an_intent_chart_stores_with_the_graph_up_or_down(
    store, presentation, tmp_path, monkeypatch, error, published
):
    """A title edit leaves a chart's rows as they are, so it stores whether or not the label
    read answers, and reads no label."""
    owner = install_signer(tmp_path, monkeypatch)()
    client, rig = _writer_client(store, presentation, tmp_path)
    version = version_fixtures._built(rig)["id"]
    body = {
        "kind": "table",
        "source": {"dataset": rig.dataset, "version": version},
        "title": "Annual totals",
        "select": {"intent": {}},
    }
    chart = client.post(_PATH, json=body, headers=owner)
    assert chart.status_code == 201, chart.text
    labels = _GraphDown(error) if error is not None else None
    if labels is not None:
        monkeypatch.setattr(rig.runtime.definition_deps(), "enrichment", labels)
    change = {"title": "New totals"} | ({} if published else {"published": False})
    answer = _patch(client, chart.headers["location"], change, owner, etag=chart.headers["etag"])
    assert (answer.status_code, answer.json()["title"]) == (200, "New totals"), answer.text
    assert answer.headers["etag"][: 1 + STATE_HEX] != chart.headers["etag"][: 1 + STATE_HEX]
    assert _current_state(presentation, chart.json()["id"]).items() >= change.items()
    if labels is not None:
        assert labels.reads == 0


def test_an_unpublish_on_an_expired_version_leaves_its_retention_alone(
    store, presentation, tmp_path, monkeypatch
):
    """A guest's unpublish on an expired version, kept once and held by nothing since the open pin
    budget was spent, writes no
    `hold` row and leaves the version's row as it was, so the retention sweep marks the
    version as it would without the component."""
    mint = install_signer(tmp_path, monkeypatch)
    account = mint()
    guest = {
        **mint(tier="guest", sub=GUEST, scope="components", adr=ADDRESS),
        "x-dfo-caller-principal": "caller-secret",
    }
    client, rig = _writer_client(store, presentation, tmp_path, open_pins=0)
    version = rig.post().json()["id"]
    table = {"kind": "table", "source": {"dataset": rig.dataset, "version": version}}
    guests = client.post(_PATH, json=table, headers=guest)
    keeper = client.post(_PATH, json=table, headers=account)
    assert keeper.status_code == guests.status_code == 201, guests.text
    released = client.delete(
        keeper.headers["location"], headers={**account, "If-Match": keeper.headers["etag"]}
    )
    assert released.status_code == 200
    _sql(
        "UPDATE datasets.v2_version SET expires_at = now() - interval '1 day' WHERE id = %s",
        version,
    )

    def retention():
        return (
            _sql("SELECT to_jsonb(v) FROM datasets.v2_version v WHERE id = %s", version),
            _sql(
                "SELECT to_jsonb(h) FROM datasets.hold h WHERE version_id = %s ORDER BY id",
                version,
            ),
            _sql(
                "SELECT drawn FROM datasets.component_hold WHERE component_id = %s",
                guests.json()["id"],
            ),
        )

    before = retention()
    (row,), holds, drawn = before
    assert row[0]["kept_at"] is not None and row[0]["delete_marked_at"] is None
    assert all(hold[0]["released_at"] is not None for hold in holds) and drawn == [([],)]
    hidden = _patch(
        client, guests.headers["location"], {"published": False}, guest, etag=guests.headers["etag"]
    )
    assert hidden.status_code == 200, hidden.text
    assert retention() == before
    expiry.mark_expired(store)
    marked = _sql("SELECT delete_marked_at FROM datasets.v2_version WHERE id = %s", version)
    assert marked[0][0] is not None


def test_a_fix_of_a_private_page_keeps_its_drawings_until_a_takedown(
    store, presentation, tmp_path, monkeypatch
):
    """A fix that freezes a private page's items saves new drawings, so it keeps their versions.
    A title edit of the hidden page leaves those `hold` rows alone, and a takedown after it
    releases the page's `hold` row on the withdrawn version only."""
    from dfo_apis.presentation.components.withdraw import withdraw_drawn_on
    from tests.apis.datasets import test_component_retention_live as dataset
    from tests.apis.presentation.components import test_component_pass_live as publications

    dataset.copies.__wrapped__(store, tmp_path)
    owner = install_signer(tmp_path, monkeypatch)()
    client, rig = _writer_client(store, presentation, tmp_path)
    copies = rig.runtime.build_services.copies
    withdrawn, surviving = publications._A, publications._B
    publications._publish(store, copies, rig.runtime.job_store, withdrawn)
    publications._publish(store, copies, rig.runtime.job_store, surviving, groups=2, step=1)
    cards = [
        client.post(
            _PATH,
            json={"kind": "source", "source": {"dataset": dataset._DATASET, "version": version}},
            headers=owner,
        )
        for version in (withdrawn, surviving)
    ]
    assert [card.status_code for card in cards] == [201, 201]
    page = client.post(
        _PATH, json={"kind": "page", "items": [card.json()["id"] for card in cards]}, headers=owner
    )
    assert page.status_code == 201, page.text
    path, holder = page.headers["location"], ("component", page.json()["id"])

    def held() -> list[bool]:
        return [holder in dataset._holders(store, version) for version in (withdrawn, surviving)]

    assert held() == [False, False]
    hidden = _patch(client, path, {"published": False}, owner, etag=page.headers["etag"])
    assert hidden.status_code == 200 and held() == [False, False], hidden.text
    fixed = _fix(client, path, owner, etag=hidden.headers["etag"])
    assert fixed.status_code == 200, fixed.text
    assert held() == [True, True]
    retitled = _patch(client, path, {"title": "Hidden"}, owner, etag=fixed.headers["etag"])
    assert retitled.status_code == 200, retitled.text
    assert held() == [True, True]

    with store.transaction() as tx:
        insert_withdrawal(tx, version_id=withdrawn, withdrawn_by="operator", reason="takedown")
    impact = withdraw_drawn_on(
        presentation=presentation,
        datasets=store,
        versions=(withdrawn,),
        cause=f"takedown:{withdrawn}",
        by="operator",
    )
    assert holder[1] in impact.pages and not impact.failed
    assert held() == [False, True]


def test_the_change_a_key_number_shows_is_in_its_payload(
    store, presentation, tmp_path, monkeypatch
):
    client, rig = _writer_client(store, presentation, tmp_path)
    owner = install_signer(tmp_path, monkeypatch)()
    source = {"dataset": rig.dataset, "version": version_fixtures._built(rig)["id"]}
    table = client.post(_PATH, json={"kind": "table", "source": source}, headers=owner)
    first, *_, last = client.get(table.headers["location"]).json()["payload"]["rows"]
    basis = [first["time_period"], last["time_period"]]
    body = {
        "kind": "key_number",
        "source": source,
        "select": {"intent": {"change": {"basis": basis}}},
    }
    made = client.post(_PATH, json=body, headers=owner)
    assert made.status_code == 201, made.text
    read = client.get(made.headers["location"]).json()
    assert read["payload"]["change"] == {
        "value": pytest.approx(last["value"] - first["value"]),
        "derivation": "difference",
        "basis": basis,
    }
    assert not schema_errors("Component", read)


def test_a_key_number_never_shows_one_of_several_series(store, presentation, tmp_path, monkeypatch):
    from tests.apis.datasets import test_component_retention_live as dataset
    from tests.apis.presentation.components import test_component_pass_live as publications

    monkeypatch.setenv("DFO_V2_COMPONENT_WRITES", "true")
    dataset.copies.__wrapped__(store, tmp_path)
    owner = install_signer(tmp_path, monkeypatch)()
    client, rig = _writer_client(store, presentation, tmp_path)
    copies, jobs = rig.runtime.build_services.copies, rig.runtime.job_store
    one, two = publications._A, publications._B
    publications._publish(store, copies, jobs, one)
    figure = {"kind": "key_number", "source": {"dataset": dataset._DATASET}}
    made = client.post(_PATH, json=figure, headers=owner)
    assert made.status_code == 201, made.text
    path = made.headers["location"]

    published = publications._publish(store, copies, jobs, two, groups=2, step=1)
    publications._run(presentation, store, copies, jobs, published)
    live = client.get(path, headers=owner)
    drawn = live.json()["drawn_on"]
    assert (drawn["version"], drawn["fallback"]) == (
        one,
        {"wanted": two, "reason": "value_unmatched"},
    )

    source = {"dataset": dataset._DATASET, "version": two}
    refusals = [
        client.post(_PATH, json=figure, headers=owner),
        _patch(client, path, {"source": source}, owner, etag=live.headers["etag"]),
    ]
    # A figure stored on such a version before a write refused it.
    with presentation.transaction() as tx:
        tx.execute(
            "UPDATE presentation.v2_component SET drawn_on = %s WHERE id = %s",
            (two, made.json()["id"]),
        )
    read = client.get(path, headers=owner)
    refusals += [read, _fix(client, path, owner, etag=read.headers["etag"])]
    assert [(each.status_code, each.json()["code"]) for each in refusals] == [
        (422, "binding_invalid")
    ] * 4


def _state_of(etag: str) -> str:
    """The withdrawal validator an owner's `ETag` leads with (`component_access.state_part`)."""
    return f'"{etag[1 : 1 + STATE_HEX]}"'


def _body_of(etag: str) -> str:
    """The body digest an owner's `ETag` ends with, as a strong tag."""
    return f'"{etag[1 + STATE_HEX :]}'


def _patch(client, url, patch, headers, *, etag=None):
    wire = {**headers, "Content-Type": "application/merge-patch+json"}
    if etag is not None:
        wire["If-Match"] = etag
    return client.patch(url, json=patch, headers=wire)


def _fix(client, url, headers, *, etag=None, **body):
    wire = headers if etag is None else {**headers, "If-Match": etag}
    return client.post(f"{url}/fix", json=body, headers=wire)


def _fail_frames(patch, rig, *, fault):
    """Make every read of a frame drop its connection, find the object gone, or give a byte the
    version did not record."""

    class Stream(BytesIO):
        def read(self, size=-1):
            if fault == "gone":
                raise ObjectMissing(bucket="working", object_name="frame")
            raise ConnectionError("reset")

    def failing(open_file):
        @contextmanager
        def opened(*args, **kwargs):
            with open_file(*args, **kwargs) as stream:
                data = bytearray(stream.read())
            data[len(data) // 4] ^= 1
            yield BytesIO(data) if fault == "changed" else Stream(data)

        return opened

    files, reads = rig.runtime.files, rig.runtime.build_services.reads
    patch.setattr(type(files), "open", failing(type(files).open))
    for bucket in {type(each): each for each in reads.values()}:
        patch.setattr(bucket, "open_reader", failing(bucket.open_reader))


def test_a_chart_without_a_selection_is_titled_where_one_fits_and_follows_its_data(
    store, presentation, tmp_path, monkeypatch
):
    """The bars of four countries over one year have a titled chart. Over two years they have none,
    so the chart shows its plain rows there: on a refresh, a read, an edit of its source and a
    copy."""
    from tests.apis.presentation.components.test_component_pass_live import PASS_LABELS

    owner = install_signer(tmp_path, monkeypatch)()
    client, rig = _writer_client(store, presentation, tmp_path)
    website = _drawing_client(presentation, rig)
    base = version_fixtures._built(rig)["id"]
    one, two = "cv_" + "6" * 32, "cv_" + "7" * 32
    countries = [f"country/{code}" for code in ("ETH", "KEN", "UGA", "TZA")]
    source = {"dataset": rig.dataset}

    def create(**body):
        made = client.post(_PATH, json={"source": source, "published": True, **body}, headers=owner)
        assert made.status_code == 201, made.text
        assert made.json().get("select") == body.get("select")
        return made.json()["id"]

    def shown(component_id):
        """The version, whether a chart is drawn, and the rows."""
        body = client.get(f"{_PATH}/{component_id}").json()
        drawn = website.get(DRAWING_PATH.format(component_id=component_id), headers=_FIRST_PARTY)
        payload = drawn.json()["payload"]
        assert payload["rows"] == body["payload"]["rows"]
        return body["drawn_on"]["version"], "chart" in payload, payload["rows"]

    _publish_countries(store, rig, base, one, countries)
    bar, plain = create(kind="bar"), create(kind="bar", select={})
    for kind in ("bar", "table"):
        chart = shown(create(kind=kind))
        assert chart == shown(create(kind=kind, select={"intent": {}})), kind
        assert chart[:2] == (one, True)
    assert shown(plain)[:2] == (one, False)

    _publish_countries(store, rig, base, two, countries, periods=("2024", "2025"))
    services = rig.runtime.build_services
    deps = component_pass.PassDeps(
        presentation, store, services.copies, services.reads, definition=PASS_LABELS
    )

    def switched(component_id):
        return component_pass.switch_component(
            deps=deps, component_id=component_id, dataset_id=rig.dataset, target=two
        )

    # A read that fails says nothing of the version: no reader gets plain rows for it, and no
    # refresh keeps the earlier drawing for good.
    for fault, status, error in (
        ("dropped", 503, FrameUnread),
        ("changed", 503, FrameDiffers),
        ("gone", 410, ObjectMissing),
    ):
        with monkeypatch.context() as patch:
            _fail_frames(patch, rig, fault=fault)
            assert client.get(f"{_PATH}/{bar}").status_code == status, fault
            with pytest.raises(error):
                switched(bar)
        assert shown(bar)[:2] == (one, True)
    assert [switched(bar), switched(plain)] == ["switched", "switched"]
    assert shown(bar) == shown(plain) == shown(create(kind="bar"))
    assert shown(bar)[:2] == (two, False) and len(shown(bar)[2]) == 8

    url = f"{_PATH}/{bar}"
    for version, titled in ((one, True), (two, False)):
        etag = client.get(url, headers=owner).headers["etag"]
        fixed = _patch(client, url, {"source": {**source, "version": version}}, owner, etag=etag)
        assert fixed.status_code == 200, fixed.text
        assert shown(bar)[:2] == (version, titled)
    copied = {"from": bar, "revision": fixed.json()["revision"], "title": "Copy"}
    page = client.post(_PATH, json={"kind": "page", "items": [copied]}, headers=owner)
    assert page.status_code == 201, page.text
    [copy] = client.get(page.headers["location"] + "?expand=items", headers=owner).json()["items"]
    assert (copy["title"], copy["payload"]["rows"]) == ("Copy", shown(bar)[2])


def test_a_revision_checks_the_validator_and_can_replay_the_same_edit(
    store, presentation, tmp_path, monkeypatch
):
    mint = install_signer(tmp_path, monkeypatch)
    headers = {**mint(), "Accept-Encoding": "gzip"}
    client, _ = _writer_client(store, presentation, tmp_path)
    created = client.post(_PATH, json={"kind": "note", "text": "First"}, headers=headers)
    path, etag = created.headers["location"], created.headers["etag"]
    assert _patch(client, path, {"text": "Second"}, headers).status_code == 428
    updated = _patch(client, path, {"text": "Second"}, headers, etag=etag)
    assert updated.status_code == 200 and updated.json()["revision"] == 2
    assert updated.headers["etag"] == _state_of(client.get(path, headers=headers).headers["etag"])
    assert _patch(client, path, {"text": "Second"}, headers, etag=etag).json()["revision"] == 2
    stale = _patch(client, path, {"text": "Other edit"}, headers, etag=etag)
    assert stale.status_code == 412
    assert stale.json()["current"] == _state_of(updated.headers["etag"])
    assert client.get(path + "?revision=1").json()["text"] == "First"
    assert (
        _patch(
            client, path, {"title": "title\x1b"}, headers, etag=updated.headers["etag"]
        ).status_code
        == 400
    )
    assert _sql("SELECT count FROM datasets.daily_count WHERE class = 'component'") == [(2,)]


def test_a_revision_of_another_media_type_names_merge_patch(
    store, presentation, tmp_path, monkeypatch
):
    mint = install_signer(tmp_path, monkeypatch)
    headers = mint()
    client, _ = _writer_client(store, presentation, tmp_path)
    created = client.post(_PATH, json={"kind": "note", "text": "First"}, headers=headers)
    refused = client.patch(
        created.headers["location"],
        json={"text": "Second"},
        headers={**headers, "If-Match": created.headers["etag"]},
    )
    assert (refused.status_code, refused.json()["code"]) == (415, "unsupported_media_type")
    assert refused.headers["accept-patch"] == "application/merge-patch+json"


def test_editing_a_fallen_back_selection_queues_another_pass_to_the_head(
    store, presentation, tmp_path, monkeypatch
):
    from tests.apis.datasets import test_component_retention_live as dataset
    from tests.apis.presentation.components import test_component_pass_live as publications

    owner = install_signer(tmp_path, monkeypatch)()
    dataset.copies.__wrapped__(store, tmp_path)
    client, rig = _writer_client(store, presentation, tmp_path)
    jobs = rig.runtime.job_store
    copies = rig.runtime.build_services.copies
    current, wanted = publications._A, publications._B
    publications._publish(store, copies, jobs, current)
    created = client.post(
        _PATH,
        json={
            "kind": "line",
            "source": {"dataset": dataset._DATASET},
            "select": {"series": "region"},
        },
        headers=owner,
    )
    assert created.status_code == 201, created.text
    path = created.headers["location"]
    newest = publications._publish(store, copies, jobs, wanted, groups=9, step=1)
    publications._run(presentation, store, copies, jobs, newest)
    fallen_back = client.get(path, headers=owner)
    fallback = {"wanted": wanted, "reason": "limit_exceeded"}
    assert fallen_back.json()["drawn_on"]["fallback"] == fallback

    retitled = _patch(client, path, {"title": "Retitle"}, owner, etag=fallen_back.headers["etag"])
    assert retitled.json()["drawn_on"]["fallback"] == fallback
    revised = _patch(client, path, {"select": {"limit": 1}}, owner, etag=retitled.headers["etag"])
    assert revised.status_code == 200, revised.text
    assert revised.json()["drawn_on"]["version"] == current
    assert client.get(path).json()["drawn_on"]["retention"] == "kept"
    assert "fallback" not in revised.json()["drawn_on"]
    with store.transaction() as tx:
        pending = tx.fetch_one(
            "SELECT id FROM datasets.operation WHERE kind = 'component_pass' AND state = 'pending'"
        )
    assert pending is not None
    publications._run(
        presentation,
        store,
        copies,
        jobs,
        replace(newest, component_pass_job=jobs.get(pending["id"])),
    )
    assert client.get(path, headers=owner).json()["drawn_on"]["version"] == wanted


def test_an_admin_changes_only_listed_and_unpublishing_hides_all_revisions(
    store, presentation, tmp_path, monkeypatch
):
    mint = install_signer(tmp_path, monkeypatch)
    owner = mint()
    admin = mint(tier="first-party", sub="curator", scope="components listed")
    client, _ = _writer_client(store, presentation, tmp_path)
    created = client.post(_PATH, json={"kind": "note", "title": "Published"}, headers=owner)
    path, etag = created.headers["location"], created.headers["etag"]
    assert _patch(client, path, {"listed": True}, owner, etag=etag).status_code == 403
    assert (
        _patch(client, path, {"listed": True, "title": "bad"}, admin, etag=etag).status_code == 404
    )
    listed = _patch(client, path, {"listed": True}, admin, etag=etag)
    assert listed.status_code == 200 and listed.json()["listed"] is True
    assert listed.json()["title"] == "Published"
    hidden = _patch(client, path, {"published": False}, owner, etag=listed.headers["etag"])
    assert hidden.status_code == 200
    assert client.get(path, headers=owner).json()["listed"] is False
    assert client.get(path + "?revision=1").status_code == 404
    assert client.get(path + "?revision=1", headers=owner).json()["title"] == "Published"


def test_page_fix_pins_owned_live_items_in_one_batch_and_expands_the_frozen_revision(
    store, presentation, tmp_path, monkeypatch
):
    mint = install_signer(tmp_path, monkeypatch)
    owner = mint()
    other = mint(sub="other")
    client, rig = _writer_client(store, presentation, tmp_path)
    version = rig.post().json()["id"]
    source = {"kind": "table", "source": {"dataset": rig.dataset}, "select": {"limit": 1}}
    owned = client.post(_PATH, json=source, headers=owner)
    outside = client.post(_PATH, json=source, headers=other)
    assert owned.status_code == outside.status_code == 201
    page = client.post(
        _PATH,
        json={"kind": "page", "items": [owned.json()["id"], outside.json()["id"]]},
        headers=owner,
    )
    path, etag = page.headers["location"], page.headers["etag"]
    fixed = _fix(client, path, owner, etag=etag)
    assert fixed.status_code == 200, fixed.text
    expanded = client.get(path + "?expand=items").json()["items"]
    assert (expanded[0]["revision"], expanded[0]["source"]["version"]) == (2, version)
    assert expanded[0]["payload"]["rows"]
    assert expanded[1]["revision"] == 1 and "version" not in expanded[1]["source"]
    assert _fix(client, path, owner, etag=etag).json()["revision"] == 2
    owner_rows = _sql(
        "SELECT count FROM datasets.daily_count WHERE class = 'component' AND caller_key = %s",
        "website-user",
    )
    assert owner_rows == [(4,)]

    updated = _patch(
        client,
        owned.headers["location"],
        {"title": "Another revision"},
        owner,
        etag=client.get(owned.headers["location"], headers=owner).headers["etag"],
    )
    assert updated.status_code == 200 and updated.json()["revision"] == 3
    reordered = _patch(
        client,
        path,
        {"items": [outside.json()["id"], owned.json()["id"]]},
        owner,
        etag=fixed.headers["etag"],
    )
    assert reordered.status_code == 200, reordered.text
    after = client.get(path + "?expand=items").json()["items"]
    assert [(item["id"], item["revision"]) for item in after] == [
        (outside.json()["id"], 1),
        (owned.json()["id"], 2),
    ]


def test_a_page_fix_is_made_again_when_an_item_is_edited_during_it(
    store, presentation, tmp_path, monkeypatch
):
    mint = install_signer(tmp_path, monkeypatch)
    owner = mint()
    client, rig = _writer_client(store, presentation, tmp_path)
    rig.post()
    source = {"kind": "table", "source": {"dataset": rig.dataset}, "select": {"limit": 1}}
    item = client.post(_PATH, json=source, headers=owner)
    page = client.post(_PATH, json={"kind": "page", "items": [item.json()["id"]]}, headers=owner)
    path, etag = page.headers["location"], page.headers["etag"]
    write = component_writes.write_components
    overtaken = []

    def overtake(**kwargs):
        if len(kwargs["edits"]) == 2 and not overtaken:
            overtaken.append(True)
            edited = _patch(
                client,
                item.headers["location"],
                {"title": "Meanwhile"},
                owner,
                etag=item.headers["etag"],
            )
            assert edited.status_code == 200, edited.text
        return write(**kwargs)

    monkeypatch.setattr(component_writes, "write_components", overtake)

    fixed = _fix(client, path, owner, etag=etag)

    assert overtaken and fixed.status_code == 200, fixed.text
    [shown] = client.get(path + "?expand=items").json()["items"]
    assert (shown["title"], shown["revision"]) == ("Meanwhile", 3)


def test_strict_page_fix_rejects_live_items_and_stale_replays(
    store, presentation, tmp_path, monkeypatch
):
    mint = install_signer(tmp_path, monkeypatch)
    owner, other = mint(), mint(sub="other")
    client, rig = _writer_client(store, presentation, tmp_path)
    assert rig.post().status_code == 201
    source = {"kind": "source", "source": {"dataset": rig.dataset}}
    owned = client.post(_PATH, json=source, headers=owner)
    outside = client.post(_PATH, json=source, headers=other)
    assert owned.status_code == outside.status_code == 201
    owned_id, outside_id = owned.json()["id"], outside.json()["id"]
    page_body = {"kind": "page", "items": [owned_id, outside_id]}
    malformed = client.post(
        _PATH, json={"kind": "note", "items": ["comp_" + "0" * 26]}, headers=owner
    )
    assert (malformed.status_code, malformed.json()["code"]) == (400, "request_invalid")
    for member in ({"fix": True}, {"require_snapshot": True}):
        assert client.post(_PATH, json={**page_body, **member}, headers=owner).status_code == 400
    page = client.post(_PATH, json=page_body, headers=owner)
    assert page.status_code == 201, page.text
    path, etag = page.headers["location"], page.headers["etag"]
    for invalid in ({"fix": True}, {"require_snapshot": True}):
        assert _patch(client, path, invalid, owner, etag=etag).status_code == 400
    for invalid in ({"require_snapshot": False}, {"title": "Fixed"}):
        assert _fix(client, path, owner, etag=etag, **invalid).status_code == 400
    assert _fix(client, path, owner).json()["code"] == "precondition_required"
    assert (
        _fix(
            client,
            owned.headers["location"],
            owner,
            require_snapshot=True,
            etag=owned.headers["etag"],
        ).status_code
        == 400
    )

    outside_path = outside.headers["location"]
    hidden = _patch(client, outside_path, {"published": False}, other, etag=outside.headers["etag"])
    assert hidden.status_code == 200, hidden.text
    assert client.get(path + "?expand=items").json()["items"][1] == outside_id
    refused = _fix(client, path, owner, require_snapshot=True, etag=etag)
    assert (refused.status_code, refused.json()["pointer"]) == (400, "/require_snapshot")
    assert _state_of(client.get(path, headers=owner).headers["etag"]) == etag
    assert client.get(owned.headers["location"]).json()["revision"] == 1

    visible = _patch(client, outside_path, {"published": True}, other, etag=hidden.headers["etag"])
    assert visible.status_code == 200, visible.text
    assert _fix(client, path, owner, require_snapshot=True, etag=etag).status_code == 400
    chosen = _patch(client, path, {"items": [owned_id]}, owner, etag=etag)
    assert chosen.status_code == 200, chosen.text
    etag = chosen.headers["etag"]
    fixed = _fix(client, path, owner, require_snapshot=True, etag=etag)
    assert fixed.status_code == 200 and fixed.json()["revision"] == 3, fixed.text
    assert schema_errors("ComponentStored", fixed.json()) == []
    assert fixed.headers["etag"] == _state_of(client.get(path, headers=owner).headers["etag"])
    with presentation.transaction() as tx:
        saved = tx.fetch_one(
            "SELECT editing_state FROM presentation.v2_component_revision "
            "WHERE component_id = %s AND revision = 3",
            (page.json()["id"],),
        )
    assert "require_snapshot" not in saved["editing_state"]
    again = _fix(client, path, owner, require_snapshot=True, etag=etag)
    assert (again.status_code, again.json()) == (200, fixed.json())
    # A fix with another body is another request, whose If-Match names a state that has gone.
    assert _fix(client, path, owner, etag=etag).status_code == 412

    updated = _patch(client, path, {"items": [outside_id]}, owner, etag=fixed.headers["etag"])
    assert updated.status_code == 200, updated.text
    assert "since" in client.get(path + "?expand=items").json()["items"][0]["drawn_on"]
    replay = _fix(client, path, owner, require_snapshot=True, etag=etag)
    assert (replay.status_code, replay.headers["etag"]) == (412, _state_of(updated.headers["etag"]))


def test_a_page_fix_succeeds_when_a_member_is_taken_down_after_the_batch_commits(
    store, presentation, tmp_path, monkeypatch
):
    from dfo_apis.presentation.components import write
    from dfo_apis.stores.database import v2_versions
    from tests.apis.datasets import test_component_retention_live as dataset
    from tests.apis.presentation.components import test_component_pass_live as publications

    dataset.copies.__wrapped__(store, tmp_path)
    owner = install_signer(tmp_path, monkeypatch)()
    client, rig = _writer_client(store, presentation, tmp_path)
    copies, jobs = rig.runtime.build_services.copies, rig.runtime.job_store
    first, second = publications._A, publications._B
    card_ids = []
    for step, version in enumerate((first, second)):
        publications._publish(store, copies, jobs, version, step=step)
        card = client.post(
            _PATH,
            json={
                "kind": "source",
                "title": f"Drawing {step}",
                "source": {"dataset": dataset._DATASET},
            },
            headers=owner,
        )
        assert card.status_code == 201, card.text
        card_ids.append(card.json()["id"])
    page = client.post(_PATH, json={"kind": "page", "items": card_ids}, headers=owner)
    assert page.status_code == 201, page.text
    commit = write._commit_batch

    def take_down_after_commit(*args):
        committed, recorded_here, read = commit(*args)
        if recorded_here and len(committed) == 3:
            with store.transaction() as tx:
                v2_versions.insert_withdrawal(
                    tx, version_id=first, withdrawn_by="operator", reason="test_takedown"
                )
        return committed, recorded_here, read

    monkeypatch.setattr(write, "_commit_batch", take_down_after_commit)
    path, etag = page.headers["location"], page.headers["etag"]
    changed = _fix(client, path, owner, require_snapshot=True, etag=etag)
    assert changed.status_code == 200, changed.text
    replay = _fix(client, path, owner, require_snapshot=True, etag=etag)
    assert replay.status_code == 200 and replay.headers["etag"] == changed.headers["etag"]
    expanded = client.get(path + "?expand=items").json()["items"]
    assert expanded[0] == card_ids[0]
    assert expanded[1]["drawn_on"]["version"] == second
    assert dataset._holders(store, first) == set()
    assert ("component", page.json()["id"]) in dataset._holders(store, second)


def test_a_strict_page_fix_requires_nested_page_items_to_be_fixed(
    store, presentation, tmp_path, monkeypatch
):
    owner = install_signer(tmp_path, monkeypatch)()
    client, rig = _writer_client(store, presentation, tmp_path)
    assert rig.post().status_code == 201
    source = client.post(
        _PATH, json={"kind": "source", "source": {"dataset": rig.dataset}}, headers=owner
    )
    assert source.status_code == 201, source.text
    inner = client.post(_PATH, json={"kind": "page", "items": [source.json()["id"]]}, headers=owner)
    assert inner.status_code == 201, inner.text
    outer = client.post(_PATH, json={"kind": "page", "items": [inner.json()["id"]]}, headers=owner)
    assert outer.status_code == 201, outer.text
    path, etag = outer.headers["location"], outer.headers["etag"]
    refused = _fix(client, path, owner, require_snapshot=True, etag=etag)
    assert (refused.status_code, refused.json()["pointer"]) == (400, "/require_snapshot")
    inner_fixed = _fix(
        client, inner.headers["location"], owner, require_snapshot=True, etag=inner.headers["etag"]
    )
    assert inner_fixed.status_code == 200, inner_fixed.text
    outer_fixed = _fix(client, path, owner, require_snapshot=True, etag=etag)
    assert outer_fixed.status_code == 200, outer_fixed.text


def test_a_page_reads_live_exactly_when_a_strict_fix_of_the_same_items_is_refused(
    store, presentation, tmp_path, monkeypatch
):
    mint = install_signer(tmp_path, monkeypatch)
    owner = mint()
    client, rig = _writer_client(store, presentation, tmp_path)
    assert rig.post().status_code == 201
    source = {"kind": "source", "source": {"dataset": rig.dataset}}

    def create(body, headers=owner):
        made = client.post(_PATH, json=body, headers=headers)
        assert made.status_code == 201, made.text
        assert schema_errors("Component", made.json()) == []
        return made.json()

    def page(*items):
        return create({"kind": "page", "items": list(items)})

    def fix(made, **options):
        path = f"{_PATH}/{made['id']}"
        etag = client.get(path, headers=owner).headers["etag"]
        return _fix(client, path, owner, etag=etag, **options)

    card, outside = create(source)["id"], create(source, mint(sub="other"))["id"]
    assert "live" not in client.get(f"{_PATH}/{card}").json()
    inner = page(card)
    fixed_inner = page(card)
    assert fix(fixed_inner).json()["live"] is False
    pages = {
        "empty": (page(), False, False),
        "own": (page(card), True, False),
        "other": (page(outside), True, True),
        "nested live": (page(inner["id"]), True, True),
        "nested fixed": (page(fixed_inner["id"]), True, False),
    }
    for name, (made, before, after) in pages.items():
        path = f"{_PATH}/{made['id']}"
        assert made["live"] is before, name
        fixed = fix(made)
        assert fixed.status_code == 200 and fixed.json()["live"] is after, name
        strict = fix(made, require_snapshot=True)
        assert strict.status_code == (400 if after else 200), (name, strict.text)
        reads = {
            "owner": client.get(path, headers=owner),
            "expanded": client.get(path, params={"expand": "items"}),
        }
        for read in reads.values():
            assert read.json()["live"] is after, name
            assert schema_errors("Component", read.json()) == []
        assert client.get(path, params={"revision": 1}).json()["live"] is before, name
    listed = client.get(_PATH, params={"owner": "me"}, headers=owner).json()["items"]
    shown = {item["id"]: item["live"] for item in listed if item["kind"] == "page"}
    assert {name: shown[made["id"]] for name, (made, _, _) in pages.items()} == {
        name: after for name, (_, _, after) in pages.items()
    }
    nested = client.get(f"{_PATH}/{pages['nested live'][0]['id']}", params={"expand": "items"})
    assert nested.json()["items"][0]["live"] is True

    # An item counts after it stops being readable. Only an item that is gone cannot be fixed.
    def unpublish(path, etag):
        return _patch(client, path, {"published": False}, owner, etag=etag)

    def withdraw(path, etag):
        return client.delete(path, headers=owner | {"If-Match": etag})

    for end, strict in ((unpublish, 200), (withdraw, 400)):
        note = create({"kind": "note", "text": end.__name__})
        holder, path = page(note["id"]), f"{_PATH}/{note['id']}"
        assert end(path, client.get(path, headers=owner).headers["etag"]).status_code == 200
        assert client.get(f"{_PATH}/{holder['id']}").json()["live"] is True, end.__name__
        assert fix(holder, require_snapshot=True).status_code == strict, end.__name__


def test_a_fix_of_a_page_snapshotted_in_v1_conflicts_until_the_map_records_its_fixed_items(
    store, presentation, tmp_path, monkeypatch
):
    from dfo_apis.presentation.store.shares import LiveShareStore
    from dfo_data_tools.assembler.core.ports import FrameRef
    from tests.apis.datasets import test_component_retention_live as dataset
    from tests.apis.presentation.store import test_v2_component_map as legacy

    owner = install_signer(tmp_path, monkeypatch)()
    copies = dataset.copies.__wrapped__(store, tmp_path)
    legacy._card_revision(presentation, 1, dataset._DERIVED)
    legacy._share(presentation, "LivePage", mode="live", owner="website-user")
    assert legacy._map(presentation, store, copies).deferred == 0
    page = legacy.mapping.mapped_component_id(presentation, "LivePage")
    path = f"{_PATH}/{page}"
    client, _ = _writer_client(store, presentation, tmp_path)
    assert client.get(path, headers=owner).json()["live"] is True
    outer = client.post(_PATH, json={"kind": "page", "items": [page]}, headers=owner)
    holder = outer.headers["location"]
    pinned = _fix(client, holder, owner, etag=outer.headers["etag"])
    assert pinned.status_code == 200, pinned.text
    LiveShareStore(store=presentation).snapshot_share(
        share_id="LivePage",
        revision=1,
        frames={1: FrameRef(dataset._DATASET, dataset._DERIVED)},
        renderings={},
    )
    snapshotted = client.get(path, headers=owner)
    assert snapshotted.json()["live"] is True
    etag = snapshotted.headers["etag"]
    for body in ({}, {"require_snapshot": True}):
        result = _fix(client, path, owner, etag=etag, **body)
        assert (result.status_code, result.json()["code"]) == (412, "edit_conflict")

    assert legacy._map(presentation, store, copies).deferred == 0
    mapped = client.get(path, headers=owner)
    assert (mapped.json()["revision"], mapped.json()["live"]) == (2, False)
    fixed = _fix(client, path, owner, require_snapshot=True, etag=mapped.headers["etag"])
    assert fixed.status_code == 200 and fixed.json()["live"] is False, fixed.text
    # The outer page holds revision 1, recorded with a live item, and both bodies say so.
    expanded = client.get(holder, params={"expand": "items"}).json()
    assert (expanded["live"], expanded["items"][0]["live"]) == (True, True)
    refused = _fix(
        client,
        holder,
        owner,
        require_snapshot=True,
        etag=client.get(holder, headers=owner).headers["etag"],
    )
    assert (refused.status_code, refused.json()["pointer"]) == (400, "/require_snapshot")


@pytest.mark.usefixtures("saved_card_reader")
def test_curating_an_ownerless_mapped_card_keeps_its_drawing(
    store, presentation, tmp_path, monkeypatch
):
    from dfo_apis.datasets.serving.builds import keeping
    from tests.apis.datasets import test_component_retention_live as dataset
    from tests.apis.presentation.store import test_v2_component_map as legacy

    curator = install_signer(tmp_path, monkeypatch)(
        tier="first-party", sub="curator", scope="components listed"
    )
    copies = dataset.copies.__wrapped__(store, tmp_path)
    keeping.keep(
        store, copies, version_id=dataset._DERIVED, holder=keeping.Holder("share", "oldOneAb")
    )
    legacy._card_revision(presentation, 1, dataset._DERIVED)
    legacy._share(presentation, "oldOneAb")
    assert legacy._map(presentation, store, copies).deferred == 0
    card = legacy.mapping.mapped_component_id(presentation, legacy._CARD)
    assert ("component", card) in dataset._holders(store, dataset._DERIVED)
    rig = _rig(store, tmp_path)
    runtime = replace(
        rig.runtime, build_services=replace(rig.runtime.build_services, copies=copies)
    )
    client = ComponentClient(
        build_v2_app(
            [RouteGroup.COMPONENTS],
            datasets=runtime,
            component_store=presentation,
            legacy_frames=SavedFrames(),
        )
    )
    path = f"{_PATH}/{card}"
    visible = client.get(path, headers=curator)
    assert visible.status_code == 200, visible.text
    listed = _patch(client, path, {"listed": True}, curator, etag=visible.headers["etag"])
    assert listed.status_code == 200 and listed.json()["listed"] is True, listed.text
    assert ("component", card) in dataset._holders(store, dataset._DERIVED)


@pytest.mark.parametrize("change", [None, {"title": "First"}], ids=["fix", "title"])
def test_a_write_another_edit_follows_before_its_response_answers_the_state_it_stored(
    store, presentation, tmp_path, monkeypatch, change
):
    """When another edit lands between a write's commit and its response, the answer is the state
    the write stored and its validator, which the later edit has made stale."""
    from dfo_apis.v2 import component_writes

    owner = install_signer(tmp_path, monkeypatch)()
    client, rig = _writer_client(store, presentation, tmp_path)
    assert rig.post().status_code == 201
    card = client.post(
        _PATH, json={"kind": "source", "source": {"dataset": rig.dataset}}, headers=owner
    )
    page = client.post(_PATH, json={"kind": "page", "items": [card.json()["id"]]}, headers=owner)
    assert page.status_code == 201, page.text
    path = page.headers["location"]
    write = component_writes.write_components
    between: list[str] = []

    def write_then_edit(**kwargs):
        written = write(**kwargs)
        if not between:
            between.append(client.get(path, headers=owner).headers["etag"])
            later = _patch(client, path, {"text": "Later"}, owner, etag=between[0])
            assert later.status_code == 200 and later.json()["revision"] == 3, later.text
        return written

    monkeypatch.setattr(component_writes, "write_components", write_then_edit)
    if change is None:
        answer = _fix(client, path, owner, require_snapshot=True, etag=page.headers["etag"])
    else:
        answer = _patch(client, path, change, owner, etag=page.headers["etag"])
    assert (answer.status_code, answer.json()["revision"]) == (200, 2), answer.text
    assert answer.headers["etag"] == _state_of(between[0])
    assert client.get(path, params={"revision": 2}, headers=owner).json()["revision"] == 2
    stale = _patch(client, path, {"title": "Unseen"}, owner, etag=answer.headers["etag"])
    assert (stale.status_code, stale.json()["code"]) == (412, "edit_conflict")


def test_a_second_snapshot_of_an_edited_card_preserves_both_drawings(
    store, presentation, tmp_path, monkeypatch
):
    mint = install_signer(tmp_path, monkeypatch)
    owner = mint()
    client, rig = _writer_client(store, presentation, tmp_path)
    version = rig.post().json()["id"]
    source = {"dataset": rig.dataset, "version": version}
    card = client.post(_PATH, json={"kind": "table", "source": source, "title": "A"}, headers=owner)
    assert card.status_code == 201, card.text
    page = {"kind": "page", "items": [card.json()["id"]]}

    def saving(revision):
        item = {"from": card.json()["id"], "revision": revision, "saved": True}
        return {"kind": "page", "items": [item]}

    def snapshot(revision):
        body = saving(revision)
        key = {"Idempotency-Key": f"snapshot-of-revision-{revision}"}
        created = client.post(_PATH, json=body, headers=owner | key)
        assert created.status_code == 201, created.text
        assert created.json()["live"] is False
        replay = client.post(_PATH, json=body, headers=owner | key)
        assert replay.status_code == 200 and replay.json()["id"] == created.json()["id"]
        return created.headers["location"] + "?expand=items"

    selected = saving(1)
    first = snapshot(1)
    plain = {"Idempotency-Key": "page-of-the-live-card"}
    ordinary = client.post(_PATH, json=page, headers=owner | plain)
    assert ordinary.status_code == 201 and ordinary.json()["live"] is True
    changed = _patch(
        client, card.headers["location"], {"title": "B"}, owner, etag=card.headers["etag"]
    )
    assert changed.status_code == 200, changed.text
    second = snapshot(2)
    replay = client.post(_PATH, json=page, headers=owner | plain)
    assert replay.status_code == 200 and replay.json()["id"] == ordinary.json()["id"]
    first_key = {"Idempotency-Key": "snapshot-of-revision-1"}
    saved = client.post(_PATH, json=selected, headers=owner | first_key)
    assert saved.status_code == 200 and first.startswith(saved.headers["location"])
    assert first != second
    for url, revision, title in ((first, 1, "A"), (second, 2, "B")):
        (item,) = client.get(url).json()["items"]
        assert (item["revision"], item["title"], item["source"]["version"]) == (
            revision,
            title,
            version,
        )


def test_a_snapshot_page_saves_notes_and_nested_pages_by_revision_alone(
    store, presentation, tmp_path, monkeypatch
):
    owner = install_signer(tmp_path, monkeypatch)()
    client, rig = _writer_client(store, presentation, tmp_path)
    version = rig.post().json()["id"]
    card = client.post(
        _PATH,
        json={"kind": "table", "source": {"dataset": rig.dataset, "version": version}},
        headers=owner,
    ).json()["id"]
    note = client.post(_PATH, json={"kind": "note", "text": "Read me"}, headers=owner).json()["id"]
    inner = client.post(
        _PATH,
        json={"kind": "page", "items": [{"from": note, "revision": 1, "saved": True}]},
        headers=owner,
    )
    assert (inner.status_code, inner.json()["live"]) == (201, False), inner.text
    inner = inner.json()["id"]
    items = [{"from": each, "revision": 1, "saved": True} for each in (card, note, inner)]
    saved = client.post(_PATH, json={"kind": "page", "items": items}, headers=owner)
    assert saved.status_code == 201, saved.text
    assert saved.json()["live"] is False
    # A note without `saved` follows its component, as every other kind does.
    items[1].pop("saved")
    follows = client.post(_PATH, json={"kind": "page", "items": items}, headers=owner)
    assert (follows.status_code, follows.json()["live"]) == (201, True), follows.text
    expanded = client.get(saved.headers["location"] + "?expand=items", headers=owner).json()
    assert [(item["id"], item["revision"]) for item in expanded["items"]] == [
        (card, 1),
        (note, 1),
        (inner, 1),
    ]


def test_a_page_shows_a_card_itself_or_a_copy_with_the_change_an_item_states(
    store, presentation, tmp_path, monkeypatch
):
    from tests.apis.presentation.store.test_v2_component_map import _connect_as_migrator

    mint = install_signer(tmp_path, monkeypatch)
    owner = mint()
    client, rig = _writer_client(store, presentation, tmp_path)
    version = version_fixtures._built(rig)["id"]
    line = {
        "kind": "line",
        "title": "Aid",
        "text": "Words",
        "source": {"dataset": rig.dataset},
        "select": {"intent": {}},
    }
    card = client.post(_PATH, json=line, headers=owner).json()["id"]
    # A card mapped from v1 can hold a longer text than a create takes.
    long = "Words " * 300
    connection = _connect_as_migrator(presentation)
    connection.cursor().execute(
        "UPDATE presentation.v2_component_revision SET editing_state = "
        "jsonb_set(editing_state, '{text}', to_jsonb(%s::text)) WHERE component_id = %s",
        (long, card),
    )
    connection.commit()
    connection.close()

    def page(caller, *stated, key="a" * 16):
        items = [{"from": card, "revision": 1, **each} for each in stated]
        return client.post(
            _PATH,
            json={"kind": "page", "items": items},
            headers=caller | {"Idempotency-Key": key},
        )

    written, counted = _written(presentation), _component_count()
    same = {"title": "Aid", "text": long, "view": "line"}
    as_it_is = page(owner, {}, same, {"saved": True}, {**same, "saved": True})
    assert as_it_is.status_code == 201, as_it_is.text
    assert as_it_is.json()["items"] == [card] * 4 and as_it_is.json()["live"] is True
    assert _written(presentation)[0] == written[0] + 1 and _component_count() == counted + 1

    stated = ({"title": "Other"}, {"view": "table", "saved": True})
    changed = page(owner, *stated, key="b" * 16)
    assert changed.status_code == 201, changed.text
    written = _written(presentation)
    again = page(owner, *stated, key="b" * 16)
    assert (again.status_code, again.json()) == (200, changed.json())
    assert _written(presentation) == written and _component_count() == counted + 4
    live, saved = client.get(changed.headers["location"] + "?expand=items").json()["items"]
    assert (live["title"], live["text"], live["source"].get("version")) == ("Other", long, None)
    assert (saved["title"], saved["view"], saved["source"]["version"]) == ("Aid", "table", version)
    assert live["select"] == saved["select"] == line["select"]
    assert not {live["id"], saved["id"]} & {card}

    # Another caller shows the published card itself, and saves it as a copy of their own.
    other = mint(sub="other")
    theirs = page(other, {}, {"saved": True})
    assert theirs.status_code == 201, theirs.text
    shown, copied = theirs.json()["items"]
    assert shown == card and copied != card
    mine = client.get(f"{_PATH}?owner=me", headers=other).json()["items"]
    assert {each["id"] for each in mine} == {copied, theirs.json()["id"]}
    assert client.get(f"{_PATH}/{card}", headers=owner).json()["revision"] == 1

    # A note stands after the text of the component, or alone.
    worded, bare = (
        client.post(_PATH, json=body, headers=owner).json()["id"]
        for body in ({"kind": "note", "text": "Words"}, {"kind": "note", "title": "Aid"})
    )
    items = [
        {"from": worded, "revision": 1, "note": "A" * 993},
        {"from": bare, "revision": 1, "note": "Mine", "saved": True},
    ]
    noted = client.post(_PATH, json={"kind": "page", "items": items}, headers=owner)
    assert noted.status_code == 201, noted.text
    copies = client.get(noted.headers["location"] + "?expand=items").json()["items"]
    assert [copy["text"] for copy in copies] == ["Words\n\n" + "A" * 993, "Mine"]
    assert not {copy["id"] for copy in copies} & {worded, bare}


def test_a_live_item_of_a_page_follows_the_dataset_of_a_fixed_card(
    store, presentation, tmp_path, monkeypatch
):
    from tests.apis.datasets import test_component_retention_live as dataset
    from tests.apis.presentation.components import test_component_pass_live as publications

    monkeypatch.setenv("DFO_V2_COMPONENT_WRITES", "true")
    monkeypatch.setenv("DFO_V2_LIVE_SLOT_PASS", "false")
    owner = install_signer(tmp_path, monkeypatch)()
    dataset.copies.__wrapped__(store, tmp_path)
    client, rig = _writer_client(store, presentation, tmp_path)
    jobs, copies = rig.runtime.job_store, rig.runtime.build_services.copies
    before, after = publications._A, publications._B
    publications._publish(store, copies, jobs, before)

    def create(body, key):
        return client.post(_PATH, json=body, headers=owner | {"Idempotency-Key": key * 16})

    def shown(location):
        page = client.get(location + "?expand=items").json()
        assert not schema_errors("Component", page)
        return page["live"], [
            (item["drawn_on"]["version"], len(item["payload"]["rows"])) for item in page["items"]
        ]

    source = {"dataset": dataset._DATASET}
    drawn = {"kind": "line", "select": {"series": "region"}, "title": "Aid", "text": "Words"}
    fixed, follows = (
        create({**drawn, "source": each}, key).json()["id"]
        for each, key in (({**source, "version": before}, "a"), (source, "b"))
    )
    counted = _component_count()
    page = {
        "kind": "page",
        "items": [
            {"from": fixed, "revision": 1, "note": "Mine", "live": True},
            {"from": fixed, "revision": 1},
            {"from": follows, "revision": 1, "live": True},
        ],
    }
    made, again = create(page, "c"), create(page, "c")
    assert (made.status_code, again.status_code) == (201, 200), made.text
    assert again.json() == made.json() and _component_count() == counted + 2
    copy, *themselves = made.json()["items"]
    assert copy != fixed and themselves == [fixed, follows]
    location = made.headers["location"]
    assert shown(location) == (True, [(before, 1)] * 3)

    newest = publications._publish(store, copies, jobs, after, groups=2, step=1)
    publications._run(presentation, store, copies, jobs, newest)
    assert shown(location) == (True, [(after, 2), (before, 1), (after, 2)])
    read = client.get(f"{_PATH}/{copy}").json()
    assert (read["title"], read["text"]) == ("Aid", "Words\n\nMine")
    assert "version" not in read["source"] and read["select"] == drawn["select"]
    assert read["drawn_on"]["stale"] is False
    assert [each["version"] for each in read["history"]] == [after, before]

    etag = client.get(location, headers=owner).headers["etag"]
    assert client.delete(location, headers=owner | {"If-Match": etag}).status_code == 200
    left = [client.get(f"{_PATH}/{each}").status_code for each in (copy, fixed, follows)]
    assert left == [410, 200, 200]


def test_a_refused_item_of_a_page_is_named_and_leaves_nothing(
    store, presentation, tmp_path, monkeypatch
):
    mint = install_signer(tmp_path, monkeypatch)
    owner = mint()
    client, rig = _writer_client(store, presentation, tmp_path)
    version = rig.post().json()["id"]
    source = {"dataset": rig.dataset, "version": version}

    def create(body):
        return client.post(_PATH, json=body, headers=owner).json()["id"]

    card = create({"kind": "table", "source": source, "title": "Aid"})
    undrawn = create({"kind": "source", "source": source})
    note = create({"kind": "note", "text": "Read me"})
    inner = create({"kind": "page", "items": [note]})
    private = create({"kind": "note", "text": "Mine", "published": False})
    with presentation.transaction() as tx:
        tx.execute(
            "UPDATE presentation.v2_component SET drawn_on = NULL, drawn_since = NULL "
            "WHERE id = %s",
            (undrawn,),
        )
    first = {"from": card, "revision": 1, "title": "A copy"}
    changed = {"from": card, "revision": 2}
    written, counted = _written(presentation), _component_count()

    def refuse(caller, *items):
        refused = client.post(
            _PATH, json={"kind": "page", "items": [first, *items]}, headers=caller
        )
        problem = refused.json()
        assert refused.status_code == problem["status"] and not schema_errors("Problem", problem)
        listed = problem["params"]["items"]
        problem["params"].pop("items")
        about_the_response = {"type", "title", "status", "trace_id"}
        assert listed[0] == {
            name: value
            for name, value in problem.items()
            if name not in about_the_response and value != {}
        }
        assert all(each["detail"] for each in listed)
        return [(each["pointer"], each["code"], each.get("cause")) for each in listed]

    for item, at, cause in (
        (changed, "", "item_changed"),
        ({"from": undrawn, "revision": 1, "saved": True}, "", "item_undrawn"),
        (private, "", "item_unpublished"),
        ({"from": private, "revision": 1, "text": "Other"}, "", "item_unpublished"),
        ({"kind": "note", "text": "Mine", "published": False}, "", "item_unpublished"),
        ({"from": note, "revision": 2}, "", "item_changed"),
        ({"from": card, "revision": 1, "title": "A" * 121}, "/title", None),
        ({"from": card, "revision": 1, "text": "Invalid\x1b"}, "/text", None),
        ({"kind": "note", "text": "Invalid\x1b"}, "/text", None),
        ({"from": card, "revision": 1, "view": "bar"}, "/view", None),
        ({"from": inner, "revision": 1, "title": "Other"}, "", None),
        ({"from": inner, "revision": 1, "note": "Mine"}, "", None),
        ({"from": note, "revision": 1, "note": "A" * 992}, "/note", None),
        ({"from": card, "revision": 1, "note": "Invalid\x1b"}, "/note", None),
        ({"from": note, "revision": 1, "live": True}, "/live", None),
        ({"from": inner, "revision": 1, "live": True}, "/live", None),
    ):
        assert refuse(owner, item) == [(f"/items/1{at}", "request_invalid", cause)], item
    for item in (
        {"from": card, "revision": 1, "text": "Other", "note": "Mine"},
        {"from": card, "revision": 1, "saved": True, "live": True},
        {"kind": "note", "text": "Read me", "note": "Mine"},
    ):
        both = client.post(_PATH, json={"kind": "page", "items": [first, item]}, headers=owner)
        assert (both.status_code, both.json()["pointer"]) == (400, "/items/1"), both.text
    hidden = {"from": private, "revision": 1}
    assert refuse(mint(sub="other"), hidden, changed, first, private) == [
        ("/items/1", "not_found", None),
        ("/items/2", "request_invalid", "item_changed"),
        ("/items/4", "not_found", None),
    ]
    # A fault found while a new item is drawn is named beside those found before it.
    undrawable = {"kind": "table", "source": {"dataset": "spec_" + "0" * 32}}
    assert refuse(owner, undrawable, changed, undrawable) == [
        ("/items/1", "dataset_unknown", None),
        ("/items/2", "request_invalid", "item_changed"),
        ("/items/3", "dataset_unknown", None),
    ]
    assert (_written(presentation), _component_count()) == (written, counted)
    # A card saved as it is on a version that has gone is found at the commit, whose write intent
    # stays, and is named there.
    _sql(
        "UPDATE datasets.v2_version SET expires_at = now() - interval '1 day' WHERE id = %s",
        version,
    )
    saved = {"from": card, "revision": 1, "saved": True}
    first = note
    assert refuse(owner, saved, note, saved) == [
        ("/items/1", "version_expired", None),
        ("/items/3", "version_expired", None),
    ]
    again = client.post(_PATH, json={"kind": "page", "items": [note, saved, saved]}, headers=owner)
    offered = [each["next"] for each in again.json()["params"]["items"]]
    assert offered == [again.json()["next"]] * 2 and offered[0][0]["method"] == "POST"
    assert (_written(presentation)[:3], _component_count()) == (written[:3], counted)


def test_a_published_page_takes_only_published_items(store, presentation, tmp_path, monkeypatch):
    owner = install_signer(tmp_path, monkeypatch)()
    client, _ = _writer_client(store, presentation, tmp_path)

    def create(**body):
        made = client.post(_PATH, json=body, headers=owner)
        assert made.status_code == 201, made.text
        return made

    def patch(made, change):
        path = made.headers["location"]
        etag = client.get(path, headers=owner).headers["etag"]
        return _patch(client, path, change, owner, etag=etag)

    def refused(answer, *pointers):
        assert (answer.status_code, answer.json()["pointer"]) == (400, pointers[0]), answer.text
        assert answer.json()["params"]["items"] == [
            {
                "pointer": pointer,
                "code": "request_invalid",
                "action": "fix",
                "cause": "item_unpublished",
                "detail": "A published page takes only published items.",
            }
            for pointer in pointers
        ]

    first, second = (create(kind="note", text=text) for text in ("First", "Second"))
    ids = [first.json()["id"], second.json()["id"]]
    public = create(kind="page", items=ids[:1])
    assert patch(second, {"published": False}).status_code == 200
    refused(patch(public, {"items": [*ids, ids[1]]}), "/items/1", "/items/2")
    itself = patch(public, {"items": [public.json()["id"], ids[1]]}).json()["params"]["items"]
    assert [(each["pointer"], each.get("cause")) for each in itself] == [
        ("/items/0", None),
        ("/items/1", "item_unpublished"),
    ]
    # An unpublished page holds its owner's private items, and is published once they are.
    private = create(kind="page", items=ids, published=False)
    refused(patch(private, {"published": True}), "/items/1")
    assert patch(private, {"title": "Mine"}).status_code == 200
    assert patch(second, {"published": True}).status_code == 200
    assert patch(private, {"published": True}).status_code == 200
    # An item that is hidden or withdrawn later keeps its place on a page its readers have.
    assert patch(second, {"published": False}).status_code == 200
    assert patch(private, {"title": "Ours", "items": ids[::-1]}).status_code == 200
    gone = owner | {"If-Match": client.get(f"{_PATH}/{ids[1]}", headers=owner).headers["etag"]}
    assert client.delete(f"{_PATH}/{ids[1]}", headers=gone).status_code == 200
    for published in (False, True):
        assert patch(private, {"published": published}).status_code == 200


def test_one_read_of_a_page_draws_each_chart_once_and_says_what_it_leaves_out(
    store, presentation, tmp_path, monkeypatch
):
    from dfo_apis.v2 import component_page, component_render

    owner = install_signer(tmp_path, monkeypatch)()
    client, rig = _writer_client(store, presentation, tmp_path)
    drawing = _drawing_client(presentation, rig)
    version = version_fixtures._built(rig)["id"]
    line = {"kind": "line", "source": {"dataset": rig.dataset}, "select": {"intent": {}}}
    items = [
        line,
        {**line, "saved": True},
        {"kind": "note", "text": "Words"},
        {"kind": "note", "text": "Gone"},
        {"kind": "note", "text": "Mine"},
    ]
    made = client.post(_PATH, json={"kind": "page", "items": items}, headers=owner)
    assert made.status_code == 201, made.text
    ids = made.json()["items"]
    gone = client.get(f"{_PATH}/{ids[3]}", headers=owner)
    headers = owner | {"If-Match": gone.headers["etag"]}
    assert client.delete(f"{_PATH}/{ids[3]}", headers=headers).status_code == 200
    mine = client.get(f"{_PATH}/{ids[4]}", headers=owner).headers["etag"]
    hidden = _patch(client, f"{_PATH}/{ids[4]}", {"published": False}, owner, etag=mine)
    assert hidden.status_code == 200, hidden.text
    path = DRAWING_PATH.format(component_id=made.json()["id"])
    alone = [
        drawing.get(DRAWING_PATH.format(component_id=each) + query, headers=_FIRST_PARTY).json()
        for each, query in ((ids[0], ""), (ids[1], "?revision=1"))
    ]

    drawn = []
    draw = component_render.version_payload
    monkeypatch.setattr(
        component_render,
        "version_payload",
        lambda *args, **kwargs: drawn.append(kwargs["revision"].id) or draw(*args, **kwargs),
    )
    read = drawing.get(path + "?expand=items", headers=_FIRST_PARTY)
    assert read.status_code == 200, read.text
    page = read.json()
    assert not schema_errors("ComponentDrawing", page)
    assert drawn == ids[:2]
    for card, itself in zip(page["items"][:2], alone, strict=True):
        assert card["payload"]["chart"] == itself["payload"]["chart"]
        assert (card["payload"]["rows"], card.get("description"), card.get("warnings")) == (
            itself["payload"]["rows"],
            itself.get("description"),
            itself.get("warnings"),
        )
        assert card["drawn_on"]["version"] == version
    assert "stale" in page["items"][0]["drawn_on"] and "stale" not in page["items"][1]["drawn_on"]
    assert (page["items"][2]["text"], page["items"][3:]) == ("Words", ids[3:])
    assert page["problems"] == [
        {
            "pointer": "/items/3",
            "code": "component_withdrawn",
            "action": "stop",
            "detail": "This component was withdrawn.",
        },
        {
            "pointer": "/items/4",
            "code": "not_found",
            "action": "stop",
            "detail": "No readable component has that ID or revision.",
        },
    ]
    expanded = client.get(made.headers["location"] + "?expand=items").json()
    assert not schema_errors("Component", expanded)
    assert (expanded["items"][3:], expanded["problems"]) == (ids[3:], page["problems"])

    # A chart past the bound of the page is left out, and what follows it is shown.
    room = len(json.dumps(page["items"][0], separators=(",", ":"))) * 3 // 2
    monkeypatch.setattr(component_page, "PAGE_DRAWING_BYTES", room)
    bounded = drawing.get(path + "?expand=items", headers=_FIRST_PARTY).json()
    assert [type(item) for item in bounded["items"][:3]] == [dict, str, dict]
    assert bounded["problems"][0].pop("detail")
    assert bounded["problems"][0] == {
        "pointer": "/items/1",
        "code": "select_limit_exceeded",
        "action": "fix",
    }
    plain = drawing.get(path, headers=_FIRST_PARTY).json()
    assert plain["items"] == ids and "problems" not in plain


def test_chart_intent_draws_the_recorded_frame_and_keeps_its_validator(
    store, presentation, tmp_path, monkeypatch
):
    headers = install_signer(tmp_path, monkeypatch)()
    client, rig = _writer_client(store, presentation, tmp_path)
    version = version_fixtures._built(rig)["id"]
    url = f"/v2/datasets/{rig.dataset}/versions/{version}"
    assert rig.client.get(url, params={"view": "presentation"}).json()["parameter"] == "view"
    assert rig.client.get(url, params={"q": "x"}).status_code == 400
    # The dataset drawing operation serves the frame view route 10 no longer takes.
    drawing = _dataset_drawing_client(rig)
    drawing_url = f"/internal/presentation/datasets/{rig.dataset}/versions/{version}/drawing"
    drawn = drawing.get(drawing_url, headers=service_headers(_REFRESH))
    assert drawn.status_code == 200, drawn.text
    assert drawn.headers["cache-control"] == "no-store"
    view = drawn.json()["presentation"]
    [units] = [each["values"] for each in view["dimensions"] if each["name"] == "unit"]
    assert units and all(view["labels"][unit] != unit for unit in units)
    assert not schema_errors("VersionDrawing", drawn.json()), schema_errors(
        "VersionDrawing", drawn.json()
    )
    missing = drawing.get(
        drawing_url, params={"dimension": "missing"}, headers=service_headers(_REFRESH)
    )
    assert (missing.status_code, missing.json()["code"]) == (400, "request_invalid")
    for principal, status, code in (
        ({}, 401, "unauthenticated"),
        ({"x-dfo-service-token": "wrong"}, 401, "unauthenticated"),
        (service_headers(_PIN), 403, "forbidden"),
    ):
        refused = drawing.get(drawing_url, headers=principal)
        assert (refused.status_code, refused.json()["code"]) == (status, code), principal
    # Admission comes before the query is read, so an over-long query with no proof is 401.
    unproved = drawing.get(drawing_url, params={"dimension": "d" * 201})
    assert (unproved.status_code, unproved.json()["code"]) == (401, "unauthenticated")
    body = {
        "kind": "table",
        "source": {"dataset": rig.dataset, "version": version},
        "title": "Annual totals",
    }
    for selection in (
        {"intent": {}, "limit": 1},
        {"intent": {"type": "stat_card"}},
        {"intent": {"title": "conflict"}},
    ):
        refused = client.post(_PATH, json={**body, "select": selection}, headers=headers)
        assert refused.status_code == 400
    assert _sql("SELECT count(*) FROM datasets.daily_count WHERE class = 'component'") == [(0,)]
    response = client.post(_PATH, json={**body, "select": {"intent": {}}}, headers=headers)
    assert response.status_code == 201, response.text
    path = response.headers["location"]
    card = client.get(path).json()
    assert not schema_errors("Component", card)
    assert "chart" not in card["payload"]
    drawing = _drawing_client(presentation, rig)
    drawn = drawing.get(DRAWING_PATH.format(component_id=card["id"]), headers=_FIRST_PARTY)
    assert drawn.status_code == 200, drawn.text
    chart = drawn.json()["payload"]["chart"]
    assert chart["stored_intent"]["frame_ref"] == {
        "spec_id": rig.dataset,
        "content_version": version,
    }
    assert chart["stored_intent"]["title"] == "Annual totals"
    assert chart["resolved_payload"]["component_id"] == card["id"]
    assert chart["resolved_payload"]["revision"] == 1
    assert card["payload"]["rows"]
    assert client.get(path + "?format=csv").status_code == 200
    updated = _patch(client, path, {"title": None}, headers, etag=response.headers["etag"])
    assert updated.status_code == 200, updated.text
    assert "chart" not in client.get(path).json()["payload"]
    redrawn = drawing.get(DRAWING_PATH.format(component_id=card["id"]), headers=_FIRST_PARTY)
    next_chart = redrawn.json()["payload"]["chart"]
    assert next_chart["resolved_payload"]["revision"] == 2
    assert "title" not in next_chart["stored_intent"]
    saved_url = DRAWING_PATH.format(component_id=card["id"]) + "?revision=1"
    assert "payload" not in client.get(path + "?revision=1").json()
    assert client.get(path + "?revision=1&view=presentation").status_code == 400
    saved = drawing.get(saved_url, headers=_FIRST_PARTY)
    assert saved.status_code == 200 and saved.json()["payload"]["chart"] == chart, saved.text
    assert saved.headers["cache-control"] == "no-store" and "etag" not in saved.headers
    hidden = _patch(client, path, {"published": False}, headers, etag=updated.headers["etag"])
    assert hidden.status_code == 200
    assert drawing.get(saved_url, headers=_FIRST_PARTY).status_code == 404
    owned = drawing.get(saved_url, headers=_FIRST_PARTY | headers)
    assert owned.json()["payload"]["chart"] == chart


def test_publishing_a_private_drawing_starts_public_history_at_publication(
    store, presentation, tmp_path, monkeypatch
):
    from tests.apis.datasets import test_component_retention_live as dataset
    from tests.apis.presentation.components import test_component_pass_live as publications

    dataset.copies.__wrapped__(store, tmp_path)
    owner = install_signer(tmp_path, monkeypatch)()
    client, rig = _writer_client(store, presentation, tmp_path)
    copies, jobs = rig.runtime.build_services.copies, rig.runtime.job_store
    version = publications._A
    publications._publish(store, copies, jobs, version)
    source = {"kind": "table", "source": {"dataset": dataset._DATASET}, "published": False}
    private = client.post(_PATH, json=source, headers=owner)
    assert private.status_code == 201, private.text
    path = private.headers["location"]
    assert client.get(path, headers=owner).json()["history"][0]["revision"] == 1
    assert client.get(path).status_code == 404
    public = _patch(client, path, {"published": True}, owner, etag=private.headers["etag"])
    assert public.status_code == 200, public.text
    body = client.get(path).json()
    assert [entry["revision"] for entry in body["revisions"]] == [2]
    published = body["revisions"][0]["created_at"]
    assert body["history"] == [{"revision": 2, "version": version, "since": published}]
    assert body["drawn_on"]["since"] == published
    assert client.get(path + "?revision=1").status_code == 404
    assert client.get(path + "?revision=1", headers=owner).status_code == 200

    next_version = publications._B
    next_build = publications._publish(store, copies, jobs, next_version, step=1)
    publications._run(presentation, store, copies, jobs, next_build)
    switched = client.get(path).json()
    assert switched["drawn_on"]["version"] == next_version
    assert [(item["version"], item["revision"]) for item in switched["history"]] == [
        (next_version, 2),
        (version, 2),
    ]
    assert switched["history"][1]["since"] == published

    with store.transaction() as tx:
        insert_withdrawal(tx, version_id=version, withdrawn_by="operator", reason="takedown")
    withdrawn = client.get(path).json()
    assert withdrawn["history"] == [
        switched["history"][0],
        switched["history"][1] | {"withdrawn": True},
    ]
    assert "withdrawn" not in withdrawn["history"][0]


def test_a_valid_citation_is_permanent_and_the_signed_in_accounts_51st_is_refused(
    store, presentation, tmp_path, monkeypatch
):
    headers = install_signer(tmp_path, monkeypatch)()
    client, rig = _writer_client(store, presentation, tmp_path)
    cv = rig.post().json()["id"]
    body = {"kind": "citation", "source": {"dataset": rig.dataset, "version": cv}}
    for i in range(50):
        created = client.post(_PATH, json={**body, "title": f"Citation {i}"}, headers=headers)
        assert created.status_code == 201, created.text
        assert created.json()["kind"] == "citation"
    cited = client.get(created.headers["location"]).json()
    assert cited["cite_as"].endswith(f"/v/{cv}")
    url = cited["links"]["version"]
    facts = rig.client.get(url)
    assert facts.status_code == 200 and facts.json()["retention"] == "permanent"
    refused = client.post(_PATH, json={**body, "title": "Citation 51"}, headers=headers)
    assert (refused.status_code, refused.json()["code"]) == (429, "allowance_exhausted")
    assert refused.json()["params"] == {"allowance": "cite"}
    assert refused.headers["x-ratelimit-limit"] == "50"
    assert refused.headers["x-ratelimit-remaining"] == "0"
    assert _sql("SELECT count FROM datasets.daily_count WHERE class = 'cite'") == [(50,)]
    assert _sql("SELECT count FROM datasets.daily_count WHERE class = 'component'") == [(50,)]
    path, etag = created.headers["location"], created.headers["etag"]
    assert client.delete(path, headers={**headers, "If-Match": etag}).status_code == 200
    assert rig.client.get(url).json()["retention"] == "permanent"


def test_website_citations_are_owned_by_the_website_and_have_no_daily_count(
    store, presentation, tmp_path, monkeypatch
):
    mint = install_signer(tmp_path, monkeypatch)
    website = mint(tier="first-party", sub="website", scope="components")
    client, rig = _writer_client(store, presentation, tmp_path)
    cv = rig.post().json()["id"]
    body = {"kind": "citation", "source": {"dataset": rig.dataset, "version": cv}}
    for i in range(51):
        created = client.post(
            _PATH, json={**body, "title": f"Website citation {i}"}, headers=website
        )
        assert created.status_code == 201, created.text
    assert _sql("SELECT count FROM datasets.daily_count WHERE class IN ('cite', 'component')") == []
    with presentation.transaction() as tx:
        records = tx.fetch_all("SELECT DISTINCT owner_kind, owner FROM presentation.v2_component")
    assert records == [{"owner_kind": "first_party", "owner": "website"}]
    path, etag = created.headers["location"], created.headers["etag"]
    assert _patch(client, path, {"title": "ordinary user"}, mint(), etag=etag).status_code == 404
    revised = _patch(client, path, {"title": "updated"}, website, etag=etag)
    assert (revised.status_code, revised.json()["code"]) == (400, "request_invalid")
    assert client.delete(path, headers={**website, "If-Match": etag}).status_code == 200


def test_a_citation_needs_a_fixed_source_and_a_signed_in_or_first_party_owner(
    store, presentation, tmp_path, monkeypatch
):
    mint = install_signer(tmp_path, monkeypatch)
    owner = mint()
    guest = mint(tier="guest", sub="guest_" + "a" * 26, scope="components", adr=ADDRESS)
    tokenless = {"x-dfo-caller-principal": "caller-secret", "x-dfo-caller": ADDRESS}
    client, rig = _writer_client(store, presentation, tmp_path)
    cv = rig.post().json()["id"]
    source = {"dataset": rig.dataset, "version": cv}
    body = {"kind": "citation", "source": source}
    for request, headers, status, code in (
        ({**body, "source": {"dataset": rig.dataset}}, owner, 400, "request_invalid"),
        ({**body, "published": True}, owner, 400, "request_invalid"),
        ({"kind": "source", "source": source, "cite": True}, owner, 400, "request_invalid"),
        (body, guest, 401, "unauthenticated"),
        (body, tokenless, 401, "unauthenticated"),
    ):
        failed = client.post(_PATH, json=request, headers=headers)
        assert (failed.status_code, failed.json()["code"]) == (status, code), request
        if status == 401:
            assert failed.headers["www-authenticate"] == (
                'Bearer realm="dfo", error="insufficient_scope", scope="components"'
            )
    assert _sql("SELECT count FROM datasets.daily_count WHERE class IN ('cite', 'component')") == []
    plain = client.post(_PATH, json={"kind": "source", "source": source}, headers=owner)
    assert plain.status_code == 201, plain.text
    read = client.get(plain.headers["location"]).json()
    assert "version" not in read["links"] and read["cite_as"].endswith(f"/v/{cv}")
    assert (
        read["citation"]
        == rig.client.get(f"/v2/datasets/{rig.dataset}/versions/{cv}").json()["citation"]
    )
    assert not schema_errors("Component", read)
    cited = _patch(
        client, plain.headers["location"], {"cite": True}, owner, etag=plain.headers["etag"]
    )
    assert (cited.status_code, cited.json()["code"]) == (400, "request_invalid")
    citation = client.post(_PATH, json=body, headers=owner)
    assert citation.status_code == 201, citation.text
    cited = client.get(citation.headers["location"]).json()
    assert cited["links"]["version"].endswith(f"/versions/{cv}")
    assert _sql("SELECT count FROM datasets.daily_count WHERE class = 'cite'") == [(1,)]
    path, etag = citation.headers["location"], citation.headers["etag"]
    for patch in ({"title": "Retitle"}, {"published": False}):
        refused = _patch(client, path, patch, owner, etag=etag)
        assert (refused.status_code, refused.json()["code"]) == (400, "request_invalid")
    assert client.get(path).json()["revision"] == 1


_LATEST = {"anchor": "latest", "offset": 0}
_MEMBERS = {"line": "line_chart", "bar": "bar_chart", "table": "table", "key_number": "stat_card"}


def _publish_countries(store, rig, base, version, countries, *, warnings=None, periods=("2024",)):
    """Make `version` the dataset's latest: the facts of version `base`, with `warnings` when
    given, over one value for each of `countries` in each of `periods`."""
    from tests.apis.presentation.components.test_chart import source

    stream, _ = source(
        *(
            (country, period, place)
            for place, country in enumerate(countries, 1)
            for period in periods
        )
    )
    data, objects = stream.getvalue(), rig.runtime.build_services.objects
    name = f"{version}/job_1.1/frame.parquet"
    with objects.create(name, grant=grant_for(objects, name), content_type="") as sink:
        sink.write(data)
    file = RecordedFile(name, len(data), hashlib.sha256(data).hexdigest())
    with store.transaction() as tx:
        original = get_version(tx, base)
        copied = replace(
            original,
            version_id=version,
            facts={**original.facts, **({} if warnings is None else {"warnings": warnings})},
            files={"parquet": file},
            kept_at=None,
            resolved_periods=None,
        )
        insert_version(tx, copied)
        tx.execute(
            "UPDATE datasets.v2_dataset SET latest_version = %s WHERE dataset_id = %s",
            (version, rig.dataset),
        )
    return chart._read_frame(stream, version=copied, datasets=store, enrichment=None)


def _drawn_card(store, presentation, tmp_path, monkeypatch, kind, intent, *, countries=None):
    """A native component of `kind`, and a v1 card of the same intent and drawing on the same
    Parquet, whose units v1 names without their prices, in a live share (`livePage`) and a snapshot (`snapPage`), with the mapper's check
    over that Parquet. The Parquet has `countries` when given (`_publish_countries`). V1 renders
    on the frames put in `frames`."""
    from dfo_apis.presentation.components.mapped_card import LiveCardCheck, _Live
    from dfo_data_tools.materialise.reads.enrichment import NamesByServer
    from tests.apis.datasets import test_component_retention_live as dataset
    from tests.apis.presentation.store import test_v2_component_map as legacy

    headers = install_signer(tmp_path, monkeypatch)()
    client, rig = _writer_client(store, presentation, tmp_path)
    version = version_fixtures._built(rig)["id"]
    frames = FakeFrameStore()
    if countries is not None:
        base, version = version, "cv_" + "5" * 32
        frames.put(resolved_frame=_publish_countries(store, rig, base, version, countries))
    body = {
        "kind": kind,
        "source": {"dataset": rig.dataset, "version": version},
        "title": "Saved card",
        "select": {"intent": intent},
    }
    native = client.post(_PATH, json=body, headers=headers)
    assert native.status_code == 201, native.text
    website = _drawing_client(presentation, rig)

    def read(component_id, query=""):
        path = DRAWING_PATH.format(component_id=component_id) + query
        return website.get(path, headers=_FIRST_PARTY)

    def drawing(component_id):
        answer = read(component_id)
        assert answer.status_code == 200, answer.text
        return answer.json()

    shown = drawing(native.json()["id"])["payload"]["chart"]["resolved_payload"]
    with monkeypatch.context() as patch:
        patch.setattr(component_render, "version_units", lambda _version: None)
        patch.setattr(component_render, "priced_unit", lambda *_, **__: None)
        payload = drawing(native.json()["id"])["payload"]["chart"]["resolved_payload"]
    frame = {"version": version, "dataset": rig.dataset}
    saved = {"type": _MEMBERS[kind], "title": "Saved card", **intent}
    legacy._card_revision(presentation, 1, **frame, intent=saved)
    legacy._share(presentation, "livePage", mode="live", **frame)
    legacy._share(presentation, "snapPage", **frame)

    # The website's read of this rig has no label reader, so its drawings show bare ids.
    unnamed = SimpleNamespace(lookup=lambda refs, **_: {}, unread=list)

    class RigCheck(LiveCardCheck):
        def _open(self):
            keeping = SimpleNamespace(objects=rig.runtime.build_services.reads)
            live = SimpleNamespace(keeping=keeping, frame_store=frames)
            return _Live(live, NamesByServer(unnamed), None)

    copies = dataset.copies.__wrapped__(store, tmp_path)

    def mapped(payload, **options):
        """Map the card with `payload` as v1's stored drawing."""
        with presentation.transaction() as tx:
            tx.execute(
                "UPDATE presentation.component_revision "
                "SET resolved_payload = %s, catalog_version = %s",
                (payload, payload["catalog_version"]),
            )
        return legacy._map(presentation, store, copies, check=RigCheck(store), **options)

    def component(old_id):
        return legacy.mapping.mapped_component_id(presentation, old_id)

    return SimpleNamespace(
        client=client,
        rig=rig,
        version=version,
        native=client.get(native.headers["location"]).json(),
        read=read,
        drawing=drawing,
        payload=payload,
        shown=shown,
        copies=copies,
        mapped=mapped,
        component=component,
        card=legacy._CARD,
        frames=frames,
    )


@pytest.mark.parametrize(
    ("kind", "intent"),
    [
        ("line", {"scale": "linear"}),
        ("bar", {"window": {"start": _LATEST, "end": _LATEST}}),
        ("table", {"order": {"by": "value", "direction": "descending"}}),
        ("key_number", {}),
    ],
)
def test_a_mapped_card_reads_with_the_selection_and_drawing_of_a_native_one(
    store, presentation, tmp_path, monkeypatch, kind, intent
):
    from tests.apis.presentation.components.test_component_pass_live import PASS_LABELS

    def priced(currency):
        amount = SeriesAmount(currency, "current")
        known = NativePrices(prices=frozenset({"current"}), amounts=frozenset({amount}))
        monkeypatch.setattr(base_build, "native_prices", lambda *_, **__: known)
        # A version stored before keeps what its own build stored.
        with store.transaction() as tx:
            tx.execute(
                "UPDATE datasets.v2_version SET facts = jsonb_set(facts, '{build,amounts}', %s)",
                (stored_amounts(known).document,),
            )

    priced("USD")
    case = _drawn_card(store, presentation, tmp_path, monkeypatch, kind, intent)
    client, payload, drawn = case.client, case.payload, case.payload["component"]
    shown = case.shown["component"]
    unit_at = {"table": ("rows", 0), "key_number": ()}.get(kind, ("series", 0))
    v1_unit, v2_unit = (
        functools.reduce(operator.getitem, unit_at, each)["unit"] for each in (drawn, shown)
    )
    assert v1_unit == "USD"
    assert v2_unit in ("Current US dollars", {"currency": "USD", "prices": "current"})
    changed = {**drawn, "title": {**drawn["title"], "text": "Another title"}}
    refused = case.mapped({**payload, "component": changed})
    assert [outcome.code for outcome in refused.outcomes] == ["labels_differ"] * 3
    with monkeypatch.context() as patch:
        # The rows with their label columns pass the bound of the read.
        patch.setattr(selection_bounds, "ROW_ENVELOPE_BYTES", 10)
        bounded = case.mapped(payload)
    named = [outcome.detail for outcome in (*refused.outcomes, *bounded.outcomes)]
    assert all("component digest" in detail for detail in named)
    assert not any("cmp_" in detail for detail in named)
    assert [(o.code, "limit_exceeded" in o.detail) for o in bounded.outcomes] == [
        ("drawing_refused", True)
    ] * 3
    # V1 named no source, which `/v2` may, so the card maps and the difference is counted.
    unsourced = {**payload, "provenance": {**payload["provenance"], "sources": []}}
    assert payload["provenance"]["sources"]
    planned = case.mapped(unsourced, dry_run=True)
    assert [(o.result, o.stated) for o in planned.outcomes] == [("mapped", ("sources_differ",))] * 3
    # A read would name the unit as one of another currency.
    priced("international")
    other = case.mapped(payload)
    assert [outcome.code for outcome in other.outcomes] == ["units_differ"] * 3
    priced("USD")
    result = case.mapped(payload)
    assert [(o.result, o.code, o.stated) for o in result.outcomes] == [("mapped", None, ())] * 3

    card, slot, live, snapshot = map(
        case.component, (case.card, "livePage:1", "livePage", "snapPage")
    )
    rows = case.native["payload"]["rows"]
    for component_id in (card, slot):
        for read in (client.get(f"{_PATH}/{component_id}").json(), case.drawing(component_id)):
            assert read["select"] == case.native["select"] == {"intent": intent}
            assert read["payload"]["rows"] == rows != []
        chart = case.drawing(component_id)["payload"]["chart"]
        assert chart["resolved_payload"]["component"] == shown
    revision = client.get(f"{_PATH}/{card}?revision=1").json()
    assert revision["select"] == {"intent": intent}
    for page in (live, snapshot):
        (item,) = client.get(f"{_PATH}/{page}?expand=items").json()["items"]
        assert item["select"] == {"intent": intent}
        assert item["payload"]["rows"] == rows

    # A live refresh draws the slot from its intent too: the pass has no saved-card reader here.
    with store.transaction() as tx:
        target = get_version(tx, case.version)
    assert component_pass._check_draw(
        {"id": slot, "kind": kind, "editing_state": _current_state(presentation, slot)},
        target,
        component_pass.PassDeps(
            presentation,
            store,
            case.copies,
            case.rig.runtime.build_services.reads,
            definition=PASS_LABELS,
        ),
    )


def test_a_component_states_the_warnings_of_the_version_it_draws(
    store, presentation, tmp_path, monkeypatch
):
    """On both routes, on a live component before and after its version changes, and on an item
    of a page. A warning about how DFO prepared the version is on the version alone. With the open
    pin budget spent a guest's component is made and says `not_kept`, and its live one is kept from
    the first switch the budget pays for."""
    from tests.apis.presentation.components.test_component_pass_live import PASS_LABELS

    mint = install_signer(tmp_path, monkeypatch)
    guest = mint(tier="guest", sub=GUEST, scope="components", adr=ADDRESS)
    client, rig = _writer_client(store, presentation, tmp_path, open_pins=0)
    website = _drawing_client(presentation, rig)
    base = version_fixtures._built(rig)["id"]
    first, second = "cv_" + "6" * 32, "cv_" + "7" * 32
    kenya = {"id": "country/KEN", "label": "Kenya"}
    overlap = {
        "code": "places_or_donors_overlap",
        "severity": "warn",
        "detail": "A figure here adds up Kenya twice.",
        "params": {"members": [kenya], "shared": kenya},
    }
    summed, stale, unlisted = (
        {"code": code, "severity": "warn", "detail": code}
        for code in ("reporters_summed", "origin_catalogue_stale", "members_left_out_later")
    )

    def publish(version, warnings):
        _publish_countries(store, rig, base, version, ["country/KEN"], warnings=warnings)

    def warnings(component_id):
        drawn = website.get(DRAWING_PATH.format(component_id=component_id), headers=_FIRST_PARTY)
        public = client.get(f"{_PATH}/{component_id}")
        assert drawn.status_code == public.status_code == 200, (drawn.text, public.text)
        assert drawn.json().get("warnings") == public.json().get("warnings")
        return public.json().get("warnings")

    # As a version kept from a v1 record has it.
    projected = {"code": "deflator_projected", "severity": "info", "detail": "A projected rate."}
    publish(first, [stale, overlap, unlisted, projected])
    projected = projected | {"severity": "warn"}
    card = {"kind": "table", "source": {"dataset": rig.dataset}}
    live = client.post(_PATH, json=card, headers=guest).json()["id"]
    *of_version, not_kept = warnings(live)
    assert (of_version, not_kept["code"]) == ([overlap, unlisted, projected], "not_kept")
    expires = _sql("SELECT expires_at FROM datasets.v2_version WHERE id = %s", first)[0][0]
    assert not_kept["params"]["version"] == first
    assert datetime.fromisoformat(not_kept["params"]["expires_at"]) == expires.replace(
        microsecond=0
    )
    until = expires.astimezone(UTC)
    assert f"until {until.day} {until:%B %Y}." in not_kept["detail"]
    note = client.post(_PATH, json={"kind": "note", "text": "Aid"}, headers=guest).json()["id"]
    notes = client.post(_PATH, json={"kind": "page", "items": [note]}, headers=guest).json()["id"]
    assert (warnings(note), warnings(notes)) == (None, None)
    fixed = {**card, "source": {"dataset": rig.dataset, "version": first}}
    kept = client.post(_PATH, json=fixed, headers=mint()).json()["id"]
    page = client.post(_PATH, json={"kind": "page", "items": [kept]}, headers=mint()).json()["id"]

    assert warnings(kept) == [overlap, unlisted, projected]
    (item,) = client.get(f"{_PATH}/{page}?expand=items").json()["items"]
    assert item["warnings"] == [overlap, unlisted, projected]

    publish(second, [summed])
    services = rig.runtime.build_services
    deps = component_pass.PassDeps(
        presentation,
        store,
        services.copies,
        services.reads,
        definition=PASS_LABELS,
        allowances=rig.runtime.pin_allowances(),
    )
    switched = component_pass.switch_component(
        deps=deps, component_id=live, dataset_id=rig.dataset, target=second
    )
    assert switched == "switched"
    assert [one["code"] for one in warnings(live)] == ["reporters_summed", "not_kept"]
    assert warnings(kept) == [overlap, unlisted, projected]

    third = "cv_" + "8" * 32
    publish(third, [summed])
    settings = rig.runtime.settings.model_copy(update={"pin_open_daily_max": 1})
    paid = replace(deps, allowances=replace(rig.runtime, settings=settings).pin_allowances())
    assert (
        component_pass.switch_component(
            deps=paid, component_id=live, dataset_id=rig.dataset, target=third
        )
        == "switched"
    )
    assert [one["code"] for one in warnings(live)] == ["reporters_summed"]
    assert _component_holds(third) == {live}

    # The budget of one is spent, and a switch of a drawing that holds its version spends none.
    fourth = "cv_" + "9" * 32
    publish(fourth, [summed])
    component_pass.switch_component(
        deps=paid, component_id=live, dataset_id=rig.dataset, target=fourth
    )
    assert (_component_holds(third), _component_holds(fourth)) == (set(), {live})


@pytest.mark.parametrize("gone", ["expired", "withdrawn", "lost"])
def test_a_mapped_live_card_follows_v1_when_a_country_leaves(
    store, presentation, tmp_path, monkeypatch, caplog, gone
):
    """The card listed both countries of its version. On a version without Kenya it draws what
    that version has, for the refresh, the reads and the map's comparison with v1. Once the
    version the card was made on cannot be read, a further version falls back, and the card draws
    the listed country that is left on the version it stands on."""
    from tests.apis.presentation.components.test_component_pass_live import PASS_LABELS
    from tests.apis.presentation.store import test_v2_component_map as legacy

    eth, ken, uga, tza = (f"country/{code}" for code in ("ETH", "KEN", "UGA", "TZA"))
    intent = {"select": {"recipient": [eth, ken]}}
    case = _drawn_card(
        store, presentation, tmp_path, monkeypatch, "bar", intent, countries=[eth, ken]
    )
    assert case.mapped(case.payload).deferred == 0
    card, slot = map(case.component, (case.card, "livePage:1"))
    # The card itself keeps the version, so a live slot can read it after it has moved on.
    kept, holds = _retention_of(case.version)
    assert kept[0][0]["kept_at"] and card in {hold["holder_id"] for (hold,) in holds}

    services = case.rig.runtime.build_services

    def refresh(target, reads=services.reads):
        deps = component_pass.PassDeps(
            presentation, store, services.copies, reads, definition=PASS_LABELS
        )
        return component_pass.switch_component(
            deps=deps, component_id=slot, dataset_id=case.rig.dataset, target=target
        )

    second, third = "cv_" + "6" * 32, "cv_" + "7" * 32
    case.frames.put(
        resolved_frame=_publish_countries(store, case.rig, case.version, second, [eth, uga])
    )
    assert refresh(second) == "switched"
    shown = case.drawing(slot)
    assert shown["drawn_on"]["version"] == second
    assert shown["select"] == {"intent": intent}
    assert {row["recipient"] for row in shown["payload"]["rows"]} == {eth, uga}
    warnings = shown["payload"]["chart"]["resolved_payload"]["provenance"]["warnings"]
    assert [(one["kind"], ken in one["detail"]) for one in warnings] == [("coverage_gap", True)]
    public = case.client.get(f"{_PATH}/{slot}").json()
    assert public["payload"]["rows"] == shown["payload"]["rows"]
    # A share of the card on that version draws as v1 renders it there.
    where = {"version": second, "dataset": case.rig.dataset}
    legacy._share(presentation, "nextPage", **where)
    (outcome,) = case.mapped(case.payload).outcomes
    assert (outcome.old_id, outcome.result, outcome.stated) == ("nextPage", "mapped", ())

    _publish_countries(store, case.rig, case.version, third, [uga, tza])
    original = f"{case.version}/job_1.1/frame.parquet"

    class Busy:
        """The bucket, whose connection drops on the card's own version."""

        def __init__(self, objects):
            self.objects = objects

        def open_reader(self, name, *, size=None):
            if name == original:
                raise ConnectionError("reset")
            return self.objects.open_reader(name, size=size)

    with pytest.raises(OriginalBusy):
        refresh(third, {tier: Busy(objects) for tier, objects in services.reads.items()})
    held = case.client.get(f"{_PATH}/{slot}").json()["drawn_on"]
    assert (held["version"], held.get("fallback")) == (second, None)
    files = case.rig.runtime.files
    with monkeypatch.context() as patch:
        opened = type(files).open
        patch.setattr(
            type(files),
            "open",
            lambda self, tier, name, size=None: (
                Busy(services.reads[tier]).open_reader(name)
                if name == original
                else opened(self, tier, name, size)
            ),
        )
        busy = case.read(slot)
    assert (busy.status_code, busy.json()["code"]) == (503, "service_unavailable")

    if gone == "expired":
        legacy._expire(store, case.version)
    elif gone == "withdrawn":
        with store.transaction() as tx:
            insert_withdrawal(
                tx, version_id=case.version, withdrawn_by="operator", reason="takedown"
            )
    else:
        for objects in services.reads.values():
            objects.delete(original)
    caplog.clear()
    assert refresh(third) == "fallback"
    (line,) = [one for one in caplog.messages if "unread" in one]
    assert case.version in line and key_digest("component", slot) in line and slot not in line
    left = case.drawing(slot)
    assert left["drawn_on"]["version"] == second
    assert left["drawn_on"]["fallback"] == {"wanted": third, "reason": "value_unmatched"}
    assert {row["recipient"] for row in left["payload"]["rows"]} == {eth}
    warnings = left["payload"]["chart"]["resolved_payload"]["provenance"]["warnings"]
    assert [(one["kind"], ken in one["detail"]) for one in warnings] == [("coverage_gap", True)]
    legacy._share(presentation, "lastPage", **where)
    (outcome,) = [one for one in case.mapped(case.payload).outcomes if one.old_id == "lastPage"]
    assert (outcome.result, outcome.code) == ("deferred", "drawing_refused")
    assert case.version in outcome.detail


def test_a_takedown_closes_each_drawing_of_a_mapped_card_on_the_version_and_no_other(
    store, presentation, tmp_path, monkeypatch
):
    """The live slot has moved to a clean version, drawn from its intent. Taking the first
    version down leaves it up and closes the card and the slot's own first revision."""
    from dfo_apis.datasets.serving.builds.takedown import take_down
    from dfo_apis.presentation.components.withdraw import withdraw_drawn_on
    from tests.apis.presentation.components.test_component_pass_live import PASS_LABELS

    case = _drawn_card(store, presentation, tmp_path, monkeypatch, "table", {})
    assert case.mapped(case.payload).deferred == 0
    card, slot, snapshot = map(case.component, (case.card, "livePage:1", "snapPage"))

    objects, clean = case.rig.runtime.build_services.objects, "cv_" + "5" * 32
    with store.transaction() as tx:
        first = get_version(tx, case.version)
        files = {}
        for name, recorded in first.files.items():
            files[name] = replace(recorded, object_name=f"{clean}/job_1.1/{name}")
            data = objects.read(recorded.object_name)
            with objects.create(
                files[name].object_name,
                grant=grant_for(objects, files[name].object_name),
                content_type="",
            ) as sink:
                sink.write(data)
        insert_version(tx, replace(first, version_id=clean, files=files, kept_at=None))
        tx.execute(
            "UPDATE datasets.v2_dataset SET latest_version = %s WHERE dataset_id = %s",
            (clean, case.rig.dataset),
        )
    services = case.rig.runtime.build_services
    switched = component_pass.switch_component(
        deps=component_pass.PassDeps(
            presentation, store, services.copies, services.reads, definition=PASS_LABELS
        ),
        component_id=slot,
        dataset_id=case.rig.dataset,
        target=clean,
    )
    assert switched == "switched"
    assert case.read(slot, "?revision=1").status_code == 200

    outcome = take_down(
        store,
        {Tier.working: objects, Tier.pinned: services.copies.target},
        version_id=case.version,
        reason="wrong values",
        withdrawn_by="operator",
    )
    withdraw_drawn_on(
        presentation=presentation,
        datasets=store,
        versions=outcome.withdrawn,
        cause=f"takedown:{case.version}",
        by="operator",
    )

    shown = case.drawing(slot)
    assert shown["drawn_on"]["version"] == clean
    assert shown["select"] == {"intent": {}}
    assert shown["payload"]["rows"] == case.native["payload"]["rows"]
    for closed in (case.read(card), case.read(slot, "?revision=1")):
        assert closed.status_code == 410, closed.text
    page = case.client.get(f"{_PATH}/{snapshot}?expand=items")
    assert (page.status_code, page.json()["items"]) == (200, [card])


@pytest.mark.usefixtures("saved_card_reader")
def test_a_v1_mapper_keeps_the_exact_saved_card_revision_and_frame_in_each_page(
    store, presentation, tmp_path, monkeypatch
):
    from dfo_apis.presentation.components.mapping import card_answers, mapped_component_id
    from dfo_apis.presentation.reads.withdrawn import refusing_withdrawn
    from dfo_apis.presentation.store.revisions import LivePresentationStore
    from dfo_apis.v2.component_render import LegacyFrames
    from dfo_data_tools.assembler.catalogue import BakedReleaseRegistry
    from dfo_data_tools.assembler.core.ports import FrameRef
    from dfo_data_tools.assembler.pipeline.write import write_revision
    from dfo_data_tools.assembler.testing.fakes import FakeFrameStore
    from tests.apis.datasets import test_component_retention_live as dataset_fixtures
    from tests.apis.presentation.store.test_v2_component_map import _map
    from tests.data_tools.assembler.pipeline import test_export_component as exports

    owner = install_signer(tmp_path, monkeypatch)()
    fixture_copies = dataset_fixtures.copies.__wrapped__(store, tmp_path)
    reads: list[FrameRef] = []

    class RecordingFrames(FakeFrameStore):
        def load(self, *, frame_ref: FrameRef):
            reads.append(frame_ref)
            return super().load(frame_ref=frame_ref)

    frames = RecordingFrames()
    revisions = LivePresentationStore(store=presentation, check=refusing_withdrawn(store))
    registry = BakedReleaseRegistry()
    first_ref = FrameRef(dataset_fixtures._DATASET, dataset_fixtures._DERIVED)
    second_ref = FrameRef(dataset_fixtures._DATASET, dataset_fixtures._OTHER)
    first = exports._create(
        member="bar_chart",
        frame_store=frames,
        revision_store=revisions,
        release_registry=registry,
        frame_ref=first_ref,
    )
    old_share = "OldPage1"
    with presentation.transaction() as tx:
        tx.execute(
            "INSERT INTO presentation.share (id, kind, mode, owner) VALUES (%s, 'card', 'snapshot', 'website-user')",
            (old_share,),
        )
        tx.execute(
            "INSERT INTO presentation.share_revision (share_id, revision) VALUES (%s, 1)",
            (old_share,),
        )
        tx.execute(
            "INSERT INTO presentation.share_slot (share_id, revision, slot, component_id, "
            "component_revision, frame_spec_id, frame_content_version) VALUES (%s, 1, 1, %s, 1, %s, %s)",
            (old_share, first.component_id, first_ref.spec_id, first_ref.content_version),
        )
    assert _map(presentation, store, fixture_copies).deferred == 0
    assert mapped_component_id(presentation, first.component_id) is not None
    assert card_answers(presentation, first.component_id, 1)
    assert not card_answers(presentation, first.component_id, 2)
    old_page = mapped_component_id(presentation, old_share)
    assert old_page is not None

    rig = _rig(store, tmp_path)
    legacy = LegacyFrames(frames, presentation)
    project = components.legacy_card_projection

    def without_presentation_borrow(*args):
        # A second transaction is allowed only after the presentation lookup has finished.
        with presentation.transaction():
            pass
        return project(*args)

    monkeypatch.setattr(components, "legacy_card_projection", without_presentation_borrow)
    client = _drawing_client(presentation, rig, legacy_frames=legacy)
    initial = client.get(f"{_PATH}/{old_page}?expand=items")
    assert initial.status_code == 200 and initial.json()["items"][0]["revision"] == 1, initial.text
    first_rows = initial.json()["items"][0]["payload"]["rows"]
    assert (
        first_rows
        and initial.json()["items"][0]["drawn_on"]["version"] == first_ref.content_version
    )

    frames.put(resolved_frame=exports._frame(second_ref))
    second_intent = {
        **exports._INTENTS["bar_chart"],
        "frame_ref": exports._frame_ref_body(second_ref),
    }
    second_intent.pop("type")
    second_intent.pop("frame_ref")
    second_intent["select"] = {**second_intent["select"], "recipient": ["country/KEN"]}
    revised = write_revision(
        intent=second_intent,
        component_id=first.component_id,
        frame_store=frames,
        revision_store=revisions,
        release_registry=registry,
    )
    assert revised.revision == 2
    assert client.get(f"{_PATH}/{first.component_id}", follow_redirects=False).status_code == 404
    assert not card_answers(presentation, first.component_id, 1)
    path = _legacy(first.component_id, 1)
    # The mapping is behind the card's last revision, and each exact one is read from v1.
    for written in (first, revised):
        behind = client.get(_legacy(first.component_id, written.revision), headers=_FIRST_PARTY)
        assert behind.status_code == 200, behind.text
        assert behind.json()["component_id"] == first.component_id
        assert behind.json()["revision"] == written.revision
        drawn = behind.json()["resolved_payload"]["component"]
        assert drawn == written.resolved_payload["component"]
    unnamed = client.get(_legacy(first.component_id), headers=_FIRST_PARTY)
    assert unnamed.status_code == 404
    first_id = initial.json()["items"][0]["id"]
    assert client.get(_legacy(first_id, 1), headers=_FIRST_PARTY).status_code == 404
    new_share = "NewPage2"
    with presentation.transaction() as tx:
        tx.execute(
            "INSERT INTO presentation.share (id, kind, mode, owner) VALUES (%s, 'card', 'snapshot', 'website-user')",
            (new_share,),
        )
        tx.execute(
            "INSERT INTO presentation.share_revision (share_id, revision) VALUES (%s, 1)",
            (new_share,),
        )
        tx.execute(
            "INSERT INTO presentation.share_slot (share_id, revision, slot, component_id, "
            "component_revision, frame_spec_id, frame_content_version) VALUES (%s, 1, 1, %s, 2, %s, %s)",
            (new_share, first.component_id, second_ref.spec_id, second_ref.content_version),
        )
    assert _map(presentation, store, fixture_copies).deferred == 0
    after = client.get(f"{_PATH}/{old_page}?expand=items")
    assert after.json()["items"][0]["payload"]["rows"] == first_rows
    mapped = mapped_component_id(presentation, new_share)
    assert mapped is not None
    newest = client.get(f"{_PATH}/{mapped}?expand=items")
    item = newest.json()["items"][0]
    assert (item["revision"], item["drawn_on"]["version"]) == (2, second_ref.content_version)
    assert item["payload"]["rows"] != first_rows

    # The old id answers its card's original drawing directly, with no redirect.
    saved_read = client.get(path, headers=_FIRST_PARTY, follow_redirects=False)
    assert saved_read.status_code == 200, saved_read.text
    assert saved_read.headers["cache-control"] == "no-store"
    assert "etag" not in saved_read.headers
    saved = saved_read.json()
    assert schema_errors("LegacyCardRead", saved) == []
    assert saved["component_id"] == first.component_id and saved["revision"] == 1
    assert set(saved["stored_intent"]) <= {"type", "title", "frame_ref"}
    assert saved["stored_intent"]["type"] == "bar_chart"
    assert saved["stored_intent"]["frame_ref"] == exports._frame_ref_body(first_ref)
    assert saved["resolved_payload"]["component"] == first.resolved_payload["component"]
    assert saved["fact_summary"] == first.fact_summary
    assert "execution_ref" not in saved["resolved_payload"]["provenance"]
    assert "composition_id" not in saved and "write_token" not in saved
    current = client.get(_legacy(item["id"]), headers=_FIRST_PARTY)
    assert current.status_code == 200, current.text
    assert current.json()["revision"] == 2
    assert current.json()["stored_intent"]["frame_ref"] == exports._frame_ref_body(first_ref)
    old_share_read = client.get(_legacy(old_share), headers=_FIRST_PARTY, follow_redirects=False)
    assert old_share_read.status_code == 404

    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.identity_quarantine (id_kind, subject_id, incoming_bytes) VALUES ('spec', %s, %s)",
            (first_ref.spec_id, b"collision"),
        )
    blocked = client.get(path, headers=_FIRST_PARTY)
    assert blocked.status_code == 404, blocked.text
    assert blocked.json()["code"] == "not_found"
    with store.transaction() as tx:
        tx.execute(
            "DELETE FROM datasets.identity_quarantine WHERE subject_id = %s", (first_ref.spec_id,)
        )

    assert reads[-1] == second_ref

    assert "ordinal" not in saved["resolved_payload"]
    with monkeypatch.context() as patch:
        for reader in ("components", "component_render"):
            patch.setattr(f"dfo_apis.v2.{reader}.holds_positions", lambda _version: True)
        ranked = client.get(path, headers=_FIRST_PARTY).json()
        shown = client.get(f"{_PATH}/{old_page}?expand=items").json()["items"][0]
    assert ranked["resolved_payload"] == {**saved["resolved_payload"], "ordinal": True}
    assert shown["payload"] == {"rows": first_rows, "ordinal": True}

    live_share = "LivePage"
    with presentation.transaction() as tx:
        tx.execute(
            "INSERT INTO presentation.share (id, kind, mode, owner) VALUES (%s, 'card', 'live', 'website-user')",
            (live_share,),
        )
        tx.execute(
            "INSERT INTO presentation.share_revision (share_id, revision) VALUES (%s, 1)",
            (live_share,),
        )
        tx.execute(
            "INSERT INTO presentation.share_slot (share_id, revision, slot, component_id, "
            "component_revision, frame_spec_id, frame_content_version) VALUES (%s, 1, 1, %s, 2, %s, %s)",
            (live_share, first.component_id, first_ref.spec_id, first_ref.content_version),
        )
    assert _map(presentation, store, fixture_copies).deferred == 0
    live_page = mapped_component_id(presentation, live_share)
    assert live_page is not None
    live_path = f"{_PATH}/{live_page}"
    live_before = client.get(live_path + "?expand=items").json()["items"][0]
    assert reads[-1] == first_ref
    slot_id = live_before["id"]
    page_body = {"kind": "page", "items": [slot_id]}
    drawing = {"revision": live_before["revision"], "saved": True}
    for body in (page_body, {**page_body, "items": [{"from": slot_id, **drawing}]}):
        rejected = client.post(_PATH, json=body, headers=owner)
        assert rejected.status_code == 404, rejected.text
        assert rejected.json()["pointer"] == "/items/0"

    other = client.post(_PATH, json={"kind": "page", "items": [first_id]}, headers=owner)
    assert other.status_code == 201, other.text
    rejected = _patch(
        client, other.headers["location"], {"items": [slot_id]}, owner, etag=other.headers["etag"]
    )
    assert rejected.status_code == 404, rejected.text
    assert rejected.json()["pointer"] == "/items/0"

    amended = _patch(
        client,
        live_path,
        {"items": [slot_id], "title": "Original mapped page"},
        owner,
        etag=client.get(live_path, headers=owner).headers["etag"],
    )
    assert amended.status_code == 200, amended.text
    hidden_page = _patch(
        client, live_path, {"published": False}, owner, etag=amended.headers["etag"]
    )
    assert hidden_page.status_code == 200, hidden_page.text
    alias = f"{_PATH}/{live_share}"
    assert client.get(alias, follow_redirects=False).status_code == 404
    redirected = client.get(alias, headers=owner, follow_redirects=False)
    assert (redirected.status_code, redirected.headers["location"]) == (308, live_path)
    assert (
        _patch(
            client, live_path, {"published": True}, owner, etag=hidden_page.headers["etag"]
        ).status_code
        == 200
    )
    legacy_path = _legacy(slot_id)
    matching = client.get(legacy_path, headers=_FIRST_PARTY)
    assert matching.status_code == 200 and matching.json()["revision"] == 2
    # v1 can revoke a pair whose v2 version stands, and the stored card is the v1 pair's.
    pair = (dataset_fixtures._DATASET, first_ref.content_version)
    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.version_record (subject_id, subject_kind, content_version, "
            "schema_version, immutable_body, recorded_at) VALUES (%s, 'spec', %s, 1, '{}', now())",
            pair,
        )
        tx.execute(
            "INSERT INTO datasets.version_revocation (subject_id, content_version, revoked_at) "
            "VALUES (%s, %s, now())",
            pair,
        )
    assert client.get(legacy_path, headers=_FIRST_PARTY).status_code == 404
    with store.transaction() as tx:
        for table in ("version_revocation", "version_record"):
            tx.execute(
                f"DELETE FROM datasets.{table} WHERE (subject_id, content_version) = (%s, %s)", pair
            )
    assert client.get(legacy_path, headers=_FIRST_PARTY).content == matching.content
    # A view other than the kind changes the card, as a new title does.
    for view, status in (("table", 404), ("bar", 200), ("line", 404), (None, 200)):
        etag = client.get(f"{_PATH}/{slot_id}", headers=owner).headers["etag"]
        viewed = _patch(client, f"{_PATH}/{slot_id}", {"view": view}, owner, etag=etag)
        assert viewed.status_code == 200, viewed.text
        assert client.get(legacy_path, headers=_FIRST_PARTY).status_code == status, view
    with presentation.transaction() as tx:
        tx.execute(
            "UPDATE presentation.v2_component SET drawn_on = %s, drawn_since = now(), "
            "state_seq = state_seq + 1 WHERE id = %s",
            (second_ref.content_version, live_before["id"]),
        )
    live_after = client.get(f"{_PATH}/{live_page}?expand=items")
    assert live_after.status_code == 200, live_after.text
    assert live_after.json()["items"][0]["drawn_on"]["version"] == second_ref.content_version
    assert reads[-1] == second_ref
    assert client.get(legacy_path, headers=_FIRST_PARTY).status_code == 404
    card_path = f"{_PATH}/{slot_id}"
    current_card = client.get(card_path, headers=owner)
    second_drawing = _patch(
        client, card_path, {"title": "Later drawing"}, owner, etag=current_card.headers["etag"]
    )
    assert second_drawing.status_code == 200, second_drawing.text
    next_edit = _patch(
        client, card_path, {"title": "Latest drawing"}, owner, etag=second_drawing.headers["etag"]
    )
    assert next_edit.status_code == 200, next_edit.text
    saved_revision = second_drawing.json()["revision"]
    drawing_path = DRAWING_PATH.format(component_id=slot_id)
    for url, headers in (
        (f"{card_path}?revision={saved_revision}&format=csv", {}),
        (f"{drawing_path}?revision={saved_revision}", _FIRST_PARTY),
        (f"{card_path}?revision={saved_revision}&format=png", {}),
    ):
        archived = client.get(url, headers=headers)
        assert archived.status_code == 200, archived.status_code
        assert reads[-1] == second_ref
    fixed = _fix(
        client,
        live_path,
        owner,
        etag=client.get(live_path, headers=owner).headers["etag"],
    )
    assert fixed.status_code == 200, fixed.text
    frozen = client.get(live_path + "?expand=items").json()["items"][0]
    assert frozen["drawn_on"]["version"] == second_ref.content_version
    assert frozen["payload"]["rows"] == live_after.json()["items"][0]["payload"]["rows"]
    assert reads[-1] == second_ref
    native = client.post(_PATH, json=page_body, headers=owner)
    assert native.status_code == 201, native.text
    csv = client.get(f"{_PATH}/{live_before['id']}?format=csv")
    assert csv.status_code == 200 and reads[-1] == second_ref, csv.text
    with presentation.transaction() as tx:
        tx.execute(
            "UPDATE presentation.v2_component SET published = false WHERE id = %s", (item["id"],)
        )
    # A non-public drawing is refused on the tokenless website path, owner or not.
    assert client.get(_legacy(item["id"]), headers=_FIRST_PARTY).status_code == 404
    assert client.get(_legacy(item["id"]), headers=_FIRST_PARTY | owner).status_code == 404


def test_mapped_canvas_keeps_each_occurrence_of_a_card_on_an_items_edit(
    store, presentation, tmp_path, monkeypatch
):
    from tests.apis.datasets import test_component_retention_live as dataset
    from tests.apis.presentation.store import test_v2_component_map as legacy

    copies = dataset.copies.__wrapped__(store, tmp_path)
    legacy._card_revision(presentation, 1, dataset._DERIVED)
    legacy._card_revision(presentation, 2, dataset._OTHER)
    legacy._share(presentation, "twoDraws", kind="canvas", owner="website-user")
    with presentation.transaction() as tx:
        tx.execute(
            "INSERT INTO presentation.share_slot "
            "(share_id, revision, slot, component_id, component_revision, frame_spec_id, frame_content_version) "
            "VALUES ('twoDraws', 1, 2, %s, 2, %s, %s)",
            (legacy._CARD, dataset._DATASET, dataset._OTHER),
        )
    assert legacy._map(presentation, store, copies).deferred == 0
    page = legacy.mapping.mapped_component_id(presentation, "twoDraws")
    card = legacy.mapping.mapped_component_id(presentation, legacy._CARD)
    assert page and card
    owner = install_signer(tmp_path, monkeypatch)()
    client, _ = _writer_client(store, presentation, tmp_path)
    path = f"{_PATH}/{page}"

    def drawings():
        with presentation.transaction() as tx:
            return [
                (row["item_revision"], row["frame_content_version"])
                for row in tx.fetch_all(
                    "SELECT item_revision, frame_content_version FROM presentation.v2_page_item "
                    "JOIN presentation.v2_component ON id = page_id AND current_revision = page_revision "
                    "WHERE page_id = %s ORDER BY position",
                    (page,),
                )
            ]

    expected = [(1, dataset._DERIVED), (2, dataset._OTHER)]
    assert drawings() == expected
    edit = {"title": "Two versions", "items": [card, card]}
    updated = _patch(
        client, path, edit, owner, etag=client.get(path, headers=owner).headers["etag"]
    )
    assert updated.status_code == 200, updated.text
    assert drawings() == expected
    for version in (dataset._DERIVED, dataset._OTHER):
        assert ("component", page) in dataset._holders(store, version)

    ambiguous = _patch(client, path, {"items": [card]}, owner, etag=updated.headers["etag"])
    assert ambiguous.status_code == 400
    assert ambiguous.json()["code"] == "request_invalid"
    assert drawings() == expected


def test_edit_of_mapped_snapshot_keeps_the_canonical_version(
    store, presentation, tmp_path, monkeypatch
):
    from dfo_apis.stores.database import pinned_map
    from tests.apis.datasets import test_component_retention_live as dataset
    from tests.apis.presentation.store import test_v2_component_map as legacy

    copies = dataset.copies.__wrapped__(store, tmp_path)
    old = "cv_" + "d" * 32
    with store.transaction() as tx:
        assert pinned_map.insert_pinned_mapping(
            tx,
            pinned_map.PinnedMapping(
                dataset._DATASET, old, dataset._DATASET, dataset._DERIVED, "rows_equal"
            ),
        )
    legacy._card_revision(presentation, 1, old)
    legacy._share(presentation, "oldOneAb", version=old, owner="website-user")
    assert legacy._map(presentation, store, copies).deferred == 0
    page = legacy.mapping.mapped_component_id(presentation, "oldOneAb")
    owner = install_signer(tmp_path, monkeypatch)()
    client, _ = _writer_client(store, presentation, tmp_path)
    path = f"{_PATH}/{page}"
    for write in (
        functools.partial(_patch, client, path, {"title": "Saved"}),
        functools.partial(_fix, client, path),
    ):
        updated = write(owner, etag=client.get(path, headers=owner).headers["etag"])
        assert updated.status_code == 200, updated.text
    with presentation.transaction() as tx:
        frames = tx.fetch_all(
            "SELECT frame_content_version FROM presentation.v2_page_item WHERE page_id = %s",
            (page,),
        )
    assert len(frames) == 3 and all(row["frame_content_version"] == old for row in frames)
    assert ("component", page) in dataset._holders(store, dataset._DERIVED)

    card = legacy.mapping.mapped_component_id(presentation, legacy._CARD)
    assert card is not None
    with presentation.transaction() as tx:
        tx.execute(
            "UPDATE presentation.v2_component SET owner_kind = 'user', owner = %s WHERE id = %s",
            ("website-user", card),
        )
    saved = client.post(
        _PATH,
        json={
            "kind": "page",
            "items": [{"from": card, "revision": 1, "saved": True}],
        },
        headers=owner,
    )
    assert saved.status_code == 201, saved.text
    saved_page = saved.json()["id"]
    with presentation.transaction() as tx:
        item = tx.fetch_one(
            "SELECT frame_content_version FROM presentation.v2_page_item WHERE page_id = %s",
            (saved_page,),
        )
    assert item == {"frame_content_version": old}
    assert ("component", saved_page) in dataset._holders(store, dataset._DERIVED)


@pytest.mark.usefixtures("saved_card_reader")
def test_fixing_a_mapped_live_slot_on_its_own_drawing_keeps_the_legacy_drawing(
    store, presentation, tmp_path, monkeypatch
):
    from tests.apis.datasets import test_component_retention_live as dataset
    from tests.apis.presentation.store import test_v2_component_map as legacy

    copies = dataset.copies.__wrapped__(store, tmp_path)
    legacy._card_revision(presentation, 1, dataset._DERIVED)
    legacy._share(presentation, "oldOneAb", mode="live", owner="website-user")
    assert legacy._map(presentation, store, copies).deferred == 0
    slot = legacy.mapping.mapped_component_id(presentation, "oldOneAb:1")
    owner = install_signer(tmp_path, monkeypatch)()
    client = ComponentClient(
        build_v2_app(
            [RouteGroup.COMPONENTS],
            datasets=_rig(store, tmp_path).runtime,
            component_store=presentation,
            legacy_frames=SavedFrames(),
        )
    )
    path = f"{_PATH}/{slot}"
    fixed = _patch(
        client,
        path,
        {"source": {"dataset": dataset._DATASET, "version": dataset._DERIVED}},
        owner,
        etag=client.get(path, headers=owner).headers["etag"],
    )
    assert fixed.status_code == 200, fixed.text
    with presentation.transaction() as tx:
        saved = tx.fetch_one(
            "SELECT editing_state FROM presentation.v2_component_revision "
            "WHERE component_id = %s ORDER BY revision DESC LIMIT 1",
            (slot,),
        )
    assert saved["editing_state"]["source"]["version"] == dataset._DERIVED
    assert saved["editing_state"]["legacy_component_id"] == legacy._CARD


@pytest.mark.parametrize("outcome", ["withdrawn", "expired", "rebuilt"])
def test_edit_of_frozen_page_preserves_unavailable_placeholder_and_surviving_frame(
    store, presentation, tmp_path, monkeypatch, outcome
):
    from dfo_apis.presentation.components.accounts import move_guest
    from dfo_apis.presentation.components.withdraw import withdraw_drawn_on
    from dfo_apis.stores.database import v2_versions
    from tests.apis.datasets import test_component_retention_live as dataset
    from tests.apis.presentation.components import test_component_pass_live as publications
    from tests.apis.v2.token_support import GUEST

    withdrawn = outcome == "withdrawn"
    dataset.copies.__wrapped__(store, tmp_path)
    mint = install_signer(tmp_path, monkeypatch)
    owner = (
        mint()
        if withdrawn
        else {
            **mint(tier="guest", sub=GUEST, scope="components", adr=ADDRESS),
            "x-dfo-caller-principal": "caller-secret",
        }
    )
    # A held version cannot expire, so the guest's pages are made with the open pin budget spent.
    client, rig = _writer_client(store, presentation, tmp_path, open_pins=2_000 if withdrawn else 0)
    copies = rig.runtime.build_services.copies
    assert copies is not None
    original, surviving = publications._A, publications._B
    publications._publish(store, copies, rig.runtime.job_store, original)
    publications._publish(store, copies, rig.runtime.job_store, surviving, groups=2, step=1)
    ids = []
    for version in (original, surviving):
        card = client.post(
            _PATH,
            json={"kind": "source", "source": {"dataset": dataset._DATASET, "version": version}},
            headers=owner,
        )
        assert card.status_code == 201, card.text
        ids.append(card.json()["id"])
    body = {"kind": "page", "items": ids}
    live = client.post(_PATH, json=body, headers=owner)
    page = client.post(
        _PATH,
        json={
            "kind": "page",
            "items": [{"from": card, "revision": 1, "saved": True} for card in ids],
        },
        headers=owner,
    )
    assert live.status_code == page.status_code == 201, (live.text, page.text)
    path, page_id = page.headers["location"], page.json()["id"]
    if outcome == "rebuilt":
        card_path = f"{_PATH}/{ids[0]}"
        revised = _patch(
            client,
            card_path,
            {"source": {"dataset": dataset._DATASET, "version": surviving}},
            owner,
            etag=client.get(card_path, headers=owner).headers["etag"],
        )
        assert revised.status_code == 200 and revised.json()["revision"] == 2, revised.text

    with store.transaction() as tx:
        if withdrawn:
            v2_versions.insert_withdrawal(
                tx, version_id=original, withdrawn_by="operator", reason="takedown"
            )
        else:
            tx.execute(
                "UPDATE datasets.v2_version SET expires_at = now() - interval '1 day' WHERE id = %s",
                (original,),
            )
    if outcome != "rebuilt":
        # A fix of a page whose cards already have a fixed version pins them as they are.
        live_path = live.headers["location"]
        pinned = _fix(
            client,
            live_path,
            owner,
            etag=client.get(live_path, headers=owner).headers["etag"],
        )
        assert pinned.status_code == 200, pinned.text
        assert pinned.json()["live"] is False
    if withdrawn:
        impact = withdraw_drawn_on(
            presentation=presentation,
            datasets=store,
            versions=(original,),
            cause=f"takedown:{original}",
            by="operator",
        )
        assert page_id in impact.pages and ids[0] in impact.components
        assert ("component", page_id) in dataset._holders(store, surviving)

    patches = [
        ({"title": "Updated"}, owner),
        ({}, owner),
        ({"require_snapshot": True}, owner),
    ]
    if withdrawn:
        patches.append(
            ({"listed": True}, mint(tier="first-party", sub="curator", scope="components listed"))
        )
    for revision, (patch, headers) in enumerate(patches, start=2):
        before = client.get(path, headers=owner)
        if patch.keys() <= {"require_snapshot"}:
            updated = _fix(client, path, headers, etag=before.headers["etag"], **patch)
        else:
            updated = _patch(client, path, patch, headers, etag=before.headers["etag"])
        assert updated.status_code == 200, updated.text
        assert updated.json()["revision"] == revision
        projection = client.get(path, params={"expand": "items"}, headers=owner)
        missing, intact = projection.json()["items"]
        assert missing == ids[0]
        assert intact["drawn_on"]["version"] == surviving
    assert ("component", page_id) not in dataset._holders(store, original)
    assert (("component", page_id) in dataset._holders(store, surviving)) == withdrawn
    with presentation.transaction() as tx:
        refs = tx.fetch_all(
            "SELECT page_revision, frame_content_version FROM presentation.v2_page_item "
            "WHERE page_id = %s ORDER BY page_revision, position",
            (page_id,),
        )
    assert [row["frame_content_version"] for row in refs] == [original, surviving] * (
        len(patches) + 1
    )

    if outcome == "rebuilt":
        # A rebuild with the same version id restores the saved drawing.
        with store.transaction() as tx:
            expired = v2_versions.get_version(tx, original)
            assert expired is not None
            now = v2_versions.database_now(tx)
            assert v2_versions.refresh_expired_version(
                tx, replace(expired, built_at=now, expires_at=now + timedelta(days=1))
            )
        assert (
            move_guest(
                presentation=presentation,
                datasets=store,
                copies=copies,
                guest=GUEST,
                user="website-user",
            ).moved
            == 4
        )
        assert dataset._holders(store, original) == {("component", page_id)}
        projection = client.get(path, params={"expand": "items"}, headers=mint())
        rebuilt = projection.json()["items"][0]
        assert (rebuilt["revision"], rebuilt["drawn_on"]["version"]) == (1, original)


_COPIED = ("GHA", "ETH", "UGA", "RWA", "MLI", "NER", "TZA", "ZMB", "MWI", "MOZ", "BEN")


def test_a_page_of_many_cards_runs_the_statements_of_a_page_of_few(
    store, presentation, tmp_path, monkeypatch, request
):
    """Cards of base datasets and of calculations, no two on one version, some fixed and some
    live."""
    from tests.apis.v2 import test_derived_build_live as derived

    owner = install_signer(tmp_path, monkeypatch)()
    client, rig = _writer_client(store, presentation, tmp_path)
    monkeypatch.setattr(
        derived.price_basis, "declared_amount", lambda _: SeriesAmount("USD", "current")
    )
    version_fixtures._enable_v2_identity(monkeypatch, request)
    rig.client = derived.TestClient(
        build_v2_app([RouteGroup.DATASETS, RouteGroup.JOBS], datasets=rig.runtime),
        follow_redirects=False,
    )

    def stored(dataset, version, *, of, inputs=None):
        """The rows of version `of` as the latest `version` of `dataset`, read from `inputs`."""
        objects, name = rig.runtime.build_services.objects, f"{version}/job_1.1/frame.parquet"
        with store.transaction() as tx:
            original = get_version(tx, of)
            file = original.files["parquet"]
            with (
                rig.runtime.files.open(Tier.working, file.object_name) as rows,
                objects.create(name, grant=grant_for(objects, name), content_type="") as sink,
            ):
                sink.write(rows.read())
            files = {"parquet": replace(file, object_name=name)}
            copied = replace(original, dataset_id=dataset, version_id=version, files=files)
            insert_version(tx, replace(copied, inputs=inputs or original.inputs))
            v2_versions.put_description(tx, version, v2_versions.get_descriptions(tx, [of])[of])
            tx.execute(
                "UPDATE datasets.v2_dataset SET latest_version = %s WHERE dataset_id = %s",
                (version, dataset),
            )
        return dataset, version

    base = derived._base(rig)
    sources = [(base, derived._build(rig, base).json()["id"])]
    for number, country in enumerate(_COPIED, 1):
        dataset, canonical = version_fixtures.prepare_definition(
            version_fixtures._V2_DEFINITION | {"roles": {"recipient": [f"country/{country}"]}},
            rules=version_fixtures.identity_runtime.enabled_rules(),
        )
        with store.transaction() as tx:
            store_v2_definition(tx, dataset_id=dataset, canonical=canonical, schema_version=1)
        sources.append(stored(dataset, f"cv_{number:032x}", of=sources[0][1]))
    ranked = []
    for number, (dataset, version) in enumerate(sources, 101):
        step = {"as": "top", "op": "rank", "input": "aid", "by": "value"}
        ranking = derived._derived(rig, {"inputs": {"aid": dataset}, "steps": [step]})
        if ranked:
            copy = f"cv_{number:032x}"
            ranked.append(stored(ranking, copy, of=ranked[0][1], inputs={"aid": version}))
        else:
            ranked.append((ranking, derived._build(rig, ranking).json()["id"]))
    sources = [each for pair in zip(sources, ranked, strict=True) for each in pair]

    items = [
        {
            "kind": "line" if place % 4 < 2 else "table",
            "source": {"dataset": dataset},
            "select": {"intent": {}} if place % 4 < 2 else {},
        }
        | ({"saved": True} if place % 3 == 0 else {})
        for place, (dataset, _) in enumerate(sources)
    ]
    pages = {}
    for count in (3, 24):
        made = client.post(_PATH, json={"kind": "page", "items": items[:count]}, headers=owner)
        assert made.status_code == 201, made.text
        pages[count] = made.json()["id"]
    named = SimpleNamespace(
        runtime=replace(rig.runtime, enrichment=rig.runtime.definition_deps().enrichment)
    )
    reader = _drawing_client(presentation, named)
    ran = derived._statements(monkeypatch)
    for path, headers, statements in (
        (f"{_PATH}/{{}}", {}, 23),
        (DRAWING_PATH.replace("component_id", ""), _FIRST_PARTY, 23),
    ):
        counts = {}
        for count, page in pages.items():
            ran.clear()
            read = reader.get(path.format(page) + "?expand=items", headers=headers)
            counts[count] = len(ran)
            assert read.status_code == 200, read.text
            cards = read.json()["items"]
            assert [card["drawn_on"]["version"] for card in cards] == [
                version for _, version in sources[:count]
            ]
            assert all(card["payload"]["rows"] for card in cards)
            assert ["description" in card for card in cards] == [
                bool(item["select"]) for item in items[:count]
            ]
        assert counts == {3: statements, 24: statements}
    lookups = {}
    for count, page in pages.items():
        etag = client.get(f"{_PATH}/{page}", headers=owner).headers["etag"]
        ran.clear()
        retitled = _patch(client, f"{_PATH}/{page}", {"title": "Cards"}, owner, etag=etag)
        assert retitled.status_code == 200, retitled.text
        lookups[count] = sum("pinned_version_map" in sql for sql in ran)
    # The page of 3 saves one drawing and the page of 24 saves eight.
    assert lookups[3] == lookups[24] > 0


def test_stored_search_share_is_private_and_rechecks_its_original_references(
    store, presentation, tmp_path
):
    from dfo_apis.presentation.store.shares import LiveShareStore

    _, rig = _writer_client(store, presentation, tmp_path)
    version = version_fixtures._built(rig)["id"]
    fixed = {"part_index": 0, "spec_id": rig.dataset, "content_version": version}
    live = {"part_index": 2, "spec_id": rig.dataset}
    payload = {"query": "Aid", "parts": [fixed, live]}
    share = LiveShareStore(store=presentation).create_share(
        kind="search",
        mode="snapshot",
        title="Aid",
        write_token_sha256=b"a" * 32,
        cards=[],
        renderings={},
        payload=payload,
    )
    client = _drawing_client(presentation, rig)
    path = f"/internal/presentation/shares/{share.id}"
    denied = client.get(path)
    assert (denied.status_code, denied.json()["code"]) == (401, "unauthenticated")
    opened = client.get(path, headers=_FIRST_PARTY)
    assert opened.status_code == 200, opened.text
    assert opened.headers["cache-control"].startswith("no-store")
    assert opened.json() == {
        "id": share.id,
        "kind": "search",
        "mode": "snapshot",
        "title": "Aid",
        "revision": 1,
        "created_at": share.created_at.isoformat(),
        "slots": [],
        "payload": payload,
    }
    with store.transaction() as tx:
        insert_withdrawal(tx, version_id=version, withdrawn_by="operator", reason="takedown")
    gone = client.get(path, headers=_FIRST_PARTY)
    assert gone.status_code == 200
    assert gone.json()["withdrawn_parts"] == [0]
    assert gone.json()["payload"] == {"query": "Aid", "parts": [live]}
    assert version not in gone.text


def test_stored_snapshot_slot_reports_when_its_exact_frame_was_served(
    store, presentation, tmp_path
):
    from dfo_apis.presentation.store.shares import (
        LiveShareStore,
        ShareCard,
    )
    from dfo_data_tools.assembler.core.ports import FrameRef
    from tests.apis.presentation.store import test_v2_component_map as legacy

    _, rig = _writer_client(store, presentation, tmp_path)
    version = version_fixtures._built(rig)["id"]
    legacy._card_revision(presentation, 1, version)
    shares = LiveShareStore(store=presentation)
    card = ShareCard(legacy._CARD, 1, FrameRef(rig.dataset, version))
    share = shares.create_share(
        kind="card",
        mode="snapshot",
        title=None,
        write_token_sha256=None,
        cards=[card],
        renderings={},
    )
    client = _drawing_client(presentation, rig)

    def opened(share_id):
        response = client.get(f"/internal/presentation/shares/{share_id}", headers=_FIRST_PARTY)
        assert response.status_code == 200, response.text
        return response.json()["slots"][0]["served_since"]

    served = shares.served_frames(share_id=share.id, limit=1).entries[0]
    assert opened(share.id) == served.first_served_at.isoformat()
    legacy._share(presentation, "Imported", version=version, dataset=rig.dataset)
    assert opened("Imported") is None


def test_live_search_keeps_the_live_reference_when_its_old_fallback_is_withdrawn(
    store, presentation, tmp_path
):
    from dfo_apis.presentation.store.shares import LiveShareStore

    _, rig = _writer_client(store, presentation, tmp_path)
    version = version_fixtures._built(rig)["id"]
    live = {"part_index": 0, "spec_id": rig.dataset, "content_version": None}
    identity = {"query": "Aid"}
    pinned = {
        **live,
        "identity": identity,
        "content_version": version,
        "version": version,
        "artifact_digest": "sha256:" + "d" * 64,
    }
    payload = {"query": "Aid", "parts": [pinned], "version_parts": [live]}
    share = LiveShareStore(store=presentation).create_share(
        kind="search",
        mode="live",
        title="Aid",
        write_token_sha256=None,
        cards=[],
        renderings={},
        payload=payload,
    )
    client = _drawing_client(presentation, rig)
    path = f"/internal/presentation/shares/{share.id}"
    assert client.get(path, headers=_FIRST_PARTY).json()["payload"] == payload
    with store.transaction() as tx:
        insert_withdrawal(tx, version_id=version, withdrawn_by="operator", reason="takedown")
    opened = client.get(path, headers=_FIRST_PARTY)
    assert opened.status_code == 200, opened.text
    fallback = {**live, "identity": identity, "artifact_digest": None}
    assert opened.json()["payload"] == {**payload, "parts": [fallback]}
    assert "withdrawn_parts" not in opened.json()
    assert version not in opened.text

    duplicate = LiveShareStore(store=presentation).create_share(
        kind="search",
        mode="live",
        title="Duplicate",
        write_token_sha256=None,
        cards=[],
        renderings={},
        payload={**payload, "version_parts": [live, pinned]},
    )
    refused = client.get(f"/internal/presentation/shares/{duplicate.id}", headers=_FIRST_PARTY)
    assert refused.status_code == 404, refused.text
    assert refused.json()["code"] == "not_found"
    assert version not in refused.text


@pytest.fixture
def share_service(store, presentation, tmp_path):
    from fastapi import FastAPI
    from pydantic import SecretStr

    from dfo_apis.datasets.admission.allowance import LiveAllowanceLedger, allowance_limits
    from dfo_apis.presentation.reads.withdrawn import refusing_withdrawn
    from dfo_apis.presentation.shares.operations import build_shares_lifespan
    from dfo_apis.presentation.store.revisions import LivePresentationStore
    from dfo_apis.presentation.store.shares import LiveShareStore
    from dfo_data_tools.assembler.catalogue import BakedReleaseRegistry
    from tests.data_tools.assembler.pipeline import test_export_component as exports

    _, rig = _writer_client(store, presentation, tmp_path)
    runtime = replace(
        rig.runtime,
        principals=granting({_REFRESH: Grant.refresh, _PIN: Grant.pin}),
    )
    records = LiveShareStore(store=presentation)
    frames = FakeFrameStore()
    revisions = LivePresentationStore(store=presentation, check=refusing_withdrawn(store))
    card = exports._create(
        member="bar_chart",
        frame_store=frames,
        revision_store=revisions,
        release_registry=BakedReleaseRegistry(),
    )
    app = FastAPI(
        lifespan=build_shares_lifespan(
            share_store=records,
            revision_store=revisions,
            frame_store=frames,
            dataset_store=store,
            caller=runtime.settings.caller.model_copy(
                update={"caller_hmac_key": SecretStr("local-share-test")}
            ),
            allowances=LiveAllowanceLedger(store=store, limits=allowance_limits(runtime.settings)),
        )
    )
    mount_v2(
        app, build_v2_app([RouteGroup.COMPONENTS], datasets=runtime, component_store=presentation)
    )
    with ComponentClient(app, headers={"x-forwarded-for": "203.0.113.7"}) as client:
        yield SimpleNamespace(
            client=client,
            records=records,
            rig=rig,
            card=card,
            frames=frames,
            revisions=revisions,
        )


def test_share_operations_require_service_and_owner_proof(share_service):
    from dfo_data_tools.assembler.core.write_token import SHARE_WRITE_TOKEN_PREFIX, mint_write_token

    client, records = share_service.client, share_service.records
    path = "/internal/presentation/shares"
    for headers, status, code in [
        ({}, 401, "unauthenticated"),
        (service_headers(_PIN), 403, "forbidden"),
    ]:
        refused = client.post(path, headers=headers, content=b"{")
        assert (refused.status_code, refused.json()["code"]) == (status, code)
    token = mint_write_token(prefix=SHARE_WRITE_TOKEN_PREFIX)
    body = {
        "kind": "canvas",
        "latest": True,
        "cards": [],
        "payload": {"widgets": []},
        "write_token": token,
    }
    made = client.post(path, headers=_FIRST_PARTY, json=body)
    assert made.status_code == 201, made.text
    key = made.json()["id"]
    assert made.json() == {"id": key, "write_token": token}
    replayed = client.post(path, headers=_FIRST_PARTY, json=body)
    assert replayed.json() == made.json()
    assert records.read_share(share_id=key).mode == "live"
    url = f"{path}/{key}"
    opened = client.get(url, headers=_FIRST_PARTY)
    assert opened.json()["payload"] == body["payload"]
    assert token not in opened.text
    history = client.get(f"{url}/history", headers=_FIRST_PARTY)
    assert history.json() == {"id": key, "served": [], "next": None}
    for suffix in ["/slots/1", "/slots/1/data"]:
        missing = client.get(url + suffix, headers=_FIRST_PARTY)
        assert (missing.status_code, missing.json()["code"]) == (404, "not_found")
        assert missing.json().get("cause") != "share_not_found"
    for proof in [{}, {"x-dfo-write-token": mint_write_token(prefix=SHARE_WRITE_TOKEN_PREFIX)}]:
        failure = client.delete(url, headers=_FIRST_PARTY | proof)
        assert (failure.status_code, failure.json()["code"]) == (403, "forbidden")
    assert records.read_share(share_id=key).mode == "live"
    owner = _FIRST_PARTY | {"x-dfo-write-token": token}
    snapshot = client.post(f"{url}/snapshot", headers=owner)
    assert snapshot.status_code == 200, snapshot.text
    assert records.read_share(share_id=key).mode == "snapshot"
    for _ in range(2):
        assert client.delete(url, headers=owner).status_code == 204
    wrong_owner = _FIRST_PARTY | {
        "x-dfo-write-token": mint_write_token(prefix=SHARE_WRITE_TOKEN_PREFIX)
    }
    missing = client.delete(url, headers=wrong_owner)
    assert (missing.status_code, missing.json()["code"]) == (404, "not_found")
    assert missing.json().get("cause") == "share_not_found"
    assert client.get(url, headers=_FIRST_PARTY).status_code == 404


def test_a_write_token_takes_down_its_share_and_page_alone(
    share_service, store, presentation, tmp_path, monkeypatch
):
    """The holder of a v1 share's token needs no account, and names the share by its id or by its
    page's. The share's data address then closes, as it does when its account is deleted."""
    from dfo_apis.presentation.components.accounts import delete_account
    from dfo_apis.presentation.components.mapping import reconcile_owners
    from dfo_data_tools.assembler.core.write_token import SHARE_WRITE_TOKEN_PREFIX, mint_write_token
    from tests.apis.datasets import test_component_retention_live as dataset_fixtures
    from tests.apis.presentation.store.test_v2_component_map import _map

    client, card = share_service.client, share_service.card
    path, tokens = "/internal/presentation/shares", {}
    for _ in range(4):
        token = mint_write_token(prefix=SHARE_WRITE_TOKEN_PREFIX)
        made = client.post(
            path,
            headers=_FIRST_PARTY,
            json={
                "kind": "card",
                "latest": False,
                "cards": [{"component_id": card.component_id, "revision": card.revision}],
                "write_token": token,
            },
        )
        assert made.status_code == 201, made.text
        tokens[made.json()["id"]] = token
    by_share, by_page, owned, kept = tokens
    frame = client.get(f"{path}/{kept}/slots/1", headers=_FIRST_PARTY).json()["frame"]
    monkeypatch.setattr(dataset_fixtures, "_DATASET", frame["spec_id"])
    monkeypatch.setattr(dataset_fixtures, "_DERIVED", frame["content_version"])
    copies = dataset_fixtures.copies.__wrapped__(store, tmp_path)
    assert reconcile_owners(presentation, {owned: "account"})["named"] == 1
    assert _map(presentation, store, copies).deferred == 0
    with presentation.transaction() as tx:
        pages = {
            row["old_id"]: row["comp_id"]
            for row in tx.fetch_all(
                "SELECT old_id, comp_id FROM presentation.v2_component_map WHERE kind = 'share'"
            )
        }

    def data(share):
        query = {"format": "csv", "bundle": "false"}
        return client.get(
            f"{path}/{share}/slots/1/data", params=query, headers=_FIRST_PARTY
        ).status_code

    def deleted(named, token):
        return client.delete(f"/v2/components/{named}", headers={"x-dfo-write-token": token})

    wrong = deleted(by_share, tokens[by_page])
    assert (wrong.status_code, wrong.json()["code"]) == (403, "forbidden")
    unknown = deleted("Zz9Zz9Zz", tokens[by_page])
    assert (unknown.status_code, unknown.json()["code"]) == (404, "not_found")
    for named in (owned, pages[owned]):
        refused = deleted(named, tokens[owned])
        assert (refused.status_code, refused.json()["code"]) == (403, "forbidden")
    no_share = deleted("comp_" + "0" * 26, tokens[by_page])
    assert (no_share.status_code, no_share.json()["code"]) == (404, "not_found")
    assert [data(share) for share in tokens] == [200] * 4
    for share, named in [(by_share, by_share), (by_page, pages[by_page])]:
        for _ in range(2):
            gone = deleted(named, tokens[share])
            assert gone.status_code == 204, gone.text
            assert gone.headers["cache-tag"] == f"{share},{pages[share]}"
        page = client.get(f"/v2/components/{pages[share]}")
        assert (page.status_code, page.json()["code"]) == (410, "component_withdrawn")
    delete_account(presentation=presentation, datasets=store, user="account")
    assert [data(share) for share in tokens] == [404, 404, 404, 200]
    assert client.get(f"/v2/components/{pages[kept]}").status_code == 200


def test_share_slot_and_exact_card_download(
    share_service, store, presentation, tmp_path, monkeypatch
):
    from dfo_data_tools.assembler.core.write_token import SHARE_WRITE_TOKEN_PREFIX, mint_write_token
    from tests.apis.datasets import test_component_retention_live as dataset_fixtures
    from tests.apis.presentation.store.test_v2_component_map import _map
    from tests.data_tools.assembler.pipeline import test_export_component as exports

    client, card = share_service.client, share_service.card
    frames, revisions = share_service.frames, share_service.revisions
    path = "/internal/presentation/shares"
    slotted = client.post(
        path,
        headers=_FIRST_PARTY,
        json={
            "kind": "card",
            "latest": False,
            "cards": [{"component_id": card.component_id, "revision": card.revision}],
            "write_token": mint_write_token(prefix=SHARE_WRITE_TOKEN_PREFIX),
        },
    )
    assert slotted.status_code == 201, slotted.text
    slot = f"{path}/{slotted.json()['id']}/slots/1"
    current = client.get(slot, headers=_FIRST_PARTY)
    assert current.status_code == 200, current.text
    pin = current.json()["frame"] | {"component_id": card.component_id, "revision": card.revision}
    unknown = client.get(slot, params=pin, headers=_FIRST_PARTY)
    assert (unknown.status_code, unknown.json()["code"]) == (503, "service_unavailable")
    monkeypatch.setattr(
        "dfo_apis.presentation.reads.retention.frame_retention",
        lambda frame_ref, *, snapshot_reader: {"pinned": True},
    )
    pinned = client.get(slot, params=pin, headers=_FIRST_PARTY)
    assert pinned.json() == current.json() | {"retention": {"pinned": True}}
    cached = client.get(
        slot, params=pin, headers=_FIRST_PARTY | {"if-none-match": pinned.headers["etag"]}
    )
    assert cached.status_code == 304 and not cached.content
    wrong = client.get(slot, params=pin | {"revision": 2}, headers=_FIRST_PARTY)
    assert (wrong.status_code, wrong.json()["cause"]) == (404, "frame_not_served")
    csv = client.get(
        f"{slot}/data", params=pin | {"format": "csv", "bundle": "false"}, headers=_FIRST_PARTY
    )
    assert csv.status_code == 200, csv.text
    assert csv.headers["content-type"].startswith("text/csv")
    drawing = _legacy(card.component_id, card.revision)
    export = _legacy(card.component_id) + "/data?revision=1&format=csv&bundle=false"
    assert client.get(export).status_code == 401
    original = client.get(drawing, headers=_FIRST_PARTY)
    assert original.status_code == 200, original.text
    assert original.json()["component_id"] == card.component_id
    response = client.get(export, headers=_FIRST_PARTY)
    assert response.content == csv.content
    assert response.status_code == 200, response.text
    assert (
        response.content == exports._export(card, frame_store=frames, revision_store=revisions).data
    )
    assert (
        client.get(export.replace("revision=1", "revision=2"), headers=_FIRST_PARTY).status_code
        == 404
    )

    # The card has no component, so its own address answers 404 and neither bundle names it.
    bundles = ((f"{slot}/data", pin | {"format": "csv"}), (export.split("?")[0], {"revision": 1}))
    etags = {}

    def bundled(url, query):
        held = {"if-none-match": etags[url]} if etags.get(url) else {}
        reply = client.get(url, params=query | {"bundle": "true"}, headers=_FIRST_PARTY | held)
        assert reply.status_code == 200, reply.text
        etags[url] = reply.headers.get("etag")
        files = exports._unzip(reply.content)
        assert "datapackage.json" in files
        return any(b"/v2/components/" in text for text in files.values())

    assert [bundled(*each) for each in bundles] == [False, False]
    assert etags[f"{slot}/data"]

    # Once the card is mapped a bundle links it, so the ETag of the one without the link is stale.
    monkeypatch.setattr(dataset_fixtures, "_DATASET", pin["spec_id"])
    monkeypatch.setattr(dataset_fixtures, "_DERIVED", pin["content_version"])
    copies = dataset_fixtures.copies.__wrapped__(store, tmp_path)
    assert _map(presentation, store, copies).deferred == 0
    assert [bundled(*each) for each in bundles] == [True, True]
    again = client.get(
        f"{slot}/data",
        params=pin | {"format": "csv", "bundle": "true"},
        headers=_FIRST_PARTY | {"if-none-match": etags[f"{slot}/data"]},
    )
    assert again.status_code == 304

    with share_service.rig.runtime.store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.identity_quarantine (id_kind, subject_id, incoming_bytes) VALUES ('spec', %s, %s)",
            (pin["spec_id"], b"collision"),
        )
    for url in (drawing, export):
        denied = client.get(url, headers=_FIRST_PARTY)
        assert (denied.status_code, denied.json()["code"]) == (404, "not_found")


@pytest.mark.parametrize("source", ["legacy", "canonical"])
def test_saved_derived_card_refuses_a_quarantined_input(store, presentation, tmp_path, source):
    from dfo_apis.presentation.reads.withdrawn import refusing_withdrawn
    from dfo_apis.presentation.store.revisions import LivePresentationStore
    from dfo_data_tools.assembler.catalogue import BakedReleaseRegistry
    from dfo_data_tools.assembler.core.ports import FrameRef
    from tests.data_tools.assembler.pipeline import test_export_component as exports

    _, rig = _writer_client(store, presentation, tmp_path)
    if source == "canonical":
        from tests.apis.stores.database.test_saved_frames_live import _put
        from tests.apis.stores.database.test_v2_versions_live import _DATASET, _OTHER, _cv, _dataset

        base = _OTHER
        derived = FrameRef(_DATASET, _cv(2))
        with store.transaction() as tx:
            _dataset(tx, _DATASET)
            _dataset(tx, base)
            _put(tx, 1, dataset=base, digest="sha256:" + "b" * 64)
            _put(tx, 2, inputs={"source": _cv(1)})
    else:
        base = "spec_" + "a" * 32
        base_version = "cv_" + "b" * 32
        derived = FrameRef("ops_" + "c" * 32, "ocv_" + "d" * 32)
        root = {"spec_id": base, "content_version": base_version}
        with store.transaction() as tx:
            tx.execute(
                "INSERT INTO datasets.version_record "
                "(subject_id, subject_kind, content_version, schema_version, immutable_body, recorded_at) "
                "VALUES (%s, 'spec', %s, 1, %s, now())",
                (base, base_version, {"prepared_at": "2026-01-01T00:00:00Z"}),
            )
            tx.execute(
                "INSERT INTO datasets.version_record "
                "(subject_id, subject_kind, content_version, schema_version, immutable_body, recorded_at) "
                "VALUES (%s, 'spec', %s, 1, %s, now())",
                (
                    derived.spec_id,
                    derived.content_version,
                    {"input_content_versions": [base_version]},
                ),
            )
            tx.execute(
                "INSERT INTO datasets.frame_recipe "
                "(subject_id, content_version, normal_form_hash, replay_key, recipe, recorded_at) "
                "VALUES (%s, %s, %s, %s, %s, now())",
                (
                    derived.spec_id,
                    derived.content_version,
                    "rnf_" + "e" * 32,
                    "rpk_" + "f" * 32,
                    {"roots": [{"dataset": root}]},
                ),
            )

    frames = FakeFrameStore()
    revisions = LivePresentationStore(store=presentation, check=refusing_withdrawn(store))
    card = exports._create(
        member="bar_chart",
        frame_store=frames,
        revision_store=revisions,
        release_registry=BakedReleaseRegistry(),
        frame_ref=derived,
    )
    client = _drawing_client(presentation, rig)
    path = _legacy(card.component_id, card.revision)
    before = client.get(path, headers=_FIRST_PARTY)
    assert before.status_code == 200, before.text
    shown = before.json()
    assert shown["stored_intent"]["frame_ref"] == exports._frame_ref_body(derived)
    assert shown["resolved_payload"]["component"] == card.resolved_payload["component"]
    assert shown["fact_summary"] == card.fact_summary
    assert shown["fact_summary"]["series"]

    with store.transaction() as tx:
        tx.execute(
            "INSERT INTO datasets.identity_quarantine "
            "(id_kind, subject_id, incoming_bytes) VALUES ('spec', %s, %s)",
            (base, b"collision"),
        )
    blocked = client.get(path, headers=_FIRST_PARTY)
    assert blocked.status_code == 404, blocked.text
    assert blocked.json()["code"] == "not_found"
    assert "resolved_payload" not in blocked.json()
    assert "fact_summary" not in blocked.json()


def test_private_search_share_follows_its_dataset_and_keeps_a_rollback_payload(share_service):
    from dfo_apis.presentation.shares.models import SearchAnswerBody
    from dfo_apis.presentation.shares.search_parts import read_answer
    from dfo_data_tools.assembler.core.write_token import SHARE_WRITE_TOKEN_PREFIX, mint_write_token

    client, rig = share_service.client, share_service.rig
    version = version_fixtures._built(rig)["id"]
    path = "/internal/presentation/shares"
    body = {
        "kind": "search",
        "latest": True,
        "answer": {
            "query": "Aid",
            "parts": [{"part_index": 0, "dataset": rig.dataset, "question": "Aid"}],
        },
        "write_token": mint_write_token(prefix=SHARE_WRITE_TOKEN_PREFIX),
    }
    created = client.post(path, headers=_FIRST_PARTY, json=body)
    assert created.status_code == 201, created.text
    key = created.json()["id"]
    saved = share_service.records.read_share(share_id=key)
    opened = client.get(f"{path}/{key}", headers=_FIRST_PARTY)
    assert opened.status_code == 200, opened.text
    assert opened.json()["payload"] == saved.payload
    assert saved.payload["identity_version"] == 2
    assert saved.payload["parts"][0]["content_version"] == version
    assert saved.payload["version_parts"][0]["spec_id"] == rig.dataset
    assert saved.payload["version_parts"][0].get("content_version") is None

    with rig.runtime.store.transaction() as tx:
        assert v2_versions.put_held_id(tx, rig.dataset, v2_versions.HeldId("no_family", "0" * 64))
    [part] = body["answer"]["parts"]
    answers = [
        client.post(
            path,
            headers=_FIRST_PARTY,
            json=body
            | {
                "answer": {"query": "Aid", "parts": [part | version_of]},
                "write_token": mint_write_token(prefix=SHARE_WRITE_TOKEN_PREFIX),
            },
        )
        for version_of in ({}, {"version": version})
    ]
    assert [(answer.status_code, answer.json().get("code")) for answer in answers] == [
        (410, "dataset_not_carried_over")
    ] * 2
    # A live share keeps no version that a part names, and a snapshot does.
    answer = SearchAnswerBody.model_validate(
        {"query": "Aid", "parts": [part | {"version": version}]}
    )
    kept = read_answer(rig.runtime.store, answer, live=False)
    assert kept.versions[0].version_id == version
    assert client.get(f"{path}/{key}", headers=_FIRST_PARTY).json() == opened.json()


def test_a_chart_draws_a_dataset_that_was_not_carried_over_only_at_a_stored_version(
    store, presentation, tmp_path, monkeypatch
):
    """A new chart cannot follow the dataset. A page's copy of a chart that follows it does."""
    headers = install_signer(tmp_path, monkeypatch)()
    client, rig = _writer_client(store, presentation, tmp_path)
    version = rig.post().json()["id"]
    live = client.post(
        _PATH, json={"kind": "table", "source": {"dataset": rig.dataset}}, headers=headers
    ).json()["id"]
    with store.transaction() as tx:
        assert v2_versions.put_held_id(tx, rig.dataset, v2_versions.HeldId("no_family", "0" * 64))

    following, fixed = (
        client.post(_PATH, json={"kind": "table", "source": source}, headers=headers)
        for source in ({"dataset": rig.dataset}, {"dataset": rig.dataset, "version": version})
    )

    assert (following.status_code, following.json()["code"]) == (410, "dataset_not_carried_over")
    assert fixed.status_code == 201, fixed.text
    stored = {
        "id": rig.dataset,
        "href": f"/v2/datasets/{rig.dataset}/versions/{version}",
    }
    assert fixed.json()["source"]["dataset"] == stored
    for address in (fixed.headers["location"], f"{_PATH}/{live}"):
        assert client.get(address).json()["source"]["dataset"] == stored

    shown = client.get(f"{_PATH}/{live}", headers=headers)
    titled = client.patch(
        f"{_PATH}/{live}",
        json={"title": "Aid"},
        headers=headers
        | {"If-Match": shown.headers["etag"], "Content-Type": "application/merge-patch+json"},
    )
    assert titled.status_code == 200, titled.text
    older = client.get(f"{_PATH}/{live}?revision=1").json()
    assert "drawn_on" not in older
    listed = client.get(f"{_PATH}?owner=me", headers=headers).json()["items"]
    assert len(listed) == 2
    for answer in (titled.json(), older, *listed):
        assert answer["source"]["dataset"] == stored

    item = {"from": live, "revision": 2, "title": "Aid to Kenya"}
    page = client.post(_PATH, json={"kind": "page", "items": [item]}, headers=headers)
    assert page.status_code == 201, page.text
    [copy] = client.get(page.headers["location"] + "?expand=items").json()["items"]
    assert copy["id"] != live
    assert (copy["title"], copy["source"]) == ("Aid to Kenya", {"dataset": stored})

    removal = headers | {"If-Match": titled.headers["etag"]}
    for _ in range(2):
        removed = client.delete(f"{_PATH}/{live}", headers=removal)
        assert removed.status_code == 200, removed.text
        assert removed.json()["source"]["dataset"] == stored


@pytest.mark.parametrize("unread", ["retry", "replay"])
@pytest.mark.parametrize("operation", ["create", "edit"])
def test_a_retried_write_links_a_dataset_that_was_not_carried_over_at_its_version(
    store, presentation, tmp_path, monkeypatch, operation, unread
):
    """A retry can commit what the first request left pending. One of a stored write answers as
    stored, and settles, where the datasets store does not say that the dataset was set aside."""
    from dfo_apis.datasets.serving.builds import component_retention
    from dfo_apis.stores.database.errors import PoolTimeoutError
    from dfo_apis.v2 import component_writes

    owner = install_signer(tmp_path, monkeypatch)()
    keyed = owner | {"Idempotency-Key": "a" * 16}
    client, rig = _writer_client(store, presentation, tmp_path)
    version = rig.post().json()["id"]
    table = {"kind": "table", "source": {"dataset": rig.dataset, "version": version}}
    created = client.post(_PATH, json=table, headers=owner)
    with store.transaction() as tx:
        assert v2_versions.put_held_id(tx, rig.dataset, v2_versions.HeldId("no_family", "0" * 64))

    def send():
        if operation == "create":
            return client.post(_PATH, json=table | {"title": "Aid"}, headers=keyed)
        path, etag = created.headers["location"], created.headers["etag"]
        return _patch(client, path, {"title": "Aid"}, owner, etag=etag)

    def fails(*_args, **_kwargs):
        raise PoolTimeoutError("no connection")

    with monkeypatch.context() as pending:
        pending.setattr(component_retention, "reserve", fails)
        assert send().status_code == 503

    def send_where(failing):
        with monkeypatch.context() as datasets:
            if failing:
                datasets.setattr(component_writes, "set_aside_datasets", fails)
            return send()

    committed = send_where(unread == "retry")
    with presentation.transaction() as tx:
        states = tx.fetch_all("SELECT DISTINCT state FROM presentation.component_write")
    replayed = send_where(unread == "replay")

    assert [row["state"] for row in states] == ["settled"]
    assert (committed.status_code, replayed.status_code) == (
        201 if operation == "create" else 200,
        200,
    )
    dataset = f"/v2/datasets/{rig.dataset}"
    links = [each.json()["source"]["dataset"]["href"] for each in (committed, replayed)]
    linked = f"{dataset}/versions/{version}"
    assert links == ([dataset, linked] if unread == "retry" else [linked, dataset])
    assert replayed.headers["etag"] == committed.headers["etag"]
