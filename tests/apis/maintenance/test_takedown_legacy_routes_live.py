"""Refusals at the v1 addresses of a withdrawn version."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from dfo_apis.datasets.admission.live_refresh import LiveRefreshPrincipal
from dfo_apis.datasets.render.renditions import frame_file_location
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.versions.storage.description_store import (
    LiveDescriptionStore,
    insert_description,
)
from dfo_apis.datasets.versions.storage.export_store import LiveExportStore
from dfo_apis.datasets.versions.storage.reference_store import LiveArtifactReferenceWriter
from dfo_apis.datasets.versions.storage.version_lister import LiveVersionLister
from dfo_apis.presentation.app import presentation_surface
from dfo_apis.presentation.components import mapping
from dfo_apis.presentation.doors import components as components_door
from dfo_apis.presentation.frames.frame_store import LiveFrameStore
from dfo_apis.presentation.reads import retention
from dfo_apis.presentation.reads.withdrawn import refusing_withdrawn
from dfo_apis.presentation.shares import operations as share_operations
from dfo_apis.presentation.shares.operations import SHARES_DEPS_SLOT
from dfo_apis.presentation.store.revisions import LivePresentationStore
from dfo_apis.presentation.store.shares import LiveShareStore, ShareCard, SlotCheck
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.dataset_records.snapshot import EVERY_FACTS_ROW, NO_FACTS, LiveSnapshotReader
from dfo_apis.stores.specs.reader import LiveSpecReader
from dfo_apis.stores.specs.registry import LiveSpecRegistry
from dfo_data_tools.assembler.catalogue import BakedReleaseRegistry
from dfo_data_tools.assembler.core.ports import FrameRef
from dfo_data_tools.assembler.core.write_token import write_token_digest
from dfo_data_tools.assembler.testing.fakes import FakeFrameStore, FakeRevisionStore
from dfo_data_tools.platform.runtime.config import CallerSettings
from dfo_data_tools.platform.web.app import create_app
from tests.apis.datasets import _analysis_doubles as analysis_doubles
from tests.apis.datasets._app_factories import make_client
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets.analysis import test_derived as derived_fixtures
from tests.apis.datasets.doors.computed import test_exports as exports_fixtures
from tests.apis.datasets.doors.stored import test_description_route as description_fixtures
from tests.apis.datasets.test_component_retention_live import (
    _DATASET,
    _DERIVED,
    _OTHER,
)
from tests.apis.maintenance.test_component_takedown_live import (
    _ANALYSIS,
    _FIGURE,
    _HELD,
    _HELD_UNNAMED,
    _LATER_ANALYSIS,
    _LISTED_ANALYSIS,
    _MOVED,
    _SLOT_STATES,
    _chat_card,
    _conversation,
    _CountedStore,
    _hold_v1_version,
    _set_payload,
    _stored_card,
    _takedown,
    _takedown_lines,
    _withdraw_lines,
    _withheld_words,
)
from tests.apis.maintenance.test_component_takedown_live import build_commit as build_commit
from tests.apis.maintenance.test_component_takedown_live import clean_slot as clean_slot
from tests.apis.maintenance.test_component_takedown_live import copies as copies
from tests.apis.maintenance.test_component_takedown_live import live_database as live_database
from tests.apis.maintenance.test_component_takedown_live import no_shared_rows as no_shared_rows
from tests.apis.maintenance.test_component_takedown_live import presentation as presentation
from tests.apis.maintenance.test_component_takedown_live import pytestmark as pytestmark
from tests.apis.maintenance.test_component_takedown_live import (
    saved_card_reader as saved_card_reader,
)
from tests.apis.maintenance.test_component_takedown_live import store as store
from tests.apis.presentation.frames.test_frame_store import FakeGraphReader, FakeReferenceWriter
from tests.apis.presentation.shares.support import Allowances
from tests.apis.presentation.store import test_v2_component_map as map_fixtures
from tests.data_tools.assembler.pipeline import test_export_component as exports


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


def _create_share(client, payload, kind="conversation"):
    made = client.post(
        "/api/presentation/shares",
        json={"cards": [], "latest": False, "kind": kind, "payload": payload},
    )
    assert made.status_code == 201, made.text
    return made.json()["id"]


def test_legacy_card_routes_refuse_a_withdrawn_revision(presentation, store, copies, clean_slot):
    old_id, frames, revisions, registry, card, _, _ = clean_slot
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
