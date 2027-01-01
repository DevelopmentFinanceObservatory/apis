"""The mounted component views respect current visibility and saved revisions."""

from __future__ import annotations

import csv
import io
import json
import time
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from datetime import UTC, datetime
from types import SimpleNamespace

import pg8000.exceptions
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from dfo_apis.datasets.admission.principals import Grant
from dfo_apis.presentation.store.v2_component_reads import (
    ComponentRevision,
    ReadPageItem,
    RevisionEntry,
    StoredComponent,
)
from dfo_apis.stores.database.store import REQUEST_DEADLINE, RequestDeadline
from dfo_apis.stores.database.v2_versions import AnsweredVersion
from dfo_apis.v2 import component_page
from dfo_apis.v2.callers import address_caller, v2_caller
from dfo_apis.v2.component_access import STATE_HEX
from dfo_apis.v2.component_edits import request_key
from dfo_apis.v2.component_page import ComponentRead, PageItem
from dfo_apis.v2.component_render import Drawn
from dfo_apis.v2.components import (
    DRAWING_PATH,
    LEGACY_PATH,
    SAMPLE_PATH,
)
from dfo_apis.v2.limits.admission import Admission
from dfo_apis.v2.limits.minute import MinuteBuckets
from dfo_apis.v2.mount import RouteGroup, build_v2_app, mount_v2, public_read_paths
from dfo_apis.v2.page_items import items_refused
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.runtime import PageReads
from dfo_apis.v2.versions import VersionStates, encode_page_token
from dfo_data_tools.assembler.core.ports import FrameRef
from dfo_data_tools.assembler.pipeline.export_component import ShownRows
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue, current_catalogue
from dfo_data_tools.platform.runtime.config import CallerSettings
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline
from dfo_data_tools.platform.telemetry.job_output import key_digest
from dfo_data_tools.platform.web.compression import BufferedGzipMiddleware
from dfo_data_tools.platform.web.static_response import strong_etag
from tests.apis.v2.support import contract, facts_of, schema_errors
from tests.apis.v2.token_support import install_signer
from tests.data_tools.indexes.origin_catalogue.fake_catalogue import FakeCatalogue
from tests.service_accounts import granting, service_headers

NOTE = "comp_" + "0" * 25 + "1"
PAGE = "comp_" + "0" * 25 + "2"
OTHER = "comp_" + "0" * 25 + "3"
OLD = "cmp_" + "0" * 25 + "1"
NOW = datetime(2026, 12, 17, tzinfo=UTC)


class Store:
    def __init__(self):
        self.snapshot_shares = set()
        self.pinned = {NOTE: 1}
        self.live_nested = set()
        self.heads = {
            key: {
                "id": key,
                "kind": kind,
                "owner_kind": "user",
                "owner": "website-user",
                "published": True,
                "listed": key == PAGE,
                "current_revision": revision,
                "state_seq": revision,
                "drawn_on": None,
                "drawn_since": None,
                "fallback": None,
                "history": [],
                "created_at": NOW,
                "withdrawn_at": None,
            }
            for key, kind, revision in ((NOTE, "note", 2), (PAGE, "page", 1), (OTHER, "note", 1))
        }
        self.revisions = {
            (NOTE, 1): {"title": "Saved revision", "published": True},
            (NOTE, 2): {"title": "Edited revision", "published": True},
            (PAGE, 1): {"text": "Page", "published": True},
            (OTHER, 1): {"title": "Other note", "published": True},
        }

    @contextmanager
    def transaction(self, *, deadline: float | None = None):
        yield self

    def fetch_one(self, sql, args=()):
        assert "v2_component_map" in sql, sql
        return {"id": NOTE, "authority": "v2"} if args == (OLD,) else None

    def _component(self, key, asked):
        head = self.heads.get(key)
        if head is None:
            return None
        revision = asked or head["current_revision"]
        editing = self.revisions.get((key, revision))
        return (
            None
            if editing is None
            else {
                **head,
                "revision": revision,
                "asked_revision": asked,
                "editing_state": editing,
                "drawn_version": None,
            }
        )

    def _page_items(self, key, revision):
        assert (key, revision) == (PAGE, 1)
        return [
            {
                "item_id": item,
                "item_revision": self.pinned.get(item),
                "frame_spec_id": None,
                "frame_content_version": None,
            }
            for item in (NOTE, OTHER)
        ]

    def _entries(self, key, ceiling):
        return [
            {"revision": rev, "created_at": NOW, "drawn_version": None, "published": True}
            for cid, rev in self.revisions
            if cid == key and rev <= ceiling
        ]

    def fetch_all(self, sql, args=()):
        if "s.mode = 'snapshot'" in sql:
            pages, shares = args
            asked = zip(shares, pages, strict=True)
            return [
                {"comp_id": page} for share, page in asked if (share, page) in self.snapshot_shares
            ]
        if "share_code_behind" not in sql and (
            "v2_component_map" in sql or "presentation.component_revision" in sql
        ):
            # No v1 card here has a map row or a stored revision.
            return []
        if "RECURSIVE" in sql:
            pages, items, _ = args
            return [
                {"page_id": page}
                for page, item in zip(pages, items, strict=True)
                if item in self.live_nested
            ]
        if "AS asked_revision" in sql:
            found = (self._component(*each) for each in zip(*args, strict=True))
            return [row for row in found if row is not None]
        if "unnest(" in sql:
            if "v2_page_item" in sql:
                return [
                    {"page_id": key, "page_revision": revision, **item}
                    for key, revision in zip(*args, strict=True)
                    for item in self._page_items(key, revision)
                ]
            assert "v2_component_revision" in sql
            return [
                {"component_id": key, **entry}
                for key, ceiling in zip(*args, strict=True)
                for entry in self._entries(key, ceiling)
            ]
        assert "c.withdrawn_at IS NULL" in sql, sql
        if "c.owner_kind" in sql:
            candidates = [key for key, head in self.heads.items() if head["owner"] == args[1]]
        else:
            candidates = [key for key, head in self.heads.items() if head["listed"]]
        if "c.created_at <" in sql:
            candidates = [key for key in candidates if key > args[-2]]
        return [self._component(key, None) for key in candidates[: args[-1]]]


_REFRESH = "refresh-fixture-secret"
_FIRST_PARTY = service_headers(_REFRESH)


def _drawing(component_id: str) -> str:
    return DRAWING_PATH.format(component_id=component_id)


def _client(
    store,
    *,
    request_scope=nullcontext,
    gzip=False,
    legacy_frames=None,
    raise_server_exceptions=True,
    enrichment=None,
):
    principals = granting({_REFRESH: Grant.refresh})
    settings = CallerSettings()
    runtime = SimpleNamespace(
        store=store,
        principals=principals,
        page_reads=PageReads(),
        request_scope=request_scope,
        settings=SimpleNamespace(definition_timeout_seconds=30),
        # A component's rows read their labels from the graph, which knows no node here.
        definition_deps=lambda: SimpleNamespace(
            enrichment=enrichment
            or SimpleNamespace(lookup=lambda refs, **_: {ref: {} for ref in refs}),
            code_index=None,
        ),
        admission=Admission(
            caller_of=lambda request: v2_caller(request, principals=principals, caller=settings),
            address_of=lambda request: address_caller(request, settings),
            buckets=MinuteBuckets(clock=lambda: 0),
            ledger=lambda: SimpleNamespace(take=lambda *_, **__: None),
        ),
    )
    inner = build_v2_app(
        [RouteGroup.COMPONENTS],
        datasets=runtime,
        component_store=store,
        legacy_frames=legacy_frames,
    )
    if gzip:
        app = FastAPI()
        app.add_middleware(BufferedGzipMiddleware)
        mount_v2(app, inner)
        return TestClient(app, raise_server_exceptions=raise_server_exceptions)
    return TestClient(inner, raise_server_exceptions=raise_server_exceptions)


def test_a_non_owner_cannot_read_private_components_and_the_owner_has_a_strong_validator(
    tmp_path, monkeypatch
):
    headers = install_signer(tmp_path, monkeypatch)
    store = Store()
    store.heads[NOTE]["published"] = False
    client = _client(store)
    path = f"/v2/components/{NOTE}"
    assert client.get(path).status_code == 404
    assert client.get(path, headers=headers(sub="other")).status_code == 404

    drawing = _drawing(NOTE)
    assert client.get(drawing, headers=_FIRST_PARTY).status_code == 404
    assert client.get(drawing, headers=_FIRST_PARTY | headers(sub="other")).status_code == 404
    owned = client.get(drawing, headers=_FIRST_PARTY | headers())
    assert owned.status_code == 200, owned.text
    assert (owned.json()["id"], owned.json()["published"]) == (NOTE, False)
    assert owned.headers["cache-control"] == "no-store"
    for refused in (client.get(drawing, headers=headers()), client.get(drawing)):
        assert (refused.status_code, refused.json()["code"]) == (401, "unauthenticated")
    read = client.get(path, headers=headers())
    assert read.status_code == 200, read.text
    assert read.headers["cache-control"] == "no-store, no-transform"
    assert read.headers["etag"].startswith('"')
    assert read.headers["cache-tag"] == NOTE
    assert read.headers["x-ratelimit-limit"] == "120"
    assert "owner" not in read.json()


@pytest.mark.parametrize(
    "path", ["/v2/components/{component_id}", DRAWING_PATH, LEGACY_PATH], ids=str
)
def test_mounted_component_reads_share_the_class_page_capacity(legacy_card, monkeypatch, path):
    from contextlib import ExitStack

    from dfo_apis.datasets.admission.classes import PAGE_LIMIT, WorkClass
    from dfo_apis.v2.callers import Tier

    monkeypatch.setattr("dfo_apis.v2.work.PAGE_WAIT_SECONDS", 0.0)
    with _client(legacy_card) as client:
        path = path.format(component_id=NOTE)
        client.headers.update(_FIRST_PARTY)
        assert client.get(path).status_code == 200
        classes = client.app.state.class_admission
        with ExitStack() as held:
            for _ in range(PAGE_LIMIT):
                seat = classes.take(WorkClass.page, Tier.ANONYMOUS)
                assert seat is not None
                held.callback(seat.release)
            saturated = client.get(path)
            assert saturated.status_code == 503
            assert saturated.json()["code"] == "capacity_exhausted"
            assert saturated.headers["retry-after"] == "1"
        assert client.get(path).status_code == 200


def test_page_expansion_uses_the_saved_revision_and_requires_current_public_visibility():
    store = Store()
    client = _client(store)
    path = f"/v2/components/{PAGE}?expand=items"
    expanded = client.get(path)
    assert [item["title"] for item in expanded.json()["items"]] == ["Saved revision", "Other note"]
    assert expanded.headers["cache-tag"].split(",") == [PAGE, NOTE, OTHER]
    assert "x-ratelimit-limit" not in expanded.headers
    assert client.get(path, headers={"If-None-Match": expanded.headers["etag"]}).status_code == 304

    store.heads[NOTE]["published"] = False
    other = client.get(path, headers={"If-None-Match": expanded.headers["etag"]})
    assert other.status_code == 200
    assert other.json()["items"][0] == NOTE
    assert other.headers["etag"] != expanded.headers["etag"]
    [unread] = other.json()["problems"]
    assert (unread["pointer"], unread["code"], unread["action"]) == (
        "/items/0",
        "not_found",
        "stop",
    )
    assert NOTE not in other.headers["cache-tag"].split(",")
    # A private item, withdrawn or not, is given as one that does not exist.
    head = store.heads.pop(NOTE)
    assert client.get(path).content == other.content
    store.heads[NOTE] = head | {"withdrawn_at": NOW}
    assert client.get(path).content == other.content

    store.heads[NOTE]["published"] = True
    page = client.get(path).json()
    assert page["items"][0] == NOTE
    [gone] = page["problems"]
    assert (gone["pointer"], gone["code"]) == ("/items/0", "component_withdrawn")
    assert client.get(f"/v2/components/{NOTE}").status_code == 410


def test_a_page_body_states_whether_an_item_has_no_fixed_revision(tmp_path, monkeypatch):
    owner = install_signer(tmp_path, monkeypatch)()
    store = Store()
    client = _client(store)
    path = f"/v2/components/{PAGE}"
    etag = None
    for pinned, nested, live in (
        ({NOTE: 1}, set(), True),
        ({NOTE: 1, OTHER: 1}, set(), False),
        ({NOTE: 1, OTHER: 1}, {OTHER}, True),
    ):
        store.pinned, store.live_nested = pinned, nested
        read = client.get(path, headers={"If-None-Match": etag} if etag else {})
        assert read.status_code == 200 and read.headers["etag"] != etag
        etag = read.headers["etag"]
        bodies = [
            read.json(),
            client.get(path, params={"expand": "items"}).json(),
            client.get(_drawing(PAGE), headers=_FIRST_PARTY).json(),
            *client.get("/v2/components?listed=true").json()["items"],
        ]
        mine = client.get("/v2/components?owner=me", headers=owner).json()["items"]
        bodies += [item for item in mine if item["kind"] == "page"]
        assert [body["live"] for body in bodies] == [live] * 5
        assert all("live" not in item for item in mine if item["kind"] != "page")
        assert not any(schema_errors("Component", body) for body in bodies)

    # A saved drawing that replaces a recorded item leaves the recorded reference as it is.
    lost = {"item_id": OTHER, "item_revision": None, "available": False}
    store.pinned, store.live_nested = {}, set()
    store.heads[PAGE]["current_revision"] = 2
    store.revisions[(PAGE, 1)] |= {
        "legacy_share_id": "share",
        "legacy_share_revision": 1,
        "legacy_saved_items": [lost | {"frame_spec_id": None, "frame_content_version": None}],
    }
    assert client.get(path, params={"revision": 1}).json()["live"] is True


@pytest.mark.parametrize(
    ("one", "other", "equal"),
    [
        ({"select": {"limit": 10}}, {"select": {"limit": 10.0}}, True),
        ([0, 1e20], [-0.0, 10**20], True),
        ({"a": 1, "b": 2}, {"b": 2.0, "a": 1.0}, True),
        (2**53, 2**53 + 1, False),
        (0.1, 0.2, False),
        (10, "10", False),
        ("10", "10.0", False),
        (1, True, False),
    ],
)
def test_request_bodies_are_compared_by_value(one, other, equal):
    assert (request_key(one) == request_key(other)) is equal


def test_owner_and_listed_queries_are_exclusive(tmp_path, monkeypatch):
    headers = install_signer(tmp_path, monkeypatch)
    client = _client(Store())
    path = "/v2/components"
    assert client.get(f"{path}?owner=me&listed=true", headers=headers()).status_code == 400
    assert client.get(f"{path}?owner=me").status_code == 401
    assert client.get(f"{path}?owner=me", headers=headers(sub="other")).json()["items"] == []
    first = client.get(f"{path}?owner=me&page_size=1", headers=headers())
    token = first.json()["next_page_token"]
    second = client.get(f"{path}?owner=me&page_size=1&page_token={token}", headers=headers())
    assert [first.json()["items"][0]["id"], second.json()["items"][0]["id"]] == [NOTE, PAGE]
    assert [item["id"] for item in client.get(f"{path}?listed=true").json()["items"]] == [PAGE]
    for timestamp in ("0001-01-01T00:00:00+01:00", "9999-12-31T23:59:59-01:00"):
        invalid = encode_page_token({"mode": "listed", "created": timestamp, "id": PAGE})
        response = client.get(path, params={"listed": "true", "page_token": invalid})
        assert (response.status_code, response.json()["code"]) == (400, "request_invalid")


def test_listing_loads_revision_and_page_metadata_in_two_queries(tmp_path, monkeypatch):
    headers = install_signer(tmp_path, monkeypatch)
    store = Store()
    reads = []
    fetch = store.fetch_all

    def track(sql, args=()):
        if "AS published" in sql or "presentation.v2_page_item" in sql:
            reads.append(sql)
        return fetch(sql, args)

    monkeypatch.setattr(store, "fetch_all", track)
    response = _client(store).get("/v2/components?owner=me", headers=headers())
    assert response.status_code == 200, response.text
    note, page, other = response.json()["items"]
    assert [row["id"] for row in (note, page, other)] == [NOTE, PAGE, OTHER]
    assert [entry["revision"] for entry in note["revisions"]] == [1, 2]
    assert page["items"] == [NOTE, OTHER]
    assert len(reads) == 2


def test_listing_uses_saved_items_when_a_mapped_page_has_become_a_snapshot():
    store = Store()
    store.snapshot_shares.add(("share123", PAGE))
    store.revisions[(PAGE, 1)].update(
        legacy_share_id="share123",
        legacy_share_revision=1,
        legacy_saved_items=[
            {
                "item_id": OTHER,
                "item_revision": 1,
                "frame_spec_id": None,
                "frame_content_version": None,
            }
        ],
    )
    client = _client(store)
    response = client.get("/v2/components?listed=true")
    assert response.status_code == 200, response.text
    (page,) = response.json()["items"]
    assert page["id"] == PAGE and page["items"] == [OTHER]


def test_the_old_component_id_redirects_to_the_visible_canonical_id():
    client = _client(Store())
    response = client.get(f"/v2/components/{OLD}", follow_redirects=False)
    assert response.status_code == 308
    assert response.headers["location"] == f"/v2/components/{NOTE}"
    drawing = client.get(_drawing(OLD), headers=_FIRST_PARTY, follow_redirects=False)
    assert drawing.status_code == 308
    assert drawing.headers["location"] == _drawing(NOTE)


@pytest.mark.parametrize("view", ["presentation", "legacy"])
def test_the_component_read_refuses_a_view_naming_the_parameter(view):
    refused = _client(Store()).get(f"/v2/components/{NOTE}", params={"view": view})
    assert refused.status_code == 400
    assert (refused.json()["code"], refused.json()["parameter"]) == ("request_invalid", "view")


@pytest.mark.parametrize(("page_size", "status"), [(500, 200), (501, 400), (0, 400)])
def test_the_listing_takes_the_contracts_page_size(page_size, status):
    response = _client(Store()).get(
        "/v2/components", params={"listed": "true", "page_size": page_size}
    )
    assert response.status_code == status, response.text


@pytest.fixture
def mapped_component(monkeypatch):
    from dfo_apis.presentation.store.revisions import LivePresentationStore
    from dfo_apis.v2 import component_render

    store = Store()
    frame = {"spec_id": "spec_example", "content_version": "version_example"}
    store.heads[NOTE]["kind"] = "table"
    store.revisions[(NOTE, 2)].update(
        legacy_component_id=OLD,
        legacy_revision=2,
        legacy_frame_spec_id=frame["spec_id"],
        legacy_frame_content_version=frame["content_version"],
    )
    monkeypatch.setattr(component_render, "pinned_versions_under", lambda *_: {})
    monkeypatch.setattr(
        component_render, "version_states", lambda *_: VersionStates({}, {}, {}, None)
    )
    monkeypatch.setattr(
        LivePresentationStore,
        "read_revision",
        lambda *_args, **_kwargs: SimpleNamespace(stored_intent={"frame_ref": frame}),
    )
    legacy = component_render.LegacyFrames(store=SimpleNamespace(), presentation=store)
    return store, legacy


@pytest.mark.parametrize("sqlstate", [None, "42501"], ids=["no-connection", "permanent"])
def test_a_saved_card_whose_version_read_fails_answers_for_a_retry_and_keeps_its_owners_tag(
    mapped_component, tmp_path, monkeypatch, sqlstate
):
    """Only the version read fails, below the frame store the route draws from."""
    from dfo_apis.presentation.frames.frame_store import LiveFrameStore
    from dfo_apis.presentation.store.revisions import LivePresentationStore
    from dfo_apis.stores.database.errors import PoolTimeoutError

    store, legacy = mapped_component
    frame = {"spec_id": "spec_example", "content_version": "version_example"}
    record = SimpleNamespace(
        stored_intent={"frame_ref": frame},
        resolved_payload={
            "component": {
                "type": "bar_chart",
                "series": [
                    {"id": "s1", "label": "Kenya", "points": [{"period": "2021", "value": 1}]}
                ],
            }
        },
        series_coordinates=[{"id": "s1", "coordinates": {}}],
        created_at=NOW,
    )
    monkeypatch.setattr(LivePresentationStore, "read_revision", lambda *_, **__: record)
    asked = []

    def unread(*args, **_):
        asked.append(args)
        if sqlstate is None:
            raise PoolTimeoutError("no free connection")
        raise pg8000.exceptions.ProgrammingError({"C": sqlstate})

    frames = LiveFrameStore(
        snapshots=SimpleNamespace(read_version_state=unread),
        artifacts=SimpleNamespace(),
        graph=None,
        reference_writer=SimpleNamespace(),
        allowances=None,
    )
    client = _client(
        store, legacy_frames=replace(legacy, store=frames), raise_server_exceptions=False
    )
    owner = install_signer(tmp_path, monkeypatch)()

    shared, own = (client.get(f"/v2/components/{NOTE}", headers=each) for each in ({}, owner))

    assert asked == [tuple(frame.values())] * 2
    expected = (503, "service_unavailable") if sqlstate is None else (500, "internal_error")
    assert {(reply.status_code, reply.json()["code"]) for reply in (shared, own)} == {expected}
    if sqlstate is None:
        assert own.headers["etag"] == own.json()["current"]
        assert "etag" not in shared.headers


def test_the_legacy_frame_export_reads_the_catalogue_in_the_worker(mapped_component, monkeypatch):
    from dfo_apis.v2 import component_render

    store, legacy = mapped_component
    catalogue = FakeCatalogue()

    def shown(**kwargs):
        assert current_catalogue() is catalogue
        assert kwargs["component_id"] == OLD and kwargs["revision"] == 2
        return ShownRows(
            columns=("stat_var", "time_period", "value", "unit"),
            rows=(("dcid:Amount_ODA", "2024", 2.0, "USD"),),
        )

    monkeypatch.setattr(component_render, "component_shown_rows", shown)
    client = _client(store, request_scope=lambda: bound_catalogue(catalogue), legacy_frames=legacy)
    response = client.get(f"/v2/components/{NOTE}")
    assert response.status_code == 200, response.text
    assert response.json()["payload"]["rows"] == [
        {
            "stat_var": "Amount_ODA",
            "time_period": "2024",
            "value": 2.0,
            "unit": "USD",
            "stat_var_label": None,
            "unit_label": "US dollars",
        }
    ]
    assert "warnings" not in response.json()

    # Nothing keeps the figures of a guest's card, which no stored version holds.
    store.heads[NOTE]["owner_kind"] = "guest"
    [warning] = client.get(f"/v2/components/{NOTE}").json()["warnings"]
    assert warning["code"] == "not_kept" and "params" not in warning
    assert not any(char.isdigit() for char in warning["detail"])
    declared = contract()["x-warning-codes"]["not_kept"]
    assert warning["severity"] == declared["severity"] == "info"


@pytest.mark.parametrize(
    ("cell_bytes", "labelled", "label_bytes", "refused", "near"),
    [
        (500_000, "country/KEN", 0, False, False),
        (500_000, "country/KEN", 130_000, False, True),
        (800_000, "country/KEN", 0, True, False),
        (500_000, "country/KEN", 400_000, True, False),
        (500_000, "Amount_ODA", 400_000, False, False),
    ],
    ids=["fits", "near-bound", "stored-over", "projected-over", "over-by-the-variable-name"],
)
def test_the_component_pass_bounds_a_saved_card_as_its_v2_read_does(
    mapped_component, monkeypatch, caplog, cell_bytes, labelled, label_bytes, refused, near
):
    """Three rows of `cell_bytes` each, whose node `labelled` has a label of `label_bytes`: the
    pass's check of a mapped v1 card refuses it past the 2 MiB row envelope exactly when the
    `/v2` read of its rows does, measured on the rows the read sends, every member but the
    variable's name included, so no JSON, CSV or Studio read of a card is refused for that name.
    A card it passes has the size of those rows, which passes `NEAR_BOUND_BYTES` only with
    labels. The component's read refused for the bound logs the card and the projected size."""
    from dfo_apis.presentation.components import component_pass
    from dfo_apis.presentation.components.row_projection import projected_rows
    from dfo_apis.presentation.components.selection import (
        ROW_ENVELOPE_BYTES,
        SelectionRejected,
        envelope_bytes,
    )
    from dfo_apis.v2 import component_render
    from dfo_apis.v2.frame_rows import served_rows

    store, legacy = mapped_component
    shown = ShownRows(
        columns=("stat_var", "financingRecipient", "time_period", "value", "unit", "note"),
        rows=tuple(
            ("dcid:Amount_ODA", "country/KEN", str(year), 1.0, "USD", "x" * cell_bytes)
            for year in (2022, 2023, 2024)
        ),
    )
    labels = SimpleNamespace(
        enrichment=SimpleNamespace(
            lookup=lambda refs, **_: {
                ref: {"label": "K" * label_bytes} if ref == labelled and label_bytes else {}
                for ref in refs
            }
        ),
        code_index=None,
        deadline=None,
    )
    runtime = SimpleNamespace(
        store=None,
        definition_deps=lambda: labels,
        settings=SimpleNamespace(definition_timeout_seconds=30),
    )
    monkeypatch.setattr(component_render, "component_shown_rows", lambda **_: shown)
    monkeypatch.setattr(component_pass, "component_shown_rows", lambda **_: shown)
    checker = component_pass.LiveComponentPass()
    monkeypatch.setattr(checker, "_presentation_store", lambda: None)
    checker._legacy_frames = SimpleNamespace(frame_store=None)
    state = {"legacy_component_id": OLD, "legacy_revision": 2}
    deps = component_pass.PassDeps(
        None, None, None, {}, legacy_draw=checker._draw_legacy, definition=labels
    )

    results: list[object] = []

    def outcome(read) -> str | None:
        try:
            results.append(read())
        except SelectionRejected as exc:
            return exc.reason
        except ProblemError as exc:
            return exc.code
        return None

    passed = outcome(
        lambda: component_pass._check_draw(
            {"kind": "table", "editing_state": state},
            SimpleNamespace(
                dataset_id="spec_example",
                version_id="version_next",
                inputs={},
                manifest=None,
                facts=facts_of(),
            ),
            deps,
        )
    )
    served = outcome(
        lambda: served_rows(
            runtime,
            legacy.rows(
                SimpleNamespace(editing_state=state),
                FrameRef(spec_id="spec_example", content_version="version_example"),
            ),
            version=None,
        )
    )

    assert (passed, served) == (
        ("limit_exceeded", "select_limit_exceeded") if refused else (None, None)
    )
    if not refused:
        size, rows = results
        assert size == envelope_bytes(rows)
        assert (size > component_pass.NEAR_BOUND_BYTES) == near

    client = _client(store, legacy_frames=legacy, enrichment=labels.enrichment)
    read = client.get(f"/v2/components/{NOTE}")
    assert read.status_code == (422 if refused else 200), read.text[:500]
    if labelled == "Amount_ODA":
        others = [
            client.get(f"/v2/components/{NOTE}?format=csv"),
            client.get(_drawing(NOTE), headers=_FIRST_PARTY),
        ]
        for sent in (read, *others):
            assert sent.status_code == 200, sent.text[:500]
            assert len(sent.content) > ROW_ENVELOPE_BYTES
    logged = [
        record.args
        for record in caplog.records
        if record.getMessage().startswith("component_rows_over_bound ")
    ]
    if refused:
        assert read.json()["code"] == "select_limit_exceeded"
    if refused and label_bytes:
        # Stored rows past the bound are refused before they are projected, without the log.
        projected = projected_rows(
            labels.enrichment,
            None,
            legacy.rows(
                SimpleNamespace(editing_state=state),
                FrameRef(spec_id="spec_example", content_version="version_example"),
            ),
            version=None,
            deadline=None,
        )
        assert logged == [
            (key_digest("component", NOTE), 3, envelope_bytes(projected), ROW_ENVELOPE_BYTES)
        ]
        assert envelope_bytes(projected) > ROW_ENVELOPE_BYTES
    else:
        assert logged == []


@pytest.mark.parametrize(
    ("failure", "status", "code"),
    [
        ("io", 503, "service_unavailable"),
        ("missing", 410, "version_expired"),
        ("presentation_busy", 503, "service_unavailable"),
        ("presentation_invalid", 500, "internal_error"),
        ("binding", 422, "binding_invalid"),
        ("release", 422, "binding_invalid"),
    ],
)
def test_mapped_read_preserves_transient_and_permanent_refusals(
    mapped_component, monkeypatch, failure, status, code
):
    from dfo_apis.presentation.store.revisions import LivePresentationStore
    from dfo_apis.presentation.store.store_errors import PresentationStoreUnavailable
    from dfo_apis.v2 import component_render
    from dfo_data_tools.assembler.core.errors import BindingInvalid, ReleaseMismatch
    from dfo_data_tools.assembler.core.ports import FrameUnavailable

    store, legacy = mapped_component
    issue = {
        "io": FrameUnavailable(reason="io", detail="Transient storage fault"),
        "missing": FrameUnavailable(reason="unknown", detail="Missing frame"),
        "presentation_busy": PresentationStoreUnavailable("Busy", sqlstate="53300"),
        "presentation_invalid": PresentationStoreUnavailable("Bad query", sqlstate="42601"),
        "binding": BindingInvalid(
            detail="Absent selected series",
            pointer="/select",
            dimension="series",
            legal_values=(),
            truncated=False,
        ),
        "release": ReleaseMismatch(catalog_version="old", detail="Old release"),
    }[failure]

    reached = False

    def refuse(*args, **kwargs):
        nonlocal reached
        reached = True
        raise issue

    if failure.startswith("presentation_"):
        monkeypatch.setattr(LivePresentationStore, "read_revision", refuse)
    else:
        monkeypatch.setattr(component_render, "component_shown_rows", refuse)
    client = _client(store, legacy_frames=legacy, raise_server_exceptions=False)
    for path, headers in ((f"/v2/components/{NOTE}", {}), (_drawing(NOTE), _FIRST_PARTY)):
        reached = False
        response = client.get(path, headers=headers)
        assert reached
        assert (response.status_code, response.json()["code"]) == (status, code)
        if status == 503:
            assert response.headers["retry-after"] == "1"


# The original card drawing the `legacy_card` projection gives, in the contract's shape.
_LEGACY_DRAWING = {
    "component_id": OLD,
    "revision": 2,
    "catalog_version": "catalogue_example",
    "stored_intent": {"type": "note_narration"},
    "resolved_payload": {
        "component_id": OLD,
        "revision": 2,
        "component": {"type": "note_narration"},
        "provenance": {"inputs": []},
    },
    "fact_summary": {
        "changed": [],
        "series": [],
        "series_cut": 0,
        "window": None,
        "unit": None,
        "change": None,
        "source_refs": None,
        "order": None,
        "defaults": [],
    },
    "period_mode": "fixed",
    "period_start": None,
    "period_end": None,
    "period_grain": None,
    "latest_periods": None,
}


@pytest.fixture
def legacy_card(monkeypatch):
    """A store whose components each have an exact original drawing, `_LEGACY_DRAWING`, drawn
    once the presentation transaction has closed. `projected` lists the component id and saved
    record of each drawing."""
    from dfo_apis.v2 import component_compatibility, components

    store = Store()
    active = []
    deadlines: list[float | RequestDeadline | None] = []

    @contextmanager
    def transaction(*, deadline: float | RequestDeadline | None = REQUEST_DEADLINE):
        deadlines.append(bounded_deadline(None) if deadline == REQUEST_DEADLINE else deadline)
        active.append(True)
        try:
            yield store
        finally:
            active.pop()

    def project(datasets, selected, record):
        assert not active
        store.projected.append((selected.id, record))
        return _LEGACY_DRAWING

    monkeypatch.setattr(store, "transaction", transaction)
    for state in store.revisions.values():
        state.update(legacy_component_id=OLD, legacy_revision=2)
    monkeypatch.setattr(component_compatibility, "current_card_projection", lambda *_: True)
    monkeypatch.setattr(component_compatibility, "read_revision_under", lambda *_, **kw: "saved")
    monkeypatch.setattr(components, "legacy_card_projection", project)
    store.deadlines = deadlines
    store.projected = []
    return store


def test_the_legacy_drawing_serves_a_public_card_to_the_tokenless_website(legacy_card):
    from dfo_apis.v2 import components

    client = _client(legacy_card)
    path = LEGACY_PATH.format(component_id=NOTE)
    started = time.monotonic()
    response = client.get(path, headers=_FIRST_PARTY)
    assert response.status_code == 200, response.text
    assert response.json() == _LEGACY_DRAWING
    assert legacy_card.projected == [(NOTE, "saved")]
    finished = time.monotonic()
    # Each presentation transaction borrows by the components timeout the read binds.
    timeout = components.PRESENTATION_COMPONENTS_TIMEOUT_SECONDS
    deadlines = legacy_card.deadlines
    assert deadlines
    assert all(d is not None and started + timeout <= d <= finished + timeout for d in deadlines), (
        deadlines
    )
    assert response.headers["cache-control"] == "no-store"
    old = client.get(
        LEGACY_PATH.format(component_id=OLD), headers=_FIRST_PARTY, follow_redirects=False
    )
    assert (old.status_code, old.json()) == (200, response.json())
    assert legacy_card.projected == [(NOTE, "saved")] * 2
    refused = client.get(path)
    assert (refused.status_code, refused.json()["code"]) == (401, "unauthenticated")


def test_the_legacy_drawing_refuses_a_private_card_even_to_its_owner(
    legacy_card, tmp_path, monkeypatch
):
    owner = install_signer(tmp_path, monkeypatch)()
    legacy_card.heads[NOTE]["published"] = False
    client = _client(legacy_card)
    path = LEGACY_PATH.format(component_id=NOTE)
    for headers in (_FIRST_PARTY, _FIRST_PARTY | owner):
        refused = client.get(path, headers=headers)
        assert (refused.status_code, refused.json()["code"]) == (404, "not_found")


def test_the_legacy_drawing_refuses_a_component_with_no_original_drawing(legacy_card, monkeypatch):
    from dfo_apis.v2 import component_compatibility

    monkeypatch.setattr(component_compatibility, "current_card_projection", lambda *_: False)
    refused = _client(legacy_card).get(LEGACY_PATH.format(component_id=NOTE), headers=_FIRST_PARTY)
    assert (refused.status_code, refused.json()["code"]) == (404, "not_found")


@pytest.mark.parametrize(
    "code", ["component_withdrawn", "version_expired", "version_replaced", "version_withdrawn"]
)
@pytest.mark.parametrize(
    ("path", "drawn_by"),
    [
        (DRAWING_PATH, "component_page.attach_drawing"),
        (LEGACY_PATH, "components.legacy_card_projection"),
    ],
    ids=["drawing", "legacy"],
)
def test_a_first_party_drawing_answers_each_410_its_operation_lists(
    legacy_card, monkeypatch, path, drawn_by, code
):
    """The conformance check on every response refuses a code the operation leaves out."""

    def refuse(*_, **__):
        raise ProblemError(code)

    if code == "component_withdrawn":
        legacy_card.heads[NOTE]["withdrawn_at"] = NOW
    else:
        monkeypatch.setattr(f"dfo_apis.v2.{drawn_by}", refuse)
    gone = _client(legacy_card).get(path.format(component_id=NOTE), headers=_FIRST_PARTY)
    assert (gone.status_code, gone.json()["code"]) == (410, code)


def test_an_owner_gets_a_withdrawal_validator_for_a_response_over_the_size_limit(
    tmp_path, monkeypatch
):
    from dfo_apis.v2 import component_page

    headers = install_signer(tmp_path, monkeypatch)
    monkeypatch.setattr(component_page, "ROW_ENVELOPE_BYTES", 10)
    client = _client(Store())
    path = f"/v2/components/{NOTE}"
    refused = client.get(path, headers=headers())
    assert refused.json()["code"] == "select_limit_exceeded"
    assert refused.headers["etag"] == refused.json()["current"]
    # A read has no body, so its problem points into none.
    assert "pointer" not in refused.json()
    assert "etag" not in client.get(path).headers


@pytest.mark.parametrize("role", ["owner", "curator"])
def test_a_writers_read_is_never_shared_and_its_problems_have_the_validator(
    tmp_path, monkeypatch, role
):
    """The tag of a caller who may write the component names its stored state, so no form of
    the read that has one is publicly cacheable, a 304 included. Every problem after the access
    check has the validator, a connection borrow that times out included. An anonymous reader's
    tag is the body digest alone, and their problems have none."""
    from dfo_apis.stores.database.errors import PoolTimeoutError
    from dfo_apis.v2 import component_page

    mint = install_signer(tmp_path, monkeypatch)
    writer = (
        mint()
        if role == "owner"
        else mint(tier="first-party", sub="curator", scope="components listed")
    )
    client = _client(Store())
    forms = [
        f"/v2/components/{component}{query}"
        for component, query in (
            (NOTE, ""),
            (NOTE, "?revision=1"),
            (NOTE, "?format=png"),
            (PAGE, "?expand=items"),
        )
    ]
    states = {}
    for form in forms:
        shared, own = client.get(form), client.get(form, headers=writer)
        assert shared.status_code == own.status_code == 200, own.text
        assert "public" in shared.headers["cache-control"] and len(shared.headers["etag"]) == 66
        states[form] = own.headers["etag"][: 1 + STATE_HEX] + '"'
        again = client.get(form, headers={**writer, "If-None-Match": own.headers["etag"]})
        assert again.status_code == 304
        for response in (own, again):
            assert len(response.headers["etag"]) == 82
            assert response.headers["cache-control"] == "no-store, no-transform"

    for error, reason in ((ProblemError, "binding_invalid"), (PoolTimeoutError, "none free")):

        def fails(*_args, _error=error, _reason=reason, **_kwargs):
            raise _error(_reason)

        monkeypatch.setattr(component_page, "attach_drawing", fails)
        for form in forms:
            refused = client.get(form, headers=writer)
            assert refused.status_code in (422, 503), refused.text
            assert refused.headers["etag"] == refused.json()["current"] == states[form]
            assert refused.headers["cache-control"] == "no-store, no-transform"
            public = client.get(form)
            assert public.status_code == refused.status_code
            assert "etag" not in public.headers and "current" not in public.json()


_EXPANDED = [(f"/v2/components/{PAGE}?expand=items", {}), (_drawing(PAGE), _FIRST_PARTY)]


@pytest.mark.parametrize(("path", "headers"), _EXPANDED, ids=["public", "drawing"])
def test_an_item_that_cannot_be_drawn_stays_an_id_with_its_problem(monkeypatch, path, headers):
    """Whatever its problem is, but for a store that does not answer, which fails the page."""
    from dfo_apis.v2 import component_page
    from dfo_apis.v2.component_render import StoreOutage

    draw = component_page.attach_drawing
    undrawable, failure = {NOTE}, ProblemError("binding_invalid")

    def draw_item(body, card, drawn, **options):
        if card.component.id in undrawable:
            raise failure
        return draw(body, card, drawn, **options)

    monkeypatch.setattr(component_page, "attach_drawing", draw_item)
    client = _client(Store())
    for code, action in (
        ("binding_invalid", "fix"),
        ("select_limit_exceeded", "fix"),
        ("capacity_exhausted", "retry"),
    ):
        failure = ProblemError(code)
        response = client.get(path, params={"expand": "items"}, headers=headers)
        assert response.status_code == 200, response.text
        first, second = response.json()["items"]
        assert first == NOTE and second["id"] == OTHER
        problem = {"pointer": "/items/0", "code": code, "action": action}
        assert response.json()["problems"] == [problem]
        assert NOTE in response.headers["cache-tag"].split(",")
        # A problem that passes is not kept for the next reader.
        private = bool(headers) or action == "retry"
        assert ("no-store" in response.headers["cache-control"]) == private

    undrawable = {NOTE, OTHER}
    response = client.get(path, params={"expand": "items"}, headers=headers)
    assert response.json()["items"] == [NOTE, OTHER]
    assert [each["pointer"] for each in response.json()["problems"]] == ["/items/0", "/items/1"]

    failure = StoreOutage("The store did not answer.")
    response = client.get(path, params={"expand": "items"}, headers=headers)
    assert (response.status_code, response.json()["code"]) == (503, "service_unavailable")


@pytest.mark.parametrize(("path", "headers"), _EXPANDED, ids=["public", "drawing"])
@pytest.mark.parametrize(
    ("column", "characters", "page_bytes", "fits"),
    [
        ("stat_var_label", 2_200_000, 8_000_000, [True, True]),
        ("provenance_label", 2_200_000, 8_000_000, [True, True]),
        ("note", 2_200_000, 8_000_000, [False, True]),
        ("note", 1_200_000, 8_000_000, [True, True]),
        ("note", 1_200_000, 1_000_000, [False, True]),
    ],
    ids=["variable-name", "source-name", "cell", "in-the-bounds", "over-the-page"],
)
def test_a_page_has_one_bound_for_an_item_and_one_for_them_all(
    monkeypatch, path, headers, column, characters, page_bytes, fits
):
    """An item over either stays an id, and the next one is drawn."""
    from dfo_apis.v2 import component_page

    draw = component_page.attach_drawing

    def draw_rows(body, card, drawn, **options):
        version = draw(body, card, drawn, **options)
        if card.component.id == NOTE:
            row = {"stat_var": "Amount_ODA", "stat_var_label": None, "time_period": "2024"}
            row |= {"value": 1.0, column: "x" * characters}
            body["payload"] = {"rows": [row]}
        return version

    monkeypatch.setattr(component_page, "attach_drawing", draw_rows)
    monkeypatch.setattr(component_page, "PAGE_DRAWING_BYTES", page_bytes)
    response = _client(Store()).get(path, params={"expand": "items"}, headers=headers)
    assert response.status_code == 200, response.text[:500]
    page = response.json()
    assert [isinstance(item, dict) for item in page["items"]] == fits
    assert [each["code"] for each in page.get("problems", ())] == (
        [] if all(fits) else ["select_limit_exceeded"]
    )


def test_key_number_selects_the_latest_valued_period_from_parquet(monkeypatch):
    from dfo_apis.v2 import component_render

    parquet = io.BytesIO()
    early = {"time_period": "2010", "value": 10, "status": None}
    latest = {"time_period": "2024", "value": 30, "status": None}
    missing = {"time_period": "2025", "value": None, "status": "missing"}
    pq.write_table(pa.Table.from_pylist([early, latest, missing]), parquet, row_group_size=1)
    parquet.seek(0)
    monkeypatch.setattr(component_render, "file_location", lambda *_: ("working", "example"))
    opened = []

    def open_file(tier, name, size):
        opened.append((tier, name, size))
        return nullcontext(parquet)

    runtime = SimpleNamespace(page_reads=PageReads(), files=SimpleNamespace(open=open_file))
    version = SimpleNamespace(files={"parquet": SimpleNamespace(bytes=123)})
    payload = component_render.stored_payload(
        runtime, version, kind="key_number", state={"select": {}}
    )
    assert payload == {"rows": [latest]}
    # The recorded size, by which a small file is read in one request.
    assert opened == [("working", "example", 123)]


def test_stored_component_cache_limits_browser_reuse_and_revalidates():
    client = _client(Store())
    path = f"/v2/components/{NOTE}"
    stored = client.get(path, params={"revision": 1})
    assert stored.status_code == 200
    assert stored.headers["cache-control"] == "public, max-age=60, s-maxage=86400, no-transform"
    checked = client.get(
        path, params={"revision": 1}, headers={"If-None-Match": stored.headers["etag"]}
    )
    assert (
        checked.status_code == 304
        and checked.headers["cache-control"] == stored.headers["cache-control"]
    )
    current = client.get(path, params={"revision": 2})
    assert current.headers["cache-control"] == client.get(path).headers["cache-control"]


def test_a_cursor_with_an_unrepresentable_utc_instant_is_refused():
    client = _client(Store())
    token = encode_page_token(
        {"mode": "listed", "created": "0001-01-01T00:00:00+01:00", "id": PAGE}
    )
    response = client.get("/v2/components", params={"listed": "true", "page_token": token})
    assert (response.status_code, response.json()["code"]) == (400, "request_invalid")


def test_csv_uses_the_selected_revision_rows_and_its_own_validator(monkeypatch):
    store = Store()
    catalogue = object()
    store.heads[NOTE]["kind"] = "table"
    variable = {"stat_var": "Amount_ODA", "stat_var_label": "Aid"}
    selected = {
        1: [{**variable, "time_period": "2020", "value": 12, "label": "Kenya, all"}],
        2: [{**variable, "time_period": "2024", "value": 27, "label": "Uganda"}],
    }

    def draw(body, card, drawn, *, runtime, legacy_frames, reads, preview=None):
        component, frozen_revision = card.component, card.frozen_revision
        # The legacy frame reader uses the bound catalogue in this worker thread.
        assert current_catalogue() is catalogue
        assert preview is None
        if component.id == NOTE and (component.current or frozen_revision):
            body["payload"] = {"rows": selected[component.revision]}
            if frozen_revision:
                assert component.revision == 1
            return "cv_" + str(component.revision) * 32
        return None

    monkeypatch.setattr("dfo_apis.v2.component_page.attach_drawing", draw)
    client = _client(store, request_scope=lambda: bound_catalogue(catalogue))
    path = f"/v2/components/{NOTE}"
    current = client.get(path)
    assert current.json()["payload"]["rows"] == selected[2]
    assert client.get(path + "?revision=1").json().get("payload") is None
    response = client.get(path + "?revision=1&format=csv")
    assert response.status_code == 200 and response.headers["content-type"].startswith("text/csv")
    assert list(csv.DictReader(io.StringIO(response.text))) == [
        {key: str(value) for key, value in selected[1][0].items()}
    ]
    assert response.headers["content-disposition"] == f'attachment; filename="{NOTE}-r1.csv"'
    assert "content-disposition" not in current.headers
    assert response.headers["etag"] != current.headers["etag"]
    assert response.headers["cache-tag"] == NOTE + ",cv_" + "1" * 32
    # Its rows carry labels read when served, so it is short-lived as the current read is.
    assert response.headers["cache-control"] == current.headers["cache-control"]
    assert (
        client.get(
            path + "?revision=1&format=csv", headers={"If-None-Match": response.headers["etag"]}
        ).status_code
        == 304
    )


def test_component_validators_name_the_identity_bytes_even_when_the_client_accepts_gzip():
    store = Store()
    store.revisions[(NOTE, 2)]["text"] = "Published component text. " * 100
    client = _client(store, gzip=True)
    for query in ("", "?revision=1", "?revision=2", "?expand=items"):
        if query == "?revision=1":
            store.revisions[(NOTE, 1)]["text"] = store.revisions[(NOTE, 2)]["text"]
        path = f"/v2/components/{NOTE}{query}"
        identity = client.get(path, headers={"Accept-Encoding": "identity"})
        accepts_gzip = client.get(path, headers={"Accept-Encoding": "gzip"})
        assert identity.status_code == accepts_gzip.status_code == 200
        assert len(identity.content) > 1024
        etag = strong_etag(identity.content)
        assert accepts_gzip.headers["etag"] == identity.headers["etag"] == etag
        assert "content-encoding" not in accepts_gzip.headers
        cached = client.get(path, headers={"Accept-Encoding": "gzip", "If-None-Match": f"W/{etag}"})
        assert (cached.status_code, cached.content, cached.headers["etag"]) == (304, b"", etag)
        expected = (
            "public, max-age=60, s-maxage=86400, no-transform"
            if query == "?revision=1"
            else "public, max-age=0, must-revalidate, s-maxage=60, no-transform"
        )
        assert cached.headers["cache-control"] == identity.headers["cache-control"] == expected
        image = f"/v2/components/{NOTE}?format=png"
        if query == "?revision=1":
            image += "&revision=1"
        assert identity.json()["links"]["image"] == image


def test_a_published_component_has_a_real_png_preview():
    client = _client(Store())
    response = client.get(f"/v2/components/{NOTE}?format=png")
    with Image.open(io.BytesIO(response.content)) as raster:
        assert raster.format == "PNG" and raster.size == (800, 420)
    assert response.headers["cache-tag"] == NOTE


def test_a_page_has_no_image():
    client = _client(Store())
    page = client.get(f"/v2/components/{PAGE}").json()
    assert "image" not in page.get("links", {})
    refused = client.get(f"/v2/components/{PAGE}?format=png")
    assert (refused.status_code, refused.json()["code"]) == (404, "not_found")


def test_a_chart_with_no_recoverable_rows_refuses_a_blank_png(monkeypatch):
    store = Store()
    store.heads[NOTE]["kind"] = "table"
    store.revisions[(NOTE, 2)]["source"] = {"dataset": "spec_" + "0" * 32}

    def no_rows(body, card, drawn, **options):
        body["payload"] = {"rows": []}

    monkeypatch.setattr("dfo_apis.v2.component_page.attach_drawing", no_rows)
    response = _client(store).get(f"/v2/components/{NOTE}?format=png")
    assert response.status_code == 422
    assert response.json()["code"] == "binding_invalid"


def test_component_sample_requires_the_verify_grant_and_excludes_private_data():
    class SampleStore(Store):
        def fetch_all(self, sql, args=()):
            assert "ORDER BY random()" in sql and "c.published AND c.withdrawn_at IS NULL" in sql
            assert args == (False, None, None, None, None, 2)
            return [
                {"id": PAGE, "kind": "page", "mode": "fixed", "created_at": NOW, "items": [NOTE]}
            ]

    principals = granting({"verify": Grant.verify})
    inner = build_v2_app(
        [RouteGroup.COMPONENTS],
        datasets=SimpleNamespace(principals=principals),
        component_store=SampleStore(),
    )
    outer = FastAPI()
    mount_v2(outer, inner)
    client = TestClient(outer)
    assert SAMPLE_PATH not in inner.openapi()["paths"]
    assert SAMPLE_PATH not in public_read_paths(inner)
    assert client.get(SAMPLE_PATH + "?limit=invalid").status_code == 401
    response = client.get(
        SAMPLE_PATH,
        params={"created_before": "9999-12-31T23:59:59-01:00"},
        headers=service_headers("verify"),
    )
    assert (response.status_code, response.json()["code"]) == (400, "request_invalid")
    response = client.get(SAMPLE_PATH + "?limit=2", headers=service_headers("verify"))
    assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
    assert response.json()["items"] == [
        {
            "id": PAGE,
            "kind": "page",
            "mode": "fixed",
            "created_at": "2026-12-17T00:00:00Z",
            "items": [NOTE],
        }
    ]


@pytest.mark.parametrize("method", ["post", "patch", "delete", "fix"])
def test_a_foreign_origin_write_is_refused_before_it_counts_in_the_write_window(
    monkeypatch, method
):
    from fastapi import FastAPI

    from dfo_apis.v2 import component_writes
    from dfo_apis.v2.problems import include_routes, install_problem_handlers

    admitted: list[str] = []

    class _Admission:
        async def admit(self, request, work_class, **kwargs):
            admitted.append(request.url.path)
            raise AssertionError("a foreign Origin reached admission")

    monkeypatch.setattr(component_writes, "_admission", lambda runtime: _Admission())
    app = FastAPI()
    install_problem_handlers(app)
    include_routes(
        app,
        component_writes.component_writes_router(
            presentation=Store,
            datasets=lambda: SimpleNamespace(),
            allowed_origins=["https://site.test"],
        ),
    )
    path = "/v2/components" if method == "post" else f"/v2/components/{NOTE}"
    if method == "fix":
        method, path = "post", f"{path}/fix"
    refused = TestClient(app).request(
        method.upper(), path, json={"kind": "note"}, headers={"Origin": "https://evil.test"}
    )
    assert (refused.status_code, refused.json()["code"]) == (403, "forbidden")
    assert admitted == []


def _writes_client(monkeypatch, runtime):
    """A client of the write routes on `runtime`, which admit every request."""
    from fastapi import FastAPI

    from dfo_apis.v2 import component_writes
    from dfo_apis.v2.problems import include_routes, install_problem_handlers

    class _Admission:
        async def admit(self, request, work_class, **kwargs):
            return SimpleNamespace(caller=None, window=None)

        async def count_call(self, caller):
            pass

    monkeypatch.setattr(component_writes, "_admission", lambda runtime: _Admission())
    app = FastAPI()
    install_problem_handlers(app)
    include_routes(
        app,
        component_writes.component_writes_router(
            presentation=Store, datasets=lambda: runtime, allowed_origins=[]
        ),
    )
    return TestClient(app)


@pytest.mark.parametrize(
    ("change", "code", "logged"),
    [
        pytest.param(
            {},
            "binding_invalid",
            "code=binding_invalid pointer=/select/intent cause=BindingInvalid "
            "raised_in=_default_category_dimension cause_pointer=/select",
            id="a-bar-over-two-places-and-two-years",
        ),
        pytest.param(
            {"select": {"intent": {"select": {"my secret": "x"}}}},
            "binding_invalid",
            "code=binding_invalid pointer=/select/intent cause=BindingInvalid "
            "raised_in=_resolve_by_bindings cause_pointer=/select/*",
            id="a-dimension-the-caller-made-up",
        ),
        pytest.param(
            {"select": {"intent": {"select": {"07700900123": "x"}}}},
            "binding_invalid",
            "code=binding_invalid pointer=/select/intent cause=BindingInvalid "
            "raised_in=_resolve_by_bindings cause_pointer=/select/*",
            id="a-phone-number-for-a-dimension",
        ),
        pytest.param(
            {"my secret": 1},
            "request_invalid",
            "code=request_invalid pointer= cause=ValidationError:{closed_by} "
            "raised_in=None cause_pointer=None",
            id="a-member-the-contract-lacks",
        ),
    ],
)
@pytest.mark.parametrize("method", ["POST", "PATCH"])
def test_a_refused_write_logs_why_without_the_callers_words(
    monkeypatch, caplog, method, change, code, logged
):
    from dfo_apis.v2 import component_edits, component_writes
    from tests.apis.presentation.components.test_chart import source

    stream, version = source(
        *((f"country/{code}", year, 1.0) for code in ("ETH", "KEN") for year in ("2023", "2024"))
    )
    runtime = SimpleNamespace(
        page_reads=PageReads(),
        request_scope=nullcontext,
        store=None,
        files=SimpleNamespace(open=lambda tier, name, size: nullcontext(stream)),
    )

    def write(*, runtime, payload, **_):
        component_edits._check_selection(runtime, version, kind="bar", state=payload)

    monkeypatch.setattr(component_writes, "_create", write)
    monkeypatch.setattr(component_writes, "_revise", write)
    client = _writes_client(monkeypatch, runtime)
    body = {
        "kind": "bar",
        "title": "my secret title",
        "source": {"dataset": version.dataset_id},
        "select": {"intent": {}},
        **change,
    }
    path = "/v2/components" if method == "POST" else f"/v2/components/{NOTE}"
    media = "application/json" if method == "POST" else "application/merge-patch+json"
    with caplog.at_level("INFO", logger=component_writes.__name__):
        refused = client.request(
            method, path, content=json.dumps(body), headers={"Content-Type": media}
        )
    assert refused.json()["code"] == code, refused.text
    (line,) = [
        record.getMessage() for record in caplog.records if record.name == component_writes.__name__
    ]
    digest = None if method == "POST" else key_digest("component", NOTE)
    # A create is closed over the members it shares with an item of a page.
    closed_by = "unevaluatedProperties" if method == "POST" else "additionalProperties"
    logged = logged.format(closed_by=closed_by)
    assert line == f"component_write_refused route={method} component_digest={digest} {logged}"
    assert "secret" not in caplog.text


def test_a_refused_withdrawal_is_logged_as_the_other_writes_are(monkeypatch, caplog):
    from dfo_apis.v2 import component_writes

    def withdraw(**_):
        raise ProblemError("precondition_required")

    monkeypatch.setattr(component_writes, "_withdraw", withdraw)
    client = _writes_client(monkeypatch, SimpleNamespace(request_scope=nullcontext))
    with caplog.at_level("INFO", logger=component_writes.__name__):
        assert client.delete(f"/v2/components/{NOTE}").status_code == 428
    digest = key_digest("component", NOTE)
    (line,) = [
        record.getMessage() for record in caplog.records if record.name == component_writes.__name__
    ]
    assert line.startswith(
        f"component_write_refused route=DELETE component_digest={digest} code=precondition_required"
    )


def test_the_origin_of_a_refusal_whose_causes_form_a_cycle_is_the_last_new_one():
    from dfo_apis.v2.component_writes import _origin

    first, second = ValueError(), KeyError()
    first.__cause__, second.__cause__ = second, first
    assert _origin(first) is second


def test_the_bound_of_a_component_leaves_out_its_description():
    from dfo_apis.v2 import component_page

    long = "x" * (component_page.ROW_ENVELOPE_BYTES + 1)
    described = component_page.json_within_bound({"description": long})
    assert described is not None and "description" in json.loads(described)
    assert component_page.json_within_bound({"title": long, "description": {}}) is None


@pytest.mark.parametrize(
    ("codes", "lead"),
    [
        (("upstream_unavailable", "dataset_unknown", "not_found"), 1),
        (("not_found", "upstream_unavailable"), 0),
        (("deadline_exceeded", "upstream_unavailable"), 0),
    ],
)
def test_a_refused_page_leads_with_a_fault_that_a_repeat_does_not_clear(codes, lead):
    """A caller told to retry would meet the item to correct again."""
    refusal = items_refused({place: ProblemError(code) for place, code in enumerate(codes)})

    assert (refusal.code, refusal.pointer) == (codes[lead], f"/items/{lead}")
    assert [item["code"] for item in refusal.params["items"]] == [*codes]


def test_each_card_of_a_page_links_a_set_aside_source_at_a_version_of_its_own_dataset(monkeypatch):
    """A card mapped from v1 can draw a version of another dataset, which its source's dataset does
    not serve, so its link names the version that its revision records. The card beside it that
    draws the same version from its own dataset is linked at that version."""
    source, drawn_from = "spec_" + "d" * 32, "spec_" + "e" * 32
    recorded, drawn = "cv_" + "a" * 32, "cv_" + "b" * 32
    heads = Store().heads

    def stored(head, component_id, **changed):
        selected = ComponentRevision.model_validate(
            heads[head] | {"id": component_id, "revision": 2} | changed
        )
        entry = RevisionEntry(
            revision=2, created_at=NOW, drawn_version=selected.drawn_version, published=True
        )
        return StoredComponent(selected, [entry], [], live=False)

    def card(place, dataset):
        read = stored(
            NOTE,
            "comp_" + "0" * 25 + place,
            kind="source",
            drawn_on=drawn,
            drawn_since=NOW,
            drawn_version=recorded,
            editing_state={"source": {"dataset": dataset}},
        )
        item = ReadPageItem(
            item_id=read.revision.id,
            item_revision=None,
            frame_spec_id=None,
            frame_content_version=None,
        )
        return PageItem(item, read)

    page = stored(PAGE, PAGE, kind="page", drawn_version=None, editing_state={})
    items = [card("3", source), card("4", drawn_from)]
    version = AnsweredVersion(
        version_id=drawn,
        dataset_id=drawn_from,
        built_at=NOW,
        read_at=NOW,
        release=None,
        release_read_at=NOW,
        facts=facts_of(series=[], series_total=0),
        files={},
        set_aside=True,
    )
    drawings = [Drawn(), Drawn(version), Drawn(version)]
    monkeypatch.setattr(component_page, "read_drawings", lambda *_, **__: (drawings, None, {}))
    monkeypatch.setattr(component_page, "set_aside_datasets", lambda _store, ids: {source} & ids)

    drawing = component_page.draw_component(
        ComponentRead(replace(page, items=[each.item for each in items]), items),
        runtime=SimpleNamespace(store=None),  # ty: ignore[invalid-argument-type]
        legacy_frames=lambda: None,
        expand=True,
    )
    body = component_page.response_body(
        drawing.body, set_aside=drawing.set_aside, drawn_datasets=drawing.drawn_datasets
    )

    assert [item["source"]["dataset"]["href"] for item in body["items"]] == [
        f"/v2/datasets/{source}/versions/{recorded}",
        f"/v2/datasets/{drawn_from}/versions/{drawn}",
    ]
