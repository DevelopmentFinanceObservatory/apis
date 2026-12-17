"""The mounted component views respect current visibility and saved revisions."""

from __future__ import annotations

import csv
import io
from contextlib import contextmanager
from datetime import UTC, datetime
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from dfo_apis.datasets.admission.principals import Grant, Principals
from dfo_apis.v2.callers import address_caller, v2_caller
from dfo_apis.v2.components import SAMPLE_PATH
from dfo_apis.v2.limits.admission import Admission
from dfo_apis.v2.limits.minute import MinuteBuckets
from dfo_apis.v2.mount import RouteGroup, build_v2_app, mount_v2, public_read_paths
from dfo_data_tools.platform.runtime.config import CallerSettings
from tests.apis.v2.token_support import install_signer

NOTE = "comp_" + "0" * 25 + "1"
PAGE = "comp_" + "0" * 25 + "2"
OTHER = "comp_" + "0" * 25 + "3"
OLD = "cmp_" + "0" * 25 + "1"
NOW = datetime(2026, 12, 17, tzinfo=UTC)


class Store:
    def __init__(self):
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
    def transaction(self):
        yield self

    def fetch_one(self, sql, args=()):
        if "v2_component_map" in sql:
            return {"id": NOTE, "authority": "v2"} if args == (OLD,) else None
        assert "v2_component_revision" in sql, sql
        revision, key = args
        head = self.heads.get(key)
        if head is None:
            return None
        revision = revision or head["current_revision"]
        editing = self.revisions.get((key, revision))
        return (
            None
            if editing is None
            else {
                **head,
                "revision": revision,
                "editing_state": editing,
                "drawn_version": None,
            }
        )

    def fetch_all(self, sql, args=()):
        if "v2_page_item" in sql:
            assert args == (PAGE, 1)
            return [
                {
                    "item_id": NOTE,
                    "item_revision": 1,
                    "frame_spec_id": None,
                    "frame_content_version": None,
                },
                {
                    "item_id": OTHER,
                    "item_revision": None,
                    "frame_spec_id": None,
                    "frame_content_version": None,
                },
            ]
        if "COALESCE((editing_state" in sql:
            key, ceiling = args
            return [
                {"revision": rev, "created_at": NOW, "drawn_version": None, "published": True}
                for cid, rev in self.revisions
                if cid == key and rev <= ceiling
            ]
        assert "c.withdrawn_at IS NULL" in sql, sql
        if "c.owner_kind" in sql:
            candidates = [key for key, head in self.heads.items() if head["owner"] == args[1]]
        else:
            candidates = [key for key, head in self.heads.items() if head["listed"]]
        if "c.created_at <" in sql:
            candidates = [key for key in candidates if key > args[-2]]
        return [
            self.fetch_one("v2_component_revision", (None, key)) for key in candidates[: args[-1]]
        ]


def _client(store):
    principals = Principals(header="x-dfo-principal", secrets=())
    settings = CallerSettings()
    runtime = SimpleNamespace(
        admission=Admission(
            caller_of=lambda request: v2_caller(request, principals=principals, caller=settings),
            address_of=lambda request: address_caller(request, settings),
            buckets=MinuteBuckets(clock=lambda: 0),
            ledger=lambda: SimpleNamespace(count=lambda *_, **__: None),
        ),
    )
    return TestClient(
        build_v2_app([RouteGroup.COMPONENTS], datasets=runtime, component_store=store)
    )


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

    assert client.get(f"{path}?view=legacy", headers=headers()).status_code == 404
    assert client.get(f"{path}?view=legacy&format=csv").json()["code"] == "request_invalid"
    assert client.get(f"{path}?view=legacy&expand=items").json()["code"] == "request_invalid"
    read = client.get(path, headers=headers())
    assert read.status_code == 200, read.text
    assert read.headers["cache-control"] == "no-store"
    assert read.headers["etag"].startswith('"')
    assert read.headers["cache-tag"] == NOTE
    assert read.headers["x-ratelimit-limit"] == "120"
    assert "owner" not in read.json()


def test_mounted_component_reads_share_the_class_page_capacity(monkeypatch):
    from contextlib import ExitStack

    from dfo_apis.datasets.admission.classes import PAGE_LIMIT, WorkClass
    from dfo_apis.v2.callers import Tier

    monkeypatch.setenv("DFO_ADMISSION", "classes")
    with _client(Store()) as client:
        path = f"/v2/components/{NOTE}"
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

    store.heads[NOTE].update(published=True, withdrawn_at=NOW)
    assert client.get(path).json()["items"][0] == NOTE
    assert client.get(f"/v2/components/{NOTE}").status_code == 410


def test_owner_and_listed_queries_are_exclusive_and_the_mount_has_no_writes(tmp_path, monkeypatch):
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
    assert client.post(path, json={}).status_code == 405


def test_the_old_component_id_redirects_to_the_visible_canonical_id():
    client = _client(Store())
    response = client.get(f"/v2/components/{OLD}", follow_redirects=False)
    assert response.status_code == 308
    assert response.headers["location"] == f"/v2/components/{NOTE}"


def test_csv_uses_the_selected_revision_rows_and_its_own_validator(monkeypatch):
    store = Store()
    store.heads[NOTE]["kind"] = "table"
    selected = {
        1: [{"period": "2020", "value": 12, "label": "Kenya, all"}],
        2: [{"period": "2024", "value": 27, "label": "Uganda"}],
    }

    def draw(body, component, *, runtime, legacy_frames, saved=None):
        if component.id == NOTE and (component.current or saved is not None):
            body["payload"] = {"rows": selected[component.revision]}
            if saved is not None:
                assert saved.item_revision == 1
            return "cv_" + str(component.revision) * 32
        return None

    monkeypatch.setattr("dfo_apis.v2.components.attach_drawing", draw)
    client = _client(store)
    path = f"/v2/components/{NOTE}"
    current = client.get(path)
    assert current.json()["payload"]["rows"] == selected[2]
    assert client.get(path + "?revision=1").json().get("payload") is None
    response = client.get(path + "?revision=1&format=csv")
    assert response.status_code == 200 and response.headers["content-type"].startswith("text/csv")
    assert list(csv.DictReader(io.StringIO(response.text))) == [
        {key: str(value) for key, value in selected[1][0].items()}
    ]
    assert response.headers["etag"] != current.headers["etag"]
    assert response.headers["cache-tag"] == NOTE + ",cv_" + "1" * 32
    assert (
        client.get(
            path + "?revision=1&format=csv", headers={"If-None-Match": response.headers["etag"]}
        ).status_code
        == 304
    )


def test_a_published_component_has_a_real_png_preview():
    client = _client(Store())
    response = client.get(f"/v2/components/{NOTE}?format=png")
    with Image.open(io.BytesIO(response.content)) as raster:
        assert raster.format == "PNG" and raster.size == (800, 420)
    assert response.headers["cache-tag"] == NOTE


def test_component_sample_requires_the_verify_grant_and_excludes_private_data():
    class SampleStore(Store):
        def fetch_all(self, sql, args=()):
            assert "ORDER BY random()" in sql and "c.published AND c.withdrawn_at IS NULL" in sql
            assert args == (False, None, None, None, None, 2)
            return [
                {"id": PAGE, "kind": "page", "mode": "fixed", "created_at": NOW, "items": [NOTE]}
            ]

    principals = Principals(header="x-dfo-principal", secrets=(("verify", Grant.verify),))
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
    assert client.get(SAMPLE_PATH + "?limit=invalid").status_code == 403
    response = client.get(SAMPLE_PATH + "?limit=2", headers={"x-dfo-principal": "verify"})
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
