"""The mounted component views respect current visibility and saved revisions."""

from __future__ import annotations

import csv
import io
from contextlib import contextmanager, nullcontext
from datetime import UTC, datetime
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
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

    def _page_items(self, key, revision):
        assert (key, revision) == (PAGE, 1)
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

    def _entries(self, key, ceiling):
        return [
            {"revision": rev, "created_at": NOW, "drawn_version": None, "published": True}
            for cid, rev in self.revisions
            if cid == key and rev <= ceiling
        ]

    def fetch_all(self, sql, args=()):
        if "unnest(" in sql:
            if "v2_page_item" in sql:
                return [
                    {"page_id": key, **item}
                    for key, revision in zip(*args, strict=True)
                    for item in self._page_items(key, revision)
                ]
            assert "v2_component_revision" in sql
            return [
                {"component_id": key, **entry}
                for key, ceiling in zip(*args, strict=True)
                for entry in self._entries(key, ceiling)
            ]
        if "v2_page_item" in sql:
            return self._page_items(*args)
        if "COALESCE((editing_state" in sql:
            return self._entries(*args)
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


def _client(store, *, request_scope=nullcontext, legacy_frames=None):
    principals = Principals(header="x-dfo-principal", secrets=())
    settings = CallerSettings()
    runtime = SimpleNamespace(
        store=store,
        request_scope=request_scope,
        admission=Admission(
            caller_of=lambda request: v2_caller(request, principals=principals, caller=settings),
            address_of=lambda request: address_caller(request, settings),
            buckets=MinuteBuckets(clock=lambda: 0),
            ledger=lambda: SimpleNamespace(count=lambda *_, **__: None),
        ),
    )
    return TestClient(
        build_v2_app(
            [RouteGroup.COMPONENTS],
            datasets=runtime,
            component_store=store,
            legacy_frames=legacy_frames,
        ),
        raise_server_exceptions=False,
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
    assert read.headers["cache-control"] == "no-store, no-transform"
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


def test_the_old_component_id_redirects_to_the_visible_canonical_id():
    client = _client(Store())
    response = client.get(f"/v2/components/{OLD}", follow_redirects=False)
    assert response.status_code == 308
    assert response.headers["location"] == f"/v2/components/{NOTE}"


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
    monkeypatch.setattr(component_render, "pinned_version_under", lambda *_: None)
    monkeypatch.setattr(component_render, "get_version", lambda *_: None)
    monkeypatch.setattr(
        LivePresentationStore,
        "read_revision",
        lambda *_args, **_kwargs: SimpleNamespace(stored_intent={"frame_ref": frame}),
    )
    legacy = component_render.LegacyFrames(
        store=SimpleNamespace(),
        presentation=store,
        site=SimpleNamespace(public_site_url="https://example.test"),
    )
    return store, legacy


def test_the_legacy_frame_export_reads_the_catalogue_in_the_worker(mapped_component, monkeypatch):
    from dfo_apis.v2 import component_render
    from dfo_data_tools.indexes.binding.catalogue import bound_catalogue, current_catalogue

    store, legacy = mapped_component
    catalogue = object()
    parquet = pa.BufferOutputStream()
    expected = [{"time_period": "2024", "value": 2}]
    pq.write_table(pa.Table.from_pylist(expected), parquet)
    data = parquet.getvalue().to_pybytes()

    def export(**kwargs):
        assert current_catalogue() is catalogue
        assert kwargs["component_id"] == OLD and kwargs["revision"] == 2
        return SimpleNamespace(data=data)

    monkeypatch.setattr(component_render, "export_component_data", export)
    client = _client(store, request_scope=lambda: bound_catalogue(catalogue), legacy_frames=legacy)
    response = client.get(f"/v2/components/{NOTE}")
    assert response.status_code == 200, response.text
    assert response.json()["payload"]["rows"] == expected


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

    def refuse(*args, **kwargs):
        raise issue

    if failure.startswith("presentation_"):
        monkeypatch.setattr(LivePresentationStore, "read_revision", refuse)
    else:
        monkeypatch.setattr(component_render, "export_component_data", refuse)
    response = _client(store, legacy_frames=legacy).get(f"/v2/components/{NOTE}")
    assert (response.status_code, response.json()["code"]) == (status, code)
    if status == 503:
        assert response.headers["retry-after"] == "1"


def test_an_undrawable_page_item_remains_an_id_and_retryable_errors_propagate(monkeypatch):
    from dfo_apis.v2 import components
    from dfo_apis.v2.problems import ProblemError

    draw = components.attach_drawing
    failure = "binding_invalid"

    def draw_item(body, component, **options):
        if component.id == NOTE:
            raise ProblemError(failure)
        return draw(body, component, **options)

    monkeypatch.setattr(components, "attach_drawing", draw_item)
    client = _client(Store())
    path = f"/v2/components/{PAGE}?expand=items"
    for failure in ("binding_invalid", "select_limit_exceeded", "service_unavailable"):
        response = client.get(path)
        if failure == "service_unavailable":
            assert (response.status_code, response.json()["code"]) == (503, failure)
        else:
            assert response.status_code == 200, response.text
            first, second = response.json()["items"]
            assert first == NOTE and second["id"] == OTHER
            assert NOTE in response.headers["cache-tag"].split(",")


def test_key_number_selects_the_latest_valued_period_from_parquet(monkeypatch):
    from dfo_apis.v2 import component_render

    parquet = io.BytesIO()
    early = {"time_period": "2010", "value": 10, "status": None}
    latest = {"time_period": "2024", "value": 30, "status": None}
    missing = {"time_period": "2025", "value": None, "status": "missing"}
    pq.write_table(pa.Table.from_pylist([early, latest, missing]), parquet, row_group_size=1)
    parquet.seek(0)
    monkeypatch.setattr(component_render, "file_location", lambda *_: ("working", "example"))
    runtime = SimpleNamespace(
        page_reads=SimpleNamespace(holding=lambda: nullcontext(True)),
        files=SimpleNamespace(open=lambda *_: nullcontext(parquet)),
    )
    version = SimpleNamespace(files={"parquet": 1})
    assert component_render.version_rows(runtime, version, kind="key_number", select={}) == [latest]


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
    from dfo_apis.v2.versions import encode_page_token

    client = _client(Store())
    token = encode_page_token(
        {"mode": "listed", "created": "0001-01-01T00:00:00+01:00", "id": PAGE}
    )
    response = client.get("/v2/components", params={"listed": "true", "page_token": token})
    assert (response.status_code, response.json()["code"]) == (400, "request_invalid")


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
