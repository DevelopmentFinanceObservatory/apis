"""The deployment tolerates publication gaps without installing stale document pairs."""

from __future__ import annotations

import gzip
import threading
from contextlib import contextmanager, nullcontext
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

import dfo_apis.app as api
from dfo_apis.graph import app as surface
from dfo_apis.graph import release_documents as documents
from dfo_data_tools.indexes.binding.release import (
    ServedRevisions,
    bound_release,
    current_release,
)
from dfo_data_tools.indexes.origin_catalogue.serving.service import CatalogueService
from dfo_data_tools.platform.generation.provider import GraphGeneration
from dfo_data_tools.platform.generation.source import GenerationReadResult
from dfo_data_tools.release.format import open_release
from dfo_data_tools.release.serving.service import ReleaseService
from tests.apis.app.test_warm_before_ready import skills as skills
from tests.apis.graph.conftest import GRAPH_REFRESH_HEADERS
from tests.apis.graph.test_release_documents import release as release
from tests.data_tools.indexes.origin_catalogue.support import publish_sample
from tests.data_tools.release.support import build_view_release

pytestmark = pytest.mark.usefixtures("mount_native_graph", "_register_dfo_graph_pack")


@pytest.fixture(autouse=True)
def deployed(monkeypatch, skills):
    monkeypatch.setenv("DFO_WARM_BEFORE_READY", "true")
    monkeypatch.setenv("DFO_GRAPH_SURFACE", "true")
    monkeypatch.setenv("DFO_GRAPH_COLD_ON_MISSING", "true")


@pytest.mark.parametrize("scenario", ["missing", "mismatched", "variables", "corrupt"])
def test_cold_start_only_for_absent_or_mismatched_pairs(release, monkeypatch, scenario):
    root, _, _ = release
    if scenario in {"mismatched", "variables"}:
        documents.prepare(root, current_release().loaded)()
        bundle = documents._read(root)
        if scenario == "mismatched":
            bundle.catalogue_id = "previous-build"
        else:
            import pyarrow as pa
            import pyarrow.parquet as pq

            table = pq.ParquetFile(pa.BufferReader(bundle.variables)).read()
            stream = pa.BufferOutputStream()
            pq.write_table(table.replace_schema_metadata({b"built_from": b"{}"}), stream)
            bundle.variables = stream.getvalue().to_pybytes()
        data = gzip.compress(bundle.model_dump_json().encode())
        monkeypatch.setattr(documents, "read_uri_bytes", lambda _: data)
    if scenario == "corrupt":
        monkeypatch.setattr(documents, "read_uri_bytes", lambda _: b"bad gzip")
        with pytest.raises(gzip.BadGzipFile), TestClient(api.create_v2_app()):
            pytest.fail("Ready with corrupt documents")
        return
    warm = AsyncMock()
    monkeypatch.setattr(surface, "_warm", warm)
    app = api.create_v2_app()
    with TestClient(app) as client:
        assert client.get("/readyz").status_code == 200
        warm.assert_awaited_once()
        deps = getattr(app.state, surface.GRAPH_DEPS_SLOT.name)
        assert deps.schema.stats()["entries"] == deps.dataset_usage.stats()["entries"] == 0
        assert deps.origin_usage.stats()["entries"] == 0
        assert deps.un_terms.served is None


@pytest.mark.parametrize(
    ("scenario", "follows"),
    [
        ("published", False),
        ("missing", False),
        ("catalogue-moved", False),
        ("published", True),
    ],
)
def test_swap_stages_before_drain_and_checks_recent_mixer(
    release, tmp_path, monkeypatch, scenario, follows
):
    """With the token following the release, the mixer check reads the forced poll, and the
    swap's cache clear runs before the new release's documents are seeded."""
    root, _, reader = release
    uri = (tmp_path / "catalogue").as_uri()
    catalogue = CatalogueService(artifact_uri=uri, recheck_seconds=0)
    token = "rev-a"
    now = 0.0
    guarded = threading.Event()
    entered = threading.Event()
    blocked = threading.Event()
    resume = threading.Event()

    @contextmanager
    def guard():
        guarded.set()
        entered.set()
        try:
            yield
        finally:
            guarded.clear()

    class Source:
        def read(self) -> GenerationReadResult:
            assert not guarded.is_set()
            return GenerationReadResult(token=token)

    build_view_release(root, dc_serving_revision=token)
    releases = ReleaseService(
        uri=root, local_dir=tmp_path / "local", recheck_seconds=10, clock=lambda: now
    )
    generation = GraphGeneration(
        source=Source(),
        catalogue=catalogue,
        release=ServedRevisions(releases) if follows else None,
        clock=lambda: now,
    )
    generation.refresh_now()
    old = releases.snapshot()
    documents.prepare(root, old.loaded)()
    releases.register_swap_guard(guard)
    monkeypatch.setattr(surface, "get_release_service", lambda: releases)
    monkeypatch.setattr(surface, "acquire_shared_generation", lambda **kwargs: generation)
    monkeypatch.setattr(surface, "get_catalogue_service", lambda: catalogue)
    app = api.create_v2_app()
    with TestClient(app) as client:
        token = "rev-b"
        build_view_release(root, dc_serving_revision=token, facet_scaling="1000")
        candidate = open_release(root, local_dir=tmp_path / "producer")
        if scenario != "missing":
            documents.prepare(root, candidate)()
        read = documents.read_uri_bytes

        def slow_read(path):
            blocked.set()
            assert resume.wait(10)
            return read(path)

        decode = documents.decode_variables

        def decode_before_drain(body, split_entries):
            assert not guarded.is_set()
            return decode(body, split_entries)

        monkeypatch.setattr(documents, "decode_variables", decode_before_drain)
        monkeypatch.setattr(documents, "read_uri_bytes", slow_read)
        now = 11.0
        releases.snapshot()
        try:
            assert blocked.wait(10)
            assert not entered.is_set()
            assert releases.snapshot() is old
            if scenario == "catalogue-moved":
                publish_sample(uri, build_id="build-b")
                assert catalogue.snapshot_current().build_id == "build-b"
        finally:
            resume.set()
            releases.close()
        assert entered.is_set()
        with bound_release(releases.snapshot()) if follows else nullcontext():
            assert generation.stamp().token == token
        deps = getattr(app.state, surface.GRAPH_DEPS_SLOT.name)
        if scenario == "catalogue-moved":
            assert releases.snapshot() is old
            assert deps.schema.stats()["entries"] == 0
            return
        assert releases.snapshot().release_id == candidate.manifest.release_id
        if scenario == "missing":
            assert deps.schema.stats()["entries"] == 0
            publish_sample(uri, build_id="build-b")
            assert catalogue.snapshot_current().build_id == "build-b"
        else:
            assert (
                client.get("/internal/graph/schema", headers=GRAPH_REFRESH_HEADERS).json()[
                    "generation"
                ]
                == token
            )
            assert (
                client.get(
                    "/internal/graph/schema/usage", headers=GRAPH_REFRESH_HEADERS
                ).status_code
                == 200
            )
            assert sum(reader.calls.values()) == 0
