"""One catalogue can span images with different packaged source registries."""

import gzip
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

import dfo_apis.app as api
from dfo_apis.graph import app as surface
from dfo_apis.graph import release_documents as documents
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.origin_catalogue.tables.registry import packaged_registry, registry_hash
from tests.apis.app.test_warm_before_ready import skills as skills
from tests.apis.graph.test_release_documents import release as release


@pytest.mark.usefixtures("skills", "_register_dfo_graph_pack", "mount_native_graph")
@pytest.mark.parametrize("legacy", [False, True])
def test_registry_changed_or_unknown_does_not_seed_the_old_table(
    release, monkeypatch, tmp_path, legacy
):
    root, generation, _ = release
    active = current_release()
    write = documents.prepare(root, active.loaded)
    write()
    bundle = documents._read(root)
    raw = packaged_registry().read_bytes()
    assert bundle.registry_digest == registry_hash(raw)
    if legacy:
        data = bundle.model_dump(mode="json")
        del data["registry_digest"]
        monkeypatch.setattr(
            documents, "read_uri_bytes", lambda _: gzip.compress(json.dumps(data).encode())
        )
    else:
        replacement = tmp_path / "registry.toml"
        replacement.write_bytes(raw + b"\n# new image\n")
        monkeypatch.setattr(documents, "packaged_registry", lambda: replacement)
        documents._registry_digest.cache_clear()
    try:
        with pytest.raises(documents.PairMismatch, match="source registry"):
            documents.stage(SimpleNamespace(generation=generation), active.manifest)
        monkeypatch.setenv("DFO_WARM_BEFORE_READY", "true")
        monkeypatch.setenv("DFO_WARM_COLD_FALLBACK", "true")
        monkeypatch.setenv("DFO_GRAPH_SURFACE", "true")
        warm = AsyncMock()
        monkeypatch.setattr(surface, "_warm", warm)
        with TestClient(api.create_v2_app()) as client:
            assert client.get("/readyz").status_code == 200
            warm.assert_awaited_once()
    finally:
        documents._registry_digest.cache_clear()
