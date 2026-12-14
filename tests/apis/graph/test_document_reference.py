"""Deployment discovers the actual key, including on an idempotent backfill."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from dfo_apis.graph.doors import release_documents as documents
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.binding.release import current_release
from tests.apis.graph.test_release_documents import release as release


@pytest.mark.usefixtures("_register_dfo_graph_pack")
def test_backfill_publishes_actual_key_after_bundle(release, tmp_path):
    root, _, _ = release
    active = current_release()
    write = documents.prepare(root, active.loaded)
    folder = tmp_path / "releases" / "graph-documents-v1" / "refs" / active.release_id
    assert not folder.exists()
    write()
    write()
    (ref,) = folder.glob(f"{current_catalogue().build_id}/*.json")
    target = tmp_path / "releases" / json.loads(ref.read_text())["document"]
    assert target.is_file()
    assert target.as_uri() == documents._uri(root)


@pytest.mark.parametrize(("enabled", "variant"), [(True, "un"), (False, "base")])
def test_conflicting_reference_cannot_silently_redirect_a_pair(tmp_path: Path, enabled, variant):
    root = tmp_path.as_uri()
    cat = SimpleNamespace(build_id="b1", un_system_enabled=enabled)
    documents._publish_reference(root, release_id="r1", catalogue=cat, uri=f"{root}/first")
    ref = tmp_path / "graph-documents-v1" / "refs" / "r1" / "b1" / f"{variant}.json"
    assert json.loads(ref.read_text()) == {"document": "first"}
    with pytest.raises(ValueError, match="conflicts"):
        documents._publish_reference(root, release_id="r1", catalogue=cat, uri=f"{root}/second")
