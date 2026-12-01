"""`graph_release.rebuild` over a release of the recorded slice (`tests.graph_release.recorded`)
whose DFO parts `SLICE_DECLARATIONS` built."""

from __future__ import annotations

import dataclasses
import gzip
import json
from pathlib import Path

import pytest

from graph_release.declarations import Declarations
from graph_release.dfo import build_dfo_parts, dfo_inputs
from graph_release.format import DFO, open_release
from graph_release.rebuild import rebuild_dfo_layer
from tests.graph_release.recorded import (
    SLICE_BASE_PARTIES,
    SLICE_DECLARATIONS,
    slice_platform_parts,
)
from tests.graph_release.support import build_test_release


@pytest.fixture
def source(tmp_path: Path) -> Path:
    root = tmp_path / "deployed"
    parts = slice_platform_parts()
    built = build_dfo_parts(dfo_inputs(parts, SLICE_DECLARATIONS), SLICE_BASE_PARTIES)
    build_test_release(root.as_uri(), tables=parts.tables(), blobs=built.blobs())
    return root


def _files(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def _rebuild(source: Path, dest: Path, declarations: Declarations):
    before = _files(source)
    manifest = rebuild_dfo_layer(source, dest, declarations=declarations)
    assert _files(source) == before
    opened = open_release(dest.as_uri(), local_dir=dest / "opened")
    assert opened.manifest == manifest
    return manifest, opened


def test_unchanged_declarations_reproduce_the_stored_release(source: Path, tmp_path: Path):
    stored = open_release(source.as_uri(), local_dir=tmp_path / "stored").manifest

    manifest, _ = _rebuild(source, tmp_path / "rebuilt", SLICE_DECLARATIONS)

    assert manifest.release_id == stored.release_id
    assert [(ref.name, ref.sha256) for ref in manifest.parts] == [
        (ref.name, ref.sha256) for ref in stored.parts
    ]
    assert manifest.declarations_hash == SLICE_DECLARATIONS.declarations_hash()
    # Every part is a hard link into the source, never a copy.
    for ref in manifest.parts:
        rebuilt = tmp_path / "rebuilt" / "parts" / ref.file_name
        assert rebuilt.stat().st_ino == (source / "parts" / ref.file_name).stat().st_ino


def test_a_changed_declaration_rebuilds_the_code_index(source: Path, tmp_path: Path):
    stored = open_release(source.as_uri(), local_dir=tmp_path / "stored").manifest
    crs, imputed = SLICE_DECLARATIONS.datasets
    declarations = dataclasses.replace(
        SLICE_DECLARATIONS,
        datasets=(dataclasses.replace(crs, ratio_base_axis="destination"), imputed),
    )

    manifest, opened = _rebuild(source, tmp_path / "rebuilt", declarations)

    assert manifest.release_id != stored.release_id
    assert manifest.declarations_hash == declarations.declarations_hash()
    assert [ref for ref in manifest.parts if ref.layer != DFO] == [
        ref for ref in stored.parts if ref.layer != DFO
    ]
    assert opened.blobs["declarations"] == declarations.declarations_json()
    document = json.loads(gzip.decompress(opened.blobs["code_index_blocks"]))
    assert [row.get("ratio_base_axis") for row in document["datasets"]] == ["destination", None]
    # The superseded DFO parts are not linked into the rebuilt root.
    assert sorted(p.name for p in (tmp_path / "rebuilt" / "parts").iterdir()) == sorted(
        {ref.file_name for ref in manifest.parts}
    )


def test_a_non_empty_destination_is_refused(source: Path, tmp_path: Path):
    dest = tmp_path / "rebuilt"
    dest.mkdir()
    (dest / "stale").write_text("x")

    with pytest.raises(FileExistsError):
        rebuild_dfo_layer(source, dest, declarations=SLICE_DECLARATIONS)
