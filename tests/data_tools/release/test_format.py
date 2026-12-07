"""Pins the release format: part round trips, the provenance split, the
manifest refusals and the download hash check."""

from __future__ import annotations

import gzip
import hashlib
import itertools
import json
import logging
import threading
from datetime import date
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pytest

from dfo_data_tools.platform.publication.uri import write_uri_bytes
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR
from dfo_data_tools.release import format as release_format
from dfo_data_tools.release.format import (
    FORMAT,
    PART_SCHEMAS,
    SERIES,
    Manifest,
    PartRef,
    ReleaseFormatError,
    compute_release_id,
    conform_part,
    join_part_files,
    manifest_uri,
    open_release,
    part_uri,
    write_part,
)
from tests.data_tools.release.support import build_test_release, sample_tables


def _rows(table: pa.Table, key: tuple[str, ...]) -> list[dict]:
    return sorted(table.to_pylist(), key=lambda row: tuple(row[k] for k in key))


@pytest.mark.parametrize("name", sorted(PART_SCHEMAS))
def test_each_part_round_trips_sorted_by_its_key(tmp_path, name):
    tables = sample_tables()
    written = {name: tables[name]} | ({"facets": tables["facets"]} if name == "series" else {})
    build_test_release(f"file://{tmp_path / 'bucket'}", tables=written)

    loaded = open_release(f"file://{tmp_path / 'bucket'}", local_dir=tmp_path / "local")

    part = PART_SCHEMAS[name]
    table = loaded.tables[name]
    assert table.schema == part.schema
    expected = _rows(tables[name].cast(_input_schema(tables[name], part)), part.key)
    if name == "series":
        for row in expected:
            row["entity3"] = None
    assert _rows(table, part.key) == expected
    for file_table in _file_tables(loaded.local_dir, loaded.manifest, name):
        assert file_table.to_pylist() == _rows(file_table, part.key)
        for column in file_table.columns:
            array = column.chunk(0)
            if pa.types.is_list(array.type):
                array = array.values
            if pa.types.is_dictionary(array.type):
                dictionary = array.dictionary.to_pylist()
                assert dictionary == sorted(dictionary)


def _input_schema(table: pa.Table, part: release_format.PartSchema) -> pa.Schema:
    # The sample's strings are plain, so compare values.
    return pa.schema(
        part.schema.field(name).with_type(_plain(part.schema.field(name).type))
        for name in table.column_names
    )


def _plain(data_type: pa.DataType) -> pa.DataType:
    if pa.types.is_dictionary(data_type):
        return pa.string()
    if data_type == pa.list_(pa.dictionary(pa.int32(), pa.string())):
        return pa.list_(pa.string())
    return data_type


def _file_tables(local_dir: Path, manifest: Manifest, name: str) -> list[pa.Table]:
    return [
        pa.ipc.open_file(pa.memory_map(str(local_dir / ref.file_name))).read_all()
        for ref in manifest.parts
        if ref.name == name
    ]


def test_blob_parts_round_trip_byte_for_byte_with_their_registered_suffix(tmp_path):
    blobs = {
        "declarations": '{"a":"é"}'.encode(),
        "code_index_blocks": gzip.compress(b'{"blocks":{}}', mtime=0),
    }
    manifest = build_test_release(f"file://{tmp_path}", tables={}, blobs=blobs)

    loaded = open_release(f"file://{tmp_path}", local_dir=tmp_path / "local")

    assert loaded.blobs == blobs
    assert {ref.name: (ref.layer, ref.suffix) for ref in manifest.parts} == {
        "declarations": ("dfo", ".json"),
        "code_index_blocks": ("dfo", ".json.gz"),
    }


def test_manifest_round_trips_through_json():
    manifest = Manifest(
        import_execution_id="execution",
        import_completed_at="2026-10-18T23:50:00+00:00",
        ingested_imports=("ImportA", "ImportB"),
        read_timestamp="2026-10-19T00:00:00+00:00",
        dc_serving_revision="revision",
        builder_code_hash="code",
        declarations_hash="declarations",
        base_un_build_id="base-un-build",
        parts=(
            PartRef(
                name="nodes",
                layer="platform",
                sha256="0" * 64,
                bytes=10,
                rows=1,
                columns=("subject_id",),
                source="spanner.node",
                produced_by_execution="execution",
            ),
        ),
        gates={"popcount_mismatch": 0},
    )

    assert Manifest.from_json(manifest.to_json()) == manifest


def test_row_order_and_dictionary_order_do_not_change_part_bytes(tmp_path):
    edges = sample_tables()["edges"].filter(pc.field("provenance") == "dc/p2")
    kwargs = {
        "name": "edges",
        "layer": "platform",
        "source": "test",
        "produced_by_execution": "e",
        "provenance": "dc/p2",
    }

    forward = write_part(edges, staging_dir=tmp_path / "a", **kwargs)
    reversed_rows = edges.take(pa.array(range(edges.num_rows - 1, -1, -1)))
    backward = write_part(
        reversed_rows.set_column(0, "subject_id", reversed_rows["subject_id"].dictionary_encode()),
        staging_dir=tmp_path / "b",
        **kwargs,
    )

    assert [part.ref.sha256 for part in forward] == [part.ref.sha256 for part in backward]


@pytest.mark.parametrize(
    ("rows_per_variable", "file_rows"),
    [(10, [100, 100, 50]), (30, [90, 90, 70]), (150, [150, 100])],
    ids=["even", "cut-back-to-a-variable-boundary", "oversized-variable-stays-whole"],
)
def test_series_splits_on_variable_boundaries_at_max_rows(
    tmp_path, monkeypatch, rows_per_variable, file_rows
):
    monkeypatch.setattr(release_format, "MAX_ROWS", 100)
    table = _series_rows(250, rows_per_variable=rows_per_variable)

    staged = write_part(
        table,
        staging_dir=tmp_path,
        name="series",
        layer="platform",
        source="test",
        produced_by_execution="e",
        provenance="dc/p1",
    )

    assert [part.ref.rows for part in staged] == file_rows
    files = [pa.ipc.open_file(pa.memory_map(str(part.path))).read_all() for part in staged]
    variables = [file["variable_measured"].to_pylist() for file in files]
    for part, values in zip(staged, variables, strict=True):
        assert part.ref.key_range == (values[0], values[-1])
    for earlier, later in itertools.pairwise(variables):
        assert earlier[-1] < later[0]
    assert [value for values in variables for value in values] == sorted(
        table["variable_measured"].to_pylist()
    )


def test_joined_files_equal_the_conformed_table_of_their_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(release_format, "MAX_ROWS", 100)
    first = _series_rows(250, rows_per_variable=30)
    second = _series_rows(120, rows_per_variable=7)
    second = second.set_column(3, "facet_id", pa.array(["f2"] * second.num_rows))
    second = second.set_column(4, "entity2", pa.array(["country/DEU", None] * 60))
    files = [
        pa.ipc.open_file(pa.memory_map(str(part.path))).read_all()
        for provenance, table in (("dc/p1", first), ("dc/p2", second))
        for part in write_part(
            table,
            staging_dir=tmp_path,
            name="series",
            layer="platform",
            source="test",
            produced_by_execution="e",
            provenance=provenance,
        )
    ]

    joined = join_part_files(files, name="series")

    assert len(files) == 5
    assert joined.equals(conform_part(pa.concat_tables(files), name="series"))
    assert join_part_files(files[:1], name="series") is files[0]


def _series_rows(rows: int, *, rows_per_variable: int) -> pa.Table:
    variables = [f"Var_{n // rows_per_variable:03d}" for n in range(rows)]
    return pa.table(
        {
            "variable_measured": variables[::-1],
            "entity1": [f"country/{n:04d}" for n in range(rows)],
            "extra_entities_id": [""] * rows,
            "facet_id": ["f1"] * rows,
            "entity2": [None] * rows,
            "observation_count": [1] * rows,
            "earliest_date": [date(2000, 1, 1)] * rows,
            "latest_date": [date(2000, 1, 1)] * rows,
            "period_mask_0": [1 << 40] * rows,
            "period_mask_1": [0] * rows,
        }
    )


def _rewrite_manifest(root: Path, release_id: str, /, **changes: object) -> None:
    path = Path(manifest_uri(f"file://{root}", release_id).removeprefix("file://"))
    payload = json.loads(path.read_bytes())
    path.write_text(json.dumps(payload | changes))


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"format": FORMAT + 1}, "format"),
        ({"format": None}, "format"),
        ({"import_execution_id": "another-execution"}, "contents give"),
    ],
    ids=["newer-format", "no-format", "contents-not-matching-release-id"],
)
def test_reader_refuses_a_manifest_it_was_not_built_for(tmp_path, changes, reason):
    manifest = build_test_release(f"file://{tmp_path}", tables={"nodes": sample_tables()["nodes"]})
    _rewrite_manifest(tmp_path, manifest.release_id, **changes)

    with pytest.raises(ReleaseFormatError, match=reason):
        open_release(f"file://{tmp_path}", local_dir=tmp_path / "local")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("sha256", "../../outside"),
        ("sha256", "A" * 64),
        ("sha256", "0" * 63),
        ("suffix", "/../../outside.arrow"),
    ],
    ids=["traversal-hash", "uppercase-hash", "short-hash", "traversal-suffix"],
)
def test_reader_refuses_a_part_whose_file_name_is_not_a_hash_and_plain_suffix(
    tmp_path, field, value
):
    root = f"file://{tmp_path}"
    manifest = build_test_release(root, tables={"nodes": sample_tables()["nodes"]})
    payload = json.loads(manifest.to_json())
    (entry,) = payload["parts"]
    payload["parts"] = [entry | {field: value}]
    # A release id consistent with the tampered entry, so only the entry is wrong.
    release_id = compute_release_id(
        part_hashes=[part["sha256"] for part in payload["parts"]],
        import_execution_id=manifest.import_execution_id,
        dc_serving_revision=manifest.dc_serving_revision,
    )
    payload["release_id"] = release_id
    write_uri_bytes(manifest_uri(root, release_id), json.dumps(payload).encode())

    with pytest.raises(ReleaseFormatError, match=field):
        open_release(root, local_dir=tmp_path / "local", release_id=release_id)
    assert not (tmp_path / "local").exists()


def test_reader_refuses_a_part_whose_bytes_do_not_match_its_hash(tmp_path):
    manifest = build_test_release(f"file://{tmp_path}", tables={"nodes": sample_tables()["nodes"]})
    (ref,) = manifest.parts
    stored = Path(part_uri(f"file://{tmp_path}", ref).removeprefix("file://"))
    stored.write_bytes(stored.read_bytes()[:-1] + b"\x00")

    with pytest.raises(ReleaseFormatError, match="SHA-256"):
        open_release(f"file://{tmp_path}", local_dir=tmp_path / "local")
    assert list((tmp_path / "local").iterdir()) == []


def test_reader_ignores_unknown_parts_and_columns_and_nulls_absent_optional_ones(tmp_path):
    """An unknown part with a suffix this reader has never seen still loads."""
    root = f"file://{tmp_path}"
    series = pa.table(
        {
            "variable_measured": pa.array(["Var_0"]).dictionary_encode(),
            "entity1": pa.array(["country/GHA"]).dictionary_encode(),
            "extra_entities_id": pa.array([""]).dictionary_encode(),
            "facet_id": pa.array(["f1"]).dictionary_encode(),
            "entity2": pa.array(["country/DEU"]).dictionary_encode(),
            "observation_count": pa.array([1], pa.uint32()),
            "earliest_date": pa.array([date(2000, 1, 1)]),
            "latest_date": pa.array([date(2000, 1, 1)]),
            "period_mask_0": pa.array([1 << 40], pa.int64()),
            "period_mask_1": pa.array([0], pa.int64()),
            "future_column": pa.array([7]),
        }
    )
    refs = [
        _publish_file(root, series, name="series"),
        _publish_file(root, pa.table({"future_column": [7]}), name="future", suffix=".parquet"),
    ]
    manifest = Manifest(
        import_execution_id="e",
        import_completed_at="t",
        ingested_imports=(),
        read_timestamp="t",
        dc_serving_revision="r",
        builder_code_hash="c",
        declarations_hash="d",
        parts=tuple(refs),
    )
    write_uri_bytes(manifest_uri(root, manifest.release_id), manifest.to_json())

    loaded = open_release(root, local_dir=tmp_path / "local", release_id=manifest.release_id)

    assert set(loaded.tables) == {"series"}
    assert loaded.tables["series"].schema == SERIES.schema
    assert loaded.tables["series"]["entity3"].to_pylist() == [None]
    assert loaded.file_names == {refs[0].file_name}
    assert {path.name for path in (tmp_path / "local").iterdir()} == {refs[0].file_name}


def _publish_file(root: str, table: pa.Table, *, name: str, suffix: str = ".arrow") -> PartRef:
    sink = pa.BufferOutputStream()
    with pa.ipc.new_file(sink, table.schema) as writer:
        writer.write_table(table)
    data = sink.getvalue().to_pybytes()
    ref = PartRef(
        name=name,
        layer="platform",
        sha256=hashlib.sha256(data).hexdigest(),
        bytes=len(data),
        rows=table.num_rows,
        columns=tuple(table.column_names),
        source="test",
        produced_by_execution="e",
        provenance="dc/p1",
        key_range=("Var_0", "Var_0"),
        suffix=suffix,
    )
    write_uri_bytes(part_uri(root, ref), data)
    return ref


def test_open_release_downloads_and_maps_only_the_named_parts(tmp_path):
    root = f"file://{tmp_path / 'bucket'}"
    manifest = build_test_release(root, tables=sample_tables(), blobs={"declarations": b'{"a":1}'})
    whole = open_release(root, local_dir=tmp_path / "whole")

    edges = open_release(root, local_dir=tmp_path / "edges", parts=("edges",))

    assert set(edges.tables) == {"edges"}
    assert edges.blobs == {}
    assert edges.tables["edges"].equals(whole.tables["edges"])
    assert {path.name for path in (tmp_path / "edges").iterdir()} == {
        ref.file_name for ref in manifest.parts if ref.name == "edges"
    }
    with pytest.raises(ValueError, match="edgez"):
        open_release(root, local_dir=tmp_path / "edges", parts=("edgez",))


def test_open_release_without_a_pointer_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        open_release(f"file://{tmp_path}", local_dir=tmp_path / "local")


def test_parts_download_side_by_side_and_map_in_manifest_order(tmp_path, monkeypatch):
    """Each download waits for the next file's download, so the files arrive last first. The
    release still maps exactly as a one-at-a-time open does."""
    root = f"file://{tmp_path / 'bucket'}"
    manifest = build_test_release(root, tables=sample_tables(), blobs={"declarations": b'{"a":1}'})
    monkeypatch.setattr(release_format, "FETCH_WORKERS", 1)
    one_at_a_time = open_release(root, local_dir=tmp_path / "sequential")

    files = list(dict.fromkeys(ref.file_name for ref in manifest.parts))
    finished = {name: threading.Event() for name in files}
    download = release_format.download_uri_to_path

    def reversed_download(uri: str, path: Path) -> None:
        name = uri.rsplit("/", 1)[-1]
        later = files[files.index(name) + 1 :]
        if later:
            assert finished[later[0]].wait(timeout=5)
        download(uri, path)
        finished[name].set()

    monkeypatch.setattr(release_format, "download_uri_to_path", reversed_download)
    monkeypatch.setattr(release_format, "FETCH_WORKERS", len(files))
    side_by_side = open_release(root, local_dir=tmp_path / "concurrent")

    assert len(files) > 2
    assert all(event.is_set() for event in finished.values())
    assert side_by_side.tables.keys() == one_at_a_time.tables.keys()
    for name, table in one_at_a_time.tables.items():
        assert side_by_side.tables[name].equals(table)
    assert side_by_side.blobs == one_at_a_time.blobs
    assert side_by_side.file_names == one_at_a_time.file_names


def test_one_part_failing_its_hash_fails_the_whole_open(tmp_path, caplog):
    root = f"file://{tmp_path / 'bucket'}"
    manifest = build_test_release(root, tables=sample_tables())
    bad = manifest.parts[len(manifest.parts) // 2]
    stored = Path(part_uri(root, bad).removeprefix("file://"))
    stored.write_bytes(stored.read_bytes()[:-1] + b"\x00")

    with (
        caplog.at_level(logging.INFO, logger=release_format.__name__),
        pytest.raises(ReleaseFormatError),
    ):
        open_release(root, local_dir=tmp_path / "local")
    failed = [
        (record.levelno, fields)
        for record in caplog.records
        if (fields := getattr(record, JSON_FIELDS_ATTR, {})).get("event")
        == "graph_release_part_failed"
    ]
    assert [(level, f["part"], f["file"], f["error"]) for level, f in failed] == [
        (logging.WARNING, bad.name, bad.file_name, "ReleaseFormatError")
    ]
    assert isinstance(failed[0][1]["duration_ms"], int)
    names = {path.name for path in (tmp_path / "local").iterdir()}
    assert bad.file_name not in names
    assert not any(name.endswith(".partial") for name in names)
