"""`SeriesCache` returns exactly the table it stored, under its own key alone."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable
from pathlib import Path

import pyarrow as pa
import pytest

from dfo_data_tools.release.parts import reads, series_cache
from dfo_data_tools.release.parts.reads import (
    RAW_FINGERPRINTED_SERIES,
    RAW_SERIES,
    SERIES_SQL,
)
from dfo_data_tools.release.parts.series_cache import SeriesCache
from tests.data_tools.release.recorded import raw_inputs


@pytest.fixture
def cache(tmp_path: Path) -> SeriesCache:
    return SeriesCache(
        root_uri=tmp_path.as_uri(),
        database="projects/p/instances/i/databases/d",
        import_execution_id="wf-1",
        dc_serving_revision="dc-1",
    )


@pytest.fixture
def series() -> pa.Table:
    """The recorded series in two batches, each with its own dictionaries."""
    recorded = raw_inputs().series_summary
    half = recorded.num_rows // 2
    batches = [
        pa.RecordBatch.from_pylist(part.to_pylist(), schema=RAW_SERIES)
        for part in (recorded.slice(0, half), recorded.slice(half))
    ]
    first, second = (batch.column("variable_measured").dictionary for batch in batches)
    assert not first.equals(second)
    return pa.Table.from_batches(batches)


@pytest.mark.parametrize(
    ("changed", "sql", "schema"),
    [
        pytest.param({"database": "projects/p/instances/i/databases/e"}, None, None, id="database"),
        pytest.param({"import_execution_id": "wf-2"}, None, None, id="import"),
        pytest.param({"dc_serving_revision": "dc-2"}, None, None, id="revision"),
        pytest.param({}, f"{SERIES_SQL} ", None, id="sql"),
        pytest.param({}, None, RAW_FINGERPRINTED_SERIES, id="schema"),
    ],
)
def test_a_stored_table_answers_its_own_key_alone(cache, series, changed, sql, schema):
    cache.store(series, sql=SERIES_SQL)

    stored = cache.load(sql=SERIES_SQL, schema=RAW_SERIES)
    assert stored is not None
    assert stored.schema == series.schema
    assert stored.to_pylist() == series.to_pylist()

    other = dataclasses.replace(cache, **changed)
    assert other.load(sql=sql or SERIES_SQL, schema=schema or RAW_SERIES) is None


def _cut_after_the_first_batch(data: bytes) -> bytes:
    """A stream that Arrow reads without an error, as a shorter table, and 32 bytes in the
    digest's place."""
    source = pa.BufferReader(data)
    reader = pa.ipc.open_stream(source)
    reader.read_next_batch()
    cut = data[: source.tell()]
    assert pa.ipc.open_stream(cut).read_all().num_rows > 0
    return cut + bytes(32)


@pytest.mark.parametrize(
    "damage",
    [
        pytest.param(lambda data: b"", id="empty"),
        pytest.param(lambda data: data[:-1], id="cut"),
        pytest.param(_cut_after_the_first_batch, id="cut_between_batches"),
        pytest.param(
            lambda data: (
                data[: len(data) // 2]
                + bytes([data[len(data) // 2] ^ 1])
                + data[len(data) // 2 + 1 :]
            ),
            id="flipped_bit",
        ),
    ],
)
def test_a_damaged_object_is_a_logged_miss(cache, series, capsys, damage: Callable[[bytes], bytes]):
    cache.store(series, sql=SERIES_SQL)
    path = Path(cache.uri(sql=SERIES_SQL, schema=RAW_SERIES).removeprefix("file://"))
    path.write_bytes(damage(path.read_bytes()))
    capsys.readouterr()

    assert cache.load(sql=SERIES_SQL, schema=RAW_SERIES) is None

    event = json.loads(capsys.readouterr().out)
    assert (event["outcome"], event["reason"]) == ("miss", "unreadable")


def test_a_changed_reader_module_is_another_key(cache, series, tmp_path, monkeypatch):
    cache.store(series, sql=SERIES_SQL)
    edited = tmp_path / "edited"
    edited.mkdir()
    (edited / "reads.py").write_bytes(Path(reads.__file__).read_bytes() + b"\n# edited\n")
    monkeypatch.setattr(series_cache.resources, "files", lambda package: edited)

    assert cache.load(sql=SERIES_SQL, schema=RAW_SERIES) is None
