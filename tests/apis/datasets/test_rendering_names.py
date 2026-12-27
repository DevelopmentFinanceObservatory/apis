"""Linked artifact names match the frame pairs dfo-ai recorded.

`rendering_name_vectors.json` holds names dfo-ai's data-mcp gave (`frame_materialisation
._ref_or_refusal`, `common.materialisation.frame_name.frame_ref_for`): each vector lists a
manifest's artifacts, the options data-mcp minted with, the artifact it selected and the frame
pair it named. Its artifacts cover two recorded mint manifests, a served-from-store entry built
by `render.stored_artifact_entry`, an incomplete twin, a stamped and an unstamped kinds
rendering, a cut, a groupby with an unsorted `by`, and the version's own pair.

The version writer test reads the names inserted by the repair back from SQLite.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import pytest

from dfo_apis.datasets.frames.frame_name import link_name
from dfo_apis.datasets.versions.storage.version_store import LiveVersionRecordWriter
from dfo_apis.datasets.wire.records.versions import RenderingName
from tests.apis.datasets._version_record_store import FakeVersionRecordDatasetStore

_VECTORS = json.loads(Path(__file__).with_name("rendering_name_vectors.json").read_text())[
    "vectors"
]


@pytest.mark.parametrize("vector", _VECTORS, ids=[vector["name"] for vector in _VECTORS])
def test_the_artifact_data_mcp_reads_is_named_as_data_mcp_names_its_frame(vector: dict):
    (selected,) = [
        artifact
        for artifact in vector["artifacts"]
        if artifact["artifact_digest"] == vector["selected_artifact_digest"]
    ]

    name = link_name(
        spec_id=vector["spec_id"],
        content_version=vector["content_version"],
        artifact_digest=selected["artifact_digest"],
        rendering=selected["rendering"],
        enrichment_stamp=selected.get("enrichment_stamp"),
    )

    assert name is not None
    assert (name.spec_id, name.frame_version) == (
        vector["frame"]["spec_id"],
        vector["frame"]["content_version"],
    )
    assert name.content_version == vector["content_version"]


def test_the_series_statistics_name_no_frame():
    assert (
        link_name(
            spec_id="spec_x",
            content_version="cv_x",
            artifact_digest="sha256:s",
            rendering={"statistics": "series"},
            enrichment_stamp=None,
        )
        is None
    )


def test_a_name_holds_only_the_inputs_it_was_computed_from():
    """A stamp on a file whose columns ask for no kinds is not in the name or the row, and a
    rendering named by the version's own pair holds no digest."""
    stamp = "e" * 64
    unkinded = link_name(
        spec_id="spec_x",
        content_version="cv_x",
        artifact_digest="sha256:a",
        rendering={"format": "parquet", "layout": "frame", "columns": ["unit"]},
        enrichment_stamp=stamp,
    )
    plain = link_name(
        spec_id="spec_x",
        content_version="cv_x",
        artifact_digest="sha256:b",
        rendering={"format": "parquet", "layout": "frame"},
        enrichment_stamp=stamp,
    )

    assert unkinded is not None and plain is not None
    assert (unkinded.rendering, unkinded.artifact_digest, unkinded.enrichment_stamp) == (
        {"columns": ["unit"]},
        "sha256:a",
        None,
    )
    assert (plain.frame_version, plain.rendering, plain.artifact_digest) == ("cv_x", {}, None)


def _names(version_store) -> dict[str, dict]:
    with version_store.transaction() as tx:
        rows = tx.fetch_all("SELECT * FROM datasets.rendering_name")
    return {row["frame_version"]: row for row in rows}


class _StatementRecordingStore(FakeVersionRecordDatasetStore):
    """The SQLite version store, recording each statement a transaction executes."""

    def __init__(self) -> None:
        super().__init__()
        self.executed: list[tuple[str, tuple[object, ...]]] = []

    @contextmanager
    def transaction(self, *, deadline: float | None = None):
        with super().transaction() as tx:
            execute = tx.execute

            def recording(sql: str, params: tuple[object, ...] = ()) -> None:
                self.executed.append((sql, tuple(params)))
                execute(sql, params)

            tx.execute = recording
            yield tx


def _name(frame_version: str, *, content_version: str = "cv_x") -> RenderingName:
    return RenderingName(
        spec_id="spec_x",
        frame_version=frame_version,
        content_version=content_version,
        rendering={"groupby": {"by": ["recipient"], "op": "sum"}},
        artifact_digest=f"sha256:{frame_version}",
        enrichment_stamp=None,
    )


def test_names_are_inserted_in_one_statement_in_order_under_their_versions_link_locks():
    """A repair takes the link lock of every version it names, in version order, before one
    statement inserts the names in frame order, as a link write holds its version's lock while
    it names the link. Two writers of a name then meet on the version lock first, so they
    cannot deadlock (40P01)."""
    store = _StatementRecordingStore()
    writer = LiveVersionRecordWriter(store=store, now=lambda: datetime(2026, 1, 1, tzinfo=UTC))

    writer.record_rendering_names(
        [
            _name("cv_c", content_version="cv_2"),
            _name("cv_a", content_version="cv_1"),
            _name("cv_b", content_version="cv_2"),
        ]
    )

    statements = [
        (sql, params)
        for sql, params in store.executed
        if "pg_advisory_xact_lock" in sql or "rendering_name" in sql
    ]
    *locks, (_sql, params) = statements
    assert [json.loads(str(lock_params[1])) for _sql, lock_params in locks] == [
        ["spec_x", "cv_1"],
        ["spec_x", "cv_2"],
    ]
    width = len(params) // 3
    assert [params[index * width + 1] for index in range(3)] == ["cv_a", "cv_b", "cv_c"]
    assert set(_names(store)) == {"cv_a", "cv_b", "cv_c"}
