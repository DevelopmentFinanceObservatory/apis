"""The files a v2 build writes: the canonical Parquet and the CSV of the same rows.

Each attempt writes under `{cv}/{job_id}.{attempt}/`, create-only (`NamedObjects.create`), so
no attempt overwrites another's bytes and a losing attempt's objects are orphans the working
bucket's lifecycle rule removes. The canonical Parquet is the frame as v1 stores its canonical
frame (`formats.write_canonical_frame`): one column per axis, node ids and codes, no label
column. The CSV has the same columns in the same order (`formats.write_csv`), a unit cell as
its text. Each file's size and SHA-256 come from the bytes written.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping

from dfo_frame_grammar import Frame

from dfo_apis.stores.artifacts.named import NamedObjects
from dfo_apis.stores.database.v2_versions import FileFormat, RecordedFile
from dfo_data_tools.materialise.output.formats import (
    CANONICAL_FRAME_MEDIA_TYPE,
    Rendering,
    WrittenArtifact,
    write_canonical_frame,
    write_csv,
)
from dfo_data_tools.materialise.vocabulary.progress import RowProgress

PARQUET_FILE = "canonical.parquet"
CSV_FILE = "data.csv"


def attempt_prefix(*, version_id: str, job_id: str, attempt: int) -> str:
    """The object-name prefix every file of one build attempt shares."""
    return f"{version_id}/{job_id}.{attempt}/"


def write_version_files(
    frame_chunks: Callable[[], Iterator[Frame]],
    *,
    version_id: str,
    job_id: str,
    attempt: int,
    objects: NamedObjects,
    progress: RowProgress | None = None,
) -> Mapping[FileFormat, RecordedFile]:
    """Write the canonical Parquet, then the CSV, of the frame `frame_chunks` yields, under
    the attempt's prefix, and return each file's object name, size and SHA-256. A cancelled
    `progress` stops the writes between files (`MaterialisationCancelled`)."""
    prefix = attempt_prefix(version_id=version_id, job_id=job_id, attempt=attempt)
    files: dict[FileFormat, RecordedFile] = {}
    name = prefix + PARQUET_FILE
    with objects.create(name, content_type=CANONICAL_FRAME_MEDIA_TYPE) as sink:
        written = write_canonical_frame(frame_chunks(), sink=sink)
    files["parquet"] = _recorded(name, written)
    if progress is not None:
        progress.raise_if_cancelled()
    name = prefix + CSV_FILE
    with objects.create(name, content_type="text/csv") as sink:
        written = write_csv(frame_chunks(), rendering=Rendering(), sink=sink)
    files["csv"] = _recorded(name, written)
    return files


def _recorded(object_name: str, written: WrittenArtifact) -> RecordedFile:
    return RecordedFile(
        object_name=object_name,
        bytes=written.size_bytes,
        sha256=written.digest.removeprefix("sha256:"),
    )


__all__ = ["CSV_FILE", "PARQUET_FILE", "attempt_prefix", "write_version_files"]
