"""The files of a measure list: its measures, their variables, and the vectors of their names.

A list is one directory. `manifest.json` counts its measures and has the SHA-256 of every
other file. `list.sqlite` has the measures, their variables and the words. The `.npy` files have one
unit vector a row, as whole numbers from -127 to 127, each beside a file of the measure every
row belongs to. `model/` has the sentence model. `build.write_measure_list` writes it all."""

from __future__ import annotations

import hashlib
import sqlite3
import threading
from collections.abc import Collection, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, ValidationError

FORMAT_VERSION: Final = 1
MANIFEST_FILE: Final = "manifest.json"
DATABASE_FILE: Final = "list.sqlite"
MODEL_DIRECTORY: Final = "model"

LARGEST_VALUE: Final = 127

SCHEMA: Final = """
CREATE TABLE measures (
    id INTEGER PRIMARY KEY, name TEXT NOT NULL, kind TEXT NOT NULL, property TEXT, value TEXT
);
CREATE TABLE places (measure INTEGER NOT NULL, dcid TEXT NOT NULL);
CREATE TABLE variables (
    measure INTEGER NOT NULL, position INTEGER NOT NULL, dcid TEXT NOT NULL,
    PRIMARY KEY (measure, position)
) WITHOUT ROWID;
CREATE TABLE broader_values (value TEXT NOT NULL, broader TEXT NOT NULL);
CREATE TABLE vocabulary (word TEXT PRIMARY KEY, uses INTEGER NOT NULL) WITHOUT ROWID;
CREATE TABLE names (word TEXT PRIMARY KEY) WITHOUT ROWID;
"""

type Kind = Literal["fact", "flow"]


class MeasureListError(ValueError):
    """The files of a measure list are missing, or do not belong together."""


class Manifest(BaseModel):
    """The contents of `manifest.json`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    format_version: int
    measures: int
    files: Mapping[str, str]
    """The SHA-256 of every other file, by its path in the directory."""


@dataclass(frozen=True, slots=True)
class Measure:
    """One measure. `property` and `value` say what its variables share, and are `None` for a
    measure found by its name alone."""

    name: str
    kind: Kind
    """`flow` is money moving or owed: aid and debt. `fact` is everything else."""
    property: str | None
    value: str | None
    places: frozenset[str] = frozenset()
    """The dcids of the countries the name mentions."""


def spoken_name(measure: Measure, name: str) -> str:
    """`name`, a name of `measure`, as the list compares it with a phrase: a `flow` measure's
    has "aid for" in front, unless it says aid already."""
    return (
        f"aid for {name}" if measure.kind == "flow" and "aid" not in name.lower().split() else name
    )


def to_whole_numbers(vectors: NDArray[np.float32]) -> NDArray[np.int8]:
    """Unit vectors as whole numbers from -127 to 127."""
    return np.round(vectors * LARGEST_VALUE).astype(np.int8)


class Vectors:
    """Unit vectors in a memory-mapped file, and the measure each belongs to."""

    def __init__(self, directory: Path, name: str) -> None:
        import simsimd

        self._distances = simsimd.cdist
        self.rows: NDArray[np.int8] = np.load(vectors_file(directory, name), mmap_mode="r")
        self.owners: NDArray[np.int32] = np.load(owners_file(directory, name))

    def likeness(self, vector: NDArray[np.int8], *, rows: int | None = None) -> NDArray[np.float32]:
        """How like each of the first `rows` vectors is to `vector`, from -1 to 1."""
        products = self._distances(vector[None], self.rows[:rows], "dot")
        return np.asarray(products)[0].astype(np.float32) / LARGEST_VALUE**2

    def best_by_measure(self, vector: NDArray[np.int8], *, measures: int) -> NDArray[np.float32]:
        """The likeness of each measure's nearest vector, or -1 for a measure with none."""
        best = np.full(measures, -1.0, np.float32)
        np.maximum.at(best, self.owners, self.likeness(vector))
        return best


def vectors_file(directory: Path, name: str) -> Path:
    """The file of the vectors `name`."""
    return directory / f"{name}.npy"


def owners_file(directory: Path, name: str) -> Path:
    """The file of the measure each vector of `name` belongs to."""
    return directory / f"{name}_owners.npy"


@dataclass(frozen=True)
class Catalogue:
    """An open measure list. A measure is named by its position in `measures`."""

    measures: tuple[Measure, ...]
    names: Vectors
    """Every name of every measure, an aid measure's as "aid for" it. Row `n` is the published
    name of measure `n`, and the other names follow the last measure's."""
    aid_names: Vectors
    """The names of the `flow` measures without "aid for"."""
    phrases: Vectors
    """Everyday ways to ask for each measure."""
    broader: Mapping[str, Collection[str]]
    """The wider values that include each value."""
    vocabulary: Mapping[str, int]
    """The words the list uses, and how often."""
    name_words: Collection[str]
    """The words that name places and organisations."""
    _database: sqlite3.Connection
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def dcids(self, measure: int) -> list[str]:
        """The dcids of the variables of `measure`, in the list's order."""
        # A connection shares its prepared statements, so two threads must not run one at once.
        with self._lock:
            rows = self._database.execute(
                "SELECT dcid FROM variables WHERE measure = ? ORDER BY position",
                (measure,),
            ).fetchall()
        return [dcid for (dcid,) in rows]


def open_catalogue(directory: Path) -> Catalogue:
    """Open the measure list in `directory`.

    Raises:
        MeasureListError: A file is missing, is not the one the manifest names, or does not fit
            the others.
    """
    manifest = _checked_manifest(directory)
    names, aid_names, phrases = (
        Vectors(directory, name) for name in ("names", "aid_names", "phrases")
    )
    _check_vectors(directory, manifest, names, aid_names, phrases)
    database = sqlite3.connect(
        f"{(directory / DATABASE_FILE).absolute().as_uri()}?mode=ro&immutable=1",
        uri=True,
        check_same_thread=False,
    )
    measures = _read_measures(database)
    if len(measures) != manifest.measures:
        raise MeasureListError(
            f"{directory}: {len(measures)} measures, and the manifest says {manifest.measures}"
        )
    bare = database.execute(
        "SELECT name FROM measures "
        "WHERE NOT EXISTS (SELECT 1 FROM variables WHERE measure = measures.id)"
    ).fetchone()
    if bare is not None:
        raise MeasureListError(f"{directory}: {bare[0]!r} has no variables")
    broader: dict[str, list[str]] = {}
    for value, wider in database.execute("SELECT value, broader FROM broader_values"):
        broader.setdefault(value, []).append(wider)
    return Catalogue(
        measures=measures,
        names=names,
        aid_names=aid_names,
        phrases=phrases,
        broader=broader,
        vocabulary=dict(database.execute("SELECT word, uses FROM vocabulary")),
        name_words=frozenset(word for (word,) in database.execute("SELECT word FROM names")),
        _database=database,
    )


def digests(directory: Path) -> dict[str, str]:
    """The SHA-256 of every file in `directory` but the manifest, by its path there."""
    files = sorted(
        file
        for file in directory.rglob("*")
        if file.is_file() and file != directory / MANIFEST_FILE
    )
    with ThreadPoolExecutor() as threads:
        found = threads.map(_digest, files)
        return {
            file.relative_to(directory).as_posix(): digest
            for file, digest in zip(files, found, strict=True)
        }


def _digest(file: Path) -> str:
    with file.open("rb") as opened:
        return hashlib.file_digest(opened, "sha256").hexdigest()


def _checked_manifest(directory: Path) -> Manifest:
    path = directory / MANIFEST_FILE
    try:
        manifest = Manifest.model_validate_json(path.read_bytes())
    except (OSError, ValidationError) as error:
        raise MeasureListError(f"{path} is missing or damaged") from error
    if manifest.format_version != FORMAT_VERSION:
        raise MeasureListError(
            f"{path}: format version {manifest.format_version}, and this code reads "
            f"{FORMAT_VERSION}"
        )
    found = digests(directory)
    differ = sorted(
        name
        for name in manifest.files.keys() | found.keys()
        if manifest.files.get(name) != found.get(name)
    )
    if differ:
        raise MeasureListError(f"{directory}: not the files of the manifest: {', '.join(differ)}")
    return manifest


def _check_vectors(directory: Path, manifest: Manifest, names: Vectors, *others: Vectors) -> None:
    width = names.rows.shape[1]
    for vectors in (names, *others):
        if (
            vectors.rows.dtype != np.int8
            or vectors.rows.shape != (len(vectors.owners), width)
            or vectors.owners.dtype != np.int32
            or not ((vectors.owners >= 0) & (vectors.owners < manifest.measures)).all()
        ):
            raise MeasureListError(f"{directory}: the vector files do not fit each other")
    if not np.array_equal(names.owners[: manifest.measures], np.arange(manifest.measures)):
        raise MeasureListError(f"{directory}: the first name vectors are not one a measure")


def _read_measures(database: sqlite3.Connection) -> tuple[Measure, ...]:
    places: dict[int, set[str]] = {}
    for measure, dcid in database.execute("SELECT measure, dcid FROM places"):
        places.setdefault(measure, set()).add(dcid)
    return tuple(
        Measure(name, kind, prop, value, frozenset(places.get(measure, ())))
        for measure, name, kind, prop, value in database.execute(
            "SELECT id, name, kind, property, value FROM measures ORDER BY id"
        )
    )
