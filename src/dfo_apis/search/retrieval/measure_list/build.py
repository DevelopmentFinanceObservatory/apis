"""Write a measure list from its measures, their variables and the vectors of their names."""

from __future__ import annotations

import shutil
import sqlite3
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from dfo_apis.search.retrieval.measure_list.catalogue import (
    DATABASE_FILE,
    FORMAT_VERSION,
    MANIFEST_FILE,
    MODEL_DIRECTORY,
    SCHEMA,
    Manifest,
    Measure,
    MeasureListError,
    digests,
    owners_file,
    spoken_name,
    to_whole_numbers,
    vectors_file,
)
from dfo_data_tools.indexes.origin_catalogue.tables.origins import UN_ID_PREFIX

type Embed = Callable[[Sequence[str]], NDArray[np.float32]]
"""The unit vectors of some texts, one a row, by the model the list is written with."""


@dataclass(frozen=True, slots=True)
class MeasureEntry:
    """A measure with everything the list holds about it."""

    measure: Measure
    dcids: Sequence[str]
    """The dcid of every variable of the measure, all in one Data Commons."""
    other_names: Sequence[str] = ()
    phrases: Sequence[str] = ()
    """Everyday ways to ask for it."""


def write_measure_list(
    directory: Path,
    entries: Sequence[MeasureEntry],
    *,
    embed: Embed,
    model_directory: Path,
    broader: Mapping[str, Collection[str]],
    vocabulary: Mapping[str, int],
    name_words: Iterable[str],
) -> None:
    """Write a measure list to `directory`, which must not exist.

    Args:
        directory: Where to write the list.
        entries: The measures, in the order that breaks a tie between scores.
        embed: Gives the vectors. It is called for the names, for the names of aid measures
            without "aid for", and for the phrases, in that order.
        model_directory: The files `encoder.SentenceEncoder` opens, copied into the list.
        broader: The wider values that include each value.
        vocabulary: The words the list uses, in lower case, and how often.
        name_words: Words of place and organisation names, in lower case. The lookup never
            corrects them.

    Raises:
        MeasureListError: A measure has no variables, or has variables in two Data Commons.
    """
    for entry in entries:
        commons = {dcid.startswith(UN_ID_PREFIX) for dcid in entry.dcids}
        if len(commons) != 1:
            raise MeasureListError(
                f"{entry.measure.name!r} needs variables, all in one Data Commons"
            )
    directory.mkdir(parents=True)
    _write_database(
        directory / DATABASE_FILE,
        entries,
        broader=broader,
        vocabulary=vocabulary,
        name_words=name_words,
    )
    names = [(number, entry.measure.name) for number, entry in enumerate(entries)]
    names += [(number, name) for number, entry in enumerate(entries) for name in entry.other_names]
    spoken = [(number, spoken_name(entries[number].measure, name)) for number, name in names]
    bare = [(number, name) for number, name in names if entries[number].measure.kind == "flow"]
    phrases = [(number, text) for number, entry in enumerate(entries) for text in entry.phrases]
    _write_vectors(directory, "names", spoken, embed=embed)
    _write_vectors(directory, "aid_names", bare, embed=embed)
    _write_vectors(directory, "phrases", phrases, embed=embed)
    shutil.copytree(model_directory, directory / MODEL_DIRECTORY)
    manifest = Manifest(
        format_version=FORMAT_VERSION,
        measures=len(entries),
        files=digests(directory),
    )
    (directory / MANIFEST_FILE).write_text(manifest.model_dump_json(indent=2), encoding="utf-8")


def _write_vectors(
    directory: Path, name: str, texts: Sequence[tuple[int, str]], *, embed: Embed
) -> None:
    vectors = embed([text for _, text in texts])
    if len(vectors) != len(texts):
        raise MeasureListError(f"{len(vectors)} vectors for the {len(texts)} texts of {name}")
    np.save(vectors_file(directory, name), to_whole_numbers(vectors))
    np.save(owners_file(directory, name), np.array([owner for owner, _ in texts], np.int32))


def _write_database(
    path: Path,
    entries: Sequence[MeasureEntry],
    *,
    broader: Mapping[str, Collection[str]],
    vocabulary: Mapping[str, int],
    name_words: Iterable[str],
) -> None:
    with closing(sqlite3.connect(path)) as database:
        database.executescript(SCHEMA)
        database.executemany(
            "INSERT INTO measures VALUES (?, ?, ?, ?, ?)",
            (
                (number, e.measure.name, e.measure.kind, e.measure.property, e.measure.value)
                for number, e in enumerate(entries)
            ),
        )
        database.executemany(
            "INSERT INTO places VALUES (?, ?)",
            (
                (number, dcid)
                for number, entry in enumerate(entries)
                for dcid in sorted(entry.measure.places)
            ),
        )
        database.executemany(
            "INSERT INTO variables VALUES (?, ?, ?)",
            (
                (number, position, dcid)
                for number, entry in enumerate(entries)
                for position, dcid in enumerate(entry.dcids)
            ),
        )
        database.executemany(
            "INSERT INTO broader_values VALUES (?, ?)",
            ((value, wider) for value, above in broader.items() for wider in above),
        )
        database.executemany("INSERT INTO vocabulary VALUES (?, ?)", vocabulary.items())
        database.executemany(
            "INSERT INTO names VALUES (?)", ((w,) for w in sorted(set(name_words)))
        )
        database.commit()
        database.execute("VACUUM")
