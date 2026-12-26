"""What a calculation stands on, as the store has it: the versions under it, their definitions, the
lines of each and what each reads of a spliced composite.

A build has one `StoredInputs`, which every run of it shares. `read` takes the whole lineage in one
transaction, a level at a time, and the rest is worked out from the rows once and kept. A stored
version does not change, so the answers hold for the length of the build.
"""

from __future__ import annotations

import functools
import json
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from dfo_apis.datasets.analysis.builds import lines as line_rules
from dfo_apis.datasets.analysis.builds.measure_changes import SplicedRead, combined, spliced_read
from dfo_apis.datasets.analysis.builds.tree import InputVersion
from dfo_apis.datasets.analysis.builds.variable_names import naming_of
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.v2_versions import Lineage, Naming, Version
from dfo_apis.stores.specs.derived import column_name
from dfo_apis.stores.specs.inputs import resolved_inputs
from dfo_apis.stores.specs.reader import read_stored_definitions
from dfo_apis.stores.specs.runtime import enabled_rules
from dfo_data_tools.materialise.vocabulary.continued_series import (
    ContinuedSeries,
    continued_series_of_trace,
)

if TYPE_CHECKING:
    from dfo_apis.datasets.analysis.builds.lines import Lines
    from dfo_apis.stores.database.store import DatasetStore, Transaction
    from dfo_data_tools.indexes.code_index.model.query import CodeIndex


class InputUnreadable(RuntimeError):
    """An input version's row, definition or Parquet is gone, or its bytes are not the ones its
    row records."""


@dataclass(frozen=True)
class Spliced:
    """What a version reads of each spliced composite (`reads`), through its inputs too, and
    whether the definition of a base under it is gone (`base_gone`), which then names none."""

    reads: tuple[SplicedRead, ...]
    base_gone: bool


@dataclass(kw_only=True)
class StoredInputs:
    """The versions under a calculation and their definitions, `None` for one the store lacks,
    with what follows from them alone. A version that `read` was not asked for is read when it is
    first named, with those under it."""

    store: DatasetStore
    code_index: CodeIndex | None
    versions: dict[str, Version | None] = field(default_factory=dict)
    definitions: dict[str, Mapping[str, Any] | None] = field(default_factory=dict)
    _lines: dict[tuple[str, str], Lines] = field(default_factory=dict, init=False)
    _spliced: dict[str, Spliced] = field(default_factory=dict, init=False)

    def read(self, version_ids: Iterable[str]) -> None:
        """Read `version_ids`, every version under them and the definitions of them all, in one
        transaction with one read for each level."""
        level = sorted(set(version_ids) - self.versions.keys())
        if not level:
            return
        with self.store.transaction() as tx:
            while level:
                rows = v2_versions.get_versions(tx, level)
                self.versions |= {each: rows.get(each) for each in level}
                below = {each for row in rows.values() for each in row.inputs.values()}
                level = sorted(below - self.versions.keys())
            self._read_definitions(tx, {row.dataset_id for row in self.versions.values() if row})

    def _read_definitions(self, tx: Transaction, dataset_ids: Collection[str]) -> None:
        if not (unread := sorted(set(dataset_ids) - self.definitions.keys())):
            return
        _, stored = read_stored_definitions(tx, unread)
        self.definitions |= {
            each: json.loads(stored[each].identity_bytes) if each in stored else None
            for each in unread
        }

    def version(self, version_id: str) -> Version:
        """The row of `version_id`.

        Raises:
            InputUnreadable: It has none.
        """
        self.read([version_id])
        if (found := self.versions[version_id]) is None:
            raise InputUnreadable(f"version {version_id} has no row")
        return found

    def definition(self, dataset_id: str) -> Mapping[str, Any]:
        """The stored definition of `dataset_id`.

        Raises:
            InputUnreadable: It has none.
        """
        if dataset_id not in self.definitions:
            with self.store.transaction() as tx:
                self._read_definitions(tx, [dataset_id])
        if (found := self.definitions[dataset_id]) is None:
            raise InputUnreadable(f"dataset {dataset_id} has no stored definition")
        return found

    def below(self, version: Version) -> dict[str, InputVersion]:
        """The versions that `version` was computed from, by the name of the input."""
        return {
            name: InputVersion(
                dataset_id=self.version(version_id).dataset_id, version_id=version_id
            )
            for name, version_id in version.inputs.items()
        }

    def calculation(self, version: Version) -> tuple[Mapping[str, Any], dict[str, Lines]]:
        """The definition that the derived `version` was built from, and the lines of its inputs.

        Raises:
            InputUnreadable: The definition is gone, or that of a version under it.
        """
        definition = self.definition(version.dataset_id)
        if "steps" not in definition:
            raise InputUnreadable(f"{version.dataset_id} has no derived definition")
        return definition, self.lines(self.below(version))

    def lines(self, versions: Mapping[str, InputVersion]) -> dict[str, Lines]:
        """The lines of each of `versions`, by the name of the input."""
        return {
            name: self._lines_of(version.dataset_id, version.version_id)
            for name, version in versions.items()
        }

    def _lines_of(self, dataset_id: str, version_id: str) -> Lines:
        key = dataset_id, version_id
        if key not in self._lines:
            definition = self.definition(dataset_id)
            if "steps" in definition:
                below = self.below(self.version(version_id))
                if below.keys() != definition["inputs"].keys():
                    raise InputUnreadable(f"version {version_id} lacks a recorded input")
                self._lines[key] = line_rules.output_lines(definition, self.lines(below))
            else:
                self._lines[key] = self._lines_of_base(definition)
        return self._lines[key]

    @functools.cached_property
    def _lines_of_base(self) -> Callable[[Mapping[str, Any]], Lines]:
        return _base_lines(self.code_index)

    def spliced(self, version_id: str) -> Spliced:
        """What `version_id` reads of the spliced composites (`measure_changes`)."""
        if version_id not in self._spliced:
            version = self.version(version_id)
            if version.inputs:
                below = [self.spliced(each) for each in version.inputs.values()]
                reads = [read for each in below for read in each.reads]
                gone = any(each.base_gone for each in below)
            else:
                try:
                    read, gone = spliced_read(self.definition(version.dataset_id)), False
                except InputUnreadable:
                    read, gone = None, True
                reads = [] if read is None else [read]
            self._spliced[version_id] = Spliced(combined(reads), gone)
        return self._spliced[version_id]

    def continuations(self, version_ids: Iterable[str]) -> tuple[ContinuedSeries, ...]:
        """The continuations that the base versions under `version_ids` recorded
        (`input_continuations`)."""

        def read(ids: Sequence[str]) -> dict[str, Lineage]:
            return {
                each: Lineage(
                    version_id=each,
                    has_manifest=row.manifest is not None,
                    trace=(row.manifest or {}).get("trace"),
                    inputs=row.inputs,
                )
                for each in ids
                for row in [self.version(each)]
            }

        return input_continuations(version_ids, read=read)

    def lineage(
        self, version: Naming, *, also: Collection[str]
    ) -> tuple[dict[str, Naming], dict[str, Mapping[str, Any]]]:
        """`version`, which need not be stored, and every version under it by id, with their
        definitions and those of the datasets `also`, less any that is not stored. There are no
        versions where one under it or its definition is gone (`variable_names.ReadLineage`)."""
        self.read(version.inputs.values())
        versions = {version.version_id: version}
        try:
            level = list(version.inputs.values())
            while level:
                rows = [self.version(each) for each in level if each not in versions]
                versions |= {row.version_id: naming_of(row) for row in rows}
                level = [each for row in rows for each in row.inputs.values()]
            definitions = {
                row.dataset_id: self.definition(row.dataset_id) for row in versions.values()
            }
        except InputUnreadable:
            versions, definitions = {}, {}
        others = set(also) - definitions.keys()
        if others - self.definitions.keys():
            with self.store.transaction() as tx:
                self._read_definitions(tx, others)
        return versions, definitions | {
            each: held for each in others if (held := self.definitions[each]) is not None
        }


def _base_lines(code_index: CodeIndex | None) -> Callable[[Mapping[str, Any]], Lines]:
    """The lines of a base definition. `code_index` says what a statistical variable is observed at
    (`lines.variables_between_parties`)."""
    aliases = enabled_rules().aliases
    between_parties = line_rules.variables_between_parties(code_index)

    def lines_of(definition: Mapping[str, Any]) -> Lines:
        return line_rules.base_lines(
            definition,
            between_parties=between_parties,
            name=lambda word: column_name(word, aliases),
        )

    return lines_of


def input_lines(
    tx: Transaction, definition: Mapping[str, Any], *, code_index: CodeIndex | None
) -> dict[str, Lines]:
    """The lines of each input of a `definition` that has no version yet, from the definitions of
    the datasets it names. `StoredInputs.lines` gives those of a build's versions."""
    of_base = _base_lines(code_index)
    found: dict[str, Lines] = {}

    def lines_of(dataset_id: str) -> Lines:
        if dataset_id not in found:
            _, stored = read_stored_definitions(tx, [dataset_id])
            document = json.loads(stored[dataset_id].identity_bytes)
            if "steps" in document:
                inputs = resolved_inputs(tx, document["inputs"])
                inner = {name: lines_of(_dataset_of(value)) for name, value in inputs.items()}
                found[dataset_id] = line_rules.output_lines(document, inner)
            else:
                found[dataset_id] = of_base(document)
        return found[dataset_id]

    return {name: lines_of(_dataset_of(value)) for name, value in definition["inputs"].items()}


def _dataset_of(value: Any) -> str:
    return value if isinstance(value, str) else value["dataset"]


def input_continuations(
    version_ids: Iterable[str], *, read: Callable[[Sequence[str]], Mapping[str, Lineage]]
) -> tuple[ContinuedSeries, ...]:
    """The continuations the base versions under `version_ids` recorded, each once, in input
    order: a version with a manifest by its trace (`continued_series_of_trace`), a derived one by
    the versions it read. `read` gives the lineages of a list of versions
    (`v2_versions.get_lineages`), and is called once per depth with every version first met
    there, so a tree of derived inputs costs one read per level and holds only lineages. A
    version with no row adds none."""
    found: dict[ContinuedSeries, None] = {}
    level, seen = list(dict.fromkeys(version_ids)), set[str]()
    while level:
        seen.update(level)
        rows = read(level)
        below: list[str] = []
        for version_id in level:
            if (lineage := rows.get(version_id)) is None:
                continue
            if lineage.has_manifest:
                if isinstance(lineage.trace, Mapping):
                    found.update(dict.fromkeys(continued_series_of_trace(lineage.trace)))
            else:
                below.extend(lineage.inputs[name] for name in sorted(lineage.inputs))
        level = [version_id for version_id in dict.fromkeys(below) if version_id not in seen]
    return tuple(found)


__all__ = ["InputUnreadable", "Spliced", "StoredInputs", "input_continuations", "input_lines"]
