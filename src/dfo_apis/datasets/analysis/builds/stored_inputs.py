"""What a calculation stands on, as the store has it: the versions under it, their definitions,
the lines of each, the variables each has data for and what each reads of a spliced composite.

A build has one `StoredInputs`, which every run of it shares. `read` takes the whole lineage in
one transaction, a level at a time, and the rest is worked out from the rows once and kept. A
stored version does not change, so the answers hold for the length of the build.
`StoredInputs.under` walks the versions under one version. Questions about all of them go over that
walk.
"""

from __future__ import annotations

import functools
import json
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from dfo_analysis_engine.definition import lines as line_rules
from dfo_analysis_engine.kernel.memberships import AtOneDate
from dfo_analysis_engine.run.evaluate import Evaluation
from dfo_apis.datasets.analysis.builds import base_definitions
from dfo_apis.datasets.analysis.builds.measure_changes import (
    MeasuresMixed,
    SplicedRead,
    combined,
    measures_mixed,
    spliced_read,
)
from dfo_apis.datasets.analysis.builds.tree import InputVersion, input_read, is_difference
from dfo_apis.datasets.analysis.builds.variable_names import naming_of, resolved_variables
from dfo_apis.datasets.analysis.runner.requests import AnalysisTooLarge
from dfo_apis.datasets.frames.groupby import bare_dcid
from dfo_apis.datasets.versions.manifests.contributors import recorded_contributors
from dfo_apis.stores.database import dataset_blocks, v2_versions
from dfo_apis.stores.database.v2_versions import Lineage, Naming, Version
from dfo_apis.stores.dataset_records.trace_sources import source_refs_of
from dfo_apis.stores.specs.definition import ROLES
from dfo_apis.stores.specs.derived import column_name
from dfo_apis.stores.specs.inputs import resolved_inputs
from dfo_apis.stores.specs.reader import read_stored_definitions
from dfo_apis.stores.specs.runtime import enabled_rules
from dfo_data_tools.indexes.code_index.model.series_relations import at_one_date
from dfo_data_tools.indexes.code_index.model.types import CompositeDeclaration
from dfo_data_tools.indexes.code_index.views.additivity import (
    additive_across_entities,
    stat_var_five_tuples,
)
from dfo_data_tools.materialise.vocabulary.continued_series import (
    ContinuedSeries,
    continued_series_of_trace,
)
from dfo_data_tools.materialise.vocabulary.trace import stated_five_tuples

if TYPE_CHECKING:
    from dfo_analysis_engine.definition.lines import Lines
    from dfo_apis.stores.database.store import DatasetStore, Transaction
    from dfo_data_tools.indexes.code_index.model.query import CodeIndex


class InputUnreadable(RuntimeError):
    """An input version's row, definition or Parquet is gone, or its bytes are not the ones its
    row records."""


@dataclass(frozen=True)
class Spliced:
    """What a version reads of each spliced composite (`reads`), through its inputs too.
    `base_gone` says that the definition of a base under it is gone. Such a base names no
    composite."""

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
    _under: dict[str, tuple[Version, ...]] = field(default_factory=dict, init=False)
    # The base each derived version has the rows of (`rows_of`), `None` where of none.
    _bases: dict[str, Version | None] = field(default_factory=dict, init=False)
    _contributors: dict[str, Mapping[str, None]] = field(default_factory=dict, init=False)

    def read(
        self,
        version_ids: Iterable[str],
        *,
        max_versions: int | None = None,
        deadline: float | None = None,
    ) -> None:
        """Read `version_ids`, every version under them and the definitions of them all, in one
        transaction with one read for each level."""
        level = sorted(set(version_ids) - self.versions.keys())
        if not level:
            return
        transaction = (
            self.store.transaction()
            if deadline is None
            else self.store.transaction(deadline=deadline)
        )
        with transaction as tx:
            while level:
                count = len(self.versions) + len(level)
                if max_versions is not None and count > max_versions:
                    raise AnalysisTooLarge(
                        ceiling_kind="analysis_nodes", count=count, cap=max_versions
                    )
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
                lines = self._lines_of_base(definition)
                self._lines[key] = replace(lines, wholes=self._wholes_of(version_id, lines))
        return self._lines[key]

    @functools.cached_property
    def _lines_of_base(self) -> Callable[[Mapping[str, Any]], Lines]:
        return _base_lines(base_definitions.variables_between_parties(self.code_index))

    def _wholes_of(self, version_id: str, lines: Lines) -> dict[str, str | None]:
        """`Lines.wholes` of the base version `version_id`, whose definition gives `lines`: the party
        columns that name whose whole its ratios are of. It is empty where its values are not known
        to be ratios, and otherwise has values that do not add up over its parties
        (`additive_across_entities`): percentages, rates, means, or a variable with a denominator.

        A ratio between two parties is of the whole of one of them, the side that its datasets
        declare (`DatasetDeclaration.ratio_base_axis`), those of its components for a composite. Where they declare none, it can be of the
        whole of any party that `lines` name."""
        if self.code_index is None:
            return {}
        version = self.version(version_id)
        manifest: Mapping[str, Any] = version.manifest or {}
        trace, profile = manifest.get("trace"), manifest.get("output_profile")
        definition = manifest.get("definition")
        if not (
            isinstance(trace, Mapping)
            and isinstance(profile, Mapping)
            and isinstance(definition, Mapping)
        ):
            return {}
        five_tuples = stat_var_five_tuples(
            self.code_index,
            resolved_variables(version),
            identity=definition.get("identity"),
            stated=stated_five_tuples(trace.get("resolved_stat_vars") or ()),
        )
        facets = trace.get("facets") or ()
        units = {
            entry["ref"] for entry in facets if entry["axis"] == "unit" and entry["ref"] is not None
        }
        if additive_across_entities(five_tuples, units=units) is not False:
            return {}
        several = {
            line_rules.column_word(column["name"])
            for column in profile["columns"]
            if (column["distinct"] or 0) > 1
        }
        wholes = {
            word: member
            for word, member in {**dict.fromkeys(several), **lines.members}.items()
            if word in line_rules.PARTY_WORDS
        }
        declared = [
            self.code_index.datasets.get(self.code_index.dataset_of(ref))
            for ref in source_refs_of(trace)
        ]
        axes = {None if dataset is None else dataset.ratio_base_axis for dataset in declared}
        axis = axes.pop() if len(axes) == 1 else None
        divided = all(
            each is not None
            and (each.measurement_denominator is not None or each.denominator_unresolved)
            for each in five_tuples
        )
        if axis is None or not divided or (side := ROLES[axis]) not in lines.names:
            return wholes
        return {word: member for word, member in wholes.items() if word == side}

    def under(self, version_id: str) -> tuple[Version, ...]:
        """`version_id` and every version it was computed from, each once: a version before those
        under it, and its inputs in the order of their ids."""
        if version_id not in self._under:
            version = self.version(version_id)
            found = {version_id: version}
            for each in sorted(set(version.inputs.values())):
                found |= {
                    row.version_id: row for row in self.under(each) if row.version_id not in found
                }
            self._under[version_id] = tuple(found.values())
        return self._under[version_id]

    def variables_under(self, version_id: str) -> frozenset[str]:
        """The statistical variables, as bare dcids, that the version `version_id` resolved to, and
        those of the versions it was computed from."""
        return frozenset(
            bare_dcid(variable)
            for version in self.under(version_id)
            for variable in resolved_variables(version)
        )

    def has_step(self, version_id: str, such: Callable[[Mapping[str, Any]], bool]) -> bool:
        """Whether a step of `version_id`, or of a calculation it is made from, is `such`."""
        return any(
            such(step)
            for version in self.under(version_id)
            if version.inputs
            for step in self.definition(version.dataset_id)["steps"]
        )

    def steps_of(self, dataset_id: str) -> Sequence[Mapping[str, Any]] | None:
        """The steps of the derived `dataset_id`, `None` where its definition is gone."""
        try:
            return self.definition(dataset_id).get("steps")
        except InputUnreadable:
            return None

    def subtracts(self, version_id: str) -> bool:
        """Whether `version_id` is computed through a difference or a growth, its inputs included,
        or a definition cannot be read to tell."""

        def takes_away(version: Version) -> bool:
            try:
                definition, _ = self.calculation(version)
            except InputUnreadable:
                return True
            return any(map(is_difference, definition["steps"]))

        return any(takes_away(version) for version in self.under(version_id) if version.inputs)

    def held_at_one_date(self, versions: Mapping[str, InputVersion]) -> frozenset[str]:
        """The inputs among `versions` with a variable whose amounts are held at one date, such as a
        debt or a population. The variables of every version under an input count. Empty without a
        code index."""
        if self.code_index is None:
            return frozenset()
        kind = functools.partial(at_one_date, index=self.code_index)
        return frozenset(
            name
            for name, each in versions.items()
            if any(
                kind(variable) in (AtOneDate.MONEY, AtOneDate.PEOPLE)
                for version in self.under(each.version_id)
                for variable in resolved_variables(version)
            )
        )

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

    def may_mix(self, version_ids: Collection[str]) -> list[CompositeDeclaration]:
        """The spliced composites whose measures a value over `version_ids` can mix: those they
        read several measures of between them. A base whose definition is gone can read any measure
        of a composite that another base names, so each of those counts. Where no base names one,
        there is none to check."""
        spliced = [self.spliced(each) for each in version_ids]
        reads = combined(read for each in spliced for read in each.reads)
        gone = any(each.base_gone for each in spliced)
        return [read.composite for read in reads if gone or read.mixes]

    def measures_mixed(
        self, evaluation: Evaluation, versions: Mapping[str, InputVersion]
    ) -> list[MeasuresMixed]:
        """What the values of `evaluation`, over `versions`, mix of the measures of a spliced
        composite (`measure_changes.measures_mixed`), with the names of the inputs made from it."""
        inputs: dict[str, list[str]] = {}
        for name, version in versions.items():
            for each in self.spliced(version.version_id).reads:
                inputs.setdefault(each.composite.provenance, []).append(name)
        mixed = measures_mixed(
            evaluation.amounts,
            frame=evaluation.frame,
            composites=self.may_mix([version.version_id for version in versions.values()]),
        )
        return [replace(each, inputs=tuple(inputs[each.composite.provenance])) for each in mixed]

    def rows_of(self, version: Version) -> Version | None:
        """The base whose rows `version` has, each as stored: itself, or the one its `filter` steps
        read. `None` for any other result, and for a `filter` on `value`, whose rows are not those
        of a sum over the variables (`tree.value_filtered_inputs`)."""
        if not version.inputs:
            return version
        if version.version_id not in self._bases:
            self._bases[version.version_id] = self._filtered(version)
        return self._bases[version.version_id]

    def _filtered(self, version: Version) -> Version | None:
        try:
            inputs = self.below(version)
            definition, lines = self.calculation(version)
        except InputUnreadable:
            return None
        steps = definition["steps"]
        if len(inputs) > 1 or any(
            step["op"] != "filter" or step["where"]["column"] == line_rules.VALUE for step in steps
        ):
            return None
        [name] = inputs
        # A base whose lines keep a code is read summed, under a name of its own.
        if input_read(definition, name, versions=inputs, lines=lines).groupby is not None:
            return None
        return self.rows_of(self.version(inputs[name].version_id))

    def several_variables(self, version: Version) -> bool:
        """Whether `version` has the rows of a base with data for two or more statistical
        variables."""
        base = self.rows_of(version)
        return base is not None and len(self.contributors(base)) > 1

    def contributors(self, version: Version) -> Mapping[str, None]:
        """The bare statistical variables the records of the base `version` count data for."""
        if version.version_id not in self._contributors:
            trace = (version.manifest or {}).get("trace")
            refs = recorded_contributors(trace) if isinstance(trace, Mapping) else None
            self._contributors[version.version_id] = dict.fromkeys(map(bare_dcid, refs or ()))
        return self._contributors[version.version_id]

    def counted_in(self, dataset_id: str) -> frozenset[str]:
        """The variables that the versions read of `dataset_id` count data for."""
        return frozenset(
            variable
            for version in list(self.versions.values())
            if version and version.dataset_id == dataset_id
            if (base := self.rows_of(version)) is not None
            for variable in self.contributors(base)
        )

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


def _base_lines(
    between_parties: Callable[[str], bool],
) -> Callable[[Mapping[str, Any]], Lines]:
    """The lines of a base definition. `between_parties` says what a statistical variable is
    observed at (`base_definitions.variables_between_parties`)."""
    aliases = enabled_rules().aliases
    return functools.partial(
        base_definitions.base_lines,
        between_parties=between_parties,
        name=lambda word: column_name(word, aliases),
    )


@dataclass(frozen=True)
class DatasetLines:
    """What a calculation over a dataset reads, from stored definitions alone: the `lines` of the
    dataset and the `depth` of its definition, 0 for a base dataset and one more than its deepest
    input for a calculation."""

    lines: Lines
    depth: int


def dataset_lines(
    tx: Transaction, definition: Mapping[str, Any], *, between_parties: Callable[[str], bool]
) -> DatasetLines:
    """What a calculation over the dataset of the stored `definition` reads, where
    `between_parties` says what a variable is observed at (`_base_lines`). A base definition
    costs no read, and a calculation five statements at any depth, with one or two more for each
    input it fixes to a version.

    Raises:
        InputUnreadable: a definition under it is not stored.
    """
    of_base = _base_lines(between_parties)
    if "steps" not in definition:
        return DatasetLines(of_base(definition), depth=0)
    return _over(definition, _lines_under(tx, definition, of_base=of_base))


def input_lines(
    tx: Transaction, definition: Mapping[str, Any], *, code_index: CodeIndex | None
) -> dict[str, Lines]:
    """The lines of each input of a `definition` that has no version yet, from the definitions of
    the datasets it names. `StoredInputs.lines` gives those of a build's versions.

    Raises:
        InputUnreadable: a definition under it is not stored.
    """
    between_parties = base_definitions.variables_between_parties(code_index)
    under = _lines_under(tx, definition, of_base=_base_lines(between_parties))
    return {name: each.lines for name, each in under.items()}


def _over(definition: Mapping[str, Any], inputs: Mapping[str, DatasetLines]) -> DatasetLines:
    return DatasetLines(
        line_rules.output_lines(definition, {name: each.lines for name, each in inputs.items()}),
        depth=1 + max(each.depth for each in inputs.values()),
    )


def _lines_under(
    tx: Transaction,
    definition: Mapping[str, Any],
    *,
    of_base: Callable[[Mapping[str, Any]], Lines],
) -> dict[str, DatasetLines]:
    """What the calculation `definition` reads of each input, by name. The definitions of the whole
    tree are read at once (`dataset_blocks.built_from`). A fixed version can belong to a dataset
    that the tree does not name, which is then read too."""
    documents: dict[str, Mapping[str, Any]] = {}
    moved: dict[str, str] = {}
    calculations = {"": definition}
    unread, asked = {_dataset_of(value) for value in definition["inputs"].values()}, set[str]()
    while unread:
        if gone := unread & asked:
            raise InputUnreadable(f"no stored definition of {', '.join(sorted(gone))}")
        asked |= dataset_blocks.built_from(tx, *unread)
        _, stored = read_stored_definitions(tx, sorted(asked - documents.keys()))
        read = {each: json.loads(held.identity_bytes) for each, held in stored.items()}
        documents |= read
        calculations |= {each: held for each, held in read.items() if "steps" in held}
        named = {
            f"{dataset_id}/{name}": value
            for dataset_id, document in calculations.items()
            for name, value in document["inputs"].items()
        }
        moved |= {at: _dataset_of(value) for at, value in resolved_inputs(tx, named).items()}
        calculations = {}
        unread = set(moved.values()) - documents.keys()

    found: dict[str, DatasetLines] = {}

    def lines_of(dataset_id: str) -> DatasetLines:
        if dataset_id not in found:
            document = documents[dataset_id]
            found[dataset_id] = (
                _over(document, inputs_of(dataset_id, document))
                if "steps" in document
                else DatasetLines(of_base(document), depth=0)
            )
        return found[dataset_id]

    def inputs_of(dataset_id: str, document: Mapping[str, Any]) -> dict[str, DatasetLines]:
        return {name: lines_of(moved[f"{dataset_id}/{name}"]) for name in document["inputs"]}

    return inputs_of("", definition)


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
    for trace in base_traces(version_ids, read=read).values():
        if trace is not None:
            found.update(dict.fromkeys(continued_series_of_trace(trace)))
    return tuple(found)


def base_traces(
    version_ids: Iterable[str], *, read: Callable[[Sequence[str]], Mapping[str, Lineage]]
) -> dict[str, Mapping[str, Any] | None]:
    """The trace of each base version under `version_ids`, those among them included, by id in input
    order: `None` for one that records none, and for a version with no row. `read` is called as
    `input_continuations` says."""
    found: dict[str, Mapping[str, Any] | None] = {}
    level, seen = list(dict.fromkeys(version_ids)), set[str]()
    while level:
        seen.update(level)
        rows = read(level)
        below: list[str] = []
        for version_id in level:
            lineage = rows.get(version_id)
            if lineage is None or lineage.has_manifest or not lineage.inputs:
                trace = None if lineage is None else lineage.trace
                found[version_id] = trace if isinstance(trace, Mapping) else None
            else:
                below.extend(lineage.inputs[name] for name in sorted(lineage.inputs))
        level = [version_id for version_id in dict.fromkeys(below) if version_id not in seen]
    return found


__all__ = [
    "DatasetLines",
    "InputUnreadable",
    "Spliced",
    "StoredInputs",
    "base_traces",
    "dataset_lines",
    "input_continuations",
    "input_lines",
]
