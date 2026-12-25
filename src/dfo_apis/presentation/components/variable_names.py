"""The names of the variables that the steps of a calculation write.

A step of two sides writes its rows under an id of its own (`dcid:ops_...`), and a sum of a dataset
under the dataset's (`dcid:spec_...`, with `.<variable>` where the dataset has several measures).
The graph names neither. `variable_labels` names them when a component is drawn, from the stored
definitions of the version and of the calculations it reads, so a version stored without a name has
one too.

The words are those `/api` gives a computed frame (`frames.labels.written_variable_names`). A base
dataset has the title its version states (`facts.sentence`), then the label of what it measures,
then the graph's name of its one variable. A calculation it reads is followed to its own steps.

The id of a step is not made again from a definition, so a build records which step wrote each id
(`written_by.WRITTEN_BY`). Where a `join` keeps the rows of two such steps and the version does not
record it, each has both names, since either could be the wrong one.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

from dfo_apis.datasets.analysis.builds.build import family_name, resolved_variables
from dfo_apis.datasets.analysis.builds.lines import PARTY_WORDS, by_words
from dfo_apis.datasets.analysis.builds.reader_words import DATA
from dfo_apis.presentation.frames.labels import as_label, written_variable_names
from dfo_apis.stores.database.v2_versions import get_version
from dfo_apis.stores.specs.reader import read_stored_definitions
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.description.records.steps import Step, VersionRef
from dfo_data_tools.description.text.steps_text import step_output_names
from dfo_data_tools.description.words.vocabulary import build_vocabulary
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.indexes.code_index.views.labels import variable_measure_label

if TYPE_CHECKING:
    from dfo_apis.stores.database.store import DatasetStore, Transaction
    from dfo_apis.stores.database.v2_versions import Version
    from dfo_data_tools.description.words.vocabulary import Vocabulary
    from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup

logger = logging.getLogger(__name__)

_SUM = "spec_"
_STEP = "ops_"


@dataclass(frozen=True)
class _Written:
    """A variable that a step writes: the `key` its `Step.stat_var` has here, and its id in the
    rows, `None` where the version records none."""

    key: str
    ref: str | None


@dataclass(frozen=True)
class _Output:
    """What a step or a version gives: the step it is named by, the variables its rows can be
    under, and the one member that each column has in all of them, where a filter leaves one."""

    step: str
    variables: tuple[_Written, ...] = ()
    members: Mapping[str, str] = field(default_factory=dict)


@dataclass
class _Calculation:
    """The steps of a version and of every calculation under it, in one list. `versions` and
    `definitions` are the rows of them all (`_read_lineage`)."""

    versions: Mapping[str, Version]
    definitions: Mapping[str, Mapping[str, Any]]
    steps: list[Step] = field(default_factory=list)
    outputs: dict[str, _Output] = field(default_factory=dict)

    def output(self, version_id: str) -> _Output:
        if version_id not in self.outputs:
            self.outputs[version_id] = self._output(self.versions[version_id])
        return self.outputs[version_id]

    def _output(self, version: Version) -> _Output:
        from dfo_apis.datasets.analysis.builds.written_by import WRITTEN_BY

        if not version.inputs:
            ref = VersionRef(id=version.dataset_id, content_version=version.version_id)
            return _Output(self._add(op="retrieve", input=ref))
        written = cast("Mapping[str, str]", version.facts.get(WRITTEN_BY) or {})
        ids = {step: ref for ref, step in written.items()}
        outputs = {name: self.output(read) for name, read in version.inputs.items()}
        steps = self.definitions[version.dataset_id]["steps"]
        for step in steps:
            outputs[step["as"]] = self._step(step, outputs, ref=ids.get(step["as"]))
        return outputs[steps[-1]["as"]]

    def _step(
        self, step: Mapping[str, Any], outputs: Mapping[str, _Output], *, ref: str | None
    ) -> _Output:
        read = outputs[step["input"]]
        if "of" not in step:
            return _Output(
                self._add(op=step["op"], input=read.step), read.variables, _members(step, read)
            )
        other = outputs[step["of"]]
        if step["op"] == "join":
            made = self._add(op="join", inputs={"left": read.step, "right": other.step})
            return _Output(made, tuple(dict.fromkeys((*read.variables, *other.variables))))
        key = f"w{len(self.steps)}"
        if step["op"] == "share":
            made = self._add(
                op=step["operation"],
                inputs={"numerator": read.step, "denominator": other.step},
                stat_var=key,
            )
        else:
            # `/api` subtracts its left side from its right one.
            subtracts = step["operation"] == "difference"
            left, right = (other, read) if subtracts else (read, other)
            sides = {
                side: dict(output.members)
                for side, output in (("left", left), ("right", right))
                if output.members
            }
            made = self._add(
                op="compare" if subtracts else "sum",
                inputs={"left": left.step, "right": right.step},
                stat_var=key,
                **({"sides": sides} if sides else {}),
            )
        return _Output(made, (_Written(key, ref),))

    def _add(self, **members: Any) -> str:
        made = Step(id=f"s{len(self.steps)}", **members)
        self.steps.append(made)
        return made.id


def _members(step: Mapping[str, Any], read: _Output) -> Mapping[str, str]:
    if step["op"] == "aggregate":
        kept = by_words(step)
        return {column: ref for column, ref in read.members.items() if column in kept}
    if step["op"] == "filter":
        where = step["where"]
        if where["column"] in PARTY_WORDS and len(where.get("in", ())) == 1:
            return {**read.members, where["column"]: where["in"][0]}
    return read.members


def variable_labels(
    refs: Iterable[str],
    *,
    version: Version | None,
    datasets: DatasetStore | None,
    enrichment: EnrichmentLookup,
    deadline: float | None,
) -> dict[str, str]:
    """The label of each of `refs`, ids of nodes without their `dcid:`, that a step of the
    calculation `version` wrote. Any other ref has none, and nothing is read where there is no
    such ref. A failed read of the graph costs only the names it gives."""
    wanted = sorted({ref for ref in refs if ref.startswith((_SUM, _STEP))})
    if not wanted or version is None or not version.inputs or datasets is None:
        return {}
    with datasets.transaction(deadline=deadline) as tx:
        versions, definitions = _read_lineage(tx, version)
    if any(row.dataset_id not in definitions for row in versions.values()):
        return {}
    calculation = _Calculation(versions, definitions)
    output = calculation.output(version.version_id)
    titles = _base_titles(calculation, enrichment=enrichment, deadline=deadline)
    names = written_variable_names(calculation.steps, _vocabulary(titles))
    labels: dict[str, str] = {}
    for ref in wanted:
        if ref.startswith(_STEP):
            name = _step_name(ref, output.variables, names)
        else:
            name = _sum_name(ref, calculation=calculation, titles=titles)
        if name is not None:
            labels[ref] = as_label(name)
    return labels


def _step_name(ref: str, written: Sequence[_Written], names: Mapping[str, str]) -> str | None:
    """The name of the row variable `ref`, one of `written`."""
    own = [each for each in written if each.ref == ref]
    found = own or [each for each in written if each.ref is None]
    return " or ".join(dict.fromkeys(names[each.key] for each in found)) or None


def _sum_name(ref: str, *, calculation: _Calculation, titles: Mapping[str, str]) -> str | None:
    """The name of a sum of a dataset, or of one of its measures."""
    dataset_id, _, variable = ref.partition(".")
    if variable:
        views = current_release().views
        row = views.code_index.statvar_by_dcid(variable)
        if row is not None and (
            label := variable_measure_label(
                row, index=views.code_index, measure_index=views.measure_index
            )
        ):
            return label
    if dataset_id in titles:
        return titles[dataset_id]
    read = next(
        (row for row in calculation.versions.values() if row.dataset_id == dataset_id), None
    )
    if read is None:
        return None
    names = step_output_names(calculation.steps, _vocabulary(titles))
    return names.get(calculation.output(read.version_id).step)


def _base_titles(
    calculation: _Calculation, *, enrichment: EnrichmentLookup, deadline: float | None
) -> dict[str, str]:
    """What each base dataset under the calculation is called, by its id, with the graph's name of
    each member that a side is narrowed to."""
    titles: dict[str, str] = {}
    alone: dict[str, str] = {}
    for version in calculation.versions.values():
        if version.inputs:
            continue
        title = version.facts.get("sentence")
        if not isinstance(title, str):
            title = family_name(
                calculation.definitions[version.dataset_id],
                index=current_release().views.code_index,
            )
        titles[version.dataset_id] = title or DATA
        if not title and len(variables := resolved_variables(version)) == 1:
            alone[version.dataset_id] = variables[0].removeprefix("dcid:")
    members = {
        ref
        for step in calculation.steps
        if isinstance(step.sides, dict)
        for side in step.sides.values()
        for ref in side.values()
    }
    refs = sorted(members | set(alone.values()))
    try:
        fields = enrichment.lookup(refs, deadline=deadline) if refs else {}
    except GraphReadError as exc:
        logger.warning("names of %d refs unavailable: %s", len(refs), type(exc).__name__)
        fields = {}
    named = {ref: label for ref in refs if (label := fields.get(ref, {}).get("label"))}
    titles.update((dataset, named[ref]) for dataset, ref in alone.items() if ref in named)
    return {**{ref: label for ref, label in named.items() if ref in members}, **titles}


def _vocabulary(labels: Mapping[str, str]) -> Vocabulary:
    views = current_release().views
    return build_vocabulary(
        index=views.code_index,
        measure_index=views.measure_index,
        labels=labels,
        sources={},
        graph_generation=None,
        catalogue_build=None,
    )


def _read_lineage(
    tx: Transaction, version: Version
) -> tuple[dict[str, Version], dict[str, Mapping[str, Any]]]:
    """`version` and every version under it by id, and their definitions by dataset id. A version
    or a definition that is not stored is left out, and with it the names that rest on it."""
    versions = {version.version_id: version}
    unread: Collection[str] = set(version.inputs.values())
    while unread:
        found = [row for each in sorted(unread) if (row := get_version(tx, each)) is not None]
        if len(found) < len(unread):
            return versions, {}
        versions.update((row.version_id, row) for row in found)
        unread = {read for row in found for read in row.inputs.values()} - versions.keys()
    _, stored = read_stored_definitions(tx, sorted({row.dataset_id for row in versions.values()}))
    definitions = {
        dataset_id: json.loads(held.identity_bytes) for dataset_id, held in stored.items()
    }
    return versions, definitions


__all__ = ["variable_labels"]
