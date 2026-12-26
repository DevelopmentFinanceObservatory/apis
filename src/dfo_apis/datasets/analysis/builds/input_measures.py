"""What each input of a calculation measures, as a sentence names it."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from dfo_apis.datasets.analysis.builds import reader_words
from dfo_apis.datasets.analysis.builds.stored_inputs import StoredInputs
from dfo_apis.datasets.analysis.builds.tree import (
    InputVersion,
)
from dfo_apis.datasets.analysis.builds.variable_names import (
    family_name,
    resolved_variables,
)
from dfo_data_tools.indexes.code_index.model.query import CodeIndex


@dataclass(frozen=True)
class Measured:
    """What a base dataset measures: the `label` its definition gives it, else the one statistical
    `variable` it has, whose name the graph gives, and neither where it has several."""

    label: str | None = None
    variable: str | None = None


def dataset_measure(
    dataset_id: str, *, definition_of: Callable[[str], Mapping[str, Any]], index: CodeIndex
) -> str | None:
    """What `dataset_id` measures by the definitions alone, as `measured` finds it for
    a version, and `None` where they name nothing."""
    definition = definition_of(dataset_id)
    while steps := definition.get("steps"):
        if (kept := reader_words.kept_input(steps, steps[-1]["as"])) is None:
            return None
        read = definition["inputs"][kept]
        definition = definition_of(read if isinstance(read, str) else read["dataset"])
    return family_name(definition, index=index)


def measure_names(
    measured: Mapping[str, Measured], *, fields: Mapping[str, Mapping[str, str]]
) -> dict[str, str | None]:
    """The name of what each input of `measured` measures, `None` where it has none."""
    return {
        name: found.label or fields.get(found.variable or "", {}).get("label")
        for name, found in measured.items()
    }


def measured(version: InputVersion, *, inputs: StoredInputs, index: CodeIndex | None) -> Measured:
    """What `version`, one of `inputs`, measures: of a calculation, what the input it keeps the
    measure of does (`reader_words.kept_input`), and nothing with a name where it keeps none."""
    stored = inputs.version(version.version_id)
    if stored.inputs:
        steps = inputs.definition(stored.dataset_id)["steps"]
        kept = reader_words.kept_input(steps, steps[-1]["as"])
        if kept is None:
            return Measured()
        return measured(inputs.below(stored)[kept], inputs=inputs, index=index)
    label = None
    if index is not None:
        label = family_name(inputs.definition(stored.dataset_id), index=index)
    variables = resolved_variables(stored)
    if label is None and len(variables) == 1:
        return Measured(variable=variables[0].removeprefix("dcid:"))
    return Measured(label=label)


__all__ = [
    "Measured",
    "dataset_measure",
    "measure_names",
    "measured",
]
