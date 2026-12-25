"""The stored description of a calculation: its steps down to the base datasets, each with what it
kept and left out, and the base datasets it was computed from.

A build has the steps of its own definition (`runner.planning.described_steps`), each with the
counts the engine made as it ran. `whole_steps` puts the steps of each calculation it reads, from
that version's own stored description, in place of the step that retrieves it.
"""

from __future__ import annotations

import datetime
import json
import logging
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from dfo_descriptions import MAX_STEPS_BYTES, StepsError, check_steps, steps_bytes
from pydantic import MISSING

from dfo_analysis_engine.run.call_steps import shed_coverage
from dfo_apis.datasets.versions.manifests.description_facts import (
    SUM_VARIABLES_OP,
    SUM_VARIABLES_POLICY,
    bounded_text,
    frame_summary,
    period_count,
    series_facts,
)
from dfo_apis.datasets.versions.manifests.description_steps import (
    computed_inputs,
    method_status_build,
    step_caveats,
)
from dfo_apis.datasets.versions.manifests.stored_description import NO_SERIES, StoredDescription
from dfo_data_tools.description.records.facts import (
    Builds,
    ComposedVariable,
    ComputedFacts,
    DescriptionRecord,
    Evidence,
    InputVersion,
    LabelEvidence,
    lowest_schema_version,
)
from dfo_data_tools.description.records.steps import MAX_COMPUTED_STEPS, Step, VersionRef
from dfo_data_tools.description.records.stored import clipped

if TYPE_CHECKING:
    from dfo_frame_grammar import Frame

    from dfo_data_tools.materialise.vocabulary.continued_series import ContinuedSeries

logger = logging.getLogger(__name__)

_RETRIEVE = "retrieve"
_FILTER = "filter"
# The comparisons of a filter that the engine names otherwise than the text of a step reads them.
_COMPARISONS = {"gte": "ge", "lte": "le"}
# What a step says of the variables it added.
_SUMS = ("summed", "reporters_summed")


def calculation_description(
    *,
    dataset_id: str,
    version_id: str,
    computed: datetime.date,
    frame: Frame | None,
    continuing: Sequence[ContinuedSeries],
    steps: Sequence[Step] | None,
    inputs: Mapping[str, str],
    read: Mapping[str, StoredDescription],
    titles: Mapping[str, str],
    labels: Mapping[str, str],
) -> StoredDescription:
    """The description to store with the version `version_id` of the calculation `dataset_id`.

    Args:
        computed: the day the version was computed, which its citation gives.
        frame: its rows, `None` where they are not read, which leaves their counts unknown.
        continuing: the series of `frame` that a source's estimates continue.
        steps: the steps of its definition as its run recorded them (`described_steps`).
        inputs: the dataset id of each version its definition reads, by version id.
        read: the stored description of each of `inputs` that has one, by version id.
        titles: what each base dataset under it is called, by dataset id
            (`variable_names`), which its steps name it by.
        labels: the labels of what its steps name, by dcid, such as the members a filter keeps.
    """
    bases: dict[str, DescriptionRecord] = {}
    for held in read.values():
        bases |= {str(base.content_version): base for base in held.bases}
    whole = None if steps is None else whole_steps(steps, read=read, titles=titles)
    series = (
        NO_SERIES
        if frame is None
        else series_facts(
            frame_summary(frame).counted(continuing),
            rows=frame.table.num_rows,
            periods=period_count(frame.table),
        )
    )
    # A version read without a description of its own stands for the datasets under it.
    found = {version_id: str(base.id) for version_id, base in bases.items()}
    found |= {version_id: each for version_id, each in inputs.items() if version_id not in read}
    if whole is None:
        # The steps would name these datasets.
        labels = {**labels, **titles}
    caveats = None if whole is None else step_caveats(whole)
    sources = {source.ref: source for base in bases.values() for source in base.evidence.sources}
    record = DescriptionRecord(
        id=dataset_id,
        content_version=version_id,
        schema_version=lowest_schema_version(
            variables=None, series=series, steps=whole or (), caveats=caveats or ()
        ),
        basis="mint",
        index_stamp=None,
        variables=None,
        computed=ComputedFacts(
            inputs=[
                InputVersion(id=dataset, content_version=version)
                for version, dataset in found.items()
            ]
            if whole is None
            else computed_inputs(whole),
            composed=_composed(whole or (), bases=bases),
        ),
        series=series,
        steps=whole,
        caveats=caveats,
        evidence=Evidence(
            prepared=computed,
            title=None,
            # The rows of a sum name the source of what it adds, which only these records describe.
            sources=list(sources.values()),
            source_release=None,
            labels=[
                LabelEvidence(ref=ref, label=words, read=computed)
                for ref, label in sorted(labels.items())
                if (words := bounded_text(label)) is not None
            ],
            membership=None,
            builds=Builds(
                origin_catalogue=None,
                code_index=None,
                coverage=None,
                method_status=method_status_build(),
            ),
        ),
        late_fields=[],
    )
    return StoredDescription(record=record, inputs=tuple(bases.values()))


def whole_steps(
    steps: Sequence[Step],
    *,
    read: Mapping[str, StoredDescription],
    titles: Mapping[str, str],
) -> list[Step] | None:
    """`steps` with the steps of each calculation they retrieve in place of its `retrieve`, down to
    the base datasets, numbered `s1`, `s2` and on, each of which a base's `titles` entry names. A
    step that two calculations share is stated once. A `retrieve` that states the variables it
    `summed` gives a `sum_variables` step after it, or after the calculation's own steps.

    `None` where a calculation they retrieve has no stored steps, or where the list is over the
    bounds of a computed version's steps, `MAX_COMPUTED_STEPS` and `MAX_STEPS_BYTES`, with no
    coverage left to shed (`shed_coverage`)."""
    whole: list[dict[str, Any]] = []
    ids: dict[str, str] = {}

    def add(step: Mapping[str, Any]) -> str:
        key = json.dumps(
            {name: each for name, each in step.items() if name != "id"}, sort_keys=True
        )
        if key not in ids:
            ids[key] = f"s{len(whole) + 1}"
            whole.append({**step, "id": ids[key]})
        return ids[key]

    def put(listed: Sequence[Step]) -> str | None:
        """Add the steps `listed` and those under them, and return the id of the last."""
        placed: dict[str, str] = {}
        last = None
        for step in listed:
            last = _retrieved(step) if step.op == _RETRIEVE else add(_renamed(step, placed))
            if last is None:
                return None
            placed[step.id] = last
        return last

    def _retrieved(step: Step) -> str | None:
        version = step.input
        held = read.get(version.content_version) if isinstance(version, VersionRef) else None
        stated = step.model_dump(mode="json")
        sums = {name: stated.pop(name) for name in _SUMS if name in stated}
        if held is not None and held.record.computed is not None:
            last = put(held.record.steps or ())
        else:
            if isinstance(version, VersionRef) and (title := titles.get(version.id)):
                stated["input"]["label"] = clipped(title)
            last = add(stated)
        if last is None or "summed" not in sums:
            return last
        return add({"op": SUM_VARIABLES_OP, "input": last, "policy": SUM_VARIABLES_POLICY, **sums})

    if put(steps) is None:
        return None
    try:
        if len(whole) > MAX_COMPUTED_STEPS:
            raise ValueError(f"{len(whole)} steps, over {MAX_COMPUTED_STEPS}")
        if (size := steps_bytes(whole)) > MAX_STEPS_BYTES:
            whole, _ = shed_coverage(whole, size=size, max_bytes=MAX_STEPS_BYTES)
        check_steps(whole)
    except (StepsError, ValueError) as exc:
        logger.warning("the steps of a calculation are left out of its description: %s", exc)
        return None
    return [Step.model_validate(step) for step in whole]


def _renamed(step: Step, ids: Mapping[str, str]) -> dict[str, Any]:
    """`step` with each step it reads under its id in `ids`, and the comparisons of a filter as the
    text of a step reads them (`_COMPARISONS`)."""
    stated = step.model_dump(mode="json")
    if step.op == _FILTER:
        for predicate in stated.get("params", {}).get("predicates", ()):
            if (compared := predicate.get("op")) in _COMPARISONS:
                predicate["op"] = _COMPARISONS[compared]
    if isinstance(step.input, str):
        stated["input"] = ids[step.input]
    if step.inputs is not MISSING:
        stated["inputs"] = {
            role: ids[each] if isinstance(each, str) else stated["inputs"][role]
            for role, each in step.inputs.items()
        }
    return stated


def _composed(
    steps: Sequence[Step], *, bases: Mapping[str, DescriptionRecord]
) -> list[ComposedVariable]:
    """The variable that each step of two sides writes, with the variables each side has, from
    which a description finds the publisher's codes. A step with a side whose variables are not
    known is left out."""
    held: dict[str, list[str]] = {}
    composed: list[ComposedVariable] = []
    for step in steps:
        given = [step.input] if step.inputs is MISSING else list(step.inputs.values())
        sides = []
        for each in given:
            if isinstance(each, str):
                sides.append(held[each])
                continue
            base = bases.get(each.content_version) if isinstance(each, VersionRef) else None
            variable = None if base is None or base.variables is None else base.variables.variable
            sides.append([] if variable is None else [variable])
        if step.stat_var is MISSING:
            known = all(sides)
            held[step.id] = list(dict.fromkeys(ref for side in sides for ref in side if known))
            continue
        held[step.id] = [step.stat_var]
        if len(sides) == 2 and all(sides):
            composed.append(
                ComposedVariable(
                    variable=step.stat_var, relation=step.op, first=sides[0], second=sides[1]
                )
            )
    return composed


__all__ = ["calculation_description", "whole_steps"]
