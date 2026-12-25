"""The stored description of a calculation (`builds.description`), over steps the engine ran."""

from __future__ import annotations

import datetime
import json
from collections.abc import Mapping
from typing import Any

import pytest
from dfo_frame_grammar import Frame
from pydantic import MISSING

from dfo_apis.datasets.analysis.builds import description
from dfo_apis.datasets.analysis.builds.description import calculation_description
from dfo_apis.datasets.analysis.builds.lines import Lines
from dfo_apis.datasets.analysis.builds.tree import InputVersion, derived_request
from dfo_apis.datasets.analysis.runner.computing import compute_analysis
from dfo_apis.datasets.analysis.runner.planning import described_steps
from dfo_apis.datasets.versions.manifests import stored_description
from dfo_apis.datasets.versions.manifests.stored_description import (
    FORMAT,
    StoredDescription,
    input_record,
)
from dfo_data_tools.description.records.facts import SCHEMA_VERSION, SourceEvidence
from dfo_data_tools.description.records.steps import MAX_COMPUTED_STEPS, Step, VersionRef
from dfo_data_tools.description.text.compose import describe_version, version_title
from tests.apis.datasets._frame_chunks import frame_of_rows
from tests.apis.datasets.analysis.builds.test_ops_decompile import (
    _canonical as canonical_definition,
)
from tests.apis.datasets.analysis.builds.test_tree import _Frames
from tests.apis.datasets.versions.manifests.test_description_record import (
    _family_raw,
    _mint,
    _vocabulary,
)

_DAY = datetime.date(2026, 12, 25)
_ROLES = frozenset({"provider", "recipient"})
_SOURCE = "provenance/OECDDAC2A"
_KENYA, _UGANDA = "country/KEN", "country/UGA"
_UK, _US = "country/GBR", "country/USA"


def _ref(digit: str) -> InputVersion:
    return InputVersion(dataset_id="spec_" + digit * 32, version_id="cv_" + digit * 32)


_AID, _INCOME, _SUMMED, _OVER = map(_ref, "abcd")
_TITLES = {_AID.dataset_id: "Aid to Africa", _INCOME.dataset_id: "National income"}


def _flows(variable: str, *rows: tuple[str, str, str, float]) -> Frame:
    return frame_of_rows(
        ("stat_var", "provider", "recipient", "time_period", "value", "provenance", "unit"),
        [(f"dcid:{variable}", *row, _SOURCE, "USDollar") for row in rows],
    )


# The United States has no figure for 2021, and Uganda none from the United Kingdom.
_FRAMES = {
    _AID.version_id: _flows(
        "Aid",
        (_UK, _KENYA, "2020", 1.0),
        (_UK, _KENYA, "2021", 2.0),
        (_US, _KENYA, "2020", 3.0),
        (_US, _UGANDA, "2020", 4.0),
    ),
    _INCOME.version_id: _flows("Income", (_UK, _KENYA, "2020", 10.0), (_UK, _KENYA, "2021", 20.0)),
}


def _base(version: InputVersion, variable: str) -> StoredDescription:
    record = _mint(_family_raw())
    assert record.variables is not None
    source = SourceEvidence(
        ref=_SOURCE, name="OECD DAC2A", licence="CC BY 4.0", downloaded=None, pipeline_steps=[]
    )
    return StoredDescription(
        record.model_copy(
            update={
                "id": version.dataset_id,
                "content_version": version.version_id,
                "variables": record.variables.model_copy(update={"variable": variable}),
                "evidence": record.evidence.model_copy(update={"sources": [source]}),
            }
        )
    )


_BASES = {_AID.version_id: _base(_AID, "Aid"), _INCOME.version_id: _base(_INCOME, "Income")}


def _build(
    version: InputVersion,
    inputs: Mapping[str, InputVersion],
    *steps: dict[str, Any],
    frames: Mapping[str, Frame] = _FRAMES,
    read: Mapping[str, StoredDescription] = _BASES,
    keys: Mapping[str, frozenset[str]] | None = None,
) -> tuple[StoredDescription, Frame, list[Step]]:
    """The description stored for `steps` over `inputs`, the rows, and the steps of the run."""
    request = derived_request(
        canonical_definition(
            {
                "identity_version": 2,
                "inputs": {name: held.dataset_id for name, held in inputs.items()},
                "steps": list(steps),
            }
        ),
        versions=inputs,
        lines={
            name: Lines(keys=(keys or {}).get(name, _ROLES), base=held.version_id in _BASES)
            for name, held in inputs.items()
        },
    )
    computed = compute_analysis(request, source=_Frames(frames))
    own = described_steps(computed.evaluation, computed.roots)
    assert own is not None
    stored = calculation_description(
        dataset_id=version.dataset_id,
        version_id=version.version_id,
        computed=_DAY,
        frame=computed.evaluation.frame,
        continuing=(),
        steps=own,
        read={held.version_id: read[held.version_id] for held in inputs.values()},
        titles=_TITLES,
        labels={_UK: "United Kingdom"},
    )
    assert StoredDescription.read(json.loads(json.dumps(stored.document()))) == stored
    return stored, computed.evaluation.frame, own


_SUM = {
    "as": "total",
    "op": "aggregate",
    "input": "aid",
    "by": ["recipient", "period"],
    "operation": "sum",
}
_FROM_UK = {
    "as": "uk",
    "op": "filter",
    "input": "aid",
    "where": {"column": "provider", "in": [_UK]},
}
_SHARE = {
    "as": "part",
    "op": "share",
    "operation": "share",
    "input": "uk",
    "of": "total",
    "by": "recipient",
    "match": "keyed",
}


def _sum() -> tuple[StoredDescription, Frame, list[Step]]:
    return _build(_SUMMED, {"aid": _AID}, _SUM)


def _counts(steps: list[Step]) -> list[tuple[Any, ...]]:
    return [(step.op, step.kept, step.left_out, step.unit) for step in steps]


@pytest.mark.parametrize(
    ("inputs", "steps", "ops"),
    [
        ({"aid": _AID}, [_SUM], ["retrieve", "aggregate"]),
        (
            {"aid": _AID},
            [_FROM_UK, _SUM, _SHARE],
            ["retrieve", "filter", "aggregate", "share"],
        ),
        (
            {"aid": _AID, "income": _INCOME},
            [
                {
                    **_SHARE,
                    "operation": "quotient",
                    "input": "aid",
                    "of": "income",
                    "by": "recipient",
                    "match": "keyed",
                }
            ],
            None,
        ),
    ],
    ids=["sum", "share", "quotient"],
)
def test_a_calculation_keeps_each_step_of_its_run_with_its_counts(inputs, steps, ops):
    stored, _, own = _build(_SUMMED, inputs, *steps)
    record = stored.record

    assert record.steps is not None and record.computed is not None
    assert ops is None or [step.op for step in record.steps] == ops
    assert _counts(record.steps) == _counts(own)
    assert record.steps[-1].kept is not MISSING
    assert [each.id for each in record.computed.inputs] == [v.dataset_id for v in inputs.values()]
    assert [each.id for each in stored.inputs] == [v.dataset_id for v in inputs.values()]


def test_a_calculation_over_a_calculation_states_the_steps_of_both():
    below, frame, _ = _sum()
    top = {"as": "top", "op": "rank", "input": "held", "by": "value", "limit": 1}
    kept = {**_FROM_UK, "input": "aid"}
    both = {
        "as": "both",
        "op": "share",
        "operation": "quotient",
        "input": "held",
        "of": "uk",
        "by": "recipient",
        "match": "keyed",
    }
    frames = {**_FRAMES, _SUMMED.version_id: frame}
    read = {**_BASES, _SUMMED.version_id: below}
    keys = {"held": frozenset({"recipient"})}

    ranked, _, own = _build(_OVER, {"held": _SUMMED}, top, frames=frames, read=read, keys=keys)
    assert ranked.record.steps is not None and below.record.steps is not None
    assert _counts(ranked.record.steps) == [*_counts(below.record.steps), _counts(own)[-1]]
    assert [step.input for step in ranked.record.steps[1:]] == ["s1", "s2"]
    # The base is named, and the calculation between them is not an input of its own.
    assert ranked.inputs == below.inputs

    # The two read one dataset, which is retrieved once.
    mixed, _, _ = _build(
        _OVER, {"held": _SUMMED, "aid": _AID}, kept, both, frames=frames, read=read, keys=keys
    )
    assert mixed.record.steps is not None
    assert [step.op for step in mixed.record.steps].count("retrieve") == 1
    assert [each.id for each in mixed.inputs] == [_AID.dataset_id]


def test_the_steps_name_the_datasets_and_their_sources():
    stored, _, _ = _build(_SUMMED, {"aid": _AID}, _FROM_UK, {**_SUM, "input": "uk"})
    served = describe_version(stored.record, _vocabulary(), inputs=stored.inputs)

    assert stored.record.steps is not None
    retrieved = stored.record.steps[0].input
    assert isinstance(retrieved, VersionRef) and retrieved.label == "Aid to Africa"
    assert "aid to Africa" in served["steps"][0]["text"]
    # Its rows keep the source of the amounts it adds, so its record names that source.
    assert [source.name for source in stored.record.evidence.sources] == ["OECD DAC2A"]
    assert "OECD DAC2A" in served["cite"]["text"]
    assert {held.ref: held.label for held in stored.record.evidence.labels or ()} == {
        _UK: "United Kingdom"
    }


def test_the_short_record_of_a_base_keeps_its_title_and_none_of_its_counts():
    record = _mint(_family_raw())
    short = input_record(record)

    assert version_title(short, _vocabulary()) == version_title(record, _vocabulary())
    assert short.variables is not None and short.variables.dimensions
    assert all(held.values is None for held in short.variables.dimensions)
    assert short.series.series is None and short.steps == []


def test_a_total_of_several_variables_of_a_calculation_is_a_step():
    below, _, _ = _sum()
    steps = [
        Step(
            id="s1",
            op="retrieve",
            input=VersionRef(id=_SUMMED.dataset_id, content_version=_SUMMED.version_id),
            options={"groupby": {"by": ["time_period"], "op": "sum"}},
        ),
        Step(id="s2", op="rank", input="s1"),
    ]
    whole = description.whole_steps(steps, read={_SUMMED.version_id: below}, titles={})

    assert whole is not None
    assert [(step.op, step.input) for step in whole[1:]] == [
        ("aggregate", "s1"),
        ("sum_variables", "s2"),
        ("rank", "s3"),
    ]


@pytest.mark.parametrize("fault", ["unknown", "too_many"])
def test_steps_that_cannot_be_stated_whole_are_left_out_and_the_inputs_stay(fault):
    below, frame, _ = _sum()
    if fault == "unknown":
        record = below.record.model_copy(update={"steps": None})
        below = StoredDescription(record, below.inputs)
        steps = [
            Step(
                id="s1",
                op="retrieve",
                input=VersionRef(id=_SUMMED.dataset_id, content_version=_SUMMED.version_id),
            )
        ]
    else:
        retrieve = Step(
            id="s0",
            op="retrieve",
            input=VersionRef(id=_AID.dataset_id, content_version=_AID.version_id),
        )
        chain = [
            Step(id=f"s{n + 1}", op="filter", input=f"s{n}") for n in range(MAX_COMPUTED_STEPS)
        ]
        steps = [retrieve, *chain]
    stored = calculation_description(
        dataset_id=_OVER.dataset_id,
        version_id=_OVER.version_id,
        computed=_DAY,
        frame=frame,
        continuing=(),
        steps=steps,
        read={_SUMMED.version_id: below},
        titles=_TITLES,
        labels={},
    )

    assert stored.record.steps is None
    assert stored.record.computed is not None
    assert [each.id for each in stored.record.computed.inputs] == [_AID.dataset_id]


def test_a_document_that_this_release_cannot_read_is_no_description():
    stored, _, _ = _sum()
    document = stored.document()
    assert document is not None

    assert StoredDescription.read(None) is None
    assert StoredDescription.read(document | {"format": FORMAT + 1}) is None
    assert StoredDescription.read({k: v for k, v in document.items() if k != "format"}) is None
    later = document["record"] | {"schema_version": SCHEMA_VERSION + 1}
    assert StoredDescription.read(document | {"record": later}) is None


def test_a_description_over_the_limit_is_not_stored(monkeypatch: pytest.MonkeyPatch):
    stored, _, _ = _sum()
    size = len(json.dumps(stored.document(), ensure_ascii=False, separators=(",", ":")).encode())

    monkeypatch.setattr(stored_description, "MAX_BYTES", size)
    assert stored.document() is not None
    monkeypatch.setattr(stored_description, "MAX_BYTES", size - 1)
    assert stored.document() is None
