"""The stored description of a calculation (`builds.description`), over steps the engine ran."""

from __future__ import annotations

import datetime
import json
from collections.abc import Mapping
from typing import Any, get_args

import pytest
from dfo_frame_grammar import Frame
from pydantic import MISSING

from dfo_analysis_engine.definition.lines import Lines
from dfo_analysis_engine.spec.frame_ref import FrameRef
from dfo_analysis_engine.spec.op_spec import OrderedThresholdPredicate
from dfo_apis.datasets.analysis.builds import description
from dfo_apis.datasets.analysis.builds.description import calculation_description
from dfo_apis.datasets.analysis.builds.tree import InputVersion, derived_request
from dfo_apis.datasets.analysis.builds.version_descriptions import with_sums
from dfo_apis.datasets.analysis.runner.computing import compute_analysis
from dfo_apis.datasets.analysis.runner.planning import described_steps
from dfo_apis.datasets.analysis.runner.requests import ResolvedRoot
from dfo_apis.datasets.versions.manifests import stored_description
from dfo_apis.datasets.versions.manifests.stored_description import (
    FORMAT,
    StoredDescription,
    input_record,
)
from dfo_apis.presentation.components.card_description import _dataset_names
from dfo_data_tools.description.records.facts import (
    SCHEMA_VERSION,
    DimensionFacts,
    DimensionValue,
    SourceEvidence,
)
from dfo_data_tools.description.records.steps import (
    MAX_COMPUTED_STEPS,
    Step,
    StepRef,
    Summed,
    VersionRef,
)
from dfo_data_tools.description.text.compose import describe_version, version_title
from dfo_data_tools.description.text.steps_text import describe_steps
from dfo_data_tools.description.words.vocabulary import build_vocabulary
from dfo_data_tools.indexes.binding.release import current_release
from tests.apis.datasets._frame_chunks import frame_of_rows
from tests.apis.datasets._stored_description_doubles import family_description
from tests.apis.datasets.analysis.builds.test_ops_decompile import (
    _canonical as canonical_definition,
)
from tests.apis.datasets.analysis.builds.test_tree import _Frames
from tests.apis.datasets.versions.manifests.test_description_record import _vocabulary

_DAY = datetime.date(2026, 12, 25)
_ROLES = frozenset({"provider", "recipient"})
# What the rows cite is a part of the source that the dataset's record describes.
_SOURCE, _CREDITED = "provenance/ONEDAC2aBilateral", "provenance/OECDDAC2A"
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
    record = family_description()
    assert record.variables is not None
    source = SourceEvidence(
        ref=_CREDITED, name="OECD DAC2A", licence="CC BY 4.0", downloaded=None, pipeline_steps=[]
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
        inputs={held.version_id: held.dataset_id for held in inputs.values()},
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


@pytest.mark.parametrize("op", get_args(OrderedThresholdPredicate.model_fields["op"].annotation))
def test_a_comparison_of_a_filter_is_worded_whatever_the_engine_calls_it(op):
    """The engine names its comparisons, and the words of a step and of a title have each one."""
    shown = {"gt": ">", "gte": ">=", "lt": "<", "lte": "<=", "eq": "=", "ne": "!="}[op]
    since = {
        "as": "since",
        "op": "filter",
        "input": "aid",
        "where": {"column": "period", "comparison": shown, "value": "2020"},
    }
    amounts = {**since, "where": {"column": "value", "comparison": shown, "value": 2}}
    stored, _, own = _build(_SUMMED, {"aid": _AID}, since)
    of_value, _, _ = _build(_SUMMED, {"aid": _AID}, amounts)

    assert own[-1].params["predicates"][0]["op"] == op
    for made in (stored, of_value):
        served = describe_version(made.record, _vocabulary(), inputs=made.inputs)
        assert "condition" not in served["steps"][-1]["text"]


def test_a_quotient_of_some_years_over_all_of_them_says_which():
    since = {
        "as": "since",
        "op": "filter",
        "input": "aid",
        "where": {"column": "period", "comparison": ">=", "value": "2021"},
    }
    over = {
        "as": "over",
        "op": "share",
        "operation": "quotient",
        "input": "since",
        "of": "aid",
        "by": ["provider", "recipient"],
        "match": "keyed",
    }
    stored, _, _ = _build(_OVER, {"aid": _AID}, since, over)

    served = describe_version(stored.record, _vocabulary(), inputs=stored.inputs)
    assert served["title"].startswith("Aid to Africa (from 2021) per aid to Africa")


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


@pytest.mark.parametrize("known", [True, False], ids=["steps", "steps-unknown"])
def test_a_card_calls_each_dataset_what_the_build_called_it(known):
    """Its title in today's words can be another, whether or not the steps are known."""
    stored, _, own = _build(_SUMMED, {"aid": _AID}, _FROM_UK)
    made = calculation_description(
        dataset_id=_SUMMED.dataset_id,
        version_id=_SUMMED.version_id,
        computed=_DAY,
        frame=None,
        continuing=(),
        steps=own if known else None,
        inputs={_AID.version_id: _AID.dataset_id},
        read={_AID.version_id: _BASES[_AID.version_id]},
        titles={_AID.dataset_id: "Aid to Africa"},
        labels={_UK: "United Kingdom"},
    )

    assert (made.record.steps is None) != known
    assert _dataset_names(made) == {_AID.dataset_id: "Aid to Africa"}
    assert version_title(stored.inputs[0], _vocabulary()) != "Aid to Africa"


def test_the_short_record_of_a_base_keeps_its_title_and_who_its_figures_are_about():
    record = family_description()
    assert record.variables is not None
    places = DimensionFacts(
        property="observationAbout",
        within=None,
        values=[DimensionValue(value=_UK, variables=1)],
        undeclared_variables=0,
        partial=False,
    )
    dimensions = [*(record.variables.dimensions or ()), places]
    record = record.model_copy(
        update={"variables": record.variables.model_copy(update={"dimensions": dimensions})}
    )
    short = input_record(record)

    assert version_title(short, _vocabulary()) == version_title(record, _vocabulary())
    assert short.variables is not None and short.variables.dimensions
    *others, last = short.variables.dimensions
    assert others and all(held.values is None for held in others) and last == places
    assert record.series.entities_by_role
    assert short.series.entities_by_role == record.series.entities_by_role
    assert short.series.series is None and short.steps == []


def _root(version: InputVersion, *, groupby: bool) -> ResolvedRoot:
    frame = FrameRef(spec_id=version.dataset_id, content_version=version.version_id)
    return ResolvedRoot(
        frame=frame,
        dataset=frame,
        record={},
        rendering={"groupby": {"by": ["time_period"], "op": "sum"}} if groupby else {},
    )


def test_a_root_read_as_the_total_of_several_variables_states_how_many():
    summed = {_AID.dataset_id: ("Loans", "Grants"), _INCOME.dataset_id: ("Income",)}
    total, one, plain = with_sums(
        [_root(_AID, groupby=True), _root(_INCOME, groupby=True), _root(_AID, groupby=False)],
        summed=summed,
        reporters={_AID.version_id},
    )

    assert total.summed_count == 2 and total.reporters_summed
    assert (one.summed_count, plain.summed_count) == (0, 0)


@pytest.mark.parametrize("read", ["dataset", "calculation"])
def test_a_total_of_several_variables_is_a_step_after_what_it_adds(read):
    below, _, _ = _sum()
    version = _AID if read == "dataset" else _SUMMED
    steps = [
        Step(
            id="s1",
            op="retrieve",
            input=VersionRef(id=version.dataset_id, content_version=version.version_id),
            options={"groupby": {"by": ["time_period"], "op": "sum"}},
            summed=Summed(count=2, variables=[StepRef(ref="Loans"), StepRef(ref="Grants")]),
        ),
        Step(id="s2", op="rank", input="s1"),
    ]
    whole = description.whole_steps(steps, read={_SUMMED.version_id: below}, titles={})

    assert whole is not None
    first = [] if read == "dataset" else ["aggregate"]
    assert [step.op for step in whole] == ["retrieve", *first, "sum_variables", "rank"]
    total, rank = whole[-2:]
    assert total.summed.count == 2 and total.input == whole[-3].id and rank.input == total.id
    assert all(step.summed is MISSING for step in whole if step is not total)
    index = current_release().views
    vocabulary = build_vocabulary(
        index=index.code_index,
        measure_index=index.measure_index,
        labels={version.dataset_id: "Gross ODA", _AID.dataset_id: "Gross ODA"},
        sources={},
        graph_generation=None,
        catalogue_build=None,
    )
    served = describe_steps(whole, vocabulary).served
    assert "gross ODA" in served[0]["text"] and "gross ODA" in served[-1]["text"]


@pytest.mark.parametrize("fault", ["unknown", "too_many", "undescribed"])
def test_steps_that_cannot_be_stated_whole_are_left_out_and_the_inputs_stay(fault):
    below, frame, _ = _sum()
    read = {_SUMMED.version_id: below}
    if fault == "undescribed":
        steps, read = None, {}
    elif fault == "unknown":
        record = below.record.model_copy(update={"steps": None})
        read = {_SUMMED.version_id: StoredDescription(record, below.inputs)}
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
        inputs={_SUMMED.version_id: _SUMMED.dataset_id},
        read=read,
        titles=_TITLES,
        labels={},
    )

    assert stored.record.steps is None
    assert stored.record.computed is not None
    under = _SUMMED if fault == "undescribed" else _AID
    assert [each.id for each in stored.record.computed.inputs] == [under.dataset_id]
    assert stored.record.caveats is None
    assert {label.ref for label in stored.record.evidence.labels or ()} >= {_AID.dataset_id}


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
