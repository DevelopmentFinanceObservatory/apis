"""`result.VerbResult`, `observed_shape`, and the version map."""

from __future__ import annotations

import dataclasses
import json

import jsonschema
from dfo_frame_grammar import Frame

from dfo_analysis_engine.calls import admit, build_op_spec, call_verb
from dfo_analysis_engine.engine.move_facts import MoveFacts
from dfo_analysis_engine.op_spec import Verb
from dfo_analysis_engine.result import IMPLEMENTATION_VERSIONS, VERB_OUTPUT_SCHEMA, observed_shape


def test_every_registered_verb_has_an_implementation_version() -> None:
    assert set(IMPLEMENTATION_VERSIONS) == set(Verb)


def test_the_output_schema_declares_every_verb_result_field() -> None:
    assert VERB_OUTPUT_SCHEMA["properties"].keys() == {
        "spec_id",
        "content_version",
        "frame_content_version",
        "rows",
        "role_keys",
        "stat_var_count",
        "dropped_key_count",
        "right_dropped_key_count",
        "ranked_before_limit",
        "exclusions",
        "time",
        "move_facts",
    }
    assert set(VERB_OUTPUT_SCHEMA["required"]) >= {
        "spec_id",
        "content_version",
        "frame_content_version",
        "rows",
        "stat_var_count",
    }


def _row(*, stat_var: str, reporter: str, time_period: str, value: float) -> dict[str, object]:
    return {
        "stat_var": stat_var,
        "reporter": reporter,
        "time_period": time_period,
        "value": value,
        "unit": "dcid:USDollar",
    }


def test_observed_shape_of_a_keyless_frame_reports_no_role_columns() -> None:
    frame = Frame.build(
        role_keys=[],
        rows=[
            {"stat_var": "dcid:x", "time_period": "2022", "value": 1.0},
            {"stat_var": "dcid:x", "time_period": "2023", "value": 2.0},
        ],
    )

    role_keys, stat_var_count = observed_shape(frame)

    assert role_keys == ()
    assert stat_var_count == 1


def test_observed_shape_reports_the_frames_own_sorted_role_columns() -> None:
    frame = Frame.build(
        role_keys=["reporter"],
        rows=[_row(stat_var="dcid:x", reporter="dcid:USA", time_period="2022", value=1.0)],
    )

    role_keys, _ = observed_shape(frame)

    assert role_keys == ("reporter",)


def test_observed_shape_counts_distinct_stat_vars_across_two_measures() -> None:
    frame = Frame.build(
        role_keys=["reporter"],
        rows=[
            _row(stat_var="dcid:oda", reporter="dcid:USA", time_period="2022", value=1.0),
            _row(stat_var="dcid:gni", reporter="dcid:USA", time_period="2022", value=2.0),
        ],
    )

    _, stat_var_count = observed_shape(frame)

    assert stat_var_count == 2


def test_observed_shape_of_an_empty_frame_reports_zero_measures() -> None:
    frame = Frame.build(role_keys=["reporter"], rows=[])

    role_keys, stat_var_count = observed_shape(frame)

    assert role_keys == ("reporter",)
    assert stat_var_count == 0


def test_a_call_summary_conforms_to_the_output_schema_with_its_move_facts() -> None:
    """The summary's `VerbResult` fields validate against the declared schema, and its
    `move_facts` name every `MoveFacts` field, nulls kept, but `checked`, which is true, and
    `measure_is_count`, which a result's facts do not state."""
    frame = Frame.build(
        role_keys=["reporter"],
        rows=[
            _row(stat_var="dcid:x", reporter=reporter, time_period=year, value=1.0)
            for reporter in ("dcid:USA", "dcid:GBR")
            for year in ("2022", "2023")
        ],
    )
    call = call_verb(
        build_op_spec(
            {
                "verb": "aggregate",
                "group_by": ["reporter", "time_period"],
                "aggregation": "sum",
                "frame_ref": {"spec_id": "spec_" + "a" * 32, "content_version": "cv_" + "1" * 32},
            }
        ),
        {"frame_ref": admit(frame, content_version="cv_" + "1" * 32)},
    )
    summary = json.loads(json.dumps(call.summary()))
    declared = {name: summary[name] for name in VERB_OUTPUT_SCHEMA["properties"] if name in summary}

    jsonschema.validate(declared, VERB_OUTPUT_SCHEMA)
    facts = summary["move_facts"]
    # `checked` is on the wire only when false, for facts no check read, and
    # `measure_is_count` only when known, which only a root file's facts state.
    assert set(facts) == {field.name for field in dataclasses.fields(MoveFacts)} - {
        "checked",
        "measure_is_count",
    }
    assert facts["additive_across_entities"] is None
    assert facts["summed_read"] is None
