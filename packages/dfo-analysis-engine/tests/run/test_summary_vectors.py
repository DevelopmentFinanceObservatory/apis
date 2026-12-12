"""The engine reproduces every vector of the client contract's bounded-summary rule
(`dfo_client_contract` rule `analysis-summary`): the call each vector was recorded from
(`summary_vector_cases`) states the vector's full result, and its summary is the
vector's bounded summary once fitted within the byte ceiling, as the wire fits it
(`fit_summary`). The engine's summary is the normal envelope, whatever its size.

The vectors were recorded from the engine, headers included, so the served summary equals
the vector's bounded summary member for member. `share-of-keyed-review`
takes about 9 s: it builds the reviewer's two frames of 219,140 rows each.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

import pytest
from dfo_client_contract import rule
from dfo_client_contract.analysis_summary import (
    FULL_MEMBER,
    check_wire_summary,
    envelope_kind,
    fit_summary,
)
from summary_vector_cases import VECTOR_CARRIED, VECTOR_CASES, expand

from dfo_analysis_engine.run import calls
from dfo_analysis_engine.run.calls import (
    CarriedFacts,
    admit,
    build_op_spec,
    derive_frame_content_version,
)
from dfo_analysis_engine.run.checked_calls import (
    call_verb,
)
from dfo_analysis_engine.run.summary import facts_json

_VECTORS = {vector["name"]: vector for vector in rule("analysis-summary")["vectors"]}


def test_every_vector_names_a_case() -> None:
    assert set(VECTOR_CASES) == set(_VECTORS)


@pytest.mark.parametrize("name", sorted(_VECTORS))
def test_the_engine_states_each_vectors_bounded_summary(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    verb, case = VECTOR_CASES[name]
    frames, parameters = case()
    results: list[object] = []
    bounded_summary = calls.bounded_summary

    def recording(
        header: Mapping[str, Any], result: object, *, partition_by: Sequence[str] = ()
    ) -> dict[str, Any]:
        results.append(result)
        return bounded_summary(header, result, partition_by=partition_by)

    monkeypatch.setattr(calls, "bounded_summary", recording)
    refs = {
        slot: {
            "spec_id": f"spec_{index + 1:032x}",
            "content_version": derive_frame_content_version(frame),
        }
        for index, (slot, frame) in enumerate(frames.items())
    }
    carried = VECTOR_CARRIED.get(name, CarriedFacts())
    inputs = {
        slot: admit(frame, content_version=refs[slot]["content_version"], carried=carried)
        for slot, frame in frames.items()
    }
    summary = call_verb(build_op_spec({**parameters, **refs, "verb": verb}), inputs).summary()
    vector = _VECTORS[name]

    (result,) = results
    assert facts_json(result, top=True) == expand(vector["full"][FULL_MEMBER])
    assert envelope_kind(summary) == "normal"
    served = fit_summary(json.loads(json.dumps(summary)))
    check_wire_summary(served)
    assert served == vector["bounded"]
