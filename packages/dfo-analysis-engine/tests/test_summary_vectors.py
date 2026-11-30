"""The engine reproduces every vector of the client contract's bounded-summary rule
(`dfo_client_contract` rule `analysis-summary`): the call each vector was recorded from
(`summary_vector_cases`) states the vector's full result, and its summary is the
vector's bounded summary once fitted within the byte ceiling, as the wire fits it
(`fit_summary`). The engine's own summary is the normal envelope, whatever its size.

The vectors were recorded at frame grammar 1.2.0 with move facts of version 1, so the
members a call's identity is minted over and `move_facts`, which the engine now states in
version 2 with its checked calls, are left out of the comparison (`_RECORDED_APART`). The
bounding rule keeps both as given. `share-of-keyed-review`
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
from summary_vector_cases import VECTOR_CASES, expand

from dfo_analysis_engine import calls
from dfo_analysis_engine.calls import admit, build_op_spec, call_verb, derive_frame_content_version
from dfo_analysis_engine.summary import facts_json

_VECTORS = {vector["name"]: vector for vector in rule("analysis-summary")["vectors"]}

# The members a call mints over its execution identity and frame grammar version, and the
# move facts, whose version the vectors predate.
_RECORDED_APART = ("content_version", "execution_identity", "move_facts")


def _without_recorded_apart(summary: Mapping[str, Any]) -> dict[str, Any]:
    return {name: value for name, value in summary.items() if name not in _RECORDED_APART}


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
    inputs = {
        slot: admit(frame, content_version=refs[slot]["content_version"])
        for slot, frame in frames.items()
    }
    summary = call_verb(build_op_spec({**parameters, **refs, "verb": verb}), inputs).summary()
    vector = _VECTORS[name]

    (result,) = results
    assert facts_json(result, top=True) == expand(vector["full"][FULL_MEMBER])
    assert envelope_kind(summary) == "normal"
    served = fit_summary(json.loads(json.dumps(summary)))
    check_wire_summary(served)
    assert _without_recorded_apart(served) == _without_recorded_apart(vector["bounded"])
