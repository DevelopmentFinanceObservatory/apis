"""The engine reproduces every vector of the client contract's bounded-summary rule
(`dfo_client_contract` rule `analysis-summary`): the call each vector was recorded from
(`summary_vector_cases`) states the vector's full result, and its summary is the
vector's bounded summary.

The vectors were recorded at frame grammar 1.2.0, so the members a call's identity is
minted over (`_IDENTITY`) are left out of the comparison. A summary past the byte ceiling
is logged at error, since only a missing bound lets one reach it. `share-of-keyed-review`
takes about 9 s: it builds the reviewer's two frames of 219,140 rows each.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from typing import Any

import pytest
from dfo_client_contract import rule
from dfo_client_contract.analysis_summary import DETAIL_OMITTED_MEMBER, FULL_MEMBER
from summary_vector_cases import VECTOR_CASES, expand

from dfo_analysis_engine import calls
from dfo_analysis_engine.calls import admit, build_op_spec, call_verb, derive_frame_content_version
from dfo_analysis_engine.summary import facts_json

_VECTORS = {vector["name"]: vector for vector in rule("analysis-summary")["vectors"]}

# The members a call mints over its execution identity and frame grammar version.
_IDENTITY = ("content_version", "execution_identity")


def _without_identity(summary: Mapping[str, Any]) -> dict[str, Any]:
    return {name: value for name, value in summary.items() if name not in _IDENTITY}


def test_every_vector_names_a_case() -> None:
    assert set(VECTOR_CASES) == set(_VECTORS)


@pytest.mark.parametrize("name", sorted(_VECTORS))
def test_the_engine_states_each_vectors_bounded_summary(
    name: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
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
    with caplog.at_level(logging.ERROR, logger="dfo_analysis_engine.summary"):
        summary = call_verb(build_op_spec({**parameters, **refs, "verb": verb}), inputs).summary
    vector = _VECTORS[name]

    (result,) = results
    assert facts_json(result, top=True) == expand(vector["full"][FULL_MEMBER])
    assert _without_identity(json.loads(json.dumps(summary))) == _without_identity(
        vector["bounded"]
    )
    logged = [
        record.levelno for record in caplog.records if record.name == "dfo_analysis_engine.summary"
    ]
    assert logged == ([logging.ERROR] if DETAIL_OMITTED_MEMBER in vector["bounded"] else [])
