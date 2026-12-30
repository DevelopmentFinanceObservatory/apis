"""Contract tests for the omission reason vocabulary and wire
shape, so `website` can build `types.ts` against a fixture. Payloads use
the real constructors, app entry points, and serializer.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import get_args
from unittest.mock import patch

import pytest

from dfo_apis.search.models.parts.warning_codes import (
    OBSERVATIONS_NO_POINTS,
    OBSERVATIONS_TIMED_OUT,
)
from dfo_apis.search.models.request import RawTextInput, ResolveOptions, ResolveRequest
from dfo_apis.search.models.spec.observations import SpecObservations, omitted_observations
from dfo_apis.search.models.terms.vocab import ObservationsOmissionReason
from dfo_apis.search.render.observations import OBSERVATIONS_PREVIEW_TOO_LARGE
from search.engine.codes import WARNING_CODES
from search.engine.core import resolve_async
from search.engine.region.observations import dispatch
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.test_observations_e2e_buffered_sse import (
    _IND_OBS,
    _india_materialise_double,
)
from tests.fixtures import FakeGraph, FakeLLM, PinnedDatetime

pytestmark = pytest.mark.usefixtures(
    "common_readings",
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


# The closed vocabulary as declared in dfo_apis.search.models.terms.vocab -- hardcoded (not
# re-derived from get_args) so a reason added, removed, or renamed there
# without a matching update here fails this test rather than passing by
# construction.
_EXPECTED_REASONS = frozenset(
    {
        "observations_timed_out",
        "observations_no_matching_source",
        "observations_windowed_scope_unsupported",
        "observations_converted_scope_unsupported",
        "observations_no_dispatchable_facet",
        "observations_bulk_fetch_failed",
        "observations_probe_failed",
        "observations_preview_too_large",
        "observations_nothing_to_probe",
        "observations_clients_unavailable",
        "observations_no_points",
        "observations_withdrawn",
        "withdrawal_check_failed",
    }
)


# ---------------------------------------------------------------------------
# 1. Each observation omission reason is a registered warning.
# ---------------------------------------------------------------------------


class TestObservationsOmissionVocabulary:
    def test_reason_vocabulary_matches_the_vocab_module(self):
        # Keep the hardcoded OpenAPI pin in sync with the vocabulary alias.
        assert set(get_args(ObservationsOmissionReason)) == _EXPECTED_REASONS

    def test_every_reason_is_registered_as_a_warning_code(self):
        # Models and engine register reasons separately, so the test checks
        # each omission reason against the warning registry.
        assert set(get_args(ObservationsOmissionReason)) <= WARNING_CODES


# ---------------------------------------------------------------------------
# 2. The structural invariant, for every reason in the closed vocabulary:
#    omitted set => series=[], total_obs=0, truncated=False.
# ---------------------------------------------------------------------------


def test_every_reason_forces_series_empty_total_zero_truncated_false():
    for reason in get_args(ObservationsOmissionReason):
        observations = omitted_observations(reason, f"contract fixture message for {reason}")
        assert observations.series == [], reason
        assert observations.total_obs == 0, reason
        assert observations.truncated is False, reason
        assert observations.omitted is not None, reason
        assert observations.omitted.reason == reason, reason


# ---------------------------------------------------------------------------
# 3. Field-by-field wire capture: the payload a Spec carries, through its
#    real serializer.
# ---------------------------------------------------------------------------


def _captured(observations: SpecObservations) -> dict:
    return json.loads(observations.model_dump_json(exclude_none=True))


def test_preview_too_large_wire_shape_field_by_field():
    # 126 members against a 120 cap: the same numbers the
    # education/Kenya/2024 live-confirmation scenario uses.
    observations = omitted_observations(
        OBSERVATIONS_PREVIEW_TOO_LARGE,
        "This selection has 126 series, above the 120 the preview fetches. Narrow the query.",
        pairs=126,
        cap=120,
    )
    payload = _captured(observations)
    assert payload == {
        "series": [],
        "total_obs": 0,
        "truncated": False,
        "omitted": {
            "reason": "observations_preview_too_large",
            "message": (
                "This selection has 126 series, above the 120 the preview fetches. "
                "Narrow the query."
            ),
            "pairs": 126,
            "cap": 120,
        },
    }
    # Unset counts are absent from the serialized payload, not null.
    assert "dispatched" not in payload["omitted"]
    assert "empty" not in payload["omitted"]
    assert "hard_failed" not in payload["omitted"]
    assert "facet_rejected" not in payload["omitted"]


def test_no_points_wire_shape_field_by_field():
    observations = omitted_observations(
        OBSERVATIONS_NO_POINTS,
        "153 observations are recorded but none returned in the preview.",
        dispatched=5,
        empty=3,
        hard_failed=0,
        facet_rejected=2,
    )
    payload = _captured(observations)
    assert payload == {
        "series": [],
        "total_obs": 0,
        "truncated": False,
        "omitted": {
            "reason": "observations_no_points",
            "message": "153 observations are recorded but none returned in the preview.",
            "dispatched": 5,
            "empty": 3,
            "hard_failed": 0,
            "facet_rejected": 2,
        },
    }
    assert "pairs" not in payload["omitted"]
    assert "cap" not in payload["omitted"]


def test_omitted_payload_round_trips():
    for reason, kwargs in (
        (OBSERVATIONS_PREVIEW_TOO_LARGE, {"pairs": 126, "cap": 120}),
        (
            OBSERVATIONS_NO_POINTS,
            {"dispatched": 5, "empty": 3, "hard_failed": 0, "facet_rejected": 2},
        ),
    ):
        observations = omitted_observations(reason, "msg", **kwargs)
        rebuilt = SpecObservations.model_validate_json(
            observations.model_dump_json(exclude_none=True)
        )
        assert rebuilt.omitted == observations.omitted
        assert rebuilt.series == []
        assert rebuilt.total_obs == 0
        assert rebuilt.truncated is False


# ---------------------------------------------------------------------------
# 4. The always-stated invariant, at the contract level: driven through the
#    real pipeline (resolve_async), not a hand-built RegionResult. A definite
#    spec that requested observations states why it has none, even when the
#    read runs past the request deadline.
# ---------------------------------------------------------------------------


def test_a_preview_past_the_deadline_states_its_omission_through_the_real_pipeline(monkeypatch):
    """The answer stands with its definite Spec, whose preview read past the request deadline
    states the timeout in `observations.omitted` and in one warning.

    The resolve stages run under the default deadline. The preview read alone runs with one
    that has passed."""
    read = dispatch._build_observations

    def _late(*args, **kwargs):
        return read(*args, **{**kwargs, "deadline": time.monotonic() - 1})

    monkeypatch.setattr(dispatch, "_build_observations", _late)
    materialise_graph, materialise_sdmx = _india_materialise_double()

    with patch("dfo_apis.search.runtime.request_clock.datetime", PinnedDatetime):
        response = asyncio.run(
            resolve_async(
                ResolveRequest(
                    input=RawTextInput(query="total population India"),
                    response_options=ResolveOptions(include_observations=True),
                ),
                identity_version="spec1",
                graph=FakeGraph(obs=_IND_OBS),
                llm=FakeLLM(),
                sdmx=FakeSdmxClient(),
                materialise_graph=materialise_graph,
                materialise_sdmx=materialise_sdmx,
            )
        )

    (part,) = response.parts
    observations = part.spec.resolved.observations
    assert observations is not None
    assert observations.omitted is not None
    assert observations.omitted.reason == OBSERVATIONS_TIMED_OUT
    assert observations.series == []
    assert observations.total_obs == 0
    assert observations.truncated is False
    warnings = [*response.diagnostics.warnings, *part.warnings]
    assert [w.code for w in warnings].count(OBSERVATIONS_TIMED_OUT) == 1

    (sent,) = json.loads(response.model_dump_json())["parts"]
    preview = sent["spec"]["resolved"]["observations"]
    assert preview["omitted"]["reason"] == "observations_timed_out"
    assert preview["series"] == []
