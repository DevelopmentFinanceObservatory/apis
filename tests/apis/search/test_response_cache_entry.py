"""Pins cached response serialization, restoration, and storability."""

from __future__ import annotations

import json
from typing import Any, cast

import pytest

from dfo_apis.search.models.outcomes import (
    CandidateSet,
    NoData,
)
from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.response import (
    CandidatesPart,
    CatalogueAnswer,
    DeclinedAnswer,
    NoDataPart,
    Scope,
)
from dfo_apis.search.models.spec.resolved_facts import ResolvedFacet
from dfo_apis.search.models.spec.spec import NearestRealSpec, Relaxation, Spec
from dfo_apis.search.models.terms.base import ROW_IDENTITY_CONTEXT
from dfo_apis.search.models.terms.grammar import (
    GraphRef,
)
from dfo_apis.search.runtime.answer_profile import AnswerProfile, answering
from dfo_apis.v2.answer import projection
from dfo_data_tools.platform.telemetry.trace import reset_trace_id, set_trace_id
from search.engine import response_cache_flow
from search.engine.envelope import make_diagnostics, make_query_echo, now_ms
from search.engine.response_cache_keys import (
    from_bundle,
    from_entry,
    is_storable,
    to_bundle,
    to_entry,
)
from tests.apis.search.support._harness import make_request, member_walk_reader, offline_resolve

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


def _base_response():
    return offline_resolve(
        make_request("total population India"), materialise_graph=member_walk_reader()
    )


def _scoped_answer(kind: str, *, warnings: list[Warning] | None = None):
    """A catalogue or declined answer for Kenya, built the way the engine builds an envelope."""
    query = "what data do you have on Kenya?"
    fields = {
        "query_echo": make_query_echo(query, extract_skipped=False),
        "diagnostics": make_diagnostics("test-build", warnings or [], {}, 5),
        "scope": Scope(place=GraphRef(ref="country/KEN", label="Kenya")),
    }
    if kind == "catalogue":
        return CatalogueAnswer(**fields)
    return DeclinedAnswer(reason="out_of_scope", **fields)


# ---------------------------------------------------------------------------
# to_entry / from_entry round trip
# ---------------------------------------------------------------------------


def test_round_trip_preserves_parts_sentence_and_warnings():
    base = _base_response()
    entry, _ = to_entry(base)

    restored = from_entry(
        entry,
        query=base.query_echo.raw_query,
        extract_skipped=base.query_echo.extract_skipped,
        start_ms=now_ms(),
        llm_usage=None,
    )

    assert restored.parts == base.parts
    assert restored.rendered_sentence == base.rendered_sentence
    assert restored.diagnostics.warnings == base.diagnostics.warnings


@pytest.mark.parametrize("stored", ["entry", "bundle"])
def test_a_stored_answer_keeps_the_variables_of_its_unit_per_series_warning(stored: str) -> None:
    """An answer without its preview names them from its plan, so a hit warns as the answer it
    stored did, in a process whose `/v2` routes read it."""
    with answering(AnswerProfile(unshown_left_out=True)):
        base = _base_response()
    (part,) = cast(Any, base).parts
    resolved = part.spec.resolved
    members = [GraphRef(ref="Count_Person", label="Population")]
    per_series = resolved.model_copy(
        update={
            "facets": {"unit": ResolvedFacet(selection="per_series", basis="fallback")},
            "observations": None,
            "stat_vars": resolved.stat_vars.model_copy(update={"per_series_members": members}),
        }
    )
    part = part.model_copy(update={"spec": part.spec.model_copy(update={"resolved": per_series})})
    answer = base.model_copy(update={"parts": [part]})
    if stored == "entry":
        restored: Any = from_entry(
            to_entry(answer, row_identities=True)[0],
            query=None,
            extract_skipped=False,
            start_ms=now_ms(),
            llm_usage=None,
        )
    else:
        events = response_cache_flow._terminal_events(answer, start_ms=now_ms(), degraded_leg=False)
        restored = from_bundle(to_bundle(events, row_identities=True)[0]).response.response

    document = restored.model_dump(mode="json", context=ROW_IDENTITY_CONTEXT)
    warnings = projection._member_warnings(document["parts"][0]["spec"]["resolved"])
    assert [w["params"] for w in warnings if w["code"] == "unit_per_series"] == [
        {"members": [{"id": "Count_Person", "label": "Population"}]}
    ]


def _restored(answer: Any, stored: str) -> Any:
    """`answer` encoded as an entry or a bundle and restored."""
    if stored == "entry":
        return from_entry(
            to_entry(answer)[0],
            query=None,
            extract_skipped=False,
            start_ms=now_ms(),
            llm_usage=None,
        )
    events = response_cache_flow._terminal_events(answer, start_ms=now_ms(), degraded_leg=False)
    return from_bundle(to_bundle(events)[0]).response.response


@pytest.mark.parametrize("stored", ["entry", "bundle"])
def test_a_stored_answer_keeps_the_variables_every_spec_serves(stored: str) -> None:
    """Each place an answer holds a Spec restores that Spec's own variables, and a Spec that
    states none stays unknown."""
    base = cast(Any, _base_response())
    (part,) = base.parts

    def spec(place: str, *, twins: list[Spec] | None = None) -> Spec:
        # A composite's variables are of several tables.
        served = None if place == "unknown" else frozenset({f"sv/{place}/B", f"sv/{place}/A"})
        resolved = part.spec.resolved.model_copy(update={"equivalent_readings": twins})
        return part.spec.model_copy(update={"resolved": resolved.stating_served_variables(served)})

    near = spec("nearest")
    shared = {"variable_text": part.variable_text, "entry": part.entry}
    answer = base.model_copy(
        update={
            "parts": [
                part.model_copy(update={"spec": spec("definite", twins=[spec("twin")])}),
                CandidatesPart(
                    status="candidates",
                    candidates=CandidateSet(
                        ordering="intent_rank",
                        max_candidates=5,
                        specs=[spec("candidate"), spec("unknown")],
                        truncated=False,
                    ),
                    **shared,
                ),
                NoDataPart(
                    status="no_data",
                    no_data=NoData(
                        reason="no_observations",
                        gate="no_member_has_data_at_place",
                        flagged_match=spec("flagged"),
                        nearest_real=[
                            NearestRealSpec(
                                spec_id=near.spec_id,
                                definition=near.definition,
                                resolved=near.resolved,
                                relaxation=Relaxation(axis="where", dropped_value_dcids=[]),
                            )
                        ],
                    ),
                    **shared,
                ),
                NoDataPart(
                    status="no_data",
                    no_data=NoData(
                        reason="no_observations",
                        gate="only_alternate_has_data",
                        alternate_match=spec("alternate"),
                    ),
                    **shared,
                ),
            ]
        }
    )

    definite, candidates, flagged, alternate = _restored(answer, stored).parts
    held = {
        "definite": definite.spec,
        "twin": definite.spec.resolved.equivalent_readings[0],
        "candidate": candidates.candidates.specs[0],
        "flagged": flagged.no_data.flagged_match,
        "alternate": alternate.no_data.alternate_match,
        "nearest": flagged.no_data.nearest_real[0],
    }
    assert {place: found.resolved.served_variables for place, found in held.items()} == {
        place: {f"sv/{place}/A", f"sv/{place}/B"} for place in held
    }
    assert candidates.candidates.specs[1].resolved.served_variables is None


@pytest.mark.parametrize(
    ("facts", "variables"),
    [({"sentence": None}, None), ({"variables": ["sv/A"], "unread": 1}, {"sv/A"})],
    ids=["without-variables", "with-a-field-this-code-does-not-name"],
)
def test_an_entry_of_another_release_loads(facts: dict[str, Any], variables: set[str] | None):
    body = to_entry(_base_response())[0].split(b"\n")[0]
    restored = from_entry(
        body + b"\n" + json.dumps([facts]).encode(),
        query=None,
        extract_skipped=False,
        start_ms=now_ms(),
        llm_usage=None,
    )

    assert cast(Any, restored).parts[0].spec.resolved.served_variables == variables


def test_restore_replaces_query_echo_with_the_new_wording():
    base = _base_response()
    entry, _ = to_entry(base)

    restored = from_entry(
        entry,
        query="how many people live in India",
        extract_skipped=False,
        start_ms=now_ms(),
        llm_usage=None,
    )

    assert restored.query_echo.raw_query == "how many people live in India"
    assert restored.query_echo.normalized_query == "how many people live in India"
    assert restored.query_echo.raw_query != base.query_echo.raw_query


def test_restore_replaces_diagnostics_with_the_current_run_facts():
    stored_token = set_trace_id("stored-trace-id")
    try:
        base = _base_response()
    finally:
        reset_trace_id(stored_token)
    assert base.diagnostics.trace_id == "stored-trace-id"

    entry, _ = to_entry(base)

    hit_token = set_trace_id("hit-trace-id")
    try:
        restored = from_entry(
            entry,
            query=base.query_echo.raw_query,
            extract_skipped=False,
            start_ms=now_ms() - 5_000,
            llm_usage={"input_tokens": 11, "output_tokens": 22, "cached_tokens": 33},
        )
    finally:
        reset_trace_id(hit_token)

    assert restored.diagnostics.trace_id == "hit-trace-id"
    assert restored.diagnostics.llm_usage == {
        "input_tokens": 11,
        "output_tokens": 22,
        "cached_tokens": 33,
    }
    assert restored.diagnostics.timing_ms is not None
    assert restored.diagnostics.timing_ms.total >= 5_000


def test_restore_threads_timing_by_step_when_given_and_omits_it_otherwise():
    base = _base_response()
    entry, _ = to_entry(base)

    with_step = from_entry(
        entry,
        query=base.query_echo.raw_query,
        extract_skipped=True,
        start_ms=now_ms(),
        llm_usage=None,
        timing_by_step={"response_cache_layer1": 3},
    )
    without_step = from_entry(
        entry,
        query=base.query_echo.raw_query,
        extract_skipped=True,
        start_ms=now_ms(),
        llm_usage=None,
    )

    assert with_step.diagnostics.timing_ms.by_step == {"response_cache_layer1": 3}
    assert without_step.diagnostics.timing_ms.by_step is None


def test_two_restores_from_one_entry_do_not_share_a_parts_object():
    base = _base_response()
    entry, _ = to_entry(base)

    restored_1 = from_entry(
        entry, query="q", extract_skipped=False, start_ms=now_ms(), llm_usage=None
    )
    restored_2 = from_entry(
        entry, query="q", extract_skipped=False, start_ms=now_ms(), llm_usage=None
    )

    restored_1.parts[0].warnings.append(Warning(code="probe", severity="warn", message="m"))

    assert restored_2.parts[0].warnings == base.parts[0].warnings


@pytest.mark.parametrize("kind", ["catalogue", "declined"])
def test_round_trip_restores_a_part_less_answer_as_its_own_kind(kind):
    stored = _scoped_answer(kind)
    entry, _ = to_entry(stored)

    restored = from_entry(
        entry,
        query="What data do you have on Kenya?",
        extract_skipped=True,
        start_ms=now_ms(),
        llm_usage=None,
    )

    assert type(restored) is type(stored)
    assert restored.model_dump(exclude={"query_echo", "diagnostics"}) == stored.model_dump(
        exclude={"query_echo", "diagnostics"}
    )
    assert restored.query_echo.raw_query == "What data do you have on Kenya?"


def test_round_trip_restores_a_resolution_as_a_resolution():
    base = _base_response()
    entry, _ = to_entry(base)

    restored = from_entry(
        entry,
        query=base.query_echo.raw_query,
        extract_skipped=True,
        start_ms=now_ms(),
        llm_usage=None,
    )

    assert restored.kind == "resolution"
    assert json.loads(entry.split(b"\n")[0])["kind"] == "resolution"


def test_to_entry_reported_size_is_the_real_retained_length():
    """`entry` is the exact bytes `ResponseCache` retains under a key (see
    `to_entry`'s own docstring), so `size` must equal `len(entry)` and not
    some other estimate of it."""
    base = _base_response()
    entry, size = to_entry(base)

    assert isinstance(entry, bytes)
    assert size == len(entry)


def test_an_entrys_first_line_is_the_response():
    base = _base_response()
    entry, _ = to_entry(base)

    assert json.loads(entry.split(b"\n")[0]) == base.model_dump(mode="json")


# ---------------------------------------------------------------------------
# is_storable
# ---------------------------------------------------------------------------

_UNRESOLVED_PLACEHOLDER = NoDataPart(
    status="no_data", no_data=NoData(reason="variable_not_resolved")
)


def test_is_storable_true_for_a_clean_complete_response():
    base = _base_response()
    assert (
        is_storable(
            base,
            timed_out=False,
            degraded_leg=False,
            refused_at_build=frozenset(),
            skills_index_incomplete=False,
        )
        is True
    )


def test_is_storable_false_when_timed_out():
    base = _base_response()
    assert (
        is_storable(
            base,
            timed_out=True,
            degraded_leg=False,
            refused_at_build=frozenset(),
            skills_index_incomplete=False,
        )
        is False
    )


def test_is_storable_false_when_a_leg_degraded():
    base = _base_response()
    assert (
        is_storable(
            base,
            timed_out=False,
            degraded_leg=True,
            refused_at_build=frozenset(),
            skills_index_incomplete=False,
        )
        is False
    )


def test_is_storable_false_on_skills_index_unavailable_warning():
    base = _base_response()
    tainted_diagnostics = base.diagnostics.model_copy(
        update={
            "warnings": [
                Warning(code="skills_index_unavailable", severity="warn", message="not ready")
            ]
        }
    )
    tainted = base.model_copy(update={"diagnostics": tainted_diagnostics})

    assert (
        is_storable(
            tainted,
            timed_out=False,
            degraded_leg=False,
            refused_at_build=frozenset(),
            skills_index_incomplete=False,
        )
        is False
    )


def test_is_storable_false_for_any_answer_read_from_an_index_that_may_omit_skills():
    """An answer that matched no skill carries no `skills_index_incomplete` warning, yet a
    skill the cold-start index left out might have matched it. The cache key names no index
    build, so the index's state, and not the warning, keeps such an answer out."""
    base = _base_response()
    assert not any(w.code == "skills_index_incomplete" for w in base.diagnostics.warnings)

    assert (
        is_storable(
            base,
            timed_out=False,
            degraded_leg=False,
            refused_at_build=frozenset(),
            skills_index_incomplete=True,
        )
        is False
    )


@pytest.mark.parametrize(
    "code",
    [
        "role_declaration_unverified",
        "option_coverage_probe_failed",
        "option_coverage_timed_out",
        "availability_probe_failed",
        "observations_probe_failed",
        "observations_timed_out",
        "observations_bulk_fetch_failed",
        "members_absent_from_graph",
        "alternates_unevaluated",
    ],
)
def test_is_storable_false_on_a_failed_or_timed_out_read_warning_on_a_part(code):
    """A buffered request's coverage and observation reads report their failures in the
    part, so the write-time check alone keeps an incomplete answer out of the cache."""
    base = _base_response()
    tainted_part = base.parts[0].model_copy(
        update={"warnings": [Warning(code=code, severity="warn", message="failed")]}
    )
    tainted = base.model_copy(update={"parts": [tainted_part]})

    assert (
        is_storable(
            tainted,
            timed_out=False,
            degraded_leg=False,
            refused_at_build=frozenset(),
            skills_index_incomplete=False,
        )
        is False
    )


def test_is_storable_false_when_an_unresolved_placeholder_sits_alongside_a_resolved_part():
    base = _base_response()
    mixed = base.model_copy(update={"parts": [*base.parts, _UNRESOLVED_PLACEHOLDER]})

    assert (
        is_storable(
            mixed,
            timed_out=False,
            degraded_leg=False,
            refused_at_build=frozenset(),
            skills_index_incomplete=False,
        )
        is False
    )


def test_is_storable_true_for_a_genuine_single_variable_no_data_answer():
    """A query with nothing to return resolves to one no_data/variable_not_resolved
    part and nothing else. That is a real answer, not a placeholder, and the
    narrower predicate (see `is_storable`'s own docstring) must not refuse it."""
    base = _base_response()
    only_placeholder = base.model_copy(update={"parts": [_UNRESOLVED_PLACEHOLDER]})

    assert (
        is_storable(
            only_placeholder,
            timed_out=False,
            degraded_leg=False,
            refused_at_build=frozenset(),
            skills_index_incomplete=False,
        )
        is True
    )


@pytest.mark.parametrize("kind", ["catalogue", "declined"])
def test_is_storable_true_for_a_clean_part_less_answer(kind):
    assert (
        is_storable(
            _scoped_answer(kind),
            timed_out=False,
            degraded_leg=False,
            refused_at_build=frozenset(),
            skills_index_incomplete=False,
        )
        is True
    )


@pytest.mark.parametrize("kind", ["catalogue", "declined"])
def test_is_storable_false_for_a_part_less_answer_that_timed_out(kind):
    assert (
        is_storable(
            _scoped_answer(kind),
            timed_out=True,
            degraded_leg=False,
            refused_at_build=frozenset(),
            skills_index_incomplete=False,
        )
        is False
    )


@pytest.mark.parametrize("kind", ["catalogue", "declined"])
def test_is_storable_false_for_a_part_less_answer_with_an_unavailable_warning(kind):
    warning = Warning(code="un_system_unavailable", severity="warn", message="down")
    answer = _scoped_answer(kind, warnings=[warning])
    assert (
        is_storable(
            answer,
            timed_out=False,
            degraded_leg=False,
            refused_at_build=frozenset(),
            skills_index_incomplete=False,
        )
        is False
    )
