"""Every Presentation route but the meta routes binds the code registry endpoint its row of
`ROUTE_ENDPOINTS` names, and every refusal a door declares for an endpoint renders, through the
surface's classifier with that endpoint bound, at the one status the registry gives its code.
"""

from __future__ import annotations

import logging
from collections import Counter

import pytest
from fastapi import APIRouter

from dfo_apis.presentation.app import presentation_surface
from dfo_apis.presentation.doors.components import classify_components_exception
from dfo_apis.presentation.wire import refusals
from dfo_apis.presentation.wire.codes import (
    CODE_RETRY_MODE,
    PRESENTATION_SERVED_CODES,
    SHARE_CODE_CATALOGUE,
    UNCHANGED_RETRY_MODES,
)
from dfo_apis.presentation.wire.refusals import frame_unavailable_spec, retry_mode, retry_mode_codes
from dfo_apis.presentation.wire.routes import RENDER_ENDPOINT, ROUTE_ENDPOINTS
from dfo_data_tools.assembler.core.errors import WriteRefused
from dfo_data_tools.assembler.core.ports import FrameUnavailable, FrameUnavailableReason
from dfo_data_tools.assembler.testing.fakes import FakeReleaseRegistry
from dfo_data_tools.platform.web import refusal as platform_refusal
from dfo_data_tools.platform.web.doors import (
    DoorContribution,
    check_endpoint_exemplars,
    combine_classifiers,
)
from dfo_data_tools.platform.wire import codes
from dfo_data_tools.platform.wire.codes import bound_registry_endpoint
from dfo_data_tools.platform.wire.problem import Alternative, ProblemSpec
from tests.code_registry import (
    problem_statuses,
    registered_endpoints,
    registered_status_codes,
    unbound_routes,
)

# The route of a real registry endpoint the exemplar contract tests bind or leave unbound.
_ROUTE = next(iter(ROUTE_ENDPOINTS))

# Routes that serve no registry endpoint: they refuse only with platform codes.
_UNBOUND_PATHS = frozenset(
    {
        "/api/presentation/healthz",
        "/api/presentation/capabilities",
        "/api/presentation/release",
    }
)


def test_every_presentation_route_binds_the_registry_endpoint_it_serves(
    release_registry: FakeReleaseRegistry,
):
    """The surface binds every Presentation endpoint the registry maps through
    `ROUTE_ENDPOINTS`, and leaves only the routes in `_UNBOUND_PATHS` unbound."""
    surface = presentation_surface(release_registry=release_registry)

    assert surface.registry_endpoints == ROUTE_ENDPOINTS
    assert set(surface.registry_endpoints.values()) == registered_endpoints("presentation.")
    assert {path for _, path in unbound_routes(surface)} == _UNBOUND_PATHS


def test_each_presentation_endpoint_belongs_to_one_door(doors: tuple[DoorContribution, ...]):
    """`classify_by_door` tries the door that owns the bound endpoint first, so a shared endpoint
    would hand one door's routes to the other."""
    owners = Counter(
        endpoint for door in doors for endpoint in set(door.registry_endpoints.values())
    )
    assert [endpoint for endpoint, count in owners.items() if count > 1] == []


def test_every_presentation_refusal_goes_out_at_its_registered_status(
    release_registry: FakeReleaseRegistry, door_refusals: list[tuple[str, BaseException]]
):
    """On a render route `retryable` holds only for a code the same request may pass later."""
    surface = presentation_surface(release_registry=release_registry)
    disagreements: set[tuple[str, str, str, int]] = set()
    swept: set[str] = set()
    for endpoint, exemplar in door_refusals:
        with bound_registry_endpoint(endpoint):
            spec = surface.classify(exemplar)
        assert spec is not None, repr(exemplar)
        swept.add(endpoint)
        if problem_statuses(spec.code, endpoint) != {spec.status}:
            disagreements.add((type(exemplar).__qualname__, endpoint, spec.code, spec.status))
        if endpoint == RENDER_ENDPOINT and spec.retryable:
            assert CODE_RETRY_MODE[spec.code] in UNCHANGED_RETRY_MODES, repr(exemplar)
    assert swept == registered_endpoints("presentation.")
    assert sorted(disagreements) == []


def test_a_registry_that_drops_a_raised_code_fails_the_surface_build(
    monkeypatch: pytest.MonkeyPatch, release_registry: FakeReleaseRegistry
):
    real = codes.problem_statuses
    monkeypatch.setattr(
        codes, "problem_statuses", lambda code: {} if code == "write_refused" else real(code)
    )

    with pytest.raises(LookupError):
        presentation_surface(release_registry=release_registry)


def _write_refused() -> WriteRefused:
    return WriteRefused(subject_kind="component", subject_id="c", detail="d", fix="f")


def test_a_refusal_its_endpoint_leaves_unmapped_fails_at_startup():
    door = DoorContribution(
        router=APIRouter(),
        classify=lambda _exc: None,
        registry_endpoints={("GET", "/exemplar"): RENDER_ENDPOINT},
        endpoint_exemplars={RENDER_ENDPOINT: (_write_refused(),)},
    )

    with pytest.raises(LookupError, match=RENDER_ENDPOINT):
        check_endpoint_exemplars((door,), classify_components_exception)


@pytest.mark.parametrize(
    ("door", "rule"),
    [
        pytest.param(
            DoorContribution(
                router=APIRouter(),
                classify=classify_components_exception,
                registry_endpoints={("GET", "/exemplar"): RENDER_ENDPOINT},
                endpoint_exemplars={RENDER_ENDPOINT: (ValueError("exemplar"),)},
            ),
            "nothing classifies",
            id="an-exemplar-nothing-classifies",
        ),
        pytest.param(
            DoorContribution(
                router=APIRouter(),
                classify=classify_components_exception,
                registry_endpoints={("GET", "/exemplar"): RENDER_ENDPOINT},
                endpoint_exemplars={RENDER_ENDPOINT: ()},
            ),
            "declares no exemplars",
            id="an-empty-exemplar-tuple",
        ),
        pytest.param(
            DoorContribution(
                router=APIRouter(),
                classify=classify_components_exception,
                exception_exemplars=(_write_refused(),),
            ),
            "keeps exception_exemplars",
            id="exemplars-tied-to-no-endpoint",
        ),
        pytest.param(
            DoorContribution(
                router=APIRouter(),
                classify=classify_components_exception,
                registry_endpoints={("GET", "/exemplar"): ROUTE_ENDPOINTS[_ROUTE]},
            ),
            "declares exemplars",
            id="an-endpoint-without-exemplars",
        ),
        pytest.param(
            DoorContribution(
                router=APIRouter(),
                classify=classify_components_exception,
                endpoint_exemplars={ROUTE_ENDPOINTS[_ROUTE]: (_write_refused(),)},
            ),
            "declares exemplars",
            id="exemplars-for-an-unbound-endpoint",
        ),
        pytest.param(
            DoorContribution(
                router=APIRouter(),
                classify=classify_components_exception,
                exception_types=(WriteRefused, ValueError),
                registry_endpoints={("GET", "/exemplar"): ROUTE_ENDPOINTS[_ROUTE]},
                endpoint_exemplars={ROUTE_ENDPOINTS[_ROUTE]: (_write_refused(),)},
            ),
            "has no exemplar",
            id="a-declared-type-without-an-exemplar",
        ),
    ],
)
def test_a_door_that_breaks_the_exemplar_contract_fails_at_startup(
    door: DoorContribution, rule: str
):
    with pytest.raises(LookupError, match=rule):
        check_endpoint_exemplars((door,), door.classify)


def test_door_classifiers_leave_logging_to_the_platform(
    door_refusals: list[tuple[str, BaseException]],
    doors: tuple[DoorContribution, ...],
    caplog: pytest.LogCaptureFixture,
):
    """The startup sweep runs every classifier, so one that logs would log at every boot."""
    classify = combine_classifiers(*(door.classify for door in doors))
    with caplog.at_level(logging.DEBUG):
        for endpoint, exemplar in door_refusals:
            with bound_registry_endpoint(endpoint):
                classify(exemplar)

    assert caplog.records == []


@pytest.mark.parametrize(
    ("reason", "logged"),
    [
        ("io", True),
        ("recipe_unreadable", True),
        ("digest_mismatch", True),
        ("recipe_pending", False),
        ("expired", False),
        ("busy", False),
    ],
)
def test_a_frame_refusal_that_names_a_server_fault_carries_a_log_line(
    reason: FrameUnavailableReason, logged: bool
):
    with bound_registry_endpoint("presentation.shares"):
        spec = frame_unavailable_spec(FrameUnavailable(reason=reason, detail="exemplar"))

    assert (spec.log is not None) is logged


@pytest.mark.parametrize(
    ("spec", "stored_intent", "mode"),
    [
        pytest.param(
            ProblemSpec(
                400, "resource_exhausted", False, pointer="/select", limit_name="MAX_TABLE_ROWS"
            ),
            False,
            "correct_and_retry",
            id="limit-at-select",
        ),
        pytest.param(
            ProblemSpec(400, "resource_exhausted", False, pointer="/window"),
            False,
            "correct_and_retry",
            id="limit-at-window",
        ),
        pytest.param(
            ProblemSpec(
                400, "resource_exhausted", False, pointer="/", limit_name="MAX_ENVELOPE_BYTES"
            ),
            False,
            "correct_and_retry",
            id="envelope-bytes",
        ),
        # A limit the request's own content crossed, though its pointer names the whole body.
        pytest.param(
            ProblemSpec(
                400, "resource_exhausted", False, pointer="/", limit_name="MAX_INTENT_BYTES"
            ),
            False,
            "correct_and_retry",
            id="intent-bytes",
        ),
        pytest.param(
            ProblemSpec(413, "payload_too_large", False),
            False,
            "correct_and_retry",
            id="payload-too-large",
        ),
        pytest.param(
            ProblemSpec(504, "timeout", True),
            False,
            "retry_after_delay",
            id="timeout",
        ),
        pytest.param(
            ProblemSpec(409, "resource_exhausted", False, pointer="/select"),
            True,
            "do_not_retry",
            id="limit-on-replay",
        ),
        # The stored intent the render replays fails to bind: the caller cannot correct it.
        pytest.param(
            ProblemSpec(422, "binding_invalid", False, pointer="/select"),
            True,
            "do_not_retry",
            id="stored-intent-on-replay",
        ),
        # The render request's own body is malformed: the caller corrects it.
        pytest.param(
            ProblemSpec(400, "request_invalid", False, pointer="/frame/spec_id"),
            False,
            "correct_and_retry",
            id="render-request-own-body",
        ),
        pytest.param(
            ProblemSpec(400, "binding_invalid", False, pointer="/select"),
            False,
            "correct_and_retry",
            id="headline-mode",
        ),
        pytest.param(
            ProblemSpec(
                400, "schema_invalid", False, alternatives=[Alternative(ref="type", label="type")]
            ),
            False,
            "correct_and_retry",
            id="illegal-field",
        ),
        pytest.param(
            ProblemSpec(404, "frame_unavailable", False),
            False,
            "do_not_retry",
            id="unchanged-retry-not-retryable",
        ),
        pytest.param(
            ProblemSpec(404, "frame_unavailable", True),
            False,
            "refresh_then_retry",
            id="unchanged-retry-retryable",
        ),
        pytest.param(
            ProblemSpec(429, "allowance_exhausted", False),
            False,
            "retry_after_delay",
            id="allowance-resets-at-retry-after",
        ),
        pytest.param(
            ProblemSpec(403, "write_token_required", False),
            False,
            "correct_and_retry",
            id="write-token-header-missing",
        ),
        pytest.param(
            ProblemSpec(403, "write_token_invalid", False),
            False,
            "do_not_retry",
            id="write-token-wrong",
        ),
        # The same body without its top-level `schema_version` is accepted.
        pytest.param(
            ProblemSpec(422, "unsupported_schema_version", False),
            False,
            "correct_and_retry",
            id="schema-version-field",
        ),
    ],
)
def test_each_refusal_states_the_retry_mode_a_caller_acts_on(spec, stored_intent, mode):
    assert retry_mode(spec, stored_intent=stored_intent) == mode


def test_every_code_the_surface_answers_states_a_mode_of_its_own(
    release_registry: FakeReleaseRegistry,
):
    """Each code a Presentation refusal can carry is named by `retry_mode`'s tables: the codes
    the registry maps on a presentation endpoint, the surface's own catalogue, the shares
    door's codes, and the platform's default refusals. None falls to a default."""
    surface = presentation_surface(release_registry=release_registry)
    answered = (
        {
            code
            for endpoint in registered_endpoints("presentation.")
            for code, _status in registered_status_codes(endpoint)
        }
        | set(surface.codes)
        | set(SHARE_CODE_CATALOGUE)
        | set(PRESENTATION_SERVED_CODES)
        | set(platform_refusal.STATUS_CODE_MAP.values())
        | {
            platform_refusal.CLIENT_ERROR_FALLBACK_CODE,
            platform_refusal.SERVER_ERROR_FALLBACK_CODE,
            platform_refusal.TIMEOUT_DEFAULT.code,
            platform_refusal.UNHANDLED_DEFAULT.code,
        }
    )

    assert answered - retry_mode_codes() == set()


def test_the_stated_modes_name_only_codes_outside_the_headline_table():
    """A code `CODE_RETRY_MODE` names states its headline mode, so no occurrence contradicts the
    release document's `retry_modes`."""
    assert set(refusals._STATED_MODES) & set(CODE_RETRY_MODE) == set()
