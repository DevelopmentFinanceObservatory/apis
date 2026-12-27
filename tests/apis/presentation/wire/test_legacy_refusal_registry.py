"""The v1 Presentation doors bind and classify their registered refusals."""

from __future__ import annotations

import logging
from collections import Counter

import pytest

from dfo_apis.presentation.app import presentation_surface
from dfo_apis.presentation.wire.codes import (
    CODE_RETRY_MODE,
    SHARE_CODE_CATALOGUE,
    UNCHANGED_RETRY_MODES,
    WRITE_SERVED_PLATFORM_CODES,
    retryable_for,
)
from dfo_apis.presentation.wire.routes import RENDER_ENDPOINT, ROUTE_ENDPOINTS
from dfo_data_tools.assembler.testing.fakes import FakeReleaseRegistry
from dfo_data_tools.platform.web.doors import (
    DoorContribution,
    combine_classifiers,
)
from dfo_data_tools.platform.wire import codes
from dfo_data_tools.platform.wire.codes import bound_registry_endpoint
from tests.code_registry import (
    problem_statuses,
    registered_endpoints,
    unbound_routes,
)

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


def test_every_single_mode_code_a_door_can_classify_matches_retryable_for(
    release_registry: FakeReleaseRegistry, door_refusals: list[tuple[str, BaseException]]
):
    """Single-mode codes derive retryability from `retryable_for`.

    Multi-mode codes and `request_invalid` compute or set retryability elsewhere.
    """
    codes_computed_at_the_raise_site = {"schema_invalid", "frame_unavailable", "request_invalid"}
    # The share and allowance codes sit outside the component catalogue's manifest; their doors
    # state their retryability themselves, and `test_shares_door` asserts it.
    share_codes = set(SHARE_CODE_CATALOGUE) | WRITE_SERVED_PLATFORM_CODES
    surface = presentation_surface(release_registry=release_registry)
    checked = 0
    for endpoint, exemplar in door_refusals:
        with bound_registry_endpoint(endpoint):
            spec = surface.classify(exemplar)
        if spec is None or spec.code in codes_computed_at_the_raise_site | share_codes:
            continue
        assert spec.retryable == retryable_for(spec.code), spec.code
        checked += 1
    assert checked > 0


def test_every_request_invalid_exemplar_reports_retryable_false(
    release_registry: FakeReleaseRegistry, door_refusals: list[tuple[str, BaseException]]
):
    """`request_invalid` stays non-retryable despite its manifest mode."""
    surface = presentation_surface(release_registry=release_registry)
    checked = 0
    for endpoint, exemplar in door_refusals:
        with bound_registry_endpoint(endpoint):
            spec = surface.classify(exemplar)
        if spec is None or spec.code != "request_invalid":
            continue
        assert spec.retryable is False
        checked += 1
    assert checked > 0
