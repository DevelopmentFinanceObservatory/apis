"""Retained endpoints and Search scope warnings match the code registry."""

from __future__ import annotations

from collections.abc import Callable
from typing import get_args

import pytest
from dfo_spec_kit.registry import WARNING_REASONS

from dfo_apis.datasets.doors.computed.publish import build_publish_door
from dfo_apis.datasets.execution.deps import DepsCell
from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.datasets.store_errors import classify_store_exception
from dfo_apis.presentation.app import presentation_surface
from dfo_apis.presentation.shares.door import build_share_import_door
from dfo_apis.search.models.parts.warning_codes import (
    BILATERAL_READING_UNAVAILABLE,
    STATED_CHOICE_NOT_APPLIED,
)
from dfo_apis.search.scope.axes.provider_options import (
    WITHHELD_WHYS,
    NotOfferedWhy,
    Withheld,
    WithheldWhy,
)
from dfo_data_tools.assembler.testing.fakes import FakeReleaseRegistry
from dfo_data_tools.platform.web.doors import combine_classifiers
from dfo_data_tools.platform.wire.codes import bound_registry_endpoint
from dfo_data_tools.platform.wire.problem import ProblemSpec, Refusal
from search.engine.region.scope_decision import _NOT_OFFERED_WHYS, _withheld_warning
from tests.code_registry import registered_status_codes


def test_the_bilateral_reading_warning_states_the_registered_reasons_and_no_other():
    """Every `why` Search can put on `bilateral_reading_unavailable` (`WITHHELD_WHYS`) is a
    reason the registry lists for it, every listed reason is one Search can state, and each
    has a message, `slot_not_served` alone naming the slot in `params`."""
    assert frozenset(WARNING_REASONS[BILATERAL_READING_UNAVAILABLE]) == WITHHELD_WHYS
    for why in get_args(WithheldWhy):
        slot = "crsTypeOfFinance" if why == "slot_not_served" else None
        warning = _withheld_warning("spec", Withheld(why=why, slot=slot))
        expected = {"why": why} if slot is None else {"why": why, "slot": slot}
        assert (warning.code, warning.params) == (BILATERAL_READING_UNAVAILABLE, expected)


def test_the_stated_choice_warning_states_the_registered_reasons_and_no_other():
    """Every `why` a `provider_not_offered` option can carry (`provider_options.NotOfferedWhy`, which
    types every builder) has a message reason on `stated_choice_not_applied`
    (`scope_decision._NOT_OFFERED_WHYS`), and the registry lists exactly those reasons for
    the code."""
    whys = frozenset(get_args(NotOfferedWhy.__value__))
    assert "constant_prices" in whys
    assert whys == frozenset(_NOT_OFFERED_WHYS)
    assert frozenset(WARNING_REASONS[STATED_CHOICE_NOT_APPLIED]) == whys


# Codes the platform answers on a route outside every door's classifier: request validation
# (`request_invalid`, `unsupported_schema_version`), a request past its deadline (`timeout`) and an
# exception no classifier recognises (`internal_error`). An endpoint registers them without a door
# exemplar.
_PLATFORM_ANSWERED: frozenset[tuple[str, int]] = frozenset(
    {
        ("request_invalid", 400),
        ("unsupported_schema_version", 422),
        ("timeout", 504),
        ("internal_error", 500),
    }
)


def _served_status_codes(
    exemplars: tuple[BaseException, ...],
    *,
    endpoint: str,
    classify: Callable[[BaseException], ProblemSpec | None],
) -> frozenset[tuple[str, int]]:
    """Classifier `(code, status)` pairs under `endpoint`, bound as the route binds it. An
    exemplar the classifier leaves alone, or whose code `endpoint` does not map, fails."""
    outcomes: set[tuple[str, int]] = set()
    for exemplar in exemplars:
        with bound_registry_endpoint(endpoint):
            try:
                spec = classify(exemplar)
            except LookupError as exc:
                pytest.fail(f"{endpoint}: {exemplar!r} has no registered status: {exc}")
        assert spec is not None, f"{endpoint}: nothing classifies {exemplar!r}"
        outcomes.add((spec.code, spec.status))
    return frozenset(outcomes)


def _assert_endpoint_bijection(*, endpoint: str, served: frozenset[tuple[str, int]]) -> None:
    registered = registered_status_codes(endpoint)
    unregistered = sorted(served - registered)
    unserved = sorted(registered - served - _PLATFORM_ANSWERED)
    assert not unregistered, f"{endpoint}: served but not registered: {unregistered}"
    assert not unserved, f"{endpoint}: registered but never served: {unserved}"


def test_publish_exemplars_match_the_registered_statuses():
    door = build_publish_door(deps=DepsCell(), settings=DatasetsBuildSettings())
    endpoint = "datasets.publish"
    assert set(door.registry_endpoints.values()) == {endpoint}
    exemplars = door.endpoint_exemplars[endpoint]
    assert set(door.exception_types) - {type(exemplar) for exemplar in exemplars} == {Refusal}
    classify = combine_classifiers(door.classify, classify_store_exception)
    served = _served_status_codes(exemplars, endpoint=endpoint, classify=classify)
    _assert_endpoint_bijection(endpoint=endpoint, served=served)


def test_share_import_exemplars_have_registered_statuses():
    def no_lifespan(_app):
        pytest.fail("The registry check must build the router without starting the service")

    door = build_share_import_door(lifespan=no_lifespan, principals=None)
    (endpoint,) = set(door.registry_endpoints.values())
    assert endpoint == "presentation.shares"
    exemplars = door.endpoint_exemplars[endpoint]
    assert set(door.exception_types) <= {type(exemplar) for exemplar in exemplars}
    surface = presentation_surface(release_registry=FakeReleaseRegistry())
    served = _served_status_codes(exemplars, endpoint=endpoint, classify=surface.classify)
    assert served
    assert served <= registered_status_codes(endpoint)
