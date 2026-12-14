"""Freezes request field sets so new caller or response dimensions cannot bypass cache coverage.

New per-caller fields must enter `scope_document`.
"""

from __future__ import annotations

import pytest

from dfo_apis.search.models.doors.request import ResolveOptions, ResolveRequest

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_EXPECTED_RESOLVE_REQUEST_FIELDS = frozenset({"schema_version", "input", "response_options"})

_EXPECTED_RESOLVE_OPTIONS_FIELDS = frozenset(
    {
        "include_option_coverage",
        "include_observations",
        "include_skills",
        # Stays out of `scope_document`. A request that sets it bypasses the cache and
        # gets the same answer.
        "skip_cache",
    }
)

_GUIDANCE = (
    "ResolveRequest/ResolveOptions gained or lost a field since this guard was written. "
    "Before touching the expected set below, decide whether the new field carries a "
    "per-caller dimension (auth, API key, tenant, locale, role, or anything else that "
    "could make one caller's cached answer reach another caller) or otherwise changes "
    "what answer a request resolves to. If it does either, fold it into "
    "dfo_apis.search.service.cache_flow.keys.scope_document before this expected set is "
    "updated to include it. Only once that is applied should the set below move."
)


def test_resolve_request_field_set_is_frozen():
    assert set(ResolveRequest.model_fields) == _EXPECTED_RESOLVE_REQUEST_FIELDS, _GUIDANCE


def test_resolve_options_field_set_is_frozen():
    assert set(ResolveOptions.model_fields) == _EXPECTED_RESOLVE_OPTIONS_FIELDS, _GUIDANCE
