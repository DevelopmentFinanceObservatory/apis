from __future__ import annotations

from collections.abc import Sequence

from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.parts.warning_codes import (
    ALTERNATES_UNEVALUATED,
    AVAILABILITY_PROBE_FAILED,
    MEMBERS_ABSENT_FROM_GRAPH,
    MEMBERSHIP_UNVERIFIED,
    OBSERVATIONS_BULK_FETCH_FAILED,
    OBSERVATIONS_PROBE_FAILED,
    OBSERVATIONS_TIMED_OUT,
    OPTION_COVERAGE_PROBE_FAILED,
    OPTION_COVERAGE_TIMED_OUT,
    ROLE_DECLARATION_UNVERIFIED,
    UN_SYSTEM_UNAVAILABLE,
    UNIT_CONVERSION_UNAVAILABLE,
)
from dfo_apis.search.resolve.records.result import RegionResult

# Warnings that mark an answer a dependency could not complete: the skills index not yet
# built (an index that may omit published skills is judged by its state, `is_storable`), a UN
# System Data Commons read that failed (`_is_unstorable_warning`), the member walk that settles a role-bearing answer's members, the
# role declarations a population re-reads, the conversion catalogue its unit conversion
# offer reads, the presence read of an alternate, and the option-coverage, availability and
# observation reads that failed or ran past the deadline. An elected member the graph read did not return
# (`members_absent_from_graph`) can be a transient drop, so that answer is not kept either.
_UNSTORABLE_WARNING_CODES = frozenset(
    {
        "skills_index_unavailable",
        UN_SYSTEM_UNAVAILABLE,
        ALTERNATES_UNEVALUATED,
        MEMBERSHIP_UNVERIFIED,
        MEMBERS_ABSENT_FROM_GRAPH,
        ROLE_DECLARATION_UNVERIFIED,
        UNIT_CONVERSION_UNAVAILABLE,
        OPTION_COVERAGE_PROBE_FAILED,
        OPTION_COVERAGE_TIMED_OUT,
        AVAILABILITY_PROBE_FAILED,
        OBSERVATIONS_PROBE_FAILED,
        OBSERVATIONS_TIMED_OUT,
        OBSERVATIONS_BULK_FETCH_FAILED,
    }
)


def _is_unstorable_warning(warning: Warning, *, refused_at_build: frozenset[str]) -> bool:
    """Whether `warning` marks a dependency this answer could not complete.

    An `un_system_unavailable` warning names a failed UN read in `params["variables"]` and the
    places the UN front door refused in `params["places"]` (`un_system.un_unavailable_warning`).
    A refusal of a place in `refused_at_build`, the origin catalogue build's refused set
    (`Catalogue.un_blocked_places`, whose build the key records), is a fact of that build, so an
    answer whose warning names only such places is stored with it. A place refused while
    serving and absent from that set may be a stray refusal, and a warning naming a failed
    read, or one without `params` (a failed UN leg), marks a failure; neither is stored."""
    if warning.code not in _UNSTORABLE_WARNING_CODES:
        return False
    if warning.code != UN_SYSTEM_UNAVAILABLE:
        return True
    params = warning.params
    if params is None or params.get("variables"):
        return True
    places = params.get("places", [])
    return not isinstance(places, list) or not set(places) <= refused_at_build


def _has_unstorable_warning(
    warnings: Sequence[Warning], *, refused_at_build: frozenset[str]
) -> bool:
    return any(_is_unstorable_warning(w, refused_at_build=refused_at_build) for w in warnings)


def is_region_storable(region: RegionResult, *, refused_at_build: frozenset[str]) -> bool:
    """Return whether a resubmitted identity's region is complete and safe to memoise.

    Reject a region that swallowed a read failure (`RegionResult.degraded`), or that includes
    a warning `is_storable` rejects under `refused_at_build`."""
    return not (
        region.degraded
        or _has_unstorable_warning(region.warnings, refused_at_build=refused_at_build)
    )
