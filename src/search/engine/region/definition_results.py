"""Shared `no_data` and `scope_too_broad` result builders for the definition-read phases."""

from __future__ import annotations

from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.response import (
    Unsupported,
)
from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_apis.search.models.spec.trace import (
    ResolvedQualifier,
)
from dfo_apis.search.models.terms.grammar import (
    GraphRef,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
)
from dfo_apis.search.models.terms.vocab import (
    SCHEMA_VERSION,
    NoDataGate,
    NoDataReason,
)
from dfo_apis.search.render.facts.departure_fact import DepartureFact
from dfo_apis.search.runtime.errors import RateGap
from dfo_data_tools.platform.wire.problem import Cause
from search.engine.region.result import RegionResult


def _no_data_region(
    reason: NoDataReason = "variable_not_resolved",
    *,
    warnings: tuple[Warning, ...] = (),
    flagged_match: tuple[Spec, ...] | None = None,
    gate: NoDataGate | None = None,
    elected_stat_vars: list[GraphRef] | None = None,
    window_gap_fact: DepartureFact | None = None,
    cause: Cause | None = None,
    rate_gap: RateGap | None = None,
    unbound_qualifiers: tuple[ResolvedQualifier, ...] = (),
) -> RegionResult:
    """Build a `no_data` result for an unresolved identity or slice.

    Resubmits omit `nearest_real` because their definitions come from the client.
    """
    return RegionResult(
        variable_text=None,
        status="no_data",
        specs=(),
        no_data_reason=reason,
        warnings=warnings,
        timing_by_step={},
        flagged_match=flagged_match,
        gate=gate,
        elected_stat_vars=elected_stat_vars,
        window_gap_fact=window_gap_fact,
        cause=cause,
        rate_gap=rate_gap,
        unbound_qualifiers=unbound_qualifiers,
    )


def _scope_too_broad_region(
    identity: BaseIdentity, reason: str, *, warnings: tuple[Warning, ...] = ()
) -> RegionResult:
    """The `scope_too_broad` part for a family the mint refuses as too broad to settle."""
    return RegionResult(
        variable_text=None,
        status="unsupported",
        specs=(),
        no_data_reason=None,
        warnings=warnings,
        timing_by_step={},
        unsupported=Unsupported(
            code="scope_too_broad",
            pointer="/definition/identity",
            detail=(
                f"{reason}, past what this deployment settles; bind a what or how slot "
                "to narrow the family"
            ),
            definition={
                "schema_version": SCHEMA_VERSION,
                "identity": identity.model_dump(mode="json", exclude_none=True),
            },
        ),
    )
