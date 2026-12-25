"""Shared `no_data` and `scope_too_broad` result builders for the standard-promote phases."""

from __future__ import annotations

from dfo_apis.search.models.doors.response import (
    Unsupported,
)
from dfo_apis.search.models.parts.envelope import (
    Warning,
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
from dfo_apis.search.runtime.errors import ConvertibleBaseYears
from dfo_data_tools.platform.wire.problem import Cause
from search.engine.region.result import RegionResult


def _no_data_region(
    variable_text: str,
    reason: NoDataReason = "variable_not_resolved",
    *,
    warnings: tuple[Warning, ...] = (),
    flagged_match: tuple[Spec, ...] | None = None,
    gate: NoDataGate | None = None,
    alternate_match: Spec | None = None,
    elected_stat_vars: list[GraphRef] | None = None,
    window_gap_fact: DepartureFact | None = None,
    cause: Cause | None = None,
    convertible_base_years: ConvertibleBaseYears | None = None,
    unbound_qualifiers: tuple[ResolvedQualifier, ...] = (),
) -> RegionResult:
    """Build a `no_data` result for an unresolved identity or slice.

    The default reason is `variable_not_resolved`. Refine failures use `no_matching_slice`.
    Pass accumulated warnings through unchanged. `no_observations` may include a flagged spec
    and gate so the client sees the requested identity marked unavailable. Pass elected
    statistical variables after materialisation. `_elected_stat_vars` returns `None` for other outcomes.
    `window_gap_fact` is the years asked that have no point (`RegionResult.window_gap_fact`),
    `cause` says why the reason fired (`RegionResult.cause`), and `unbound_qualifiers` are
    the terms a `qualifier_not_bound` refusal names.

    Resubmits omit `nearest_real` because their definitions come from the client."""
    return RegionResult(
        variable_text=variable_text,
        status="no_data",
        specs=(),
        no_data_reason=reason,
        warnings=warnings,
        timing_by_step={},
        flagged_match=flagged_match,
        gate=gate,
        alternate_match=alternate_match,
        elected_stat_vars=elected_stat_vars,
        window_gap_fact=window_gap_fact,
        cause=cause,
        convertible_base_years=convertible_base_years,
        unbound_qualifiers=unbound_qualifiers,
    )


def _scope_too_broad_region(
    variable_text: str, identity: BaseIdentity, reason: str, *, warnings: tuple[Warning, ...] = ()
) -> RegionResult:
    """Build the `scope_too_broad` part for a family the mint refuses as too broad to
    settle. It points at the posted identity, which its definition restates."""
    return RegionResult(
        variable_text=variable_text,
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
