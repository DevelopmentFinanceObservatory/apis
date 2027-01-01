"""Convert bulk preview points through the materialise steps that per-pair reads and mints use.

The answer's unit gate already checked that the plan's rows convert under the same selections, so a
`StatVar` refused here means the tables changed or no selection was elected for the facet's unit.
Whatever is left out is named in `observations_converted_scope_unsupported`, so it never reads as
without data. Upstream read errors and `TimeoutError` propagate to the bulk read, which omits its
preview.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Protocol, cast

import pyarrow as pa

from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.parts.warning_codes import (
    CURRENCY_UNMAPPED_OMITTED,
    DEFLATOR_MISSING_OMITTED,
    OBSERVATIONS_BULK_FETCH_FAILED,
    OBSERVATIONS_TIMED_OUT,
)
from dfo_apis.search.models.spec.observations import SpecObservations, omitted_observations
from dfo_apis.search.render.observations import (
    OBSERVATIONS_CONVERTED_SCOPE_UNSUPPORTED,
    currency_unit_ref,
)
from dfo_apis.search.retrieval.clients.sdmx import RoleTuple
from dfo_apis.search.retrieval.plans.elected_dataset import provenance_axis
from dfo_apis.search.runtime.errors import READ_DEADLINE_ERRORS
from dfo_data_tools.datacommons.sdmx.client import SdmxClient as MaterialiseSdmxClient
from dfo_data_tools.datacommons.sdmx.results import VALUE_COLUMN
from dfo_data_tools.materialise.conversion.convert import ConversionRecord
from dfo_data_tools.materialise.conversion.member_conversion import (
    apply_member_conversion,
    conversion_graph_reader,
    omit_unmapped_rows,
    plan_member_conversion,
)
from dfo_data_tools.materialise.conversion.series_conversion import SeriesConversion
from dfo_data_tools.materialise.facets.candidates import FacetBinding, UnitRequest
from dfo_data_tools.materialise.facets.selection import FacetSelection
from dfo_data_tools.materialise.frames.columnar import observed_values
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.rates.recipes import (
    NonCurrencyUnitError,
    RateCoverageGapError,
    RecipeNotDeclaredError,
)
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.materialise.run.request import MaterialisationRequest
from dfo_data_tools.materialise.vocabulary.window import RequestedWindow

logger = logging.getLogger(__name__)

type Pair = tuple[str, RoleTuple]
type Points = list[tuple[str, float | None]]

_TIME_PERIOD = "TIME_PERIOD"
_UNIT = "unit"
_FACET_ID = "facetId"
_REFUSALS = (NonCurrencyUnitError, RateCoverageGapError, RecipeNotDeclaredError)
_FACET_NOT_ELECTED = "facet_not_elected"
_MAX_NAMED_OMITTED = 5


class ServedFacet(Protocol):
    """The facet a bulk read serves: a role read's candidate or a scope read's graph `Facet`."""

    @property
    def facet_id(self) -> str | None: ...
    @property
    def provenance_id(self) -> str | None: ...
    @property
    def unit(self) -> str | None: ...


NATIVE_CURRENCY_SELECTION_REASON = "native_currency_preferred"
"""The unit `selection_reason` meaning the elected facet already has the requested native currency.

It matches `decide_member_conversion`'s `natively_satisfied` test over the same candidate pool, so
it is read here instead of comparing currencies again.
"""


def combination_converts(selections: Mapping[str, FacetSelection]) -> bool:
    """Whether converting under `selections` takes arithmetic, being no native currency selection."""
    unit = selections.get("unit")
    return unit is not None and unit.selection_reason != NATIVE_CURRENCY_SELECTION_REASON


def any_combination_converts(combinations: Iterable[Mapping[str, FacetSelection]]) -> bool:
    return any(combination_converts(selections) for selections in combinations)


@dataclass(frozen=True)
class BulkConversion:
    """A unit request a bulk read converts its points to, with elected selections and clients."""

    unit_request: UnitRequest
    elected: Mapping[str, tuple[Mapping[str, FacetSelection], ...]]
    graph: GraphReader
    sdmx: MaterialiseSdmxClient
    rate_cache: RateTableCache
    deadline: float | None = None

    def converts_under(self, stat_var: str, facet: ServedFacet) -> bool:
        """Whether `stat_var` converts by arithmetic under the combination elected for `facet`'s
        unit.

        False when none is elected, which leaves the member out.
        """
        # Deferred to avoid the import cycle with `convertibility`.
        from search.engine.region.convertibility import facet_selections

        selections = facet_selections(
            self.elected.get(stat_var, ()), (facet.unit, provenance_axis(facet))
        )
        return selections is not None and combination_converts(selections)

    @property
    def target_unit_ref(self) -> str | None:
        """None for a request using a role's currency."""
        return currency_unit_ref(self.unit_request.currency)


@dataclass(frozen=True)
class ConvertedPairs:
    """Converted points by pair. A pair whose rows were all left out is absent.

    `left_out` gives the cause for each `StatVar` left out whole, `omitted` for single pairs.
    """

    points: dict[Pair, Points]
    conversions: dict[Pair, SeriesConversion]
    left_out: dict[str, str]
    omitted: dict[Pair, str]

    @property
    def leaves_out(self) -> bool:
        return bool(self.left_out or self.omitted)

    def left_out_pairs(self, pairs: Iterable[Pair]) -> set[Pair]:
        """Pairs that contain data the preview does not show."""
        return {pair for pair in pairs if pair[0] in self.left_out or pair in self.omitted}


def convert_pairs(
    pair_points: Mapping[Pair, Points],
    *,
    facet: ServedFacet,
    conversion: BulkConversion,
) -> ConvertedPairs:
    """Convert `pair_points` read from `facet`, one `StatVar` at a time.

    A `StatVar` with no elected selection or a refused conversion is logged and left out. A read
    failure raises one of `UPSTREAM_READ_ERRORS` or `TimeoutError`.
    """
    # Deferred to avoid the import cycle with `convertibility`.
    from search.engine.region.convertibility import facet_selections

    by_stat_var: dict[str, list[Pair]] = {}
    for pair in pair_points:
        by_stat_var.setdefault(pair[0], []).append(pair)
    graph = conversion_graph_reader(conversion.graph, stat_vars=list(by_stat_var))
    # One request's view of the cache, so every `StatVar` converts against the same tables.
    conversion = replace(conversion, rate_cache=conversion.rate_cache.for_request())
    points: dict[Pair, Points] = {}
    conversions: dict[Pair, SeriesConversion] = {}
    left_out: dict[str, str] = {}
    omitted: dict[Pair, str] = {}
    for stat_var, pairs in by_stat_var.items():
        selections = facet_selections(
            conversion.elected.get(stat_var, ()), (facet.unit, provenance_axis(facet))
        )
        if selections is None:
            logger.warning(
                "bulk preview of %s left out: no unit decision elected unit %s of facet %s",
                stat_var,
                facet.unit,
                facet.facet_id,
            )
            left_out[stat_var] = _FACET_NOT_ELECTED
            continue
        try:
            converted, record = _convert_member(
                stat_var, pairs, pair_points, selections, conversion=conversion, graph=graph
            )
        except _REFUSALS as exc:
            logger.warning(
                "bulk preview of %s left out: its conversion refused after the unit gate passed",
                stat_var,
                exc_info=True,
            )
            cause = getattr(exc, "cause", None)
            left_out[stat_var] = f"{exc.code}: {cause}" if cause else exc.code
            continue
        points.update(converted)
        if record is not None:
            conversions.update(dict.fromkeys(converted, SeriesConversion.from_record(record)))
            omitted.update(_omitted_pairs(pairs, converted, record))
    return ConvertedPairs(
        points=points, conversions=conversions, left_out=left_out, omitted=omitted
    )


def _omitted_pairs(
    pairs: Sequence[Pair], converted: Mapping[Pair, Points], record: ConversionRecord
) -> dict[Pair, str]:
    codes = dict.fromkeys(
        (entity for entity, _years in record.deflator_omitted), DEFLATOR_MISSING_OMITTED
    ) | dict.fromkeys(record.omitted_entities, CURRENCY_UNMAPPED_OMITTED)
    omitted: dict[Pair, str] = {}
    for pair in pairs:
        if pair in converted:
            continue
        code = next((codes[dcid] for _role, dcid in pair[1] if dcid in codes), None)
        if code is not None:
            omitted[pair] = code
    return omitted


def _left_out_text(converted: ConvertedPairs) -> str:
    parts: list[str] = []
    if converted.left_out:
        named = ", ".join(f"{sv} ({cause})" for sv, cause in sorted(converted.left_out.items()))
        parts.append(
            f"{len(converted.left_out)} measure(s) whose points did not convert to the unit "
            f"asked: {named}"
        )
    if converted.omitted:
        ranked = sorted(converted.omitted.items())
        named = ", ".join(
            f"{sv} at {' / '.join(dcid for _role, dcid in role_tuple)} ({code})"
            for (sv, role_tuple), code in ranked[:_MAX_NAMED_OMITTED]
        )
        rest = len(ranked) - _MAX_NAMED_OMITTED
        parts.append(
            f"{len(ranked)} series whose every row the conversion left out: {named}"
            + (f", and {rest} more" if rest > 0 else "")
        )
    return "; and ".join(parts)


def left_out_warning(
    converted: ConvertedPairs | None, also: Warning | None = None
) -> Warning | None:
    """The one warning of a partly converted bulk read, which includes `also` since a read returns
    one.
    """
    if converted is None or not converted.leaves_out:
        return also
    message = f"the preview leaves out {_left_out_text(converted)}."
    if also is not None:
        message = f"{message} Also: {also.message}"
    return Warning(code=OBSERVATIONS_CONVERTED_SCOPE_UNSUPPORTED, severity="warn", message=message)


def left_out_omission(converted: ConvertedPairs) -> tuple[SpecObservations, Warning]:
    """The omitted preview and warning when conversion left out everything with points."""
    message = (
        "the observation preview shows no series: the conversion to the unit asked leaves "
        f"out {_left_out_text(converted)}."
    )
    return (
        omitted_observations(OBSERVATIONS_CONVERTED_SCOPE_UNSUPPORTED, message),
        Warning(code=OBSERVATIONS_CONVERTED_SCOPE_UNSUPPORTED, severity="warn", message=message),
    )


def conversion_failed_omission(exc: Exception) -> tuple[SpecObservations, Warning]:
    """The omitted preview and warning for a conversion read that raised. Coverage stands."""
    logger.warning("bulk preview conversion failed; delivering no observations", exc_info=exc)
    if isinstance(exc, READ_DEADLINE_ERRORS):
        message = (
            "the conversion of the bulk observation preview did not finish before the "
            "request deadline; coverage stands, series were not populated."
        )
        return (
            omitted_observations(OBSERVATIONS_TIMED_OUT, message),
            Warning(code=OBSERVATIONS_TIMED_OUT, severity="warn", message=message),
        )
    message = (
        "a read the conversion of the bulk observation preview needs failed; coverage "
        "stands, series were not populated."
    )
    return (
        omitted_observations(OBSERVATIONS_BULK_FETCH_FAILED, message),
        Warning(code=OBSERVATIONS_BULK_FETCH_FAILED, severity="warn", message=message),
    )


def _convert_member(
    stat_var: str,
    pairs: Sequence[Pair],
    pair_points: Mapping[Pair, Points],
    selections: Mapping[str, FacetSelection],
    *,
    conversion: BulkConversion,
    graph: GraphReader,
) -> tuple[dict[Pair, Points], ConversionRecord | None]:
    # A bulk pair binds every role its `StatVar` declares.
    declared_roles = tuple(role for role, _dcid in pairs[0][1])
    request = MaterialisationRequest(
        stat_var=f"dcid:{stat_var}",
        role_bindings={},
        declared_roles=declared_roles,
        facet_bindings={"unit": FacetBinding(state="request", request=conversion.unit_request)},
        window=RequestedWindow(kind="all"),
    )
    plan = plan_member_conversion(
        request=request,
        selections=selections,
        graph=graph,
        sdmx=conversion.sdmx,
        rate_cache=conversion.rate_cache,
        deadline=conversion.deadline,
    )
    table = _rows(pairs, pair_points, declared_roles=declared_roles, selections=selections)
    kept, currencies = omit_unmapped_rows(plan, table, served=table)
    converted, record = apply_member_conversion(
        plan, kept, declared_roles=declared_roles, currencies=currencies
    )
    pair_of = {tuple(dict(pair[1])[role] for role in declared_roles): pair for pair in pairs}
    entities = zip(*(converted[role].to_pylist() for role in declared_roles), strict=True)
    values = observed_values(converted[VALUE_COLUMN]).to_pylist()
    dates = cast("list[str]", converted[_TIME_PERIOD].to_pylist())
    out: dict[Pair, Points] = {}
    for bound, date, value in zip(entities, dates, values, strict=True):
        out.setdefault(pair_of[bound], []).append((date, value))
    return out, record


def _rows(
    pairs: Sequence[Pair],
    pair_points: Mapping[Pair, Points],
    *,
    declared_roles: tuple[str, ...],
    selections: Mapping[str, FacetSelection],
) -> pa.Table:
    columns: dict[str, list[str | None]] = {role: [] for role in declared_roles}
    periods: list[str] = []
    values: list[str] = []
    for pair in pairs:
        bound = dict(pair[1])
        for date, value in pair_points[pair]:
            for role in declared_roles:
                columns[role].append(bound[role])
            periods.append(date)
            values.append("" if value is None else repr(value))
    unit = selections["unit"].ref
    facet_id = selections["unit"].dispatch_facet_id
    return pa.table(
        {
            **{role: pa.array(column, type=pa.string()) for role, column in columns.items()},
            _TIME_PERIOD: pa.array(periods, type=pa.string()),
            VALUE_COLUMN: pa.array(values, type=pa.string()),
            _UNIT: pa.array([unit] * len(periods), type=pa.string()),
            _FACET_ID: pa.array([facet_id] * len(periods), type=pa.string()),
        }
    )
