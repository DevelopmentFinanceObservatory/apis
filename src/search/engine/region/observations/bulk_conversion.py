"""Convert bulk preview points using the materialisation steps for per-pair reads and mints.

A bulk read serves one facet's native values across the variables it dispatches: a role read
(`bulk_role_series`) at most `observation_settings().role_bulk_series_max` pairs, a scope read
(`bulk_scope`) each place's latest point. Under a unit request (`BulkConversion`) it then
converts them, one `StatVar` at a time, through the materialise
steps every other read takes: `plan_member_conversion` decides the `StatVar`'s conversion
from the selections the answer's gate checked for the read's facet
(`convertibility.facet_selections`: the selection its unit decision elected for the facet's
unit, under the facet's provenance) and loads the recipe's tables, `omit_unmapped_rows`
leaves out the rows of entities no single currency names when the request identifies a role's
currency, and `apply_member_conversion` converts the rest. The statistical variables' conversion arcs
come in one graph read (`conversion_graph_reader`), and the tables from one request's view
of the process's rate cache (`RateTableCache.for_request`).

The answer's bound-unit gate has already checked that the plan's rows convert
(`convertibility.unit_coverage`) under the same selections, so a `StatVar` the conversion
refuses here means the tables changed under the request, or that its unit decision elected
no selection for the read's facet's unit. Its pairs are left out. A `StatVar` that converts
can still leave out every row of a pair whose entity no single currency names
(`currency_unmapped_omitted`) or whose deflator the tables lack (`deflator_missing_omitted`).
The read names both under `observations_converted_scope_unsupported` (`left_out_warning`,
`left_out_omission`), so a pair the conversion left out never reads as one without data.
A graph, SDMX or upstream-response failure, or a crossed deadline, while the conversion
reads (`UPSTREAM_READ_ERRORS`, `TimeoutError`) propagates to the bulk read, which omits
its preview (`conversion_failed_omission`), as a per-variable read does.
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
# Maximum omitted observation groups a warning names before counting the rest.
_MAX_NAMED_OMITTED = 5


class ServedFacet(Protocol):
    """The facet a bulk read serves: a role read's `RoleBulkCandidate` or a scope read's
    graph `Facet`. Its unit picks the `StatVar`'s elected selection, and its provenance axis
    value (`elected_dataset.provenance_axis`) is the one the rows convert under
    (`convertibility.facet_selections`)."""

    @property
    def facet_id(self) -> str | None: ...
    @property
    def provenance_id(self) -> str | None: ...
    @property
    def unit(self) -> str | None: ...


NATIVE_CURRENCY_SELECTION_REASON = "native_currency_preferred"
"""`FacetSelection.selection_reason`'s own literal on the unit axis
(`dfo_data_tools.materialise.facets.selection.preferred_native_unit_selection`) when a request-form
unit binding's elected facet already carries the requested `{currency,
prices: "current"}` natively -- the same condition `materialise.
member_conversion.decide_member_conversion` calls `natively_satisfied` and
runs no recipe/table/arithmetic for. `_preferred_native_unit_selection` is
tried first, over the same narrowed candidate pool `decide_member_conversion`
later re-checks: it finds a candidate carrying this reason if and only if
that pool holds one whose own unit ref already equals the requested native
currency, which is exactly `natively_satisfied`'s own test -- so this
selection_reason is read directly here rather than re-deriving the currency
comparison a second time."""


def combination_converts(selections: Mapping[str, FacetSelection]) -> bool:
    """Whether a member converted under `selections`, one elected combination, converts its
    points by arithmetic: its unit selection names a unit other than the native currency the
    request named (`NATIVE_CURRENCY_SELECTION_REASON`). Under a native selection, or none on
    the unit axis, the member is natively satisfied
    (`dfo_data_tools.materialise.conversion.member_conversion.MemberConversionPlan.natively_satisfied`)."""
    unit = selections.get("unit")
    return unit is not None and unit.selection_reason != NATIVE_CURRENCY_SELECTION_REASON


def any_combination_converts(combinations: Iterable[Mapping[str, FacetSelection]]) -> bool:
    """Whether some combination a member's unit decision elected converts by arithmetic
    (`combination_converts`), so a read serving the member under it needs a conversion."""
    return any(combination_converts(selections) for selections in combinations)


@dataclass(frozen=True)
class BulkConversion:
    """A unit request a bulk read converts its points to: the request in materialise's
    form, each `StatVar`'s elected selections (`convertibility.decide_spec_unit`), and the
    clients and rate cache the conversion reads through, under `deadline`."""

    unit_request: UnitRequest
    elected: Mapping[str, tuple[Mapping[str, FacetSelection], ...]]
    graph: GraphReader
    sdmx: MaterialiseSdmxClient
    rate_cache: RateTableCache
    deadline: float | None = None

    def converts_under(self, stat_var: str, facet: ServedFacet) -> bool:
        """Whether `stat_var` converts its points by arithmetic (`combination_converts`)
        under the one combination its points read from `facet` convert under
        (`convertibility.facet_selections`, as `convert_pairs` picks it). A mint decides the
        member's conversion from that combination, and ranks its facets within each observation group
        when it converts (`generation._convert_by_series`). False when no combination is
        elected for `facet`'s unit, which leaves the member out."""
        # Deferred to avoid the import cycle with `convertibility`.
        from search.engine.region.convertibility import facet_selections

        selections = facet_selections(
            self.elected.get(stat_var, ()), (facet.unit, provenance_axis(facet))
        )
        return selections is not None and combination_converts(selections)

    @property
    def target_unit_ref(self) -> str | None:
        """The target `CurrencyUnit`, or None for a request using a role's currency."""
        return currency_unit_ref(self.unit_request.currency)


@dataclass(frozen=True)
class ConvertedPairs:
    """The pairs' converted points, each with its `StatVar`'s conversion record narrowed to
    the fields an observation group reports (`SeriesConversion.from_record`). A pair whose rows the
    conversion left out is absent from both. `left_out` maps each `StatVar` left out whole to
    its cause: `facet_not_elected` when its unit decision elected no selection for the
    read's facet's unit, else the refusal's code and cause (`rate_coverage_gap: rate_missing`).
    `omitted` maps each pair of a converted `StatVar` whose every row the conversion left out
    to the code of the record's omission naming its entity (`ConversionRecord.omitted_entities`
    or `deflator_omitted`): `currency_unmapped_omitted` or `deflator_missing_omitted`.
    `omits_rows` says whether a conversion left out any row, of a pair that keeps others too."""

    points: dict[Pair, Points]
    conversions: dict[Pair, SeriesConversion]
    left_out: dict[str, str]
    omitted: dict[Pair, str]
    omits_rows: bool = False

    @property
    def leaves_out(self) -> bool:
        """Whether the conversion left out a `StatVar` or a pair that stored points."""
        return bool(self.left_out or self.omitted)

    @property
    def incomplete(self) -> bool:
        """Whether the conversion left out a point that was read
        (`SpecObservations.incomplete`)."""
        return self.leaves_out or self.omits_rows

    def left_out_pairs(self, pairs: Iterable[Pair]) -> set[Pair]:
        """The pairs among `pairs` the conversion left out, with their `StatVar` or one at a
        time: pairs that contain data the preview does not show."""
        return {pair for pair in pairs if pair[0] in self.left_out or pair in self.omitted}


def omits_rows(record: ConversionRecord | None) -> bool:
    """Whether the conversion of `record` left out a row, because no single currency names its
    entity (`ConversionRecord.omitted_entities`) or the deflator table lacks its value
    (`ConversionRecord.deflator_omitted`)."""
    return record is not None and bool(record.omitted_entities or record.deflator_omitted)


def convert_pairs(
    pair_points: Mapping[Pair, Points],
    *,
    facet: ServedFacet,
    conversion: BulkConversion,
) -> ConvertedPairs:
    """Convert `pair_points`, read from `facet`, to `conversion`'s unit, one `StatVar` at a
    time, under the selections the answer's gate checked (`convertibility.facet_selections`).
    A `StatVar` with no elected selection for `facet`'s unit, or whose conversion refuses, is
    logged and left out, with its cause in `left_out`. A read failure raises one of
    `UPSTREAM_READ_ERRORS` or `TimeoutError`. A pair of a converted `StatVar` whose every row
    the conversion left out is named in `omitted`."""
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
    short = False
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
        short = short or omits_rows(record)
        if record is not None:
            conversions.update(dict.fromkeys(converted, SeriesConversion.from_record(record)))
            omitted.update(_omitted_pairs(pairs, converted, record))
    return ConvertedPairs(
        points=points,
        conversions=conversions,
        left_out=left_out,
        omitted=omitted,
        omits_rows=short,
    )


def _omitted_pairs(
    pairs: Sequence[Pair], converted: Mapping[Pair, Points], record: ConversionRecord
) -> dict[Pair, str]:
    """The pairs in `pairs` for which conversion produced zero rows. The return value maps
    each pair to the code of the record's omission that names one of its entities."""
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
    """What `converted` left out: the statistical variables, each with its cause, in dcid order, then the
    omitted observation groups with their entities and codes, up to `_MAX_NAMED_OMITTED` in identity order
    and a count of the rest."""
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
    """The warning a bulk read that converted some points returns: one naming the statistical variables
    and observation groups the conversion left out (`ConvertedPairs.left_out`, `omitted`), whose message
    includes `also` after it, since a read returns one warning. `also` alone when
    nothing was left out."""
    if converted is None or not converted.leaves_out:
        return also
    message = f"the preview leaves out {_left_out_text(converted)}."
    if also is not None:
        message = f"{message} Also: {also.message}"
    return Warning(code=OBSERVATIONS_CONVERTED_SCOPE_UNSUPPORTED, severity="warn", message=message)


def left_out_omission(converted: ConvertedPairs) -> tuple[SpecObservations, Warning]:
    """The omitted preview, and its matching warning, of a bulk read whose conversion left
    out every statistical variable or observation group with points (`ConvertedPairs.leaves_out`)."""
    message = (
        "the observation preview shows no series: the conversion to the unit asked leaves "
        f"out {_left_out_text(converted)}."
    )
    return (
        omitted_observations(OBSERVATIONS_CONVERTED_SCOPE_UNSUPPORTED, message),
        Warning(code=OBSERVATIONS_CONVERTED_SCOPE_UNSUPPORTED, severity="warn", message=message),
    )


def conversion_failed_omission(exc: Exception) -> tuple[SpecObservations, Warning]:
    """The omitted preview, and its matching warning, of a bulk read whose conversion
    raised `exc`, one of `UPSTREAM_READ_ERRORS` or `TimeoutError`: `observations_timed_out`
    for a deadline, one a graph read crossed included, else `observations_bulk_fetch_failed`,
    the codes the bulk read fetch failures take. Coverage stands."""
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
    """One `StatVar`'s pairs converted, with the conversion's record."""
    # A bulk pair binds every role its `StatVar` declares (`bulk_role_series`).
    declared_roles = tuple(role for role, _dcid in pairs[0][1])
    request = MaterialisationRequest(
        stat_var=f"dcid:{stat_var}",
        role_bindings={},
        declared_roles=declared_roles,
        facet_bindings={"unit": FacetBinding(state="request", request=conversion.unit_request)},
        # The points are read. The decision reads no window.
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
    # `_rows` writes a period on every row.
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
    """The pairs' points as the observation rows materialise converts: a column per
    declared role, the period, the value as SDMX states it, the native unit, and the
    facet."""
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
