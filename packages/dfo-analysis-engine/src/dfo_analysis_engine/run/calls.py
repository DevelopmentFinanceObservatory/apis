"""One verb call over admitted frames: the checks around the engine, the call, its ids and facts.

Parameters are canonicalised as `identity` does before the `ops_` id, so the engine runs in the
order the id was minted from. `aggregate` and `rank` refuse a thin grid before reducing a value. The
`ocv_` covers the `ops_` id, each distinct input `cv_` once and the execution identity. A two-sided
verb with no second slot reads its first input twice. Refusals raise `AnalysisRefused`.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import TYPE_CHECKING, Any, Literal, cast

import pyarrow as pa
import rfc8785
from dfo_frame_grammar import Frame, TimeGrain
from dfo_frame_grammar.content_version import frame_sha256, mint_content_version
from dfo_frame_grammar.grammar import (
    FACET_IDENTITY_COLUMNS,
    REPORTING_ORGANISATION_COLUMN,
    STAT_VAR_COLUMN,
    TIME_PERIOD_COLUMN,
    UNIT_COLUMN,
    ComposedUnit,
    parse_time_period,
)
from pydantic import ValidationError

from dfo_analysis_engine.identity.execution_identity import (
    ExecutionIdentity,
    current_execution_identity,
)
from dfo_analysis_engine.identity.identity import (
    OpSpecIdentityError,
    OpSpecVariant,
    mint_toolkit_content_version,
    op_spec_hash_for,
    sorted_unique_predicates,
    sorted_unique_strings,
)
from dfo_analysis_engine.kernel.columnar import (
    count_distinct,
    distinct,
    named_reporters,
    no_sets,
    row_cells,
    with_reporter_cells,
)
from dfo_analysis_engine.kernel.common import (
    ExclusionReason,
    ExclusionSide,
    FacetHeterogeneousError,
    FloorGrid,
    Units,
    breakdown_columns,
    resolve_facets,
)
from dfo_analysis_engine.kernel.memberships import Amounts
from dfo_analysis_engine.refusal import (
    AnalysisRefused,
    Refusal,
)
from dfo_analysis_engine.run.amounts import Feed
from dfo_analysis_engine.run.artifact import Exclusion, Interval, Observation, Time
from dfo_analysis_engine.run.engine_refusals import (
    CompositeComponent,
    composite_refusal,
    refusal_for_engine_error,
)
from dfo_analysis_engine.run.move_facts import (
    MoveFacts,
    RoleMoveFacts,
    SummedRead,
    period_facts,
)
from dfo_analysis_engine.run.result import VerbResult
from dfo_analysis_engine.spec.frame_ref import FrameRef
from dfo_analysis_engine.spec.op_spec import (
    WINDOW_BOUNDS,
    GrowthOpSpec,
    OpSpecAdapter,
    OpSpecRequestAdapter,
    OpSpecRequestVariant,
    OrderedThresholdPredicateRequest,
    ParameterInvalid,
    Predicate,
    PredicateAdapter,
    RelativeYear,
    RollingRef,
    check_relative_bound,
    latest_fills,
)
from dfo_analysis_engine.spec.recipe import RollingRefInvalid, parse_rolling_ref
from dfo_analysis_engine.spec.steps import Step
from dfo_analysis_engine.verbs.aggregate import (
    UntypedCodeGroupError,
    refuse_untyped_code_groups,
)
from dfo_analysis_engine.verbs.leave_out import LeavingOut, LeftOutMember
from dfo_analysis_engine.verbs.side_read import SideRead
from dfo_analysis_engine.vocabulary.time_grain import distinct_time_grains, is_interval, time_grain

if TYPE_CHECKING:
    from pydantic_core import ErrorDetails

__all__ = [
    "DEFAULT_COVERAGE_FLOOR",
    "DEFAULT_MAX_FRAME_ROWS",
    "CarriedFacts",
    "CarryRule",
    "DerivedMarker",
    "DroppedSeries",
    "Input",
    "VerbCall",
    "admit",
    "build_op_spec",
    "build_op_spec_request",
    "canonical_columns",
    "canonical_predicates",
    "carry",
    "carry_rule",
    "derive_frame_content_version",
    "lift_relative_years",
    "mint_identity",
    "op_spec_hash_checked",
    "refused_parameter",
    "relative_year",
    "rolling_ref",
    "states_relative_year",
]

_ROLLING = "rolling"

DEFAULT_COVERAGE_FLOOR = 0.5

DEFAULT_MAX_FRAME_ROWS = 250_000

_ORDINAL_REASON = (
    "names a per-period rank's own output (or a result derived from one), whose value "
    "column holds a rank position"
)


@dataclass(frozen=True, kw_only=True)
class DerivedMarker:
    """What a result tells the verbs that read it: ratio already, inherited `StatVar`, rank
    positions. Every verb ORs its inputs' flags onward.
    """

    dimensionless: bool = False
    inherited_stat_var: bool = False
    ordinal: bool = False
    reason: str = ""

    def detail(self) -> dict[str, object]:
        detail: dict[str, object] = {}
        if self.dimensionless:
            detail["dimensionless"] = True
        if self.inherited_stat_var:
            detail["inherited_stat_var"] = True
        if self.ordinal:
            detail["ordinal"] = True
        if self.reason:
            detail["reason"] = self.reason
        return detail


def merged_marker(
    inherited: Sequence[DerivedMarker | None],
    *,
    dimensionless: bool = False,
    inherited_stat_var: bool = False,
    ordinal: bool = False,
) -> DerivedMarker | None:
    present = [marker for marker in inherited if marker is not None]
    merged = DerivedMarker(
        dimensionless=dimensionless or any(marker.dimensionless for marker in present),
        inherited_stat_var=inherited_stat_var
        or any(marker.inherited_stat_var for marker in present),
        ordinal=ordinal or any(marker.ordinal for marker in present),
        reason="; ".join(dict.fromkeys(marker.reason for marker in present if marker.reason)),
    )
    if not (merged.dimensionless or merged.inherited_stat_var or merged.ordinal):
        return None
    return merged


@dataclass(frozen=True, kw_only=True)
class CarriedFacts:
    """Facts about measure and periods that rows cannot state, copied from roots through each verb.

    A None `complete_through` leaves no period complete.
    """

    additive_across_entities: bool | None = None
    dimensionless: bool | None = None
    complete_through: str | None = None


_UNKNOWN = CarriedFacts()

type LeftOutNames = Mapping[str, frozenset[LeftOutMember]]


@dataclass(frozen=True, kw_only=True)
class Input:
    """A frame a verb reads, admitted (`admit`).

    A derived input's `reporting_organisation` column has its reporter cells
    (`columnar.READ_SEPARATOR`). `amounts` is None where each row is one amount or no one asks.
    """

    frame: Frame
    content_version: str
    span: str | None
    time: Time
    marker: DerivedMarker | None = None
    components: tuple[CompositeComponent, ...] = ()
    carried: CarriedFacts = _UNKNOWN
    amounts: Amounts | None = None
    known: Any = None
    left_out: LeftOutNames = field(default_factory=dict)


logger = logging.getLogger(__name__)

_NAMED_SPANS = 2


def admit(
    frame: Frame,
    *,
    content_version: str,
    time: Time | None = None,
    marker: DerivedMarker | None = None,
    components: Sequence[CompositeComponent] = (),
    carried: CarriedFacts = _UNKNOWN,
    amounts: Amounts | None = None,
    left_out: LeftOutNames | None = None,
) -> Input:
    """Admit `frame` if its periods are points at one grain or one span, else raise
    `mixed_time_grain`.

    A span's default `Interval` has unknown contiguity, since nothing says which periods a source
    collapsed into it.
    """
    periods = cast("list[str]", frame.table.column(TIME_PERIOD_COLUMN).unique().to_pylist())
    _check_periods(periods)
    span = periods[0] if len(periods) == 1 and is_interval(periods[0]) else None
    if time is None:
        if span is None:
            time = Observation()
        else:
            cell = parse_time_period(span)
            time = Interval(start=cell.start, end=cell.end, contiguous=None)
    return Input(
        frame=frame,
        content_version=content_version,
        span=span,
        time=time,
        marker=marker,
        components=tuple(components),
        carried=carried,
        amounts=amounts,
        left_out=left_out or {},
    )


def _check_periods(periods: Sequence[str]) -> None:
    first_by_grain: dict[TimeGrain, str] = {}
    spans: list[str] = []
    points: list[str] = []
    for period in sorted(periods):
        cell = parse_time_period(period)
        first_by_grain.setdefault(cell.grain, period)
        if cell.start != cell.end:
            if len(spans) < _NAMED_SPANS:
                spans.append(period)
        elif not points:
            points.append(period)
    grains = distinct_time_grains(first_by_grain.values())
    if len(grains) > 1:
        raise AnalysisRefused(
            Refusal.mixed_time_grain(
                grains=list(grains), periods=[first_by_grain[grain] for grain in grains]
            )
        )
    if spans and len(periods) > 1:
        raise AnalysisRefused(
            Refusal.mixed_time_grain(grains=list(grains), periods=[*spans, *points])
        )


def derive_frame_content_version(frame: Frame) -> str:
    return mint_content_version(frame_sha256=frame_sha256(frame))


_MAX_RENDERED_INPUT_CHARS = 80


def _validation_detail(exc: ValidationError) -> str:
    lines = []
    for error in exc.errors():
        location = ".".join(str(part) for part in error["loc"])
        lines.append(f"{location}: {_error_line(error)}")
    return "\n".join(lines)


def _error_line(error: ErrorDetails) -> str:
    line = error["msg"]
    if "input" in error:
        rendered_input = repr(error["input"])
        if len(rendered_input) <= _MAX_RENDERED_INPUT_CHARS:
            line = f"{line} (got {rendered_input})"
    return line


def build_op_spec(arguments: Mapping[str, Any]) -> OpSpecVariant:
    """Raises AnalysisRefused `op_spec_invalid`, naming a relative year where that is all that keeps
    `arguments` from being executable, since only the analysis door fills one.
    """
    try:
        return OpSpecAdapter.validate_python(dict(arguments))
    except ValidationError as exc:
        request = build_op_spec_request(arguments)
        place = _relative_place(request)
        if place is None:
            raise AnalysisRefused(Refusal.op_spec_invalid(detail=_validation_detail(exc))) from exc
        raise AnalysisRefused(
            Refusal.op_spec_invalid(
                detail=f"{place} is a relative year, which only the analysis door fills from "
                "the latest period"
            )
        ) from exc


def build_op_spec_request(arguments: Mapping[str, Any]) -> OpSpecRequestVariant:
    """A request may use `RelativeYear`. Raises AnalysisRefused `op_spec_invalid`."""
    try:
        return OpSpecRequestAdapter.validate_python(dict(arguments))
    except ValidationError as exc:
        raise AnalysisRefused(Refusal.op_spec_invalid(detail=_validation_detail(exc))) from exc


def _relative_place(op_spec: OpSpecRequestVariant) -> str | None:
    for bound in WINDOW_BOUNDS:
        if isinstance(getattr(op_spec, bound, None), RelativeYear):
            return bound
    for predicate in getattr(op_spec, "predicates", ()):
        if isinstance(predicate, OrderedThresholdPredicateRequest) and isinstance(
            predicate.value, RelativeYear
        ):
            return f"the {predicate.column} threshold"
    return None


def relative_year(value: object, *, at: str) -> RelativeYear | None:
    """An object in place of a period is a relative year, so one that does not parse is refused.

    Raises AnalysisRefused `op_spec_invalid`.
    """
    if not isinstance(value, Mapping):
        return None
    try:
        return RelativeYear.model_validate(value)
    except ValidationError as exc:
        invalid = ParameterInvalid(at, exc)
        raise refused_parameter(invalid) from invalid


def rolling_ref(value: object, *, at: str) -> RollingRef | None:
    """Raises AnalysisRefused `op_spec_invalid`."""
    try:
        return parse_rolling_ref(value, at=at)
    except RollingRefInvalid as exc:
        raise refused_parameter(exc) from exc


def lift_relative_years(parameters: dict[str, Any], *, verb: object) -> bool:
    """Move relative years from periods into the rolling overlay; return whether one was moved.

    The op-spec's rules decide next, so a bound the overlay also states refuses. Raises
    AnalysisRefused `op_spec_invalid`.
    """
    if not states_relative_year(parameters, verb=verb):
        return False
    lifted = False
    for bound in WINDOW_BOUNDS:
        if (relative := relative_year(parameters.get(bound), at=bound)) is None:
            continue
        overlay = _overlay(parameters)
        at = f"{_ROLLING}.{bound}"
        stated = overlay.get(bound)
        try:
            if stated is not None and not isinstance(stated, Mapping):
                raise ParameterInvalid(at, TypeError("must be a rolling reference object"))
            check_relative_bound(bound, relative, rolling_ref(stated, at=at))
        except ParameterInvalid as invalid:
            raise refused_parameter(invalid) from invalid
        overlay[bound] = relative.as_rolling_ref().model_dump()
        parameters[bound] = None
        lifted = True
    predicates = parameters.get("predicates")
    for index, predicate in enumerate(predicates if isinstance(predicates, list) else ()):
        if not isinstance(predicate, dict):
            continue
        at = f"predicates.{index}"
        if (relative := relative_year(predicate.get("value"), at=f"{at}.value")) is None:
            continue
        try:
            OrderedThresholdPredicateRequest.model_validate(predicate)
        except ValidationError as exc:
            invalid = ParameterInvalid(at, exc)
            raise refused_parameter(invalid) from invalid
        predicate[_ROLLING] = relative.as_rolling_ref().model_dump()
        predicate["value"] = None
        _overlay(parameters)
        lifted = True
    return lifted


def states_relative_year(parameters: Mapping[str, Any], *, verb: object) -> bool:
    """Whether a request's `parameters` have a relative year in place of a period, so that a caller
    can refuse a misplaced one before reading a frame. Raises AnalysisRefused `op_spec_invalid`.
    """
    fills = latest_fills(verb)
    places = [(bound, bound, parameters.get(bound)) for bound in WINDOW_BOUNDS]
    predicates = parameters.get("predicates")
    if isinstance(predicates, list):
        places += [
            ("value", f"predicates.{index}.value", predicate.get("value"))
            for index, predicate in enumerate(predicates)
            if isinstance(predicate, Mapping)
        ]
    stated = False
    for place, at, value in places:
        if relative_year(value, at=at) is None:
            continue
        if place not in fills:
            invalid = ParameterInvalid(
                at, ValueError(f"must be a period, since {verb} declares none here to fill")
            )
            raise refused_parameter(invalid) from invalid
        stated = True
    return stated


def _overlay(parameters: dict[str, Any]) -> dict[str, Any]:
    """Raises AnalysisRefused `op_spec_invalid` for an overlay that is not an object."""
    overlay = parameters.get(_ROLLING)
    if overlay is None:
        overlay = parameters[_ROLLING] = {}
    if not isinstance(overlay, dict):
        raise AnalysisRefused(Refusal.op_spec_invalid(detail="rolling: must be an object"))
    return overlay


def refused_parameter(invalid: ParameterInvalid) -> AnalysisRefused:
    error = invalid.error
    if not isinstance(error, ValidationError):
        return AnalysisRefused(Refusal.op_spec_invalid(detail=f"{invalid.at}: {error}"))
    lines = []
    for entry in error.errors():
        location = ".".join([invalid.at, *(str(part) for part in entry["loc"])])
        lines.append(f"{location}: {_error_line(entry)}")
    return AnalysisRefused(Refusal.op_spec_invalid(detail="\n".join(lines)))


def op_spec_hash_checked(op_spec: OpSpecVariant) -> str:
    """Raises AnalysisRefused `op_spec_invalid` for a duplicate array entry or a non-finite number."""
    try:
        return op_spec_hash_for(op_spec)
    except (OpSpecIdentityError, rfc8785.CanonicalizationError) as exc:
        raise AnalysisRefused(Refusal.op_spec_invalid(detail=str(exc))) from exc


def mint_identity(
    op_spec: OpSpecVariant, *, input_content_versions: Sequence[str]
) -> tuple[str, ExecutionIdentity, str]:
    op_spec_hash = op_spec_hash_checked(op_spec)
    execution_identity = current_execution_identity()
    content_version = mint_toolkit_content_version(
        op_spec_hash=op_spec_hash,
        input_content_versions=input_content_versions,
        execution_identity=execution_identity,
    )
    return op_spec_hash, execution_identity, content_version


def canonical_columns(columns: Sequence[str], *, description: str) -> tuple[str, ...]:
    """NFC-normalised and sorted as `identity` does. Raises AnalysisRefused for a duplicate."""
    try:
        return tuple(sorted_unique_strings(columns, description=description))
    except OpSpecIdentityError as exc:
        raise AnalysisRefused(Refusal.op_spec_invalid(detail=str(exc))) from exc


def canonical_predicates(predicates: Sequence[Predicate]) -> tuple[Predicate, ...]:
    """Sorted as `identity` does. Raises AnalysisRefused for a duplicate."""
    try:
        canonical = sorted_unique_predicates(
            [predicate.model_dump(mode="json") for predicate in predicates]
        )
    except OpSpecIdentityError as exc:
        raise AnalysisRefused(Refusal.op_spec_invalid(detail=str(exc))) from exc
    return tuple(PredicateAdapter.validate_python(entry) for entry in canonical)


def binding(entity: Mapping[str, str]) -> dict[str, str]:
    """Sorted keys, so a refusal lists them in one order."""
    return dict(sorted(entity.items()))


def input_content_versions(first: Input, second: Input, *, second_set: bool) -> list[str]:
    if not second_set or second.content_version == first.content_version:
        return [first.content_version]
    return [first.content_version, second.content_version]


def run_with_refusals[T](
    verb: str,
    engine: Callable[[], T],
    inputs: Sequence[Input],
    *,
    lacking: Callable[[], Mapping[str, Sequence[int]]] | None = None,
) -> T:
    """Maps engine exceptions to `verb`'s refusals."""
    try:
        return engine()
    except Exception as exc:
        refusal = refusal_for_engine_error(verb, exc, lacking=lacking)
        if refusal is None:
            raise
        components = (frame.components for frame in inputs)
        raise AnalysisRefused(composite_refusal(refusal, components)) from exc


def refuse_untyped_keys(frame: Input, keys: Mapping[str, str], *, table: pa.Table) -> None:
    """Refuse keys that merge places with no ISO code within `table`, the rows the verb keeps.

    `growth` and the two-input engines check their rows themselves.
    """
    try:
        refuse_untyped_code_groups(frame.frame, keys, table=table)
    except UntypedCodeGroupError as exc:
        refusal = Refusal.untyped_code_group(
            parameter=exc.parameter, column=exc.column, role=exc.role, places=list(exc.places)
        )
        raise AnalysisRefused(composite_refusal(refusal, [frame.components])) from exc


def keyed(parameter: str, columns: Iterable[str]) -> dict[str, str]:
    return dict.fromkeys(columns, parameter)


def require_measured(inputs: Sequence[tuple[str, Input]]) -> None:
    for label, frame in inputs:
        if frame.marker is not None and frame.marker.ordinal:
            raise AnalysisRefused(
                Refusal.derived_input_ordinal(reason=f"{label} {_ORDINAL_REASON}")
            )


def check_coverage(
    fraction: float,
    *,
    floor: float,
    skipped: int,
    columns: Sequence[str],
    allow_sparse_breakdowns: bool,
) -> None:
    if fraction < floor:
        raise AnalysisRefused(
            Refusal.coverage_insufficient(
                realised_coverage_fraction=fraction,
                floor=floor,
                skipped_cell_count=skipped,
                breakdown_columns=() if allow_sparse_breakdowns else breakdown_columns(columns),
            )
        )


_ABSENT_CAP = 10


def _period_count(*, start: str, end: str, grain: TimeGrain) -> int | None:
    """None for a day that is no calendar date."""
    if grain == "year":
        return int(end) - int(start) + 1
    if grain == "month":
        return (int(end[:4]) - int(start[:4])) * 12 + (int(end[5:7]) - int(start[5:7])) + 1
    try:
        return date.fromisoformat(end).toordinal() - date.fromisoformat(start).toordinal() + 1
    except ValueError:
        return None


def _periods(*, start: str, end: str, grain: TimeGrain) -> Iterator[str]:
    if grain == "year":
        yield from (str(year) for year in range(int(start), int(end) + 1))
        return
    if grain == "month":
        year, month = int(start[:4]), int(start[5:7])
        last = (int(end[:4]), int(end[5:7]))
        while (year, month) <= last:
            yield f"{year:04d}-{month:02d}"
            year, month = (year + 1, 1) if month == 12 else (year, month + 1)
        return
    current, last_day = date.fromisoformat(start), date.fromisoformat(end)
    while True:
        yield current.isoformat()
        if current >= last_day:
            return
        current += timedelta(days=1)


def interval(*, start: str, end: str, observed: Sequence[str]) -> Interval:
    grain = time_grain(start)
    total = _period_count(start=start, end=end, grain=grain)
    if total is None:
        return Interval(start=start, end=end, contiguous=None)
    observed_set = set(observed)
    absent_count = total - len(observed_set)
    if absent_count <= 0:
        return Interval(start=start, end=end, contiguous=True)
    absent: list[str] = []
    for period in _periods(start=start, end=end, grain=grain):
        if len(absent) >= _ABSENT_CAP:
            break
        if period not in observed_set:
            absent.append(period)
    return Interval(
        start=start, end=end, contiguous=False, absent=tuple(absent), absent_count=absent_count
    )


def merged_time(own: Interval | None, inputs: Sequence[Input]) -> Time:
    if own is not None:
        return own
    return next((frame.time for frame in inputs if isinstance(frame.time, Interval)), Observation())


@dataclass(frozen=True, kw_only=True)
class Outcome:
    """What one verb's engine gave, and what the call adds to it. `feeds` are the rows whose
    amounts the result's values count (`run.amounts.fed`), and `names_rows` says that a row may name
    its one amount itself, as a verb that keeps the variable's rows gives. `divisor` are the
    rows of the sums the values are divided by. `cells_short` is the grid of a call served below the
    coverage floor. `check_coverage` refuses a result below that floor, None for a call the floor
    does not hold."""

    result: Any
    input_content_versions: list[str]
    marker: DerivedMarker | None
    own_interval: Interval | None = None
    dropped_key_count: int = 0
    right_dropped_key_count: int = 0
    ranked_before_limit: int | None = None
    sides: Mapping[str, str] | None = None
    reporters_summed: int = 0
    summed_reporters: pa.Array = field(default_factory=no_sets)
    feeds: tuple[Feed, ...] = ()
    names_rows: bool = False
    divisor: Feed | None = None
    cells_short: FloorGrid | None = None
    check_coverage: Callable[[], None] | None = None


@dataclass(frozen=True, kw_only=True)
class DroppedSeries:
    coordinates: tuple[tuple[str, str], ...]
    reason: ExclusionReason
    side: ExclusionSide | None
    rows: int


@dataclass(frozen=True, kw_only=True)
class VerbCall:
    """One verb call's result.

    `reporters_summed` is the most overlapping reporters one value adds, 0 where none adds two;
    `summed_reporters` the sets behind it. `reporter_cells` has one cell per row, which a next call
    reads in place of the column (`as_input`). `framed_reporters` are those the result counts.
    `step` is None when it could not be built. `cells_short` is set only for a call served below the
    coverage floor. `unsure_at` are places where two amounts taken together may differ in unit.
    """

    ref: FrameRef
    frame: Frame
    frame_content_version: str
    canonical_op_spec: dict[str, Any]
    execution_identity: ExecutionIdentity
    exclusions: tuple[Exclusion, ...]
    time: Time
    marker: DerivedMarker | None
    components: tuple[CompositeComponent, ...]
    carried: CarriedFacts
    carry_rule: CarryRule
    shape: VerbResult = field(repr=False)
    sides: Mapping[str, str] | None = None
    result: Any = field(repr=False)
    dropped: tuple[DroppedSeries, ...] = field(default=(), repr=False)
    step: Step | None = field(repr=False)
    reporters_summed: int = 0
    summed_reporters: pa.Array = field(default_factory=no_sets, repr=False)
    reporter_cells: pa.Array | None = field(default=None, repr=False)
    framed_reporters: frozenset[str] = frozenset()
    amounts: Amounts | None = field(default=None, repr=False)
    cells_short: FloorGrid | None = None
    unsure_at: frozenset[str] = frozenset()
    left_out: LeftOutNames = field(default_factory=dict)
    reads: tuple[SideRead, ...] = field(default=(), repr=False)
    left_out_before: tuple[tuple[str, LeavingOut], ...] = ()

    def as_input(self) -> Input:
        """Raises AnalysisRefused `mixed_time_grain`."""
        return admit(
            with_reporter_cells(self.frame, self.reporter_cells),
            content_version=self.frame_content_version,
            time=self.time,
            marker=self.marker,
            components=self.components,
            carried=self.carried,
            amounts=self.amounts,
            left_out=self.left_out,
        )


def framed_reporters(
    frame: Frame,
    *,
    cells: pa.Array | None,
    inputs: Sequence[Input],
    overlapping: frozenset[str],
) -> frozenset[str]:
    """The members of `overlapping` that a result counts, from the rows its values read.

    A row of no matched pair counts nothing. Without a reporter column, every input row counts.
    """
    if REPORTING_ORGANISATION_COLUMN not in frame.columns:
        return frozenset().union(*(_input_reporters(each, overlapping) for each in inputs))
    return named_reporters(
        cells if cells is not None else frame.table.column(REPORTING_ORGANISATION_COLUMN),
        overlapping,
    )


def _input_reporters(read: Input, overlapping: frozenset[str]) -> frozenset[str]:
    return named_reporters(row_cells(read.frame.table), overlapping)


def check_slots(op_spec: OpSpecVariant, inputs: Mapping[str, Input]) -> None:
    named = {
        name
        for name in type(op_spec).model_fields
        if name.endswith("frame_ref") and getattr(op_spec, name) is not None
    }
    if named != set(inputs):
        raise AnalysisRefused(
            Refusal.op_spec_invalid(
                detail=(
                    f"the op-spec names the frame slots {sorted(named)}, and the call "
                    f"was given frames for {sorted(inputs)}"
                )
            )
        )


# Ratios, as a relative `growth` is too, so their sum is no total. An absolute growth's sum is the
# difference of totals.
_RATIO_VERBS = frozenset({"share_of", "quotient_of"})


def _ratio_result(op_spec: OpSpecVariant) -> bool:
    return str(op_spec.verb) in _RATIO_VERBS or (
        isinstance(op_spec, GrowthOpSpec) and op_spec.change == "relative"
    )


# Verbs additive where every input is, subject to `carry_rule`.
_ADDITIVE_VERBS = frozenset({"aggregate", "compare", "filter", "growth", "join", "rank", "sum_of"})

# None is a `rank` that reduces nothing.
ADDITIVE_AGGREGATIONS = frozenset({None, "sum"})


def _agreed(values: Sequence[bool | None]) -> bool | None:
    if False in values:
        return False
    return True if values and all(values) else None


@dataclass(frozen=True, kw_only=True)
class CarryRule:
    """How a result takes its inputs' `additive` and `dimensionless` facts."""

    additive: Literal["inputs", "never"]
    dimensionless: Literal["inputs", "always", "unknown"]


def carry_rule(op_spec: OpSpecVariant, *, marker: DerivedMarker | None) -> CarryRule:
    """Quotients and rank positions leave `dimensionless` unknown."""
    ordinal = marker is not None and marker.ordinal
    aggregation = getattr(op_spec, "aggregation", None)
    additive_verb = (
        str(op_spec.verb) in _ADDITIVE_VERBS
        and not _ratio_result(op_spec)
        and not ordinal
        and aggregation in ADDITIVE_AGGREGATIONS
    )
    dimensionless: Literal["inputs", "always", "unknown"] = "inputs"
    if marker is not None and marker.dimensionless:
        dimensionless = "always"
    elif ordinal or str(op_spec.verb) == "quotient_of":
        dimensionless = "unknown"
    return CarryRule(additive="inputs" if additive_verb else "never", dimensionless=dimensionless)


def carry(rule: CarryRule, carried: Sequence[CarriedFacts]) -> CarriedFacts:
    """Complete through the earliest input's period."""
    additive = (
        _agreed([facts.additive_across_entities for facts in carried])
        if rule.additive == "inputs"
        else False
    )
    match rule.dimensionless:
        case "always":
            dimensionless: bool | None = True
        case "unknown":
            dimensionless = None
        case "inputs":
            dimensionless = _agreed([facts.dimensionless for facts in carried])
    bounds = [_readable_bound(facts.complete_through) for facts in carried]
    complete_through = (
        None
        if not bounds or None in bounds
        else min(cast("list[str]", bounds), key=_period_end_key)
    )
    return CarriedFacts(
        additive_across_entities=additive,
        dimensionless=dimensionless,
        complete_through=complete_through,
    )


def _readable_bound(period: str | None) -> str | None:
    """An unreadable bound is logged and read as None, so periods are incomplete and calls still
    answer.
    """
    if period is None:
        return None
    try:
        parse_time_period(period)
    except ValueError:
        logger.warning("An input's complete_through %r is no time period; read as none", period)
        return None
    return period


def _period_end_key(period: str) -> str:
    """A month is taken to end on its 31st, which only orders."""
    cell = parse_time_period(period)
    end = cell.end
    match cell.grain:
        case "year":
            return f"{end}-12-31"
        case "month":
            return f"{end}-31"
        case _:
            return end


RESULT_FACTS_MAX_CELLS = 100_000
"""The most rows a result's move facts check; a larger one states its columns' facts alone, since
checks cost seconds. Must match `frames.move_facts.MOVE_FACTS_MAX_CELLS`.
"""

RESULT_FACTS_BUDGET_S = 2.0
"""Time budget for checking a result's move facts within the request. It is tested before each
check, so it is overrun by at most one.
"""


def partial_periods(periods: Sequence[str], bound: str | None) -> list[str] | None:
    """None when no bound is stated, which leaves every period partial."""
    if bound is None:
        return None
    return [period for period in periods if _period_end_key(period) > _period_end_key(bound)]


# A check mints no id.
SHAPE_FRAME_REF = {"spec_id": "spec_" + "0" * 32, "content_version": "cv_" + "0" * 32}


def unchecked_move_facts(
    columns: Mapping[str, pa.Array | pa.ChunkedArray],
    *,
    roles: Sequence[str],
    rows: int,
    partial_periods: Collection[str] | None,
    marker: DerivedMarker | None = None,
    dimensionless: bool | None = None,
    additive_across_entities: bool | None = None,
    summed_read: SummedRead | None = None,
) -> MoveFacts:
    """Move facts from the columns alone, with no check over rows (`checked` False).

    Each fact reads distinct values only, so a reader may pass those without the rows.
    """

    def column(name: str) -> pa.Table:
        return pa.table({name: columns[name]})

    units = column(UNIT_COLUMN)
    declared = Units.of(units).declared() if units.num_rows else []
    return MoveFacts(
        rows=rows,
        periods=period_facts(
            distinct(column(TIME_PERIOD_COLUMN), TIME_PERIOD_COLUMN), partial_periods
        ),
        units=len(declared),
        stat_vars=count_distinct(column(STAT_VAR_COLUMN), STAT_VAR_COLUMN),
        facets_uniform=_facets_uniform(columns),
        additive_across_entities=additive_across_entities,
        dimensionless=dimensionless,
        ordinal=marker is not None and marker.ordinal,
        composed_unit=any(isinstance(unit, ComposedUnit) for unit in declared),
        summed_read=summed_read,
        sum_all=None,
        roles=tuple(
            RoleMoveFacts(column=role, count=count_distinct(column(role), role), sum_over=None)
            for role in roles
        ),
        calls=(),
        checked=False,
    )


def _facets_uniform(columns: Mapping[str, pa.Array | pa.ChunkedArray]) -> bool:
    """By `resolve_facets`'s rule. Axes are padded with nulls, which declare no value."""
    axes = {
        axis: (value if isinstance(value, pa.ChunkedArray) else pa.chunked_array([value]))
        for axis in FACET_IDENTITY_COLUMNS
        for value in (columns[axis],)
    }
    length = max(len(values) for values in axes.values())
    padded = pa.table(
        {
            axis: pa.chunked_array(
                [*values.chunks, pa.nulls(length - len(values), values.type)], type=values.type
            )
            for axis, values in axes.items()
        }
    )
    try:
        resolve_facets(padded, unit=None)
    except FacetHeterogeneousError:
        return False
    return True


SUM_ALL: Mapping[str, object] = {
    "verb": "aggregate",
    "group_by": [TIME_PERIOD_COLUMN],
    "aggregation": "sum",
}
SUM_OVER: Mapping[str, object] = {"verb": "aggregate", "aggregation": "sum"}

# ASCII digits only; `rank` and `growth` take no other window.
CALENDAR_YEAR = re.compile(r"[0-9]{4}")
