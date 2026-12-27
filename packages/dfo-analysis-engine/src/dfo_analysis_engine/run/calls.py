"""One verb call over admitted frames: the checks a verb runs around its engine,
the engine call itself, the `ops_` and `ocv_` ids of its result, and the facts
a caller renders the result from.

`call_verb` takes a validated op-spec and its input frames by slot (`frame_ref`,
and `right_frame_ref` or `denominator_frame_ref` when the op-spec sets one), and
runs the call as the verb's MCP tool runs it once its inputs are resolved:

1. Array parameters are canonicalised as `identity` normalises them before
   minting the `ops_` id (`canonical_columns`, `canonical_predicates`), and
   entity bindings get their keys sorted, so the engine runs in the order the id
   was minted from. A duplicate entry refuses `op_spec_invalid`.
2. The inputs' derived markers are checked (`DerivedMarker`): `rank`, a
   relative `growth`, `share_of` and `quotient_of` refuse a rank position
   (`derived_input_ordinal`), `quotient_of` a side that is a ratio already, and
   `growth` an input labelled with one span (`derived_input_unusable`).
3. The engine runs. A typed exception it raises becomes the verb's refusal
   (`refusal.refusal_for_engine_error`), rewritten for a composite input
   (`refusal.composite_refusal`). `aggregate` and `rank` run their checks and
   find their groups first, and refuse a grid below `coverage_floor`
   (`coverage_insufficient`) before they reduce a value (`checked_call`).
4. The `ops_` id is minted over the op-spec, and the `ocv_` content version over
   that id, each distinct input `cv_` once, and the engine's execution identity.

Inputs that fill other slots than those the op-spec names refuse
`op_spec_invalid`. A two-sided verb with no second slot reads its first input
twice and mints over one `cv_`. Every refusal is raised as `AnalysisRefused`.

`admit` makes a frame an input: its `time_period` cells must be points at one
grain or exactly one span (`mixed_time_grain`). An input includes what the next
verb reads beside its rows: its `cv_`, its time kind, its derived marker, the
composite components of the root it descends from through each first slot, and
the facts about its measure and periods its roots state (`CarriedFacts`).

A `VerbCall` has what the call computed as typed data: `shape`, the
`result.VerbResult` fields, and `sides`, the engine side each of a `compare`'s
or `sum_of`'s `data` and `other` fills (`engine.paired.DATA_SIDE`): `compare`
gives right minus left, so its `data` is `right`. A caller reads the result's
shape, exclusions, time and sides from these fields.

`VerbCall.summary()` builds the JSON object a caller renders a digest from: the
shape, the verb, the canonical op-spec's parameters, the execution identity,
the derived marker, `sides` where the call has them, and `bounded`, the engine
result in the normal envelope of the client contract's
`dfo_client_contract.analysis_summary`, with the caps it is bounded by
(`summary.bounded_summary`). No byte ceiling applies to it: the wire fits it
(`dfo_client_contract.analysis_summary.fit_summary`). A call paired by `on` is
bounded as a paired result, whose cells are its per-period rows per member
(`engine.paired.PairedResult`).

The shape's `move_facts` are the facts over the result frame, read as the
next call reads it (`move_facts`), so each aggregate refusal code is the one
`checked_call` gives that call, and each stated rank and growth call's code the one
`call_verb` gives it. `ordinal` is the result's derived marker, and
`composed_unit` its units. `additive_across_entities`, `dimensionless` and
`periods.complete_through` are copied from the roots (`CarriedFacts`).
A result of more than `RESULT_FACTS_MAX_CELLS` rows, or whose checks pass
`RESULT_FACTS_BUDGET_S`, states the facts its columns give with no check
(`MoveFacts.checked` false). `move_facts` is left out when the facts cannot be read and
when the caller asks for none (`call_verb`'s `with_move_facts`).
"""

from __future__ import annotations

import dataclasses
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
from dfo_analysis_engine.run.summary import bounded_summary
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
    "facts_stand",
    "lift_relative_years",
    "mint_identity",
    "op_spec_hash_checked",
    "refused_parameter",
    "relative_year",
    "rolling_ref",
    "states_relative_year",
]

_ROLLING = "rolling"

# The least share of the expected grid an `aggregate` or `rank` result covers.
DEFAULT_COVERAGE_FLOOR = 0.5

# The most rows a `join` may write.
DEFAULT_MAX_FRAME_ROWS = 250_000

_ORDINAL_REASON = (
    "names a per-period rank's own output (or a result derived from one), whose value "
    "column holds a rank position"
)


@dataclass(frozen=True, kw_only=True)
class DerivedMarker:
    """What a verb's result includes for the verbs that read it: whether its values
    are a ratio already (`dimensionless`: a relative growth rate or a share),
    whether it kept its input's `StatVar` (`inherited_stat_var`, a growth), and
    whether its values are rank positions (`ordinal`, a per-period rank with no
    limit). Every verb includes its inputs' flags onward, OR-ed."""

    dimensionless: bool = False
    inherited_stat_var: bool = False
    ordinal: bool = False
    reason: str = ""

    def detail(self) -> dict[str, object]:
        """The marker as a JSON object, naming only the flags that are set."""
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
    """The marker of a result whose inputs include `inherited`, with its flags
    set, or `None` when no flag is set."""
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
    """The facts about a frame's measure and periods that its rows cannot state,
    copied from its roots through each verb (`carry`). Each is None where no
    root states it.

    `additive_across_entities` is whether a sum over the frame's entities is a
    total of the same measure, `dimensionless` whether its values are pure
    numbers, and `complete_through` the last period no root serves partly
    reported or projected. A None `complete_through` does not leave any period complete."""

    additive_across_entities: bool | None = None
    dimensionless: bool | None = None
    complete_through: str | None = None


_UNKNOWN = CarriedFacts()

type LeftOutNames = Mapping[str, frozenset[LeftOutMember]]
"""The members left out of each variable's rows, by its `stat_var` cell. A variable no sum left
members out of has no entry."""


@dataclass(frozen=True, kw_only=True)
class Input:
    """A frame a verb reads, admitted (`admit`).

    `content_version` is the frame-grammar `cv_` the reading verb's `ocv_` is
    minted over. `span` is the one span its periods include, `None` for points.
    `time` is its time kind, `marker` its derived marker, `components` the
    composite components of the root it descends from, and `carried` the facts
    its roots state. `left_out` gives, by `stat_var` cell, the members the sums behind that
    variable's rows left out (`LeftOutNames`). A derived input's `frame` has its reporter cells in the
    `reporting_organisation` column (`VerbCall.as_input`), each naming the overlapping
    reporters the row's value reads beside the member it shows
    (`engine.columnar.READ_SEPARATOR`). A root's cells name its rows' one reporter each.
    `amounts` is what each value adds up (`run.amounts`), `None` where each row is one amount or
    no caller asks. `known` is what the caller knows of the frame beyond its cells
    (`policy.Rules.after`), `None` without rules."""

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

# How many spans a `mixed_time_grain` refusal names when a frame includes more than one.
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
    """`frame` as an input, or the `mixed_time_grain` refusal unless its periods
    are points at one grain or one span alone. `time` defaults to the time kind
    its cells state: an `Interval` of unknown contiguity for one span, since
    nothing says which periods a source collapsed into it, else an `Observation`.

    Raises:
        AnalysisRefused: `mixed_time_grain`.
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
    """Refuse `mixed_time_grain` unless `periods` (distinct cells) are points at
    one grain or one span alone, naming one period per grain for a grain mix, or
    two spans and one point for a span beside other periods."""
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
    """`frame`'s frame-grammar `cv_`: a hash of its canonical bytes alone."""
    return mint_content_version(frame_sha256=frame_sha256(frame))


_MAX_RENDERED_INPUT_CHARS = 80


def _validation_detail(exc: ValidationError) -> str:
    """One line per error in `exc`: its dotted location and message, and the
    offending input when its `repr` is short enough to read."""
    lines = []
    for error in exc.errors():
        location = ".".join(str(part) for part in error["loc"])
        lines.append(f"{location}: {_error_line(error)}")
    return "\n".join(lines)


def _error_line(error: ErrorDetails) -> str:
    """`error`'s message, and the offending input when its `repr` is short enough to read."""
    line = error["msg"]
    if "input" in error:
        rendered_input = repr(error["input"])
        if len(rendered_input) <= _MAX_RENDERED_INPUT_CHARS:
            line = f"{line} (got {rendered_input})"
    return line


def build_op_spec(arguments: Mapping[str, Any]) -> OpSpecVariant:
    """The op-spec `arguments` state, `verb` included, which an engine runs.

    Raises:
        AnalysisRefused: `op_spec_invalid`, naming the first place that contains a relative
            year when `arguments` parse as a request (`build_op_spec_request`) and differ
            from an executable op-spec only by relative years, which only the analysis
            door fills, and otherwise detailing the request form's errors.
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
    """The op-spec `arguments` state as a request may (`OpSpecRequest`), where a window
    bound or a `time_period` threshold may be a `RelativeYear`.

    Raises:
        AnalysisRefused: `op_spec_invalid`.
    """
    try:
        return OpSpecRequestAdapter.validate_python(dict(arguments))
    except ValidationError as exc:
        raise AnalysisRefused(Refusal.op_spec_invalid(detail=_validation_detail(exc))) from exc


def _relative_place(op_spec: OpSpecRequestVariant) -> str | None:
    """The first window bound, by name, or `time_period` threshold of `op_spec` that contains
    a `RelativeYear`, `None` when none does."""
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
    """The `RelativeYear` a request states at `at` in place of a period, `None`
    when `value` is a period or unset. An object there is a relative year, so
    one that does not parse as one is refused.

    Raises:
        AnalysisRefused: `op_spec_invalid`, from the `ParameterInvalid` naming `at`.
    """
    if not isinstance(value, Mapping):
        return None
    try:
        return RelativeYear.model_validate(value)
    except ValidationError as exc:
        invalid = ParameterInvalid(at, exc)
        raise refused_parameter(invalid) from invalid


def rolling_ref(value: object, *, at: str) -> RollingRef | None:
    """The `RollingRef` a request's rolling overlay states at `at`, `None` when `value`
    states none (`recipe.parse_rolling_ref`).

    Raises:
        AnalysisRefused: `op_spec_invalid`, from the `RollingRefInvalid` naming `at`.
    """
    try:
        return parse_rolling_ref(value, at=at)
    except RollingRefInvalid as exc:
        raise refused_parameter(exc) from exc


def lift_relative_years(parameters: dict[str, Any], *, verb: object) -> bool:
    """Move each relative year `parameters`, the parameters of a `verb` op-spec, states
    in place of a period into its rolling overlay, as its rolling reference
    (`RelativeYear.as_rolling_ref`), and leave the period to fill (`None`). Return
    whether one was.

    A relative year lifts only into a place the op-spec declares
    (`states_relative_year`). The op-spec's rules decide next. A relative window
    bound refuses when the overlay also states that bound
    (`op_spec.check_relative_bound`), as an object or as anything else. A predicate with a relative year must parse as
    an `OrderedThresholdPredicateRequest`, which takes one as a `time_period` threshold
    that states no `rolling`.

    Raises:
        AnalysisRefused: `op_spec_invalid`, from the `ParameterInvalid` naming where.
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
    """Whether `parameters`, the parameters of a `verb` op-spec as a request states them,
    contain a relative year in place of a period: in a window bound, or in the `value` of a
    predicate in a `predicates` list. A relative year stands only in a place `verb`'s
    op-spec declares, which a `latest` run fills (`op_spec.latest_fills`), so a caller can
    refuse one elsewhere before it reads any frame.

    Raises:
        AnalysisRefused: `op_spec_invalid`, from the `ParameterInvalid` naming where, for an
            object in place of a period that is no relative year (`relative_year`) and for
            a relative year in a place `verb`'s op-spec does not declare.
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
    """The rolling overlay of `parameters`, set to `{}` where it is absent or null.

    Raises:
        AnalysisRefused: `op_spec_invalid`, for an overlay that is not an object.
    """
    overlay = parameters.get(_ROLLING)
    if overlay is None:
        overlay = parameters[_ROLLING] = {}
    if not isinstance(overlay, dict):
        raise AnalysisRefused(Refusal.op_spec_invalid(detail="rolling: must be an object"))
    return overlay


def refused_parameter(invalid: ParameterInvalid) -> AnalysisRefused:
    """The `op_spec_invalid` refusal of a request's `invalid` parameter, its detail
    one line per error, each led by the parameter's location and the error's
    location inside it, when it has one."""
    error = invalid.error
    if not isinstance(error, ValidationError):
        return AnalysisRefused(Refusal.op_spec_invalid(detail=f"{invalid.at}: {error}"))
    lines = []
    for entry in error.errors():
        location = ".".join([invalid.at, *(str(part) for part in entry["loc"])])
        lines.append(f"{location}: {_error_line(entry)}")
    return AnalysisRefused(Refusal.op_spec_invalid(detail="\n".join(lines)))


def op_spec_hash_checked(op_spec: OpSpecVariant) -> str:
    """`op_spec`'s `ops_` id.

    Raises:
        AnalysisRefused: `op_spec_invalid`, for a duplicate entry in an array
            parameter or a non-finite number that reached canonicalisation.
    """
    try:
        return op_spec_hash_for(op_spec)
    except (OpSpecIdentityError, rfc8785.CanonicalizationError) as exc:
        raise AnalysisRefused(Refusal.op_spec_invalid(detail=str(exc))) from exc


def mint_identity(
    op_spec: OpSpecVariant, *, input_content_versions: Sequence[str]
) -> tuple[str, ExecutionIdentity, str]:
    """`(ops_ id, execution identity, ocv_ content version)` of `op_spec` over
    `input_content_versions`.

    Raises:
        AnalysisRefused: `op_spec_invalid`, as `op_spec_hash_checked` raises it.
    """
    op_spec_hash = op_spec_hash_checked(op_spec)
    execution_identity = current_execution_identity()
    content_version = mint_toolkit_content_version(
        op_spec_hash=op_spec_hash,
        input_content_versions=input_content_versions,
        execution_identity=execution_identity,
    )
    return op_spec_hash, execution_identity, content_version


def canonical_columns(columns: Sequence[str], *, description: str) -> tuple[str, ...]:
    """`columns` NFC-normalised and sorted, as `identity` normalises the field
    named `description` before minting the `ops_` id.

    Raises:
        AnalysisRefused: `op_spec_invalid`, for a duplicate entry.
    """
    try:
        return tuple(sorted_unique_strings(columns, description=description))
    except OpSpecIdentityError as exc:
        raise AnalysisRefused(Refusal.op_spec_invalid(detail=str(exc))) from exc


def canonical_predicates(predicates: Sequence[Predicate]) -> tuple[Predicate, ...]:
    """`predicates` in the order `identity` sorts them before minting the `ops_` id.

    Raises:
        AnalysisRefused: `op_spec_invalid`, for a duplicate predicate.
    """
    try:
        canonical = sorted_unique_predicates(
            [predicate.model_dump(mode="json") for predicate in predicates]
        )
    except OpSpecIdentityError as exc:
        raise AnalysisRefused(Refusal.op_spec_invalid(detail=str(exc))) from exc
    return tuple(PredicateAdapter.validate_python(entry) for entry in canonical)


def binding(entity: Mapping[str, str]) -> dict[str, str]:
    """An entity binding with its keys sorted, so a refusal lists them in one order."""
    return dict(sorted(entity.items()))


def input_content_versions(first: Input, second: Input, *, second_set: bool) -> list[str]:
    """The `cv_` values a two-sided verb mints over: the first input's, and the
    second's when its slot is set and it differs."""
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
    """`engine()`, with an exception `verb` refuses raised as its refusal, which
    names the composite components of `inputs` when it refuses their statistical variables, and
    the years each side is `lacking` when the two sides of a ratio share no period."""
    try:
        return engine()
    except Exception as exc:
        refusal = refusal_for_engine_error(verb, exc, lacking=lacking)
        if refusal is None:
            raise
        components = (frame.components for frame in inputs)
        raise AnalysisRefused(composite_refusal(refusal, components)) from exc


def refuse_untyped_keys(frame: Input, keys: Mapping[str, str], *, table: pa.Table) -> None:
    """Refuse an `aggregate` or `rank` whose `keys`, the columns it keys `frame` on mapped to
    the parameter naming each, merge places with no ISO code within `table`, the rows of
    `frame` the verb keeps (`engine.aggregate.refuse_untyped_code_groups`): `aggregate`'s
    checked rows and `rank`'s window. The refusal names `frame`'s composite
    components as every other refusal of the call does (`refusal.composite_refusal`). The
    `growth` engine checks its window's rows, and the two-input verbs' engines each input's
    kept rows, themselves (`engine.aggregate.refuse_untyped_code_matches`).

    Raises:
        AnalysisRefused: `role_ambiguous` (`Refusal.untyped_code_group`).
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
    """Refuse `derived_input_ordinal` for the first of `inputs` containing rank positions."""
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
    """Refuse `coverage_insufficient` below `floor`, naming `allow_sparse_breakdowns` when the
    grid over `columns` counts a `stat_var_<axis>` column it would leave out."""
    if fraction < floor:
        raise AnalysisRefused(
            Refusal.coverage_insufficient(
                realised_coverage_fraction=fraction,
                floor=floor,
                skipped_cell_count=skipped,
                breakdown_columns=() if allow_sparse_breakdowns else breakdown_columns(columns),
            )
        )


# Bound on how many missing periods `Interval.absent` names.
_ABSENT_CAP = 10


def _period_count(*, start: str, end: str, grain: TimeGrain) -> int | None:
    """How many periods `start` to `end` spans at `grain`, `None` for a day that
    is no calendar date."""
    if grain == "year":
        return int(end) - int(start) + 1
    if grain == "month":
        return (int(end[:4]) - int(start[:4])) * 12 + (int(end[5:7]) - int(start[5:7])) + 1
    try:
        return date.fromisoformat(end).toordinal() - date.fromisoformat(start).toordinal() + 1
    except ValueError:
        return None


def _periods(*, start: str, end: str, grain: TimeGrain) -> Iterator[str]:
    """Every period from `start` to `end`, at `grain`, one at a time."""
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
    """The `Interval` from `start` to `end`, contiguous when `observed` covers
    every period between them, else naming up to `_ABSENT_CAP` absent periods."""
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
    """`own` when the call collapses periods into one span, else the first
    input's `Interval`, else an `Observation`."""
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
    """One observation group a call dropped for a data gap
    (`engine.common.DATA_GAP_REASONS`): its `(column, value)` coordinates, the
    reason, the engine side it came from (`None` for a single-input verb) and
    the rows it lost."""

    coordinates: tuple[tuple[str, str], ...]
    reason: ExclusionReason
    side: ExclusionSide | None
    rows: int


@dataclass(frozen=True, kw_only=True)
class VerbCall:
    """One verb call's result.

    `ref` is the result's `{ops_, ocv_}` pair, `frame_content_version` its
    frame's `cv_`, and `canonical_op_spec` the parsed RFC 8785 op-spec its id is
    minted over. `time`, `marker`, `components` and `carried` are what a next
    call reads beside the rows (`as_input`), and `carry_rule` how `carried` was read from the
    call's inputs' (`carry`). `shape` and `sides` are described in the module docstring,
    and `result` is the engine's result, which `summary` bounds by `partition_by`, a
    rank's. `dropped` is every observation group the call dropped for a data gap, record by record, and
    `step` the call's step record (`call_steps.call_step`), `None` when it could not be
    built.
    `reporters_summed` is the most of `call_verb`'s `overlapping_reporters` one value of the
    result adds together, and 0 where no value adds two or more. A value adds the reporters
    its rows read where it adds two or more rows: a sum under `aggregate` or `rank`, a
    `sum_of`, and either side's sums of a `share_of` or `quotient_of`. A mean, maximum,
    minimum, difference, growth rate, ratio or one-row sum adds none.
    `summed_reporters` has the distinct sets of them each value adding two or more adds,
    sorted and joined by `engine.columnar.REPORTER_SEPARATOR`
    (`engine.columnar.summed_sets_of`): the evidence the count rests on, and none when
    `reporters_summed` is 0. `reporter_cells` contains one reporter cell per row of `frame`,
    which names the overlapping reporters its value reads, in any step before it, beside the
    member `frame` shows (`engine.columnar.reported`). None when no cell names any beside it.
    A next call reads them in place of the column (`as_input`), so a sum over an earlier sum
    counts the reporters that earlier sum read. `framed_reporters` are the overlapping
    reporters the result counts (`framed_reporters`): its rows', with, for a two-sided verb, the
    matched row of the other side behind each, and, for a result with no reporter column, every
    input row's. `left_out` is the result's as `Input.left_out` is an input's,
    and `reads` what the call read of each input, each under a slot the call has a frame in.
    `left_out_before` gives, by the slot of each side with a column the result drops, what the
    call reads beside the members a step before it left out of it (`leave_out.judge_dropped`).
    `amounts` is what each row of the result adds up, where `call_verb` was asked.
    `cells_short` is the grid of a call served below the coverage floor, `None` for any other.
    `unsure_at` are the places at which it takes two amounts together that may be in two units
    (`kernel.compared_units.UnitVerdict`)."""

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
    partition_by: tuple[str, ...] = ()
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

    def summary(self) -> dict[str, Any]:
        """The call's summary in its normal envelope (see the module docstring), built when
        it is asked for: a caller asks for the top call's alone."""
        header: dict[str, Any] = {
            "verb": str(self.canonical_op_spec["verb"]),
            **self.shape.model_dump(mode="json"),
            "parameters": self.canonical_op_spec["parameters"],
            "execution_identity": dataclasses.asdict(self.execution_identity),
            "derived": None if self.marker is None else self.marker.detail(),
        }
        if self.sides is not None:
            header["sides"] = dict(self.sides)
        return bounded_summary(header, self.result, partition_by=self.partition_by)

    def as_input(self) -> Input:
        """This result, admitted as the input of a next call, its `reporting_organisation`
        column with `reporter_cells`.

        Raises:
            AnalysisRefused: `mixed_time_grain`.
        """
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
    """The members of `overlapping` a call's result `frame` counts, from the rows its values
    read (`engine.columnar.named_reporters`): those its rows' reporter cells name, `cells` or
    else its `reporting_organisation` column. A row of a verb setting two sides against each
    other names the reporters of the matched row of the other side behind it
    (`engine.columnar.FRAMED_SEPARATOR`), and a later step keeping the row keeps them, so a
    row of either side that no result row matched, as a period of one side the other lacks,
    counts nothing. A join keeps input rows from both sides. A result with no
    `reporting_organisation` column counts those every row of every input names."""
    if REPORTING_ORGANISATION_COLUMN not in frame.columns:
        return frozenset().union(*(_input_reporters(each, overlapping) for each in inputs))
    return named_reporters(
        cells if cells is not None else frame.table.column(REPORTING_ORGANISATION_COLUMN),
        overlapping,
    )


def _input_reporters(read: Input, overlapping: frozenset[str]) -> frozenset[str]:
    """The members of `overlapping` the rows of `read` name (`engine.columnar.named_reporters`)."""
    return named_reporters(row_cells(read.frame.table), overlapping)


def check_slots(op_spec: OpSpecVariant, inputs: Mapping[str, Input]) -> None:
    """Refuse `op_spec_invalid` unless `inputs` fills exactly the frame slots the
    op-spec names: `frame_ref`, and each `*_frame_ref` parameter it sets."""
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


# The verbs whose result is a ratio of its inputs' values, so a sum of it over entities is
# no total of a measure. A relative `growth` is one too. An absolute one is a difference of
# two values of the measure, whose sum over entities is the difference of their totals.
_RATIO_VERBS = frozenset({"share_of", "quotient_of"})


def _ratio_result(op_spec: OpSpecVariant) -> bool:
    return str(op_spec.verb) in _RATIO_VERBS or (
        isinstance(op_spec, GrowthOpSpec) and op_spec.change == "relative"
    )


# The verbs whose result is additive where every input is: an `aggregate` or a `rank` that
# reduces by `ADDITIVE_AGGREGATIONS` and, for a `rank`, answers values rather than positions,
# an absolute `growth`, and `compare`, `filter`, `join` and `sum_of`. `share_of`,
# `quotient_of` and a relative `growth` are ratios (`_RATIO_VERBS`) and never additive.
_ADDITIVE_VERBS = frozenset({"aggregate", "compare", "filter", "growth", "join", "rank", "sum_of"})

# The aggregations that keep additivity: `sum`, and none, as a `rank` that reduces nothing
# reads. `mean`, `max` and `min` are not additive.
ADDITIVE_AGGREGATIONS = frozenset({None, "sum"})


def _agreed(values: Sequence[bool | None]) -> bool | None:
    """True when every value is True, False when any is False, else None."""
    if False in values:
        return False
    return True if values and all(values) else None


@dataclass(frozen=True, kw_only=True)
class CarryRule:
    """How a call's result includes its inputs' facts (`carry`), fixed by its op-spec and its
    marker (`carry_rule`). `additive` is `"inputs"` for a result additive where every input
    is, `"never"` for one that is not. `dimensionless` is `"inputs"` for a result
    dimensionless where every input is, `"always"` for one that is, and `"unknown"` for one
    nothing states it for. A result is complete through its earliest input's period whatever
    the rule."""

    additive: Literal["inputs", "never"]
    dimensionless: Literal["inputs", "always", "unknown"]


def carry_rule(op_spec: OpSpecVariant, *, marker: DerivedMarker | None) -> CarryRule:
    """The `CarryRule` of a call of `op_spec` whose result includes `marker`.

    A result is additive where every input is when its verb is one of `_ADDITIVE_VERBS`
    (`aggregate`, `compare`, `filter`, absolute `growth`, `join`, `rank` and `sum_of`), its
    aggregation one of `ADDITIVE_AGGREGATIONS` (`sum` or none) and its values are no rank
    positions. Any other result is not additive: a `share_of`, a `quotient_of`, a relative
    `growth`, rank positions, and a reduction by `mean`, `max` or `min`. It is dimensionless
    where its marker says so (a share or a relative growth). A quotient's composed unit and
    rank positions leave it unknown, and otherwise it is dimensionless where every input is.
    """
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
    """The facts a result of `rule` includes from its inputs' `carried`: additive and
    dimensionless as `rule` says, and complete through the earliest input's period, so a
    result period after any input's is not complete."""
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
    """`period`, an input's `complete_through`, when it is a time period; None, logged, when
    it is not, so a root whose stored facts have an unreadable bound leaves its periods
    incomplete and every call over it still answers."""
    if period is None:
        return None
    try:
        parse_time_period(period)
    except ValueError:
        logger.warning("An input's complete_through %r is no time period; read as none", period)
        return None
    return period


def _period_end_key(period: str) -> str:
    """The last day `period`'s cell reaches, as ISO text that orders periods of
    any grain by where they end. A month ends on its 31st for ordering."""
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
"""The most cells (every column but `value` and `status`) a result's move facts check, as a
rendered file's (`datasets_api.move_facts.MOVE_FACTS_MAX_CELLS`). A frame holds one row per
grain and its cells hold the grain, so its cells are its rows. A result of more rows states the
facts its columns give with no check (`unchecked_move_facts`): over a 2,000,000-row CRS-like
frame those reads take about 0.25 s, where each sum's check takes about 0.5 s and the calls
several seconds more."""

RESULT_FACTS_BUDGET_S = 2.0
"""The longest a result's move facts may take checking its rows, within the analysis request.
A rendered file's facts have a budget of their own, 8 s for the reading of its row groups and
the checks together (`datasets_api.render._MOVE_FACTS_BUDGET_S`). `move_facts` checks it
before each of its checks, so the checks end within one check of it, or are dropped for the
facts the result's columns give (`unchecked_move_facts`). The longest check is a growth run,
86 ms over 100,000 rows, of which the facts make at most two."""


def partial_periods(periods: Sequence[str], bound: str | None) -> list[str] | None:
    """`periods` that end after `bound`, a result's `CarriedFacts.complete_through`, which
    are partial; None when no bound is stated, which leaves every period partial."""
    if bound is None:
        return None
    return [period for period in periods if _period_end_key(period) > _period_end_key(bound)]


def facts_stand(facts: Mapping[str, Any], *, carried: CarriedFacts, periods: Sequence[str]) -> bool:
    """Whether `facts`, the JSON of a result's move facts (`VerbResult.move_facts`), state the
    three facts its roots decide as a result with `carried` (`carry`) states them:
    `additive_across_entities` and `dimensionless` equal, and `periods.complete_through` the
    bound `carried.complete_through` gives over `periods`, the result's distinct periods, as
    `_result_facts` reads it. A bound that is no time period reads as none
    (`_readable_bound`). Every stated call reads these three, so facts that stand are the facts
    a recompute under `carried` states, and any other facts are not."""
    bound = _readable_bound(carried.complete_through)
    complete_through = period_facts(periods, partial_periods(periods, bound)).complete_through
    return (
        facts["periods"]["complete_through"] == complete_through
        and facts["additive_across_entities"] == carried.additive_across_entities
        and facts["dimensionless"] == carried.dimensionless
    )


# The pair each call shape `move_facts` checks names its frame by. A check mints no id.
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
    """The move facts a frame's columns give with no check over its rows
    (`MoveFacts.checked` False): `calls` empty and every sum's code None, unchecked.

    `columns` has, for the frame's `stat_var`, `time_period` and `unit` columns, each facet
    axis (`FACET_IDENTITY_COLUMNS`) and each entity role of `roles`, in column order, the
    column's values as the frame has them, or any array of the same distinct values: each
    fact reads one column's distinct values, so a reader that keeps a column's distinct
    values alone states the frame facts without access to the rows. `rows` is the frame's row
    count, and the other arguments are stated as `move_facts` states them."""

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
    """Whether each facet axis of `columns` has at most one declared value, by the facet
    rule of `narrow_and_resolve` (`resolve_facets`). The axes may have different counts of
    values, so each is padded with nulls, which declare none, to the longest."""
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


# The sums `move_facts` states a code for.
SUM_ALL: Mapping[str, object] = {
    "verb": "aggregate",
    "group_by": [TIME_PERIOD_COLUMN],
    "aggregation": "sum",
}
SUM_OVER: Mapping[str, object] = {"verb": "aggregate", "aggregation": "sum"}

# A calendar year in ASCII digits, the only window `rank` and `growth` take.
CALENDAR_YEAR = re.compile(r"[0-9]{4}")
