"""Step records: what an operation did to its inputs, one record per operation.

The models must match dfo-spec-kit's `steps.schema.json` (`dfo_descriptions`), and the reason names
in `left_out` the engine's `ExclusionReason`.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence, Sized
from typing import Annotated, Literal, NamedTuple, Protocol, Self

from dfo_frame_grammar.grammar import (
    ComposedUnit,
    DeflationBasis,
    StatVarPart,
    UnitCell,
    UnitPart,
    UnitRequest,
)
from pydantic import (
    MISSING,
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StringConstraints,
    model_validator,
)

from dfo_analysis_engine.kernel.common import ExclusionReason, Exclusions
from dfo_analysis_engine.spec.frame_ref import FrameRef


class _Named(Protocol):
    policy_name: str | None


class _Record(Protocol):
    content: str


class Trace(Protocol):
    @property
    def op_spec_hash(self) -> str: ...

    @property
    def applied_policy(self) -> _Named: ...

    @property
    def execution_record(self) -> _Record: ...


Name = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]{0,63}$")]
StepId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")]
TEXT_MAX_LENGTH = 512
"""The kit's bound on a step's text, as are the limits below."""

PERIOD_MAX_LENGTH = 32
Text = Annotated[str, StringConstraints(min_length=1, max_length=TEXT_MAX_LENGTH)]
Count = Annotated[int, Field(ge=0, strict=True)]

RoleName = Annotated[str, StringConstraints(pattern=r"^[a-z][A-Za-z0-9]{0,63}$")]
ENTITY_COLUMN_MAX_LENGTH = 64
SIDE_MAX_COLUMNS = 16
EntityColumn = Annotated[str, StringConstraints(min_length=1, max_length=ENTITY_COLUMN_MAX_LENGTH)]
EntitiesHeld = Annotated[dict[EntityColumn, Text], Field(max_length=SIDE_MAX_COLUMNS)]
"""Each entity column with one value across an input's rows, with that value."""

type CountOf = Literal["entities", "periods", "entity_periods", "pooled_entities"]
"""`pooled_entities` counts the parties of one role, which kept `entities` never include."""

_DCID_PREFIX = "dcid:"


class _Step(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class VersionRef(_Step):
    """A version a step reads: a `spec_` id with its `cv_` content version, or
    an `ops_` id with its `ocv_` content version."""

    id: Annotated[str, StringConstraints(pattern=r"^(spec_[0-9a-f]{32}|ops_[0-9a-f]{6,64})$")]
    content_version: Annotated[
        str, StringConstraints(pattern=r"^(cv_[0-9a-f]{32}|ocv_[0-9a-f]{6,64})$")
    ]
    label: Text | MISSING = MISSING

    @model_validator(mode="after")
    def _one_family(self) -> Self:
        if self.id.startswith("spec_") != self.content_version.startswith("cv_"):
            raise ValueError(f"{self.id} cannot carry content version {self.content_version}")
        return self


StepInput = StepId | VersionRef


class SimpleUnit(_Step):
    """A unit by reference, by currency, or both. `ref` is the unit's bare
    dcid; `currency`, `prices`, `base_year` and `deflation_basis` name a converted unit."""

    ref: Text | MISSING = MISSING
    currency: Annotated[str, StringConstraints(pattern=r"^[A-Z]{3}$")] | MISSING = MISSING
    label: Text | MISSING = MISSING
    prices: Name | MISSING = MISSING
    base_year: Annotated[int, Field(ge=1900, le=2100, strict=True)] | MISSING = MISSING
    deflation_basis: DeflationBasis | MISSING = MISSING

    @model_validator(mode="after")
    def _ref_or_currency(self) -> Self:
        if self.ref is MISSING and self.currency is MISSING:
            raise ValueError("a unit names a ref, a currency, or both")
        return self


def _bare_dcid(value: str) -> str:
    if value.startswith(_DCID_PREFIX):
        raise ValueError("a variable is named by its bare dcid, without `dcid:`")
    return value


class VariableSide(_Step):
    """One side of a composed unit that counts a variable, named by its bare
    dcid, in place of a unit."""

    stat_var: Annotated[Text, AfterValidator(_bare_dcid)]
    label: Text | MISSING = MISSING


class ComposedStepUnit(_Step):
    """A quotient's unit: the numerator's unit per the denominator's."""

    numerator: SimpleUnit | VariableSide
    denominator: SimpleUnit | VariableSide


StepUnit = SimpleUnit | ComposedStepUnit | None

WITHOUT_FIGURES_PARAM = "left_out_without_figures"
"""Those of an `aggregate`'s `leave_out` with no row among the rows it reads."""

CORE_CONTRIBUTORS_PARAM = "core_contributors"
"""Those of an `aggregate`'s `leave_out` whose core contributions stay in the sum, since `kept`
counts alone and a reader needs to know whose money stays.
"""

LEFT_OUT_BEFORE_PARAM = "left_out_before"
"""What a step before listed without named members, for a column this step's result drops."""


class LeftOut(_Step):
    """One data gap: why some data was left out, how many, and of what. A
    count of `pooled_entities` names the `role` whose parties it counts, and
    no other count names one. A rank's `party_total` entry on a role it ranks
    states `unranked_members` and `undeclared_totals`, both or neither, where
    the caller gave the totals' members (`unranked_counts`)."""

    reason: Name
    count: Count
    of: CountOf
    role: RoleName | MISSING = MISSING
    unranked_members: Count | MISSING = MISSING
    undeclared_totals: Count | MISSING = MISSING

    @model_validator(mode="after")
    def _role_of_pooled_entities(self) -> Self:
        if (self.of == "pooled_entities") == (self.role is MISSING):
            raise ValueError("a count names a role exactly when it counts pooled entities")
        return self

    @model_validator(mode="after")
    def _rank_counts_together(self) -> Self:
        if (self.unranked_members is MISSING) != (self.undeclared_totals is MISSING):
            raise ValueError("`unranked_members` and `undeclared_totals` come together")
        if self.unranked_members is not MISSING and (
            self.reason != "party_total" or self.of != "pooled_entities"
        ):
            raise ValueError("only a `pooled_entities` `party_total` count states rank counts")
        return self


class PeriodCoverage(_Step):
    """How many entities one period's total covers."""

    period: Annotated[str, StringConstraints(min_length=1, max_length=PERIOD_MAX_LENGTH)]
    entities: Count


class Ref(_Step):
    """A reference by the dcid or id it names, with optional words for it."""

    ref: Text
    label: Text | MISSING = MISSING


class EntityCoverage(_Step):
    """How many of the window's `of` periods one ranked entity holds."""

    entity: Ref
    periods: Count
    of: Count


MAX_COVERAGE = 500


def _representable(names: Sequence[str], *, max_length: int) -> bool:
    return len(names) <= MAX_COVERAGE and all(len(name) <= max_length for name in names)


def _sides_representable(sides: Mapping[str, Mapping[str, str]]) -> bool:
    return all(
        len(held) <= SIDE_MAX_COLUMNS
        and all(
            0 < len(column) <= ENTITY_COLUMN_MAX_LENGTH and 0 < len(value) <= TEXT_MAX_LENGTH
            for column, value in held.items()
        )
        for held in sides.values()
    )


NEW_VARIABLE_OPS = frozenset({"compare", "sum", "quotient", "share"})
"""These operations write their rows under `dcid:<op_spec_hash>`, named in `stat_var`."""


class Step(_Step):
    """One operation over its inputs. A step takes `input` or `inputs`, or
    neither, and never both."""

    id: StepId
    op: Name
    input: StepInput | MISSING = MISSING
    inputs: Annotated[dict[Name, StepInput], Field(min_length=1, max_length=8)] | MISSING = MISSING
    policy: Name | MISSING = MISSING
    params: Annotated[dict[Name, JsonValue], Field(max_length=32)] | MISSING = MISSING
    options: Annotated[dict[Name, JsonValue], Field(max_length=32)] | MISSING = MISSING
    kept: Annotated[dict[Name, Count], Field(max_length=16)] | MISSING = MISSING
    left_out: Annotated[list[LeftOut], Field(max_length=32)] | MISSING = MISSING
    period_coverage: Annotated[list[PeriodCoverage], Field(max_length=MAX_COVERAGE)] | MISSING = (
        MISSING
    )
    entity_coverage: Annotated[list[EntityCoverage], Field(max_length=MAX_COVERAGE)] | MISSING = (
        MISSING
    )
    unit: StepUnit | MISSING = MISSING
    stat_var: Annotated[Text, AfterValidator(_bare_dcid)] | MISSING = MISSING
    sides: Annotated[dict[Name, EntitiesHeld], Field(min_length=1, max_length=8)] | MISSING = (
        MISSING
    )

    @model_validator(mode="after")
    def _input_or_inputs(self) -> Self:
        if self.input is not MISSING and self.inputs is not MISSING:
            raise ValueError("a step takes `input` or `inputs`, not both")
        return self

    @model_validator(mode="after")
    def _rank_counts_on_ranked_roles(self) -> Self:
        if not isinstance(self.left_out, list):
            return self
        counted = {gap.role for gap in self.left_out if gap.unranked_members is not MISSING}
        if counted and not counted <= _ranked_roles(self):
            raise ValueError("only a `rank` step counts unranked members, on a role it ranks")
        return self


def _ranked_roles(step: Step) -> frozenset[str]:
    rank_by = step.params.get("rank_by") if isinstance(step.params, dict) else None
    if step.op != "rank" or not isinstance(rank_by, list):
        return frozenset()
    return frozenset(role for role in rank_by if isinstance(role, str))


def _bare(ref: str) -> str:
    return ref.removeprefix(_DCID_PREFIX)


def _simple_unit(unit: str | UnitRequest) -> SimpleUnit:
    if isinstance(unit, str):
        return SimpleUnit(ref=_bare(unit))
    return SimpleUnit(
        currency=unit.currency,
        prices=unit.prices,
        base_year=MISSING if unit.base_year is None else unit.base_year,
        deflation_basis=MISSING if unit.deflation_basis is None else unit.deflation_basis,
    )


def _unit_side(part: UnitPart) -> SimpleUnit | VariableSide:
    if isinstance(part, StatVarPart):
        return VariableSide(stat_var=_bare(part.stat_var))
    return _simple_unit(part)


RATIO_UNIT = SimpleUnit(ref="dimensionless")


def step_unit(unit: UnitCell | None, *, ratio: bool = False) -> StepUnit:
    """`unit`, a frame's `unit` cell, as a step names it. No unit is `RATIO_UNIT` when `ratio`."""
    if unit is None:
        return RATIO_UNIT if ratio else None
    if isinstance(unit, ComposedUnit):
        return ComposedStepUnit(
            numerator=_unit_side(unit.numerator), denominator=_unit_side(unit.denominator)
        )
    return _simple_unit(unit)


def shared_step_unit(
    left: UnitCell | None, right: UnitCell | None, *, ratio: tuple[bool, bool]
) -> StepUnit | MISSING:
    """The unit of a two-sided step, `MISSING` when the sides' units differ."""
    left_unit = step_unit(left, ratio=ratio[0])
    return left_unit if left_unit == step_unit(right, ratio=ratio[1]) else MISSING


def entity_ref(entity_key: Sequence[tuple[str, str]]) -> str:
    if len(entity_key) == 1:
        ((_, value),) = entity_key
        return _bare(value)
    return ", ".join(f"{role}={_bare(value)}" for role, value in entity_key)


_FRAME_SLOT = "frame_ref"


def caller_params(canonical_op_spec: str) -> dict[str, JsonValue]:
    """The parameters the caller set in `canonical_op_spec`, less the frame slots."""
    parameters: dict[str, JsonValue] = json.loads(canonical_op_spec)["parameters"]
    return {
        name: value
        for name, value in parameters.items()
        if not name.endswith(_FRAME_SLOT) and value not in (None, {}, [])
    }


_WINDOW_PARAM_NAMES = {"window_start": "start", "window_end": "end"}


def window_params(params: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    return {_WINDOW_PARAM_NAMES.get(name, name): value for name, value in params.items()}


def build_step(
    *,
    op: str,
    trace: Trace,
    inputs: Mapping[str, FrameRef],
    kept: Mapping[str, int | None],
    left_out: Sequence[LeftOut],
    unit: StepUnit | MISSING,
    params: Mapping[str, JsonValue] | None = None,
    period_entities: Iterable[tuple[str, int]] | None = None,
    entity_coverage: Iterable[tuple[str, int, int]] | None = None,
    sides: Mapping[str, Mapping[str, str]] | None = None,
) -> Step:
    """The step the operation `op` records on `trace`. Its id is the `op_spec_hash` until dfo-ai's
    `assemble_steps` renumbers it.

    `sides` over its bounds is written with every side empty, read as entities unknown, since
    dropping some columns could leave another telling the sides apart. A coverage list over its
    bounds is left out whole, since a part would not name each entry.

    Raises:
        ValidationError: A coverage entry is invalid in another way.
    """
    refs = {
        role: VersionRef(id=ref.spec_id, content_version=ref.content_version)
        for role, ref in inputs.items()
    }
    members: dict[str, object] = {
        "id": trace.op_spec_hash,
        "op": op,
        **({"input": refs["input"]} if set(refs) == {"input"} else {"inputs": refs}),
        "policy": trace.applied_policy.policy_name,
        "params": (
            caller_params(trace.execution_record.content) if params is None else dict(params)
        ),
        "kept": {name: count for name, count in kept.items() if count is not None},
        "left_out": list(left_out),
    }
    if unit is not MISSING:
        members["unit"] = unit
    if op in NEW_VARIABLE_OPS:
        members["stat_var"] = trace.op_spec_hash
    if sides is not None:
        members["sides"] = (
            {role: dict(held) for role, held in sides.items()}
            if _sides_representable(sides)
            else {role: {} for role in sides}
        )
    if period_entities is not None:
        periods = list(period_entities)
        if _representable([period for period, _ in periods], max_length=PERIOD_MAX_LENGTH):
            members["period_coverage"] = [
                PeriodCoverage(period=period, entities=count) for period, count in periods
            ]
    if entity_coverage is not None:
        ranked = list(entity_coverage)
        if _representable([ref for ref, _, _ in ranked], max_length=TEXT_MAX_LENGTH):
            members["entity_coverage"] = [
                EntityCoverage(entity=Ref(ref=ref), periods=periods, of=of)
                for ref, periods, of in ranked
            ]
    return Step.model_validate(members)


def left_out_keys(dropped: Iterable[tuple[ExclusionReason, Sized]]) -> list[LeftOut]:
    """The numerator keys a two-sided result has no row for, counted as entities."""
    return [
        LeftOut(reason=reason, count=len(keys), of="entities") for reason, keys in dropped if keys
    ]


# Data gaps only: the caller's selections are parameters.
_ROW_REASONS: tuple[ExclusionReason, ...] = ("unit_unbound", "period_unmatched")
_PARTY_REASONS: frozenset[ExclusionReason] = frozenset({"party_total", "party_residual"})


TotalMembers = Callable[[str, str], Collection[str] | None]
"""The members of the party total named second, on the role named first, that the data a tree reads
may lack, by bare dcid. `None` where no group is declared.
"""


class UnrankedCounts(NamedTuple):
    members: int
    """Distinct members of the totals with a declared group that the ranking does not rank."""
    undeclared_totals: int
    """The totals with no declared group, whose members are unknown."""


def unranked_counts(
    exclusions: Exclusions,
    *,
    ranked: Mapping[str, Collection[str]],
    total_members: TotalMembers,
) -> dict[str, UnrankedCounts]:
    """For each ranked role with `party_total` exclusions, its `UnrankedCounts`. `ranked` is the
    whole ranking, before `limit`.
    """
    totals: dict[str, set[str]] = {}
    for record in exclusions.records:
        if record.reason == "party_total" and record.parties is not None:
            (role,) = record.entities
            if role in ranked:
                totals.setdefault(role, set()).update(_bare(party) for party in record.parties)
    counts: dict[str, UnrankedCounts] = {}
    for role, left_out in totals.items():
        held = set(ranked[role])
        unranked: set[str] = set()
        undeclared = 0
        for total in sorted(left_out):
            members = total_members(role, total)
            if members is None:
                undeclared += 1
            else:
                unranked.update(_bare(member) for member in members if _bare(member) not in held)
        counts[role] = UnrankedCounts(members=len(unranked), undeclared_totals=undeclared)
    return counts


def left_out_from_exclusions(
    exclusions: Exclusions, *, row_reasons: Iterable[ExclusionReason] = _ROW_REASONS
) -> list[LeftOut]:
    """The data gaps `exclusions` records. A total both sides of a share over one frame leave out
    counts once.
    """
    counted = set(row_reasons)
    rows: dict[ExclusionReason, int] = {}
    parties: dict[tuple[ExclusionReason, str], set[str]] = {}
    order: dict[tuple[ExclusionReason, str | None], None] = {}
    for record in exclusions.records:
        if record.reason in counted:
            rows[record.reason] = rows.get(record.reason, 0) + record.row_count
            order[record.reason, None] = None
        elif record.reason in _PARTY_REASONS and record.parties is not None:
            (role,) = record.entities
            parties.setdefault((record.reason, role), set()).update(record.parties)
            order[record.reason, role] = None
    return [
        LeftOut(reason=reason, count=rows[reason], of="entity_periods")
        if role is None
        else LeftOut(
            reason=reason, count=len(parties[reason, role]), of="pooled_entities", role=role
        )
        for reason, role in order
    ]
