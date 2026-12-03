"""Step records: what was done to a result, one step per operation, in order.

The models mirror the `spec-kit` repository's `steps.schema.json` member for member. A step
list the schema accepts validates here, and one it refuses is refused here, with one
exception: a count written as a float with no fraction, such as `3.0`, which the schema reads as an
integer and these models refuse. `op`, `policy` and `left_out[].reason` are bounded names,
so an operation or reason the kit's list does not hold still validates.

A member the schema makes optional is absent until it is set, and a model dumps only the
members it holds. `null` is accepted only where the schema accepts it: a unit that the data
declares none of. The structure rules (unique ids, inputs that name an earlier step, the
count and size bounds) belong to `dfo_descriptions.check_steps`, since they span the list.
`MAX_COMPUTED_STEPS` is the kit's count bound less the steps a card adds, so a card drawn
from the longest computation the publish door accepts stays within the kit's bound.
"""

from __future__ import annotations

from typing import Annotated, Literal, Self

from dfo_frame_grammar import DeflationBasis
from pydantic import AfterValidator, Field, Strict, StringConstraints, model_validator
from pydantic.experimental.missing_sentinel import MISSING

from description.stored import (
    Canonical,
    ContentVersion,
    Count,
    Name,
    Period,
    Stored,
    Text,
    VersionId,
    same_version_family,
    sorted_keys,
)

StepId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")]
"""A step's id, unique within its list."""

CONTINUE_SERIES_OP = "continue_series"
"""The op of a dataset version's step that continues its series past their last period with
the same source's estimates. Its `params.method` names the continuing `measurementMethod`."""

MAX_SERVED_STEPS = 64
"""The `spec-kit` repository's bound on one step list (`dfo_descriptions.MAX_STEPS`), which a
description's served steps meet as a stored list does."""

MAX_CARD_STEPS = 2
"""The most steps a card serves after its version's: its selection and a stat card's change."""

MAX_COMPUTED_STEPS = MAX_SERVED_STEPS - MAX_CARD_STEPS
"""The most steps a computed version holds, so that a card drawn from it serves at most
`MAX_SERVED_STEPS`. A computed version holds no source pipeline steps."""


class StepRef(Stored):
    """A reference: the identifier it names, and optionally the words for it."""

    ref: Text = Field(
        description="the identifier of the thing referred to, such as a Data Commons identifier"
    )
    label: Text | MISSING = Field(
        default=MISSING,
        description="the name to show for the reference. Absent when none was recorded",
    )
    at_mint: Literal[True] | MISSING = Field(
        default=MISSING,
        description="true when the label was taken from the record stored when the version was built. Absent otherwise",
    )


class VersionRef(Stored):
    """A dataset version, with optionally the words for it."""

    id: VersionId = Field(
        description="the identifier of the dataset: `spec_` for a dataset or `ops_` for a computed dataset"
    )
    content_version: ContentVersion = Field(
        description="the identifier of the version, `cv_` for a dataset or `ocv_` for a computed dataset, matching the kind of `id`"
    )
    label: Text | MISSING = Field(
        default=MISSING,
        description="the name to show for the version. Absent when none was recorded",
    )
    at_mint: Literal[True] | MISSING = Field(
        default=MISSING,
        description="true when the label was taken from the record stored when the version was built. Absent otherwise",
    )

    @model_validator(mode="after")
    def _one_family(self) -> Self:
        if not same_version_family(id=self.id, content_version=self.content_version):
            raise ValueError(f"{self.id} cannot carry content version {self.content_version}")
        return self


StepInput = StepId | VersionRef
"""One input: an earlier step's id, or a version."""


class SimpleUnit(Stored):
    # A unit by reference, by currency, or both, with optional words.
    #
    # `ref` is the unit's dcid. `currency` is an ISO 4217 code, which a converted unit
    # `{currency, prices, base_year}` names in place of a dcid. `prices` says whether money is
    # in `current` or `constant` prices, and `base_year` names the year constant prices are
    # expressed in, and is present exactly when prices are constant. `deflation_basis` says whose
    # prices deflated a constant-price amount, the frame grammar's `DeflationBasis`. It is
    # optional and present only when prices are constant. A record holding one is of schema
    # version 3 (`description.facts.lowest_schema_version`).
    """A unit named by reference, by currency, or both, with optional words."""

    ref: Text | MISSING = Field(
        default=MISSING,
        description="the unit's Data Commons identifier. Absent for a unit named only by `currency`",
    )
    currency: Annotated[str, StringConstraints(pattern=r"^[A-Z]{3}$")] | MISSING = Field(
        default=MISSING,
        description="an ISO 4217 currency code. Absent for a unit named only by `ref`",
    )
    label: Text | MISSING = Field(
        default=MISSING,
        description="the name to show for the unit. Absent when none was recorded",
    )
    at_mint: Literal[True] | MISSING = Field(
        default=MISSING,
        description="true when the label was taken from the record stored when the version was built. Absent otherwise",
    )
    prices: Literal["current", "constant"] | MISSING = Field(
        default=MISSING,
        description="`current` for money in the prices of each year, or `constant` for money in the prices of `base_year`. Absent when the unit is not money",
    )
    base_year: Annotated[int, Strict(), Field(ge=1900, le=2100)] | MISSING = Field(
        default=MISSING,
        description="the year, 1900 to 2100, that constant prices are expressed in. Present exactly when `prices` is `constant`",
    )
    deflation_basis: DeflationBasis | MISSING = Field(
        default=MISSING,
        description="whose prices deflated a constant-price amount. Present only when `prices` is `constant`",
    )

    @model_validator(mode="after")
    def _ref_or_currency(self) -> Self:
        if self.ref is MISSING and self.currency is MISSING:
            raise ValueError("a unit names a ref, a currency, or both")
        return self

    @model_validator(mode="after")
    def _base_year_with_constant_prices(self) -> Self:
        if (self.prices == "constant") != (self.base_year is not MISSING):
            raise ValueError("base_year is present exactly when prices are constant")
        return self

    @model_validator(mode="after")
    def _deflation_basis_at_constant_prices(self) -> Self:
        if self.deflation_basis is not MISSING and self.prices != "constant":
            raise ValueError("deflation_basis is present only when prices are constant")
        return self


def _bare_dcid(value: str) -> str:
    if value.startswith("dcid:"):
        raise ValueError("a variable is named by its bare dcid, without `dcid:`")
    return value


class VariableSide(Stored):
    """One side of a composed unit that counts a variable in place of a unit, such as the population in a per-capita denominator."""

    stat_var: Annotated[Text, AfterValidator(_bare_dcid)] = Field(
        description="the bare identifier of the variable, without the `dcid:` prefix"
    )
    label: Text | MISSING = Field(
        default=MISSING,
        description="the name to show for the variable. Absent when none was recorded",
    )
    at_mint: Literal[True] | MISSING = Field(
        default=MISSING,
        description="true when the label was taken from the record stored when the version was built. Absent otherwise",
    )


class ComposedUnit(Stored):
    """A quotient's unit: the numerator's unit per the denominator's. Either side may be a variable."""

    numerator: SimpleUnit | VariableSide = Field(
        description="the unit of the dividend, either a unit or a variable"
    )
    denominator: SimpleUnit | VariableSide = Field(
        description="the unit of the divisor, either a unit or a variable"
    )


Unit = SimpleUnit | ComposedUnit | None
"""A unit; `None` when the data declares none."""


Role = Annotated[str, StringConstraints(pattern=r"^[a-z][A-Za-z0-9]{0,63}$")]
"""A graph role's name, the bare lower-camel-case property a flow names its party by, such
as `financingProvider`."""


class LeftOut(Stored):
    # One data gap: why some data was left out, how many, and of what. The caller's own
    # selection is a parameter and does not appear here.
    #
    # A `pooled_entities` count is of the distinct parties of one pooled role, named in `role`,
    # across all the step's inputs. Those parties are outside the entities the step kept.
    # Only that `of` takes a `role`, and it requires one.
    """One data gap: why some data was left out, how many, and of what. The caller's own selection is a parameter and does not appear here."""

    reason: Name = Field(description="why the data was left out, as a lower-snake-case name")
    count: Count = Field(description="how many were left out")
    of: Literal["entities", "periods", "entity_periods", "pooled_entities"] = Field(
        description="what was counted: `entities`, `periods`, `entity_periods`, or `pooled_entities` for the distinct parties of one pooled role across all the step's inputs"
    )
    role: Role | MISSING = Field(
        default=MISSING,
        description="the pooled role the count is of. Present exactly when `of` is `pooled_entities`",
    )

    @model_validator(mode="after")
    def _role_with_pooled_entities(self) -> Self:
        if (self.of == "pooled_entities") != (self.role is not MISSING):
            raise ValueError("a `pooled_entities` count names its `role`, and no other count does")
        return self


class PeriodCoverage(Stored):
    """How many entities one period's total covers."""

    period: Period = Field(
        description="the period, as the frame writes it: `2024`, `2024-03` or `2024-03-31`"
    )
    entities: Count = Field(description="how many entities the period's total covers")


class EntityCoverage(Stored):
    """How many of the window's periods one ranked entity holds."""

    entity: StepRef = Field(description="the ranked entity")
    periods: Count = Field(description="how many of the window's periods the entity holds")
    of: Count = Field(description="how many periods the window holds")


class Choice(Stored):
    """A choice of source at mint: the source chosen, the others it was chosen over, and the
    ranking it applied, in order."""

    chosen: StepRef = Field(description="the source that was chosen")
    others: Annotated[list[StepRef], Field(max_length=32)] = Field(
        description="the sources it was chosen over, at most 32"
    )
    ranking: Annotated[list[Name], Field(min_length=1, max_length=8)] = Field(
        description="the criteria applied to rank the sources, in order, 1 to 8 names"
    )


class Summed(Stored):
    """A sum at mint: how many variables were summed, and up to 64 of them."""

    count: Count = Field(description="how many variables were summed")
    variables: Annotated[list[StepRef], Field(max_length=64)] = Field(
        description="up to 64 of the variables that were summed"
    )


_Choices = Annotated[dict[Name, Canonical], Field(max_length=32), AfterValidator(sorted_keys)]

RoleColumn = Annotated[str, StringConstraints(min_length=1, max_length=64)]
"""A frame's role column, such as `donor` or `observationAbout`."""

_Side = Annotated[dict[RoleColumn, Text], Field(max_length=16), AfterValidator(sorted_keys)]
"""The entity ref, such as `dcid:country/GBR`, each of a side's role columns holds."""


class Step(Stored):
    # One operation: its inputs by role, its one fixed policy, the caller's own choices,
    # what it kept, what data gaps it left out, the unit it produces, and, for an operation
    # that writes a new variable (sum, quotient, share, comparison), that variable's bare dcid in
    # `stat_var`. `reporters_summed` is `True` when a value of the step adds rows two or more
    # reporting organisations of a dataset whose members report overlapping accounts filed, and
    # is absent otherwise. `reporters_combined`, on the step whose result is a computed version's
    # frame, counts the reporting organisations of such a dataset the frame's rows set side by
    # side, when two or more and no value of the version adds two of them, and is absent
    # otherwise.
    #
    # A step takes either `input` or `inputs`, or neither, never both. `stat_var` is the bare
    # dcid of the variable a step that makes a new one (a sum, quotient, share or comparison)
    # writes its rows under. `sides` holds, by input role, each role column whose slice of that
    # input holds one entity, with that entity's ref. A comparison records it.
    """One operation, with its inputs, policy, choices, what it kept and left out, and the unit it produces."""

    id: StepId = Field(description="the step's identifier, unique within the list")
    op: Name = Field(description="the operation, as a lower-snake-case name")
    stat_var: Annotated[Text, AfterValidator(_bare_dcid)] | MISSING = MISSING
    input: StepInput | MISSING = Field(
        default=MISSING,
        description="the step's one input: an earlier step's id or a dataset version. Absent when the step takes `inputs` or none",
    )
    inputs: (
        Annotated[
            dict[Name, StepInput],
            Field(min_length=1, max_length=8),
            AfterValidator(sorted_keys),
        ]
        | MISSING
    ) = Field(
        default=MISSING,
        description="the step's inputs by role, 1 to 8, each an earlier step's id or a dataset version. Absent when the step takes `input` or none",
    )
    sides: (
        Annotated[dict[Name, _Side], Field(min_length=1, max_length=8), AfterValidator(sorted_keys)]
        | MISSING
    ) = Field(
        default=MISSING,
        description="by input role, each role column whose slice of that input holds one entity, with the entity's reference. A comparison states it. Absent otherwise",
    )
    policy: Name | MISSING = Field(
        default=MISSING,
        description="the one fixed policy the operation applied. Absent when it applied none",
    )
    params: _Choices | MISSING = Field(
        default=MISSING,
        description="the caller's own choices for the operation, by name, at most 32",
    )
    options: _Choices | MISSING = Field(
        default=MISSING,
        description="further choices of the operation, by name, at most 32",
    )
    kept: (
        Annotated[dict[Name, Count], Field(max_length=16), AfterValidator(sorted_keys)] | MISSING
    ) = Field(
        default=MISSING,
        description="what the step kept, as counts by name, at most 16",
    )
    left_out: Annotated[list[LeftOut], Field(max_length=32)] | MISSING = Field(
        default=MISSING,
        description="the data gaps the step left out, at most 32",
    )
    period_coverage: Annotated[list[PeriodCoverage], Field(max_length=500)] | MISSING = Field(
        default=MISSING,
        description="how many entities each period's total covers, at most 500 periods",
    )
    entity_coverage: Annotated[list[EntityCoverage], Field(max_length=500)] | MISSING = Field(
        default=MISSING,
        description="how many of the window's periods each ranked entity holds, at most 500 entities",
    )
    choice: Choice | MISSING = Field(
        default=MISSING,
        description="the choice of source made when the version was built",
    )
    summed: Summed | MISSING = Field(
        default=MISSING,
        description="the sum made when the version was built",
    )
    reporters_summed: Literal[True] | MISSING = Field(
        default=MISSING,
        description="true when a value of the step adds rows of two or more reporting organisations of a dataset whose members report overlapping accounts. Absent otherwise",
    )
    reporters_combined: Annotated[int, Field(ge=2)] | MISSING = Field(
        default=MISSING,
        description="for the step whose result is a computed dataset's frame: how many reporting organisations of such a dataset the frame sets side by side, 2 or more, where no value adds two of them. Absent otherwise",
    )
    converted_from: Unit | MISSING = Field(
        default=MISSING,
        description="the unit the values were converted from. Null when the data declares none",
    )
    unit: Unit | MISSING = Field(
        default=MISSING,
        description="the unit the step produces. Null when the data declares none",
    )
    stat_var: Annotated[Text, AfterValidator(_bare_dcid)] | MISSING = Field(
        default=MISSING,
        description="the bare identifier of the variable a step that makes a new one (a sum, quotient, share or comparison) writes its rows under. Absent for other steps",
    )

    @model_validator(mode="after")
    def _input_or_inputs(self) -> Self:
        if self.input is not MISSING and self.inputs is not MISSING:
            raise ValueError("a step takes `input` or `inputs`, not both")
        return self
