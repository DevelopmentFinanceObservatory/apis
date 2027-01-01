"""Step records: what was done to a result, one step per operation, in order.

The models mirror `spec-kit`'s `steps.schema.json` and must agree with it, except that they refuse a
count written as a float, and a rank's count of unranked members on a role it does not rank. `op`,
`policy` and reasons are open names. List-wide rules belong to `dfo_descriptions.check_steps`.
"""

from __future__ import annotations

from typing import Annotated, Literal, Self

from dfo_frame_grammar import DeflationBasis
from pydantic import MISSING, AfterValidator, Field, Strict, StringConstraints, model_validator

from dfo_data_tools.description.records.stored import (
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
CONTINUE_SERIES_OP = "continue_series"
"""A dataset step continuing series with the same source's estimates (`params.method`)."""

MAX_SERVED_STEPS = 64
"""Must match `dfo_descriptions.MAX_STEPS`."""

MAX_CARD_STEPS = 2
"""A card's selection and a stat card's change."""

MAX_COMPUTED_STEPS = MAX_SERVED_STEPS - MAX_CARD_STEPS
"""Leaves room for a card's steps within the kit's bound."""


class StepRef(Stored):
    """A reference: the dcid or id it names, and optionally the words for it.

    `at_mint` marks a label taken from the evidence stored when the version was made.
    """

    ref: Text
    label: Text | MISSING = MISSING
    at_mint: Literal[True] | MISSING = MISSING


class VersionRef(Stored):
    """A Datasets version: a `spec_` id with its `cv_` content version, or an `ops_` id with
    its `ocv_` content version, and optionally the words for it."""

    id: VersionId
    content_version: ContentVersion
    label: Text | MISSING = MISSING
    at_mint: Literal[True] | MISSING = MISSING

    @model_validator(mode="after")
    def _one_family(self) -> Self:
        if not same_version_family(id=self.id, content_version=self.content_version):
            raise ValueError(f"{self.id} cannot carry content version {self.content_version}")
        return self


StepInput = StepId | VersionRef


class SimpleUnit(Stored):
    """A unit by reference, by currency, or both, with optional words.

    `ref` is the unit's dcid. `currency` is an ISO 4217 code, which a converted unit
    `{currency, prices, base_year}` names in place of a dcid. `prices` says whether money is
    in `current` or `constant` prices, and `base_year` names the year constant prices are
    expressed in; it is present exactly when prices are constant. `deflation_basis` says whose
    prices deflated a constant-price amount, the frame grammar's `DeflationBasis`. It is
    optional and present only when prices are constant. A record holding one is of schema
    version 3 (`dfo_data_tools.description.records.facts.lowest_schema_version`).
    """

    ref: Text | MISSING = MISSING
    currency: Annotated[str, StringConstraints(pattern=r"^[A-Z]{3}$")] | MISSING = MISSING
    label: Text | MISSING = MISSING
    at_mint: Literal[True] | MISSING = MISSING
    prices: Literal["current", "constant"] | MISSING = MISSING
    base_year: Annotated[int, Strict(), Field(ge=1900, le=2100)] | MISSING = MISSING
    deflation_basis: DeflationBasis | MISSING = MISSING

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
    """One side of a composed unit that counts a variable in place of a unit, such as the
    population in a per-capita denominator. `stat_var` is the variable's bare dcid."""

    stat_var: Annotated[Text, AfterValidator(_bare_dcid)]
    label: Text | MISSING = MISSING
    at_mint: Literal[True] | MISSING = MISSING


class ComposedUnit(Stored):
    """A quotient's unit: the numerator's unit per the denominator's. Either side may be a
    variable."""

    numerator: SimpleUnit | VariableSide
    denominator: SimpleUnit | VariableSide


Unit = SimpleUnit | ComposedUnit | None

Role = Annotated[str, StringConstraints(pattern=r"^[a-z][A-Za-z0-9]{0,63}$")]


class LeftOut(Stored):
    """One data gap: why some data was left out, how many, and of what. The caller's own
    selection is a parameter and never appears here.

    A `pooled_entities` count is of the distinct parties of one pooled role, named in `role`,
    across all the step's inputs. Those parties are never among the entities the step kept.
    Only that `of` takes a `role`, and it requires one.

    A rank's `party_total` entry on a role in its `rank_by` may state two counts, both or
    neither. `unranked_members` counts the distinct members of its totals with a declared
    group that the ranked data may lack and that have no rank in that role. It counts members
    only. `undeclared_totals` counts its totals with no declared group, whose members are
    unknown. The data may lack a member that publishes in it and that its scope on the role
    leaves out. Data covering every party of the role lacks none. A member ranked beyond the
    `limit` is ranked. Absent, the producer did not count.
    """

    reason: Name
    count: Count
    of: Literal["entities", "periods", "entity_periods", "pooled_entities"]
    role: Role | MISSING = MISSING
    unranked_members: Count | MISSING = MISSING
    undeclared_totals: Count | MISSING = MISSING

    @model_validator(mode="after")
    def _role_with_pooled_entities(self) -> Self:
        if (self.of == "pooled_entities") != (self.role is not MISSING):
            raise ValueError("a `pooled_entities` count names its `role`, and no other count does")
        if (self.unranked_members is MISSING) != (self.undeclared_totals is MISSING):
            raise ValueError("`unranked_members` and `undeclared_totals` come together")
        if self.unranked_members is not MISSING and (
            self.reason != "party_total" or self.of != "pooled_entities"
        ):
            raise ValueError(
                "only a `pooled_entities` `party_total` count states `unranked_members` and "
                "`undeclared_totals`"
            )
        return self


class PeriodCoverage(Stored):
    """How many entities one period's total covers."""

    period: Period
    entities: Count


class EntityCoverage(Stored):
    """How many of the window's periods one ranked entity holds."""

    entity: StepRef
    periods: Count
    of: Count


class Choice(Stored):
    """A choice of source at mint: the source chosen, the others it was chosen over, and the
    ranking it applied, in order."""

    chosen: StepRef
    others: Annotated[list[StepRef], Field(max_length=32)]
    ranking: Annotated[list[Name], Field(min_length=1, max_length=8)]


class Summed(Stored):
    """A sum at mint: how many variables were summed, and up to 64 of them."""

    count: Count
    variables: Annotated[list[StepRef], Field(max_length=64)]


_Choices = Annotated[dict[Name, Canonical], Field(max_length=32), AfterValidator(sorted_keys)]

RoleColumn = Annotated[str, StringConstraints(min_length=1, max_length=64)]
_Side = Annotated[dict[RoleColumn, Text], Field(max_length=16), AfterValidator(sorted_keys)]


class Step(Stored):
    """One operation: its inputs by role, its one fixed policy, the caller's own choices,
    what it kept, what data gaps it left out, the unit it produces, and, for an operation
    that writes a new variable (sum, quotient, share, comparison), that variable's bare dcid in
    `stat_var`. `reporters_summed` is `True` when a value of the step adds rows two or more
    reporting organisations of a dataset whose members report overlapping accounts filed, and
    is absent otherwise. `reporters_combined`, on the step whose result is a computed version's
    frame, counts the reporting organisations of such a dataset the frame's rows set side by
    side, when two or more and no value of the version adds two of them, and is absent
    otherwise.

    A step takes either `input` or `inputs`, or neither, never both. `stat_var` is the bare
    dcid of the variable a step that makes a new one (a sum, quotient, share or comparison)
    writes its rows under. `sides` holds, by input role, each role column whose slice of that
    input holds one entity, with that entity's ref. A comparison records it.
    """

    id: StepId
    op: Name
    stat_var: Annotated[Text, AfterValidator(_bare_dcid)] | MISSING = MISSING
    input: StepInput | MISSING = MISSING
    inputs: (
        Annotated[
            dict[Name, StepInput],
            Field(min_length=1, max_length=8),
            AfterValidator(sorted_keys),
        ]
        | MISSING
    ) = MISSING
    sides: (
        Annotated[dict[Name, _Side], Field(min_length=1, max_length=8), AfterValidator(sorted_keys)]
        | MISSING
    ) = MISSING
    policy: Name | MISSING = MISSING
    params: _Choices | MISSING = MISSING
    options: _Choices | MISSING = MISSING
    kept: (
        Annotated[dict[Name, Count], Field(max_length=16), AfterValidator(sorted_keys)] | MISSING
    ) = MISSING
    left_out: Annotated[list[LeftOut], Field(max_length=32)] | MISSING = MISSING
    period_coverage: Annotated[list[PeriodCoverage], Field(max_length=500)] | MISSING = MISSING
    entity_coverage: Annotated[list[EntityCoverage], Field(max_length=500)] | MISSING = MISSING
    choice: Choice | MISSING = MISSING
    summed: Summed | MISSING = MISSING
    reporters_summed: Literal[True] | MISSING = MISSING
    reporters_combined: Annotated[int, Field(ge=2)] | MISSING = MISSING
    converted_from: Unit | MISSING = MISSING
    unit: Unit | MISSING = MISSING
    stat_var: Annotated[Text, AfterValidator(_bare_dcid)] | MISSING = MISSING

    @model_validator(mode="after")
    def _input_or_inputs(self) -> Self:
        if self.input is not MISSING and self.inputs is not MISSING:
            raise ValueError("a step takes `input` or `inputs`, not both")
        return self

    @model_validator(mode="after")
    def _unranked_members_on_ranked_roles(self) -> Self:
        """Only a rank counts unranked members, and only on a role of `params.rank_by`."""
        if not isinstance(self.left_out, list):
            return self
        counted = {gap.role for gap in self.left_out if gap.unranked_members is not MISSING}
        if not counted:
            return self
        if self.op != "rank":
            raise ValueError("only a `rank` step counts `unranked_members` and `undeclared_totals`")
        rank_by = self.params.get("rank_by") if isinstance(self.params, dict) else None
        ranked = (
            {role for role in rank_by if isinstance(role, str)}
            if isinstance(rank_by, list)
            else set()
        )
        if not counted <= ranked:
            raise ValueError("a rank counts `unranked_members` only on a role its `rank_by` holds")
        return self
