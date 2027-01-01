from __future__ import annotations

from collections.abc import Sequence

from pydantic import Field, SerializationInfo, SerializerFunctionWrapHandler, model_serializer
from pydantic.json_schema import SkipJsonSchema

from dfo_apis.search.models.terms.base import ROW_IDENTITY, StrictModel
from dfo_apis.search.models.terms.grammar import GraphRef, SlotKey, SlotValue


class StatVarSlotValue(StrictModel):
    """A (key, value) pair recording one slot member that a StatVar realises."""

    key: SlotKey = Field(description="the slot identity this StatVar realises")
    value: SlotValue = Field(description="the slot member value this StatVar carries")


class DateRange(StrictModel):
    """The first and last dates of the points an answer serves for a StatVar."""

    start: str | None = Field(default=None, description="first served date, e.g. '2012'")
    end: str | None = Field(default=None, description="last served date, e.g. '2022'")


def _is_empty(value: Sequence[object]) -> bool:
    return not value


def _is_false(value: bool) -> bool:
    return not value


class SourceCode(StrictModel):
    """A publisher's own series code for a StatVar, such as World Bank `DT.TDS.DEGG.CD`."""

    provenance: str = Field(description="the provenance dcid of the publisher that issues the code")
    code: str = Field(description="the publisher's series code, as the publisher writes it")
    exact: bool = Field(
        default=False,
        exclude_if=_is_false,
        description=(
            "true when the answer is the series the provenance files under this code and "
            "no other: a part naming the code as its source_code and the provenance as its "
            "source accepts this Spec as its answer. The answer reads its observations from "
            "the provenance alone, the provenance gives none of the code's StatVars another "
            "code or the Spec binds the unit the code names where every such code names "
            "another, and every StatVar a Datasets mint of the Spec serves is one of the "
            "code's. False, the default, is omitted: the code names a StatVar the answer "
            "serves, and the answer may hold other series or data of another source"
        ),
    )


class StatVar(StrictModel):
    """A resolved StatVar inside the region."""

    ref: GraphRef = Field(description="the resolved StatVar; exists in the graph")
    shape_id: str = Field(description="back-reference to its Shape family")
    slot_values: list[StatVarSlotValue] = Field(
        description=(
            "the bound what/how slot members this StatVar's own arcs assert; "
            "a StatVar realising none of the spec's bound slots carries []"
        )
    )
    constraint_properties: list[str] | None = Field(
        description=(
            "every constraint property dcid this StatVar's own arcs assert, bound or "
            "not, sorted; the family's root lists exactly the spec's value-bound "
            "properties, a StatVar with no constraints carries [], and null means "
            "its constraints are not known"
        )
    )
    data_date_range: DateRange | None = Field(
        default=None,
        description=(
            "the first and last dates of the points the answer's read plan serves for this "
            "StatVar; null when it serves none"
        ),
    )
    data_confirmed_at_destination: bool | None = Field(
        default=None,
        description=(
            "True=the destination entity confirmed the StatVar directly, "
            "False=only the origin entity did, "
            "None=not checked"
        ),
    )


def served_date_range(members: Sequence[StatVar]) -> DateRange | None:
    """The earliest start and latest end over `members`' served date ranges, or `None` when
    no member states either bound. ISO dates of one precision order as strings, so the
    bounds compare as text."""
    ranges = [sv.data_date_range for sv in members if sv.data_date_range is not None]
    start = min(filter(None, (r.start for r in ranges)), default=None)
    end = max(filter(None, (r.end for r in ranges)), default=None)
    if start is None and end is None:
        return None
    return DateRange(start=start, end=end)


class SentenceFacts(StrictModel):
    """What the sentence renderer reads of a Spec's served members
    (`ResolvedSpec.sentence_facts`). The engine derives it from the members
    (`SentenceFacts.of`); the sentence golden stores it beside each Spec, since the
    wire carries no member list for a replay to read."""

    members: list[GraphRef] = Field(
        description=(
            "each served member's ref and label, in served order: one member names the "
            "measure, and a candidate's member names tell alike readings apart"
        )
    )
    constraint_properties: list[list[str]] = Field(
        description=(
            "the distinct constraint property lists the members state, sorted; a member "
            "whose constraints are not known states none. The flow family reads them"
        )
    )

    @classmethod
    def of(cls, members: Sequence[StatVar]) -> SentenceFacts:
        """The facts `members` give the renderer."""
        return cls(
            members=[sv.ref for sv in members],
            constraint_properties=[
                list(properties)
                for properties in sorted(
                    {
                        tuple(sv.constraint_properties)
                        for sv in members
                        if sv.constraint_properties is not None
                    }
                )
            ],
        )


class ResolvedStatVars(StrictModel):
    """`resolved.stat_vars` on the wire: how many StatVars the answer holds, how many a
    Datasets mint of the Spec's definition serves, and the dates the answer serves over
    them. The members themselves stay off the wire; `GET /internal/datasets/records/{id}/members`
    lists the ones a mint serves.

    member_count is the population confirmed to carry observations at this
    resolve's own probe entities, among the members the shape's bindings admit.
    resolved.shape.member_count states that admitted population only where no
    member_digest is stated; otherwise it states the family the digest names. The
    admitted and confirmed populations differ for two reasons. A member the
    shape's bindings admit can carry no observation at the resolved place. And on
    a role-bearing shape the answer reads one role class of the admitted members:
    where a total stands for its breakdowns the breakdowns are folded into it, so a
    donor-only answer can state 255 admitted members beside 1 confirmed while every
    one of the 255 holds data. On a standard (non-role-bearing) shape this population can itself
    be a floor: the packaged code index does not source members for every
    shape family, so a shape outside it falls back to its recall sample, the
    members recall found, and member_count cannot exceed what that sample
    admitted. An answer naming one member of a family too large for one read stops
    reading once that member is confirmed, so member_count counts the members read: "latest
    life expectancy data" reads the family's total and not its other 350 members. A
    where-axis merge (same_shape.py, "population
    of Kenya and Uganda") publishes max() of its members' own member_count
    rather than the sum, since the same StatVar is typically confirmed at
    every member's own place and summing would double-count the
    intersection -- max() is a true lower bound of the union. member_count_exact
    records which of these applies.

    served_count is the mint's own count, a function of the definition alone: the
    StatVars a Datasets mint of `definition` serves, the length of its
    `trace.resolved_stat_vars`. It is stated whenever Search settled the membership the
    mint resolves: a family the code index decides, or a family the mint's member walk
    settled for this definition. Null when Search answers from members it could not
    settle, which the part flags with a `membership_unverified` warning.
    """

    member_count: int = Field(
        description=(
            "how many members are confirmed to carry observations at this "
            "resolve's own probe entities; see this model's own docstring for "
            "how this differs from resolved.shape.member_count"
        )
    )
    member_count_exact: bool = Field(
        default=True,
        description=(
            "True when member_count is a true total; False when it is a floor "
            "-- the population being at least member_count large, not exactly "
            "member_count -- because it was measured over a capped recall "
            "sample, because the probe stopped once the answer's member was "
            "confirmed, or because it is a where-axis merge's max() of its "
            "members' own counts rather than a computed union. Defaults to "
            "True, correct for a caller that has not measured otherwise"
        ),
    )
    served_count: int | None = Field(
        default=None,
        description=(
            "how many StatVars a Datasets mint of this Spec's definition serves, the "
            "length of its trace.resolved_stat_vars; 1 for a single series. Null when "
            "the membership is unsettled: Search answered from members the mint may not "
            "serve, and the part carries membership_unverified"
        ),
    )
    sums_components: bool = Field(
        default=False,
        exclude_if=_is_false,
        description=(
            "true when the definition binds a declared composite whose components sum: a "
            "datasets door `groupby` whose `by` keeps no `stat_var` adds the members of its "
            "different components into one series per cell, and a cell holding one "
            "component's member serves that member. The mint sums by the same rule "
            "(`code_index.composites.components_sum`). False, the default, is omitted: the "
            "answer binds no composite, or one whose components no sum adds. It "
            "says nothing about the slots: each slot's `summable` still governs a sum over "
            "that slot. Spec identity does not hash it"
        ),
    )
    splices_components: bool = Field(
        default=False,
        exclude_if=_is_false,
        description=(
            "true when the definition binds a declared spliced composite, whose components "
            "each serve their own years (the OECD headline: net flows to 2017, grant "
            "equivalents from 2018): a datasets door `groupby` whose `by` keeps no `stat_var` "
            "splices its components into one series per cell, each cell taking the members "
            "of the one component holding it, and adds no two components' values. The mint "
            "splices by the same rule (`code_index.composites.components_splice`) and refuses "
            "a frame in which a cell holds rows of two components. False, the default, is "
            "omitted: the answer binds no composite, or a stacked one, whose components "
            "`sums_components` states. It says nothing about the slots. Spec identity does "
            "not hash it"
        ),
    )
    data_date_range: DateRange | None = Field(
        default=None,
        description=(
            "the earliest first date and latest last date of the points the answer's read "
            "plan serves over its StatVars; null when it serves none"
        ),
    )
    source_codes: list[SourceCode] = Field(
        default_factory=list,
        exclude_if=_is_empty,
        description=(
            "the publisher series codes of the StatVars the answer serves, sorted by "
            "provenance then code and without repeats; left out when no served StatVar has a "
            "code. They identify the series a publisher files these StatVars under, and "
            "the answer is the same with or without them. A code names the whole answer "
            "only where its entry is exact"
        ),
    )
    per_series_members: SkipJsonSchema[list[GraphRef] | None] = Field(
        default=None,
        exclude=True,
        description=(
            "the StatVars the answer's read plan serves, in member order, on an answer that "
            "leaves its unshown preview out and has a facet whose selection is 'per_series'. "
            "Only the engine sets it, and a dump carries it only under the "
            "`ROW_IDENTITY_CONTEXT` serialisation context"
        ),
    )

    sums_one_component: SkipJsonSchema[bool] = Field(
        default=False,
        exclude=True,
        description=(
            "true beside `sums_components` when one component alone serves years, so the values "
            "add nothing. Dumped only under `ROW_IDENTITY_CONTEXT`"
        ),
    )

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler, info: SerializationInfo):
        # Left unannotated because pydantic publishes a wrap serialiser's return annotation as
        # the model's serialisation schema.
        data = handler(self)
        if not (info.context and info.context.get(ROW_IDENTITY)):
            return data
        if self.sums_one_component:
            data["sums_one_component"] = True
        if self.per_series_members:
            data["per_series_members"] = [
                {"ref": member.ref, "label": member.label} for member in self.per_series_members
            ]
        return data
