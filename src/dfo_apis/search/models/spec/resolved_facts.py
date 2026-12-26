from __future__ import annotations

from typing import Literal, Protocol

from dfo_frame_grammar import DeflationBasis
from pydantic import (
    Field,
    SerializationInfo,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)
from pydantic.json_schema import SkipJsonSchema

from dfo_apis.search.models.terms.base import ROW_IDENTITY, StrictModel
from dfo_apis.search.models.terms.definition import SpecDefinition
from dfo_apis.search.models.terms.entity import ResolvedEntity, is_none
from dfo_apis.search.models.terms.grammar import DataCommonsRef, GraphRef, SourceRef, TimeWindow
from dfo_apis.search.models.terms.vocab import EntityRoleKey, FacetBasis, RoleAxis
from dfo_data_tools.platform.vocabulary.roles import FlowAccount


class ResolvedFacet(StrictModel):
    """One facet axis's resolved value on a Spec (see ResolvedSpec.facets):
    which value backed the answer's observations, and why.

    basis is always present. ref/label are present when one distinct value
    served every carried series; selection carries "per_series" in their
    place when the carried series select different values on this axis, and
    the two never appear together. On the unit axis, refs lists those units.
    request_basis joins either shape, present only on the unit axis, only
    when unit was bound through the request form (currency/prices/base_year),
    one basis value per member the request named.

    Fields are flat and optional, validated by a model validator, rather
    than a discriminated ref/selection union. basis and request_basis are
    shared by both the single-ref and per-series shapes, so a union would
    duplicate them across arms for a mechanical gain (moving the
    ref/selection XOR to the type level) without expressing the
    request_basis-only-on-unit constraint, since that constraint is about
    which AXIS a ResolvedFacet lives under (see ResolvedSpec.facets), not
    its ref/selection shape. This is also response-only data, never
    deserialized from untrusted client bytes, so a runtime validator is
    the right tool for catching an illegal engine-side construction.
    """

    basis: FacetBasis = Field(
        description=(
            "'bound' when this axis was constrained by the request, "
            "'declared_default' when an unbound axis took the default the "
            "StatVar declares in the graph (its defaultMeasurementMethod arc on "
            "measurementMethod), 'fallback' when neither applies and "
            "the deployment policy supplied the value: facets holding a point in "
            "the requested years first, then DFO's facets for a variable both DFO "
            "and base Data Commons hold, then the most places or role tuples "
            "covered there, then the most requested years the span covers, then "
            "most observations, then the latest observation, then a deterministic "
            "tie-break"
        )
    )
    ref: str | None = Field(
        default=None,
        description=(
            "the axis's resolved dcid, present when one distinct value served "
            "every carried series; absent when selection is 'per_series'"
        ),
    )
    label: str | None = Field(
        default=None,
        description="best-effort display label for ref; present only alongside ref",
    )
    currency: str | None = Field(
        default=None,
        pattern=r"^[A-Z]{3}$",
        description=(
            "unit axis only, alongside ref: the ISO 4217 code of the currency ref is "
            "denominated in, from the graph's currency units (CurrencyUSD, USDollar and the "
            "base Data Commons Currency members such as INR); absent when ref is no "
            "currency. The sentence reads it: US dollars go to the byline's unit token, any "
            "other currency stays in the heading"
        ),
    )
    source: SourceRef | None = Field(
        default=None,
        description=(
            "provenance axis only, alongside ref: the organisation behind the "
            "provenance, from the origin catalogue"
        ),
    )
    data_commons: DataCommonsRef | None = Field(
        default=None,
        description=(
            "provenance axis only, alongside ref: the Data Commons the provenance's data comes from"
        ),
    )
    documentation: str | None = Field(
        default=None,
        description=(
            "provenance axis only, alongside ref: the Graph API route of the provenance's "
            "document, GET /api/graph/documentation/{dcid}"
        ),
    )
    account: FlowAccount | None = Field(
        default=None,
        description=(
            "provenance axis only, alongside ref: whose account of a flow the provenance "
            "gives, when ref is a dataset the code index declares; 'provider' when it "
            "reports flows as their providers record them"
        ),
    )
    selection: Literal["per_series"] | None = Field(
        default=None,
        description=(
            "'per_series' when the carried series select different values on "
            "this axis; present in place of ref/label, never alongside them"
        ),
    )
    refs: list[str] | None = Field(
        default=None,
        description=(
            "unit axis only, alongside selection 'per_series': the distinct unit dcids the "
            "carried series select, in series order; a series selecting no unit adds none"
        ),
    )
    prices: list[Literal["current", "constant"]] | None = Field(
        default=None,
        exclude_if=is_none,
        description=(
            "unit axis only, alongside ref or selection: the price bases the served units "
            "are in, 'current' before 'constant', one per distinct basis over every carried "
            "series. Under a unit request it is the request's prices. Otherwise each "
            "series' unit reads as a unit request matches it natively, under its own "
            "StatVar's measurementQualifier, so one unit under StatVars in both bases lists "
            "both: a unit the unit registry prices states its own (a chained one constant), "
            "any other currency unit is in the prices its StatVar's measurementQualifier "
            "states (Nominal current, RealValue constant), else current prices, and a PPP "
            "or international-dollar unit is in the prices a priced measurementQualifier "
            "states. [] when no served unit is money; absent where a carried series names "
            "no unit, where the graph read of a unit's currency failed, or off the unit axis"
        ),
    )
    stated_prices: list[Literal["current", "constant"]] | None = Field(
        default=None,
        exclude_if=is_none,
        description=(
            "unit axis only, alongside prices: the bases in prices the data states, in the "
            "same order. A unit the unit registry prices, a priced measurementQualifier or a "
            "unit request states its basis. A basis in prices and not here is inferred: a "
            "currency unit with no priced measurementQualifier read as current prices. A "
            "basis is stated only where every served unit in it states it. Absent where "
            "prices is"
        ),
    )
    request_basis: dict[str, FacetBasis] | None = Field(
        default=None,
        description=(
            "per-member basis (currency/prices/base_year) for a unit axis "
            "bound through the request form; present only on the unit axis, "
            "alongside either ref/label or selection"
        ),
    )
    chosen_by_engine: SkipJsonSchema[bool] = Field(
        default=False,
        exclude=True,
        description=(
            "whether the engine bound this axis itself: the unit axis of an answer narrowed "
            "to one currency of the series that share its concept. basis is 'bound' there as "
            "for a requested unit. Only the engine sets it, and a dump carries it only under "
            "the `ROW_IDENTITY_CONTEXT` serialisation context"
        ),
    )
    asked_as_declared: SkipJsonSchema[bool] = Field(
        default=False,
        exclude=True,
        description=(
            "whether the request asks for the unit the series is declared in, which binds "
            "nothing: basis is that of an unasked unit. Only the engine sets it, and a dump "
            "carries it only under the `ROW_IDENTITY_CONTEXT` serialisation context"
        ),
    )

    @model_validator(mode="after")
    def _ref_label_selection_shape(self) -> ResolvedFacet:
        if self.label is not None and self.ref is None:
            raise ValueError("label is only meaningful alongside ref")
        if (
            self.source is not None
            or self.data_commons is not None
            or self.documentation is not None
            or self.currency is not None
            or self.account is not None
        ) and self.ref is None:
            raise ValueError(
                "source, data_commons, documentation, currency and account are only "
                "meaningful alongside ref"
            )
        if (self.ref is not None) == (self.selection is not None):
            raise ValueError("exactly one of ref or selection must be present")
        if self.refs is not None and self.selection is None:
            raise ValueError("refs is only meaningful alongside selection")
        if (self.prices is None) != (self.stated_prices is None) or not set(
            self.stated_prices or ()
        ) <= set(self.prices or ()):
            raise ValueError("stated_prices is a subset of prices, present exactly when it is")
        return self

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler, info: SerializationInfo):
        # Left unannotated for the reason `PartSource._serialize` gives.
        data = handler(self)
        if info.context and info.context.get(ROW_IDENTITY):
            for name in ("chosen_by_engine", "asked_as_declared"):
                if getattr(self, name):
                    data[name] = True
        return data


class ResolvedScope(StrictModel):
    """The full member set of an entity axis this Spec's request left unnamed
    (see ResolvedSpec.scope).

    ``axis`` is observationAbout when place defaulting expanded a place-less
    request, and origin or destination when directional-role defaulting
    expanded a role-bearing request. ``members`` lists the entities on that axis
    the answer's read plan serves, the ones a coverage breadth dimension for the
    same axis counts. members is the single-element ["Earth"] list when the query
    resolved as a worldwide total.
    The response-level diagnostics may include place_scope_defaulted or
    role_scope_defaulted for such resolution, but those warnings are not a
    per-Spec one-to-one representation of this field. The scope lives outside
    BaseIdentity, the spec hash, and resolved.entities: a resubmit of the
    same definition rediscovers it from the live graph.
    """

    axis: EntityRoleKey = Field(
        description="the role-keyed axis the request left unnamed and the engine defaulted"
    )
    members: list[ResolvedEntity] = Field(
        description=(
            "every entity on axis this Spec's read plan serves, sorted by ref; each carries "
            "role == axis and a best-effort label/entity_type from a batched graph read, "
            "None when the graph has neither"
        )
    )
    unsettled: SkipJsonSchema[bool] = Field(
        default=False,
        exclude=True,
        description=(
            "whether members are the countries with data because a read of the full list of "
            "places timed out or failed in this request, so a later one may answer over more "
            "places. Only the engine sets it, and a dump carries it only under the "
            "`ROW_IDENTITY_CONTEXT` serialisation context"
        ),
    )

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler, info: SerializationInfo):
        # Left unannotated for the reason `PartSource._serialize` gives.
        data = handler(self)
        if self.unsettled and info.context and info.context.get(ROW_IDENTITY):
            data["unsettled"] = True
        return data


class MeasureAxisValue(StrictModel):
    """One measure axis and the value a measure partition holds on it (see
    ResolvedSpec.measure_axis_values)."""

    axis: str = Field(
        description=(
            "the declared measure-axis identifier (code_index.types.MeasureAxis.axis), "
            "e.g. 'measuredProperty' or a constraint-property dcid such as "
            "'financialFlowType'"
        )
    )
    value: GraphRef = Field(
        description="the value's dcid and the measure index's label for it, e.g. Gross"
    )


class SpecAlternativeMeasure(StrictModel):
    """One other measure this Spec could equally answer with (see
    ResolvedSpec.alternative_measures): either another populated partition
    from the same family as the one this Spec's own served rows exhibit, or
    a genuinely distinct also_plausible candidate whose only difference from
    this Spec is measured_property (measurement_denominator held equal),
    folded in here instead of left as a second candidates entry. Carries its
    own identity and a label that disambiguates it.

    `definition` is minted by editing this Spec's own already-minted
    identity onto this partition's measure axes (retrieval.bound_values.
    mint_sibling_identity), an index-scan projection, not a resolution.
    Carries identity and a label only: no stat_vars, no coverage, no trace.
    ResolvedSpec's own required fields have no defaults, so producing one as
    a Spec would mean fabricating a resolution that never ran.

    Post `definition` back as `identity` on a dataset_resubmit identity entry to
    switch onto this measure: the identity's own what/how slots (this
    partition's per-partition-declared axes included, e.g. CRS cooperation
    modality) name the family the packaged code index's own election
    recovers members from, the same recovery a resubmit of this Spec's own
    identity uses.

    `axis` names the sentence token whose menu offers the entry. A partition
    that differs from this Spec's only in price basis (`measurementQualifier`
    `Nominal` or `RealValue`) is a unit option, axis "unit", offered by the
    byline's unit token (binding_ref "unit:"). Every other entry is a measure
    option, axis "what". The measure menu holds one entry per measure
    whatever its price basis, so no two "what" entries differ only in price
    basis.
    """

    definition: SpecDefinition = Field(
        description="the alternative measure's own {schema_version, spec_id, identity}"
    )
    label: str = Field(
        description=(
            "readable text for this option, distinct from every other entry's on the "
            "same axis. A 'what' entry names the measure without its price basis "
            "('net disbursements'), and differs from measure_label; a 'unit' entry "
            "names the prices it switches to ('constant prices')"
        )
    )
    axis: Literal["what", "unit"] = Field(
        description=(
            "the sentence token whose menu offers this entry: 'what', the measure "
            "noun, or 'unit', the byline's unit token (SentenceToken.axis 'unit', "
            "binding_ref 'unit:'), for a partition that differs from this Spec's "
            "only in price basis"
        )
    )
    measure_axis_values: list[MeasureAxisValue] = Field(
        description=(
            "every axis this measure's partition holds a value on, with that value, in "
            "measure-axis declaration order; the same projection as "
            "ResolvedSpec.measure_axis_values"
        )
    )
    served_rows: int | None = Field(
        default=None,
        ge=1,
        description=(
            "the rows a resubmit of `definition` would write at this Spec's bound roles, "
            "in the terms of download.rows: one per series and year with a point inside "
            "the requested window, or under 'latest' one per series holding its StatVar's "
            "latest year, a series being a served StatVar at one entity, or donor and "
            "recipient pair. A Spec that merges several answers counts at every entity its "
            "answers bind. A StatVar the coverage artifact does not hold adds no rows, and "
            "a measure that would serve none, including one whose StatVars are all missing "
            "from the artifact, is not listed. None where the count needs graph reads (a "
            "subject-place family, or a family the code index does not decide), or where "
            "the merged answers read different years or coverage"
        ),
    )
    served_rows_exact: bool | None = Field(
        default=None,
        description=(
            "true when served_rows equals the download.rows of a resubmit of "
            "`definition`; false when it is an upper bound: a counted StatVar whose series "
            "sit in more than one facet group (provenance, method and unit) in the window; "
            "an answer read in bulk whose measure's StatVars sit in more than one facet; "
            "under 'latest', a StatVar with a facet observed more often than yearly; an "
            "answer that pins a facet value; or a unit request whose conversion cannot be "
            "read as download.rows_exact describes, or that converts a counted series from "
            "a currency the answer does not serve. Null exactly when served_rows is null"
        ),
    )


class RelatedMeasure(StrictModel):
    """One other StatVar from the StatVarGroup this Spec's one StatVar belongs to (see
    ResolvedSpec.related_measures), with data at the Spec's places.

    `definition` is minted from the member's own five-tuple and constraint values, with this
    Spec's entities and requested window and no facets, since a unit or source this Spec
    pins belongs to its own measure. Post `definition` back as `identity` on a
    dataset_resubmit identity entry to switch onto this measure.
    """

    stat_var: GraphRef = Field(
        description=(
            "the StatVar this measure reads, labelled with its graph name, or its dcid when it "
            "has none"
        )
    )
    definition: SpecDefinition = Field(
        description="the measure's own {schema_version, spec_id, identity}"
    )


class OpenAxisValueCount(StrictModel):
    """One declared value on an open constraint axis and how many served members
    declare it (see OpenConstraintAxisFact.values)."""

    value: GraphRef = Field(description="the declared value")
    count: int = Field(description="how many distinct served members declare this value")


class OpenConstraintAxisFact(StrictModel):
    """One constraint axis the query left open, and what this Spec's own
    served StatVar members exhibit on it (see ResolvedSpec.open_axis_facts):
    whether they agree on a single declared value or differ, what that
    agreed value is when one exists, how many distinct values the axis
    actually served, and how many declare none at all.
    """

    property: str = Field(description="the constraint property dcid this fact is about")
    varies: bool = Field(
        description=(
            "False when every served member that declares a value for this axis "
            "declares the same one (including when none of them declare one at all, "
            "since declaring nothing is itself an agreeing value here, the same rule "
            "resolved.alternative_measures' own observed-partition read applies); "
            "True when they differ"
        )
    )
    value: GraphRef | None = Field(
        default=None,
        description=(
            "the single value every served member that declares one for this axis "
            "agrees on; present only when varies is False and at least one member "
            "declares a value, absent when varies is True or every member declares "
            "nothing"
        ),
    )
    distinct_count: int = Field(
        description=(
            "how many distinct declared values the served members actually exhibit "
            "for this axis, not counting a member that declares nothing. 0 when "
            "every member declares nothing, 1 when varies is False and value is set. "
            "Counted over the served members' own declarations, independent of this "
            "response's observation window: a query's applied when-slot narrows which "
            "observation points are returned, not which constraint values a member "
            "declares, so this count is never scoped to that window the way an "
            "observation-count field on this contract is"
        )
    )
    undeclared_count: int = Field(
        description=(
            "how many served members declare no value at all for this axis. A member "
            "whose arc names the axis but never resolved to a dcid counts here too, the "
            "same as a member that never asserted the axis at all"
        )
    )
    values: list[OpenAxisValueCount] = Field(
        default_factory=list,
        description=(
            "every declared value with the number of served members declaring it, "
            "highest count first, then by dcid. Each served StatVar counts once, also "
            "after a merge of answers that serve it more than once, so the counts plus "
            "undeclared_count sum to the distinct served members. Labels as for value"
        ),
    )


class RoleAxisFact(StrictModel):
    """One directional role axis (origin or destination) a role-bearing
    Spec's query left open, and what this Spec's own confirmation already
    knows about its member scope (see ResolvedSpec.role_axis_facts).

    Unlike OpenConstraintAxisFact, a role axis has no declared value of its
    own that could vary across served members -- the axis is a place a flow
    entity binds, not a constraint members assert -- so this carries no
    varies/undeclared_count of its own; it carries only what a role axis
    genuinely has: a population size and whether that population is known.
    """

    role: RoleAxis = Field(description="which flow axis this fact is about")
    member_count: int | None = Field(
        description=(
            "how many entities this axis' open scope resolves to, leaving out the "
            "group totals the code index declares beside their members (party_kind "
            "total), as the default download leaves them out; a scope of totals alone "
            "counts them all. It includes the residual members residual_count counts, "
            "whose rows the download's frame keeps, so it is the number of members on "
            "the frame's column for the axis, and member_count minus residual_count "
            "counts the countable parties. None when the "
            "count could not be established without a read this response chose not "
            "to make (e.g. a discovered opposite axis whose own role index was "
            "omitted after a cap trip); the fact still publishes in that case, "
            "naming the axis as open with an explicit unknown rather than staying "
            "silent about it"
        )
    )
    residual_count: int | None = Field(
        default=None,
        exclude_if=is_none,
        description=(
            "how many members of this axis' open scope hold figures no single party does "
            "(party_kind residual, such as the DAC's 'Africa, unallocated by country'), "
            "counted in member_count, whose rows the download's frame keeps. Absent where "
            "the scope holds none, and where member_count is None"
        ),
    )
    members_available: bool = Field(
        description=(
            "whether the member list this count summarises is itself known and "
            "could be enumerated (e.g. through entity_options or the options door), "
            "not just counted. False exactly when member_count is None"
        )
    )
    holds_multilaterals: bool | None = Field(
        default=None,
        exclude_if=is_none,
        description=(
            "for the origin axis, whether its open population holds a multilateral "
            "organisation (see ResolvedEntity.multilateral), read from the member list "
            "where it is known and otherwise from the parties the served datasets publish "
            "on the axis: true for the CRS's donors. Absent for the destination axis"
        ),
    )

    def counting(self, split: CountedMembers) -> RoleAxisFact:
        """This fact counting `split`, the members of its axis
        (`dfo_data_tools.indexes.code_index.views.party_kinds.party_split`): its parties and residual members together
        as `member_count`, and its residual members as `residual_count`, absent where there
        are none."""
        return self.model_copy(
            update={
                "member_count": split.member_count,
                "residual_count": split.residual_count or None,
            }
        )


class CountedMembers(Protocol):
    """The counts of an open role's members a `RoleAxisFact` states
    (`dfo_data_tools.indexes.code_index.views.party_kinds.PartySplit`)."""

    @property
    def member_count(self) -> int: ...

    @property
    def residual_count(self) -> int: ...


class DownloadLicence(StrictModel):
    """The licence of the provenance a Spec's file cites. Its terms page is on the
    provenance's source page."""

    label: str = Field(
        description=(
            "the licence's name: the `name` of the licenseType node the provenances of "
            "the provenance's source-index entry agree on"
        )
    )


class DownloadFacts(StrictModel):
    """What a Datasets mint of this Spec's definition writes in its default file (no
    grouping), known before the first download. Rows and series count what the answer's
    read plan serves over the identity's whole window: every year for no window, the
    range for a range, and each series' latest year for `latest`."""

    rows: int | None = Field(
        default=None,
        description=(
            "the rows the definition's series serve: one per series and date, totals "
            "included. A long-layout CSV or XLSX keeps the rows where a role the Datasets "
            "options document lists in long_layout_totals holds a total out of its main "
            "table, so that table can hold fewer. Null when it could understate: a served "
            "member the coverage artifact does not hold, or an answer that covers the "
            "countries with data because the check of its other places did not finish"
        ),
    )
    rows_exact: bool = Field(
        description=(
            "true when rows equals the mint's coverage.rows. Under a unit request rows "
            "counts only the rows the conversion keeps: at constant prices each entity's "
            "rows in the years its deflator holds, none when it lacks the base year. False "
            "when rows is an upper bound: a unit request whose conversion cannot be read "
            "from the loaded conversion tables (none loaded, served facets under several "
            "recipes or in a unit that is no currency, or no single deflator role), or a "
            "series whose facets carry no complete date list. False when rows is null"
        )
    )
    series: int | None = Field(
        default=None,
        description=(
            "the series in the file: distinct (StatVar, entities) with a point, the "
            "mint's series_count. Null when rows is null"
        ),
    )
    window: TimeWindow | None = Field(
        default=None,
        description="the first and last years of the file's points; null when rows is null",
    )
    licence: DownloadLicence | None = Field(
        default=None,
        description=(
            "the licence of the one provenance the answer serves, from the origin "
            "catalogue; null when it serves several, or the catalogue names no single "
            "licence for it"
        ),
    )


class ConversionCurrency(StrictModel):
    """One currency a unit request can convert this answer to, with the years each price
    basis converts. A request whose tables leave out some of the years the answer serves
    shows the years stated here, and departs `year_unavailable` naming the table."""

    code: str = Field(description="the ISO 4217 code a unit request names the currency by")
    noun: str = Field(
        description=(
            "the plural English noun the sentence's unit token names the currency by "
            "('euros', 'Guatemalan quetzales')"
        )
    )
    current_years: TimeWindow | None = Field(
        description=(
            "the first and last years a current-price request in this currency shows, the "
            "longest run of consecutive years, inside the years the answer serves "
            "(download.window), in which the recipe's exchange-rate table holds a rate for "
            "this currency and for the native currency of every facet the answer serves. "
            "It equals download.window when the conversion keeps every served year. With "
            "no download.window, the run the tables hold. Null when no year converts"
        )
    )
    constant_years: TimeWindow | None = Field(
        description=(
            "the first and last years a constant-price request in this currency shows, at "
            "any base year from base_year_min to base_year_max, the longest run of "
            "consecutive years, read as current_years is, in which the exchange-rate table "
            "holds a rate for the native currency of every facet the answer serves and the "
            "deflator table a value for at least one entity the answer serves on the "
            "recipe's deflator role, bound or open. The conversion leaves out an entity's "
            "rows in the years its deflator lacks, and the answer names them "
            "(deflator_missing_omitted). Null when no year converts or no base year exists"
        )
    )
    base_year_min: int | None = Field(
        description=(
            "the first base year a constant-price request in this currency converts at. "
            "With base_year_max it spans the run of consecutive years, ending at the latest, in "
            "which the deflator table holds an actual value, the exchange-rate table a rate "
            "for the currency, and the deflator table a value for at least one entity the "
            "answer serves on the recipe's deflator role. The conversion leaves out every "
            "row of an entity whose deflator lacks the base year, and the answer names it "
            "(deflator_missing_omitted). Null when no such year exists"
        )
    )
    base_year_max: int | None = Field(
        description="the last base year a constant-price request in this currency converts at"
    )
    base_years: SkipJsonSchema[list[int]] = Field(
        default_factory=list,
        exclude=True,
        description=(
            "every base year a build in this currency converts at, in order, which can have "
            "gaps (`ConversionAvailability.accepted_base_years`). Set and dumped as "
            "current_unrated is"
        ),
    )
    current_shown: SkipJsonSchema[TimeWindow | None] = Field(
        default=None,
        exclude=True,
        description=(
            "the first and last years a current-price build in this currency can read: those "
            "of the most years with rows that have none in current_unrated between them "
            "(`conversion.converting_window`). A row the "
            "source publishes in this currency reads no rate, which current_years does not "
            "say. The years of current_years where the answer states no years, and None where it "
            "states some and none converts. Set and dumped as current_unrated is, a None "
            "included"
        ),
    )
    constant_shown: SkipJsonSchema[TimeWindow | None] = Field(
        default=None,
        exclude=True,
        description=(
            "as current_shown, for a constant-price build, which also needs a deflator of one "
            "entity in each year"
        ),
    )
    current_unrated: SkipJsonSchema[list[int]] = Field(
        default_factory=list,
        exclude=True,
        description=(
            "the years a build of the dataset reads in which the exchange-rate table lacks a "
            "rate a current-price conversion reads, in order. A build refuses a year it "
            "lacks. Empty where the answer states no years. Only the engine sets it, and a "
            "dump carries it only under the `ROW_IDENTITY_CONTEXT` serialisation context"
        ),
    )
    constant_unrated: SkipJsonSchema[list[int]] = Field(
        default_factory=list,
        exclude=True,
        description="as current_unrated, for a constant-price conversion",
    )

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler, info: SerializationInfo):
        # Left unannotated for the reason `PartSource._serialize` gives.
        data = handler(self)
        if info.context and info.context.get(ROW_IDENTITY):
            for name in ("base_years", "current_unrated", "constant_unrated"):
                if years := getattr(self, name):
                    data[name] = years
            for name in ("current_shown", "constant_shown"):
                if name in self.model_fields_set:
                    window = getattr(self, name)
                    data[name] = None if window is None else window.model_dump(exclude_none=True)
        return data


class PriceBasisRoute(StrictModel):
    """One price basis a part can serve and the route to it (see
    ResolvedSpec.price_bases)."""

    prices: Literal["current", "constant"] = Field(description="the price basis")
    via: Literal["served", "alternative", "unit_request"] = Field(
        description=(
            "how to reach it: 'served', the Spec as built serves it; 'alternative', "
            "resubmit the definition of the 'unit' entry of alternative_measures at this "
            "basis; 'unit_request', post a facets.unit request at this basis, which "
            "unit_conversion converts"
        )
    )


class UnitConversion(StrictModel):
    """The conversions a unit request can ask of this answer: the currencies, years and base
    years the conversion recipe of its served members converts. A request posts one as the
    identity's `facets.unit` (`IdentityFacetValueRequest`)."""

    currencies: list[ConversionCurrency] = Field(
        description=(
            "each currency a unit request accepts that converts at least one served year "
            "at current prices, at a constant-price base year, or both, sorted by code"
        )
    )
    default_base_year: int = Field(
        description=(
            "the base year a constant-price request that names none completes to: the "
            "deflatorBaseYear every conversion table declares"
        )
    )
    role_currencies: dict[EntityRoleKey, str] = Field(
        default_factory=dict,
        description=(
            "the ISO 4217 code of the national currency (the graph's nationalCurrencyOf "
            "arc) of the one entity bound on each role, among `currencies`. A role bound "
            "to several entities, or to one no single currency names, is absent. A "
            "request may name the role ({'role': 'origin'}) or the code"
        ),
    )
    deflation_basis: DeflationBasis | None = Field(
        default=None,
        description=(
            "whose prices a conversion to constant prices deflates the values by: the "
            "donor's, the recipient's, or the national prices of the place a series is about. "
            "Null when the served members deflate on roles of different bases or declare none"
        ),
    )
    default_year_lacks: SkipJsonSchema[Literal["exchange_rates", "deflators"]] = Field(
        default="exchange_rates",
        exclude=True,
        description=(
            "the table that keeps default_base_year from converting, read only on an answer "
            "whose request named no base year and took another. Only the engine sets it"
        ),
    )


class MembersNotStated(LookupError):
    """A Spec rebuilt from its wire form has no served members, sentence facts or built
    shape label: the engine states them in `build_spec`, and the wire includes none. Reading
    one there is a programming error, raised so the reader does not answer from an empty
    list."""

    def __init__(self, fact: str) -> None:
        super().__init__(f"ResolvedSpec.{fact} is not stated on a Spec rebuilt from its wire form")
