"""Wire models for dataset mint inputs, scope, and rendering options.

The published mint schema and runtime validation use these same model definitions.
"""

from __future__ import annotations

import difflib
from collections.abc import Mapping
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    Tag,
    TypeAdapter,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)

from datasets_api.models import CanonicalDefinition, _require_schema_version_int
from dfo_platform.named import cut, named_capped
from dfo_platform.validation import refusal_with_alternatives
from dfo_platform.wire import is_none

FACET_AXES: tuple[str, ...] = ("provenance", "measurementMethod", "unit")
NULL_REF_FACET_AXES: tuple[str, ...] = ("measurementMethod", "unit")
"""Axes whose ref binding may be null, as in the identity core: every facet carries a
provenance, so a null provenance ref names nothing."""

# Mirrors the SDMX client: `+` separates AND filters and `,` joins OR values.
# The client hardcodes both characters, so invalid values are rejected at this boundary.
_SDMX_RESERVED_VALUE_CHARS: tuple[str, ...] = ("+", ",")
# The deepest `groupby.levels` depth. A depth past a code's parent chain leaves the code as
# itself, so this refuses only depths no code hierarchy reaches, and it keeps a query depth
# far inside Python's integer string conversion limit.
MAX_GROUPBY_LEVEL_DEPTH = 99
# A `groupby.codes` entry: a code dcid, whose characters leave `|` and `,` free to separate
# the entries of the `groupby.codes` query value, which splits each at its first `:`.
GROUPBY_CODE_PATTERN = r"^[A-Za-z0-9_./:-]+$"
# The most codes a `groupby.codes` list holds on one axis. The largest summable code system,
# `crsPurpose`, holds 289 codes across its levels, so a list naming every code fits with room
# for that system to grow threefold, and a list past it names codes no system holds.
MAX_GROUPBY_CODES_PER_AXIS = 1000
# The longest `groupby.codes` entry. Code dcids run to about 30 characters
# (`CRSCooperationModalityCodeA01`), so this bounds the work an entry costs well above any.
MAX_GROUPBY_CODE_LENGTH = 128
_STAT_VAR_AXIS = "stat_var"


type WindowInclude = Literal["partial", "projected"]

_INCLUDE_DESCRIPTION = (
    "the kinds of incomplete rows to serve: `partial` for a source's partially reported "
    "periods, `projected` for projection rows. Absent serves neither"
)


class WindowAll(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["all"] = Field(default="all", description="`all` serves every year")
    include: list[WindowInclude] | None = Field(default=None, description=_INCLUDE_DESCRIPTION)


class WindowLatest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["latest"] = Field(
        default="latest", description="`latest` serves each series' most recent year"
    )
    include: list[WindowInclude] | None = Field(default=None, description=_INCLUDE_DESCRIPTION)


class WindowRange(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["range"] = Field(
        default="range", description="`range` serves the years from `start_year` to `end_year`"
    )
    include: list[WindowInclude] | None = Field(default=None, description=_INCLUDE_DESCRIPTION)
    start_year: int | None = Field(
        default=None,
        description="the first year served. Null leaves the range open at the start",
    )
    end_year: int | None = Field(
        default=None,
        description=(
            "the last year served, at least `start_year` when both are given. Null leaves the "
            "range open at the end. A range sets at least one of the two"
        ),
    )

    @model_validator(mode="after")
    def _at_least_one_bound(self) -> WindowRange:
        if self.start_year is None and self.end_year is None:
            raise ValueError("a range window requires start_year, end_year, or both")
        if (
            self.start_year is not None
            and self.end_year is not None
            and self.start_year > self.end_year
        ):
            raise ValueError("start_year must not be greater than end_year")
        return self


WindowScope = Annotated[WindowAll | WindowLatest | WindowRange, Field(discriminator="kind")]


class FacetRefBinding(BaseModel):
    """A facet axis bound to a specific ref.

    Every axis accepts this form. The unit axis also accepts `FacetUnitRequestBinding`, the
    conversion-request form (`currency`, `prices`, `base_year`), and `FacetNationalCurrencyBinding`.
    A null `ref` binds the facets that declare no value on the axis, and only the
    `measurementMethod` and `unit` axes accept it.
    """

    model_config = ConfigDict(extra="forbid")
    ref: str | None = Field(
        description=(
            "the ref the axis is bound to. Null binds the facets that declare no value on the "
            "axis, and only the `measurementMethod` and `unit` axes accept it"
        )
    )


class UnitCurrencyRole(BaseModel):
    """A unit-request `currency` naming a spec role rather than a concrete
    ISO 4217 code: convert to the currency of whichever entity is bound in
    that role. The role must be one the resolved StatVar declares.
    """

    model_config = ConfigDict(extra="forbid")
    role: Literal["origin", "destination", "observationAbout"] = Field(
        description=(
            "the entity role whose currency is meant: `origin`, `destination` or "
            "`observationAbout`. The dataset must declare the role"
        )
    )


class UnitRequestBindingBase(BaseModel):
    """The `currency`/`prices` members every unit-request form shares: an
    upper-case ISO 4217 code or a role shape (`UnitCurrencyRole`), resolved
    per row to that entity's current currency, and the price basis each
    concrete form below narrows to its own `Literal`.
    """

    model_config = ConfigDict(extra="forbid")
    currency: Annotated[str, Field(pattern=r"^[A-Z]{3}$")] | UnitCurrencyRole = Field(
        description=(
            "the currency to convert into: an upper-case ISO 4217 code, or a `role` object "
            "naming the entity role whose current currency is meant"
        )
    )
    prices: Literal["current", "constant"] = Field(
        description="`current` for prices of each year, `constant` for prices of one base year"
    )


class UnitCurrentPricesRequestBinding(UnitRequestBindingBase):
    """The unit axis's own conversion-request form for `prices: "current"`:
    no `base_year` member.
    """

    prices: Literal["current"] = Field(
        default="current", description="`current` converts at each year's own prices"
    )


class UnitConstantPricesRequestBinding(UnitRequestBindingBase):
    """The unit axis's own conversion-request form for `prices: "constant"`:
    `base_year` is a required member.
    """

    prices: Literal["constant"] = Field(
        default="constant", description="`constant` converts at the prices of `base_year`"
    )
    base_year: int = Field(description="the year whose prices the values are restated in")


FacetUnitRequestBinding = Annotated[
    UnitCurrentPricesRequestBinding | UnitConstantPricesRequestBinding,
    Field(discriminator="prices"),
]


class FacetNationalCurrencyBinding(BaseModel):
    """The unit axis bound to each entity's own currency: at each entity `role`
    binds, the facets whose unit is the one currency the graph's
    `nationalCurrencyOf` names for it, served as published and never converted.
    The conversion request naming the same role (`UnitCurrencyRole`) converts
    each row into that currency instead.
    """

    model_config = ConfigDict(extra="forbid")
    national_currency: UnitCurrencyRole = Field(
        description="the entity role whose national currency is kept, with no conversion"
    )


def _facet_binding_discriminator(value: object) -> str:
    """Tags a value by its key: `ref`, `national_currency`, otherwise `request`.

    Shape-based tagging preserves the relevant validation error for malformed bindings.
    """
    if isinstance(value, Mapping):
        for tag in ("ref", "national_currency"):
            if tag in value:
                return tag
        return "request"
    if isinstance(value, FacetRefBinding):
        return "ref"
    if isinstance(value, FacetNationalCurrencyBinding):
        return "national_currency"
    return "request"


FacetBinding = Annotated[
    Annotated[FacetRefBinding, Tag("ref")]
    | Annotated[FacetUnitRequestBinding, Tag("request")]
    | Annotated[FacetNationalCurrencyBinding, Tag("national_currency")],
    Discriminator(_facet_binding_discriminator),
]


def _known_facet_axis(axis: str) -> str:
    """`axis` when it is one of `FACET_AXES`, else a refusal listing them.

    The nearest axis leads the alternatives and the message when the posted name is close to
    it, as `units` is to `unit`."""
    if axis in FACET_AXES:
        return axis
    nearest = difflib.get_close_matches(axis, FACET_AXES, n=1)
    alternatives = nearest + [known for known in FACET_AXES if known not in nearest]
    hint = f" Did you mean {nearest[0]!r}?" if nearest else ""
    raise refusal_with_alternatives(
        "facet_axis_unknown",
        f"unknown facet axis {cut(axis)!r}.{hint} The facet axes are {', '.join(FACET_AXES)}.",
        alternatives=alternatives,
        axis=cut(axis),
    )


FacetAxis = Annotated[str, AfterValidator(_known_facet_axis)]
"""A `scope.facets` key. An unknown one is refused at its own key, listing `FACET_AXES`."""


class Scope(BaseModel):
    """The `scope` block a mint request may carry. On a `spec_id` input each
    supplied member replaces the stored spec's value for that member whole,
    and an omitted member keeps the spec's value. On a `statvar_set` input,
    which has no stored spec, an omitted member is unbound (everything).
    `window` narrows the result to `all`, `latest`, or a
    `start_year`/`end_year` range. `entities` binds role names to non-empty
    lists of dcids (a role's values must each be non-empty and must not
    contain `+` or `,`). `facets` binds a known axis (`provenance`,
    `measurementMethod`, `unit`) to a specific ref, or `measurementMethod`
    or `unit` to a null ref. The `unit` axis alone may instead carry a
    conversion request (`FacetUnitRequestBinding`) or ask for each entity's
    own currency (`FacetNationalCurrencyBinding`).
    """

    # Validate roles and values against the SDMX client's filter rules before resolution. Empty
    # dcids are rejected here because the client allows them through to HTTP and no dcid grammar
    # accepts them. Identity-core `entities` allows only dcid arrays, so containment bindings fail.
    model_config = ConfigDict(extra="forbid")
    window: WindowScope | None = Field(
        default=None, description="the years to serve. Replaces the spec's window whole"
    )
    entities: dict[str, list[str]] | None = Field(
        default=None,
        description=(
            "role name to dcids. Replaces the spec's whole entity binding. A role this map "
            "omits is unbound, so a client narrowing one role repeats the spec's other roles, "
            "and {} unbinds every bound role. An open role the map binds is no longer open"
        ),
    )
    facets: dict[FacetAxis, FacetBinding] | None = Field(
        default=None, description="axis to binding. Replaces the spec's whole facet binding"
    )

    @model_validator(mode="after")
    def _entities_are_valid(self) -> Scope:
        if self.entities is None:
            return self
        for role, refs in self.entities.items():
            if not role or not all(ch.isalnum() or ch == "_" for ch in role):
                raise ValueError(f"invalid entity role {cut(role)!r}")
            if not refs:
                raise ValueError(f"entity role {cut(role)!r} has no values")
            for ref in refs:
                if not ref:
                    raise ValueError(f"entity role {cut(role)!r} has an empty value")
                for char in _SDMX_RESERVED_VALUE_CHARS:
                    if char in ref:
                        raise ValueError(
                            f"entity role {cut(role)!r} has a value containing {char!r}: {cut(ref)!r}"
                        )
        return self

    @model_validator(mode="after")
    def _request_form_only_on_unit(self) -> Scope:
        if self.facets is not None:
            for axis, binding in self.facets.items():
                if axis != "unit" and isinstance(binding, UnitRequestBindingBase):
                    raise ValueError(
                        f"facet axis {axis!r} accepts only the ref-binding form, not a "
                        "conversion request"
                    )
                if axis != "unit" and isinstance(binding, FacetNationalCurrencyBinding):
                    raise ValueError(
                        f"facet axis {axis!r} accepts only the ref-binding form, not a "
                        "national-currency binding"
                    )
        return self

    @model_validator(mode="after")
    def _null_ref_only_on_method_or_unit(self) -> Scope:
        if self.facets is not None:
            for axis, binding in self.facets.items():
                if (
                    isinstance(binding, FacetRefBinding)
                    and binding.ref is None
                    and axis not in NULL_REF_FACET_AXES
                ):
                    raise ValueError(
                        "a null ref is only valid on the measurementMethod and unit axes "
                        f"(got {axis!r})"
                    )
        return self


class GroupbyOptions(BaseModel):
    """A roll-up that keeps exactly the axes named in `by`, one row per distinct combination of their values.

    Every other summable axis the frame decodes is summed away, `stat_var` included. `by` names what
    a caller wants to see. Each entry names a code system, a role column, `stat_var`, or a column
    every frame carries; any other name refuses with `rollup_not_summable`. `sum` is the only
    operation.

    `levels` rolls a kept hierarchical axis up to one depth of its parent chain before the sum: each
    code becomes its ancestor at that depth, and depth 0 is the root codes. Each key must also appear
    in `by` and be one of the capabilities document's `groupby_level_axes`.

    `codes` sums, for each code system it names, only the rows whose code, after any `levels`
    roll-up, is one of the listed codes. Each key must appear in `by`, which must leave out
    `stat_var`, and must be a summable code system. A listed group's rows and total are those of the
    same group with no selection. The lists are held sorted with each code once, so two requests
    listing the same codes are one rendering. A list holds at most 1000 codes, each at most 128
    characters. A key the frame does not decode refuses
    when the frame is rendered.
    """

    # `options.groupby`: a safe roll-up that keeps exactly the axes named
    # in `by`, one row per distinct combination of their values. Every other
    # graph-declared summable axis a frame decoded is summed away, `stat_var`
    # included. `by` names what a caller wants to see, the opposite of
    # `groupby_sum`'s own "collapse this axis" reading. `sum` is the only op
    # this closed reshape list allows.
    #
    # Every `by` entry names a code system some deployment declaration marks
    # summable, a role/entity column (`materialise.roles.KNOWN_ROLE_NAMES`),
    # `stat_var`, or a column every frame carries regardless of shape; any
    # other name refuses `rollup_not_summable`
    # (`datasets_api.groupby.refuse_unknown_by_axes`). A declared axis this
    # frame's StatVars do not decode is left out of the collapse set
    # (`datasets_api.groupby.collapse_axes`).
    #
    # `levels` rolls a kept hierarchical axis up to one depth of its parent
    # chain before the sum: each code becomes its ancestor at that depth, and
    # depth 0 is the root codes. Each key must also appear in `by`, and must
    # be one of the capabilities document's `groupby_level_axes`
    # (`datasets_api.render.check_options_supported`).
    #
    # `codes` sums, for each code system it names, only the rows whose code,
    # after any `levels` roll-up, is one of the listed code dcids. Each kept
    # axis is a key of the sum, so a listed group's rows and total are those of
    # the same group with no selection. The checks before the folds read every
    # row (decode gaps, StatVar collision, provenance), and the folds'
    # preconditions read the selected groups alone, so a fault in a group the
    # selection leaves out refuses nothing.
    # Each key must appear in `by`, which must leave out `stat_var`, and must be a
    # summable code system (`datasets_api.render.check_options_supported`). The
    # lists are held sorted and each code once, so two requests listing the same
    # codes are one rendering. Absent, every row is summed and `codes` is left out
    # of the dump, so the options, record and frame name equal those of a groupby
    # that never states it. Each code must be a dcid of its code system's codes,
    # and with `levels` a code at or above that depth
    # (`datasets_api.render.check_options_supported`). A list holds at most
    # `MAX_GROUPBY_CODES_PER_AXIS` codes, each at most `MAX_GROUPBY_CODE_LENGTH`
    # characters, refused as the request is parsed. A key the frame does not
    # decode refuses when it is rendered (`datasets_api.render._decoded_selection`).

    model_config = ConfigDict(extra="forbid")
    by: list[Annotated[str, Field(min_length=1)]] = Field(
        min_length=1,
        description=(
            "the axes to keep, each named once: a code system, a role column, `stat_var`, or "
            "a column every frame carries. One row remains per distinct combination of their "
            "values, and every other summable axis is summed away"
        ),
        json_schema_extra={"uniqueItems": True},
    )
    op: Literal["sum"] = Field(description="the roll-up applied, always `sum`")
    levels: (
        dict[str, Annotated[int, Field(strict=True, ge=0, le=MAX_GROUPBY_LEVEL_DEPTH)]] | None
    ) = Field(
        default=None,
        min_length=1,
        description=(
            "code system -> depth: roll each kept code up to its ancestor at that depth "
            "(0 = root codes); a code shallower than the depth stays as itself, under its "
            "own label"
        ),
    )

    codes: (
        dict[
            Annotated[str, Field(min_length=1)],
            Annotated[
                list[
                    Annotated[
                        str, Field(pattern=GROUPBY_CODE_PATTERN, max_length=MAX_GROUPBY_CODE_LENGTH)
                    ]
                ],
                Field(min_length=1, max_length=MAX_GROUPBY_CODES_PER_AXIS),
            ],
        ]
        | None
    ) = Field(
        default=None,
        min_length=1,
        exclude_if=is_none,
        description=(
            "code system -> code dcids: keep only the rows whose code on that kept axis, "
            "after any levels roll-up, is listed, before the sum; by must leave out stat_var"
        ),
    )

    @field_validator("by")
    @classmethod
    def _by_is_unique(cls, value: list[str]) -> list[str]:
        seen: set[str] = set()
        duplicates = {name for name in value if name in seen or seen.add(name)}
        if duplicates:
            raise ValueError(f"duplicate groupby axis name(s): {named_capped(sorted(duplicates))}")
        return value

    @field_validator("levels")
    @classmethod
    def _levels_are_kept(
        cls, value: dict[str, int] | None, info: ValidationInfo
    ) -> dict[str, int] | None:
        by = info.data.get("by")
        if value is not None and by is not None:
            outside = sorted(set(value) - set(by))
            if outside:
                raise ValueError(
                    f"groupby.levels names axis(es) {named_capped(outside)} absent from by"
                )
        return value

    @field_validator("codes")
    @classmethod
    def _codes_are_kept_and_sorted(
        cls, value: dict[str, list[str]] | None, info: ValidationInfo
    ) -> dict[str, list[str]] | None:
        """Refuses a `codes` axis absent from `by`, or a `by` that keeps `stat_var`, where no
        sum runs to filter before, and holds each list sorted with each code once."""
        by = info.data.get("by")
        if value is None or by is None:
            return value
        outside = sorted(set(value) - set(by))
        if outside:
            raise ValueError(f"groupby.codes names axis(es) {named_capped(outside)} absent from by")
        if _STAT_VAR_AXIS in by:
            raise ValueError(f"groupby.codes requires a by that leaves out {_STAT_VAR_AXIS!r}")
        return {axis: sorted(set(codes)) for axis, codes in value.items()}


class PivotOptions(BaseModel):
    """`options.pivot`: long-to-wide, `index` and `columns` each naming
    exactly one column.
    """

    model_config = ConfigDict(extra="forbid")
    index: str = Field(min_length=1, description="the column whose values become the rows")
    columns: str = Field(
        min_length=1, description="the column whose values become the new column headings"
    )


PARTY_TOTALS = "party_totals"
"""The request name of the party-totals cut, where `false` leaves group totals out. A request may
name it beside `WITHOUT_PARTY_TOTALS`, its inverse, which every stored and served rendering
keeps (`render.artifact_rendering`), so both spellings key one rendering."""

WITHOUT_PARTY_TOTALS = "without_party_totals"

PARTY_TOTALS_DESCRIPTION = (
    "Whether group totals stay in the frame. This is the preferred name of the party-totals cut. "
    "Absent, totals stay, unless without_party_totals is true. "
    "false leaves out the rows whose party, on a flow party role the identity binds no entity "
    "on, the code index declares a group total. It equals without_party_totals: true. Both may "
    "be given when they agree. The cut is recorded and served as without_party_totals"
)
WITHOUT_PARTY_TOTALS_DESCRIPTION = (
    "Deprecated: use party_totals. true leaves group totals out, as party_totals: false does"
)

_BOOLEAN = TypeAdapter(bool)


def fold_party_totals(data: Any) -> Any:
    """`data` with a given `party_totals` folded into `without_party_totals`, its inverse, so a
    model that takes the cut holds one field whatever spelling the request used.

    `party_totals` stays in `data` when it or a given `without_party_totals` is not a boolean,
    or when the two disagree, so field validation refuses it at its own pointer
    (`refuse_unfolded_party_totals`)."""
    if not isinstance(data, Mapping) or PARTY_TOTALS not in data:
        return data
    try:
        kept = _BOOLEAN.validate_python(data[PARTY_TOTALS])
        if (
            WITHOUT_PARTY_TOTALS in data
            and _BOOLEAN.validate_python(data[WITHOUT_PARTY_TOTALS]) is kept
        ):
            return data
    except ValidationError:
        return data
    folded = {key: value for key, value in data.items() if key != PARTY_TOTALS}
    folded[WITHOUT_PARTY_TOTALS] = not kept
    return folded


def refuse_unfolded_party_totals(value: bool | None, info: ValidationInfo) -> None:
    """Refuses a `party_totals` that `fold_party_totals` left in place: a null one, or one that
    disagrees with `without_party_totals`. A `without_party_totals` that failed its own
    validation carries the refusal alone."""
    if value is None:
        raise ValueError("party_totals must be true or false")
    if WITHOUT_PARTY_TOTALS not in info.data:
        return None
    raise ValueError(
        f"party_totals: {str(value).lower()} contradicts without_party_totals: "
        f"{str(info.data[WITHOUT_PARTY_TOTALS]).lower()}; give one, or both agreeing"
    )


def _party_totals_schema(schema: dict[str, Any]) -> None:
    schema.clear()
    # No `default`, since a client that fills defaults would send `party_totals: true` beside a
    # caller's `without_party_totals: true`, which refuses as a contradiction.
    schema.update({"type": "boolean", "description": PARTY_TOTALS_DESCRIPTION})


def _without_party_totals_schema(schema: dict[str, Any]) -> None:
    # No `default`, since a client that fills defaults would send `without_party_totals: false`
    # beside a caller's `party_totals: false`, which refuses as a contradiction.
    schema.pop("default", None)


def without_party_totals_field() -> Any:
    """The deprecated `without_party_totals` field, false unless given. Its schema declares no
    default, for the reason `_party_totals_schema` gives."""
    return Field(
        default=False,
        description=WITHOUT_PARTY_TOTALS_DESCRIPTION,
        json_schema_extra=_without_party_totals_schema,
    )


def party_totals_field() -> Any:
    """The input-only `party_totals` field. It is read on input, folded into
    `without_party_totals` (`fold_party_totals`), held as `None` and left out of every dump, so
    a model's dump and every key hashed from it are those of the request that spelled the cut
    `without_party_totals`. Its schema is a boolean with no default, and absent keeps totals."""
    return Field(default=None, exclude=True, json_schema_extra=_party_totals_schema)


class MintOptions(BaseModel):
    """Options that shape the rendered file. They change the rendering and never the dataset's identity.

    `format`, `bundle`, `pivot`, `columns`, `groupby` and `without_party_totals` are the live
    options. A `groupby.by` entry that names no summable axis, or a roll-up that would double count,
    refuses with `rollup_not_summable`, naming the axis and the precondition. A `columns` entry
    naming an enrichment field the deployment has disabled refuses with `capability_unavailable`.
    A list that names only enrichment fields keeps every default column and adds those; a list that
    mixes a table column with an enrichment selects only what it names. Without a pivot, a list that
    names no decoded column keeps all of them, and the written order follows the long layout
    whatever order the list names.

    `layout: "frame"` writes a bare Parquet file in the frame layout instead of the long layout: the
    frame's columns as reshaped, with decoded axes as `stat_var_<code_system>`, `status` kept, and a
    converted unit as its request text. `columns` then selects over those columns, and the file also
    holds the `reporting_organisation` column when the frame has one. It refuses with
    `bundle: true`, a `pivot`, or a format other than Parquet.

    `enrichment: "default"` asks for the version's default enrichment columns. They join `columns`,
    or are `columns` when it names none, so the answer equals that of a request naming those columns.

    `without_party_totals: true` leaves out the rows whose party, on a flow party role the dataset
    binds no entity on, is a group total. It runs before any reshape, so a `groupby` sums the rows
    that remain. A cut that leaves rows out is a dataset version of its own; one that leaves nothing
    out serves the frame's own version. `party_totals: false` is the preferred spelling of the same
    cut. Giving both with different values refuses at `party_totals`.
    """

    # Rendering-only, never hashed into identity. `format`/`bundle`/`pivot`/
    # `columns`/`groupby`/`without_party_totals` are this deployment's live rendering surface. A
    # `groupby.by` entry names a code system some deployment declaration
    # marks summable, a role/entity column, `stat_var`, or a column every
    # frame carries regardless of shape; any other name refuses
    # `rollup_not_summable` (`datasets_api.groupby.refuse_unknown_by_axes`).
    # A declared axis this frame did not decode is simply absent from the
    # collapse-set computation, not an error (see
    # `datasets_api.groupby.collapse_axes`); an unsafe collapse refuses
    # `rollup_not_summable` too, naming the axis and precondition
    # (`materialise.reshape.groupby_sum`,
    # `datasets_api.groupby.refuse_stat_var_collision`,
    # `datasets_api.groupby.refuse_decode_gaps`). A `columns` entry naming a
    # recognised-but-disabled enrichment field refuses `capability_unavailable`.
    # `columns` selects the table and decoded columns it names. A list that names
    # only enrichment fields selects nothing: every default column stays,
    # decoded columns included, and the enrichments are added. A list that mixes
    # a table column with an enrichment selects. Without a pivot, a list that
    # names no decoded column keeps all of them, `status` is accepted and left
    # out, `<role>_label` is written by default (a list naming it keeps
    # `<role>`), and the written order follows the long layout
    # (`materialise.projection`) whatever order the list names.
    #
    # `layout: "frame"` writes a bare parquet file in the frame layout instead
    # of the long layout: the frame's grammar columns as reshaped, with
    # decoded axes as `stat_var_<code_system>`, `status` kept, and a converted
    # unit as its JCS request text. `columns` then selects over those columns,
    # as it does for pivot output, and the file also holds the frame's
    # `reporting_organisation` column when the frame has one, whatever `columns`
    # names. It refuses with `bundle: true`, a `pivot`, or a format other than
    # parquet.
    #
    # `enrichment: "default"` asks for the version's default enrichment columns
    # (`datasets_api.default_enrichment`), resolved once the version is built: they join `columns`,
    # or are `columns` when it names none, and the option is dropped before the rendering is keyed,
    # rendered or recorded, so the answer is that of a request naming the resolved columns.
    #
    # `without_party_totals: true` leaves out the rows whose party, on a flow party role the
    # served identity binds no entity on, the code index declares a group total
    # (`datasets_api.party_totals`). It runs on the frame before any reshape, so a `groupby`
    # sums the rows it kept, the totals it keeps in a cell of totals alone included. A cut that
    # leaves rows out mints a version of its own, as a `groupby` collapse does; one that leaves
    # nothing out serves the frame's own version. A request may
    # spell the cut `party_totals: false`, the preferred name, which validation folds into
    # `without_party_totals` (`fold_party_totals`), so the dump, the rendering and every key
    # hashed from them are the same for either spelling. Both given and disagreeing refuses at
    # `party_totals`.

    # Disabled enrichment names refuse only when the frame lacks a real column with that name.
    model_config = ConfigDict(extra="forbid")
    format: Literal["csv", "xlsx", "parquet"] = Field(
        default="csv", description="the file format of the rendering: `csv`, `xlsx` or `parquet`"
    )
    bundle: bool = Field(
        default=True,
        description=(
            "true packs the data file with its citation and metadata into one archive; false "
            "serves the bare data file"
        ),
    )
    groupby: GroupbyOptions | None = Field(
        default=None,
        description="a roll-up that sums away the axes it leaves out. Null keeps every row",
    )
    pivot: PivotOptions | None = Field(
        default=None, description="a long-to-wide reshape. Null leaves the data long"
    )
    columns: list[Annotated[str, Field(min_length=1)]] | None = Field(
        default=None,
        description=(
            "the columns to keep, each named once. Null keeps every default column. A list "
            "naming only enrichment columns keeps the defaults and adds those"
        ),
        json_schema_extra={"uniqueItems": True},
    )
    without_party_totals: bool = without_party_totals_field()
    # Input only: folded into `without_party_totals` and left out of every dump.
    party_totals: bool | None = party_totals_field()
    _fold_party_totals = model_validator(mode="before")(fold_party_totals)
    _refuse_unfolded_party_totals = field_validator(PARTY_TOTALS)(refuse_unfolded_party_totals)
    # Left out of every dump while unset, so only options that ask for it key on it.
    enrichment: Literal["default"] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description='"default" adds the version\'s default enrichment columns, chosen once it is '
        "built from the roles its frame holds: each of observationAbout, financingProvider and "
        "financingRecipient it holds takes its `<role>_type` column, and a flow party role adds "
        "party_kind, party_class and party_whole. They join `columns`, or are the columns when "
        "it names none, so the result is the request that names them",
    )

    @field_validator("columns")
    @classmethod
    def _columns_are_unique(cls, value: list[str] | None) -> list[str] | None:
        if value is not None:
            seen: set[str] = set()
            duplicates = {name for name in value if name in seen or seen.add(name)}
            if duplicates:
                raise ValueError(f"duplicate column name(s): {named_capped(sorted(duplicates))}")
        return value

    # Declared last, so the validator sees every other field.
    layout: Literal["frame"] | None = Field(
        default=None,
        description=(
            "`frame` serves a bare parquet file in the frame layout, which needs `bundle` false, "
            "`format` `parquet` and no `pivot`. Null serves the long layout"
        ),
    )

    @field_validator("layout")
    @classmethod
    def _frame_layout_is_bare_parquet(
        cls, value: Literal["frame"] | None, info: ValidationInfo
    ) -> Literal["frame"] | None:
        if value is None:
            return value
        if info.data.get("bundle") is not False:
            raise ValueError('layout "frame" needs bundle: false; a bundle has its own layout')
        if info.data.get("format") != "parquet":
            raise ValueError('layout "frame" needs format: "parquet"')
        if info.data.get("pivot") is not None:
            raise ValueError('layout "frame" cannot be pivoted; a pivot is not a frame')
        return value


class StatVarSetInput(BaseModel):
    """`kind: "statvar_set"` -- resolves one `dcid:`-prefixed StatVar to its
    registered shape and mints a fully pinned spec for it. `statvars` holds
    exactly one StatVar.
    """

    model_config = ConfigDict(extra="forbid")
    kind: Literal["statvar_set"] = Field(
        default="statvar_set", description="`statvar_set` mints from one statistical variable"
    )
    statvars: list[Annotated[str, Field(pattern=r"^dcid:")]] = Field(
        min_length=1,
        max_length=1,
        description="the one statistical variable, as a dcid prefixed `dcid:`",
    )
    scope: Scope | None = Field(
        default=None,
        description="the entities, facets and years to serve. Null leaves every one unbound",
    )


class SpecIdInput(BaseModel):
    """`kind: "spec_id"` -- an id already in the registry, with an optional
    canonical `definition` sidecar. `definition.spec_id`, when supplied,
    must equal the outer `spec_id`; the sidecar is required only when the
    registry does not already hold `spec_id`.
    """

    # The mint door handles this kind. A supplied identity must hash to `spec_id` on hits and
    # misses.
    model_config = ConfigDict(extra="forbid")
    kind: Literal["spec_id"] = Field(
        default="spec_id", description="`spec_id` mints a dataset the registry holds"
    )
    spec_id: str = Field(pattern=r"^spec_", description="the dataset id, as `search` returns it")
    definition: CanonicalDefinition | None = Field(
        default=None,
        description=(
            "the canonical definition for `spec_id`. Required when the registry does not hold "
            "the id yet, and its `spec_id` must equal the one above"
        ),
    )
    scope: Scope | None = Field(
        default=None,
        description="members that replace the stored dataset's values. Null keeps them all",
    )

    @model_validator(mode="after")
    def _sidecar_spec_id_matches_outer(self) -> SpecIdInput:
        if self.definition is not None and self.definition.spec_id != self.spec_id:
            raise ValueError(
                f"definition.spec_id {cut(self.definition.spec_id)!r} does not match "
                f"the outer spec_id {cut(self.spec_id)!r}"
            )
        return self


MintInput = Annotated[SpecIdInput | StatVarSetInput, Field(discriminator="kind")]


class DefinitionOptionsRequest(BaseModel):
    """Body of `POST /api/datasets/{id}/options`. It carries the canonical `definition` a search
    response gives for `id`, so the options route answers for an id no mint has registered.

    The route admits and registers the definition as a `spec_id` mint registers its sidecar.
    `definition.spec_id` must equal the path id, and the identity must hash to it.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = Field(default=1, description="the request schema version, `1`")
    _validate_schema_version = field_validator("schema_version", mode="before")(
        _require_schema_version_int
    )
    definition: CanonicalDefinition = Field(
        description="the canonical definition a search response gives for the path id"
    )


class DefinitionMembersRequest(BaseModel):
    """Body of `POST /api/datasets/{id}/members`. It may carry the canonical `definition` a
    search response gives for `id`, so the route answers before any mint registers it.

    A registered id needs no `definition`. A supplied one is admitted as a mint admits a
    `spec_id` sidecar: `definition.spec_id` must equal the path id, and the identity must hash
    to it. Nothing is written.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = Field(default=1, description="the request schema version, `1`")
    _validate_schema_version = field_validator("schema_version", mode="before")(
        _require_schema_version_int
    )
    definition: CanonicalDefinition | None = Field(
        default=None,
        description=(
            "the canonical definition a search response gives for the path id. Needed only "
            "when the registry does not hold the id"
        ),
    )


class MintRequest(BaseModel):
    """Body of `POST /api/datasets`: one `input` and the render `options`."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = Field(default=1, description="the request schema version, `1`")
    _validate_schema_version = field_validator("schema_version", mode="before")(
        _require_schema_version_int
    )
    input: MintInput = Field(
        description="what to mint: a registered dataset (`spec_id`) or one statistical variable"
    )
    options: MintOptions = Field(
        default_factory=MintOptions,
        description="how to render the dataset. Omitted members take their defaults",
    )
