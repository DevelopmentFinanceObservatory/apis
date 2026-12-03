"""Runtime response models assembled by `datasets_api.manifest` and serialised by mint doors.

`datasets_api.schema.Manifest` remains the published open-dict schema.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Annotated, Any, Literal, NotRequired, cast, get_args

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    PlainSerializer,
    SerializationInfo,
    SerializerFunctionWrapHandler,
    ValidationError,
    computed_field,
    model_serializer,
    model_validator,
    with_config,
)
from pydantic_core import PydanticCustomError
from typing_extensions import TypedDict  # `extra_items` (PEP 728) reaches `typing` in 3.15

from dfo_platform.roles import RoleAxis
from dfo_platform.wire import optional_in_schema
from materialise.roles import axis_for_role

logger = logging.getLogger(__name__)


def _is_none(value: object) -> bool:
    return value is None


class DimensionNoun(BaseModel):
    """What one member of a flow dimension is called, and several of them."""

    model_config = ConfigDict(extra="forbid")
    singular: str = Field(description="the name of one member, such as `provider`")
    plural: str = Field(description="the name of several members, such as `providers`")


class CoverageDimension(BaseModel):
    """One coverage dimension: its name, the flow axis it sits on and the noun for its members."""

    # `axis` is `axis_for_role(label)`: the flow axis of a dimension labelled by a declared role,
    # and None for `years` and unmapped roles. Validation derives it, so a stored body written
    # without it carries it once loaded. `noun` is set at the mint from the version's flow family
    # (`dfo_platform.roles.role_wording`), which the label and axis do not fix, so a body stored
    # without it carries none (`year_coverage_counted`): a None noun is left out of every dump.

    model_config = ConfigDict(extra="forbid")
    label: str = Field(
        description="the dimension's name, a role such as `financingRecipient`, or `years`"
    )
    count: int = Field(description="how many distinct members the dimension holds")
    axis: RoleAxis | None = Field(
        default=None,
        description="the flow axis the dimension's role sits on. Null for `years` and for a role on no flow axis",
    )
    noun: DimensionNoun | None = Field(
        default=None,
        exclude_if=_is_none,
        description=(
            "what the members this dimension counts are called, by the frame's flow family: "
            "provider and recipient for aid, creditor and debtor for debt. Absent for a "
            "dimension on no flow axis, such as `years`, and on a version stored without it"
        ),
    )

    @model_validator(mode="after")
    def _derive_axis(self) -> CoverageDimension:
        self.axis = axis_for_role(self.label)
        return self


def year_coverage_counted(coverage: Mapping[str, object]) -> bool:
    """Whether the mint that stored `coverage` counted its year members
    (`datasets_api.manifest.year_coverage`), stating them or finding none to state.

    That mint names the members of every dimension on a flow axis (`CoverageDimension.noun`)
    in the same assembly, so a flow dimension with no noun marks a coverage stored before
    versions held either. A coverage with no flow dimension has no year members to count and
    reads as counted.
    """
    dimensions = coverage.get("dimensions")
    return all(
        not isinstance(dimension, Mapping)
        or dimension.get("noun") is not None
        or not isinstance(label := dimension.get("label"), str)
        or axis_for_role(label) is None
        for dimension in (dimensions if isinstance(dimensions, list) else ())
    )


class YearCoverage(BaseModel):
    """What the coverage index counts in one calendar year over the series a frame's
    requests read: the series holding an observation in it and, under `role_counts`, the
    distinct members of each role those series carry. A role is keyed by the `label` of its
    entry in the frame's `coverage.dimensions`."""

    model_config = ConfigDict(extra="forbid")
    year: int = Field(description="the calendar year, such as 2023")
    series: int = Field(description="how many series hold an observation in the year")
    role_counts: dict[str, int] = Field(
        description="role label to the number of distinct members of that role these series carry"
    )


class MissingYearCoverage(BaseModel):
    """The series a `latest` frame's requests read that its rows leave out of the year it serves."""

    # Counts how many, and the oldest and newest of their own latest years before that year, as
    # the coverage index dates them (`series_coverage.index.missing_year`). A series with a gap
    # at that year counts at its newest year before it, and one whose only values are after it
    # is left out.

    model_config = ConfigDict(extra="forbid", title="DatasetsMissingYear")
    series: int = Field(
        description="how many series the frame's rows leave out of the year it serves"
    )
    start_year: int = Field(
        description="the oldest of the left-out series' latest years before the served year"
    )
    end_year: int = Field(
        description="the newest of the left-out series' latest years before the served year"
    )


class ReportedShare(BaseModel):
    """How much of a partial period its source has reported so far, against `against`, the
    calendar year before it. `value`: the summed value at the partial period over the summed
    value at `against`, for a currency measure with no denominator, whose values add. It is
    0 or more, and above 1 when the partial period already exceeds `against`. `series`: the
    series holding the partial period over the series holding `against`, for any other
    measure. `share` is a fraction, 0.001 for 0.1%."""

    model_config = ConfigDict(extra="forbid", title="DatasetsReportedShare")
    basis: Literal["value", "series"] = Field(
        description="what the share compares: `value` for summed values, `series` for counts of series"
    )
    share: float = Field(
        description="the reported part as a fraction of the year before, 0.001 for 0.1%. It exceeds 1 when the partial period already passes that year"
    )
    against: int = Field(description="the calendar year the share is measured against")


class IncompleteAfter(BaseModel):
    """How complete a group of a frame's rows is: the rows whose `provenance` cell is
    `provenance` (`None` for rows with none) and whose `stat_var` cell is one of `stat_vars`.

    `partial`: the rows at or after `partial_period` hold only part of their source's data,
    as the pipeline marks it on `source`'s Provenance node (`partialObservationDate`, at its
    own grain); `source` is the provenance cell itself, or for a composite the component
    serving those variables. `unknown`: no catalogue documented `source` (`None` when the rows
    name no provenance) or the frame grammar could not read the mark, so nothing says.
    `projected`: the rows include rows under a method `source` uses only for years after its
    last actual year (`materialise.member_folds.projection_methods`), served because the
    request's window opted in to them; `partial_period` holds the first period they start.
    `unmarked`: the pipeline marks no partial period the rows reach, listed only in a computed
    version's record, which names every cell of its rows. `partial_period` is set
    only on a `partial` or `projected` entry. `reported_share` is set only on a `partial`
    entry, when the read held the year before its partial period, and left out of a dumped
    entry otherwise."""

    model_config = ConfigDict(extra="forbid")
    provenance: str | None
    stat_vars: list[str]
    source: str | None
    status: Literal["partial", "projected", "unknown", "unmarked"]
    partial_period: str | None = None
    reported_share: ReportedShare | None = Field(default=None, exclude_if=lambda v: v is None)


class HeldBack(BaseModel):
    """One run of years a read holds back unless its window opts in to them
    (`requested_window.include`): a source's partly reported period, or the projected years
    after its newest actual year. `served` is true when the window opted in and the frame
    holds these years. `reported_share` is set on a partial run alone, when known."""

    model_config = ConfigDict(extra="forbid", title="DatasetsHeldBack")
    kind: Literal["partial", "projected"] = Field(
        description="`partial` for a source's partly reported years, `projected` for years after its newest actual year"
    )
    served: bool = Field(
        description="true when the request's window opted in to these years and the frame holds them"
    )
    source: str = Field(description="the provenance ref of the source that holds the run")
    source_name: str | None = Field(
        description="the source's display name. Absent when the source has none",
        default=None,
        exclude_if=_is_none,
    )
    start_year: int = Field(description="the first year of the run")
    end_year: int = Field(description="the last year of the run")
    reported_share: ReportedShare | None = Field(
        description="how much of a partial run its source has reported. Absent on a projected run and when unknown",
        default=None,
        exclude_if=_is_none,
    )


class CoverageModel(BaseModel):
    """A frame's row and dimension counts and its applied window.

    `recent_years`, `elected_year` and `fullest_year` set the frame's one year beside the
    years around it. They are counted once, when the version is minted, and stored with it,
    all three or none, so every read of the version states the same ones."""

    # `datasets_api.manifest.year_coverage` counts them. A None member is left out of every dump.

    model_config = ConfigDict(extra="forbid")
    rows: int = Field(description="how many rows the frame holds")
    dimensions: list[CoverageDimension] = Field(
        description="one entry for each dimension of the frame, with the number of distinct members it holds"
    )
    window: dict[str, object] | None = Field(
        default=None,
        description="the window the frame applies, as the request stated it. Null when the request named none",
    )
    recent_years: list[YearCoverage] | None = Field(
        default=None,
        exclude_if=_is_none,
        description=(
            "three calendar years, newest first, each with the counts the coverage index "
            "held of the series the frame's run read when the version was minted. They end "
            "at the newest year a counted series held up to the year the index was built "
            "in, so a year after the frame's can hold data the frame leaves out. Stated "
            "for a latest window and for a named year at or after the year a latest window "
            "serves, and absent for an earlier named year"
        ),
    )
    elected_year: int | None = Field(
        default=None,
        exclude_if=_is_none,
        description=(
            "the year a latest window served when the version was minted. It is the "
            "frame's year under a latest window. A frame of a named year after it holds a "
            "year a latest window passes over"
        ),
    )
    fullest_year: YearCoverage | None = Field(
        default=None,
        exclude_if=_is_none,
        description=(
            "the year holding the most series of the ten calendar years ending at the "
            "newest of `recent_years`, stated when it is earlier than those three and the "
            "frame's year holds under the share of its series a latest window's year must hold"
        ),
    )
    missing_year: MissingYearCoverage | None = Field(
        default=None,
        exclude_if=_is_none,
        description=(
            "for a latest window, the series the frame's run read that its rows leave out of "
            "its year, and the span of their own latest years before it, counted when the "
            "version was minted. A series with values only after the year is not counted. "
            "Absent when every series holds the year, for a named year, and on a version "
            "minted before versions stated it"
        ),
    )
    held_back: list[HeldBack] | None = Field(
        default=None,
        exclude_if=_is_none,
        description=(
            "every run of partly reported or projected years the frame's sources hold, "
            "whatever the frame's window. Each states whether the frame holds them "
            "(`served`, when the window's `include` names their kind and the window holds a "
            "year of them) or leaves them out. Absent when the sources hold none, and on a "
            "version minted before versions stated them"
        ),
    )


class CitedSourceNode(BaseModel):
    """The Data Commons source node behind a cited provenance.

    On the UN System Data Commons it is the agency provenance itself."""

    model_config = ConfigDict(extra="forbid")
    ref: str = Field(description="the source node's `dcid:` ref")
    label: str = Field(description="the source's display name")


class CitedDataCommons(BaseModel):
    """The Data Commons that serves a cited provenance."""

    model_config = ConfigDict(extra="forbid")
    id: Literal["dfo", "base", "un_system"] = Field(
        description="the Data Commons that serves the provenance: `dfo`, `base` or `un_system`"
    )
    label: str = Field(description="the Data Commons' display name")


class TransformationStepModel(BaseModel):
    """One step the DFO pipeline applied to a source's data, in pipeline order."""

    model_config = ConfigDict(extra="forbid")
    transformation: str = Field(description="the step title, plain text")
    description: str = Field(description="what the step does, as CommonMark")


class ChangeModel(BaseModel):
    """One change in a release of a source's DFO pipeline."""

    model_config = ConfigDict(extra="forbid")
    kind: str = Field(
        description="the Keep a Changelog group, lowercase: added, changed, deprecated, "
        "removed, fixed or security"
    )
    note: str = Field(description="the change, as CommonMark")


class ReleaseModel(BaseModel):
    """One release of a source's DFO pipeline."""

    model_config = ConfigDict(extra="forbid")
    date: str = Field(description="the release date, YYYY-MM-DD")
    title: str = Field(description="the release title, plain text")
    changes: list[ChangeModel] = Field(
        default_factory=list, description="the changes in the release, grouped by `kind`"
    )


class CitedDocumentation(BaseModel):
    """A cited source's documentation at first mint, as `GET /api/graph/documentation/{ref}`
    serves it. Each member is null or empty where the graph documents nothing."""

    # Read by `materialise.provenance_doc.read_provenance_doc`.

    model_config = ConfigDict(extra="forbid")
    publisher: str | None = Field(default=None, description="the publishing organisation")
    description: str | None = Field(default=None, description="what the source holds")
    source_data_url: str | None = Field(
        default=None, description="where the raw data downloads from"
    )
    attribution: str | None = Field(
        default=None, description="the citation text the publisher asks for, verbatim"
    )
    update_cadence: str | None = Field(
        default=None,
        description="how often the source updates, as display text such as 'Quarterly'; "
        "an unrecognised ISO 8601 duration passes through as stored",
    )
    last_update: str | None = Field(
        default=None, description="the date of the DFO's last refresh of the source"
    )
    years_covered: str | None = Field(default=None, description="YYYY or YYYY-YYYY")
    granularity: str | None = Field(
        default=None, description="such as 'Annual, by provider and recipient'"
    )
    currencies: list[str] = Field(
        default_factory=list, description="sorted ISO 4217 codes of the source's currencies"
    )
    transformation_log: list[TransformationStepModel] = Field(
        default_factory=list,
        description="the steps the DFO pipeline applies to the source, in pipeline order",
    )
    version_history: list[ReleaseModel] = Field(
        default_factory=list, description="the DFO pipeline's releases, newest first"
    )


LICENCE_SPELLINGS = {
    "licence": "license",
    "licence_type": "license_type",
    "licence_url": "license_url",
}
"""Each `CitationSource` licence member a served body carries, mapped to the field of the
older spelling that holds its value. A stored citation holds the older spelling alone."""


class CitationSource(BaseModel):
    """One cited source.

    `label`, `url`, `source`, `data_commons`, the licence fields and `documentation` come from
    the origin catalogue where it lists `ref`, and from the graph otherwise. `licence` is the
    licence's label, `licence_type` its type id and `licence_url` its terms page; each is null
    where neither the catalogue nor the graph declares one, as is `url`. The `license*` fields
    hold the same values under the deprecated spelling. `source` and `data_commons` are null
    for a ref the catalogue does not list. `documentation` is the source's documentation at
    first mint, null when nothing documents the source or its graph read failed.
    """

    # Named through `materialise.provenance_doc.read_source_citations`. `licence_type` reads the
    # `licenseType` dcid. The `licence*` members read the `license*` fields, the deprecated
    # spelling a served body carries beside them and a stored citation holds alone
    # (`CitationModel.stored_json`). A mint leaves a stored citation as it is. A bundle render
    # fills every field but `ref`, `label` and `processing_level` that is None from a live read
    # for that render only (`datasets_api.manifest.healed_citation`), and every set field wins.

    model_config = ConfigDict(
        extra="forbid", json_schema_extra=optional_in_schema(*LICENCE_SPELLINGS)
    )
    ref: str = Field(description="the provenance's `dcid:` ref")
    label: str = Field(description="the source's display name")
    processing_level: str | None = Field(
        default=None,
        description="how far the DFO processed the source's data. Null when none is declared",
    )
    license: str | None = Field(
        default=None,
        description="deprecated: the same value as `licence`, kept for clients that read it",
        json_schema_extra={"deprecated": True},
    )
    license_type: str | None = Field(
        default=None,
        description="deprecated: the same value as `licence_type`, kept for clients that read it",
        json_schema_extra={"deprecated": True},
    )
    license_url: str | None = Field(
        default=None,
        description="deprecated: the same value as `licence_url`, kept for clients that read it",
        json_schema_extra={"deprecated": True},
    )
    url: str | None = Field(
        default=None,
        description="the source's web page. Null when neither the catalogue nor the graph declares one",
    )
    source: CitedSourceNode | None = Field(
        default=None,
        description="the Data Commons source node behind the provenance. Null for a ref the origin catalogue does not list",
    )
    data_commons: CitedDataCommons | None = Field(
        default=None,
        description="the Data Commons that serves the provenance. Null for a ref the origin catalogue does not list",
    )
    documentation: CitedDocumentation | None = Field(
        default=None,
        description="the source's documentation when the version was first minted. Null when nothing documents the source or reading it failed",
    )

    @model_validator(mode="before")
    @classmethod
    def _older_spelling(cls, data: Any) -> Any:
        """A served body's `licence*` members as the `license*` fields that hold them, so a
        served citation validates. A body carrying both spellings of a member must give them
        the same value, null included. Differing values refuse `licence_spellings_differ`,
        naming the `licence*` member."""
        if not isinstance(data, Mapping) or not LICENCE_SPELLINGS.keys() & data.keys():
            return data
        held = dict(data)
        for served, field in LICENCE_SPELLINGS.items():
            if served not in held:
                continue
            value = held.pop(served)
            if field in held and held[field] != value:
                raise PydanticCustomError(
                    "licence_spellings_differ",
                    "`{member}` and `{older}` hold different values",
                    {"member": served, "older": field},
                )
            held[field] = value
        return held

    @computed_field(description="the licence's label")
    @property
    def licence(self) -> str | None:
        return self.license

    @computed_field(description="the licence's `licenseType` dcid")
    @property
    def licence_type(self) -> str | None:
        return self.license_type

    @computed_field(description="the licence's terms page")
    @property
    def licence_url(self) -> str | None:
        return self.license_url


class CitationModel(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(description="the citation to print beside the data, in plain text")
    sources: list[CitationSource] = Field(
        description="one entry for each cited provenance and processing level"
    )

    def stored_json(self) -> dict[str, Any]:
        """The citation as a version stores it: its JSON without the `licence*` members a
        served body adds (`LICENCE_SPELLINGS`)."""
        return self.model_dump(
            mode="json", exclude={"sources": {"__all__": set(LICENCE_SPELLINGS)}}
        )

    def sources_by_ref(self) -> dict[str, CitationSource]:
        """`sources` keyed by `ref`. There is one entry per `(ref,
        processing_level)` pair, and no member but `processing_level`
        varies by processing level, so the first entry for a ref stands for
        all of them.
        """
        by_ref: dict[str, CitationSource] = {}
        for source in self.sources:
            by_ref.setdefault(source.ref, source)
        return by_ref


class CountedRefsModel(BaseModel):
    """The things of one kind a warning counts: how many, and the `dcid:` refs of the first
    five of them, or ten for a conversion's left-out entities. A message states the count and
    may name none, so a reader labels the refs."""

    # `materialise.codes.CountedRefs`. A group's members come in request order and entities
    # sorted; for `withheld_by_registry`, `unserved_entities` come in the order the request names
    # them and `withheld_provenances` in the order they first occur across those places; for
    # `un_system_unavailable`, `unserved_entities` come in the order the UN reads recorded them.

    model_config = ConfigDict(extra="forbid")
    count: int = Field(description="how many there are")
    refs: list[str] = Field(
        description=(
            "the `dcid:` refs of the first five of them, ten for omitted_entities, in the order "
            "the field's warning states"
        )
    )


class EntityYearsModel(BaseModel):
    """One entity a conversion left rows out of, and the years of those rows."""

    # `materialise.codes.EntityYears`.

    model_config = ConfigDict(extra="forbid")
    ref: str = Field(description="the entity's `dcid:` ref")
    years: list[str] = Field(
        description="the years left out, as runs of consecutive years, `1990-2001` or `2004`"
    )


class CountedEntityYearsModel(BaseModel):
    """The entities a conversion left rows out of, each with its years: how many, and the
    first ten, sorted. The message states the count and names none, so a reader labels the refs."""

    # `materialise.codes.CountedEntityYears`.

    model_config = ConfigDict(extra="forbid")
    count: int = Field(description="how many entities there are")
    entities: list[EntityYearsModel] = Field(description="the first ten of them, sorted")


class YearRangeModel(BaseModel):
    """A run of years, both bounds included."""

    # `materialise.codes.YearRange`.

    model_config = ConfigDict(extra="forbid")
    start: int | None = Field(
        default=None,
        exclude_if=_is_none,
        description="the first year; absent when the request left it open",
    )
    end: int | None = Field(
        default=None,
        exclude_if=_is_none,
        description="the last year; absent when the request left it open",
    )


class WarningModel(BaseModel):
    """One manifest warning: a code, a severity and a message, plus the structured fields its code sets.

    Only `stat_vars_summed` sets its three structured fields, a group's `coverage_below_scope`
    its four member fields, `coverage_below_scope` `unserved_entities`, `requested_years` and
    `served_years`, `currency_unmapped_omitted` `omitted_entities`, `deflator_missing_omitted`
    `omitted_entity_years`, and `withheld_by_registry` `unserved_entities`, `withheld_members`
    and `withheld_provenances`, and `un_system_unavailable` `unserved_entities`, and
    `reporters_summed` and `reporters_combined` `reporting_organisation_count`. A stored warning
    can lack a field its code carries. Other codes' warnings carry only `code`, `severity` and
    `message`.
    """

    # A None field is left out of every dump, so other codes' warnings, on the wire and in stored
    # version bodies, stay exactly `{code, severity, message}`.

    model_config = ConfigDict(extra="forbid")
    code: str = Field(
        description="a machine-readable code for the warning, such as `coverage_below_scope`"
    )
    severity: str = Field(description="how serious the warning is, as a lowercase word")
    message: str = Field(description="the warning in a sentence for a reader")
    contributing_member_count: int | None = Field(
        default=None,
        exclude_if=_is_none,
        description=(
            "stat_vars_summed only: how many StatVars with rows were summed into the "
            "collapsed frame's one series"
        ),
    )
    stat_var_ref: str | None = Field(
        default=None,
        exclude_if=_is_none,
        description=(
            "stat_vars_summed only: the family ref, `dcid:<spec_id>`, that the collapsed "
            "frame's `stat_var` column carries"
        ),
    )
    stat_var_label: str | None = Field(
        default=None,
        exclude_if=_is_none,
        description=(
            "stat_vars_summed only: the family's label, the string a chart shows for "
            "`stat_var_ref`, made of the measure partition's label and then its bound slots' labels. "
            "Absent when neither has a label"
        ),
    )
    member_count: int | None = Field(
        default=None,
        exclude_if=_is_none,
        description=(
            "coverage_below_scope only, when it names a group member: how many series the "
            "group requested"
        ),
    )
    reporting_organisation_count: int | None = Field(
        default=None,
        ge=2,
        exclude_if=_is_none,
        description=(
            "reporters_summed and reporters_combined only: how many reporting organisations "
            "with overlapping accounts the warning concerns. On reporters_combined, those whose "
            "figures the frame sets side by side. On a mint's reporters_summed, those named by "
            "the totals that add two or more of them; on an Analysis answer's, the most one "
            "value of the final step adds together, absent when that step adds none and the "
            "warning comes from an earlier step or a root's own sum. Absent on a warning stored "
            "before the count was recorded"
        ),
    )
    off_cadence_members: CountedRefsModel | None = Field(
        default=None,
        exclude_if=_is_none,
        description=(
            "coverage_below_scope only: the group members holding observations in the "
            "requested years at another frequency than the group serves, which the figures "
            "leave out; absent when there are none"
        ),
    )
    out_of_window_members: CountedRefsModel | None = Field(
        default=None,
        exclude_if=_is_none,
        description=(
            "coverage_below_scope only: the group members holding no observation in the "
            "requested years; absent when there are none, and when the served provenance reads "
            "an absent member as zero"
        ),
    )
    unserved_members: CountedRefsModel | None = Field(
        default=None,
        exclude_if=_is_none,
        description=(
            "coverage_below_scope only: the group members holding no observation under the "
            "source, unit and method the group serves, which the figures leave out; absent "
            "when there are none"
        ),
    )
    unserved_entities: CountedRefsModel | None = Field(
        default=None,
        exclude_if=_is_none,
        description=(
            "coverage_below_scope: the entities the request binds that served no observation, "
            "sorted; withheld_by_registry: the places among them at which the registry "
            "withholds data, in the order the request names them; un_system_unavailable: the "
            "places the UN System Data Commons could not serve, in the order its reads "
            "recorded them; absent when there are none"
        ),
    )
    requested_years: YearRangeModel | None = Field(
        default=None,
        exclude_if=_is_none,
        description=(
            "coverage_below_scope only: the year range the request asked for, when the data "
            "covers fewer of its years; absent otherwise"
        ),
    )
    served_years: YearRangeModel | None = Field(
        default=None,
        exclude_if=_is_none,
        description=(
            "coverage_below_scope only: the years the data covers, both bounds set, beside "
            "requested_years; absent otherwise"
        ),
    )
    withheld_members: CountedRefsModel | None = Field(
        default=None,
        exclude_if=_is_none,
        description=(
            "withheld_by_registry only: the series the finding read, that of the first request "
            "that left a subject entity without rows, so one; absent when there are none or the "
            "stored warning does not carry them"
        ),
    )
    withheld_provenances: CountedRefsModel | None = Field(
        default=None,
        exclude_if=_is_none,
        description=(
            "withheld_by_registry only: the provenances the registry withholds that hold data for "
            "that series at those places, in the order they first occur across the places; "
            "absent when there are none or the stored warning does not carry them"
        ),
    )
    omitted_entities: CountedRefsModel | None = Field(
        default=None,
        exclude_if=_is_none,
        description=(
            "currency_unmapped_omitted only: the entities whose rows the conversion left "
            "out, sorted"
        ),
    )
    omitted_entity_years: CountedEntityYearsModel | None = Field(
        default=None,
        exclude_if=_is_none,
        description=(
            "deflator_missing_omitted only: the entities whose rows the conversion left out "
            "for a missing deflator, sorted, each with the years of those rows"
        ),
    )


class DiagnosticModel(BaseModel):
    """One manifest diagnostic: a fact about how this response was produced that a developer
    reads and a dataset's description leaves out, since it states nothing about the data.
    `processing_level_undeclared` and `origin_catalogue_stale` are the codes it carries."""

    model_config = ConfigDict(extra="forbid")
    code: str = Field(
        description="a machine-readable code for the diagnostic, such as `origin_catalogue_stale`"
    )
    severity: str = Field(description="how serious the diagnostic is, as a lowercase word")
    message: str = Field(description="the diagnostic in a sentence for a developer")


# The move facts models. A null states a fact, so every member is sent and the published
# schema requires each one: a member that admits null defaults to None, as the datasets
# response rule asks of a field that admits None, and the serialization schema still lists it
# as required.
_MOVE_FACTS_CONFIG = ConfigDict(extra="forbid", json_schema_serialization_defaults_required=True)


class PeriodFactsModel(BaseModel):
    """`dfo_analysis_engine.engine.move_facts.PeriodFacts` on the wire."""

    model_config = _MOVE_FACTS_CONFIG | ConfigDict(title="DatasetsPeriodFacts")
    count: int = Field(description="the distinct periods the frame holds")
    first: str | None = Field(
        default=None, description="the earliest period, null for a frame of no rows"
    )
    last: str | None = Field(
        default=None, description="the latest period, null for a frame of no rows"
    )
    complete_through: str | None = Field(
        default=None,
        description="the last period before the first one the frame serves partly reported or "
        "projected (`coverage.held_back` runs with `served` true), `last` when it serves none, "
        "and null when its first period is partial, it holds no rows, or its version states "
        "no partial periods (one minted before versions stated them)",
    )


class RoleMoveFactsModel(BaseModel):
    """`dfo_analysis_engine.engine.move_facts.RoleMoveFacts` on the wire."""

    model_config = _MOVE_FACTS_CONFIG | ConfigDict(title="DatasetsRoleMoveFacts")
    column: str = Field(description="the entity role column")
    count: int = Field(description="the distinct values the column holds")
    sum_over: str | None = Field(
        default=None,
        description="the refusal code of the analysis `aggregate` with `group_by` "
        "[column, time_period] and `aggregation` sum over this frame, null when the call "
        "passes every check made before a value is computed",
    )


class StatedCallModel(BaseModel):
    """`dfo_analysis_engine.engine.move_facts.StatedCall` on the wire."""

    model_config = _MOVE_FACTS_CONFIG | ConfigDict(title="DatasetsStatedCall")
    verb: Literal["rank", "growth"] = Field(description="the analysis verb")
    arguments: dict[str, str | list[str]] = Field(
        description="every argument of the call but `verb` and its frame slot, as the analysis "
        "route's step nodes take them; the call sends exactly these"
    )
    code: str | None = Field(
        default=None,
        description="the refusal code the analysis route gives this exact call over this "
        "frame, null when it runs: for a `rank`, every check made before a value is computed "
        "and the coverage floor; for a `growth`, the verb's own run",
    )


class SummedReadModel(BaseModel):
    """`dfo_analysis_engine.engine.move_facts.SummedRead` on the wire."""

    model_config = _MOVE_FACTS_CONFIG | ConfigDict(title="DatasetsSummedRead")
    refusal: str | None = Field(
        default=None,
        description="the `rollup_not_summable` precondition the summed read of this "
        'definition (`groupby` {"by": ["time_period"], "op": "sum"}), which an analysis root '
        "of several StatVars reads, refuses with, before it sums a row "
        "(`provenance_disagreement`, `index_gap`, `stat_var_ambiguous` or `no_summable_axis`) "
        "or as it sums (such as `facet_homogeneity` or `missing_members`); null when it sums, "
        "and the other facts then describe the summed frame",
    )
    stat_vars: int = Field(description="the StatVars the summed read adds")


class MoveFactsModel(BaseModel):
    """`dfo_analysis_engine.engine.move_facts.MoveFacts` on the wire, field by field, over
    the frame an analysis root reads of a frame-layout file (`datasets_api.move_facts`): the
    file's frame, or its summed read when the root reads it summed. A test holds the two
    field sets equal."""

    model_config = _MOVE_FACTS_CONFIG | ConfigDict(title="DatasetsMoveFacts")
    version: Literal[2] = Field(
        description="the shape of these facts (`MOVE_FACTS_VERSION`); version 2 states "
        "`calls` in place of each role's `rank` code"
    )
    rows: int = Field(description="the rows of the frame described")
    periods: PeriodFactsModel
    units: int = Field(description="the distinct declared units")
    stat_vars: int = Field(
        description="the distinct StatVars of the frame described, one for a summed read"
    )
    facets_uniform: bool = Field(
        description="whether each facet axis holds at most one declared value"
    )
    additive_across_entities: bool | None = Field(
        default=None,
        description="whether the measure's values add across entities; null where no source says",
    )
    dimensionless: bool | None = Field(
        default=None, description="whether the measure is dimensionless; null where no source says"
    )
    ordinal: bool = Field(description="whether the values are ranks")
    composed_unit: bool = Field(description="whether a declared unit is a composed unit")
    summed_read: SummedReadModel | None = Field(
        default=None,
        description="whether the file's StatVars read summed; null for a file of one StatVar "
        "and for a file an analysis root reads unsummed, as one rendered with a `groupby` is",
    )
    sum_all: str | None = Field(
        default=None,
        description="the refusal code of the analysis `aggregate` with `group_by` "
        "[time_period] and `aggregation` sum over this frame, null when the call passes every "
        "check made before a value is computed (the StatVar, column, place-level, party-kind, "
        "unit, facet and composed-unit checks, a rank's window and the coverage floor); a "
        "non-finite total is not checked",
    )
    roles: list[RoleMoveFactsModel] = Field(description="each entity role, in column order")
    calls: list[StatedCallModel] = Field(
        description="the windowed calls checked over this frame, each ending at "
        "`periods.complete_through`, none when that is null or no calendar year: a `rank` "
        "per role, `rank_by` [role] over that year, with `aggregation` sum only when "
        "`additive_across_entities` is true, then at most one "
        "`growth` from `periods.first` to it over every role of more than one value, its "
        "`change` the first the verb computes (`relative` first only when `dimensionless` is "
        "false), or the first tried, with its code, when neither computes. A call whose "
        "`code` is null runs as stated"
    )
    checked: bool = Field(
        default=True,
        exclude_if=lambda checked: checked,
        description="false when no check ran over the frame's rows, for a frame past "
        "`MOVE_FACTS_MAX_CELLS` cells: `calls` is empty, and `sum_all` and each role's "
        "`sum_over` are null without a check. Every other fact reads the frame's columns. "
        "Absent when true",
    )


# A `MoveFactsModel` serialises with its nulls, which state facts, though the doors dump
# responses with `exclude_none=True`.
MoveFactsWire = Annotated[
    MoveFactsModel,
    PlainSerializer(lambda facts: facts.model_dump(mode="json"), return_type=dict),
]


def _states_move_facts(rendering: Mapping[str, object]) -> bool:
    """Whether a file of `rendering` is one whose link states move facts, a bare frame-layout
    Parquet file, as `render.states_move_facts` reads a rendering's options."""
    return (
        rendering.get("layout") == "frame"
        and rendering.get("format") == "parquet"
        and rendering.get("bundle") is False
    )


def shared_move_facts(
    files: Iterable[tuple[Mapping[str, object], MoveFactsModel | None]],
) -> MoveFactsModel | None:
    """The move facts a version's listed files share, given each file's rendering and the
    facts its link states: those every bare frame-layout Parquet file states, `None` when none
    is listed, one states none or two differ, which `Manifest.move_facts` states."""
    stated = [facts for rendering, facts in files if _states_move_facts(rendering)]
    if not stated or any(facts is None or facts != stated[0] for facts in stated):
        return None
    return stated[0]


FILE_FACTS_CONTEXT = "file_move_facts"
"""The serialization context key under which each artifact entry states its own
`move_facts` (`ArtifactEntryModel`). The snapshot door dumps with it set."""


class ArtifactEntryModel(BaseModel):
    model_config = ConfigDict(extra="forbid")
    artifact_digest: str = Field(
        description="the digest that names the artifact's bytes, and the last segment of its download link"
    )
    rendering: dict[str, object] = Field(
        description="the rendering that produced the bytes: the request options of a "
        'requested file, {"statistics": "series"} for the series statistics, or '
        '{"format": "frame"} for the version\'s canonical frame, a Parquet file of the frame '
        "as minted"
    )
    bytes: int = Field(description="the artifact's size in bytes")
    media_type: str = Field(description="the artifact's MIME type, such as `text/csv`")
    created_at: str = Field(description="when the artifact was stored, as an ISO 8601 timestamp")
    tier: str = Field(description="the storage tier that holds the artifact: `working` or `pinned`")
    url: str = Field(
        description="the artifact's stable download link, "
        "`/api/datasets/{id}/{content_version}/files/{artifact_digest}`, relative to the API "
        "host. It never expires: each request checks the version and answers 302 to a signed "
        "URL valid for five minutes, or refuses snapshot_revoked once the version is taken down"
    )
    enrichment_stamp: str | None = Field(
        default=None,
        exclude_if=_is_none,
        description=(
            "the digest of the code index's party kinds, classes and whole-total markers this "
            "file's party cells ({role}_kind, or {role}_party_kind, {role}_party_class and "
            "{role}_party_whole) were read under. Present on a file whose frame holds a party "
            "role and whose layout writes party cells (a long-layout file, or one whose columns "
            "name a party field), when it was rendered under the serving code "
            "index. Absent on every other file, including a pinned or older-layout file rendered "
            "under an earlier index, whose kinds may be out of date. A caller naming a frame by "
            "this file's rendering adds the stamp to the name, so a change to a party's kind names "
            "a new frame"
        ),
    )
    move_facts: MoveFactsWire | None = Field(
        default=None,
        exclude_if=_is_none,
        description="the facts that guard analysis calls over the frame this frame-layout file "
        "holds (`MoveFactsModel`), stored with its link, nulls kept. Stated on each entry of "
        "`GET /api/datasets/{id}/{content_version}`, so a reader picks the facts of one "
        "rendering by its `artifact_digest` when the version's files state different ones and "
        "the manifest's own `move_facts` is absent. Absent on an entry whose file states none "
        "and on every entry of the other doors, whose manifests list the one rendering they "
        "served",
    )
    # `move_facts` is stored under its key (`datasets.move_facts`): `move_facts_stamp`, the
    # stamp of the code index they were read under (`move_facts.facts_stamp`), and
    # `move_facts_judged`, the digest of the version's judged inputs they read
    # (`move_facts.judged_digest`). The manifest states them (`Manifest.move_facts`). A stamp
    # beside no facts says the file states none under that key; no stamp says they are unread
    # under it. `move_facts_judged` is set on every file that states move facts whose version's
    # judged record is known, read or not, so an unread file's refill reads under it
    # (`operations.move_facts_refill`).
    move_facts_stamp: str | None = Field(default=None, exclude=True)
    move_facts_judged: str | None = Field(default=None, exclude=True)

    @model_serializer(mode="wrap")
    def _file_facts_when_asked(
        self, handler: SerializerFunctionWrapHandler, info: SerializationInfo
    ):
        """Leave `move_facts` out unless the dump's context sets `FILE_FACTS_CONTEXT`."""
        dumped = handler(self)
        if not (info.context or {}).get(FILE_FACTS_CONTEXT):
            dumped.pop("move_facts", None)
        return dumped

    def stored_move_facts(self) -> dict[str, object] | None:
        """The row stored of `move_facts` (`datasets.move_facts`): this file's digest, its key
        and the facts, null when the file states none. `None` when they are unread, which
        stores nothing."""
        if self.move_facts_stamp is None or self.move_facts_judged is None:
            return None
        return facts_row(
            artifact_digest=self.artifact_digest,
            key=FactsKey(stamp=self.move_facts_stamp, judged=self.move_facts_judged),
            facts=None if self.move_facts is None else self.move_facts.model_dump(mode="json"),
        )


@dataclass(frozen=True)
class FactsKey:
    """The key a file's move facts are stored and read under, beside the file's digest
    (`datasets.move_facts`): `stamp`, the facts stamp of the code index and the release
    coverage (`move_facts.facts_stamp`), and `judged`, the digest of the version's judged
    inputs the facts read (`move_facts.judged_digest`). A row is final for its key."""

    stamp: str
    judged: str


DERIVED_JUDGED = ""
"""The `judged` of a derived frame's row, whose facts come from its roots' facts, which a run
checks against the request's roots (`analysis._record_stands`), and from no judged record."""


def facts_row(*, artifact_digest: str, key: FactsKey, facts: object) -> dict[str, object]:
    """The JSON a `datasets.move_facts` row stores of a file's move facts under `key`: the
    digest of the file they describe, the key and `facts`, null when the file states none."""
    return {
        "artifact_digest": artifact_digest,
        "stamp": key.stamp,
        "judged": key.judged,
        "facts": facts,
    }


def facts_row_under(
    rows: Iterable[Mapping[str, object]], key: FactsKey | None
) -> Mapping[str, object] | None:
    """The row of `rows`, the rows stored for one file (`StoredArtifactLocation.move_facts`),
    whose key is `key`, `None` when none is or `key` is `None`."""
    if key is None:
        return None
    return next(
        (
            row
            for row in rows
            if row.get("stamp") == key.stamp and row.get("judged") == key.judged and "facts" in row
        ),
        None,
    )


def _nested_model(annotation: object) -> type[BaseModel] | None:
    """The model `annotation` holds, alone, optional or as list items, else `None`."""
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return annotation
    for arg in get_args(annotation):
        if (model := _nested_model(arg)) is not None:
            return model
    return None


def _missing_members(model: type[BaseModel], value: object, *, at: str = "") -> list[str]:
    """The members `model` declares that `value`, and each model nested in it, lacks, by
    dotted path. A member stated only when it differs from its default (`exclude_if`) may be
    absent."""
    if not isinstance(value, Mapping):
        return []
    missing: list[str] = []
    for name, field in model.model_fields.items():
        if field.exclude_if is not None:
            continue
        if name not in value:
            missing.append(f"{at}{name}")
            continue
        nested = _nested_model(field.annotation)
        if nested is None:
            continue
        member = value[name]
        for item in member if isinstance(member, list) else [member]:
            missing.extend(_missing_members(nested, item, at=f"{at}{name}."))
    return missing


def stored_move_facts(
    stored: object, *, row: str, level: int = logging.WARNING
) -> MoveFactsModel | None:
    """`stored`, move facts read from a store's JSON, as `MoveFactsModel`, `None` when it is
    null or unreadable. Unreadable is a shape this build does not read, or a dict lacking any
    member the models declare: the models default a nullable member to None, and a null
    `sum_all`, `sum_over` or call `code` says the call passes, so a truncated row must not
    read as one. An unreadable row logs one line naming `row`, at `level`. Every read of stored
    facts takes this helper (`linked_move_facts`, `derived_frame_facts`)."""
    if stored is None:
        return None
    missing = _missing_members(MoveFactsModel, stored)
    try:
        if missing:
            raise ValueError(f"missing members {', '.join(missing)}")
        return MoveFactsModel.model_validate(stored)
    except (ValueError, ValidationError) as unread:
        logger.log(level, "stored move facts unreadable %s: %s", row, unread)
        return None


def linked_move_facts(
    row: Mapping[str, object] | None, *, subject_id: str, artifact_digest: str
) -> MoveFactsModel | None:
    """The facts `row`, the row stored for the file of `artifact_digest` under the serving
    key (`facts_row_under`), states, else `None`: no row, a row of none and a row of a shape
    this build does not read state none. An unreadable shape is logged with the subject and
    the digest."""
    if row is None:
        return None
    return stored_move_facts(
        row.get("facts"), row=f"subject_id={subject_id} artifact_digest={artifact_digest}"
    )


@dataclass(frozen=True)
class RecordRead:
    """A derived frame's move facts record read under one stamp (`derived_frame_facts`):
    `facts`, the JSON of facts `MoveFactsModel` reads whole, `None` for a run whose result
    stated none or a record this build cannot read, which `readable` false marks."""

    facts: Mapping[str, object] | None
    readable: bool = True


def derived_frame_facts(
    stored: Mapping[str, object] | None,
    *,
    subject_id: str,
    artifact_digest: str,
    written: bool = False,
) -> RecordRead | None:
    """The record a derived frame's file holds under the serving stamp
    (`VersionRecordWriter.read_derived_facts`), which the run that computed the frame wrote
    (`analysis.derived_facts_stamp`): a read of the facts, a read of none, or `None` for no
    record. A record whose facts this build cannot read (`stored_move_facts`) reads as one of
    none, marked unreadable: it states no facts. An unreadable record is logged as a warning
    when `written`, the read back of the run that wrote it (`analysis._recorded_facts`), and
    at debug on every other read. Every door stating a derived frame's facts reads them
    here."""
    if stored is None or "facts" not in stored:
        return None
    facts = stored.get("facts")
    if facts is None:
        return RecordRead(facts=None)
    read = stored_move_facts(
        facts,
        row=f"subject_id={subject_id} artifact_digest={artifact_digest}",
        level=logging.WARNING if written else logging.DEBUG,
    )
    if read is None:
        return RecordRead(facts=None, readable=False)
    return RecordRead(facts=cast("Mapping[str, object]", facts))


class ColumnOptionModel(BaseModel):
    """One frame column, as profiled when the frame was stored."""

    # Verbatim from `materialise.profile.ColumnProfile`.

    model_config = ConfigDict(extra="forbid")
    name: str = Field(description="the column's name in the frame")
    kind: str = Field(
        description="what the column holds: `grain`, `role`, `value`, `unit`, `facet` or `status`"
    )
    droppable: bool = Field(description="true when a `columns` selection may leave the column out")
    distinct: int | None = Field(
        description="how many distinct values the column holds. Absent when not counted",
        default=None,
        exclude_if=_is_none,
    )


class FormatOptionModel(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(description="the file format: `csv`, `xlsx` or `parquet`")
    state: str = Field(description="`available` or `unavailable`")
    reason: str | None = Field(
        default=None, description="why the format is unavailable. Null when it is available"
    )


class BundleOptionModel(BaseModel):
    model_config = ConfigDict(extra="forbid")
    state: str = Field(description="`available` or `unavailable`")
    reason: str | None = Field(
        default=None, description="why a bundle is unavailable. Null when it is available"
    )


class EnrichmentCoverageCountsModel(BaseModel):
    model_config = ConfigDict(extra="forbid")
    entities: int = Field(description="how many entities the column holds")
    covered: int = Field(
        description="how many of those entities the enrichment field has a value for"
    )


class MissingEntityModel(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ref: str = Field(description="the entity's `dcid:` ref")
    label: str = Field(description="the entity's display name")


class EnrichmentOptionModel(BaseModel):
    """One `(entity column, field)` enrichment this deployment enables,
    with `token` naming the exact `{column}_{field}` the `columns` option
    accepts to request it.
    """

    model_config = ConfigDict(extra="forbid")
    column: str = Field(description="the entity column the enrichment reads")
    field: str = Field(description="the enrichment field, such as a type or a label")
    token: str = Field(
        description="the `{column}_{field}` name the `columns` option accepts to request the enrichment"
    )
    state: str = Field(
        description="`available` when every entity has a value, or `partial` when some lack one"
    )
    reason: str | None = Field(
        default=None, description="why the enrichment is unavailable. Null when it is available"
    )
    coverage: EnrichmentCoverageCountsModel = Field(
        description="how many of the column's entities the field covers"
    )
    missing: list[MissingEntityModel] = Field(
        description="the entities the field has no value for, a sample when `truncated` is true",
        default_factory=list,
    )
    truncated: bool = Field(
        default=False,
        description="true when `missing` lists only some of the entities without a value",
    )
    in_long_layout: bool = Field(
        default=False,
        description=(
            "true when a long-layout download writes this information with no columns token, "
            "so naming the token there adds nothing: {role}_label, and the party fields of a "
            "role on a flow axis, which its {role}_kind column reads in words. Pivot output and "
            "the frame layout write the column only when the token asks for it"
        ),
    )


class VaryingColumnModel(BaseModel):
    model_config = ConfigDict(extra="forbid")
    column: str = Field(description="a column whose values differ within one key group")
    distinct: int = Field(
        description="how many distinct values the column holds within the worst key group"
    )


class UnavailableFormatModel(BaseModel):
    model_config = ConfigDict(extra="forbid")
    format: str = Field(description="the file format that cannot hold the pivot")
    reason: str = Field(description="why the format cannot hold it")


class PivotOptionModel(BaseModel):
    """One ordered `(index, columns)` pivot pair. `varying` is populated
    for a `pivot_not_unique` refusal caused by a duplicate key group. A
    stringification collision, where distinct `columns` values share an
    output column name, is also `unavailable` as `pivot_not_unique`, with
    no `varying` since no duplicate key group exists. `width` and `cells`
    are populated only when the pair is feasible.
    """

    model_config = ConfigDict(extra="forbid")
    index: str = Field(description="the column whose values become the rows")
    columns: str = Field(description="the column whose values become the column headings")
    state: str = Field(
        description="`available`, `partial` when some formats cannot hold the table, or `unavailable`"
    )
    reason: str | None = Field(
        default=None,
        description="why the pivot is unavailable, such as `pivot_not_unique`. Null when it is available",
    )
    varying: list[VaryingColumnModel] | None = Field(
        default=None,
        description="the columns that differ within a duplicate key group. Present for a `pivot_not_unique` refusal caused by one",
    )
    width: int | None = Field(
        default=None,
        description="how many columns the pivoted table holds. Present when the pivot is available",
    )
    cells: int | None = Field(
        default=None,
        description="how many cells the pivoted table holds. Present when the pivot is available",
    )
    unavailable_formats: list[UnavailableFormatModel] | None = Field(
        default=None,
        description="formats that cannot hold the pivoted table, with the reason for each. Null when none",
    )


class GroupbyOptionsModel(BaseModel):
    """`axes` names the axes a `groupby.by` request may keep: every other
    declared-summable axis a frame decoded is collapsed into it. Empty
    while `state` is `unavailable`.
    """

    model_config = ConfigDict(extra="forbid")
    state: str = Field(description="`available` or `unavailable`")
    reason: str | None = Field(
        default=None, description="why a roll-up is unavailable. Null when it is available"
    )
    axes: list[dict[str, object]] = Field(
        description="the axes a `groupby.by` request may keep. Empty when `state` is `unavailable`",
        default_factory=list,
    )


class OutputOptionsModel(BaseModel):
    """The reshape options this frame supports."""

    # Joined from its stored `materialise.profile.OutputProfile` and the current capability
    # document.

    model_config = ConfigDict(extra="forbid")
    capability_version: str = Field(
        description="the capability version the options were joined under"
    )
    columns: list[ColumnOptionModel] = Field(
        description="the frame's columns, which a `columns` selection may keep"
    )
    formats: list[FormatOptionModel] = Field(
        description="the file formats, each with whether it is available"
    )
    bundle: BundleOptionModel = Field(description="whether a bundle is available")
    enrichments: list[EnrichmentOptionModel] = Field(
        description="the enrichment columns the `columns` option accepts"
    )
    long_layout_defaults: list[str] = Field(
        description=(
            "the enrichment tokens a long-layout download writes with no columns option, in "
            "column order: every role's {role}_label, and {role}_kind for every role on a flow "
            "axis, the party's kind in words: official or private on the provider or creditor "
            "side, country or organisation on the recipient or debtor side, total, whole total "
            "(a total that holds every party of its group in that row's dataset and year) or "
            "unallocated. Naming one in columns gives the same column once"
        )
    )
    long_layout_totals: list[str] = Field(
        description=(
            "the roles whose total rows ({role}_kind is total or whole total) a long-layout CSV "
            "or XLSX download keeps out of its main table. A private party stays in it. A role "
            "is listed when the definition "
            "binds it to several entities one of which the code index declares a total, or "
            "leaves it open and the code index lists a total on its axis in a dataset the "
            "definition read (any dataset, when the read selected none). A role bound to "
            "several parties holds no total row and is not listed. A bundle's CSV writes those "
            "rows to a second data file, data/<name>-totals.csv; an XLSX writes them on a "
            "second sheet, totals. A bare CSV has no README and drops them, so this list names "
            "the roles whose totals it drops. Parquet, a pivot and the frame layout keep every "
            "row. Empty when no role can hold a total row"
        )
    )
    pivots: list[PivotOptionModel] = Field(
        description="the `index` and `columns` pairs a pivot may use, each with whether it is available"
    )
    groupby: GroupbyOptionsModel = Field(
        description="whether a roll-up is available and which axes it may keep"
    )


class DefinitionModel(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: int = Field(description="the definition schema version, `1`")
    spec_id: str = Field(description="the dataset id the identity hashes to")
    identity: Mapping[str, object] = Field(
        description="the identity-core document, shaped as the JSON Schema published at "
        "GET /api/search/json-schema"
    )


class RetentionModel(BaseModel):
    """How long a version can still be fetched, computed when a response serves the version."""

    # `datasets_api.retention` computes it. No stored body holds it.

    model_config = ConfigDict(extra="forbid")
    pinned: bool = Field(
        description="whether the frame the version's files render from is in the pinned tier, "
        "which has no expiry"
    )
    held_until: AwareDatetime | None = Field(
        default=None,
        exclude_if=_is_none,
        description="when the working-tier frame stops being guaranteed, 30 days after it was "
        "stored. A download of the frame after `held_until`, while its bytes survive, renews it "
        "for 30 days. After it, a file selector or download link request "
        "that must render its file again renews the frame for 30 days if the frame's bytes "
        "survive, and otherwise refuses `artifact_expired`. A rebuild of unchanged data through "
        "`GET /api/datasets/{id}` or `POST /api/datasets` stores the frame again. Absent when "
        "pinned. It can be in the past",
    )


@with_config(ConfigDict(extra="forbid"))
class PartyTotalsKeptSeriesModel(TypedDict):
    """One series in which a `without_party_totals` cut kept a trace entry's totals
    (`PartyTotalsLeftOutModel.kept_in`), and the `time_period` values of that series, in the
    entry's role and provenance, where they stayed."""

    series: Annotated[
        dict[str, str | dict[str, JsonValue] | None],
        Field(
            description="the series: each column of the frame's grain other than the entry's "
            "role, time_period and provenance (stat_var, the frame's other role columns, unit "
            "and measurementMethod), mapped to the cell the series holds there, null for a "
            "null cell and a unit by its JSON form"
        ),
    ]
    time_periods: Annotated[
        list[str],
        Field(
            description="the time_period values of the series in which the entry's totals "
            "stayed, distinct and sorted by code point"
        ),
    ]


@with_config(ConfigDict(extra="forbid"))
class PartyTotalsLeftOutModel(TypedDict):
    """One role's group totals a `without_party_totals` rendering left out of one provenance's rows.

    An entry without a `provenance`, which a version recorded before the trace named the
    provenance holds, left its parties out of the rows of every dataset. An entry with `kept_in`
    left its parties out of the rows of every other cell; one without left them out of every
    cell."""

    # `datasets_api.party_totals.PartyTotalsCut.trace_entries` writes the entries.

    role: Annotated[str, Field(description="the party role whose rows lost the totals")]
    provenance: NotRequired[
        Annotated[
            str | None,
            Field(
                description="the dataset whose rows lost the totals, null for rows with no "
                "provenance. Absent on a version recorded before the trace named the "
                "provenance, whose totals left the rows of every dataset"
            ),
        ]
    ]
    entities: Annotated[
        list[str],
        Field(description="the dcid refs of the totals left out, in ref order"),
    ]
    kept_in: NotRequired[
        Annotated[
            list[PartyTotalsKeptSeriesModel],
            Field(
                description="the series in which the entry's totals stayed in this "
                "provenance's rows, one item each, with the time_period values where they "
                "stayed. A cell, one time_period of one series, that holds only totals keeps "
                "its whole totals, and keeps every total when none is whole and the role holds "
                "no other party in that series. Sorted by the series' cells in column-name "
                "order, each null first, then a string by code point, then an object by the "
                "code points of its JCS text. Absent when the totals left every cell"
            ),
        ]
    ]


# Set here so the enclosing model's `extra="forbid"` does not reach the open keys.
@with_config(ConfigDict(extra="allow"))
class TraceModel(TypedDict, extra_items=object):
    """A manifest's `trace`: a record of how the frame was built. It types `party_totals_left_out` and keeps every other key open."""

    # `materialise.trace.ManifestTrace.to_dict()` plus the keys each door attaches.

    party_totals_left_out: NotRequired[
        Annotated[
            list[PartyTotalsLeftOutModel],
            Field(
                description="the parties whose total rows a without_party_totals rendering "
                "left out of this version's frame: one entry per open party role, "
                "provenance that lost rows and set of kept cells, in role order, then "
                "provenance order (null first), then kept cells (entries without kept_in "
                "first, then by kept_in compared item by item: by series in its own order, "
                "then by time_periods). Absent when "
                "the rendering left nothing out or was not asked to"
            ),
        ]
    ]


# A trace states what is unknown as null (`family_member_digest`, a `party_totals_left_out`
# entry's `provenance`), and the doors dump responses with `exclude_none=True`, which drops
# null keys from a typed dict. A trace serialises as the dict it validated to, so its nulls
# reach the wire, while validation and the JSON schema stay `TraceModel`'s.
Trace = Annotated[TraceModel, PlainSerializer(lambda trace: trace)]


class Manifest(BaseModel):
    """The record of one dataset version: its coverage, citation, warnings and artifacts.

    `series_count` is the number of distinct series the definition resolves: a series and the
    estimates continuing it count once. Null means a version minted before the field existed.
    The per-series detail lives in the `series-statistics/1` Parquet artifact, listed in
    `artifacts` whenever `series_count` is set. `output_options` is null on a version minted
    before the field existed. `prepared_at` is when the version was first prepared, written once
    at its first mint, so every re-mint and re-render reads the same instant.
    """

    # `trace` is a plain dict at run time, since `materialise.trace.ManifestTrace.to_dict()` is
    # already this field's wire shape. Its type (`TraceModel`) fixes the shape of
    # `party_totals_left_out` and leaves every other key open. `series_count` follows the
    # version's description (`statistics.SeriesFigures.series`). The artifact is written by
    # `datasets_api.render.render_and_store_series_statistics`.

    # `move_facts` is computed and left out when None, so the serialization schema keeps it
    # out of `required`.
    model_config = ConfigDict(extra="forbid", json_schema_extra=optional_in_schema("move_facts"))
    schema_version: int = Field(default=1, description="the manifest schema version, `1`")
    definition: DefinitionModel = Field(
        description="the canonical definition the version was minted from"
    )
    content_version: str = Field(
        description="the version id, which changes whenever the frame's data changes"
    )
    prepared_at: AwareDatetime = Field(
        description="when the version was first prepared, as an ISO 8601 timestamp. Re-mints keep the same instant"
    )
    coverage: CoverageModel = Field(
        description="the frame's row and dimension counts and its window"
    )
    citation: CitationModel = Field(description="the citation for the sources the frame draws on")
    trace: Trace = Field(
        description="what the build did to the data, such as the party totals a rendering left out. Other keys may appear"
    )
    warnings: list[WarningModel] = Field(
        description="facts a reader should weigh before using the data, such as coverage below the requested scope",
        default_factory=list,
    )
    diagnostics: list[DiagnosticModel] = Field(
        default_factory=list,
        description="facts about how this response was produced, for developers: a citation "
        "whose sources declare no processing level, and an origin catalogue past its "
        "staleness limit. A version stores none; each response states its own",
    )
    artifacts: list[ArtifactEntryModel] = Field(
        description="every servable artifact for this rendering, in a fixed order: every "
        "data artifact first, the series-statistics/1 artifact (`rendering` is `series`) last, "
        "if present. A caller selecting the data artifact should check `rendering` rather than "
        "take the first entry, but the order is stable"
    )
    series_count: int | None = Field(
        default=None,
        description="how many distinct series the definition resolves. Null on a version minted before the count was kept",
    )
    output_options: OutputOptionsModel | None = Field(
        default=None,
        description="the reshape options the frame supports. Null on a version minted before they were kept",
    )
    series_coverage_stamp: str | None = Field(
        default=None,
        description=(
            "the stamp of the series-coverage data the request's size estimate was computed "
            "against, kept as lineage only. `content_version` is a pure function of the frame "
            "and does not fold this in. Distinct from the `coverage` field above, which "
            "reports the frame's rows, dimensions and window"
        ),
    )
    retention: RetentionModel | None = Field(
        default=None,
        exclude_if=_is_none,
        description="how long this version can still be fetched: the retention of the frame "
        "every file renders from (a derived version's base frame). Each door sets it on its "
        "response",
    )

    @computed_field(
        exclude_if=_is_none,
        description="the facts that guard analysis calls over the frame the listed "
        "frame-layout file holds: its rows, periods, units, StatVars and roles, and the refusal "
        "codes of a summed re-read and of the rank and aggregate calls over each role. Stored "
        "with the file's link, so a later serve of the file states them. Stated only when "
        "every listed bare frame-layout Parquet file states the same facts: absent when none "
        "is listed, when one states none (one linked before files stored them, or whose read "
        "states none) and when two state different ones; each entry the snapshot route lists "
        "then states its own (`ArtifactEntryModel.move_facts`)",
    )
    @property
    def move_facts(self) -> MoveFactsWire | None:
        """The move facts every listed bare frame-layout Parquet file states, the files whose
        rendering states them (`render.states_move_facts`), `None` when none is listed, one
        states none or two differ, so the facts hold for whichever of them a reader takes."""
        return shared_move_facts((a.rendering, a.move_facts) for a in self.artifacts)


class OptionsEnvelope(BaseModel):
    """The response of `GET /api/datasets/{id}/options`.

    It carries the manifest fields this route's callers need: `content_version`, `coverage`,
    `output_options`, `warnings` and `trace`. The route serves with no rendering, so no
    reshape runs and `warnings` excludes reshape-level warnings such as
    `enrichment_unavailable`.
    """

    # `doors.definition._serve_spec_options` builds it as a projection of a materialising door's
    # manifest.

    model_config = ConfigDict(extra="forbid")
    schema_version: int = Field(default=1, description="the response schema version, `1`")
    definition: DefinitionModel = Field(
        description="the canonical definition the options were read for"
    )
    content_version: str = Field(description="the version id the options describe")
    coverage: CoverageModel = Field(
        description="the frame's row and dimension counts and its window"
    )
    output_options: OutputOptionsModel | None = Field(
        default=None,
        description="the reshape options the frame supports. Null on a version minted before they were kept",
    )
    warnings: list[WarningModel] = Field(
        description="facts a reader should weigh before using the data, excluding warnings a reshape adds",
        default_factory=list,
    )
    trace: Trace = Field(description="what the build did to the data. Other keys may appear")
