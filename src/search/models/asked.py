from __future__ import annotations

from pydantic import Field

from .base import StrictModel
from .identity import IdentityString
from .vocab import MeasureAskedKind, WindowAskedKind

# The datasets the code index declares, the most a request excludes. A test pins the
# relation.
MAX_EXCLUDED_DATASETS = 32
# The measure axes the code index declares, the most measure values an answer holds. A test
# pins the relation.
MAX_MEASURE_AXES = 6
# The exclusions a part's question asks, each organisation one names and each one's
# parties. A part's source mentions are bounded at 8 (`request._PARSED_MAX_PART_SOURCES`),
# and a raw-text door keeps at most this many when it records them (`asked_exclusions`).
MAX_ASKED_EXCLUSIONS = 16
MAX_EXCLUSION_ORGANISATIONS = 8
MAX_ORGANISATION_PARTIES = 32
# The longest exclusion phrase a warning quotes (`config.max_dropped_qualifier_length`).
MAX_EXCLUSION_PHRASE_CHARS = 200


class AskedOrganisation(StrictModel):
    """An organisation an exclusion names by its bare name, which the question left out as
    a source, with the parties the entity pack stores for it."""

    name: str = Field(
        min_length=1,
        max_length=MAX_EXCLUSION_PHRASE_CHARS,
        description="the organisation's words in the question, as the warning names it",
    )
    parties: list[IdentityString] = Field(
        min_length=1,
        max_length=MAX_ORGANISATION_PARTIES,
        description=(
            "the party dcids the entity pack stores for it (IDA and IBRD for the World "
            "Bank), which an answer may count on a flow axis"
        ),
    )


class AskedExclusion(StrictModel):
    """A stretch the question asked to leave out whose warning a rebuilt part states again
    with no model call: one that left organisations out as a source only, which an answer
    still counts or may count as parties, or a mention that removed nothing from the
    answer."""

    phrase: str = Field(
        min_length=1,
        max_length=MAX_EXCLUSION_PHRASE_CHARS,
        description="the question's words for the exclusion, as the warning quotes them",
    )
    organisations: list[AskedOrganisation] = Field(
        default_factory=list,
        max_length=MAX_EXCLUSION_ORGANISATIONS,
        description=(
            "the organisations it left out as a source, by their bare names; each rebuilt "
            "answer warns query_qualifier_dropped for those it counts or may count as "
            "parties, with the roles of its own dataset. [] for a mention that removed "
            "nothing"
        ),
    )
    idle_spec_id: str | None = Field(
        default=None,
        description=(
            "the spec_id of the answer from which this mention removed nothing, for a "
            "mention that was not applied: a rebuilt part answering the same spec_id warns "
            "again that it was not applied, and one answering another does not. None for an "
            "exclusion naming organisations"
        ),
    )


class AskedMeasure(StrictModel):
    """One measure-axis value an answer reads, and whether the request named it or the
    measure election chose it."""

    axis: IdentityString = Field(
        description=(
            "the measure axis: a shape field (populationType, measuredProperty, "
            "measurementQualifier) or a constraint property the code index declares a "
            "measure axis (financialFlowType, financialObligationType, nettingBasis)"
        )
    )
    value: IdentityString = Field(
        description=(
            "the value dcid the answer's identity holds on the axis: the shape's own field, "
            "or the value its slot on the axis binds"
        )
    )
    kind: MeasureAskedKind = Field(
        description=(
            "'named' when the request asked for this value: the question's words name it "
            "('net' names Net, 'commitments' names FinancialObligation), a stated or "
            "carried measure-basis entry binds it, or a posted identity binds it. "
            "'elected' when the measure election chose it among the values the series "
            "publishes, by the axis's declared preference"
        )
    )


class PartAsked(StrictModel):
    """What the request asked of an answer's measure and window, and the datasets it
    excluded, beside what the answer reads. Kept outside the identity and its `spec_id`."""

    measure: list[AskedMeasure] = Field(
        default_factory=list,
        max_length=MAX_MEASURE_AXES,
        description=(
            "each measure axis the identity holds a value on, in the code index's measure "
            "axis order, with whether the request named that value. [] for an identity "
            "that pins a StatVar, and for one holding no measure-axis value"
        ),
    )
    window: WindowAskedKind = Field(
        description=(
            "'named' when the request stated a year or a range of years, 'latest' when it "
            "asked for the most recent year with data, 'all' when it named no date. A "
            "'latest' part's identity can hold a one-year range: an answer counting "
            "bilateral flows through a provider composite reads the year that composite "
            "elects, since the Datasets mint refuses a composite's latest window. This "
            "field is the one record that such a part asked for the latest year"
        )
    )
    excluded_datasets: list[str] = Field(
        default_factory=list,
        max_length=MAX_EXCLUDED_DATASETS,
        description=(
            "the declared datasets the request's source mentions excluded, sorted: each "
            "dataset one of whose member provenances an exclusion removes. The sources "
            "listed beside the answer grey each one source_excluded. [] when the request "
            "excluded none"
        ),
    )
    exclusions: list[AskedExclusion] = Field(
        default_factory=list,
        max_length=MAX_ASKED_EXCLUSIONS,
        description=(
            "the exclusions whose warnings the answer states that a rebuilt part states "
            "again with no model call (AskedExclusion): those that left out as a source "
            "only organisations the answer may count as parties, and mentions that removed "
            "nothing from it. A switch and an edit carry them, as excluded_datasets. [] "
            "when the question asked none"
        ),
    )
