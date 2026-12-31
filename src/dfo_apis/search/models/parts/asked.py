from __future__ import annotations

from pydantic import Field

from dfo_apis.search.models.terms.base import StrictModel
from dfo_apis.search.models.terms.identity import IdentityString
from dfo_apis.search.models.terms.vocab import (
    MeasureAskedKind,
    RoleAxis,
    WindowAskedKind,
)

# The datasets the code index declares, the most a request excludes. A test pins the
# relation.
MAX_EXCLUDED_DATASETS = 32
# The measure axes the code index declares, the most measure values an answer includes. A test
# pins the relation.
MAX_MEASURE_AXES = 6
# The totals a side read whole binds, a union of totals at most (`"all donors"` binds two).
MAX_SIDE_ENTITIES = 8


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
            "('net' names Net, 'commitments' names FinancialObligation), a stated "
            "measure-basis entry binds it, or a described dataset's identity binds it. "
            "'elected' when the measure election chose it among the values the series "
            "publishes, by the axis's declared preference"
        )
    )


class AskedSide(StrictModel):
    """A flow side an answer reads as its whole population though the question named nothing
    on it, with the totals its identity binds there."""

    axis: RoleAxis = Field(description="the flow side: origin or destination")
    entities: list[IdentityString] = Field(
        min_length=1,
        max_length=MAX_SIDE_ENTITIES,
        description="the entity dcids the answer's identity binds on the side, sorted",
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
    whole_sides: list[AskedSide] = Field(
        default_factory=list,
        max_length=2,
        description=(
            "each side the answer reads whole though the question named no place, group or "
            "population on it and did not ask for every member of it, with the totals its "
            "identity binds there. [] for a described dataset, which no question answered"
        ),
    )
