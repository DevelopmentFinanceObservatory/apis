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
