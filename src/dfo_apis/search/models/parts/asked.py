from __future__ import annotations

from typing import Annotated, Literal

from pydantic import AfterValidator, Field, model_validator

from dfo_apis.search.models.spec.scope import Entry
from dfo_apis.search.models.terms.base import StrictModel
from dfo_apis.search.models.terms.entity import EntityGroup
from dfo_apis.search.models.terms.identity import IdentityString
from dfo_apis.search.models.terms.vocab import (
    SCOPE_AXES,
    MeasureAskedKind,
    RoleAxis,
    UndirectedRule,
    WindowAskedKind,
)
from dfo_data_tools.platform.wire.diagnostics import WarningSeverity

# The datasets the code index declares, the most a request excludes. A test pins the
# relation.
MAX_EXCLUDED_DATASETS = 32
# The measure axes the code index declares, the most measure values an answer includes. A test
# pins the relation.
MAX_MEASURE_AXES = 6
# The exclusions a part's question asks, each organisation one names and each one's
# parties. A part's source mentions are bounded at 8 (`request.PARSED_MAX_PART_SOURCES`),
# and a raw-text door keeps at most this many when it records them (`asked_exclusions`).
MAX_ASKED_EXCLUSIONS = 16
MAX_EXCLUSION_ORGANISATIONS = 8
MAX_ORGANISATION_PARTIES = 32
# The longest exclusion phrase a warning quotes (`config.max_dropped_qualifier_length`).
MAX_EXCLUSION_PHRASE_CHARS = 200
# A measure_id: "measure_" plus 32 hex digits (`engine.asked.measure_id`).
MAX_MEASURE_ID_CHARS = 64
# The reading warnings a part records, and the longest message one states.
MAX_ASKED_WARNINGS = 8
MAX_ASKED_WARNING_CHARS = 1000
# The words of a question some declared dataset notes, and the longest one. A test pins both
# against the words the code index's datasets declare (`DatasetDeclaration.noted_words`).
MAX_NOTED_WORDS = 8
MAX_NOTED_WORD_CHARS = 100
# The group labels of an answer whose question words a part records, one per role of its
# Spec and one per set it names, and the longest label or words it records. An entry over a bound is left out.
MAX_ASKED_NAMES = 8
MAX_ASKED_NAME_CHARS = 200
# The totals a side read whole binds, a union of totals at most (`"all donors"` binds two).
MAX_SIDE_ENTITIES = 8
# The whole populations a part's texts name, and the parties each names.
MAX_ASKED_POPULATIONS = 8
MAX_POPULATION_PARTIES = 32
# The places a part binds for the one text it names without a direction, and the datasets
# that declare them a provider.
MAX_UNDIRECTED_PLACES = 64
MAX_DECLARING_DATASETS = 32
# The sets a part's question named whose members a role binds beside other places, and the
# maximum members in each set, as many as a role binds.
MAX_ASKED_SETS = 8
MAX_SET_MEMBERS = 1024

# The scope entries the question stated that its answer left out, one per scope axis: a part's
# words state at most one option on an axis (`stated_scope.read_stated_scope`).
MAX_STATED_SCOPE = len(SCOPE_AXES)

# The warning codes about how the question was read that no identity re-read raises, which
# a part's `asked` includes so a rebuilt part states them again (`PartAsked.warnings`): the
# warnings attached to that part, and the response's query_qualifier_dropped for a phrase the question asked
# that no part applied.
type ReadingWarningCode = Literal[
    "retrieval_score_weak", "slot_defaulted", "query_qualifier_dropped"
]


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
    idle_measure: str | None = Field(
        default=None,
        max_length=MAX_MEASURE_ID_CHARS,
        description=(
            "the measure_id of the answer from which this mention removed nothing, for a "
            "mention that was not applied: the hash of the answer identity's shape and "
            "slots, its places, window, facets and breakdowns left out. A rebuilt part "
            "whose answer has the same measure_id, after an edit of the date or a place "
            "included, warns again that it was not applied, with params {exclusion}; one "
            "reading another measure does not. None for an exclusion naming organisations"
        ),
    )


class AskedWarning(StrictModel):
    """A warning about how the question was read, which a rebuilt part states again while
    it answers the measure the warning was raised on."""

    code: ReadingWarningCode = Field(
        description=(
            "retrieval_score_weak, the chosen reading's match to the question's words is "
            "weak; slot_defaulted, a declared default fixed a slot the question names; or "
            "query_qualifier_dropped, a phrase of the question the part left unapplied, or "
            "one no part of the response applied, which the response states"
        )
    )
    on: Literal["part", "response"] = Field(
        default="part",
        description=(
            "where the warning is stated: on the part, or in the response's "
            "diagnostics.warnings, once however many parts carry it"
        ),
    )
    severity: WarningSeverity = Field(description="the warning's severity")
    message: str = Field(
        min_length=1, max_length=MAX_ASKED_WARNING_CHARS, description="the warning's message"
    )
    measure: str = Field(
        max_length=MAX_MEASURE_ID_CHARS,
        description=(
            "the measure_id of the answer the warning was raised on (AskedExclusion."
            "idle_measure): a rebuilt part answering the same measure_id states the warning "
            "again, and one reading another measure does not"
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


type AskedName = Annotated[str, Field(min_length=1, max_length=MAX_ASKED_NAME_CHARS)]
type AskedNotedWord = Annotated[str, Field(min_length=1, max_length=MAX_NOTED_WORD_CHARS)]


class AskedSide(StrictModel):
    """A flow side an answer reads as its whole population though the question named nothing
    on it, with the totals its identity binds there."""

    axis: RoleAxis = Field(description="the flow side: origin or destination")
    entities: list[IdentityString] = Field(
        min_length=1,
        max_length=MAX_SIDE_ENTITIES,
        description="the entity dcids the answer's identity binds on the side, sorted",
    )


# What an `entity_words` label names of the set the question named: the set itself (by its
# graph node or, for a group with no node, its registry id), the OECD's reading of a graph
# region (its DAC group), or the total a dataset publishes for the set or that reading.
type AskedReadingKind = Literal["node", "oecd", "total"]
# A dcid or registry id a reading names: an identity string with at least one character
# that is not whitespace.
type AskedReadingRef = Annotated[str, Field(max_length=1024, pattern=r"\S")]


class AskedReading(StrictModel):
    """The reading of a set the question named that a group label names ("DAC countries"
    names the DAC's published total), whatever the answer binds."""

    reading: AskedReadingKind = Field(
        description=(
            "'node', the set itself; 'oecd', the OECD's reading of a graph region, its DAC "
            "group; 'total', the total a dataset publishes for the set or that reading"
        )
    )
    ref: AskedReadingRef = Field(
        description=(
            "the set the question named: its graph node, else its registry id, else its total"
        )
    )
    total: AskedReadingRef | None = Field(
        default=None,
        description=(
            "the total a dataset publishes for the reading (DACAfrica for Africa). None where "
            "the code index declares none"
        ),
    )
    group_id: AskedReadingRef | None = Field(
        default=None,
        description=(
            "the reading's group in the membership registry (groups/OECD.DAC). None for a "
            "graph place or region read as itself"
        ),
    )

    @model_validator(mode="after")
    def _built_as_its_kind_is(self) -> AskedReading:
        """A reading has what the writer builds for its kind (`place_roles._label_reading`):
        a 'total' reading names the set's published total, and an 'oecd' reading, the OECD's
        reading of a region, has both that total and its registry group."""
        if self.reading in ("total", "oecd") and self.total is None:
            raise ValueError(f"a {self.reading} reading carries its total")
        if self.reading == "oecd" and self.group_id is None:
            raise ValueError("an oecd reading carries its group_id")
        return self


def _stated_entry(entry: Entry) -> Entry:
    """`entry`, an entry the question's words stated: explicit, read from text."""
    if entry.provenance != "explicit":
        raise ValueError("a stated scope entry is explicit")
    if entry.origin.kind != "text":
        raise ValueError("a stated scope entry has a text origin")
    return entry


# A scope entry the question's words stated (`Entry`): explicit, with a text origin.
type StatedEntry = Annotated[Entry, AfterValidator(_stated_entry)]


def _one_per_axis(entries: list[Entry]) -> list[Entry]:
    """`entries`, the stated entries of one part, at most one on each scope axis."""
    axes = [entry.axis for entry in entries]
    if len(set(axes)) != len(axes):
        raise ValueError("a part's words state at most one scope entry on each axis")
    return entries


class AskedSet(StrictModel):
    """A set the question named ("Africa") whose every member a role of the answer binds
    beside other places, so a member without values counts against the set."""

    role: IdentityString = Field(description="the identity role key that binds the members")
    group: EntityGroup = Field(description="the set: its label, and its graph node or registry id")
    members: list[IdentityString] = Field(
        min_length=1, max_length=MAX_SET_MEMBERS, description="the set's members, sorted"
    )
    named_alone: list[IdentityString] = Field(
        default_factory=list,
        max_length=MAX_SET_MEMBERS,
        description="the members the question also named on their own on the role, sorted",
    )


class AskedPopulation(StrictModel):
    """A whole population a text of the question named, such as "all donors"."""

    words: AskedName = Field(description="the question's words for it")
    parties: list[IdentityString] = Field(
        min_length=1,
        max_length=MAX_POPULATION_PARTIES,
        description=(
            "the parties it names: the totals of the whole set its phrase names, else the one "
            "party its words resolved to"
        ),
    )


class AskedDirection(StrictModel):
    """The place a question named without a direction, and the flow side and reason the
    answer read it on, as its direction_inferred departure states them."""

    words: AskedName = Field(description="the question's words for the place")
    places: list[IdentityString] = Field(
        min_length=1,
        max_length=MAX_UNDIRECTED_PLACES,
        description="the places the answer binds for those words",
    )
    axis: RoleAxis = Field(description="the flow side the answer reads the place on")
    read_by: UndirectedRule = Field(
        description=(
            "why: 'complement', the question names the other side; 'operation', its operation "
            "looks across the other side; 'declaration', a dataset lists the place among its "
            "providers; 'coverage', only that side holds data at the place"
        )
    )
    listed_by: list[IdentityString] = Field(
        default_factory=list,
        max_length=MAX_DECLARING_DATASETS,
        description=(
            "for 'declaration', the datasets, by provenance dcid, that list the place among "
            "their providers. [] for another reason"
        ),
    )
    listed_label: AskedName | None = Field(
        default=None,
        description=(
            "for 'declaration', the name of the dataset the answer cited, which a rebuilt part "
            "cites where it serves none of listed_by. None for another reason"
        ),
    )


class AskedQuestion(StrictModel):
    """What a part's question gave its departures and dataset notes, beyond its identity. A
    rebuilt part states its departures from it against the identity it then answers: a
    switch to another dataset states what a fresh question answered from that dataset
    would, and an untouched part states what it stated."""

    members_in_words: bool = Field(
        default=False,
        description=(
            "whether the question was asked in words, so a side read whole offers its members "
            "with an each phrase ('for each donor'); false on the parsed door, which offers "
            "open_roles"
        ),
    )
    entity_words: dict[AskedName, AskedName] = Field(
        default_factory=dict,
        max_length=MAX_ASKED_NAMES,
        description=(
            "the question's words for each group the answer names, keyed by the group's label "
            "(EntityGroup.label), which its departures quote ('official donors' for "
            "'official donors (DAC)'). A group absent here is quoted by its label"
        ),
    )
    entity_readings: dict[AskedName, AskedReading] | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_ASKED_NAMES,
        description=(
            "the reading each entity_words label names of the set the question named, keyed by "
            "that label ('DAC countries' names the total DACCountriesTotal of the DAC). Its keys "
            "are entity_words keys; a label naming a whole population, whose parties "
            "whole_named lists, has none. What the answer binds is in Part.entity_refs. None where "
            "no label names a reading"
        ),
    )
    stated_scope: Annotated[list[StatedEntry], AfterValidator(_one_per_axis)] | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_STATED_SCOPE,
        description=(
            "the scope entries the question's words stated that the answer left out "
            "(PartScope.dropped_entries with stated_choice_not_applied), each explicit with "
            "a text origin, at most one per scope axis. A fresh answer records the rows of "
            "the scope it attaches; a rebuilt part carries back what its posted record "
            "holds, judges each entry again against the identity it answers and states "
            "stated_choice_not_applied for each it still leaves out. None where the record "
            "holds none"
        ),
    )
    named_sides: list[RoleAxis] = Field(
        default_factory=list,
        max_length=2,
        description=(
            "the flow sides the question named a place, a group or a population on, or asked "
            "every member of. A side read whole that is absent here states that nothing was "
            "named on it, on whichever dataset the part reads"
        ),
    )
    whole_sides: list[AskedSide] = Field(
        default_factory=list,
        max_length=2,
        description=(
            "each side the answer reads whole that is absent from named_sides, with the "
            "totals its identity binds there. An edit binding other totals on such a side "
            "names it, so the rebuilt part no longer states that nothing was named there"
        ),
    )
    dataset: IdentityString | None = Field(
        default=None,
        description=(
            "the dataset the code index elects for the answer's family, whose totals "
            "whole_sides holds. An edit compares a side's totals with whole_sides only while "
            "the part reads this dataset; a measure edit to another dataset binds that "
            "dataset's totals, which name nothing. None where the index elects none"
        ),
    )
    named_sets: list[AskedSet] = Field(
        default_factory=list,
        max_length=MAX_ASKED_SETS,
        description=(
            "each set the question named whose every member a role binds beside other "
            "places; a rebuilt part whose role still binds every member counts a member "
            "without values against the set (entity_unavailable), as the first answer did"
        ),
    )
    whole_named: list[AskedPopulation] = Field(
        default_factory=list,
        max_length=MAX_ASKED_POPULATIONS,
        description=(
            "each whole population a text of the question named; a part whose dataset "
            "publishes no total of one states so (whole_total_unpublished)"
        ),
    )
    undirected: AskedDirection | None = Field(
        default=None,
        description=(
            "the place named without a direction that the answer states it read on one side "
            "(direction_inferred); a rebuilt part states it while its identity still binds "
            "the place on that side. None where the answer states none"
        ),
    )
    noted_words: list[AskedNotedWord] | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_NOTED_WORDS,
        description=(
            "the words of the question some declared dataset notes, such as 'aid', which ONE "
            "Data Climate Finance notes since its figures count other official flows as well "
            "as ODA. The answer states the note each dataset it reads declares on these words, "
            "so a switch to another publisher states that publisher's note, and a switch to a "
            "dataset noting none of them states none. None when the question states no such "
            "word"
        ),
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
    warnings: list[AskedWarning] = Field(
        default_factory=list,
        max_length=MAX_ASKED_WARNINGS,
        description=(
            "the warnings about how the question was read that the answer states, which a "
            "rebuilt part states again while it answers the same measure (AskedWarning). A "
            "switch and an edit carry them, as excluded_datasets. [] when the answer "
            "states none"
        ),
    )
    question: AskedQuestion | None = Field(
        default=None,
        description=(
            "what the question gave the answer's departures and dataset notes "
            "(AskedQuestion), which a rebuilt part reads them from again, with no model call, "
            "against the identity it then answers. Present on every part a raw-text or "
            "parsed question answered, carried by a switch and an edit as excluded_datasets "
            "are. None, and absent from the response, on a part a bare identity or candidate "
            "post built, which states its departures without the question's words"
        ),
    )
