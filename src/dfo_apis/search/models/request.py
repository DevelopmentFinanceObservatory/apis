from __future__ import annotations

import unicodedata
from collections.abc import Collection, Sequence
from typing import Annotated, Literal, get_args

from pydantic import (
    Field,
    InstanceOf,
    ValidationInfo,
    field_validator,
    model_validator,
)

from dfo_apis.search.models.parts.asked import PartAsked
from dfo_apis.search.models.parts.assumption import Assumption
from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.spec.scope import Entry, OptionId
from dfo_apis.search.models.terms.base import StrictModel
from dfo_apis.search.models.terms.dataset_ref import OfferedRef
from dfo_apis.search.models.terms.entity import EntityGroup
from dfo_apis.search.models.terms.identity import IdentityString, WireIdentity
from dfo_apis.search.models.terms.vocab import (
    SCHEMA_VERSION,
    EntityRoleKey,
    NoDataReason,
    OperationAxis,
    OperationVerb,
    Ordering,
    QuantityForm,
    RoleAxis,
    SourcePolarity,
    require_schema_version_int,
)
from dfo_data_tools.indexes.code_index.model.scope_conventions import RolePopulation

# ---------------------------------------------------------------------------
# Request root: three input arms, discriminated on kind
# ---------------------------------------------------------------------------


class RawTextInput(StrictModel):
    """Natural-language query input. The engine extracts, resolves, and grounds it."""

    kind: Literal["raw_text"] = Field(
        default="raw_text", description="discriminator for natural-language query input"
    )
    query: str = Field(description="the user's natural-language request")
    studio_routing: bool = Field(
        default=False,
        description=(
            "when true, the engine may route the question to Studio, the conversational "
            "analyst, once the first parse returns. A question that needs analysis ends as "
            "a declined answer with reason 'requires_analysis' and a `route` of mode "
            "'auto', and a question that may need it streams a `route` event of mode "
            "'offer' before `interpretation` and runs on, its final response carrying the "
            "same `route`. False or absent answers as it would without routing"
        ),
    )

    @field_validator("query")
    @classmethod
    def _encodes(cls, query: str) -> str:
        """A query containing a lone surrogate does not encode as UTF-8, so it is refused here,
        as pydantic refuses one in every length-bounded text field, and the text the engine
        sends to a model, stores and echoes encodes."""
        try:
            query.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ValueError("the query must not hold a lone surrogate") from exc
        return query


# Parsed model caps mirror dfo_apis.search.runtime.config but remain local literals so
# importing dfo_apis.search.models does not require the optional engine package. A parity
# test checks these static values against config.py.
PARSED_MAX_PARTS = 6
# The parts allowed when every part names a `source_code`, and the entries allowed in a
# dataset resubmission when it has no candidates entry and every parsed entry names one.
PARSED_MAX_CODE_PARTS = 32
PARSED_MAX_PART_ENTITIES = 16
PARSED_MAX_VARIABLE_TEXT_CHARS = 200
_PARSED_MAX_ENTITY_TEXT_CHARS = 128
_PARSED_MAX_ROLE_TEXT_CHARS = 64
_PARSED_MAX_TIME_TEXT_CHARS = 100
_PARSED_MAX_UNIT_TEXT_CHARS = 100
_PARSED_MAX_SOURCE_TEXT_CHARS = 200
PARSED_MAX_SOURCE_MENTION_CHARS = 120
PARSED_MAX_PART_SOURCES = 8
_PARSED_MAX_SOURCE_CODE_CHARS = 64
PARSED_MAX_RAW_QUERY_CHARS = 2000
# The most operations one posted part includes.
PARSED_MAX_PART_OPERATIONS = 8
# One declared default per identity slot (BaseIdentity.slots has at most 64), two flow
# roles and the place scope: the most assumptions one part includes.
_RESUBMIT_MAX_ASSUMPTIONS = 67
# Four scope axes, each with one explicit entry and the included entries of earlier parts:
# a bound well past the four entries one part applies.
_RESUBMIT_MAX_SCOPE_ENTRIES = 16
# The member provenances of every component table of the declared composites, the most a
# part's `excluded_sources` lists (`scope.composite.composite_exclusions`). A test pins the
# relation.
MAX_EXCLUDED_SOURCES = 32
# The choices a conversation includes: one per axis, and on the sector axis one per concept
# asked for, the same bound on scope entries in a resubmitted part.
_PARSED_MAX_CARRIED_ENTRIES = 16
# A user's message, which can quote a pasted answer beside the question.
_PARSED_MAX_USER_MESSAGE_CHARS = 4000
# Equal to config's max_dropped_qualifier_length, the length a dropped qualifier keeps.
# A test pins the relation.
PARSED_MAX_OPERATION_PHRASE_CHARS = 200


# The latest year a forecast's `target_year` names.
MAX_FORECAST_TARGET_YEAR = 2200

# Control characters (newlines among them) and the Unicode line and paragraph
# separators, U+2028 and U+2029, which `str.splitlines` also breaks on.
_LINE_BREAKING_CATEGORIES = frozenset({"Cc", "Zl", "Zp"})


class Operation(StrictModel):
    """One computation the question asks for over a part's data, which search
    does not perform: the part answers with the data the operation needs, and
    the operation rides on the part for a client to perform or hand on."""

    verb: OperationVerb = Field(
        description=(
            "what the question asks to compute: rank, aggregate, growth, share_of, "
            "explain, forecast, or report"
        )
    )
    phrase: str = Field(
        min_length=1,
        max_length=PARSED_MAX_OPERATION_PHRASE_CHARS,
        description=(
            "the query wording that asks for the operation, e.g. 'top 5 donors'; one line "
            "with no control characters or line separators, and not blank. A share_of "
            "whose phrase is the part's whole variable_text reads the variable as the "
            "share's numerator measure"
        ),
    )
    over: OperationAxis | None = Field(
        default=None,
        description=(
            "the axis the operation runs across (place, origin, destination, "
            "category, or year); null when the verb names none, as explain does. "
            "The part leaves this axis open, so its data covers every value the "
            "operation needs"
        ),
    )
    target_year: int | None = Field(
        default=None,
        ge=1000,
        le=MAX_FORECAST_TARGET_YEAR,
        description=(
            "the year a forecast projects to, e.g. 2050 for 'forecast aid to Ethiopia to "
            f"2050'; set only on a forecast, a four-digit year up to {MAX_FORECAST_TARGET_YEAR}. "
            "The raw_text door sets it only to a year after the current one, and leaves "
            "it null when the question names none; a posted value is taken as given "
            "within the bound, whatever today's date. It is kept apart from the part's "
            "time_text, the years whose data the part fetches, and does not affect "
            "resolution"
        ),
    )

    @model_validator(mode="after")
    def _target_year_only_on_a_forecast(self) -> Operation:
        if self.target_year is not None and self.verb != "forecast":
            raise ValueError("target_year is set only on a forecast")
        return self

    @field_validator("phrase")
    @classmethod
    def _phrase_is_one_line(cls, phrase: str) -> str:
        """A posted phrase reaches the bind prompt as one list line, so a newline, a
        Unicode line or paragraph separator, or another control character would let
        caller text start a new prompt line, and a blank phrase renders as an
        empty one. A no-break space passes."""
        if any(unicodedata.category(char) in _LINE_BREAKING_CATEGORIES for char in phrase):
            raise ValueError(
                "phrase must not contain control characters, newlines or line separators"
            )
        if not phrase.strip():
            raise ValueError("phrase must not be blank")
        return phrase


def asked_open_axes(
    open_axes: Collection[RoleAxis], operations: Sequence[Operation]
) -> frozenset[RoleAxis]:
    """The flow axes a part asks every member of: ``open_axes``, the roles its request
    leaves open, and each flow axis one of its ``operations`` runs over (origin or
    destination). An operation over `place` does not ask any flow axis. Resolution leaves these axes
    open, and the part states no open-role assumption on them."""
    return frozenset(open_axes) | {
        operation.over
        for operation in operations
        if operation.over == "origin" or operation.over == "destination"
    }


OPERATIONS_DESCRIPTION = (
    "the operations the question asks for over this part's data, in query order; "
    "the engine echoes them onto the part it resolves. Empty when the question "
    "asks for none"
)


def is_false(value: bool) -> bool:
    return not value


def _is_empty_list(value: list[object]) -> bool:
    return not value


def is_none(value: object) -> bool:
    return value is None


class ParsedEntity(StrictModel):
    """One entity mentioned in a parsed part, with an optional caller-supplied role hint."""

    text: str = Field(
        min_length=1,
        max_length=_PARSED_MAX_ENTITY_TEXT_CHARS,
        description=(
            "the entity's text as the caller identified it: the request's own words for "
            "it, which name resolution reads and a rendered sentence quotes"
        ),
    )
    name: str | None = Field(
        default=None,
        min_length=1,
        max_length=_PARSED_MAX_ENTITY_TEXT_CHARS,
        description=(
            "the entity's name, when its words (`text`) could name more than one entity "
            "and no `dcid` pins it: the row's identity, which keys its role and members "
            "within the part. Name resolution reads `text` with `name` beside it, as the "
            "raw-text door reads a query's words beside the name extraction gave them, so "
            "two rows whose words are alike stay two entities. Words that differ from `name` "
            "only in case read as `name`, and one `name` posted with two texts that differ "
            "beyond case in a part refuses `request_invalid`. Without it, `text` is the "
            "identity; a `name` equal to `text` is the field left out, and a `name` beside a "
            "`dcid` is invalid. A row no dcid pins whose identity, its `name` or else its "
            "`text`, is a dcid another row of the part pins refuses `request_invalid` at the "
            "row"
        ),
    )
    role_text: str | None = Field(
        default=None,
        min_length=1,
        max_length=_PARSED_MAX_ROLE_TEXT_CHARS,
        description=(
            "the caller's free-form role hint for this entity, when available; "
            "recognised words (case-insensitive) are 'from'/'to' and synonyms such "
            "as donor/provider/funder/source/creditor/lender/exporter for the "
            "'from' side, recipient/beneficiary/debtor/borrower/importer for the "
            "'to' side -- unrecognised text warns role_text_not_recognised and "
            "the entity is treated as undirected"
        ),
    )
    dcid: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "an optional caller-pinned dcid for this entity, naming exactly which "
            "graph node `text` refers to -- the door a client with a candidate's "
            "dcid in hand (e.g. from NoData.ambiguous_entities) posts through, "
            "instead of relying on name resolution to disambiguate "
            "`text` on its own. When present, this entity's name resolution is "
            "skipped: the pinned dcid seeds the entry's pre_resolved map directly, "
            "still confirmed against the graph. An unconfirmable dcid (absent from "
            "the graph, or present but type-less) refuses invalid_role_ref (422). "
            "`text` stays required and is not re-derived from the dcid; it is still "
            "what a rendered sentence and any further restatement echo back. The dcid is "
            "the row's identity, so rows pinning one dcid under different texts are one "
            "entity, whose words are the first row's. A row no dcid pins whose `name`, or "
            "else `text`, is this dcid refuses request_invalid at that row."
        ),
    )
    members: bool | None = Field(
        default=None,
        description=(
            "true asks for the members of the set `text` names, each as its own series: "
            "the countries of a continent or UN subregion, or the members of a group. It "
            "has no effect on a single place. False reads the set whole, also where its "
            "wording names members, as 'EU member states' read as one total. Left out, "
            "text whose wording names members, such as 'EU member states', reads as true. "
            "With a pinned `dcid` it "
            "is honoured for a continent or subregion that the membership policy holds or "
            "omits, whatever the node's graph type, and refuses request_invalid "
            "for a group's own node, whose members a pin cannot supply. One part names a "
            "set once on each flow end its `role_text` gives, so one entity can be asked for "
            "as its members on one end and whole on the other; the same entity posted with "
            "both values on one end, or with both values and a row with no recognised "
            "`role_text`, refuses request_invalid"
        ),
    )
    excluded: bool = Field(
        default=False,
        exclude_if=is_false,
        description=(
            "true when the question leaves this place out, as Nigeria in 'aid to Africa "
            "except Nigeria'. The part resolves without it, and its answer carries a "
            "query_qualifier_dropped warning naming it, since no answer subtracts a place "
            "from a set"
        ),
    )

    @field_validator("name")
    @classmethod
    def _text_is_unnamed(cls, name: str | None, info: ValidationInfo) -> str | None:
        """A name equal to the entity's text is the field left out."""
        return None if name == info.data.get("text") else name

    @model_validator(mode="after")
    def _pinned_is_unnamed(self) -> ParsedEntity:
        """A pinned row's identity is its dcid, so a name beside it is a second one."""
        if self.dcid is not None and self.name is not None:
            raise ValueError("an entity with a dcid takes no name; the dcid is its identity")
        return self

    @property
    def identity(self) -> str:
        """The entity's identity within its part: its `dcid`, else its `name`, else its
        `text`."""
        return self.dcid or self.name or self.text


class SourceMention(StrictModel):
    """One data source a part names or excludes, as its words, a reference, or both."""

    text: str | None = Field(
        default=None,
        min_length=1,
        max_length=PARSED_MAX_SOURCE_MENTION_CHARS,
        description=(
            "the user's words naming the source, e.g. 'IDS', 'the OECD' or 'World Bank', "
            "without the words that ask for its data ('World Bank' in 'World Bank debt "
            "data'). They are matched whole against the names of every "
            "admitted publisher, dataset and provenance, and their registered "
            "abbreviations, ignoring case, punctuation and a leading 'the'. Included "
            "words that match none resolve no_data with source_not_resolved. Excluded "
            "words that match none remove nothing and warn query_qualifier_dropped. Words "
            "that match two unrelated sources resolve no_data with source_ambiguous, "
            "listing both"
        ),
    )
    ref: str | None = Field(
        default=None,
        min_length=1,
        max_length=_PARSED_MAX_SOURCE_TEXT_CHARS,
        description=(
            "the reference this mention names, when the caller holds one (a provenance "
            "dcid, a catalogue Dataset ref or a Source ref), such as a restatement's "
            "resolved mention or a NoData.ambiguous_sources candidate carries. It skips "
            "matching `text`. A ref the origin catalogue does not admit refuses "
            "request_invalid with a pointer to it"
        ),
    )
    polarity: SourcePolarity = Field(
        default="include",
        description=(
            "include to answer from this source, exclude to answer from any other. A part "
            "with an included source answers from the included sources only. A part with "
            "exclusions alone answers from every admitted source but those"
        ),
    )

    @model_validator(mode="after")
    def _names_something(self) -> SourceMention:
        if self.text is None and self.ref is None:
            raise ValueError("a source mention needs text, ref, or both")
        return self


PARSED_MAX_PART_DATES = 8
PARSED_MAX_PART_QUALIFIERS = 8
PARSED_MAX_PART_BREAKDOWNS = 8
PARSED_MAX_PART_PURPOSE_CODES = 8
# An OECD CRS purpose code: three digits for a sector, five for a purpose.
PURPOSE_CODE_PATTERN = r"^\d{3}(\d{2})?$"
_PARSED_MAX_QUANTITY_BASE_CHARS = 120
_PARSED_MAX_RECENT_YEARS = 100


def _one_line(text: str, *, field: str) -> str:
    """`text`, refused when it breaks a line or is blank: a posted phrase reaches a bind
    prompt as one list line (`Operation._phrase_is_one_line`)."""
    if any(unicodedata.category(char) in _LINE_BREAKING_CATEGORIES for char in text):
        raise ValueError(
            f"{field} must not contain control characters, newlines or line separators"
        )
    if not text.strip():
        raise ValueError(f"{field} must not be blank")
    return text


class ParsedDate(StrictModel):
    """One time a part asks for: a year, a span of years open at either end, the latest
    value, or a span counted back from the current year."""

    kind: Literal["point", "range", "latest", "recent"] = Field(
        description=(
            "point: one year (`start`). range: a span of years from `start` to `end`, "
            "either of which may be null for an open end ('since 2015', 'before 2015'). "
            "latest: the most recent value. recent: the newest `years` years ('the last "
            "decade')"
        )
    )
    start: int | None = Field(
        default=None,
        ge=1000,
        le=MAX_FORECAST_TARGET_YEAR,
        exclude_if=is_none,
        description="the year of a point, or the first year of a range; null when open",
    )
    end: int | None = Field(
        default=None,
        ge=1000,
        le=MAX_FORECAST_TARGET_YEAR,
        exclude_if=is_none,
        description="the last year of a range; null when open, and on a point",
    )
    years: int | None = Field(
        default=None,
        ge=1,
        le=_PARSED_MAX_RECENT_YEARS,
        exclude_if=is_none,
        description="on recent, the number of newest years asked for; null otherwise",
    )

    @model_validator(mode="after")
    def _fields_fit_kind(self) -> ParsedDate:
        match self.kind:
            case "point" if self.start is None or self.end is not None:
                raise ValueError("a point names its year in start and leaves end null")
            case "range" if self.start is None and self.end is None:
                raise ValueError("a range names start, end or both")
            case "range" if self.start is not None and self.end is not None:
                if self.start > self.end:
                    raise ValueError("a range's start is not after its end")
            case "latest" if (self.start, self.end) != (None, None):
                raise ValueError("latest names no year")
            case "recent" if self.years is None or (self.start, self.end) != (None, None):
                raise ValueError("recent names years and no start or end")
        if self.kind != "recent" and self.years is not None:
            raise ValueError("years is set only on recent")
        return self


class ParsedUnit(StrictModel):
    """The currency and prices a part asks its measure in, each member optional."""

    currency: str | None = Field(
        default=None,
        pattern=r"^([A-Z]{3}|local)$",
        exclude_if=is_none,
        description=(
            "an ISO 4217 code, or 'local' for each place's own currency; null leaves it to "
            "the deployment's default"
        ),
    )
    prices: Literal["current", "constant"] | None = Field(
        default=None,
        exclude_if=is_none,
        description="current or constant prices; null leaves it to the default",
    )
    base_year: int | None = Field(
        default=None,
        ge=1900,
        le=2100,
        exclude_if=is_none,
        description="the base year of constant prices; implies constant prices when set",
    )

    @model_validator(mode="after")
    def _names_a_member(self) -> ParsedUnit:
        if (self.currency, self.prices, self.base_year) == (None, None, None):
            raise ValueError("a unit names currency, prices or base_year")
        if self.base_year is not None and self.prices == "current":
            raise ValueError("a base_year goes with constant prices")
        return self


class ParsedQuantity(StrictModel):
    """The form a part's measure takes when it is not a plain amount or count."""

    form: QuantityForm = Field(
        description=(
            "per_person, per_head_base (per a number of people), per_area, rate (one "
            "quantity to another) or share (a part of a whole). A part that posts no quantity "
            "reads as a plain amount or count"
        )
    )
    base: str | None = Field(
        default=None,
        min_length=1,
        max_length=_PARSED_MAX_QUANTITY_BASE_CHARS,
        exclude_if=is_none,
        description=(
            "on rate and share, the name of the quantity divided by ('GDP'). It names one "
            "of the denominators the part's admissible shapes divide by when it is that "
            "denominator's label, case-folded, or the opening words of one label alone; "
            "failing both, when it is wholly a declared measure's name ('GDP', 'gross "
            "domestic product', 'GNI') and one denominator's label names that measure, as "
            "'GDP' names 'Nominal gross domestic product'. A name none matches reads as a "
            "base the menu does not hold. It counts only where its words occur in "
            "variable_text"
        ),
    )

    scale: int | None = Field(
        default=None,
        ge=2,
        exclude_if=is_none,
        description=(
            "on per_head_base, the count of people or events the measure is per (1000 for "
            "'per 1,000 live births'); null when unstated. It is echoed and keys the "
            "request, and no binding reads it"
        ),
    )

    @model_validator(mode="after")
    def _base_on_a_ratio(self) -> ParsedQuantity:
        if self.base is not None and self.form not in ("rate", "share"):
            raise ValueError("base is set only on a rate or a share")
        if self.scale is not None and self.form != "per_head_base":
            raise ValueError("scale is set only on per_head_base")
        return self


class ParsedPart(StrictModel):
    """One variable ask within a parsed request, with its own entities, time, unit, and source."""

    variable_text: str = Field(
        min_length=1,
        max_length=PARSED_MAX_VARIABLE_TEXT_CHARS,
        description="the variable's text as the caller identified it",
    )
    entities: list[ParsedEntity] | None = Field(
        default=None,
        max_length=PARSED_MAX_PART_ENTITIES,
        description=(
            "entities associated with this part's variable, when available; null, "
            "omitted, or an empty list all mean no entity was named for this part, "
            "resolving the variable globally/entity-less -- the same meaning a "
            "raw_text query with no extracted place carries"
        ),
    )
    time_text: str | None = Field(
        default=None,
        min_length=1,
        max_length=_PARSED_MAX_TIME_TEXT_CHARS,
        description=(
            "this part's time expression, when available; recognised forms include a "
            "bare four-digit year, 'YYYY to YYYY' or 'YYYY-YYYY', 'from YYYY to YYYY', "
            "'between YYYY and YYYY', a latest end as in 'between YYYY and the latest' "
            "or 'YYYY to latest', 'since YYYY', 'latest', 'latest year available', "
            "'most recent', and 'last N years'. Anything else resolves dateless with a "
            "time_text_not_parsed warning, whose message lists every form"
        ),
    )
    unit_text: str | None = Field(
        default=None,
        min_length=1,
        max_length=_PARSED_MAX_UNIT_TEXT_CHARS,
        description=(
            "this part's requested unit or measurement basis, when available; "
            "recognised phrasing names a currency (ISO 4217 code or curated name/"
            "alias), a price basis (current or constant prices), and/or a base "
            "year (e.g. '2015 US dollars', 'constant prices, 2015 base year'). A "
            "phrase this text failed to parse cleanly resolves no_data with "
            "unit_not_resolved; a phrase the request grammar cannot express at "
            "all resolves unsupported with unit_request_unsupported. A phrase "
            "the grammar CAN express is checked against this deployment's own "
            "unit data: a currency/prices/base_year combination no unit this "
            "deployment carries expresses at all resolves unsupported with "
            "facet_binding_unsupported; one this deployment can express but that "
            "matches no candidate observation resolves no_data with "
            "facet_not_available; a match resolves definite, applying the "
            "completed request to the resolved spec's identity and carrying "
            "request_basis on resolved.facets.unit"
        ),
    )
    sources: list[SourceMention] = Field(
        default_factory=list,
        max_length=PARSED_MAX_PART_SOURCES,
        description=(
            "the data sources this part names or excludes, in query order. Empty, the "
            "part answers from the sources the engine elects. A restatement echoes each "
            "mention with the reference it resolved to"
        ),
    )
    source_text: str | None = Field(
        default=None,
        min_length=1,
        max_length=_PARSED_MAX_SOURCE_TEXT_CHARS,
        description=(
            "deprecated: post `sources` instead. Read as one included mention with this "
            "text, appended to `sources`"
        ),
    )
    # A dataset dcid is a source. It shares the source text's length cap.
    provenance: str | None = Field(
        default=None,
        min_length=1,
        max_length=_PARSED_MAX_SOURCE_TEXT_CHARS,
        description=(
            "deprecated: post `sources` instead. Read as one included mention with this "
            "ref, appended to `sources`. The served request schema lists the code index's "
            "declared datasets under this field, each with its label, description and "
            "opt-in flag"
        ),
    )
    source_code: str | None = Field(
        default=None,
        min_length=1,
        max_length=_PARSED_MAX_SOURCE_CODE_CHARS,
        exclude_if=is_none,
        description=(
            "a publisher's own series code for this part's variable, such as the World "
            "Bank's DT.TDS.DEGG.CD, when the user or a skill gives one. Compared "
            "upper-cased, it names the variables the publisher gives that code, and the "
            "part answers from them in place of matching variable_text; variable_text, "
            "entities and open_roles still choose among them. A code is never a "
            "constraint and narrows nothing else. A code whose variables cannot answer "
            "the part, because no source search serves holds it, the part's sources leave "
            "out every source holding it, its variables cannot answer the part as asked, "
            "or the part states a unit other than the one the code names, resolves no_data "
            "with source_code_not_held, its message naming the cause; a code two of the "
            "part's sources hold resolves no_data with source_code_ambiguous until "
            "`sources` names one; a code whose variable another code of its source also "
            "names resolves no_data with source_code_shares_variable, naming those codes, "
            "unless each of those codes names a different unit"
        ),
    )
    operations: list[Operation] = Field(
        default_factory=list,
        max_length=PARSED_MAX_PART_OPERATIONS,
        description=OPERATIONS_DESCRIPTION,
    )
    open_roles: (
        list[Annotated[str, Field(min_length=1, max_length=_PARSED_MAX_ROLE_TEXT_CHARS)]] | None
    ) = Field(
        default=None,
        max_length=2,
        description=(
            "the roles this part asks for member by member, at most one word per flow "
            "axis, e.g. ['creditor'] for 'debt service paid to each creditor'. Each is "
            "a role_text word: creditor, donor, recipient, debtor, origin, destination, "
            "or a synonym. Where the answer's family declares the role, the answer "
            "holds one series per member of it and its identity states the axis in "
            "open_roles; a role named in neither entities nor open_roles reads as the "
            "total over that role. An unrecognised word, or a role one of this part's "
            "entities binds through role_text, refuses request_invalid. An operation "
            "whose over is origin or destination opens that axis too"
        ),
    )
    separate: bool = Field(
        default=False,
        exclude_if=is_false,
        description=(
            "true when this part is asked beside the others to be compared with them, "
            "as in 'health ODA versus education ODA': it answers as its own part and "
            "never folds into another part of the same shape (binding_folded). False, "
            "the default, folds parts that share a shape into one set answer. Two parts "
            "marked separate that resolve to one reading carry the same spec_id and stay "
            "two parts"
        ),
    )
    dates: list[ParsedDate] | None = Field(
        default=None,
        min_length=1,
        max_length=PARSED_MAX_PART_DATES,
        exclude_if=is_none,
        description=(
            "this part's times as a list, in place of time_text: points, ranges open at "
            "either end, latest, and recent spans. The engine reads them as the raw-text "
            "door reads extracted dates (`dates.dates_to_request`): one window from the "
            "earliest start to the latest end, latest only when no date has a year, and a "
            "lone recent span as a trailing request. Posting both dates and time_text "
            "refuses request_invalid"
        ),
    )
    unit: ParsedUnit | None = Field(
        default=None,
        exclude_if=is_none,
        description=(
            "this part's unit as members, in place of unit_text. Best effort: PPP is read "
            "with the measure's words, a currency code the registry lacks is left out with "
            "a query_qualifier_dropped warning, and a unit the answer's data cannot be "
            "converted to answers unconverted with the same warning, as the raw-text "
            "door's typed unit phrase does. Posting both unit and unit_text refuses "
            "request_invalid"
        ),
    )
    quantity: ParsedQuantity | None = Field(
        default=None,
        exclude_if=is_none,
        description=(
            "the form this part's measure asks for, and the base it divides by; null reads "
            "the measure as a plain amount or count, and no form is read from variable_text"
        ),
    )
    qualifiers: list[
        Annotated[str, Field(min_length=1, max_length=PARSED_MAX_OPERATION_PHRASE_CHARS)]
    ] = Field(
        default_factory=list,
        max_length=PARSED_MAX_PART_QUALIFIERS,
        exclude_if=_is_empty_list,
        description=(
            "phrases that act on this part's measure without changing which measure it is "
            "('excluding loans', 'bilateral', 'by donor', 'top 5 donors'), each one line. "
            "A phrase the code index reads as codes alone binds as a coded qualifier; a "
            "breakdown phrase ('by donor', 'each recipient') opens its flow axis; every "
            "other phrase reaches the bind as a dropped phrase. Each phrase the answer "
            "leaves unapplied carries a query_qualifier_dropped warning"
        ),
    )

    breakdowns: list[
        Annotated[str, Field(min_length=1, max_length=PARSED_MAX_OPERATION_PHRASE_CHARS)]
    ] = Field(
        default_factory=list,
        max_length=PARSED_MAX_PART_BREAKDOWNS,
        exclude_if=_is_empty_list,
        description=(
            "the dimensions the question splits this part's measure by, without 'by' "
            "('age group', 'sex', 'donor'), each one line. Each reads as the qualifier "
            "'by <breakdown>': a flow role ('donor') opens its axis, and any other "
            "dimension reaches the bind as a dropped phrase. Each the answer leaves "
            "unapplied carries a query_qualifier_dropped warning"
        ),
    )
    purpose_codes: list[Annotated[str, Field(pattern=PURPOSE_CODE_PATTERN)]] = Field(
        default_factory=list,
        max_length=PARSED_MAX_PART_PURPOSE_CODES,
        exclude_if=_is_empty_list,
        description=(
            "the OECD CRS purpose codes the question names this part's measure for, by "
            "number: three digits for a sector ('151'), five for a purpose ('15110'). Each "
            "reads as the crsPurpose code with that number and binds as a coded qualifier; "
            "two codes on one part read as their union, and a code within another as the "
            "wider one, with a query_qualifier_dropped warning. A code crsPurpose does not "
            "hold carries the same warning naming it as 'purpose code <number>', and one the "
            "answer leaves unapplied a warning naming it by its name"
        ),
    )

    @field_validator("qualifiers")
    @classmethod
    def _qualifiers_one_line(cls, qualifiers: list[str]) -> list[str]:
        return [_one_line(phrase, field="a qualifier") for phrase in qualifiers]

    @field_validator("breakdowns")
    @classmethod
    def _breakdowns_one_line(cls, breakdowns: list[str]) -> list[str]:
        return [_one_line(phrase, field="a breakdown") for phrase in breakdowns]

    @model_validator(mode="after")
    def _one_form_per_member(self) -> ParsedPart:
        """A part states its time and its unit once: structured or as text."""
        if self.dates is not None and self.time_text is not None:
            raise ValueError("post dates or time_text, not both")
        if self.unit is not None and self.unit_text is not None:
            raise ValueError("post unit or unit_text, not both")
        return self

    @field_validator("source_code", mode="before")
    @classmethod
    def _normalise_source_code(cls, code: object) -> object:
        """Strip and upper-case a posted code, so both spellings of one code key, echo and
        resolve alike. A blank code is no code."""
        if not isinstance(code, str):
            return code
        return code.strip().upper() or None

    @model_validator(mode="after")
    def _fold_deprecated_sources(self) -> ParsedPart:
        """Append `provenance` and `source_text` to `sources` as included mentions, each
        unless `sources` already contains it, so a dump posted back folds to the same list.
        The folded list has at most `PARSED_MAX_PART_SOURCES` mentions."""
        for mention in self._deprecated_mentions().values():
            if mention not in self.sources:
                self.sources.append(mention)
        if len(self.sources) > PARSED_MAX_PART_SOURCES:
            raise ValueError(
                f"sources holds at most {PARSED_MAX_PART_SOURCES} mentions, counting "
                "provenance and source_text"
            )
        return self

    def _deprecated_mentions(self) -> dict[str, SourceMention]:
        """The mention each set deprecated field reads as, keyed by the field's name."""
        mentions: dict[str, SourceMention] = {}
        if self.provenance is not None:
            mentions["provenance"] = SourceMention(ref=self.provenance)
        if self.source_text is not None:
            mentions["source_text"] = SourceMention(text=self.source_text)
        return mentions

    def mention_field(self, index: int) -> str:
        """The posted field `sources[index]` reads from, relative to the part: the
        deprecated field it folds from, else `sources/{index}`."""
        mention = self.sources[index]
        for field, folded in self._deprecated_mentions().items():
            if mention == folded:
                return field
        return f"sources/{index}"


TargetKind = Literal["resolution", "catalogue", "out_of_scope", "requires_analysis"]


def _is_resolution(kind: str) -> bool:
    return kind == "resolution"


def _is_no_route(analysis: str) -> bool:
    return analysis == "none"


class ParsedInput(StrictModel):
    """Pre-parsed input: one or more variable parts supplied directly by the caller,
    skipping natural-language extraction.
    """

    kind: Literal["parsed"] = Field(
        default="parsed", description="discriminator for pre-parsed input"
    )
    target_kind: TargetKind = Field(
        default="resolution",
        exclude_if=_is_resolution,
        description=(
            "what the question asks for. resolution asks for data and needs at least one "
            "part. catalogue (what data exists) may post the topics it names as parts, and "
            "out_of_scope and requires_analysis post none. Each answers as the raw-text door "
            "answers it after extraction: a catalogue answer or a declined answer, scoped "
            "to the one country the posted entities confirm and the sources `raw_query` "
            "names beside any topic"
        ),
    )
    analysis: Literal["none", "offer", "auto"] = Field(
        default="none",
        exclude_if=_is_no_route,
        description=(
            "whether the answer gains from Studio analysis, as the Studio router reads it: "
            "none, offer (it may) or auto (it needs it). A requires_analysis request at "
            "offer or auto, and a resolution at auto, move to Studio: the answer is "
            "declined with reason 'requires_analysis' and carries route mode auto. A "
            "resolution at offer resolves its parts as usual and carries route mode offer, "
            "so the data it asks for is answered beside the offer. A catalogue or "
            "out_of_scope request carries no route"
        ),
    )
    entities: list[ParsedEntity] | None = Field(
        default=None,
        max_length=PARSED_MAX_PART_ENTITIES,
        exclude_if=is_none,
        description=(
            "on a catalogue or declined request, the places the question names, which "
            "with a catalogue's parts' places set the answer's scope.place; a resolution "
            "request posts its places on its parts and refuses this field"
        ),
    )
    parts: list[ParsedPart] = Field(
        default_factory=list,
        max_length=PARSED_MAX_CODE_PARTS,
        description=(
            "one entry per variable ask; conjunctions pre-split by the caller. A "
            "resolution request posts at least one, a catalogue request one per topic or "
            "none, and out_of_scope and requires_analysis none. At most "
            f"{PARSED_MAX_PARTS} parts (caps.max_parts), or {PARSED_MAX_CODE_PARTS} "
            "(caps.max_code_parts) when every part names a source_code; a longer list "
            "refuses request_invalid. Parts that are byte-identical across every field "
            "collapse to one before resolution, so the response's own parts list can "
            "hold fewer entries than this list."
        ),
    )
    raw_query: str | None = Field(
        default=None,
        min_length=1,
        max_length=PARSED_MAX_RAW_QUERY_CHARS,
        description="original query text, for echo only; does not affect resolution",
    )
    user_message: str | None = Field(
        default=None,
        min_length=1,
        max_length=_PARSED_MAX_USER_MESSAGE_CHARS,
        description=(
            "the user's own message for the turn, as written. On a request of one part, "
            "the scope words it states ('bilateral', 'excluding multilateral', 'net', "
            "'gross', 'grant equivalent', 'commitments') become explicit scope entries and "
            "'total' a total intent, read in place of the part's variable_text. A request "
            "of several parts reads each part's own variable_text, so one part's words "
            "never reach another. None reads the part's variable_text"
        ),
    )
    carried_entries: list[Entry] | None = Field(
        default=None,
        max_length=_PARSED_MAX_CARRIED_ENTRIES,
        description=(
            "the scope entries earlier searches of the conversation settled, each with "
            "provenance carried, from their resolved.scope_choices. Each attaches to the "
            "parts that settle its axis, and an entry made for a concept only to a part "
            "asking for that concept. An explicit entry on the same axis wins; a carried "
            "entry a part cannot take is reported in that part's "
            "resolved.scope_choices.dropped_entries. None carries none"
        ),
    )

    @field_validator("parts")
    @classmethod
    def _uncoded_parts_capped(cls, parts: list[ParsedPart]) -> list[ParsedPart]:
        """Refuse more than `PARSED_MAX_PARTS` parts unless every part names a source
        code, which `max_length` caps at `PARSED_MAX_CODE_PARTS`."""
        uncoded = next((i for i, part in enumerate(parts) if part.source_code is None), None)
        if len(parts) > PARSED_MAX_PARTS and uncoded is not None:
            raise ValueError(
                f"a request holds at most {PARSED_MAX_PARTS} parts, or "
                f"{PARSED_MAX_CODE_PARTS} when every part names a source_code; got "
                f"{len(parts)}, and parts/{uncoded} names none"
            )
        return parts

    @model_validator(mode="after")
    def _parts_fit_kind(self) -> ParsedInput:
        """A resolution asks for at least one part and posts its places on them. A catalogue
        may post its topics as parts, and the other kinds, answered before resolution, post
        none."""
        if self.target_kind == "resolution":
            if not self.parts:
                raise ValueError("a resolution request needs at least one part")
            if self.entities is not None:
                raise ValueError("a resolution request posts its entities on its parts")
        elif self.parts and self.target_kind != "catalogue":
            raise ValueError(f"a {self.target_kind} request takes no parts")
        if len({part.unit is None for part in self.parts if part.unit or part.unit_text}) > 1:
            raise ValueError("post every part's unit as unit or every one as unit_text")
        return self

    @field_validator("carried_entries")
    @classmethod
    def _entries_carried(cls, entries: list[Entry] | None) -> list[Entry] | None:
        for i, entry in enumerate(entries or ()):
            if entry.provenance != "carried":
                raise ValueError(f"carried_entries[{i}] has provenance {entry.provenance!r}")
        return entries


_ENTITY_GROUPS_DESCRIPTION = (
    "the named group each role's entities were asked for as, keyed by entity role "
    "key. Post a prior Spec's resolved.entity_groups beside any identity derived "
    "from that Spec. A group is kept when it posts a dcid and the graph's members "
    "of that node are exactly the identity's entities on the role; any other group, "
    "including one on a role the identity binds no entity on, is dropped"
)

ResubmitEntityGroups = Annotated[
    dict[EntityRoleKey, EntityGroup] | None,
    Field(default=None, description=_ENTITY_GROUPS_DESCRIPTION),
]
"""The named groups posted beside one resubmitted identity: request context for its
roles, outside the identity and its spec_id."""


class ResubmitIdentityPayload(StrictModel):
    """One identity to re-materialise.

    Not a request input of its own: the transport that carries it is
    `ResubmitIdentityEntry` (inside a `DatasetResubmitInput`), and this model holds
    that entry's identity and its entity groups for the engine to resolve.

    `identity` is the complete definition. A no-op resubmit posts the
    `Spec.definition.identity` it received byte-for-byte. The engine derives the
    identity's StatVar members itself: from the packaged code index when it decides
    the identity, else from the graph walk the Datasets mint runs.

    `entity_groups` names the group a role's entities were asked for as. The engine
    keeps a group the graph confirms for the identity's entities on that role
    (`resubmit_request.resubmit_named_groups`).

    `populations` maps each `entities` key of `identity` that binds a population in place
    of names a caller posted (`dfo_data_tools.indexes.code_index.model.composites.TableIdentity.populations`) to that
    population. The resolver reads such a role as open within the population's members
    (`region.resubmit.resolve_spec_resubmit`). Only the engine sets it, from a composite's
    table or component identity, so it stays out of every dump; the part memo keys it by
    the dataset whose population it is (`response_cache_keys.part_memo_key`).

    `composite` is the composite identity whose table identity `identity` is
    (`dfo_data_tools.indexes.code_index.model.composites.table_identity`), when the part answers as that composite. The
    resolver mints its Spec as the composite (`spec_build.build_spec` with a
    `scope.composite.CompositeMint`). Only the engine sets it, so it stays out of every
    dump, and the part memo keys it (`response_cache_keys.part_memo_key`).

    `minted_as` is the identity the Spec is minted as when it is not `identity` itself: a
    posted identity version 2 definition, whose member query (`legacy_read_identity`) is
    `identity`, or a described stored definition (`entry.dataset_resubmit.DescribeEntry`).
    The resolver mints its Spec under it and its spec_id, and refuses an answer whose member
    query differs from it (`promote_ground.minted_answer`). Only the engine sets it, so it
    stays out of every dump, and the part memo keys it.

    `stored` marks a described dataset (`entry.dataset_resubmit.DescribeEntry`), whose id
    names every year of its window (`promote_ground.keeps_every_year`), a composite included.
    Only the engine sets it, so it stays out of every dump, and the part memo keys it.
    """

    identity: WireIdentity = Field(
        description=(
            "the complete identity. Post a prior Spec.definition.identity "
            "byte-for-byte for a no-op resubmit; change nested members, including "
            "entities.origin or entities.destination, to edit that definition"
        )
    )
    entity_groups: ResubmitEntityGroups
    populations: dict[str, InstanceOf[RolePopulation]] = Field(
        default_factory=dict,
        exclude=True,
        description=(
            "the identity's entities keys that bind a population, each read as open within "
            "the population's members; set by the engine alone"
        ),
    )
    composite: WireIdentity | None = Field(
        default=None,
        exclude=True,
        description=(
            "the composite identity whose table identity `identity` is, which the answer "
            "is minted as; set by the engine alone"
        ),
    )
    minted_as: WireIdentity | None = Field(
        default=None,
        exclude=True,
        description=(
            "the posted identity the answer is minted as, whose member query `identity` is; "
            "set by the engine alone"
        ),
    )
    stored: bool = Field(
        default=False,
        exclude=True,
        description="whether the identity is a stored dataset's; set by the engine alone",
    )


# dataset_resubmit includes one ordered entry per response part through the shared
# combiner. Every entry supplies variable_text for sentence composition. Parsed
# entries include it inside ParsedPart.


class WholeRequest(StrictModel):
    """A request for a part's whole on one axis (`scope.whole.derive_whole`)."""

    axis: Literal["provider", "donor", "recipient"] = Field(
        description="the axis the whole widens: whose spending, the donor side or the recipient side"
    )
    option_id: OptionId | None = Field(
        default=None,
        description=(
            "the option to take as the whole, one the axis offers as its whole or in its "
            "place (derived.alternatives, or a refusal's alternatives); None for the whole "
            "the axis declares"
        ),
    )

    @model_validator(mode="after")
    def _option_on_axis(self) -> WholeRequest:
        if self.option_id is not None and self.option_id.partition(":")[0] != self.axis:
            raise ValueError(f"option_id {self.option_id!r} is not an option of {self.axis!r}")
        return self


# The provenance options one Spec lists (config's max_options).
_RESUBMIT_MAX_PUBLISHERS = 500
# The warnings a restated placeholder part states again.
MAX_PLACEHOLDER_WARNINGS = 32
# The most readings of an unstated direction a `role_not_resolved` refusal offers. Two sets
# on a shape with a role on each axis give 2, three give 6, four 14. Past this the refusal
# offers none and its message stands.
MAX_DIRECTION_READINGS = 6
# An entity's identity within its part (`ParsedEntity.identity`), which a placeholder's
# choice facts name. Each must be one of its form's.
_EntityIdentity = Annotated[str, Field(min_length=1)]
# The spec_ids an origin's equivalent sources answer: one per declared dataset publishing
# its quantity, at most `MAX_EXCLUDED_DATASETS`, kept across two listings.
MAX_ORIGIN_OFFERS = 64


class OriginPublisher(StrictModel):
    """One publisher of a first answer's StatVars, as its Spec's provenance facet options
    listed it."""

    ref: IdentityString = Field(description="the provenance or dataset ref")
    label: IdentityString = Field(description="its display name")


class PartOrigin(StrictModel):
    """The answer a part was first given, before a switch to another source rebuilt it:
    the first answer's identity, the groups its roles were asked for as, its assumptions
    and what its request asked of its measure and window. The API writes it into each
    ready request that switches a part (`ResubmitIdentityEntry.origin`), and the part that
    request rebuilds carries it back (`_PartBase.origin`), so every later switch, the way
    back included, starts from the same first answer. A client posts it as received."""

    identity: WireIdentity = Field(description="the first answer's Spec.definition.identity")
    entity_groups: ResubmitEntityGroups
    assumptions: list[Assumption] = Field(
        default_factory=list,
        max_length=_RESUBMIT_MAX_ASSUMPTIONS,
        description="the first answer's assumptions, [] when it assumed nothing",
    )
    asked: PartAsked = Field(
        description="what the first answer's request asked of its measure and window"
    )
    publishers: list[OriginPublisher] = Field(
        default_factory=list,
        max_length=_RESUBMIT_MAX_PUBLISHERS,
        description=(
            "the publishers of the first answer's StatVars its Spec listed in its "
            "provenance facet_options, in their order, which a part rebuilt on one of "
            "them lists again as its same_series sources. [] when it listed none"
        ),
    )
    offers: list[Annotated[OfferedRef, Field(max_length=64)]] = Field(
        default_factory=list,
        max_length=MAX_ORIGIN_OFFERS,
        description=(
            "the spec_id each of the first answer's equivalent sources answers, as listed "
            "beside the part, a row greyed after its identity was minted included. The "
            "rebuilt part keeps this origin while the spec_id it answers, as it stands or "
            "with no provenance pin, is the origin identity's or one of these; any other "
            "answer, after an edit of the date, a place, the measure, a breakdown or the "
            "unit, makes the part its own origin. [] when the origin lists no equivalent "
            "source"
        ),
    )


class ResubmitIdentityEntry(StrictModel):
    """One part re-resolved from a single identity -- the payload
    `ResubmitIdentityPayload` carries, plus the text echo and operations every
    dataset_resubmit entry needs.
    """

    entry_kind: Literal["identity"] = Field(
        default="identity",
        description="discriminator for a single-identity dataset_resubmit entry",
    )
    variable_text: str = Field(
        min_length=1,
        description=(
            "this part's variable text, echoed back onto the rebuilt part. Holds up to "
            "caps.max_entry_variable_text_chars characters, the query cap, since a raw-text "
            "part's text is part of its query; a longer one refuses request_invalid at the "
            "engine"
        ),
    )
    identity: WireIdentity = Field(
        description=(
            "the complete identity. Post a prior Spec.definition.identity "
            "byte-for-byte for a no-op resubmit; change nested members, including "
            "entities.origin or entities.destination, to edit that definition"
        )
    )
    entity_groups: ResubmitEntityGroups
    separate: bool = Field(
        default=False,
        exclude_if=is_false,
        description=(
            "true when this part is asked beside the others to be compared with them; "
            "it is kept apart from same-shape sibling parts. False, the default, folds "
            "parts that share a shape into one set answer"
        ),
    )
    operations: list[Operation] = Field(
        default_factory=list,
        max_length=PARSED_MAX_PART_OPERATIONS,
        description=OPERATIONS_DESCRIPTION,
    )
    assumptions: list[Assumption] | None = Field(
        default=None,
        max_length=_RESUBMIT_MAX_ASSUMPTIONS,
        description=(
            "the assumptions of the part this entry rebuilds, echoed as the response "
            "gave them. For a definite part these are its assumptions. For a reading "
            "picked from a candidates part they are that part's reading_assumptions "
            "under the reading's spec_id. The rebuilt part states the echoed items that "
            "still hold, each worded from the rebuilt answer: a declared_default whose "
            "slot (binding_ref) still binds the echoed refs, an open_role whose axis the "
            "answer still reads across every member with no entity of the identity's, "
            "and a place_scope on an answer that still names no place. An item the echo "
            "lacks is not stated, since the posted identity or its edit asked for it. An "
            "edit of a defaulted slot to another value therefore drops that default, and "
            "[], the echo of a part that stated none, states none. None, the default, "
            "means the client echoes nothing, and the part states what a fresh request "
            "would: no declared default, since the posted identity binds every slot, and "
            "the open roles and place scope the answer reads. The engine cannot tell an "
            "echoed default from one the caller writes for a slot it chose itself, and "
            "states such an item while the slot binds its refs. An echo shapes only the "
            "caller's own response"
        ),
    )

    origin: PartOrigin | None = Field(
        default=None,
        exclude_if=is_none,
        description=(
            "the first answer of the part this entry switches to another source, as the "
            "API wrote it into the ready request; post it as received. The rebuilt part "
            "carries it back as its own origin, whatever its status, while its answer is "
            "one of the origin's sources: the origin's identity or one of its rows', less a "
            "provenance pin. An edit of the date, a place, the measure, a breakdown or the "
            "unit makes the rebuilt part its own origin, keeping what `asked` echoes. None, "
            "the default, makes the rebuilt part its own origin"
        ),
    )

    asked: PartAsked | None = Field(
        default=None,
        exclude_if=is_none,
        description=(
            "the asked of the part this entry rebuilds (DefinitePart.asked), echoed as the "
            "response gave it in Part.entry. A part that becomes its own origin keeps "
            "from it the datasets its request excluded, each measure value the echo reads "
            "as named or elected where the identity still holds it, and reads its window "
            "from the posted identity, latest for a latest window, as Part.entry posts a "
            "latest question's. None, the default, echoes nothing"
        ),
    )

    excluded_sources: list[str] = Field(
        default_factory=list,
        exclude_if=_is_empty_list,
        max_length=MAX_EXCLUDED_SOURCES,
        description=(
            "the excluded_sources of the part this entry rebuilds, echoed as the response "
            "gave them: the provenances its sources exclude that a declared composite reads "
            "as a component table. A scope option binding such a composite is unavailable "
            "with source_excluded, and an identity binding one is served the table it "
            "stacks on, as the part's own search served it. [], the default, excludes none"
        ),
    )
    scope_entries: list[Entry] | None = Field(
        default=None,
        max_length=_RESUBMIT_MAX_SCOPE_ENTRIES,
        description=(
            "the part's explicit and carried scope entries, one per axis: the entries of its "
            "resolved.scope_choices, with the entry on a switched axis replaced by the "
            "switch, an explicit entry whose origin names the choice, posted with that "
            "scope's base.identity as identity. An entry posted with no concept on an axis "
            "asked for a concept takes that concept, which the response's entries echo. The engine compiles them over "
            "identity and resolves the result, whose "
            "resolved.scope_choices states every choice, the entries applied and the "
            "carried entries left out. Refuses requested_option_unavailable (422) for an "
            "explicit entry this part cannot serve and conflicting_requested_options (422) "
            "for two that cannot hold together. None, the default, resolves identity as "
            "posted"
        ),
    )
    whole: WholeRequest | None = Field(
        default=None,
        description=(
            "asks for the whole of the part identity and scope_entries compile to: the "
            "same figure switched on one axis to the option that holds it, every other "
            "axis held at the part's option. The response answers the whole, and "
            "resolved.scope_choices.derived states the part beside it. Refuses "
            "requested_option_unavailable (422) at /whole where the axis offers no whole "
            "the part can take, the part already is its whole, or the whole serves fewer "
            "years than the part, and conflicting_requested_options (422) where the whole "
            "cannot hold another axis's option, each with the options that derive as "
            "alternatives. None, the default, resolves the part"
        ),
    )


class ResubmitCandidate(StrictModel):
    """One candidate identity within a `candidates` dataset_resubmit entry. The
    engine derives its StatVar members as it does for an identity entry."""

    identity: WireIdentity = Field(description="this candidate's complete identity")
    entity_groups: ResubmitEntityGroups
    assumptions: list[Assumption] | None = Field(
        default=None,
        max_length=_RESUBMIT_MAX_ASSUMPTIONS,
        description=(
            "the assumptions of the reading this candidate rebuilds, echoed as the "
            "response gave them, which are the candidates part's reading_assumptions "
            "under the reading's spec_id. The rebuilt reading's reading_assumptions "
            "entry states the echoed items that still hold, each worded from the "
            "rebuilt reading by the rule ResubmitIdentityEntry.assumptions states, and "
            "the rebuilt part's assumptions are the items every reading_assumptions "
            "list holds alike. An item the echo lacks is not stated, so an edit of a "
            "defaulted slot to another value drops that default, and [], the echo of a "
            "reading that stated none, states none. None, the default, means the client "
            "echoes nothing for this reading, which yields what a fresh request would: "
            "no declared default, since the posted identity binds every slot, and the "
            "open roles and place scope the reading reads"
        ),
    )
    asked: PartAsked | None = Field(
        default=None,
        exclude_if=is_none,
        description=(
            "what the question asked of this reading, as the candidates part's entry gives "
            "it: the datasets its source mentions excluded and each measure value's kind. "
            "The rebuilt reading's pick entry (CandidatesPart.reading_entries) and a lone "
            "surviving reading's asked keep them. None, the default, echoes nothing"
        ),
    )


RESUBMIT_MAX_CANDIDATES = 50
"""Structural ceiling of 50 candidates. The deployment-specific, environment-configurable
``SEARCH_MAX_CANDIDATES`` limit is enforced by the engine.
"""


class ResubmitCandidatesEntry(StrictModel):
    """One part re-materialised from a posted set of competing candidate
    identities, through the promote path, in posted order, always. `ordering`
    names the display rule this set already used, restated rather than
    recomputed: the order rests on the bind model's election and the availability
    reads of the first answer, which do not round-trip -- see `Ordering` and
    `outcomes.CandidateSet`. This entry carries no
    `max_candidates` field: `CandidateSet.max_candidates` on the response is
    not posted back and is always server-computed, never client-supplied.
    """

    entry_kind: Literal["candidates"] = Field(
        default="candidates",
        description="discriminator for a candidate-set dataset_resubmit entry",
    )
    variable_text: str = Field(
        min_length=1,
        description=(
            "this part's variable text, echoed back onto the rebuilt part. Holds up to "
            "caps.max_entry_variable_text_chars characters, the query cap, since a raw-text "
            "part's text is part of its query; a longer one refuses request_invalid at the "
            "engine"
        ),
    )
    ordering: Ordering = Field(
        description=(
            "how `candidates` below was ordered when this set was first produced; "
            "echoed back verbatim onto the rebuilt candidates part, never recomputed"
        )
    )
    truncated: bool = Field(
        description=(
            "echoed back verbatim onto the rebuilt candidates part -- see "
            "CandidateSet.truncated for what this flags"
        )
    )
    candidates: list[ResubmitCandidate] = Field(
        min_length=2,
        max_length=RESUBMIT_MAX_CANDIDATES,
        description=(
            "the competing candidates to re-materialise, in posted order, always -- "
            "the rebuilt CandidateSet.specs preserves this exact order. Refused "
            "request_invalid, at the engine rather than here, when the posted "
            "count exceeds this deployment's own ceiling -- readable in advance as "
            "caps.max_candidates from GET /api/search/capabilities"
        ),
    )
    excluded_sources: list[str] = Field(
        default_factory=list,
        exclude_if=_is_empty_list,
        max_length=MAX_EXCLUDED_SOURCES,
        description=(
            "the provenances the candidates part's question excluded that a declared "
            "composite reads as a component table, as its Part.entry gives them. Each "
            "candidate binding such a composite is served the table it stacks on, and each "
            "rebuilt reading's pick entry (CandidatesPart.reading_entries) posts them. [], "
            "the default, excludes none"
        ),
    )
    separate: bool = Field(
        default=False,
        exclude_if=is_false,
        description=(
            "true when this part is asked beside the others to be compared with them; "
            "it is kept apart from same-shape sibling parts. False, the default, folds "
            "parts that share a shape into one set answer"
        ),
    )
    operations: list[Operation] = Field(
        default_factory=list,
        max_length=PARSED_MAX_PART_OPERATIONS,
        description=OPERATIONS_DESCRIPTION,
    )


class ResubmitPlaceholderEntry(StrictModel):
    """One no_data or unsupported part the client already holds, posted back beside its
    siblings with no model call, so their composed sentence and fold can still be computed
    across the whole dataset. A no_data entry carrying `form` resolves again from that
    form, its reads alone deciding the refusal; a `unit_not_resolved` or
    `role_not_resolved` entry carrying `form` rebuilds its choice from the facts posted
    beside it, with no read. Any other entry, and one whose rebuild no longer holds, is
    restated as a stub. The rebuilt part states the warnings the entry carries.
    """

    entry_kind: Literal["placeholder"] = Field(
        default="placeholder", description="discriminator for a stub dataset_resubmit entry"
    )
    variable_text: str = Field(
        min_length=1,
        description=(
            "this part's variable text, echoed back onto the rebuilt part. Holds up to "
            "caps.max_entry_variable_text_chars characters, the query cap, since a raw-text "
            "part's text is part of its query; a longer one refuses request_invalid at the "
            "engine"
        ),
    )
    status: Literal["no_data", "unsupported"] = Field(
        description="which stub outcome to restate for this part"
    )
    reason: NoDataReason | None = Field(
        default=None,
        description=(
            "the NoData.reason to restate onto the rebuilt part; required when "
            "status is no_data, refused when status is unsupported"
        ),
    )
    code: str | None = Field(
        default=None,
        description=(
            "the reason, a code from the platform registry, to restate onto the "
            "rebuilt part's Unsupported.code; required when status is unsupported, "
            "refused when status is no_data"
        ),
    )
    separate: bool = Field(
        default=False,
        exclude_if=is_false,
        description=(
            "true when this part is asked beside the others to be compared with them; "
            "it is kept apart from same-shape sibling parts. False, the default, folds "
            "parts that share a shape into one set answer"
        ),
    )
    operations: list[Operation] = Field(
        default_factory=list,
        max_length=PARSED_MAX_PART_OPERATIONS,
        description=OPERATIONS_DESCRIPTION,
    )
    origin: PartOrigin | None = Field(
        default=None,
        exclude_if=is_none,
        description=(
            "the first answer a no_data part's sources mint from, which the API writes into "
            "a ready request that restates the part as a placeholder. The rebuilt part "
            "carries it back as `origin` and lists its sources again, its requests built "
            "beside this response's other parts. A client posts it as received"
        ),
    )
    excluded_sources: list[str] = Field(
        default_factory=list,
        exclude_if=_is_empty_list,
        max_length=MAX_EXCLUDED_SOURCES,
        description=(
            "the provenances the restated no_data part's sources exclude that a declared "
            "composite reads as a component table, which the rebuilt part keeps, so the "
            "requests of its sources post them again. [], the default, excludes none"
        ),
    )
    warnings: list[Warning] = Field(
        default_factory=list,
        exclude_if=_is_empty_list,
        max_length=MAX_PLACEHOLDER_WARNINGS,
        description=(
            "the warnings the restated part stated, which the rebuilt part states again "
            "unchanged, since it restates the outcome with no read. [], the default, "
            "states none"
        ),
    )
    restatement: ParsedPart | None = Field(
        default=None,
        exclude_if=is_none,
        description=(
            "the restated part's own Part.restatement, which the rebuilt part carries "
            "again unchanged, so the part stays editable as a parsed entry after a click "
            "on another part. None, the default, restates none"
        ),
    )
    form: ParsedPart | None = Field(
        default=None,
        exclude_if=is_none,
        description=(
            "the restated no_data part's resolution inputs, written by the API when the "
            "part's refusal is decided by reads alone or offers a choice. The engine resolves "
            "a read-decided part again from them with no model call, and builds a choice "
            "part's options from them and the facts below with no read. None, the default, "
            "restates the part as a stub"
        ),
    )
    bound_roles: list[EntityRoleKey] = Field(
        default_factory=list,
        exclude_if=_is_empty_list,
        max_length=len(get_args(EntityRoleKey)),
        description=(
            "for a unit_not_resolved part, the roles its places were bound on when its unit "
            "text was read, which settle a currency named beside a place. [], the default, "
            "binds none"
        ),
    )
    direction_readings: list[
        Annotated[dict[_EntityIdentity, RoleAxis], Field(max_length=PARSED_MAX_PART_ENTITIES)]
    ] = Field(
        default_factory=list,
        exclude_if=_is_empty_list,
        max_length=MAX_DIRECTION_READINGS,
        description=(
            "for a role_not_resolved part, each reading it offers of the directions its "
            "question leaves untold: each untold entity of `form`, by its identity, to one "
            "flow axis. [], the default, offers none"
        ),
    )
    untold_groups: list[
        Annotated[list[_EntityIdentity], Field(min_length=1, max_length=PARSED_MAX_PART_ENTITIES)]
    ] = Field(
        default_factory=list,
        exclude_if=_is_empty_list,
        max_length=PARSED_MAX_PART_ENTITIES,
        description=(
            "for a role_not_resolved part, the identities of `form`'s entities whose direction "
            "its question leaves untold, one list per place they name, in query order. [], the "
            "default, names none"
        ),
    )

    @model_validator(mode="after")
    def _check_status_reason_code_pairing(self) -> ResubmitPlaceholderEntry:
        if self.status == "no_data":
            if self.reason is None:
                raise ValueError("reason is required when status is no_data")
            if self.code is not None:
                raise ValueError("code must not be posted when status is no_data")
        else:
            if self.code is None:
                raise ValueError("code is required when status is unsupported")
            if self.reason is not None:
                raise ValueError("reason must not be posted when status is unsupported")
            if self.form is not None:
                raise ValueError("form must not be posted when status is unsupported")
        return self

    @model_validator(mode="after")
    def _check_choice_facts(self) -> ResubmitPlaceholderEntry:
        """Each choice fact belongs to its reason and names only `form`'s entities."""
        if self.bound_roles and self.reason != "unit_not_resolved":
            raise ValueError("bound_roles is posted only for a unit_not_resolved part")
        if (self.direction_readings or self.untold_groups) and self.reason != "role_not_resolved":
            raise ValueError(
                "direction_readings and untold_groups are posted only for a role_not_resolved part"
            )
        if self.form is None:
            if self.bound_roles or self.direction_readings or self.untold_groups:
                raise ValueError("a choice fact is posted only beside its form")
            return self
        if self.reason == "unit_not_resolved" and self.form.unit_text is None:
            raise ValueError("a unit_not_resolved part's form states its unit_text")
        if self.direction_readings and not self.untold_groups:
            raise ValueError("direction_readings are posted only beside their untold_groups")
        identities = {entity.identity for entity in self.form.entities or ()}
        named = {text for group in self.untold_groups for text in group}
        named |= {text for reading in self.direction_readings for text in reading}
        if unknown := sorted(named - identities):
            raise ValueError(f"{unknown} name no entity of form")
        return self


class ResubmitParsedEntry(StrictModel):
    """One part genuinely re-resolved through the parsed door's own per-part
    path, from a client-edited restatement of a sibling's own resolution
    inputs (`Part.restatement`) -- re-parsed, where `placeholder` only
    restates a stub. `part` already carries a required `variable_text` and
    its own `operations`, so this entry needs no separate top-level echo
    fields the way the other three kinds do. Costs one LLM bind per edit, the
    door's one entry kind that touches the LLM client at all.
    """

    entry_kind: Literal["parsed"] = Field(
        default="parsed",
        description="discriminator for a re-parsed dataset_resubmit entry",
    )
    part: ParsedPart = Field(
        description=(
            "this part's resolution inputs -- normally a prior response part's "
            "own Part.restatement, posted back verbatim or edited, and resolved "
            "through the same per-part machinery the parsed door uses"
        )
    )


ResubmitEntry = Annotated[
    ResubmitIdentityEntry
    | ResubmitCandidatesEntry
    | ResubmitPlaceholderEntry
    | ResubmitParsedEntry,
    Field(discriminator="entry_kind"),
]


class DatasetResubmitInput(StrictModel):
    """Re-resolve every part of a multi-variable result in one request, so an
    edit to one part cannot leave the other parts' composed sentence or fold
    stale (see `envelope.make_response` / `conjoin.combine_collapsed`, the
    combiner every entry kind here is routed through).

    `entries` supplies one entry per response part, in response part order;
    each entry edits against its own base, never a dataset-level one. There
    is no spec registry, so every entry carries its full identity and this
    door reads no server-side state.
    """

    kind: Literal["dataset_resubmit"] = Field(
        default="dataset_resubmit",
        description="discriminator for dataset-level re-resolution across every part",
    )
    entries: list[ResubmitEntry] = Field(
        min_length=1,
        max_length=PARSED_MAX_CODE_PARTS,
        description=(
            "one entry per response part, in response part order; a single-entry "
            "request whose entry is an identity re-resolves exactly that one part. At "
            f"most {PARSED_MAX_PARTS} entries (caps.max_parts), or "
            f"{PARSED_MAX_CODE_PARTS} (caps.max_code_parts) when no entry is a "
            "candidates entry and every parsed entry's part names a source_code, so an "
            "answer of that many code parts posts back whole as identity, placeholder and "
            "parsed entries; a longer list refuses request_invalid"
        ),
    )
    raw_query: str | None = Field(
        default=None,
        min_length=1,
        max_length=PARSED_MAX_RAW_QUERY_CHARS,
        description="original query text, for echo only; does not affect resolution",
    )

    @field_validator("entries")
    @classmethod
    def _uncoded_entries_capped(cls, entries: list[ResubmitEntry]) -> list[ResubmitEntry]:
        """Refuse more than `PARSED_MAX_PARTS` entries when one is a candidates entry,
        which promotes up to `RESUBMIT_MAX_CANDIDATES` identities, or a parsed entry whose
        part names no source code. Identity entries promote at most one identity, and a
        placeholder calls no model: its form replays within a budget of `caps.max_parts`
        forms and `caps.max_entities` entities, past which it is restated as a stub. Both
        count as coded."""
        if len(entries) <= PARSED_MAX_PARTS:
            return entries
        for i, entry in enumerate(entries):
            if isinstance(entry, ResubmitCandidatesEntry):
                reason = f"entries/{i} is a candidates entry"
            elif isinstance(entry, ResubmitParsedEntry) and entry.part.source_code is None:
                reason = f"entries/{i}/part names no source_code"
            else:
                continue
            raise ValueError(
                f"a dataset_resubmit holds at most {PARSED_MAX_PARTS} entries, or "
                f"{PARSED_MAX_CODE_PARTS} when it holds no candidates entry and every "
                f"parsed entry's part names a source_code; got {len(entries)}, and {reason}"
            )
        return entries


ResolveInput = Annotated[
    RawTextInput | ParsedInput | DatasetResubmitInput,
    Field(discriminator="kind"),
]


class ResolveOptions(StrictModel):
    """Optional resolution parameters the caller may supply."""

    include_option_coverage: bool | None = Field(
        default=None,
        description=(
            "when true, the engine probes each top-level interpretation and candidate "
            "Spec's slot_options for observation coverage (e.g. 'Kenya — 205 obs') and "
            "populates SlotOption.coverage; false/absent (the default) never fires the extra "
            "probes, so this is opt-in latency, not a hidden cost on the hot path. "
            "Delivery differs by transport, for every input kind: over SSE "
            "(Accept: text/event-stream), coverage arrives "
            "via trailing slot_options/entity_options events emitted after the "
            "response event, and the response event's own Spec.resolved.slot_options / "
            "entity_options stay coverage=null; on the buffered JSON body, coverage "
            "is embedded directly in the returned Spec. Spec.resolved.facet_options is "
            "computed whether or not this is set; over SSE with this set, it arrives "
            "in trailing facet_options events instead of the response event."
        ),
    )
    include_observations: bool | None = Field(
        default=None,
        description=(
            "when true (the default is false -- absent also means false), the engine populates "
            "Spec.resolved.observations with the resolved answer's observation values: the "
            "full series when small enough, otherwise a bounded latest-points preview. "
            "This per-spec fetch runs only after the engine commits to a definite "
            "spec, including a promoted candidate; a multi-candidate response keeps "
            "per-candidate metadata and coverage without fetching observations. Delivery mirrors "
            "include_option_coverage's transport split: over SSE, observations arrive "
            "via a trailing observations event emitted after the response event, and "
            "the response event's own Spec.resolved.observations stays null or omitted; "
            "on the buffered JSON body, observations are embedded directly in the "
            "returned Spec."
        ),
    )
    include_skills: bool | None = Field(
        default=None,
        description=(
            "when true (the default is false -- absent also means false), the engine "
            "matches every resolved Spec's bound graph nodes (its shape's structural "
            "anchors and the dcids its bound constraint slots name) and its selected "
            "provenance (facets.provenance.ref, when one provenance serves every series) "
            "against the shared skills index and populates Spec.resolved.skills with the "
            "matching skill ids: skills matched through a graph node first, "
            "nearest-attachment-first, then skills matched only through the provenance, "
            "by id; [] when nothing matched. The "
            "response's own skills map then carries every named skill's front matter "
            "once, keyed by id. When the shared skills index has not yet built a "
            "first snapshot, the response carries the skills_index_unavailable "
            "diagnostics warning instead and no Spec gets a populated skills field; "
            "when a snapshot is available but its own build may have left out a "
            "published skill or served one excluded or understated (a read stopped "
            "at a budget or bound, the build's content budget ran out before a "
            "skill's turn, or a build step failed) and some skill matched, the "
            "response carries the skills_index_incomplete diagnostics warning "
            "beside those matches; a "
            "part with no resolved spec (no_data, unsupported) carries the "
            "part-scoped skills_not_matchable warning, since it binds no graph nodes "
            "to match against."
        ),
    )
    skip_cache: bool = Field(
        default=False,
        description=(
            "when true (the default is false), the request neither reads nor writes the "
            "answer caches: the response cache, its dataset_resubmit part memo and the "
            "LLM memo, so it reads, recalls and binds as a first-time query does. The "
            "graph, SDMX, rate-table and options client caches still serve it. Any "
            "vouched user: "
            "caller (an API-key request to POST /api/search/resolve) may set it; "
            "any other caller is refused request_invalid (400) with pointer "
            "/response_options/skip_cache."
        ),
    )


class ResolveRequest(StrictModel):
    """The single request type for the Search resolve endpoint."""

    schema_version: Literal[1] = Field(
        default=SCHEMA_VERSION,
        description="contract version the caller targets",
    )
    _validate_schema_version = field_validator("schema_version", mode="before")(
        require_schema_version_int
    )
    input: ResolveInput = Field(description="tagged union; kind discriminates")
    response_options: ResolveOptions | None = Field(
        default=None, description="optional resolution options"
    )
