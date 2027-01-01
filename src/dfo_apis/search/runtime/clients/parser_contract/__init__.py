"""The parser contract: what a raw query reads as, and how it reaches the parsed door.

The fine-tuned parser and the Gemini fallback both produce a `Target`, which `to_parsed` maps onto
`ParsedInput`. The models copy `parser.target` in search-ft, descriptions verbatim since a model
reads them. A test fails when their schema differs from the committed `schema.json`.
"""

import copy
import json
from collections.abc import Iterable, Sequence
from importlib import resources
from typing import Annotated, Any, Literal, Self, get_args

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ModelWrapValidatorHandler,
    PrivateAttr,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_core import ErrorDetails, PydanticCustomError

from dfo_apis.search.models.request import PARSED_MAX_PART_DATES, ParsedInput

SCHEMA_FILE = "schema.json"
PROMPT_FILE = "prompt.md"

TargetKind = Literal["resolution", "catalogue", "out_of_scope", "requires_analysis"]
PART_KINDS: tuple[TargetKind, ...] = ("resolution", "catalogue")
Analysis = Literal["none", "helpful", "needed"]
STUDIO_ROUTES: dict[Analysis, str] = {
    "none": "none",
    "helpful": "offer",
    "needed": "auto",
}
Side = Literal["origin", "destination"]
MemberAxis = Literal["origin", "destination", "place"]
MEMBER_AXES: tuple[MemberAxis, ...] = get_args(MemberAxis)
DateKind = Literal["point", "range", "latest", "recent"]
QuantityForm = Literal["per_person", "per_head_base", "per_area", "rate", "share"]
YEAR_PATTERN = r"^(19|20)\d{2}$"
BASE_FORMS: tuple[QuantityForm, ...] = ("rate", "share")
SCALE_FORMS: tuple[QuantityForm, ...] = ("per_head_base",)
# The upper bound is the cap on `ParsedPart.source_code`.
CODE_CHARS = "A-Za-z0-9._-"
CODE_PATTERN = rf"^[A-Za-z0-9][{CODE_CHARS}]*$"
CODE_MIN_LENGTH = 2
CODE_MAX_LENGTH = 64
PURPOSE_PATTERN = r"^\d{3}(\d{2})?$"


def _refused(reason: str) -> PydanticCustomError:
    """A rule refusal. A live client raises it as `LLMOutputInvalid`, which no memo stores."""
    return PydanticCustomError("contract_refusal", "{reason}", {"reason": reason})


class TargetEntity(BaseModel):
    """A place, region, group or organisation the query names."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(
        min_length=1,
        description="The place as the query writes it, with spelling fixed and no "
        "renaming: an acronym stays an acronym and a former name stays as written. "
        "A demonym becomes its place ('Italian aid' gives 'Italy'), and a "
        "non-English name its English name ('Timor Oriental' becomes 'East "
        "Timor', 'Afrique de l'Est' becomes 'East Africa'). A region stays a region. "
        "A place named only inside an event anchor ('since the Gulf war in "
        "Kuwait') is not an entity. "
        "A country group or aggregate is a place under its usual name ('world' is "
        "'World', 'the G7 average' is 'G7'); a donor agency keeps its own name "
        "('JICA'). A group named with a noun for its members keeps that noun as "
        "written ('EU member states', 'DAC countries', 'African countries'), and "
        "a bare group name stays bare ('EU', 'Africa'). An organisation's acronym or name in another language becomes "
        "the English one ('FMI' is 'IMF', 'Banco Mundial' is 'World Bank'). A person and a class of people ('voters') are never entities.",
    )
    role: Side | None = Field(
        default=None,
        description="Set when the measure is a flow of money or a debt between two "
        "sides. origin gives, lends or is repaid; destination receives, borrows or "
        "owes. A word that sets the side wins ('to', 'from', 'by' for a giver); "
        "otherwise the place takes its usual side: a donor country or multilateral "
        "body gives, any other place receives; a donor named with its aid "
        "('Dutch ODA', also as a share of GNI) is origin. A country's debt, debt "
        "ratio or debt service makes it destination, also when 'paid by' it. A "
        "multilateral body "
        "a donor contributes to is destination; one that disburses or channels "
        "money is origin. Null for trade and for measures that are not flows "
        "('population of Chad', 'exports to Peru').",
    )
    excluded: bool = Field(
        default=False,
        description="True when the query leaves the place out, as Nigeria in 'aid to "
        "Africa except Nigeria' or 'not counting Nigeria'.",
    )


class TargetDate(BaseModel):
    """A time the query names."""

    model_config = ConfigDict(extra="forbid")

    kind: DateKind = Field(
        description="point: one year. range: a span of years, which may be open at "
        "one end, as in 'since 2015'. latest: the most recent value. recent: a span "
        "counted back from the current year, as in 'the last decade' or 'sur "
        "cinq ans'. A well-known event gives its year ('since the financial crisis' "
        "starts in 2008, 'after the Arab Spring' in 2011), and a leader's term its "
        "years. 'During' or 'in' an event gives its span: a range for one that ran "
        "over several years ('during the Iraq war' is 2003 to 2011), a point for "
        "a one-year event. A vague anchor ('since the reforms') gives no date."
    )
    start: str | None = Field(
        default=None,
        pattern=YEAR_PATTERN,
        description="The first year of a range, or the year of a point, as four "
        "digits. Null for an open start, latest and recent. Abbreviated years are "
        "written out: '2003-07' and '2016/17' are ranges 2003 to 2007 and 2016 to "
        "2017, 'FY19' is 2019, 'the eighties' is 1980 to 1989. A range written "
        "backwards ('from 2019 to 2009') is put in order, start before end.",
    )
    end: str | None = Field(
        default=None,
        pattern=YEAR_PATTERN,
        description="The last year of a range, or the year of a point, as four "
        "digits. Null for an open end, latest and recent.",
    )
    years: int | None = Field(
        default=None,
        ge=1,
        description="For recent, the number of years: 10 for 'the last decade'. Null otherwise.",
    )

    @model_validator(mode="after")
    def _range_runs_forward(self) -> Self:
        if self.start is not None and self.end is not None and self.end < self.start:
            msg = f"the range ends in {self.end}, before its start in {self.start}"
            raise _refused(msg)
        return self


class TargetUnit(BaseModel):
    """The currency and prices the query asks a measure in."""

    model_config = ConfigDict(extra="forbid")

    currency: str | None = Field(
        default=None,
        pattern=r"^([A-Z]{3}|local)$",
        description="The currency as an ISO 4217 code: 'EUR' for 'euros', 'USD' for "
        "'US dollars'. A currency named without its country takes the code of the "
        "country the query names ('birr' for Ethiopia is 'ETB'). 'PPP' for "
        "purchasing power parity and international dollars. 'local' for each place's "
        "own currency, as in 'local currency' or 'national currency'. When a "
        "comparison names one currency word for two countries, each country is its "
        "own part with its own code. Null when the query names none.",
    )
    prices: Literal["current", "constant"] | None = Field(
        default=None,
        description="current for nominal prices, constant for real prices ('in real "
        "terms', 'inflation-adjusted'). Null when the query names neither.",
    )
    base_year: int | None = Field(
        default=None,
        ge=1900,
        le=2100,
        description="The base year of constant prices, as in '2015 US dollars' or "
        "'constant 2020 prices'. Null when the query names none, as in 'real "
        "dollars'; never the year of the data.",
    )


class TargetQuantity(BaseModel):
    """The form a measure takes when it is not a plain amount or count."""

    model_config = ConfigDict(extra="forbid")

    form: QuantityForm = Field(
        description="per_person: per capita or per person. per_head_base: per a "
        "number of people or events ('per 1,000 live births'). per_area: per square "
        "km or density. rate: a ratio of one quantity to another, as in 'debt to "
        "GDP' or 'relative to GNI'. share: a part of a whole, as in '% of GDP', "
        "'proportion of ODA', 'as a fraction of GDP' or 'contribution to GDP', "
        "also when only a filter names it ('countries where tax revenue is under "
        "8% of GDP')."
    )
    base: str | None = Field(
        default=None,
        min_length=1,
        description="For rate and share, the English name of the quantity divided "
        "by, with its adjectives and without place or possessive: 'GDP' in 'debt to "
        "GDP', 'overall budget' in 'share of ODA in France's overall budget'. Null "
        "when the query names none.",
    )
    scale: int | None = Field(
        default=None,
        ge=2,
        description="For per_head_base, the count it is per: 1000 for 'per 1,000'. "
        "Null if unstated.",
    )

    @model_validator(mode="after")
    def _fields_fit_form(self) -> Self:
        if self.base is not None and self.form not in BASE_FORMS:
            msg = f"a base belongs to {' or '.join(BASE_FORMS)}, not {self.form}"
            raise _refused(msg)
        if self.scale is not None and self.form not in SCALE_FORMS:
            msg = f"a scale belongs to {' or '.join(SCALE_FORMS)}, not {self.form}"
            raise _refused(msg)
        return self


class TargetSource(BaseModel):
    """A source the query names as where the data comes from."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(
        min_length=1,
        description="One name per source the query names as where the data comes "
        "from ('CRS data', 'according to the WHO'), including a raw dataset id "
        "('WB.WDI' is 'WDI'): a dataset's standard "
        "abbreviation without its publisher ('CRS' for 'OECD Creditor Reporting "
        "System' or 'SNPC', 'IDS', 'WEO'), else its usual English name, also "
        "when the query writes it in another language. An "
        "organisation, donor agency or donor group giving the money is an origin "
        "entity instead ('DAC donors', 'KfW'). A country group is a place, and a "
        "scheme, facility or method a qualifier, never a source.",
    )
    exclude: bool = Field(
        default=False,
        description="True when the query asks to leave this source out, as in 'excluding the CRS'.",
    )


class TargetPart(BaseModel):
    """One measure the query asks for."""

    model_config = ConfigDict(extra="forbid")

    measure: str | None = Field(
        default=None,
        min_length=1,
        description="The measure in the query's words, in plain English, starting "
        "lower case unless with a name, keeping words such as 'per capita', '%' or "
        "'real' ('GDP per capita') and what the money is for. Set quantity and unit "
        "as well when the query signals them. A part split as a money-flow share "
        "(M26) names only its numerator; its base is the sibling part's measure. "
        "Leave out places, dates, sources, "
        "currency, the bodies giving, receiving or channelling the money, wrappers "
        "such as 'data on' or a trailing 'statistics', direction words after a "
        "flow ('aid given' is 'aid'), thresholds, and PPP, which is a currency. A "
        "measure the query implies with a verb becomes a noun ('how much does Peru "
        "spend on roads' is 'road spending'). Expand informal shorthand with one "
        "clear meaning ('gov' is 'government', 'hh' is 'household', '&' is 'and') "
        "and keep standard acronyms (GDP, GNI, ODA, FDI, IMF), in English ('AOD' "
        "is 'ODA'). Keep the query's own noun and hyphenation ('defence spend' "
        "stays 'defence spend'). A '/' before a divisor is a rate; between "
        "alternatives it is 'or'; between two separate indicators it makes two "
        "parts.",
    )
    code: str | None = Field(
        default=None,
        min_length=CODE_MIN_LENGTH,
        max_length=CODE_MAX_LENGTH,
        pattern=CODE_PATTERN,
        description="A publisher's indicator code the query writes, such as "
        "DT.TDS.DEGG.CD, copied exactly as written. Null when the query writes "
        "none. Never infer a code, explain one or turn one into a measure. A part "
        "with a code needs a measure only when the query also names it in words "
        "('debt service DT.TDS.DEGG.CD'); the measure then holds those words "
        "without the code.",
    )
    unit: TargetUnit | None = Field(
        default=None,
        description="The currency and prices the query asks this measure in. Null "
        "when the query names neither.",
    )
    quantity: TargetQuantity | None = Field(
        default=None,
        description="The form the measure asks for, when its words name one. Null "
        "for a plain amount or count ('debt', 'aid', 'how many'), and for 'X rate' "
        "('poverty rate') unless the query names what it is per or relative to.",
    )
    sources: list[TargetSource] = Field(
        default_factory=list,
        description="The sources the query names for this measure's data. Empty "
        "when it names none.",
    )
    qualifiers: list[str] = Field(
        default_factory=list,
        description="Phrases that act on this measure without changing which "
        "measure it is: rankings ('top 5 donors', 'le plus'), 'total', changes "
        "('drop', 'did it fall'), forecasts, thresholds ('above 2% of GNI'), "
        "inclusion or exclusion filters with any negation ('excluding loans', 'not "
        "including grants'), and the schemes, facilities and methods a figure is "
        "read under ('Atlas method'). Copy each verbatim in the query's language, "
        "lower case at the start, with a list under one leading word as one phrase. "
        "Leave out places, dates, units, sources, breakdowns, frequency ('annual'), requests to compare places or follow a "
        "series over time, 'average', question marks, and chat ('thanks', 'quick "
        "question').",
    )
    purpose: list[Annotated[str, Field(pattern=PURPOSE_PATTERN)]] = Field(
        default_factory=list,
        description="The OECD CRS purpose codes the query writes as numbers, copied as "
        "written: three digits for a sector ('151'), five for a purpose ('15110'). A "
        "three- or five-digit number is one when the query asks about aid or "
        "development finance (aid, ODA, grants, loans, disbursements, commitments, CRS) "
        "or calls it a purpose, sector or CRS code. Never a year, an amount ('500 "
        "million'), a count or rank ('top 100 recipients'), a threshold ('over 500'), "
        "a number named as another code ('type of finance 110', 'channel 41000'), or a "
        "number in a query not about aid. The number, the words naming it ('purpose "
        "code', 'sector') and its name ('15110 public sector policy') stay out of the "
        "measure and the qualifiers. Empty when the query writes none.",
    )
    members: list[MemberAxis] = Field(
        default_factory=list,
        description="The axes on which the answer gives one value per member. Empty "
        "when the part asks for one figure: a total, sum or average over a set ('total "
        "ODA from DAC donors', 'average GDP of African countries'), or one place's own "
        "series, even under a superlative ('Kenya's highest debt since 2000'). A bare "
        "group name lists nothing ('Africa's GDP', 'aid to the EU', 'DAC'). Otherwise "
        "set the axis of a set the query names by its members, with a plural member "
        "noun or plural group acronym ('GDP of African countries', 'DAC donors', "
        "'LDCs', 'low income countries'), or asks to rank, filter, count or list "
        "('which', 'each', 'by'). origin: each giver, lender or creditor ('top 5 donors "
        "to Liberia', 'which donors fund health in Malawi', 'how many donors', 'by "
        "donor'). destination: each receiver, borrower or debtor ('top recipients of US "
        "aid', 'which countries received the most aid', 'aid to LDCs'). place: each "
        "country of a group or region on a measure that is not a flow ('rank the G20 by "
        "investment share', 'GDP of African countries'). Countries on a flow take the "
        "side their verb names, else the side no place of the part fills. A split by "
        "sector, age or another dimension that is not a place is a breakdown.",
    )
    breakdowns: list[str] = Field(
        default_factory=list,
        description="The dimensions the query splits this measure by, lower case, "
        "in the query's order and without 'by': 'by age group' gives 'age group', "
        "'by sex and wealth quintile' gives 'sex' and 'wealth quintile'. 'by donor' "
        "and 'by country' go to members. Empty when it names none.",
    )
    entities: list[TargetEntity] = Field(
        default_factory=list,
        description="This measure's own places, only when the query pairs places "
        "with measures differently ('aid to Kenya and GDP of Uganda'). They replace "
        "the top-level entities for this part, so when every part has its own, a "
        "place shared by all of them goes on each part ('Japan to Laos in 2010 and "
        "to Nepal in 2015' gives Japan origin on both parts) and none sits at the "
        "top. Never repeat a top-level entity.",
    )
    dates: list[TargetDate] = Field(
        default_factory=list,
        description="This measure's own dates, only when the query pairs dates with "
        "measures differently: each place with its own year is its own part with "
        "the same measure ('Germany in 2015 and Japan in 2020'). Never repeat a "
        "top-level date.",
    )

    @field_validator("qualifiers", "breakdowns")
    @classmethod
    def _phrases_hold_text(cls, phrases: list[str]) -> list[str]:
        if any(not phrase for phrase in phrases):
            msg = "a qualifier or breakdown is empty"
            raise _refused(msg)
        return phrases

    @model_validator(mode="after")
    def _names_measure_or_code(self) -> Self:
        if self.measure is None and self.code is None:
            msg = "a part names a measure, a code or both"
            raise _refused(msg)
        return self


class Target(BaseModel):
    """What a statistical search query asks for."""

    model_config = ConfigDict(extra="forbid")

    kind: TargetKind = Field(
        description="resolution: asks for data on at least one measure or topic. "
        "catalogue: asks what data exists ('What data do you have on Chad?'), "
        "also on a topic ('what data do you have on health in Kenya', with a part "
        "for health). requires_analysis: asks for advice or an argument "
        "and names no data. out_of_scope: asks for no statistic about a place, "
        "population, economy or flow of money, or a statistic outside development, "
        "economics, finance and social data (football scores, pet counts); asks "
        "for a poem, story or other "
        "creative text, or only for help; or rests on a prejudiced premise about a "
        "group of people, even when a measure could be read into it. A data "
        "question phrased as a question ('who lends the most to Asia') is "
        "resolution."
    )
    parts: list[TargetPart] = Field(
        default_factory=list,
        description="One part per measure or topic the query asks for, also when "
        "it compares two measures ('arms sales versus aid'), and per pairing of a "
        "measure with its own places or dates. A catalogue answer has one part per "
        "topic it names, or none. Empty for out_of_scope and requires_analysis.",
    )
    entities: list[TargetEntity] = Field(
        default_factory=list,
        description="Each place, region or group the query names, including "
        "income groups, regions and aggregates ('Nordic countries', 'world'), "
        "and each organisation giving the money. Each side of a comparison is its "
        "own entity: 'rich or poor countries' is two, never merged. 'Global', "
        "'worldwide' and 'world' as scope words ('global GDP') name World. List "
        "them in the order the query names them, a bloc's excluded members after "
        "the bloc. An ISO3 code in any case names its country ('ken' is Kenya). "
        "Only places the query names. They apply to every part without its own.",
    )
    dates: list[TargetDate] = Field(
        default_factory=list,
        description="Each time the query names, past or future. Empty when it names "
        "none. Do not infer one. They apply to every part without its own.",
    )
    analysis: Analysis = Field(
        default="none",
        description="none: the data answers the query. helpful: the query asks for "
        "data and compares ('versus', 'than', 'compared to'), ranks ('top donors to "
        "Liberia', 'which country ... most'), asks for a change between periods "
        "or a cut, asks whether a value changed ('did it shrink'), asks which "
        "countries pass a threshold, or asks for a trend ('trends', 'over time', "
        "'how has X changed'); a bare date range ('since 2015') is none. needed: "
        "the query asks why, what effect, what to do, or whether something is sustainable "
        "or has worked ('has budget support to Rwanda improved service delivery', "
        "'is Egypt's debt sustainable'); asks what will happen ('will the "
        "coalition hold', 'growth outlook for China', 'predict', 'likely to'); or "
        "asks for an argument or an opinion ('write an essay', 'make the case', "
        "'do you think', 'advise'). A published forecast is data: 'GDP forecast "
        "2027' and 'IMF projections' are none, with the forecast word as a "
        "qualifier. Always none for out_of_scope and needed for requires_analysis.",
    )

    @model_validator(mode="before")
    @classmethod
    def _analysis_defaults_to_kind(cls, data: Any) -> Any:
        if (
            isinstance(data, dict)
            and data.get("kind") == "requires_analysis"
            and "analysis" not in data
        ):
            return {**data, "analysis": "needed"}
        return data

    _unread: tuple[str, ...] = PrivateAttr(default=())

    @property
    def unread(self) -> tuple[str, ...]:
        """Words of dropped malformed fields that no part has, for the answer to say it does not
        apply them.
        """
        return self._unread

    @model_validator(mode="wrap")
    @classmethod
    def _drops_malformed_fields(cls, data: Any, handler: ModelWrapValidatorHandler[Self]) -> Self:
        """Drop the fields that break a rule, so one bad field does not lose the reading."""
        if not isinstance(data, dict):
            return handler(data)
        unread: list[str] = []
        while True:
            try:
                target = handler(data)
            except ValidationError as exc:
                if (kept := _without_malformed(data, exc.errors(), unread)) is None:
                    raise
                data = kept
            else:
                target._unread = tuple(dict.fromkeys(unread))  # noqa: SLF001 - the class's own instance
                return target

    @model_validator(mode="after")
    def _analysis_fits_kind(self) -> Self:
        if self.kind == "requires_analysis" and self.analysis != "needed":
            msg = f"a requires_analysis answer needs analysis, not {self.analysis}"
            raise _refused(msg)
        return self

    @model_validator(mode="after")
    def _parts_match_kind(self) -> Self:
        if self.kind == "resolution" and not self.parts:
            msg = "a resolution names at least one part"
            raise _refused(msg)
        if self.kind not in PART_KINDS and self.parts:
            msg = f"a {self.kind} answer has no parts"
            raise _refused(msg)
        return self

    @model_validator(mode="after")
    def _catalogue_lists_no_members(self) -> Self:
        if self.kind == "catalogue" and any(part.members for part in self.parts):
            msg = "a catalogue part lists no members"
            raise _refused(msg)
        return self

    @model_validator(mode="after")
    def _repeated_scopes_move_to_the_parts(self) -> Self:
        """Move top-level scopes onto the parts when a part repeats one.

        A part's non-empty list replaces the top-level one, so the top-level list moves to the parts
        with none. It stays, to be refused, if that would lose an entry.
        """
        if self.kind != "resolution":
            return self
        part_places = [{entity.text for entity in part.entities} for part in self.parts]
        places = {entity.text for entity in self.entities}
        if any(places & texts for texts in part_places):
            if any(not texts for texts in part_places):
                self.parts = [
                    part if part.entities else part.model_copy(update={"entities": self.entities})
                    for part in self.parts
                ]
                self.entities = []
            elif places <= set().union(*part_places):
                self.entities = []
        if any(date in self.dates for part in self.parts for date in part.dates):
            if any(not part.dates for part in self.parts):
                self.parts = [
                    part if part.dates else part.model_copy(update={"dates": self.dates})
                    for part in self.parts
                ]
                self.dates = []
            elif all(any(date in part.dates for part in self.parts) for date in self.dates):
                self.dates = []
        return self

    @model_validator(mode="after")
    def _scopes_are_unambiguous(self) -> Self:
        """Refuse a catalogue part that repeats a top-level entry, and top-level lists no part uses."""
        places = {entity.text for entity in self.entities}
        for part in self.parts:
            if repeated := sorted(places & {entity.text for entity in part.entities}):
                msg = f"part {part.measure!r} repeats top-level entities {repeated}"
                raise _refused(msg)
            if any(date in self.dates for date in part.dates):
                msg = f"part {part.measure!r} repeats a top-level date"
                raise _refused(msg)
        if self.parts and self.entities and all(p.entities for p in self.parts):
            msg = "every part has its own entities, so the top-level ones apply to none"
            raise _refused(msg)
        if self.parts and self.dates and all(p.dates for p in self.parts):
            msg = "every part has its own dates, so the top-level ones apply to none"
            raise _refused(msg)
        return self


_NARROWING_LISTS = {
    "purpose": "{}",
    "qualifiers": "{}",
    "dates": "{}",
    "sources": "{}",
    "breakdowns": "by {}",
    "members": "by {}",
}


def _without_malformed(
    data: dict[str, Any], errors: Sequence[ErrorDetails], unread: list[str]
) -> dict[str, Any] | None:
    """`data` without the fields `errors` name, or None where one cannot be dropped safely.

    A dropped field's words become qualifiers of its part, so the answer says what it does not
    apply.
    """
    data = copy.deepcopy(data)
    parts = data.get("parts")
    parts = parts if isinstance(parts, list) else []
    dated = {i for i, part in enumerate(parts) if isinstance(part, dict) and part.get("dates")}
    drops: dict[tuple[int | None, str, int | str | None], None] = {}
    for error in errors:
        match error["loc"]:
            case ("dates", *at):
                drops[None, "dates", at[0] if at else None] = None
            case ("parts", int(i)) if isinstance(parts[i], dict):
                drops[i, "", None] = None
            case ("parts", int(_), "sources", int(_), "exclude", *_):
                return None
            case ("parts", int(i), "measure" | "code" as field, *_):
                drops[i, field, None] = None
            case ("parts", int(i), "unit" | "quantity" as field, *at):
                drops[i, field, str(at[0]) if at else None] = None
            case ("parts", int(i), str(field), *at) if field in _NARROWING_LISTS:
                drops[i, field, at[0] if at else None] = None
            case _:
                return None
    said: list[tuple[int, list[str]]] = []
    # The last entry of a list first, so the other positions stay valid.
    for i, field, at in sorted(drops, key=lambda drop: str(drop[2]).zfill(6), reverse=True):
        if i is None:
            words = _taken(data, field, at)
            undated = [n for n, part in enumerate(parts) if isinstance(part, dict)]
            undated = [n for n in undated if not parts[n].get("dates")]
            said += [(n, words) for n in undated]
            unread += [] if undated else words
        elif field == "quantity":
            said.append((i, _formless(parts[i], None if at is None else str(at))))
        elif field:
            part = parts[i]
            words = _taken(part, field, at)
            if field == "code" and words and not part.get("measure"):
                part["measure"] = words[0]
            else:
                said.append((i, [_NARROWING_LISTS.get(field, "{}").format(w) for w in words]))
    # Every dropped value has left its part by now, so the rest has the right shape.
    for i, words in said:
        _qualify(parts[i], words)
    if data.get("dates") and any(not parts[i].get("dates") for i in dated):
        return None
    for i in sorted((i for i, field, _ in drops if i is not None and not field), reverse=True):
        unread += [word for value in parts.pop(i).values() for word in _words(value)]
    return data


def _formless(part: dict[str, Any], at: str | None) -> list[str]:
    """Drop the malformed member `at` of a quantity, or the whole quantity when no form is left,
    returning its words.
    """
    quantity = part.get("quantity")
    if isinstance(quantity, dict) and (form := quantity.get("form")) in get_args(QuantityForm):
        at = at or ("base" if quantity.get("base") and form not in BASE_FORMS else "scale")
        value = quantity.pop(at, None)
        if at == "scale" and isinstance(value, str) and value.isdecimal():
            value = int(value)
        match at, value:
            case "scale", 100 if form == "share":
                return []
            case "scale", int(scale):
                return [f"per {scale:,}"]
            case _, value:
                return _words(value)
    part.pop("quantity", None)
    if not isinstance(quantity, dict):
        return _words(quantity)
    form, base = (" ".join(_words(quantity.get(name))) for name in ("form", "base"))
    form = form.replace("_", " ")
    if form and base:
        return [f"{form} of {base}"]
    return [form or f"relative to {base}"] if form or base else []


def _taken(holder: dict[str, Any], field: str, at: int | str | None) -> list[str]:
    held = holder.get(field)
    if isinstance(held, list) and isinstance(at, int):
        return _words(held.pop(at))
    if isinstance(held, dict) and at in held:
        return _words(held.pop(at))
    if isinstance(held, list) and any(isinstance(entry, str) and entry for entry in held):
        # An empty entry breaks a rule of the list.
        holder[field] = [entry for entry in held if entry]
        return []
    return _words(holder.pop(field, None))


def _words(value: Any) -> list[str]:
    match value:
        case None | bool() | "":
            return []
        case {"name": str(name), "exclude": True}:
            return [f"excluding {name}"] if name else []
        case {"name": str(name)} | {"text": str(name)}:
            return [name] if name else []
        case {"kind": kind, **date}:
            years = [str(year).lstrip("0") for k in ("start", "end") if (year := date.get(k))]
            return [" to ".join(dict.fromkeys(years)) or str(kind)]
        case {"form": form, **quantity}:
            base = quantity.get("base")
            return [str(form).replace("_", " ") + (f" of {base}" if base else "")]
        case dict():
            return [word for held in value.values() for word in _words(held)]
        case list():
            return [word for held in value for word in _words(held)]
    return [str(value)]


def _qualify(part: dict[str, Any], words: Iterable[str]) -> None:
    held = part.get("qualifiers") or []
    said = " ".join(map(str, (part.get("measure"), *(part.get("purpose") or ()), *held)))
    said_words = set(said.casefold().split())
    part["qualifiers"] = [*held, *(w for w in words if not said_words >= {*w.casefold().split()})]


def part_scopes(target: Target) -> list[tuple[list[TargetEntity], list[TargetDate]]]:
    """Each part's entities and dates; a non-empty part list replaces the top-level one."""
    return [(part.entities or target.entities, part.dates or target.dates) for part in target.parts]


def door_unit(unit: TargetUnit | None) -> dict[str, Any] | None:
    """`unit` as the door takes it. A base year belongs to constant prices only."""
    if unit is None:
        return None
    if unit.prices == "current":
        unit = unit.model_copy(update={"base_year": None})
    return unit.model_dump(exclude_none=True) or None


def door_date(date: TargetDate) -> dict[str, Any] | None:
    """`date` as a door `dates` entry, or None when it states no year or count."""
    match date.kind:
        case "latest":
            return {"kind": "latest"}
        case "recent":
            return None if date.years is None else {"kind": "recent", "years": date.years}
        case "point":
            year = date.start or date.end
            return None if year is None else {"kind": "point", "start": int(year)}
        case "range":
            bounds = {k: int(v) for k, v in {"start": date.start, "end": date.end}.items() if v}
            return {"kind": "range", **bounds} if bounds else None


def door_dates(dates: list[TargetDate]) -> list[dict[str, Any]]:
    """`dates` as door entries within the door's cap.

    Over the cap, the earliest points and ranges fold into one range, leaving the window the door
    reads unchanged and a future year separate, so its forecast survives.
    """
    entries = [entry for entry in map(door_date, dates) if entry]
    if len(entries) <= PARSED_MAX_PART_DATES:
        return entries
    bounded = [entry for entry in entries if entry["kind"] in ("point", "range")]
    if not bounded:
        return list({json.dumps(entry, sort_keys=True): entry for entry in entries}.values())
    recent = [entry for entry in entries if entry["kind"] == "recent"]
    bounded.sort(key=_last_year)
    room = max(PARSED_MAX_PART_DATES - len(recent) - 1, 0)
    early, late = bounded[: len(bounded) - room], bounded[len(bounded) - room :]
    return [*_folded(early), *late, *recent]


def _last_year(entry: dict[str, Any]) -> float:
    if entry["kind"] == "point":
        return entry["start"]
    return entry.get("end", float("inf"))


def _folded(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if len(entries) <= 1:
        return entries
    # A point posts its year as `start` alone, and it bounds the window at both ends.
    starts = [entry["start"] for entry in entries if "start" in entry]
    ends = [
        entry["start"] if entry["kind"] == "point" else entry["end"]
        for entry in entries
        if entry["kind"] == "point" or "end" in entry
    ]
    folded: dict[str, Any] = {"kind": "range"}
    if starts:
        folded["start"] = min(starts)
    if ends:
        folded["end"] = max(ends)
    return [folded]


# The role word the door's lexicon reads back to each side.
SIDE_ROLE_TEXT: dict[Side, str] = {"origin": "from", "destination": "to"}


def _door_entity(entity: TargetEntity, *, members: bool = False) -> dict[str, Any]:
    posted: dict[str, Any] = {"text": entity.text}
    if entity.role is not None:
        posted["role_text"] = SIDE_ROLE_TEXT[entity.role]
    posted["members"] = members
    if entity.excluded:
        posted["excluded"] = True
    return posted


def _folded_entities(posted: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Fold mentions of one place on one side into one entity, asking for members if any mention
    does, since the door refuses a mix.
    """
    folded: dict[tuple[Any, ...], dict[str, Any]] = {}
    for entity in posted:
        key = (entity["text"], entity.get("role_text"), entity.get("excluded", False))
        if key not in folded:
            folded[key] = dict(entity)
        elif entity.get("members"):
            folded[key]["members"] = True
    return list(folded.values())


def names_axis(entity: TargetEntity) -> bool:
    """Whether the entity's text is an axis word such as "destination", which names no place."""
    return entity.text in MEMBER_AXES


def _door_members(
    entities: list[TargetEntity], members: list[MemberAxis]
) -> tuple[list[dict[str, Any]], list[Side]]:
    """A part's door entities and `open_roles`.

    A listed side that no included entity binds is an open role; the door refuses an open role an
    entity binds.
    """
    posted = _folded_entities(
        [
            _door_entity(e, members=(e.role or "place") in members and not e.excluded)
            for e in entities
        ]
    )
    bound = {e.role for e in entities if not e.excluded}
    open_roles = [a for a in members if a != "place" and a not in bound]
    return posted, open_roles


def to_parsed(target: Target, *, query: str) -> ParsedInput:
    """Raises:
    pydantic.ValidationError: the door refuses the request, as when it exceeds its caps.
    """
    return ParsedInput.model_validate(door_request(target, query=query))


def door_request(target: Target, *, query: str) -> dict[str, Any]:
    """`target` as an unvalidated parsed-door body, so a caller can clamp it first.

    Fields at their defaults are left out. Every entity posts `members`, true or false, so the
    reading and not the words decides whether the door lists a set.
    """
    body: dict[str, Any] = {"kind": "parsed", "raw_query": query, "user_message": query}
    if target.analysis != "none":
        body["analysis"] = STUDIO_ROUTES[target.analysis]
    if target.kind != "resolution":
        body["target_kind"] = target.kind
        if target.entities:
            body["entities"] = [_door_entity(e) for e in target.entities]
    if target.parts:
        body["parts"] = [
            _door_part(part, entities=entities, dates=dates)
            for part, (entities, dates) in zip(target.parts, part_scopes(target), strict=True)
        ]
    return body


def _door_part(
    part: TargetPart, *, entities: list[TargetEntity], dates: list[TargetDate]
) -> dict[str, Any]:
    posted: dict[str, Any] = {"variable_text": part.measure or part.code}
    if part.code is not None:
        posted["source_code"] = part.code
    door_entities, open_roles = _door_members(entities, part.members)
    if door_entities:
        posted["entities"] = door_entities
    if open_roles:
        posted["open_roles"] = open_roles
    if entries := door_dates(dates):
        posted["dates"] = entries
    if unit := door_unit(part.unit):
        posted["unit"] = unit
    if part.quantity is not None:
        posted["quantity"] = part.quantity.model_dump(exclude_none=True)
    if part.sources:
        posted["sources"] = [
            {"text": s.name, "polarity": "exclude" if s.exclude else "include"}
            for s in part.sources
        ]
    if part.qualifiers:
        posted["qualifiers"] = part.qualifiers
    if part.purpose:
        posted["purpose_codes"] = list(dict.fromkeys(part.purpose))
    if part.breakdowns:
        posted["breakdowns"] = part.breakdowns
    return posted


def _read(name: str) -> str:
    return resources.files(__package__).joinpath(name).read_text(encoding="utf-8")


PROMPT = _read(PROMPT_FILE)
MESSAGE_TEMPLATE = "The current year is {year}.\n\n{query}"


def exported_schema() -> dict[str, Any]:
    return json.loads(_read(SCHEMA_FILE))


def fallback_message(query: str, *, year: int) -> str:
    return MESSAGE_TEMPLATE.format(year=year, query=json.dumps(query, ensure_ascii=False))
