from __future__ import annotations

import hashlib
import json
import logging
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError, field_validator

from dfo_apis.search.models.doors.request import MAX_FORECAST_TARGET_YEAR, Operation
from dfo_apis.search.models.terms.grammar import HeldKind, TimeWindow
from dfo_apis.search.models.terms.scope_window import scope_window_settings
from dfo_apis.search.models.terms.vocab import OperationAxis, OperationVerb
from dfo_apis.search.reading.matches.qualifier_lookup import (
    all_normalized_text_ranges,
    names_plain_name,
    normalize,
    slot_noun_named,
)
from dfo_apis.search.reading.matches.quantity import query_normalisation
from dfo_apis.search.reading.words.extracted_date import ExtractedDate
from dfo_apis.search.reading.words.function_words import (
    FUNCTION_WORDS,
    JOINING_PREPOSITIONS,
    JOINING_WORDS,
    RESTRICTING_PREPOSITIONS,
)
from dfo_apis.search.reading.words.role_text import Party, span_starts
from dfo_apis.search.reading.words.unit_lexicon import MAX_YEAR, MIN_YEAR
from dfo_apis.search.reading.words.unit_text import names_price_basis, names_unit_request
from dfo_apis.search.runtime.clients.llm_clients import schema_digest
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.extraction_store import AGREEMENT_SAMPLES
from dfo_data_tools.indexes.entity_resolution.pack.pack import is_organisation_name, is_stored_name
from dfo_data_tools.indexes.source_facts.held_back import HELD_KINDS
from dfo_data_tools.platform.telemetry.trace import get_trace_id
from dfo_data_tools.platform.vocabulary.roles import role_axis_for_text

logger = logging.getLogger(__name__)


ExtractionKind = Literal["resolution", "catalogue", "out_of_scope", "requires_analysis"]


_ENTITY_TEXT_DESCRIPTION = (
    "Place name in ENGLISH, translated from the query's own language if needed "
    '(e.g. "España" → "Spain", "Deutschland" → "Germany", "Kenia" → "Kenya"). A name '
    'with a bracketed qualifier is one place, kept whole ("Asia (DAC)").'
)


_ENTITY_SPAN_DESCRIPTION = (
    "The verbatim query substring naming this place, copied character-for-character "
    "from the query text exactly as written (not translated, not normalised). Null "
    "only when the place is named exclusively through translation and no substring "
    "of the query names it directly."
)


_ENTITY_MEMBERS_DESCRIPTION = (
    "True when the query asks about the members of a named region or group, each in "
    'its own right ("African countries", "countries in Africa", "each Sub-Saharan '
    'country", "EU member states"). False when it asks about the region or group as '
    'one place ("Africa", "Africa as a whole", "the EU"), and for a single place. '
    '`text` stays the name of the region or group either way ("Africa").'
)


_ENTITY_VARIABLES_DESCRIPTION = (
    "Zero-based indices into `variables` of the measures this place scopes. Empty when it "
    'scopes every measure: "Danish grants and Mexico\'s inflation" gives Denmark [0] and '
    'Mexico [1], and "aid and GDP of Kenya" gives Kenya [].'
)


_ENTITY_CUE_DESCRIPTION = (
    "The query's own words that state this place's role, copied verbatim and untranslated: "
    'a preposition, verb or case ending ("from", "to", "funds", "received by", "owed to"), '
    'the place with its possessive marker ("Mexico\'s"), or a national adjective, which is '
    'its own cue ("Danish"). A verb between two places is the cue of each: "owes" for both '
    'Kenya and China in "Kenya owes China". Null when the wording states no role for this place.'
)


_ENTITY_ROLE_DESCRIPTION = (
    "This place's party in the flow or debt the query names, as `cue` states it: "
    '"source" gives or lends, "recipient" receives, "creditor" is owed a debt or its '
    'repayments, "debtor" owes or repays it. A possessive or a national adjective names the '
    "place whose own flow or debt the measure is, so the role follows the measure: "
    '"Danish grants" make Denmark the source and "Mexico\'s debt" Mexico the debtor. '
    '"Kenya owes China" makes Kenya the debtor and China the creditor. Null '
    "when `cue` is null. NEVER infer a role from world knowledge about who typically funds "
    'or receives: "ODA Kenya Norway" is null for BOTH places, even though Norway is '
    "typically a donor and Kenya a recipient."
)


def _drop_closed_marker(schema: dict[str, JsonValue]) -> None:
    """Keep `extra="forbid"` out of the response schema. google-genai supports
    ``additionalProperties`` only on Vertex, and recorded fixtures are keyed by the schema
    without it."""
    schema.pop("additionalProperties", None)


class ExtractedEntity(BaseModel):
    """One named place, region or group the query mentions."""

    # Unknown fields raise, so a reading or test that names a field the schema lacks fails
    # instead of yielding an undirected place.
    model_config = ConfigDict(extra="forbid", json_schema_extra=_drop_closed_marker)
    # The class docstring enters the response schema (`model_json_schema`), so notes on the
    # fields stay comments. Gemini generates fields in declaration order, so a place's
    # measures are fixed before its role and its cue is written before the role. `extract`
    # drops a role with no cue (`_ground_roles`), which is the guard against a role supplied
    # from world knowledge, and reads a role whose cue is absent from the query
    # (`cue_grounded`) off the measure. `variables` are positions in
    # `Extraction.variables`, which Gemini generates before `entities`. An empty list scopes
    # every measure (`scoped_measures`), as it does for a one-measure query and for a reading
    # recorded without the field. `members` states the reading of a region or group, its
    # members each in their right or the set as one place.
    text: str = Field(description=_ENTITY_TEXT_DESCRIPTION)
    span: str | None = Field(default=None, description=_ENTITY_SPAN_DESCRIPTION)
    variables: list[int] = Field(default_factory=list, description=_ENTITY_VARIABLES_DESCRIPTION)
    cue: str | None = Field(default=None, description=_ENTITY_CUE_DESCRIPTION)
    role: Party | None = Field(default=None, description=_ENTITY_ROLE_DESCRIPTION)
    members: bool = Field(default=False, description=_ENTITY_MEMBERS_DESCRIPTION)

    @field_validator("span")
    @classmethod
    def _read_a_blank_span_as_none(cls, span: str | None) -> str | None:
        """A blank span names no words of the query, so it reads as none."""
        return span if span is None or span.strip() else None


class ExtractedOperation(BaseModel):
    """Something the query asks to be done with one measure beyond showing it.

    Search answers with the measure's data and carries the operation on its part.
    """

    verb: OperationVerb = Field(description="What the query asks to be done with the measure.")
    variable: int = Field(
        description="Zero-based index into `variables` of the measure the operation works on."
    )
    phrase: str = Field(
        description=(
            "The query's own words for the operation, copied verbatim; when they are not "
            "contiguous, join the pieces with a space."
        )
    )
    over: OperationAxis | None = Field(
        default=None,
        description=(
            "The axis the operation runs across, as the verb examples in the instructions "
            "show. Null when the operation works on the series as a whole, as growth, "
            "explain, forecast and report do."
        ),
    )


@dataclass(frozen=True)
class TrailingSpan:
    """A span of `years` counted back from now ("the last five years"). It ends at the newest
    year with data, up to `stale_years` before the named calendar span."""

    years: int
    stale_years: int

    def settled(self, newest: int, *, floor: int | None = None) -> TimeWindow:
        """The range the span settles on once its data's newest year is `newest`: the
        `years` years ending there, starting no earlier than `floor`, so it can span fewer years.
        Every settlement of a trailing span reads this rule (`facets.trailing.settle_trailing`,
        `retrieval.whole_reading.whole_reading`)."""
        start = newest - self.years + 1
        if floor is not None:
            start = max(start, floor)
        return TimeWindow(start_year=start, end_year=newest)


@dataclass(frozen=True)
class DateRequest:
    """A date window or a request for the latest year present in facets.

    `window` contains the requested years. A trailing request ("the last
    five years") also includes `trailing`. Its `window` covers the named calendar years,
    but the newest year with data in the admitted observation groups can be up to
    `TrailingSpan.stale_years` earlier. Use `judged` to check availability for a group or
    shape, so a group that ended before `window` is judged against the requested span.
    Member confirmation, unit selection and facet admission check every possible span
    (`read_window`). The answer reads and states the range ending with the newest year
    with data (`facets.trailing.settle_trailing`).

    `reads_held` has the kinds of excluded year the request may serve, which its read
    serves (`read`) until the answer settles which of them its window includes
    (`facets.filters.settled_opt_in`): every kind for a window the request's words close,
    a point or a range with an end year, and the posted `include` for a resubmitted
    identity. It survives narrowing (`facets.convertibility.narrowed_request`), so a
    narrowed window settles again. `window.include` is the settled opt-in, the one the
    request's identity includes, and is not copied from one request to another.

    `posted_opt_in` marks a resubmitted range whose posted `include` stands as it was
    posted, regardless of the runs in its window, so Search answers under the posted spec_id
    and a stored identity keeps resolving once its partial year completes. A window
    narrowed from it (`facets.convertibility.narrowed_request`) settles again.
    """

    window: TimeWindow | None
    latest: bool
    trailing: TrailingSpan | None = None
    reads_held: frozenset[HeldKind] = frozenset()
    posted_opt_in: bool = False

    def __post_init__(self) -> None:
        # A request includes exactly one of `window` or `latest`.
        if self.window is not None and self.latest:
            raise ValueError("DateRequest: set either window or latest=True, not both")
        if self.trailing is not None and (
            self.window is None
            or self.window.start_year is None
            or self.window.end_year is None
            or self.trailing.years < 1
            or self.window.end_year - self.window.start_year + 1 != self.trailing.years
        ):
            raise ValueError("DateRequest: a trailing span needs a window of its years")
        if self.reads_held and (self.window is None or self.trailing is not None):
            raise ValueError("DateRequest: only a window that does not trail reads held years")
        if self.posted_opt_in and (self.window is None or self.trailing is not None):
            raise ValueError("DateRequest: only a window that does not trail posts an opt-in")

    @property
    def read(self) -> TimeWindow | None:
        """The window a read of this request reads: `window`, opting in to the excluded
        years `reads_held` names."""
        if not self.reads_held or self.window is None:
            return self.window
        return self.window.model_copy(update={"include": sorted(self.reads_held)})

    @property
    def judged(self) -> DateRequest:
        """The years used to check data availability: for a trailing
        span, `window` widened back by its `stale_years`, the years its newest year may lie
        in. Otherwise the request itself."""
        if self.trailing is None:
            return self
        assert self.window is not None and self.window.start_year is not None
        return DateRequest(
            window=TimeWindow(
                start_year=self.window.start_year - self.trailing.stale_years,
                end_year=self.window.end_year,
            ),
            latest=False,
        )


def read_window(date_request: DateRequest | None) -> TimeWindow | None:
    """The years a read confirming an answer's members reads for `date_request`: for a
    trailing span, every span of its count ending in its judged years (`DateRequest.judged`),
    the judged years widened back by `TrailingSpan.years - 1`. Otherwise the window it reads
    (`DateRequest.read`). None for a latest or dateless request."""
    if date_request is None or date_request.trailing is None:
        return None if date_request is None else date_request.read
    judged = date_request.judged.window
    assert judged is not None and judged.start_year is not None
    return TimeWindow(
        start_year=judged.start_year - (date_request.trailing.years - 1),
        end_year=judged.end_year,
    )


def _parse_year(s: str | None) -> int | None:
    if not s:
        return None
    try:
        return int(str(s)[:4])
    except (ValueError, TypeError):
        return None


def dates_to_request(dates: list[ExtractedDate]) -> DateRequest | None:
    """Combine extracted dates. Bounds take precedence over `latest`.

    A lone span counted back from now (`ExtractedDate.trailing_years`) yields a trailing
    request over the calendar years its words cover (`DateRequest.trailing`). Any other
    window with an end year reads every excluded year until the answer settles its opt-in
    (`DateRequest.reads_held`). Return
    `None` when no date bound parses and no `latest` entry exists.
    """
    if not dates:
        return None
    bounded = [d for d in dates if d.kind != "latest"]
    if len(bounded) == 1 and (trailing := _trailing_request(bounded[0])) is not None:
        return trailing
    starts: list[int] = []
    ends: list[int] = []
    has_latest = False
    for d in dates:
        if d.kind == "latest":
            has_latest = True
            continue
        s = _parse_year(d.start)
        e = _parse_year(d.end)
        if d.kind == "point":
            y = s if s is not None else e
            if y is not None:
                starts.append(y)
                ends.append(y)
        else:  # range
            if s is not None:
                starts.append(s)
            if e is not None:
                ends.append(e)
    if starts or ends:
        return DateRequest(
            window=TimeWindow(
                start_year=min(starts) if starts else None,
                end_year=max(ends) if ends else None,
            ),
            latest=False,
            reads_held=HELD_KINDS if ends else frozenset(),
        )
    if has_latest:
        return DateRequest(window=None, latest=True)
    return None


def _trailing_request(extracted: ExtractedDate) -> DateRequest | None:
    """The trailing request for a span counted back from now, or None for any other date."""
    start, end = _parse_year(extracted.start), _parse_year(extracted.end)
    if extracted.trailing_years is None or start is None or end is None:
        return None
    return DateRequest(
        window=TimeWindow(start_year=start, end_year=end),
        latest=False,
        trailing=TrailingSpan(
            years=extracted.trailing_years,
            stale_years=scope_window_settings().trailing_stale_years,
        ),
    )


def extract_version(system: str, schema: type[BaseModel]) -> str:
    """Hash the system prompt and the response schema the model answers in."""
    document = {"system": system, "schema": schema_digest(schema)}
    canonical = json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _char_script(char: str) -> str | None:
    """Return the first word of the Unicode character name, or `None` if unnamed."""
    try:
        name = unicodedata.name(char)
    except ValueError:
        return None
    first_word = name.split(" ", 1)[0]
    return first_word or None


# A piece of an operation phrase in a script without word spaces matches the query as a
# substring (`occurs_in`). Keep this list explicit and independent of Unicode data.
# "KATAKANA-HIRAGANA" names the marks both kana share, the long-vowel mark of "ドナー"
# among them, and "IDEOGRAPHIC" the iteration mark of "国々".
_NON_DELIMITED_SCRIPTS = frozenset(
    {
        "CJK",
        "HIRAGANA",
        "IDEOGRAPHIC",
        "KATAKANA",
        "KATAKANA-HIRAGANA",
        "THAI",
        "LAO",
        "KHMER",
        "MYANMAR",
        "TIBETAN",
    }
)


def _in_unspaced_script(char: str) -> bool:
    """Whether `char` belongs to a script written without word spaces."""
    return _char_script(char) in _NON_DELIMITED_SCRIPTS


def _modifies_measure_word(
    span_ranges: list[tuple[int, int]],
    normalized_query: str,
    variables: list[str],
) -> bool:
    """Whether a span is followed, after whitespace only, by a variable word.

    Any variable word qualifies. Words of one character or less are skipped.
    """
    measure_words = {
        word for variable in variables for word in normalize(variable).split() if len(word) > 1
    }
    if not measure_words:
        return False
    for _start, end in span_ranges:
        cursor = end
        while cursor < len(normalized_query) and normalized_query[cursor].isspace():
            cursor += 1
        for word in measure_words:
            if not normalized_query.startswith(word, cursor):
                continue
            after = cursor + len(word)
            if after == len(normalized_query) or normalized_query[after].isspace():
                return True
    return False


def grounding_form(text: str) -> str:
    """`text` folded as `occurs_in` folds it, a typographic apostrophe read as a plain
    one and whitespace collapsed."""
    return " ".join(_folded(text.replace("\u2019", "'")).split())


def cue_grounded(entity: ExtractedEntity, query: str) -> bool:
    """Whether `query` has `entity`'s cue as whole words (`_end_of_whole_occurrence`), or
    at an occurrence of the place's span that it contains or touches on either side
    with no space between, all in one folded form (`grounding_form`).

    A case ending or particle joined to the place grounds there, written alone ("sta"
    after "Norja" in "Norjasta", "'ya" after "Kenya" in "Kenya'ya", "から" after "ケニア")
    or with the place ("케냐로" for "케냐" in "케냐로의"). A word inside another word
    grounds nowhere else, so "to" does not ground in "Togo aid". Only a grounded cue
    states a direction (`extraction_prep._states_direction`) or credits words to the qualifier
    trim (`_applied_phrases`). A role whose cue the model misquoted is read off the
    measure.
    """
    return cue_grounded_in_form(entity, grounding_form(query))


def cue_grounded_in_form(entity: ExtractedEntity, text: str) -> bool:
    """`cue_grounded` for a query already folded by `grounding_form` into `text`, so a
    request that asks it of many entities folds the query once."""
    folded = grounding_form(entity.cue or "")
    if not folded:
        return False
    if _end_of_whole_occurrence(folded, text, 0) is not None:
        return True
    place = grounding_form(entity.span or "")
    if not place:
        return False
    places = [(at, at + len(place)) for at in _occurrences(place, text)]
    for cue_start in _occurrences(folded, text):
        cue_end = cue_start + len(folded)
        for place_start, place_end in places:
            touches = cue_end == place_start or cue_start == place_end
            holds = cue_start <= place_start and place_end <= cue_end
            if touches or holds:
                return True
    return False


def _occurrences(piece: str, text: str) -> list[int]:
    """The start of every occurrence of `piece` in `text`, overlapping ones included."""
    starts: list[int] = []
    at = text.find(piece)
    while at >= 0:
        starts.append(at)
        at = text.find(piece, at + 1)
    return starts


def cue_is_its_span(entity: ExtractedEntity) -> bool:
    """Whether `entity`'s cue is the query's words for the place, its span.

    Where the span differs from the name, the cue is a national adjective ("French" for
    France) or the name inflected in the query's language ("Norjasta" for Norway), which
    names the place and reads its role off the measure. Where the span is the name, the
    cue is the bare name ("Norway" in "Norway give to the UN"), which reads the role off
    the measure too.
    """
    return bool(entity.span and entity.cue) and normalize(entity.cue) == normalize(entity.span)


type EntityOrigin = Literal["model", "named_organisation"]


def ground_roles(
    query: str,
    entities: list[ExtractedEntity],
    variables: list[str],
    *,
    origin: EntityOrigin = "model",
) -> list[ExtractedEntity]:
    """`entities` with each lender's role supplied (`_lends_the_measure`) and each role
    with a null or blank cue dropped.

    An organisation named immediately before a measure word, as "IMF" in "IMF
    credit outstanding Argentina", is the source with its words as cue, whatever role
    the model gave it. A role the model cites no words for reads as world knowledge, so
    the place does not keep any role. A role whose cue is absent from the query (`cue_grounded`)
    stays, read off the measure: the model misquotes the cue of a role the query states
    ("to" for China in "how much does Kenya owe China"). The warning log includes the trace
    id alone. Query-derived text appears only in the matching debug log. Each entity also
    logs one INFO line, with no query text, of how its role settled (`_log_entity_role`).
    `origin` says who produced `entities`: the extraction model (`model`), or the raw-text
    pass that adds the organisations the query names and the model did not
    (`named_organisation`, `extraction_prep._with_organisations`).
    """
    normalized_query = normalize(query)
    folded_query = grounding_form(query)
    grounded: list[ExtractedEntity] = []
    for index, entity in enumerate(entities):
        if _lends_the_measure(normalized_query, entity, variables):
            cue = (entity.span or entity.text).strip()
            kept = entity.model_copy(update={"role": "source", "cue": cue})
        elif entity.role is None or (entity.cue or "").strip():
            kept = entity
        else:
            trace_id = get_trace_id()
            logger.warning(
                "extract: dropping a role with no cue; trace_id=%s",
                trace_id,
            )
            logger.debug(
                "extract: dropped role detail trace_id=%s text=%r cue=%r",
                trace_id,
                entity.text,
                entity.cue,
            )
            kept = entity.model_copy(update={"role": None, "cue": None})
        _log_entity_role(
            entity,
            kept,
            origin=origin,
            index=index,
            count=len(entities),
            folded_query=folded_query,
        )
        grounded.append(kept)
    return grounded


def _log_entity_role(
    returned: ExtractedEntity,
    kept: ExtractedEntity,
    *,
    origin: EntityOrigin,
    index: int,
    count: int,
    folded_query: str,
) -> None:
    """Log one INFO line for an entity `ground_roles` settled, as `json_fields` an
    operator reads in Cloud Logging (`event` is `extract_entity_role`). The line has no
    query text.

    `origin` is `model` for an entity the extraction model returned and
    `named_organisation` for one the raw-text pass added, which the model never returned,
    so a count of model omissions filters on `origin="model"`. `origin_index` and
    `origin_count` are the entity's position and the number of entities in the one
    `ground_roles` call, which has the entities of that origin alone. `variables`
    lists the entity's measures as positions in the call's `variables`: the model's
    variables clamped to the admitted ones for `model`, the extraction's variables for
    `named_organisation`. `model_role` is the role the entity came with (null when none),
    `cue_present` whether it cites a cue, `cue_held` whether the query has that cue
    (`cue_grounded_in_form`), and `final_role` the role it keeps (null when none). The
    three ways a place loses its direction read off it: no `model_role`, a `model_role`
    with no `cue_present`, and a `model_role` whose `final_role` is null for either. A
    `cue_present` role with no `cue_held` keeps its role, read off the measure.
    """
    cue_present = bool((returned.cue or "").strip())
    logger.info(
        "extract: entity role origin=%s origin_index=%d origin_count=%d model_role=%s "
        "cue_present=%s final_role=%s",
        origin,
        index,
        count,
        returned.role,
        cue_present,
        kept.role,
        extra={
            "json_fields": {
                "event": "extract_entity_role",
                "origin": origin,
                "origin_index": index,
                "origin_count": count,
                "model_role": returned.role,
                "cue_present": cue_present,
                "cue_held": cue_present and cue_grounded_in_form(returned, folded_query),
                "variables": list(returned.variables),
                "final_role": kept.role,
            }
        },
    )


def scoped_measures(entity: ExtractedEntity, variables: Sequence[str]) -> frozenset[str]:
    """The stripped `variables` whose measures `entity` scopes (`ExtractedEntity.variables`),
    every measure when it names none. The indices are the ones `extract` leaves
    (`_entities_on_admitted_measures`), each inside `variables`."""
    named = frozenset(variables[i].strip() for i in entity.variables)
    return named or frozenset(variable.strip() for variable in variables)


def _lends_the_measure(
    normalized_query: str, entity: ExtractedEntity, variables: list[str]
) -> bool:
    """Whether `entity` is an organisation (`dfo_data_tools.indexes.entity_resolution.pack.pack.is_organisation_name`)
    whose words in the query stand straight before a measure word (`_modifies_measure_word`):
    "IMF credit outstanding", "World Bank IDA concessional flows". A country's name there
    states no direction ("Kenya aid" is usually aid to Kenya), so only an organisation
    qualifies."""
    if not is_organisation_name(entity.text):
        return False
    ranges = all_normalized_text_ranges((entity.span or entity.text).strip(), normalized_query)
    return bool(ranges) and _modifies_measure_word(ranges, normalized_query, variables)


def dedupe_stripped(values: Sequence[str]) -> list[str]:
    """Strip values and deduplicate them in first-seen order."""
    return list(dict.fromkeys(v.strip() for v in values))


def variables_under_cap(variables: Sequence[str]) -> frozenset[str]:
    """The stripped distinct variables, in first-seen order, that fit under the cap."""
    return frozenset(dedupe_stripped(variables)[: settings().max_variables])


def variables_clamped_to_cap(variables: Sequence[str]) -> tuple[list[str], list[int]]:
    """`variables` with every occurrence of an admitted variable (`variables_under_cap`)
    kept, and the positions in `variables` of the occurrences that survive. The position
    of an occurrence in the first list is its index in the second."""
    admitted = variables_under_cap(variables)
    positions = [i for i, v in enumerate(variables) if v.strip() in admitted]
    return [variables[i] for i in positions], positions


def span_occurrences(query: str, span: str) -> list[re.Match[str]]:
    """Each whole occurrence of `span` in `query`, casing aside, in query order."""
    if not span:
        return []
    return list(re.finditer(rf"(?<!\w){re.escape(span)}(?!\w)", query, flags=re.IGNORECASE))


def stored_name_from(query: str, occurrence: re.Match[str], *, reach: int) -> str | None:
    """The longest stretch of `query` that starts at `occurrence`, runs at most `reach`
    word tokens past it and is a name the entity pack stores, `None` where none is."""
    after = list(WORD_RE.finditer(query, occurrence.end()))[:reach]
    for word in reversed(after):
        name = query[occurrence.start() : word.end()]
        if is_stored_name(name):
            return name
    return None


def variable_preceding(phrase: str, variables: Sequence[str], normalized_query: str) -> int | None:
    """Return the target variable index, or `None` when it is uncertain.

    One variable is always the target. Otherwise, the phrase and every variable
    must occur verbatim in the normalised query. Choose the nearest variable that
    ends before the phrase. An unlocated variable or absent predecessor returns
    `None`, leaving the phrase in `dropped_qualifiers`.
    """
    if len(variables) == 1:
        return 0
    phrase_ranges = all_normalized_text_ranges(phrase, normalized_query)
    if not phrase_ranges:
        return None
    phrase_start = phrase_ranges[0][0]
    target: int | None = None
    best_end = -1
    for position, variable in enumerate(variables):
        variable_ranges = all_normalized_text_ranges(variable, normalized_query)
        if not variable_ranges:
            return None
        for _start, end in variable_ranges:
            if end <= phrase_start and end > best_end:
                best_end = end
                target = position
    return target


# A non-resolution query that names a measure resolves, so the measure is shown. One
# in-scope measure makes the query in scope, so text in the query cannot decline a data
# question. An off-topic measure resolves no_data.
KINDS_THAT_YIELD_TO_A_MEASURE: frozenset[ExtractionKind] = frozenset(
    {"requires_analysis", "catalogue", "out_of_scope"}
)


MAX_OPERATIONS = 8
"""Operations kept per query, in the model's order. Later ones are discarded, like
any other operation `_admit_operations` rejects."""


WORD_RE = re.compile(r"\w+")


PREPOSITIONS = JOINING_PREPOSITIONS | RESTRICTING_PREPOSITIONS


def casefolded_words(text: str) -> list[str]:
    """The casefolded words of `text`, in order."""
    return [word.casefold() for word in WORD_RE.findall(text)]


# What may sit between two words of one span: whitespace and hyphens ("under-5").
# Any other mark, such as a comma or colon, ends the span.
_SPAN_GAP_RE = re.compile(r"[\s-]+")


def _non_joining_words(text: str) -> list[str]:
    """The casefolded words of `text` other than joining words, in order."""
    return [word for word in casefolded_words(text) if word not in JOINING_WORDS]


def query_span_for(query: str, variable: str) -> str | None:
    """The query's wording of `variable` when the model only reordered it.

    The span's words other than joining words are exactly the variable's, each as often
    and no other, in a different order; only whitespace or a hyphen separates two of its
    words. The shortest such span wins, then the first. `None` when the variable has
    fewer than two such words or no span qualifies.
    """
    wanted_words = _non_joining_words(variable)
    wanted = Counter(wanted_words)
    if wanted.total() < 2:
        return None
    tokens = [(m.group().casefold(), m.start(), m.end()) for m in WORD_RE.finditer(query)]
    best: tuple[int, int] | None = None
    for first in range(len(tokens)):
        if tokens[first][0] not in wanted:
            continue
        seen: Counter[str] = Counter()
        for last in range(first, len(tokens)):
            if last > first and not _SPAN_GAP_RE.fullmatch(
                query[tokens[last - 1][2] : tokens[last][1]]
            ):
                break
            word = tokens[last][0]
            if word in JOINING_WORDS:
                continue
            seen[word] += 1
            if seen[word] > wanted[word]:
                break
            if seen == wanted:
                if best is None or last - first < best[1] - best[0]:
                    best = (first, last)
                break
    if best is None:
        return None
    span = query[tokens[best[0]][1] : tokens[best[1]][2]]
    return None if _non_joining_words(span) == wanted_words else span


# A unit phrase opens with one of these: "in euros", "at constant prices". A currency or
# price-basis word elsewhere names the measure ("current account balance", "real interest
# rate", "exchange rate of the euro"), and the measure-qualifier reading reads a bare price
# basis ("real GDP") from the variable and the query.
_UNIT_PHRASE_OPENERS = frozenset({"in", "at"})


# Words identifying the currency of denomination, issue, ownership or borrowing: the currency
# after them picks the amount ("debt denominated in euros", "bonds issued in euros"), and
# converting the total would answer a different measure.
_DENOMINATION_WORDS = frozenset(
    {"denominated", "issued", "held", "borrowed", "owed", "lent", "payable"}
)


# Words that join a phrase to more of the measure: "remittances in dollars and euros".
_CONJUNCTIONS = frozenset({"and", "or"})


# The quantity forms (`quantity.query_normalisation`) of a measure that divides one
# quantity by another, which no unit request converts.
_DIVIDING_FORMS = frozenset({"rate", "share"})


_VARIABLE_WORD_RE = re.compile(r"\S+")


# Separators beside a word of a variable: "euros," before a year, "(2020)".
_YEAR_EDGE_PUNCTUATION = ",;:()"


def peeled_variable(variable: str) -> tuple[str, list[str]]:
    """`variable` without its unit phrases, and those phrases in order.

    A unit phrase is the longest run of words from an opener (`_UNIT_PHRASE_OPENERS`) to the
    variable's end, the next opener or a function word that the unit binder reads as one
    request (`unit.bind.names_unit_request`): "GDP in euros per capita" is "GDP per capita"
    and "in euros", and "aid in real terms" is "aid" and "in real terms". A run cut short
    of a word the binder cannot read ("in current US$") is no unit phrase. A run has one
    opener, so each phrase binds independently: in "GDP in euros in 2020" the phrase is "in
    euros", and the binder never reads the observation year as the base year of a
    constant-price euro. "at 2015 prices in euros" is two phrases that bind as one request.
    A run also ends before a year, and the function words before it, when the words before
    the year already bind and name no price basis (`unit.bind.names_price_basis`): "in
    euros 2020", "in euros, 2020" and "in euros for 2020" are the phrase "in euros" and a
    year the variable keeps, while "in 2020 euros", "in constant 2015 US dollars", "at 2015
    prices" and "in euros, constant 2015" each keep their year as the base year. A phrase
    drops the separator a cut leaves at its end. The phrase's price basis also reaches the
    measure collapse, which reads the query text as well as the variable.

    A run after a denomination word (`_DENOMINATION_WORDS`) names the amount it counts, and
    a run beside a conjunction ("in dollars and euros", "in real terms and in euros") is
    part of a longer phrase, which peeling would leave as "remittances and euros" or "ODA
    and". Neither is a unit phrase. A variable keeps every phrase when only function words
    are left, so every variable keeps a measure, and when its phrases together bind as no
    one request. A variable that divides (`_DIVIDING_FORMS`) has no unit phrase: a share
    or a rate is in no currency, so the currency in "share of public debt denominated in US
    dollars" names the debt it counts and the one in "exchange rate in euros" names the
    rate.
    """
    if query_normalisation(variable, strong=True) & _DIVIDING_FORMS:
        return variable, []
    words = list(_VARIABLE_WORD_RE.finditer(variable))
    folded = [word.group().casefold() for word in words]

    def text(start: int, end: int) -> str:
        return variable[words[start].start() : words[end - 1].end()]

    def ends_before_year(start: int, k: int) -> bool:
        year = folded[k].strip(_YEAR_EDGE_PUNCTUATION)
        return (
            len(year) == 4
            and year.isdigit()
            and MIN_YEAR <= int(year) <= MAX_YEAR
            and names_unit_request(text(start, k))
            and not names_price_basis(text(start, k))
        )

    def stands_alone(start: int, end: int) -> bool:
        before = folded[start - 1] if start else None
        after = folded[end] if end < len(words) else None
        return before not in _DENOMINATION_WORDS | _CONJUNCTIONS and after not in _CONJUNCTIONS

    spans: list[tuple[int, int]] = []
    i = 0
    while i < len(words):
        if folded[i] in _UNIT_PHRASE_OPENERS:
            next_opener = next(
                (j for j in range(i + 1, len(words)) if folded[j] in _UNIT_PHRASE_OPENERS),
                len(words),
            )
            cut = next(
                (k for k in range(i + 1, next_opener) if ends_before_year(i, k)), next_opener
            )
            while cut - 1 > i and folded[cut - 1] in FUNCTION_WORDS:
                cut -= 1
            end = next(
                (
                    j
                    for j in range(cut, i + 1, -1)
                    if (j in (cut, len(words)) or folded[j] in FUNCTION_WORDS)
                    and names_unit_request(text(i, j))
                ),
                None,
            )
            if end is not None and stands_alone(i, end):
                spans.append((i, end))
                i = end
                continue
        i += 1
    removed = {k for start, end in spans for k in range(start, end)}
    kept = [word.group() for k, word in enumerate(words) if k not in removed]
    phrases = [text(start, end).rstrip(_YEAR_EDGE_PUNCTUATION) for start, end in spans]
    if (
        not phrases
        or all(word.casefold() in FUNCTION_WORDS for word in kept)
        or not names_unit_request(" ".join(phrases))
    ):
        return variable, []
    return " ".join(kept), phrases


def _folded(text: str) -> str:
    """`text` in the one form `occurs_in` compares a phrase and a query in: NFKC, then
    casefolded. Halfwidth katakana, fullwidth Latin and fullwidth digits fold to their
    ordinary forms, so a fullwidth "TOP5" equals "top5"."""
    return unicodedata.normalize("NFKC", text).casefold()


def _in_spaced_word(char: str) -> bool:
    """Whether `char` is a word character of a script that puts spaces between words: a
    letter, a digit or "_" outside the unspaced scripts.

    Hangul is written with spaces, so a Korean piece matches whole words only: "상위 5"
    is absent from "상위 5개 공여국", where a counter is attached to the numeral.
    """
    return (char.isalnum() or char == "_") and not _in_unspaced_script(char)


# A word, included across each "." or "," that sits between two digits: "10,000", "2.5",
# "1.5bn". `_edge_cuts_a_word` refuses a cut at exactly such a separator, so a piece
# has every separator that would cut it.
_PIECE_RE = re.compile(r"\w+(?:(?<=\d)[.,](?=\d)\w+)*")


def _phrase_pieces(phrase: str) -> list[str]:
    """The folded pieces (`_folded`) `occurs_in` looks for, in order.

    A space-separated piece with a letter or digit of an unspaced script is one
    piece, punctuation included; any other piece gives its words, and none when it
    has only punctuation. A number is one word with its group and decimal separators
    (`_PIECE_RE`): `"top 10,000 donors"` gives "top", "10,000" and `"donors"`. The text
    does not tell a list from a number, so "2020,2021" is one piece too, and
    "2020, 2021" is two.
    """
    pieces: list[str] = []
    for piece in _folded(phrase).split():
        if any(char.isalnum() and _in_unspaced_script(char) for char in piece):
            pieces.append(piece)
        else:
            pieces.extend(_PIECE_RE.findall(piece))
    return pieces


def _edge_cuts_a_word(edge: str, beside: str, beyond: str) -> bool:
    """Whether a piece ending in `edge` stops inside a word or number of the text, whose
    next two characters outward are `beside` and `beyond` ("" past the text's end).

    It does when `edge` and `beside` are both word characters of a spaced script
    (`_in_spaced_word`), or when `edge` is a digit and a group or decimal separator
    includes the number on: "10" stops inside "10,000" and "2" inside "2.5".
    """
    if not beside:
        return False
    if _in_spaced_word(edge) and _in_spaced_word(beside):
        return True
    return edge.isdigit() and beside in ".," and beyond.isdigit()


def _end_of_whole_occurrence(piece: str, text: str, start: int) -> int | None:
    """The end of the first occurrence of `piece` in `text` at or after `start` neither
    of whose edges cuts a word (`_edge_cuts_a_word`), or `None`."""
    at = text.find(piece, start)
    while at >= 0:
        end = at + len(piece)
        cuts_left = _edge_cuts_a_word(
            piece[0], text[max(at - 1, 0) : at], text[max(at - 2, 0) : at - 1]
        )
        cuts_right = _edge_cuts_a_word(piece[-1], text[end : end + 1], text[end + 1 : end + 2])
        if not (cuts_left or cuts_right):
            return end
        at = text.find(piece, at + 1)
    return None


def occurs_in(phrase: str, query: str) -> bool:
    """Whether `phrase` has pieces (`_phrase_pieces`) and they occur in `query` in the
    same order, both folded alike (`_folded`).

    Pieces may be apart in the query, as in a phrase joined from non-contiguous pieces
    ("why did fall" in "why did aid to Ethiopia fall"). Each piece is judged independently.
    A Latin or digit piece matches where each neighbouring query character is absent,
    is no word character, or belongs to a script written without word spaces
    (`_NON_DELIMITED_SCRIPTS`): "5" is absent from "top 50", "art" from "start", and
    "TOP5" occurs in "教育援助額TOP5". A digit also needs the number to end with it, so
    "top 10" is absent from "top 10,000", and "top 10,000" occurs there and is absent
    from "top 10,000,000". A piece in an unspaced script matches as a substring without
    word boundaries. "上位5ドナー" occurs in "教育援助の上位5ドナー". A piece that mixes
    the two keeps the word edge at each
    Latin or digit end, so "上位5" is absent from "上位50ドナー".
    """
    text = _folded(query)
    pieces = _phrase_pieces(phrase)
    cursor: int | None = 0
    for piece in pieces:
        cursor = _end_of_whole_occurrence(piece, text, cursor)
        if cursor is None:
            return False
    return bool(pieces)


def wire_operation(operation: ExtractedOperation) -> Operation | None:
    """The caller-visible form of `operation`, or `None` when the wire model refuses it.

    Refuse a phrase past the wire length. Shortening it could end mid-word or drop words
    the user supplied while appearing to quote the query. No phrase that long names one
    operation.
    """
    try:
        return Operation(verb=operation.verb, phrase=operation.phrase.strip(), over=operation.over)
    except ValidationError:
        return None


def cue_runs(
    entity: ExtractedEntity, *, words: Callable[[str], list[str]] = casefolded_words
) -> set[tuple[str, ...]]:
    """The word runs that write `entity`'s cue with its place, each split into `words`:
    the cue straight before the place's span or name, or before "the" and it, or straight
    after it ("funded by Norway", "funded by the US", "Kenya received"). A cue containing
    the place's words ("Kenya's", "Kenyan") forms a separate run."""
    cue = tuple(words(entity.cue or ""))
    runs: set[tuple[str, ...]] = set()
    if not cue:
        return runs
    for text in (entity.span, entity.text):
        place = tuple(words(text or ""))
        if not place:
            continue
        if any(cue[i : i + len(place)] == place for i in range(len(cue) - len(place) + 1)):
            runs.add(cue)
        runs.update({(*cue, *place), (*cue, "the", *place), (*place, *cue)})
    return runs


# A word of the direction veto: letters and digits, joined across a hyphen or apostrophe,
# so a place inside a longer name ("Guinea" in "Guinea-Bissau") is no occurrence of it.
_VETO_WORD_RE = re.compile(r"[^\W_]+(?:['\u2019-][^\W_]+)*")


_POSSESSIVE_RE = re.compile(r"(.+)['\u2019]s")


def _veto_words(text: str) -> list[str]:
    """The casefolded words of `text` the direction veto reads (`_VETO_WORD_RE`), a
    possessive split from its place ("Kenya's" as "kenya", "s"), so the place is an
    occurrence and the cue "Kenya's" or "'s" a run written with it."""
    tokens: list[str] = []
    for word in _VETO_WORD_RE.findall(text.casefold()):
        if possessive := _POSSESSIVE_RE.fullmatch(word):
            tokens += [possessive.group(1), "s"]
        else:
            tokens.append(word)
    return tokens


def _cued_starts(entity: ExtractedEntity, words: Sequence[str]) -> set[int]:
    """The positions in `words` where an occurrence of `entity`'s place (its span, else
    its name) starts inside a run that writes its cue with it (`cue_runs`)."""
    place = _veto_words(entity.span or entity.text)
    starts = span_starts(words, place)
    tied: set[int] = set()
    for run in cue_runs(entity, words=_veto_words):
        for at in span_starts(words, run):
            tied.update(s for s in starts if at <= s and s + len(place) <= at + len(run))
    return tied


def veto_words(entities: Sequence[ExtractedEntity], *, query: str) -> list[tuple[str, ...]]:
    """For each of `entities`, the word straight before each occurrence of its place (its
    span, else its name) in `query` that its role is tied to, which the direction veto
    reads (`role_text.role_contradicted`). Words are split as `_veto_words` splits them.
    An entity with no role has no veto and does not get any words.

    A role is tied to the occurrences its cue is written with (`cue_runs`), so in "aid to
    Kenya and Kenya's exports" the exports role, cue "Kenya's", reads only its assigned
    occurrence and the aid clause's "to" does not veto it. A role whose cue is written with
    no occurrence (detached or misquoted) reads every occurrence that no other role of
    `entities` is tied to, and every occurrence when other roles claim them all. An
    occurrence that opens the query has no word before it. A place with no words (a
    span of "-", say) occurs nowhere, so its role has no veto.
    """
    words = _veto_words(query)
    cued = [_cued_starts(entity, words) if entity.role else set() for entity in entities]
    cued_by_any_role = set().union(*cued)
    preceding: list[tuple[str, ...]] = []
    for i, entity in enumerate(entities):
        if not entity.role:
            preceding.append(())
            continue
        tied = cued[i]
        if not tied:
            starts = set(span_starts(words, _veto_words(entity.span or entity.text)))
            tied = (starts - cued_by_any_role) or starts
        preceding.append(tuple(words[start - 1] for start in sorted(tied) if start > 0))
    return preceding


def positions_inside(phrases: Iterable[tuple[str, ...]], words: Sequence[str]) -> set[int]:
    """The positions of `words` that lie in a run of consecutive words equal to one of
    `phrases`. With the entity "United States", `"top 5 donors in fragile states"` includes
    no such run."""
    inside: set[int] = set()
    for phrase in phrases:
        for start in range(len(words) - len(phrase) + 1):
            if tuple(words[start : start + len(phrase)]) == phrase:
                inside.update(range(start, start + len(phrase)))
    return inside


def non_function_words(text: str) -> list[str]:
    """The casefolded words of `text` other than function words, in order."""
    return [word for word in casefolded_words(text) if word not in FUNCTION_WORDS]


def words_an_operation_accounts_for(
    operation: ExtractedOperation, plain_names: frozenset[str]
) -> set[str]:
    """The words of `operation`'s phrase, less, for an operation over `category`, the slot
    nouns of a phrase that opens no slot.

    A category operation accounts for a slot's plain name only when its phrase opens that
    slot (`slot_noun_named`, the test `rank_bind.query_records._open_operation_slots`
    opens it by), so a noun the trim removes as an operation's word always names a slot
    the answer leaves open.
    "top 5 sectors by aid flows" names two slots, opens neither, and accounts for neither
    noun. "Which got the most" names none and accounts for no "flows" or "sectors"
    elsewhere in its qualifier.
    """
    words = set(casefolded_words(operation.phrase))
    if operation.over != "category" or slot_noun_named(operation.phrase, plain_names) is not None:
        return words
    return {word for word in words if not any(names_plain_name(word, n) for n in plain_names)}


def names_a_role_axis(word: str, axes: frozenset[str]) -> bool:
    """Whether `word` is the role noun, or its plural, of origin or destination among
    `axes` (`"donors"`)."""
    return any(role_axis_for_text(form) in axes for form in (word, word.removesuffix("s")))


# Words that leave a slot noun meaning the slot itself: "the flows", "flows of aid".
_SLOT_NOUN_FILLER_WORDS = frozenset({"a", "an", "the", "of"})


def slot_default_answers(qualifier: str, *, plain_name: str, variable: str) -> bool:
    """Whether a declared default on the slot named `plain_name` answers all of
    `qualifier`.

    It does when the qualifier names the slot, singular or plural (`names_plain_name`),
    and each other word is an article, "of", or a word of `variable`: "flows", "the
    flows", or "flows of aid" beside the variable "aid". A qualifier containing any other
    word asked for more than the default gives: a breakdown ("by flow", "across flows")
    or a narrower question ("flows got the most aid").
    """
    variable_words = set(casefolded_words(variable))
    words = [word for word in casefolded_words(qualifier) if word not in _SLOT_NOUN_FILLER_WORDS]
    named = [word for word in words if names_plain_name(word, plain_name)]
    return bool(named) and all(word in variable_words or word in named for word in words)


# A run of exactly four digits, whatever script sits beside it: "2050年", "FY2050",
# "the 2050s". A longer run ("12000") has no year.
_YEAR_RE = re.compile(r"(?<!\d)\d{4}(?!\d)")


def target_years(text: str, *, today_year: int) -> list[int]:
    """The years `text` names that a forecast can project to: later than `today_year`
    and no later than `MAX_FORECAST_TARGET_YEAR`, the bound set by the wire `Operation`
    a target year to."""
    years = (int(match.group()) for match in _YEAR_RE.finditer(text))
    return [year for year in years if today_year < year <= MAX_FORECAST_TARGET_YEAR]


def dated_forecast_years(phrase: str, *, today_year: int) -> list[int]:
    """The years from `MIN_YEAR` to `today_year` a forecast's phrase names, when it names
    none the forecast can project to (`target_years`).

    A forecast whose phrase names years and no target year is a date the model misread,
    a past year ("in 1999") or the current one ("in 2026" in 2026): it can never project,
    and the window follows the years in the query. A phrase naming a target year ("from 2020
    to 2030") or no year at all ("forecast") gives none, and so does a count below
    `MIN_YEAR` ("forecast top 1000").
    """
    if target_years(phrase, today_year=today_year):
        return []
    years = [int(match.group()) for match in _YEAR_RE.finditer(phrase)]
    return [year for year in years if MIN_YEAR <= year <= today_year]


def date_target_year(extracted: ExtractedDate, *, today_year: int) -> int | None:
    """The year `extracted` gives a forecast as its target: its later named bound, a
    range's end or else its start, when that is a target year (`target_years`).

    The earlier bound never stands in for a later one a forecast cannot project to: a
    range from 2030 to 2300 does not give any target.
    """
    later = extracted.end or extracted.start
    if not later:
        return None
    return max(target_years(later, today_year=today_year), default=None)


def is_forecast_target(extracted: ExtractedDate, *, today_year: int) -> bool:
    """Whether `extracted` lies wholly after `today_year` and names only years a
    forecast can project to (`target_years`)."""
    if extracted.kind == "latest" or (extracted.kind == "range" and not extracted.start):
        return False
    bounds = [bound for bound in (extracted.start, extracted.end) if bound]
    return bool(bounds) and all(target_years(bound, today_year=today_year) for bound in bounds)


# The model calls an extraction that misses the store sends: one per agreement sample
# (`_model_extraction`).
EXTRACTION_CALLS = AGREEMENT_SAMPLES
