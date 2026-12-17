"""Resolve pre-parsed inputs with per-part variable, entity, time, unit, and source data.

Parsed inputs bypass extraction. A part names or excludes the sources it answers from in
`sources`, which `interpret_parts` compiles into each part's source scope. The scope words of
the user's message (`ParsedInput.user_message`) on a request of one part, or of each part's
text on a request of several, become the part's explicit scope entries beside the
conversation's included entries (`ParsedInput.carried_entries`,
`stated_scope.part_scope_intakes`).
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import aclosing

from pydantic import ValidationError

from dfo_apis.search.binding.source_code import PartCode, compile_part_code, without_code_words
from dfo_apis.search.models.doors.request import (
    Operation,
    ParsedInput,
    ParsedPart,
    ParsedQuantity,
)
from dfo_apis.search.models.doors.response import (
    CatalogueAnswer,
    DeclinedAnswer,
    Scope,
    ScopeSource,
    StudioRoute,
)
from dfo_apis.search.models.parts.envelope import QueryEcho, Warning
from dfo_apis.search.models.terms.grammar import GraphRef
from dfo_apis.search.models.terms.vocab import EntryPath
from dfo_apis.search.reading.matches.entity_checks import (
    check_entity_count,
    part_entities,
    resolver_names,
)
from dfo_apis.search.reading.matches.qualifier_lookup import normalize
from dfo_apis.search.reading.matches.qualifier_match import CodedQualifier
from dfo_apis.search.reading.matches.source_scan import (
    hit_references,
    named_references,
    scan_sources,
    unread_posted_sources,
)
from dfo_apis.search.reading.matches.stated_scope import (
    ScopeIntake,
    part_scope_intakes,
    without_scope_phrases,
)
from dfo_apis.search.reading.words.dates import (
    DateRequest,
    dates_to_request,
    is_forecast_target,
)
from dfo_apis.search.reading.words.entity_text import (
    ENTITY_LIKE_PHRASING,
    detect_entity_like_phrasing,
)
from dfo_apis.search.reading.words.extracted_date import ExtractedDate
from dfo_apis.search.reading.words.role_text import (
    ROLE_TEXT_NOT_RECOGNISED,
    DoorRole,
    parsed_role_query,
    party_for_text,
    states_direction,
    uncued_veto_words,
)
from dfo_apis.search.reading.words.time_bind import parse_time_text, time_window_defaulted_warning
from dfo_apis.search.reading.words.word_runs import writes_words
from dfo_apis.search.render.parts.assumptions import NameCorrection
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient
from dfo_apis.search.retrieval.graph_reads.interpret import PinnedResolved
from dfo_apis.search.retrieval.plans.read_plan import current_year
from dfo_apis.search.retrieval.units.departures import warning_key
from dfo_apis.search.runtime.budgets.deadline import (
    await_bounded,
    cancel_trailing_tasks,
    gather_cancelling_siblings,
)
from dfo_apis.search.runtime.clients.llm_clients import SupportsLLM, sum_usage
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.degraded_reads import note_lost_read, note_words_read
from dfo_apis.search.runtime.errors import EngineInputError
from dfo_apis.search.scope.sources import (
    SourceCollection,
    SourceReference,
    SourceRefusal,
    SourceScope,
    compile_part_sources,
    source_dictionary,
    without_source_words,
)
from dfo_data_tools.datacommons.sdmx.client import SdmxClient as MaterialiseSdmxClient
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from dfo_data_tools.indexes.entity_resolution.admission import Admission
from dfo_data_tools.indexes.entity_resolution.resolver import EntityResolver
from dfo_data_tools.indexes.entity_resolution.types import (
    Entity,
    Resolution,
    Resolved,
    entity_kind,
)
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.platform.runtime.build import build_commit
from dfo_data_tools.platform.telemetry.trace import get_trace_id
from dfo_data_tools.platform.vocabulary.roles import RoleAxis, role_axis_for_text
from search.engine.conjoin import assemble_region
from search.engine.enrichment import _stream_slot_options
from search.engine.entry.dropped_phrases import (
    NARROWING_WORDS,
    binds_value_named,
    dropped_phrase_fact,
    narrowing_words,
)
from search.engine.entry.exclusions import (
    OrganisationExclusion,
    exclusion_fact,
    exclusion_warning,
    shown_specs,
)
from search.engine.entry.multi import _stream_combined_regions
from search.engine.entry.params import EntryParams
from search.engine.entry.parsed_fields import (
    ParsedExclusions,
    UnitReading,
    extracted_dates,
    forecast_reading,
    measure_text,
    parsed_exclusions,
    qualifier_phrases,
    read_qualifiers,
    scope_text,
    sibling_share_operations,
    unit_text,
    with_currency_qualifier,
    with_excluded_sources,
    with_price_basis,
    without_excluded,
    without_unmatched_sources,
)
from search.engine.entry.parser_parts import (
    entity_source_requests,
    parsed_sources_alone,
    parser_name_corrections,
    parser_source_requests,
    read_parser_parts,
    read_parser_query,
)
from search.engine.envelope import _terminal_events, make_diagnostics, make_query_echo, now_ms
from search.engine.events import (
    DoneEvent,
    DoneTelemetry,
    Event,
    InterpretationEvent,
    LateDepartures,
    ResponseEvent,
    StepEvent,
)
from search.engine.fanout import (
    _FanOutResult,
    _resolve_entities_bounded,
    _run_variables_streaming,
    answered_provenance,
    restated_sources,
)
from search.engine.options.population_memo import OptionsPopulationMemo
from search.engine.region.composite_answer import ComponentReads
from search.engine.region.place_options import PlaceOptionsPool, replayed_place_options
from search.engine.region.refs import confirm_dcids_present
from search.engine.region.result import (
    RegionResult,
    any_degraded,
    read_as_catalogue,
    with_departure_facts,
    with_entity_words,
)
from search.engine.region.sentence_events import answer_events
from search.engine.region.state import PartExclusions, qualifier_dropped_warning
from search.engine.response_cache_flow import CacheScope
from search.engine.sources.wire import listed_sources

logger = logging.getLogger(__name__)


def _time_for_part(
    part: ParsedPart, *, read: bool
) -> tuple[list[ExtractedDate], tuple[Operation, ...], Warning | None]:
    """Read one part's posted dates (`parsed_fields.extracted_dates`), else parse its time
    text. Under `read`, a part a reader read on the parser contract, also the forecast a
    future year among them asks for (`parsed_fields.forecast_reading`), whose target years
    leave the dates; a client's posted time is the window it fetches.

    A client's part with neither warns `time_window_defaulted`. A reader's does not, as the
    raw-text door does not for a query that asks for no years. Unparsed text gets its
    parser warning. `current_year()` keeps date parsing pure and testable.
    """
    year = current_year()
    if part.dates:
        dates, warning = extracted_dates(part.dates, current_year=year), None
    elif part.time_text:
        dates, warning = parse_time_text(part.time_text, current_year=year)
    else:
        return [], (), None if read else time_window_defaulted_warning()
    if not read:
        return dates, (), warning
    dates, forecast = forecast_reading(dates, part.operations, today_year=year)
    return dates, forecast, warning


def _role_query_for_part(part: ParsedPart) -> tuple[str, list[Warning]]:
    """Build the role query from variable text and bare entity names.

    Spaces separate entity names, keeping direction cues local. Axes come from
    `_entity_roles_for_part`. Return warnings for unrecognised role text. Those
    entities remain undirected.
    """
    warnings: list[Warning] = []
    for entity in part.entities or ():
        axis = role_axis_for_text(entity.role_text)
        if entity.role_text is not None and axis is None:
            warnings.append(
                Warning(
                    code=ROLE_TEXT_NOT_RECOGNISED,
                    severity="warn",
                    message=(
                        f"role_text {entity.role_text!r} did not match any recognised "
                        "role word ('from'/'to', or a synonym -- donor/creditor/lender/"
                        "exporter for 'from', recipient/debtor/borrower/importer for "
                        "'to'); entity treated as undirected."
                    ),
                )
            )
    return parsed_role_query(part), warnings


def _entity_roles_for_part(
    part: ParsedPart, *, parser_query: str | None = None
) -> dict[str, list[DoorRole]]:
    """Map each entity's identity (`ParsedEntity.identity`) to its declared axes, each with
    the entity's text as its verbatim span and whether the row requests its members
    (`DoorRole.members`), for one part.

    A client's role text states its direction. A part a reader read from `parser_query`
    states it only where the query has a direction word beside the entity's
    words (`role_text.states_direction`); otherwise the direction is inferred, as the
    raw-text door reads a role whose cue states none (`DoorRole.stated`). Its roles carry
    the word before each occurrence of the entity's words in `parser_query`
    (`role_text.uncued_veto_words`), which the direction veto reads
    (`role_text.role_contradicted`), as the raw-text door's roles do.

    Preserve distinct mentions in order, including a repeated name on opposite
    axes. Missing or unrecognised role text leaves the entity undirected.
    """
    roles: dict[str, list[DoorRole]] = {}
    entities = part.entities or []
    preceding = (
        uncued_veto_words(
            [
                entity.text if role_axis_for_text(entity.role_text) is not None else None
                for entity in entities
            ],
            query=parser_query,
        )
        if parser_query is not None
        else [None] * len(entities)
    )
    for entity, words in zip(entities, preceding, strict=True):
        axis = role_axis_for_text(entity.role_text)
        if axis is None:
            continue
        occurrences = roles.setdefault(entity.identity, [])
        role = DoorRole(
            axis=axis,
            span=entity.text,
            stated=parser_query is None or states_direction(parser_query, span=entity.text),
            members=bool(entity.members),
            party=party_for_text(entity.role_text),
            preceding=words,
        )
        if role not in occurrences:
            occurrences.append(role)
    return roles


def _open_axes_for_part(part: ParsedPart, *, pointer_prefix: str) -> frozenset[RoleAxis]:
    """Map the part's open role words to flow axes, as `role_text` maps an entity's.

    An unrecognised word, or an axis an entity of the part binds through its `role_text`,
    raises `request_invalid` at the word's pointer. An axis a role-text-less entity comes to
    bind is settled at place binding, where the bound role wins (`PlaceRoles.open_axes`).
    """
    bound = {role_axis_for_text(entity.role_text) for entity in part.entities or ()}
    axes: set[RoleAxis] = set()
    for j, word in enumerate(part.open_roles or ()):
        axis = role_axis_for_text(word)
        if axis is None:
            detail = (
                f"open_roles word {word!r} names no recognised role; use a role_text word "
                "such as creditor, donor, recipient, debtor, origin or destination"
            )
        elif axis in bound:
            detail = (
                f"open_roles word {word!r} asks for every {axis} member, but an entity of "
                "this part binds that role through role_text"
            )
        else:
            axes.add(axis)
            continue
        raise EngineInputError(
            detail,
            code="request_invalid",
            pointer=f"{pointer_prefix}/open_roles/{j}",
        )
    return frozenset(axes)


def _entity_text_warning(part: ParsedPart) -> Warning | None:
    """Warn when entity-like text appears without a structured entities list.

    Parts with entities skip this heuristic. Parsed input does not run extraction.
    """
    if part.entities:
        return None
    token = detect_entity_like_phrasing(part.variable_text)
    if token is None:
        return None
    return Warning(
        code=ENTITY_LIKE_PHRASING,
        severity="warn",
        message=(
            f"variable_text {part.variable_text!r} appears to name an entity "
            f"({token!r}) in free text; passing it in this part's entities array "
            "instead resolves more reliably."
        ),
    )


def _per_part_warnings(
    parts: list[ParsedPart],
    times: list[tuple[list[ExtractedDate], tuple[Operation, ...], Warning | None]],
    role_queries_and_warnings: list[tuple[str, list[Warning]]],
) -> list[list[Warning]]:
    """Build one ordered warning list per part.

    Raw-text query warnings stay at the envelope level.

    Warnings cover time, role text, and entity-like variable text. Helper results
    are passed in to avoid recomputation.
    """
    per_part: list[list[Warning]] = [[w] if w is not None else [] for _, _, w in times]
    for i, (_, warnings) in enumerate(role_queries_and_warnings):
        per_part[i].extend(warnings)
    for i, part in enumerate(parts):
        entity_text_warning = _entity_text_warning(part)
        if entity_text_warning is not None:
            per_part[i].append(entity_text_warning)
    return per_part


@dataclasses.dataclass(frozen=True, slots=True)
class PartsInterpretation:
    """What a fan-out leg is handed for each posted part, in posted order.

    A part's entities are their identities (`ParsedEntity.identity`), less the ones it
    leaves out (`ParsedEntity.excluded`, `parsed_fields.without_excluded`). Its
    `entity_surfaces` map each unpinned entity's identity to its text where the text names
    it in other words (`entity_checks.part_entities`), the words its resolution reads beside
    the name (`surface_resolution.resolve_names`). Its `entity_words` map every identity
    that is not its row's text to that text (`entity_checks.part_entities`), the words bind masks
    and its refusals quote (`RegionResult.entity_words`). Its `member_entities` and
    `whole_entities` are the identities it posts `members` true and false for
    (`entity_checks.part_entities`), which decide their reading over their words
    (`phase_intake.place_sets`). Its `unit_texts` are its unit
    text, or its posted unit written in the unit grammar (`parsed_fields.unit_text`), and a
    unit member the grammar cannot state ("PPP") joins its `variable_texts`. Its
    `qualifiers` and `dropped_phrases` are its posted qualifiers as coded qualifiers and
    dropped phrases (`parsed_fields.read_qualifiers`), and its `quantities` its posted
    quantity. Its `operations` are its posted ones, then on a part read on the parser
    contract the forecast a future year asks for (`parsed_fields.forecast_reading`), whose years leave its
    `dates`, then those its qualifiers read as, then the share of another part its quantity
    asks for (`parsed_fields.sibling_share_operations`). Its `exclusions` are the stretches
    of the query it discloses with the requirements judging its answers on them, and its
    `organisation_exclusions` those leaving out an organisation by its bare name
    (`parsed_fields.parsed_exclusions`). Its `measure_qualifiers` are the words narrowing
    its measure (`dropped_phrases.narrowing_words`) that no posted qualifier states, less
    the phrases stating its provider scope (`stated_scope.without_scope_phrases`).
    `query_text` is the request's query with each admitted stretch blanked.
    `members_in_words` is whether the parts were read from a query, whose asker lists a
    side's members in words (`RegionResult.members_in_words`).
    """

    variable_texts: list[str]
    entities: list[list[str]]
    entity_surfaces: list[dict[str, str]]
    entity_words: list[dict[str, str]]
    dates: list[list[ExtractedDate]]
    date_requests: list[DateRequest | None]
    role_queries: list[str]
    entity_roles: list[dict[str, list[DoorRole]]]
    member_entities: list[frozenset[str]]
    whole_entities: list[frozenset[str]]
    unit_texts: list[str | None]
    qualifiers: list[tuple[CodedQualifier, ...]]
    dropped_phrases: list[list[str]]
    quantities: list[ParsedQuantity | None]
    operations: list[tuple[Operation, ...]]
    open_axes: list[frozenset[RoleAxis]]
    separate: list[bool]
    source_scopes: list[SourceScope | SourceRefusal | None]
    source_codes: list[PartCode | None]
    warnings: list[list[Warning]]
    restatements: list[ParsedPart | None]
    exclusions: list[PartExclusions]
    organisation_exclusions: list[tuple[OrganisationExclusion, ...]]
    measure_qualifiers: list[tuple[str, ...]]
    query_text: str = ""
    members_in_words: bool = False

    def interpreted(
        self, region: RegionResult, position: int, *, max_candidates: int | None = None
    ) -> RegionResult:
        """`region`, the fan-out leg of part `position`, including the part's warnings after the region's warnings, the words of each entity (`with_entity_words`), and its
        restatement including the part's source mentions with their resolved references, or
        for a part naming none the dataset the leg's answer binds
        (`fanout.restated_sources`). Each phrase the answer leaves unapplied
        (`_unapplied_phrases`) adds a `query_qualifier_dropped` warning, with the departure
        a dropped phrase asks for (`dropped_phrases.dropped_phrase_fact`), and so does each
        stretch of `exclusions` the answer does not leave out, with its
        `measure_not_applied` departure (`exclusions.exclusion_fact`), as on the raw-text
        door. Each reading the part shows warns for an organisation a stretch left out as a
        source that it still counts as a party (`exclusions.OrganisationExclusion`), which
        the region records as asked (`RegionResult.asked_exclusions`): a definite part's
        one, the first `max_candidates` of a candidates part's (`exclusions.shown_specs`),
        the setting's when None."""
        if max_candidates is None:
            max_candidates = settings().max_candidates
        restatement = self.restatements[position]
        if restatement is not None:
            restatement = restatement.model_copy(
                update={
                    "sources": restated_sources(
                        self.source_scopes[position], answered_provenance(region)
                    )
                }
            )
        unmet = [
            stretch
            for stretch in self.exclusions[position].stretches
            if not (region.specs and stretch.phrase in region.met_exclusions)
        ]
        unmet_warnings = [exclusion_warning(stretch.phrase) for stretch in unmet]
        facts = {
            warning_key(warning): exclusion_fact(stretch)
            for warning, stretch in zip(unmet_warnings, unmet, strict=True)
        }
        unapplied = self._unapplied_phrases(region, position)
        unapplied_warnings = [qualifier_dropped_warning(phrase) for phrase in unapplied]
        for warning, phrase in zip(unapplied_warnings, unapplied, strict=True):
            if (fact := dropped_phrase_fact(phrase)) is not None:
                facts[warning_key(warning)] = fact
        # A stretch the part already reports as not applied raises no organisation warning.
        stated = [
            exclusion
            for exclusion in self.organisation_exclusions[position]
            if exclusion.stretch not in unmet
        ]
        shown = shown_specs(region, max_candidates=max_candidates)
        organisation_warnings = [
            warning
            for exclusion in stated
            for warning in exclusion.warnings(shown, scope=region.source_scope)
        ]
        asked = tuple(
            read for exclusion in stated if (read := exclusion.asked(region.source_scope))
        )
        return dataclasses.replace(
            with_entity_words(
                with_departure_facts(region, facts),
                self.entity_words[position],
                surfaces=self.entity_surfaces[position],
            ),
            warnings=(
                *region.warnings,
                *self.warnings[position],
                *unapplied_warnings,
                *unmet_warnings,
                *organisation_warnings,
            ),
            asked_exclusions=asked or region.asked_exclusions,
            restatement=restatement,
            members_in_words=self.members_in_words or region.members_in_words,
            parsed_form=restatement,
        )

    def _unapplied_phrases(self, region: RegionResult, position: int) -> list[str]:
        """The phrases of part `position` its answer, `region`, leaves unapplied: each posted
        qualifier and dropped phrase, and on an answer with Specs each of its
        `measure_qualifiers`, that the region did not admit
        (`RegionResult.admitted_qualifier_phrases`), compared stripped and case-folded. A
        narrowing word is applied when every Spec binds a value or party it names
        (`dropped_phrases.binds_value_named`): "concessional" on a part that binds IDS
        Concessional."""
        judged = [
            *(qualifier.phrase for qualifier in self.qualifiers[position]),
            *self.dropped_phrases[position],
            *(self.measure_qualifiers[position] if region.specs else ()),
        ]
        return [
            phrase
            for phrase in judged
            if normalize(phrase) not in region.admitted_qualifier_phrases
            and not (
                region.specs
                and phrase.casefold() in NARROWING_WORDS
                and all(binds_value_named(phrase, spec) for spec in region.specs)
            )
        ]


def interpret_parts(
    posted: list[ParsedPart],
    *,
    pointer_prefixes: Sequence[str],
    query: str = "",
    exclusions: ParsedExclusions | None = None,
    parser_query: str | None = None,
    unclaimed: Sequence[str] = (),
    scope_intakes: Sequence[ScopeIntake] | None = None,
) -> PartsInterpretation:
    """Interpret posted parts for the parsed door and for `dataset_resubmit`'s parsed
    entries, so identical parts include the same inputs and warnings on either door.

    Only absent time text gets `time_window_defaulted`. Unrecognised text gets the
    parser's warning. An open role word `_open_axes_for_part` refuses, an entity
    `part_entities` refuses, and a source mention `compile_part_sources` refuses, point
    into its part's entry of `pointer_prefixes`. Each part's
    `source_scopes` entry is its compiled sources against the request's catalogue:
    `None` when it names none, a `SourceRefusal` when its words resolve to no source or
    to several. Each part's `source_codes` entry is its variable code compiled against its
    scope (`source_code.compile_part_code`): `None` when it names none, the statistical variables the code
    names, or a `SourceCodeRefusal`. A part's variable text leaves out the words of each
    source its scope resolved (`source_scope.without_source_words`) and of its code
    (`source_code.without_code_words`), and its restatement states the rest.

    A part resolves without the entities it leaves out (`parsed_fields.without_excluded`),
    which its restatement keeps. `query`, the request's text, is what a breakdown qualifier
    reads every-member wording against (`parsed_fields.read_qualifiers`), and what the
    part's negated qualifiers and excluded entities leave out of, read as the raw-text door
    reads its exclusions (`exclusions`, `parsed_fields.parsed_exclusions` when None): a part
    discloses each stretch qualifying it that its answer does not leave out
    (`PartsInterpretation.interpreted`), its source scope leaves out the sources a stretch
    names, and a negated qualifier a label of the query holds with the measure joins the
    measure's words. A request with no query reads none of them: a negated qualifier and an
    excluded entity each warn `query_qualifier_dropped`, and neither reaches the bind.
    `parser_query` is the query a reader on the parser contract read the parts from, the
    parser service or its Gemini fallback (`EntryParams.read_by`), `None` for a client's
    post, a dataset resubmit or a replay: its parts state a role only where the query words one
    (`_entity_roles_for_part`), and each part takes, among its dropped phrases, the words
    of each source the query, with each admitted stretch blanked, writes that no part reads
    (`_unread_sources`), which its answer warns for as not applied. `unclaimed` are the
    stretches of `parser_query` no field claims, from which a posted currency the query
    writes as the measure's qualifier joins its part's qualifiers
    (`parsed_fields.with_currency_qualifier`). A reader's wholly future year reads as a
    forecast, as the raw-text door reads it (`_time_for_part`). `scope_intakes`, each
    part's stated scope, takes the phrases stating a provider scope out of the words judged
    as narrowing its measure (`PartsInterpretation.measure_qualifiers`).
    """
    if parser_query is not None:
        # A reader's currency the query writes as a measure's qualifier is that qualifier,
        # and its constant prices alone the price basis "real" names, in the answer and in
        # its restatement.
        posted = [
            with_price_basis(with_currency_qualifier(part, unclaimed=unclaimed)) for part in posted
        ]
    if exclusions is None:
        exclusions = parsed_exclusions(posted, query=query)
    parts: list[ParsedPart] = []
    exclusion_warnings: list[list[Warning]] = []
    for i, part in enumerate(posted):
        resolvable, warnings = without_excluded(part)
        if (measure := exclusions.measures[i]) is not None:
            resolvable = resolvable.model_copy(update={"variable_text": measure})
        parts.append(with_excluded_sources(resolvable, exclusions.sources[i]))
        exclusion_warnings.append([] if exclusions.read else warnings)
    # A reader's posted sources are soft, as the raw-text door's scan is: words naming no
    # source drop with a warning, and a scope they leave empty refuses its part alone.
    read_by_parser = parser_query is not None
    unmatched_sources: list[tuple[str, ...]] = [() for _ in parts]
    if read_by_parser:
        for i, part in enumerate(parts):
            parts[i], unmatched_sources[i] = without_unmatched_sources(part)
    index, measure_index = get_index(), get_measure_index()
    qualifier_readings = [
        read_qualifiers(p, query=query, index=index, measure_index=measure_index) for p in parts
    ]
    unit_readings = [
        unit_text(p.unit) if p.unit is not None else UnitReading(p.unit_text) for p in parts
    ]
    # A source the query's exclusions leave out is the door's reading, as on the raw-text
    # door, and so is every source a reader posts, so one that leaves the part no source
    # refuses the part, not the request.
    source_scopes = [
        compile_part_sources(
            p,
            catalogue=current_catalogue(),
            pointer_prefix=prefix,
            refuse_empty=not (left_out or read_by_parser),
        )
        if p.sources
        else None
        for p, prefix, left_out in zip(parts, pointer_prefixes, exclusions.sources, strict=True)
    ]
    open_axes = [
        _open_axes_for_part(p, pointer_prefix=prefix) | reading.open_axes
        for p, prefix, reading in zip(parts, pointer_prefixes, qualifier_readings, strict=True)
    ]
    entities = [
        part_entities(p, pointer_prefix=prefix)
        for p, prefix in zip(parts, pointer_prefixes, strict=True)
    ]
    # A code compiles within the sources the part allows. A part whose sources refuse
    # refuses on them first.
    source_codes: list[PartCode | None] = [
        compile_part_code(
            p.source_code,
            scope=scope if isinstance(scope, SourceScope) else None,
            index=index,
        )
        if p.source_code is not None
        else None
        for p, scope in zip(parts, source_scopes, strict=True)
    ]
    # Words a mention reads as a source, or that write the part's code, are not the
    # measure's too.
    variable_texts = []
    for p, scope in zip(parts, source_scopes, strict=True):
        text = p.variable_text.strip()
        if isinstance(scope, SourceScope):
            text = without_source_words(text, scope)
        if p.source_code is not None:
            text = without_code_words(text, p.source_code)
        variable_texts.append(text)
    # A source a stretch leaves out is read by the exclusions, as the raw-text door scans
    # the blanked text for the sources it leaves unread.
    unread = (
        _unread_sources(
            exclusions.text if exclusions.read else parser_query,
            parts=parts,
            source_scopes=source_scopes,
            variable_texts=variable_texts,
            index=index,
        )
        if parser_query is not None
        else ()
    )
    times = [_time_for_part(p, read=parser_query is not None) for p in parts]
    role_queries_and_warnings = [_role_query_for_part(p) for p in parts]
    warnings = _per_part_warnings(parts, times, role_queries_and_warnings)
    for i, part_warnings in enumerate(exclusion_warnings):
        warnings[i].extend(qualifier_dropped_warning(member) for member in unit_readings[i].dropped)
        warnings[i].extend(part_warnings)
        if not exclusions.read:
            warnings[i].extend(
                exclusion_warning(phrase) for phrase in qualifier_readings[i].negated
            )
    measures = [
        measure_text(text, unit.measure_words)
        for text, unit in zip(variable_texts, unit_readings, strict=True)
    ]
    intakes = scope_intakes if scope_intakes is not None else [None] * len(parts)
    measure_qualifiers = [
        tuple(
            word
            for word in narrowing_words(without_scope_phrases(measure, intake))
            if normalize(word) not in {normalize(q.phrase) for q in reading.coded}
            and normalize(word) not in {normalize(phrase) for phrase in reading.dropped}
        )
        for measure, intake, reading in zip(measures, intakes, qualifier_readings, strict=True)
    ]
    return PartsInterpretation(
        variable_texts=measures,
        entities=[[e.identity for e in (p.entities or [])] for p in parts],
        entity_surfaces=[e.surfaces for e in entities],
        entity_words=[e.words for e in entities],
        dates=[dates for dates, _, _ in times],
        date_requests=[dates_to_request(dates) for dates, _, _ in times],
        role_queries=[rq for rq, _ in role_queries_and_warnings],
        entity_roles=[_entity_roles_for_part(p, parser_query=parser_query) for p in parts],
        member_entities=[e.member_entities for e in entities],
        whole_entities=[e.whole_entities for e in entities],
        unit_texts=[unit.text for unit in unit_readings],
        qualifiers=[reading.coded for reading in qualifier_readings],
        dropped_phrases=[
            [*_unscoped(reading.dropped, intake), *unmatched, *unread]
            for reading, unmatched, intake in zip(
                qualifier_readings, unmatched_sources, intakes, strict=True
            )
        ],
        quantities=[p.quantity for p in parts],
        operations=[
            (*p.operations, *forecasts, *reading.operations, *shares)
            for p, (_, forecasts, _), reading, shares in zip(
                parts, times, qualifier_readings, sibling_share_operations(parts), strict=True
            )
        ],
        open_axes=open_axes,
        separate=[p.separate for p in parts],
        source_scopes=source_scopes,
        source_codes=source_codes,
        warnings=warnings,
        restatements=[
            _part_restatement(_with_read_forecast(p, forecast), variable_text=v)
            for p, v, (_, forecast, _) in zip(posted, variable_texts, times, strict=True)
        ],
        exclusions=exclusions.per_part,
        organisation_exclusions=exclusions.organisations,
        measure_qualifiers=measure_qualifiers,
        query_text=exclusions.text,
        members_in_words=parser_query is not None,
    )


def _unscoped(phrases: Sequence[str], intake: ScopeIntake | None) -> tuple[str, ...]:
    """`phrases`, a part's dropped qualifiers, without the words stating its provider scope
    entry (`stated_scope.without_scope_phrases`), as the raw-text door reads its dropped
    phrases: "including imputed multilateral" is the inclusive scope the part's intake
    reads, so it leaves the phrases the bind reads and warns for."""
    return tuple(
        unscoped
        for phrase in phrases
        if (unscoped := without_scope_phrases(phrase.strip(), intake))
    )


def _unread_sources(
    query: str,
    *,
    parts: Sequence[ParsedPart],
    source_scopes: Sequence[SourceScope | SourceRefusal | None],
    variable_texts: Sequence[str],
    index: CodeIndex,
) -> tuple[str, ...]:
    """The words of each source `query` writes that no part reads: no part posts it, none of
    the parts' mentions resolved to it, and no entity, measure or code label holds its words
    (`source_scan.unread_posted_sources`). A phrase a part already drops that holds the
    words as whole words (`word_runs.writes_words`) reports them, so "AIDS" holds no "IDS". "Kenya census 2019" read as the population of Kenya with no source
    gives "Kenya census", as the raw-text door's scan does (`SourceScan.unread`)."""
    posted = [
        (mention.text, reference)
        for scope in source_scopes
        if isinstance(scope, SourceScope)
        for mention, reference in zip(scope.mentions, scope.references, strict=True)
        if mention.text is not None
    ]
    unread = unread_posted_sources(
        query,
        dictionary=source_dictionary(current_catalogue()),
        posted=posted,
        entity_spans=[entity.text for part in parts for entity in part.entities or ()],
        measures=variable_texts,
        index=index,
    )
    phrases = [phrase for part in parts for phrase in qualifier_phrases(part)]
    return tuple(
        words for words in unread if not any(writes_words(phrase, words) for phrase in phrases)
    )


def _with_read_forecast(part: ParsedPart, forecast: tuple[Operation, ...]) -> ParsedPart:
    """`part` stating the forecast its future year read as (`_time_for_part`), as the
    raw-text door's restatement states its extraction's forecast: the forecast joins its
    operations and the dates it targets leave its dates and time text. Posted back on
    either door, a posted forecast is read as given (`parsed_fields.forecast_reading`),
    so the repost asks for the same forecast over the same years without the reader's
    forecast reading. `part` itself when it read no forecast."""
    if not forecast:
        return part
    year = current_year()

    def targeted(dates: Sequence[ExtractedDate]) -> bool:
        return bool(dates) and all(is_forecast_target(date, today_year=year) for date in dates)

    update: dict[str, object] = {"operations": [*part.operations, *forecast]}
    if part.dates:
        kept = [
            date for date in part.dates if not targeted(extracted_dates([date], current_year=year))
        ]
        update["dates"] = kept or None
    elif part.time_text and targeted(parse_time_text(part.time_text, current_year=year)[0]):
        update["time_text"] = None
    return part.model_copy(update=update)


def _part_restatement(part: ParsedPart, *, variable_text: str) -> ParsedPart | None:
    """Rebuild a part from the inputs used by its resolution leg. Its source mentions are
    the posted ones, the deprecated fields folded in; `PartsInterpretation.interpreted`
    restates them with their resolved references once the leg has run.

    Use the stripped text sent to resolution. Return `None` when it is empty,
    since a posted whitespace-only part cannot pass `ParsedPart` validation.
    """
    try:
        return ParsedPart(
            variable_text=variable_text,
            entities=part.entities,
            time_text=part.time_text,
            unit_text=part.unit_text,
            sources=part.sources,
            source_code=part.source_code,
            operations=part.operations,
            open_roles=part.open_roles,
            separate=part.separate,
            dates=part.dates,
            unit=part.unit,
            quantity=part.quantity,
            qualifiers=part.qualifiers,
            breakdowns=part.breakdowns,
            purpose_codes=part.purpose_codes,
        )
    except ValidationError:
        return None


def _dedupe_parts_with_indices(parts: list[ParsedPart]) -> list[tuple[int, ParsedPart]]:
    """Deduplicate identical parts in first-seen order, keeping each posted index.

    Equality includes variable text, entities with name, role text, dcid pins and the
    members and excluded flags, time, unit, source mentions (the deprecated `provenance` and
    `source_text` folded in), variable code, operations, open roles, `separate`, and the
    structured dates, unit, quantity, qualifiers, breakdowns and purpose codes. Parts sharing only variable text
    remain distinct. Original indices keep refusal pointers aligned with the client's
    posted `/input/parts/{i}`.
    """
    seen: dict[tuple, tuple[int, ParsedPart]] = {}
    for i, part in enumerate(parts):
        key = (
            part.variable_text.strip(),
            tuple(
                (e.text, e.name, e.role_text, e.dcid, e.members, e.excluded)
                for e in (part.entities or ())
            ),
            part.time_text,
            part.unit_text,
            tuple((m.text, m.ref, m.polarity) for m in part.sources),
            part.source_code,
            tuple((o.verb, o.phrase, o.over, o.target_year) for o in part.operations),
            tuple(part.open_roles or ()),
            part.separate,
            None if part.dates is None else tuple(d.model_dump_json() for d in part.dates),
            None if part.unit is None else part.unit.model_dump_json(),
            None if part.quantity is None else part.quantity.model_dump_json(),
            tuple(part.qualifiers),
            tuple(part.breakdowns),
            tuple(part.purpose_codes),
        )
        seen.setdefault(key, (i, part))
    return list(seen.values())


async def confirm_part_pins(
    parts: list[ParsedPart],
    *,
    graph: EngineGraphClient,
    resolver: EntityResolver,
    pointer_prefixes: Sequence[str],
) -> list[dict[str, Resolution]]:
    """Confirm pinned dcids and build per-part pre-resolved maps.

    Pins key by the entity's identity (`ParsedEntity.identity`), which for a pinned row is
    its dcid, so rows pinning one dcid are one entity. An unconfirmed dcid raises
    `invalid_role_ref` (422). A pin that asks for the members of a group's node
    (`EntityResolver.group_node_dcids`) raises `request_invalid` at the entity: a group's
    members come from resolving its name, which a pin skips. Refusals point to the posted
    field.

    Type confirmation decides validity: one cached read of every type of each pin
    (`node_types_batch`), and a node with none is not confirmed. A pin includes all its types
    and the kind they give. Labels load concurrently. `Entity.name` uses
    the graph label or dcid fallback. Label warnings name the exception and pinned
    dcids. Type confirmation remains authoritative. Graph data supplies the pin's label.
    """
    pins_by_part = [
        {entity.identity: entity.dcid for entity in part.entities or () if entity.dcid is not None}
        for part in parts
    ]

    members_of_pins = [
        (f"{prefix}/entities/{j}", entity.dcid)
        for prefix, part in zip(pointer_prefixes, parts, strict=True)
        for j, entity in enumerate(part.entities or ())
        if entity.dcid is not None and entity.members
    ]
    if members_of_pins:
        group_nodes = await resolver.group_node_dcids()
        for pointer, dcid in members_of_pins:
            if dcid in group_nodes:
                detail = (
                    f"members cannot be asked of the pinned dcid {dcid!r}, a group's own "
                    "node; post the group's name without a dcid to get its members"
                )
                raise EngineInputError(detail, code="request_invalid", pointer=pointer)

    all_dcids = list(
        dict.fromkeys(dcid for part_pins in pins_by_part for dcid in part_pins.values())
    )
    if not all_dcids:
        return [{} for _ in parts]

    def _pointer_for(_group: str, absent: list[str]) -> str:
        absent_set = set(absent)
        return next(
            f"{prefix}/entities/{j}/dcid"
            for prefix, part in zip(pointer_prefixes, parts, strict=True)
            for j, entity in enumerate(part.entities or ())
            if entity.dcid in absent_set
        )

    def confirm() -> dict[str, tuple[str, ...]]:
        return confirm_dcids_present(
            {"pins": all_dcids},
            read=graph.node_types_batch,
            pointer_for=_pointer_for,
            noun="dcid",
        )

    type_result, label_result = await asyncio.gather(
        asyncio.to_thread(confirm),
        asyncio.to_thread(graph.node_labels_batch, all_dcids),
        return_exceptions=True,
    )
    if isinstance(type_result, BaseException):
        raise type_result
    type_by_dcid = type_result
    if isinstance(label_result, BaseException):
        label_by_dcid: Mapping[str, str] = {}
        logger.warning(
            "parsed: label read failed (%s), confirm_part_pins falling back to dcid for %r",
            type(label_result).__name__,
            all_dcids,
        )
    else:
        label_by_dcid = label_result
    return [
        {
            identity: PinnedResolved(
                entity=Entity(
                    dcid=dcid,
                    name=label_by_dcid.get(dcid, dcid),
                    kind=entity_kind(type_by_dcid[dcid]),
                    graph_types=type_by_dcid[dcid],
                )
            )
            for identity, dcid in part_pins.items()
        }
        for part_pins in pins_by_part
    ]


@dataclasses.dataclass(frozen=True, slots=True)
class ConfirmedParts:
    """Posted parts with their pins confirmed (`confirm_part_pins`) and their inputs read
    (`interpret_parts`), the steps both parsed-entry doors run once per request ahead of
    the fan-out. `timing` has how long each took, as ``confirm_pins`` and
    ``interpret_parts``, and ``resolve_entities`` once `resolve_entities` has run; every
    leg's timing starts from it (`fanout` ``base_timing``)."""

    pins: list[dict[str, Resolution]]
    interpretation: PartsInterpretation
    timing: dict[str, int]


async def confirm_and_interpret(
    parts: list[ParsedPart],
    *,
    graph: EngineGraphClient,
    resolver: EntityResolver,
    pointer_prefixes: Sequence[str],
    query: str = "",
    exclusions: ParsedExclusions | None = None,
    parser_query: str | None = None,
    unclaimed: Sequence[str] = (),
    scope_intakes: Sequence[ScopeIntake] | None = None,
) -> ConfirmedParts:
    """`parts` with their pins confirmed and their inputs interpreted, each step timed, a
    refusal pointing into its part's entry of `pointer_prefixes`. `query` is the request's
    text, `exclusions` what it leaves out, read from `parts` when None, `parser_query`
    the query a reader read, `unclaimed` the stretches of it no field claims, and
    `scope_intakes` each part's stated scope (`interpret_parts`)."""
    pins_t0 = now_ms()
    pins = await confirm_part_pins(
        parts, graph=graph, resolver=resolver, pointer_prefixes=pointer_prefixes
    )
    interpret_t0 = now_ms()
    interpretation = interpret_parts(
        parts,
        pointer_prefixes=pointer_prefixes,
        query=query,
        exclusions=exclusions,
        parser_query=parser_query,
        unclaimed=unclaimed,
        scope_intakes=scope_intakes,
    )
    timing = {"confirm_pins": interpret_t0 - pins_t0, "interpret_parts": now_ms() - interpret_t0}
    return ConfirmedParts(pins=pins, interpretation=interpretation, timing=timing)


async def resolve_entities(
    parts: list[ParsedPart],
    confirmed: ConfirmedParts,
    *,
    resolver: EntityResolver,
    deadline: float,
) -> list[dict[str, Resolution]]:
    """`per_part_pre_resolved` over `confirmed`'s pins and entity surfaces, timed in
    `confirmed.timing` as ``resolve_entities``."""
    t0 = now_ms()
    resolved = await per_part_pre_resolved(
        parts,
        confirmed.pins,
        surfaces=confirmed.interpretation.entity_surfaces,
        resolver=resolver,
        deadline=deadline,
    )
    confirmed.timing["resolve_entities"] = now_ms() - t0
    return resolved


async def per_part_pre_resolved(
    parts: list[ParsedPart],
    pins: list[dict[str, Resolution]],
    *,
    surfaces: list[dict[str, str]],
    resolver: EntityResolver,
    deadline: float,
) -> list[dict[str, Resolution]]:
    """Batch-resolve the entities unpinned in any part, then give each part its
    entities' resolutions with its pins.

    Each map keys by identity (`ParsedEntity.identity`). An entity resolves through its
    part's surface for it (`PartsInterpretation.entity_surfaces`,
    `surface_resolution.resolve_names`), so an identity two parts post under two surfaces
    resolves once per surface, each in its resolver call; every other request makes
    one.
    An entity pinned everywhere is excluded. Both parsed-entry doors use this map.
    """
    unpinned = resolver_names(parts, pinned=pins, surfaces=surfaces)
    # `resolve_names` reads one surface per identity, so each batch has an identity once.
    batches: list[dict[str, str | None]] = []
    for identity, surface in unpinned:
        batch = next((b for b in batches if identity not in b), None)
        if batch is None:
            batch = {}
            batches.append(batch)
        batch[identity] = surface
    # One batch per surface an identity is posted under, so up to one per part; the
    # request's variable-leg limit bounds how many run at once.
    permits = asyncio.Semaphore(settings().max_variable_concurrency)

    async def _resolve_batch(batch: dict[str, str | None]) -> dict[str, Resolution]:
        async with permits:
            return await _resolve_entities_bounded(
                list(batch),
                resolver=resolver,
                deadline=deadline,
                surfaces={
                    identity: surface for identity, surface in batch.items() if surface is not None
                },
            )

    resolved = await gather_cancelling_siblings(_resolve_batch(batch) for batch in batches)
    by_pair = {
        (identity, batch[identity]): resolution
        for batch, resolutions in zip(batches, resolved, strict=True)
        for identity, resolution in resolutions.items()
    }
    return [
        {
            **{
                entity.identity: by_pair[entity.identity, part_surfaces.get(entity.identity)]
                for entity in part.entities or ()
                if entity.identity not in part_pins
            },
            **part_pins,
        }
        for part, part_pins, part_surfaces in zip(parts, pins, surfaces, strict=True)
    ]


def _echo(inp: ParsedInput, *, params: EntryParams) -> QueryEcho:
    """The answer's echo: the parsed door's, or for a raw_text query a reader read
    (`EntryParams.read_by`) the raw_text door's, its extraction run."""
    if params.read_by is not None:
        return make_query_echo(inp.raw_query or "", extract_skipped=False)
    return QueryEcho(
        entry_path="parsed", raw_query=inp.raw_query, normalized_query=None, extract_skipped=True
    )


def _read_timing(params: EntryParams) -> dict[str, int]:
    """The steps a raw_text request read by a reader books before the door's own: the read
    as `extract`, as the raw_text door books its extraction, and under the reader's step,
    `parser_read` or `fallback_read`. Empty for every other request."""
    read_by = params.read_by
    if read_by is None:
        return {}
    return {"extract": read_by.ms, read_by.step: read_by.ms}


def _read_warnings(params: EntryParams) -> list[Warning]:
    """The warnings of what a raw_text request's reading left out, empty for any other."""
    return list(params.read_by.warnings) if params.read_by is not None else []


def _read_usage(params: EntryParams) -> dict | None:
    """The tokens a raw_text request's read spent, None for any other request and for a
    read that spent none."""
    return params.read_by.usage if params.read_by is not None else None


def refuse_unanswerable(inp: ParsedInput) -> None:
    """Run the checks a resolution request meets in the door before any read, in the
    door's order: the entity count over the deduplicated parts (`check_entity_count`), then
    each part's entities once its excluded ones are left out (`part_entities`) and its open
    roles (`_open_axes_for_part`). Checks needing the graph (pins) are not run; the parser
    service posts none.

    Raises:
        EngineInputError: The door would refuse the request `request_invalid`.
    """
    if inp.target_kind != "resolution":
        return
    deduped = _dedupe_parts_with_indices(inp.parts)
    parts = [part for _, part in deduped]
    check_entity_count(parts, pointer="/input/parts")
    for i, part in deduped:
        resolvable, _ = without_excluded(part)
        part_entities(resolvable, pointer_prefix=f"/input/parts/{i}")
        _open_axes_for_part(resolvable, pointer_prefix=f"/input/parts/{i}")


def studio_route(inp: ParsedInput) -> StudioRoute | None:
    """The Studio route a parsed request's answer carries, read from `inp.analysis`.

    A requires-analysis request at offer or auto moves to Studio (mode auto). A resolution
    at offer or auto answers its parts and offers Studio beside them (mode offer), so a
    question the parser reads as needing analysis still gets the data it names. A
    catalogue or out-of-scope request, and any request at none, carries no route. The
    parser gives no probability."""
    if inp.analysis == "none":
        return None
    match inp.target_kind:
        case "requires_analysis":
            return StudioRoute(mode="auto", probability=None)
        case "resolution":
            return StudioRoute(mode="offer", probability=None)
        case _:
            return None


async def handle(
    inp: ParsedInput,
    *,
    graph: EngineGraphClient,
    resolver: EntityResolver,
    admission: Admission,
    llm: SupportsLLM,
    sdmx: EngineSdmxClient,
    materialise_graph: GraphReader | None,
    materialise_sdmx: MaterialiseSdmxClient | None,
    start_ms: int,
    params: EntryParams,
    rate_cache: RateTableCache | None = None,
    population_memo: OptionsPopulationMemo | None = None,
    place_options_pool: PlaceOptionsPool | None = None,
    scope: CacheScope | None = None,
    read_query: str = "",
    door: EntryPath = "parsed",
) -> AsyncGenerator[Event]:
    """Answer a parsed request (`_answer`), its response carrying the Studio route its
    `analysis` reads as (`studio_route`), whatever a layer-2 entry stored.

    A raw_text query a reader read on the parser contract passes its text as `read_query`
    with `door="raw_text"`, so the fan-out reads the query and labels the fields as the
    raw_text door does. A request a client posts to the parsed door leaves both at their
    defaults."""
    route = studio_route(inp)
    async with aclosing(
        _answer(
            inp,
            graph=graph,
            resolver=resolver,
            admission=admission,
            llm=llm,
            sdmx=sdmx,
            materialise_graph=materialise_graph,
            materialise_sdmx=materialise_sdmx,
            start_ms=start_ms,
            params=params,
            rate_cache=rate_cache,
            population_memo=population_memo,
            place_options_pool=place_options_pool,
            scope=scope,
            read_query=read_query,
            door=door,
        )
    ) as events:
        async for ev in events:
            if route is not None and isinstance(ev, ResponseEvent):
                ev = ResponseEvent(response=ev.response.model_copy(update={"route": route}))
            yield ev


def _intake_message(inp: ParsedInput, exclusions: ParsedExclusions) -> str | None:
    """The message the stated scope reads: the query with each stretch `exclusions`
    admitted blanked where the message is the query, as the raw-text door reads the
    blanked text, else the user's message as posted."""
    if inp.user_message is not None and inp.user_message == inp.raw_query:
        return exclusions.text
    return inp.user_message


async def _answer(
    inp: ParsedInput,
    *,
    graph: EngineGraphClient,
    resolver: EntityResolver,
    admission: Admission,
    llm: SupportsLLM,
    sdmx: EngineSdmxClient,
    materialise_graph: GraphReader | None,
    materialise_sdmx: MaterialiseSdmxClient | None,
    start_ms: int,
    params: EntryParams,
    rate_cache: RateTableCache | None = None,
    population_memo: OptionsPopulationMemo | None = None,
    place_options_pool: PlaceOptionsPool | None = None,
    scope: CacheScope | None = None,
    read_query: str = "",
    door: EntryPath = "parsed",
) -> AsyncGenerator[Event]:
    """Answer a parsed request, from `scope`'s layer 2 when it has the same input.

    A fresh run reports its health to `scope` so the caller stores only a complete
    answer. Direct callers may omit `scope`.

    A request whose `target_kind` is not resolution answers before any part is read
    (`_disposition_events`). Parts that post their unit as `ParsedPart.unit` read it best
    effort, as the raw-text door reads its typed unit phrase. A part reads the form and base
    it posts as `ParsedPart.quantity`, and one that posts none reads as a plain amount or
    count (`quantity.posted_quantity_answer`)."""
    if inp.target_kind != "resolution":
        async with aclosing(
            _disposition_events(
                inp, resolver=resolver, start_ms=start_ms, params=params, scope=scope
            )
        ) as events:
            async for ev in events:
                yield ev
        return
    parts_with_indices = _dedupe_parts_with_indices(inp.parts)
    original_indices = [i for i, _ in parts_with_indices]
    parts = [p for _, p in parts_with_indices]
    # What the query leaves out is read before the stated scope, which reads the user's
    # message with each admitted stretch blanked where the message is the query, as the
    # raw-text door reads the blanked text.
    exclusions = parsed_exclusions(parts, query=inp.raw_query or "")
    scope_intakes = part_scope_intakes(
        message=_intake_message(inp, exclusions),
        part_texts=[scope_text(part) for part in parts],
        carried=inp.carried_entries or (),
    )

    if scope is not None:
        cached = await scope.lookup_parsed_input(
            inp,
            stated_scopes=scope_intakes,
            reader=params.read_by.reader if params.read_by is not None else None,
            llm_usage=_read_usage(params),
        )
        if cached is not None:
            async with aclosing(
                scope.hit_events(
                    cached,
                    start_ms=start_ms,
                    place_options=replayed_place_options(
                        stream=params.stream_option_coverage,
                        graph=graph,
                        sdmx=sdmx,
                        materialise_graph=materialise_graph,
                        materialise_sdmx=materialise_sdmx,
                        pool=place_options_pool,
                        coverage=params.coverage,
                        population_memo=population_memo,
                    ),
                )
            ) as hit:
                async for ev in hit:
                    yield ev
            return

    # A raw_text request a reader read reads its parts as the raw-text door's extraction
    # read the query (`parser_parts.read_parser_parts`), and its stated scope from them.
    parser_query = (read_query or None) if params.read_by is not None else None
    name_corrections: tuple[NameCorrection, ...] = ()
    unclaimed: tuple[str, ...] = ()
    if parser_query is not None:
        # The query's words are read as the raw-text door reads them, with each admitted
        # stretch blanked: compared measures stay separate parts, and the stretches no
        # field claims reach the bind of a one-part request.
        query_reading = read_parser_query(
            parts, query=exclusions.text if exclusions.read else parser_query
        )
        parts, unclaimed = query_reading.parts, query_reading.unclaimed
        # Two independent resolver reads; gather raises a fault in either as itself. A part
        # whose posted sources leave it none answers before any step (`fanout`
        # `empty_scope_result`), so neither read resolves its places.
        sourced = [i for i, part in enumerate(parts) if _leaves_a_source(part)]
        name_corrections, read_sourced = await asyncio.gather(
            parser_name_corrections(
                [parts[i] for i in sourced],
                query=parser_query,
                unclaimed=unclaimed,
                resolver=resolver,
                deadline=params.deadline,
            ),
            read_parser_parts(
                [parts[i] for i in sourced],
                query=parser_query,
                resolver=resolver,
                deadline=params.deadline,
            ),
        )
        read = list(parts)
        for i, part in zip(sourced, read_sourced, strict=True):
            read[i] = part
        if read != parts:
            parts = read
            exclusions = parsed_exclusions(parts, query=inp.raw_query or "")
            scope_intakes = part_scope_intakes(
                message=_intake_message(inp, exclusions),
                part_texts=[scope_text(part) for part in parts],
                carried=inp.carried_entries or (),
            )

    # Confirm pins before fan-out, preserving original indices for refusal pointers.
    check_entity_count(parts, pointer="/input/parts")
    pointer_prefixes = [f"/input/parts/{i}" for i in original_indices]
    confirmed = await confirm_and_interpret(
        parts,
        graph=graph,
        resolver=resolver,
        pointer_prefixes=pointer_prefixes,
        query=inp.raw_query or "",
        exclusions=exclusions,
        parser_query=parser_query,
        unclaimed=unclaimed,
        scope_intakes=scope_intakes,
    )
    pins, interpretation = confirmed.pins, confirmed.interpretation
    alone = parsed_sources_alone(parts, query=parser_query) if parser_query is not None else None
    table_words = alone.table_words if alone is not None else None
    confirmed.timing.update(_read_timing(params))
    unit_best_effort = any(part.unit is not None for part in parts)
    variable_texts = interpretation.variable_texts
    all_dates = [d for dates in interpretation.dates for d in dates]

    entities_flat = list(
        dict.fromkeys(
            words.get(identity, identity)
            for identities, words in zip(
                interpretation.entities, interpretation.entity_words, strict=True
            )
            for identity in identities
        )
    )
    echo = _echo(inp, params=params)
    yield InterpretationEvent(
        variables=variable_texts,
        entities=entities_flat,
        dates=[date.restated() for date in all_dates],
        expected_results=len(variable_texts),
    )

    if len(variable_texts) == 1:
        out = _FanOutResult()
        async with aclosing(
            _run_variables_streaming(
                variable_texts,
                entities=interpretation.entities[0],
                date_request=interpretation.date_requests[0],
                query=interpretation.query_text if read_query else "",
                query_text=(interpretation.query_text or None) if read_query else None,
                unclaimed=unclaimed,
                door=door,
                pac=params.pac,
                graph=graph,
                resolver=resolver,
                admission=admission,
                llm=llm,
                binder=params.binder,
                sdmx=sdmx,
                materialise_graph=materialise_graph,
                materialise_sdmx=materialise_sdmx,
                rate_cache=rate_cache,
                population_memo=population_memo,
                place_options_pool=place_options_pool,
                base_timing=confirmed.timing,
                pre_resolved=pins[0] or None,
                entity_surfaces=interpretation.entity_surfaces[0] or None,
                entity_words=interpretation.entity_words[0] or None,
                deadline=params.deadline,
                degrade_on_error=False,
                use_semaphore=False,
                out=out,
                include_option_coverage=params.include_option_coverage,
                stream_slot_options=params.stream_option_coverage,
                include_observations=params.include_observations,
                stream_observations=params.stream_observations,
                per_variable_role_queries=interpretation.role_queries,
                per_variable_entity_roles=interpretation.entity_roles,
                per_variable_member_entities=interpretation.member_entities,
                per_variable_whole_entities=interpretation.whole_entities,
                per_variable_unit_texts=interpretation.unit_texts,
                unit_text_best_effort=unit_best_effort,
                per_variable_source_scopes=interpretation.source_scopes,
                per_variable_source_codes=interpretation.source_codes,
                per_variable_qualifiers=interpretation.qualifiers,
                per_variable_dropped_qualifier_phrases=interpretation.dropped_phrases,
                per_variable_exclusions=interpretation.exclusions,
                per_variable_operations=interpretation.operations,
                per_variable_open_axes=interpretation.open_axes,
                per_variable_separate=interpretation.separate,
                per_variable_scope_intakes=scope_intakes,
                per_variable_table_words=table_words,
                per_variable_quantities=interpretation.quantities,
                coverage=params.coverage,
            )
        ) as events:
            async for ev in events:
                yield ev
        if alone is not None and len(out.regions) == 1 and read_as_catalogue(out.regions):
            if scope is not None:
                scope.note_health(timed_out=out.timed_out, degraded_leg=any_degraded(out.regions))
            async with aclosing(
                _catalogue_answer_events(
                    inp,
                    parts,
                    interpretation,
                    out,
                    query=parser_query or "",
                    resolver=resolver,
                    start_ms=start_ms,
                    params=params,
                    scope=scope,
                )
            ) as events:
                async for ev in events:
                    yield ev
            return
        for ev in out.withheld:
            yield ev
        region = interpretation.interpreted(out.regions[0], 0, max_candidates=params.max_candidates)
        if name_corrections:
            region = dataclasses.replace(region, name_corrections=name_corrections)
        if scope is not None:
            scope.note_health(timed_out=out.timed_out, degraded_leg=any_degraded(out.regions))
        total_usage = sum_usage(_read_usage(params), region.llm_usage)
        response = assemble_region(
            region,
            query="",
            extra_warnings=_read_warnings(params),
            start_ms=start_ms,
            engine_build=build_commit(),
            max_candidates=params.max_candidates,
            include_observations=params.include_observations,
            include_skills=params.include_skills,
            skills_index=params.skills_index,
            llm_usage=total_usage,
            echo=echo,
        )
        response = await listed_sources(
            response,
            [region],
            coverage=params.coverage,
            deadline=params.deadline,
            timed_out=out.timed_out,
        )
        for event in answer_events(response):
            yield event
        slot_options_warnings: list[Warning] = []
        late_departures: list[LateDepartures] = []
        incomplete: list[str] = []
        async with aclosing(
            _stream_slot_options(
                [region],
                deadline=params.deadline,
                warnings_out=slot_options_warnings,
                late_departures_out=late_departures,
                incomplete_out=incomplete,
                response=response,
                answered=[region],
                coverage=params.coverage,
            )
        ) as events:
            async for ev in events:
                yield ev
        if scope is not None:
            scope.note_health(trailing_incomplete=bool(incomplete))
        yield DoneEvent(
            elapsed_ms=now_ms() - start_ms,
            timed_out=out.timed_out,
            degraded_leg=any_degraded(out.regions),
            trace_id=get_trace_id(),
            telemetry=DoneTelemetry(llm_usage=total_usage),
            warnings=slot_options_warnings,
            late_departures=late_departures,
        )
        return

    # Each leg receives its overrides. Unpinned names share one batch,
    # then each part's pins overlay the shared results.
    per_variable_pre_resolved = await resolve_entities(
        parts, confirmed, resolver=resolver, deadline=params.deadline
    )

    out = _FanOutResult()
    async with aclosing(
        _run_variables_streaming(
            variable_texts,
            entities=[],
            date_request=None,
            query=interpretation.query_text if read_query else "",
            door=door,
            pac=params.pac,
            graph=graph,
            resolver=resolver,
            admission=admission,
            llm=llm,
            binder=params.binder,
            sdmx=sdmx,
            materialise_graph=materialise_graph,
            materialise_sdmx=materialise_sdmx,
            rate_cache=rate_cache,
            population_memo=population_memo,
            place_options_pool=place_options_pool,
            base_timing=confirmed.timing,
            pre_resolved=None,
            deadline=params.deadline,
            degrade_on_error=True,
            use_semaphore=True,
            out=out,
            include_option_coverage=params.include_option_coverage,
            stream_slot_options=params.stream_option_coverage,
            include_observations=params.include_observations,
            stream_observations=params.stream_observations,
            per_variable_entities=interpretation.entities,
            per_variable_date_requests=interpretation.date_requests,
            per_variable_role_queries=interpretation.role_queries,
            per_variable_entity_roles=interpretation.entity_roles,
            per_variable_member_entities=interpretation.member_entities,
            per_variable_whole_entities=interpretation.whole_entities,
            per_variable_entity_surfaces=interpretation.entity_surfaces,
            per_variable_entity_words=interpretation.entity_words,
            per_variable_unit_texts=interpretation.unit_texts,
            unit_text_best_effort=unit_best_effort,
            per_variable_source_scopes=interpretation.source_scopes,
            per_variable_source_codes=interpretation.source_codes,
            per_variable_qualifiers=interpretation.qualifiers,
            per_variable_dropped_qualifier_phrases=interpretation.dropped_phrases,
            per_variable_exclusions=interpretation.exclusions,
            per_variable_pre_resolved=per_variable_pre_resolved,
            per_variable_operations=interpretation.operations,
            per_variable_open_axes=interpretation.open_axes,
            per_variable_separate=interpretation.separate,
            per_variable_scope_intakes=scope_intakes,
            per_variable_table_words=table_words,
            per_variable_quantities=interpretation.quantities,
            coverage=params.coverage,
        )
    ) as events:
        async for ev in events:
            yield ev

    if alone is not None and len(out.regions) == len(parts) and read_as_catalogue(out.regions):
        if scope is not None:
            scope.note_health(timed_out=out.timed_out, degraded_leg=any_degraded(out.regions))
        async with aclosing(
            _catalogue_answer_events(
                inp,
                parts,
                interpretation,
                out,
                query=parser_query or "",
                resolver=resolver,
                start_ms=start_ms,
                params=params,
                scope=scope,
            )
        ) as events:
            async for ev in events:
                yield ev
        return
    for ev in out.withheld:
        yield ev

    regions = [
        dataclasses.replace(
            interpretation.interpreted(region, i, max_candidates=params.max_candidates),
            name_corrections=name_corrections or region.name_corrections,
        )
        for i, region in enumerate(out.regions)
    ]

    async with aclosing(
        _stream_combined_regions(
            regions,
            initial_llm_usage=_read_usage(params),
            query="",
            extra_warnings=_read_warnings(params),
            echo=echo,
            timed_out=out.timed_out,
            graph=graph,
            start_ms=start_ms,
            params=params,
            # Built once every part's source scope has exited, so the reads run
            # through the request's catalogue.
            preview_reads=ComponentReads(
                graph=graph,
                sdmx=sdmx,
                coverage=params.coverage,
                materialise_graph=materialise_graph,
                materialise_sdmx=materialise_sdmx,
                rate_cache=rate_cache,
                deadline=params.deadline,
                catalogue=current_catalogue(),
            ),
            scope=scope,
        )
    ) as events:
        async for event in events:
            yield event
    return


def _scope_references(
    scopes: Sequence[SourceScope | SourceRefusal | None],
) -> tuple[SourceReference, ...]:
    """The references the parts' included mentions resolved to (`compile_part_sources`), a
    collection's members each, in posted order without repeats."""
    named: dict[str, SourceReference] = {}
    for scope in scopes:
        if not isinstance(scope, SourceScope):
            continue
        for mention, reference in zip(scope.mentions, scope.references, strict=True):
            if mention.polarity != "include" or reference is None:
                continue
            members = reference.members if isinstance(reference, SourceCollection) else (reference,)
            for member in members:
                named.setdefault(member.ref, member)
    return tuple(named.values())


def _leaves_a_source(part: ParsedPart) -> bool:
    """Whether `part`, a reader's, leaves itself a source to answer from: its posted
    sources, soft as `interpret_parts` reads a reader's (`without_unmatched_sources`),
    compile to a scope admitting one, or it posts none. A part they leave none, or whose
    sources refuse, answers with no step run (`fanout` `empty_scope_result`,
    `source_refusal_result`)."""
    if not part.sources:
        return True
    scope = compile_part_sources(
        without_unmatched_sources(part)[0],
        catalogue=current_catalogue(),
        pointer_prefix="",
        refuse_empty=False,
    )
    return scope is None or (isinstance(scope, SourceScope) and bool(scope.allowed))


def _posted_references(parts: Sequence[ParsedPart]) -> tuple[SourceReference, ...]:
    """The sources `parts` post resolved against the request's catalogue
    (`compile_part_sources`, `_scope_references`), mentions that resolve to none left
    out."""
    scopes = [
        compile_part_sources(
            part,
            catalogue=current_catalogue(),
            pointer_prefix=f"/input/parts/{i}",
            refuse_empty=False,
        )
        for i, part in enumerate(parts)
        if part.sources
    ]
    return _scope_references(scopes)


async def _catalogue_answer_events(
    inp: ParsedInput,
    parts: Sequence[ParsedPart],
    interpretation: PartsInterpretation,
    out: _FanOutResult,
    *,
    query: str,
    resolver: EntityResolver,
    start_ms: int,
    params: EntryParams,
    scope: CacheScope | None,
) -> AsyncGenerator[Event]:
    """The catalogue answer of a parser-read resolution whose text names sources alone
    and whose every part reads as a catalogue question (`region.result.read_as_catalogue`),
    once its recall in `out` ends: the sources its parts' mentions resolved to
    (`compile_part_sources`), the place its entities confirm, its legs' usage and health.

    Buffered `step` events go out ahead of the answer, in order; the other buffered events
    describe measures absent from the answer and are dropped (`_FanOutResult.withheld`). The
    answer reads the query beyond the parts, which it notes as read
    (`degraded_reads.note_words_read`)."""
    await cancel_trailing_tasks(out.regions)
    for ev in out.withheld:
        if isinstance(ev, StepEvent):
            yield ev
    note_words_read(query)
    usage = None
    for region in out.regions:
        usage = sum_usage(usage, region.llm_usage)
    references = _scope_references(interpretation.source_scopes)
    logger.info(
        "parsed: parser reading names sources only; answering catalogue (parts=%d, sources=%s)",
        len(parts),
        ",".join(r.ref for r in references),
    )
    entities = [entity for part in parts for entity in part.entities or ()]
    catalogue = inp.model_copy(
        update={"target_kind": "catalogue", "parts": [], "entities": entities or None}
    )
    async with aclosing(
        _disposition_events(
            catalogue,
            resolver=resolver,
            start_ms=start_ms,
            params=params,
            scope=scope,
            sources=references,
            llm_usage=usage,
            timed_out=out.timed_out,
            degraded=any_degraded(out.regions),
        )
    ) as events:
        async for ev in events:
            yield ev


async def _confirmed_country(
    texts: Sequence[str], *, resolver: EntityResolver, deadline: float
) -> GraphRef | None:
    """The one country `texts` resolve to, or None when they resolve to none or to two,
    as the raw-text door confirms a catalogue or declined answer's place."""
    names = list(dict.fromkeys(name for text in texts if (name := text.strip())))
    if not names:
        return None
    resolutions = await await_bounded(resolver.resolve(names), deadline=deadline)
    countries = {
        r.entity.dcid: r.entity
        for r in resolutions
        if isinstance(r, Resolved) and r.entity.kind == "country"
    }
    if len(countries) != 1:
        return None
    (country,) = countries.values()
    return GraphRef(ref=country.dcid, label=country.name)


async def _disposition_events(
    inp: ParsedInput,
    *,
    resolver: EntityResolver,
    start_ms: int,
    params: EntryParams,
    scope: CacheScope | None,
    sources: Sequence[SourceReference] | None = None,
    llm_usage: dict | None = None,
    timed_out: bool = False,
    degraded: bool = False,
) -> AsyncGenerator[Event]:
    """Answer a catalogue, out-of-scope or requires-analysis request as the raw-text door
    answers one after extraction, with no recall or bind.

    A catalogue answer a parser-read resolution falls back to after its recall
    (`_catalogue_answer_events`) passes the `sources` its parts named, which replace the
    scan, the usage of its legs (`llm_usage`) and their health (`timed_out`, `degraded`).

    `scope.sources` are the sources its topics post (`_posted_references`), in whatever
    language the query writes them, followed by every other source `raw_query` names,
    scanned against its topics (its parts' variable texts) as the raw-text door scans a
    question against its measures (`source_scan.scan_sources`). The scan reads the posted
    sources and each posted entity as the read's requests (`parser_source_requests`,
    `entity_source_requests`), so an organisation the reading posts as an entity, "OECD",
    names its source, while a party names none. Beside a topic a contested hit names none, and a scan that fails adds none and keeps the answer out of the
    response cache.
    `scope.place` is the one country the posted entities, the request's and its parts',
    other than excluded ones, confirm, with no place on a resolver failure or timeout, as
    on the raw-text door."""
    posted_entities = [
        *(inp.entities or ()),
        *(e for part in inp.parts for e in part.entities or ()),
    ]
    places = list(dict.fromkeys(e.text for e in posted_entities if not e.excluded))
    measures = [part.variable_text for part in inp.parts]
    timing: dict[str, int] = _read_timing(params)
    named: tuple[SourceReference, ...] = tuple(sources or ())
    if sources is None:
        named = _posted_references(inp.parts)
    if sources is None and inp.raw_query:
        scan_t0 = now_ms()
        try:
            dictionary = source_dictionary(current_catalogue())
            scan = scan_sources(
                inp.raw_query,
                dictionary=dictionary,
                measures=measures,
                entity_spans=places,
                index=get_index(),
                requests=[
                    *parser_source_requests(inp.parts),
                    *entity_source_requests([entity.text for entity in posted_entities]),
                ],
            )
        except Exception as exc:
            logger.warning("parsed scope.sources: source scan failed", exc_info=True)
            note_lost_read("source_scan", exc, cut=True)
        else:
            naming = [
                hit
                for hit in scan.hits
                if not (measures and hit.contested) and hit_references(hit, dictionary=dictionary)
            ]
            kept = {reference.ref for reference in named}
            named += tuple(
                reference
                for reference in named_references(naming, dictionary=dictionary)
                if reference.ref not in kept
            )
        timing["source_scan"] = now_ms() - scan_t0
    check_t0 = now_ms()
    try:
        place = await _confirmed_country(places, resolver=resolver, deadline=params.deadline)
    except TimeoutError:
        place, timed_out = None, True
    except Exception:
        logger.warning("parsed scope.place: resolver failed", exc_info=True)
        place, degraded = None, True
    timing["entity_check"] = now_ms() - check_t0
    if scope is not None:
        scope.note_health(timed_out=timed_out, degraded_leg=degraded)

    echo = _echo(inp, params=params)
    diag = make_diagnostics(
        build_commit(),
        _read_warnings(params),
        timing,
        now_ms() - start_ms,
        llm_usage=sum_usage(_read_usage(params), llm_usage),
    )
    answer_scope = Scope(
        place=place,
        sources=[ScopeSource(ref=r.ref, label=r.label, kind=r.kind) for r in named],
    )
    match inp.target_kind:
        case "catalogue":
            response = CatalogueAnswer(query_echo=echo, diagnostics=diag, scope=answer_scope)
        case "out_of_scope" | "requires_analysis" as reason:
            response = DeclinedAnswer(
                query_echo=echo, diagnostics=diag, reason=reason, scope=answer_scope
            )
        case _:
            raise AssertionError(f"not a disposition kind: {inp.target_kind!r}")
    for ev in _terminal_events(
        response, start_ms=start_ms, timed_out=timed_out, degraded_leg=degraded
    ):
        yield ev
