"""Pure key builders and storage gates for the two-layer response cache and its part memo.

Every key hashes RFC 8785 canonical JSON with SHA-256. The layers' shared scope
includes request options, the engine fingerprint, day, graph generation,
coverage stamp, and conversion catalogue revision; token changes invalidate
both layers.
Layer 1 adds the normalised query. Layer 2 adds the effective extraction
and raw-text signals, or a parsed request's input with the scope each part states in
place of the user's message and included entries (`parsed_key`). The part memo keys a
resubmitted identity on its whole payload, the engine options and the same stamps.
The `l1_`, `l2_` and `m_` prefixes separate keys.
Entry encoding and storability checks also live here.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import asdict
from typing import TYPE_CHECKING, Literal, NamedTuple

import rfc8785
from pydantic import BaseModel

from dfo_apis.search.models.doors.request import (
    Operation,
    ParsedInput,
    ResolveOptions,
    ResubmitIdentityPayload,
    SourceMention,
)
from dfo_apis.search.models.doors.response import (
    RESOLVE_RESPONSE_ADAPTER,
    ROW_IDENTITY,
    ROW_IDENTITY_CONTEXT,
    NoDataPart,
    Part,
    ResolveResponse,
)
from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.parts.warning_codes import (
    ALTERNATES_UNEVALUATED,
    AVAILABILITY_PROBE_FAILED,
    MEMBERS_ABSENT_FROM_GRAPH,
    MEMBERSHIP_UNVERIFIED,
    OBSERVATIONS_BULK_FETCH_FAILED,
    OBSERVATIONS_PROBE_FAILED,
    OBSERVATIONS_TIMED_OUT,
    OPTION_COVERAGE_PROBE_FAILED,
    OPTION_COVERAGE_TIMED_OUT,
    ROLE_DECLARATION_UNVERIFIED,
    UN_SYSTEM_UNAVAILABLE,
    UNIT_CONVERSION_UNAVAILABLE,
)
from dfo_apis.search.reading.matches.qualifier_match import (
    CodedQualifier,
    QualifierMatch,
    recall_text,
)
from dfo_apis.search.reading.model_reads.extract import ExtractedDate
from dfo_apis.search.reading.model_reads.extracted import ExtractedEntity
from dfo_apis.search.reading.words.normalise import normalise_query
from search.engine.envelope import make_diagnostics, make_query_echo, now_ms
from search.engine.events import DoneEvent, Event, LateDepartures, ResponseEvent
from search.engine.region.result import RegionResult

# Warnings that mark an answer a dependency could not complete: the skills index not yet
# built (an index that may omit published skills is judged by its state, `is_storable`), a UN
# System Data Commons read that failed (`_is_unstorable_warning`), the member walk that settles a role-bearing answer's members, the
# role declarations a population re-reads, the conversion catalogue its unit conversion
# offer reads, the presence read of an alternate, and the option-coverage, availability and
# observation reads that failed or ran past the deadline. An elected member the graph read did not return
# (`members_absent_from_graph`) can be a transient drop, so that answer is not kept either.
_UNSTORABLE_WARNING_CODES = frozenset(
    {
        "skills_index_unavailable",
        UN_SYSTEM_UNAVAILABLE,
        ALTERNATES_UNEVALUATED,
        MEMBERSHIP_UNVERIFIED,
        MEMBERS_ABSENT_FROM_GRAPH,
        ROLE_DECLARATION_UNVERIFIED,
        UNIT_CONVERSION_UNAVAILABLE,
        OPTION_COVERAGE_PROBE_FAILED,
        OPTION_COVERAGE_TIMED_OUT,
        AVAILABILITY_PROBE_FAILED,
        OBSERVATIONS_PROBE_FAILED,
        OBSERVATIONS_TIMED_OUT,
        OBSERVATIONS_BULK_FETCH_FAILED,
    }
)

if TYPE_CHECKING:
    from dfo_apis.search.reading.model_reads.exclusion_read import ExcludedSource, LeftOut


def _resolved_options(options: ResolveOptions | None, *, max_candidates: int) -> dict[str, object]:
    """Apply option defaults beside the server's candidate cap, so changing the cap
    changes the key."""
    if options is None:
        return {
            "max_candidates": max_candidates,
            "include_option_coverage": False,
            "include_observations": False,
            "include_skills": False,
        }
    return {
        "max_candidates": max_candidates,
        "include_option_coverage": bool(options.include_option_coverage),
        "include_observations": bool(options.include_observations),
        "include_skills": bool(options.include_skills),
    }


def scope_document(
    *,
    schema_version: int,
    options: ResolveOptions | None,
    max_candidates: int,
    seam_default: bool,
    qualifier_coverage: Literal["log", "refuse"],
    stated_word_bar: float,
    build_commit: str,
    binder: str,
    model: str,
    engine_model: str,
    move_decision_model: str,
    seed: int | None,
    today: str,
    graph_generation: str,
    coverage_stamp: str,
    conversion_catalogue: str | None,
    origin_catalogue: str,
    un_system_enabled: bool,
    definition_rows: bool,
    bundle: bool = False,
    studio_routing: Mapping[str, object] | None = None,
    party_totals_left_out: bool = False,
    counts_bound_options: bool = False,
) -> dict:
    """Build shared key material from caller-supplied values.

    Includes the schema, defaulted response options, effective candidate cap,
    place-as-constraint default, qualifier coverage mode and the rating threshold applied to its words, build commit, the binder the
    request resolved to and the model it answers with, the engine's Gemini model, which
    runs extraction and every other model call whichever binder answers, the decision
    model the Gemini route asks the house move's questions
    (`SearchSettings.move_decision_model`), whose answers decide where a part answers,
    seed, day, graph
    and coverage
    stamps, the revision of the conversion catalogue the request
    bound (None when it bound none), and the build of the origin catalogue it bound with
    its UN System setting, which decide what provenances an answer admits.
    `definition_rows` is whether the request stores the definition rows of the ids its
    answer names (`definition_rows.definitions_first`): an answer stored without them names
    ids `/v2` may not know, so it never serves a request that must send only stored ids. The
    member appears only when it is true, so a request that stores no rows keys as it would
    without the member. The
    cap, the
    place default, the coverage mode and its bar can change answers without changing the build
    commit. A catalogue
    reload changes the revision or build and not the graph generation. Each stamp is
    captured once and invalidates both layers when it changes. `bundle` marks a request
    that streams trailing events: its entry is the event bundle (`to_bundle`), which a
    buffered request's entry is not. Without trailing events both transports answer the
    same response and share one entry. `studio_routing` is the routing a routed request runs
    under (`studio_router.StudioRouting.key_document`), None for any other request, so a
    routed answer is never served to a request that did not ask for routing, nor to one
    routed under other thresholds or questions. `party_totals_left_out` is whether the
    request's fresh answers leave party totals out of their previews
    (`observations.party_totals.leaves_party_totals_out`), as route 4's do.
    `counts_bound_options` is whether its answers count the other values of a bound slot
    (`bound_options.counts_bound_options`), as routes 4 and 7 do. Each member appears only
    when it is true, so a version 1 request keys as it did without it.
    """
    document = {
        "schema_version": schema_version,
        "response_options": _resolved_options(options, max_candidates=max_candidates),
        "seam_default": seam_default,
        "qualifier_coverage": qualifier_coverage,
        "stated_word_bar": stated_word_bar,
        "build_commit": build_commit,
        "binder": binder,
        "model": model,
        "engine_model": engine_model,
        "move_decision_model": move_decision_model,
        "seed": seed,
        "today": today,
        "graph_generation": graph_generation,
        "coverage_stamp": coverage_stamp,
        "conversion_catalogue": conversion_catalogue,
        "origin_catalogue": origin_catalogue,
        "un_system_enabled": un_system_enabled,
        "bundle": bundle,
        "studio_routing": dict(studio_routing) if studio_routing is not None else None,
    } | ({"definition_rows": True} if definition_rows else {})
    if party_totals_left_out:
        document["party_totals_left_out"] = True
    if counts_bound_options:
        document["counts_bound_options"] = True
    return document


def _digest(prefix: str, document: dict) -> str:
    canonical = rfc8785.dumps(document)
    return f"{prefix}_{hashlib.sha256(canonical).hexdigest()}"


class KeyedExclusion(NamedTuple):
    """A stretch of the query the layer-2 key states (`layer2_key`): `stretch`, `parts`, the
    positions in the request's variables of the parts it qualifies, and `quoted`, whether the
    response can quote its words: one a part judges or discloses, and one leaving out an
    organisation by its bare name, whose warning quotes it ("excluding the World Bank").
    Any other stretch leaves out sources alone, which the source scope applies, and the
    response shows its sources and not its words ("excluding data from the CRS")."""

    stretch: LeftOut
    parts: tuple[int, ...]
    quoted: bool


def _exclusions_document(
    exclusions: Sequence[KeyedExclusion], *, parts: int
) -> list[dict[str, list[dict[str, object]]]]:
    """What the `exclusions` qualifying each of `parts` parts leave out, in part order: the
    sources the unquoted stretches leave out, each by its references, its reading and the
    parties it may name (`_excluded_source_document`), and each quoted stretch with the words
    it judges, the words naming what it leaves out and its sources, each list sorted. Two
    wordings that leave the same sources out of the same parts, with no words the response
    quotes, key alike: "excluding data from the CRS" and "leaving out CRS data"; one source
    read as an organisation by its bare name, as an organisation publishing the numbers and
    as a table keys apart, since only the first warns."""

    def ordered(documents: list[dict[str, object]]) -> list[dict[str, object]]:
        unique = {rfc8785.dumps(document): document for document in documents}  # ty: ignore[invalid-argument-type]  # rfc8785 checks values
        return [unique[key] for key in sorted(unique)]

    out: list[dict[str, list[dict[str, object]]]] = []
    for part in range(parts):
        held = [exclusion for exclusion in exclusions if part in exclusion.parts]
        out.append(
            {
                "sources": ordered(
                    [
                        _excluded_source_document(source)
                        for exclusion in held
                        if not exclusion.quoted
                        for source in exclusion.stretch.sources
                    ]
                ),
                "quoted": ordered(
                    [
                        {
                            "phrase": exclusion.stretch.phrase,
                            "shown": exclusion.stretch.shown,
                            "left_out": sorted(exclusion.stretch.things),
                            "sources": ordered(
                                [
                                    _excluded_source_document(source)
                                    for source in exclusion.stretch.sources
                                ]
                            ),
                        }
                        for exclusion in held
                        if exclusion.quoted
                    ]
                ),
            }
        )
    return out


def _excluded_source_document(source: ExcludedSource) -> dict[str, object]:
    """A source a stretch leaves out, as the response reads it: its references, its reading,
    an organisation named by its bare name (`organisation`), an organisation publishing the
    numbers (`publisher`) or a table (`source`), and the parties the entity pack stores for
    it, which an organisation's warning may name."""
    reading = (
        ("publisher" if source.publisher else "organisation") if source.organisation else "source"
    )
    return {
        "refs": sorted(source.refs),
        "reading": reading,
        "parties": sorted(source.parties),
    }


def layer1_key(*, query: str, scope: dict) -> str:
    """Key on the normalised query string alone, on top of the shared scope."""
    document = {"scope": scope, "query": normalise_query(query)}
    return _digest("l1", document)


def _qualifier_match_sort_key(match: QualifierMatch) -> tuple[str, str, str, str]:
    """Sort matches by their four string fields for stable cache keys."""
    return (match.code_system, match.code_dcid, match.source, match.matched_text)


def _coded_qualifier_sort_key(
    qualifier: CodedQualifier,
) -> tuple[str, tuple[tuple[str, str, str, str], ...]]:
    """Sort by phrase and sorted match content, independent of extraction order."""
    return (
        qualifier.phrase,
        tuple(_qualifier_match_sort_key(match) for match in qualifier.matches),
    )


def _variable_qualifiers_document(
    variables: Sequence[str], variable_qualifiers: Sequence[tuple[CodedQualifier, ...]]
) -> dict[str, dict[str, object]]:
    """Build each variable's qualifier sidecar for the layer-2 key.

    `recall_text` preserves extraction order because that order can change the
    composed retrieval input. The qualifier list is sorted by content because
    binding and warnings depend on its set, not extraction order. Variables
    without qualifiers are omitted. Both input sequences are parallel.
    """
    return {
        variable: {
            "recall_text": recall_text(variable, qualifiers),
            "qualifiers": [
                {
                    "phrase": qualifier.phrase,
                    "matches": [
                        asdict(match)
                        for match in sorted(qualifier.matches, key=_qualifier_match_sort_key)
                    ],
                }
                for qualifier in sorted(qualifiers, key=_coded_qualifier_sort_key)
            ],
        }
        for variable, qualifiers in zip(variables, variable_qualifiers, strict=True)
        if qualifiers
    }


def _per_variable_document(
    variables: Sequence[str], items: Sequence[Sequence[Operation | SourceMention]]
) -> dict[str, list[dict[str, object]]]:
    """Build each variable's operations or source mentions for the layer-2 key, in query
    order.

    Order is kept because each part echoes them in that order. Variables without any are
    omitted. Both input sequences are parallel.
    """
    return {
        variable: [item.model_dump(mode="json") for item in variable_items]
        for variable, variable_items in zip(variables, items, strict=True)
        if variable_items
    }


def layer2_key(
    *,
    variables: Sequence[str],
    entities: Sequence[ExtractedEntity],
    dates: Sequence[ExtractedDate],
    dropped_qualifiers: Sequence[str],
    variable_qualifiers: Sequence[tuple[CodedQualifier, ...]],
    operations: Sequence[tuple[Operation, ...]],
    sources: Sequence[tuple[SourceMention, ...]],
    role_contradictions: Sequence[Mapping[str, object]],
    query_text_qualifier_matches: Sequence[Mapping[str, object]],
    query_text_qualifier_ties: Sequence[Mapping[str, object]],
    query_text_qualifier_readings: Sequence[Mapping[str, object]],
    query_text_qualifier_occurrences: Sequence[Mapping[str, object]],
    unsupported_qualifier_phrases: Sequence[str],
    declared_default_trigger_words: Sequence[Mapping[str, str]],
    declared_default_slots_named: Sequence[str],
    scope: dict,
    query_text_value_source: str | None = None,
    sources_alone: Sequence[str] | None = None,
    source_codes: Sequence[str | None] = (),
    unit_texts: Sequence[str | None] = (),
    separate: Sequence[bool] = (),
    written_variable_phrases: Sequence[str | None] = (),
    every_member_axes: Sequence[str | None] = (),
    extraction_warnings: Sequence[Warning] = (),
    measure_qualifiers: Sequence[tuple[str, ...]] = (),
    open_axes: Sequence[frozenset[str]] = (),
    stated_scopes: Sequence[Mapping[str, object] | None] = (),
    exclusions: Sequence[KeyedExclusion] = (),
    source_requests: AbstractSet[
        tuple[str, str, tuple[tuple[frozenset[str], str, bool], ...]]
    ] = frozenset(),
    unread_sources: Sequence[str] = (),
) -> str:
    """Key the effective extraction and raw-text signals over the shared scope.

    Full entity objects preserve directional roles. `variable_qualifiers`
    retains typed phrases absent from `variables`. Phrase text reaches warnings
    and resolved qualifiers. Its `recall_text` stays in extraction order because
    phrase containment can change the retrieval input, while qualifier records
    are sorted because binding depends on their set. `operations` runs parallel to
    `variables`. Each part echoes its operations and passes their phrases to binding. `sources` runs
    parallel to `variables` too: the source mentions each part compiles, in query order, as
    the part echoes them, so "aid to Kenya" and "aid to Kenya excluding the CRS" keep
    separate entries. `source_codes` runs parallel to `variables` when given and has the
    publisher code the query names for each (`source_code.scan_source_codes`). The key states
    them and adds nothing when none is written. `unit_texts` runs parallel to `variables`
    when given and has the unit text extraction peeled from each
    (`ExtractionResult.unit_texts`), the part's unit request beside the request-wide
    one `dropped_qualifiers` contains. The key states them and adds nothing when none is peeled.
    `measure_qualifiers` runs parallel to `variables` when given and has the words that
    narrow each variable's measure, which only its part reads. The key states the
    variables that have some and adds nothing when none has. `open_axes` runs parallel to
    `variables` when given and has the flow roles each part asks one value per member of
    (`role_text.breakdown_axis`), read off phrases with the query's prepositions. The key
    states the variables that have some and adds nothing when none has.
    `separate` runs parallel to `variables` when given and marks each variable compared
    with the others, which never folds (`same_shape.fold_key`). The key states the marked
    positions and adds nothing when none is marked.
    `stated_scopes` runs parallel to `variables` when given and has the scope entries and
    total intent each part's words state (`stated_scope.intake_key_document`), None for a
    part whose words state none, so "ODA to Kenya", "bilateral ODA to Kenya" and "net ODA
    to Kenya" key apart whatever their extractions. The key states them and
    adds nothing when no part states any.
    `exclusions` are the stretches of the query blanked or disclosed (`KeyedExclusion`).
    The blanked text does not contain them, and each moves the source scope, departures or
    warnings of the parts it qualifies, so the key states, per part, what the stretches
    qualifying it leave out (`_exclusions_document`), and adds nothing when there is none.
    `source_requests` are the door read's source requests as they compile
    (`exclusion_read.QueryReading.requested`): each phrase and `edition` with its items'
    references, kinds and publisher flags. The publisher flag indicates whether an
    organisation is contested or the source, and the phrase and `edition` identify which dropped
    qualifiers a source applies and whether the text names sources alone, though the derived
    mentions can match, so the key states them, and adds nothing when there is none.
    `unread_sources` are the words of each source the text names that nothing read
    (`source_scan.SourceScan.unread`), each of which departs as not applied; the key states
    them only when there is one.

    The raw-text signals cover role contradictions, query-text qualifier matches,
    ties and two-reading spans, every place a row of any system names a query-text word
    (`qualifier_match.qualifier_occurrences`, which decides each shape vocabulary's
    reading), unsupported phrases, declared-default trigger words, the
    slots with a declared default whose plain name the query names, the stretch of the query
    that writes each variable (`written_phrase.written_phrase`), which the key states only
    when one is given, the flow axis each dropped qualifier asks every member of (`role_text.every_member_axis`),
    which the key states only when one does, and the warnings extraction adds to the answer
    (`extraction_warnings`): a relative date the parser could not read, quoting its wording,
    and the variable and qualifier caps, counting what the model named before them. The key
    states those only when there is one.
    `query_text_value_source` has the single-variable query whose words ground drafted
    values. Their names can come from graph taxonomies known only after retrieval, so
    the whole source participates in the key.

    `sources_alone` applies, for a request of several parts whose text names sources and
    nothing else (`source_scan.sources_alone`), the text's words for each part's tables
    (`SourcesAlone.table_words`). Those words decide whether the request answers as a
    catalogue question or a resolution, and another wording of the same extraction can give
    other words, so the key states them, only when they are given.
    """
    document = {
        "scope": scope,
        "variables": list(variables),
        "entities": [entity.model_dump(mode="json") for entity in entities],
        "dates": [date.model_dump(mode="json") for date in dates],
        "dropped_qualifiers": list(dropped_qualifiers),
        "variable_qualifiers": _variable_qualifiers_document(variables, variable_qualifiers),
        "operations": _per_variable_document(variables, operations),
        "sources": _per_variable_document(variables, sources),
        "role_contradictions": list(role_contradictions),
        "query_text_qualifier_matches": list(query_text_qualifier_matches),
        "query_text_qualifier_ties": list(query_text_qualifier_ties),
        "query_text_qualifier_readings": list(query_text_qualifier_readings),
        "query_text_qualifier_occurrences": list(query_text_qualifier_occurrences),
        "unsupported_qualifier_phrases": list(unsupported_qualifier_phrases),
        "declared_default_trigger_words": [dict(word) for word in declared_default_trigger_words],
        "declared_default_slots_named": list(declared_default_slots_named),
    }
    if exclusions:
        document["exclusions"] = _exclusions_document(exclusions, parts=len(variables))
    if unread_sources:
        document["unread_sources"] = list(unread_sources)
    if source_requests:
        document["source_requests"] = sorted(
            (
                [
                    phrase,
                    edition,
                    [[sorted(refs), kind, publisher] for refs, kind, publisher in items],
                ]
                for phrase, edition, items in source_requests
            ),
            key=repr,
        )
    if query_text_value_source is not None:
        document["query_text_value_source"] = " ".join(query_text_value_source.split())
    if sources_alone is not None:
        document["sources_alone"] = list(sources_alone)
    if any(code is not None for code in source_codes):
        document["source_codes"] = list(source_codes)
    if any(text is not None for text in unit_texts):
        document["unit_texts"] = list(unit_texts)
    if any(measure_qualifiers):
        document["measure_qualifiers"] = {
            variable: list(phrases)
            for variable, phrases in zip(variables, measure_qualifiers, strict=True)
            if phrases
        }
    if any(open_axes):
        document["open_axes"] = {
            variable: sorted(axes)
            for variable, axes in zip(variables, open_axes, strict=True)
            if axes
        }
    if any(stated is not None for stated in stated_scopes):
        document["stated_scopes"] = list(stated_scopes)
    if separate_positions := [i for i, marked in enumerate(separate) if marked]:
        document["separate"] = separate_positions
    if any(phrase is not None for phrase in written_variable_phrases):
        document["written_variable_phrases"] = list(written_variable_phrases)
    if any(axis is not None for axis in every_member_axes):
        document["every_member_axes"] = list(every_member_axes)
    if extraction_warnings:
        document["extraction_warnings"] = [
            warning.model_dump(mode="json") for warning in extraction_warnings
        ]
    return _digest("l2", document)


def parsed_key(
    *,
    parsed: ParsedInput,
    scope: dict,
    stated_scopes: Sequence[Mapping[str, object] | None] = (),
) -> str:
    """Key a parsed request's input over the shared scope, on layer 2.

    The posted parts are the extraction a raw-text request derives, and every field of
    them, and the raw query its echo includes, reaches the answer. The user's message and
    the included entries reach it only through the scope entries each part is posted with,
    so they enter as `stated_scopes`, parallel to the deduplicated parts
    (`stated_scope.intake_key_document`, None for a part posted with none), as the raw-text
    door keys them (`layer2_key`). Two messages that state no scope share an entry. A
    stated entry includes its words' offsets in the message (`Entry.origin`), so messages
    worded apart key apart even where they state the same scope. The key states them and
    adds nothing when no part is posted any."""
    document: dict[str, object] = {
        "scope": scope,
        "parsed": parsed.model_dump(mode="json", exclude={"user_message", "carried_entries"}),
    }
    if any(stated is not None for stated in stated_scopes):
        document["stated_scopes"] = list(stated_scopes)
    return _digest("l2", document)


def part_memo_key(
    *,
    payload: ResubmitIdentityPayload,
    engine_flags: Mapping[str, bool],
    preview_years: frozenset[int] | None = None,
    build_commit: str,
    graph_generation: str,
    coverage_stamp: str,
    conversion_catalogue: str | None,
    origin_catalogue: str,
    un_system_enabled: bool,
    today: str,
    party_totals_left_out: bool = False,
    counts_bound_options: bool = False,
) -> str:
    """Key one resubmitted identity's region in the part memo.

    The payload is the identity, the named groups posted beside it and the populations its
    roles bind, and the whole of it enters, since each field changes the answer. A
    population enters as its side and the dataset it is drawn from, which with the build
    commit and the graph generation fix its members, so a role read open within a population
    and one naming the same parties key apart. A payload binding none adds nothing to the
    key. The composite a payload answers as enters whole, so a table answer stored for its
    table identity never serves the composite. The identity a payload is minted as
    (`ResubmitIdentityPayload.minted_as`) enters whole too, so two stored definitions with
    one member query never serve one another's Spec. `preview_years`, the years a composite's
    component preview reads rows in (`EngineOptions.preview_years`), enters sorted where set,
    so a preview read in one composite's years never serves another's.
    `engine_flags` are the four enrichment flags of the call's `EngineOptions`. The build commit covers the
    code index, and the graph generation, coverage stamp, conversion catalogue revision,
    origin catalogue build with its UN System setting, and UTC day cover what the graph,
    coverage and conversion reads return and what the answer admits. Its entries come from
    regions that do not make any model call (`region.resolve_spec_resubmit`), so the binder a
    request was routed to is not in the key. `party_totals_left_out`, whether the request's
    fresh answers leave party totals out (`observations.party_totals.leaves_party_totals_out`),
    which a spec1 payload's preview reads, enters only when true, and so does
    `counts_bound_options`, whether its answers count the other values of a bound slot
    (`bound_options.counts_bound_options`)."""
    document: dict[str, object] = {
        "payload": payload.model_dump(mode="json"),
        "engine_flags": dict(engine_flags),
        "build_commit": build_commit,
        "graph_generation": graph_generation,
        "coverage_stamp": coverage_stamp,
        "conversion_catalogue": conversion_catalogue,
        "origin_catalogue": origin_catalogue,
        "un_system_enabled": un_system_enabled,
        "today": today,
    }
    if payload.populations:
        document["populations"] = {
            key: [population.side, population.source.dataset]
            for key, population in sorted(payload.populations.items())
        }
    if payload.composite is not None:
        document["composite"] = payload.composite.model_dump(mode="json")
    if payload.minted_as is not None:
        document["minted_as"] = payload.minted_as.model_dump(mode="json")
    if preview_years is not None:
        document["preview_years"] = sorted(preview_years)
    if party_totals_left_out:
        document["party_totals_left_out"] = True
    if counts_bound_options:
        document["counts_bound_options"] = True
    return _digest("m", document)


# ---------------------------------------------------------------------------
# Entry serialisation and the write-time storability gate
# ---------------------------------------------------------------------------


def to_entry(response: ResolveResponse) -> tuple[bytes, int]:
    """Encode a finished response of any kind and return its retained byte length.

    The bytes include `kind`, so `from_entry` restores the same kind, and every source
    row's `identity` (`ROW_IDENTITY_CONTEXT`), so a restored row posts the identity it
    minted. The store keeps these bytes. A parsed-dict size estimate would undercount
    memory by 2.65 to 2.75 times on recorded responses.
    """
    encoded = response.model_dump_json(context=ROW_IDENTITY_CONTEXT).encode("utf-8")
    return encoded, len(encoded)


def from_entry(
    entry: bytes,
    *,
    query: str | None,
    extract_skipped: bool,
    start_ms: int,
    llm_usage: dict | None,
    timing_by_step: dict[str, int] | None = None,
) -> ResolveResponse:
    """Revalidate stored JSON and restore request-specific response fields.

    Replace `query_echo` and `diagnostics` so wording, trace id, timing, and
    usage describe this hit. Stored warnings retain unchanged. A `None`
    query keeps the stored echo, which a parsed request's key covers whole. JSON
    validation reads the retained bytes directly. `timing_by_step` is omitted
    when the hit has no named cache step.
    """
    return refresh_response(
        RESOLVE_RESPONSE_ADAPTER.validate_json(entry),
        query=query,
        extract_skipped=extract_skipped,
        start_ms=start_ms,
        llm_usage=llm_usage,
        timing_by_step=timing_by_step,
    )


def refresh_response(
    restored: ResolveResponse,
    *,
    query: str | None,
    extract_skipped: bool,
    start_ms: int,
    llm_usage: dict | None,
    timing_by_step: dict[str, int] | None = None,
) -> ResolveResponse:
    """`restored` with this request's `query_echo` and `diagnostics` (see `from_entry`)."""
    echo = (
        restored.query_echo
        if query is None
        else make_query_echo(query, extract_skipped=extract_skipped)
    )
    diagnostics = make_diagnostics(
        restored.diagnostics.engine_build,
        restored.diagnostics.warnings,
        timing_by_step or {},
        now_ms() - start_ms,
        llm_usage=llm_usage,
    )
    return restored.model_copy(update={"query_echo": echo, "diagnostics": diagnostics})


class _StoredDone(BaseModel):
    """What a bundle keeps of its `done` event. A hit's `done` is fresh otherwise."""

    warnings: list[Warning]
    late_departures: list[LateDepartures]


class _Bundle(BaseModel):
    """A stored stream: its `response` event and the trailing events after it, then its `done`."""

    events: list[Event]
    done: _StoredDone


def to_bundle(events: Sequence[Event]) -> tuple[bytes, int]:
    """Encode a finished SSE stream from its `response` event to its `done` event.

    The bytes use the SSE surface (`serialize_sse`'s context and null rule), so a restored
    event serialises to the frame the first run sent, and keep every source row's
    `identity` (`ROW_IDENTITY`), which that frame omits.
    """
    *streamed, done = events
    assert isinstance(done, DoneEvent)
    bundle = _Bundle(
        events=streamed,
        done=_StoredDone(warnings=done.warnings, late_departures=done.late_departures),
    )
    context = {"surface": "sse", ROW_IDENTITY: True}
    encoded = bundle.model_dump_json(exclude_none=True, context=context).encode()
    return encoded, len(encoded)


class StoredBundle(NamedTuple):
    """A stored bundle's `response` event, the trailing events after it, and the warnings and
    late departures of its `done` event."""

    response: ResponseEvent
    trailing: list[Event]
    warnings: list[Warning]
    late_departures: list[LateDepartures]


def from_bundle(entry: bytes) -> StoredBundle:
    """Revalidate a stored bundle: a `response` event, the trailing events, a `done` event."""
    bundle = _Bundle.model_validate_json(entry)
    response = bundle.events[0]
    assert isinstance(response, ResponseEvent)
    return StoredBundle(
        response=response,
        trailing=bundle.events[1:],
        warnings=bundle.done.warnings,
        late_departures=bundle.done.late_departures,
    )


def _is_unstorable_warning(warning: Warning, *, refused_at_build: frozenset[str]) -> bool:
    """Whether `warning` marks a dependency this answer could not complete.

    An `un_system_unavailable` warning names a failed UN read in `params["variables"]` and the
    places the UN front door refused in `params["places"]` (`un_system.un_unavailable_warning`).
    A refusal of a place in `refused_at_build`, the origin catalogue build's refused set
    (`Catalogue.un_blocked_places`, whose build the key records), is a fact of that build, so an
    answer whose warning names only such places is stored with it. A place refused while
    serving and absent from that set may be a stray refusal, and a warning naming a failed
    read, or one without `params` (a failed UN leg), marks a failure; neither is stored."""
    if warning.code not in _UNSTORABLE_WARNING_CODES:
        return False
    if warning.code != UN_SYSTEM_UNAVAILABLE:
        return True
    params = warning.params
    if params is None or params.get("variables"):
        return True
    places = params.get("places", [])
    return not isinstance(places, list) or not set(places) <= refused_at_build


def _has_unstorable_warning(
    warnings: Sequence[Warning], *, refused_at_build: frozenset[str]
) -> bool:
    return any(_is_unstorable_warning(w, refused_at_build=refused_at_build) for w in warnings)


def _is_unresolved_placeholder(part: Part) -> bool:
    return isinstance(part, NoDataPart) and part.no_data.reason == "variable_not_resolved"


def is_bundle_storable(
    events: Sequence[Event],
    *,
    timed_out: bool,
    degraded_leg: bool,
    trailing_incomplete: bool,
    refused_at_build: frozenset[str],
    skills_index_incomplete: bool,
) -> bool:
    """Return whether a finished SSE stream is complete and safe to cache.

    `is_storable` judges the response. The `done` event adds the trailing probes' verdict:
    its timeout flag and the warnings of a probe that failed or ran past the deadline.
    `trailing_incomplete` rejects a stream that dropped a slot-options or observations
    event, which the events do not show. Place options are not in a bundle.
    `refused_at_build` and `skills_index_incomplete` follow `is_storable`.
    """
    if trailing_incomplete:
        return False
    response, done = events[0], events[-1]
    assert isinstance(response, ResponseEvent) and isinstance(done, DoneEvent)
    return not _has_unstorable_warning(
        done.warnings, refused_at_build=refused_at_build
    ) and is_storable(
        response.response,
        timed_out=timed_out or done.timed_out,
        degraded_leg=degraded_leg,
        refused_at_build=refused_at_build,
        skills_index_incomplete=skills_index_incomplete,
    )


def is_storable(
    response: ResolveResponse,
    *,
    timed_out: bool,
    degraded_leg: bool,
    refused_at_build: frozenset[str],
    skills_index_incomplete: bool,
) -> bool:
    """Return whether the response is complete and safe to cache.

    Reject timeouts, degraded legs, a skills-requesting answer read from an index that may
    omit published skills (`skills_index_incomplete`), unavailable-skills, failed-UN-read and
    unverified-membership warnings (`_is_unstorable_warning`), and an unresolved-variable
    placeholder alongside a resolved part. A catalogue or
    declined answer has no parts, so only the first four checks apply to it.
    `refused_at_build` is the refused-place set of the origin catalogue build the request
    bound. An empty one stores no answer that names a refused place.

    `skills_index_incomplete` is judged from the request's index snapshot and not from the
    response's warnings: an answer that matched no skill does not have a
    `skills_index_incomplete` warning, yet a skill the index left out might have matched it,
    and the cache key does not name the index build, so storing it would outlive the rebuild.
    """
    if timed_out or degraded_leg or skills_index_incomplete:
        return False

    parts = response.parts if response.kind == "resolution" else []
    all_warnings = list(response.diagnostics.warnings)
    for part in parts:
        all_warnings.extend(part.warnings)
    if _has_unstorable_warning(all_warnings, refused_at_build=refused_at_build):
        return False

    placeholder = [p for p in parts if _is_unresolved_placeholder(p)]
    resolved = [p for p in parts if not _is_unresolved_placeholder(p)]
    return not (placeholder and resolved)


def is_region_storable(region: RegionResult, *, refused_at_build: frozenset[str]) -> bool:
    """Return whether a resubmitted identity's region is complete and safe to memoise.

    Reject a region that swallowed a read failure (`RegionResult.degraded`), or that includes
    a warning `is_storable` rejects under `refused_at_build`."""
    return not (
        region.degraded
        or _has_unstorable_warning(region.warnings, refused_at_build=refused_at_build)
    )
