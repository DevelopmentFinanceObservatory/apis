"""Pure key builders and storage gates for the two-layer response cache and its part memo.

Every key hashes RFC 8785 canonical JSON with SHA-256. The layers' shared scope
includes request options, the engine fingerprint, day, graph generation,
coverage stamp, and conversion catalogue revision; token changes invalidate
both layers.
Layer 1 adds the normalised query and the reader expected to read it. Layer 2 adds a
client's parsed request's input with the scope each part states in place of the user's
message and included entries (`parsed_key`), and for a raw_text query a reader read, the
interpreted request with the reader (`interpreted_key`). The part memo keys a
resubmitted identity on its whole payload, the engine options and the same stamps.
The `l1_`, `l2_` and `m_` prefixes separate keys.
Entry encoding and storability checks also live here.
"""

from __future__ import annotations

import dataclasses
import enum
import hashlib
import json
from collections.abc import Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Literal, NamedTuple

import rfc8785
from pydantic import BaseModel, TypeAdapter

from dfo_apis.search.models.doors.request import (
    ParsedInput,
    ResolveOptions,
    ResubmitIdentityPayload,
)
from dfo_apis.search.models.doors.response import (
    RESOLVE_RESPONSE_ADAPTER,
    NoDataPart,
    Part,
    Resolution,
    ResolveResponse,
)
from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.parts.warning_codes import (
    INCOMPLETE_READ_CODES,
    UN_SYSTEM_UNAVAILABLE,
)
from dfo_apis.search.models.spec.resolved_facts import MembersNotStated
from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.search.models.terms.base import ROW_IDENTITY_CONTEXT
from dfo_apis.search.models.terms.statvar import SentenceFacts
from dfo_apis.search.reading.matches.stated_scope import intake_key_document
from dfo_apis.search.reading.words.normalise import normalise_query
from dfo_apis.stores.specs.issued import IdentityVersion
from search.engine.envelope import iter_response_specs, make_diagnostics, make_query_echo, now_ms
from search.engine.events import DoneEvent, Event, LateDepartures, ResponseEvent
from search.engine.region.result import RegionResult

if TYPE_CHECKING:
    from search.engine.entry.interpreted import InterpretedRequest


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
    studio_routing: bool = False,
    party_totals_left_out: bool = False,
    unshown_left_out: bool = False,
    slot_menus_left_out: bool = False,
    counts_bound_options: bool = False,
    row_identities: bool = False,
    unread_base_warned: bool = False,
    identity_version: IdentityVersion,
    base_years_settled: bool = False,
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
    same response and share one entry. `studio_routing` is whether the request routes to
    Studio (`studio_routing.routes`), so a routed answer is never served to a request that
    did not ask for routing. `party_totals_left_out` is whether the request's fresh answers
    leave party totals out of their previews
    (`observations.party_totals.leaves_party_totals_out`), as route 4's do. The member
    appears only when it is true, so a version 1 request keys as it did without it.
    `unshown_left_out` is whether its answers leave out the previews and menus route 4 does
    not show (`region.unshown_reads.leaves_unshown_out`), so such an answer never serves a
    request that shows them. The member appears only when it is true.
    `slot_menus_left_out` is whether its answers list no slot menu
    (`region.unshown_reads.leaves_slot_menus_out`). It appears only where it is true and
    `unshown_left_out`, which covers it, is not.
    `row_identities` is whether the entry stores its source rows' identities (`to_entry`),
    so an entry stored without them never serves a process whose `/v2` routes read them. The
    member appears only when it is true.
    `counts_bound_options` is whether its answers count the other values of a bound slot
    (`bound_options.counts_bound_options`), as route 7's and the description of a base do,
    and appears only when true.
    `base_years_settled` is whether a constant-price question that names no base year takes
    one its currency has a rate for (`base_year_default.settles_base_years`), and appears
    only when true.
    `unread_base_warned` is whether the request warns of a posted base it reads no base from
    (`unread_base.warns_unread_bases`), as route 4's do, so a warned answer never serves a
    version 1 request. The member appears only when it is true.
    `identity_version` is the version the request issues its ids at
    (`stores.specs.issued.issued_version`), so an answer issued at one version never serves the
    other. The member appears only when it is 2.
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
        "studio_routing": studio_routing,
    } | ({"definition_rows": True} if definition_rows else {})
    if party_totals_left_out:
        document["party_totals_left_out"] = True
    if unshown_left_out:
        document["unshown_left_out"] = True
    elif slot_menus_left_out:
        document["slot_menus_left_out"] = True
    if counts_bound_options:
        document["counts_bound_options"] = True
    if row_identities:
        document["row_identities"] = True
    if unread_base_warned:
        document["unread_base_warned"] = True
    if identity_version == 2:
        document["identity_version"] = 2
    if base_years_settled:
        document["base_years_settled"] = True
    return document


def _digest(prefix: str, document: dict) -> str:
    canonical = rfc8785.dumps(document)
    return f"{prefix}_{hashlib.sha256(canonical).hexdigest()}"


def layer1_key(*, query: str, reader: str, scope: dict) -> str:
    """Key on the normalised query string and the `reader` that reads it
    (`EntryParams.read_by`), on top of the shared scope, so a reading by one reader never
    serves a request another reader would read."""
    document = {"scope": scope, "query": normalise_query(query), "reader": reader}
    return _digest("l1", document)


def parsed_key(
    *,
    parsed: ParsedInput,
    scope: dict,
    stated_scopes: Sequence[Mapping[str, object] | None] = (),
) -> str:
    """Key a parsed request's input over the shared scope, on layer 2.

    Every field of the posted parts, and the raw query its echo includes, reaches the
    answer. The user's message and the included entries reach it only through the scope
    entries each part is posted with, so they enter as `stated_scopes`, parallel to the
    deduplicated parts (`stated_scope.intake_key_document`, None for a part posted with
    none). Two messages that state no scope share an entry. A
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


def interpreted_key(
    *,
    request: InterpretedRequest,
    scope: dict,
    reader: str,
    sources_alone: bool,
    read_warnings: Sequence[Warning],
) -> str:
    """Key a request a reader read from a raw_text query on what its fan-out reads, on
    layer 2: its `InterpretedRequest`, every part's every field but `pointer` (each
    part's stated scope as `stated_scope.intake_key_document` states it), with the
    `reader` and whether the query names sources alone (`parser_parts.parsed_sources_alone`),
    which turns a request whose parts yield no measure into a catalogue answer, and the
    `read_warnings` of what the reading's clamp left out (`parser_read.clamped`), which the
    answer states: a reading clamped to six measures and a reading of those six read as one
    request but warn apart. Two wordings
    share an entry exactly when they read as the same request; the echo, the one place the
    answer quotes the query whole, belongs to the hit (`response_cache_flow`). The request's
    step `timing` is not read."""
    document: dict[str, object] = {
        "scope": scope,
        "reader": reader,
        "sources_alone": sources_alone,
        "read_warnings": _plain(list(read_warnings)),
        "request": {
            "door": request.door,
            "query_text": request.query_text,
            "unclaimed": list(request.unclaimed),
            "members_in_words": request.members_in_words,
            "name_corrections": _plain(request.name_corrections),
            "parts": [
                {
                    field.name: intake_key_document(part.scope_intake)
                    if field.name == "scope_intake"
                    else _plain(getattr(part, field.name))
                    for field in dataclasses.fields(part)
                    if field.name != "pointer"
                }
                for part in request.parts
            ],
        },
    }
    return _digest("l2", document)


def _plain(value: object) -> object:
    """`value` as JSON a key states: a model as its JSON dump, a dataclass as its fields,
    a mapping with its keys as text, a set in a fixed order, a sequence as a list.

    Raises:
        TypeError: `value` is of a type a key cannot state, which a new field of the
            interpreted request must be taught before it keys anything.
    """
    if value is None or isinstance(value, str | bool | int | float):
        return value
    if isinstance(value, enum.Enum):
        return _plain(value.value)
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            "__type__": type(value).__name__,
            **{
                field.name: _plain(getattr(value, field.name))
                for field in dataclasses.fields(value)
            },
        }
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, set | frozenset):
        return sorted(
            (_plain(item) for item in value), key=lambda item: json.dumps(item, sort_keys=True)
        )
    if isinstance(value, list | tuple):
        return [_plain(item) for item in value]
    raise TypeError(f"a cache key cannot state {type(value).__name__}")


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
    unshown_left_out: bool = False,
    slot_menus_left_out: bool = False,
    counts_bound_options: bool = False,
    identity_version: IdentityVersion,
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
    one member query never serve one another's Spec. A stored dataset's payload
    (`ResubmitIdentityPayload.stored`) keys apart from a posted one of the same identity, which
    can answer fewer years. `preview_years`, the years a composite's
    component preview reads rows in (`EngineOptions.preview_years`), enters sorted where set,
    so a preview read in one composite's years never serves another's.
    `engine_flags` are the four enrichment flags of the call's `EngineOptions`. The build commit covers the
    code index, and the graph generation, coverage stamp, conversion catalogue revision,
    origin catalogue build with its UN System setting, and UTC day cover what the graph,
    coverage and conversion reads return and what the answer admits. Its entries come from
    regions that do not make any model call (`region.resolve_spec_resubmit`), so the binder a
    request was routed to is not in the key. `party_totals_left_out`, whether the request's
    fresh answers leave party totals out (`observations.party_totals.leaves_party_totals_out`),
    which a spec1 payload's preview reads, enters only when true, and so do
    `unshown_left_out`, whether its answers leave out the previews and menus route 4 does not
    show (`region.unshown_reads.leaves_unshown_out`), or else `slot_menus_left_out`, whether
    they list no slot menu (`region.unshown_reads.leaves_slot_menus_out`), and
    `counts_bound_options`, whether its answers count the other values of a bound slot
    (`bound_options.counts_bound_options`). `identity_version`, the version the request issues
    its ids at (`stores.specs.issued.issued_version`), enters only when it is 2."""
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
    if payload.stored:
        document["stored"] = True
    if preview_years is not None:
        document["preview_years"] = sorted(preview_years)
    if party_totals_left_out:
        document["party_totals_left_out"] = True
    if unshown_left_out:
        document["unshown_left_out"] = True
    elif slot_menus_left_out:
        document["slot_menus_left_out"] = True
    if counts_bound_options:
        document["counts_bound_options"] = True
    if identity_version == 2:
        document["identity_version"] = 2
    return _digest("m", document)


# ---------------------------------------------------------------------------
# Entry serialisation and the write-time storability gate
# ---------------------------------------------------------------------------


_STORED_MEMBERS = 50
"""The most members an entry keeps of one Spec's `SentenceFacts`. The renderer names a member
only where a Spec serves one, and reads the rest for the flow family and the datasets they
share, which the first members settle. A family can serve hundreds."""


class _RendererFacts(BaseModel):
    """What the sentence renderer reads of one Spec and the wire leaves out
    (`ResolvedSpec.sentence_facts`, `ResolvedSpec.measure_label_named_values`)."""

    sentence: SentenceFacts | None = None
    named_values: tuple[tuple[str, str], ...] = ()


_RENDERER_FACTS: TypeAdapter[list[_RendererFacts]] = TypeAdapter(list[_RendererFacts])


def _response_specs(response: ResolveResponse) -> Iterator[Spec]:
    return iter_response_specs(response.parts) if isinstance(response, Resolution) else iter(())


def _with_renderer_facts(encoded: bytes, response: ResolveResponse) -> bytes:
    """`encoded`, one line of JSON, with a second line holding the `_RendererFacts` of every
    Spec of `response` in `iter_response_specs` order, so a restored answer can be rendered
    again (`withheld_figures`). A response with no Spec takes no second line."""
    facts = []
    for spec in _response_specs(response):
        try:
            stated = spec.resolved.sentence_facts
        except MembersNotStated:
            stated = None
        if stated is not None and len(stated.members) > _STORED_MEMBERS:
            stated = stated.model_copy(update={"members": stated.members[:_STORED_MEMBERS]})
        facts.append(
            _RendererFacts(sentence=stated, named_values=spec.resolved.measure_label_named_values)
        )
    return encoded + b"\n" + _RENDERER_FACTS.dump_json(facts) if facts else encoded


def _restate_renderer_facts(response: ResolveResponse, line: bytes) -> None:
    """Give each Spec of a response just validated from an entry the facts of the entry's
    second `line`."""
    if not line:
        return
    facts = _RENDERER_FACTS.validate_json(line)
    for spec, stated in zip(_response_specs(response), facts, strict=True):
        resolved = spec.resolved.stating_measure_label_named_values(stated.named_values)
        if stated.sentence is not None:
            resolved = resolved.stating_sentence_facts(stated.sentence)
        spec.resolved = resolved


def to_entry(response: ResolveResponse, *, row_identities: bool = False) -> tuple[bytes, int]:
    """Encode a finished response of any kind and return its byte length.

    The first line is the response as the wire sends it. The second holds what the renderer
    reads of its Specs (`_with_renderer_facts`).

    The bytes include `kind`, so `from_entry` restores the same kind. With `row_identities`
    they also include every source row's `identity` and the other fields `ROW_IDENTITY` names, which
    the `/v2` projection of a restored answer reads. The durable memo stores these bytes, and the
    response cache compresses them (`response_cache_flow._Final`).
    """
    context = ROW_IDENTITY_CONTEXT if row_identities else None
    encoded = response.model_dump_json(context=context).encode("utf-8")
    encoded = _with_renderer_facts(encoded, response)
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
    validation reads the plain bytes directly. `timing_by_step` is omitted
    when the hit has no named cache step.
    """
    body, _, facts = entry.partition(b"\n")
    restored = RESOLVE_RESPONSE_ADAPTER.validate_json(body)
    _restate_renderer_facts(restored, facts)
    return refresh_response(
        restored,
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


def to_bundle(events: Sequence[Event], *, row_identities: bool = False) -> tuple[bytes, int]:
    """Encode a finished SSE stream from its `response` event to its `done` event.

    The bytes use the SSE surface (`serialize_sse`'s context and null rule), so a restored
    event serialises to the frame the first run sent. With `row_identities` they keep every
    source row's `identity` and the other fields `ROW_IDENTITY` names, which that frame omits. A
    second line holds what the renderer reads of the response's Specs (`_with_renderer_facts`).
    """
    *streamed, done = events
    assert isinstance(done, DoneEvent)
    response = streamed[0]
    assert isinstance(response, ResponseEvent)
    bundle = _Bundle(
        events=streamed,
        done=_StoredDone(warnings=done.warnings, late_departures=done.late_departures),
    )
    context: dict[str, object] = {"surface": "sse"}
    if row_identities:
        context |= ROW_IDENTITY_CONTEXT
    encoded = bundle.model_dump_json(exclude_none=True, context=context).encode()
    encoded = _with_renderer_facts(encoded, response.response)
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
    body, _, facts = entry.partition(b"\n")
    bundle = _Bundle.model_validate_json(body)
    response = bundle.events[0]
    assert isinstance(response, ResponseEvent)
    _restate_renderer_facts(response.response, facts)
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
    if warning.code not in INCOMPLETE_READ_CODES:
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
