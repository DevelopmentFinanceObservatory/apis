"""Key builders and storage gates for the two-layer response cache. Every key hashes RFC 8785
canonical JSON with SHA-256.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator, Mapping, Sequence
from typing import Literal

import rfc8785
from pydantic import BaseModel, TypeAdapter

from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.parts.warning_codes import (
    INCOMPLETE_READ_CODES,
    UN_SYSTEM_UNAVAILABLE,
)
from dfo_apis.search.models.request import (
    ParsedInput,
    ResolveOptions,
)
from dfo_apis.search.models.response import (
    RESOLVE_RESPONSE_ADAPTER,
    NoDataPart,
    Part,
    Resolution,
    ResolveResponse,
)
from dfo_apis.search.models.spec.resolved_facts import MembersNotStated
from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.search.models.terms.base import ROW_IDENTITY_CONTEXT
from dfo_apis.search.models.terms.statvar import SentenceFacts
from dfo_apis.search.reading.words.normalise import normalise_query
from dfo_apis.search.runtime.answer_profile import AnswerProfile, key_members
from dfo_apis.stores.specs.issued import IdentityVersion
from search.engine.envelope import iter_response_specs, make_diagnostics, make_query_echo, now_ms
from search.engine.region.result import RegionResult


def _resolved_options(options: ResolveOptions | None, *, max_candidates: int) -> dict[str, object]:
    """Includes the server's candidate cap, so changing it changes the key."""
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
    studio_routing: bool = False,
    row_identities: bool = False,
    profile: AnswerProfile,
    identity_version: IdentityVersion,
) -> dict:
    """Shared key material: everything beside the request's words that can change an answer.

    Several settings change answers without changing the build commit, and a catalogue reload
    changes the revision or build but not the graph generation. `row_identities` keys apart entries
    stored without source row identities, and appears only when true.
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
        "studio_routing": studio_routing,
    }
    if row_identities:
        document["row_identities"] = True
    return document | key_members(profile, identity_version)


def _digest(prefix: str, document: dict) -> str:
    canonical = rfc8785.dumps(document)
    return f"{prefix}_{hashlib.sha256(canonical).hexdigest()}"


def layer1_key(*, query: str, reader: str, scope: dict) -> str:
    """The reader is in the key, so one reader's reading never serves another's."""
    document = {"scope": scope, "query": normalise_query(query), "reader": reader}
    return _digest("l1", document)


def parsed_key(
    *,
    parsed: ParsedInput,
    scope: dict,
    stated_scopes: Sequence[Mapping[str, object] | None] = (),
) -> str:
    """Key a parsed request's input on layer 2.

    The user's message and included entries reach the answer only through each part's stated scope,
    so only `stated_scopes` enters the key.
    """
    document: dict[str, object] = {
        "scope": scope,
        "parsed": parsed.model_dump(mode="json", exclude={"user_message", "carried_entries"}),
    }
    if any(stated is not None for stated in stated_scopes):
        document["stated_scopes"] = list(stated_scopes)
    return _digest("l2", document)


# ---------------------------------------------------------------------------
# Entry serialisation and the write-time storability gate
# ---------------------------------------------------------------------------


_STORED_MEMBERS = 50
"""The most members an entry keeps of one Spec's `SentenceFacts`. A family can serve hundreds, and
the renderer needs only the flow family and datasets they share, which the first members settle.
"""


class _RendererFacts(BaseModel):
    """What the engine reads of one Spec of a restored answer and the wire leaves out: the facts
    of the sentence renderer (`ResolvedSpec.sentence_facts`,
    `ResolvedSpec.measure_label_named_values`), and in `variables`, sorted, every variable the
    Spec serves (`ResolvedSpec.served_variables`), by which `withheld_previews.can_have_one` tells
    whether a withheld source row can be in it. `variables` is None where they are not known, as
    in an entry that does not state them. A field this model does not name is ignored, so an
    entry with more facts loads."""

    sentence: SentenceFacts | None = None
    named_values: tuple[tuple[str, str], ...] = ()
    variables: tuple[str, ...] | None = None


_RENDERER_FACTS: TypeAdapter[list[_RendererFacts]] = TypeAdapter(list[_RendererFacts])


def _response_specs(response: ResolveResponse) -> Iterator[Spec]:
    return iter_response_specs(response.parts) if isinstance(response, Resolution) else iter(())


def _with_renderer_facts(encoded: bytes, response: ResolveResponse) -> bytes:
    """A second line has what the wire leaves out, so a restored answer can be rendered again."""
    facts = []
    for spec in _response_specs(response):
        try:
            stated = spec.resolved.sentence_facts
        except MembersNotStated:
            stated = None
        if stated is not None and len(stated.members) > _STORED_MEMBERS:
            stated = stated.model_copy(update={"members": stated.members[:_STORED_MEMBERS]})
        served = spec.resolved.served_variables
        facts.append(
            _RendererFacts(
                sentence=stated,
                named_values=spec.resolved.measure_label_named_values,
                variables=None if served is None else tuple(sorted(served)),
            )
        )
    return encoded + b"\n" + _RENDERER_FACTS.dump_json(facts) if facts else encoded


def _restate_renderer_facts(response: ResolveResponse, line: bytes) -> None:
    if not line:
        return
    facts = _RENDERER_FACTS.validate_json(line)
    for spec, stated in zip(_response_specs(response), facts, strict=True):
        resolved = spec.resolved.stating_measure_label_named_values(stated.named_values)
        if stated.sentence is not None:
            resolved = resolved.stating_sentence_facts(stated.sentence)
        if stated.variables is not None:
            resolved = resolved.stating_served_variables(frozenset(stated.variables))
        spec.resolved = resolved


def to_entry(response: ResolveResponse, *, row_identities: bool = False) -> tuple[bytes, int]:
    """Encode a finished response and return its byte length."""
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
    """Revalidate stored JSON, replacing `query_echo` and `diagnostics` to describe this hit. A None
    `query` keeps the stored echo.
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


def _is_unstorable_warning(warning: Warning, *, refused_at_build: frozenset[str]) -> bool:
    """Whether `warning` marks a dependency this answer could not complete.

    A refusal of a place in `refused_at_build` is a fact of that build, which the key records, so it
    is stored. Any other refusal may be stray.
    """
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


def is_storable(
    response: ResolveResponse,
    *,
    timed_out: bool,
    degraded_leg: bool,
    refused_at_build: frozenset[str],
    skills_index_incomplete: bool,
) -> bool:
    """Whether the response is complete and safe to cache.

    `skills_index_incomplete` is judged from the index snapshot, not the warnings: an omitted skill
    might have matched, and the key does not name the index build.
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
    return not (
        region.degraded
        or _has_unstorable_warning(region.warnings, refused_at_build=refused_at_build)
    )
