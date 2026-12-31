"""Pure assembly and grouping for grounded Search regions.

Every input region yields a Part in query order. Definite regions share a spec
only after a successful same-shape collapse. Folded parts receive
``BINDING_FOLDED``. Non-definite and refused regions keep their payloads.
``combine_regions`` returns the post-collapse regions for task reconciliation.
This module does not make any graph or LLM calls.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING

from pydantic import ValidationError

from dfo_apis.search.models.outcomes import (
    AmbiguousEntityCandidate,
    AmbiguousEntityGroup,
    AmbiguousSourceCandidate,
    AmbiguousSourceGroup,
    NoDataOption,
)
from dfo_apis.search.models.parts.envelope import (
    Timing,
    Warning,
)
from dfo_apis.search.models.parts.warning_codes import STATED_CHOICE_NOT_APPLIED
from dfo_apis.search.models.request import (
    ParsedEntity,
    ParsedInput,
    ParsedPart,
    SourceMention,
)
from dfo_apis.search.models.response import (
    EntityRefs,
    Resolution,
)
from dfo_apis.search.models.spec.trace import (
    ResolvedQualifier,
)
from dfo_apis.search.models.terms.vocab import (
    NoDataReason,
)
from dfo_apis.search.reading.matches.entity_checks import part_entities
from dfo_apis.search.reading.matches.quantity import names_ratio, without_ratio
from dfo_apis.search.reading.words.role_text import (
    parsed_directions_contradicted,
    role_text_for_axis,
)
from dfo_apis.search.reading.words.unit_text import unit_text_naming
from dfo_apis.search.render.parts.no_data import (
    ScopeSources,
    UnfilteredRatio,
    UnlistedPopulation,
    other_party_sentence,
    unfiltered_sentence,
    untold_place_name,
)
from dfo_apis.search.render.phrases.labels import join_labels
from dfo_apis.search.retrieval.units.conversion import conversion_unavailable_warning
from dfo_apis.search.retrieval.units.departures import surviving_facts
from dfo_apis.search.runtime.errors import EngineInputError
from dfo_apis.search.scope.sources import compile_part_sources
from dfo_apis.stores.specs.issued import IdentityVersion
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.code_index.model.declarations import CONTAINING_TOTALS, DAC1
from dfo_data_tools.indexes.code_index.model.scope_conventions import OECD_HEADLINE
from dfo_data_tools.indexes.skills_index.types import SkillsIndex
from dfo_data_tools.platform.vocabulary.declared_roles import axis_noun
from dfo_data_tools.platform.vocabulary.roles import (
    RoleAxis,
    role_axis_for_text,
)
from dfo_data_tools.platform.vocabulary.whole_sets import whole_set
from search.engine.asked import QuestionInputs
from search.engine.assemble import (
    build_candidates_part,
    build_definite_part,
    build_no_data_part,
    build_unsupported_part,
    closest_shown,
    skills_index_unavailable_warning,
)
from search.engine.envelope import make_diagnostics, make_query_echo, make_response, now_ms
from search.engine.region.scope_decision import carries_withheld, stated_scope_warnings
from search.engine.region.source_choice import scope_records
from search.engine.same_shape import (
    FacetOptionsReader,
    ScopeReader,
    collapse_same_shape,
    fold_key,
)

if TYPE_CHECKING:
    from dfo_apis.search.models.parts.envelope import QueryEcho
    from dfo_apis.search.models.response import Part
    from dfo_apis.search.models.spec.scope import PartScope
    from dfo_apis.search.models.terms.grammar import GraphRef
    from search.engine.region.composite_answer import ComponentReads
    from search.engine.region.result import AmbiguousEntityCandidate as EngineCandidate
    from search.engine.region.result import AmbiguousSource, RegionResult

# ---------------------------------------------------------------------------
# Warning code and pinned severity/message
# ---------------------------------------------------------------------------

BINDING_FOLDED = "binding_folded"
VARIABLES_CLAMPED = "variables_clamped"

# The steps every leg's timing_by_step seeds from the shared, once-per-request stages
# ahead of the fan-out. A raw_text request runs its read, the parser service's or the Gemini
# fallback's, booked as extract and as parser_read or fallback_read
# (`entry.parsed._read_timing`).
# A parsed one runs pin confirmation, part interpretation and, with several parts, the batched
# entity resolve (`entry.parsed.confirm_and_interpret`, `InterpretedRequest.timing`). Each
# is reported once, on the envelope's timing_ms.by_step.
_SHARED_TIMING_STEPS = frozenset(
    {
        "extract",
        "parser_read",
        "fallback_read",
        "confirm_pins",
        "interpret_parts",
        "resolve_entities",
    }
)

# The steps that time stages inside `shape` (`phase_intake._phase_derive_shapes`). A part's
# by_step reports them, and its total leaves them out, since `shape` already spans them.
NESTED_SHAPE_STEPS = frozenset(
    {
        "shape_arcs",
        "shape_probe",
        "shape_probe_coverage",
        "shape_labels",
        "shape_groups",
        "shape_admission",
        "shape_denominators",
        "shape_quantity",
        "shape_rank",
        "shape_availability",
    }
)


def _binding_folded_msg(variable_text: str | None) -> str:
    if variable_text:
        return (
            f"'{variable_text}' resolved to the same shape as an earlier part; "
            "folded into that part's spec."
        )
    return "This part resolved to the same shape as an earlier part; folded into that part's spec."


# ---------------------------------------------------------------------------
# Pure combiner helpers
# ---------------------------------------------------------------------------


def _dedupe_by(items: list, *, key) -> list:
    """Return items with duplicates removed, preserving order.

    key is a callable that returns a hashable comparison key.
    """
    seen: set = set()
    result = []
    for item in items:
        k = key(item)
        if k not in seen:
            seen.add(k)
            result.append(item)
    return result


def _group_definite_regions(
    definite: list[RegionResult],
    effective: list[RegionResult],
    *,
    residual_indices: set[int],
) -> tuple[dict[int, RegionResult], set[int]]:
    """Map each definite part to its representative and mark folded indices.

    Group by ``fold_key``, as ``collapse_same_shape`` does, so a region compared with the
    others (``RegionResult.separate``) is its group and has no fold. A residual
    group keeps each original result, warning, and task. Merged members use the earliest
    region's representative, and later members are marked folded.
    """
    groups: dict[tuple, list[RegionResult]] = {}
    for r in definite:
        groups.setdefault(fold_key(r), []).append(r)

    representative_by_index: dict[int, RegionResult] = {}
    folded_indices: set[int] = set()
    for group in groups.values():
        if any(r.earliest_index in residual_indices for r in group):
            for r in group:
                representative_by_index[r.earliest_index] = r
            continue

        first_index = group[0].earliest_index
        representative = next(e for e in effective if e.earliest_index == first_index)
        for r in group:
            representative_by_index[r.earliest_index] = representative
            if r.earliest_index != first_index:
                folded_indices.add(r.earliest_index)
    return representative_by_index, folded_indices


def _shared_timing_by_step(regions: list[RegionResult]) -> dict[str, int]:
    """Read the shared pre-fanout timing from the first region that includes it.

    Deadline placeholders may have no timing. Return an empty mapping when
    no region records a shared step.
    """
    for region in regions:
        shared = {
            step: ms for step, ms in region.timing_by_step.items() if step in _SHARED_TIMING_STEPS
        }
        if shared:
            return shared
    return {}


def _entity_refs(region: RegionResult, restatement: ParsedPart | None) -> list[EntityRefs]:
    """The binding of each row of the part's `restatement`, one per row in row order
    (`Part.entity_refs`), looked up by the row's identity (`ParsedEntity.identity`) in
    `RegionResult.entity_refs`: a self-flow's two rows state the same refs, and "Congo" to
    "Congo" states each end's. A row the region binds nothing for states []. A part rebuilt
    with no place read (`RegionResult.refs_unread`) states no row."""
    if restatement is None or region.refs_unread:
        return []
    return [
        EntityRefs(text=entity.text, refs=list(region.entity_refs.get(entity.identity, ())))
        for entity in restatement.entities or ()
    ]


def _asked_words(region: RegionResult) -> dict[str, str]:
    """The words resolution read for each ambiguous entity name of `region`
    (``RegionResult.entity_surfaces``), else the name, which its refusal quotes whatever
    the refusal's reason and its ambiguous rows post (`_asked_row`): "Congo" for the name
    "Democratic Republic of the Congo". The result is keyed by name, so two names written
    alike stay two choices."""
    return {e.text: region.entity_surfaces.get(e.text, e.text) for e in region.ambiguous_entities}


def _asked_row(entity: ParsedEntity, asked: Mapping[str, str]) -> ParsedEntity:
    """`entity`, a row of a region's parsed form, posted as the parsed door reads it back
    to the same outcome: an ambiguous name's row posts its asked words (`_asked_words`) as
    its text and the name as its identity (`ParsedEntity.name`), so "aid from Congo to
    Congo" posts two "Congo" rows under two names and asks two choices again. Every other
    row posts as it is."""
    identity = entity.identity
    if identity not in asked:
        return entity
    text = asked[identity]
    return entity.model_copy(update={"text": text, "name": None if text == identity else identity})


def _asked_restatement(region: RegionResult, asked: Mapping[str, str]) -> ParsedPart | None:
    """The region's restatement with each ambiguous row as the parsed door reads it back
    (`_asked_row`, from the region's `_asked_words`), so posting it back asks the same
    choice."""
    if region.restatement is None or not asked:
        return region.restatement
    entities = [_asked_row(entity, asked) for entity in region.restatement.entities or ()]
    return region.restatement.model_copy(update={"entities": entities})


def asked_form(region: RegionResult) -> ParsedPart | None:
    """The region's parsed form with each ambiguous row as the parsed door reads it back
    (`_asked_row`, from the region's `_asked_words`): the base its options are built on, so
    posting it resolves the same names to the same refusal."""
    form = region.parsed_form
    if form is None or not (asked := _asked_words(region)):
        return form
    return form.model_copy(
        update={"entities": [_asked_row(entity, asked) for entity in form.entities or ()]}
    )


def _typed_role_sets(region: RegionResult) -> list[str]:
    """The sets of places a typed part names by a role word ("all donors", "all recipient
    countries"; `whole_sets.whole_set`), in the question's words (`RegionResult.words_of`).
    Empty for a part a caller posted, and where the refusal already says how to ask for a
    population (`_unlisted_populations`). Donors a series does not mark are such a set on
    either door (`RegionResult.unmarked_givers`). Creditors are not: a group in their place
    would answer with its own debt."""
    if region.unmarked_givers == "donors":
        return [region.unmarked_givers]
    if not region.members_in_words or region.restatement is None or _unlisted_populations(region):
        return []
    return [
        words
        for entity in region.restatement.entities or ()
        if not entity.excluded
        and (named := whole_set(words := region.words_of(entity.identity))) is not None
        and named.role is not None
    ]


def _no_data_entity_terms(
    region: RegionResult, asked: Mapping[str, str]
) -> tuple[list[str] | None, list[str] | None]:
    """Return entity terms and candidates for no-data reasons that include them.

    Ambiguous entities supply terms and ordered candidate names. Role-not-admitted
    entities supply terms only, in the request's words (``RegionResult.entity_words``), and so
    do the givers a series does not mark (``RegionResult.unmarked_givers``). Unresolved
    entities use ``unresolved_entity_names`` in the request's words: an ambiguous one in the
    words its resolution read (`asked`, the region's `_asked_words`), any other through ``RegionResult.words_of``. So do the names whose direction a
    ``role_not_resolved`` refusal could not tell and the whole populations a
    ``role_incompatible`` refusal found directed to the other side, each in the words the request used for it (``RegionResult.entity_words``). Other reasons or empty values return
    ``None``.
    """
    if region.no_data_reason == "entity_ambiguous":
        entity_terms = [asked[e.text] for e in region.ambiguous_entities] or None
        candidates = list(
            dict.fromkeys(c.name for e in region.ambiguous_entities for c in e.candidates)
        )
        return entity_terms, candidates or None
    if region.no_data_reason == "entity_role_not_admitted":
        entity_terms = [region.words_of(e.text) for e in region.role_not_admitted_entities]
        if region.unmarked_givers is not None:
            entity_terms.append(region.unmarked_givers)
        return entity_terms or None, None
    if region.no_data_reason == "entity_not_resolved":
        terms = [
            asked.get(name) or region.words_of(name) for name in region.unresolved_entity_names
        ]
        return terms or None, None
    if region.no_data_reason in ("role_not_resolved", "role_incompatible"):
        return _untold_terms(region) or None, None
    return None, None


def _unlisted_populations(region: RegionResult) -> dict[str, UnlistedPopulation]:
    """Each population an ``entity_role_not_admitted`` region refuses because no shape lists
    it exactly (`RoleNotAdmittedEntity.unlisted`), by the words the refusal quotes for it
    (`_no_data_entity_terms`), or the givers its series does not mark
    (`RegionResult.unmarked_givers`)."""
    if region.unmarked_givers is not None:
        return {
            region.unmarked_givers: UnlistedPopulation(axis="origin", left_out=(), unmarked=True)
        }
    return {
        region.words_of(entity.text): entity.unlisted
        for entity in region.role_not_admitted_entities
        if entity.unlisted is not None
    }


def _untold_terms(region: RegionResult) -> list[str]:
    """Every request text a ``role_not_resolved`` or ``role_incompatible`` refusal names
    (``RegionResult.unresolved_entity_names``): each place set whose direction the request
    does not tell, or each whole population directed to the other side of the flow. In query
    order and in the request's words (``RegionResult.entity_words``), each once per
    place (``RegionResult.untold_groups``), so two places written alike keep a term each:
    the refusal's entity terms and every role option's mentions."""
    place_of = {name: i for i, group in enumerate(region.untold_groups) for name in group}
    terms = {
        (place_of.get(name), region.words_of(name)): region.words_of(name)
        for name in region.unresolved_entity_names
    }
    return list(terms.values())


def _untold_place_terms(region: RegionResult) -> list[list[str]] | None:
    """The terms of a ``role_not_resolved`` refusal grouped by the place each names
    (`_untold_place_words`), so the sentence counts places. ``None`` for every other
    reason."""
    if region.no_data_reason != "role_not_resolved":
        return None
    return list(_untold_place_words(region).values()) or None


def _untold_place_words(region: RegionResult) -> dict[tuple[str, ...], list[str]]:
    """The words naming each untold place (``RegionResult.untold_groups``), by its group of
    request texts: those texts in the request's words as `_untold_terms` gives them,
    each once. A place whose words name another untold place too ends with its graph label
    (``RegionResult.untold_labels``), so "Congo" and "Congo" read as two places."""
    named = [
        list(dict.fromkeys(region.words_of(name) for name in group))
        for group in region.untold_groups
    ]
    return {
        group: [*terms, label] if label and named.count(terms) > 1 else terms
        for group, terms, label in zip(
            region.untold_groups, named, region.untold_labels, strict=True
        )
    }


def _ambiguous_entity_groups(
    region: RegionResult, asked: Mapping[str, str]
) -> list[AmbiguousEntityGroup]:
    """Convert region ambiguity data to the wire shape, for an ``entity_ambiguous`` region
    only. A region refused for another reason can still name ambiguous entities
    (`phase_intake._phase_check_entities`), and the wire field is empty for it.

    Engine candidates use ``name``. Wire candidates use ``label``. Each wording reads in the
    request's words (`asked`, the region's `_asked_words`).
    """
    if region.no_data_reason != "entity_ambiguous":
        return []
    return [
        AmbiguousEntityGroup(
            text=asked[entity.text],
            candidates=[
                AmbiguousEntityCandidate(ref=c.dcid, label=c.name, kind=c.kind)
                for c in entity.candidates
            ],
        )
        for entity in region.ambiguous_entities
    ]


def _ambiguous_source_groups(region: RegionResult) -> list[AmbiguousSourceGroup]:
    """Each ambiguous source wording of a `source_ambiguous` region, or the publisher code of a `source_code_ambiguous` region, with its candidates, in the wire shape."""
    return [
        AmbiguousSourceGroup(
            text=group.text,
            candidates=[
                AmbiguousSourceCandidate(ref=c.ref, label=c.label, kind=c.kind)
                for c in group.candidates
            ],
        )
        for group in region.ambiguous_sources
    ]


def _unbound_terms(
    region: RegionResult,
) -> tuple[list[ResolvedQualifier] | None, list[ResolvedQualifier] | None, ScopeSources | None]:
    """The category terms, the unbound sources and the source scope a no-data `region`
    names.

    A region read under a source scope (`RegionResult.source_scope`) names the sources the
    scope names, else those it leaves out (`source_choice.scope_records`). A
    `qualifier_not_bound` outcome lists them, then the region's other unbound sources, each
    set of references once, beside its category terms. A region with no scope names its unbound sources
    among its terms."""
    terms = list(region.unbound_qualifiers)
    scope = region.source_scope
    if scope is None:
        return [*terms, *region.unbound_sources] or None, None, None
    named = scope_records(scope)
    naming = (
        ScopeSources(
            polarity="include" if scope.named else "exclude",
            labels=tuple(record.text for record in named),
        )
        if named
        else None
    )
    if region.no_data_reason != "qualifier_not_bound":
        return terms or None, None, naming
    sources: dict[tuple[str, ...], ResolvedQualifier] = {}
    for record in (*named, *region.unbound_sources):
        sources.setdefault(tuple(ref.ref for ref in record.named), record)
    return terms or None, list(sources.values()) or None, naming


def _option(
    mentions: Sequence[str], label: str, part: ParsedPart, *, entity_choice: int | None = None
) -> NoDataOption | None:
    """One option posting `part`, settling the ambiguous entity group at `entity_choice`
    when it settles one, or `None` when the parsed door would refuse it: `part`
    breaks the `ParsedPart` bounds, states a direction its wording contradicts, posts
    entities the door's checks refuse (`entity_checks.part_entities`), or names sources that leave
    it none (`source_scope.compile_part_sources`, which reads the bound catalogue's cached
    dictionary)."""
    try:
        posted = ParsedPart.model_validate(part.model_dump())
    except ValidationError:
        return None
    if parsed_directions_contradicted(posted):
        return None
    try:
        part_entities(posted, pointer_prefix="")
        if posted.sources:
            compile_part_sources(posted, catalogue=current_catalogue(), pointer_prefix="")
    except EngineInputError:
        return None
    return NoDataOption(
        mentions=list(mentions),
        label=label,
        data_query=ParsedInput(parts=[posted]),
        entity_choice=entity_choice,
    )


def _entity_options(
    region: RegionResult, part: ParsedPart, *, asked: Mapping[str, str]
) -> list[NoDataOption | None]:
    """One option per ambiguous group and candidate: the part with every entity that
    resolved to one node pinned, and every row of the group's wording on the group's flow
    end pinned to the candidate. For a pin, keep the query words and use the dcid
    as the identity. For a member-by-member request, use a registered name that
    resolves to the group alone, without a dcid. Skip the option if no such name
    exists. Every other ambiguous row posts as the
    parsed door reads it back to the same outcome (`_asked_row`, from `asked`, the region's
    `_asked_words`), so it asks its choice again and "aid from Congo to Congo" settles one
    end per option, whether its ends include one name or two. The option's mentions quote the asked words. Each option names its
    group's index in `region.ambiguous_entities` (`NoDataOption.entity_choice`), since two
    groups can share one wording."""

    def pinned(entity: ParsedEntity) -> ParsedEntity:
        dcid = region.resolved_entity_dcids.get(entity.identity)
        if dcid is None:
            return entity
        return entity.model_copy(update={"name": None, "dcid": dcid})

    def chosen(entity: ParsedEntity, candidate: EngineCandidate) -> ParsedEntity | None:
        if entity.members and candidate.group_node:
            if candidate.group_name is None:
                return None
            return entity.model_copy(
                update={"text": candidate.group_name, "name": None, "dcid": None}
            )
        return entity.model_copy(update={"name": None, "dcid": candidate.dcid})

    base = [_asked_row(pinned(entity), asked) for entity in part.entities or ()]
    options: list[NoDataOption | None] = []
    for i, group in enumerate(region.ambiguous_entities):
        for candidate in group.candidates:
            entities = [
                chosen(entity, candidate)
                if entity.identity == group.text
                and group.role in (None, role_axis_for_text(entity.role_text))
                else entity
                for entity in base
            ]
            if None in entities:
                continue
            options.append(
                _option(
                    [asked[group.text]],
                    candidate.name,
                    part.model_copy(update={"entities": entities}),
                    entity_choice=i,
                )
            )
    return options


def _suggested_place_options(region: RegionResult, _part: ParsedPart) -> list[NoDataOption | None]:
    """The options of a refusal of names that offers places (`RegionResult.suggested_places`):
    one per place where one name is refused, else one that asks for the first place of every
    refused name. None where a refused name is left out of the question or asked for its
    members."""
    form = asked_form(region)
    offered = region.suggested_places
    rows = () if form is None else form.entities or ()
    named = [row for row in rows if row.identity in offered]
    if form is None or not named or any(row.excluded or row.members for row in named):
        return []
    if len(offered) == 1:
        ((refused, places),) = offered.items()
        choices = [{refused: place} for place in places]
    else:
        choices = [{refused: places[0] for refused, places in offered.items()}]

    def asking(row: ParsedEntity, choice: Mapping[str, tuple[str, str]]) -> ParsedEntity:
        if (place := choice.get(row.identity)) is None:
            return row
        dcid, name = place
        return row.model_copy(update={"text": name, "name": None, "dcid": dcid})

    return [
        _option(
            [region.words_of(refused) for refused in choice],
            join_labels(list(dict.fromkeys(name for _dcid, name in choice.values()))),
            form.model_copy(update={"entities": [asking(row, choice) for row in rows]}),
        )
        for choice in choices
    ]


def _source_options(region: RegionResult, part: ParsedPart) -> list[NoDataOption | None]:
    """One option per ambiguous source wording and candidate, setting the candidate's ref on
    every ref-less mention with that wording. A wording mentioned twice gives its options
    once, from its first group. A label names an excluded source as excluded."""
    groups: dict[str, AmbiguousSource] = {}
    for group in region.ambiguous_sources:
        groups.setdefault(group.text, group)
    options: list[NoDataOption | None] = []
    for text, group in groups.items():
        mentions = [m for m in part.sources if m.ref is None and m.text == text]
        excluded = bool(mentions) and mentions[0].polarity == "exclude"
        for candidate in group.candidates:
            sources = [
                m.model_copy(update={"ref": candidate.ref}) if m in mentions else m
                for m in part.sources
            ]
            label = f"Excluding {candidate.label}" if excluded else candidate.label
            options.append(_option([text], label, part.model_copy(update={"sources": sources})))
    return options


def _source_code_options(region: RegionResult, part: ParsedPart) -> list[NoDataOption | None]:
    """One option for each provenance that publishes the part's code, naming it as the part's only
    included source. Adding it to the other included sources would keep them in scope.
    Exclusions stay."""
    excluded = [mention for mention in part.sources if mention.polarity == "exclude"]
    return [
        _option(
            [group.text],
            candidate.label,
            part.model_copy(update={"sources": [*excluded, SourceMention(ref=candidate.ref)]}),
        )
        for group in region.ambiguous_sources
        for candidate in group.candidates
    ]


def _role_options(region: RegionResult, part: ParsedPart) -> list[NoDataOption | None]:
    """One option per reading of the directions the question left untold
    (`RegionResult.role_assignments`): every row of a mapped text states its axis, and a row
    the reading repeats is dropped. Its mentions are the refusal's entity terms
    (`_untold_terms`), the same for every reading. The label uses the directions in that option (`_direction_label`)."""
    mentions = _untold_terms(region)
    options: list[NoDataOption | None] = []
    for reading in region.role_assignments:
        rows = [
            entity.model_copy(update={"role_text": role_text_for_axis(reading[entity.identity])})
            if entity.identity in reading
            else entity
            for entity in part.entities or ()
        ]
        entities = [row for i, row in enumerate(rows) if row not in rows[:i]]
        label = _direction_label(entities, region)
        options.append(_option(mentions, label, part.model_copy(update={"entities": entities})))
    return options


def _direction_label(entities: Sequence[ParsedEntity], region: RegionResult) -> str:
    """The directions `entities` state, in words. Origins read "to" destinations, and one
    axis alone reads "From" or "To" with its names. Each untold place set
    (``RegionResult.untold_groups``) is named once in its words (`_untold_place_words`), as
    the refusal's message names it (`untold_place_name`), as in `Kenya ("KEN") to Norway`."""
    place_words = _untold_place_words(region)
    group_of = {name: group for group in region.untold_groups for name in group}
    by_axis: dict[RoleAxis, list[tuple[str, ...]]] = {"origin": [], "destination": []}
    for entity in entities:
        axis = role_axis_for_text(entity.role_text)
        group = group_of.get(entity.identity, (entity.identity,))
        if axis is not None and group not in by_axis[axis]:
            by_axis[axis].append(group)
    origins, destinations = (
        _axis_label(
            [
                place_words.get(group) or [region.words_of(text) for text in group]
                for group in by_axis[axis]
            ]
        )
        for axis in ("origin", "destination")
    )
    if origins and destinations:
        return f"{origins} to {destinations}"
    return f"From {origins}" if origins else f"To {destinations}"


def _axis_label(places: Sequence[Sequence[str]]) -> str:
    """The places in `places`, each by its words."""
    names = (untold_place_name(texts, quote_first=False) for texts in places)
    return join_labels([name for name in names if name])


def _unit_options(region: RegionResult, part: ParsedPart) -> list[NoDataOption | None]:
    """One option per currency a `unit_not_resolved` refusal offers, its unit text naming
    that currency in place of the ambiguous words (`unit.bind.unit_text_naming`). A role
    currency's label names the role's currency."""
    if part.unit_text is None:
        return []
    options: list[NoDataOption | None] = []
    for alternative in region.unit_alternatives:
        unit_text = unit_text_naming(part.unit_text, alternative.currency)
        if unit_text is None:
            continue
        label = (
            alternative.label
            if isinstance(alternative.currency, str)
            else f"{alternative.label}'s currency"
        )
        options.append(
            _option([part.unit_text], label, part.model_copy(update={"unit_text": unit_text}))
        )
    return options


def _directed_parties(region: RegionResult, part: ParsedPart, *, unstated: RoleAxis | None) -> str:
    """The places `part` names, in the request's words, after their directions, each with its
    leading space: " from Sweden", " from Sweden to Kenya". A place with no stated direction
    reads on `unstated`, and is left without one where that is `None`."""
    by_axis: dict[RoleAxis | None, list[str]] = {}
    for entity in part.entities or ():
        if not entity.excluded:
            axis = role_axis_for_text(entity.role_text) or unstated
            by_axis.setdefault(axis, []).append(region.words_of(entity.identity))
    said = ""
    for axis in ("origin", "destination", None):
        if names := list(dict.fromkeys(by_axis.get(axis, ()))):
            said += f" {role_text_for_axis(axis) if axis else 'for'} {join_labels(names)}"
    return said


def _undivided_measure(part: ParsedPart) -> str | None:
    """The measure `part` names without its ratio (`quantity.without_ratio`), `None` where
    the words cannot be told apart. A ratio that only the part's `quantity` states leaves its words as they are."""
    text = part.variable_text
    measure = without_ratio(text)
    if measure is None and part.quantity is not None and not names_ratio(text):
        measure = text
    return measure


def _said_measure(part: ParsedPart) -> str | None:
    """`_undivided_measure` with the qualifiers the undivided question keeps, in
    parentheses: "ODA (health)"."""
    measure = _undivided_measure(part)
    kept = [q for q in part.qualifiers if not names_ratio(q)]
    return f"{measure} ({', '.join(kept)})" if measure and kept else measure


def _held_sentence(region: RegionResult) -> str | None:
    """What is held in place of the ratio `region` refused (`other_party_sentence`,
    `unfiltered_sentence`), `None` where it refused none for that."""
    held, part = region.held_instead, region.parsed_form
    if held is None:
        return None
    measure = None if part is None else _said_measure(part)
    if isinstance(held, UnfilteredRatio):
        parties = "" if part is None else _directed_parties(region, part, unstated=None)
        return unfiltered_sentence(held, parties=parties, measure=measure)
    places = [] if part is None else _place_words(region, part)
    return other_party_sentence(held, places=places, measure=measure)


def _place_words(region: RegionResult, part: ParsedPart) -> list[str]:
    """The request's words for each place `part` names, once each."""
    words = [region.words_of(e.identity) for e in part.entities or () if not e.excluded]
    return list(dict.fromkeys(words))


def _with_direction(part: ParsedPart, axis: RoleAxis, *, stated: bool) -> ParsedPart:
    """`part` with its places directed to `axis`: every one, or with `stated` each one that
    states no direction of its own."""
    text = role_text_for_axis(axis)
    return part.model_copy(
        update={
            "entities": [
                entity
                if entity.excluded or (stated and role_axis_for_text(entity.role_text) is not None)
                else entity.model_copy(update={"role_text": text})
                for entity in part.entities or ()
            ]
        }
    )


def _undivided_option(
    region: RegionResult, part: ParsedPart, *, unstated: RoleAxis | None
) -> NoDataOption | None:
    """The question `part` asks without its ratio, "Total ODA from Sweden". `None` where its
    words cannot be told apart from the ratio's."""
    measure = _undivided_measure(part)
    if measure is None:
        return None
    return _option(
        [part.variable_text],
        f"Total {_said_measure(part)}{_directed_parties(region, part, unstated=unstated)}",
        part.model_copy(
            update={
                "variable_text": measure,
                "quantity": None,
                "qualifiers": [q for q in part.qualifiers if not names_ratio(q)],
            }
        ),
    )


def _held_instead_options(region: RegionResult, part: ParsedPart) -> list[NoDataOption | None]:
    """The questions the data answers in place of the ratio `region` refused
    (`RegionResult.held_instead`), each only where the coverage read found figures for it.

    A ratio held only over the other party's total offers the ratio for each member of that
    party, the measure undivided, and, for a party named without a direction, the ratio with
    it on that side. The first two state the direction the refusal read the places on. A
    ratio whose filter no ratio carries offers the measure undivided, filter and all. A unit
    phrase keeps its currency alone, since "USD per person" states the ratio again."""
    held = region.held_instead
    if held is None:
        return []
    if part.unit_text is not None and names_ratio(part.unit_text):
        part = part.model_copy(update={"unit_text": without_ratio(part.unit_text)})
    if isinstance(held, UnfilteredRatio):
        return [_undivided_option(region, part, unstated=None)] if held.total_held else []
    named: RoleAxis = "origin" if held.base_axis == "destination" else "destination"
    directed = _with_direction(part, named, stated=True)
    text = part.variable_text
    ratio = f"{text} per person" if held.per == "person" and not names_ratio(text) else text
    options: list[NoDataOption | None] = []
    if held.ratio_held:
        others = [w for w in part.open_roles or () if role_axis_for_text(w) != held.base_axis]
        by_base = [*others, held.base_axis]
        parties = _directed_parties(region, directed, unstated=named)
        options.append(
            _option(
                [text],
                f"{ratio}{parties}, for each {axis_noun(held.base_axis)}",
                directed.model_copy(update={"open_roles": by_base}),
            )
        )
    if held.total_held:
        options.append(_undivided_option(region, directed, unstated=named))
    if held.named_as_base_held:
        as_base = _with_direction(part, held.base_axis, stated=False)
        parties = _directed_parties(region, as_base, unstated=held.base_axis)
        options.append(_option([text], f"{ratio}{parties}", as_base))
    return options


_HEADLINE_TOTAL = "DAC countries"
"""The words of the total `RegionResult.headline_providers` names."""


def _refuses_for_a_party(region: RegionResult) -> bool:
    """Whether a party without a headline is all that keeps "headline" from the answer
    (`RegionResult.headline_providers`), and the word is all the refusal names."""
    return bool(region.headline_providers) and all(
        term.text.casefold() == OECD_HEADLINE.word for term in region.unbound_qualifiers
    )


def _by_headline(
    region: RegionResult, part: ParsedPart
) -> tuple[list[ParsedEntity], list[ParsedEntity]]:
    """The entities of `part` whose headline the data holds (`RegionResult.headline_providers`),
    and the others."""
    held = set(region.headline_providers)

    def has_one(entity: ParsedEntity) -> bool:
        """Whether the row's place is among them, or each member of a group read by members."""
        whole, *members = region.entity_refs.get(entity.identity) or ("",)
        return whole in held or (bool(members) and held.issuperset(members))

    entities = part.entities or []
    return (
        [entity for entity in entities if has_one(entity)],
        [entity for entity in entities if not has_one(entity)],
    )


def _without_headline(region: RegionResult, part: ParsedPart | None) -> list[str]:
    """The names of the parties a refusal of "headline" says have none, in the question's
    words. Empty for any other refusal."""
    if part is None or not _refuses_for_a_party(region):
        return []
    return [entity.text for entity in _by_headline(region, part)[1] if not entity.excluded]


def _headline_options(region: RegionResult, part: ParsedPart) -> list[NoDataOption | None]:
    """The question over the providers that have a headline (`RegionResult.headline_providers`),
    where "headline" is all a refusal could not apply. Donors the part names keep their rows,
    and the parties without a headline lose theirs. A ranking of the donors needs two of them.
    The DAC countries' total stands in for every party named, so its label says that it is
    another figure, and a part that ranks, lists, breaks down or takes a share of its
    providers is not offered it. None for a part that leaves a party out."""
    if not _refuses_for_a_party(region) or any(entity.excluded for entity in part.entities or ()):
        return []
    mentions = [term.text for term in region.unbound_qualifiers]
    donors, _ = _by_headline(region, part)
    ranks = any(
        operation.verb == "rank" and operation.over != "year" for operation in part.operations
    )
    if donors:
        if ranks and len(donors) < 2:
            return []
        label = join_labels([entity.text for entity in donors])
        return [_option(mentions, label, part.model_copy(update={"entities": donors}))]
    if region.headline_providers != (CONTAINING_TOTALS[DAC1, "origin"].total,):
        return []
    shares = any(operation.verb == "share_of" for operation in part.operations)
    if ranks or shares or part.open_roles or part.breakdowns or part.quantity is not None:
        return []
    total = ParsedEntity(
        text=_HEADLINE_TOTAL,
        dcid=region.headline_providers[0],
        role_text=role_text_for_axis("origin"),
        members=False,
    )
    return [
        _option(
            mentions,
            f"{_HEADLINE_TOTAL}, a different figure",
            part.model_copy(update={"entities": [total]}),
        )
    ]


_OPTION_BUILDERS: dict[
    NoDataReason, Callable[[RegionResult, ParsedPart], list[NoDataOption | None]]
] = {
    "source_ambiguous": _source_options,
    "source_code_ambiguous": _source_code_options,
    "role_not_resolved": _role_options,
    "unit_not_resolved": _unit_options,
    "denominator_not_available": _held_instead_options,
    "qualifier_not_bound": _headline_options,
    "entity_not_resolved": _suggested_place_options,
    "entity_role_not_admitted": _suggested_place_options,
}


def _options(region: RegionResult, *, asked: Mapping[str, str]) -> list[NoDataOption]:
    """The ready requests of a refusal that asks for a choice or names what is held instead, each a one-part parsed input
    built from the region's parsed form. An entity choice reads the region's `_asked_words`
    as `asked`. Empty for every other reason, when the region has no parsed form (its
    inputs exceed the `ParsedPart` bounds), and for an option the parsed door would refuse
    (`_option`)."""
    reason, part = region.no_data_reason, region.parsed_form
    if reason is None or part is None:
        return []
    if reason == "entity_ambiguous":
        built = _entity_options(region, part, asked=asked)
    elif (build := _OPTION_BUILDERS.get(reason)) is not None:
        built = build(region, part)
    else:
        return []
    return [option for option in built if option is not None]


def _build_part(
    region: RegionResult,
    *,
    representative: RegionResult,
    folded: bool,
    max_candidates: int,
    include_observations: bool,
    include_skills: bool,
    skills_index: SkillsIndex | None,
    envelope_warnings: list[Warning],
) -> Part:
    """The part `_status_part` builds, including the origin its dataset_resubmit identity
    entry posted (`RegionResult.origin`) whatever its status, so a switch that answers no
    data still leads back to the first answer, and the entry that reproduces it, built
    from `region`, its region before any same-shape merge (`sources.wire.with_entry`)."""
    part = _status_part(
        region,
        representative=representative,
        folded=folded,
        max_candidates=max_candidates,
        include_observations=include_observations,
        include_skills=include_skills,
        skills_index=skills_index,
        envelope_warnings=envelope_warnings,
    )
    # The mint the sources module reads imports the region package, which imports this one.
    from search.engine.sources.wire import with_entry

    if region.origin is not None and part.origin is None:
        part = part.model_copy(update={"origin": region.origin})
    return with_entry(part, region)


def _merged_part_scope(region: RegionResult, representative: RegionResult) -> PartScope | None:
    """The scope `region`'s part attaches: `representative`'s, the merged region's where a
    same-shape merge folded `region` into it, keeping of its `stated_choice_not_applied` rows
    those whose entry `region`'s own scope holds, applied or dropped. Each row stays on the
    part whose words stated it, its origin's offsets into that part's text, so a part folded
    beside "health aid to multilaterals" whose own words are "health aid" has no row for
    "to multilaterals". Two parts whose words state the same entry at the same offsets both
    keep its row. `representative`'s scope as it stands where it is `region`."""
    scope = representative.scope_choices
    if scope is None or representative is region:
        return scope
    own = region.scope_choices
    stated = (
        [] if own is None else [*own.entries, *(dropped.entry for dropped in own.dropped_entries)]
    )
    return scope.model_copy(
        update={
            "dropped_entries": [
                dropped
                for dropped in scope.dropped_entries
                if dropped.code != STATED_CHOICE_NOT_APPLIED or dropped.entry in stated
            ]
        }
    )


def _merged_stated_warnings(
    region: RegionResult, representative: RegionResult, scope: PartScope | None
) -> tuple[Warning, ...]:
    """The `stated_choice_not_applied` warnings of `scope`, the one `region`'s part attaches
    (`_merged_part_scope`), where a same-shape merge folded `region` into `representative`,
    built from the decision the merged scope came from (`RegionResult.scope_decision`,
    `scope_decision.stated_scope_warnings`), so each matches a `dropped_entries` row the part
    carries. The merged region carries none of its members' (`same_shape._collapse_group`).
    None where `representative` is `region`, whose own warnings already hold them, or where it
    carries no decision, as on a dataset_resubmit, whose door raises its own
    (`dataset_resubmit._with_stated_warnings`)."""
    decision = representative.scope_decision
    if representative is region or decision is None:
        return ()
    spec_id = representative.spec.spec_id
    return stated_scope_warnings(
        spec_id,
        scope,
        facts=decision.facts,
        withheld=carries_withheld(spec_id, representative.warnings),
    )


def _status_part(
    region: RegionResult,
    *,
    representative: RegionResult,
    folded: bool,
    max_candidates: int,
    include_observations: bool,
    include_skills: bool,
    skills_index: SkillsIndex | None,
    envelope_warnings: list[Warning],
) -> Part:
    """Build a part from the original region and its answer representative.

    Variable text, restatement, operations, and the declared defaults a definite part
    assumes belong to the original region, even when a merged representative supplies its
    spec. Shared timing appears on the envelope, so part timing excludes it. Folded parts
    include ``binding_folded`` and, of the representative's unpublished facts, only the
    ``official_donors_read`` that names no population. The representative's warnings appear on its first part. Each
    part of a merge attaches the merged scope with the stated rows its own words earn
    (`_merged_part_scope`) and their ``stated_choice_not_applied`` warnings
    (`_merged_stated_warnings`).

    A raised departure fact reaches the part only while the part's or the envelope's warnings,
    or the request-wide qualifier warnings its region leaves unapplied
    (`RegionResult.unapplied_qualifier_warnings`), have the warning it was raised beside. On
    a candidates part only warnings stamped with no reading's `spec_id` count, since the
    part's departures speak for every reading it shows.
    """
    own_timing_by_step = {
        step: ms for step, ms in region.timing_by_step.items() if step not in _SHARED_TIMING_STEPS
    }
    raised = {**region.departure_facts, **representative.departure_facts}
    timing_ms = Timing(
        total=sum(ms for step, ms in own_timing_by_step.items() if step not in NESTED_SHAPE_STEPS),
        by_step=own_timing_by_step or None,
    )
    variable_text = region.variable_text or None

    if representative.status == "definite":
        warnings: list[Warning] = []
        if folded:
            warnings.append(
                Warning(
                    code=BINDING_FOLDED,
                    severity="info",
                    message=_binding_folded_msg(variable_text),
                )
            )
        else:
            warnings = list(representative.warnings)
            if (unavailable := conversion_unavailable_warning(representative.spec)) is not None:
                warnings.append(unavailable)
        scope_choices = _merged_part_scope(region, representative)
        warnings.extend(_merged_stated_warnings(region, representative, scope_choices))
        return build_definite_part(
            representative.spec,
            variable_text=variable_text,
            warnings=warnings,
            separate=region.separate,
            timing_ms=timing_ms,
            restatement=region.restatement,
            entity_refs=_entity_refs(region, region.restatement),
            operations=region.operations,
            include_skills=include_skills,
            skills_index=skills_index,
            departure_facts=(
                *surviving_facts(
                    raised, [*warnings, *region.unapplied_qualifier_warnings, *envelope_warnings]
                ),
                *(
                    # A folded part shares the merged Spec's provider side, so it states the
                    # official providers that side reads, as the Spec's resubmit does.
                    (
                        fact
                        for fact in representative.unpublished_whole_facts.get(
                            representative.spec.spec_id, ()
                        )
                        if fact.code == "official_donors_read" and fact.asked is None
                    )
                    if folded
                    else (
                        *representative.inferred_facts,
                        *representative.unpublished_whole_facts.get(
                            representative.spec.spec_id, ()
                        ),
                    )
                ),
            ),
            entity_words=region.entity_words,
            assumption_echo=region.assumption_echo,
            name_corrections=region.name_corrections,
            asked_axes=region.every_member_axes,
            own_spec=None if representative is region else region.spec,
            members_in_words=region.members_in_words,
            named_sides=region.named_sides,
            scope_choices=scope_choices,
            named_measure=region.named_measure,
            posted_identity=region.posted_identity,
            origin=region.origin,
            excluded_sources=region.excluded_sources,
            carried_asked=region.carried_asked,
            asked_exclusions=region.asked_exclusions,
            idle_exclusions=region.idle_exclusions,
            question=QuestionInputs.of(region, folded=folded, scope=scope_choices),
            noted_warnings=representative.noted_warnings,
            stated_warnings=[
                warning
                for warning in region.unapplied_qualifier_warnings
                if warning in envelope_warnings
            ],
            search_unfinished=region.search_unfinished,
            closest_only=closest_shown(region, representative),
        )
    if region.status == "candidates":
        # Each reading states its conversion offer, so a null one during a catalogue
        # outage warns once for the part, as a definite answer's does.
        unavailable = next(
            (w for spec in region.specs if (w := conversion_unavailable_warning(spec))), None
        )
        return build_candidates_part(
            list(region.specs),
            variable_text=variable_text,
            warnings=[*region.warnings, *((unavailable,) if unavailable is not None else ())],
            separate=region.separate,
            timing_ms=timing_ms,
            max_candidates=max_candidates,
            include_observations=include_observations,
            budget_truncated=region.candidate_budget_truncated,
            # dataset_resubmit states its posted ordering through this override.
            ordering=region.candidate_ordering_override or "intent_rank",
            restatement=region.restatement,
            entity_refs=_entity_refs(region, region.restatement),
            operations=region.operations,
            include_skills=include_skills,
            skills_index=skills_index,
            # Part-wide facts come from warnings without a spec id. Facts for particular
            # readings stay on the warnings tagged with their spec ids.
            departure_facts=(
                *surviving_facts(
                    raised,
                    [
                        w
                        for w in (
                            *region.warnings,
                            *region.unapplied_qualifier_warnings,
                            *envelope_warnings,
                        )
                        if w.spec_id is None
                    ],
                ),
                *region.inferred_facts,
            ),
            reading_facts=region.unpublished_whole_facts,
            request_words=region.entity_words is not None,
            name_corrections=region.name_corrections,
            asked_axes=region.every_member_axes,
            assumption_echoes=region.reading_assumption_echoes,
            search_unfinished=region.search_unfinished,
            closest_only=region.closest_only,
        )
    if region.status == "unsupported":
        assert region.unsupported is not None, (
            "an unsupported region must carry its unsupported payload; a falsy "
            "value here is an assembly bug, not a case to default around"
        )
        return build_unsupported_part(
            region.unsupported.code,
            region.unsupported.pointer,
            region.unsupported.detail,
            region.unsupported.definition,
            variable_text=variable_text,
            warnings=list(region.warnings),
            separate=region.separate,
            timing_ms=timing_ms,
            restatement=region.restatement,
            entity_refs=_entity_refs(region, region.restatement),
            operations=region.operations,
            include_skills=include_skills,
            skills_index=skills_index,
            cause=region.unsupported.cause,
        )
    assert region.no_data_reason, (
        "a no_data region must carry a real reason code; a falsy no_data_reason "
        "here is an assembly bug, not a case to default around"
    )
    asked = _asked_words(region)
    entity_terms, ambiguous_candidates = _no_data_entity_terms(region, asked)
    if region.no_data_reason in ("source_ambiguous", "source_code_ambiguous"):
        ambiguous_candidates = [
            c.label for group in region.ambiguous_sources for c in group.candidates
        ] or None
    qualifier_terms, unbound_sources, scope = _unbound_terms(region)
    restatement = _asked_restatement(region, asked)
    return build_no_data_part(
        region.no_data_reason,
        variable_text=variable_text,
        warnings=list(region.warnings),
        separate=region.separate,
        timing_ms=timing_ms,
        nearest_real=list(region.nearest_real) if region.nearest_real else None,
        flagged_match=region.flagged_match[0] if region.flagged_match else None,
        gate=region.gate,
        alternate_match=region.alternate_match,
        elected_stat_vars=region.elected_stat_vars,
        entity_terms=entity_terms,
        unlisted=_unlisted_populations(region),
        entity_groups=_untold_place_terms(region),
        role_axis=region.no_data_role_axis,
        ambiguous_candidates=ambiguous_candidates,
        ambiguous_entities=_ambiguous_entity_groups(region, asked),
        ambiguous_roles=[entity.role for entity in region.ambiguous_entities],
        options=_options(region, asked=asked),
        source_terms=list(region.source_terms) or None,
        ambiguous_sources=_ambiguous_source_groups(region),
        qualifier_terms=qualifier_terms,
        without_headline=_without_headline(region, region.parsed_form),
        unbound_sources=unbound_sources,
        scope=scope,
        unit_alternatives=list(region.unit_alternatives) or None,
        denominator=region.denominator,
        held=_held_sentence(region),
        restatement=restatement,
        entity_refs=_entity_refs(region, restatement),
        operations=region.operations,
        include_skills=include_skills,
        skills_index=skills_index,
        cause=region.cause,
        rate_gap=region.rate_gap,
        window_gap_fact=region.window_gap_fact,
        departure_facts=surviving_facts(
            raised,
            [*region.warnings, *region.unapplied_qualifier_warnings, *envelope_warnings],
        ),
        reading_facts=region.unpublished_whole_facts,
        request_words=region.entity_words is not None,
        source_code_refusal=region.source_code_refusal,
        members_in_words=region.members_in_words,
        role_sets=_typed_role_sets(region),
        source_unanswered=region.source_unanswered,
        search_unfinished=region.search_unfinished,
        source_unsearched=region.source_unsearched,
    )


# ---------------------------------------------------------------------------
# Single-region response assembly
# ---------------------------------------------------------------------------


def assemble_region(
    region: RegionResult,
    *,
    extra_warnings: list[Warning],
    start_ms: int,
    engine_build: str,
    max_candidates: int,
    include_observations: bool = False,
    include_skills: bool = False,
    skills_index: SkillsIndex | None = None,
    llm_usage: dict | None = None,
    echo: QueryEcho | None = None,
    query: str = "",
) -> Resolution:
    """Assemble one region into a one-part response.

    ``llm_usage`` is summed by the caller across extract and bind calls. A
    supplied ``echo`` is used verbatim. Otherwise a raw-text echo is built
    from ``query``. For other entry paths, pass their prebuilt echo. The entry door lists
    the part's sources on the response (`sources.wire.listed_sources`).

    Skills are attached to the part and response. Missing indexes emit
    ``skills_index_unavailable``. Skill matches read from a snapshot that may omit
    published skills emit ``skills_index_incomplete`` once on the envelope
    (`envelope.make_response`).
    """
    all_extra_warnings = list(extra_warnings)
    all_extra_warnings.extend(
        skills_warning
        for skills_warning in (
            skills_index_unavailable_warning(
                include_skills=include_skills, skills_index=skills_index
            ),
        )
        if skills_warning is not None
    )
    envelope_warnings = _dedupe_by(
        all_extra_warnings, key=lambda w: (w.code, w.severity, w.message)
    )
    echo = echo if echo is not None else make_query_echo(query, extract_skipped=False)
    part = _build_part(
        region,
        representative=region,
        folded=False,
        max_candidates=max_candidates,
        include_observations=include_observations,
        include_skills=include_skills,
        skills_index=skills_index,
        envelope_warnings=envelope_warnings,
    )
    # Stamped once the part is built, so the total covers its assembly.
    diag = make_diagnostics(
        engine_build,
        envelope_warnings,
        _shared_timing_by_step([region]),
        now_ms() - start_ms,
        llm_usage=llm_usage,
    )
    return make_response(
        echo, diag, [part], include_skills=include_skills, skills_index=skills_index
    )


# ---------------------------------------------------------------------------
# Multi-region grouping
# ---------------------------------------------------------------------------


def combine_regions(
    regions: list[RegionResult],
    *,
    identity_version: IdentityVersion,
    extra_warnings: list[Warning],
    start_ms: int,
    engine_build: str,
    max_candidates: int,
    include_observations: bool = False,
    include_skills: bool = False,
    skills_index: SkillsIndex | None = None,
    llm_usage: dict | None = None,
    echo: QueryEcho | None = None,
    query: str = "",
    set_ref_for: Callable[[list[str]], GraphRef | None] | None = None,
    facet_options_for: FacetOptionsReader | None = None,
    scope_for: ScopeReader | None = None,
    preview_reads: ComponentReads | None = None,
) -> tuple[Resolution, list[RegionResult]]:
    """Combine regions into one response, with one part per input in query order.

    Same-shape definite regions merge only when collapse succeeds. Merged
    non-first parts share the representative spec and get ``binding_folded``.
    Refused groups and other regions keep their payloads.

    Returns the response and post-collapse regions. Untouched entries retain
    object identity. Merged entries are new with ``slot_options_task`` and
    ``place_options_task`` cleared. Identity lets the caller cancel and relaunch enrichment.
    Its graph reads go through the injected ``set_ref_for``, ``facet_options_for`` and
    ``preview_reads``. A same-shape merge calls the first two, and ``scope_for`` builds a
    merged region's scope, which every part it folds states. A merge of composite answers
    answers the composite over its merged identity, and composite answers stay apart without
    ``preview_reads``. When members embed previews, fetch a preview for the merged region through ``preview_reads``, the request's clients, in the calling thread
    (`same_shape._read_merged_previews`), so the caller runs this function off the event
    loop. It performs no task operations.

    ``llm_usage`` is summed by the caller. A supplied ``echo`` is used
    verbatim. Otherwise a raw-text echo is built from ``query``. Skills-index
    warnings are added once on the envelope. The entry door lists each part's sources on
    the response (`sources.wire.listed_sources`).
    """
    collapsed, residual_texts = collapse_same_shape(
        [r for r in regions if r.status == "definite"],
        identity_version=identity_version,
        set_ref_for=set_ref_for,
        facet_options_for=facet_options_for,
        scope_for=scope_for,
        preview_reads=preview_reads,
    )
    return combine_collapsed(
        regions,
        collapsed,
        residual_texts,
        extra_warnings=extra_warnings,
        start_ms=start_ms,
        engine_build=engine_build,
        max_candidates=max_candidates,
        include_observations=include_observations,
        include_skills=include_skills,
        skills_index=skills_index,
        llm_usage=llm_usage,
        echo=echo,
        query=query,
    )


def combine_collapsed(
    regions: list[RegionResult],
    collapsed: list[RegionResult],
    residual_texts: list[tuple[str | None, int]],
    *,
    extra_warnings: list[Warning],
    start_ms: int,
    engine_build: str,
    max_candidates: int,
    include_observations: bool = False,
    include_skills: bool = False,
    skills_index: SkillsIndex | None = None,
    llm_usage: dict | None = None,
    echo: QueryEcho | None = None,
    query: str = "",
) -> tuple[Resolution, list[RegionResult]]:
    """Combine `regions` into one response as `combine_regions` does, over `collapsed` and
    `residual_texts`, what `collapse_same_shape` returned for their definite regions."""
    definite = [r for r in regions if r.status == "definite"]
    others = [r for r in regions if r.status != "definite"]

    residual_indices = {earliest_index for _variable_text, earliest_index in residual_texts}
    refused = [r for r in definite if r.earliest_index in residual_indices]
    effective = sorted(collapsed + refused + others, key=lambda r: r.earliest_index)

    representative_by_index, folded_indices = _group_definite_regions(
        definite,
        effective,
        residual_indices=residual_indices,
    )

    all_extra_warnings = list(extra_warnings)
    all_extra_warnings.extend(
        skills_warning
        for skills_warning in (
            skills_index_unavailable_warning(
                include_skills=include_skills, skills_index=skills_index
            ),
        )
        if skills_warning is not None
    )
    envelope_warnings = _dedupe_by(
        all_extra_warnings, key=lambda w: (w.code, w.severity, w.message)
    )
    echo = echo if echo is not None else make_query_echo(query, extract_skipped=False)

    ordered = sorted(regions, key=lambda r: r.earliest_index)
    parts = [
        _build_part(
            r,
            representative=representative_by_index.get(r.earliest_index, r),
            folded=r.earliest_index in folded_indices,
            max_candidates=max_candidates,
            include_observations=include_observations,
            include_skills=include_skills,
            skills_index=skills_index,
            envelope_warnings=envelope_warnings,
        )
        for r in ordered
    ]
    # Stamped once the parts are built, so the total covers their assembly.
    diag = make_diagnostics(
        engine_build,
        envelope_warnings,
        _shared_timing_by_step(regions),
        now_ms() - start_ms,
        llm_usage=llm_usage,
    )
    response = make_response(
        echo,
        diag,
        parts,
        include_skills=include_skills,
        skills_index=skills_index,
    )
    return response, effective
