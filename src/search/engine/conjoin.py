"""Assemble and group grounded Search regions into Parts, in query order, with no graph or LLM call.
Definite regions share a spec only after a successful same-shape collapse.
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
from search.engine.asked import unnamed_whole_sides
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
    fold_key,
)

if TYPE_CHECKING:
    from dfo_apis.search.models.parts.envelope import QueryEcho
    from dfo_apis.search.models.response import Part
    from dfo_apis.search.models.spec.scope import PartScope
    from search.engine.region.result import AmbiguousEntityCandidate as EngineCandidate
    from search.engine.region.result import AmbiguousSource, RegionResult

# Warning code and pinned severity and message.

BINDING_FOLDED = "binding_folded"
VARIABLES_CLAMPED = "variables_clamped"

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

# A part's `by_step` reports these but its total leaves them out, since `shape` already spans them.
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


def _dedupe_by(items: list, *, key) -> list:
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
    """Group by `fold_key`, as `collapse_same_shape` does, so a `separate` region has no fold. A
    residual group keeps each original result.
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
    """Deadline placeholders may have no timing."""
    for region in regions:
        shared = {
            step: ms for step, ms in region.timing_by_step.items() if step in _SHARED_TIMING_STEPS
        }
        if shared:
            return shared
    return {}


def _entity_refs(region: RegionResult, restatement: ParsedPart | None) -> list[EntityRefs]:
    if restatement is None:
        return []
    return [
        EntityRefs(text=entity.text, refs=list(region.entity_refs.get(entity.identity, ())))
        for entity in restatement.entities or ()
    ]


def _asked_words(region: RegionResult) -> dict[str, str]:
    """Keyed by name, so two names written alike stay two choices."""
    return {e.text: region.entity_surfaces.get(e.text, e.text) for e in region.ambiguous_entities}


def _asked_row(entity: ParsedEntity, asked: Mapping[str, str]) -> ParsedEntity:
    """`entity` posted so the parsed door reads it back to the same outcome: an ambiguous row posts
    its asked words as text and the name as identity.
    """
    identity = entity.identity
    if identity not in asked:
        return entity
    text = asked[identity]
    return entity.model_copy(update={"text": text, "name": None if text == identity else identity})


def _asked_restatement(region: RegionResult, asked: Mapping[str, str]) -> ParsedPart | None:
    if region.restatement is None or not asked:
        return region.restatement
    entities = [_asked_row(entity, asked) for entity in region.restatement.entities or ()]
    return region.restatement.model_copy(update={"entities": entities})


def asked_form(region: RegionResult) -> ParsedPart | None:
    form = region.parsed_form
    if form is None or not (asked := _asked_words(region)):
        return form
    return form.model_copy(
        update={"entities": [_asked_row(entity, asked) for entity in form.entities or ()]}
    )


def _open_form(region: RegionResult, options: Sequence[NoDataOption]) -> ParsedPart | None:
    if not region.variable_text:
        return None
    if options and region.no_data_reason == "unit_not_resolved":
        return asked_form(region)
    if options and region.no_data_reason == "role_not_resolved" and not _written_alike(region):
        return asked_form(region)
    return None if region.binder_awaited else asked_form(region)


def _written_alike(region: RegionResult) -> bool:
    named = [
        tuple(dict.fromkeys(region.words_of(name) for name in group))
        for group in region.untold_groups
    ]
    return len(set(named)) < len(named)


def _typed_role_sets(region: RegionResult) -> list[str]:
    """The sets of places a typed part names by a role word. Creditors are left out: a group in
    their place would answer with its debt.
    """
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
    """Entity terms and candidates, in the request's words, for the no-data reasons that name them."""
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
    """Each once per place, so two places written alike keep a term each."""
    place_of = {name: i for i, group in enumerate(region.untold_groups) for name in group}
    terms = {
        (place_of.get(name), region.words_of(name)): region.words_of(name)
        for name in region.unresolved_entity_names
    }
    return list(terms.values())


def _untold_place_terms(region: RegionResult) -> list[list[str]] | None:
    """Grouped by place, so the sentence counts places."""
    if region.no_data_reason != "role_not_resolved":
        return None
    return list(_untold_place_words(region).values()) or None


def _untold_place_words(region: RegionResult) -> dict[tuple[str, ...], list[str]]:
    """A place whose words also name another untold place ends with its graph label, so "Congo" and
    "Congo" read as two places.
    """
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
    """Only for `entity_ambiguous`: a region refused for another reason can still name ambiguous
    entities, and the wire field is empty for it.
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
    """None when the parsed door would refuse `part`, so no offered option fails."""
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
    """One option per ambiguous group and candidate, with other resolved entities pinned and other
    ambiguous rows left to ask again. Options name their group by index, since two groups can
    share one wording.
    """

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
    """The code's provenance is the only included source, since adding it to the others would keep
    them in scope. Exclusions stay.
    """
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
    names = (untold_place_name(texts, quote_first=False) for texts in places)
    return join_labels([name for name in names if name])


def _unit_options(region: RegionResult, part: ParsedPart) -> list[NoDataOption | None]:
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
    """None where the words cannot be told apart."""
    text = part.variable_text
    measure = without_ratio(text)
    if measure is None and part.quantity is not None and not names_ratio(text):
        measure = text
    return measure


def _said_measure(part: ParsedPart) -> str | None:
    measure = _undivided_measure(part)
    kept = [q for q in part.qualifiers if not names_ratio(q)]
    return f"{measure} ({', '.join(kept)})" if measure and kept else measure


def _held_sentence(region: RegionResult) -> str | None:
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
    words = [region.words_of(e.identity) for e in part.entities or () if not e.excluded]
    return list(dict.fromkeys(words))


def _with_direction(part: ParsedPart, axis: RoleAxis, *, stated: bool) -> ParsedPart:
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
    """The questions the data answers in place of the refused ratio, only where coverage found
    figures. A unit phrase keeps its currency alone, since "USD per person" states the ratio
    again.
    """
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


def _refuses_for_a_party(region: RegionResult) -> bool:
    return bool(region.headline_providers) and all(
        term.text.casefold() == OECD_HEADLINE.word for term in region.unbound_qualifiers
    )


def _by_headline(
    region: RegionResult, part: ParsedPart
) -> tuple[list[ParsedEntity], list[ParsedEntity]]:
    held = set(region.headline_providers)

    def has_one(entity: ParsedEntity) -> bool:
        whole, *members = region.entity_refs.get(entity.identity) or ("",)
        return whole in held or (bool(members) and held.issuperset(members))

    entities = part.entities or []
    return (
        [entity for entity in entities if has_one(entity)],
        [entity for entity in entities if not has_one(entity)],
    )


def _without_headline(region: RegionResult, part: ParsedPart | None) -> list[str]:
    if part is None or not _refuses_for_a_party(region):
        return []
    return [entity.text for entity in _by_headline(region, part)[1] if not entity.excluded]


def _headline_options(region: RegionResult, part: ParsedPart) -> list[NoDataOption | None]:
    """The question over the providers that have a headline, where "headline" is all that was
    refused. The DAC countries' total is labelled as another figure, and a part that ranks,
    lists, breaks down or shares its providers is not offered it. None for a part that leaves a
    party out.
    """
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


def _merged_part_scope(region: RegionResult, representative: RegionResult) -> PartScope | None:
    """The scope `region`'s part attaches. A merge keeps a `stated_choice_not_applied` row only on
    the part whose words stated it, since its offsets are into that part's text.
    """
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
    """Built from the merged scope's decision, so each warning matches a `dropped_entries` row. None
    where `representative` is `region`, whose warnings already hold them.
    """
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
    """Build a part from the original region and its answer representative.

    Text, operations and defaults come from `region` even when a merged representative supplies the
    spec. A raised departure fact reaches the part only while the warning it was raised beside does;
    on a candidates part only warnings with no reading's `spec_id` count.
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
                *surviving_facts(raised, [*warnings, *envelope_warnings]),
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
            name_corrections=region.name_corrections,
            asked_axes=region.every_member_axes,
            own_spec=None if representative is region else region.spec,
            members_in_words=region.members_in_words,
            scope_choices=scope_choices,
            named_measure=region.named_measure,
            posted_identity=region.posted_identity,
            excluded_sources=region.excluded_sources,
            whole_sides=unnamed_whole_sides(region, representative.spec),
            search_unfinished=region.search_unfinished,
            closest_only=closest_shown(region, representative),
        )
    if region.status == "candidates":
        # A conversion catalogue outage warns once per part.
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
            restatement=region.restatement,
            entity_refs=_entity_refs(region, region.restatement),
            operations=region.operations,
            include_skills=include_skills,
            skills_index=skills_index,
            # Part-wide facts come from warnings without a spec id.
            departure_facts=(
                *surviving_facts(
                    raised,
                    [w for w in (*region.warnings, *envelope_warnings) if w.spec_id is None],
                ),
                *region.inferred_facts,
            ),
            reading_facts=region.unpublished_whole_facts,
            request_words=region.entity_words is not None,
            name_corrections=region.name_corrections,
            asked_axes=region.every_member_axes,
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
    options = _options(region, asked=asked)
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
        options=options,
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
        form=_open_form(region, options),
        entity_refs=_entity_refs(region, restatement),
        operations=region.operations,
        include_skills=include_skills,
        skills_index=skills_index,
        cause=region.cause,
        rate_gap=region.rate_gap,
        window_gap_fact=region.window_gap_fact,
        departure_facts=surviving_facts(
            raised,
            [*region.warnings, *envelope_warnings],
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
    """Assemble one region into a one-part response. A supplied `echo` is used verbatim."""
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
    """Combine `regions` into one response, over what `collapse_same_shape` returned.

    It reads nothing, so the caller can assemble again over the same collapse.
    """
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
