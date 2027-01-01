"""Assemble response parts and render confirmation sentences without LLM or graph calls."""

from __future__ import annotations

import dataclasses
from collections.abc import Collection, Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, cast

from dfo_apis.search.models.outcomes import (
    AmbiguousEntityGroup,
    AmbiguousSourceGroup,
    CandidateSet,
    NoData,
    NoDataDenominator,
    NoDataOption,
    UnitAlternative,
)
from dfo_apis.search.models.parts.asked import (
    AskedSide,
)
from dfo_apis.search.models.parts.departure import (
    UNIT_REF,
    Departure,
)
from dfo_apis.search.models.parts.envelope import (
    Timing,
    Warning,
)
from dfo_apis.search.models.parts.warning_codes import DIRECTION_DISCARDED, ELECTED_SHAPE_NO_DATA
from dfo_apis.search.models.request import (
    Operation,
    ParsedPart,
)
from dfo_apis.search.models.response import (
    CandidatesPart,
    DefinitePart,
    EntityRefs,
    NoDataPart,
    Unsupported,
    UnsupportedPart,
)
from dfo_apis.search.models.spec.scope import (
    PartScope,
)
from dfo_apis.search.models.spec.trace import (
    ResolvedQualifier,
)
from dfo_apis.search.models.terms.vocab import (
    UNRESOLVED_NO_DATA_REASONS,
    DepartureCode,
    EntityRoleKey,
    NoDataGate,
    NoDataReason,
)
from dfo_apis.search.render.facts.departure_fact import DepartureFact, ordered_facts
from dfo_apis.search.render.heading import (
    HeadingPlan,
    declared_axis_names,
    heading_for,
    sibling_how_properties,
)
from dfo_apis.search.render.parts.assumptions import (
    NameCorrection,
    assumptions_for,
    common_assumptions,
)
from dfo_apis.search.render.parts.candidates import candidate_differences, candidates_sentence_plan
from dfo_apis.search.render.parts.departures import departures_from_facts
from dfo_apis.search.render.parts.no_data import (
    ScopeSources,
    UnlistedPopulation,
    no_data_message,
    no_data_sentence_plan,
)
from dfo_apis.search.render.plan import render_sentence_plan
from dfo_apis.search.render.tokens import plan_words, sentence_from_plan
from dfo_apis.search.retrieval.graph_reads.skills import match_spec_skills
from dfo_apis.search.retrieval.units.departures import (
    NO_ENTITY_WORDS,
    member_unavailable_fact,
    merged_entity_facts,
    merged_year_facts,
    scope_limited_fact,
    spec_departure_facts,
    stated_facts,
    without_request_words,
)
from dfo_apis.search.runtime import answer_profile
from dfo_apis.search.scope.axes.basis import offers_basis_of, with_deflation_basis
from dfo_apis.search.scope.composite import composite_exclusions
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.skills_index.types import SkillsIndex
from dfo_data_tools.platform.vocabulary.roles import (
    FlowFamily,
    RoleAxis,
)
from dfo_data_tools.platform.wire.problem import Cause
from search.engine.asked import part_asked
from search.engine.closest_match import (
    shows_measure_asked,
    spec_closest_match_fact,
    substituted_readings_fact,
)

if TYPE_CHECKING:
    from dfo_apis.search.binding.source_code import SourceCodeRefusal
    from dfo_apis.search.models.spec.spec import (  # Circular at runtime. Safe under TYPE_CHECKING.
        NearestRealSpec,
        Spec,
    )
    from dfo_apis.search.models.terms.grammar import (  # Circular at runtime. Safe under TYPE_CHECKING.
        GraphRef,
    )
    from dfo_apis.search.runtime.errors import RateGap
    from search.engine.region.result import RegionResult

# Part-scoped warning for omitted observations in a candidates part.
OBSERVATIONS_OMITTED = "observations_omitted"

SKILLS_INDEX_UNAVAILABLE = "skills_index_unavailable"
SKILLS_NOT_MATCHABLE = "skills_not_matchable"

ClosestOnly = Literal["alone", "merged"]
"""How an answer no binder was sure of shows its measure: by its Spec, or a same-shape merge's."""

NO_READING_FACTS: Mapping[str, Sequence[DepartureFact]] = MappingProxyType({})


def _observations_omitted_msg() -> str:
    return (
        "Observations were not fetched for this candidates part; resubmit a chosen "
        "candidate with include_observations to retrieve them."
    )


def _skills_index_unavailable_msg() -> str:
    return (
        "Skills were requested, but the shared skills index has not completed a "
        "build yet; this response's absence of skill matches says nothing about "
        "which skills exist or what they apply to."
    )


def skills_index_unavailable_warning(
    *, include_skills: bool, skills_index: SkillsIndex | None
) -> Warning | None:
    """The skills snapshot is captured once per request, in `core.py`."""
    if include_skills and skills_index is None:
        return Warning(
            code=SKILLS_INDEX_UNAVAILABLE,
            severity="warn",
            message=_skills_index_unavailable_msg(),
        )
    return None


def _skills_not_matchable_msg() -> str:
    return (
        "Skills were requested, but this part resolved to no spec, so it binds "
        "no graph nodes to match a skill against."
    )


def with_sentence(
    spec: Spec,
    *,
    keep_how_properties: frozenset[str] = frozenset(),
) -> Spec:
    """Render a confirmation sentence and store its text and token plan on `resolved`.

    `keep_how_properties` preserves sibling differences that folding could erase. Update the nested
    model because `model_copy(update=...)` skips validation.
    """
    plan = render_sentence_plan(spec, keep_how_properties=keep_how_properties)
    rendered = sentence_from_plan(plan)
    return spec.model_copy(
        update={
            "resolved": spec.resolved.model_copy(
                update={"rendered_sentence": rendered, "sentence_plan": plan}
            )
        }
    )


def with_skills(spec: Spec, *, index: SkillsIndex) -> Spec:
    """Twins are one level deep, so rebuild the parent's readings list. Update `resolved` because
    `model_copy(update=...)` skips validation.
    """
    twins = spec.resolved.equivalent_readings
    update: dict[str, object] = {"skills": match_spec_skills(spec, index=index)}
    if twins:
        update["equivalent_readings"] = [
            twin.model_copy(
                update={
                    "resolved": twin.resolved.model_copy(
                        update={"skills": match_spec_skills(twin, index=index)}
                    )
                }
            )
            for twin in twins
        ]
    return spec.model_copy(update={"resolved": spec.resolved.model_copy(update=update)})


class ScopeNotServedError(ValueError):
    """A part's scope compiles to another identity than its Spec, so its choices describe other
    rows.
    """

    def __init__(self, *, spec_id: str, compiled_spec_id: str) -> None:
        super().__init__(f"the scope compiled {compiled_spec_id}, but the part answers {spec_id}")
        self.spec_id = spec_id
        self.compiled_spec_id = compiled_spec_id


def with_scope_choices(spec: Spec, scope: PartScope) -> Spec:
    """Attach how the part was counted under `resolved.scope_choices`.

    Raises `ScopeNotServedError` for a scope compiling another identity, which producers refuse
    before assembly. A measure on a basis the choice offers leaves `alternative_measures`, so the
    choice is its one route.
    """
    if scope.compiled.spec_id != spec.spec_id:
        raise ScopeNotServedError(spec_id=spec.spec_id, compiled_spec_id=scope.compiled.spec_id)
    conversion = spec.resolved.unit_conversion
    served = with_deflation_basis(scope, None if conversion is None else conversion.deflation_basis)
    if spec.resolved.components:
        compiled = served.compiled.model_copy(update={"components": list(spec.resolved.components)})
        served = served.model_copy(update={"compiled": compiled})
    update: dict[str, object] = {"scope_choices": served}
    alternatives = spec.resolved.alternative_measures
    if alternatives is not None:
        update["alternative_measures"] = [
            alternative
            for alternative in alternatives
            if not offers_basis_of(served, alternative.definition.identity)
        ]
    return spec.model_copy(update={"resolved": spec.resolved.model_copy(update=update)})


def part_departure_facts(
    spec: Spec | None,
    *,
    raised: Sequence[DepartureFact],
    operations: Sequence[Operation],
    entity_words: Mapping[str, str] | None = NO_ENTITY_WORDS,
    members_in_words: bool = False,
) -> tuple[DepartureFact, ...]:
    """A part's departure facts in `DEPARTURE_ORDER`, without repeats: the `raised` ones and those
    read off `spec` and `operations`. The Spec's facts merge first, so its entities lead.
    """
    return ordered_facts(
        merged_year_facts(
            merged_entity_facts(
                [
                    *spec_departure_facts(
                        spec,
                        operations=operations,
                        entity_words=entity_words,
                        members_in_words=members_in_words,
                    ),
                    *raised,
                ]
            )
        )
    )


def part_departures(
    facts: Sequence[DepartureFact],
    *,
    family: FlowFamily | None,
    shown: Sequence[Spec],
    shows_data: bool,
    keep_how_properties: frozenset[str] = frozenset(),
    request_words: bool = True,
) -> list[Departure]:
    """The part's `departures`, one per stated fact. A door with no words of the request
    (`request_words` false) asks for nothing.
    """
    stated = [plan_words(_heading(spec, keep_how_properties=keep_how_properties)) for spec in shown]
    facts = stated_facts(facts, stated=stated)
    if not request_words:
        unasked = answer_profile.current().describes
        facts = tuple(without_request_words(fact, unasked=unasked) for fact in facts)
    return departures_from_facts(facts, family=family, shows_data=shows_data)


def _heading(spec: Spec, *, keep_how_properties: frozenset[str] = frozenset()) -> HeadingPlan:
    return heading_for(spec, keep_how_properties=keep_how_properties)


def closest_shown(region: RegionResult, representative: RegionResult) -> ClosestOnly | None:
    """Each part of a same-shape merge states its doubt, a folded one too."""
    if not region.closest_only:
        return None
    return "alone" if representative is region else "merged"


def closest_only_fact(
    *, variable_text: str | None, measure_noun: str, merged: bool = False
) -> DepartureFact:
    """For an answer no binder was sure of, which the lexical rule misses where its name has a word
    of the question ("exports" answered with exports of electricity).
    """
    if merged:
        return DepartureFact(
            code="closest_match", binding_ref=None, asked=variable_text, readings=True
        )
    return DepartureFact(
        code="closest_match", binding_ref=None, asked=variable_text, shown=measure_noun
    )


def _with_closest_match(
    facts: Sequence[DepartureFact],
    spec: Spec,
    *,
    measure_noun: str,
    variable_text: str | None,
    closest_only: ClosestOnly | None = None,
) -> tuple[DepartureFact, ...]:
    """A part states one `closest_match`, so `facts` that have one take no other."""
    if variable_text is None or any(fact.code == "closest_match" for fact in facts):
        return ordered_facts(facts)
    closest = spec_closest_match_fact(spec, variable_text=variable_text, measure_noun=measure_noun)
    if (
        closest is None
        and closest_only is not None
        and not shows_measure_asked(spec, variable_text=variable_text, measure_noun=measure_noun)
    ):
        closest = closest_only_fact(
            variable_text=variable_text,
            measure_noun=measure_noun,
            merged=closest_only == "merged",
        )
    return ordered_facts([*facts, closest] if closest is not None else facts)


def _with_readings_substituted(
    facts: Sequence[DepartureFact],
    *,
    shown: Sequence[Spec],
    warnings: Sequence[Warning],
    variable_text: str | None,
    closest_only: bool,
) -> tuple[DepartureFact, ...]:
    """Add the plural `closest_match` fact where readings were elected in place of a measure with no
    data, or no binder was sure of them. A resubmit names no measure in words, so it adds none.
    """
    if (
        variable_text is None
        or any(fact.code == "closest_match" for fact in facts)
        or not (closest_only or any(w.code == ELECTED_SHAPE_NO_DATA for w in warnings))
    ):
        return ordered_facts(facts)
    nouns = [(spec, _heading(spec).heading.noun.inline_text) for spec in shown]
    if closest_only:
        if any(
            shows_measure_asked(spec, variable_text=variable_text, measure_noun=noun)
            for spec, noun in nouns
        ):
            return ordered_facts(facts)
        fact = closest_only_fact(variable_text=variable_text, measure_noun="", merged=True)
        return ordered_facts([*facts, fact])
    readings = substituted_readings_fact(variable_text=variable_text, readings=nouns)
    return ordered_facts([*facts, readings] if readings is not None else facts)


def _definite_departure_facts(
    spec: Spec,
    *,
    heading: HeadingPlan,
    variable_text: str | None,
    raised: Sequence[DepartureFact],
    operations: Sequence[Operation],
    entity_words: Mapping[str, str] | None,
    members_in_words: bool,
    closest_only: ClosestOnly | None,
) -> tuple[DepartureFact, ...]:
    facts = [
        _with_price_basis_shown(fact, unit_text=heading.byline.unit_text or "")
        for fact in part_departure_facts(
            spec,
            raised=raised,
            operations=operations,
            entity_words=entity_words,
            members_in_words=members_in_words,
        )
    ]
    return _with_closest_match(
        facts,
        spec,
        measure_noun=heading.heading.noun.inline_text,
        variable_text=variable_text,
        closest_only=closest_only,
    )


def _with_price_basis_shown(fact: DepartureFact, *, unit_text: str) -> DepartureFact:
    """A price basis left without `shown` is not stated (`departures.stated_facts`)."""
    if fact.binding_ref != UNIT_REF or fact.shown is not None or not unit_text:
        return fact
    return dataclasses.replace(fact, shown=unit_text)


def _shared_family(specs: Sequence[Spec]) -> FlowFamily | None:
    """None when the Specs differ or there are none."""
    families = {_heading(spec).heading.family for spec in specs}
    return families.pop() if len(families) == 1 else None


def build_definite_part(
    spec: Spec,
    *,
    variable_text: str | None,
    warnings: list[Warning],
    separate: bool = False,
    timing_ms: Timing | None = None,
    restatement: ParsedPart | None = None,
    entity_refs: Sequence[EntityRefs] = (),
    operations: Sequence[Operation] = (),
    include_skills: bool = False,
    skills_index: SkillsIndex | None = None,
    departure_facts: Sequence[DepartureFact] = (),
    entity_words: Mapping[str, str] | None = NO_ENTITY_WORDS,
    name_corrections: Sequence[NameCorrection] = (),
    asked_axes: frozenset[RoleAxis] = frozenset(),
    own_spec: Spec | None = None,
    members_in_words: bool = False,
    scope_choices: PartScope | None = None,
    named_measure: Collection[tuple[str, str]] = (),
    posted_identity: bool = False,
    excluded_sources: frozenset[str] = frozenset(),
    whole_sides: Sequence[AskedSide] = (),
    search_unfinished: bool = False,
    closest_only: ClosestOnly | None = None,
) -> DefinitePart:
    """Build a definite part around its answering spec, which must contain a `StatVar`.

    `own_spec` is the part's Spec before a same-shape merge, and declared defaults are read from it.
    Axes the question or an operation runs over state no open role.
    """
    assert spec.resolved.members, "definite Spec has empty stat_vars"
    spec = with_sentence(spec)
    if scope_choices is not None:
        spec = with_scope_choices(spec, scope_choices)
    if include_skills and skills_index is not None:
        spec = with_skills(spec, index=skills_index)
    return DefinitePart(
        status="definite",
        variable_text=variable_text,
        separate=separate,
        warnings=warnings,
        timing_ms=timing_ms,
        spec=spec,
        restatement=restatement,
        entity_refs=list(entity_refs),
        operations=list(operations),
        asked=part_asked(
            spec,
            named=named_measure,
            posted=posted_identity,
            excluded=excluded_sources,
            whole_sides=whole_sides,
        ),
        departures=definite_departures(
            spec,
            variable_text=variable_text,
            raised=departure_facts,
            operations=operations,
            entity_words=entity_words,
            members_in_words=members_in_words,
            closest_only=closest_only,
        ),
        assumptions=assumptions_for(
            spec,
            corrections=name_corrections,
            asked_axes=asked_axes,
            operations=operations,
            own_spec=own_spec,
        ),
        excluded_sources=composite_exclusions(excluded_sources, get_index()),
        search_unfinished=search_unfinished,
    )


def definite_departures(
    spec: Spec,
    *,
    variable_text: str | None,
    raised: Sequence[DepartureFact],
    operations: Sequence[Operation],
    entity_words: Mapping[str, str] | None = NO_ENTITY_WORDS,
    members_in_words: bool = False,
    closest_only: ClosestOnly | None = None,
) -> list[Departure]:
    """The `departures` of a definite part answering with `spec`: the facts
    `_definite_departure_facts` reads off it, its `raised` facts and its reading's match,
    stated (`part_departures`) under its heading and byline."""
    heading = _heading(spec)
    return part_departures(
        _definite_departure_facts(
            spec,
            heading=heading,
            variable_text=variable_text,
            raised=raised,
            operations=operations,
            entity_words=entity_words,
            members_in_words=members_in_words,
            closest_only=closest_only,
        ),
        family=heading.heading.family,
        shown=[spec],
        shows_data=True,
        request_words=entity_words is not None,
    )


_SEARCH_DEPARTURE_CODES: frozenset[DepartureCode] = frozenset({"operation_not_applied"})


def build_no_data_part(
    reason: NoDataReason,
    *,
    variable_text: str | None,
    warnings: list[Warning],
    separate: bool = False,
    timing_ms: Timing | None = None,
    nearest_real: list[NearestRealSpec] | None = None,
    flagged_match: Spec | None = None,
    gate: NoDataGate | None = None,
    alternate_match: Spec | None = None,
    elected_stat_vars: list[GraphRef] | None = None,
    entity_terms: list[str] | None = None,
    unlisted: Mapping[str, UnlistedPopulation] | None = None,
    entity_groups: Sequence[Sequence[str]] | None = None,
    role_axis: EntityRoleKey | None = None,
    ambiguous_candidates: list[str] | None = None,
    ambiguous_entities: list[AmbiguousEntityGroup] | None = None,
    ambiguous_roles: Sequence[RoleAxis | None] | None = None,
    options: list[NoDataOption] | None = None,
    source_terms: list[str] | None = None,
    ambiguous_sources: list[AmbiguousSourceGroup] | None = None,
    qualifier_terms: list[ResolvedQualifier] | None = None,
    without_headline: Sequence[str] = (),
    unbound_sources: list[ResolvedQualifier] | None = None,
    scope: ScopeSources | None = None,
    unit_alternatives: list[UnitAlternative] | None = None,
    rate_gap: RateGap | None = None,
    denominator: NoDataDenominator | None = None,
    held: str | None = None,
    restatement: ParsedPart | None = None,
    form: ParsedPart | None = None,
    entity_refs: Sequence[EntityRefs] = (),
    operations: Sequence[Operation] = (),
    include_skills: bool = False,
    skills_index: SkillsIndex | None = None,
    cause: Cause | None = None,
    window_gap_fact: DepartureFact | None = None,
    departure_facts: Sequence[DepartureFact] = (),
    reading_facts: Mapping[str, Sequence[DepartureFact]] = NO_READING_FACTS,
    request_words: bool = True,
    source_code_refusal: SourceCodeRefusal | None = None,
    members_in_words: bool = False,
    role_sets: Sequence[str] = (),
    source_unanswered: bool = False,
    search_unfinished: bool = False,
    source_unsearched: bool = False,
) -> NoDataPart:
    """Build a no-data part with optional grounded near-matches.

    A part whose reason is unresolved ran no check, so it states only `operation_not_applied`. The
    part shows no data, so no departure text may claim it shows anything.
    """
    # The gap only applies to the selected reading.
    year_facts = [window_gap_fact] if window_gap_fact and alternate_match is None else []
    if alternate_match is not None and any(
        entity.role != "observationAbout" for entity in alternate_match.resolved.entities
    ):
        # "This measure has no recipients" is true of the selected reading, not of an alternate that
        # reads the place on its side. The selected reading's warning has no `spec_id`.
        departure_facts = [f for f in departure_facts if f.code != "direction_discarded"]
        warnings = [w for w in warnings if w.code != DIRECTION_DISCARDED or w.spec_id is not None]
    scope_fact = scope_limited_fact(flagged_match) if flagged_match is not None else None
    alternate_facts = (
        reading_facts.get(alternate_match.spec_id, ()) if alternate_match is not None else ()
    )
    # A private provider the request named has no ODA, which is why the flagged match has no data.
    named_facts = (
        tuple(
            fact
            for fact in reading_facts.get(flagged_match.spec_id, ())
            if fact.code == "official_donors_read" and fact.named
        )
        if flagged_match is not None and alternate_match is None
        else ()
    )
    facts = part_departure_facts(
        None,
        raised=[
            *departure_facts,
            *year_facts,
            *([scope_fact] if scope_fact else []),
            *alternate_facts,
            *named_facts,
        ],
        operations=operations,
    )
    if reason in UNRESOLVED_NO_DATA_REASONS:
        # The request was never read into the graph, so no check or source limited anything.
        facts = tuple(fact for fact in facts if fact.code in _SEARCH_DEPARTURE_CODES)
        scope = None
    if alternate_match is not None:
        facts = _with_closest_match(
            facts,
            alternate_match,
            measure_noun=_heading(alternate_match).heading.noun.inline_text,
            variable_text=variable_text,
        )
    departures = part_departures(
        facts,
        family=_heading(flagged_match).heading.family if flagged_match else None,
        shown=[flagged_match] if flagged_match else [],
        shows_data=False,
        request_words=request_words,
    )
    if nearest_real:
        keep_how_properties = sibling_how_properties(nearest_real)
        nearest_real = cast(
            "list[NearestRealSpec]",
            [with_sentence(s, keep_how_properties=keep_how_properties) for s in nearest_real],
        )
    flagged_match = with_sentence(flagged_match) if flagged_match else None
    alternate_match = with_sentence(alternate_match) if alternate_match else None
    plan = no_data_sentence_plan(
        reason,
        gate=gate,
        flagged_match=flagged_match,
        alternate_match=alternate_match,
        nearest_real=nearest_real,
        elected_stat_vars=elected_stat_vars,
        variable_term=variable_text,
        entity_terms=entity_terms,
        unlisted=unlisted,
        entity_groups=entity_groups,
        role_axis=role_axis,
        ambiguous_candidates=ambiguous_candidates,
        ambiguous_roles=ambiguous_roles,
        qualifier_terms=qualifier_terms,
        without_headline=without_headline,
        source_terms=source_terms,
        scope=scope,
        denominator=denominator,
        held=held,
        departures=departures,
        source_code_refusal=source_code_refusal,
        members_in_words=members_in_words,
        role_sets=role_sets,
        source_unanswered=source_unanswered,
    )
    rendered = sentence_from_plan(plan)
    if include_skills and skills_index is not None:
        if nearest_real:
            nearest_real = cast(
                "list[NearestRealSpec]",
                [with_skills(s, index=skills_index) for s in nearest_real],
            )
        flagged_match = with_skills(flagged_match, index=skills_index) if flagged_match else None
        alternate_match = (
            with_skills(alternate_match, index=skills_index) if alternate_match else None
        )
    part_warnings = list(warnings)
    if include_skills:
        part_warnings.append(
            Warning(code=SKILLS_NOT_MATCHABLE, severity="warn", message=_skills_not_matchable_msg())
        )

    return NoDataPart(
        status="no_data",
        variable_text=variable_text,
        separate=separate,
        warnings=part_warnings,
        timing_ms=timing_ms,
        no_data=NoData(  # type: ignore[arg-type]
            reason=reason,
            message=no_data_message(
                reason,
                variable_term=variable_text,
                entity_terms=entity_terms,
                unlisted=unlisted,
                entity_groups=entity_groups,
                role_axis=role_axis,
                ambiguous_candidates=ambiguous_candidates,
                ambiguous_roles=ambiguous_roles,
                elected_stat_vars=elected_stat_vars,
                qualifier_terms=qualifier_terms,
                without_headline=without_headline,
                source_terms=source_terms,
                scope=scope,
                denominator=denominator,
                held=held,
                source_code_refusal=source_code_refusal,
                members_in_words=members_in_words,
                role_sets=role_sets,
                source_unanswered=source_unanswered,
            ),
            nearest_real=nearest_real,
            flagged_match=flagged_match,
            gate=gate,
            alternate_match=alternate_match,
            elected_count=len(elected_stat_vars) if elected_stat_vars is not None else None,
            entity_terms=entity_terms or [],
            ambiguous_entities=ambiguous_entities or [],
            source_terms=source_terms or [],
            ambiguous_sources=ambiguous_sources or [],
            cause=cause,
            unbound_qualifiers=[*(qualifier_terms or ()), *(unbound_sources or ())],
            unit_alternatives=unit_alternatives,
            denominator=denominator,
            options=options or [],
            rate_gap=dataclasses.asdict(rate_gap) if rate_gap else None,
            search_unfinished=search_unfinished,
            source_unsearched=source_unsearched,
        ),
        rendered_sentence=rendered,
        sentence_plan=plan,
        restatement=restatement,
        form=form,
        entity_refs=list(entity_refs),
        operations=list(operations),
        departures=departures,
    )


def build_unsupported_part(
    code: str,
    pointer: str,
    detail: str,
    definition: dict[str, object],
    *,
    variable_text: str | None,
    warnings: list[Warning],
    separate: bool = False,
    timing_ms: Timing | None = None,
    restatement: ParsedPart | None = None,
    entity_refs: Sequence[EntityRefs] = (),
    operations: Sequence[Operation] = (),
    include_skills: bool = False,
    skills_index: SkillsIndex | None = None,
    cause: Cause | None = None,
) -> UnsupportedPart:
    part_warnings = list(warnings)
    if include_skills:
        part_warnings.append(
            Warning(code=SKILLS_NOT_MATCHABLE, severity="warn", message=_skills_not_matchable_msg())
        )

    return UnsupportedPart(
        status="unsupported",
        variable_text=variable_text,
        separate=separate,
        warnings=part_warnings,
        timing_ms=timing_ms,
        unsupported=Unsupported(
            code=code,
            pointer=pointer,
            detail=detail,
            definition=definition,
            cause=cause,
        ),
        restatement=restatement,
        entity_refs=list(entity_refs),
        operations=list(operations),
    )


def build_candidates_part(
    specs: list[Spec],
    *,
    variable_text: str | None,
    warnings: list[Warning],
    separate: bool = False,
    timing_ms: Timing | None = None,
    max_candidates: int | None = None,
    include_observations: bool = False,
    budget_truncated: bool = False,
    restatement: ParsedPart | None = None,
    entity_refs: Sequence[EntityRefs] = (),
    operations: Sequence[Operation] = (),
    include_skills: bool = False,
    skills_index: SkillsIndex | None = None,
    departure_facts: Sequence[DepartureFact] = (),
    reading_facts: Mapping[str, Sequence[DepartureFact]] = NO_READING_FACTS,
    request_words: bool = True,
    name_corrections: Sequence[NameCorrection] = (),
    asked_axes: frozenset[RoleAxis] = frozenset(),
    search_unfinished: bool = False,
    closest_only: bool = False,
) -> CandidatesPart:
    """Build a candidates part from competing specs, the elected reading first.

    `budget_truncated` records upstream omissions, which make the total unknown. No candidate is
    selected, so asking for observations adds a warning. The part's assumptions are those common to
    every reading.
    """
    cap = max_candidates if max_candidates is not None else len(specs)
    clamped = list(specs)[:cap]
    truncated = budget_truncated or len(specs) > cap

    keep_how_properties = sibling_how_properties(clamped)
    clamped = [with_sentence(spec, keep_how_properties=keep_how_properties) for spec in clamped]
    candidate_differences(clamped, axis_declarations=declared_axis_names())

    if include_skills and skills_index is not None:
        clamped = [with_skills(spec, index=skills_index) for spec in clamped]

    departures = part_departures(
        _with_readings_substituted(
            part_departure_facts(
                None,
                raised=[
                    *departure_facts,
                    *(fact for spec in clamped for fact in reading_facts.get(spec.spec_id, ())),
                    *(fact for spec in clamped if (fact := member_unavailable_fact(spec))),
                ],
                operations=operations,
            ),
            shown=clamped,
            warnings=warnings,
            variable_text=variable_text,
            closest_only=closest_only,
        ),
        family=_shared_family(clamped),
        shown=clamped,
        shows_data=True,
        keep_how_properties=keep_how_properties,
        request_words=request_words,
    )
    reading_lists = [
        assumptions_for(
            spec,
            corrections=name_corrections,
            asked_axes=asked_axes,
            operations=operations,
        )
        for spec in clamped
    ]
    assumptions = common_assumptions(reading_lists)
    reading_assumptions = {
        spec.spec_id: items for spec, items in zip(clamped, reading_lists, strict=True)
    }
    plan = candidates_sentence_plan(
        clamped,
        departures=departures,
        assumptions=assumptions,
        truncated=truncated,
        total=len(specs) if not budget_truncated else None,
    )
    rendered = sentence_from_plan(plan)

    part_warnings = list(warnings)
    if include_observations:
        part_warnings.append(
            Warning(code=OBSERVATIONS_OMITTED, severity="warn", message=_observations_omitted_msg())
        )
    return CandidatesPart(
        status="candidates",
        variable_text=variable_text,
        separate=separate,
        warnings=part_warnings,
        timing_ms=timing_ms,
        candidates=CandidateSet(
            ordering="intent_rank",
            max_candidates=cap,
            specs=clamped,
            truncated=truncated,
        ),
        rendered_sentence=rendered,
        sentence_plan=plan,
        restatement=restatement,
        entity_refs=list(entity_refs),
        operations=list(operations),
        departures=departures,
        assumptions=assumptions,
        reading_assumptions=reading_assumptions,
        search_unfinished=search_unfinished,
    )
