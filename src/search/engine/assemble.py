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
    AskedExclusion,
    PartAsked,
)
from dfo_apis.search.models.parts.assumption import (
    Assumption,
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
    PartOrigin,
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
    Ordering,
)
from dfo_apis.search.reading.matches.qualifier_lookup import normalize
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
from search.engine.asked import QuestionInputs, part_asked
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

# Index warnings belong to the envelope (`envelope.make_response` adds skills_index_incomplete).
# Unmatchable-skill warnings belong to a part.
SKILLS_INDEX_UNAVAILABLE = "skills_index_unavailable"
SKILLS_NOT_MATCHABLE = "skills_not_matchable"

ClosestOnly = Literal["alone", "merged"]
"""How an answer no binder was sure of (`RegionResult.closest_only`) shows its measure: by
its own Spec, or by one a same-shape merge widened to several parts' series."""

NO_READING_FACTS: Mapping[str, Sequence[DepartureFact]] = MappingProxyType({})
"""No departure facts for any reading of a candidates part."""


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
    """Warn when skills were requested before the shared index's first build.

    The request snapshot is captured once in ``core.py``. Return ``None`` when the request
    omits skills or a snapshot is ready.
    """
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
    """Render a confirmation sentence and store its text and token plan on ``resolved``.

    The plan has the heading and byline alone: how the answer departs from its request
    is the part's ``departures``. Sentence rendering uses the cached axis-label index and
    does not make any LLM or graph call. Update the nested ``resolved`` model because
    ``model_copy(update=...)`` skips validation and the sentence fields live there.
    ``keep_how_properties`` preserves sibling differences that sentence folding could
    erase. The sentence states no slot the identity's five-tuple pins
    (`identity_pinned_properties`).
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
    """Attach skill matches for the spec and each equivalent reading under ``resolved.skills``.

    Match each twin on its bindings. Rebuild the parent readings list because
    twins are one level deep. Update ``resolved`` because ``model_copy(update=...)`` skips
    validation and the skills field belongs to that nested model.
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
    """A part's scope compiles to an identity other than the Spec the part answers, so its
    choices describe another identity's rows (`with_scope_choices`). `spec_id` is the
    Spec's, `compiled_spec_id` the scope's."""

    def __init__(self, *, spec_id: str, compiled_spec_id: str) -> None:
        super().__init__(f"the scope compiled {compiled_spec_id}, but the part answers {spec_id}")
        self.spec_id = spec_id
        self.compiled_spec_id = compiled_spec_id


def with_scope_choices(spec: Spec, scope: PartScope) -> Spec:
    """Attach how the part was counted under ``resolved.scope_choices``. The scope's compiled
    record is ``spec`` itself, a composite's stating the years each component serves once
    converted (`ResolvedSpec.components`). A
    scope compiling any other identity raises `ScopeNotServedError`: its choices describe
    that identity's rows. Such a scope never reaches assembly: the producers of a single
    answer refuse it (`region.result.unserved_scope_refusal`), and a same-shape merge whose
    scope compiles elsewhere refuses to merge (`same_shape._collapse_group`, `_RefuseMerge`).
    Its
    measure-basis labels name whose prices deflate the answer as ``spec``'s conversion states
    it (`scope.basis.with_deflation_basis`). An
    alternative measure on a basis the measure-basis choice offers
    (`scope.basis.offers_basis_of`) leaves ``resolved.alternative_measures``, since the choice
    is the part's one route to it. Update ``resolved`` because ``model_copy(update=...)``
    skips validation and the field belongs to it."""
    if scope.compiled.spec_id != spec.spec_id:
        raise ScopeNotServedError(spec_id=spec.spec_id, compiled_spec_id=scope.compiled.spec_id)
    # The measure-basis labels name the basis the answer's conversion states, as its byline
    # does.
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


def unapplied_qualifier_warnings(
    qualifier_warnings: Sequence[Warning],
    phrases: Sequence[str],
    *,
    admitted: frozenset[str],
) -> list[Warning]:
    """Return warnings for paired phrases absent from `admitted` after stripping and
    case-folding the phrases, as in `admitted_qualifier_phrases`."""
    return [
        warning
        for warning, phrase in zip(qualifier_warnings, phrases, strict=True)
        if normalize(phrase) not in admitted
    ]


def part_departure_facts(
    spec: Spec | None,
    *,
    raised: Sequence[DepartureFact],
    operations: Sequence[Operation],
    entity_words: Mapping[str, str] | None = NO_ENTITY_WORDS,
    members_in_words: bool = False,
    named_sides: Collection[RoleAxis] | None = None,
) -> tuple[DepartureFact, ...]:
    """A part's departure facts in `DEPARTURE_ORDER`, without repeats. They are `raised`,
    the facts whose warnings appear on the part or its envelope, and those read off the `spec`
    it answers with and the `operations` it includes (`departures.spec_departure_facts`,
    which asks a group in `entity_words`, words a whole side's way back to its members as
    `members_in_words` says, and reads the sides the request named off `named_sides` where
    given). A part answering with no Spec reads only its
    operations. The `entity_unavailable` facts of one role merge into one
    (`departures.merged_entity_facts`), the Spec's first, so its entities lead in the
    answer's entity order, and the years a side's total and its members miss merge into
    one `year_unavailable` (`departures.merged_year_facts`)."""
    return ordered_facts(
        merged_year_facts(
            merged_entity_facts(
                [
                    *spec_departure_facts(
                        spec,
                        operations=operations,
                        entity_words=entity_words,
                        members_in_words=members_in_words,
                        named_sides=named_sides,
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
    """The part's `departures`, one per fact it states (`departures.stated_facts`) in
    `DEPARTURE_ORDER`, each with its text (`render.departures.departures_from_facts`).
    `family` is the flow family of the part's answer, which names the roles a breakdown is
    over; `shown` are the Specs whose heading and byline the part shows, under
    `keep_how_properties` on a candidates part, and `shows_data` whether it shows data,
    false on a no-data part. A part whose door has no words of the request (a resubmit,
    `request_words` false) asks for nothing (`departures.without_request_words`)."""
    stated = [plan_words(_heading(spec, keep_how_properties=keep_how_properties)) for spec in shown]
    facts = stated_facts(facts, stated=stated)
    if not request_words:
        unasked = answer_profile.current().describes
        facts = tuple(without_request_words(fact, unasked=unasked) for fact in facts)
    return departures_from_facts(facts, family=family, shows_data=shows_data)


def _heading(spec: Spec, *, keep_how_properties: frozenset[str] = frozenset()) -> HeadingPlan:
    """The heading and byline `spec` states (`heading_for`), as its sentence plan does."""
    return heading_for(spec, keep_how_properties=keep_how_properties)


def closest_shown(region: RegionResult, representative: RegionResult) -> ClosestOnly | None:
    """How the part of `region` shows a measure no binder was sure of, `representative` holding
    the Spec it answers with, or `None` for one a binder was. Each part of a same-shape merge
    states its own doubt, a folded one too."""
    if not region.closest_only:
        return None
    return "alone" if representative is region else "merged"


def closest_only_fact(
    *, variable_text: str | None, measure_noun: str, merged: bool = False
) -> DepartureFact:
    """The `closest_match` departure of an answer no binder was sure of
    (`RegionResult.closest_only`), which the lexical rule (`closest_match.closest_match_fact`)
    misses where its name has a word of the question: "exports" answered with exports of
    electricity. It names the measure shown under `measure_noun`. A `merged` Spec shows the
    series of several parts, so the fact speaks of its readings."""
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
    """`facts` with the lexical `closest_match` fact of the reading `spec` shows under the
    heading's `measure_noun` (`spec_closest_match_fact`), at any retrieval score. A
    part states one `closest_match`, so `facts` with one already, such as an answer on
    the elected shape's measure sibling, take none. An answer no binder was sure of
    (`closest_only`) states one where the lexical rule finds none (`closest_only_fact`), unless
    it shows the measure asked for (`shows_measure_asked`)."""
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
    """`facts` of a candidates part with the plural `closest_match` fact
    (`substituted_readings_fact`) when `warnings` have `elected_shape_no_data`, no fact of
    `facts` states a closest match yet, and none of the readings `shown` names the measure
    asked: the readings were elected in place of a measure that has no data. Readings no
    binder was sure of (`closest_only`) state it unless one shows the measure asked for
    (`shows_measure_asked`). A resubmit
    (`variable_text` `None`) names no measure in words for the plural text to ask for, so
    it states none."""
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
    named_sides: Collection[RoleAxis] | None,
    closest_only: ClosestOnly | None,
) -> tuple[DepartureFact, ...]:
    """A definite part's departure facts (`part_departure_facts`), with the byline's price
    basis as `shown` on a price-basis fact that lacks it, and the `closest_match` fact of its
    reading (`_with_closest_match`)."""
    facts = [
        _with_price_basis_shown(fact, unit_text=heading.byline.unit_text or "")
        for fact in part_departure_facts(
            spec,
            raised=raised,
            operations=operations,
            entity_words=entity_words,
            members_in_words=members_in_words,
            named_sides=named_sides,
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
    """`fact` stating the byline's `unit_text` ("current US dollars") as `shown` when it
    is a price basis the answer did not apply, raised before the served unit was known.
    Any other fact, or an empty `unit_text`, stands. A price basis left without `shown` is
    not stated (`departures.stated_facts`)."""
    if fact.binding_ref != UNIT_REF or fact.shown is not None or not unit_text:
        return fact
    return dataclasses.replace(fact, shown=unit_text)


def _shared_family(specs: Sequence[Spec]) -> FlowFamily | None:
    """The flow family every one of `specs` answers in, or `None` when they differ or
    there are none."""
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
    assumption_echo: Sequence[Assumption] | None = None,
    name_corrections: Sequence[NameCorrection] = (),
    asked_axes: frozenset[RoleAxis] = frozenset(),
    own_spec: Spec | None = None,
    members_in_words: bool = False,
    scope_choices: PartScope | None = None,
    named_measure: Collection[tuple[str, str]] = (),
    posted_identity: bool = False,
    origin: PartOrigin | None = None,
    excluded_sources: frozenset[str] = frozenset(),
    carried_asked: PartAsked | None = None,
    asked_exclusions: Sequence[AskedExclusion] = (),
    idle_exclusions: Sequence[str] = (),
    question: QuestionInputs | None = None,
    noted_warnings: Collection[Warning] = (),
    stated_warnings: Sequence[Warning] = (),
    named_sides: Collection[RoleAxis] | None = None,
    search_unfinished: bool = False,
    closest_only: ClosestOnly | None = None,
) -> DefinitePart:
    """Build a definite part around its answering spec.

    Every definite spec must contain a `StatVar`. The part's election warnings
    (`slot_defaulted`, `family_total_absent`) stay on the part. Skill matches attach when
    requested and indexed. ``departure_facts`` are the raised facts whose warnings appear on the part or envelope. ``definite_departures`` adds those the spec, the operations
    and the reading's match include. ``entity_words`` are the request's words for each
    entity name (`RegionResult.entity_words`), in which a group read as members is asked.
    ``assumption_echo`` is the list a dataset resubmit entry echoed
    (`RegionResult.assumption_echo`), of which the part states those that still apply
    (`render.assumptions.assumptions_for`), None when it echoed none.
    ``name_corrections`` are the entity names the request's door read in place of its
    typed words (`RegionResult.name_corrections`), of which the part states those ``spec``
    binds. ``asked_axes`` are the flow axes the request's words asked every member of
    (`RegionResult.every_member_axes`). They and the axes ``operations`` run over state no
    open role. ``own_spec`` is the part's Spec before a same-shape merge gave it
    ``spec``. Read the declared defaults from ``own_spec``, or from ``spec`` when it is None.
    ``members_in_words`` is whether the part's door asks for a flow side's members in the
    question's words (`RegionResult.members_in_words`). ``scope_choices`` is how the part
    was counted (`RegionResult.scope_choices`), attached to ``spec`` when given.
    ``named_measure``, ``posted_identity`` and ``origin`` record the requested measure and
    window (`asked.part_asked`): the measure values its words or basis
    entry named (`RegionResult.named_measure`), whether a dataset_resubmit identity entry
    posted the identity, and the first answer that entry switched the part from, which the
    part passes back.
    ``excluded_sources`` are the member provenances the part excludes
    (`RegionResult.excluded_sources`). The part echoes those that belong to a composite's
    component tables (`composite.composite_exclusions`), and its `asked` records the
    datasets they belong to. ``carried_asked`` is what the part keeps of its entry's echoed
    `asked` where it is its origin (`RegionResult.carried_asked`), and
    ``asked_exclusions`` and ``idle_exclusions`` the exclusions its question asked
    (`RegionResult.asked_exclusions`, `RegionResult.idle_exclusions`), and
    ``stated_warnings`` the response's warnings whose phrase it leaves unapplied, which its
    `asked` records (`asked.reading_warnings`). ``question`` is what the question gave the
    part's departures and notes (`asked.QuestionInputs`), which its `asked.question` records,
    None on a part no question answered, and ``noted_warnings`` the notes it states
    (`RegionResult.noted_warnings`), which its `asked` records as the question's words
    alone. ``named_sides`` are the flow sides a rebuilt part's question named
    (`RegionResult.named_sides`), None on a question door. ``search_unfinished`` sets the
    part's field of that name (`RegionResult.search_unfinished`). ``closest_only`` marks an
    answer no binder was sure of (`RegionResult.closest_only`).
    """
    # A definite spec must include at least one confirmed `StatVar`.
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
        origin=origin,
        asked=part_asked(
            spec,
            named=named_measure,
            posted=posted_identity,
            origin=origin,
            excluded=excluded_sources,
            carried=carried_asked,
            organisations=asked_exclusions,
            idle=idle_exclusions,
            warnings=warnings,
            stated=stated_warnings,
            question=question,
            noted_stated=noted_warnings,
        ),
        departures=definite_departures(
            spec,
            variable_text=variable_text,
            raised=departure_facts,
            operations=operations,
            entity_words=entity_words,
            members_in_words=members_in_words,
            named_sides=named_sides,
            closest_only=closest_only,
        ),
        assumptions=assumptions_for(
            spec,
            echo=assumption_echo,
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
    named_sides: Collection[RoleAxis] | None = None,
    closest_only: ClosestOnly | None = None,
) -> list[Departure]:
    """The `departures` of a definite part answering with `spec`: the facts
    `_definite_departure_facts` reads off it, its `raised` facts and its reading's match,
    stated (`part_departures`) under its heading and byline. A streamed part's list once its
    observations are read is built here too (`enrichment.late_departures`)."""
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
            named_sides=named_sides,
            closest_only=closest_only,
        ),
        family=heading.heading.family,
        shown=[spec],
        shows_data=True,
        request_words=entity_words is not None,
    )


# Departures for operations Search cannot compute, regardless of graph data.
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

    ``flagged_match`` is the elected variable and place without data. ``nearest_real`` lists
    confirmed specs with data after constraint relaxation. ``alternate_match`` is a
    different, data-bearing reading when ``gate`` is ``only_alternate_has_data``. The gate
    code is on ``NoData.gate``. ``elected_stat_vars`` lets sentence composition name an
    variable matching exactly before a nearest substitute.

    ``entity_terms`` preserves the place wording seen by the engine, ``unlisted`` the populations
    among them no source lists exactly (`UnlistedPopulation`), and ``entity_groups`` groups a
    ``role_not_resolved`` refusal's terms by the place each names. ``role_axis`` names an open
    origin or destination axis in ``no_observations`` copy, and the side the misdirected populations
    of a ``role_incompatible`` refusal sit on (`misdirected_sentence`).
    ``ambiguous_candidates`` feeds the wording. ``ambiguous_entities`` includes structured
    graph candidates, and ``ambiguous_roles`` names the flow axis of each ambiguous wording
    the sentence marks as a slot, parallel to ``entity_terms``. ``options`` are the ready
    requests of a refusal that asks for a choice (`conjoin._options`).
    ``source_unanswered`` is whether a ``timed_out`` part rests on a data source that did
    not answer. ``search_unfinished`` and ``source_unsearched`` set the ``NoData`` fields of
    those names. ``source_terms`` are the source wordings a ``source_not_resolved`` or
    ``source_ambiguous`` outcome rests on, or the publisher code a ``source_code_*`` outcome
    rests on, and ``ambiguous_sources`` pairs each ambiguous one with its candidates. For
    ``source_ambiguous`` and ``source_code_ambiguous`` ``ambiguous_candidates`` has the
    candidates' labels. ``source_code_refusal`` is the refusal a ``source_code_*`` outcome
    rests on, whose sentence it words. ``members_in_words`` is whether the asker typed the
    question (`RegionResult.members_in_words`), which words the next step of a refused set,
    and ``role_sets`` the sets it names by a role word (`role_sets_sentence`).
    ``without_headline`` names the parties a refusal of "headline" says have none.
    ``qualifier_terms`` are the category terms of a ``qualifier_not_bound`` outcome, and
    ``unbound_sources`` the sources it could not bind. ``NoData.unbound_qualifiers`` lists
    both, terms first. ``scope`` names the sources an outcome the request reached was read
    under (`no_data.scope_sentence`), and an unresolved outcome ignores it.
    ``unit_alternatives`` includes a ``unit_not_resolved`` refusal's capped currencies.
    ``None`` omits it. ``denominator`` includes a ``denominator_not_available`` refusal's
    denominator asked and found, which its sentence names. ``held`` is the sentence naming
    what is held in place of the ratio asked (`no_data.other_party_sentence`).
    ``NoData.message`` is the bare no-data sentence with every term the part names.

    Sentence plans reuse each near-match's tokens under a gate-specific lead-in. A skills
    request adds ``skills_not_matchable`` for the answer and matches available near-matches
    when an index is available. ``cause`` is populated for ``rate_coverage_gap``, and
    ``rate_gap`` where the tables say what it lacks.
    `window_gap_fact` is the `year_unavailable` fact for a selected reading with data
    at the requested place outside the requested years (`departures.window_gap_fact`).
    The part includes it unless it shows an alternate, and leaves out a `direction_discarded`
    fact, and the selected reading's `direction_discarded` warning, where the alternate it
    shows has a provider or a recipient.
    ``departure_facts`` are the raised facts whose warnings appear on the part or envelope,
    stated without the request's words when ``request_words`` is false (a resubmit).
    An alternate adds its reading's `closest_match` fact (`_with_closest_match`) and its
    facts in ``reading_facts``, by `spec_id` (`RegionResult.unpublished_whole_facts`). The part does not show any data, so no departure
    text claims it shows anything. Where it does not show an alternate it states the flagged match's
    `official_donors_read` for a private provider the request named, which ODA leaves out.
    A check limited to the values the engine chose for the flagged match adds a
    `scope_limited` departure (`departures.scope_limited_fact`).
    A part whose ``reason`` is unresolved (`NoData.category`) ran no check, so it includes
    only `operation_not_applied`, the one departure about Search itself.
    """
    # The gap only applies to the selected reading. Omit it if the part shows an alternate.
    year_facts = [window_gap_fact] if window_gap_fact and alternate_match is None else []
    if alternate_match is not None and any(
        entity.role != "observationAbout" for entity in alternate_match.resolved.entities
    ):
        # "This measure has no recipients" is true of the selected reading, not of an alternate
        # that reads the place on its side. The selected reading's warning has no `spec_id`.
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
        # The request was never read into the graph, so no check ran to leave anything
        # out. Only what Search itself does not do departs, and no source limited it.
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
    # ``model_copy`` preserves each near-match's concrete subclass. These casts reflect it.
    if nearest_real:
        # Preserve bound/unbound differences among sibling near-matches.
        keep_how_properties = sibling_how_properties(nearest_real)
        nearest_real = cast(
            "list[NearestRealSpec]",
            [with_sentence(s, keep_how_properties=keep_how_properties) for s in nearest_real],
        )
    flagged_match = with_sentence(flagged_match) if flagged_match else None
    alternate_match = with_sentence(alternate_match) if alternate_match else None
    # Reuse near-match sentence tokens after the no-data phrase and gate-specific lead-in.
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
        # Skill matching is independent of sentence rendering.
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
    """Wrap an unsupported payload in a part.

    A requested skills match adds ``skills_not_matchable`` because this part has no spec.
    The supplied skills index is unused. ``cause`` is populated for ``recipe_not_declared``.
    """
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
    ordering: Ordering = "intent_rank",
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
    assumption_echoes: Mapping[str, Sequence[Assumption]] = MappingProxyType({}),
    search_unfinished: bool = False,
    closest_only: bool = False,
) -> CandidatesPart:
    """Build a candidates part from competing specs, in the order given: the elected
    reading first and its rivals in menu order (`region.status_rule`), or the order a
    resubmit posted. ``ordering`` is the wire label, `intent_rank` unless a resubmit posted
    another.

    The cap defaults to the input length. ``budget_truncated`` records upstream omissions
    and combines with the local cap for ``CandidateSet.truncated``. The summary omits a
    possible-total count when upstream omissions make it unknown.

    Sentence rendering preserves differing how-axis values, states shared departures once, and marks
    the remaining distinctions. ``include_observations`` adds a warning because no candidate
    is selected for observation retrieval. Requested skills attach to each clamped candidate
    when the index snapshot is available. ``departure_facts`` are the raised facts that
    apply to every reading the part shows. Read each reading's `member_unavailable` from
    its spec (`member_unavailable_fact`), and its text names the source that reading reads,
    which ties it to the reading.
    ``reading_facts`` are the facts of each reading by `spec_id`, each naming the dataset
    it applies to (`RegionResult.unpublished_whole_facts`). The part states those of the
    readings it shows, once each. Their text names roles in the flow family every clamped
    reading shares. A part warned
    `elected_shape_no_data`, or whose readings no binder was sure of (``closest_only``,
    `RegionResult.closest_only`), states one `closest_match` departure
    (`_with_readings_substituted`).
    ``request_words`` is false on a door that has no words of the request (a resubmit).
    ``name_corrections`` are the entity names the request's door read in place of its
    typed words (`RegionResult.name_corrections`). Each reading states those it binds.
    ``asked_axes`` are the flow axes the request's words asked every member of
    (`RegionResult.every_member_axes`). They and the axes ``operations`` run over state no
    open role. `CandidatesPart.reading_assumptions` has each shown reading's list, as
    a definite part answering it would include (`assumptions_for`), and the part's
    assumptions are the items common to all those lists (`common_assumptions`).
    ``assumption_echoes`` has the list a dataset resubmit candidates entry echoed for a
    reading, under its spec_id (`RegionResult.reading_assumption_echoes`), with which that
    reading's list is read. ``search_unfinished`` sets the part's field of that name
    (`RegionResult.search_unfinished`).
    """
    cap = max_candidates if max_candidates is not None else len(specs)
    clamped = list(specs)[:cap]
    # Report either upstream budget omissions or this function's cap.
    truncated = budget_truncated or len(specs) > cap

    keep_how_properties = sibling_how_properties(clamped)
    clamped = [with_sentence(spec, keep_how_properties=keep_how_properties) for spec in clamped]
    # Marks the tokens that set each reading apart (`SentenceToken.distinguishes`).
    candidate_differences(clamped, axis_declarations=declared_axis_names())

    if include_skills and skills_index is not None:
        # Skill matching is independent of sentence rendering.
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
    # What each reading assumes once picked: the list its definite part would include. The
    # part includes only their common assumptions.
    reading_lists = [
        assumptions_for(
            spec,
            echo=assumption_echoes.get(spec.spec_id),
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
        # Show the pre-clamp total only when no upstream budget hid candidates.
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
            ordering=ordering,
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
