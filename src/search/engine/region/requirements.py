"""Judge what the request asks for against the part's final answers.

Each requirement is recorded once in the part's ledger and nothing departs then. `judge` judges
every final answer on its shape and bindings, and all disclosures (trace terms, refusal terms,
departures) derive from that one judgement, so they agree. A refusal before the bindings are final
names only the requirements that only an answer can meet.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from dfo_apis.search.families.shape import ShapeDraft
from dfo_apis.search.families.values.measure_election import applies_value
from dfo_apis.search.families.values.measure_families import shape_datasets
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.models.spec.trace import ResolvedQualifier
from dfo_apis.search.models.terms.grammar import GraphRef
from dfo_apis.search.reading.matches.qualifier_lookup import bindable_codes, normalize
from dfo_apis.search.retrieval.units.conversion import PriceBasis
from dfo_apis.search.retrieval.units.departures import (
    WarningKey,
    measure_not_applied,
    qualifier_property,
    warning_key,
)
from dfo_apis.search.runtime.config import settings
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from dfo_data_tools.indexes.code_index.views.labels import PRICE_BASIS_AXIS, PRICES_BY_QUALIFIER
from search.engine.region.materialise_step import Departed
from search.engine.region.phase_rank_bind import judge_value_requirements
from search.engine.region.qualifier_readings import answer_reads_measure, shape_reads_measure_axis
from search.engine.region.result import RegionResult
from search.engine.region.state import (
    CodeRule,
    MeasureRule,
    Requirement,
    RequirementRule,
    ResolveState,
    ValueRule,
    qualifier_dropped_warning,
    shape_vocabulary,
    with_requirement,
)

if TYPE_CHECKING:
    from search.engine.region.definition_state import _DefinitionState

type Answer = tuple[ShapeDraft, Sequence[SlotBindingDraft]]

# `outside`: no answer judged, or a code on a property the answer's shape lacks.
type Outcome = Literal["met", "unmet", "outside"]


@dataclass(frozen=True)
class Judgement:
    """The judgement of a part's final answers. `outcomes[i][j]` is answer `i` on requirement `j`,
    and `slot_terms[i][j]`, where set, replaces that term for the answer.

    Requirements sharing a phrase are judged together: unmet if any is unmet, met if one is met and
    none unmet.
    """

    requirements: tuple[Requirement, ...]
    outcomes: tuple[tuple[Outcome, ...], ...]
    refused: tuple[ResolvedQualifier, ...] = ()
    slot_terms: tuple[Mapping[int, ResolvedQualifier], ...] = ()

    def _phrase_outcomes(self, answer: int) -> dict[str, Outcome]:
        by_phrase: dict[str, set[Outcome]] = {}
        for requirement, outcome in zip(self.requirements, self.outcomes[answer], strict=True):
            by_phrase.setdefault(requirement.phrase, set()).add(outcome)
        return {
            phrase: "unmet" if "unmet" in held else "met" if "met" in held else "outside"
            for phrase, held in by_phrase.items()
        }

    def met_phrases(self) -> frozenset[str]:
        """Empty when no answer was judged."""
        if not self.outcomes:
            return frozenset()
        return frozenset.intersection(
            *(
                frozenset(
                    phrase
                    for phrase, outcome in self._phrase_outcomes(i).items()
                    if outcome == "met"
                )
                for i in range(len(self.outcomes))
            )
        )

    def terms(self, answer: int) -> tuple[ResolvedQualifier, ...]:
        slot_terms = self.slot_terms[answer] if self.slot_terms else {}
        terms: dict[str, int] = {}
        for j, (requirement, outcome) in enumerate(
            zip(self.requirements, self.outcomes[answer], strict=True)
        ):
            held = terms.get(requirement.phrase)
            if rule_departs_only(requirement.rule):
                continue
            if outcome == "unmet" and (
                held is None
                or _specificity(requirement.rule) > _specificity(self.requirements[held].rule)
            ):
                terms[requirement.phrase] = j
        return tuple(slot_terms.get(j, self.requirements[j].term) for j in terms.values())

    def met_exclusions(self) -> frozenset[str]:
        """The excluded phrases every answer leaves out. A property the answer's shape lacks is
        summed over, so that run is not left out.
        """
        runs: dict[str, dict[str, list[int]]] = {}
        named: dict[str, list[int]] = {}
        for j, requirement in enumerate(self.requirements):
            if requirement.origin != "exclusion":
                continue
            phrase = requirement.term.text
            if (run := excluded_run(requirement.rule)) is None:
                named.setdefault(phrase, []).append(j)
            else:
                runs.setdefault(phrase, {}).setdefault(run, []).append(j)

        def leaves_out(outcomes: tuple[Outcome, ...], phrase: str) -> bool:
            if (bound := named.get(phrase)) and all(outcomes[j] == "met" for j in bound):
                return True
            by_run = runs.get(phrase, {})
            return bool(by_run) and all(
                all(outcomes[j] == "met" for j in held) for held in by_run.values()
            )

        return frozenset(
            phrase
            for phrase in runs.keys() | named.keys()
            if self.outcomes and all(leaves_out(outcomes, phrase) for outcomes in self.outcomes)
        )

    def departures(self) -> tuple[Departed, ...]:
        """The departures that disclose, once each, every phrase some answer does not meet and the
        refusal does not name.

        A phrase every departure of which also discloses a met or refused phrase departs nothing.
        The choice does not depend on the ledger's order. With no answer, every requirement departs
        except those only an answer can meet.
        """
        settled = {normalize(term.text) for term in self.refused} | self.met_phrases()
        needing = {
            requirement.phrase
            for requirement in self.requirements
            if (requirement.departure or requirement.alone or requirement.generic) is not None
            and requirement.phrase not in settled
            and (
                self.outcomes
                or not requirement.refuses
                or not _met_only_by_an_answer(requirement.rule)
            )
        }
        # Rank: unmet by some answer first, then most specific, then `departure` over `alone`.
        carriers: dict[WarningKey, list[tuple[tuple[bool, int, bool], int, Departed]]] = {}
        for j, requirement in enumerate(self.requirements):
            unmet = any(outcomes[j] == "unmet" for outcomes in self.outcomes)
            for departure, own in ((requirement.departure, True), (requirement.alone, False)):
                if departure is not None:
                    rank = (unmet, _specificity(requirement.rule), own)
                    carriers.setdefault(warning_key(departure[0]), []).append((rank, j, departure))
        covers = {
            key: frozenset(self.requirements[j].phrase for _rank, j, _departure in held)
            for key, held in carriers.items()
        }
        # Carriers of one rank include the same departure.
        lead = {key: max(held, key=lambda carrier: carrier[0]) for key, held in carriers.items()}
        chosen = {
            key: (min(j for _rank, j, _departure in carriers[key]), lead[key][2])
            for group in _disclosure_groups(covers)
            for key in _disclosing(group, covers, needing, rank=lambda key: lead[key][0])
        }
        undisclosed = needing.difference(*(covers[key] for key in chosen))
        for j, requirement in enumerate(self.requirements):
            if requirement.generic is not None and requirement.phrase in undisclosed:
                chosen.setdefault(warning_key(requirement.generic[0]), (j, requirement.generic))
        return tuple(departure for _j, departure in sorted(chosen.values(), key=lambda c: c[0]))


def _disclosure_groups(covers: Mapping[WarningKey, frozenset[str]]) -> list[set[WarningKey]]:
    groups: list[tuple[set[WarningKey], set[str]]] = []
    for key, phrases in covers.items():
        joined = [group for group in groups if not group[1].isdisjoint(phrases)]
        groups = [group for group in groups if group[1].isdisjoint(phrases)]
        groups.append(
            (
                {key}.union(*(keys for keys, _held in joined)),
                set(phrases).union(*(held for _keys, held in joined)),
            )
        )
    return [keys for keys, _phrases in groups]


def _disclosing(
    group: set[WarningKey],
    covers: Mapping[WarningKey, frozenset[str]],
    needing: set[str],
    *,
    rank: Callable[[WarningKey], tuple[bool, int, bool]],
) -> tuple[WarningKey, ...]:
    """The keys that disclose the group's needed phrases: one joined key where it discloses exactly
    those, else the best ranked key per phrase.
    """
    eligible = sorted(key for key in group if covers[key] <= needing)
    wanted = frozenset().union(*(covers[key] for key in group)) & needing
    if whole := [key for key in eligible if covers[key] == wanted]:
        return (max(whole, key=rank),)
    return tuple(
        max(alone, key=rank)
        for phrase in sorted(wanted)
        if (alone := [key for key in eligible if covers[key] == {phrase}])
    )


def excluded_run(rule: RequirementRule) -> str | None:
    if isinstance(rule, MeasureRule):
        return rule.code.excluded
    return rule.excluded if isinstance(rule, CodeRule) else None


def rule_departs_only(rule: RequirementRule) -> bool:
    """An excluded term left unmet still answers, so no trace term or refusal names it."""
    return excluded_run(rule) is not None


def _met_only_by_an_answer(rule: RequirementRule) -> bool:
    return rule == "unbound" or isinstance(rule, ValueRule)


def _specificity(rule: RequirementRule) -> int:
    if isinstance(rule, CodeRule | MeasureRule):
        return 3
    if rule == "unbound":
        return 2
    return 1 if isinstance(rule, ValueRule) else 0


def judge(
    requirements: Sequence[Requirement],
    answers: Iterable[Answer],
    *,
    state: ResolveState | None = None,
    served: Sequence[PriceBasis | None] = (),
    uncovered: Sequence[tuple[ResolvedQualifier, ...] | None] = (),
) -> Judgement:
    """Judge each of `answers` on its shape and bindings against every requirement.

    `served[i]` is the price basis of answer `i`'s unit request. `uncovered[i]` records the words it
    leaves unread, None for the elected answer's. A shape that states no value on a measure axis
    sums over it, so it leaves nothing out. A drafted set's value, a value only the bind model read
    and any requirement that does not refuse are disclosed and never refused.
    """
    requirements = tuple(requirements)
    answers = tuple(answers)
    served = tuple(served) or (None,) * len(answers)
    uncovered = tuple(uncovered) or (None,) * len(answers)
    elected_uncovered = coverage_records(state, None) if state is not None else None
    values = [r for r in requirements if isinstance(r.rule, ValueRule)]
    outcomes: list[tuple[Outcome, ...]] = []
    slot_terms: list[dict[int, ResolvedQualifier]] = []
    for (shape, bindings), prices, own in zip(answers, served, uncovered, strict=True):
        records = elected_uncovered if own is None else own
        by_phrase = None if records is None else {normalize(r.text): r for r in records}
        held = shape_vocabulary(shape)
        bound: dict[str, set[str]] = {}
        for binding in bindings:
            if binding.property_dcid is not None:
                bound.setdefault(binding.property_dcid, set()).update(binding.value_dcids)
        unmet_values = {id(r) for r in judge_value_requirements(values, shape, bindings, state)}
        narrowed_out = {
            (binding.property_dcid, value) for binding in bindings for value in binding.narrowed_out
        }
        unmet_sets = [
            r.rule.values
            for r in values
            if r.origin == "stray"
            and r.refuses
            and id(r) in unmet_values
            and isinstance(r.rule, ValueRule)
        ]
        answer: list[Outcome] = []
        named: dict[int, ResolvedQualifier] = {}
        for j, requirement in enumerate(requirements):
            rule = requirement.rule
            if isinstance(rule, CodeRule):
                met_by_unit = (
                    prices is not None
                    and not rule_departs_only(rule)
                    and _serves_price_basis(rule, prices)
                )
                answer.append("met" if met_by_unit else _code_outcome(rule, held, bound))
            elif isinstance(rule, MeasureRule):
                reads = answer_reads_measure(shape, rule.match, bindings) or (
                    prices is not None and _serves_price_basis(rule.code, prices)
                )
                if rule.code.excluded is not None:
                    # A shape with no value on the axis sums over it, unless a unit request states
                    # its prices.
                    priced = prices is not None and rule.code.property_dcid == PRICE_BASIS_AXIS
                    if reads:
                        answer.append("unmet")
                    elif priced or shape_reads_measure_axis(shape, rule.match.code_system):
                        answer.append("met")
                    else:
                        answer.append("outside")
                else:
                    answer.append("met" if reads else _code_outcome(rule.code, held, bound))
            elif isinstance(rule, ValueRule) and requirement.origin == "set_value":
                # Met when applied, or when the whole set is unmet, which the refusal names.
                # Otherwise disclosed only.
                set_unmet = any(rule.values <= drafted for drafted in unmet_sets)
                applies = id(requirement) not in unmet_values
                answer.append("met" if applies or set_unmet else "outside")
            elif isinstance(rule, ValueRule) and rule.values <= narrowed_out:
                answer.append("outside")
            elif isinstance(rule, ValueRule):
                if id(requirement) in unmet_values:
                    answer.append("unmet")
                    if (term := _value_term(requirement.term, rule, shape, held)) is not None:
                        named[j] = term
                else:
                    answer.append("met")
            elif rule == "unbound":
                outcome, record = _unbound_outcome(requirement, by_phrase)
                answer.append(outcome)
                if record is not None:
                    named[j] = record
            else:
                answer.append("outside")
            if not requirement.refuses and answer[-1] == "unmet":
                answer[-1] = "outside"
                named.pop(j, None)
        unread = _unread_exclusions(requirements, shape_datasets(shape))
        outcomes.append(
            tuple(
                "outside"
                if (requirement.phrase, excluded_run(requirement.rule)) in unread
                else outcome
                for requirement, outcome in zip(requirements, answer, strict=True)
            )
        )
        slot_terms.append(named)
    return Judgement(
        requirements=requirements, outcomes=tuple(outcomes), slot_terms=tuple(slot_terms)
    )


def _unbound_outcome(
    requirement: Requirement, records: Mapping[str, ResolvedQualifier] | None
) -> tuple[Outcome, ResolvedQualifier | None]:
    """A coverage record (evidence `uncovered`) is met unless the coverage rule records its phrase
    on this answer's read, so each answer names the codes of its vocabulary.
    """
    if requirement.term.evidence != "uncovered" or records is None:
        return "unmet", None
    record = records.get(requirement.phrase)
    return ("met", None) if record is None else ("unmet", record)


def _value_term(
    term: ResolvedQualifier, rule: ValueRule, shape: ShapeDraft, held: frozenset[str]
) -> ResolvedQualifier | None:
    """The term naming a value left unmet on a shape that has a slot for it, else None and the
    original term stands.
    """
    slots = sorted({prop for prop, _value in rule.values} & held)
    if not slots:
        return None
    labels = shape.value_labels or {}
    return term.model_copy(
        update={
            "named": [
                GraphRef(ref=value, label=labels.get(value, value))
                for prop, value in sorted(rule.values)
                if prop == slots[0]
            ],
            "slot": slots[0],
            "disposition": "unbound",
        }
    )


def _serves_price_basis(rule: CodeRule, prices: PriceBasis) -> bool:
    """Constant prices meet `RealValue` and `InflationAdjusted`, current prices meet `Nominal`, and
    no unit request meets `PurchasingPowerParity`.
    """
    if rule.property_dcid != PRICE_BASIS_AXIS:
        return False
    index = get_measure_index()
    return any(
        PRICES_BY_QUALIFIER.get(value) == prices
        for code in rule.codes
        for value in index.reading_set(code)
    )


def _unread_exclusions(
    requirements: Sequence[Requirement], datasets: Collection[str]
) -> frozenset[tuple[str, str]]:
    """Excluded runs naming only codes a shape from `datasets` cannot bind, which leave its answer
    outside the requirement: "excluding police" names a code only IATI rows have.
    """
    index = get_index()
    bindable = bindable_codes(index, datasets=datasets)
    reads: dict[tuple[str, str], bool] = {}
    for requirement in requirements:
        rule = requirement.rule
        if requirement.origin != "exclusion" or (run := excluded_run(rule)) is None:
            continue
        read = (
            any(code in bindable for code in rule.codes)
            if isinstance(rule, CodeRule) and rule.property_dcid in index.declarations
            else True
        )
        key = (requirement.phrase, run)
        reads[key] = reads.get(key, False) or read
    return frozenset(key for key, read in reads.items() if not read)


def _code_outcome(rule: CodeRule, held: frozenset[str], bound: Mapping[str, set[str]]) -> Outcome:
    if rule.property_dcid not in held:
        return "outside"
    values = bound.get(rule.property_dcid, set())
    if rule.excluded is not None:
        holds = any(
            applies_value(code, value) or applies_value(value, code)
            for code in rule.codes
            for value in values
        )
        return "met" if values and not holds else "unmet"
    applied = any(applies_value(code, value) for code in rule.codes for value in values)
    return "met" if applied else "unmet"


def _in_reading_order(
    reading: Sequence[ResolvedQualifier], unmet: Sequence[ResolvedQualifier]
) -> list[ResolvedQualifier]:
    pending = {normalize(term.text): term for term in unmet}
    terms: list[ResolvedQualifier] = []
    for record in reading:
        if record.disposition == "bound":
            terms.append(record)
        elif (term := pending.pop(normalize(record.text), None)) is not None:
            terms.append(term)
    return [*terms, *pending.values()]


def _reading(state: ResolveState, bindings: Sequence[SlotBindingDraft]) -> list[ResolvedQualifier]:
    """Only when `bindings` are the elected ones, since an alternate binds from its representative."""
    return state.query_qualifiers if bindings is state.bindings else []


def answer_terms(
    state: ResolveState,
    shape: ShapeDraft,
    bindings: Sequence[SlotBindingDraft],
    *,
    served: PriceBasis | None = None,
    uncovered: tuple[ResolvedQualifier, ...] | None = None,
) -> list[ResolvedQualifier]:
    unmet = judge(
        state.requirements,
        [(shape, bindings)],
        state=state,
        served=(served,),
        uncovered=(uncovered,),
    ).terms(0)
    return _in_reading_order(_reading(state, bindings), unmet)


def refusal_terms(
    state: ResolveState,
    shape: ShapeDraft,
    bindings: Sequence[SlotBindingDraft],
    *,
    served: PriceBasis | None = None,
) -> tuple[ResolvedQualifier, ...]:
    return _unbound(answer_terms(state, shape, bindings, served=served))


def _unbound(terms: Iterable[ResolvedQualifier]) -> tuple[ResolvedQualifier, ...]:
    return tuple(q for q in terms if q.disposition != "bound")


def settle_answer(
    state: ResolveState,
    shape: ShapeDraft,
    bindings: Sequence[SlotBindingDraft],
    *,
    served: PriceBasis | None = None,
    uncovered: tuple[ResolvedQualifier, ...] | None = None,
) -> tuple[ResolvedQualifier, ...]:
    """Judge the one final answer, keep the judgement, and return the terms its refusal names. A
    refused term does not also depart.
    """
    judgement = judge(
        state.requirements,
        [(shape, bindings)],
        state=state,
        served=(served,),
        uncovered=(uncovered,),
    )
    refused = _unbound(_in_reading_order(_reading(state, bindings), judgement.terms(0)))
    state.judgement = dataclasses.replace(judgement, refused=refused)
    return refused


def settle_flagged(
    state: ResolveState,
    shape: ShapeDraft,
    bindings: Sequence[SlotBindingDraft],
    *,
    uncovered: tuple[ResolvedQualifier, ...] | None = None,
) -> list[ResolvedQualifier]:
    """Judge the match a refusal other than `qualifier_not_bound` includes. That refusal names no
    term, so each unmet requirement departs.
    """
    judgement = judge(state.requirements, [(shape, bindings)], state=state, uncovered=(uncovered,))
    state.judgement = judgement
    return _in_reading_order(_reading(state, bindings), judgement.terms(0))


def settle_unanswered(state: ResolveState) -> tuple[ResolvedQualifier, ...]:
    """Settle a `qualifier_not_bound` refusal made before any answer is judged: it names what only
    an answer could meet, and the rest departs.
    """
    named: dict[str, Requirement] = {}
    for requirement in state.requirements:
        # A value of a drafted set is named by the set's requirement.
        if (
            requirement.origin == "set_value"
            or not requirement.refuses
            or not _met_only_by_an_answer(requirement.rule)
        ):
            continue
        held = named.get(requirement.phrase)
        if held is None or _specificity(requirement.rule) > _specificity(held.rule):
            named[requirement.phrase] = requirement
    refused = tuple(requirement.term for requirement in named.values())
    state.judgement = Judgement(
        requirements=tuple(state.requirements), outcomes=(), refused=refused
    )
    return refused


def settle_candidate_set(
    state: ResolveState,
    answers: Sequence[Answer],
    *,
    served: Sequence[PriceBasis | None] = (),
    uncovered: Sequence[tuple[ResolvedQualifier, ...] | None] = (),
) -> None:
    """A candidate set refuses nothing, since the client chooses among the answers. A requirement
    departs unless every answer meets it.
    """
    state.judgement = judge(
        state.requirements, answers, state=state, served=served, uncovered=uncovered
    )


def settle_posted(state: _DefinitionState) -> tuple[ResolvedQualifier, ...]:
    """Posted values are what the caller stated, so each is required, even one filtered from a
    posted set.
    """
    judgement = judge(state.requirements, [(state.shape_draft, state.bindings)])
    refused = judgement.terms(0)
    state.judgement = dataclasses.replace(judgement, refused=refused)
    return refused


def posted_refusal_terms(state: _DefinitionState) -> tuple[ResolvedQualifier, ...]:
    """`settle_posted`'s terms, without keeping the judgement."""
    return judge(state.requirements, [(state.shape_draft, state.bindings)]).terms(0)


def with_requirement_departures(
    result: RegionResult,
    requirements: Sequence[Requirement],
    judgement: Judgement | None,
) -> RegionResult:
    """The one place a requirement departs. A part never judged departs what its bindings leave
    unapplied.
    """
    departed = (judgement or judge(requirements, ())).departures()
    if not departed:
        return result
    warnings = list(result.warnings)
    facts = dict(result.departure_facts)
    for warning, fact in departed:
        if warning not in warnings:
            warnings.append(warning)
        facts.setdefault(warning_key(warning), fact)
    return dataclasses.replace(result, warnings=tuple(warnings), departure_facts=facts)


def record_reading(state: ResolveState, records: Sequence[ResolvedQualifier]) -> None:
    """Replaces the previous reading's unbound requirements."""
    state.query_qualifiers = list(records)
    state.requirements = _record_unbound(
        tuple(r for r in state.requirements if r.rule != "unbound"), state.query_qualifiers
    )


def coverage_records(
    state: ResolveState, own: tuple[ResolvedQualifier, ...] | None
) -> tuple[ResolvedQualifier, ...]:
    if own is not None:
        return own
    return tuple(q for q in state.query_qualifiers if q.evidence == "uncovered")


def record_coverage(state: ResolveState, records: Sequence[ResolvedQualifier]) -> None:
    """A record whose phrase already has a requirement is skipped, as that one judges the words."""
    held = {r.phrase for r in state.requirements}
    state.requirements = _record_unbound(
        state.requirements, [record for record in records if normalize(record.text) not in held]
    )


def record_headline(
    state: ResolveState, unread: tuple[ResolvedQualifier, ...], *, elected: bool
) -> tuple[ResolvedQualifier, ...]:
    """Returns the words the answer is refused on. In log mode (`SearchSettings.qualifier_coverage`)
    none refuses.
    """
    if settings().qualifier_coverage != "refuse":
        if elected:
            state.would_refuse = (*state.would_refuse, *unread)
        return ()
    record_coverage(state, unread)
    return unread


def _record_unbound(
    requirements: tuple[Requirement, ...], records: Iterable[ResolvedQualifier]
) -> tuple[Requirement, ...]:
    """A record whose phrase a code or value requirement names adds nothing."""
    judged = {
        r.phrase for r in requirements if isinstance(r.rule, CodeRule | MeasureRule | ValueRule)
    }
    for record in records:
        if record.disposition == "bound" or normalize(record.text) in judged:
            continue
        requirements = with_requirement(
            requirements,
            Requirement(
                term=record,
                origin="bind",
                rule="unbound",
                departure=(
                    qualifier_dropped_warning(record.text),
                    measure_not_applied(
                        asked=record.text, property_dcid=qualifier_property(record.named)
                    ),
                ),
            ),
        )
    return requirements


def _strays(requirements: Iterable[Requirement]) -> list[Requirement]:
    return [
        r
        for r in requirements
        if r.origin == "stray" and r.refuses and isinstance(r.rule, ValueRule)
    ]


def stray_values(requirements: Iterable[Requirement]) -> frozenset[tuple[str, str]]:
    return frozenset(
        pair
        for r in _strays(requirements)
        if isinstance(r.rule, ValueRule)
        for pair in r.rule.values
    )


def meets_stray_values(
    requirements: Iterable[Requirement], shape: ShapeDraft, bindings: Sequence[SlotBindingDraft]
) -> bool:
    """Whether the answer meets every value drafted on a slot the elected reading lacks. The request
    names each, so every answer needs it, by the membership rule the alternate guard uses.
    """
    return not judge_value_requirements(_strays(requirements), shape, bindings)


def met_measure_phrases(judgement: Judgement | None) -> frozenset[str]:
    """Measure values every judged answer includes, which binding repair can bind after election, so
    no raw-text warning names them.
    """
    if judgement is None:
        return frozenset()
    measures = {r.phrase for r in judgement.requirements if isinstance(r.rule, MeasureRule)}
    return judgement.met_phrases() & measures


def unbinding_phrases(requirements: Iterable[Requirement]) -> frozenset[str]:
    return frozenset(
        normalize(r.departure[1].asked)
        for r in requirements
        if r.origin == "unbinding" and r.departure is not None and r.departure[1].asked
    )
