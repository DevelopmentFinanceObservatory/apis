"""The request's requirements, judged against the part's final answers.

Each term the request names is recorded once in the part's ledger
(`state.ResolveState.requirements`): a code term the bindings leave unapplied, a measure
value the elected shape does not include, a value the request names by its graph label, a query record of the elected reading no binding covers,
a value the bind drafted on a slot the elected reading lacks, a value unbinding drops and a
value a resubmit posts (`state.Requirement`). Nothing departs when a requirement is
recorded. Once the final answer is known, `judge` judges each final answer, the one answer,
a refusal's flagged or alternate match, the answer a refusal that judged none is about
(`phase_shared.settle_unjudged_refusal`) or every survivor of a candidate set, on its shape and
bindings, and every disclosure derives from that one judgement: each answer's trace terms
(`answer_terms`), a refusal's terms, which equal its flagged match's trace
(`settle_answer`, `settle_flagged`), and the departures the part emits at its pipeline's
exit (`with_requirement_departures`). A refusal before the bindings are final names the
requirements only an answer can meet (`settle_unanswered`), and the rest depart.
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

# A final answer: its shape and the bindings it is read under.
type Answer = tuple[ShapeDraft, Sequence[SlotBindingDraft]]

# How one answer stands on a requirement. A requirement no answer is judged on, and a code
# on a property the answer's shape lacks, are outside it.
type Outcome = Literal["met", "unmet", "outside"]


@dataclass(frozen=True)
class Judgement:
    """The judgement of a part's final answers on its `requirements` (`judge`).
    `outcomes[i][j]` is how answer `i` stands on requirement `j`. `slot_terms[i][j]`, where
    set, is the term answer `i` uses for requirement `j` instead of its original term (`_value_term`).
    `refused` are the terms a `qualifier_not_bound` refusal names, empty when the part does
    not refuse.

    Requirements sharing a phrase are judged together: an answer leaves the phrase unmet
    when it leaves one of them unmet, meets it when it meets one and leaves none unmet, and
    is outside it otherwise. The phrase is named by its most specific requirement
    (`_specificity`), whatever order the ledger recorded them in, and departs as
    `departures` decides."""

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
        """The phrases every judged answer meets, empty when no answer was judged."""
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
        """The phrases answer `answer` leaves unmet, in ledger order, each named by the term
        of its most specific requirement the answer leaves unmet."""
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
        """The phrases marked for exclusion that every answer leaves out, as the
        request wrote them. An answer leaves a phrase out when it binds the value binding
        repair bound for it (`state.named_exclusion_requirement`), or when it leaves out
        every run of its words that names codes (`excluded_run`): it meets the run's rule on
        every property the run names. A property the answer's shape lacks is summed over, so
        a run naming one is not left out, and neither is a run of two systems the answer
        meets on one. Empty when no answer was judged."""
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
        """The departures that disclose each phrase some answer does not meet and the
        refusal does not name, each such phrase once.

        A requirement's departure or the one disclosing it `alone` discloses every
        phrase whose requirement includes its warning (the values of one property unbinding
        drops together share one), so phrases sharing a departure are decided together
        (`_disclosing`): of the departures that disclose only phrases needing it, a group
        takes one joined departure when it discloses exactly the phrases needing it, else
        each such phrase's departure disclosing it alone. Of two departures disclosing the
        same phrases, the one whose requirement some answer leaves unmet wins, then the
        most specific (`_specificity`), then the requirement's `departure` over its `alone`. A phrase
        every departure of which also discloses a met or refused phrase departs nothing.
        A `generic` departure names no phrase, so it discloses the phrases of its
        requirements that need it and no other departure discloses, whatever the others.
        The choice does not depend on the ledger's order. The departures follow it.

        With no answer, what the bindings leave unapplied departs: every requirement but a
        query record of the elected reading and a value that refuses, which are unmet only
        against an answer."""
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
        # Each departure a requirement includes, the one for the requirement (`departure`) and the one it
        # discloses alone (`alone`), with the departure's rank on that requirement: unmet
        # by some answer first, then the most specific, then its departure.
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
        # A departure stands for the best ranked of its carriers, which within one rank
        # include the same departure.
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
    """The departure keys of `covers`, grouped where they disclose a phrase in common,
    directly or through other keys."""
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
    """The keys of `group` that disclose its phrases in `needing`, each once, from the keys
    disclosing only phrases in `needing`: the best ranked key disclosing exactly the needed
    phrases, or the best ranked key for each phrase when no such key exists. If joined
    keys overlap on a shared value label, use one key per phrase."""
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
    """The run of words naming excluded codes that `rule` judges
    (`CodeRule.excluded`, a `MeasureRule`'s on its code), `None` for any other rule."""
    if isinstance(rule, MeasureRule):
        return rule.code.excluded
    return rule.excluded if isinstance(rule, CodeRule) else None


def rule_departs_only(rule: RequirementRule) -> bool:
    """Whether a requirement of `rule` is something the request specifies to leave out
    (`excluded_run`). An answer that leaves it unmet still answers, so no trace term and no
    refusal names it."""
    return excluded_run(rule) is not None


def _met_only_by_an_answer(rule: RequirementRule) -> bool:
    """Whether a requirement of `rule` can be met only by an answer that applies it: a
    query record of the elected reading and a value the request names. With no answer
    judged, nothing met them, so a refusal names them (`settle_unanswered`), and every
    other requirement departs (`Judgement.departures`)."""
    return rule == "unbound" or isinstance(rule, ValueRule)


def _specificity(rule: RequirementRule) -> int:
    """How specifically a requirement of `rule` names its phrase: a code or measure value on
    a slot, then a query record of the elected reading, then a value named by its graph
    label, then a term no answer is judged on."""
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
    `served[i]` is the price basis of the unit request answer `i` is served under, None
    when it is served under none. An empty `served` serves every answer under none.
    `uncovered[i]` has the records of the words answer `i` leaves unread, its coverage
    records read on the members its read served (`phase_election.judge_answer_coverage`),
    None for the elected answer's, which are those of `state`'s query records. An empty
    `uncovered` reads every answer on the elected answer's.

    A `CodeRule` is met when the answer's bindings bind one of its codes or a descendant on
    its property, unmet when the answer's shape has the property and binds none of them,
    and outside an answer whose shape lacks it. An `excluded` `CodeRule` reads the other way
    (`CodeRule`), and an answer that leaves it unmet names no term for it
    (`rule_departs_only`). A `MeasureRule` is met when the answer's
    shape or a value its bindings bind includes the measure value (`answer_reads_measure`),
    else judged as its `CodeRule`. An `excluded` one is unmet when the answer includes it or
    is served under a unit request whose price basis reads as it, met when the answer states
    another value on the axis or is served under a unit request at other prices, and outside
    an answer that states no value on the axis and is served under none, which sums over it
    (`shape_reads_measure_axis`). A price-basis `CodeRule`, alone or a `MeasureRule`'s, is
    also met by an answer served under a unit request whose price basis reads as one of its
    codes (`_serves_price_basis`). A `ValueRule` is met or unmet as
    `phase_rank_bind.judge_value_requirements` decides, and an answer leaving it unmet
    names it by its slot when its shape has one (`_value_term`). A value of a drafted set
    (origin ``set_value``) is met when the answer's bindings or some selected member include
    it, or the answer leaves its set unmet, and is outside an answer that meets the set by
    membership without it, so it departs and refuses nothing. A `ValueRule` naming only values the
    answer's bindings removed from a set the bind drafted (`SlotBindingDraft.narrowed_out`) is
    outside the answer. Each value's requirement (`phase_election.require_narrowed_out`)
    departs it and refuses nothing, so "male" in "male and female literacy rate" does not
    refuse a reading whose family contains only Female. A query record of the elected
    reading no binding covers ("unbound") is unmet on every answer, but for a coverage
    record, which an answer names by its record of the phrase (`_unbound_outcome`), and
    a term no answer is judged on (`None`) is outside
    every answer. A requirement that does not refuse (`Requirement.refuses`) is outside an
    answer that leaves it unmet, so it departs and refuses nothing. An answer is outside
    each requirement of an excluded run that names only codes its
    shape cannot bind (`_unread_exclusions`)."""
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
        # The drafted sets this answer leaves unmet, whose values it discloses nothing for.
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
                    # A shape that states no value on the axis sums over it, so it leaves
                    # nothing out, unless a unit request states its prices.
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
                # A value of a drafted set: met when the answer applies it or leaves the
                # whole set unmet, which the refusal names; else disclosed, never refused.
                set_unmet = any(rule.values <= drafted for drafted in unmet_sets)
                applies = id(requirement) not in unmet_values
                answer.append("met" if applies or set_unmet else "outside")
            elif isinstance(rule, ValueRule) and rule.values <= narrowed_out:
                # Disclose values narrowed out of a drafted set as separate departures.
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
                # A value only the bind model read is disclosed and refuses nothing.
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
    """How an answer stands on a query record of the elected reading no binding covers,
    and the answer's record it names the phrase by, if any: unmet, but for a coverage
    record (evidence ``"uncovered"``), which an answer meets unless the coverage rule
    records its phrase on the answer's read, `records` by phrase, and names by that
    record, so each answer names the codes of its vocabulary. With no read judged
    (`records` None) it is unmet and named by the ledger's term."""
    if requirement.term.evidence != "uncovered" or records is None:
        return "unmet", None
    record = records.get(requirement.phrase)
    return ("met", None) if record is None else ("unmet", record)


def _value_term(
    term: ResolvedQualifier, rule: ValueRule, shape: ShapeDraft, held: frozenset[str]
) -> ResolvedQualifier | None:
    """The term an answer of `shape` that leaves the value requirement named `term` unmet
    names it by when the shape has a slot on a property of `rule`'s values: the words
    unbound on that slot, naming its values by their graph labels, as an unbound code is
    named. The age group slot of the infant mortality rate names Infant, so "infant" is a
    category it leaves unbound. `None` when the shape has no such slot, where `term`, which
    names no code at all (``no_vocabulary``), stands."""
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
    """Whether an answer served under a unit request at `prices` meets the price-basis
    `rule`: the reading of one of its codes has the measure value that states those
    prices (`PRICES_BY_QUALIFIER`). Constant prices meet `RealValue` and `InflationAdjusted`,
    current prices meet `Nominal`, and no unit request meets `PurchasingPowerParity`."""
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
    """Each excluded phrase, with each run of it, that names on code
    systems only codes a shape built from the rows of `datasets` cannot bind
    (`qualifier_lookup.bindable_codes`), codes that occur only in other datasets' rows. Such a
    shape reads no code in the run's words, so its answer is outside the run's
    requirements, as every answer is outside a phrase a word of which names no code
    (`state.exclusion_requirements`). "excluding police" names `CRSPurposeCode15132`, which
    only IATI rows contain, so a CRS answer neither meets nor leaves it unmet. The phrase's
    other runs are judged as they stand. In "excluding education and police" a CRS answer
    binding education (`CRSPurposeCode110`) leaves "education" unmet."""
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
    """The elected reading's bound records and the terms `unmet`, each unmet phrase in the
    place of the reading's record of it, the rest after them in order."""
    pending = {normalize(term.text): term for term in unmet}
    terms: list[ResolvedQualifier] = []
    for record in reading:
        if record.disposition == "bound":
            terms.append(record)
        elif (term := pending.pop(normalize(record.text), None)) is not None:
            terms.append(term)
    return [*terms, *pending.values()]


def _reading(state: ResolveState, bindings: Sequence[SlotBindingDraft]) -> list[ResolvedQualifier]:
    """The elected reading's query records when `bindings` are `state.bindings`,
    since an alternate or a measure sibling binds its values from its representative."""
    return state.query_qualifiers if bindings is state.bindings else []


def answer_terms(
    state: ResolveState,
    shape: ShapeDraft,
    bindings: Sequence[SlotBindingDraft],
    *,
    served: PriceBasis | None = None,
    uncovered: tuple[ResolvedQualifier, ...] | None = None,
) -> list[ResolvedQualifier]:
    """The query terms the trace of an answer of `shape` read under `bindings`, served
    under a unit request at `served` prices (None for none) and whose coverage records contain
    `uncovered` (None for the elected answer's, `judge`) records: the elected reading's
    bound records when `bindings` are the elected ones, and the term of each requirement
    the answer leaves unmet (`judge`)."""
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
    """The terms a `qualifier_not_bound` refusal on an answer of `shape` read under
    `bindings` and served under a unit request at `served` prices names: every term of its
    trace (`answer_terms`) that is not bound."""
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
    """Judge the part's one final answer, of `shape` read under `bindings`, served under
    a unit request at `served` prices (None for none, as a refusal serving no Spec) and
    whose coverage records have `uncovered` (None for the elected answer's, `judge`), and
    keep the judgement for the part's departures (`ResolveState.judgement`). Return the
    terms its refusal names (`refusal_terms`), empty when the answer meets every requirement
    it can be judged on. A refused term departs nothing beside the refusal."""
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
    """Judge the flagged or alternate match a refusal other than `qualifier_not_bound`
    includes, of `shape` read under `bindings` and whose coverage records have `uncovered`
    (None for the elected answer's, `judge`), and keep the judgement for the part's
    departures. The refusal names no term, so each requirement the match leaves unmet
    departs. Return the terms its trace records (`answer_terms`)."""
    judgement = judge(state.requirements, [(shape, bindings)], state=state, uncovered=(uncovered,))
    state.judgement = judgement
    return _in_reading_order(_reading(state, bindings), judgement.terms(0))


def settle_unanswered(state: ResolveState) -> tuple[ResolvedQualifier, ...]:
    """Settle a `qualifier_not_bound` refusal that returns before any answer is judged, and
    keep its judgement for the part's departures. Return the terms it names beside its
    records: each phrase of a requirement that refuses and only an answer can meet
    (`_met_only_by_an_answer`), named by its most specific such requirement, in ledger
    order. No answer met them, so the refusal names them, and every other requirement
    departs."""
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
    """Judge a candidate set, each surviving answer on its shape and bindings, served
    under a unit request at its `served` prices and on its coverage records, `uncovered`
    (`judge`), and keep the judgement for the part's departures. The client chooses among
    the answers and can weigh an omission, so the set refuses nothing, and a requirement
    departs unless every answer meets it."""
    state.judgement = judge(
        state.requirements, answers, state=state, served=served, uncovered=uncovered
    )


def settle_posted(state: _DefinitionState) -> tuple[ResolvedQualifier, ...]:
    """Judge a resubmit's answer on the values it posts and cannot apply
    (`unrealisable.drop_posted_values`), and keep the judgement for its departures. A posted
    identity's values are what the caller stated, so each is required: a posted set whose
    other values the answer applies still refuses on the one it filtered out. Return the
    terms its refusal names."""
    judgement = judge(state.requirements, [(state.shape_draft, state.bindings)])
    refused = judgement.terms(0)
    state.judgement = dataclasses.replace(judgement, refused=refused)
    return refused


def posted_refusal_terms(state: _DefinitionState) -> tuple[ResolvedQualifier, ...]:
    """The terms a resubmit's refusal would name on its answer (`settle_posted`), without
    keeping the judgement."""
    return judge(state.requirements, [(state.shape_draft, state.bindings)]).terms(0)


def with_requirement_departures(
    result: RegionResult,
    requirements: Sequence[Requirement],
    judgement: Judgement | None,
) -> RegionResult:
    """`result` with the departure of each requirement its final answers leave unmet
    (`Judgement.departures`), the one place a requirement departs. A part whose final
    answer was never judged departs what its bindings leave unapplied. A warning the result
    already names is not repeated, and a fact it already names under that warning stays."""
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
    """Set `records`, the elected shape's query records over the final bindings
    (`phase_rank_bind._resolve_query_qualifiers`), as `state.query_qualifiers`, and record
    each one no binding covers as a requirement (`_record_unbound`), replacing the previous
    reading's."""
    state.query_qualifiers = list(records)
    state.requirements = _record_unbound(
        tuple(r for r in state.requirements if r.rule != "unbound"), state.query_qualifiers
    )


def coverage_records(
    state: ResolveState, own: tuple[ResolvedQualifier, ...] | None
) -> tuple[ResolvedQualifier, ...]:
    """The coverage records of an answer: `own`, a candidate's, else the elected reading's."""
    if own is not None:
        return own
    return tuple(q for q in state.query_qualifiers if q.evidence == "uncovered")


def record_coverage(state: ResolveState, records: Sequence[ResolvedQualifier]) -> None:
    """Record each of `records`, the coverage records of a candidate the part offers
    beside or in place of the elected answer (`phase_election.judge_answer_coverage`), as
    the elected reading's are (`_record_unbound`), unless a requirement already has its
    phrase, where that requirement judges the words on each answer (`judge`)."""
    held = {r.phrase for r in state.requirements}
    state.requirements = _record_unbound(
        state.requirements, [record for record in records if normalize(record.text) not in held]
    )


def record_headline(
    state: ResolveState, unread: tuple[ResolvedQualifier, ...], *, elected: bool
) -> tuple[ResolvedQualifier, ...]:
    """Record the words `unread` of one answer (`headline_word.unread_headline`) and return
    those it is refused on. In refuse mode each is a requirement (`record_coverage`). In log
    mode (`SearchSettings.qualifier_coverage`) none refuses, and the `elected` answer's join
    the terms the pass logs (`ResolveState.would_refuse`)."""
    if settings().qualifier_coverage != "refuse":
        if elected:
            state.would_refuse = (*state.would_refuse, *unread)
        return ()
    record_coverage(state, unread)
    return unread


def _record_unbound(
    requirements: tuple[Requirement, ...], records: Iterable[ResolvedQualifier]
) -> tuple[Requirement, ...]:
    """`requirements` with each of `records` no binding covers recorded as a requirement
    (rule "unbound", `judge`). A record whose phrase a code or value requirement names adds
    nothing: that requirement judges the words on each answer. Each departs
    `measure_not_applied` cleared by the slot of the one property its rows name."""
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
    """The requirements of the values the bind drafted on slots the elected reading lacks
    and a recorded term supports (`phase_rank_bind._stray_requirements`), one per
    property."""
    return [
        r
        for r in requirements
        if r.origin == "stray" and r.refuses and isinstance(r.rule, ValueRule)
    ]


def stray_values(requirements: Iterable[Requirement]) -> frozenset[tuple[str, str]]:
    """The (property, value) pairs the bind drafted on slots the elected reading lacks and a
    recorded term supports (`phase_rank_bind._stray_requirements`), which the request
    names though no binding of the elected reading contains them."""
    return frozenset(
        pair
        for r in _strays(requirements)
        if isinstance(r.rule, ValueRule)
        for pair in r.rule.values
    )


def meets_stray_values(
    requirements: Iterable[Requirement], shape: ShapeDraft, bindings: Sequence[SlotBindingDraft]
) -> bool:
    """Whether an answer of `shape` read under `bindings` meets every value the bind drafted
    on a slot the elected reading lacks (`stray_values`), judged as the ledger judges a
    value (`phase_rank_bind.judge_value_requirements`). The request identifies each such value,
    so it has every answer, the elected reading included. The values drafted on one slot
    are one requirement, met by membership as a set bound on a slot reads: by an answer
    every member of which applies one of them (`measure_election.applies_one_of`), which is the
    alternate guard's rule for a member (`AlternateJudge._stray_refusal`)."""
    return not judge_value_requirements(_strays(requirements), shape, bindings)


def met_measure_phrases(judgement: Judgement | None) -> frozenset[str]:
    """The phrases of the measure values every final answer `judgement` judged includes
    (`MeasureRule`), which binding repair can bind after election. The part admits them, so
    no raw-text warning names a measure value its answer applies. An excluded rule is met
    only by an answer whose shape states a value on the axis other than the one excluded
    (`judge`), so a phrase leaving out a value of an axis the answer sums over stays out."""
    if judgement is None:
        return frozenset()
    measures = {r.phrase for r in judgement.requirements if isinstance(r.rule, MeasureRule)}
    return judgement.met_phrases() & measures


def unbinding_phrases(requirements: Iterable[Requirement]) -> frozenset[str]:
    """The normalised words of each departure unbinding records
    (`unrealisable.unbind_unrealisable`), the phrases the part's answer reads without."""
    return frozenset(
        normalize(r.departure[1].asked)
        for r in requirements
        if r.origin == "unbinding" and r.departure is not None and r.departure[1].asked
    )
