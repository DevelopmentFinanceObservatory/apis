"""Admissibility: which readings of a part code lets the bind model elect, and why each
other one is refused.

Each rule judges one shape under the part's frame and names the refusal a part answers
with when that shape is the best it has. The rules run in a fixed order and a shape stops
at the first that refuses it, so a shape refused on a pinned part passed every other rule:

1. measure class: a shape whose population type names another measure class than the
   question (prevalence, incidence, mortality) measures something else
   (``variable_not_resolved``).
2. roles: a subject-only shape cannot have both flow ends a question names, a
   role-bearing shape that declares no role on an axis the question needs cannot place it,
   a one-way indicator whose declared side is not an axis the question needs reads the other
   end of the flow, and a ratio whose declared base axis is not an axis the question needs
   divides by the other party's total, as DAC2a's ODA per capita of the recipient for
   "ODA per capita from Norway" (``role_incompatible``. `place_roles.lacks_query_axis`). A
   part left with no reading and such a ratio of the measure it names refuses
   ``denominator_not_available`` and says what is held (`phase_rank_bind._held_instead_refusal`).
3. form: every normalisation form the question names must be honoured, a form a wording
   pattern names or, where none does, the one the part's posted quantity states
   (`phase_rank_bind._read_stated_quantity`; `quantity.serves_every_form`;
   ``denominator_not_available``, pinned part `form`);
4. named measure: a name of measure nouns in the question, by a label, an
   `also_called` name or a declared acronym of one (`CodeIndex.variable_aliases`, so "GNI
   per capita" names gross national income) (`phase_rank_bind._named_measure_nouns`),
   refuses a shape whose verdict on it is ``contradicts`` (`rule_four_verdicts`) with
   ``variable_not_resolved``: a noun of the shape's population type
   keys on a constraint property every member includes another value on, one neither an
   ancestor nor a descendant of the noun's in the code index, and every other noun that
   shares the name and the population type is contradicted too. "health expenditure"
   refuses the share of GDP spent on education and on the military. A shape the name
   denotes, or whose denominator contains it as the base, is not contradicted, and "GDP", the
   name of three nouns, refuses no WEO indicator at market exchange rates though one of them
   keys on purchasing power parity. `also_called` names a measure for judgement, here and
   in the closest-match test, and never binds;
5. pinned codes: a code the question names on a property in the shape's slots must be
   one included in the shape's family (``qualifier_not_bound``, pinned part `pinned_code`). A
   part naming a source binds first, and its code check runs once the bindings are final
   (`phase_rank_bind._unavailable_qualifiers`), so the refusal flags the elected identity.

The steps around the rules run in a fixed order too: measure and roles. The quantity read.
the form rule. Named measures. Pinned codes. The refusals written to the part's interpretations.
open-axis preference, family election and collapse; seating; the availability read; bind.
The form rule runs before seating, so a shape it refuses has no seat, and a menu it
empties ends in a refusal because the refusals are already recorded.

Dataset candidacy under the part's source scope runs before these, and the score floor
bounds the menu before them; five-tuple family election, the axes rules and the
measure-family collapse narrow the admissible shapes afterwards
(`phase_rank_bind._phase_prune_and_rank`). The denominator the question names is read by the
quantity read with the form, and materialise checks the elected shape against it
(`quantity.check_denominator`).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace

from dfo_apis.search.families.series.facts import read_constraints
from dfo_apis.search.families.shape import ShapeDraft, is_role_bearing
from dfo_apis.search.families.values.bound_values import (
    shape_population_arcs,
)
from dfo_apis.search.families.values.walked_members import (
    shape_constraint_values,
)
from dfo_apis.search.models.spec.trace import ResolvedQualifier
from dfo_apis.search.models.terms.grammar import GraphRef
from dfo_apis.search.models.terms.vocab import NoDataReason
from dfo_apis.search.reading.interpretation import Interpretation
from dfo_apis.search.reading.matches.measure_verdict import (
    ReadingEvidence,
    Verdict,
    measure_verdicts,
    property_evidence,
    reading_evidence,
)
from dfo_apis.search.reading.matches.qualifier_lookup import NamedMeasure
from dfo_apis.search.reading.matches.qualifier_match import QualifierMatch
from dfo_apis.search.reading.matches.quantity import DenominatorRead, serves_every_form
from dfo_data_tools.indexes.code_index.model.shared import get_measure_index
from search.engine.region.alternate_guard import measure_class, shape_measure_class
from search.engine.region.place_roles import (
    lacks_query_axis,
    refused_ratio_base,
    subject_shapes_refused,
)
from search.engine.region.state import ResolveState, for_shape, shape_vocabulary


def judge_measure_and_roles(
    state: ResolveState, shapes: Sequence[ShapeDraft]
) -> list[Interpretation]:
    """Each of `shapes` judged on its measure class and its roles (rules 1 and 2). A ratio
    refused only for the party whose total it divides by records that party's axis
    (`Interpretation.ratio_base`)."""
    named_class = measure_class(state.variable)
    both_ends = subject_shapes_refused(state)

    def reason(shape: ShapeDraft) -> NoDataReason | None:
        if named_class is not None and shape_measure_class(shape) not in (None, named_class):
            return "variable_not_resolved"
        if (both_ends and not is_role_bearing(shape)) or lacks_query_axis(state, shape):
            return "role_incompatible"
        return None

    def judged(shape: ShapeDraft) -> Interpretation:
        refusal = reason(shape)
        base = refused_ratio_base(state, shape) if refusal == "role_incompatible" else None
        return Interpretation(shape=shape, reason=refusal, ratio_base=base)

    return [judged(shape) for shape in shapes]


def judge_pinned_parts(
    state: ResolveState,
    interpretations: Iterable[Interpretation],
    matches: Mapping[frozenset[str], tuple[QualifierMatch, ...]],
    spans: Sequence[NamedMeasure],
    verdicts: Mapping[str, Sequence[Verdict]] | None = None,
) -> list[Interpretation]:
    """`interpretations` with each admissible one judged on the form the question names, on
    `spans`, the measure nouns named, and the codes it names (rules 3 to 5).
    `matches` has the question's codes read in each shape's vocabulary, and `verdicts`
    rule 4's verdicts on each shape by shape id where the phase already read them
    (`rule_four_verdicts`, computed here for a shape it lacks). A part naming a source is
    judged on the form and the nouns alone. A ratio refused for the party it divides by
    keeps its `Interpretation.ratio_base` only when it passes these rules too."""
    measure_axes = frozenset(axis.axis for axis in get_measure_index().axes)
    names_source = state.scope is not None and state.scope.named

    def on_these_rules(interpretation: Interpretation) -> Interpretation:
        shape = interpretation.shape
        if not interpretation.admissible:
            return interpretation
        if not serves_every_form(state.quantity_requirement, shape, state.denominator_kinds):
            return Interpretation(
                shape=shape, reason="denominator_not_available", pinned_failure="form"
            )
        read = verdicts.get(shape.shape_id) if verdicts is not None else None
        if read is None:
            read = rule_four_verdicts(shape, spans, state.denominator_reads)
        if "contradicts" in read:
            return Interpretation(shape=shape, reason="variable_not_resolved")
        if names_source:
            return interpretation
        unheld = _unheld_pinned_codes(
            shape, for_shape(matches, shape), state.held_codes_of(shape), measure_axes
        )
        if unheld:
            return Interpretation(
                shape=shape,
                reason="qualifier_not_bound",
                pinned_failure="pinned_code",
                pinned_codes=unheld,
            )
        return interpretation

    def judged(interpretation: Interpretation) -> Interpretation:
        if interpretation.ratio_base is None:
            return on_these_rules(interpretation)
        passes = on_these_rules(Interpretation(shape=interpretation.shape)).admissible
        return interpretation if passes else replace(interpretation, ratio_base=None)

    return [judged(interpretation) for interpretation in interpretations]


def own_member_verdicts(
    shapes: Iterable[ShapeDraft],
    spans: Sequence[NamedMeasure],
    denominators: Mapping[str, DenominatorRead],
) -> dict[str, list[Verdict]]:
    """Rule 4's verdicts on each name in `spans` for each of `shapes`, by shape id, judged
    on its members (`ShapeDraft.sv_arc_facts`). The phase reads the family of each
    shape they contradict (`bound_values.read_held_families`) before `rule_four_verdicts`
    judges it again on every member."""
    if not spans:
        return {}
    return {
        shape.shape_id: measure_verdicts(
            spans, draft_evidence(shape, shape.sv_arc_facts or {}, denominators)
        )
        for shape in shapes
    }


def rule_four_verdicts(
    shape: ShapeDraft,
    spans: Sequence[NamedMeasure],
    denominators: Mapping[str, DenominatorRead],
    own: Sequence[Verdict] | None = None,
) -> list[Verdict]:
    """The verdict rule 4 reads on each name in `spans` for `shape`: `own`, its verdicts on
    its members (`own_member_verdicts`, computed here when `None`), or, when they
    contradict a name and the shape stands for an elected family, its verdicts on every member
    of that family (`shape_population_arcs`)."""
    if not spans:
        return []
    if own is None:
        own = own_member_verdicts([shape], spans, denominators)[shape.shape_id]
    if "contradicts" not in own or shape.held_family is None:
        return list(own)
    return measure_verdicts(
        spans, draft_evidence(shape, shape_population_arcs(shape), denominators)
    )


def draft_evidence(
    shape: ShapeDraft, arcs: Mapping[str, dict], denominators: Mapping[str, DenominatorRead]
) -> ReadingEvidence:
    """What `shape` states of its measure before bind (`measure_verdict.reading_evidence`):
    its five-tuple. On each constraint property the values the members whose arcs `arcs`
    declare and whether every one of them declares a value, beside the values its
    members and the family's summary contain (`shape_constraint_values`) as summary values,
    which can reach ``some`` and never decide ``holds`` (`measure_verdict.property_evidence`).
    its label as its noun; and the pairs and name the graph gives the `StatVar` it divides by,
    as `denominators` read them, its pairs `None` where the graph gives none, the evidence
    a Spec records about its denominator (`closest_match.reading_inputs`)."""
    read = denominators.get(shape.meas_denom_dcid) if shape.meas_denom_dcid else None
    return reading_evidence(
        population_type=shape.pop_type_dcid,
        measured_property=shape.meas_prop_dcid,
        stat_type=shape.stat_type_dcid,
        measurement_qualifier=shape.meas_qual_dcid,
        measurement_denominator=shape.meas_denom_dcid,
        properties=property_evidence(
            [read_constraints(member) for member in arcs.values()],
            summary=shape_constraint_values(shape),
        ),
        noun=shape.label,
        denominator_pairs=read.pairs if read is not None else None,
        denominator_name=read.name if read is not None else None,
    )


def _unheld_pinned_codes(
    shape: ShapeDraft,
    matches: Sequence[QualifierMatch],
    holds: Callable[[QualifierMatch], bool],
    measure_axes: frozenset[str],
) -> tuple[QualifierMatch, ...]:
    """The codes `matches` name on a property in `shape`'s slots are absent from its family,
    both directly and through a descendant (`holds`, `bound_values.held_codes`): a code the
    question names is required of every shape whose slots have its property, as a
    `CodeRule` requirement judges an answer after the fact (`region.requirements.judge`).

    A shape the index includes has the codes of the rows its part may answer from, and any
    other shape the codes of its recalled members, the members bind and materialise read.
    A measure axis's value is the measure election's (`measure_election.elect_measure_family`)
    and no pinned code."""
    vocabulary = shape_vocabulary(shape) - measure_axes
    return tuple(
        dict.fromkeys(
            match for match in matches if match.code_system in vocabulary and not holds(match)
        )
    )


def pinned_code_records(interpretation: Interpretation) -> tuple[ResolvedQualifier, ...]:
    """The codes a reading refused on a pinned code cannot bind, each as the unbound term a
    ``qualifier_not_bound`` refusal names, one per phrase."""
    by_phrase: dict[str, list[QualifierMatch]] = {}
    for match in interpretation.pinned_codes:
        by_phrase.setdefault(match.phrase, []).append(match)
    return tuple(
        ResolvedQualifier(
            text=phrase_matches[0].shown or phrase_matches[0].matched_text,
            named=[GraphRef(ref=m.code_dcid, label=m.label) for m in phrase_matches],
            slot=phrase_matches[0].code_system,
            disposition="unbound",
        )
        for phrase_matches in by_phrase.values()
    )
