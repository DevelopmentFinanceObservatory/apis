"""Which readings of a part code lets the bind model elect, and why each other one is refused.

The rules run in a fixed order: measure class, roles, form, named measure, pinned codes. A shape
stops at the first that refuses it, so one refused on a pinned part passed every earlier rule. The
form rule runs before seating, so a shape it refuses has no seat.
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
    """Each shape judged on its measure class and roles. A ratio refused only for the party it
    divides by records that axis in `Interpretation.ratio_base`.
    """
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
    """`interpretations` with each admissible one judged on the named form, the measure nouns and
    the codes. A part naming a source is judged on the form and nouns alone, and its codes once
    the bindings are final.
    """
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
    """Rule 4's verdicts on each name for each shape, judged on its recalled members."""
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
    """Rule 4's verdicts for `shape`. Where `own` contradicts a name and the shape stands for an
    elected family, every member of the family is judged.
    """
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
    """What `shape` states of its measure before bind. Summary values can reach ``some`` and never
    decide ``holds``.
    """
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
    """The named codes on a property in `shape`'s slots that its family lacks, directly and through
    descendants. A measure axis's value belongs to the measure election and is no pinned code.
    """
    vocabulary = shape_vocabulary(shape) - measure_axes
    return tuple(
        dict.fromkeys(
            match for match in matches if match.code_system in vocabulary and not holds(match)
        )
    )


def pinned_code_records(interpretation: Interpretation) -> tuple[ResolvedQualifier, ...]:
    """The unbound terms a `qualifier_not_bound` refusal names, one per phrase."""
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
