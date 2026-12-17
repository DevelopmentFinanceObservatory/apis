from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal, NamedTuple

from dfo_apis.search.families.shape import ShapeDraft, is_role_bearing
from dfo_apis.search.families.values.measure_election import declared_datasets, shape_vocabulary
from dfo_apis.search.families.values.measure_families import (
    index_carries_shape,
    shape_datasets,
    shape_family,
    shape_five_tuple,
)
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.families.values.walked_members import five_tuple_families
from dfo_apis.search.models.spec.trace import ResolvedQualifier, TraceDefaultReading
from dfo_apis.search.models.terms.grammar import GraphRef
from dfo_apis.search.reading.matches.measure_verdict import measure_verdicts
from dfo_apis.search.reading.matches.qualifier_lookup import (
    GoverningConnective,
    NamedMeasure,
    QualifierSpan,
    bindable_codes,
    joins,
    names_plain_name,
    normalize,
)
from dfo_apis.search.reading.matches.qualifier_match import (
    QualifierMatch,
    QualifierTie,
    governing_connectives,
)
from dfo_apis.search.reading.matches.quantity import (
    PER_HEAD_RATE_BASE_RE,
    DenominatorKind,
    DenominatorRead,
    normalisation_class,
)
from dfo_apis.search.reading.words.function_words import (
    AMOUNT_WORDS,
    DATA_WORDS,
    FLOW_VERBS,
    FUNCTION_WORDS,
)
from dfo_apis.search.resolve.election.admissibility import draft_evidence
from dfo_apis.search.resolve.election.rank_bind.house_policy_step import (
    _admit_qualifier_matches,
    _filter_admitted_matches,
    _SourceReadings,
)
from dfo_apis.search.resolve.election.rank_bind.house_shapes import (
    _counted_nouns,
    _holds_word,
    _measure_word_ranges,
    _names_an_amount,
    _ratio_words,
    _series_words,
    _unread_words,
    _word_ranges,
)
from dfo_apis.search.resolve.election.rank_bind.quantity_reads import (
    _casefolded_words,
    _dataset_stated_words,
    _part_codes,
    _QueryQualifiers,
    logger,
)
from dfo_apis.search.resolve.grounding.state import (
    ResolveState,
)
from dfo_apis.search.resolve.grounding.state_records import (
    for_shape,
    merge_lists,
)
from dfo_apis.search.resolve.places.place_assignment import part_states
from dfo_apis.search.resolve.readings.qualifier_readings import reading_for_shape
from dfo_apis.search.retrieval.clients.graph import family_reads
from dfo_apis.search.runtime.config import settings
from dfo_data_tools.indexes.code_index.model.five_tuples import IndexFamily
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.model.types import CodeRow, DatasetDeclaration
from dfo_data_tools.indexes.code_index.tokens import word_tokens
from dfo_data_tools.indexes.code_index.views.members import eligible_among


def _undeclared_qualifiers(
    variable: str,
    spans: Sequence[QualifierSpan],
    shapes: Sequence[ShapeDraft],
    own_spans: Mapping[frozenset[str], tuple[QualifierSpan, ...]],
    chosen: Sequence[tuple[int, int]] = (),
    state: ResolveState | None = None,
    *,
    named: Sequence[NamedMeasure],
) -> tuple[ResolvedQualifier, ...]:
    """The variable's code terms, `spans` read in every code system, that no shape in
    `shapes` can bind, each as an unbound record with evidence ``"unavailable"``.

    A part bound to a named dataset elects from that dataset's rows alone, so a code counts
    as available on a shape only when a row the dataset publishes of its five-tuple has the
    code or one of its descendants (`_part_codes`), whatever other publishers of the
    five-tuple contain. Such a term can bind on none of them: "grants" on imputed multilateral
    aid, whose rows have no type of finance, or a sector only another publisher of the
    five-tuple reports. A shape the index does not include has any code of a code system it
    declares a slot for. A span with a measure value is the measure's to read and is
    left alone, and so is a span inside one of `named`, the names of declared measures the
    variable names, and that the shape's reading recognises (`_measure_named_ranges`).

    `own_spans` contains `variable` as read in each shape's vocabulary
    (`qualifier_match.read_by_vocabulary`). A shape also has a term when spans of its
    reading, each matching a code on that shape, cover every word of the term. "OOF budget support"
    names DAC1 aid type 2210 in every code system together, which no CRS row contains, while
    a CRS shape reads "OOF" and "budget support" and has both. "multilateral ODA" stays
    refused on a CRS part: the CRS reading matches "ODA" and leaves "multilateral" unread.
    A word the shape's datasets state about the rows the part reads (`_dataset_stated_words`,
    which reads the text and places of `state`) is read: "bilateral" in "bilateral ODA
    grants" on a CRS part. So is a noun naming what the shape counts (`_counted_nouns`).
    "Population" names type of finance `CRSTypeOfFinance4`, which no table counting persons
    contains, and is the measure of `Count_Person`, so "urban population" on a part naming a
    source reads that source's urban population.
    The phrases the bind model's menu choices read (`chosen`, `_menu_choices`) count as
    such spans: "population" in "population policies" yields to the purpose chosen for
    the phrase.

    A term naming no code of a code system the shape declares a slot for restricts
    nothing where its words are the shape's measure. A word naming the measure
    (`_measure_word_ranges`) counts as read when every member the shape stands for has a
    name. "population" names type of finance `CRSTypeOfFinance4`, but every member's name
    on the population density shape is "Population Density", so "population density"
    on a part naming a demography table reads that table's population density. "police"
    in "population density for police" names a CRS purpose no member's name contains, so the
    part refuses. A code of a system the shape declares is present only when its rows contain it,
    whatever the members' names say.
    """
    index = get_index()
    readings = [(shape, _part_codes(shape, index)) for shape in shapes]

    def held_on(
        shape: ShapeDraft, codes: Mapping[str, frozenset[str]] | None, row: CodeRow
    ) -> bool:
        if codes is None:
            return row.code_system in shape_vocabulary(shape)
        return bool(
            codes.get(row.code_system, frozenset()) & frozenset(index.descendants(row.dcid))
        )

    def read_on(
        shape: ShapeDraft, codes: Mapping[str, frozenset[str]] | None
    ) -> list[tuple[int, int]]:
        """The ranges of `shape`'s spans that have a code on it."""
        return [
            (own.start, own.end)
            for own in for_shape(own_spans, shape)
            if any(isinstance(row, CodeRow) and held_on(shape, codes, row) for row in own.rows)
        ]

    covered = [
        [
            *read_on(shape, codes),
            *chosen,
            *_word_ranges(variable, _dataset_stated_words(shape, index, state)),
            *_word_ranges(variable, _counted_nouns(shape)),
            *_measure_named_ranges(
                named, spans, shape, state.denominator_reads if state is not None else {}
            ),
        ]
        for shape, codes in readings
    ]
    measure_read: dict[int, list[tuple[int, int]]] = {}

    def measure_on(position: int, shape: ShapeDraft) -> list[tuple[int, int]]:
        """`_measure_word_ranges` of `shape`, read once and only where a term needs it."""
        if position not in measure_read:
            measure_read[position] = _measure_word_ranges(variable, shape)
        return measure_read[position]

    def held(span: QualifierSpan) -> bool:
        code_rows = [row for row in span.rows if isinstance(row, CodeRow)]
        if any(held_on(shape, codes, row) for shape, codes in readings for row in code_rows):
            return True
        for position, ((shape, _codes), ranges) in enumerate(zip(readings, covered, strict=True)):
            if not _unread_words(variable, span, ranges):
                return True
            vocabulary = shape_vocabulary(shape)
            if not any(row.code_system in vocabulary for row in code_rows) and not _unread_words(
                variable, span, [*ranges, *measure_on(position, shape)]
            ):
                return True
        return False

    undeclared: list[ResolvedQualifier] = []
    for span in spans:
        code_rows = [row for row in span.rows if isinstance(row, CodeRow)]
        if len(code_rows) < len(span.rows) or held(span):
            continue
        undeclared.append(_unavailable_record(span, code_rows))
    return tuple(undeclared)


def _measure_named_ranges(
    named: Sequence[NamedMeasure],
    spans: Sequence[QualifierSpan],
    shape: ShapeDraft,
    denominators: Mapping[str, DenominatorRead],
) -> list[tuple[int, int]]:
    """Find spans inside a declared name for the measure `shape` represents or its denominator.

    `named` (`ResolveState.declared_names`) is read once per part. Accept
    ``holds``, ``some`` or `base` from `measure_verdict.measure_verdicts` on
    `admissibility.draft_evidence`. Use `denominators` to identify the base `StatVar`.
    Membership arcs are unavailable for `shape` here, so its constraint summary can
    support `some` but cannot establish `holds`. Treat these spans as measure or
    denominator terms. For example, "GNI" names `CRSTypeOfFinance1` and
    `CRSTypeOfFlow40`, which no gross national income row reads as a code. It also names the
    declared measure gross national income, represented by the `"Gross national income"` shape.

    `named` has every declared name of the variable, partition labels and the quoted
    base included, where rule 4's `ResolveState.named_measures` contains measure nouns
    outside the base: a code term inside the base the shape divides by is read as that
    base, so "GDP" in "health expenditure as a share of GDP" is covered on a share of GDP,
    and a term inside the shape's partition label is read as that label. Return the matching
    ranges from `spans`."""
    if not named:
        return []
    verdicts = measure_verdicts(named, draft_evidence(shape, {}, denominators))
    held = [
        occurrence
        for name, verdict in zip(named, verdicts, strict=True)
        if verdict in ("holds", "some", "base")
        for occurrence in name.occurrences
    ]
    return [
        (span.start, span.end)
        for span in spans
        if any(start <= span.start and span.end <= end for start, end in held)
    ]


def _unbindable_qualifiers(
    variable: str,
    spans: Sequence[QualifierSpan],
    shape: ShapeDraft,
    own_spans: Mapping[frozenset[str], tuple[QualifierSpan, ...]],
    chosen: Sequence[tuple[int, int]] = (),
    *,
    named: Sequence[NamedMeasure],
    denominators: Mapping[str, DenominatorRead],
) -> tuple[ResolvedQualifier, ...]:
    """The variable's code terms, `spans` read in every code system, that name only codes
    `shape` cannot bind (`qualifier_lookup.bindable_codes` of its `shape_datasets`), one of
    them of a system `shape` declares, and whose words `shape`'s reading (`own_spans`)
    leaves partly unread, each as an unbound record with evidence ``"unavailable"``.

    A shape's reading skips such codes, so "population", `CRSTypeOfFinance4`, neither
    binds nor hides a purpose reading on a CRS shape, and "police", `CRSPurposeCode15132`,
    which appears only in IATI rows, is unavailable on one. Where nothing else reads the word,
    "population ODA" refuses on it. A term every word of which the shape reads
    otherwise yields to that reading, and so does one inside a phrase the bind model's
    menu choice reads (`chosen`, `_menu_choices`): "population policies" read as purpose
    13010 records no unavailable "population". So does a term inside one of `named`, the
    names of declared measures in the variable that the shape reads
    (`_measure_named_ranges`).
    """
    vocabulary = shape_vocabulary(shape)
    index = get_index()
    bindable = bindable_codes(index, datasets=shape_datasets(shape, index))
    read = [
        *((own.start, own.end) for own in for_shape(own_spans, shape)),
        *chosen,
        *_measure_named_ranges(named, spans, shape, denominators),
    ]
    unbindable: list[ResolvedQualifier] = []
    for span in spans:
        code_rows = [row for row in span.rows if isinstance(row, CodeRow)]
        if (
            not code_rows
            or len(code_rows) < len(span.rows)
            or any(row.dcid in bindable for row in code_rows)
            or not any(row.code_system in vocabulary for row in code_rows)
            or not _unread_words(variable, span, read)
        ):
            continue
        unbindable.append(_unavailable_record(span, code_rows))
    return tuple(unbindable)


def _rival_held_qualifiers(state: ResolveState) -> tuple[ResolvedQualifier, ...]:
    """The variable's code terms, read in every code system, that the elected shape leaves
    partly unread and that another index family of its five-tuple and role class records
    while its family records none of their codes, each as an unbound record with
    evidence ``"unavailable"`` naming the datasets that serve those families
    (`ResolvedQualifier.held_by`).

    The climate finance tables share the CRS's five-tuples, so "adaptation" on a CRS
    disbursements answer names a policy objective ONE Data Climate Finance records and the
    CRS does not. Election keeps the family reading more of the query
    (`elect_five_tuple_family`), but a named source, a tie on the phrases read or a rival
    recall left out can still elect the family that drops the word, and the answer would
    report the CRS total. A family records a code as recall's closure and the election read
    it (`clients.graph.family_reads`, `retrieval.code_reads`), on the index alone, so the
    check applies regardless of what recall pooled. Families of one five-tuple are rivals when both bear
    roles or neither does, as election pairs them.

    A word counts as read where a span of the shape's reading covers it, a menu choice
    reads it (`_chosen_ranges`), the measure or dataset wording includes it as
    `_unread_qualifier_runs` reads them, or one of those datasets notes it (`_noted_words_read`).
    "bilateral" in "bilateral ODA", DAC1 aid type 1015, is read on a CRS shape, and "ODA" in
    "climate ODA" on ONE Data Climate Finance, which notes that its numbers count other
    official flows too. A term of amount words alone (`_names_an_amount`) names no
    breakdown: "spending" on a CRS shape is the CRS's amount, though IATI's shape
    reads its disbursements parent there. A shape the index does not include has no family to
    compare, and a term no rival records keeps the handling of the checks beside this one.
    """
    index = get_index()
    shape = state.shape_draft
    own = shape_family(shape, index)
    if own is None:
        return ()
    role_bearing = is_role_bearing(shape)
    rivals = [
        family
        for family in five_tuple_families(shape_five_tuple(shape), index)
        if family is not own and _bears_roles(family) == role_bearing
    ]
    if not rivals:
        return ()
    variable = state.variable
    stated = (
        _series_words(shape)
        | _dataset_stated_words(shape, index, state)
        | _noted_words_read(shape, index, state)
    )
    if _ratio_words(shape):
        stated |= FUNCTION_WORDS
    read = [
        *(
            (own_span.start, own_span.end)
            for own_span in for_shape(state.variable_spans_by_vocabulary, shape)
        ),
        *_chosen_ranges(state),
        *_word_ranges(variable, stated),
    ]
    records: list[ResolvedQualifier] = []
    for span in state.variable_spans_in_every_system:
        code_rows = [row for row in span.rows if isinstance(row, CodeRow)]
        if not code_rows or len(code_rows) < len(span.rows):
            continue
        if _names_an_amount(span.matched_text) or not _unread_words(variable, span, read):
            continue
        if family_reads(own, code_rows, index=index):
            continue
        holders = [family for family in rivals if family_reads(family, code_rows, index=index)]
        if holders:
            records.append(
                _unavailable_record(span, code_rows, held_by=_serving_datasets(holders, index))
            )
    return tuple(records)


def _bears_roles(family: IndexFamily) -> bool:
    """Whether a row of `family` declares a role other than the subject, as
    `shape.is_role_bearing` reads a shape."""
    return any(
        role != "observationAbout" for row in family.rows for role in row.observation_properties
    )


def _serving_datasets(families: Sequence[IndexFamily], index: CodeIndex) -> list[GraphRef]:
    """The declared datasets an unscoped question answers `families` from
    (`dfo_data_tools.indexes.code_index.views.members.eligible_among`), lowest rank first within each family, each once,
    by provenance and label. For the climate finance family that is ONE Data Climate Finance,
    whose other publishers are opt-in."""
    served: dict[str, GraphRef] = {}
    for family in families:
        declared = sorted(
            (index.datasets[dataset] for dataset in family.datasets if dataset in index.datasets),
            key=lambda dataset: dataset.rank,
        )
        for provenance in eligible_among(index, [dataset.id for dataset in declared], scope=None):
            served.setdefault(
                provenance, GraphRef(ref=provenance, label=index.datasets[provenance].label)
            )
    return list(served.values())


def _unavailable_qualifiers(state: ResolveState) -> list[ResolvedQualifier]:
    """The variable's code terms the elected shape cannot apply that the part refuses on,
    each as an unbound record with evidence ``"unavailable"``, in query order, with the
    elected shape as its near match.

    They are the terms another family of the shape's five-tuple records and the shape
    leaves unread (`_rival_held_qualifiers`), such as "adaptation" on a CRS answer, which ONE
    Data Climate Finance records. They are also the terms naming only codes no shape can bind
    (`_unbindable_qualifiers`): "multilateral ODA" names DAC1 aid type 2000, which a CRS part
    cannot apply, so the CRS ODA answer is the near match. On a part naming a source
    (`_names_source`) both join in every coverage mode, with the terms none of its tables'
    rows contains (`_undeclared_qualifiers`). On a part naming no source they join under
    ``SearchSettings.qualifier_coverage="refuse"`` only, and in log mode
    `_withheld_qualifiers` contains them. A term two checks record keeps the first record,
    in that order. For a term found only in a rival's rows, the record lists the datasets
    that contain it.
    """
    if not _names_source(state):
        if settings().qualifier_coverage != "refuse":
            return []
        return sorted(_inapplicable_terms(state), key=lambda record: record.start or 0)
    records = _inapplicable_terms(state)
    recorded = {(record.start, record.end) for record in records}
    records += [
        record
        for record in _undeclared_qualifiers(
            state.variable,
            state.variable_spans_in_every_system,
            [state.shape_draft],
            state.variable_spans_by_vocabulary,
            _chosen_ranges(state),
            state=state,
            named=state.declared_names,
        )
        if (record.start, record.end) not in recorded
    ]
    return sorted(records, key=lambda record: record.start or 0)


def _inapplicable_terms(state: ResolveState) -> list[ResolvedQualifier]:
    """The terms another family of the elected shape's five-tuple records and the shape
    leaves unread (`_rival_held_qualifiers`), then the terms naming only codes no shape can
    bind (`_unbindable_qualifiers`) that no rival record covers, which a part refuses
    on or, in log mode on a part naming no source, departs as not applied."""
    records = list(_rival_held_qualifiers(state))
    recorded = {(record.start, record.end) for record in records}
    records += [
        record
        for record in _unbindable_qualifiers(
            state.variable,
            state.variable_spans_in_every_system,
            state.shape_draft,
            state.variable_spans_by_vocabulary,
            _chosen_ranges(state),
            named=state.declared_names,
            denominators=state.denominator_reads,
        )
        if (record.start, record.end) not in recorded
    ]
    return records


def _unelected_qualifiers(state: ResolveState) -> tuple[ResolvedQualifier, ...]:
    """The variable's code terms that no shape offered to the bind call matches
    (`_undeclared_qualifiers`), on a part naming a source whose call elected no shape;
    empty on any other part.

    With no elected shape, no final bindings exist for `_unavailable_qualifiers` to read,
    and the term is the reason the call found nothing to elect: "education aid" on a part
    naming IDS, whose debt rows have no CRS purpose.
    """
    if not _names_source(state):
        return ()
    return _undeclared_qualifiers(
        state.variable,
        state.variable_spans_in_every_system,
        state.capped_shapes,
        state.variable_spans_by_vocabulary,
        state=state,
        named=state.declared_names,
    )


def _names_source(state: ResolveState) -> bool:
    """Whether the part's source scope includes a source (`SourceScope.named`), so its
    answer comes from those sources' tables alone."""
    return state.scope is not None and state.scope.named


def _withheld_qualifiers(state: ResolveState) -> tuple[ResolvedQualifier, ...]:
    """The unavailable records `_unavailable_qualifiers` leaves out of the part's records:
    in log mode, on a part naming no source, the terms a rival family records and the terms
    naming only codes no shape can bind (`_inapplicable_terms`). The part answers without
    them and departs each as not applied: "ODA goods donations from France to Kenya"
    answers ODA and says "goods donations" was not applied. Empty otherwise."""
    if _names_source(state) or settings().qualifier_coverage == "refuse":
        return ()
    return tuple(_inapplicable_terms(state))


def _unavailable_record(
    span: QualifierSpan, code_rows: Sequence[CodeRow], *, held_by: Sequence[GraphRef] = ()
) -> ResolvedQualifier:
    """The unbound record of the term `span`, naming `code_rows`, that the part cannot
    apply, with the datasets in `held_by` that include it (`_rival_held_qualifiers`)."""
    return ResolvedQualifier(
        text=span.matched_text,
        named=[GraphRef(ref=row.dcid, label=row.label) for row in code_rows],
        slot=None,
        disposition="unbound",
        start=span.start,
        end=span.end,
        evidence="unavailable",
        held_by=list(held_by),
    )


def _unheld_bound_codes(
    bindings: Sequence[SlotBindingDraft], shape: ShapeDraft
) -> tuple[ResolvedQualifier, ...]:
    """The codes `bindings` bind on `shape`'s what and how slots that a row of another
    publisher of its family contains and no row of the datasets answering the part
    (`ShapeDraft.datasets`) contains, itself or as a descendant (`_part_codes`), each as an
    unbound record under its label.

    Candidacy offers the bind model only the codes of a scoped part's tables, but a code
    the query text names is forced into the bindings after the model's
    (`_force_qualifier_bindings`), and one found only in a table outside the scope cannot match any of
    the part's rows. A code no publisher contains is left to the bindings, as it
    is for a part with no scope. A shape the index does not include has no rows to check.
    """
    index = get_index()
    codes = _part_codes(shape, index)
    family = _part_codes(replace(shape, datasets=shape_datasets(shape, index)), index)
    if codes is None or family is None:
        return ()
    unheld: list[ResolvedQualifier] = []
    for binding in bindings:
        if binding.axis not in ("what", "how") or binding.property_dcid is None:
            continue
        held = codes.get(binding.property_dcid, frozenset())
        elsewhere = family.get(binding.property_dcid, frozenset())
        for dcid in binding.value_dcids if binding.kind in ("value", "set") else ():
            reads = frozenset(index.descendants(dcid))
            if held & reads or not elsewhere & reads:
                continue
            row = index.code_by_dcid(dcid)
            label = row.label if row is not None else dcid
            unheld.append(
                ResolvedQualifier(
                    text=label,
                    named=[GraphRef(ref=dcid, label=label)],
                    slot=None,
                    disposition="unbound",
                )
            )
    return tuple(unheld)


def _default_reading_trace(
    before: Sequence[ShapeDraft], after: Sequence[ShapeDraft], *, applied: bool
) -> TraceDefaultReading:
    """What the default-reading collapse did to the menu. It alone removes members of shapes
    the index does not include, so the members absent from every surviving shape are
    the ones it removed."""
    kept = {sv for shape in after for sv in shape.sv_arc_facts or {}}
    removed = {
        sv
        for shape in before
        if not index_carries_shape(shape)
        for sv in shape.sv_arc_facts or {}
        if sv not in kept
    }
    return TraceDefaultReading(applied=applied, removed_stat_vars=sorted(removed))


def _write_variable_spans(state: ResolveState, sources: _SourceReadings) -> None:
    """Write the variable's code spans in `sources` to the part: in every code system
    (`ResolveState.variable_spans_in_every_system`) and in each vocabulary read
    (`ResolveState.variable_spans_by_vocabulary`)."""
    state.variable_spans_in_every_system = sources.variable.everywhere.spans
    state.variable_spans_by_vocabulary = {
        vocabulary: reading.spans for vocabulary, reading in sources.variable.by_vocabulary.items()
    }


class _ShapeTies(NamedTuple):
    """One reading of a shape's ties (`_admit_qualifier_ties`): the rows that promote to
    matches, the ties bind chooses among, and the ties the shape declares a system of but
    whose codes its family contains none of, which bind is not offered and election reports
    as dropped."""

    promoted: tuple[QualifierMatch, ...]
    admitted: tuple[QualifierTie, ...]
    unheld: tuple[QualifierTie, ...]


def _admit_qualifier_ties(
    shapes: list[ShapeDraft],
    ties: Mapping[frozenset[str], tuple[QualifierTie, ...]],
    *,
    holds: Callable[[ShapeDraft], Callable[[QualifierMatch], bool]],
) -> _ShapeTies:
    """Narrow each candidate shape's ties (`for_shape`) to rows whose properties that
    shape declares and whose family contains the codes (`holds`, the reading the five-tuple
    family election compares. `ResolveState.held_codes_of` keeps one per shape). "ODA"
    ties the CRS flow type and DAC2a's ODA code on ONE's imputed sectors table, whose rows
    have only the flow type.

    Drop a tie of no declared system, promote a single surviving row to an ordinary match,
    and likewise a row every other surviving row is under (`_broadest_row`): nested rows
    are one reading, which the ancestor answers without narrowing the phrase, as admission
    keeps the broadest code of a union ("ODA grants" binds the grants finance type, not the
    standard grant under it). Pass other ties with two or more rows to the model for
    election, vetted after shape choice. Each tie is one question, which code a phrase
    names, so an identical tie the variable and the query text both include is kept once:
    asked twice, the model may answer each copy with another row. A tie of a declared
    system whose codes the family contains none of, though rows of another family do, is
    `unheld`. A shape's reading skips codes absent from every row of its vocabulary's datasets
    (`vocabulary_datasets`), so they form no tie.
    """
    promoted: list[list[QualifierMatch]] = []
    admitted: list[list[QualifierTie]] = []
    unheld: list[list[QualifierTie]] = []
    for shape in shapes:
        declared = shape_vocabulary(shape)
        holds_code = holds(shape)
        promoted.append([])
        admitted.append([])
        unheld.append([])
        for tie in for_shape(ties, shape):
            in_vocabulary = tuple(row for row in tie.rows if row.code_system in declared)
            narrowed = tuple(row for row in in_vocabulary if holds_code(row))
            if not narrowed:
                if in_vocabulary:
                    unheld[-1].append(
                        QualifierTie(matched_text=tie.matched_text, rows=in_vocabulary)
                    )
                continue
            if (broadest := _broadest_row(narrowed)) is not None:
                promoted[-1].append(broadest)
                continue
            admitted[-1].append(QualifierTie(matched_text=tie.matched_text, rows=narrowed))
    return _ShapeTies(merge_lists(promoted), _each_once(admitted), _each_once(unheld))


def _broadest_row(rows: Sequence[QualifierMatch]) -> QualifierMatch | None:
    """The row of `rows` whose code every other row's code is at or under
    (`CodeIndex.descendants`), a lone row included, else `None`."""
    index = get_index()
    for row in rows:
        under = set(index.descendants(row.code_dcid))
        if all(other.code_dcid in under for other in rows):
            return row
    return None


def _each_once(lists: list[list[QualifierTie]]) -> tuple[QualifierTie, ...]:
    """The ties of `lists` in first-seen order, each tie once: ties of one phrase, compared
    casefolded (`QualifierTie.phrase`), over the same codes are one tie."""
    once: dict[tuple[str, tuple[tuple[str, str], ...]], QualifierTie] = {}
    for tie in (tie for ties in lists for tie in ties):
        key = (tie.phrase, tuple((row.code_system, row.code_dcid) for row in tie.rows))
        once.setdefault(key, tie)
    return tuple(once.values())


def _shape_qualifiers(
    state: ResolveState, shape: ShapeDraft, *, query: _QueryQualifiers | None = None
) -> tuple[tuple[QualifierMatch, ...], tuple[QualifierTie, ...], tuple[QualifierTie, ...]]:
    """`shape`'s admitted qualifiers and ties: its vocabulary's matches on the properties
    it declares, the code reading of each two-reading span it reads as the code
    (`reading_for_shape`), then its exclusive tie rows, promoted; its ties with two or
    more rows, and its unheld ties (`_ShapeTies.unheld`). The matches and ties are
    the part's (`ResolveState.query_qualifier_matches`), or `query`'s where given."""
    reading_codes = tuple(
        readings.code
        for readings in state.query_qualifier_readings
        if reading_for_shape(readings, shape) is readings.code
    )
    matches = _admit_qualifier_matches(
        [shape],
        state.query_qualifier_matches if query is None else query.matches,
        also=reading_codes,
    )
    ties = _admit_qualifier_ties(
        [shape],
        state.query_qualifier_ties if query is None else query.ties,
        holds=state.held_codes_of,
    )
    return matches + ties.promoted, ties.admitted, ties.unheld


def _admit_qualifier_matches_against_elected_shape(
    matches: tuple[QualifierMatch, ...], shape_draft: ShapeDraft
) -> tuple[QualifierMatch, ...]:
    """Keep only matches whose constraint property the elected shape declares."""
    return _filter_admitted_matches(matches, shape_vocabulary(shape_draft))


class _Operation(NamedTuple):
    """How a match's codes combined with another match's on its code system, and the codes
    the two asked for before the combination simplified them, in variable order."""

    operation: Literal["union", "refinement"]
    selected: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _Combination:
    """How the admitted matches of one variable combine, per code system.

    `values` has each code system's codes once combined. A system whose matches leave
    each other unresolved, or whose every match an exclusion removes, has none.
    `operations` has the operation of each located match that combined with another, by
    its offsets. `unsupported` has each exclusion or comparison phrase, with whether it
    compares two codes of one system that do not nest.
    """

    values: dict[str, tuple[str, ...]]
    operations: dict[tuple[int, int], _Operation]
    unsupported: tuple[tuple[GoverningConnective, bool], ...]


def _offsets(match: QualifierMatch) -> tuple[int, int] | None:
    """`match`'s offsets in the variable, or `None` for a match read from other text."""
    if match.start is None or match.end is None:
        return None
    return match.start, match.end


def _nests_under(codes: Iterable[str], broader: Sequence[str], index: CodeIndex) -> bool:
    """Whether every one of `codes` is one of `broader` or a descendant of one."""
    return all(any(code in index.descendants(b) for b in broader) for code in codes)


def _combine_matches(
    variable: str, matches: Sequence[QualifierMatch], index: CodeIndex
) -> _Combination:
    """Combine the admitted matches on each code system by the connective between each
    pair, read from `variable` (`qualifier_lookup.joins`).

    Matches a union connective joins form a union: each code that nests under another of
    the union drops, so "HIV/AIDS and population policy, programme, and reproductive
    health" binds 130, and codes that do not nest bind a set, as "health and education"
    binds {120, 110}. Two unions joined any other way, or by nothing, are a refinement when
    one's codes nest under the other's, and the narrower binds: "malaria control within
    health" binds 12262. Otherwise they leave each other unresolved and the system is not
    forced. A match without offsets joins its neighbours by nothing, and does not take any part when
    a located match names its code, so "health and education ODA" with the query text
    "health and education ODA to Kenya" still binds {120, 110}. Codes a comparison
    connective governs form no union with each other. A match an exclusion connective
    governs, and each match a union joins to it, drops from the combination, so "health
    excluding malaria control" binds 120, the code the phrase before the connective names.
    A system whose every match drops is not forced, so "ODA excluding health" keeps the
    model's binding, and the excluded code's record judges it.
    """
    governing = governing_connectives(variable, matches)
    excluded = {connective.governed for connective in governing if connective.kind == "exclusion"}
    by_system: dict[str, list[QualifierMatch]] = defaultdict(list)
    for match in matches:
        by_system[match.code_system].append(match)

    values: dict[str, tuple[str, ...]] = {}
    operations: dict[tuple[int, int], _Operation] = {}
    compared: set[tuple[int, int]] = set()
    for code_system, system_matches in by_system.items():
        located = sorted(
            (m for m in system_matches if _offsets(m) is not None), key=lambda m: m.start or 0
        )
        kinds = joins(variable, located, governing)
        unions: list[list[QualifierMatch]] = []
        for position, match in enumerate(located):
            kind = kinds[position - 1] if position else None
            if kind == "exclusion" or _offsets(match) in excluded:
                continue
            if kind == "union" and unions:
                unions[-1].append(match)
                continue
            if kind == "comparison" and unions:
                previous = unions[-1][-1]
                if not (
                    _nests_under([match.code_dcid], [previous.code_dcid], index)
                    or _nests_under([previous.code_dcid], [match.code_dcid], index)
                ):
                    compared.update(span for m in (previous, match) if (span := _offsets(m)))
            unions.append([match])
        # A match of the query text or a dropped phrase is a union, unless it
        # copies a code the variable names, which combines at the variable's offsets.
        named = {m.code_dcid for m in located}
        unions += [[m] for m in system_matches if _offsets(m) is None and m.code_dcid not in named]

        combined: tuple[str, ...] = ()
        refined: list[str] = []
        for union in unions:
            asked = tuple(dict.fromkeys(m.code_dcid for m in union))
            codes = tuple(
                code
                for code in asked
                if not any(other != code and code in index.descendants(other) for other in asked)
            )
            if len(asked) > 1:
                for m in union:
                    if (span := _offsets(m)) is not None:
                        operations[span] = _Operation("union", asked)
            if not combined:
                combined = codes
            elif _nests_under(codes, combined, index):
                refined += (*combined, *codes)
                combined = codes
            elif _nests_under(combined, codes, index):
                refined += (*combined, *codes)
            else:
                break
        else:
            if combined:
                values[code_system] = combined
            selected = tuple(dict.fromkeys(refined))
            if len(selected) > 1:
                for m in system_matches:
                    if (span := _offsets(m)) is not None and m.code_dcid in selected:
                        operations.setdefault(span, _Operation("refinement", selected))

    unsupported = tuple(
        (connective, connective.kind == "comparison" and connective.governed in compared)
        for connective in governing
    )
    return _Combination(values=values, operations=operations, unsupported=unsupported)


def _force_qualifier_bindings(
    bindings: list[SlotBindingDraft],
    matches: tuple[QualifierMatch, ...],
    shape_draft: ShapeDraft,
    *,
    variable: str,
    chosen: tuple[QualifierMatch, ...] = (),
) -> tuple[list[SlotBindingDraft], frozenset[str]]:
    """Replace each admitted property's binding with the codes its matches and the bind
    model's menu choices (`chosen`, `_menu_choices`) combine into (`_combine_matches`), a
    value for one code and a set for several, and return the bindings with the properties
    so replaced.

    `"refugee costs in donor countries ODA"` binds DAC1's in-provider refugee costs, which nest
    under ODA, in either word order. A property whose matches leave each other unresolved
    keeps the model's binding, which the qualifier dispositions then judge. A menu choice
    combines as a match at its phrase, so "population policies and reproductive health"
    binds 130 whether the model chose 13010 or 130 for "population policies". The caller
    leaves out the terms a choice reads in place of (`_unchosen_matches`), and a code of
    the model's binding that no menu offered drops from a property the choices bind.
    """
    axis_by_property = {
        slot.property_dcid: slot.axis for slot in shape_draft.slot_keys if slot.property_dcid
    }
    combination = _combine_matches(variable, (*matches, *chosen), get_index())
    forced = {
        code_system: SlotBindingDraft(
            axis=axis_by_property[code_system],
            property_dcid=code_system,
            kind="value" if len(codes) == 1 else "set",
            value_dcids=list(codes),
        )
        for code_system, codes in combination.values.items()
        if code_system in axis_by_property
    }
    if not forced:
        return bindings, frozenset()
    kept = [b for b in bindings if b.property_dcid not in forced]
    return kept + list(forced.values()), frozenset(forced)


def _log_admitted_qualifiers(matches: tuple[QualifierMatch, ...]) -> None:
    """Log admitted matches. Keep raw ``matched_text`` in traces, outside prompts."""
    for match in matches:
        logger.info(
            "qualifier_match admitted code_system=%s code_dcid=%s source=%s matched_text=%r",
            match.code_system,
            match.code_dcid,
            match.source,
            match.matched_text,
        )


def _admitted_qualifier_phrases(matches: tuple[QualifierMatch, ...]) -> frozenset[str]:
    """Normalise admitted phrases with strip and casefold for exact warning comparisons.

    Substring matching could hide a warning for a broader dropped phrase.
    """
    return frozenset(normalize(m.matched_text) for m in matches)


def _qualifier_disposition(
    rows: Sequence[tuple[str, str]],
    bound_values: Mapping[str, Sequence[str]],
    index: CodeIndex,
    union: Sequence[str] = (),
) -> tuple[Literal["bound", "unbound"], str | None]:
    """Return bound when a final bound value identifies a recorded code or a descendant of one,
    or names an ancestor of a recorded code included in `union`, the codes selected by a
    recorded union.

    "HIV" in "HIV/AIDS and population policy, programme, and reproductive health" is
    bound when 130 binds, since the union asked for both. Any other ancestor leaves the
    code unbound. Spans and ties share this rule.
    """
    for code_system, code_dcid in rows:
        bound = set(bound_values.get(code_system, ()))
        if bound & set(index.descendants(code_dcid)):
            return "bound", code_system
        if code_dcid in union and any(
            code_dcid in index.descendants(value) for value in bound & set(union)
        ):
            return "bound", code_system
    return "unbound", None


def _names_carried_per_head_rate(
    phrase: str, shape: ShapeDraft, kinds: Mapping[str, DenominatorKind]
) -> bool:
    """Whether `phrase` is a per-person rate base that `shape`'s denominator includes.

    No constraint slot has a denominator, so the bind model can list "per 100 people" as
    unplaced on a shape whose measurementDenominator is a count of persons
    (`quantity.normalisation_class` under the leg's `kinds`).
    """
    return (
        PER_HEAD_RATE_BASE_RE.fullmatch(phrase.strip()) is not None
        and normalisation_class(shape, kinds=kinds) == "per_person"
    )


def _names_answering_dataset(phrase: str, state: ResolveState, index: CodeIndex) -> bool:
    """Whether every word of `phrase` occurs in the declared label of the dataset the part
    answers from, or in the words that dataset states or notes (`_dataset_stated_words`,
    `_noted_words_read`): the settled
    dataset (`ResolveState.settled_dataset`), else each dataset the elected shape answers
    from (`ShapeDraft.datasets`), since election may serve any of them.

    Election applied such a word by choosing the table: "imputed" in "imputed education aid"
    picks "ONE Imputed Multilateral Sectors", whose name describes every row it serves. A
    stated word is true of every row the part reads: "bilateral" on the CRS, and the label
    "bilateral OECD" is true of the CRS by its label and stated word together.
    """
    words = _casefolded_words(phrase)
    label_words = _answering_dataset_label_words(state, index)
    if not words or label_words is None:
        return False
    stated = _dataset_stated_words(state.shape_draft, index, state)
    return words <= label_words | stated | _noted_words_read(state.shape_draft, index, state)


def _answering_dataset_label_words(
    state: ResolveState, index: CodeIndex, shape: ShapeDraft | None = None
) -> frozenset[str] | None:
    """The casefolded words contained in every declared label of the datasets the part answers from (`_names_answering_dataset`), or `None` when the part answers from none the
    index declares. They are read for `shape`, the elected shape by default, as
    `ResolveState.settled_dataset` reads the elected one. That is the dataset `shape`
    names, or each dataset it answers from."""
    labels = [dataset.label for dataset in _answering_datasets(shape or state.shape_draft, index)]
    if not labels:
        return None
    return frozenset.intersection(*(_casefolded_words(label) for label in labels))


def _answering_datasets(shape: ShapeDraft, index: CodeIndex) -> list[DatasetDeclaration]:
    """The declared datasets `shape` answers from: the dataset it names
    (`ShapeDraft.named_dataset`), else each dataset it answers from (`ShapeDraft.datasets`),
    as `ResolveState.settled_dataset` reads the elected shape."""
    settled = shape.named_dataset
    datasets = (settled,) if settled is not None else shape.datasets or ()
    return [index.datasets[dataset] for dataset in datasets if dataset in index.datasets]


def question_noted_words(state: ResolveState) -> tuple[str, ...]:
    """Each word some declared dataset notes (`DatasetDeclaration.noted_words`) that the part
    states (`place_assignment.part_states`), once, in the code index's dataset order. The answer
    states the note each dataset it is served from declares on them (`asked.noted_warnings`),
    and its `asked.question` records them, so a rebuilt part states the notes of the
    datasets it then reads: a switch from a dataset noting none of the words to one noting
    "aid" states that dataset's note."""
    return tuple(
        dict.fromkeys(
            noted.word
            for dataset in get_index().datasets.values()
            for noted in dataset.noted_words
            if part_states(state, noted.word)
        )
    )


def _noted_words_read(shape: ShapeDraft, index: CodeIndex, state: ResolveState) -> frozenset[str]:
    """The casefolded words of each entry some dataset `shape` answers from notes that the
    part states (`measure_election.declared_datasets`, `place_assignment.part_states`), such as
    "aid", and "official", "development" and "assistance" where the part states "official
    development assistance".

    The answer states the note of each dataset it is served from on such a word
    (`asked.noted_warnings`), and any declared dataset may serve it, so a word one of them
    notes is read: a shape ONE Data Climate Finance and a table noting nothing both publish
    reads "aid", and an answer served from ONE's table states its note with no warning that
    "aid" was not applied."""
    return frozenset(
        part
        for dataset in declared_datasets(shape, index)
        for noted in dataset.noted_words
        if part_states(state, noted.word)
        for part in noted.word.split(" ")
    )


# Four digits standing alone as a word, a year the part's window reads.
_YEAR_RE = re.compile(r"\d{4}")


def _conversational_words(
    state: ResolveState, index: CodeIndex, shape: ShapeDraft | None = None
) -> Callable[[str], bool]:
    """Whether a casefolded word names nothing the part restricts beyond what `shape`, the
    elected shape by default, already states: a function word (`FUNCTION_WORDS`), an
    amount word (`AMOUNT_WORDS`: "spending", "flows"), a word naming data itself
    (`DATA_WORDS`: "data" in "health data"), a flow verb (`FLOW_VERBS`:
    "received" in "net ODA received by Kenya"), a word from the measure
    (`_series_words`: "financial", "flow", "amount", and on a shape with a denominator a
    ratio word or a word of the denominator's noun), a word present in every label of the
    datasets the part answers from, a word those datasets state of the rows the part reads
    (`_dataset_stated_words`: "bilateral" on the CRS, and on DAC2a to a country), a word
    one of them notes (`_noted_words_read`: "aid" on ONE Data Climate Finance), the declared
    plain name of a slot the shape declares,
    singular or plural, a word that slot's declared default reads
    (`DeclaredDefault.when_named`: "aid" reads ODA on the CRS flow type), or a year. A
    hyphenated word is read when each of its parts is (`_holds_word`), so
    "grant-equivalent" is read on a grant-equivalent shape and refuses on an amount shape.

    The shape's label reads nothing. It names the representative member, whose
    constraint values ("gross disbursements (population policies and reproductive health,
    ...)") would otherwise read the words a restriction applies.
    """
    shape = shape or state.shape_draft
    known = set(FUNCTION_WORDS | AMOUNT_WORDS | DATA_WORDS | FLOW_VERBS | _series_words(shape))
    known |= _answering_dataset_label_words(state, index, shape) or frozenset()
    known |= _dataset_stated_words(shape, index, state)
    known |= _noted_words_read(shape, index, state)
    declarations = [
        index.declarations[prop] for prop in shape_vocabulary(shape) if prop in index.declarations
    ]
    noun_words = [
        word.text for declaration in declarations for word in word_tokens(declaration.plain_name)
    ]
    known |= {
        word.casefold()
        for declaration in declarations
        for default in declaration.defaults
        for word in default.when_named
    }

    def conversational(word: str) -> bool:
        return (
            _holds_word(known, word)
            or _YEAR_RE.fullmatch(word) is not None
            or any(names_plain_name(word, noun) for noun in noun_words)
        )

    return conversational


# The words a run of unread words reaches past to its neighbours
# (`_unread_runs`). Articles and the two prepositions below are
# transparent only while walking backward from a post-code restriction. They
# can separate that restriction from the code it narrows without introducing a
# semantic operation or a clause boundary.
_TRANSPARENT_NEIGHBOUR_GAPS = frozenset({"a", "an", "the", "for", "with"})


_SKIPPED_NEIGHBOURS = AMOUNT_WORDS | DATA_WORDS | FLOW_VERBS | _TRANSPARENT_NEIGHBOUR_GAPS


class _UnreadWords(NamedTuple):
    """A run of adjacent words of the variable no reader covers, by token position: the
    code spans its neighbouring tokens lie in (`adjacent`), else those a union connective
    beside it joins it to (`joined`). Both are empty for a run beside no code span."""

    first: int
    last: int
    adjacent: tuple[QualifierSpan, ...]
    joined: tuple[QualifierSpan, ...]


# A reader of the variable's words, under the name its verdict gives the words it reads
# (`_unread_runs`): the character ranges it reads, or a test of one casefolded word.
type _RangeReader = tuple[str, Sequence[tuple[int, int]]]


type _WordReader = tuple[str, Callable[[str], bool]]


class _Reading(NamedTuple):
    """The runs of the variable's words no reader covers (`_UnreadWords`), in query order,
    and each word's verdict by token position: the name of the first reader that reads it,
    ``"code"`` inside a code span's reach, ``"connective"`` for a connective between two
    code spans, ``"date"`` in a run that forms a date phrase, else ``"unread"``."""

    runs: list[_UnreadWords]
    verdicts: dict[int, str]


def _chosen_ranges(state: ResolveState) -> list[tuple[int, int]]:
    """The offsets of each phrase a menu choice reads (`ResolveState.menu_choices`)."""
    return [
        (choice.start, choice.end)
        for choice in state.menu_choices
        if choice.start is not None and choice.end is not None
    ]
