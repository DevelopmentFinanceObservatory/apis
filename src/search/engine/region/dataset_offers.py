"""The datasets an answer offers to ask its question again within.

The code index declares which datasets measure the same quantity on a shared five-tuple
(`code_index.types.MeasureEquivalence`). A part answered from one of them, or finding no
observations there, offers each other dataset of its family's equivalents
(`clients.graph.equivalent_families`) that answers the question as the part reads it: every
property and value the question named, at the places it named, in the years it asked for.
The offer names the measure a re-ask within the dataset shows. Every read is in memory: the
code index, the measure index and the request's coverage snapshot.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, NamedTuple

from code_index.labels import bound_code_label, compose_measure_label
from code_index.query import CodeIndex, IndexFamily
from code_index.shared import get_index, get_measure_index
from code_index.types import StatVarRow
from materialise.roles import axis_for_role
from search.engine.clients.graph import equivalent_families
from search.engine.errors import EngineInputError
from search.engine.qualifier_match import QualifierMatch, read_by_vocabulary
from search.engine.region.coverage_series import elected_measure_values, requested_window
from search.engine.region.result import DatasetOffer, RegionResult
from search.engine.retrieval.bound_values import (
    MeasurePartition,
    _expand_values,
    _measure_axis_value,
    elect_default_partition,
    label_for_partition,
    partition_for_values,
    shape_family,
)
from search.engine.retrieval.role_scope import _COVERAGE_ROLE_FOR_AXIS
from search.engine.source_scope import SourceScope, compile_sources
from search.models import RoleAxis, SourceMention

if TYPE_CHECKING:
    from search.engine.region.state import ResolveState

logger = logging.getLogger(__name__)


def dataset_offers(result: RegionResult, state: ResolveState) -> tuple[DatasetOffer, ...]:
    """The datasets `result`, the answer of our pass over `state`, offers to ask the part
    again within, in serving order (`DatasetDeclaration.rank`).

    A `definite` answer and a `no_data` one with `no_observations` offer; any other outcome
    offers none, and so does a part that names a source or a series code. Each candidate is
    a dataset publishing a family equivalent to the elected shape's
    (`clients.graph.equivalent_families`) that the elected shape does not answer from, and
    it is offered when all of these hold (`_offer`):

    - the request's catalogue admits it under the part's scope, so a part excluding it
      offers it nothing;
    - it reads every value the question named (`_carried_values`): a named property its
      family declares holds the value, or a value under it, on one of its rows, and the
      words that named a property it does not declare read in its own code systems, as
      "ODA" reads DAC2a's aid type 206 on DAC2a and the CRS flow type 10 on IATI. "Health"
      reads no DAC2a code, so a CRS answer on health aid offers no DAC2a;
    - its family declares a role on each flow axis the question named a place on;
    - the coverage snapshot holds a series at the places the question named, each read
      through the party closure on its axis within the dataset (`CodeIndex.party_closure`),
      in a requested year, among the rows of the measure partition offered
      (`_measures`) that the carried values and the dataset's own unconditional
      defaults select (`_selected_rows`). Sides the question left open stay unbound: a
      total the engine bound for the answering table, such as the DAC's official donors, is
      that table's.

    The offer names the measure of the partition a re-ask elects among the selected rows.
    Any failure is logged and offers nothing, and the answer stands without its offers."""
    no_observations = result.status == "no_data" and result.no_data_reason == "no_observations"
    if result.status != "definite" and not no_observations:
        return ()
    if (state.scope is not None and state.scope.named) or state.source_code is not None:
        return ()
    try:
        return _offers(state)
    except Exception:
        logger.exception("the dataset offers of part %d failed", state.variable_index)
        return ()


def _offers(state: ResolveState) -> tuple[DatasetOffer, ...]:
    """`dataset_offers` once the answer's outcome and the part's sources admit offers."""
    elected = state.shape_draft
    if elected is None or not elected.datasets:
        return ()
    index = get_index()
    family = shape_family(elected, index)
    if family is None:
        return ()
    answered = set(elected.datasets)
    candidates = sorted(
        {
            dataset: other
            for other in equivalent_families(family, index=index)
            for dataset in other.datasets
            if dataset not in answered and dataset in index.datasets
        }.items(),
        key=lambda item: (index.datasets[item[0]].rank, item[0]),
    )
    offers = (_offer(state, family, dataset, other, index=index) for dataset, other in candidates)
    return tuple(offer for offer in offers if offer is not None)


def _offer(
    state: ResolveState,
    ours: IndexFamily,
    dataset: str,
    family: IndexFamily,
    *,
    index: CodeIndex,
) -> DatasetOffer | None:
    """The offer of `dataset`, publishing `family`, beside our pass's answer from `ours`, or
    `None` where a rule of `dataset_offers` refuses it."""
    if not _admitted(state, dataset):
        return None
    carried = _carried_values(state, ours, dataset, family, index=index)
    if carried is None:
        return None
    rows = [row for row in family.rows if dataset in row.datasets]
    bound = {**_open_defaults(family, carried, index=index), **carried}
    selected = _selected_rows(rows, bound, index=index)
    if not all(_holds(selected, prop, values, index=index) for prop, values in carried.items()):
        return None
    places = _named_places(state, dataset, index=index)
    if places is None or not places.keys() <= _declared_axes(selected):
        return None
    offered = next(
        (
            (measure, years)
            for measure in _measures(state, selected, bound, index=index)
            if (years := _years_held(state, measure.rows, places))
        ),
        None,
    )
    if offered is None:
        return None
    measure, years = offered
    return DatasetOffer(
        dataset=dataset,
        dataset_label=index.datasets[dataset].label,
        measure_label=measure.label,
        measure_differs=measure.differs,
        years=years,
    )


def _admitted(state: ResolveState, dataset: str) -> bool:
    """Whether the part's own source mentions and one naming `dataset` compile to a scope
    allowing it under the request's catalogue (`source_scope.compile_sources`), as the
    default-after-others pass compiles its scope. A part excluding `dataset` compiles to a
    scope allowing nothing."""
    catalogue = state.request_catalogue
    if catalogue is None:
        return False
    mentions = (
        *(() if state.scope is None else state.scope.mentions),
        SourceMention(ref=dataset),
    )
    try:
        scope = compile_sources(
            mentions,
            catalogue=catalogue,
            pointers=[f"/sources/{i}" for i in range(len(mentions))],
            refuse_empty=False,
        )
    except EngineInputError:
        return False
    return isinstance(scope, SourceScope) and dataset in scope.allowed


def _named_values(state: ResolveState) -> dict[str, tuple[str, ...]]:
    """The values our pass binds on each property the question named
    (`ResolveState.question_named_properties`)."""
    named = state.question_named_properties()
    return {
        binding.property_dcid: tuple(binding.value_dcids)
        for binding in state.bindings
        if binding.kind in ("value", "set")
        and binding.property_dcid is not None
        and binding.property_dcid in named
        and binding.value_dcids
    }


def _vocabulary(family: IndexFamily, *, index: CodeIndex) -> frozenset[str]:
    """The code systems `family` declares, the vocabulary a shape built from it reads its
    words in."""
    return frozenset(prop for prop in family.properties if prop in index.declarations)


def _matches(
    text: str, family: IndexFamily, datasets: Sequence[str], *, index: CodeIndex
) -> tuple[QualifierMatch, ...]:
    """The codes `text` reads in `family`'s code systems and the measure values, as a shape
    of `family` answering from `datasets` binds them (`qualifier_match.read_by_vocabulary`)."""
    vocabulary = _vocabulary(family, index=index)
    (reading,) = read_by_vocabulary(
        [text],
        index,
        get_measure_index(),
        vocabularies=[vocabulary],
        datasets={vocabulary: datasets},
    )
    return reading.by_vocabulary[vocabulary].matches


def _carried_values(
    state: ResolveState,
    ours: IndexFamily,
    dataset: str,
    family: IndexFamily,
    *,
    index: CodeIndex,
) -> dict[str, tuple[str, ...]] | None:
    """The values a re-ask within `dataset`, publishing `family`, binds for what the
    question named (`_named_values`) in our pass's reading on `ours`, or `None` where it
    reads one of them nowhere.

    A named property `family` declares carries our pass's values. One it does not declare
    carries the codes the part's words read in `family`'s code systems (`_matches`) over
    the words that read the named value in `ours`'s. "ODA" binds DAC2a's aid type 206 and
    the CRS flow type 10 on IATI. A named property whose words `family` reads nothing
    over, or that no word of the part's variable reads in `ours`'s systems, carries
    nothing, and the dataset is not offered."""
    named = _named_values(state)
    foreign = {prop for prop in named if prop not in family.properties}
    carried = {prop: values for prop, values in named.items() if prop in family.properties}
    if not foreign:
        return carried
    asked = _matches(state.variable, ours, ours.datasets, index=index)
    theirs = _matches(state.variable, family, (dataset,), index=index)
    for prop in sorted(foreign):
        spans = [
            (match.start, match.end)
            for match in asked
            if match.code_system == prop and match.start is not None and match.end is not None
        ]
        read = [
            match
            for match in theirs
            if match.start is not None
            and match.end is not None
            and any(match.start < end and start < match.end for start, end in spans)
        ]
        if not read:
            return None
        for match in read:
            values = carried.get(match.code_system, ())
            if match.code_dcid not in values:
                carried[match.code_system] = (*values, match.code_dcid)
    return carried


def _open_defaults(
    family: IndexFamily, named: Mapping[str, Sequence[str]], *, index: CodeIndex
) -> dict[str, tuple[str, ...]]:
    """The code each code system `family` declares and the question leaves unnamed binds by
    its declared default on an open slot (`DeclaredDefault.when_open`) with no condition, as
    a re-ask's bind binds it. IATI's transaction type binds the disbursements parent."""
    defaults: dict[str, tuple[str, ...]] = {}
    for prop in sorted(family.properties - named.keys()):
        declaration = index.declarations.get(prop)
        if declaration is None:
            continue
        default = next(
            (d for d in declaration.defaults if d.when_open and not d.when_bound_under), None
        )
        if default is not None:
            defaults[prop] = (default.code,)
    return defaults


def _selected_rows(
    rows: Sequence[StatVarRow], bound: Mapping[str, Sequence[str]], *, index: CodeIndex
) -> list[StatVarRow]:
    """The rows of `rows` whose value on each property of `bound` is one of its values or
    under one (`bound_values._expand_values`). A row stating nothing on a property passes,
    as the member filter reads it (`bound_values._bound_value_filter_facts`)."""
    expanded = {
        prop: frozenset(_expand_values(index, list(values))) for prop, values in bound.items()
    }
    return [
        row
        for row in rows
        if all(
            (value := row.constraint_properties.get(prop)) is None or value in values
            for prop, values in expanded.items()
        )
    ]


def _holds(
    rows: Sequence[StatVarRow], prop: str, values: Sequence[str], *, index: CodeIndex
) -> bool:
    """Whether a row of `rows` states one of `values`, or one under it, on `prop`."""
    expanded = frozenset(_expand_values(index, list(values)))
    return any(row.constraint_properties.get(prop) in expanded for row in rows)


def _named_places(
    state: ResolveState, dataset: str, *, index: CodeIndex
) -> dict[RoleAxis, frozenset[str]] | None:
    """The places the question named on each flow axis of our pass's assignment
    (`ResolveState.elected_place_roles`), each read through its party closure within
    `dataset` (`CodeIndex.party_closure`): "aid from the UK" reads the FCDO within IATI. A
    set read as its members gives them. The side our pass reads as its whole population
    (`PlaceAssignment.whole`) stays open. `None` where the assignment places a subject, or
    where the part names places and holds no assignment."""
    assignment = state.elected_place_roles
    if assignment is None:
        return None if state.place_sets or state.party_sets else {}
    whole = None if assignment.whole is None else assignment.whole.axis
    places: dict[RoleAxis, frozenset[str]] = {}
    for key, placed in assignment.sets.items():
        if key not in _COVERAGE_ROLE_FOR_AXIS:
            return None
        axis: RoleAxis = key
        if axis == whole:
            continue
        dcids: set[str] = set()
        for place_set in placed:
            node = place_set.node
            if node is not None and (place_set.party_closure or not place_set.expands):
                dcids.update(index.party_closure(node.dcid, axis=axis, datasets=(dataset,)))
            else:
                dcids.update((*place_set.dcids("default"), *place_set.dcids("members")))
        if dcids:
            places[axis] = frozenset(dcids)
    return places


def _declared_axes(rows: Sequence[StatVarRow]) -> frozenset[RoleAxis]:
    """The flow axes a role of one of `rows` sits on."""
    return frozenset(
        axis
        for row in rows
        for role in row.observation_properties
        if (axis := axis_for_role(role)) in _COVERAGE_ROLE_FOR_AXIS
    )


def _years_held(
    state: ResolveState, rows: Sequence[StatVarRow], places: Mapping[RoleAxis, frozenset[str]]
) -> tuple[int, ...]:
    """The years of the part's requested window (`coverage_series.requested_window`) a
    series of `rows` holds at `places`, ascending, less the years a read of the window
    holds back (`CoverageIndex.years_held`). Every year it holds there for a part naming
    none."""
    coverage = state.coverage.index
    window = requested_window(state.date_request)
    held = coverage.years_held(
        variables=[row.dcid for row in rows],
        bound={_COVERAGE_ROLE_FOR_AXIS[axis]: dcids for axis, dcids in places.items()},
        include=frozenset() if window is None else window.opt_in,
    )
    first = None if window is None else window.start_year
    last = None if window is None else window.end_year
    return tuple(
        sorted(
            year
            for year in held
            if (first is None or year >= first) and (last is None or year <= last)
        )
    )


class _Measure(NamedTuple):
    """A measure partition a re-ask can elect: its label, whether it differs from the
    answer's, and its rows."""

    label: str
    differs: bool
    rows: list[StatVarRow]


def _measures(
    state: ResolveState,
    rows: Sequence[StatVarRow],
    bound: Mapping[str, Sequence[str]],
    *,
    index: CodeIndex,
) -> list[_Measure]:
    """The measure partitions of `rows` a re-ask elects, in the order it tries them: the
    answer's own (`coverage_series.elected_measure_values`) where `rows` hold it, then the
    one the measure axes' preference elects (`bound_values.elect_default_partition`), which
    a re-ask reads where the dataset holds no series of the answer's at the places named.
    DAC2a's net ODA asked within the CRS reads its gross disbursements there. A code
    `bound` holds alone on a system whose bound code names the measure names it
    (`labels.bound_code_label`), so IATI's disbursements parent reads "disbursements". Empty
    where the answer's measure is unknown; a partition with no label is left out."""
    ours = elected_measure_values(state.shape_draft, state.bindings)
    if ours is None:
        return []
    measure_index = get_measure_index()
    axes = measure_index.axes
    grouped: dict[tuple[tuple[str, str | None], ...], list[StatVarRow]] = {}
    for row in rows:
        values = tuple((axis.axis, _measure_axis_value(row, axis)) for axis in axes)
        grouped.setdefault(values, []).append(row)
    partitions = [
        MeasurePartition(values=values, members=tuple(row.dcid for row in members))
        for values, members in grouped.items()
    ]
    election = elect_default_partition(partitions, axes)
    held = partition_for_values(partitions, dict(ours.values))
    tried = [held, None if election is None else election.elected]
    measures: list[_Measure] = []
    for partition in dict.fromkeys(p for p in tried if p is not None):
        try:
            match = label_for_partition(partition, measure_index.partition_labels)
        except ValueError:
            continue
        if match is None:
            continue
        match = bound_code_label(match, bound, index=index, members=partition.members)
        label = compose_measure_label(match, measure_index.values)
        measures.append(_Measure(label, partition is not held, grouped[partition.values]))
    return measures
