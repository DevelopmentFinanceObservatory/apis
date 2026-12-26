"""The labels a frame loads with, read from the code index, the family definitions and the graph
for `dfo_apis.presentation.frames.frame_store.LiveFrameStore.load`.

The other refs a card's description of the version labels, such as the variables a step summed
or chose between (`dfo_apis.datasets.versions.manifests.description_steps.graph_named_refs`, without dimension
values), are read in a separate label read, beside the frame's, in step order and under
their cap (`dfo_apis.presentation.frames.refs.DESCRIPTION_LABEL_CAP`), and stop at a share of the load's time
(`_DESCRIPTION_READ_SHARE`) of the time left when the read starts, so the reads after them keep
theirs. A failure or deadline in that read, or an answer that leaves refs unread past its probe
budget, costs only the refs it left unread: the frame keeps its labels and is cached, a load
once `dfo_apis.presentation.frames.frame_store.RECHECK` has passed reads only those refs again and names the computed variables afresh
from them, and a refresh keeps the labels the cached frame had for those refs alone. A ref the
read confirms the graph names nothing for is final: it is not read again, and loses any label a
refresh kept for it. A card words a ref no read labelled with the label its record kept at
mint.

A version's warnings identify the bound entities and group members with no data,
the entities omitted during conversion, and the observation groups and provenances
the registry withheld. A stored warning's message may name
none of them (`dfo_data_tools.assembler.mint.provenance.warned_refs`, `dfo_data_tools.assembler.mint.provenance.warned_provenance_refs`). The
entities, members and observation groups have no row, so their refs join the frame's label read ahead of
its refs. A provenance is named as a source citation names it (`dfo_data_tools.materialise.reads.provenance_doc.read_source_citations`):
use its catalogue row, its parent Dataset's name or the provenance's name, in that order. A card names them all by
label.

A decoded `stat_var_<code_system>` column has code dcids (`dfo_apis.datasets.frames.decode`). Each is
labelled from the code index (`code_labels`), with no graph read and outside the label read's
caps, so an observation group split by a breakdown is named by the code's label.

A computed version's rows sit under variables the graph does not have, which its record names
(`computed_labels`). A step that writes a new variable names it in `stat_var`, and the variable
takes the name of that step's output (`dfo_data_tools.description.text.steps_text.step_output_names`), each input
named by its title (`dfo_data_tools.description.text.compose.version_title`) as the card's description names it. A
variable no step names takes the name `dfo_data_tools.description.text.steps_text.composed_names` words from the
record's `computed.composed` entry, a body stored before steps named their variables. A
version with no record, before the backfill describes it or after its publish could not,
words the composed variables in its stored lineage (`composed_stat_vars`) the same way. A
variable named by neither keeps its ref. The graph read leaves out the variables the record
names and reads the variables of composed entries' sides first, so the entries' sides are
labelled in the same read. A record that arrives or changes after the first load re-reads all
the frame's labels as the first load reads them, under a fresh generation stamp. That load
re-reads the frame's other words too, so a record arriving on a frame cached without one
widens its citation read to every cited source. When its label read fails, the new record is
cached with its names over the labels the frame had, under the old stamps, and both the
record and the words are read again once `dfo_apis.presentation.frames.frame_store.RECHECK` has passed. A name keeps both of
its sides, the word between them and the members a sum leaves out within `LABEL_MAX` characters
(`dfo_data_tools.description.text.names.Name.within`), and is capitalised.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Generator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from typing import cast

from dfo_frame_grammar import STAT_VAR_COLUMN
from dfo_frame_grammar.grammar import STAT_VAR_REF_PREFIX
from pydantic import MISSING

from dfo_apis.datasets.versions.manifests.description_steps import (
    graph_named_refs,
    step_named_refs,
    title_named,
)
from dfo_apis.presentation.frames.refs import (
    FAMILY_REF_PREFIX,
    capped_refs,
    code_labels,
    composed_sides,
    described_refs,
    named_refs,
    provenance_cells,
    step_entities,
)
from dfo_apis.stores.specs.errors import (
    IdentityQuarantined,
    SpecRegistryStoreError,
    SpecRegistryUnavailable,
)
from dfo_data_tools.assembler.catalogue.limits import LABEL_MAX, joined_label
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.datacommons.graph.read_tally import tallying_reads
from dfo_data_tools.datacommons.graph.wire.arcs import label_or_self_name
from dfo_data_tools.description.records.facts import ComposedVariable, DescriptionRecord
from dfo_data_tools.description.records.steps import Step, StepInput
from dfo_data_tools.description.text.compose import version_title
from dfo_data_tools.description.text.names import Name
from dfo_data_tools.description.text.steps_text import (
    composed_names,
    input_families,
    step_output_names,
    without_left_out,
)
from dfo_data_tools.description.words.vocabulary import Vocabulary, build_vocabulary
from dfo_data_tools.description.words.world_bank import WORLD_BANK_NAMESPACE
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.code_index.views.labels import family_label
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.materialise.reads.provenance_doc import provenance_names, unnamed_provenances
from dfo_data_tools.platform.runtime.executor import submit_with_context
from dfo_data_tools.platform.telemetry.timings import phase
from dfo_data_tools.platform.vocabulary.roles import FlowFamily

logger = logging.getLogger(__name__)

_DESCRIPTION_READ_SECONDS = 10.0


_DESCRIPTION_READ_SHARE = 1 / 3
"""The description label read (`described_labels`) stops at whichever comes first: the
load's deadline, `_DESCRIPTION_READ_SECONDS` after it starts, or `_DESCRIPTION_READ_SHARE` of
the load's time left when it starts. On the default 30 s load budget (29 s after the grace)
that is 9.7 s. The Datasets description door bounds the same label read, with its source
reads, at 10 s (`datasets_api.doors.description._GRAPH_READ_SECONDS`). A join of two
64-member sums sends three serial rounds: its 128 refs in three chunk POSTs at once, one
group retry of the refs answered empty, and one round of at most `DESCRIPTION_PROBE_SLOTS`
probes, which leaves about 3 s a round on a cold graph. The anchor, World Development
Indicators and citation reads that follow keep two thirds of the load's time."""


DESCRIPTION_PROBE_SLOTS = 8
"""Description label probes in flight at once, process-wide: half the 16 workers of the graph
client's shared probe pool, so description reads can never fill it ahead of a frame's row
probes or search's. A description read takes what is free when it starts, up to all of it."""


GRAPH_BACKENDS = 2
"""The backends one graph read can span. `OriginGraphClient` gives each of its two backends a
read's whole `individual_probe_budget`, so a description read reserves this many probe slots
for each probe its budget allows."""


class ProbeSlots:
    """A process-wide count of probe slots, which description label reads reserve while they
    run and return when they end."""

    def __init__(self, slots: int) -> None:
        self._lock = threading.Lock()
        self._free = slots

    @contextmanager
    def budget(self) -> Generator[int]:
        """The `individual_probe_budget` a read takes: the free slots divided among
        `GRAPH_BACKENDS`, reserved for the block. If the result is zero, skip group
        retries and individual probes. The read fails with every empty dcid marked
        unread (`described_labels`)."""
        with self._lock:
            budget = self._free // GRAPH_BACKENDS
            self._free -= budget * GRAPH_BACKENDS
        try:
            yield budget
        finally:
            with self._lock:
                self._free += budget * GRAPH_BACKENDS


DESCRIPTION_PROBES = ProbeSlots(DESCRIPTION_PROBE_SLOTS)


DESCRIPTION_LABEL_POOL = ThreadPoolExecutor(
    max_workers=8, thread_name_prefix="frame-description-labels"
)
"""Threads, process-wide, that run a load's description label read beside the frame's own
label read (`label_refs`). A description read still queued when the frame's read ends is
cancelled and made on the load's own thread, so a busy pool delays no load beyond a serial
read."""


_PROVENANCE_NAME_POOL = ThreadPoolExecutor(
    max_workers=8, thread_name_prefix="frame-provenance-names"
)
"""Threads, process-wide, that read a load's provenance names beside its label read
(`label_refs`). A name read still queued when the label read ends is cancelled and made on
the load's own thread, so a busy pool delays no load beyond a serial read."""


def _named_by_arcs(
    arcs_by_bare: Mapping[str, Mapping[str, Sequence[str]] | None],
    bare_to_refs: Mapping[str, Sequence[str]],
) -> dict[str, str]:
    """Each ref of `bare_to_refs` labelled by the `name` arcs of its bare dcid in
    `arcs_by_bare` (`label_or_self_name`). A dcid with no name labels none of its refs."""
    labels: dict[str, str] = {}
    for bare, arcs in arcs_by_bare.items():
        label = None if arcs is None else label_or_self_name(arcs.get("name", ()), bare)
        if label is None or bare not in bare_to_refs:
            continue
        for ref in bare_to_refs[bare]:
            labels[ref] = label
    return labels


def _description_deadline(deadline: float) -> float:
    """The absolute monotonic time a description label read started now stops at
    (`_DESCRIPTION_READ_SHARE`), never after the load's `deadline`."""
    now = time.monotonic()
    share = max(0.0, deadline - now) * _DESCRIPTION_READ_SHARE
    return min(deadline, now + min(_DESCRIPTION_READ_SECONDS, share))


def _joined_within_label_max(first: str, joiner: str, second: str) -> str:
    """Two sides of a variable's name joined within `LABEL_MAX` (`joined_label`), so both
    sides and the joiner stay in the name."""
    return joined_label(first, second, joiner=f" {joiner} ")


@dataclass(frozen=True, slots=True)
class _Words:
    """A frame's labels as `resolve_labels` reads them: every label, the ref
    labels the computed variables' names were worded from, the World Development Indicators
    descriptions, whether the frame's reads succeeded, and the refs a card's description labels
    that their read left unread."""

    labels: dict[str, str]
    ref_labels: dict[str, str]
    descriptions: dict[str, str]
    resolved: bool
    unread: tuple[str, ...]


def resolve_labels(
    deps,
    doc: Mapping[str, object],
    *,
    record: DescriptionRecord | None,
    composed: Sequence[ComposedVariable],
    inputs: Sequence[DescriptionRecord],
    warned: Sequence[str],
    warned_provenances: Sequence[str],
    deadline: float,
) -> _Words:
    """Resolve the frame's ref labels (`resolve_ref_labels`), with the entities, group
    members and observation groups counted in its version's warnings (`warned`, `dfo_data_tools.assembler.mint.provenance.warned_refs`)
    under their `dcid:` refs, since what served nothing, was left out or was withheld has no
    row, the provenances they count (`warned_provenances`), and the refs
    each of `inputs` names in its title (`dfo_apis.datasets.versions.manifests.description_steps.title_named`) and the
    entities `record`'s steps record on their sides (`bound_entities`) under their bare dcids,
    and in a label read of their the other refs a card's description of `record`
    labels (`graph_named_refs` without dimension values), in step order
    (`step_named_refs`) and then by dcid, then add the name of each variable
    `record` and `composed` name (`computed_labels`), under the ref in its `stat_var` cells,
    and read the description of the World Development Indicators variable `record`
    resolved to (`world_bank_descriptions`). `_Words.resolved` says the frame's label
    reads and the World Development Indicators description read succeeded, and
    `_Words.unread` names the refs the description label read left unread."""
    worded = set(step_entities(record))
    described_refs: list[str] = []
    if record is not None:
        indexed = indexed_vocabulary(deps, labels={})
        worded = worded.union(
            *(title_named(held, index=deps.code_index, indexed=indexed) for held in inputs)
        )
        card_refs = graph_named_refs(
            record,
            inputs=inputs,
            index=deps.code_index,
            indexed=indexed,
            dimension_values=False,
        )
        order = {ref: position for position, ref in enumerate(step_named_refs(record))}
        described_refs = sorted(
            card_refs - worded, key=lambda ref: (order.get(ref, len(order)), ref)
        )
    ref_labels, resolved, unread = resolve_ref_labels(
        deps,
        doc,
        leading_refs=[*composed_sides(composed), *warned],
        worded=sorted(worded),
        described=described_refs,
        named=frozenset(named_refs(record, composed=composed)),
        warned_provenances=warned_provenances,
        deadline=deadline,
    )
    labels = {
        **ref_labels,
        **computed_labels(
            deps, record, composed=composed, inputs=inputs, labels=ref_labels, doc=doc
        ),
    }
    descriptions, described = world_bank_descriptions(deps, record, deadline=deadline)
    return _Words(
        labels=labels,
        ref_labels=ref_labels,
        descriptions=descriptions,
        resolved=resolved and described,
        unread=unread,
    )


def world_bank_descriptions(
    deps, record: DescriptionRecord | None, *, deadline: float
) -> tuple[dict[str, str], bool]:
    """The graph `description` of the one variable `record`'s definition resolved to, by
    bare dcid, when that variable is a World Development Indicators variable
    (`worldBank/`), read in one graph read that stops at the absolute monotonic
    `deadline`, and whether it succeeded. Such a description defines a card's measure
    (`dfo_data_tools.description.words.world_bank.world_bank_definition`). A computed version, a version that
    resolved to several variables and any other variable have none read. A store with no
    graph reads nothing."""
    variables = record.variables if record is not None else None
    variable = variables.variable if variables is not None else None
    if deps.graph is None or variable is None or not variable.startswith(WORLD_BANK_NAMESPACE):
        return {}, True
    try:
        arcs_by_dcid = deps.graph.node_arcs_many(
            (variable,), properties=("description",), deadline=deadline
        )
    except GraphReadError:
        logger.warning(
            "World Development Indicators description read failed for %s; "
            "serving the frame without it",
            variable,
            exc_info=True,
        )
        return {}, False
    arcs = arcs_by_dcid.get(variable)
    values = arcs.get("description", ()) if arcs is not None else ()
    return ({variable: values[0]} if values else {}), True


def resolve_ref_labels(
    deps,
    doc: Mapping[str, object],
    *,
    leading_refs: Sequence[str],
    named: frozenset[str],
    worded: Sequence[str] = (),
    described: Sequence[str] = (),
    warned_provenances: Sequence[str] = (),
    deadline: float,
) -> tuple[dict[str, str], bool, tuple[str, ...]]:
    """Resolve labels for stat_var, entity, and provenance refs, capped at 300 in row
    order, with each code dcid a decoded axis column has labelled from the code index outside
    the caps (`code_labels`), then unit dcid refs, capped at 100 in row order, with the `dcid:`
    refs of `warned_provenances` past both caps, and say whether the graph read succeeded. The
    provenance cells and `warned_provenances` are named as `label_refs` names a provenance.
    `leading_refs`, then a composed unit's `StatVar` sides, count as stat_var refs ahead of the
    columns' refs, and a composed unit's string sides as unit refs. A ref in `named` is left
    out of the read. Each bare dcid in `worded` counts under the first cap after `leading_refs`.
    A ref in `described` that is a provenance cell past the cap joins the frame's read.
    The other bare dcids in `described` that no frame ref reads and `named` omits
    are read in their order, up to `_DESCRIPTION_LABEL_CAP`, in a separate label read
    (`read_described`), whose failure leaves the frame's labels and flag as they are and
    returns the refs it left unread.
    `dcid:spec_...` family refs use stored definitions and `CodeIndex`. Other refs use one graph
    batch that stops at the absolute monotonic `deadline`. Missing readers, lookup/store
    failures, and over-cap refs remain unlabelled without failing the load. A graph failure, the
    deadline included, preserves family labels. A graph failure or a failed family definition
    read returns `False`, so `load` skips the cache.
    """
    columns = tuple(cast("Sequence[str]", doc["columns"]))
    if STAT_VAR_COLUMN not in columns:
        return {}, True, ()
    rows = tuple(cast("Sequence[Sequence[object]]", doc["rows"]))
    coded = code_labels(columns=columns, rows=rows, index=lambda: deps.code_index)
    refs = capped_refs(
        columns=columns,
        rows=rows,
        leading_refs=leading_refs,
        worded=worded,
        named=named | coded.keys(),
    )
    warned = {ref: ref.removeprefix(STAT_VAR_REF_PREFIX) for ref in warned_provenances}
    refs.update(warned)
    provenances = provenance_cells(columns=columns, rows=rows) | set(warned.values())
    read = set(refs.values())
    refs.update((ref, ref) for ref in described if ref in provenances and ref not in read)
    labels, resolved, unread = label_refs(
        deps,
        refs,
        provenances=provenances,
        deadline=deadline,
        described=described_refs(described, read=set(refs.values()), named=named | coded.keys()),
    )
    return {**labels, **coded}, resolved, unread


def computed_labels(
    deps,
    record: DescriptionRecord | None,
    *,
    composed: Sequence[ComposedVariable],
    inputs: Sequence[DescriptionRecord],
    labels: Mapping[str, str],
    doc: Mapping[str, object],
) -> dict[str, str]:
    """The label of each variable a computed version names, by `dcid:` ref: the name of
    the output of the step of its record whose `stat_var` it is, else the name its
    `composed` entry (`_composed`) words from the sides' `labels`. The step names read a
    vocabulary of `labels` and this store's indexes (`indexed_vocabulary`), in which each of
    `inputs` is named by its title (`dfo_data_tools.description.text.compose.version_title`), as a card's
    description names it. A name fits `LABEL_MAX` characters by shortening the labels of the
    inputs in it (`dfo_data_tools.description.text.names.Name.within`), so both sides of a
    comparison and the members a sum leaves out stay in it, and is capitalised. The members a
    later sum leaves out of a variable a step made follow its name. A variable the frame `doc` has from its inputs, whose values a step summed
    without members it names, says so (`_labels_without`). A dataset version names nothing."""
    steps = record.steps if record is not None and record.computed is not None else None
    if not composed and not steps:
        return {}
    bare_labels = {ref.removeprefix(STAT_VAR_REF_PREFIX): label for ref, label in labels.items()}
    names = composed_names(composed, bare_labels, join=_joined_within_label_max)
    without: dict[str, str] = {}
    if steps:
        by_id = {step.id: step for step in steps}
        families = _step_families(steps, inputs)
        vocabulary = indexed_vocabulary(deps, labels=bare_labels)
        titles = {
            held.id: title
            for held in inputs
            if (title := version_title(held, vocabulary)) is not None
        }
        if titles:
            vocabulary = indexed_vocabulary(deps, labels=bare_labels | titles)
        room = _name_room(doc)
        by_step = step_output_names(steps, vocabulary, families=input_families(inputs))
        made = {
            step.stat_var: by_step[step.id]
            for step in steps
            if step.stat_var is not MISSING and step.id in by_step
        }
        # Both sides of a join leave the same members out of a variable they share.
        through_of = {
            ref.removeprefix(STAT_VAR_REF_PREFIX): (source, through)
            for ref, source, through in _kept_variables(steps[-1], by_id=by_id, resolved={})
            if source in by_id
        }
        for variable, (source, through) in through_of.items():
            if variable in made:
                made[variable] = _without_members(
                    made[variable], through, vocabulary, family=families.get(source)
                )
        names.update((variable, _fitted(name, room)) for variable, name in made.items())
        without = _labels_without(
            steps, inputs=inputs, labels=labels, vocabulary=vocabulary, doc=doc, room=room
        )
    return without | {
        f"{STAT_VAR_REF_PREFIX}{variable}": (name[:1].upper() + name[1:])[:LABEL_MAX]
        for variable, name in names.items()
    }


_JOINED_LABEL_ROOM = 40
"""The characters of `LABEL_MAX` a name that says who is left out keeps free in a frame of
several variables. A chart of one joins an observation group's place labels to its variable's
and shortens the longest of them from its end
(`dfo_data_tools.assembler.mint.builders.build_line_chart`), where the members left out are."""


def _name_room(doc: Mapping[str, object]) -> int:
    """The characters a name that says who is left out may take in the frame `doc`."""
    return LABEL_MAX - (_JOINED_LABEL_ROOM if len(_variables(doc)) > 1 else 0)


def _fitted(name: Name, room: int) -> str:
    return name.within(room if name.omits else LABEL_MAX)


def _variables(doc: Mapping[str, object]) -> set[object]:
    """The distinct `stat_var` cells of the frame `doc`."""
    columns = cast("Sequence[str]", doc["columns"])
    if STAT_VAR_COLUMN not in columns:
        return set()
    cell = columns.index(STAT_VAR_COLUMN)
    return {row[cell] for row in cast("Sequence[Sequence[object]]", doc["rows"])}


def _labels_without(
    steps: Sequence[Step],
    *,
    inputs: Sequence[DescriptionRecord],
    labels: Mapping[str, str],
    vocabulary: Vocabulary,
    doc: Mapping[str, object],
    room: int,
) -> dict[str, str]:
    """The label of each variable of the frame `doc` whose values `steps` summed without members
    they name (`without_left_out`) in at most `room` characters, by its ref, and the variable's
    own label by its bare dcid, which names the inputs those sums read. A `join`'s frame has the
    variables of both its sides, told apart by the variable each side's input resolved to, or by
    the input's own id for one read summed over several, whose cells name its definition. The
    two sides of a join leave the same members out of a variable both have
    (`dfo_analysis_engine.run.checked_calls`), so either names it."""
    by_id = {step.id: step for step in steps}
    families = input_families(inputs)
    resolved = {
        held.id: held.variables.variable
        for held in inputs
        if held.variables is not None and held.variables.variable is not None
    }

    present = _variables(doc)
    kept = [
        one
        for one in _kept_variables(steps[-1], by_id=by_id, resolved=resolved)
        if one[1] not in by_id
    ]
    without: dict[str, str] = {}
    for ref, label in labels.items():
        if ref not in present:
            continue
        # A frame of one input's rows has its variables alone, whether or not it resolved to one.
        matched = next((one for one in kept if one[0] == ref or len(kept) == 1), None)
        if matched is None:
            continue
        _, version, through = matched
        name = _without_members(Name.of(label), through, vocabulary, family=families.get(version))
        if name.omits:
            without |= {ref: name.within(room), ref.removeprefix(STAT_VAR_REF_PREFIX): label}
    return without


def _kept_variables(
    step: Step, *, by_id: Mapping[str, Step], resolved: Mapping[str, str]
) -> list[tuple[str, str, list[Step]]]:
    """Each variable `step`'s rows have: its `stat_var` cell, the id of the version it was read
    from, by the variable `resolved` gives that version, or of the step of `by_id` that made it,
    and the steps after that which kept it."""
    if step.stat_var is not MISSING:
        return [(f"{STAT_VAR_REF_PREFIX}{step.stat_var}", step.id, [])]
    sources = [step.input] if step.input is not MISSING else list(_step_inputs(step).values())
    found: list[tuple[str, str, list[Step]]] = []
    for source in sources:
        if isinstance(source, str):
            found += [
                (ref, id, [*through, step])
                for ref, id, through in _kept_variables(
                    by_id[source], by_id=by_id, resolved=resolved
                )
            ]
        else:
            variable = resolved.get(source.id, source.id)
            found.append((f"{STAT_VAR_REF_PREFIX}{variable}", source.id, [step]))
    return found


def _step_families(
    steps: Sequence[Step], inputs: Sequence[DescriptionRecord]
) -> dict[str, FlowFamily]:
    """The flow family of what each step reads, by step id, traced to a version of `inputs`
    through steps of one input. A step of two has none."""
    families = input_families(inputs)
    for step in steps:
        if step.input is MISSING:
            continue
        family = families.get(step.input if isinstance(step.input, str) else step.input.id)
        if family is not None:
            families[step.id] = family
    return families


def _without_members(
    name: Name, through: Sequence[Step], vocabulary: Vocabulary, *, family: FlowFamily | None
) -> Name:
    """`name` followed by the members each step of `through` leaves out of its sum."""
    for step in through:
        name = without_left_out(name, step, vocabulary, family=family)
    return name


def _step_inputs(step: Step) -> Mapping[str, StepInput]:
    return step.inputs if step.inputs is not MISSING else {}


def indexed_vocabulary(deps, *, labels: Mapping[str, str]) -> Vocabulary:
    """`labels` and this store's indexes as a vocabulary, whose revision nothing reads."""
    return build_vocabulary(
        index=deps.code_index,
        measure_index=deps.measure_index,
        labels=labels,
        sources={},
        graph_generation=None,
        catalogue_build=None,
    )


def label_refs(
    deps,
    refs: Mapping[str, str],
    *,
    provenances: frozenset[str],
    deadline: float,
    described: Sequence[str] = (),
) -> tuple[dict[str, str], bool, tuple[str, ...]]:
    """Label `refs`, a map from each ref to its bare dcid, and `described`, bare dcids a
    card's description labels, and say whether every read of `refs` succeeded, as
    `resolve_labels` describes, and which refs of `described` the reads of them left
    unread (`read_described`), all of them when a read of `refs` failed. A ref whose bare
    dcid is in `provenances` is named by `dfo_data_tools.materialise.reads.provenance_doc.provenance_names`,
    timed as the call's `provenance_names` phase, and a family ref by its stored
    definition. Every other graph ref of `refs` is labelled by one `node_arcs_many` of
    `name`. `described` uses separate label reads (`read_described`), which stop
    at a share of the time left when they start, so they leave the load's later reads
    their time. When several read the graph, the name read and the
    description reads run beside the label read, so neither adds a serial step. When a
    read of `refs` fails, the load gives up the description reads: one still queued is
    cancelled and one running is not waited for."""
    catalogue = current_catalogue()
    family_refs: dict[str, str] = {}
    provenance_refs: dict[str, list[str]] = {}
    graph_bare_to_refs: dict[str, list[str]] = {}
    for ref, bare in refs.items():
        if bare.startswith(FAMILY_REF_PREFIX):
            family_refs[ref] = bare
        elif bare in provenances:
            provenance_refs.setdefault(bare, []).append(ref)
        else:
            graph_bare_to_refs.setdefault(bare, []).append(ref)
    graph = deps.graph
    labels: dict[str, str] = {}
    family_read_ok = True
    if family_refs:
        family_labels, family_read_ok = resolve_family_labels(deps, family_refs)
        labels.update(family_labels)

    if graph is None:
        described_labels, unread = (
            read_described(deps, described, deadline=deadline)
            if family_read_ok
            else ({}, tuple(described))
        )
        return {**described_labels, **labels}, family_read_ok, unread

    unlisted = unnamed_provenances(list(provenance_refs), catalogue=catalogue)

    def name_provenances() -> tuple[dict[str, str], bool]:
        with phase("provenance_names"):
            return provenance_names(
                graph,
                list(provenance_refs),
                catalogue=catalogue,
                deadline=deadline,
                unlisted=unlisted,
            )

    beside = (
        submit_with_context(
            DESCRIPTION_LABEL_POOL, read_described, deps, described, deadline=deadline
        )
        if described and family_read_ok and (graph_bare_to_refs or provenance_refs)
        else None
    )
    if graph_bare_to_refs and unlisted:
        named = submit_with_context(_PROVENANCE_NAME_POOL, name_provenances)
        graph_labels, read_ok = read_graph_labels(graph, graph_bare_to_refs, deadline)
        # A name read still queued behind other loads' runs here instead.
        names, named_ok = name_provenances() if named.cancel() else named.result()
    else:
        graph_labels, read_ok = read_graph_labels(graph, graph_bare_to_refs, deadline)
        names, named_ok = name_provenances() if provenance_refs else ({}, True)
    refs_ok = family_read_ok and read_ok and named_ok
    described_labels: dict[str, str] = {}
    unread = () if refs_ok else tuple(described)
    if not refs_ok:
        # The load is not cached, so it neither waits for nor starts the description reads.
        if beside is not None:
            beside.cancel()
    elif beside is not None:
        # A description read still queued behind other loads' runs here instead.
        described_labels, unread = (
            read_described(deps, described, deadline=deadline)
            if beside.cancel()
            else beside.result()
        )
    elif described:
        described_labels, unread = read_described(deps, described, deadline=deadline)
    labels = {**described_labels, **labels, **graph_labels}
    labels.update((ref, name) for bare, name in names.items() for ref in provenance_refs[bare])
    return labels, refs_ok, unread


def read_described(
    deps, described: Sequence[str], *, deadline: float
) -> tuple[dict[str, str], tuple[str, ...]]:
    """Label `described`, refs a card's description labels: its family refs from one
    definition read (`resolve_family_labels`) and its other refs by their bare dcids
    (`described_labels`), a read that stops at `_description_deadline` of the load's
    `deadline`, taken when this read starts. Returns the labels and, in `described`'s
    order, the refs left unread: every family ref when the definition read failed, every
    graph ref when the graph read failed, and else each graph ref the graph read answered
    empty without confirming it. A ref whose empty answer the read confirmed has no name
    and is not unread."""
    if not described:
        return {}, ()
    family = {ref: ref for ref in described if ref.startswith(FAMILY_REF_PREFIX)}
    graph_refs = [ref for ref in described if ref not in family]
    labels: dict[str, str] = {}
    unread: set[str] = set()
    if family:
        family_labels, family_ok = resolve_family_labels(deps, family)
        labels.update(family_labels)
        if not family_ok:
            unread.update(family)
    if deps.graph is not None and graph_refs:
        graph_labels, graph_unread = described_labels(
            deps.graph, graph_refs, _description_deadline(deadline)
        )
        labels.update(graph_labels)
        unread.update(graph_unread)
    return labels, tuple(ref for ref in described if ref in unread)


def read_graph_labels(
    graph: GraphReader, bare_to_refs: Mapping[str, list[str]], deadline: float
) -> tuple[dict[str, str], bool]:
    """Each ref of `bare_to_refs` labelled from one `node_arcs_many` of its bare dcid's
    `name`, and whether the read succeeded."""
    if not bare_to_refs:
        return {}, True
    try:
        arcs_by_bare = graph.node_arcs_many(
            list(bare_to_refs), properties=("name",), deadline=deadline
        )
    except GraphReadError:
        return {}, False
    return _named_by_arcs(arcs_by_bare, bare_to_refs), True


def described_labels(
    graph: GraphReader, dcids: Sequence[str], deadline: float
) -> tuple[dict[str, str], frozenset[str]]:
    """Each of `dcids`, refs a card's description labels, labelled by its bare dcid from
    one `node_arcs_many` of `name` that stops at `deadline`, and the dcids the read left
    unread. The read probes as many refs alone as the probe slots free when it starts
    allow (`DESCRIPTION_PROBES`). A failed read, the deadline included, labels none and
    leaves every dcid unread. A read that answers some dcids without confirming their
    empty answers, past its probe budget, leaves those unread
    (`dfo_data_tools.datacommons.graph.read_tally.note_unread`), since a cold graph can answer a named dcid empty;
    a dcid whose empty answer it confirmed has no name and is read. The read's wall time,
    its dcid count, its requests, its probes and its unread dcids are logged at INFO,
    whether it succeeded or not, each also a field of the record (`label_read_ok`,
    `label_refs`, `label_requests`, `label_probes`, `label_unread`)."""
    if not dcids:
        return {}, frozenset()
    started = time.monotonic()
    read_ok = False
    with tallying_reads() as tally, DESCRIPTION_PROBES.budget() as budget:
        try:
            arcs_by_bare = graph.node_arcs_many(
                list(dcids),
                properties=("name",),
                individual_probe_budget=budget,
                deadline=deadline,
            )
            read_ok = True
        except GraphReadError:
            unread = frozenset(dcids)
            return {}, unread
        finally:
            requests = sum(reads.requests for reads in tally.by_phase().values())
            if read_ok:
                unread = tally.unread.intersection(dcids)
            read_ok = read_ok and not unread
            logger.info(
                "Description label read of %d refs %s in %.0f ms with %d requests, "
                "%d probes and %d unread",
                len(dcids),
                "answered" if read_ok else "failed",
                (time.monotonic() - started) * 1000,
                requests,
                tally.probes,
                len(unread),
                extra={
                    "label_read_ok": read_ok,
                    "label_refs": len(dcids),
                    "label_requests": requests,
                    "label_probes": tally.probes,
                    "label_unread": len(unread),
                },
            )
    return _named_by_arcs(arcs_by_bare, {dcid: [dcid] for dcid in dcids}), unread


def resolve_family_labels(deps, family_refs: Mapping[str, str]) -> tuple[dict[str, str], bool]:
    """Label family refs with one batched definition read and `family_label`, and say
    whether the read succeeded. Missing readers, definitions, or code-index labels omit the
    label without failing the load. A quarantined identity omits every label and counts as
    a successful read. An unavailable or failing registry returns `False`.
    """
    if deps.spec_reader is None:
        return {}, True
    spec_ids = tuple(dict.fromkeys(family_refs.values()))
    try:
        stored_by_id = deps.spec_reader.read_definitions(spec_ids)
    except IdentityQuarantined:
        return {}, True
    except (SpecRegistryUnavailable, SpecRegistryStoreError):
        return {}, False

    labels: dict[str, str] = {}
    for ref, spec_id in family_refs.items():
        stored = stored_by_id.get(spec_id)
        if stored is None:
            continue
        label = family_label(
            stored.identity, index=deps.code_index, measure_index=deps.measure_index
        )
        if label is not None:
            labels[ref] = label
    return labels, True
