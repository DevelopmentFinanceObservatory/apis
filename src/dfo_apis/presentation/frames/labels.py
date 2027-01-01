"""The labels a frame loads with, read from the code index, family definitions and the graph.

Description refs are read separately, beside the frame's read and on a share of its time, so their
failure costs only the refs left unread, which a later load reads again. A ref confirmed nameless is
not read again. A card words an unlabelled ref with the label kept at mint.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Collection, Generator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from typing import cast

from dfo_frame_grammar import STAT_VAR_COLUMN
from dfo_frame_grammar.grammar import STAT_VAR_REF_PREFIX
from pydantic import MISSING

from dfo_apis.datasets.analysis.builds.variable_names import (
    as_label,
    joined_within_label_max,
    step_names,
)
from dfo_apis.datasets.versions.manifests.description_steps import (
    graph_named_refs,
    step_named_refs,
    title_named,
)
from dfo_apis.datasets.versions.manifests.member_names import known_labels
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
from dfo_data_tools.assembler.catalogue.limits import LABEL_MAX
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.datacommons.graph.read_tally import tallying_reads
from dfo_data_tools.datacommons.graph.wire.arcs import label_or_self_name
from dfo_data_tools.description.records.facts import ComposedVariable, DescriptionRecord
from dfo_data_tools.description.records.steps import Step, VersionRef
from dfo_data_tools.description.text.compose import version_title
from dfo_data_tools.description.text.names import Name
from dfo_data_tools.description.text.steps_text import (
    Lead,
    composed_names,
    input_families,
    led_name,
    names_apart,
    row_sources,
    summed_family,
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
"""The description label read stops at this share of the load's remaining time, or after
`_DESCRIPTION_READ_SECONDS`, so the anchor, World Bank description and citation reads keep the rest.
"""


DESCRIPTION_PROBE_SLOTS = 8
"""Half the graph client's shared 16-worker probe pool, so description reads never fill it ahead of
row probes or search.
"""


GRAPH_BACKENDS = 2
"""`OriginGraphClient` gives each of its two backends a read's whole probe budget."""


class ProbeSlots:
    def __init__(self, slots: int) -> None:
        self._lock = threading.Lock()
        self._free = slots

    @contextmanager
    def budget(self) -> Generator[int]:
        """Free slots divided among `GRAPH_BACKENDS`. At zero, group retries and probes are skipped
        and every empty dcid is marked unread.
        """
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
"""A read still queued when the frame's read ends is cancelled and made on the load's thread, so a
busy pool delays no load.
"""


_PROVENANCE_NAME_POOL = ThreadPoolExecutor(
    max_workers=8, thread_name_prefix="frame-provenance-names"
)


def _named_by_arcs(
    arcs_by_bare: Mapping[str, Mapping[str, Sequence[str]] | None],
    bare_to_refs: Mapping[str, Sequence[str]],
) -> dict[str, str]:
    """A dcid with no name labels none of its refs."""
    labels: dict[str, str] = {}
    for bare, arcs in arcs_by_bare.items():
        label = None if arcs is None else label_or_self_name(arcs.get("name", ()), bare)
        if label is None or bare not in bare_to_refs:
            continue
        for ref in bare_to_refs[bare]:
            labels[ref] = label
    return labels


def _description_deadline(deadline: float) -> float:
    """Never after the load's `deadline`."""
    now = time.monotonic()
    share = max(0.0, deadline - now) * _DESCRIPTION_READ_SHARE
    return min(deadline, now + min(_DESCRIPTION_READ_SECONDS, share))


@dataclass(frozen=True, slots=True)
class _Words:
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
    """`resolved` says the frame's label reads and the World Bank description read succeeded;
    `unread` names refs the description read left.
    """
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
            deps,
            record,
            composed=composed,
            inputs=inputs,
            labels=ref_labels,
            variables=row_variables(doc),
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
    """The graph `description` of the one World Development Indicators (`worldBank/`) variable that
    `record` resolved to, which defines a card's measure, and whether the read succeeded.
    """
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
    """Labels for a frame's refs within their caps, whether the graph read succeeded, and the
    `described` refs left unread.

    A missing reader, a failed lookup or an over-cap ref leaves a ref unlabelled without failing the
    load. A failed graph or family definition read returns `False`, so `load` skips the cache.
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
    known = known_labels(labels, worded, index=deps.code_index) if worded else {}
    return {**labels, **known, **coded}, resolved, unread


def row_variables(doc: Mapping[str, object]) -> frozenset[str]:
    columns = tuple(cast("Sequence[str]", doc["columns"]))
    if STAT_VAR_COLUMN not in columns:
        return frozenset()
    at = columns.index(STAT_VAR_COLUMN)
    cells = (row[at] for row in cast("Sequence[Sequence[object]]", doc["rows"]))
    return frozenset(cell for cell in cells if isinstance(cell, str))


def computed_labels(
    deps,
    record: DescriptionRecord | None,
    *,
    composed: Sequence[ComposedVariable],
    inputs: Sequence[DescriptionRecord],
    labels: Mapping[str, str],
    variables: Collection[str],
) -> dict[str, str]:
    """The label of each variable a computed version names, by `dcid:` ref.

    A growth, rank or exclusion label of a variable the version did not write goes under its `dcid:`
    ref alone, so the bare dcid keeps the variable's label for sentences naming what was read.
    """
    steps = record.steps if record is not None and record.computed is not None else None
    if not composed and not steps:
        return {}
    bare_labels = {ref.removeprefix(STAT_VAR_REF_PREFIX): label for ref, label in labels.items()}
    names: dict[str, Name | str] = {
        **composed_names(composed, bare_labels, join=joined_within_label_max)
    }
    if steps:
        vocabulary = indexed_vocabulary(deps, labels=bare_labels)
        titles = {
            held.id: title
            for held in inputs
            if (title := version_title(held, vocabulary)) is not None
        }
        if titles:
            vocabulary = indexed_vocabulary(deps, labels=bare_labels | titles)
        families = input_families(inputs)
        by_id = {step.id: step for step in steps}
        by_step = step_names(steps, vocabulary, families=families)
        sources = row_sources(steps)
        leads: dict[str, set[tuple[Lead, ...]]] = {}
        for step, over in sources:
            leads.setdefault(step.id, set()).add(over)
        names.update(
            (
                step.stat_var,
                led_name(
                    by_step[step.id],
                    _one(leads.get(step.id, ())),
                    vocabulary,
                    family=summed_family(step, by_id, families),
                ),
            )
            for step in steps
            if step.stat_var is not MISSING and step.id in by_step
        )
    several = len(variables) > 1
    labelled = {variable: as_label(name, several=several) for variable, name in names.items()}
    own: dict[str, str] = {}
    if steps:
        written = {step.stat_var: step.id for step in steps if step.stat_var is not MISSING}
        by_a_step = {ref: label for ref, label in labelled.items() if ref in written}
        for ref in sorted(set(variables) & labels.keys()):
            bare = ref.removeprefix(STAT_VAR_REF_PREFIX)
            over, family = _leads_of(bare, sources, inputs=inputs)
            if bare not in labelled and over:
                own[bare] = labels[ref]
                by_a_step[bare] = as_label(
                    led_name(labels[ref], over, vocabulary, family=family), several=several
                )
        labelled |= names_apart(
            by_a_step, steps=steps, written=written, vocabulary=vocabulary, limit=LABEL_MAX
        )
    return own | {f"{STAT_VAR_REF_PREFIX}{variable}": label for variable, label in labelled.items()}


def _leads_of(
    variable: str,
    sources: Sequence[tuple[Step, tuple[Lead, ...]]],
    *,
    inputs: Sequence[DescriptionRecord],
) -> tuple[tuple[Lead, ...], FlowFamily | None]:
    """What the values under `variable` are of it and their flow family, or none where the sources
    that count differ.
    """
    read = [(step.input.id, leads) for step, leads in sources if isinstance(step.input, VersionRef)]
    if len({leads for _, leads in read}) > 1 and variable.startswith("spec_"):
        read = [each for each in read if each[0] == variable.partition(".")[0]]
    elif len({leads for _, leads in read}) > 1:
        others = {
            held.id
            for held in inputs
            if held.variables is not None and held.variables.variable not in (None, variable)
        }
        read = [each for each in read if each[0] not in others]
    families = {input_families(inputs).get(version) for version, _ in read}
    return _one({leads for _, leads in read}), families.pop() if len(families) == 1 else None


def _one(leads: Collection[tuple[Lead, ...]]) -> tuple[Lead, ...]:
    return next(iter(leads)) if len(leads) == 1 else ()


def indexed_vocabulary(deps, *, labels: Mapping[str, str]) -> Vocabulary:
    """Nothing reads the vocabulary's revision."""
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
    """Label `refs` and `described`, returning whether every read of `refs` succeeded and which
    `described` refs were left unread.

    `described` is read on a share of the time left and given up when a read of `refs` fails.
    """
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
            names, lost = provenance_names(
                graph,
                list(provenance_refs),
                catalogue=catalogue,
                deadline=deadline,
                unlisted=unlisted,
            )
            return names, lost is None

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
    """Returns labels and the refs left unread. A ref whose empty answer was confirmed has no name
    and is not unread.
    """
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
    """Labels for `dcids` and those left unread.

    A cold graph can answer a named dcid empty, so an unconfirmed empty answer stays unread; a
    confirmed one has no name.
    """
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
    """A quarantined identity omits every label and counts as success; an unavailable or failing
    registry returns `False`.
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
