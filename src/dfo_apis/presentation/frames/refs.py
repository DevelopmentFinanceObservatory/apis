from __future__ import annotations

import logging
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from typing import cast

from dfo_frame_grammar import STAT_VAR_COLUMN, UNIT_COLUMN
from dfo_frame_grammar.grammar import STAT_VAR_REF_PREFIX
from pydantic import MISSING, ValidationError

from dfo_apis.datasets.render.reporter_counts import overlapping_reporters
from dfo_apis.datasets.versions.manifests.description_steps import composed_variables
from dfo_apis.stores.dataset_records.snapshot import StoredVersion
from dfo_apis.stores.dataset_records.version_facts import FrameLineage
from dfo_data_tools.assembler.core.frame_view import dimension_columns, facet_dimension_names
from dfo_data_tools.description.records.facts import ComposedVariable, DescriptionRecord
from dfo_data_tools.description.text.steps_text import bound_entities
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.materialise.output.unit_cells import composed_unit_sides
from dfo_data_tools.platform.vocabulary.columns import (
    PROVENANCE_COLUMN,
    REPORTING_ORGANISATION_COLUMN,
)

logger = logging.getLogger(__name__)

LABEL_RESOLUTION_CAP = 300
"""Distinct stat_var/entity/provenance refs `dfo_apis.presentation.frames.labels.resolve_labels` sends to
`GraphReader.node_arcs_many` in one `load()` call. A ref beyond this cap
keeps its raw-ref fallback rather than growing the batch further -- label
resolution's own contract already allows a partial map
(`dfo_data_tools.assembler.core.ports.ResolvedFrame.labels`: "may be partial") -- so a frame
with an unusually large distinct-ref count cannot threaten this door's own
read budget (`dfo_apis.presentation.config.PRESENTATION_FRAMES_TIMEOUT_SECONDS`,
default 30s)."""


UNIT_LABEL_CAP = 100
"""Distinct unit dcid refs `dfo_apis.presentation.frames.labels.resolve_labels` adds to the same batch, after the
`LABEL_RESOLUTION_CAP` dimension refs, so unit refs cannot crowd out stat_var, entity, or
provenance labels. A unit ref is a string `unit` cell or a string side of a composed unit. A
unit ref beyond this cap keeps its raw ref."""


DESCRIPTION_LABEL_CAP = 300
"""Distinct refs a card's description labels (`graph_named_refs`), such as the variables a
step summed or chose between, that `dfo_apis.presentation.frames.labels.resolve_labels` reads in their own label read beside
the frame's, in step order (`step_named_refs`). A ref beyond this cap is worded by the label
its record kept at mint."""


# A decoded code system's column (`stat_var_<code_system>`), whose cells are code dcids.
_AXIS_COLUMN_PREFIX = f"{STAT_VAR_COLUMN}_"


# Route `spec_` family refs to `dfo_apis.presentation.frames.labels.resolve_family_labels`.
# Graph refs use other prefixes.
FAMILY_REF_PREFIX = "spec_"


# A published derived frame's spec id. Its version stores no citation.
DERIVED_SPEC_PREFIX = "ops_"


def provenance_cells(*, columns: Sequence[str], rows: Sequence[Sequence[object]]) -> frozenset[str]:
    """The provenance dcids the `provenance` column of `rows` has."""
    if PROVENANCE_COLUMN not in columns:
        return frozenset()
    index = columns.index(PROVENANCE_COLUMN)
    return frozenset(cast(str, row[index]) for row in rows if row[index] is not None)


# The `provenance` column is labelled like stat_var and entity refs. measurementMethod keeps raw
# refs. Unit dcid refs are labelled under their cap. Converted units do not need any label. A
# composed unit is labelled side by side, a string side as a unit ref and a `StatVar` side as a
# stat_var ref.
def capped_refs(
    *,
    columns: Sequence[str],
    rows: Sequence[Sequence[object]],
    leading_refs: Sequence[str] = (),
    worded: Sequence[str] = (),
    named: frozenset[str] = frozenset(),
) -> dict[str, str]:
    """The refs to label in `rows`, each mapped to the bare dcid a graph read takes: stat_var,
    entity, and provenance refs up to `LABEL_RESOLUTION_CAP`, then unit dcid refs up to
    `UNIT_LABEL_CAP`, each in row order. `leading_refs`, then the bare dcids in `worded`,
    then a composed unit's `StatVar` sides, count under the first cap ahead of the columns'
    refs, and a composed unit's string sides as unit refs. A ref in `named` is left out."""
    index_by_column = {column: position for position, column in enumerate(columns)}
    facets = facet_dimension_names()
    ref_columns = tuple(
        column
        for column in dimension_columns(columns=columns)
        if column not in facets or column == PROVENANCE_COLUMN
    )

    unit_parts: tuple[object, ...] = ()
    if UNIT_COLUMN in index_by_column:
        unit_index = index_by_column[UNIT_COLUMN]
        unit_parts = tuple(
            part
            for row in rows
            for part in composed_unit_sides(row[unit_index]) or (row[unit_index],)
        )

    # Keep frame refs as label keys. Graph calls use bare stat_var dcids. The sides of a
    # composed variable, the refs inputs' titles and steps' names word and the sides of a
    # composed unit come first, since each labels the whole card and frames have few of them.
    # A bare dcid is its key and strips to itself.
    leading = [*leading_refs, *worded]
    leading += [
        cast("Mapping[str, str]", part)["stat_var"]
        for part in unit_parts
        if isinstance(part, Mapping) and "stat_var" in part
    ]
    distinct: dict[str, str] = {
        ref: ref.removeprefix(STAT_VAR_REF_PREFIX) for ref in leading if ref not in named
    }
    for column in ref_columns:
        index = index_by_column[column]
        strip = column == STAT_VAR_COLUMN
        for row in rows:
            ref = row[index]
            if ref is None or ref in distinct or ref in named:
                continue
            distinct[cast(str, ref)] = (
                cast(str, ref).removeprefix(STAT_VAR_REF_PREFIX) if strip else cast(str, ref)
            )

    # Preserve row order when enforcing each cap. Later refs keep raw-ref fallbacks.
    capped = dict(tuple(distinct.items())[:LABEL_RESOLUTION_CAP])
    unit_refs = dict.fromkeys(
        part for part in unit_parts if isinstance(part, str) and part not in capped
    )
    capped.update((ref, ref) for ref in tuple(unit_refs)[:UNIT_LABEL_CAP])
    return capped


def described_refs(
    described: Sequence[str], *, read: Collection[str], named: Collection[str]
) -> tuple[str, ...]:
    """The bare dcids of `described` the description label read takes, in their order, up to
    `DESCRIPTION_LABEL_CAP`: each once, less those the frame's read takes (`read`) and
    those present in `named`, either bare or as a `dcid:` ref."""
    kept = dict.fromkeys(
        ref
        for ref in described
        if ref not in read and ref not in named and STAT_VAR_REF_PREFIX + ref not in named
    )
    return tuple(kept)[:DESCRIPTION_LABEL_CAP]


def _axis_positions(*, columns: Sequence[str], rows: Sequence[Sequence[object]]) -> dict[int, str]:
    """The position of each decoded `stat_var_<code_system>` column of `rows` that has a code
    cell, mapped to its code system. Empty for a frame with no breakdown cell to label, which
    then reads no code index."""
    return {
        position: column.removeprefix(_AXIS_COLUMN_PREFIX)
        for position, column in enumerate(columns)
        if column.startswith(_AXIS_COLUMN_PREFIX)
        and any(isinstance(row[position], str) for row in rows)
    }


def code_labels(
    *,
    columns: Sequence[str],
    rows: Sequence[Sequence[object]],
    index: Callable[[], CodeIndex],
) -> dict[str, str]:
    """The code index's label of each code dcid a decoded `stat_var_<code_system>` column of
    `rows` has (`dfo_apis.datasets.frames.decode`), the label the long layout's `<code_system>_label`
    writes. A breakdown cell is named so with no graph read and outside the label read's caps.
    `index` is called only when some such column has a code cell."""
    axes = _axis_positions(columns=columns, rows=rows)
    if not axes:
        return {}
    code_index = index()
    positions = [position for position, axis in axes.items() if axis in code_index.declarations]
    labels: dict[str, str] = {}
    for row in rows:
        for position in positions:
            cell = row[position]
            if (
                isinstance(cell, str)
                and cell not in labels
                and (code := code_index.code_by_dcid(cell)) is not None
            ):
                labels[cell] = code.label
    return labels


def overlapping_under(
    doc: Mapping[str, object], *, index: Callable[[], CodeIndex]
) -> frozenset[str]:
    """The overlap policy a card counts the frame `doc`'s reporting organisations under
    (`reporter_counts.overlapping_reporters`), none for a frame with no reporter column.
    `index` is called only for a frame with one."""
    if REPORTING_ORGANISATION_COLUMN not in cast("Sequence[str]", doc["columns"]):
        return frozenset()
    return overlapping_reporters(index())


def codes_by_label(
    *,
    columns: Sequence[str],
    rows: Sequence[Sequence[object]],
    index: Callable[[], CodeIndex],
) -> dict[str, dict[str, str]]:
    """For each decoded `stat_var_<code_system>` column of `rows`, each code dcid in that column by
    the code's label, for the labels no other code of the code system includes
    (`ResolvedFrame.codes_by_label`). A frame whose cells have labels has these, each naming
    one code. `index` is called only when some such column has a code cell."""
    axes = _axis_positions(columns=columns, rows=rows)
    if not axes:
        return {}
    code_index = index()
    by_label: dict[str, dict[str, str]] = {}
    for position, axis in axes.items():
        if axis not in code_index.declarations:
            continue
        held: dict[str, str] = {}
        for cell in dict.fromkeys(row[position] for row in rows):
            if not isinstance(cell, str) or (code := code_index.code_by_dcid(cell)) is None:
                continue
            carriers = [
                hit.dcid
                for hit in code_index.codes_by_text(code.label)
                if hit.code_system == axis and hit.label == code.label
            ]
            if carriers == [cell]:
                held[code.label] = cell
        if held:
            by_label[columns[position]] = held
    return by_label


def composed_of(
    record: DescriptionRecord | None, *, stored: StoredVersion
) -> Sequence[ComposedVariable]:
    """The composed variables of a computed version: its record's `computed.composed` entries,
    or for a version with no record, those in the stored lineage under `composed_stat_vars`
    (`dfo_apis.datasets.versions.manifests.description_steps.composed_variables`), which a record is built from. A
    stored list that does not read as composed variables is logged and names none, so no
    stored lineage fails a load."""
    if record is not None:
        return (record.computed.composed or []) if record.computed is not None else []
    if not isinstance(stored.facts, FrameLineage):
        return []
    try:
        return composed_variables(stored.facts.composed_stat_vars) or []
    except (KeyError, TypeError, ValidationError):
        logger.warning(
            "Stored composed_stat_vars of spec_id %s content_version %s do not read as "
            "composed variables; naming them by ref",
            stored.subject_id,
            stored.content_version,
        )
        return []


def named_refs(
    record: DescriptionRecord | None, *, composed: Sequence[ComposedVariable]
) -> Iterator[str]:
    """The `dcid:` refs of the variables a computed version names: each step's `stat_var` in
    its record and each of its `composed` entries' variable."""
    if record is not None and record.computed is not None:
        for step in record.steps or ():
            if step.stat_var is not MISSING:
                yield f"{STAT_VAR_REF_PREFIX}{step.stat_var}"
    for entry in composed:
        yield f"{STAT_VAR_REF_PREFIX}{entry.variable}"


def step_entities(record: DescriptionRecord | None) -> Iterator[str]:
    """The bare dcids of the entities a computed version's steps record on their sides or
    narrow a side to (`bound_entities`), which a two-sided step names its sides by."""
    if record is not None and record.computed is not None:
        for step in record.steps or ():
            yield from bound_entities(step)


def composed_sides(composed: Sequence[ComposedVariable]) -> list[str]:
    """The `dcid:` refs of the variables on the sides of `composed`, in entry order."""
    return [
        f"{STAT_VAR_REF_PREFIX}{ref}" for entry in composed for ref in (*entry.first, *entry.second)
    ]
