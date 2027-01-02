from __future__ import annotations

import logging
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from typing import cast

from dfo_frame_grammar import STAT_VAR_COLUMN, UNIT_COLUMN
from dfo_frame_grammar.grammar import STAT_VAR_REF_PREFIX
from pydantic import MISSING, ValidationError

from dfo_apis.datasets.render.reporter_counts import overlapping_reporters
from dfo_apis.datasets.versions.manifests.description_steps import composed_variables
from dfo_apis.stores.database.version_facts import FrameLineage
from dfo_apis.stores.dataset_records.snapshot import StoredVersion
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
"""Caps the graph batch so a frame with many refs cannot use up the read budget. Refs past it keep
their raw ref.
"""


UNIT_LABEL_CAP = 100
"""Read after the dimension refs, so unit refs cannot crowd them out."""


DESCRIPTION_LABEL_CAP = 300
"""A ref past this cap is worded by the label kept at mint."""


_AXIS_COLUMN_PREFIX = f"{STAT_VAR_COLUMN}_"


FAMILY_REF_PREFIX = "spec_"


# A published derived frame's spec id. Its version stores no citation.
DERIVED_SPEC_PREFIX = "ops_"


def provenance_cells(*, columns: Sequence[str], rows: Sequence[Sequence[object]]) -> frozenset[str]:
    if PROVENANCE_COLUMN not in columns:
        return frozenset()
    index = columns.index(PROVENANCE_COLUMN)
    return frozenset(cast(str, row[index]) for row in rows if row[index] is not None)


# measurementMethod keeps raw refs.
def capped_refs(
    *,
    columns: Sequence[str],
    rows: Sequence[Sequence[object]],
    leading_refs: Sequence[str] = (),
    worded: Sequence[str] = (),
    named: frozenset[str] = frozenset(),
) -> dict[str, str]:
    """Refs to label, each mapped to its bare dcid, in row order within the caps."""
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

    # Refs that label the whole card come first, since frames have few of them.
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

    # Preserve row order when enforcing each cap.
    capped = dict(tuple(distinct.items())[:LABEL_RESOLUTION_CAP])
    unit_refs = dict.fromkeys(
        part for part in unit_parts if isinstance(part, str) and part not in capped
    )
    capped.update((ref, ref) for ref in tuple(unit_refs)[:UNIT_LABEL_CAP])
    return capped


def described_refs(
    described: Sequence[str], *, read: Collection[str], named: Collection[str]
) -> tuple[str, ...]:
    kept = dict.fromkeys(
        ref
        for ref in described
        if ref not in read and ref not in named and STAT_VAR_REF_PREFIX + ref not in named
    )
    return tuple(kept)[:DESCRIPTION_LABEL_CAP]


def _axis_positions(*, columns: Sequence[str], rows: Sequence[Sequence[object]]) -> dict[int, str]:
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
    """`index` is called only when some column has a code cell."""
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
    """`index` is called only for a frame with a reporter column."""
    if REPORTING_ORGANISATION_COLUMN not in cast("Sequence[str]", doc["columns"]):
        return frozenset()
    return overlapping_reporters(index())


def codes_by_label(
    *,
    columns: Sequence[str],
    rows: Sequence[Sequence[object]],
    index: Callable[[], CodeIndex],
) -> dict[str, dict[str, str]]:
    """Only labels that name one code in the code system."""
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
    """A stored list that does not read is logged and names none, so stored lineage never fails a
    load.
    """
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
    if record is not None and record.computed is not None:
        for step in record.steps or ():
            if step.stat_var is not MISSING:
                yield f"{STAT_VAR_REF_PREFIX}{step.stat_var}"
    for entry in composed:
        yield f"{STAT_VAR_REF_PREFIX}{entry.variable}"


def step_entities(record: DescriptionRecord | None) -> Iterator[str]:
    """A two-sided step names its sides by these."""
    if record is not None and record.computed is not None:
        for step in record.steps or ():
            yield from bound_entities(step)


def composed_sides(composed: Sequence[ComposedVariable]) -> list[str]:
    return [
        f"{STAT_VAR_REF_PREFIX}{ref}" for entry in composed for ref in (*entry.first, *entry.second)
    ]
