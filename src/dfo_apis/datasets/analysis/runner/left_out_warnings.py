"""The `leave_out_notes` warnings of an analysis answer: for each sum that leaves members out,
what its reader must know, in the words of the sum's method text.

The words come from the steps the frame's description stores (`planning.described_steps`), the
code index, which names every code and party, and the flow family of each root, so a run words
them with no read. They are part of the answer body, so a stored answer has them. The run
warning row beside the recipe leaves them out: it holds the reporter warnings, which a read
judges again under its overlap policy, and the description states these from the steps.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

from dfo_frame_grammar import Frame

from dfo_analysis_engine.vocabulary.time_grain import distinct_time_grains
from dfo_apis.datasets.analysis.runner.requests import ResolvedRoot
from dfo_apis.datasets.wire.models.manifest import WarningModel
from dfo_apis.datasets.wire.warnings import DATASETS_WARNING_CATALOGUE, LEAVE_OUT_NOTES
from dfo_data_tools.description.records.steps import Step
from dfo_data_tools.description.text.steps_text import left_out_texts
from dfo_data_tools.description.words.vocabulary import build_vocabulary
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_measure_index


def left_out_warnings(
    steps: Sequence[Step] | None,
    roots: Sequence[ResolvedRoot],
    *,
    frame: Frame,
    codes: CodeIndex | None,
) -> tuple[WarningModel, ...]:
    """One warning for each sum of `steps`, the steps of `frame`, that leaves members out and has
    a note, a text two sums share stated once. `roots` are the roots the steps retrieve. Empty
    for a frame published without steps, whose description states none either, and with no code
    index."""
    if codes is None or not any(
        step.op == "aggregate" and isinstance(step.params, dict) and step.params.get("leave_out")
        for step in steps or ()
    ):
        return ()
    assert steps is not None
    vocabulary = build_vocabulary(
        index=codes,
        measure_index=get_measure_index(),
        labels={dcid: row.label for dcid, row in codes.parties.items() if row.label is not None},
        sources={},
        graph_generation=None,
        catalogue_build=None,
    )
    families = {
        root.dataset.spec_id: family
        for root in roots
        if root.flow_family is not None and (family := root.flow_family()) is not None
    }
    # A span counts at the grain of its ends, as the description's own grain does.
    periods = cast("list[str]", frame.table.column("time_period").unique().to_pylist())
    grains = distinct_time_grains(periods)
    texts = left_out_texts(
        steps,
        vocabulary,
        grain=grains[0] if len(grains) == 1 else None,
        families=families,
    )
    _title, _detail, severity = DATASETS_WARNING_CATALOGUE[LEAVE_OUT_NOTES]
    return tuple(
        WarningModel(code=LEAVE_OUT_NOTES, severity=severity, message=text)
        for text in dict.fromkeys(texts)
    )
