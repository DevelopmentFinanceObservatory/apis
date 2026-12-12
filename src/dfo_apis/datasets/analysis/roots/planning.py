from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from dfo_frame_grammar.grammar import TIME_PERIOD_COLUMN

from dfo_apis.datasets.analysis.roots.recorded import _data_artifact
from dfo_apis.datasets.analysis.runner.requests import (
    STAT_VAR_PREFIX,
    STAT_VAR_WORD,
    PinnedFileReplaced,
    RootPin,
)
from dfo_apis.datasets.frames.groupby import selected_contributors
from dfo_apis.datasets.wire.models.manifest import Manifest
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import summable_axes


def implied_groupby(
    stat_vars: Sequence[str],
    *,
    path_words: frozenset[str],
    code_index: CodeIndex,
    codes: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any] | None:
    """The `groupby` a root read with no stated one is read with, from the statistical variables with data
    in its version, `stat_vars` as bare dcids (`LiveRootSource._contributing`), and the words
    the steps over it name: none when the words name `stat_var` or there are fewer than two
    statistical variables, else `{by, op: "sum"}`, `by` `time_period` and the summable axes those statistical variables
    decode (`dfo_data_tools.indexes.code_index` declarations) that the words name, as the axis or as its
    `stat_var_<axis>` column, sorted as `mint_options` sorts a stated `by`: the groupby a
    caller following the refusal's summed read states. The datasets door sums every other
    summable axis away, and `stat_var` with them (conformance C120).

    `codes`, the code dcids the filters over the root keep on each axis
    (`analysis.PlannedRoot`), becomes the groupby's `codes` on each axis `by` keeps, sorted and
    each once as `GroupbyOptions` has them, so the sum reads only the statistical variables whose rows
    those filters keep (conformance C120b); a groupby keeping none of their axes has none, and
    neither has one selecting none of `stat_vars` (`selected_contributors`), whose sum would be
    empty where the filter over the unselected sum lists the values its column has
    (`unmatched_breakdown_values`)."""
    if STAT_VAR_WORD in path_words:
        return None
    if len(stat_vars) < 2:
        return None
    summable = summable_axes(code_index.declarations)
    axes: set[str] = set()
    for dcid in stat_vars:
        if (row := code_index.statvar_by_dcid(dcid)) is not None:
            axes.update(summable.intersection(row.constraint_properties))
    named = {word.removeprefix(STAT_VAR_PREFIX) for word in path_words} & axes
    groupby: dict[str, Any] = {"by": sorted({TIME_PERIOD_COLUMN, *named}), "op": "sum"}
    selected = {axis: sorted(set(kept)) for axis, kept in (codes or {}).items() if axis in named}
    if selected and selected_contributors(stat_vars, index=code_index, codes=selected):
        groupby["codes"] = dict(sorted(selected.items()))
    return groupby


def _pin_verdict(pinned: RootPin, linked: Manifest | None) -> PinnedFileReplaced | None:
    """The refusal of a root pinned to `pinned`, whose version links `linked` for the rendering
    it names, `None` for none that is servable: `None` when `linked` lists the pinned file,
    else the refusal naming the file it lists in its place, or none."""
    artifact = None if linked is None else _data_artifact(linked)
    digest = None if artifact is None else artifact.artifact_digest
    if digest != pinned.artifact_digest:
        return PinnedFileReplaced(pin=pinned, linked=digest)
    return None
