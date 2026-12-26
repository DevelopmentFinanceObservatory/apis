"""Finds what the rows of stored versions measure, so that a step can be refused rows of two
measures."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace

from dfo_frame_grammar import Frame

from dfo_analysis_engine.refusal import Refusal
from dfo_apis.datasets.analysis.builds.result_measures import (
    Measure,
    Node,
    NotKnown,
    Stated,
    alike,
    measures,
    stored_node,
)
from dfo_apis.datasets.analysis.builds.stored_inputs import InputUnreadable, StoredInputs
from dfo_apis.datasets.analysis.builds.variable_measures import (
    distinct_cells,
    measures_apart,
    names_a_result,
    two_measures,
)
from dfo_apis.datasets.analysis.runner.requests import (
    STAT_VAR_WORD,
)
from dfo_apis.datasets.frames.groupby import (
    bare_dcid,
)
from dfo_apis.stores.database.v2_versions import (
    Version,
)
from dfo_data_tools.indexes.code_index.model.query import CodeIndex


@dataclass(frozen=True, kw_only=True)
class RowMeasures:
    """What the rows of the versions among `inputs` measure, by the variables `index` has. A name of
    `summed_variables` is that of a sum the run made, and stands for those it added."""

    inputs: StoredInputs
    index: CodeIndex
    summed_variables: Mapping[str, tuple[str, ...]]
    _known: dict[tuple[str, str | None], frozenset[Measure]] = field(
        default_factory=dict, init=False
    )

    def refusal(self, frame: Frame, node: Node) -> Refusal | None:
        """The refusal of a step that puts the rows of `frame`, the result of `node`, under one key
        though they are of two measures, with both named. `None` where the rows are of one measure.
        The name of a result does not give what it measures, so its steps do
        (`result_measures`)."""
        named = distinct_cells(frame.table, STAT_VAR_WORD)
        if len(named) < 2:
            return None
        reason = "its variables are of two measures"
        found: dict[Measure, None] = {}
        for name in map(bare_dcid, named):
            held = measures(node, name, of_version=self.of)
            found |= dict.fromkeys(
                held or [NotKnown() if names_a_result(name) else Stated((name,))]
            )
        stated = [each.variables for each in found if isinstance(each, Stated)]
        if differ := two_measures(stated, self.index, parts_of=frame):
            refusal = Refusal.stat_var_unresolved(
                reason=reason, distinct_stat_vars=differ["variables"]
            )
            return replace(refusal, fix={**refusal.fix, "two_measures": differ})
        if len(stated) == len(found) or alike(frozenset(found), one=self._of_one_measure):
            return None
        return Refusal.stat_var_unresolved(reason=reason, distinct_stat_vars=[*named])

    def of(self, version_id: str, name: str | None) -> frozenset[Measure]:
        """What the rows of `version_id` under the variable `name`, or all its rows, measure
        (`result_measures.measures`)."""
        key = version_id, name
        if key not in self._known:
            try:
                self._known[key] = self._read(self.inputs.version(version_id), name)
            except InputUnreadable:
                told = name is None or names_a_result(name)
                self._known[key] = frozenset({NotKnown()} if told else ())
        return self._known[key]

    def _read(self, version: Version, name: str | None) -> frozenset[Measure]:
        base = self.inputs.rows_of(version)
        if name is not None and name.partition(".")[0] == version.dataset_id:
            # The rows a step reads summed.
            if name in self.summed_variables:
                return frozenset({Stated(tuple(map(bare_dcid, self.summed_variables[name])))})
            refs = {} if base is None else self.inputs.contributors(base)
            _, _, variable = name.partition(".")
            of = [each for each in measures_apart(refs, self.index) if variable in each]
            return frozenset(
                {Stated(tuple(of[0] if variable and of else refs)) if refs else NotKnown()}
            )
        if base is None:
            steps = self.inputs.definition(version.dataset_id)["steps"]
            node = stored_node(steps, version.inputs)
            return measures(node, name, of_version=self.of)
        refs = self.inputs.contributors(base)
        if name is not None:
            return frozenset({Stated((name,))} if name in refs else ())
        if not refs:
            return frozenset({NotKnown()})
        return frozenset(Stated(tuple(each)) for each in measures_apart(refs, self.index))

    def _of_one_measure(self, stated: Sequence[Stated]) -> bool:
        """Whether the variables of `stated` are of one measure, which the index states of each."""
        refs = {ref for each in stated for ref in each.variables}
        return len(refs) == 1 or (
            all(self.index.statvar_by_dcid(ref) is not None for ref in refs)
            and len(measures_apart(refs, self.index)) == 1
        )


__all__ = [
    "RowMeasures",
]
