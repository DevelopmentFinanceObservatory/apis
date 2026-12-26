"""Reads one version as sums, keeping each of its measures apart.

`SummedRoot.summed` sums the rows. `SummedRoot.total` and `SummedRoot.check_totals` refuse a total
that lacks a code its reporting organisation may have (`absent_codes`). They refuse it only where a
step reads it, or in any row where the run has no room to look for the rows its steps read.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import pyarrow as pa
import pyarrow.compute as pc
from dfo_frame_grammar import Frame

from dfo_apis.datasets.analysis.builds.absent_codes import (
    SummedCodes,
    check_added_codes,
    differing_systems,
    passes,
)
from dfo_apis.datasets.analysis.builds.run import CodeRows, Run, Shared
from dfo_apis.datasets.analysis.builds.stored_inputs import StoredInputs
from dfo_apis.datasets.analysis.builds.summed_frames import (
    TOTAL,
    collapsed,
    keeping_apart,
    lines_with_rows,
    rows_under,
    stacked,
)
from dfo_apis.datasets.analysis.builds.variable_measures import (
    distinct_cells,
    measure_of_each,
    measures_apart,
    unindexed,
    unsummable_codes,
)
from dfo_apis.datasets.analysis.runner.planning import column_for
from dfo_apis.datasets.analysis.runner.requests import (
    STAT_VAR_WORD,
)
from dfo_apis.datasets.frames.groupby import (
    bare_dcid,
)
from dfo_apis.datasets.frames.reporter_checks import MemberCoverage
from dfo_apis.datasets.serving.builds.engine_query import DefinitionNotBuildable
from dfo_apis.stores.database.v2_versions import (
    Version,
)
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import (
    summable_axes,
)
from dfo_data_tools.materialise.output.formats import (
    frame_entity_columns,
)
from dfo_data_tools.materialise.output.reshape import RollupNotSummableError


@dataclass(frozen=True)
class _OfAMeasure:
    """The rows of a stored frame that are of one measure. `variables` are the statistical
    variables the rows are under. `resolved` has those and the ones the definition resolved to of
    that measure, which can have no row."""

    frame: Frame
    variables: tuple[str, ...]
    resolved: tuple[str, ...]


# The precondition a total fails that lacks a code its reporting organisation may have
# (`reporter_checks.ReporterCheck.refuse_unknown_absence`).
_ABSENT = "missing_members"

# The most statistical variables a refusal names.
_NAMED_VARIABLES = 5


@dataclass(frozen=True, kw_only=True)
class SummedRoot:
    """The rows of one `version` read as sums, each of its measures apart
    (`variable_measures.measures_apart`), so that no row adds two. `groupby` says how they are
    summed. `run` and `shared` keep what later checks read.
    """

    version: Version
    groupby: Mapping[str, Any]
    index: CodeIndex
    run: Run
    shared: Shared
    # The statistical variables that the definition of the version resolved to.
    resolved: Sequence[str]
    # What the `filter` steps over the version keep of its rows, one list of predicates for each way
    # a step reads it, and none where a step reads them all.
    ways: Sequence[Sequence[Mapping[str, Any]]]
    # Predicates on the rows of a frame, each on a level of place as the places at it.
    of_members: Callable[[Iterable[Mapping[str, Any]], Frame], tuple[Mapping[str, Any], ...]]
    # What the release holds of the codes the definition of the version selects.
    held: Callable[[], MemberCoverage | None]
    keeps_code_rows: bool

    @functools.cached_property
    def coverage(self) -> MemberCoverage | None:
        return self.held()

    def summed(self, frame: Frame) -> Frame:
        """`frame`, rows of the version, summed. The rows of each measure are under a variable of
        their own, and `Run.summed_variables` keeps those it stands for."""
        summed = []
        for part in self._by_measure(frame):
            alone = part.frame is frame
            held = part.frame
            if alone or len(part.variables) > 1 or self.groupby != TOTAL:
                name = self.version.dataset_id
                if not alone:
                    name = f"{name}.{bare_dcid(part.variables[0])}"
                self.run.summed_variables[name] = part.variables
                if self.keeps_code_rows:
                    self.shared.code_rows.setdefault(self.version.version_id, {})[name] = CodeRows(
                        frame, part.variables, self.coverage, part.resolved
                    )
                held = self._summed_as(name, part)
            else:
                self._check_total(part)
            summed.append(held)
            # The next measure's rows are copied once these are dropped.
            del part, held
        if len(summed) == 1:
            return summed[0]
        roles = dict.fromkeys(
            role for part in summed for role in frame_entity_columns(part.columns)
        )
        return stacked([part.table for part in summed], roles=roles)

    def total(self, frame: Frame, *, copies: bool) -> tuple[Frame, Mapping[str, Collection[str]]]:
        """`summed`, with the variables that each name in its rows stands for. If the run has room
        for `copies` of the rows (`copy_bytes`), a total that lacks a code is refused only where a
        step reads it, and otherwise in any row. With copies, a line that every `filter` over the
        version drops has a row that states no total. It is the first of the line's rows, for a
        latest period to count, under the name of the total it would be in (`_names_beside`)."""
        try:
            return self.summed(frame), self.run.summed_variables
        except RollupNotSummableError as missing:
            read = self._rows_read(frame, missing) if copies else None
            if read is None:
                raise
        self.run.total_rows.pop(self.version.version_id, None)
        kept, dropped = read
        names = self._names_beside(kept, frame)
        lines = lines_with_rows(dropped, self.groupby["by"], names=names)
        stands_for: dict[str, list[str]] = {}
        for ref, name in names.items():
            stands_for.setdefault(bare_dcid(name), []).append(ref)
        del read, dropped
        if not kept.num_rows:
            return lines, stands_for
        summed = self.summed(kept)
        roles = dict.fromkeys(
            role for part in (summed, lines) for role in frame_entity_columns(part.columns)
        )
        return stacked([summed.table, lines.table], roles=roles), stands_for

    def _names_beside(self, kept: Frame, frame: Frame) -> dict[str, str]:
        """The name for the rows of each statistical variable of `frame` beside the total of
        `kept`, some of its rows: the one `summed` gives the total of its measure, or one of its
        own where `kept` has no row of that measure."""

        def names(rows: Frame) -> Iterator[tuple[list[str], str]]:
            refs = distinct_cells(rows.table, STAT_VAR_WORD)
            of_each = measures_apart(refs, self.index, parts_of=rows)
            for measure in filter(None, of_each):
                name = f"dcid:{self.version.dataset_id}"
                if len(of_each) > 1:
                    name = f"{name}.{bare_dcid(measure[0])}"
                yield measure, name

        # The total of one variable keeps its name (`render.reshape.reshape_frame`).
        totals = {
            ref: name if len(measure) > 1 else ref
            for measure, name in names(kept)
            for ref in measure
        }
        found: dict[str, str] = {}
        for measure, own in names(frame):
            beside = next((totals[ref] for ref in measure if ref in totals), own)
            found |= {ref: totals.get(ref, beside) for ref in measure}
        return found

    def check_totals(self, frame: Frame, *, copies: bool) -> None:
        """Refuse `frame`, whose every row is its line's total, where one that a step reads lacks a
        code as a sum may (`_check_total`), or any where the run has no room for `copies` of its
        rows."""

        def check(rows: Frame) -> None:
            for part in self._by_measure(rows):
                self._check_total(part)

        try:
            check(frame)
        except RollupNotSummableError as missing:
            read = self._rows_read(frame, missing) if copies else None
            if read is None:
                raise
            self.run.total_rows.pop(self.version.version_id, None)
            check(read[0])

    def _rows_read(
        self, frame: Frame, missing: RollupNotSummableError
    ) -> tuple[Frame, Frame] | None:
        """The rows of `frame` that a step reads through the `filter` steps over the version, and those
        that none does, where the sum of all is refused as `missing` a code. `None` where it is
        refused for anything else, or the filters are not known to drop a row."""
        if missing.precondition != _ABSENT or not self.ways:
            return None
        table = frame.table
        columns = frame.columns
        read = pa.chunked_array([pa.repeat(pa.scalar(False), table.num_rows)])
        for way in self.ways:
            named = [
                {**each, "column": column_for(each["column"], columns, parameter="predicates")}
                for each in way
            ]
            kept = passes(table, self.of_members(named, frame))
            read = cast("pa.ChunkedArray", pc.or_(read, kept))
        dropped = table.filter(cast("pa.ChunkedArray", pc.invert(read)))
        if not dropped.num_rows:
            return None
        return (
            Frame.from_table(columns=columns, table=table.filter(read)),
            Frame.from_table(columns=columns, table=dropped),
        )

    def _by_measure(self, frame: Frame) -> Iterator[_OfAMeasure]:
        """The rows of `frame` for each measure they are of (`measures_apart`), with the
        variables the definition resolved to of that measure, which can have no row. Where `frame`
        has one measure, the rows are `frame` itself. Otherwise each measure's rows are copied as
        they are read."""
        present = distinct_cells(frame.table, STAT_VAR_WORD)
        absent = set(self.resolved).difference(present)
        told = {
            ref: (part, measure)
            for ref, part, measure in measure_of_each(
                absent.union(present), self.index, parts_of=frame
            )
        }
        measures = measures_apart(present, self.index, parts_of=frame)
        for number, refs in enumerate(measures):
            own = [told[ref] for ref in refs]
            # The first has those the index lacks, as `measures_apart` places them.
            also = [
                ref
                for ref in sorted(absent)
                if told[ref] in own or (told[ref][1] is None and number == 0)
            ]
            rows = frame if len(measures) == 1 else rows_under(frame, refs)
            yield _OfAMeasure(rows, tuple(refs), (*refs, *also))
            del rows

    def _check_total(self, part: _OfAMeasure) -> None:
        """Check `part`, whose every row is the total of its line and may lack a code as a sum may
        (`absent_codes.check_added_codes`). Where its codes are not declared to add up, no code it
        lacks refuses it, so its rows are kept in `Run.total_rows` until the steps tell which they
        read."""
        added = differing_systems(part.resolved, self.index)
        if not added <= summable_axes(self.index.declarations):
            self.run.total_rows.setdefault(self.version.version_id, {})[part.variables] = CodeRows(
                part.frame, part.variables, self.coverage, part.resolved
            )
            return
        check_added_codes(
            part.frame,
            [SummedCodes(added=added)],
            code_index=self.index,
            coverage=self.coverage,
            resolved=part.resolved,
        )

    def _summed_as(self, name: str, part: _OfAMeasure) -> Frame:
        """The rows of `part` summed under the variable `name`. Where
        their codes are not declared to add up and `groupby` is `TOTAL`, they are as stored, and
        the step that reads them refuses them, as v1 reads such a root."""
        frame, resolved = part.frame, part.resolved
        try:
            collapse = collapsed(
                frame,
                groupby=self.groupby,
                code_index=keeping_apart(self.index, self.groupby.get("by", ())),
                subject_id=name,
                coverage=self.coverage,
                resolved=resolved,
            )
        except RollupNotSummableError as refused:
            if unknown := unindexed(frame, self.index):
                raise DefinitionNotBuildable(
                    f"The code index has no codes for {len(unknown)} of the statistical variables "
                    f"of {self.version.dataset_id}, so they cannot be added to the others: "
                    f"{', '.join(unknown[:_NAMED_VARIABLES])}. Bind the slots of that dataset to "
                    "codes that leave them out, or try again after the next release of the index."
                ) from refused
            # A code of unknown amount leaves the total short, which no step's own words say.
            if self.groupby != TOTAL or refused.precondition == _ABSENT:
                raise
            if codes := unsummable_codes(frame, self.index):
                self.shared.unsummed[self.version.dataset_id] = {"column": codes}
            return frame
        if collapse.reporters_summed:
            self.run.adds_reporters.add(self.version.version_id)
        return collapse.frame


def summed_whole(inputs: StoredInputs, *, run: Run, shared: Shared) -> dict[str, tuple[str, ...]]:
    """The variables with data that each dataset `run` read as one total adds, by its id. A dataset
    read as a total of each of its measures, or whose rows do not add up, has none."""
    found: dict[str, tuple[str, ...]] = {}
    for dataset_id in {row.dataset_id for row in inputs.versions.values() if row}:
        if dataset_id not in run.summed_variables or dataset_id in shared.unsummed:
            continue
        variables = tuple(map(bare_dcid, run.summed_variables[dataset_id]))
        counted = inputs.counted_in(dataset_id)
        # All of them count where no version says which have data.
        held = tuple(each for each in variables if each in counted) or variables
        if len(held) > 1:
            found[dataset_id] = held
    return found


__all__ = [
    "SummedRoot",
    "summed_whole",
]
