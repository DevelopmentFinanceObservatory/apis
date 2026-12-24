"""The refusal of a sum over codes whose reporting organisation has no data in a year.

A derived build reads an input that keeps codes apart with one row for each code, and a later step
adds the codes up (`summed_codes`). Where the input's dataset is one whose members report
overlapping accounts, a code with no row counts as zero only in a year its reporting organisation
has data for. Version 1 sums such codes as it reads the input, and refuses a total that lacks one in
any other year (`reporter_checks.ReporterCheck.refuse_unknown_absence`). `refuse_absent_codes` makes
the same check for the codes that a step adds up afterwards.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import partial
from typing import Any

from dfo_frame_grammar import Frame
from dfo_frame_grammar.grammar import REPORTING_ORGANISATION_COLUMN, TIME_PERIOD_COLUMN

from dfo_apis.datasets.analysis.builds import lines as line_rules
from dfo_apis.datasets.analysis.builds.lines import PERIOD, VALUE, Lines
from dfo_apis.datasets.frames.decode import build_decode_plan
from dfo_apis.datasets.frames.groupby import STAT_VAR_COLUMN, roll_up_levels
from dfo_apis.datasets.frames.reporter_checks import MemberCoverage, ReporterCheck
from dfo_apis.datasets.render.reshape import entity_roles
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.views.members import (
    absent_member_reads_zero,
    absent_reads_zero_in,
    overlapping_reporters,
    reports_overlapping_accounts,
)
from dfo_data_tools.materialise.output.formats import frame_entity_columns
from dfo_data_tools.platform.vocabulary.columns import PROVENANCE_COLUMN


@dataclass(frozen=True)
class SummedCodes:
    """One step's sum over codes of an input: the code systems it keeps apart (`kept`), the depth it
    rolls each up to (`levels`), and the codes a filter leaves of each system (`selected`)."""

    kept: frozenset[str]
    levels: Mapping[str, int] = field(default_factory=dict)
    selected: Mapping[str, frozenset[str]] = field(default_factory=dict)


def summed_codes(
    definition: Mapping[str, Any], lines: Mapping[str, Lines]
) -> dict[str, list[SummedCodes]]:
    """The sums over codes that the steps of the canonical `definition` make of each input, whose
    lines are `lines`. A step whose rows come through any step but a filter by member or period adds
    the rows that step chose, so it is none of them."""
    steps = {step["as"]: step for step in definition["steps"]}
    found: dict[str, list[SummedCodes]] = {}
    for step in definition["steps"]:
        levels = {
            item["role"]: item["level"]
            for item in (line_rules.by_items(step) if step["op"] == "aggregate" else ())
            if line_rules.is_level(item)
        }
        for name, kept in _adding(step):
            selected: dict[str, frozenset[str]] = {}
            while (under := steps.get(name)) is not None:
                if under["op"] != "filter" or (where := under["where"])["column"] == VALUE:
                    break
                if (column := where["column"]) != PERIOD:
                    codes = frozenset(where["in"])
                    selected[column] = codes & selected.get(column, codes)
                name = under["input"]
            if name in steps or not (slots := lines[name].slots) - kept:
                continue
            found.setdefault(name, []).append(
                SummedCodes(
                    kept=slots & kept,
                    levels=levels,
                    selected={slot: codes for slot, codes in selected.items() if slot in slots},
                )
            )
    return found


def _adding(step: Mapping[str, Any]) -> list[tuple[str, frozenset[str]]]:
    """Each side of `step` whose rows it adds up, with the columns it keeps apart there."""
    if step["op"] == "aggregate":
        return [(step["input"], frozenset(line_rules.by_words(step)))]
    if step["op"] != "share":
        return []
    pairs = line_rules.pairs_of(step.get("by"))
    keyed = step.get("match") == "keyed"
    return [
        (step["input"], frozenset(pairs)),
        (step["of"], frozenset(pairs.values() if keyed else ())),
    ]


def refuse_absent_codes(
    frame: Frame,
    sums: Iterable[SummedCodes],
    *,
    code_index: CodeIndex,
    coverage: MemberCoverage | None,
) -> None:
    """Check each of `sums` over the stored `frame` of a base version, against the release's
    `coverage`. A frame of any dataset but one whose members report overlapping accounts passes.

    Raises:
        RollupNotSummableError: A total lacks a code in a year its reporting organisation has no
            data for.
    """
    table = frame.table
    if REPORTING_ORGANISATION_COLUMN not in table.column_names:
        return
    dataset = next(iter(table.column(PROVENANCE_COLUMN).unique().to_pylist()), None)
    if (
        dataset is None
        or not reports_overlapping_accounts(code_index, dataset)
        or not absent_member_reads_zero(code_index, dataset)
    ):
        return
    plan = build_decode_plan(frame, index=code_index)
    if plan is None:
        return
    cells = [*entity_roles(frame_entity_columns(table.column_names)), TIME_PERIOD_COLUMN]
    for each in sums:
        lookup = roll_up_levels(plan.lookup, index=code_index, levels=each.levels)
        check = ReporterCheck(
            cell_columns=cells,
            members=lookup,
            lookup=lookup,
            kept_code_systems=sorted(each.kept),
            selection=each.selected or None,
            reads_zero=partial(
                absent_reads_zero_in,
                code_index,
                dataset,
                held_years=None if coverage is None else _held_years(coverage),
            ),
            coverage=coverage,
            member_provenances=code_index.provenances_of(dataset),
            overlapping=overlapping_reporters(code_index),
        )
        check.note(
            table.column(STAT_VAR_COLUMN),
            table.column(REPORTING_ORGANISATION_COLUMN),
            table.select(cells),
        )
        check.refuse_unknown_absence()


def _held_years(coverage: MemberCoverage) -> Any:
    return lambda provenance: coverage.index().provenance_years(provenance)


__all__ = ["SummedCodes", "refuse_absent_codes", "summed_codes"]
