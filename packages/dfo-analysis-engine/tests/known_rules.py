"""What a test's caller knows of its frames beyond their cells."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from dfo_frame_grammar import Frame
from dfo_frame_grammar.grammar import UnitCell

from dfo_analysis_engine.kernel.compared_units import ComparedUnit
from dfo_analysis_engine.kernel.keys import ZeroYears
from dfo_analysis_engine.refusal import Refusal


@dataclass(frozen=True, kw_only=True)
class KnownRules:
    """`policy.Rules` that refuse no input, compare units by their cells, and count no year without a
    row as zero, save as `refuses`, `reads` and `zeros` say."""

    refuses: Callable[[Frame, Mapping[str, Any]], Refusal | None] = lambda _frame, _tree: None
    reads: Callable[[UnitCell | None, Mapping[str, Any]], ComparedUnit] = lambda unit, _tree: (
        ComparedUnit(key=unit)
    )
    zeros: ZeroYears | None = None

    def input_refused(self, frame: Frame, tree: Mapping[str, Any]) -> Refusal | None:
        return self.refuses(frame, tree)

    def compared_unit(self, unit: UnitCell | None, tree: Mapping[str, Any]) -> ComparedUnit:
        return self.reads(unit, tree)

    def zero_years(self, _tree: Mapping[str, Any]) -> ZeroYears | None:
        return self.zeros
