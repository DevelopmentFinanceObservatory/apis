"""What a test's caller knows of its frames beyond their cells."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from dfo_frame_grammar import Frame
from dfo_frame_grammar.grammar import UnitCell

from dfo_analysis_engine.kernel.compared_units import ComparedUnit
from dfo_analysis_engine.refusal import Refusal
from dfo_analysis_engine.run.missing_years import ZeroYears


@dataclass(frozen=True, kw_only=True)
class KnownRules:
    """`policy.Rules` that refuse no input, compare units by their cells, and count no year without a
    row as zero, save as `refuses`, `reads` and `zeros` say."""

    refuses: Callable[[Frame, Mapping[str, Any]], Refusal | None] = lambda _frame, _tree: None
    reads: Callable[[UnitCell | None, object], ComparedUnit] = lambda unit, _known: ComparedUnit(
        key=unit
    )
    zeros: ZeroYears | None = None

    def input_refused(self, frame: Frame, tree: Mapping[str, Any]) -> Refusal | None:
        return self.refuses(frame, tree)

    def of_root(self, content_version: str) -> object:
        return content_version

    def after(self, op_spec: Any, known_by_slot: Mapping[str, object], *, name: str) -> object:
        return name

    def compared_unit(self, unit: UnitCell | None, known: object) -> ComparedUnit:
        return self.reads(unit, known)

    def zero_years(self, _tree: Mapping[str, Any]) -> ZeroYears | None:
        return self.zeros
