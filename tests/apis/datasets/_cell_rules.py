"""Cell-only rules for analysis test sources."""

from collections.abc import Mapping
from typing import Any, Self

from dfo_frame_grammar import Frame
from dfo_frame_grammar.grammar import UnitCell

from dfo_analysis_engine.kernel.compared_units import ComparedUnit
from dfo_apis.datasets.analysis.runner.requests import LatestAsked


class CellRules:
    """The rules of a source that knows no more of its frames than their cells state."""

    latest_asked: LatestAsked | None = None
    states_sums = False

    def rules(self) -> Self:
        return self

    def input_refused(self, _frame: Frame, _tree: Mapping[str, Any]) -> None:
        return None

    def of_root(self, _content_version: str) -> None:
        return None

    def after(self, _op_spec: Any, _known_by_slot: Mapping[str, object], *, name: str) -> None:
        return None

    def compared_unit(self, unit: UnitCell | None, known: object) -> ComparedUnit:
        return ComparedUnit(key=unit)

    def covers(self, _resolved: object) -> None:
        return None

    def core_contributors(self, _resolved: object) -> None:
        return None

    def recorded_covers(self, _read: object, *, grouped: object) -> None:
        return None

    def record_left_out(self, _read: object, _entries: object, *, grouped: object) -> None:
        return None

    replays = False

    def root_left_out(self, _content_version: str, _frame: object) -> dict[str, Any]:
        return {}

    def root_sums(self, _content_version: str) -> tuple[()]:
        return ()

    def zero_years(self, _tree: Mapping[str, Any]) -> None:
        return None
