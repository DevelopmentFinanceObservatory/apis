"""Route 5's derive checks answer a sum that its read's schema refuses (`derive._check_steps`) as
`400 request_invalid` at the steps."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from dfo_analysis_engine.definition.lines import Lines
from dfo_apis.datasets.models.options import MAX_GROUPBY_LEVEL_DEPTH
from dfo_apis.v2 import derive
from dfo_apis.v2.problems import ProblemError
from tests.data_tools.indexes.code_index.support import INDEX_FIXTURE, load_index


def test_a_sum_at_a_level_no_read_takes_answers_400_at_the_steps(monkeypatch):
    monkeypatch.setattr(derive, "enabled_rules", lambda: SimpleNamespace(aliases={}))
    by = [{"role": "crsPurpose", "level": MAX_GROUPBY_LEVEL_DEPTH + 1}, "period"]
    step = {"as": "s", "op": "aggregate", "input": "a", "by": by, "operation": "sum"}

    with pytest.raises(ProblemError) as refused:
        derive._check_steps(
            {"inputs": {"a": "spec_" + "a" * 32}, "steps": [step]},
            {"a": Lines(keys=frozenset({"provider"}), codes=frozenset({"crsPurpose"}), base=True)},
            posted=[step],
            pointer="/derive",
            restored=False,
            code_index=lambda: load_index(INDEX_FIXTURE),
        )

    assert (refused.value.code, refused.value.pointer) == ("request_invalid", "/derive/steps")
