"""Route 5's derive checks answer a compiled analysis request its schema refuses
(`derive._check_steps`) as `400 request_invalid` at the steps. The test raises the refusal
from the compiler itself."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from pydantic import TypeAdapter

from dfo_apis.v2 import derive
from dfo_apis.v2.problems import ProblemError
from tests.data_tools.indexes.code_index.support import INDEX_FIXTURE, load_index


def test_a_compiled_request_its_schema_refuses_answers_400_at_the_steps(monkeypatch):
    def refuse(document, *, lines):
        TypeAdapter(int).validate_python("not a number")

    monkeypatch.setattr(derive, "enabled_rules", lambda: SimpleNamespace(aliases={}))
    monkeypatch.setattr(derive, "check_steps", refuse)
    monkeypatch.setattr(derive, "_check_tree", lambda steps, *, pointer: None)

    with pytest.raises(ProblemError) as refused:
        derive._check_steps(
            {"steps": []},
            {},
            posted=[],
            pointer="/derive",
            restored=False,
            code_index=lambda: load_index(INDEX_FIXTURE),
        )

    assert (refused.value.code, refused.value.pointer) == ("request_invalid", "/derive/steps")
