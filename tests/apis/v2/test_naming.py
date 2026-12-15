"""`write_named` writes an answer part's definition rows and maps a store fault to the `/v2`
problem of the contract registry."""

from __future__ import annotations

import pytest

from dfo_apis.stores.database.definition_rows import DefinitionRow
from dfo_apis.stores.database.errors import PoolTimeoutError
from dfo_apis.v2.naming import write_named
from dfo_apis.v2.problems import ProblemError, problem_body
from tests.apis.v2.answer.test_route import Definitions

_ID = "spec_" + "a" * 32
_ROWS = {_ID: DefinitionRow(identity_version="spec1", definition={"identity_version": "spec1"})}


def test_a_part_writes_each_row_in_one_statement():
    store = Definitions()
    write_named(store, _ROWS)
    assert store.calls == [[_ID]]
    assert store.rows == {
        _ID: {"identity_version": "spec1", "definition": {"identity_version": "spec1"}}
    }


def test_a_part_naming_no_id_writes_nothing():
    store = Definitions()
    write_named(store, {})
    assert store.calls == []


def test_a_store_fault_is_a_retryable_upstream_unavailable():
    with pytest.raises(ProblemError) as raised:
        write_named(Definitions(fail_on=0), _ROWS)
    assert raised.value.code == "upstream_unavailable"
    assert isinstance(raised.value.__cause__, PoolTimeoutError)
    body = problem_body(raised.value.code)
    assert (body["status"], body["action"]) == (503, "retry")
