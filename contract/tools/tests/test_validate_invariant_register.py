"""Mutations of the invariant register must fail on the full and cached paths."""

import json

import jsonschema
import pytest
import validate_invariant_register as check


@pytest.fixture
def rows():
    return json.loads((check.ROOT / check.REGISTER).read_text())


def test_initial_publication_names_real_tests(rows):
    check.validate(rows, [])


def test_changes_need_tests_even_if_an_old_statement_had_none(rows):
    rows[0]["tests"] = []
    check.validate(rows, rows)
    with pytest.raises(ValueError, match="I-01 needs a test id"):
        check.validate(rows, [])
    with pytest.raises(ValueError, match="I-01 needs a test id"):
        check.validate([{**rows[0], "statement": "Different statement."}, *rows[1:]], rows)


def test_keep_ids_once_and_in_order(rows):
    with pytest.raises(ValueError, match="published id"):
        check.validate([rows[1], *rows[1:]], rows)
    with pytest.raises(ValueError, match="published id"):
        check.validate(rows, [*rows, {"id": f"I-{len(rows) + 1}"}])


@pytest.mark.parametrize("node", ["test_missing", "TestGroup::test_async", "helper"])
def test_a_reference_must_resolve_inside_its_own_scope(rows, node, tmp_path):
    module = tmp_path / "tests/test_sample.py"
    module.parent.mkdir()
    module.write_text(
        "async def test_async(): pass\nclass TestGroup:\n    def test_member(self): pass\n"
    )
    for row in rows:
        row["tests"] = [
            "tests/test_sample.py::test_async",
            "tests/test_sample.py::TestGroup::test_member",
        ]
    check.validate(rows, [], root=tmp_path)
    rows[0]["tests"] = [f"tests/test_sample.py::{node}"]
    with pytest.raises((jsonschema.ValidationError, ValueError)):
        check.validate(rows, rows, root=tmp_path)


def test_even_unchanged_references_must_still_exist(rows):
    rows[0]["tests"] = ["tests/test_does_not_exist.py::test_missing"]
    with pytest.raises(ValueError, match="missing test module"):
        check.validate(rows, rows)
