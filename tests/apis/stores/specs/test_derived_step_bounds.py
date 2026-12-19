"""The stored derive step models carry the bounds the build engine enforces."""

import pytest
from pydantic import ValidationError

from dfo_analysis_engine.spec import op_spec
from dfo_apis.stores.specs import derived

DATASET = "spec_" + "a" * 32
COLUMN_MAX = op_spec.MAX_COLUMN_NAME_CHARS
CODE_MAX = op_spec.MAX_CATEGORY_VALUE_CHARS
STRING_MAX = op_spec.MAX_ORDERED_THRESHOLD_STRING_CHARS
OFFSET_MIN = op_spec.MIN_ROLLING_OFFSET
# The most periods `last` spans: its first period sits `1 - last` behind the latest.
LAST_MAX = 1 - OFFSET_MIN


def _definition(step: dict) -> dict:
    return {
        "identity_version": 2,
        "inputs": {"a": DATASET, "b": DATASET},
        "steps": [{"as": "out", "input": "a", **step}],
    }


def _rank(period: dict | str) -> dict:
    return {"op": "rank", "by": "value", "period": period}


def _where(where: dict) -> dict:
    return {"op": "filter", "where": where}


def _name(n: int) -> str:
    return "x" * n


# (builder, limit, maximum): the builder takes an integer or length and returns a step
BOUNDS = {
    "latest": (lambda n: _rank({"latest": n}), OFFSET_MIN, False),
    "last": (lambda n: _rank({"last": n}), LAST_MAX, True),
    "string_value": (
        lambda n: _where({"column": "c", "comparison": "<", "value": _name(n)}),
        STRING_MAX,
        True,
    ),
    "code": (
        lambda n: _where({"column": "c", "in": [_name(n)]}),
        CODE_MAX,
        True,
    ),
    "comparison_column": (
        lambda n: _where({"column": _name(n), "comparison": "=", "value": 1}),
        COLUMN_MAX,
        True,
    ),
    "selection_column": (
        lambda n: _where({"column": _name(n), "in": ["k"]}),
        COLUMN_MAX,
        True,
    ),
    "join_by": (lambda n: {"op": "join", "of": "b", "by": _name(n)}, COLUMN_MAX, True),
    "aggregate_by": (lambda n: {"op": "aggregate", "by": _name(n)}, COLUMN_MAX, True),
    "aggregate_by_list": (
        lambda n: {"op": "aggregate", "by": [_name(n)]},
        COLUMN_MAX,
        True,
    ),
    "share_by": (
        lambda n: {"op": "share", "of": "b", "by": _name(n)},
        COLUMN_MAX,
        True,
    ),
    "level_role": (
        lambda n: {"op": "aggregate", "by": {"role": _name(n), "level": 1}},
        COLUMN_MAX,
        True,
    ),
}


@pytest.mark.parametrize("case", BOUNDS)
def test_each_bound_accepts_its_limit_and_refuses_one_past(case):
    build, limit, is_maximum = BOUNDS[case]
    past = limit + 1 if is_maximum else limit - 1
    derived.DERIVED.validate_python(_definition(build(limit)), strict=True)
    with pytest.raises(ValidationError):
        derived.DERIVED.validate_python(_definition(build(past)), strict=True)
