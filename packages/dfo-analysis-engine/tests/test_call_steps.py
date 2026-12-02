"""`call_step`: the unit a growth step names. `shed_coverage`: which coverage members a step
list over its byte bound sheds, and in what order."""

from __future__ import annotations

import pytest
import rfc8785
from dfo_frame_grammar import Frame

from dfo_analysis_engine.call_steps import call_step, shed_coverage
from dfo_analysis_engine.engine.growth import GrowthChange, run_growth
from dfo_analysis_engine.identity import canonicalize_op_spec, op_spec_hash_for
from dfo_analysis_engine.op_spec import GrowthOpSpec, OpSpecAdapter
from dfo_analysis_engine.steps import SimpleUnit


@pytest.mark.parametrize(
    ("change", "unit", "ref"),
    [
        ("relative", "dcid:USDollar", "PercentChange"),
        ("absolute", "dcid:USDollar", "USDollar"),
        ("absolute", "Percent", "PercentagePoints"),
        ("absolute", "PercentChange", "PercentagePoints"),
    ],
)
def test_a_growth_step_names_its_output_unit(change: GrowthChange, unit: str, ref: str) -> None:
    """A relative change is in `PercentChange`, an absolute one in its input's unit, or in
    `PercentagePoints` over a per-cent input."""
    frame = Frame.build(
        role_keys=["reporter"],
        rows=[
            {
                "stat_var": "dcid:X",
                "reporter": "dcid:USA",
                "time_period": year,
                "value": value,
                "unit": unit,
            }
            for year, value in (("2020", 100.0), ("2021", 131.58))
        ],
    )
    op_spec = OpSpecAdapter.validate_python(
        {
            "verb": "growth",
            "frame_ref": {"spec_id": "spec_" + "a" * 32, "content_version": "cv_" + "1" * 32},
            "window_start": "2020",
            "window_end": "2021",
            "entity_by": ["reporter"],
            "change": change,
        }
    )
    assert isinstance(op_spec, GrowthOpSpec)
    result = run_growth(
        frame, window_start="2020", window_end="2021", entity_by=("reporter",), change=change
    )

    step = call_step(
        op_spec,
        result,
        op_spec_hash=op_spec_hash_for(op_spec),
        canonical_op_spec=canonicalize_op_spec(op_spec).decode(),
        ratio=change == "relative" or unit != "dcid:USDollar",
        input_ratios=[unit != "dcid:USDollar"],
    )

    assert step.unit == SimpleUnit(ref=ref)


def _entities(count: int) -> list[dict[str, object]]:
    return [{"entity": {"ref": f"country/C{n:02d}"}, "periods": 3, "of": 3} for n in range(count)]


def _periods(count: int) -> list[dict[str, object]]:
    return [{"period": str(2000 + n), "entities": 5} for n in range(count)]


_STEPS: list[dict[str, object]] = [
    {"id": "s1", "op": "rank", "entity_coverage": _entities(4)},
    {"id": "s2", "op": "rank", "entity_coverage": _entities(8)},
    {"id": "s3", "op": "share", "period_coverage": _periods(6)},
]


def _without(*members: tuple[int, str]) -> list[dict[str, object]]:
    steps = [dict(step) for step in _STEPS]
    for index, member in members:
        del steps[index][member]
    return steps


@pytest.mark.parametrize(
    ("max_bytes", "expected", "shed"),
    [
        (len(rfc8785.dumps(_STEPS)), _STEPS, 0),
        (len(rfc8785.dumps(_STEPS)) - 1, _without((1, "entity_coverage")), 1),
        (
            len(rfc8785.dumps(_without((1, "entity_coverage"), (0, "entity_coverage")))) - 1,
            _without((1, "entity_coverage"), (0, "entity_coverage"), (2, "period_coverage")),
            3,
        ),
        (10, _without((1, "entity_coverage"), (0, "entity_coverage"), (2, "period_coverage")), 3),
    ],
    ids=["fits", "largest-entity-first", "entities-then-periods", "cannot-fit"],
)
def test_a_list_over_its_bound_sheds_coverage_largest_first_until_it_fits(
    max_bytes: int, expected: list[dict[str, object]], shed: int
):
    fitted, count = shed_coverage(_STEPS, size=len(rfc8785.dumps(_STEPS)), max_bytes=max_bytes)

    assert (fitted, count) == (expected, shed)
    assert len(rfc8785.dumps(fitted)) <= max_bytes or shed == 3
    assert "entity_coverage" in _STEPS[1]
