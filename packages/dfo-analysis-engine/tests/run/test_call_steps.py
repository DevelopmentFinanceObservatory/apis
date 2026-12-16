"""`call_step`: the unit a growth step names. `shed_coverage`: which coverage members a step
list over its byte bound sheds, and in what order. `Step`: where a rank's counts of the
members its left-out totals contain may sit."""

from __future__ import annotations

import pytest
import rfc8785
from dfo_frame_grammar import Frame
from pydantic import ValidationError

from dfo_analysis_engine.identity.identity import canonicalize_op_spec, op_spec_hash_for
from dfo_analysis_engine.run.call_steps import call_step, shed_coverage
from dfo_analysis_engine.spec.op_spec import GrowthOpSpec, OpSpecAdapter
from dfo_analysis_engine.spec.steps import SimpleUnit, Step
from dfo_analysis_engine.verbs.growth import GrowthChange, run_growth


@pytest.mark.parametrize(
    ("change", "unit", "ref"),
    [
        ("relative", "dcid:USDollar", "RelativeChange"),
        ("absolute", "dcid:USDollar", "USDollar"),
        ("absolute", "Percent", "Percent"),
    ],
)
def test_a_growth_step_names_its_output_unit(change: GrowthChange, unit: str, ref: str) -> None:
    """A relative change is in `RelativeChange`, an absolute one in its input's unit."""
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
        ratio=change == "relative" or unit == "Percent",
        input_ratios=[unit == "Percent"],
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


_COUNTED_TOTAL = {
    "reason": "party_total",
    "count": 2,
    "of": "pooled_entities",
    "role": "financingProvider",
}


@pytest.mark.parametrize(
    ("op", "rank_by", "counts", "valid"),
    [
        ("rank", ["financingProvider"], {"unranked_members": 1, "undeclared_totals": 1}, True),
        ("rank", ["financingProvider"], {}, True),
        ("rank", ["financingProvider"], {"unranked_members": 1}, False),
        ("rank", ["financingProvider"], {"undeclared_totals": 1}, False),
        ("rank", ["financingRecipient"], {"unranked_members": 0, "undeclared_totals": 0}, False),
        (
            "aggregate",
            ["financingProvider"],
            {"unranked_members": 0, "undeclared_totals": 0},
            False,
        ),
    ],
    ids=[
        "both-on-a-ranked-role",
        "neither",
        "members-alone",
        "undeclared-totals-alone",
        "on-a-role-the-rank-does-not-rank",
        "on-a-step-that-is-no-rank",
    ],
)
def test_a_rank_counts_its_left_out_totals_both_counts_on_a_role_it_ranks(
    op: str, rank_by: list[str], counts: dict[str, int], valid: bool
) -> None:
    """A step states `unranked_members` and `undeclared_totals` together, and only on a rank's
    `party_total` entry for a role in its `rank_by`, so a producer fault fails where the step
    is built."""
    step = {
        "id": "s1",
        "op": op,
        "params": {"rank_by": rank_by},
        "left_out": [{**_COUNTED_TOTAL, **counts}],
    }

    if valid:
        Step.model_validate(step)
    else:
        with pytest.raises(ValidationError):
            Step.model_validate(step)
