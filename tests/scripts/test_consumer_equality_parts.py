"""`consumer_equality.outcome` on a row under `parts[]` when the two sides have different
numbers of parts."""

from __future__ import annotations

import pytest

from scripts.consumer_equality import load_register, outcome

_ROW = {
    "member": "ResolvedEntity.ref",
    "comparator": "id",
    "v1_paths": "parts[].spec.resolved.entities[].ref",
    "v2_path": "parts[].names[].node",
}


def _v1(*refs: str) -> dict:
    return {
        "parts": [
            {"status": "definite", "spec": {"resolved": {"entities": [{"ref": ref}]}}}
            for ref in refs
        ]
    }


def _v2(*parts: list[str]) -> dict:
    return {"parts": [{"names": [{"node": node} for node in nodes]} for nodes in parts]}


@pytest.mark.parametrize(
    "v2",
    [
        pytest.param(_v2(["country/UGA", "country/KEN", "country/TZA"]), id="one-part-extra-id"),
        pytest.param(_v2(["country/UGA"], ["country/KEN"], ["country/TZA"]), id="extra-part"),
    ],
)
def test_a_part_row_differs_when_the_sides_have_different_numbers_of_parts(v2: dict) -> None:
    assert outcome(_ROW, _v1("country/KEN", "country/UGA"), v2) == ("different", False)


def test_a_part_row_the_v1_side_does_not_hold_is_not_evidenced_on_unpaired_parts() -> None:
    v1 = {"parts": [{"status": "definite", "spec": {"resolved": {}}}]}
    assert outcome(_ROW, v1, _v2(["country/KEN"], ["country/UGA"])) == ("not_evidenced", False)


@pytest.mark.parametrize(
    ("elected", "dataset", "verdict"),
    [
        (1, {"id": "spec_a"}, "equal"),
        (1, None, "different"),
        # A nearest reading, with none elected, is no reading of the v2 part.
        (None, None, "not_evidenced"),
    ],
)
def test_a_refused_part_owes_only_the_dataset_it_elected(elected, dataset, verdict) -> None:
    (row,) = [r for r in load_register() if r["member"] == "Spec.spec_id"]
    refusal = {"flagged_match": {"spec_id": "spec_a"}, "elected_count": elected}
    v1 = {"parts": [{"status": "no_data", "no_data": refusal}]}
    v2 = {"parts": [{"status": "no_data"} | ({"dataset": dataset} if dataset else {})]}
    assert outcome(row, v1, v2)[0] == verdict
