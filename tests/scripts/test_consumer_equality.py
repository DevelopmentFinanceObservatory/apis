"""`scripts/consumer_equality.py` and its register."""

from __future__ import annotations

import csv
import io
from pathlib import Path

import pytest

from scripts.consumer_equality import _SEGMENT, ROUTE_7, load_register, offered_sets, outcome

READS = Path(__file__).parents[2] / "scripts" / "consumer_equality_reads.csv"
REGISTER = load_register()
COMPARATORS = {"id", "value", "sequence", "text"}


def test_every_row_names_a_known_comparator_and_a_readable_path() -> None:
    members = [r["member"] for r in REGISTER]
    assert len(members) == len(set(members))
    for row in REGISTER:
        if row["v2_path"] and row["v2_path"] != ROUTE_7:
            assert row["comparator"] in COMPARATORS, row["member"]
            for path in row["v2_path"].split("|"):
                assert all(_SEGMENT.match(s) for s in path.strip().split(".")), row["member"]
        assert row["blocked"] in {"", "step 4 route 6", "v1 route"}, row["member"]
        if row["blocked"] == "step 4 route 6":
            assert "route 6" in row["v2_home"]


def test_the_rows_consult_three_left_unclassified_have_homes() -> None:
    rows = {r["member"]: r for r in REGISTER}
    assert rows["Unresolved.ask"]["v2_path"] == "parts[].refusal.code"
    assert (
        rows["OptionAvailability.years"]["v2_path"] == "parts[].alternatives[relation=scope].years"
    )


def test_every_member_a_consumer_reads_has_a_row() -> None:
    lines = [line for line in READS.read_text(encoding="utf-8").splitlines() if line[:1] != "#"]
    read = {(r["member"], r["consumer"]) for r in csv.DictReader(io.StringIO("\n".join(lines)))}
    assert read
    rows = {r["member"]: set(r["read_by"].split()) for r in REGISTER}
    missing = sorted(
        f"{member} ({consumer})"
        for member, consumer in read
        if consumer not in rows.get(member, set())
    )
    assert missing == []


_V1 = {
    "kind": "resolution",
    "parts": [
        {
            "status": "definite",
            "spec": {
                "resolved": {"facets": {"unit": {"ref": "CurrencyUSD", "label": "US Dollar"}}}
            },
        }
    ],
}
_ROW = {
    "member": "ResolvedFacet.label",
    "comparator": "id",
    "v1_paths": "parts[].spec.resolved.facets{}.label",
    "v2_path": "parts[].tokens[].node",
}


@pytest.mark.parametrize(
    ("tokens", "expected"),
    [
        ([{"kind": "unit", "node": "CurrencyUSD", "text": "US Dollar"}], ("equal", False)),
        ([{"kind": "unit", "node": "CurrencyUSD", "text": "Current US dollars"}], ("equal", True)),
        ([{"kind": "unit", "text": "US Dollar"}], ("different", False)),
        ([], ("different", False)),
    ],
)
def test_an_id_row_compares_the_node_and_counts_a_label_that_differs(
    tokens: list, expected: tuple
) -> None:
    v2 = {"parts": [{"tokens": tokens}]}
    assert outcome(_ROW, _V1, v2) == expected


def test_a_row_the_v1_side_does_not_hold_is_not_evidenced() -> None:
    v1 = {"parts": [{"status": "definite", "spec": {"resolved": {}}}]}
    assert outcome(_ROW, v1, {"parts": [{"tokens": []}]}) == ("not_evidenced", False)


def test_a_sequence_row_is_equal_up_to_the_contract_cap() -> None:
    row = {
        "comparator": "sequence",
        "v1_paths": "parts[].spec.resolved.alternative_measures[].definition.spec_id",
        "v2_path": "parts[].alternatives[relation=measure].dataset.id",
    }
    ids = [f"spec_{i}" for i in range(5)]
    v1 = {
        "parts": [
            {
                "spec": {
                    "resolved": {
                        "alternative_measures": [{"definition": {"spec_id": i}} for i in ids]
                    }
                }
            }
        ]
    }

    def v2(kept: list[str]) -> dict:
        return {
            "parts": [
                {"alternatives": [{"relation": "measure", "dataset": {"id": i}} for i in kept]}
            ]
        }

    assert outcome(row, v1, v2(ids[:3]))[0] == "equal"
    assert outcome(row, v1, v2(ids[:2]))[0] == "different"
    assert outcome(row, v1, v2([ids[1], ids[0], ids[2]]))[0] == "different"


def test_offered_sets_key_the_measure_menu_by_dataset() -> None:
    v1 = {
        "parts": [
            {
                "spec": {
                    "spec_id": "spec_a",
                    "resolved": {"alternative_measures": [{"definition": {"spec_id": "spec_b"}}]},
                }
            }
        ]
    }
    v2 = {
        "parts": [
            {
                "dataset": {"id": "spec_a"},
                "alternatives": [
                    {"relation": "measure", "label": "x", "dataset": {"id": "spec_b"}}
                ],
            }
        ]
    }
    sets = offered_sets(v1, v2)
    assert sets["measure_menu"] == [([("measure", "spec_b")], [("measure", "spec_b")])]
    assert sets["ai_digest"][0][0] == sets["ai_digest"][0][1]
