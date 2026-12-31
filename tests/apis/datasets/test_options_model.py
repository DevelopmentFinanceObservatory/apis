"""The shapes `MintOptions` and `Scope` accept, and the schemas they state."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from dfo_apis.datasets.models.options import MintOptions, Scope


def test_an_omitted_options_block_renders_a_csv_bundle():
    options = MintOptions()

    assert options.format == "csv"
    assert options.bundle is True


def test_a_repeated_column_is_refused_and_the_schema_says_so():
    with pytest.raises(ValidationError, match="duplicate"):
        MintOptions.model_validate({"columns": ["a", "a"]})

    assert MintOptions.model_json_schema()["properties"]["columns"]["uniqueItems"] is True


def test_the_scope_schema_is_closed_over_its_three_members():
    schema = Scope.model_json_schema()

    assert schema["additionalProperties"] is False
    assert set(schema["properties"]) == {"window", "entities", "facets"}


def _groupby(by: list[str], **members: object) -> dict[str, object]:
    return {"groupby": {"by": by, "op": "sum", **members}}


@pytest.mark.parametrize(
    ("body", "location"),
    [
        ({"format": "json"}, "format"),
        ({"format": ""}, "format"),
        ({"bundle": "maybe"}, "bundle"),
        (_groupby([""]), "groupby/by/0"),
        (_groupby(["time_period"], codes={"crsPurpose": ["C1"]}), "groupby/codes"),
        (_groupby(["crsPurpose"], codes={"crsPurpose": [""]}), "groupby/codes/crsPurpose/0"),
        (_groupby(["crsPurpose"], codes={"crsPurpose": ["C" * 129]}), "groupby/codes/crsPurpose/0"),
        (
            _groupby(["crsPurpose"], codes={"crsPurpose": [f"C{n}" for n in range(1001)]}),
            "groupby/codes/crsPurpose",
        ),
        (_groupby(["time_period"], levels={"crsPurpose": 0}), "groupby/levels"),
        (_groupby(["crsPurpose"], levels={"crsPurpose": -1}), "groupby/levels/crsPurpose"),
        (_groupby(["crsPurpose"], levels={"crsPurpose": 100}), "groupby/levels/crsPurpose"),
        (_groupby(["crsPurpose"], levels={"crsPurpose": 10**4300}), "groupby/levels/crsPurpose"),
        (_groupby(["crsPurpose"], levels={"crsPurpose": True}), "groupby/levels/crsPurpose"),
        ({"format": "csv", "bundle": False, "layout": "frame"}, "layout"),
        ({"format": "parquet", "layout": "frame"}, "layout"),
        ({"without_party_totals": "maybe"}, "without_party_totals"),
        ({"party_totals": "maybe"}, "party_totals"),
        ({"party_totals": False, "without_party_totals": False}, "party_totals"),
        ({"foo": "bar"}, "foo"),
    ],
    ids=lambda value: value if isinstance(value, str) else "",
)
def test_a_refused_option_is_located_at_its_member(body: dict[str, object], location: str):
    with pytest.raises(ValidationError) as refused:
        MintOptions.model_validate(body)

    assert "/".join(str(segment) for segment in refused.value.errors()[0]["loc"]) == location
