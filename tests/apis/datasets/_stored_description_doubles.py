"""Stored descriptions for tests of the native build and composed description readers."""

from pathlib import Path

from dfo_data_tools.description.records.facts import DescriptionRecord


def family_description() -> DescriptionRecord:
    """Read the recorded description of the offline family mint fixture."""
    fixture = Path(__file__).with_name("fixtures") / "family_description.json"
    return DescriptionRecord.model_validate_json(fixture.read_bytes())
