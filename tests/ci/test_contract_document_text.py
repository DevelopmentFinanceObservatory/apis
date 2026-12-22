"""The v2 contract text and its maintainer notes state present facts: no working labels,
decision references, internal documents or provisional markers."""

import re
from pathlib import Path

import pytest

_V2 = Path(__file__).resolve().parents[2] / "contract" / "v2"
_CHECKED = ("openapi.yaml", "policy.md", "openapi.notes.yaml")

# Each pattern is a label that names a working document, a decision or an open value.
_LABELS = {
    "open-value marker": r"\[A\]",
    "issue label": r"\bI-\d+\b",
    "ruling reference": r"(?i)\bruling\b",
    "design document": r"(?i)contract design|design-review",
    "pending decision": r"(?i)\b(?:is|are|to be) decided\b|\bundecided\b|\bTBD\b|\bTODO\b",
    "entry or section number": r"(?i)\b(?:entry|section) \d+\b",
    "external design link": r"(?m)^externalDocs:",
    "working extension": r"\bx-(?:note|ruling|provisional)\b",
    "build process": r"\bCI\b",
}


@pytest.mark.parametrize("name", _CHECKED)
@pytest.mark.parametrize("label", _LABELS)
def test_the_published_contract_carries_no_working_label(name: str, label: str) -> None:
    text = (_V2 / name).read_text(encoding="utf-8")
    found = [
        f"{text.count(chr(10), 0, match.start()) + 1}: {match.group()}"
        for match in re.finditer(_LABELS[label], text)
    ]
    assert not found, found
