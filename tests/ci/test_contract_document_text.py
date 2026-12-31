"""The v2 contract text states present facts: no working labels,
decision references, internal documents or provisional markers."""

import importlib.util
import re
from pathlib import Path
from types import ModuleType

import pytest
import yaml

_V2 = Path(__file__).resolve().parents[2] / "contract" / "v2"
_CHECKED = ("openapi.yaml", "policy.md")
_spec = importlib.util.spec_from_file_location("policy", _V2 / "policy.py")
policy: ModuleType = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(policy)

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


def test_the_policy_check_refuses_a_route_number(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "openapi.yaml").write_text(
        "info: {description: Compatibility. None.}\nx-limits: {}\nx-problem-registry: {}\n"
        "paths:\n  /v2:\n    get:\n      description: As routes 13 to 15 do.\n"
    )
    monkeypatch.setattr(policy, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="/paths/~1v2/get/description"):
        policy.render()


# The public repositories that call an operation, this repository's evaluation, and the analytics jobs.
_CALLERS = {"website", "ai", "evaluation", "analytics jobs"}


def test_every_internal_operation_alone_names_its_callers() -> None:
    document = yaml.safe_load((_V2 / "openapi.yaml").read_text(encoding="utf-8"))
    faults = []
    for path, item in document["paths"].items():
        for method, operation in item.items():
            callers = operation.get("x-called-by")
            if path.startswith("/internal/"):
                named = isinstance(callers, list) and callers and set(callers) <= _CALLERS
                right = named and operation.get("x-internal") is True
            else:
                right = callers is None and "x-internal" not in operation
            if not right:
                faults.append(f"{method.upper()} {path}: x-called-by {callers}")
    assert not faults, faults
