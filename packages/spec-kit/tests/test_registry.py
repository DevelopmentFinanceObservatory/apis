"""Tests for dfo_spec_kit.registry: the typed code-registry loader.

Exercises the packaged registry mirror through the public
CodeRegistry/CodeEntry/CodeMapping surface, plus a byte-identity check
against the canonical `registries/codes.json` at the repo root (the same
check `tools/validate_registry.py` runs in CI).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from dfo_spec_kit.registry import (
    FLOW_ROLE_AXES,
    LIMIT_NAMES,
    REGISTRY,
    WARNING_REASONS,
    CodeEntry,
    CodeMapping,
    _registry_from_json,
    _warning_reasons_from_json,
    load_registry,
)

_REASON = {
    "code": "bilateral_reading_unavailable",
    "reason": "scope_undecided",
    "definition": "A reason.",
}

# The API checkout stores the registry in contract. The mirror stores it at the root.
_REPO_ROOT = Path(__file__).resolve().parents[3]
if (_REPO_ROOT / "contract" / "registries").is_dir():
    _REPO_ROOT = _REPO_ROOT / "contract"
_CANONICAL_PATH = _REPO_ROOT / "registries" / "codes.json"
_MIRROR_PATH = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "dfo_spec_kit"
    / "registry"
    / "codes.json"
)


def test_mirror_is_byte_identical_to_canonical_registry() -> None:
    """The packaged mirror must never drift from the canonical registry --
    the same invariant tools/validate_registry.py enforces in CI."""
    assert _MIRROR_PATH.read_bytes() == _CANONICAL_PATH.read_bytes()


def test_registry_loads_a_non_empty_set_of_entries() -> None:
    assert len(REGISTRY) > 0
    assert len(REGISTRY.entries) == len(REGISTRY)


def test_registry_supports_lookup_by_code() -> None:
    entry = REGISTRY["variable_not_resolved"]
    assert isinstance(entry, CodeEntry)
    assert entry.code == "variable_not_resolved"
    assert entry.classification == "refusal"
    assert "variable_not_resolved" in REGISTRY
    assert "variable_not_resolved" in REGISTRY.codes


def test_unknown_code_lookup_raises_key_error() -> None:
    assert "not_a_real_code" not in REGISTRY
    try:
        REGISTRY["not_a_real_code"]
    except KeyError:
        pass
    else:
        raise AssertionError("expected KeyError for an unregistered code")


def test_entry_mappings_expose_endpoint_channel_and_status() -> None:
    assert REGISTRY["facet_binding_unsupported"].mappings == (
        CodeMapping(endpoint="mcp.tools", channel="mcp_refusal"),
        CodeMapping(endpoint="v2", channel="problem_details", http_status=422),
    )


def test_permits_matches_an_endpoint_and_channel_of_one_mapping() -> None:
    entry = REGISTRY["facet_binding_unsupported"]
    assert entry.permits(endpoint="mcp.tools", channel="mcp_refusal")
    assert not entry.permits(endpoint="mcp.tools", channel="problem_details")


def test_registry_loader_refuses_another_format_version() -> None:
    with pytest.raises(ValueError):
        _registry_from_json({"format_version": 2, "entries": []})


def test_load_registry_returns_an_independent_equivalent_instance() -> None:
    """load_registry() re-parses the packaged JSON on every call. A second
    call must agree with the module-level REGISTRY without being the same
    object."""
    reloaded = load_registry()
    assert reloaded is not REGISTRY
    assert reloaded.format_version == REGISTRY.format_version
    assert [e.code for e in reloaded.entries] == [e.code for e in REGISTRY.entries]


def test_entries_are_sorted_by_code() -> None:
    codes = [entry.code for entry in REGISTRY.entries]
    assert codes == sorted(codes)


@pytest.mark.parametrize(
    "name", ["flow-role-axes.json", "limit-names.json", "warning-reasons.json"]
)
def test_mirror_is_byte_identical_to_canonical_registry_file(name: str) -> None:
    assert (_MIRROR_PATH.parent / name).read_bytes() == (
        _REPO_ROOT / "registries" / name
    ).read_bytes()


def test_limit_names_are_keyed_by_name() -> None:
    entry = LIMIT_NAMES["MAX_TABLE_ROWS"]
    assert entry.name == "MAX_TABLE_ROWS"
    assert entry.owning_contract == "presentation"
    assert all(key == value.name for key, value in LIMIT_NAMES.items())


def test_flow_role_axes_place_every_role_on_one_axis() -> None:
    assert FLOW_ROLE_AXES == {
        "provider": "origin",
        "creditor": "origin",
        "source": "origin",
        "financingProvider": "origin",
        "financingExtender": "origin",
        "recipient": "destination",
        "debtor": "destination",
        "target": "destination",
        "financingRecipient": "destination",
    }


def test_warning_reasons_are_keyed_by_code_then_reason() -> None:
    entry = WARNING_REASONS["bilateral_reading_unavailable"]["slot_not_served"]
    assert (entry.code, entry.reason) == (
        "bilateral_reading_unavailable",
        "slot_not_served",
    )
    assert [name for name, _ in entry.params] == ["slot"]
    assert all(
        code == value.code and reason == value.reason
        for code, reasons in WARNING_REASONS.items()
        for reason, value in reasons.items()
    )


def test_warning_reasons_are_hashable() -> None:
    entry = WARNING_REASONS["bilateral_reading_unavailable"]["slot_not_served"]
    assert hash(entry) == hash(entry)


@pytest.mark.parametrize(
    "data",
    [
        pytest.param({"format_version": 2, "entries": []}, id="format-version"),
        pytest.param(
            {"format_version": 1, "entries": [_REASON, _REASON]}, id="duplicate"
        ),
    ],
)
def test_warning_reasons_loader_refuses(data: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        _warning_reasons_from_json(data)
