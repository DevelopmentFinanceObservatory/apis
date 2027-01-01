"""Typed access to the platform code registry and its sibling registries.

`registries/` is canonical. The packaged copies are byte-identical mirrors, which the
`tools/validate_*.py` scripts check.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import resources
from types import MappingProxyType
from typing import Any, Literal

Classification = Literal["refusal", "warning"]
FlowAxis = Literal["origin", "destination"]


@dataclass(frozen=True, slots=True)
class CodeMapping:
    """`http_status` is set only when `channel` is `"problem_details"`."""

    endpoint: str
    channel: str
    http_status: int | None = None


@dataclass(frozen=True, slots=True)
class CodeEntry:
    code: str
    classification: Classification
    definition: str
    owning_contract: str
    owner: str
    introduced_in: str
    mappings: tuple[CodeMapping, ...]

    def permits(self, *, endpoint: str, channel: str) -> bool:
        return any(
            mapping.endpoint == endpoint and mapping.channel == channel
            for mapping in self.mappings
        )


class CodeRegistry:
    def __init__(self, *, format_version: int, entries: tuple[CodeEntry, ...]) -> None:
        self.format_version = format_version
        self.entries = entries
        self._by_code = {entry.code: entry for entry in entries}

    def __getitem__(self, code: str) -> CodeEntry:
        return self._by_code[code]

    def __contains__(self, code: str) -> bool:
        return code in self._by_code

    def __iter__(self) -> Any:
        return iter(self.entries)

    def __len__(self) -> int:
        return len(self.entries)

    @property
    def codes(self) -> frozenset[str]:
        return frozenset(self._by_code)


def _entry_from_json(raw: dict[str, Any]) -> CodeEntry:
    return CodeEntry(
        code=raw["code"],
        classification=raw["classification"],
        definition=raw["definition"],
        owning_contract=raw["owning_contract"],
        owner=raw["owner"],
        introduced_in=raw["introduced_in"],
        mappings=tuple(CodeMapping(**mapping) for mapping in raw["mappings"]),
    )


_CODES_FORMAT_VERSION = 3


def load_registry() -> CodeRegistry:
    """Raises:
    ValueError: The file's `format_version` is not the one this loader reads.
    """
    raw_text = (
        resources.files("dfo_spec_kit.registry")
        .joinpath("codes.json")
        .read_text(encoding="utf-8")
    )
    return _registry_from_json(json.loads(raw_text))


def _registry_from_json(data: dict[str, Any]) -> CodeRegistry:
    if data["format_version"] != _CODES_FORMAT_VERSION:
        raise ValueError(
            f"codes.json has format_version {data['format_version']!r}; "
            f"this loader reads {_CODES_FORMAT_VERSION}"
        )
    entries = tuple(_entry_from_json(entry) for entry in data["entries"])
    return CodeRegistry(format_version=data["format_version"], entries=entries)


REGISTRY: CodeRegistry = load_registry()


@dataclass(frozen=True, slots=True)
class LimitName:
    name: str
    definition: str
    owning_contract: str


def load_limit_names() -> Mapping[str, LimitName]:
    raw_text = (
        resources.files("dfo_spec_kit.registry")
        .joinpath("limit-names.json")
        .read_text(encoding="utf-8")
    )
    entries = (LimitName(**raw) for raw in json.loads(raw_text)["entries"])
    return MappingProxyType({entry.name: entry for entry in entries})


LIMIT_NAMES: Mapping[str, LimitName] = load_limit_names()


@dataclass(frozen=True, slots=True)
class WarningReason:
    """`params` lists the (name, definition) pairs beside `why`, sorted by name."""

    code: str
    reason: str
    definition: str
    params: tuple[tuple[str, str], ...] = ()


_WARNING_REASONS_FORMAT_VERSION = 1


def load_warning_reasons() -> Mapping[str, Mapping[str, WarningReason]]:
    """Raises:
    ValueError: An unread `format_version`, or a reason listed twice for a code.
    """
    raw_text = (
        resources.files("dfo_spec_kit.registry")
        .joinpath("warning-reasons.json")
        .read_text(encoding="utf-8")
    )
    return _warning_reasons_from_json(json.loads(raw_text))


def _warning_reasons_from_json(
    data: dict[str, Any],
) -> Mapping[str, Mapping[str, WarningReason]]:
    if data["format_version"] != _WARNING_REASONS_FORMAT_VERSION:
        raise ValueError(
            f"warning-reasons.json has format_version {data['format_version']!r}; "
            f"this loader reads {_WARNING_REASONS_FORMAT_VERSION}"
        )
    by_code: dict[str, dict[str, WarningReason]] = {}
    for raw in data["entries"]:
        entry = WarningReason(
            code=raw["code"],
            reason=raw["reason"],
            definition=raw["definition"],
            params=tuple(sorted(raw.get("params", {}).items())),
        )
        reasons = by_code.setdefault(entry.code, {})
        if entry.reason in reasons:
            raise ValueError(
                f"warning-reasons.json lists {entry.code}/{entry.reason} twice"
            )
        reasons[entry.reason] = entry
    return MappingProxyType(
        {code: MappingProxyType(reasons) for code, reasons in by_code.items()}
    )


WARNING_REASONS: Mapping[str, Mapping[str, WarningReason]] = load_warning_reasons()


def load_flow_role_axes() -> Mapping[str, FlowAxis]:
    raw_text = (
        resources.files("dfo_spec_kit.registry")
        .joinpath("flow-role-axes.json")
        .read_text(encoding="utf-8")
    )
    entries = json.loads(raw_text)["entries"]
    return MappingProxyType({raw["role"]: raw["axis"] for raw in entries})


FLOW_ROLE_AXES: Mapping[str, FlowAxis] = load_flow_role_axes()

__all__ = [
    "FLOW_ROLE_AXES",
    "LIMIT_NAMES",
    "REGISTRY",
    "WARNING_REASONS",
    "Classification",
    "CodeEntry",
    "CodeMapping",
    "CodeRegistry",
    "FlowAxis",
    "LimitName",
    "WarningReason",
    "load_flow_role_axes",
    "load_limit_names",
    "load_registry",
    "load_warning_reasons",
]
