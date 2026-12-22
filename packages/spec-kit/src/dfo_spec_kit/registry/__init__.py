"""Typed access to the platform code registry.

The registry (`registries/codes.json` at the repo root. See
`schemas/registry/README.md` and `registries/README.md` for the format it
validates against) is the platform's single, language-neutral catalogue of
permanent warning and refusal codes. `registries/codes.json` stays canonical;
`codes.json` in this package is a byte-identical mirror kept in sync by
`tools/validate_registry.py`, which fails loudly if the two ever diverge.

This module loads the packaged mirror through `importlib.resources`, so it
works the same from an installed wheel as from a repo checkout, and exposes
it as a small set of frozen dataclasses answering: what codes exist, what is
each one's classification, and which endpoint/door/channel combinations is
each permitted on. `REGISTRY` is the packaged registry, loaded once at import
time. `load_registry` is exposed separately for a caller that wants to parse
a different registry snapshot (e.g. in a test).

The limit-name registry (`registries/limit-names.json`, mirrored the same way
and checked by `tools/validate_limit_registry.py`) lists the values a
`resource_exhausted` problem body contains in `limit_name`. `LIMIT_NAMES` is
that registry, keyed by name.

The warning-reason registry (`registries/warning-reasons.json`, mirrored the
same way and checked by `tools/validate_warning_reasons.py`) lists the values
a warning contains in `params.why`. `WARNING_REASONS` is that registry, keyed
by code and then by reason.

The flow role-axis registry (`registries/flow-role-axes.json`, mirrored the
same way and checked by `tools/validate_flow_role_axes.py`) places each party
role name of a flow on the `origin` or `destination` axis. `FLOW_ROLE_AXES` is
that registry, keyed by role name.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import resources
from types import MappingProxyType
from typing import Any, Literal

Classification = Literal["refusal", "warning"]
Lifecycle = Literal["active", "retired"]
FlowAxis = Literal["origin", "destination"]


@dataclass(frozen=True, slots=True)
class CodeMapping:
    """One endpoint/door/channel combination a code is allowed to appear on.

    `operations` names the HTTP operations of `endpoint` the code appears on,
    each as its method and published path (`"GET /api/graph/node/{dcid}"`),
    sorted. It is `None` only on `platform.any` and `mcp.tools`, which name
    no route. `doors` is `None` when the mapping applies regardless of door
    (the registry format's convention for an omitted `doors` member).
    `http_status` is set only when `channel` is `"problem_details"`.
    `documents` names the contracts that own a mapping on `platform.any`,
    `"v1"`, `"v2"` or both, and is `None` on every other endpoint.
    """

    endpoint: str
    channel: str
    doors: tuple[str, ...] | None = None
    http_status: int | None = None
    operations: tuple[str, ...] | None = None
    documents: tuple[str, ...] | None = None


@dataclass(frozen=True, slots=True)
class CodeEntry:
    """One registered warning or refusal code."""

    code: str
    classification: Classification
    definition: str
    owning_contract: str
    owner: str
    introduced_in: str
    mappings: tuple[CodeMapping, ...]
    lifecycle: Lifecycle

    def permits(
        self,
        *,
        endpoint: str,
        channel: str,
        door: str | None = None,
        operation: str | None = None,
    ) -> bool:
        """Whether this code is registered to appear on `endpoint`/`channel`.

        `door`, when given, additionally requires the matching mapping to
        either omit `doors` (applies regardless of door) or
        list `door` among the ones it declares. `operation`, when given, a
        method and published path such as `"DELETE /api/presentation/shares/
        {share_id}"`, additionally requires the matching mapping to list it
        among its `operations`. A mapping on `platform.any` or `mcp.tools`
        omits `operations` and never matches a given `operation`, so a caller
        checking those endpoints omits it.
        """
        return any(
            mapping.endpoint == endpoint
            and mapping.channel == channel
            and (door is None or mapping.doors is None or door in mapping.doors)
            and (operation is None or operation in (mapping.operations or ()))
            for mapping in self.mappings
        )


class CodeRegistry:
    """Every entry in the platform code registry, keyed by `code`.

    Construct via `load_registry`. `REGISTRY` is the packaged registry
    loaded once at import time.
    """

    def __init__(self, *, format_version: int, entries: tuple[CodeEntry, ...]) -> None:
        self.format_version = format_version
        self.entries = entries
        self._by_code = {entry.code: entry for entry in entries}

    def __getitem__(self, code: str) -> CodeEntry:
        """The entry for `code`. Raises `KeyError` if `code` is not registered."""
        return self._by_code[code]

    def __contains__(self, code: str) -> bool:
        return code in self._by_code

    def __iter__(self) -> Any:
        return iter(self.entries)

    def __len__(self) -> int:
        return len(self.entries)

    @property
    def codes(self) -> frozenset[str]:
        """Every registered code spelling, active and retired alike."""
        return frozenset(self._by_code)


def _mapping_from_json(raw: dict[str, Any]) -> CodeMapping:
    doors = raw.get("doors")
    operations = raw.get("operations")
    documents = raw.get("documents")
    return CodeMapping(
        endpoint=raw["endpoint"],
        channel=raw["channel"],
        doors=tuple(doors) if doors is not None else None,
        http_status=raw.get("http_status"),
        operations=tuple(operations) if operations is not None else None,
        documents=tuple(documents) if documents is not None else None,
    )


def _entry_from_json(raw: dict[str, Any]) -> CodeEntry:
    return CodeEntry(
        code=raw["code"],
        classification=raw["classification"],
        definition=raw["definition"],
        owning_contract=raw["owning_contract"],
        owner=raw["owner"],
        introduced_in=raw["introduced_in"],
        mappings=tuple(_mapping_from_json(m) for m in raw["mappings"]),
        lifecycle=raw["lifecycle"],
    )


_CODES_FORMAT_VERSION = 2


def load_registry() -> CodeRegistry:
    """Load and parse the packaged registry mirror (`registry/codes.json`).

    Raises:
        ValueError: The file's `format_version` is not the one this loader
            reads.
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
    """One limit a `resource_exhausted` refusal can name in `limit_name`."""

    name: str
    definition: str
    owning_contract: str


def load_limit_names() -> Mapping[str, LimitName]:
    """Load and parse the packaged limit-name mirror (`registry/limit-names.json`),
    keyed by name."""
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
    """One reason a warning of `code` can name in `params.why`.

    `params` lists each param the warning contains beside `why` for this
    reason as a (name, definition) pair, sorted by name, and is empty when
    the reason adds none.
    """

    code: str
    reason: str
    definition: str
    params: tuple[tuple[str, str], ...] = ()


_WARNING_REASONS_FORMAT_VERSION = 1


def load_warning_reasons() -> Mapping[str, Mapping[str, WarningReason]]:
    """Load and parse the packaged warning-reason mirror
    (`registry/warning-reasons.json`), keyed by code and then by reason.

    Raises:
        ValueError: The file's `format_version` is not the one this loader
            reads, or it lists one reason twice for a code.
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
    """Load and parse the packaged flow role-axis mirror
    (`registry/flow-role-axes.json`), keyed by role name."""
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
    "Lifecycle",
    "LimitName",
    "WarningReason",
    "load_flow_role_axes",
    "load_limit_names",
    "load_registry",
    "load_warning_reasons",
]
