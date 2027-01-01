"""The declared status of a facet's values, from `data/method_status.json`. One file has the method
classes and both provenance lists, so one content hash covers the classification.
"""

from __future__ import annotations

import hashlib
import importlib.resources
import json
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from types import MappingProxyType
from typing import Final, Literal, cast, get_args

StatusClass = Literal["estimated", "provisional", "reported"]
_METHOD_STATUS_FILE: Final = "method_status.json"


@dataclass(frozen=True, slots=True)
class _MethodStatus:
    classes: Mapping[str, StatusClass]
    reported_provenances: frozenset[str]
    projection_methods: Mapping[str, frozenset[str]]


@cache
def method_status() -> _MethodStatus:
    """Raises:
    ValueError: a method's entry names no `StatusClass`.
    """
    raw = (importlib.resources.files(__package__) / "data" / _METHOD_STATUS_FILE).read_text("utf-8")
    entries = cast("dict[str, object]", json.loads(raw))
    classes = cast("dict[str, str]", entries["methods"])
    known = get_args(StatusClass)
    for method, status in classes.items():
        if status not in known:
            raise ValueError(
                f"{_METHOD_STATUS_FILE} classes {method!r} as {status!r}, not one of {known}"
            )
    return _MethodStatus(
        classes=MappingProxyType(cast("dict[str, StatusClass]", classes)),
        reported_provenances=frozenset(cast("list[str]", entries["reported_provenances"])),
        projection_methods=MappingProxyType(
            {
                provenance: frozenset(methods)
                for provenance, methods in cast(
                    "dict[str, list[str]]", entries["projection_methods"]
                ).items()
            }
        ),
    )


def method_status_classes() -> Mapping[str, StatusClass]:
    """A method the file leaves out is unclassed."""
    return method_status().classes


def method_status_classes_digest() -> str:
    """A record of a refused groupby sum keys on this."""
    text = json.dumps(dict(method_status_classes()), sort_keys=True, separators=(",", ":"))
    return f"sha256:{hashlib.sha256(text.encode()).hexdigest()}"


def reported_provenances() -> frozenset[str]:
    """Provenances whose method-less values count as reported, since each splits its estimates into
    a separate facet. Entries are graph provenances; for a dataset id use
    `member_folds.reported_sources`.
    """
    return method_status().reported_provenances


def declared_projection_methods(provenance: str) -> frozenset[str]:
    """Methods `provenance` uses only for years after its last actual one. Entries are graph
    provenances; for a dataset id use `member_folds.projection_methods`.
    """
    return method_status().projection_methods.get(provenance, frozenset())
