"""What a base version's build records of what it read (`datasets.v2_version.manifest`).

It keeps version 1's format, and this module is its one Python reader and writer.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Self, cast

from dfo_apis.stores.database.version_facts import (
    ManifestFacts,
    manifest_facts_document,
    manifest_facts_from_document,
)

__all__ = ["BuildRecord"]


@dataclass(frozen=True, slots=True)
class BuildRecord:
    """Members are None or empty where the record lacks them, as in older records and calculations."""

    document: Mapping[str, object]

    @classmethod
    def of(cls, facts: ManifestFacts) -> Self:
        return cls(manifest_facts_document(facts))

    @property
    def trace(self) -> Mapping[str, Any] | None:
        return self._member("trace")

    @property
    def profile(self) -> Mapping[str, Any] | None:
        return self._member("output_profile")

    @property
    def query(self) -> Mapping[str, Any] | None:
        definition = self._member("definition")
        return None if definition is None else definition.get("identity")

    @property
    def citation(self) -> Mapping[str, Any] | None:
        return self._member("citation")

    @property
    def sources(self) -> Sequence[Mapping[str, Any]]:
        citation = self.citation
        return () if citation is None else citation.get("sources", ())

    def facts(self, *, dataset_id: str, version_id: str) -> ManifestFacts:
        """Raises `VersionFactsMissing` when the record does not say when it was prepared."""
        return manifest_facts_from_document(
            self.document, subject_id=dataset_id, content_version=version_id
        )

    def _member(self, name: str) -> Mapping[str, Any] | None:
        member = self.document.get(name)
        return cast("Mapping[str, Any]", member) if isinstance(member, Mapping) else None
