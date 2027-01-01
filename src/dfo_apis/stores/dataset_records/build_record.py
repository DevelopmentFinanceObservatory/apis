"""The record a base version's build stores of what it read (`datasets.v2_version.manifest`).

Its format is that of version 1's version record, which the versions brought across from version 1
have too. This module is the one reader and writer of it in Python."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Self, cast

from dfo_apis.stores.dataset_records.version_facts import (
    ManifestFacts,
    manifest_facts_document,
    manifest_facts_from_document,
)

__all__ = ["BuildRecord"]


@dataclass(frozen=True, slots=True)
class BuildRecord:
    """Each member is `None` or empty where the record lacks it, as older records do and as a
    calculation, which stores none, lacks them all."""

    document: Mapping[str, object]

    @classmethod
    def of(cls, facts: ManifestFacts) -> Self:
        return cls(manifest_facts_document(facts))

    @property
    def trace(self) -> Mapping[str, Any] | None:
        """What the build read: its variables, sources, facets, and conversions."""
        return self._member("trace")

    @property
    def profile(self) -> Mapping[str, Any] | None:
        """What the rows hold, by which their read is priced (`OutputProfile`)."""
        return self._member("output_profile")

    @property
    def query(self) -> Mapping[str, Any] | None:
        """The query that the build read its definition as (`DefinitionPlan.query`)."""
        definition = self._member("definition")
        return None if definition is None else definition.get("identity")

    @property
    def citation(self) -> Mapping[str, Any] | None:
        return self._member("citation")

    @property
    def sources(self) -> Sequence[Mapping[str, Any]]:
        """The sources that the citation lists, with their documentation."""
        citation = self.citation
        return () if citation is None else citation.get("sources", ())

    def facts(self, *, dataset_id: str, version_id: str) -> ManifestFacts:
        """Every fact the record holds.

        Raises:
            VersionFactsMissing: The record does not say when it was prepared.
        """
        return manifest_facts_from_document(
            self.document, subject_id=dataset_id, content_version=version_id
        )

    def _member(self, name: str) -> Mapping[str, Any] | None:
        member = self.document.get(name)
        return cast("Mapping[str, Any]", member) if isinstance(member, Mapping) else None
