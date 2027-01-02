"""The one statement of what every reader of a stored definition reads.

Build, describe and the mint check all use it, so a facet one admits every one admits. `read_key`
digests every field, so a cache keyed on it covers every input that changes a read.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import rfc8785
from dfo_spec_kit import identity

from dfo_apis.stores.specs.runtime import enabled_rules, member_query
from dfo_apis.stores.specs.v2 import Family, provenance_refs
from dfo_data_tools.indexes.code_index.model.composites import DECLARED_COMPOSITES
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.views.members import MemberQuery

__all__ = ["DefinitionPlan", "definition_plan"]


@dataclass(frozen=True)
class DefinitionPlan:
    """`composite_datasets` are the component datasets of a pinned composite, which may lie outside
    the family's.
    """

    query: MemberQuery
    family: Family | None
    composite_datasets: frozenset[str]
    party_totals_left_out: bool

    @cached_property
    def read_key(self) -> str:
        """Equal keys read the same rows under one release."""
        family = self.family
        document = {
            "query": self.query.document,
            "family": None if family is None else family.id,
            "family_datasets": None if family is None else sorted(family.datasets),
            "composite_datasets": sorted(self.composite_datasets),
            "party_totals_left_out": self.party_totals_left_out,
        }
        return hashlib.sha256(rfc8785.dumps(document)).hexdigest()

    @property
    def datasets(self) -> frozenset[str] | None:
        """None admits every dataset."""
        if self.family is None:
            return None
        return self.family.datasets | self.composite_datasets

    @cached_property
    def provenances(self) -> frozenset[str] | None:
        """Datasets and their member provenances, or None when no facet is limited.

        A family with no datasets admits graph reads alone, so it limits none. Raises
        `ReleaseNotBound`.
        """
        if self.family is None or not self.family.datasets:
            return None
        datasets = self.family.datasets | self.composite_datasets
        index = get_index()
        return datasets | {
            member for dataset in datasets for member in index.provenances_of(dataset)
        }

    @property
    def scopes_facets(self) -> bool:
        return self.family is not None and bool(self.family.datasets)

    def admits_dataset(self, provenance: str) -> bool:
        datasets = self.datasets
        return datasets is None or provenance in datasets

    def admits_facet(self, provenance: str | None) -> bool:
        """A facet with no provenance is admitted only when no facet is limited."""
        return self.provenances is None or provenance in self.provenances


def definition_plan(document: Mapping[str, Any]) -> DefinitionPlan:
    """Raises `IdentityError` when the taxonomy has no family the document names."""
    if document.get("identity_version") != 2:
        return DefinitionPlan(
            query=MemberQuery(document),
            family=None,
            composite_datasets=frozenset(),
            party_totals_left_out=False,
        )
    family = _stated_family(document)
    return DefinitionPlan(
        query=member_query(document),
        family=family,
        composite_datasets=_composite_datasets(document, family),
        party_totals_left_out=document.get("party_totals") == "left_out",
    )


def _stated_family(document: Mapping[str, Any]) -> Family | None:
    family_id = document.get("family")
    if family_id is None:
        return None
    families = enabled_rules().working.families_for(document["shape"])
    family = next((f for f in families if f.id == family_id), None)
    if family is None:
        raise identity.IdentityError("schema_violation", "Unknown family for member read")
    return family


def _composite_datasets(document: Mapping[str, Any], family: Family | None) -> frozenset[str]:
    if family is None:
        return frozenset()
    return frozenset(
        recipe.dataset
        for ref in provenance_refs(document) & family.composite_sources
        if (composite := DECLARED_COMPOSITES.get(ref)) is not None
        for recipe in composite.components
    )
