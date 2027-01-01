"""The definition plan of a stored definition is the one statement of what every reader of it reads.

A build (`dfo_apis.datasets.serving.builds.engine_query`) reads a version 2 definition through `read_plan`.
So do a describe and the options it
lists (`search.engine.region.definition_read`), and the describe's stored-id mint check
(`search.engine.region.definition_ground.minted_answer`). A facet one of them admits is one every other admits:

- `query`, what the definition asks of the data (`runtime.member_query`),
- `datasets`, the datasets the definition's family admits, namely the family's `datasets`. Where
  the definition pins a declared composite the family lists in `composite_sources`,
  they include the dataset of every one of the composite's component recipes (`DECLARED_COMPOSITES`). A
  composite reads its components' tables, which may lie outside the family's datasets
  (the CRS-inclusive composite reads ONE's imputed multilateral table beside the CRS),
- `provenances`, the facet provenances those datasets admit: every dataset and every member
  provenance the bound release's code index lists for it (`CodeIndex.provenances_of`), the one
  set the describe's catalogue scope and every facet filter read, and
- `party_totals_left_out`, whether a read leaves the group totals of the open party roles out
  (`dfo_apis.datasets.frames.party_totals`).

`read_key` digests every one of these, so a cache that keys a read on it keys every input that
changes what the read returns.

A definition with no family, and every spec1 definition, has the plan of its identity as
stored, which admits every provenance.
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
    """What a read of one stored definition reads. `family` is the working taxonomy's family
    the definition states, `None` for one stating none. `composite_datasets` are the datasets
    of the components of the declared composite the definition pins, where its family lists
    that composite."""

    query: MemberQuery
    family: Family | None
    composite_datasets: frozenset[str]
    party_totals_left_out: bool

    @cached_property
    def read_key(self) -> str:
        """The sha256 hex digest of the RFC 8785 canonical JSON of every field that changes what
        a read under the plan returns: `query`, the family's id and the datasets it admits,
        `composite_datasets` and `party_totals_left_out`. Two plans with equal keys read the
        same rows under one release."""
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
        """The datasets a read may elect, `None` when the plan admits every one."""
        if self.family is None:
            return None
        return self.family.datasets | self.composite_datasets

    @cached_property
    def provenances(self) -> frozenset[str] | None:
        """The facet provenances the plan admits, `None` when it limits no facet: every one of
        `datasets` and every member provenance the bound release's code index lists for it
        (`CodeIndex.provenances_of`). A family with no datasets admits graph reads alone, so
        it limits none. Read from the release bound at the first call.

        Raises:
            ReleaseNotBound: no release is bound.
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
        """Whether a graph read's facets are limited to `provenances`."""
        return self.family is not None and bool(self.family.datasets)

    def admits_dataset(self, provenance: str) -> bool:
        """Whether the plan admits a member the code index elected from `provenance`."""
        datasets = self.datasets
        return datasets is None or provenance in datasets

    def admits_facet(self, provenance: str | None) -> bool:
        """Whether the plan admits a graph facet of `provenance`, one of `provenances`. A facet
        with no provenance is admitted only by a plan that limits no facet."""
        return self.provenances is None or provenance in self.provenances


def definition_plan(document: Mapping[str, Any]) -> DefinitionPlan:
    """The definition plan of the stored base identity `document`, at either identity version.

    Raises:
        dfo_spec_kit.identity.IdentityError: `schema_violation` when the working taxonomy
            states no family `document` names for its shape, and what
            `member_query` raises.
    """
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
