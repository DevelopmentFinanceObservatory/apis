"""Read the default facet each `StatVar` declares in the graph.

A mint serves a declared default ahead of the deployment ranking, so every read plan elects under
these declarations from its first election.

A failed read raises, since an answer elected without them would name a Spec that a mint serves
under another method. Only the options door, whose coverage is optional, continues without.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING

from dfo_data_tools.indexes.source_facts.member_folds import dataset_policy

if TYPE_CHECKING:
    from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
    from dfo_data_tools.datacommons.graph.wire.facets import FacetDefaultPolicy

type DeclaredPolicies = Mapping[str, Mapping[str, FacetDefaultPolicy]]
"""Declared defaults by `StatVar`, then by facet axis."""

NO_DECLARED_POLICIES: DeclaredPolicies = MappingProxyType({})


def read_declared_policies(
    graph: EngineGraphClient, stat_vars: Iterable[str], *, deadline: float | None
) -> DeclaredPolicies:
    """The defaults each of `stat_vars` declares, as its mint reads them.

    A default naming a member provenance reads as its dataset.

    Raises:
        GraphInfraError: the graph failed the read.
    """
    dcids = list(dict.fromkeys(stat_vars))
    if not dcids:
        return NO_DECLARED_POLICIES
    return {
        stat_var: {axis: dataset_policy(axis, policy) for axis, policy in by_axis.items()}
        for stat_var, by_axis in graph.default_facet_policies(dcids, deadline=deadline).items()
    }
