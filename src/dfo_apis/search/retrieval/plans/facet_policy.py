"""Read the default facet each admitted `StatVar` declares in the graph.

A mint serves a `StatVar`'s declared default on an unbound axis ahead of the deployment
ranking (`dfo_data_tools.materialise.facets.selection.select_facet`, `dfo_data_tools.materialise.facets.group_facets.elect_group`). Search
reads the same declarations once for every admitted `StatVar`, and every read plan elects under
them from its first election (`plan_kinds.plan_pairs`, `plan_series.role_election`), so a
preview, the answer's facets, an option's coverage and a download serve one method.

A failed read raises. An answer elected without its members' declarations would name a Spec
that a mint, reading them once the graph answers, serves under another method, so the
region fails as on any other graph read its answer needs. The options door, whose coverage
is optional, returns its options without coverage instead
(`options.surface._observation_about_options_set`).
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
"""The defaults each StatVar declares, by StatVar and then by facet axis. A StatVar or axis
declaring nothing is absent."""

NO_DECLARED_POLICIES: DeclaredPolicies = MappingProxyType({})
"""The declarations of StatVars that declare nothing."""


def read_declared_policies(
    graph: EngineGraphClient, stat_vars: Iterable[str], *, deadline: float | None
) -> DeclaredPolicies:
    """The default each of `stat_vars` declares on each facet axis, the declaration a mint of
    each reads (`GraphReader.default_facet_policy`), in one read
    (`EngineGraphClient.default_facet_policies`). The origin client uses catalogue arc rows for mirrored variables
    and reads the rest in one batch, by `deadline` and the
    request deadline bound to the context. A provenance default naming a member provenance
    reads as its dataset (`dfo_data_tools.indexes.source_facts.member_folds.dataset_policy`), as a mint reads it.

    Raises:
        GraphInfraError: the graph failed the read. No ranking stands in for the
            declarations, since the answer would then serve a method its Spec's mint does not.
    """
    dcids = list(dict.fromkeys(stat_vars))
    if not dcids:
        return NO_DECLARED_POLICIES
    return {
        stat_var: {axis: dataset_policy(axis, policy) for axis, policy in by_axis.items()}
        for stat_var, by_axis in graph.default_facet_policies(dcids, deadline=deadline).items()
    }
