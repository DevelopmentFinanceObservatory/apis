"""`GraphClient`'s public reads delegate to its transport and three read parts. Each delegator
repeats the signature of the method it calls, so a parameter or default that drifts between the
two copies fails here."""

import inspect

import pytest

from dfo_data_tools.datacommons.graph.client import (
    GraphClient,
)
from dfo_data_tools.datacommons.graph.reads.arc_walks import (
    ArcWalks,
)
from dfo_data_tools.datacommons.graph.reads.node_arcs import (
    NodeArcReads,
)
from dfo_data_tools.datacommons.graph.reads.observations import (
    ObservationReads,
)
from dfo_data_tools.datacommons.graph.transport import (
    GraphTransport,
)

_DELEGATED: dict[type, tuple[str, ...]] = {
    GraphTransport: ("close", "source_key", "post", "post_capped_bytes"),
    NodeArcReads: (
        "node_label",
        "node_type",
        "node_labels_batch",
        "node_types_batch",
        "node_arcs",
        "node_arcs_batch",
        "exists",
        "exists_batch",
        "node_arc_values",
        "node_arcs_many",
        "node_arc_targets_many",
        "node_all_arc_targets_many",
        "node_names_many",
        "node_observation_properties_batch",
        "default_facet_policy",
        "default_facet_policies",
    ),
    ArcWalks: (
        "child_places_batch",
        "node_subjects",
        "node_arc_subjects",
        "node_subjects_many",
        "node_arc_subjects_many",
        "node_in_arcs",
        "node_closure",
        "child_dcids",
        "currency_units",
    ),
    ObservationReads: (
        "observation_facets",
        "observation_facets_batch",
        "observation_read_groups",
        "observation_facets_batch_many",
        "blocked_observation_entities",
        "seed_blocked_observation_entities",
        "variable_facets_batch",
        "entities_with_data",
        "entities_with_data_by_variable",
    ),
}


@pytest.mark.parametrize(
    ("part", "name"),
    [(part, name) for part, names in _DELEGATED.items() for name in names],
    ids=lambda value: value.__name__ if isinstance(value, type) else value,
)
def test_delegator_signature_matches_its_part(part: type, name: str) -> None:
    assert inspect.signature(getattr(GraphClient, name)) == inspect.signature(getattr(part, name))
