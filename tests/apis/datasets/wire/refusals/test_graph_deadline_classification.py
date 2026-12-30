"""Graph facet-probe deadline breaches classify as retryable 504 timeouts on mint and
retrieval routes. The fixture uses the default `observationAbout` role to reach the graph probe.
"""

from __future__ import annotations

from dfo_apis.datasets.execution.definition import classify_definition_exception
from dfo_data_tools.datacommons.graph.errors import GraphDeadlineExceededError, GraphReadError


def test_graph_deadline_exceeded_classifies_as_timeout_before_the_general_graph_read_arm():
    """The deadline arm must precede `GraphReadError` so it maps to 504, not 502."""
    deadline_problem = classify_definition_exception(GraphDeadlineExceededError("exemplar"))
    assert deadline_problem is not None
    assert deadline_problem.status == 504
    assert deadline_problem.code == "deadline_exceeded"
    assert deadline_problem.retryable is True

    read_problem = classify_definition_exception(GraphReadError("exemplar"))
    assert read_problem is not None
    assert read_problem.status == 502
    assert read_problem.code == "upstream_error"
