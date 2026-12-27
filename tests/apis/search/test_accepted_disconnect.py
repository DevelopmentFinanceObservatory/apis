"""A client can leave after accepted, before the first upstream read."""

from __future__ import annotations

from functools import partial
from unittest.mock import MagicMock

import pytest

from dfo_apis.search.retrieval.clients.graph import UN_REFUSED
from dfo_apis.search.retrieval.clients.graph_client import LiveGraphClient
from dfo_apis.search.runtime.errors import GraphDeadlineFailure, GraphInfraError


@pytest.mark.parametrize(
    ("failure", "resolved"),
    [(GraphDeadlineFailure, None), (partial(GraphInfraError, upstream_status=403), UN_REFUSED)],
    ids=["deadline", "refused"],
)
def test_a_failed_un_resolve_says_if_it_may_answer_later_and_does_not_log_the_query(
    caplog, failure, resolved
):
    client = MagicMock(spec=LiveGraphClient)
    query = "sensitive-question-marker"
    client._client = MagicMock()
    client._client.resolve_indicators.side_effect = failure(query)
    assert LiveGraphClient._resolve_un(client, query, deadline=1) is resolved
    assert "UN System Data Commons resolve failed" in caplog.text
    assert query not in caplog.text
