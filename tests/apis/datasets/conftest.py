"""Register the four Datasets fixtures, two of them autouse, for every test below this folder.

The fixtures live in `tests.apis.datasets.support.fixtures`; pytest treats a fixture imported
into a conftest as defined there.
"""

from tests.apis.datasets.support.fixtures import (  # noqa: F401 -- registers the fixtures
    refused_held_transactions,
    release_from_request_scope,
    served_summaries_are_checked,
    version_store,
)
