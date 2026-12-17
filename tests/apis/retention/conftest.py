"""Register the Datasets fixtures the maintenance tests run under, two of them autouse, and
the slot pass world with the Presentation fixtures it reads."""

from tests.apis.datasets.support.fixtures import (  # noqa: F401 -- registers the fixtures
    refused_held_transactions,
    release_from_request_scope,
    served_summaries_are_checked,
    version_store,
)
from tests.apis.presentation.conftest import (  # noqa: F401 -- registers the fixtures
    catalogue_dir,
    release,
    release_registry,
)
from tests.apis.presentation.shares.test_slot_pass_live import (  # noqa: F401 -- fixtures
    setting,
    world,
)
