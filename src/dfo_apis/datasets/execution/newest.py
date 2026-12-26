"""Identify and classify errors while resolving a dataset's newest frame."""

from __future__ import annotations

from dfo_apis.datasets.analysis.runner.runtime import classify_analysis_exception
from dfo_apis.datasets.execution.definition import classify_definition_exception
from dfo_apis.datasets.execution.registration import classify_register_exception
from dfo_apis.datasets.serving.operations.store import classify_operation_store_exception
from dfo_apis.datasets.serving.reads.file_refusal import classify_files_exception
from dfo_apis.datasets.store_errors import classify_store_exception
from dfo_apis.datasets.wire.refusals.mint import classify_mint_exception
from dfo_apis.datasets.wire.refusals.operations import classify_meta_exception
from dfo_data_tools.platform.web.doors import combine_classifiers
from dfo_data_tools.platform.wire.codes import bound_registry_endpoint, registered_status
from dfo_data_tools.platform.wire.problem import Refusal


def _status(code: str, endpoint: str) -> int | None:
    """The status the code registry gives `code` on `endpoint`, `None` where it gives none."""
    try:
        with bound_registry_endpoint(endpoint):
            return registered_status(code)
    except LookupError:
        return None


def resolve_endpoint(exc: BaseException) -> str | None:
    """The registry endpoint whose statuses classify `exc`, a failure resolving a bare
    `spec_id`, `None` for a refusal neither reads: `datasets.analysis`, whose resolve this is,
    else `datasets.exports`, which registers the rendering refusals a rebuild raises and the
    analysis door serves none of. A non-refusal classifies under the first."""
    if not isinstance(exc, Refusal):
        return "datasets.analysis"
    for endpoint in ("datasets.analysis", "datasets.exports"):
        if _status(exc.code, endpoint) is not None:
            return endpoint
    return None


# The classifiers of failures reachable from a frame's reads and rebuilds, in
# their v1 surface order. Publish-body errors are handled by the publish route.
classify_newest_exception = combine_classifiers(
    classify_meta_exception,
    classify_register_exception,
    classify_mint_exception,
    classify_definition_exception,
    classify_files_exception,
    classify_analysis_exception,
    classify_store_exception,
    classify_operation_store_exception,
)
