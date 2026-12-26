from __future__ import annotations

from dfo_apis.datasets.wire.codes.materialise import (
    signing_failure_is_permanent,
)
from dfo_apis.datasets.wire.codes.snapshot import (
    SnapshotSigningFailed,
)
from dfo_apis.datasets.wire.refusals.mint import classify_mint_exception
from dfo_data_tools.platform.wire.problem import ProblemSpec


def classify_files_exception(exc: BaseException) -> ProblemSpec | None:
    if isinstance(exc, SnapshotSigningFailed):
        # Stored bytes are unchanged. Permanent signing failures map to 500.
        # Transient or unknown causes map to retryable 503.
        if signing_failure_is_permanent(
            error_class_name=exc.error_class_name, status_code=exc.status_code
        ):
            return ProblemSpec(
                status=500,
                code="internal_error",
                detail=str(exc),
                retryable=False,
                log=(
                    "Datasets download door failed to sign a GET url for a stored artifact "
                    f"for a permanent, operator-clearable reason: {exc}"
                ),
                log_traceback=True,
            )
        return ProblemSpec(
            status=503,
            code="service_unavailable",
            detail="signing this snapshot's artifact download url failed; retry",
            retryable=True,
            log=f"Datasets download door failed to sign a GET url for a stored artifact: {exc}",
            log_traceback=True,
        )
    # A selector render raises the mint's rendering refusals, which its classifier maps.
    return classify_mint_exception(exc)
