"""Checks the sync row ceiling after filtering and before `Frame.build`."""

from __future__ import annotations

from dfo_data_tools.materialise.vocabulary.errors import OverCeilingError
from dfo_data_tools.materialise.vocabulary.window import Coverage

DEFAULT_SYNC_CEILING_ROWS = 250_000
"""Default for callers without a limit; it is not published in capabilities."""


def check_ceiling(coverage: Coverage, *, ceiling: int = DEFAULT_SYNC_CEILING_ROWS) -> None:
    """Raises `OverCeilingError` (422, `too_many_rows`)."""
    if coverage.rows <= ceiling:
        return
    raise OverCeilingError(
        f"materialised coverage of {coverage.rows} rows exceeds the sync "
        f"materialisation ceiling of {ceiling} rows",
        detail=(
            f"materialised coverage of {coverage.rows} rows exceeds the sync "
            f"materialisation ceiling of {ceiling} rows (dimensions: "
            f"{coverage.dimensions!r})"
        ),
        ceiling_kind="rows",
        count=coverage.rows,
        cap=ceiling,
    )
