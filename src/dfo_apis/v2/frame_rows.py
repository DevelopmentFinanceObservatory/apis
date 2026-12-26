"""The `/v2` read of a component's rows (`row_projection`), whose names are read from the graph as
they are served, with a failed label read a retryable `503` and projected rows past the component
bound `select_limit_exceeded`."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from dfo_spec_kit.identity.core import IdentityError

from dfo_apis.datasets.analysis.builds.ranks import holds_ranks
from dfo_apis.datasets.doors.minting.definition import sdmx_deadline
from dfo_apis.datasets.serving.builds.native_units import NativeBasis
from dfo_apis.datasets.serving.builds.price_basis import (
    NativePrices,
    version_price_basis,
    version_prices,
)
from dfo_apis.datasets.wire.refusals.store_errors import (
    DatasetsStoreUnavailable,
    store_answering,
)
from dfo_apis.presentation.components import row_projection
from dfo_apis.presentation.components.selection import (
    ROW_ENVELOPE_BYTES,
    SelectionRejected,
    bounded_rows,
    envelope_bytes,
)
from dfo_apis.stores.database.v2_versions import Version
from dfo_apis.stores.specs.errors import SpecRegistryError
from dfo_apis.v2.builds import CAPACITY_RETRY_AFTER_SECONDS
from dfo_apis.v2.problems import ProblemError
from dfo_apis.v2.runtime import DatasetsRuntime
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline
from dfo_data_tools.platform.telemetry.job_output import key_digest

logger = logging.getLogger(__name__)


def _labels_unavailable() -> ProblemError:
    return ProblemError(
        "service_unavailable",
        detail="The labels of these rows could not be read.",
        retry_after=CAPACITY_RETRY_AFTER_SECONDS,
    )


def native_prices_of(runtime: DatasetsRuntime, version: Version | None) -> NativePrices:
    """What is known of the prices of the native units of `version` (`version_prices`). A read of
    the versions under it that fails leaves them not known, so that its rows are served with the
    units they state."""
    if version is None:
        return NativePrices()
    try:
        with store_answering("the read of the versions under a component"):
            return version_prices(
                version,
                runtime.definition_deps().code_index,
                datasets=runtime.store,
                deadline=bounded_deadline(None),
            )
    except DatasetsStoreUnavailable as exc:
        logger.warning("component_prices_unread sqlstate=%s", exc.sqlstate)
        return NativePrices()


def ordinal_of(runtime: DatasetsRuntime, version: Version | None) -> bool:
    """Whether the values of `version` are ranks (`holds_ranks`). Steps that cannot be read say
    nothing, so its rows are drawn as any other values are."""
    if version is None:
        return False
    try:
        with store_answering("the read of the steps of a component's version"):
            return holds_ranks(version, datasets=runtime.store, deadline=bounded_deadline(None))
    except (DatasetsStoreUnavailable, SpecRegistryError, IdentityError) as exc:
        logger.warning("component_steps_unread cause=%s", type(exc).__name__)
        return False


def price_basis_of(
    runtime: DatasetsRuntime, version: Version, *, prices: NativePrices | None = None
) -> Callable[[object], NativeBasis | None]:
    """The basis the units of the rows of `version` are named at, by `stat_var`
    (`version_price_basis`), at the `prices` the caller has read (`native_prices_of`)."""
    return version_price_basis(
        version,
        runtime.definition_deps().code_index,
        datasets=runtime.store,
        prices=native_prices_of(runtime, version) if prices is None else prices,
    )


def served_rows(
    runtime: DatasetsRuntime,
    rows: Sequence[Mapping[str, object]],
    *,
    version: Version | None,
    component: str | None = None,
    names: Mapping[str, str] | None = None,
    prices: NativePrices | None = None,
) -> list[dict[str, Any]]:
    """A component's `payload.rows` (`row_projection.served_rows`), the rows of `version`, `None`
    for a saved v1 card on a frame with no v2 version, with the label read
    stopping at the deadline the definition and options routes take
    (`definition.sdmx_deadline`). A read
    of `component` refused for the bound logs `component_rows_over_bound` at warning with
    the component, its projected rows and their bytes (`selection.envelope_bytes`), so a card
    whose labels outgrew the bound is found. `prices` are those of the native units
    (`native_prices_of`), which are read here where the caller has not.

    Raises:
        ProblemError: a retryable `503 service_unavailable` with `Retry-After` when the graph
            read fails, and
            `select_limit_exceeded` for projected rows past the component bound.
    """
    if not rows:
        return []
    deps = runtime.definition_deps()
    deadline = sdmx_deadline(runtime.settings.definition_timeout_seconds)
    try:
        projected = row_projection.projected_rows(
            deps.enrichment,
            deps.code_index,
            rows,
            version=version,
            deadline=deadline,
            datasets=runtime.store,
            names=names,
            prices=native_prices_of(runtime, version) if prices is None else prices,
        )
    except GraphReadError:
        raise _labels_unavailable() from None
    try:
        return bounded_rows(projected)
    except SelectionRejected as exc:
        if component is not None:
            logger.warning(
                "component_rows_over_bound component_digest=%s rows=%d bytes=%d bound=%d",
                key_digest("component", component),
                len(projected),
                envelope_bytes(projected),
                ROW_ENVELOPE_BYTES,
            )
        raise ProblemError("select_limit_exceeded", detail=exc.detail, pointer="/select") from None


__all__ = ["native_prices_of", "price_basis_of", "served_rows"]
