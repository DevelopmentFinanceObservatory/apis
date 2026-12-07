"""Read-only client for the mixer's `DC/DF_OBS/1.0.0` SDMX endpoints.

`/data` returns SDMX-CSV 2.0.0 observations. `/availability` returns
SDMX-JSON structure 2.0.0. The client exposes row and Arrow-batch readers,
plus typed query, transport, HTTP, response, and cap errors.

The package depends only on `dc_sdmx`, so Search and other consumers can use it
without importing Search-only dependencies.
"""

from __future__ import annotations

from dfo_data_tools.datacommons.sdmx.client import (
    DATA_HEDGE_AFTER_SECONDS,
    DEFAULT_PLANNING_LANES,
    Among,
    ContainedIn,
    EntityFilter,
    SdmxClient,
    place_slices,
    plan_request_chunks,
)
from dfo_data_tools.datacommons.sdmx.errors import (
    SdmxCapExceededError,
    SdmxClientError,
    SdmxContainmentFilterError,
    SdmxHttpError,
    SdmxIncompatibleVariablesError,
    SdmxMissingFilterError,
    SdmxQueryError,
    SdmxResponseError,
    SdmxRoleCeilingError,
    SdmxTransportError,
    SdmxUnexpectedResponseShapeError,
    SdmxUnsupportedFilterError,
)
from dfo_data_tools.datacommons.sdmx.results import (
    ATTRIBUTE_COLUMNS,
    DIMENSION_COLUMNS,
    REPORTING_ORGANISATION_COLUMN,
    VALUE_COLUMN,
    VARIABLE_COLUMN,
    SdmxAvailabilityResult,
    SdmxDataResult,
    SdmxFacetAggregate,
    SdmxObservation,
    aggregate_observations_by_facet,
    is_observed,
    iter_data_csv_batches,
    iter_data_csv_rows,
    observation_columns,
    observation_schema,
    observed_value,
    resolve_data_header,
)
from dfo_data_tools.datacommons.sdmx.slots import (
    ClaimedSlots,
    ClaimRefusedError,
    GetClaim,
    claiming,
)

__all__ = [
    "ATTRIBUTE_COLUMNS",
    "DATA_HEDGE_AFTER_SECONDS",
    "DEFAULT_PLANNING_LANES",
    "DIMENSION_COLUMNS",
    "REPORTING_ORGANISATION_COLUMN",
    "VALUE_COLUMN",
    "VARIABLE_COLUMN",
    "Among",
    "ClaimRefusedError",
    "ClaimedSlots",
    "ContainedIn",
    "EntityFilter",
    "GetClaim",
    "SdmxAvailabilityResult",
    "SdmxCapExceededError",
    "SdmxClient",
    "SdmxClientError",
    "SdmxContainmentFilterError",
    "SdmxDataResult",
    "SdmxFacetAggregate",
    "SdmxHttpError",
    "SdmxIncompatibleVariablesError",
    "SdmxMissingFilterError",
    "SdmxObservation",
    "SdmxQueryError",
    "SdmxResponseError",
    "SdmxRoleCeilingError",
    "SdmxTransportError",
    "SdmxUnexpectedResponseShapeError",
    "SdmxUnsupportedFilterError",
    "aggregate_observations_by_facet",
    "claiming",
    "is_observed",
    "iter_data_csv_batches",
    "iter_data_csv_rows",
    "observation_columns",
    "observation_schema",
    "observed_value",
    "place_slices",
    "plan_request_chunks",
    "resolve_data_header",
]
