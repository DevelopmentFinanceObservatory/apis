"""Read-only client for the mixer's `DC/DF_OBS/1.0.0` SDMX endpoints.

`/data` returns SDMX-CSV 2.0.0 observations. `/availability` returns
SDMX-JSON structure 2.0.0. The client exposes row and Arrow-batch readers,
plus typed query, transport, HTTP, response, and cap errors.

The package depends only on `dfo_data_tools.datacommons.sdmx`, so Search and other consumers can use it
without importing Search-only dependencies.
"""
