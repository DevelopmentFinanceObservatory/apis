"""Materialises resolved specs into frames, content versions, and wire traces.
Reads observations through `dc_sdmx` and facet metadata through `dfo_data_tools.materialise.reads.graph`.
Depends on `dfo_platform`'s pure core, not `search`, `dfo_apis`, or FastAPI.
"""
