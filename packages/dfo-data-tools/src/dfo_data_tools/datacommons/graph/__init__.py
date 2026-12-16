"""Shared client for Data Commons `/v2/node`, `/v2/observation` and `/v2/resolve` reads.

`GraphClient` serves `dfo_data_tools.materialise` and `graph_api` directly. Search adds an adapter for its
result types. This module stays independent of Search so all consumers can share the client.
"""
