"""The search catalogue: what DFO contains and example questions to ask of it.

`python -m dfo_apis.search.service.catalogue.job` builds it from `examples.toml`, one origin
catalogue build and one coverage index build, checks each example against
the search engine, and publishes the result (`dfo_apis.search.service.catalogue.artifact`),
which `GET /api/search/catalogue` serves.
"""
