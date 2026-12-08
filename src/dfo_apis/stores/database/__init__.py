"""Postgres persistence for the Datasets API: connections, pooling, migrations,
and DB-API protocols.

Connection setup owns environment and credential access. `LiveDatasetStore`
receives its dependencies through the constructor.
"""
