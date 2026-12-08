"""Public API for coverage schemas, lookups, and the served coverage.

Exports backed by numpy-dependent modules resolve on first access, since
`numpy` is installed only with the `coverage` extra. Other types and schema
names load eagerly, so the package imports without that extra.
"""
