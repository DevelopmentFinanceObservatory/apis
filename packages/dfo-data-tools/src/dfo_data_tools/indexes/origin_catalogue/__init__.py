"""The origin catalogue: which upstream provenances, variables and topics the API admits, and from
which Data Commons each fact comes.

Exports backed by `artifact` and `service` resolve on first access, since they need pyarrow. The
registry, snapshot types and request binding import without it.
"""
