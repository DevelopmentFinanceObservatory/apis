"""The origin catalogue: which upstream provenances, variables and topics the
API admits, and from which Data Commons each fact comes.

`registry` has the reviewed list of upstream sources. The catalogue job
expands it into tables (`catalogue.CatalogueTables`) published through
`artifact`. `service.CatalogueService` loads them, and each request binds one
snapshot (`context`) that admission reads.

Exports backed by `artifact` and `service` resolve on first access, since
they need pyarrow. The registry, the snapshot types and the request binding
import without it.
"""
