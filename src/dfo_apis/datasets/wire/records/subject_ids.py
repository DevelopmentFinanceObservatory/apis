"""The subject ids a version addressed under one spec id can be recorded under, so that an address
issued under a posted id survives a change of canonical form.
"""

from __future__ import annotations

from dfo_apis.datasets.wire.codes.snapshot import SpecNotFound
from dfo_apis.stores.specs.reader import SpecReader


def served_subject_ids(id: str, *, spec_reader: SpecReader) -> tuple[str, ...]:
    """Newest binding first, then `id` itself, for a version recorded under the posted id. Raises
    `SpecNotFound` for an unregistered id and `IdentityQuarantined` when `id` or a bound id is
    quarantined.
    """
    served = spec_reader.read_served_spec_ids(id)
    if served is None:
        raise SpecNotFound(id=id)
    return (*(served_id for served_id in served if served_id != id), id)
