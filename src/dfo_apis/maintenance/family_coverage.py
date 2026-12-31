"""Whether the identity rules place every source the origin catalogue has data for.

An answer pinned to a source in no family of the working taxonomy is refused
(`dfo_apis.stores.specs.v2.FamilyUnplaced`), so a source the graph adds serves nothing until
`scripts/identity_taxonomy.py` extends the taxonomy.
"""

from __future__ import annotations

from dfo_apis.stores.specs.runtime import runtime_rules
from dfo_apis.stores.specs.v2 import Taxonomy
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import BASE, Catalogue
from dfo_data_tools.indexes.origin_catalogue.serving.service import get_catalogue_service
from dfo_data_tools.platform.publication.jobs import emit


def unplaced_sources(catalogue: Catalogue, taxonomy: Taxonomy) -> list[str]:
    """The admitted provenances with data that no family of `taxonomy` lists, sorted. A base
    provenance may be registered with no variable, and one is left out."""
    placed: set[str] = set()
    for family in taxonomy.families:
        placed |= family.datasets | family.members.keys()
    return sorted(
        row.id
        for row in catalogue.provenance_rows()
        if row.id not in placed
        and (row.data_commons != BASE or catalogue.provenance_variables(row.id))
    )


def check_families() -> int:
    """Write one `datasets_families_checked` line naming the sources in no family, and return 1
    when there is one."""
    catalogue = get_catalogue_service().snapshot()
    unplaced = unplaced_sources(catalogue, runtime_rules().working)
    emit(
        "datasets_families_checked",
        severity="ERROR" if unplaced else "INFO",
        catalogue_build=catalogue.build_id,
        unplaced=unplaced,
    )
    return 1 if unplaced else 0
