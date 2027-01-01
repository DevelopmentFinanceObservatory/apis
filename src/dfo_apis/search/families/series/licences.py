from __future__ import annotations

from dfo_apis.search.models.spec.resolved_facts import DownloadLicence
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.source_facts.member_folds import entry_licence


def provenance_licence(provenance: str) -> DownloadLicence | None:
    """`None` when the catalogue lists no member, states no licence or the members' differ."""
    label = entry_licence(provenance, catalogue=current_catalogue())
    return None if label is None else DownloadLicence(label=label)
