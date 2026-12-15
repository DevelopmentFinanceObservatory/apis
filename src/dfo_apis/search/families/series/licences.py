from __future__ import annotations

from dfo_apis.search.models.spec.resolved_facts import DownloadLicence
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.source_facts.member_folds import entry_licence


def provenance_licence(provenance: str) -> DownloadLicence | None:
    """The licence of `provenance`'s source-index entry (`dfo_data_tools.indexes.origin_catalogue.serving.catalogue.entry_ref`), or for
    a declared dataset's id the licence its members' entries share
    (`dfo_data_tools.indexes.source_facts.member_folds.entry_licence`). None when the catalogue does not list any member, the
    entries state none, or the members' entries name different ones."""
    label = entry_licence(provenance, catalogue=current_catalogue())
    return None if label is None else DownloadLicence(label=label)
