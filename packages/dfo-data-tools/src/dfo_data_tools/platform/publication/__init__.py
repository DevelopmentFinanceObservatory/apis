"""Storage and publication shared by the jobs that publish versioned
artefacts: the origin catalogue (`dfo_data_tools.indexes.origin_catalogue.build.job`), the graph release
(`dfo_data_tools.release.jobs.job`) and the search catalogue (`dfo_apis.search.service.catalogue.job`).

Each artefact is under a format root, where `POINTER_FILE` names one
immutable build directory under `VERSIONS_PREFIX`. `uri` reads and writes
`gs://` and `file://` objects; `jobs` has the BigQuery reads, build lease,
pruning and stale-publish tracking those jobs share.
"""

from __future__ import annotations

from typing import Final

POINTER_FILE: Final[str] = "current.json"
"""The published pointer at a format root. A publish writes it last, so it
is the commit point."""

VERSIONS_PREFIX: Final[str] = "versions"
"""The sub-prefix of a format root holding one directory per build,
`versions/<build_id>/`, each written once by the run that created it."""

__all__ = ["POINTER_FILE", "VERSIONS_PREFIX"]
