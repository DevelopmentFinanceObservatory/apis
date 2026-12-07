from __future__ import annotations

from collections.abc import Callable, Mapping

import pyarrow as pa

from dfo_data_tools.indexes.binding.catalogue import current_catalogue, current_source_scope
from dfo_data_tools.indexes.series_coverage.kernels.key_codes import _key_is_in
from dfo_data_tools.indexes.series_coverage.schema import FACET_COLUMN, FacetMetadata
from dfo_data_tools.platform.runtime.lru_memo import LruMemo

# How many admitted facet sets (`ScopeAdmission.admitted_facets`) an index keeps, one per
# distinct set of provenances a catalogue admits: the unscoped catalogue's and one per source
# scope requests name. Each has at most the index's facet ids.
_ADMITTED_FACET_SETS = 64


class ScopeAdmission:
    """The facets of a `CoverageIndex` that the bound catalogue admits: the index's facet ids
    by provenance, and the ids of each distinct admitted set (`_ADMITTED_FACET_SETS`)."""

    __slots__ = ("_admitted_facet_sets", "_facets_by_provenance")

    def __init__(self, facet_metadata: Mapping[str, FacetMetadata]) -> None:
        facets_by_provenance: dict[str | None, list[str]] = {}
        for facet_id, metadata in facet_metadata.items():
            facets_by_provenance.setdefault(metadata.provenance_id, []).append(facet_id)
        self._facets_by_provenance = facets_by_provenance
        self._admitted_facet_sets: LruMemo[tuple[bool, frozenset[str]], pa.Array] = LruMemo(
            _ADMITTED_FACET_SETS
        )

    def admitted_facets(self, admits: Callable[[str], bool], *, unattributed: bool) -> pa.Array:
        """The ids of the facets whose provenance `admits` admits, and, with `unattributed`,
        of those with no provenance. The catalogue judges each of the index's provenances
        once a call, and the ids of each distinct admitted set are kept
        (`_ADMITTED_FACET_SETS`)."""
        admitted = frozenset(
            provenance
            for provenance in self._facets_by_provenance
            if provenance is not None and admits(provenance)
        )
        key = (unattributed, admitted)
        found = self._admitted_facet_sets.get(key)
        if found is None:
            kept = (*admitted, None) if unattributed else admitted
            found = pa.array(
                [
                    facet_id
                    for provenance in kept
                    for facet_id in self._facets_by_provenance.get(provenance, ())
                ],
                type=pa.string(),
            )
            self._admitted_facet_sets.put(key, found)
        return found

    def admit_scoped(self, rows: pa.Table) -> pa.Table:
        """Keeps only facets the request's source-scoped catalogue admits per observation group.

        Coverage rows are role-bearing.  A source is admitted at the grain at
        which it is served: a complete `(variable, recipient, donor)` observation group.
        Applying that rule after role bindings preserves a named request's
        bound pairs.  Every provenance the scoped catalogue admits is kept,
        whichever origin it comes from, and the facet election chooses between
        DFO and base (`dfo_data_tools.materialise.facets.facets.dfo_precedence`).

        an observation group's admission judges each of its provenances alone
        (`Catalogue.admits_in_scope`), so a row survives exactly when its facet has a
        provenance the catalogue admits in scope, and the rows are filtered by facet in one
        pass (`admitted_facets`).
        """
        if rows.num_rows == 0 or current_source_scope() is None:
            return rows
        admitted = self.admitted_facets(current_catalogue().admits_in_scope, unattributed=False)
        return rows.filter(_key_is_in(rows[FACET_COLUMN], admitted))
