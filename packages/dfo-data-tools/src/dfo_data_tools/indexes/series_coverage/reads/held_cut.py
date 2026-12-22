from __future__ import annotations

import logging
import weakref
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cache, lru_cache, partial
from typing import cast

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from dfo_data_tools.indexes.binding.catalogue import current_build_id, current_source_scope
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.series_coverage.kernels.year_masks import (
    holds_any,
    mask_matrix,
    window_words,
    with_masks,
)
from dfo_data_tools.indexes.series_coverage.schema import FACET_COLUMN, FacetMetadata, YearHorizon
from dfo_data_tools.indexes.source_facts.held_back import (
    HELD_KINDS,
    Judgement,
    cut_catalogue,
    held_back,
    judge_facet,
    judge_period,
    last_period_before,
)
from dfo_data_tools.indexes.source_facts.member_folds import is_projection

_log = logging.getLogger(__name__)


@cache
def warn_unjudged(facet_id: str) -> None:
    """Logs, once per process, that the coverage index serves `facet_id`'s years whole: it
    lacks the facet metadata that would let it exclude years."""
    _log.warning(
        "held-back cut: coverage holds no metadata for facet %s; its years are served whole",
        facet_id,
    )


def served_through(
    *, source: str | None, method: str | None, newest: int, include: frozenset[str] = frozenset()
) -> int | None:
    """The newest year a read opting in to `include` serves of an annual facet of `source`
    under `method` whose newest year is `newest` (`served_until` at year grain): the year
    before its source's partial period when that period reaches `newest`, and None for a
    projection pair. The coverage index has annual facets alone
    (`dfo_data_tools.release.format.MASK_PERIODS`), so it cuts its years by this.

    Raises:
        CatalogueNotBound: `include` does not name `"partial"` and no origin catalogue is
            bound (`held_back.cut_catalogue`).
    """
    through = served_until(source=source, method=method, newest=str(newest), include=include)
    return None if through is None else int(through)


def served_until(
    *, source: str | None, method: str | None, newest: str, include: frozenset[str] = frozenset()
) -> str | None:
    """The newest period a read opting in to `include` serves of a facet of `source` under
    `method` whose newest period is `newest`, at `newest`'s grain, by the judge a mint
    cuts its rows with (`dfo_data_tools.indexes.source_facts.held_back.judge`): `newest` when the read excludes no periods, the period before the one with its source's partial
    mark when that mark reaches `newest` (`held_back.last_period_before`: a `2025-06` mark serves a monthly facet
    through `2025-05` and an annual one through `2024`), and None for a projection pair,
    whose every period is projected. The partial mark is the bound origin catalogue's, read
    at query time, so a read opting in to `"partial"` includes the periods a default read excludes. A mark or a period the rule cannot read leaves `newest` served, as a mint serves a
    row it cannot judge.

    Raises:
        CatalogueNotBound: `include` does not name `"partial"` and no origin catalogue is
            bound (`held_back.cut_catalogue`).
    """
    return facet_cut(source=source, method=method, include=include)(newest)


def facet_cut(
    *, source: str | None, method: str | None, include: frozenset[str] = frozenset()
) -> Callable[[str], str | None]:
    """`served_until` of a facet of `source` under `method`, as a function of the period
    alone, for a read of many of its periods: the source is judged here, once, against the
    catalogue bound now (`held_back.judge_facet`).

    Raises:
        CatalogueNotBound: as `served_until` does.
    """
    if include >= HELD_KINDS:
        return _whole
    if "partial" in include:
        return _nothing if is_projection(source, method) else _whole
    judged = judge_facet(source=source, method=method, catalogue=cut_catalogue())
    if judged is None or not held_back(judged, include=include):
        return _whole
    if judged.partial_period is None:
        return _nothing
    return partial(_served_under, judged.partial_period)


def _whole(period: str) -> str:
    return period


def _nothing(_period: str) -> None:
    return None


@lru_cache(maxsize=16_384)
def _served_under(mark: str, period: str) -> str:
    """The newest period, at the grain of `period`, that a source marked partial at `mark`
    serves of a facet ending at `period`. The two strings alone decide it."""
    judgement = judge_period(Judgement(status="partial", partial_period=mark), period)
    if judgement is None:
        return period
    return last_period_before(judgement, period=period) or period


type CutBasis = tuple[str, frozenset[str] | None]
"""What a cut depends on that can differ between two reads of one request (`cut_basis`)."""


def cut_basis() -> CutBasis:
    """The bound catalogue's build and source scope, which decide the partial mark `facet_cut`
    judges a source by: a scope admitting some members of a dataset judges it by theirs alone
    (`member_folds.admitted_members`). A value kept from a cut is kept under this. The build is
    empty where no catalogue is bound."""
    return current_build_id(default=str), current_source_scope()


@dataclass(frozen=True, slots=True)
class _HeldFacets:
    """Facet metadata for the period cut in `HeldBackCut.facet_cut`.

    For each facet code, `provenance` indexes its dataset in `provenances`, or
    is -1 if absent. `projected` marks projection pairs of `(provenance, measurementMethod)`.
    `unjudged` marks facets with no metadata in the index.
    """

    provenances: tuple[str, ...]
    provenance: np.ndarray
    projected: np.ndarray
    unjudged: np.ndarray


class HeldBackCut:
    """The held-back period cut of a `CoverageIndex`'s rows: the years a read's `include`
    setting removes for each row's facet, judged from the index's facet ids (`_facet_ids`)
    and metadata under the bound release's code index."""

    __slots__ = ("_facet_ids", "_facet_metadata", "_held_facets_by_index", "_horizon")

    def __init__(
        self,
        *,
        facet_ids: pa.Array,
        facet_metadata: Mapping[str, FacetMetadata],
        horizon: YearHorizon,
    ) -> None:
        self._facet_ids = facet_ids
        self._facet_metadata = facet_metadata
        self._horizon = horizon
        # `held_facets` per code index in a weak index-keyed cache, so an entry goes when its
        # index or this view is collected. A release swap can hand this index to a release
        # with another code index (`dfo_data_tools.release.serving.service.ViewReuse`), so the mapping is the
        # bound index's.
        self._held_facets_by_index: weakref.WeakKeyDictionary[CodeIndex, _HeldFacets] = (
            weakref.WeakKeyDictionary()
        )

    def cut(
        self, rows: pa.Table, masks: np.ndarray, include: frozenset[str]
    ) -> tuple[pa.Table, np.ndarray]:
        """One-chunk `rows` and `masks`, their `(rows, mask_words)` year masks, excluding years the read's `include` setting removes for each row's facet (`facet_cut`)
        and rows left with no year. `masks` is cut in place."""
        if include >= HELD_KINDS or masks.shape[0] == 0:
            return rows, masks
        cut = self.facet_cut(
            self._index_facet_codes(cast("pa.DictionaryArray", rows[FACET_COLUMN].chunk(0))),
            masks,
            include,
        )
        kept = holds_any(cut)
        if kept.all():
            return rows, cut
        return rows.filter(pa.array(kept)).combine_chunks(), cut[kept]

    def cut_rows(self, rows: pa.Table, include: frozenset[str]) -> pa.Table:
        """`rows` after `cut` excludes years removed by the read's `include` setting, with
        each row's observation count and first and last years read from the years left, and
        less the rows left with no year."""
        if include >= HELD_KINDS:
            return rows
        rows = rows.combine_chunks()
        rows, masks = self.cut(rows, mask_matrix(rows, self._horizon), include)
        return with_masks(rows, masks, self._horizon) if rows.num_rows else rows

    def _index_facet_codes(self, facets: pa.DictionaryArray) -> np.ndarray:
        """Each row's facet code in the index's facet dictionary (`_facet_ids`). Rows taken
        from the index keep its dictionary, so their codes are those already."""
        codes = facets.indices.to_numpy(zero_copy_only=False)
        dictionary = facets.dictionary
        if len(dictionary) == len(self._facet_ids) and all(
            mine.address == theirs.address
            for mine, theirs in zip(dictionary.buffers(), self._facet_ids.buffers(), strict=True)
            if mine is not None and theirs is not None
        ):
            return codes
        remap = pc.index_in(dictionary, value_set=self._facet_ids).to_numpy(zero_copy_only=False)
        return remap[codes]

    def held_facets(self) -> _HeldFacets:
        """What the exclusion cut reads of each facet of `_facet_ids` under the bound
        release's code index (`dfo_data_tools.indexes.code_index.model.shared.get_index`), built once per code index.
        Raises `dfo_data_tools.indexes.binding.release.ReleaseNotBound` when no release is bound."""
        index = get_index()
        found = self._held_facets_by_index.get(index)
        if found is None:
            found = self._held_facets_under(index)
            self._held_facets_by_index[index] = found
        return found

    def _held_facets_under(self, index: CodeIndex) -> _HeldFacets:
        """What the exclusion cut reads of each facet of `_facet_ids`, from its metadata
        (`_HeldFacets`). A facet's provenance is its dataset's id in `index`
        (`CodeIndex.dataset_of`), as a mint's rows include it, so every member of a declared
        dataset is cut at the dataset's earliest member mark."""
        provenances: dict[str, int] = {}
        provenance = np.full(len(self._facet_ids), -1, dtype=np.int64)
        projected = np.zeros(len(self._facet_ids), dtype=bool)
        unjudged = np.ones(len(self._facet_ids), dtype=bool)
        for code, facet_id in enumerate(cast("list[str]", self._facet_ids.to_pylist())):
            metadata = self._facet_metadata.get(facet_id)
            if metadata is None:
                continue
            unjudged[code] = False
            projected[code] = is_projection(metadata.provenance_id, metadata.measurement_method)
            if metadata.provenance_id is not None:
                dataset = index.dataset_of(metadata.provenance_id)
                provenance[code] = provenances.setdefault(dataset, len(provenances))
        return _HeldFacets(
            provenances=tuple(provenances),
            provenance=provenance,
            projected=projected,
            unjudged=unjudged,
        )

    def facet_cut(
        self, codes: np.ndarray, masks: np.ndarray, include: frozenset[str]
    ) -> np.ndarray:
        """Clear excluded periods in `masks` in place with one AND per row.

        A row's facet is `_facet_ids` at `codes[row]`. For a projection facet, keep
        all years if `include` contains `"projected"`, otherwise none
        (`member_folds.is_projection`). For other facets, keep every year before
        its provenance's partial period (`served_through`), unless `include`
        contains `"partial"`. Check each provenance once at the horizon's last year.
        This gives the same cut as checking the facet's latest year. A mark beyond
        that year has no effect, and a mark at or before it excludes from the mark on.
        Keep facets with no metadata. Skip the catalogue if no judged facet has a year.

        Raises:
            CatalogueNotBound: `include` omits `"partial"`, at least one judged facet
                has a year, and no origin catalogue is bound (`held_back.cut_catalogue`).
        """
        facets = self.held_facets()
        # A read has thousands of rows of a few facets, so each limit is judged once per
        # facet the read has (`present`), and each row reads its facet's by its slot.
        seen = np.zeros(len(facets.unjudged), dtype=bool)
        seen[codes] = True
        present = np.flatnonzero(seen)
        unjudged = facets.unjudged[present]
        for code in present[unjudged].tolist():
            warn_unjudged(cast(str, self._facet_ids[code].as_py()))
        if unjudged.all() or not (holds_any(masks) & ~facets.unjudged[codes]).any():
            return masks
        # One limit row per provenance, and a last one, all years, that code -1 (no
        # provenance) reads.
        limits = np.full(
            (len(facets.provenances) + 1, self._horizon.mask_words),
            np.iinfo(np.uint64).max,
            dtype=np.uint64,
        )
        projected = facets.projected[present]
        # A projection facet is judged a projection whatever its period, so its provenance's
        # partial period never cuts it.
        present_provenances = np.where(projected, -1, facets.provenance[present])
        if "partial" not in include:
            cut_catalogue()
            newest = self._horizon.max_year
            for code in np.unique(present_provenances[present_provenances >= 0]).tolist():
                through = served_through(
                    source=facets.provenances[code],
                    method=None,
                    newest=newest,
                    include=include | {"projected"},
                )
                if through is not None and through < newest:
                    limits[code] = window_words(self._horizon, first_year=None, last_year=through)
        present_limits = limits[present_provenances]
        if "projected" not in include:
            present_limits[projected] = 0
        if (present_limits == np.iinfo(np.uint64).max).all():
            return masks
        slot = np.zeros(len(seen), dtype=np.intp)
        slot[present] = np.arange(len(present))
        rows = slot[codes]
        for word in range(masks.shape[1]):
            masks[:, word] &= present_limits[:, word][rows]
        return masks
