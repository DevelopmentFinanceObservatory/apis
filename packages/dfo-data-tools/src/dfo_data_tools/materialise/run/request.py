from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field

import pyarrow as pa
from dfo_frame_grammar import Frame

from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.datacommons.sdmx.query import EntityFilter
from dfo_data_tools.indexes.code_index.model.types import ComponentRole
from dfo_data_tools.indexes.statvar_members.digest import MemberFamily
from dfo_data_tools.materialise.conversion.convert import ConversionRecord
from dfo_data_tools.materialise.conversion.series_conversion import SeriesConversion, SeriesKey
from dfo_data_tools.materialise.facets.candidates import ElectedDataset, FacetBinding
from dfo_data_tools.materialise.facets.held_runs import HeldRun
from dfo_data_tools.materialise.facets.selection import FacetSelection
from dfo_data_tools.materialise.frames.reported_share import YearTotals
from dfo_data_tools.materialise.frames.stated_unit import StatedUnit
from dfo_data_tools.materialise.frames.statistics import SeriesStatisticsFile
from dfo_data_tools.materialise.output.profile import MeasuredProfile
from dfo_data_tools.materialise.output.reshape import TableLike
from dfo_data_tools.materialise.run.dependencies import Dependencies
from dfo_data_tools.materialise.run.preview_generation import PreparedPreviewState
from dfo_data_tools.materialise.vocabulary.codes import MaterialisationWarning
from dfo_data_tools.materialise.vocabulary.errors import MaterialisationUsageError
from dfo_data_tools.materialise.vocabulary.trace import UNKNOWN_FAMILY, ManifestTrace, StatedFamily
from dfo_data_tools.materialise.vocabulary.window import (
    Coverage,
    LatestYear,
    ReadSeries,
    RequestedWindow,
)

# Package fallback. A mint's fetch is bound by round trips, and each worker's look-ahead buffers
# member tables.
DEFAULT_MEMBER_CONCURRENCY = 16


@dataclass(frozen=True)
class MaterialisationRequest:
    """One facet probe covers all bound entities for each `StatVar`."""

    # With the `dcid:` prefix; a bare dcid raises `MaterialisationUsageError`.
    stat_var: str
    role_bindings: Mapping[str, EntityFilter]
    # Kept because empty `role_bindings` means all entities.
    declared_roles: tuple[str, ...]
    # An absent key is unbound. `__post_init__` refuses a `request` or `national_currency` binding
    # on any key but `"unit"`.
    facet_bindings: Mapping[str, FacetBinding]
    window: RequestedWindow
    # Group facet agreement is on `(provenance, unit)` for these.
    index_sourced: bool = False
    # Facet selection reads its provenance alone.
    dataset: ElectedDataset | None = None
    # `None` when the resolver could not state it.
    family: MemberFamily | None = None
    # Refs left out of the family as stubs, stated in the trace.
    stub_candidates: tuple[str, ...] = ()
    # Refs left out because a constraint arc has two or more values.
    multi_valued_candidates: tuple[str, ...] = ()
    # Election is only among candidates it admits.
    candidate_filter: Callable[[Facet], bool] | None = None
    # Without it an unbound provenance axis may resolve to null, and the answer states no source.
    requires_provenance: bool = True
    # `None` for a plain definition.
    component: ComponentRole | None = None
    # Record a row lacking an exchange rate instead of refusing. Only for reads `compose_components`
    # settles, as it refuses where the composite serves that year.
    leave_out_missing_rates: bool = False
    stat_type: str | None = None
    measurement_denominator: str | None = None
    # Written into rows whose facet states no unit.
    stated_unit: StatedUnit | None = None

    def __post_init__(self) -> None:
        for axis, binding in self.facet_bindings.items():
            if binding.state in ("request", "national_currency") and axis != "unit":
                raise MaterialisationUsageError(
                    f"a {binding.state}-state facet binding only applies to the unit axis, "
                    f"not {axis!r}"
                )


def definition_family(requests: Sequence[MaterialisationRequest]) -> StatedFamily:
    """A composite's requests each read a component, so it states no one family, only stub
    candidates.
    """
    if not requests:
        return UNKNOWN_FAMILY
    if requests[0].component is None:
        return StatedFamily(
            members=requests[0].family,
            stub_candidates=requests[0].stub_candidates,
            multi_valued_candidates=requests[0].multi_valued_candidates,
        )
    stubs = dict.fromkeys(ref for request in requests for ref in request.stub_candidates)
    return StatedFamily(members=None, stub_candidates=tuple(stubs))


@dataclass(frozen=True)
class MaterialisationResult:
    """`frame_chunks` returns a fresh iterator of frames in increasing `row_sort_key` order, so two
    passes call it twice.

    `content_version` is minted from `frame_sha256` alone. `conversion_record` is set only for a
    single converted member. `default_scope` is set only for a request binding no entity.
    `probe_empty` means no member's probe found a candidate: no rows, no selection. `latest_years`
    and `latest_served` are empty except for `latest` windows. `year_totals` is taken before window
    and exclusion filters.
    """

    frame_chunks: Callable[[], Iterator[Frame]]
    frame_sha256: str
    content_version: str
    trace: ManifestTrace
    coverage: Coverage
    warnings: tuple[MaterialisationWarning, ...]
    series_statistics: SeriesStatisticsFile
    output_profile: MeasuredProfile
    conversion_record: ConversionRecord | None
    member_conversion_records: Mapping[str, ConversionRecord | None]
    dependencies: Dependencies
    output_profile_seconds: float = 0.0
    default_scope: tuple[str, ...] = ()
    series_conversions: Mapping[SeriesKey, SeriesConversion] = field(default_factory=dict)
    probe_empty: bool = False
    latest_years: Mapping[str, LatestYear] = field(default_factory=dict)
    read_series: Mapping[str, ReadSeries] = field(default_factory=dict)
    latest_served: Mapping[str, pa.Table] = field(default_factory=dict)
    countries_fallback: bool = False
    unserved_members: tuple[str, ...] = ()
    year_totals: Mapping[tuple[str | None, str], YearTotals] = field(default_factory=dict)
    held_runs: tuple[HeldRun, ...] = ()


@dataclass(frozen=True)
class ConcatenatedFrameChunks:
    columns: tuple[str, ...]
    rows: tuple[tuple[object, ...], ...]

    @classmethod
    def from_chunks(cls, chunks: Iterator[TableLike]) -> ConcatenatedFrameChunks:
        rows: list[tuple[object, ...]] = []
        columns: tuple[str, ...] = ()
        for chunk in chunks:
            if not columns:
                columns = chunk.columns
            rows.extend(chunk.rows)
        return cls(columns=columns, rows=tuple(rows))


@dataclass(frozen=True)
class PreviewResult:
    """One request's observations, written nowhere, with no trace.

    `content_version` is minted only with `with_content_version`, over every survivor. `total_rows`
    and `coverage` describe every survivor, while `frame` keeps the `limit` most recent, or
    `series_limit` per observation group for a read with `series_roles`.
    """

    frame: Frame
    coverage: Coverage
    total_rows: int
    truncated: bool
    conversion_record: ConversionRecord | None
    conversion_recipe_id: str | None
    selections: Mapping[str, FacetSelection]
    warnings: tuple[MaterialisationWarning, ...]
    content_version: str | None = None
    default_scope: tuple[str, ...] = ()
    series_conversion_records: Mapping[tuple[str, ...], ConversionRecord] = field(
        default_factory=dict
    )
    series_total_rows: Mapping[tuple[str, ...], int] = field(default_factory=dict)


@dataclass(frozen=True)
class PreparedPreview:
    """Opaque, for optional exact-period finalisation."""

    _prepared: PreparedPreviewState

    @property
    def latest_period(self) -> str | None:
        return self._prepared.latest_period

    @property
    def elected_period(self) -> str | None:
        return self._prepared.elected_period

    @property
    def selections(self) -> Mapping[str, FacetSelection]:
        return self._prepared.selections
