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

# Deployment code supplies its configured bound. This is the package fallback. The mixer
# answers a `/data` request in about 0.09 s whatever its size, so a mint's fetch is bound by
# round trips: 16 workers cut the total-ODA composite's 248 requests from 15.7 s to about 7 s
# against 4, with no slower server time. Each worker's look-ahead buffers about 32 member tables
# (`generation._DISPATCH_CHUNK_TARGET_MEMBERS`).
DEFAULT_MEMBER_CONCURRENCY = 16


@dataclass(frozen=True)
class MaterialisationRequest:
    """Materialisation input after higher-level components adapt a canonical Spec. One facet probe
    covers all bound entities for each `StatVar`.
    """

    # Bare `StatVar` dcids raise `MaterialisationUsageError`. Callers supply the `dcid:` prefix.
    stat_var: str
    role_bindings: Mapping[str, EntityFilter]
    # Declared roles remain available when `role_bindings` is empty (which means all entities).
    declared_roles: tuple[str, ...]
    # Keys are a subset of `facets.FACET_AXES`. A key absent from this
    # mapping is treated as `FacetBinding(state="unbound")`. All three axes
    # in `facets.FACET_AXES` are always evaluated, regardless of which keys
    # this mapping includes. This is the one place an axis and its binding
    # are known together, so `__post_init__` is where a `state="request"` or
    # `state="national_currency"` binding stored under any key other than
    # `"unit"` is caught -- a `FacetBinding` itself has no separate axis.
    facet_bindings: Mapping[str, FacetBinding]
    window: RequestedWindow
    # Code-index-derived shapes use `(provenance, unit)` for group facet agreement.
    index_sourced: bool = False
    # The dataset elected for an index-resolved family. Facet selection reads its
    # provenance alone (`facets.dataset_candidates`).
    dataset: ElectedDataset | None = None
    # The whole population the definition's identity admits, shared by every request of the
    # definition and stated in the trace. `None` when the resolver could not state it.
    family: MemberFamily | None = None
    # The `dcid:` refs member resolution left out of that family as stubs, nodes a trusted read
    # of which has no definition arc or does not find any node and no read showed one
    # (`MemberGroup.stub_candidates`), shared by every request of the definition and stated in
    # the trace.
    stub_candidates: tuple[str, ...] = ()
    # The `dcid:` refs member resolution left out of that family because a constraint arc
    # of each includes two or more values (`MemberGroup.multi_valued_candidates`), shared by
    # every request of the definition and stated in the trace, as `stub_candidates` are.
    multi_valued_candidates: tuple[str, ...] = ()
    # A caller's facet filter over each probed candidate's provenance, method and unit. The
    # member elects only among the candidates it admits (`facets.admitted_candidates`), so
    # a filtered request serves its best admitted facet. None admits every candidate.
    candidate_filter: Callable[[Facet], bool] | None = None
    # A read whose product must cite a source. With it, an unbound provenance axis refuses a
    # winning facet that includes none (`DefaultFacetUndefinedError`). Without it the axis
    # resolves to the null ref as `measurementMethod` and `unit` do, and the answer states
    # no source.
    requires_provenance: bool = True
    # The component of a composite definition the request reads
    # (`dfo_data_tools.indexes.code_index.model.composites.component_identities`), or None for a plain definition. The
    # requests of one component materialise together, and a composite's components compose
    # into one frame (`dfo_data_tools.materialise.run.composite.compose_components`).
    component: ComponentRole | None = None
    # Leave out a row whose own year lacks an exchange rate and record it
    # (`ConversionRecord.rate_omitted`), where the default refuses the request with
    # `rate_coverage_gap`. Only a read `compose_components` settles sets it, since that refuses
    # where the composite serves such a year.
    leave_out_missing_rates: bool = False
    # The `StatVar`'s `statType` and `measurementDenominator` as the graph read of a pinned
    # `dcid:` shape states them (`dfo_apis.datasets.identities.shape.resolve_shape`), passed into the trace's
    # `resolved_stat_vars` entry. None on a request of a described identity that states its
    # members' arcs itself, which an unresolved denominator does not; `stated_unit` is set from the `statType` on both.
    stat_type: str | None = None
    measurement_denominator: str | None = None
    # The unit the mint writes into a row whose facet states none, read from the `StatVar`'s
    # `statType` (`dfo_data_tools.materialise.frames.stated_unit`). None when the `statType` is unknown or fixes no
    # unit.
    stated_unit: StatedUnit | None = None

    def __post_init__(self) -> None:
        for axis, binding in self.facet_bindings.items():
            if binding.state in ("request", "national_currency") and axis != "unit":
                raise MaterialisationUsageError(
                    f"a {binding.state}-state facet binding only applies to the unit axis, "
                    f"not {axis!r}"
                )


def definition_family(requests: Sequence[MaterialisationRequest]) -> StatedFamily:
    """The family a run over every request of one definition states in its trace. A plain
    definition states the family its requests share (`MaterialisationRequest.family`,
    `stub_candidates` and `multi_valued_candidates`). A composite's requests each read a
    component (`MaterialisationRequest.component`), so it states no one family, and the stub
    candidates of every component in their order (`dfo_data_tools.materialise.run.composite`). Multi-valued
    candidates qualify a stated family, so a composite names none."""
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
    """`frame_chunks` returns a fresh iterator of validated frames in increasing `row_sort_key`
    order. Group chunks read from Parquet, so a caller needing two passes calls it twice and peak
    memory stays at one chunk. `frame_sha256` is the hash of those frames
    (`dfo_frame_grammar.frame_sha256`), and `content_version` is minted from it alone.
    `conversion_record` is set for a single member and `None` for a group or an unconverted result.
    `member_conversion_records` maps each `StatVar` to its record or `None`.
    `series_conversions` has one record per converted observation group, keyed by bare `StatVar` and
    role tuple (`dfo_data_tools.materialise.conversion.series_conversion`), and is empty for an unconverted result.
    `default_scope` is the places the default place scope resolved when a request binds no
    entity (`dfo_data_tools.materialise.reads.place_scope`), and empty otherwise.
    `probe_empty` is true when no member's facet probe returned a candidate, so the places the
    requests cover have no observation of their variables. The result then has zero rows, an
    `empty_result` warning and no facet selection.
    `dependencies` is the run's dependency fingerprint (`dfo_data_tools.materialise.run.dependencies`), built from
    what it dispatched, so identical inputs give identical fingerprints whoever ran them. Its
    source tokens are the refresh dates the generation read before its first SDMX request.
    `latest_years` maps each request's `stat_var` to the year a `latest` window served it
    (`window.LatestYear`): the year the coverage index elected for it, the facets and
    omissions that election counted, the year its rows have, and whether it fell back to
    the newest period present in any observation group. Empty for every other window.
    `read_series` maps each request's `stat_var` to its observation-group read under any window (`window.ReadSeries`): the facets it dispatched and the rows a conversion left
    out. No dependency fingerprint has it outside a `latest` window's `latest_years`.
    `latest_served` maps the `stat_var` of each request of a `latest` read to the observation group remaining in the served cross-section after all filters,
    with one row per served role tuple. A request serving nothing maps to no
    rows. It is empty for every other window.
    `countries_fallback` is true when a request binding no place was served the countries
    with data in place of every place (`place_scope.DefaultPlaceScope`) and rows were served.
    `unserved_members` are the `stat_var`s of a group's requests that have no facet of the
    one group the election chose (`group_facets.GroupElection.unserved`): they dispatch no
    rows. Every one is listed, where `coverage_below_scope` names only the first five.
    `year_totals` has each `(provenance, stat_var)` pair's sums per calendar year over the
    available rows for its sources' partial years and the preceding years, before its
    window and exclusion filters (`reported_share.fold_observations`), from which a partial
    year's reported share is read. Empty when not folded.
    `held_runs` has the runs of partial and projected years available from the read's sources beyond
    its served actual years, whatever its window, one per kind and source
    (`dfo_data_tools.materialise.facets.held_runs`): the runs the cut excludes unless the window opts in.
    `output_profile` is the frame's measured profile, whose role columns' graph fields its
    caller reads (`MeasuredProfile.labelled`), so materialisation reads no graph to profile
    the frame.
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
    # Time spent computing the output profile, in seconds.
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
    """In-memory `TableLike` view that preserves row order. `render_and_store` uses it for no-op
    groupby without a pivot. Streaming groupby and pivot fold over chunks.
    """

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
    """Write-free preview of one request's observations, with no trace.

    With `with_content_version`, `content_version` matches a mint for the same request. Without
    it, the version is `None`. The version covers the full survivor set regardless of `limit`.

    `total_rows` and `coverage` describe all surviving rows. `frame` keeps at most the `limit`
    most recent rows, in the frame grammar's order (by role dcids, then period). `truncated` is
    true when rows were dropped. `selections` records each axis's chosen reference, dispatch
    facet and basis.

    A read with `series_roles` cuts each observation group independently: `frame` keeps each observation group's most
    recent `series_limit` rows, so it has up to `series_limit` rows for every observation group the read
    returned, `series_total_rows` has each observation group's surviving rows before the cut, keyed by
    the observation group's dcids on those roles, and `truncated` is true when any observation groups was cut.

    `conversion_record` identifies arithmetic performed. `conversion_recipe_id` records the
    resolved recipe even when no arithmetic ran. Both are `None` for ref or unbound unit bindings.
    `default_scope` is `MaterialisationResult.default_scope`.
    `series_conversion_records` has each observation group's record for a preview read with
    `series_roles`, keyed by the observation group's dcids on those roles.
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
    """An opaque preview ready for optional exact-period finalisation."""

    _prepared: PreparedPreviewState

    @property
    def latest_period(self) -> str | None:
        return self._prepared.latest_period

    @property
    def elected_period(self) -> str | None:
        """The newest period the read has in the year it was told its `StatVar` elected,
        None when it was told none or has no row in that year."""
        return self._prepared.elected_period

    @property
    def selections(self) -> Mapping[str, FacetSelection]:
        """Selected facets, for a caller validating its planned dispatch group."""
        return self._prepared.selections
