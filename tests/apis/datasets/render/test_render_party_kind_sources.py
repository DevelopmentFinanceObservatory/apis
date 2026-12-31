"""A file reads a party's kind on a composite's rows over the composite's component tables,
whatever its version cites, so a frame of the DAC2a bilateral composite types the IMF trust
funds a `total`, as DAC2A declares them, though the CRS declares them a `party`. Its
frame-layout file says so and a partitioned rank of its providers answers, its long file writes
`total` in `<role>_kind`, and a cut of its party totals leaves the trust funds out."""

from __future__ import annotations

import io

import pyarrow.parquet as pq
import pytest
from dfo_frame_grammar import Frame

from dfo_analysis_engine.verbs.rank import run_rank
from dfo_apis.datasets.analysis.roots.source import frame_from_frame_layout
from dfo_apis.datasets.frames.move_facts import serving_facts_stamp
from dfo_apis.datasets.models.options import MintOptions
from dfo_apis.datasets.render.render_and_store import render_and_store
from dfo_data_tools.indexes.code_index.model.declarations import CRS, DAC2A, DAC2A_BILATERAL
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import IndexStamp, PartyRow
from dfo_data_tools.materialise.frames.content_version import mint_version
from dfo_data_tools.materialise.vocabulary.errors import MaterialisationUsageError
from dfo_data_tools.platform.vocabulary.roles import RoleAxis
from tests.apis.datasets._artifact_doubles import FakeArtifactStore
from tests.apis.datasets._render_inputs import ENRICHMENT, SITE

_TRUST_FUNDS = "IMFConcessionalTrustFunds"
_DAC_TOTAL = "DACCountriesTotal"
_PROVIDERS = ("country/FRA", "country/USA", "InternationalMonetaryFund", _TRUST_FUNDS, _DAC_TOTAL)
_RECIPIENTS = ("country/KEN", "country/GHA")
_DONOR: tuple[tuple[str, RoleAxis], ...] = ((CRS, "origin"), (DAC2A, "origin"))

_INDEX = CodeIndex(
    stamp=IndexStamp(
        graph_endpoint="https://example.test/core/api",
        code_counts={},
        statvar_shape_counts={},
        content_hash="party-kind-sources",
    ),
    declarations=(),
    codes=(),
    statvars=(),
    parties=(
        PartyRow(dcid="country/FRA", kind="party", party_class="official", published=_DONOR),
        PartyRow(dcid="country/USA", kind="party", party_class="official", published=_DONOR),
        PartyRow(
            dcid="InternationalMonetaryFund",
            kind="party",
            party_class="official",
            published=((DAC2A, "origin"),),
        ),
        # A total in DAC2A, equal to the IMF there, and a party in the CRS.
        PartyRow(
            dcid=_TRUST_FUNDS,
            kind="party",
            party_class="official",
            published=_DONOR,
            dataset_kinds=((DAC2A, "total"),),
        ),
        PartyRow(dcid=_DAC_TOTAL, kind="total", published=((DAC2A, "origin"),)),
        *(
            PartyRow(dcid=recipient, kind="party", published=((DAC2A, "destination"),))
            for recipient in _RECIPIENTS
        ),
    ),
)
_FRAME_LAYOUT = MintOptions(format="parquet", bundle=False, layout="frame", columns=["party_kind"])


def _frame(provenance: str) -> Frame:
    """The DAC2a total ODA each provider gave each recipient in 2022, every row carrying
    `provenance`."""
    return Frame.build(
        role_keys=("financingProvider", "financingRecipient"),
        rows=[
            {
                "stat_var": "dcid:DAC2aTotalODA",
                "financingProvider": provider,
                "financingRecipient": recipient,
                "time_period": "2022",
                "value": 10.0 * (at + 1) + len(recipient),
                "provenance": provenance,
            }
            for at, provider in enumerate(_PROVIDERS)
            for recipient in _RECIPIENTS
        ],
    )


def _render(
    frame: Frame,
    *,
    cited: list[str],
    options: MintOptions,
    code_index: CodeIndex | None = _INDEX,
) -> bytes:
    """The file `frame` renders to under `options` for a version citing `cited`."""
    artifact_store = FakeArtifactStore()
    rendered = render_and_store(
        facts_stamp=serving_facts_stamp(_INDEX),
        frame_chunks=lambda: iter((frame,)),
        options=options,
        spec={"spec_id": "spec_party_kind_sources"},
        provenance_refs=sorted(set(frame.table.column("provenance").to_pylist())),
        citations={},
        content_version=mint_version(frame),
        artifact_store=artifact_store,
        entity_columns=("financingProvider", "financingRecipient"),
        enrichment=ENRICHMENT,
        code_index=code_index,
        resolved_stat_var_refs=("dcid:DAC2aTotalODA",),
        pivot_max_output_cells=5_000_000,
        groupby_fold_max_rows=2_000_000,
        site=SITE,
        citation_refs=cited,
    )
    return artifact_store.fetch(rendered.artifact.url)


def _frame_layout(frame: Frame, *, cited: list[str]) -> Frame:
    """`frame` rendered to its frame-layout file for a version citing `cited`, read back as the
    analysis runner reads a root."""
    return frame_from_frame_layout(_render(frame, cited=cited, options=_FRAME_LAYOUT))


def _long_provider_kinds(frame: Frame, *, cited: list[str], cut: bool = False) -> dict[str, str]:
    """Each provider's `financingProvider_kind` in `frame`'s long parquet file for a version
    citing `cited`, with its party totals cut out when `cut`."""
    options = MintOptions(format="parquet", bundle=False, without_party_totals=cut)
    table = pq.read_table(io.BytesIO(_render(frame, cited=cited, options=options)))
    return dict(
        zip(
            table.column("financingProvider").to_pylist(),
            table.column("financingProvider_kind").to_pylist(),
            strict=True,
        )
    )


def _kinds(frame: Frame) -> dict[str, str]:
    table = frame.table
    return dict(
        zip(
            table.column("financingProvider").to_pylist(),
            table.column("financingProvider_party_kind").to_pylist(),
            strict=True,
        )
    )


def _top_two_per_recipient(frame: Frame) -> list[tuple[str, str]]:
    result = run_rank(
        frame,
        rank_by=["financingProvider"],
        partition_by=["financingRecipient"],
        aggregation=None,
        window_start="2022",
        window_end="2022",
        ascending=False,
        limit=2,
    )
    table = result.frame.table
    return sorted(
        zip(
            table.column("financingRecipient").to_pylist(),
            table.column("financingProvider").to_pylist(),
            strict=True,
        )
    )


@pytest.mark.parametrize(
    "cited",
    [
        pytest.param([DAC2A], id="citing-dac2a"),
        pytest.param([CRS, DAC2A], id="citing-the-crs-too"),
    ],
)
def test_a_dac2a_composite_frame_types_a_party_by_the_composite_s_tables(
    cited: list[str],
) -> None:
    frame = _frame_layout(_frame(DAC2A_BILATERAL), cited=cited)

    assert _kinds(frame) == {
        "country/FRA": "party",
        "country/USA": "party",
        "InternationalMonetaryFund": "party",
        _TRUST_FUNDS: "total",
        _DAC_TOTAL: "total",
    }
    assert _top_two_per_recipient(frame) == [
        ("country/GHA", "InternationalMonetaryFund"),
        ("country/GHA", "country/USA"),
        ("country/KEN", "InternationalMonetaryFund"),
        ("country/KEN", "country/USA"),
    ]


def test_a_long_file_of_a_dac2a_composite_writes_the_trust_funds_kind_as_total() -> None:
    kinds = _long_provider_kinds(_frame(DAC2A_BILATERAL), cited=[DAC2A])

    assert kinds[_TRUST_FUNDS] == "total"
    assert kinds["InternationalMonetaryFund"] == "official"


def test_a_cut_of_a_dac2a_composite_leaves_the_trust_funds_out() -> None:
    kinds = _long_provider_kinds(_frame(DAC2A_BILATERAL), cited=[DAC2A], cut=True)

    assert sorted(kinds) == ["InternationalMonetaryFund", "country/FRA", "country/USA"]


def test_a_composite_render_without_a_code_index_refuses() -> None:
    """The code index declares a composite's components and party tables, so a render without
    one refuses."""
    with pytest.raises(MaterialisationUsageError, match=DAC2A_BILATERAL):
        _render(
            _frame(DAC2A_BILATERAL),
            cited=[DAC2A_BILATERAL],
            options=_FRAME_LAYOUT,
            code_index=None,
        )
