from __future__ import annotations

import io

import pyarrow as pa
import pyarrow.parquet as pq

from dfo_analysis_engine.verbs.rank import run_rank
from dfo_apis.datasets.analysis.roots.source import frame_from_frame_layout
from dfo_data_tools.indexes.code_index.model.declarations import DAC2A
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.views.party_kinds import party_split
from dfo_data_tools.materialise.reads.enrichment import PARTY_KIND_FIELD, party_cell

_ROLE = "financingRecipient"
_COUNTRIES = ("country/ETH", "country/KEN", "country/NGA")
_RESIDUALS = ("DACAfricaUnallocated", "DACAsiaUnallocated")
_TOTAL = "DACDevelopingCountries"


def test_member_count_is_the_frame_s_members_and_its_parties_are_what_rank_counts() -> None:
    parties = get_index().parties
    members = (*_COUNTRIES, *_RESIDUALS, _TOTAL)
    kinds = {
        member: party_cell(
            PARTY_KIND_FIELD, member, axis="destination", parties=parties, provenance=DAC2A
        )
        for member in members
    }
    assert [kinds[m] for m in members] == ["party"] * 3 + ["residual"] * 2 + ["total"]
    table = pa.table(
        {
            "stat_var": ["dcid:ODA"] * len(members),
            _ROLE: list(members),
            f"{_ROLE}_party_kind": [kinds[m] for m in members],
            "time_period": ["2021"] * len(members),
            "value": [float(index + 1) for index in range(len(members))],
            "unit": ["USDollar"] * len(members),
            "status": pa.nulls(len(members), pa.string()),
        }
    )
    sink = io.BytesIO()
    pq.write_table(table, sink)
    frame = frame_from_frame_layout(sink.getvalue())
    split = party_split(members, axis="destination", parties=parties, datasets=(DAC2A,))

    ranked = run_rank(
        frame,
        rank_by=[_ROLE],
        aggregation=None,
        window_start=None,
        window_end=None,
        ascending=False,
    )

    held = {member for member in members if kinds[member] != "total"}
    assert split.member_count == len(held) == 5
    assert split.member_count - split.residual_count == len(ranked.entity_ranks) == 3
