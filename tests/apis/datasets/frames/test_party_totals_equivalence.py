"""The party-totals cut's kernel (`cut_party_totals`) gives what its frozen reference copy
(`_reference_party_totals`) gives on seeded random frames: one or two open roles, groups
holding only totals, whole totals, two datasets, three units (two references and one unit
request), two measurement methods, years with gaps, monthly periods beside annual ones, null
parties and null periods. Some seeds have months alone, past one mask word. Each seed runs with row ids read as mixed-radix numbers and again as
row ranks (`_row_ids`)."""

from __future__ import annotations

import random
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.compute as pc
import pytest
from dfo_frame_grammar import Frame

from dfo_apis.datasets.frames import party_totals
from dfo_apis.datasets.frames.party_totals import cut_party_totals
from dfo_data_tools.indexes.code_index.model.types import PartyRow, WholeMarker
from tests.apis.datasets.frames._reference_party_totals import reference_cut_party_totals

_P = "provenance/P"
_Q = "provenance/Q"
_PUBLISHED = tuple((dataset, axis) for dataset in (_P, _Q) for axis in ("origin", "destination"))
_TOTALS = ("DACTotal", "G7", "DevelopingCountries")
_WHOLE = "OfficialDonors"
_MEMBERS = ("country/FRA", "country/KEN", "country/GHA", "country/DEU")
_PARTIES = {
    **{dcid: PartyRow(dcid=dcid, kind="total", published=_PUBLISHED) for dcid in _TOTALS},
    _WHOLE: PartyRow(
        dcid=_WHOLE,
        kind="total",
        party_class="official",
        published=_PUBLISHED,
        whole=(WholeMarker(dataset=_P, covers=("official",)),),
    ),
    **{dcid: PartyRow(dcid=dcid, kind="party", published=_PUBLISHED) for dcid in _MEMBERS},
}
_PARTY_POOL = (*_TOTALS, _WHOLE, *_MEMBERS)
_UNITS: dict[str, object] = {
    "USDollar": "USDollar",
    "Euro": "Euro",
    "USD-2021": {"currency": "USD", "prices": "constant", "base_year": 2021},
}
"""`unit` cells by a hashable key: two unit references and one unit request."""
_NULL = "null"
_NULL_PERIOD = "1900"
"""The party and period cells `_random_frame` writes as null, which `Frame.build` refuses."""

_MONTHS = tuple(f"{year}-{month:02d}" for year in range(2010, 2025) for month in range(1, 13))


def _random_frame(rng: random.Random, *, monthly: bool = False) -> Frame:
    cells: dict[tuple[object, ...], dict[str, object]] = {}
    for _ in range(rng.randint(1, 40)):
        # A null party reads as another party, and a null period names no cell.
        provider = rng.choice((*_PARTY_POOL, _NULL))
        recipient = rng.choice((*_PARTY_POOL, _NULL))
        provenance = rng.choice((_P, _Q))
        unit = rng.choice(tuple(_UNITS))
        stat_var = rng.choice(("dcid:ODA", "dcid:OOF"))
        method = rng.choice(("OECD_Disbursement", "OECD_Commitment"))
        # Months from 2010 to 2024 take three mask words.
        sampled = rng.sample(_MONTHS, rng.randint(1, 30)) if monthly else ()
        for year in sampled or rng.sample(range(2015, 2025), rng.randint(1, 4)):
            draw = rng.random()
            period = (
                _NULL_PERIOD
                if draw < 0.05
                else str(year)
                if draw < 0.8 or monthly
                else f"{year}-0{rng.randint(1, 2)}"
            )
            key = (stat_var, provider, recipient, unit, method, provenance, period)
            cells[key] = {
                "stat_var": stat_var,
                "provider": provider,
                "recipient": recipient,
                "time_period": period,
                "value": 1.0,
                "unit": _UNITS[unit],
                "measurementMethod": method,
                "provenance": provenance,
            }
    frame = Frame.build(role_keys=("provider", "recipient"), rows=list(cells.values()))
    table = frame.table
    for name in ("provider", "recipient", "time_period"):
        at = table.schema.get_field_index(name)
        column = table.column(name)
        null = _NULL_PERIOD if name == "time_period" else _NULL
        nulled = pc.if_else(pc.equal(column, pa.scalar(null)), pa.scalar(None, column.type), column)
        table = table.set_column(at, table.schema.field(at), nulled)
    return Frame(columns=frame.columns, table=table)


@pytest.mark.parametrize("row_ids", ["mixed_radix", "rank"])
@pytest.mark.parametrize(
    ("seed", "monthly"),
    [*((seed, False) for seed in range(300)), *((seed, True) for seed in range(300, 400))],
)
def test_the_kernel_cuts_as_its_reference(seed, monthly, row_ids, monkeypatch):
    if row_ids == "rank":
        # Every product of key widths reads as past 63 bits, so `_row_ids` ranks rows.
        monkeypatch.setattr(party_totals, "math", SimpleNamespace(prod=lambda _widths: 1 << 62))
    rng = random.Random(seed)
    frame = _random_frame(rng, monthly=monthly)
    roles = rng.choice((("provider",), ("recipient",), ("provider", "recipient")))
    split = rng.randint(1, max(frame.table.num_rows - 1, 1))

    def chunks():
        if rng_split:
            return iter(
                (
                    Frame(columns=frame.columns, table=frame.table.slice(0, split)),
                    Frame(columns=frame.columns, table=frame.table.slice(split)),
                )
            )
        return iter((frame,))

    rng_split = seed % 2 == 1
    assert (
        cut_party_totals(chunks, roles=roles, parties=_PARTIES).left_out
        == reference_cut_party_totals(chunks, roles=roles, parties=_PARTIES).left_out
    )
