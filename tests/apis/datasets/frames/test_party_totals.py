"""`dfo_apis.datasets.frames.party_totals`: which party roles are open, and which rows a cut leaves out."""

from __future__ import annotations

from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pytest
from dfo_frame_grammar import Frame, frame_sha256
from pydantic import TypeAdapter

from dfo_apis.datasets.frames import party_totals
from dfo_apis.datasets.frames.party_totals import (
    TRACE_KEY,
    PartyTotalsCut,
    cut_frame,
    cut_party_totals,
    open_party_roles,
)
from dfo_apis.datasets.models.manifest import Trace, TraceModel
from dfo_data_tools.indexes.code_index.model.types import PartyRow, WholeMarker
from dfo_data_tools.platform.vocabulary.roles import RoleAxis

_PROVIDER = "financingProvider"
_RECIPIENT = "financingRecipient"
_ROLES = (_PROVIDER, _RECIPIENT)

_DAC_TOTAL = "DACTotal"
_G7 = "GroupOfSeven"
_FRANCE = "country/FRA"
_GERMANY = "country/DEU"
_OFFICIAL = "DACOfficialDonors"
_GATES = "GatesFoundation"
_DEVELOPING = "DevelopingCountries"
_AFRICA_REGIONAL = "AfricaRegional"
_KENYA = "country/KEN"
_GHANA = "country/GHA"

_BOTH_SIDES: tuple[tuple[str, RoleAxis], ...] = (
    ("provenance/P", "origin"),
    ("provenance/P", "destination"),
)
"""A publication on both flow axes, so a fixture party reads its kind on either."""

# `_GERMANY` and `_GHANA` have no row, so the index declares no kind for them.
_PARTIES = {
    party.dcid: party
    for party in (
        PartyRow(dcid=_DAC_TOTAL, kind="total", published=_BOTH_SIDES),
        PartyRow(dcid=_G7, kind="total", published=_BOTH_SIDES),
        PartyRow(
            dcid=_OFFICIAL,
            kind="total",
            party_class="official",
            published=_BOTH_SIDES,
            whole=(WholeMarker(dataset="provenance/P", covers=("official",)),),
        ),
        PartyRow(dcid=_GATES, kind="party", party_class="private", published=_BOTH_SIDES),
        PartyRow(dcid=_FRANCE, kind="party", published=_BOTH_SIDES),
        PartyRow(dcid=_DEVELOPING, kind="total", published=_BOTH_SIDES),
        PartyRow(
            dcid=_AFRICA_REGIONAL, kind="residual", party_class="residual", published=_BOTH_SIDES
        ),
        PartyRow(dcid=_KENYA, kind="party", published=_BOTH_SIDES),
    )
}


def _frame(pairs: list[tuple[str, str]]) -> Frame:
    return Frame.build(
        role_keys=_ROLES,
        rows=[
            {
                "stat_var": "dcid:SV",
                _PROVIDER: provider,
                _RECIPIENT: recipient,
                "time_period": "2022",
                "value": float(index),
            }
            for index, (provider, recipient) in enumerate(pairs)
        ],
    )


def _kept(
    frame: Frame, *, identity: dict[str, object]
) -> tuple[set[tuple[object, object]], list[dict[str, object]]]:
    """The (provider, recipient) pairs a cut keeps of `frame` under `identity`, and its trace
    entries."""
    cut = cut_party_totals(
        lambda: iter((frame,)),
        roles=open_party_roles(identity, _ROLES),
        parties=_PARTIES,
    )
    kept = {
        (row[1], row[2]) for chunk in cut.chunks(lambda: iter((frame,)))() for row in chunk.rows
    }
    return kept, cut.trace_entries()


_EVERY_PAIR = [
    (provider, recipient)
    for provider in (_DAC_TOTAL, _G7, _OFFICIAL, _FRANCE, _GERMANY, _GATES)
    for recipient in (_DEVELOPING, _AFRICA_REGIONAL, _KENYA, _GHANA)
]


@pytest.mark.parametrize(
    ("identity", "kept_providers", "kept_recipients", "entries"),
    [
        pytest.param(
            {"entities": {}},
            {_FRANCE, _GERMANY, _GATES},
            {_AFRICA_REGIONAL, _KENYA, _GHANA},
            [
                {"role": _PROVIDER, "provenance": None, "entities": [_OFFICIAL, _DAC_TOTAL, _G7]},
                {"role": _RECIPIENT, "provenance": None, "entities": [_DEVELOPING]},
            ],
            id="both-open",
        ),
        pytest.param(
            {"entities": {"destination": [_DEVELOPING, _KENYA]}},
            {_FRANCE, _GERMANY, _GATES},
            {_DEVELOPING, _AFRICA_REGIONAL, _KENYA, _GHANA},
            [{"role": _PROVIDER, "provenance": None, "entities": [_OFFICIAL, _DAC_TOTAL, _G7]}],
            id="recipient-bound-by-axis-label",
        ),
        pytest.param(
            {"entities": {"provider": [_DAC_TOTAL]}},
            {_DAC_TOTAL, _G7, _OFFICIAL, _FRANCE, _GERMANY, _GATES},
            {_AFRICA_REGIONAL, _KENYA, _GHANA},
            [{"role": _RECIPIENT, "provenance": None, "entities": [_DEVELOPING]}],
            id="provider-bound-by-caller-role",
        ),
    ],
)
def test_a_cut_leaves_out_the_totals_of_each_open_party_role(
    identity, kept_providers, kept_recipients, entries
):
    """Totals, whole totals included, leave an open role; parties of either class, residuals
    and undeclared parties stay, and a bound role keeps every party whatever its kind."""
    kept, trace = _kept(_frame(_EVERY_PAIR), identity=identity)

    assert kept == {
        (provider, recipient)
        for provider, recipient in _EVERY_PAIR
        if provider in kept_providers and recipient in kept_recipients
    }
    assert trace == entries


@pytest.mark.parametrize(
    "identity",
    [
        pytest.param({"entities": {}}, id="both-open"),
        pytest.param({"entities": {"destination": [_DEVELOPING, _KENYA]}}, id="provider-open"),
    ],
)
def test_a_cut_of_a_frame_a_cut_made_leaves_nothing_out(identity):
    """A cut of the rows a cut kept keeps every row and records no entry, so a cut whose file
    is linked under the version it made makes that version again from it."""
    frame = _frame(_EVERY_PAIR)
    roles = open_party_roles(identity, _ROLES)
    first = cut_party_totals(lambda: iter((frame,)), roles=roles, parties=_PARTIES)
    kept = list(first.chunks(lambda: iter((frame,)))())
    assert first.trace_entries()

    again = cut_party_totals(lambda: iter(kept), roles=roles, parties=_PARTIES)

    assert again.trace_entries() == []
    assert [row for chunk in again.chunks(lambda: iter(kept))() for row in chunk.rows] == [
        row for chunk in kept for row in chunk.rows
    ]


def test_a_series_whose_every_row_is_a_total_keeps_them():
    """Each recipient's series of providers holds only totals, and so does the G7's series of
    recipients, though the DAC total's holds Kenya and Ghana: the totals are then the only
    parties their series holds."""
    pairs = [(_DAC_TOTAL, _KENYA), (_G7, _DEVELOPING), (_DAC_TOTAL, _GHANA)]

    kept, trace = _kept(_frame(pairs), identity={"entities": {}})

    assert kept == set(pairs)
    assert trace == []


def test_each_role_reads_the_rows_the_roles_before_it_kept():
    """Once the DAC total leaves Kenya's providers, the DAC total's series of recipients holds
    only developing countries, so the recipient keeps them."""
    pairs = [(_DAC_TOTAL, _KENYA), (_FRANCE, _KENYA), (_DAC_TOTAL, _DEVELOPING)]

    kept, trace = _kept(_frame(pairs), identity={"entities": {}})

    assert kept == {(_FRANCE, _KENYA), (_DAC_TOTAL, _DEVELOPING)}
    assert trace == [
        {
            "role": _PROVIDER,
            "provenance": None,
            "entities": [_DAC_TOTAL],
            "kept_in": [_kept_in("2022", recipient=_DEVELOPING)],
        }
    ]


_P = "provenance/P"


def test_a_role_reads_no_null_period_row_of_a_total_the_role_before_it_cut():
    """The G7 loses its row to Kenya, beside France, so its row to Ghana with a null period goes
    too, though Ghana has no other provider: a trace names text periods alone. The G7's one
    recipient left is then developing countries, a total the recipient role keeps."""
    null_period = "1900"
    frame = Frame.build(
        role_keys=_ROLES,
        rows=[
            {
                "stat_var": "dcid:SV",
                _PROVIDER: provider,
                _RECIPIENT: recipient,
                "provenance": _P,
                "time_period": period,
                "value": 1.0,
            }
            for period, provider, recipient in (
                ("2021", _FRANCE, _KENYA),
                ("2021", _G7, _KENYA),
                (null_period, _G7, _GHANA),
                ("2022", _G7, _DEVELOPING),
            )
        ],
    )
    at = frame.columns.index("time_period")
    periods = frame.table.column(at)
    nulled = pc.if_else(pc.equal(periods, null_period), pa.scalar(None, pa.string()), periods)
    frame = Frame(columns=frame.columns, table=frame.table.set_column(at, "time_period", nulled))

    kept, trace = _kept(frame, identity={})

    assert kept == {(_FRANCE, _KENYA), (_G7, _DEVELOPING)}
    assert trace == [
        {
            "role": _PROVIDER,
            "provenance": _P,
            "entities": [_G7],
            "kept_in": [_kept_in("2022", recipient=_DEVELOPING)],
        }
    ]


def _kept_in(
    *periods: str, recipient: str, unit: object = None, stat_var: str = "dcid:SV"
) -> dict[str, object]:
    """A `kept_in` item of the provider role: the series of `recipient` and its `periods`."""
    return {
        "series": {
            _RECIPIENT: recipient,
            "measurementMethod": None,
            "stat_var": stat_var,
            "unit": unit,
        },
        "time_periods": list(periods),
    }


@pytest.mark.parametrize(
    ("rows", "kept", "entries"),
    [
        pytest.param(
            [("2021", _FRANCE), ("2021", _OFFICIAL), ("2022", _OFFICIAL)],
            [("2021", _FRANCE), ("2022", _OFFICIAL)],
            [
                {
                    "role": _PROVIDER,
                    "provenance": _P,
                    "entities": [_OFFICIAL],
                    "kept_in": [_kept_in("2022", recipient=_KENYA)],
                }
            ],
            id="whole-total-alone-in-a-year-stays-there",
        ),
        pytest.param(
            [("2021", _FRANCE), ("2021", _G7), ("2022", _G7)],
            [("2021", _FRANCE)],
            [{"role": _PROVIDER, "provenance": _P, "entities": [_G7]}],
            id="ordinary-total-alone-in-a-year-leaves",
        ),
        pytest.param(
            [
                ("1968", _DAC_TOTAL),
                ("1968", _G7),
                ("1968", _OFFICIAL),
                ("1969", _FRANCE),
                ("1969", _DAC_TOTAL),
                ("1969", _G7),
                ("1969", _OFFICIAL),
            ],
            [("1968", _OFFICIAL), ("1969", _FRANCE)],
            [
                {"role": _PROVIDER, "provenance": _P, "entities": [_DAC_TOTAL, _G7]},
                {
                    "role": _PROVIDER,
                    "provenance": _P,
                    "entities": [_OFFICIAL],
                    "kept_in": [_kept_in("1968", recipient=_KENYA)],
                },
            ],
            id="totals-only-year-keeps-its-whole-total",
        ),
        pytest.param(
            [("2021", _GATES), ("2021", _OFFICIAL), ("2021", _G7)],
            [("2021", _OFFICIAL), ("2021", _GATES)],
            [{"role": _PROVIDER, "provenance": _P, "entities": [_G7]}],
            id="whole-total-beside-another-class",
        ),
        pytest.param(
            [("2021", _GATES), ("2021", _GERMANY), ("2021", _OFFICIAL)],
            [("2021", _GATES), ("2021", _GERMANY)],
            [{"role": _PROVIDER, "provenance": _P, "entities": [_OFFICIAL]}],
            id="whole-total-beside-an-unknown-class",
        ),
        pytest.param(
            [("2021", _GATES), ("2021", _AFRICA_REGIONAL), ("2021", _OFFICIAL)],
            [("2021", _AFRICA_REGIONAL), ("2021", _GATES)],
            [{"role": _PROVIDER, "provenance": _P, "entities": [_OFFICIAL]}],
            id="whole-total-beside-a-residual",
        ),
        pytest.param(
            [("2021", _FRANCE), ("2022", _OFFICIAL)],
            [("2021", _FRANCE), ("2022", _OFFICIAL)],
            [],
            id="a-cut-keeping-every-total-leaves-nothing-out",
        ),
        pytest.param(
            [("1968", _DAC_TOTAL), ("1968", _G7), ("1968", _OFFICIAL)],
            [("1968", _OFFICIAL)],
            [{"role": _PROVIDER, "provenance": _P, "entities": [_DAC_TOTAL, _G7]}],
            id="all-totals-role-keeps-its-whole-total",
        ),
        pytest.param(
            [("1968", _DAC_TOTAL), ("1968", _OFFICIAL), ("1969", _DAC_TOTAL), ("1969", _G7)],
            [("1968", _OFFICIAL), ("1969", _DAC_TOTAL), ("1969", _G7)],
            [
                {
                    "role": _PROVIDER,
                    "provenance": _P,
                    "entities": [_DAC_TOTAL],
                    "kept_in": [_kept_in("1969", recipient=_KENYA)],
                }
            ],
            id="all-totals-role-keeps-a-year-without-a-whole-total",
        ),
    ],
)
def test_a_year_holding_only_totals_keeps_its_whole_totals(
    rows: list[tuple[str, str]],
    kept: list[tuple[str, str]],
    entries: list[dict[str, object]],
):
    """A year in which the role holds only totals keeps the whole ones and loses the rest, and a
    year holding another party loses every total but a whole one of a known class no other party
    has or may have (India's 1968 receipts from DAC2B list only the DAC total, the G7 and
    official donors). A role holding no other party in any year
    keeps every total of a year without a whole one. The trace names the years each total
    stayed, a cut rebuilt from it keeps the same rows, and a cut that keeps every row leaves
    nothing out."""
    frame = Frame.build(
        role_keys=_ROLES,
        rows=[
            {
                "stat_var": "dcid:SV",
                _PROVIDER: provider,
                _RECIPIENT: _KENYA,
                "provenance": _P,
                "time_period": period,
                "value": 1.0,
            }
            for period, provider in rows
        ],
    )
    cut = cut_party_totals(
        lambda: iter((frame,)), roles=open_party_roles({}, _ROLES), parties=_PARTIES
    )
    rebuilt = PartyTotalsCut.of_trace_entries(cut.trace_entries())

    for one in (cut, rebuilt):
        kept_rows = [
            (row[frame.columns.index("time_period")], row[frame.columns.index(_PROVIDER)])
            for chunk in one.chunks(lambda: iter((frame,)))()
            for row in chunk.rows
        ]
        assert sorted(kept_rows) == kept
    assert cut.trace_entries() == entries == rebuilt.trace_entries()
    assert rebuilt == cut
    assert bool(cut.left_out) == bool(entries)
    trace = {TRACE_KEY: cut.trace_entries()}
    assert TypeAdapter(TraceModel).validate_python(trace, strict=True) == trace


_USD_2021 = {"base_year": 2021, "currency": "USD", "prices": "constant"}


@pytest.mark.parametrize(
    ("identity", "rows", "kept", "entries"),
    [
        pytest.param(
            {},
            [("2022", _OFFICIAL, _GHANA), ("2022", _G7, _KENYA)],
            [("2022", _OFFICIAL, _GHANA), ("2022", _G7, _KENYA)],
            [],
            id="ghana-whole-total-leaves-kenya-g7-alone",
        ),
        pytest.param(
            {"entities": {"destination": [_GHANA, _KENYA]}},
            [("2022", _OFFICIAL, _GHANA), ("2022", _G7, _KENYA)],
            [("2022", _OFFICIAL, _GHANA), ("2022", _G7, _KENYA)],
            [],
            id="ghana-whole-total-leaves-kenya-g7-alone-recipients-bound",
        ),
        pytest.param(
            {},
            [("2021", _FRANCE, _KENYA), ("2022", _G7, _KENYA), ("2022", _DAC_TOTAL, _GHANA)],
            [("2021", _FRANCE, _KENYA), ("2022", _DAC_TOTAL, _GHANA)],
            [{"role": _PROVIDER, "provenance": _P, "entities": [_G7]}],
            id="series-with-members-loses-its-total-series-of-totals-keeps-its-own",
        ),
        pytest.param(
            {},
            [
                ("2021", _FRANCE, _KENYA),
                ("2021", _DAC_TOTAL, _KENYA),
                ("2022", _DAC_TOTAL, _GHANA),
                ("2021", _DAC_TOTAL, _GHANA),
            ],
            [("2021", _FRANCE, _KENYA), ("2021", _DAC_TOTAL, _GHANA), ("2022", _DAC_TOTAL, _GHANA)],
            [
                {
                    "role": _PROVIDER,
                    "provenance": _P,
                    "entities": [_DAC_TOTAL],
                    "kept_in": [_kept_in("2021", "2022", recipient=_GHANA, unit=_USD_2021)],
                }
            ],
            id="trace-names-each-series-cell-a-total-stayed-in",
        ),
    ],
)
def test_each_series_of_a_role_keeps_its_own_totals(
    identity: dict[str, object],
    rows: list[tuple[str, str, str]],
    kept: list[tuple[str, str, str]],
    entries: list[dict[str, object]],
):
    """A series is every column of the frame's grain but the role, `time_period` and
    `provenance`, so another recipient, open or bound, is another series: Ghana's whole
    official-donor total in a year leaves Kenya's lone G7 row of that year alone, and a series
    holding members in some year loses its totals in a year of only totals while a series of
    only totals keeps them. The trace names each cell a total stayed in, its unit in the
    unit's JSON form, and a cut rebuilt from it keeps the same rows."""
    frame = Frame.build(
        role_keys=_ROLES,
        rows=[
            {
                "stat_var": "dcid:SV",
                _PROVIDER: provider,
                _RECIPIENT: recipient,
                "provenance": _P,
                "time_period": period,
                "unit": _USD_2021,
                "value": 1.0,
            }
            for period, provider, recipient in rows
        ],
    )
    cut = cut_party_totals(
        lambda: iter((frame,)), roles=open_party_roles(identity, _ROLES), parties=_PARTIES
    )
    rebuilt = PartyTotalsCut.of_trace_entries(cut.trace_entries())

    at = [frame.columns.index(name) for name in ("time_period", _PROVIDER, _RECIPIENT)]
    for one in (cut, rebuilt):
        kept_rows = [
            tuple(row[index] for index in at)
            for chunk in one.chunks(lambda: iter((frame,)))()
            for row in chunk.rows
        ]
        assert sorted(kept_rows) == sorted(kept)
    assert cut.trace_entries() == entries == rebuilt.trace_entries()
    assert rebuilt == cut
    trace = {TRACE_KEY: cut.trace_entries()}
    assert TypeAdapter(TraceModel).validate_python(trace, strict=True) == trace


@pytest.mark.parametrize(
    ("identity", "open_roles"),
    [
        ({}, (_PROVIDER, _RECIPIENT)),
        ({"entities": {"origin": [_FRANCE]}}, (_RECIPIENT,)),
        ({"entities": {_RECIPIENT: [_KENYA]}}, (_PROVIDER,)),
        ({"entities": {"creditor": [_FRANCE], "debtor": [_KENYA]}}, ()),
        ({"entities": {"observationAbout": [_KENYA]}}, (_PROVIDER, _RECIPIENT)),
    ],
    ids=["none-bound", "axis-label", "graph-role", "debt-roles", "subject-role"],
)
def test_a_party_role_is_open_unless_an_entity_binds_its_axis(identity, open_roles):
    assert open_party_roles(identity, ("observationAbout", *_ROLES)) == open_roles


def test_the_cut_frame_hashes_and_counts_the_rows_it_keeps():
    """Its hash is the hash of the kept rows built as a frame of their own, and its counts are
    theirs, split across chunks or not."""
    pairs = [(_DAC_TOTAL, _KENYA), (_FRANCE, _KENYA), (_FRANCE, _GHANA), (_G7, _GHANA)]
    whole = _frame(pairs)
    chunks = (
        Frame(columns=whole.columns, table=whole.table.slice(0, 2)),
        Frame(columns=whole.columns, table=whole.table.slice(2)),
    )
    cut = cut_party_totals(
        lambda: iter(chunks), roles=open_party_roles({}, _ROLES), parties=_PARTIES
    )

    kept = cut_frame(lambda: iter(chunks), cut, role_columns=_ROLES)

    expected = Frame.build(
        role_keys=_ROLES,
        rows=[
            {
                "stat_var": "dcid:SV",
                _PROVIDER: _FRANCE,
                _RECIPIENT: recipient,
                "time_period": "2022",
                "value": value,
            }
            for recipient, value in ((_KENYA, 1.0), (_GHANA, 2.0))
        ],
    )
    assert kept.frame_sha256 == frame_sha256(expected) != frame_sha256(whole)
    assert kept.rows == 2
    assert kept.distinct == {_PROVIDER: 1, _RECIPIENT: 2, "years": 1}


def test_the_cut_frame_counts_no_null_role_cell_as_a_value():
    """A null role cell counts as no entity, as a materialisation's coverage counts it."""
    built = _frame([(_DAC_TOTAL, _KENYA), (_FRANCE, _KENYA), (_FRANCE, _GHANA)])
    recipients = built.table.column(_RECIPIENT).to_pylist()
    # France's Ghana row, so the rows stay in key order: a null sorts first.
    recipients[1] = None
    table = built.table.set_column(
        built.table.schema.get_field_index(_RECIPIENT),
        built.table.schema.field(_RECIPIENT),
        pa.array(recipients, type=built.table.schema.field(_RECIPIENT).type),
    )
    whole = Frame.from_table(columns=built.columns, table=table)
    cut = cut_party_totals(
        lambda: iter((whole,)), roles=open_party_roles({}, _ROLES), parties=_PARTIES
    )

    kept = cut_frame(lambda: iter((whole,)), cut, role_columns=_ROLES)

    assert kept.rows == 2
    assert kept.distinct == {_PROVIDER: 1, _RECIPIENT: 1, "years": 1}


_DAC2A = "provenance/OECDDAC2A"
_CRS = "provenance/OECDCreditorReportingSystem"
_IMF = "InternationalMonetaryFund"
_TRUST_FUNDS = "IMFConcessionalTrustFunds"


# Kenya 2020: DAC2A publishes the IMF and its Concessional Trust Funds at 756,055,477 each, and
# the CRS, which never publishes the IMF, the trust funds alone.
_KENYA_2020 = [
    (_DAC2A, _IMF, 756_055_477.0),
    (_DAC2A, _TRUST_FUNDS, 756_055_477.0),
    (_DAC2A, _FRANCE, 100_000_000.0),
    (_CRS, _TRUST_FUNDS, 756_055_477.0),
]


def _kenya_2020_frame() -> Frame:
    return Frame.build(
        role_keys=_ROLES,
        rows=[
            {
                "stat_var": "dcid:SV",
                _PROVIDER: provider,
                _RECIPIENT: _KENYA,
                "provenance": provenance,
                "time_period": "2020",
                "value": value,
            }
            for provenance, provider, value in _KENYA_2020
        ],
    )


def _kept_rows(cut: PartyTotalsCut, frame: Frame) -> list[tuple[Any, ...]]:
    """The `(provenance, provider, value)` rows `cut` keeps of `frame`, sorted."""
    at = [frame.columns.index(name) for name in ("provenance", _PROVIDER, "value")]
    return sorted(
        tuple(row[index] for index in at)
        for chunk in cut.chunks(lambda: iter((frame,)))()
        for row in chunk.rows
    )


def test_a_party_that_is_a_total_in_one_dataset_leaves_that_datasets_rows_alone():
    """A sum of DAC2A donors counted the IMF twice. The trust funds are a total in DAC2A and a
    party in the CRS, so the cut drops their DAC2A row and keeps their CRS row."""
    parties = {
        **_PARTIES,
        _IMF: PartyRow(dcid=_IMF, kind="party", party_class="official", published=_BOTH_SIDES),
        _TRUST_FUNDS: PartyRow(
            dcid=_TRUST_FUNDS,
            kind="party",
            party_class="official",
            published=((_CRS, "origin"), (_DAC2A, "origin")),
            dataset_kinds=((_DAC2A, "total"),),
        ),
    }
    frame = _kenya_2020_frame()
    cut = cut_party_totals(
        lambda: iter((frame,)), roles=open_party_roles({}, _ROLES), parties=parties
    )
    kept = _kept_rows(cut, frame)

    assert kept == sorted(_KENYA_2020[:1] + _KENYA_2020[2:])
    assert sum(value for provenance, _, value in kept if provenance == _DAC2A) == 856_055_477.0
    assert cut.trace_entries() == [
        {"role": _PROVIDER, "provenance": _DAC2A, "entities": [_TRUST_FUNDS]}
    ]
    assert PartyTotalsCut.of_trace_entries(cut.trace_entries()) == cut


@pytest.mark.parametrize(
    ("entries", "kept"),
    [
        pytest.param(
            [{"role": _PROVIDER, "entities": [_TRUST_FUNDS]}],
            [0, 2],
            id="recorded-without-provenance-cuts-every-dataset",
        ),
        pytest.param(
            [{"role": _PROVIDER, "provenance": _DAC2A, "entities": [_TRUST_FUNDS]}],
            [0, 2, 3],
            id="recorded-with-provenance-cuts-that-dataset",
        ),
        pytest.param(
            [
                {"role": _PROVIDER, "provenance": _CRS, "entities": [_TRUST_FUNDS]},
                {"role": _PROVIDER, "provenance": _DAC2A, "entities": [_IMF, _TRUST_FUNDS]},
            ],
            [2],
            id="one-role-in-two-datasets",
        ),
        pytest.param(
            [
                {
                    "role": _PROVIDER,
                    "provenance": _DAC2A,
                    "entities": [_TRUST_FUNDS],
                    "kept_in": [_kept_in("2020", recipient=_KENYA)],
                }
            ],
            [0, 1, 2, 3],
            id="recorded-kept-cell-keeps-those-rows",
        ),
        pytest.param(
            [
                {
                    "role": _PROVIDER,
                    "provenance": _DAC2A,
                    "entities": [_IMF, _TRUST_FUNDS],
                    "kept_in": [
                        _kept_in("2020", recipient=_GHANA),
                        _kept_in("2020", recipient=_KENYA, stat_var="dcid:Other"),
                        _kept_in("2019", recipient=_KENYA),
                    ],
                }
            ],
            [2, 3],
            id="recorded-kept-cells-cut-every-other-cell",
        ),
    ],
)
def test_a_cut_rebuilt_from_a_trace_leaves_out_the_rows_it_recorded(
    entries: list[dict[str, object]], kept: list[int]
):
    """A version recorded before its trace named the provenance left those parties out of
    every dataset's rows, one whose entry names `kept_in` kept their rows in those cells alone,
    and a rebuilt cut writes back the entries it was rebuilt from, in the shape the served
    manifest's trace types."""
    cut = PartyTotalsCut.of_trace_entries(entries)

    assert _kept_rows(cut, _kenya_2020_frame()) == sorted(_KENYA_2020[index] for index in kept)
    assert cut.trace_entries() == entries
    trace = {TRACE_KEY: cut.trace_entries()}
    assert TypeAdapter(TraceModel).validate_python(trace, strict=True) == trace


def test_a_trace_keeps_its_null_provenance_through_a_response_dump():
    """The doors dump responses with `exclude_none`, and an entry with a null `provenance`
    names rows with no provenance where an absent one names every dataset's rows."""
    trace = {TRACE_KEY: [{"role": _PROVIDER, "provenance": None, "entities": [_TRUST_FUNDS]}]}
    adapter = TypeAdapter(Trace)

    assert adapter.dump_python(adapter.validate_python(trace), mode="json", exclude_none=True) == (
        trace
    )


def _encoded(chunk: Frame, encoding: str) -> Frame:
    """`chunk` with each text column but `unit` as `encoding`: a dictionary of this chunk's own
    values or a large string."""
    table = chunk.table
    for at, column in enumerate(table.columns):
        if not pa.types.is_string(column.type):
            continue
        encoded = (
            column.dictionary_encode()
            if encoding == "dictionary"
            else column.cast(pa.large_string())
        )
        table = table.set_column(at, table.schema.field(at).name, encoded)
    return Frame(columns=chunk.columns, table=table)


@pytest.mark.parametrize("encoding", ["dictionary", "large"])
def test_a_cut_reads_text_columns_of_any_encoding_across_chunks(encoding: str):
    """France gives to Kenya in 2021 in the first chunk, which holds no total. The second
    chunk's totals then lose Kenya's series, which holds France, and official donors keep
    Ghana's 2022, a year of totals alone. The chunks encode their text columns each with a
    dictionary of its own, or as large strings."""
    rows = [
        ("2021", _FRANCE, _KENYA),
        ("2021", _OFFICIAL, _KENYA),
        ("2022", _G7, _KENYA),
        ("2022", _OFFICIAL, _GHANA),
    ]
    frame = Frame.build(
        role_keys=_ROLES,
        rows=[
            {
                "stat_var": "dcid:SV",
                _PROVIDER: provider,
                _RECIPIENT: recipient,
                "provenance": _P,
                "time_period": period,
                "value": 1.0,
            }
            for period, provider, recipient in rows
        ],
    )
    france = pc.equal(frame.table.column(_PROVIDER), _FRANCE)
    chunks = tuple(
        _encoded(Frame(columns=frame.columns, table=frame.table.filter(mask)), encoding)
        for mask in (france, pc.invert(france))
    )
    cut = cut_party_totals(
        lambda: iter(chunks), roles=open_party_roles({}, _ROLES), parties=_PARTIES
    )

    assert cut.trace_entries() == [
        {"role": _PROVIDER, "provenance": _P, "entities": [_G7]},
        {
            "role": _PROVIDER,
            "provenance": _P,
            "entities": [_OFFICIAL],
            "kept_in": [_kept_in("2022", recipient=_GHANA)],
        },
    ]
    at = [frame.columns.index(name) for name in ("time_period", _PROVIDER, _RECIPIENT)]
    for one in (cut, PartyTotalsCut.of_trace_entries(cut.trace_entries())):
        kept = [
            tuple(row[index] for index in at)
            for chunk in one.chunks(lambda: iter(chunks))()
            for row in chunk.rows
        ]
        assert sorted(kept) == [("2021", _FRANCE, _KENYA), ("2022", _OFFICIAL, _GHANA)]


def test_a_role_without_total_rows_reads_no_cells(monkeypatch: pytest.MonkeyPatch):
    """Neither open role holds a total, so the cut reads no cell of the frame."""

    def refused(*args: object) -> pa.Table:
        raise AssertionError("a role without total rows read its cells")

    monkeypatch.setattr(party_totals, "cell_keys", refused)
    frame = _frame([(_FRANCE, _KENYA), (_GATES, _GHANA), (_GERMANY, _AFRICA_REGIONAL)])

    kept, trace = _kept(frame, identity={})

    assert len(kept) == 3
    assert trace == []
