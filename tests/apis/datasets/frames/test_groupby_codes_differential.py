"""A render's collapse of frame slices, folded over integer codes
(`dfo_data_tools.materialise.output.groupby_codes.collapse_codes`), answers and refuses as the whole-table row engine
does, through `render._reshape`.

Each seed draws an index, a frame and a groupby: which StatVars hold rows and in which cells,
distinct real values with some that overflow or cancel, a unit or method that varies within a
group, an absent member read as zero or unknown, a level roll-up, a `groupby.codes` selection.
The oracle reads the frame as one table (`frame_chunks=None`). The candidate reads it as frame
slices of a few rows, the path a mint's render takes. An answer must give the same frame hash,
rows and warnings; a refusal the same type, axis, precondition and text.
"""

from __future__ import annotations

import dataclasses
import math
import random
import struct
import sys
from collections.abc import Callable, Iterable, Sequence
from typing import cast

import pyarrow as pa
import pytest
from dfo_frame_grammar import Frame, FrameError

from dfo_analysis_engine.kernel import common as engine_common
from dfo_analysis_engine.kernel.common import pooled_parties
from dfo_analysis_engine.paired_verbs import two_sided
from dfo_analysis_engine.paired_verbs.two_sided import sum_side
from dfo_analysis_engine.verbs import aggregate
from dfo_analysis_engine.verbs.aggregate import run_aggregate
from dfo_analysis_engine.vocabulary import sums
from dfo_apis.datasets.models.options import GroupbyOptions, MintOptions
from dfo_apis.datasets.render import reshape as render
from dfo_apis.datasets.render.reshape import RenderReads, ReshapeResult, reshape_frame
from dfo_data_tools.indexes.code_index.model.declarations import CRS, DATASETS
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import (
    CodeRow,
    CodeSystemDeclaration,
    IndexStamp,
    PartyRow,
    StatVarRow,
)
from dfo_data_tools.materialise.output import groupby_codes
from dfo_data_tools.materialise.output import reshape as reshape_module
from dfo_data_tools.materialise.output.formats import Table, canonical_frame_rows
from dfo_data_tools.materialise.output.reshape import ExpectedPopulation
from dfo_data_tools.materialise.output.reshape import Table as ReshapeTable
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup
from dfo_data_tools.materialise.vocabulary.errors import (
    MaterialisationError,
    OverCeilingError,
)
from tests.apis.datasets._graph_doubles import FakeMintGraphReader


def reshape(
    data: Frame | pa.Table,
    *,
    mint: MintOptions,
    index: CodeIndex,
    resolved: Sequence[str],
    entity_columns: Sequence[str],
    slice_rows: int | None,
    provenance_refs: Sequence[str] = (CRS,),
    fold_max_rows: int | None = None,
) -> ReshapeResult:
    """`render._reshape` over `data`, a frame or a canonical frame table: as one table with no
    `slice_rows`, else as frame slices of `slice_rows` rows, read through the fold ceiling
    `fold_max_rows` when it is given (`render._within_fold_ceiling`)."""
    table = data.table if isinstance(data, Frame) else data
    columns = tuple(table.column_names)
    if slice_rows is None:
        whole = ReshapeTable(columns=columns, rows=tuple(canonical_frame_rows(table)))
        first, frame_chunks = cast(Table, whole), None
    else:
        chunks = [
            render.frame_rows(columns, table.slice(start, slice_rows))
            for start in range(0, max(table.num_rows, 1), slice_rows)
        ]
        first = chunks[0]
        frame_chunks = (
            iter(chunks)
            if fold_max_rows is None
            else render.within_fold_ceiling(iter(chunks), cap=fold_max_rows)
        )
    return reshape_frame(
        first,
        options=mint,
        entity_columns=entity_columns,
        reads=RenderReads(
            enrichment=EnrichmentLookup(FakeMintGraphReader()), parties={}, known={}, deadline=None
        ),
        code_index=index,
        resolved_stat_var_refs=tuple(resolved),
        provenance_refs=tuple(provenance_refs),
        subject_id="spec_codes",
        frame_chunks=frame_chunks,
        pivot_max_output_cells=5_000_000,
    )


type Outcome = tuple[object, ...]


def outcome(run: Callable[[], ReshapeResult]) -> Outcome:
    """What a reshape gives: its collapse frame's hash, its rows and its warnings, or its
    refusal's type, axis, precondition and text."""
    try:
        result = run()
    except (MaterialisationError, ValueError, TypeError) as refusal:
        return (
            "refused",
            type(refusal).__name__,
            getattr(refusal, "axis", None),
            getattr(refusal, "precondition", None),
            str(refusal),
        )
    return (
        "served",
        None if result.collapse is None else result.collapse.frame_sha256,
        result.table.columns,
        tuple(result.table.rows),
        result.warnings,
    )


def both(
    data: Frame | pa.Table,
    *,
    mint: MintOptions,
    index: CodeIndex,
    resolved: Sequence[str],
    entity_columns: Sequence[str],
    slice_rows: int = 3,
    provenance_refs: Sequence[str] = (CRS,),
    mutate: Callable[[], None] | None = None,
) -> tuple[Outcome, Outcome]:
    """The outcome of `data` read as one table and as frame slices, `mutate` applied between
    them."""

    def run(slices: int | None) -> Outcome:
        return outcome(
            lambda: reshape(
                data,
                mint=mint,
                index=index,
                resolved=resolved,
                entity_columns=entity_columns,
                slice_rows=slices,
                provenance_refs=provenance_refs,
            )
        )

    whole = run(None)
    if mutate is not None:
        mutate()
    return whole, run(slice_rows)


_ROLES = ("financingProvider", "financingRecipient")
_COLUMNS = ("stat_var", *_ROLES, "time_period", "value", "unit", "measurementMethod", "provenance")
_PURPOSE_PARENTS = {"100": None, "101": "100", "102": "100", "103": None, "104": "103"}
_FINANCES = ("110", "421", "520")
# `crsTypeOfFlow` is decoded but not summable: a sum keeps it, and a frame whose StatVars hold
# both flows is left a table grouped by it.
_FLOWS = ("10", "20")
_USD = "dcid:USDollar"
_CONVERTED = {
    "currency": "USD",
    "prices": "constant",
    "base_year": 2023,
    "recipe": "ConversionRecipeDAC",
    "deflation_basis": "donor",
}


def _code(system: str, prefix: str, code: str, parent: str | None) -> CodeRow:
    return CodeRow(
        dcid=f"dcid:{prefix}{code}",
        code_system=system,
        code=code,
        label=f"{system} {code}",
        synonyms=(),
        parent=None if parent is None else f"dcid:{prefix}{parent}",
    )


_CODES = (
    *(_code("crsPurpose", "CRSPurposeCode", c, p) for c, p in _PURPOSE_PARENTS.items()),
    *(_code("crsTypeOfFinance", "CRSTypeOfFinanceCode", c, None) for c in _FINANCES),
    *(_code("crsTypeOfFlow", "CRSTypeOfFlowCode", c, None) for c in _FLOWS),
)


def _stat_var(dcid: str, **constraints: str) -> StatVarRow:
    return StatVarRow(
        dcid=dcid,
        population_type="Amount",
        measured_property="amount",
        stat_type=None,
        measurement_qualifier=None,
        measurement_denominator=None,
        observation_properties=_ROLES,
        constraint_properties=constraints,
    )


STAT_VARS = tuple(
    _stat_var(
        f"SV_{purpose}_{finance}_{flow}",
        crsPurpose=f"dcid:CRSPurposeCode{purpose}",
        crsTypeOfFinance=f"dcid:CRSTypeOfFinanceCode{finance}",
        crsTypeOfFlow=f"dcid:CRSTypeOfFlowCode{flow}",
    )
    for purpose in _PURPOSE_PARENTS
    for finance in _FINANCES
    for flow in _FLOWS
)


def code_index(*, absent_zero: bool, extra: Sequence[StatVarRow] = ()) -> CodeIndex:
    """The fixture index, its CRS dataset reading an absent member as zero or unknown."""
    return CodeIndex(
        stamp=IndexStamp(
            graph_endpoint="https://example.test/core/api",
            code_counts={},
            statvar_shape_counts={},
            content_hash="deadbeef",
        ),
        declarations=tuple(
            CodeSystemDeclaration(
                code_system=system,
                hierarchical=True,
                disjoint_from_children=True,
                summable=summable,
                absent_reading="zero",
                plain_name=name,
            )
            for system, name, summable in (
                ("crsPurpose", "sector", True),
                ("crsTypeOfFinance", "type", True),
                ("crsTypeOfFlow", "flow", False),
            )
        ),
        datasets=tuple(
            dataclasses.replace(dataset, absent_observation="zero" if absent_zero else "unknown")
            for dataset in DATASETS
            if dataset.id == CRS
        ),
        codes=_CODES,
        statvars=(*STAT_VARS, *extra),
        parties=tuple(
            PartyRow(dcid=f"country/{name}", kind="party", published=())
            for name in ("USA", "FRA", "GBR", "KEN", "GHA", "UGA", "TZA")
        ),
    )


def frame(rows: Sequence[Sequence[object]], columns: Sequence[str] = _COLUMNS) -> Frame:
    """The frame of `rows`, tuples of cells in `columns` order, a null cell left out."""
    return Frame.build(
        role_keys=_ROLES,
        rows=[
            {column: cell for column, cell in zip(columns, row, strict=True) if cell is not None}
            for row in rows
        ],
    )


def options(
    by: Sequence[str],
    *,
    levels: dict[str, int] | None = None,
    codes: dict[str, list[str]] | None = None,
) -> MintOptions:
    return MintOptions(
        format="csv",
        bundle=False,
        groupby=GroupbyOptions(by=list(by), op="sum", levels=levels, codes=codes),
    )


def _value(rng: random.Random) -> float:
    draw = rng.random()
    if draw < 0.04:
        return rng.choice((1.7e308, -1.7e308))
    if draw < 0.05:
        return rng.choice((1e16, -1e16, 1.0))
    if draw < 0.08:
        return -0.0
    return round(rng.lognormvariate(5.0, 3.0), rng.randint(0, 6)) * rng.choice((1, 1, 1, -1))


def _case(seed: int) -> tuple[Frame, MintOptions, CodeIndex, tuple[str, ...]]:
    rng = random.Random(seed)
    flows = STAT_VARS if rng.random() < 0.3 else STAT_VARS[::2]
    present = rng.sample(flows, rng.randint(1, len(flows)))
    zero_row = [row for row in flows if row not in present and rng.random() < 0.5]
    providers = rng.sample(("country/USA", "country/FRA", "country/GBR"), rng.randint(1, 3))
    recipients = rng.sample(
        ("country/KEN", "country/GHA", "country/UGA", "country/TZA"), rng.randint(1, 4)
    )
    years = rng.sample(("2019", "2020", "2021", "2022"), rng.randint(1, 4))
    density = rng.choice((1.0, 1.0, 0.8, 0.5))
    unit_mix = rng.random() < 0.2
    method_mix = rng.random() < 0.4
    rows = []
    for row in present:
        for provider in providers:
            for recipient in recipients:
                for year in years:
                    if rng.random() > density:
                        continue
                    unit: object = _USD
                    if unit_mix and rng.random() < 0.1:
                        unit = rng.choice((_CONVERTED, "dcid:Euro", None))
                    method: str | None = "OECD_DAC"
                    if method_mix and rng.random() < 0.3:
                        method = rng.choice(
                            ("Estimated", "Estimated", "Modelled", "Reported", None)
                        )
                    rows.append(
                        (
                            f"dcid:{row.dcid}",
                            provider,
                            recipient,
                            year,
                            _value(rng),
                            unit,
                            method,
                            CRS,
                        )
                    )
    if not rows:
        first = present[0]
        rows.append(
            (f"dcid:{first.dcid}", providers[0], recipients[0], years[0], 1.0, _USD, None, CRS)
        )
    kept = rng.choice(
        ([], ["crsPurpose"], ["crsTypeOfFinance"], ["crsPurpose", "crsTypeOfFinance"])
    )
    by = [*kept, "time_period"]
    levels = (
        {"crsPurpose": rng.randint(0, 1)} if "crsPurpose" in kept and rng.random() < 0.4 else None
    )
    codes = None
    if kept and rng.random() < 0.4:
        axis = rng.choice(kept)
        listed = (
            [f"dcid:CRSPurposeCode{c}" for c in _PURPOSE_PARENTS]
            if axis == "crsPurpose"
            else [f"dcid:CRSTypeOfFinanceCode{c}" for c in _FINANCES]
        )
        codes = {axis: rng.sample(listed, rng.randint(1, len(listed)))}
    resolved = tuple(f"dcid:{row.dcid}" for row in (*present, *zero_row))
    return (
        frame(rows),
        options(by, levels=levels, codes=codes),
        code_index(absent_zero=rng.random() < 0.4),
        resolved,
    )


@pytest.mark.parametrize("seed", range(400))
def test_the_folded_collapse_matches_the_whole_table_collapse(
    monkeypatch: pytest.MonkeyPatch, seed: int
):
    data, mint, index, resolved = _case(seed)

    whole, folded = both(
        data,
        mint=mint,
        index=index,
        resolved=resolved,
        entity_columns=_ROLES,
        slice_rows=1 + seed % 7,
    )

    assert folded == whole


def crs_random_rows(rows: int, *, seed: int = 11) -> list[tuple[object, ...]]:
    """`rows` cells drawn at random, in frame order, from the grid of every flow-10 StatVar,
    four recipients, three providers and four years, each with a distinct real value: the
    profile's `crs_random` shape, whose cells mostly lack some purpose."""
    rng = random.Random(seed)
    stat_vars = STAT_VARS[::2]
    recipients = ("country/GHA", "country/KEN", "country/TZA", "country/UGA")
    providers = ("country/FRA", "country/GBR", "country/USA")
    years = ("2019", "2020", "2021", "2022")
    grid = len(stat_vars) * len(recipients) * len(providers) * len(years)
    drawn = []
    for cell in sorted(rng.sample(range(grid), rows)):
        cell, year = divmod(cell, len(years))
        cell, recipient = divmod(cell, len(recipients))
        stat_var, provider = divmod(cell, len(providers))
        drawn.append(
            (
                f"dcid:{stat_vars[stat_var].dcid}",
                providers[provider],
                recipients[recipient],
                years[year],
                round(rng.lognormvariate(10.0, 2.5), 4) + rng.random() * 1e-3,
                _USD,
                "OECD_DAC",
                CRS,
            )
        )
    return drawn


@pytest.mark.parametrize("absent_zero", [False, True], ids=["absent-unknown", "absent-zero"])
@pytest.mark.parametrize("by", [["time_period"], ["crsTypeOfFinance", "time_period"]])
def test_a_randomly_drawn_crs_frame_folds_as_the_whole_table_does(
    monkeypatch: pytest.MonkeyPatch, absent_zero: bool, by: list[str]
):
    """Absent purposes refuse `missing_members` when absence reads unknown and sum to the
    whole-table totals when it reads zero."""
    resolved = tuple(f"dcid:{row.dcid}" for row in STAT_VARS[::2])

    whole, folded = both(
        frame(crs_random_rows(300)),
        mint=options(by),
        index=code_index(absent_zero=absent_zero),
        resolved=resolved,
        entity_columns=_ROLES,
        slice_rows=64,
    )

    assert folded == whole
    assert whole[0] == ("served" if absent_zero else "refused")
    if not absent_zero:
        assert whole[3] == "missing_members"


@pytest.mark.parametrize(
    ("cap", "code"),
    [
        pytest.param(300, "rollup_not_summable", id="at-the-ceiling"),
        pytest.param(299, "too_many_rows", id="past-it-on-the-last-slice"),
    ],
)
def test_a_frame_past_the_fold_ceiling_on_its_last_slice_refuses_the_ceiling_first(
    cap: int, code: str
):
    """The fold codes each slice as it arrives and checks nothing until the last, so a frame
    that crosses the ceiling on its last slice refuses `too_many_rows`, though every slice
    before it holds cells that miss a purpose, which refuse `missing_members` at the
    ceiling."""
    with pytest.raises(MaterialisationError) as refused:
        reshape(
            frame(crs_random_rows(300)),
            mint=options(["time_period"]),
            index=code_index(absent_zero=False),
            resolved=tuple(f"dcid:{row.dcid}" for row in STAT_VARS[::2]),
            entity_columns=_ROLES,
            slice_rows=64,
            fold_max_rows=cap,
        )

    assert refused.value.code == code
    if code == "rollup_not_summable":
        assert getattr(refused.value, "precondition", None) == "missing_members"


@pytest.mark.parametrize(
    ("cap", "code"),
    [
        pytest.param(3, "too_many_rows", id="past-the-ceiling"),
        pytest.param(4, "schema_violation", id="at-the-ceiling"),
    ],
)
def test_a_malformed_slice_before_the_crossing_slice_refuses_the_ceiling_first(cap: int, code: str):
    """A slice the grammar refuses stops the coding, and the slices are read to their
    end, so a frame past the fold ceiling refuses `too_many_rows` though its second slice holds
    `measurementMethod` in another type. Within the ceiling that slice's refusal is raised."""
    rows = [
        (
            f"dcid:SV_{purpose}_110_10",
            "country/FRA",
            "country/KEN",
            "2021",
            1.0,
            _USD,
            "OECD_DAC",
            CRS,
        )
        for purpose in ("100", "101", "102", "103")
    ]
    table = frame(rows).table
    columns = tuple(table.column_names)
    method = columns.index("measurementMethod")
    malformed = table.slice(1, 1)
    malformed = malformed.set_column(
        method,
        pa.field("measurementMethod", pa.large_string()),
        malformed.column(method).cast(pa.large_string()),
    )
    chunks = [
        render.frame_rows(columns, part)
        for part in (table.slice(0, 1), malformed, table.slice(2, 1), table.slice(3, 1))
    ]

    with pytest.raises((MaterialisationError, FrameError)) as refused:
        reshape_frame(
            chunks[0],
            options=options(["time_period"]),
            entity_columns=_ROLES,
            reads=RenderReads(
                enrichment=EnrichmentLookup(FakeMintGraphReader()),
                parties={},
                known={},
                deadline=None,
            ),
            code_index=code_index(absent_zero=True),
            resolved_stat_var_refs=tuple(row[0] for row in rows),
            provenance_refs=(CRS,),
            subject_id="spec_codes",
            frame_chunks=render.within_fold_ceiling(iter(chunks), cap=cap),
            pivot_max_output_cells=5_000_000,
        )

    refusal = refused.value
    assert (refusal.category if isinstance(refusal, FrameError) else refusal.code) == code


class _NotingSplice:
    """A splice whose checks pass, noting each slice's recipient cells."""

    cell_columns = ("financingRecipient",)

    def note(self, stat_vars: object, cells: pa.Table) -> None:
        del stat_vars, cells

    def refuse_structure(self) -> None:
        pass

    def refuse_missing(self) -> None:
        pass


@pytest.mark.parametrize(
    ("cap", "refusal"),
    [
        pytest.param(3, OverCeilingError, id="past-the-ceiling"),
        pytest.param(4, KeyError, id="at-the-ceiling"),
    ],
)
def test_a_slice_lacking_a_splice_cell_column_refuses_the_ceiling_first(
    cap: int, refusal: type[Exception]
):
    """A spliced collapse notes each slice's cells as the slice is coded, so a frame whose
    slices lack a column of the splice's cells stops the coding at its first, and a frame past
    the fold ceiling refuses `too_many_rows` before that slice's `KeyError`."""
    rows = [
        (
            f"dcid:SV_{purpose}_110_10",
            "country/FRA",
            "country/KEN",
            "2021",
            1.0,
            _USD,
            "OECD_DAC",
            CRS,
        )
        for purpose in ("100", "101", "102", "103")
    ]
    table = frame(rows).table.drop_columns(["financingRecipient"])
    columns = tuple(table.column_names)
    chunks = [render.frame_rows(columns, table.slice(at, 1)) for at in range(4)]

    with pytest.raises(refusal):
        groupby_codes.collapse_codes(
            cast(
                "Iterable[groupby_codes.FrameSlice]",
                render.within_fold_ceiling(iter(chunks), cap=cap),
            ),
            axes=("stat_var",),
            summable_axes=frozenset({"stat_var"}),
            missing_declared_as_zero=True,
            expected_population=ExpectedPopulation(
                columns=("stat_var",), members=frozenset((row[0],) for row in rows)
            ),
            decode_plan=None,
            splice=_NotingSplice(),
        )


def _one_cell(values: Sequence[tuple[str, float]]) -> Frame:
    """One provider-recipient-year cell holding each `(stat_var dcid, value)` of `values`."""
    return frame(
        [
            (f"dcid:{dcid}", "country/FRA", "country/KEN", "2021", value, _USD, "OECD_DAC", CRS)
            for dcid, value in values
        ]
    )


# Three addends whose correctly rounded sum differs from Python's compensated `sum`, and three
# whose running sum leaves the float range in frame order though their sum does not.
_ROUNDING = (5.926880003233989e17, 1.4414813738793696e17, -3.6632918424475025e-20)
_OVERFLOWING = (1e308, 1e308, -1e308)


_STAGES = [
    pytest.param(
        options(["crsPurpose", "time_period"], levels={"crsPurpose": 0}), id="stat-var-stage"
    ),
    pytest.param(options(["crsTypeOfFinance", "time_period"]), id="sector-stage"),
]


@pytest.mark.parametrize("stage", _STAGES)
@pytest.mark.parametrize("values", [_ROUNDING, _OVERFLOWING], ids=["rounding", "overflowing"])
def test_a_total_of_three_values_is_their_correctly_rounded_sum(
    stage: MintOptions, values: tuple[float, ...]
):
    """Three sectors' values in one cell, added at the `stat_var` stage rolled up to sector
    100, or at the sector stage. Their total is `math.fsum`'s, which no order of the rows
    changes, and a running sum past the float range on the way leaves it finite."""
    assert math.fsum(sorted(values)) != sum(values) or not math.isfinite(sum(values))
    members = tuple(
        (f"SV_{purpose}_110_10", value)
        for purpose, value in zip(("100", "101", "102"), values, strict=True)
    )

    whole, folded = both(
        _one_cell(members),
        mint=stage,
        index=code_index(absent_zero=True),
        resolved=tuple(f"dcid:{dcid}" for dcid, _ in members),
        entity_columns=_ROLES,
        slice_rows=1,
    )

    assert folded == whole
    assert whole[0] == "served"
    value = whole[2].index("value")
    assert [row[value] for row in whole[3]] == [math.fsum(sorted(values))]


_NORTH = "provenance/LedgerNorth"
_SOUTH = "provenance/LedgerSouth"


def test_a_total_keeps_the_reporter_its_rows_share_and_no_other():
    """`reporting_organisation` is no group key: Kenya's total, whose rows North reports
    alone, keeps North, and Tanzania's, which sums North's row and South's, names no
    reporter. The folded collapse gives the whole table's totals."""
    members = ("SV_101_110_10", "SV_102_110_10")
    rows = [
        (f"dcid:{dcid}", "country/FRA", recipient, "2021", value, _USD, "OECD_DAC", CRS, reporter)
        for dcid, recipient, value, reporter in (
            (members[0], "country/KEN", 1.0, _NORTH),
            (members[1], "country/KEN", 2.0, _NORTH),
            (members[0], "country/TZA", 3.0, _NORTH),
            (members[1], "country/TZA", 4.0, _SOUTH),
        )
    ]

    whole, folded = both(
        frame(rows, (*_COLUMNS, "reporting_organisation")),
        mint=options(["crsPurpose", "time_period"], levels={"crsPurpose": 0}),
        index=code_index(absent_zero=True),
        resolved=tuple(f"dcid:{dcid}" for dcid in members),
        entity_columns=_ROLES,
        slice_rows=1,
    )

    assert folded == whole
    assert whole[0] == "served"
    columns = whole[2]
    recipient, reporter, value = (
        columns.index(column)
        for column in ("financingRecipient", "reporting_organisation", "value")
    )
    assert sorted((row[recipient], row[reporter], row[value]) for row in whole[3]) == [
        ("country/KEN", _NORTH, 3.0),
        ("country/TZA", None, 7.0),
    ]


def _flipped(value: float) -> float:
    """`value` with the last bit of its significand flipped."""
    (bits,) = struct.unpack("<q", struct.pack("<d", value))
    return struct.unpack("<d", struct.pack("<q", bits ^ 1))[0]


def _collapsed_totals(stage: MintOptions) -> Callable[[], list[list[float]]]:
    """The totals of a groupby collapse of one cell of three values at `stage`, read whole
    (the row engine) and as frame slices (the codes kernel)."""

    def run() -> list[list[float]]:
        members = tuple(
            (f"SV_{purpose}_110_10", value)
            for purpose, value in zip(("100", "101", "102"), _ROUNDING, strict=True)
        )
        totals = []
        for path in both(
            _one_cell(members),
            mint=stage,
            index=code_index(absent_zero=True),
            resolved=tuple(f"dcid:{dcid}" for dcid, _ in members),
            entity_columns=_ROLES,
            slice_rows=1,
        ):
            assert path[0] == "served"
            value = path[2].index("value")
            totals.append([row[value] for row in path[3]])
        return totals

    return run


def _three_donors() -> Frame:
    return Frame.build(
        role_keys=["donor"],
        rows=[
            {
                "stat_var": "dcid:X",
                "donor": f"dcid:Donor{index}",
                "time_period": "2020",
                "value": value,
                "unit": _USD,
            }
            for index, value in enumerate(_ROUNDING)
        ],
    )


def _aggregated() -> list[list[float]]:
    result = run_aggregate(_three_donors(), group_by=(), aggregation="sum")
    return [[summary.value for summary in result.group_summaries]]


def _summed_side() -> list[list[float]]:
    side = sum_side(_three_donors(), side="numerator", entity={}, by=(), pinned_unit=None)
    return [list(side.cells.series()[()].values())]


def _pooled_private_value() -> list[list[float]]:
    table = pa.table(
        {
            "financingProvider": [f"dcid:Provider{index}" for index in range(3)],
            "financingProvider_party_class": ["private"] * 3,
            "time_period": ["2020"] * 3,
            "value": list(_ROUNDING),
        }
    )
    return [[pooled.private_value for pooled in pooled_parties(table, ["financingProvider"])]]


@pytest.mark.parametrize(
    "fold",
    [
        *(
            pytest.param(_collapsed_totals(stage.values[0]), id=f"collapse-{stage.id}")
            for stage in _STAGES
        ),
        pytest.param(_aggregated, id="aggregate-and-rank-reduce"),
        pytest.param(_summed_side, id="share-and-quotient-side"),
        pytest.param(_pooled_private_value, id="pooled-private-value"),
    ],
)
def test_every_fold_totals_three_values_by_summed_total(
    monkeypatch: pytest.MonkeyPatch, fold: Callable[[], list[list[float]]]
):
    """With `summed_total` moved off `math.fsum` by one bit for three or more values, in every
    module that holds it, each fold serves the moved total: the row engine, the codes kernel,
    and the analysis verbs' sums. So none totals a group of three by a rule of its own."""
    rule = sums.summed_total

    def moved(values: Sequence[float]) -> float:
        total = rule(values)
        return _flipped(total) if len(values) >= 3 else total

    holders = [
        module for module in list(sys.modules.values()) if vars(module).get("summed_total") is rule
    ]
    for module in holders:
        monkeypatch.setattr(module, "summed_total", moved)
    assert {
        reshape_module,
        groupby_codes,
        sums,
        aggregate,
        two_sided,
        engine_common,
    } <= set(holders)

    totals = fold()

    assert totals
    assert all(path == [_flipped(math.fsum(_ROUNDING))] for path in totals)


@pytest.mark.parametrize(
    ("columns", "values", "reads_value"),
    [
        pytest.param(("time_period", "value"), [9.0, 1.0], False, id="group-key-before-value"),
        pytest.param(("value", "time_period"), [1.0, 9.0], True, id="value-before-group-key"),
    ],
)
def test_value_orders_output_rows_only_where_the_group_key_leaves_a_tie(
    monkeypatch: pytest.MonkeyPatch,
    columns: tuple[str, ...],
    values: list[float],
    reads_value: bool,
):
    """Two groups, the first in the later year and holding the smaller value. Sorted on the
    group key first, the years order them and `value` is never turned into a sort key; with
    `value` first, it orders them."""
    codes = groupby_codes.Codes(
        columns={
            "time_period": groupby_codes.Column(
                codes=pa.array([0, 1], pa.int32()), cells=pa.array(["2021", "2020"])
            )
        },
        frame_columns=("time_period", "value"),
        decoded_columns=(),
        stat_vars=(),
        readings={},
        grain_columns=("time_period",),
        facet_columns=(),
        attribute_columns=(),
        facet_order={},
        methods=(None,),
        rows=cast(groupby_codes.Rows, None),
    )
    rows = groupby_codes.Rows(
        origin=pa.array([0, 1], pa.int32()),
        stat_var=pa.array([0, 0], pa.int32()),
        value=pa.array([1.0, 9.0]),
        grain=(pa.array([1, 0], pa.int32()),),
        facets=(),
        attributes=(),
    )
    texts: list[pa.Array] = []
    value_texts = groupby_codes.value_texts

    def spy(array: pa.Array) -> pa.Array:
        texts.append(array)
        return value_texts(array)

    monkeypatch.setattr(groupby_codes, "value_texts", spy)

    table = groupby_codes.output_table(codes, rows, columns=columns)

    assert table.column("value").to_pylist() == values
    assert bool(texts) is reads_value
