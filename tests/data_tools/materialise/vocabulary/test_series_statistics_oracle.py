"""Differential tests: `compute_series_statistics_table` and the sink's figures fold against
string-keyed oracles over the same frames.

The oracle sorts on the frame's own string and float columns, joins four group-bys on
sentinel-filled string keys, and folds figures row by row. Seeded frames cover several
series per variable, gaps, null facet and role cells, single-period series, mixed grains,
tied values and periods, signed zeros, NaN and overflowing changes, over whole and chunked
tables. Each case asserts equal statistics tables, an equal Parquet file digest and equal
figures, dictionary order included.
"""

from __future__ import annotations

import hashlib
import io
import json
import random
from collections.abc import Sequence
from typing import cast

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
from dfo_frame_grammar import Frame, parse_time_period, unit_cell_to_json, unit_cells, unit_codes

from dfo_data_tools.indexes.source_facts.held_back import source_of
from dfo_data_tools.indexes.source_facts.member_folds import is_projection
from dfo_data_tools.materialise.frames.frame_build import build_frame
from dfo_data_tools.materialise.frames.statistics import (
    _FIXED_COLUMNS,
    _NULL_SENTINEL,
    SERIES_STATISTICS_SCHEMA,
    SeriesStatisticsSink,
    _compute_change,
    _FiguresFold,
    _normalise_zero,
    _series_identity,
    compute_series_statistics_table,
)
from dfo_data_tools.materialise.vocabulary.continued_series import (
    ContinuedSeries,
    continuation_leads,
)
from dfo_data_tools.platform.vocabulary.columns import PROVENANCE_COLUMN

_ROLES = ("financingProvider", "recipient")
_STAT_VARS = ("dcid:SV_A", "dcid:SV_B", "dcid:SV_C")
_REFS = ("dcid:country/KEN", "dcid:country/TGO", "dcid:country/GHA", "dcid:country/R1013")
_PERIODS = ("2015", "2016", "2017", "2019", "2016-03", "2016-01", "2020-02-29")
_VALUES = (1.0, 2.0, -0.0, 0.0, 3.5, 0.1, 0.30000000000000004, -7.25, 1e300)
_UNITS = (
    None,
    "USDollar",
    {"currency": "USD", "prices": "current"},
    {"numerator": "USDollar", "denominator": {"stat_var": "dcid:Count_Person"}},
)
_METHODS = (None, "Reported", "Projected")
_PROVENANCES = (None, "OECD_DAC", "dcid:dc/base/IMF", _NULL_SENTINEL)
_CONTINUING = (ContinuedSeries(method="Projected", continues="Reported", provenance=None),)


def _oracle_key(array: pa.Array | pa.ChunkedArray) -> pa.Array | pa.ChunkedArray:
    if array.type != pa.string():
        array = pc.cast(array, pa.string())
    return cast(
        "pa.Array | pa.ChunkedArray",
        pc.fill_null(array, pa.scalar(_NULL_SENTINEL, type=pa.string())),
    )


def _oracle_table(frame: Frame) -> pa.Table:
    """The string-keyed `compute_series_statistics_table` this module checks against."""
    columns = frame.columns
    table = frame.table
    row_count = table.num_rows
    if row_count == 0:
        return SERIES_STATISTICS_SCHEMA.empty_table()
    role_columns = tuple(c for c in columns if c not in _FIXED_COLUMNS)
    table = table.append_column("__orig_idx", pa.array(range(row_count), type=pa.int64()))
    unit_column = table.column("unit")
    codes = unit_codes(unit_column)
    units = unit_cells(unit_column, codes)
    table = table.append_column("__unit_code", codes.codes)
    key_sources = (
        ("stat_var", table.column("stat_var")),
        *((role, table.column(role)) for role in role_columns),
        ("__unit_code", codes.codes),
        ("measurementMethod", table.column("measurementMethod")),
        (PROVENANCE_COLUMN, table.column(PROVENANCE_COLUMN)),
    )
    grain: list[str] = []
    for name, array in key_sources:
        table = table.append_column(f"__key_{name}", _oracle_key(array))
        grain.append(f"__key_{name}")

    first_appearance = table.group_by(grain, use_threads=False).aggregate((("__orig_idx", "min"),))
    by_period = table.sort_by([("time_period", "ascending"), ("__orig_idx", "ascending")])
    first_latest = (
        by_period.group_by(grain, use_threads=False)
        .aggregate(
            (
                ("value", "first"),
                ("time_period", "first"),
                ("value", "last"),
                ("time_period", "last"),
                ("value", "count"),
            )
        )
        .rename_columns(
            {
                "value_first": "first_value",
                "time_period_first": "first_period",
                "value_last": "latest_value",
                "time_period_last": "latest_period",
                "value_count": "observations",
                **{c: c for c in grain},
            }
        )
    )

    def _extreme(order: str, prefix: str) -> pa.Table:
        ordered = table.sort_by(
            [("value", order), ("time_period", "ascending"), ("__orig_idx", "ascending")]
        )
        return (
            ordered.group_by(grain, use_threads=False)
            .aggregate((("value", "first"), ("time_period", "first")))
            .rename_columns(
                {
                    "value_first": f"{prefix}_value",
                    "time_period_first": f"{prefix}_period",
                    **{c: c for c in grain},
                }
            )
        )

    joined = first_latest.join(_extreme("ascending", "minimum"), keys=grain, join_type="inner")
    joined = joined.join(_extreme("descending", "maximum"), keys=grain, join_type="inner")
    joined = joined.join(first_appearance, keys=grain, join_type="inner")
    assert joined.num_rows == first_latest.num_rows
    joined = joined.take(pc.sort_indices(joined, sort_keys=[("__orig_idx_min", "ascending")]))
    representative = table.take(joined.column("__orig_idx_min"))

    rep_roles = {role: representative.column(role).to_pylist() for role in role_columns}
    rep_unit = representative.column("__unit_code").to_pylist()
    rep_method = representative.column("measurementMethod").to_pylist()
    rep_provenance = representative.column(PROVENANCE_COLUMN).to_pylist()
    entities: list[list[dict[str, object]]] = []
    facets: list[str] = []
    for i in range(joined.num_rows):
        entities.append([{"role": role, "ref": rep_roles[role][i]} for role in role_columns])
        facet: dict[str, object] = {}
        if (unit := unit_cell_to_json(units[rep_unit[i]])) is not None:
            facet["unit"] = unit
        if rep_method[i] is not None:
            facet["measurementMethod"] = rep_method[i]
        if rep_provenance[i] is not None:
            facet["provenance"] = rep_provenance[i]
        facets.append(json.dumps(facet, sort_keys=True, separators=(",", ":")))

    def _values(column: str) -> list[float]:
        return [_normalise_zero(v) for v in joined.column(column).to_pylist()]

    first_values, latest_values = _values("first_value"), _values("latest_value")
    observations = joined.column("observations").to_pylist()
    changes = [
        (None, None)
        if observations[i] == 1
        else _compute_change(first_value=first_values[i], latest_value=latest_values[i])
        for i in range(joined.num_rows)
    ]
    return pa.Table.from_arrays(
        [
            pa.array(representative.column("stat_var").to_pylist(), type=pa.string()),
            pa.array(entities, type=SERIES_STATISTICS_SCHEMA.field("entities").type),
            pa.array(facets, type=pa.string()),
            pa.array(observations, type=pa.int64()),
            pa.array(first_values, type=pa.float64()),
            pa.array(latest_values, type=pa.float64()),
            pa.array(_values("minimum_value"), type=pa.float64()),
            pa.array(_values("maximum_value"), type=pa.float64()),
            *(
                pa.array(joined.column(c).to_pylist(), type=pa.string())
                for c in ("first_period", "latest_period", "minimum_period", "maximum_period")
            ),
            pa.array([absolute for absolute, _ in changes], type=pa.float64()),
            pa.array([percent for _, percent in changes], type=pa.float64()),
        ],
        schema=SERIES_STATISTICS_SCHEMA,
    )


class _OracleFold(_FiguresFold):
    """The row-by-row figures fold this module checks against."""

    def add(self, table: pa.Table) -> None:
        stat_vars = table.column("stat_var").to_pylist()
        facets = [json.loads(text) for text in table.column("facet").to_pylist()]
        entities = table.column("entities").to_pylist()
        observations = table.column("observations").to_pylist()
        first_periods = [parse_time_period(p) for p in table.column("first_period").to_pylist()]
        latest_periods = [parse_time_period(p) for p in table.column("latest_period").to_pylist()]
        series_ends = {i: latest.end for i, latest in enumerate(latest_periods)}
        if self.continuing:
            leads = continuation_leads(
                self.continuing,
                identities=[
                    _series_identity(stat_vars[i], entities[i], facet)
                    for i, facet in enumerate(facets)
                ],
                methods=[facet.get("measurementMethod") for facet in facets],
                provenances=[facet.get("provenance") for facet in facets],
            )
            for i, lead in enumerate(leads):
                if lead is not None:
                    series_ends[lead] = max(series_ends[lead], series_ends.pop(i))
        for i, (stat_var, facet, refs, values) in enumerate(
            zip(stat_vars, facets, entities, observations, strict=True)
        ):
            first, latest = first_periods[i], latest_periods[i]
            self.grains.update((first.grain, latest.grain))
            if self.start is None or first.start < self.start:
                self.start = first.start
            for entity in refs:
                held = self.entities.setdefault(entity["role"], {})
                held.setdefault(entity["ref"], set()).add(stat_var)
            provenance, method = facet.get("provenance"), facet.get("measurementMethod")
            self.values_by_facet[(method, provenance)] += values
            pair = (provenance, stat_var)
            source = (
                None
                if provenance is None
                else source_of(provenance, stat_var, component_of=self.component_of)
            )
            if is_projection(source, method):
                if (start := self.projected_starts.get(pair)) is None or first.start < start:
                    self.projected_starts[pair] = first.start
            elif (actual := self.actual_ends.get(pair)) is None or latest.end > actual:
                self.actual_ends[pair] = latest.end
            if (end := series_ends.get(i)) is None:
                continue
            if self.end is None or end > self.end:
                self.end, self.reaching_end = end, 0
            if end == self.end:
                self.reaching_end += 1
            if (held_end := self.source_ends.get(pair)) is None or end > held_end:
                self.source_ends[pair] = end
            unit = facet.get("unit")
            unit_key = json.dumps(unit, sort_keys=True, separators=(",", ":"))
            self.units.setdefault(unit_key, unit)
            self.source_units[(provenance, unit_key)] += 1
        self.series += len(series_ends)


def _random_frame(
    seed: int,
    *,
    roles: Sequence[str],
    rows: int,
    refs: Sequence[str] = _REFS,
    null_refs: bool = False,
) -> Frame:
    """A seeded frame drawing every cell from small pools, so series hold several rows,
    values tie, and facet cells are often null.

    `Frame.build` refuses two rows sharing a grain, so repeated grains are dropped before
    the build, then a tenth of the rows are repeated with fresh values, ties on series and
    period. Sentinel-text role refs, null ones too when `null_refs`, NaN and overflowing
    values, which the build also refuses, are set on a few rows after it. A statistics
    table with a null ref cannot be written, since `entities` refs are not nullable.
    """
    rng = random.Random(seed)
    drawn: dict[str, dict[str, object]] = {}
    for _ in range(rows):
        row = {
            "stat_var": rng.choice(_STAT_VARS),
            **{role: rng.choice(refs) for role in roles},
            "time_period": rng.choice(_PERIODS),
            "unit": rng.choice(_UNITS),
            "measurementMethod": rng.choice(_METHODS),
            "provenance": rng.choice(_PROVENANCES),
        }
        drawn.setdefault(json.dumps(row, sort_keys=True), {**row, "value": rng.choice(_VALUES)})
    frame = build_frame(role_keys=roles, rows=list(drawn.values()))
    table = frame.table
    repeated = sorted(rng.sample(range(table.num_rows), k=table.num_rows // 10))
    table = pa.concat_tables([table, table.take(repeated)])

    values = table.column("value").to_pylist()
    for i in range(frame.num_rows, table.num_rows):
        values[i] = rng.choice(_VALUES)
    for i in rng.sample(range(table.num_rows), k=table.num_rows // 20):
        values[i] = rng.choice((float("nan"), 1.7e308, -1.7e308))
    table = table.set_column(
        table.schema.get_field_index("value"), "value", pa.array(values, pa.float64())
    )
    for role in roles:
        refs = table.column(role).to_pylist()
        for i in rng.sample(range(table.num_rows), k=table.num_rows // 25):
            refs[i] = rng.choice((None, _NULL_SENTINEL)) if null_refs else _NULL_SENTINEL
        table = table.set_column(
            table.schema.get_field_index(role), role, pa.array(refs, pa.string())
        )
    return Frame(columns=frame.columns, table=table)


def _chunked(frame: Frame, size: int) -> Frame:
    return Frame(
        columns=frame.columns,
        table=pa.Table.from_batches(frame.table.to_batches(max_chunksize=size)),
    )


def _digest(tables: Sequence[pa.Table]) -> str:
    sink = io.BytesIO()
    with pq.ParquetWriter(sink, SERIES_STATISTICS_SCHEMA) as writer:
        for table in tables:
            if table.num_rows:
                writer.write_table(table)
    return hashlib.sha256(sink.getvalue()).hexdigest()


def _assert_matches_oracle(
    frames: Sequence[Frame], *, continuing: Sequence[ContinuedSeries] = (), write: bool = True
) -> None:
    expected = [_oracle_table(frame) for frame in frames]
    actual = [compute_series_statistics_table(frame) for frame in frames]
    for want, got in zip(expected, actual, strict=True):
        assert got.schema.equals(SERIES_STATISTICS_SCHEMA, check_metadata=True)
        # `Table.equals` reads NaN as unequal to itself, so cells compare by `repr`.
        assert repr(got.to_pylist()) == repr(want.to_pylist())
    if not write:
        return

    sink = SeriesStatisticsSink(continuing=continuing)
    oracle = _OracleFold(continuing=continuing)
    for got, want in zip(actual, expected, strict=True):
        sink.write(got)
        oracle.add(want)
    written = sink.finish()
    assert hashlib.sha256(written.data).hexdigest() == _digest(expected)
    assert written.figures == oracle.figures()
    assert repr(written.figures) == repr(oracle.figures())


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("roles", [(), ("recipient",), _ROLES], ids=["0roles", "1role", "2roles"])
def test_seeded_frames_match_the_oracle(seed, roles):
    frame = _random_frame(seed, roles=roles, rows=400)

    _assert_matches_oracle([frame])
    _assert_matches_oracle([_chunked(frame, 37), _random_frame(seed + 100, roles=roles, rows=90)])


@pytest.mark.parametrize("seed", range(6))
def test_seeded_frames_with_continuations_match_the_oracle(seed):
    frames = [
        _random_frame(seed, roles=_ROLES, rows=300),
        _random_frame(seed + 50, roles=_ROLES, rows=60),
    ]

    _assert_matches_oracle(frames, continuing=_CONTINUING)


@pytest.mark.parametrize("seed", range(3))
def test_many_entities_fold_in_first_appearance_order_like_the_oracle(seed):
    # Arrow's `group_by` reorders its keys once a table holds more than about a hundred,
    # so a frame with several hundred (role, ref, variable) triples and fold groups
    # catches a fold that reads groups in `group_by` order.
    refs = tuple(f"dcid:country/R{i}" for i in range(80))
    frame = _random_frame(seed, roles=_ROLES, rows=1500, refs=refs)

    _assert_matches_oracle([frame, _chunked(frame, 211)])


@pytest.mark.parametrize("seed", range(4))
def test_null_role_refs_key_as_the_sentinel_text_like_the_oracle(seed):
    frame = _random_frame(seed, roles=_ROLES, rows=400, null_refs=True)

    _assert_matches_oracle([frame, _chunked(frame, 37)], write=False)


def test_single_period_series_and_cross_grain_ties_match_the_oracle():
    frame = build_frame(
        role_keys=("recipient",),
        rows=[
            {"stat_var": "dcid:SV_A", "recipient": ref, "time_period": period, "value": value}
            for ref, period, value in (
                ("dcid:country/KEN", "2016", 5.0),
                ("dcid:country/TGO", "2016-01", 5.0),
                ("dcid:country/TGO", "2016", 5.0),
                ("dcid:country/TGO", "2015", 0.0),
                ("dcid:country/GHA", "2020", 1.0),
            )
        ],
    )
    # Rows repeating a grain, which `Frame.build` refuses: a signed-zero tie on TGO's
    # 2016 and an equal value on GHA's 2020.
    repeated = frame.table.take([2, 4])
    repeated = repeated.set_column(
        repeated.schema.get_field_index("value"), "value", pa.array([-0.0, 1.0])
    )
    tied = Frame(columns=frame.columns, table=pa.concat_tables([frame.table, repeated]))

    _assert_matches_oracle([frame, tied])


def test_zero_row_frame_matches_the_oracle():
    frame = build_frame(role_keys=("recipient",), rows=[])

    _assert_matches_oracle([frame])
