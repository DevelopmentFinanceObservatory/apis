"""Refusal order of the collapse folded over integer codes: every pair of refusal classes in one
frame, in one group and in two, at the `stat_var` stage and the sector stage after it, refuses
as the whole-table row engine does, and so do the estimated-method rows.

The base frame passes: five sectors rolled up to one parent (`levels`) beside one sector of
its own, five instruments, two providers, two recipients and two years. A fault breaks one
check in one group: group A (France to Kenya, 2021) or group B (the United States to Ghana,
2022). Each fault touches rows no other fault touches, so any two compose. Every case runs
with a level roll-up, with `groupby.codes` keeping the faulted sector or another one, and with
no roll-up. A spliced composite's own checks have cases of their own over the headline frame.

Each case fails when the kernel check its first refusal comes from is disabled
(`test_a_case_fails_when_its_check_is_disabled`), so no case passes by accident of a later
check."""

from __future__ import annotations

import dataclasses
import itertools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import pyarrow as pa
import pyarrow.compute as pc
import pytest
from dfo_frame_grammar import Frame, widen_frame_table

from dfo_apis.datasets.frames.groupby import SpliceCheck
from dfo_apis.datasets.models.options import GroupbyOptions, MintOptions
from dfo_apis.datasets.render import reshape as render
from dfo_data_tools.indexes.code_index.model.declarations import CRS, DATASETS
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import (
    CodeRow,
    CodeSystemDeclaration,
    IndexStamp,
    StatVarRow,
)
from dfo_data_tools.materialise.output import groupby_codes
from tests.apis.datasets import _composite_coverage_doubles as coverage_fixtures
from tests.apis.datasets.frames.test_groupby_codes_differential import Outcome, both
from tests.apis.datasets.render.test_family_sum_matches_summable import (
    _SECTOR_INDEX_ROWS,
    _SECTOR_MEMBERS,
    _STRAY,
    _index_with,
)

_ROLES = ("financingProvider", "financingRecipient")
_PARENT = "200"
_CHILDREN = ("201", "202", "203", "204", "205")
_OTHER = "209"
_PURPOSES = (_PARENT, *_CHILDREN, _OTHER)
_FINANCES = ("110", "421", "520", "610", "710")
_GROUPS = {
    "A": ("country/FRA", "country/KEN", "2021"),
    "B": ("country/USA", "country/GHA", "2022"),
}
_USD = "dcid:USDollar"
_EURO = "dcid:Euro"
_BIG = 1.7e308
_LARGE = 1e308


def _purpose(code: str) -> str:
    return f"dcid:CRSPurposeCode{code}"


def _finance(code: str) -> str:
    return f"dcid:CRSTypeOfFinanceCode{code}"


def _stat_var(dcid: str, constraints: Mapping[str, str]) -> StatVarRow:
    return StatVarRow(
        dcid=dcid,
        population_type="Amount",
        measured_property="amount",
        stat_type=None,
        measurement_qualifier=None,
        measurement_denominator=None,
        observation_properties=_ROLES,
        constraint_properties=dict(constraints),
    )


def _sv(purpose: str, finance: str) -> str:
    return f"SV_{purpose}_{finance}"


_STAT_VARS = tuple(
    _stat_var(_sv(p, f), {"crsPurpose": _purpose(p), "crsTypeOfFinance": _finance(f)})
    for p in _PURPOSES
    for f in _FINANCES
)
_TWIN = _stat_var("SV_twin", _STAT_VARS[0].constraint_properties)
_GAP = _stat_var("SV_gap", {"crsPurpose": _purpose("999"), "crsTypeOfFinance": _finance("110")})
_BARE = _stat_var("SV_bare", {})


def _index(*, extra: Sequence[StatVarRow], bare: bool, absent_zero: bool) -> CodeIndex:
    """The corpus index. With `bare` an undeclared code reads as the empty cell a row with no
    `stat_var` decodes to, so that row's group is one the population describes. With
    `absent_zero` the CRS dataset reads an absent member as zero."""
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
                summable=True,
                absent_reading="" if bare else "zero",
                plain_name=name,
            )
            for system, name in (("crsPurpose", "sector"), ("crsTypeOfFinance", "type"))
        ),
        datasets=tuple(
            dataclasses.replace(dataset, absent_observation="zero" if absent_zero else "unknown")
            for dataset in DATASETS
            if dataset.id == CRS
        ),
        codes=(
            *(
                CodeRow(
                    dcid=_purpose(code),
                    code_system="crsPurpose",
                    code=code,
                    label=f"Purpose {code}",
                    synonyms=(),
                    parent=_purpose(_PARENT) if code in _CHILDREN else None,
                )
                for code in _PURPOSES
            ),
            *(
                CodeRow(
                    dcid=_finance(code),
                    code_system="crsTypeOfFinance",
                    code=code,
                    label=f"Finance {code}",
                    synonyms=(),
                    parent=None,
                )
                for code in _FINANCES
            ),
        ),
        statvars=(*_STAT_VARS, *extra),
    )


type Cell = tuple[str, str, str, str]
"""A row's StatVar dcid, provider, recipient and year."""


@dataclass
class _Case:
    """A frame under construction: its rows by cell, rows to repeat and rows with no
    `stat_var`, and the index, members and provenances it is read with."""

    rows: dict[Cell, dict[str, object]]
    repeated: list[Cell] = field(default_factory=list)
    no_stat_var: list[dict[str, object]] = field(default_factory=list)
    extra: list[StatVarRow] = field(default_factory=list)
    resolved: list[str] = field(default_factory=list)
    provenance_refs: tuple[str, ...] = (CRS,)
    bare: bool = False
    absent_zero: bool = False
    values: dict[Cell, float] = field(default_factory=dict)
    """Values the grammar refuses to build a frame of, such as `inf`, set on its table."""

    def cell(self, stat_var: str, group: str) -> dict[str, object]:
        return self.rows[(stat_var, *_GROUPS[group])]


def _base() -> _Case:
    rows: dict[Cell, dict[str, object]] = {}
    for position, row in enumerate(_STAT_VARS):
        for provider in ("country/FRA", "country/USA"):
            for recipient in ("country/GHA", "country/KEN"):
                for year in ("2021", "2022"):
                    rows[(row.dcid, provider, recipient, year)] = {
                        "stat_var": f"dcid:{row.dcid}",
                        "financingProvider": provider,
                        "financingRecipient": recipient,
                        "time_period": year,
                        "value": 1.25 * position + len(rows) / 7,
                        "unit": _USD,
                        "measurementMethod": "OECD_DAC",
                        "provenance": CRS,
                    }
    return _Case(rows=rows, resolved=[f"dcid:{row.dcid}" for row in _STAT_VARS])


def _repeat_grain(case: _Case, group: str) -> None:
    case.repeated.append((_sv(_PARENT, "110"), *_GROUPS[group]))


def _mix_unit_in_stat_var_stage(case: _Case, group: str) -> None:
    case.cell(_sv("201", "110"), group)["unit"] = _EURO


def _mix_unit_in_sector_stage(case: _Case, group: str) -> None:
    for purpose in _PURPOSES:
        case.cell(_sv(purpose, "421"), group)["unit"] = _EURO


def _drop_member_in_stat_var_stage(case: _Case, group: str) -> None:
    del case.rows[(_sv("202", "110"), *_GROUPS[group])]


def _drop_member_in_sector_stage(case: _Case, group: str) -> None:
    for purpose in _PURPOSES:
        del case.rows[(_sv(purpose, "520"), *_GROUPS[group])]


def _overflow_in_stat_var_stage(case: _Case, group: str) -> None:
    for purpose in ("203", "204"):
        case.cell(_sv(purpose, "110"), group)["value"] = _BIG


def _overflow_in_sector_stage(case: _Case, group: str) -> None:
    for finance in ("610", "710"):
        case.cell(_sv(_PARENT, finance), group)["value"] = _LARGE


def _add_undescribed_row(case: _Case, group: str) -> None:
    """A row with no `stat_var`, whose group no member describes, under a source that reads an
    absent member as zero, so no null or absent member check reaches it."""
    case.absent_zero = True
    _add_no_stat_var_row(case, group)


def _add_no_stat_var_row(case: _Case, group: str) -> None:
    provider, recipient, year = _GROUPS[group]
    case.no_stat_var.append(
        {
            "financingProvider": provider,
            "financingRecipient": recipient,
            "time_period": year,
            "value": 3.5,
            "unit": _USD,
            "measurementMethod": "OECD_DAC",
            "provenance": CRS,
        }
    )


def _add_null_member(case: _Case, group: str) -> None:
    """A row with no `stat_var` in the group of `SV_bare`, which decodes to the empty cells
    that row reads, so the population describes the group and `SV_bare`'s own row leaves no
    member absent: only the null member check reaches it."""
    case.bare = True
    case.extra.append(_BARE)
    case.resolved.append("dcid:SV_bare")
    provider, recipient, year = _GROUPS[group]
    case.rows[("SV_bare", provider, recipient, year)] = {
        "stat_var": "dcid:SV_bare",
        "financingProvider": provider,
        "financingRecipient": recipient,
        "time_period": year,
        "value": 2.5,
        "unit": _USD,
        "measurementMethod": "OECD_DAC",
        "provenance": CRS,
    }
    _add_no_stat_var_row(case, group)


def _disagree_on_provenance(case: _Case, group: str) -> None:
    del group
    case.provenance_refs = (CRS, "provenance/OECDDAC1")


def _leave_a_decode_gap(case: _Case, group: str) -> None:
    del group
    case.extra.append(_GAP)
    case.resolved.append("dcid:SV_gap")


def _collide_stat_vars(case: _Case, group: str) -> None:
    case.extra.append(_TWIN)
    case.resolved.append("dcid:SV_twin")
    twin = dict(case.cell(_sv(_PARENT, "110"), group))
    twin["stat_var"] = "dcid:SV_twin"
    case.rows[("SV_twin", *_GROUPS[group])] = twin


@dataclass(frozen=True)
class _Fault:
    name: str
    apply: Callable[[_Case, str], None]
    grouped: bool = True


_FAULTS = (
    _Fault("provenance", _disagree_on_provenance, grouped=False),
    _Fault("index-gap", _leave_a_decode_gap, grouped=False),
    _Fault("collision", _collide_stat_vars),
    _Fault("unique-grain", _repeat_grain),
    _Fault("facet-stat-var", _mix_unit_in_stat_var_stage),
    _Fault("facet-sector", _mix_unit_in_sector_stage),
    _Fault("population-key", _add_undescribed_row),
    _Fault("null-member", _add_null_member),
    _Fault("missing-stat-var", _drop_member_in_stat_var_stage),
    _Fault("missing-sector", _drop_member_in_sector_stage),
    _Fault("finite-stat-var", _overflow_in_stat_var_stage),
    _Fault("finite-sector", _overflow_in_sector_stage),
)
# A row with no `stat_var` either decodes to a described key or not, so these two exclude each other.
_APART = frozenset({frozenset({"population-key", "null-member"})})

_VARIANTS: Mapping[str, MintOptions] = {
    "levels": MintOptions(
        groupby=GroupbyOptions(by=["crsPurpose", "time_period"], op="sum", levels={"crsPurpose": 0})
    ),
    "levels-codes": MintOptions(
        groupby=GroupbyOptions(
            by=["crsPurpose", "time_period"],
            op="sum",
            levels={"crsPurpose": 0},
            codes={"crsPurpose": [_purpose(_PARENT)]},
        )
    ),
    "levels-codes-elsewhere": MintOptions(
        groupby=GroupbyOptions(
            by=["crsPurpose", "time_period"],
            op="sum",
            levels={"crsPurpose": 0},
            codes={"crsPurpose": [_purpose(_OTHER)]},
        )
    ),
    "plain": MintOptions(groupby=GroupbyOptions(by=["crsPurpose", "time_period"], op="sum")),
    "plain-codes": MintOptions(
        groupby=GroupbyOptions(
            by=["crsPurpose", "time_period"],
            op="sum",
            codes={"crsPurpose": [_purpose("201"), _purpose("202")]},
        )
    ),
}


def _table(case: _Case) -> pa.Table:
    """The case's canonical frame table: its frame in grammar order, each repeated row again
    after itself, and the rows with no `stat_var` first."""
    frame = Frame.build(
        role_keys=_ROLES,
        rows=[{k: v for k, v in row.items() if v is not None} for row in case.rows.values()],
    )
    table = widen_frame_table(frame.table, recipe=True)
    pieces: list[pa.Table] = []
    for row in case.no_stat_var:
        one = Frame.build(role_keys=_ROLES, rows=[{"stat_var": "dcid:placeholder", **row}])
        one_table = widen_frame_table(one.table, recipe=True)
        pieces.append(one_table.set_column(0, one_table.schema.field(0), pa.nulls(1, pa.string())))
    repeated = {f"dcid:{sv}|{p}|{r}|{y}" for sv, p, r, y in case.repeated}
    keys = [
        f"{sv}|{p}|{r}|{y}"
        for sv, p, r, y in zip(
            table.column("stat_var").to_pylist(),
            table.column("financingProvider").to_pylist(),
            table.column("financingRecipient").to_pylist(),
            table.column("time_period").to_pylist(),
            strict=True,
        )
    ]
    if case.values:
        overrides = {
            f"dcid:{sv}|{p}|{r}|{y}": value for (sv, p, r, y), value in case.values.items()
        }
        value = table.schema.get_field_index("value")
        table = table.set_column(
            value,
            table.schema.field(value),
            pa.array(
                [
                    overrides.get(key, cell)
                    for key, cell in zip(keys, table.column(value).to_pylist(), strict=True)
                ],
                pa.float64(),
            ),
        )
    for position, key in enumerate(keys):
        pieces.append(table.slice(position, 1))
        if key in repeated:
            pieces.append(table.slice(position, 1))
    return pa.concat_tables(pieces)


def _run(
    monkeypatch: pytest.MonkeyPatch,
    case: _Case,
    variant: str,
    *,
    mutate: Callable[[], None] | None = None,
) -> tuple[Outcome, Outcome]:
    return both(
        _table(case),
        mint=_VARIANTS[variant],
        index=_index(extra=case.extra, bare=case.bare, absent_zero=case.absent_zero),
        resolved=case.resolved,
        entity_columns=_ROLES,
        provenance_refs=case.provenance_refs,
        slice_rows=37,
        mutate=mutate,
    )


def _case(*placed: tuple[_Fault, str]) -> _Case:
    case = _base()
    for fault, group in placed:
        fault.apply(case, group)
    return case


def _pairs() -> list[tuple[tuple[_Fault, str], ...]]:
    pairs: list[tuple[tuple[_Fault, str], ...]] = []
    for first, second in itertools.combinations(_FAULTS, 2):
        if frozenset({first.name, second.name}) in _APART:
            continue
        pairs.append(((first, "A"), (second, "A")))
        if first.grouped and second.grouped:
            pairs.append(((first, "A"), (second, "B")))
            pairs.append(((first, "B"), (second, "A")))
    return pairs


def _id(placed: tuple[tuple[_Fault, str], ...]) -> str:
    return "+".join(f"{fault.name}@{group}" for fault, group in placed)


_SINGLES = [((fault, "A"),) for fault in _FAULTS] + [
    ((fault, "B"),) for fault in _FAULTS if fault.grouped
]


@pytest.mark.parametrize("variant", list(_VARIANTS))
@pytest.mark.parametrize("placed", _SINGLES + _pairs(), ids=_id)
def test_a_frame_with_faults_refuses_as_the_whole_table_does(
    monkeypatch: pytest.MonkeyPatch, placed: tuple[tuple[_Fault, str], ...], variant: str
):
    whole, folded = _run(monkeypatch, _case(*placed), variant)

    assert folded == whole


def test_the_base_frame_and_every_fault_alone_take_the_expected_paths(
    monkeypatch: pytest.MonkeyPatch,
):
    """Each fault alone, rolled up, refuses with its own precondition, at its own axis, so the
    pairs above compose the classes they name."""
    expected = {
        "provenance": ("stat_var", "provenance_disagreement"),
        "index-gap": ("stat_var", "index_gap"),
        "collision": ("stat_var", "stat_var_ambiguous"),
        "unique-grain": ("stat_var", "unique_input_grain"),
        "facet-stat-var": ("stat_var", "facet_homogeneity"),
        "facet-sector": ("stat_var_crsTypeOfFinance", "facet_homogeneity"),
        "population-key": (None, None),
        "null-member": ("stat_var", "missing_members"),
        "missing-stat-var": ("stat_var", "missing_members"),
        "missing-sector": ("stat_var_crsTypeOfFinance", "missing_members"),
        "finite-stat-var": ("stat_var", "finite_total"),
        "finite-sector": ("stat_var_crsTypeOfFinance", "finite_total"),
    }
    whole, _ = _run(monkeypatch, _base(), "levels")
    assert whole[0] == "served"
    for fault in _FAULTS:
        whole, _ = _run(monkeypatch, _case((fault, "A")), "levels")
        axis, precondition = expected[fault.name]
        if fault.name == "provenance":
            axis = "provenance"
        assert whole[0] == "refused", fault.name
        assert (whole[2], whole[3]) == (axis, precondition), fault.name
        if fault.name == "population-key":
            assert whole[1] == "ValueError"


_METHOD_ROWS: Mapping[str, Mapping[str, str]] = {
    # SV_<sector>_110 in group A: one estimated method beside the series' method passes.
    "one-estimated": {"201": "Estimated"},
    "two-estimated": {"201": "Estimated", "202": "Modelled", _PARENT: "Estimated"},
    "three-methods": {"201": "Estimated", "202": "Reported"},
    "estimated-then-other-estimated": {"201": "Estimated"},
    "estimated-then-series": {"201": "Estimated"},
}
"""Method changes of rows in group A, by case. The last two also give the parent sector's
instrument 421 rows a method of their own, which the sector stage meets beside the estimated
total of instrument 110: another estimated method refuses, the series' method passes."""


def _method_case(name: str) -> _Case:
    case = _base()
    for purpose, method in _METHOD_ROWS[name].items():
        case.cell(_sv(purpose, "110"), "A")["measurementMethod"] = method
    later = {"estimated-then-other-estimated": "Modelled", "estimated-then-series": "OECD_DAC"}
    if name in later:
        for purpose in _PURPOSES:
            case.cell(_sv(purpose, "421"), "A")["measurementMethod"] = later[name]
    return case


@pytest.mark.parametrize("variant", list(_VARIANTS))
@pytest.mark.parametrize("name", list(_METHOD_ROWS))
def test_an_estimated_method_takes_or_refuses_as_the_whole_table_does(
    monkeypatch: pytest.MonkeyPatch, name: str, variant: str
):
    whole, folded = _run(monkeypatch, _method_case(name), variant)

    assert folded == whole


def test_the_estimated_method_rows_take_the_expected_paths(monkeypatch: pytest.MonkeyPatch):
    outcomes = {name: _run(monkeypatch, _method_case(name), "levels")[0] for name in _METHOD_ROWS}

    assert {name: whole[0] for name, whole in outcomes.items()} == {
        "one-estimated": "served",
        "two-estimated": "refused",
        "three-methods": "refused",
        "estimated-then-other-estimated": "refused",
        "estimated-then-series": "served",
    }
    assert outcomes["estimated-then-other-estimated"][2] == "stat_var_crsTypeOfFinance"
    served = outcomes["one-estimated"]
    method = served[2].index("measurementMethod")
    assert "Estimated" in {row[method] for row in served[3]}


_VALUE_ROWS: Mapping[str, Mapping[str, float]] = {
    "inf-beside-minus-inf": {"201": float("inf"), "202": float("-inf")},
    "overflow": {"201": _BIG, "202": _BIG},
    "overflow-on-the-way": {"201": _BIG, "202": _BIG, "203": -_BIG},
    "negative-zero": dict.fromkeys(_PURPOSES, -0.0),
    "cancelling": {"201": 1e16, "202": 1.0, "203": -1e16},
}
"""Values of the instrument 110 rows of group A, by sector, by case: rolled up, the parent's
group adds them at the `stat_var` stage, and unrolled each sector's group adds them at the
instrument stage."""


def _value_case(name: str) -> _Case:
    case = _base()
    for purpose, value in _VALUE_ROWS[name].items():
        case.values[(_sv(purpose, "110"), *_GROUPS["A"])] = value
    return case


@pytest.mark.parametrize("variant", list(_VARIANTS))
@pytest.mark.parametrize("name", list(_VALUE_ROWS))
def test_a_sum_of_edge_values_takes_or_refuses_as_the_whole_table_does(
    monkeypatch: pytest.MonkeyPatch, name: str, variant: str
):
    whole, folded = _run(monkeypatch, _value_case(name), variant)

    assert folded == whole


def test_the_edge_value_rows_take_the_expected_paths(monkeypatch: pytest.MonkeyPatch):
    """Rolled up, `inf` beside `-inf` and a total past the float range refuse `finite_total`;
    a running sum past the range on the way, which the exact total is not, a group of
    negative zeros and a cancelling group sum."""
    outcomes = {name: _run(monkeypatch, _value_case(name), "levels")[0] for name in _VALUE_ROWS}

    assert {name: whole[0] for name, whole in outcomes.items()} == {
        "inf-beside-minus-inf": "refused",
        "overflow": "refused",
        "overflow-on-the-way": "served",
        "negative-zero": "served",
        "cancelling": "served",
    }
    assert {outcomes[name][3] for name in ("inf-beside-minus-inf", "overflow")} == {"finite_total"}


# A spliced composite's checks, over the headline frame whose net flows hold two sectors and
# grant equivalents one.
_HEADLINE_COLUMNS = ("stat_var", "financingProvider", "time_period", "value", "unit", "provenance")


@dataclass(frozen=True)
class _SpliceFault:
    name: str
    rows: Callable[[list[dict[str, object]]], None]
    members: tuple[str, ...] = ()


def _headline_row(member: str, year: str, value: float) -> dict[str, object]:
    return {
        "stat_var": f"dcid:{member}",
        "financingProvider": "country/FRA",
        "time_period": year,
        "value": value,
        "unit": _USD,
        "provenance": coverage_fixtures._HEADLINE,
    }


def _headline_base() -> list[dict[str, object]]:
    return [
        _headline_row(member, year, value)
        for member, value, years in (
            ("NetA", 100.0, ("2016", "2017")),
            ("NetB", 50.0, ("2016", "2017")),
            ("GeA", 90.0, ("2018", "2019")),
        )
        for year in years
    ]


def _find(rows: list[dict[str, object]], member: str, year: str) -> dict[str, object]:
    return next(
        row for row in rows if row["stat_var"] == f"dcid:{member}" and row["time_period"] == year
    )


def _overlap(rows: list[dict[str, object]]) -> None:
    rows.append(_headline_row("GeA", "2017", 80.0))


def _stray(rows: list[dict[str, object]]) -> None:
    rows.append(_headline_row("StrayNet", "2016", 5.0))


def _splice_missing(rows: list[dict[str, object]]) -> None:
    rows.remove(_find(rows, "NetB", "2016"))


def _splice_unit_mix(rows: list[dict[str, object]]) -> None:
    _find(rows, "NetA", "2017")["unit"] = _EURO


def _splice_overflow(rows: list[dict[str, object]]) -> None:
    _find(rows, "NetA", "2017")["value"] = _BIG
    _find(rows, "NetB", "2017")["value"] = _BIG


_SPLICE_FAULTS = (
    _SpliceFault("spliced-component-unknown", _stray, members=("dcid:StrayNet",)),
    _SpliceFault("spliced-overlap", _overlap),
    _SpliceFault("splice-missing", _splice_missing),
    _SpliceFault("facet", _splice_unit_mix),
    _SpliceFault("finite", _splice_overflow),
)


def _run_splice(
    monkeypatch: pytest.MonkeyPatch,
    faults: Sequence[_SpliceFault],
    *,
    repeat: bool = False,
    mutate: Callable[[], None] | None = None,
) -> tuple[Outcome, Outcome]:
    rows = _headline_base()
    for fault in faults:
        fault.rows(rows)
    table = Frame.build(role_keys=("financingProvider",), rows=rows).table
    if repeat:
        table = pa.concat_tables([table.slice(0, 1), table])
    return both(
        table,
        mint=MintOptions(groupby=GroupbyOptions(by=["time_period"], op="sum")),
        index=_index_with(*_SECTOR_INDEX_ROWS, _STRAY),
        resolved=(*_SECTOR_MEMBERS, *(m for fault in faults for m in fault.members)),
        entity_columns=("financingProvider",),
        provenance_refs=(coverage_fixtures._HEADLINE,),
        slice_rows=2,
        mutate=mutate,
    )


_SPLICE_CASES = [
    *(((fault,), False) for fault in _SPLICE_FAULTS),
    ((), True),
    *((pair, False) for pair in itertools.combinations(_SPLICE_FAULTS, 2)),
    *(((fault,), True) for fault in _SPLICE_FAULTS),
]


@pytest.mark.parametrize(
    ("faults", "repeat"),
    _SPLICE_CASES,
    ids=[
        "+".join([*(f.name for f in faults), *(["unique-grain"] if repeat else [])])
        for faults, repeat in _SPLICE_CASES
    ],
)
def test_a_spliced_frame_with_faults_refuses_as_the_whole_table_does(
    monkeypatch: pytest.MonkeyPatch, faults: tuple[_SpliceFault, ...], repeat: bool
):
    whole, folded = _run_splice(monkeypatch, faults, repeat=repeat)

    assert folded == whole


def test_each_splice_fault_alone_takes_its_expected_path(monkeypatch: pytest.MonkeyPatch):
    assert _run_splice(monkeypatch, ())[0][0] == "served"
    preconditions = {
        fault.name: _run_splice(monkeypatch, (fault,))[0][3] for fault in _SPLICE_FAULTS
    }
    assert preconditions == {
        "spliced-component-unknown": "spliced_component_unknown",
        "spliced-overlap": "spliced_overlap",
        "splice-missing": "missing_members",
        "facet": "facet_homogeneity",
        "finite": "finite_total",
    }
    assert _run_splice(monkeypatch, (), repeat=True)[0][3] == "unique_input_grain"


def _disable(monkeypatch: pytest.MonkeyPatch, target: object, name: str) -> Callable[[], None]:
    def disable() -> None:
        monkeypatch.setattr(target, name, lambda *args, **kwargs: None)

    return disable


def _wrong_estimated_total(monkeypatch: pytest.MonkeyPatch) -> Callable[[], None]:
    """Give a total that takes an estimate the other of its two methods."""
    estimated_codes = groupby_codes.estimated_codes

    def mutated(codes: object, stats: pa.Table) -> pa.Array:
        index = groupby_codes.MEASUREMENT_METHOD_COLUMN
        position = codes.facet_columns.index(index)  # ty: ignore[unresolved-attribute]
        low, high = stats[f"facet{position}_min"], stats[f"facet{position}_max"]
        chosen = estimated_codes(codes, stats)  # ty: ignore[invalid-argument-type]
        return pc.if_else(pc.equal(chosen, low), high, low).combine_chunks()

    def disable() -> None:
        monkeypatch.setattr(groupby_codes, "estimated_codes", mutated)

    return disable


# The kernel check behind each class, and the faults whose first refusal it gives.
_CHECKS: Mapping[str, tuple[str, tuple[str, ...]]] = {
    "_repeated_grain": ("unique_input_grain", ("unique-grain",)),
    "_facet_mix": ("facet_homogeneity", ("facet-stat-var", "facet-sector")),
    "_undescribed_group": ("", ("population-key",)),
    "_null_member": ("missing_members", ("null-member",)),
    "_absent_member": ("missing_members", ("missing-stat-var", "missing-sector")),
    "_unfinished_total": ("finite_total", ("finite-stat-var", "finite-sector")),
}


@pytest.mark.parametrize("check", list(_CHECKS))
def test_a_case_fails_when_its_check_is_disabled(monkeypatch: pytest.MonkeyPatch, check: str):
    """Every single-fault case whose first refusal comes from `check`, in every variant where
    it refuses, is answered otherwise with `check` disabled."""
    _precondition, names = _CHECKS[check]
    caught = 0
    for fault in _FAULTS:
        if fault.name not in names:
            continue
        for group in ("A", "B"):
            for variant in _VARIANTS:
                with monkeypatch.context() as patch:
                    whole, folded = _run(
                        patch,
                        _case((fault, group)),
                        variant,
                        mutate=_disable(patch, groupby_codes, check),
                    )
                if whole[0] == "refused":
                    assert folded != whole, (fault.name, group, variant)
                    caught += 1
    assert caught


@pytest.mark.parametrize(
    ("name", "disable"),
    [
        ("refuse_stat_vars", lambda patch: _disable(patch, render, "refuse_groupby_stat_vars")),
        ("refuse_structure", lambda patch: _disable(patch, SpliceCheck, "refuse_structure")),
        ("refuse_missing", lambda patch: _disable(patch, SpliceCheck, "refuse_missing")),
    ],
)
def test_a_sequenced_check_case_fails_when_the_kernel_skips_it(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    disable: Callable[[pytest.MonkeyPatch], Callable[[], None]],
):
    """The checks the kernel calls from outside: the StatVar collision check and a
    splice's two checks."""
    if name == "refuse_stat_vars":
        for group in ("A", "B"):
            whole, folded = _run(
                monkeypatch,
                _case((_FAULTS[2], group)),
                "levels",
                mutate=disable(monkeypatch),
            )
            assert whole[3] == "stat_var_ambiguous"
            assert folded != whole
        return
    faults = {
        "refuse_structure": ("spliced-component-unknown", "spliced-overlap"),
        "refuse_missing": ("splice-missing",),
    }[name]
    for fault in _SPLICE_FAULTS:
        if fault.name in faults:
            with monkeypatch.context() as patch:
                whole, folded = _run_splice(patch, (fault,), mutate=disable(patch))
            assert whole[0] == "refused"
            assert folded != whole, fault.name


@pytest.mark.parametrize("variant", list(_VARIANTS))
@pytest.mark.parametrize("name", list(_METHOD_ROWS))
def test_an_estimated_method_case_fails_with_its_check_disabled(
    monkeypatch: pytest.MonkeyPatch, name: str, variant: str
):
    """A method case that takes an estimated total is answered otherwise when the total takes
    the other method (`_wrong_estimated_total`), and one that refuses is answered otherwise
    with the facet check disabled, wherever its rows reach a sum."""
    with monkeypatch.context() as patch:
        whole, _ = _run(patch, _method_case(name), variant)
    if variant in ("levels-codes-elsewhere", "plain-codes"):
        return
    mutate = (
        _wrong_estimated_total(monkeypatch)
        if whole[0] == "served"
        else _disable(monkeypatch, groupby_codes, "_facet_mix")
    )
    whole, folded = _run(monkeypatch, _method_case(name), variant, mutate=mutate)

    assert folded != whole
