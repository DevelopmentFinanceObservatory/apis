"""The names of the variables that the steps of a calculation wrote."""

from __future__ import annotations

from contextlib import nullcontext
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from dfo_apis.datasets.analysis.builds.written_by import WRITTEN_BY, written_by
from dfo_apis.presentation.components import variable_names
from dfo_apis.presentation.components.chart import draw_chart, frame_view
from dfo_apis.presentation.components.variable_names import variable_labels
from dfo_apis.stores.database.v2_versions import Version
from tests.apis.presentation.components.test_chart import _COMPONENT, _ETH, source

_TIME = datetime(2026, 12, 12, tzinfo=UTC)
_AID, _GNI, _MANY = ("spec_" + digit * 32 for digit in "123")
_MADE, _OVER = ("spec_" + digit * 32 for digit in "45")
_REF, _OTHER = "ops_" + "a" * 32, "ops_" + "b" * 32
_STORE = SimpleNamespace(transaction=lambda deadline: nullcontext())


def _cv(dataset: str) -> str:
    return "cv_" + dataset.removeprefix("spec_")


def _version(dataset: str, inputs: dict[str, str] | None = None, **facts: object) -> Version:
    return Version(
        version_id=_cv(dataset),
        dataset_id=dataset,
        built_at=_TIME,
        read_at=_TIME,
        release=None,
        release_read_at=_TIME,
        facts=facts,
        files={},
        inputs={name: _cv(read) for name, read in (inputs or {}).items()},
        manifest=None
        if inputs
        else {"trace": {"resolved_stat_vars": [{"ref": "dcid:A"}, {"ref": "dcid:B"}]}},
    )


class _Labels:
    def lookup(self, refs, *, deadline):
        names = {"country/FRA": "France", "country/DEU": "Germany"}
        return {ref: {"label": names[ref]} if ref in names else {} for ref in refs}


def _step(name: str, op: str, read: str, of: str | None = None, **members: object) -> dict:
    return {"as": name, "op": op, "input": read, **({"of": of} if of else {}), **members}


_DIVIDED = _step("each", "share", "aid", "gni", operation="share")
_FRANCE, _GERMANY = (
    _step(name, "filter", "aid", where={"column": "provider", "in": [f"country/{name}"]})
    for name in ("FRA", "DEU")
)
_SUM = _step("total", "aggregate", "aid", operation="sum", by=[])


@pytest.fixture
def named(monkeypatch: pytest.MonkeyPatch):
    """The labels of `refs` in a version of `steps`, over what a stored version of `under` wrote."""

    def labels(steps, refs=(_REF,), under=None, written=None, under_written=None):
        inputs = {"aid": _AID, "gni": _GNI, "many": _MANY}
        rows = [
            _version(_AID, sentence="Gross ODA"),
            _version(_GNI, sentence="Gross national income"),
            _version(_MANY),
        ]
        definitions = {dataset: {"slots": {}, "shape": {}} for dataset in inputs.values()}
        if under is not None:
            stored = {WRITTEN_BY: under_written} if under_written else {}
            rows.append(_version(_MADE, inputs, **stored))
            definitions[_MADE] = {"inputs": inputs, "steps": under}
            inputs = {**inputs, "made": _MADE}
        version = _version(_OVER, inputs, **({WRITTEN_BY: written} if written else {}))
        definitions[_OVER] = {"inputs": inputs, "steps": steps}
        held = {row.version_id: row for row in (*rows, version)}
        monkeypatch.setattr(variable_names, "_read_lineage", lambda tx, v: (held, definitions))
        monkeypatch.setattr(variable_names, "family_name", lambda definition, index: None)
        return variable_labels(
            refs, version=version, datasets=_STORE, enrichment=_Labels(), deadline=None
        )

    return labels


@pytest.mark.parametrize(
    "steps, name",
    [
        ([_DIVIDED], "Gross ODA as a share of gross national income"),
        ([{**_DIVIDED, "operation": "quotient"}], "Gross ODA per gross national income"),
        ([_SUM, _step("s", "share", "aid", "total", operation="share")], "Share of gross ODA"),
        (
            [_step("d", "compare", "aid", "gni", operation="difference")],
            "Gross ODA minus gross national income",
        ),
        (
            [_step("d", "compare", "aid", "gni", operation="sum")],
            "Gross ODA plus gross national income",
        ),
        (
            [_FRANCE, _GERMANY, _step("d", "compare", "FRA", "DEU", operation="difference")],
            "Gross ODA, France minus Germany",
        ),
        # A total of each donor has no column that tells the sides apart.
        (
            [
                _FRANCE,
                _step("f", "aggregate", "FRA", operation="sum", by=["recipient"]),
                _GERMANY,
                _step("g", "aggregate", "DEU", operation="sum", by=["recipient"]),
                _step("d", "compare", "f", "g", operation="difference"),
            ],
            "Difference in gross ODA",
        ),
        ([_DIVIDED, _step("g", "growth", "each")], "Gross ODA as a share of gross national income"),
        (
            [_step("g", "growth", "aid"), _step("s", "share", "g", "gni", operation="share")],
            "Change in gross ODA as a share of gross national income",
        ),
        (
            [_DIVIDED, _step("s", "share", "each", "gni", operation="quotient")],
            "Gross ODA as a share of gross national income per gross national income",
        ),
        # A dataset of several variables that has no name of its own takes none of theirs.
        (
            [_step("s", "share", "many", "gni", operation="share")],
            "The data as a share of gross national income",
        ),
    ],
)
def test_a_step_names_the_variable_it_writes(named, steps, name) -> None:
    assert named(steps) == {_REF: name}


def test_a_calculation_over_a_stored_one_names_what_both_wrote(named) -> None:
    halved = _step("s", "share", "made", "gni", operation="quotient")
    share = "Gross ODA as a share of gross national income"
    assert named([_step("r", "rank", "made")], under=[_DIVIDED]) == {_REF: share}
    assert named([halved], under=[_DIVIDED]) == {_REF: f"{share} per gross national income"}


def test_a_join_gives_each_variable_the_name_of_the_step_that_wrote_it(named) -> None:
    per = {**_DIVIDED, "as": "per", "operation": "quotient"}
    steps = [_DIVIDED, per, _step("both", "join", "each", "per", by="recipient")]
    share, rate = (f"Gross ODA {word} gross national income" for word in ("as a share of", "per"))
    ids = {_REF: "per", _OTHER: "each"}
    expected = {_REF: rate, _OTHER: share}

    assert named(steps, (_REF, _OTHER), written=ids) == expected
    over = [_step("r", "rank", "made")]
    assert named(over, (_REF, _OTHER), under=steps, under_written=ids) == expected
    # Without the record either name could be the wrong one.
    assert named(steps) == {_REF: f"{share} or gross ODA per gross national income"}


def test_a_sum_has_the_name_of_the_dataset_it_adds_up(named) -> None:
    steps = [_step("r", "rank", "made")]
    refs = (_AID, _MADE, "Count_Person")
    assert named(steps, refs, under=[_DIVIDED]) == {
        _AID: "Gross ODA",
        _MADE: "Gross ODA as a share of gross national income",
    }


def test_each_measure_of_a_dataset_summed_apart_has_its_own_name(named) -> None:
    codes = "CRSTypeOfFlow10_CRSTypeOfFinance110_CRSCooperationModalityA01_CRSPurposeCode24010"
    given = f"{_AID}.Amount_FinancialFlow_Gross_Disbursement_{codes}_Nominal"
    mobilised = f"{_AID}.AmountMobilised_FinancialFlow_Gross_Disbursement_DAC1AidType2233_Nominal"
    assert named([_step("r", "rank", "aid")], (given, mobilised)) == {
        given: "Gross disbursements",
        mobilised: "Private finance mobilised by gross disbursements",
    }


def test_a_drawing_shows_the_name_in_its_axis_and_its_picker(named, monkeypatch) -> None:
    named([_DIVIDED])
    stream, version = source((_ETH, "2020", 10), variables=(f"dcid:{_REF}",))
    lineage, definitions = variable_names._read_lineage(None, None)
    calculation = lineage[_cv(_OVER)]
    version = Version(
        **{
            **vars(version),
            "inputs": calculation.inputs,
            "dataset_id": _OVER,
            "version_id": _cv(_OVER),
        }
    )
    lineage = {**lineage, version.version_id: version}
    monkeypatch.setattr(variable_names, "_read_lineage", lambda tx, v: (lineage, definitions))
    monkeypatch.setattr(
        "dfo_apis.presentation.components.chart.chart_manifest", lambda *_, **__: {"computed": True}
    )
    name = "Gross ODA as a share of gross national income"

    drawn = draw_chart(
        stream, version=version, kind="line", intent={}, datasets=_STORE, enrichment=_Labels()
    ).at_revision(component_id=_COMPONENT, revision=1)

    assert drawn.public()["resolved_payload"]["component"]["y_axis"]["label"] == name
    assert "ops_" not in str(drawn.public()["resolved_payload"]["component"]["series"][0]["label"])
    stream.seek(0)
    view = frame_view(
        stream, version=version, dimension="stat_var", datasets=_STORE, enrichment=_Labels()
    )
    assert list(view["labels"].values()) == [name]


def test_a_build_records_the_step_of_each_id_only_for_its_own_steps() -> None:
    root = {"root": 0}
    share = {
        "frame": {"spec_id": _REF},
        "op_spec": {"verb": "share_of"},
        "inputs": {"frame_ref": root, "denominator_frame_ref": {"root": 1}},
    }
    tree = {
        "frame": {"spec_id": _OTHER},
        "op_spec": {"verb": "growth"},
        "inputs": {"frame_ref": share},
    }
    assert written_by([_DIVIDED, _step("g", "growth", "each")], tree) == {_REF: "each"}
    assert written_by([_DIVIDED], tree) == {}
    quotient = {**_DIVIDED, "operation": "quotient"}
    assert written_by([quotient, _step("g", "growth", "each")], tree) == {}
