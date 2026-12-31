"""The names of the variables that the steps of a calculation wrote."""

from __future__ import annotations

import json
import re
from contextlib import nullcontext
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import ClassVar

import pg8000.exceptions
import pytest
from dfo_descriptions import check_steps

from dfo_apis.datasets.analysis.builds import variable_names
from dfo_apis.datasets.analysis.builds.variable_names import (
    CALCULATED,
    calculation_words,
    labels_under,
    naming_of,
    plain_labels,
    stored_lineage,
    variable_labels,
    with_names,
    written_labels,
)
from dfo_apis.datasets.analysis.builds.written_by import written_by
from dfo_apis.presentation.components import chart
from dfo_apis.presentation.components.chart import draw_chart, frame_view
from dfo_apis.presentation.components.mapped_card import (
    LiveCardCheck,
    MappingDeferred,
    _Live,
)
from dfo_apis.presentation.components.row_projection import read_enrichment
from dfo_apis.stores.artifacts.store import Tier
from dfo_apis.stores.database.errors import PoolTimeoutError
from dfo_apis.stores.database.stored_facts import BuildFacts, VariableFacts
from dfo_apis.stores.database.v2_versions import Version
from dfo_apis.stores.specs.errors import StoredBytesMismatch
from dfo_data_tools.assembler.core.ports import FrameRef
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.description.text.steps_text import describe_steps
from dfo_data_tools.description.words.vocabulary import build_vocabulary
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.materialise.frames.frame_build import build_frame
from dfo_data_tools.materialise.reads.enrichment import NamesByServer
from tests.apis.presentation.components.test_chart import _COMPONENT, _ETH, source
from tests.apis.v2.support import facts_of

_TIME = datetime(2026, 12, 12, tzinfo=UTC)
_AID, _GNI, _MANY, _LOANS = ("spec_" + digit * 32 for digit in "1236")
_LONG = "spec_" + "7" * 32
_LONG_TITLE = "Net flows " * 14 + "in constant 2020 prices"
_MADE, _OVER = ("spec_" + digit * 32 for digit in "45")
_REF, _OTHER = "ops_" + "a" * 32, "ops_" + "b" * 32
_TX = SimpleNamespace(fetch_all=lambda *_: [])
_STORE = SimpleNamespace(transaction=lambda deadline: nullcontext(_TX))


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
        facts=facts_of(**facts),
        files={},
        inputs={name: _cv(read) for name, read in (inputs or {}).items()},
        manifest=None
        if inputs
        else {"trace": {"resolved_stat_vars": [{"ref": "dcid:A"}, {"ref": "dcid:B"}]}},
    )


def _wrote(steps: dict[str, str] | None) -> dict[str, BuildFacts]:
    """The fact of a version that records the step that wrote each variable of `steps`."""
    return {
        "build": BuildFacts(
            variables={ref: VariableFacts(step=step) for ref, step in (steps or {}).items()}
        )
    }


class _Labels:
    def lookup(self, refs, *, deadline):
        names = {
            "country/FRA": "France",
            "country/GNB": "Guinea-Bissau",
            "country/DEU": "Germany",
            "code/health": "Health",
            "code/education": "Education",
        }
        return {ref: {"label": names[ref]} if ref in names else {} for ref in refs}


@dataclass(frozen=True)
class _Named:
    names: dict[str, str]

    def lookup(self, refs, *, deadline):
        return {ref: {"label": self.names[ref]} for ref in refs if ref in self.names}


def _step(name: str, op: str, read: str, of: str | None = None, **members: object) -> dict:
    return {"as": name, "op": op, "input": read, **({"of": of} if of else {}), **members}


_DIVIDED = _step("each", "share", "aid", "gni", operation="share")
_FRANCE, _GERMANY = (
    _step(name, "filter", "aid", where={"column": "provider", "in": [f"country/{name}"]})
    for name in ("FRA", "DEU")
)
_HEALTH, _EDUCATION = ({"column": "purpose", "in": [f"code/{c}"]} for c in ("health", "education"))
_YEAR = {"column": "period", "comparison": "=", "value": 2020}
_DONOR = {"column": "provider", "in": ["country/FRA"]}
_SUM = _step("total", "aggregate", "aid", operation="sum", by=[])
_WITHOUT_FRANCE = _step(
    "rest",
    "aggregate",
    "aid",
    operation="sum",
    by=[],
    leave_out=[{"column": "provider", "values": ["country/FRA"]}],
)
_POSITIONS = {"period": "all", "per_period": True, "limit": "all", "output": "position"}


@pytest.fixture
def named(monkeypatch: pytest.MonkeyPatch):
    """The labels of `refs` in a version of `steps`, over what a stored version of `under` wrote."""

    def labels(
        steps,
        refs=(_REF,),
        under=None,
        written=None,
        under_written=None,
        units=(),
        codes=None,
        bound=None,
        led=True,
        priced=None,
        words=False,
    ):
        inputs = {"aid": _AID, "gni": _GNI, "many": _MANY, "loans": _LOANS, "long": _LONG}
        rows = [
            _version(_AID, sentence="Gross ODA"),
            _version(_GNI, sentence="Gross national income"),
            _version(_MANY),
            _version(_LOANS, sentence="Gross ODA"),
            _version(_LONG, sentence=_LONG_TITLE),
        ]
        shape = {"measurement_qualifier": "Nominal"}
        if bound:
            shape["slots"] = {"crsPurpose": bound}
        definitions = {dataset: {"slots": {}, "shape": shape} for dataset in inputs.values()}
        for dataset, members in (priced or {}).items():
            definitions[dataset] |= members
        if under is not None:
            stored = _wrote(under_written)
            rows.append(_version(_MADE, inputs, **stored))
            definitions[_MADE] = {"inputs": inputs, "steps": under}
            inputs = {**inputs, "made": _MADE}
        version = _version(_OVER, inputs, **_wrote(written))
        definitions[_OVER] = {"inputs": inputs, "steps": steps}
        held = {row.version_id: variable_names.naming_of(row) for row in (*rows, version)}
        monkeypatch.setattr(
            variable_names, "_read_lineage", lambda tx, v, also: (held, definitions)
        )
        monkeypatch.setattr(variable_names, "family_name", lambda definition, index: None)
        if words:
            return calculation_words(
                variable_names.naming_of(version),
                lineage=stored_lineage(_STORE, deadline=None),
                enrichment=_Labels(),
                deadline=None,
            )
        return written_labels(
            refs if isinstance(refs, dict) else dict.fromkeys(refs),
            version=naming_of(version),
            lineage=stored_lineage(_STORE, deadline=None),
            enrichment=_Labels(),
            deadline=None,
            units=units,
            codes=codes or {},
            led=led,
        )

    return labels


def test_a_calculation_is_described_from_its_definitions_down_to_the_base_datasets(named):
    grown = _step("g", "growth", "made", operation="percent", period={"from": 2015, "to": 2020})
    read = named([_FRANCE], under=[_DIVIDED, grown | {"input": "each"}], words=True)
    assert [step.op for step in read.steps] == ["retrieve", "filter"]

    read = named(
        [_step("top", "rank", "made", limit=3, order="asc")],
        under=[_FRANCE, _DIVIDED | {"input": "FRA"}, grown | {"input": "each"}],
        words=True,
    )

    assert read.titles.items() >= {_AID: "Gross ODA", _GNI: "Gross national income"}.items()
    assert read.labels == {"country/FRA": "France"}
    assert [step.op for step in read.steps] == [
        "retrieve",
        "retrieve",
        "filter",
        "share",
        "growth",
        "rank",
    ]
    index = current_release().views
    served = describe_steps(
        read.steps,
        build_vocabulary(
            index=index.code_index,
            measure_index=index.measure_index,
            labels={**read.titles, **read.labels},
            sources={},
            graph_generation=None,
            catalogue_build=None,
        ),
    )
    texts = [step["text"] for step in served.served]
    assert "from 2015 to 2020" in texts[-2] and "relative change" in texts[-2]
    assert "bottom 3" in texts[-1]
    assert "stated" not in json.dumps(served.served)


def test_a_comparison_of_two_datasets_states_both_sides(named):
    """`check_steps` refuses the steps of a comparison that lacks one."""
    read = named([_step("d", "compare", "aid", "gni", operation="difference")], words=True)

    check_steps([step.model_dump(mode="json") for step in read.steps])


@pytest.mark.parametrize(
    ("start", "said"),
    [
        (None, "the first year that at least half of its lines have"),
        ({"latest": -5}, "5 years before the latest year"),
    ],
)
def test_no_step_is_stated_for_a_growth_whose_start_only_a_build_knows(named, start, said):
    period = {"to": 2020} | ({} if start is None else {"from": start})

    read = named([_step("g", "growth", "aid", operation="percent", period=period)], words=True)

    assert read.steps is None and read.titles[_AID] == "Gross ODA"
    # The sentence of the version says the start in words.
    assert f"from {said} to 2020" in read.texts({})["g"]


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
        # Two datasets of one title can differ in more than the donor.
        (
            [
                _FRANCE,
                {**_GERMANY, "input": "loans"},
                _step("d", "compare", "FRA", "DEU", operation="difference"),
            ],
            "Difference in gross ODA",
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
        # Each side of a share, a quotient or a sum states what its filters keep.
        *(
            (
                [
                    _FRANCE,
                    _GERMANY,
                    _step("h", "filter", "FRA", where=_HEALTH),
                    _step("d", op, *read, operation=operation),
                ],
                name,
            )
            for op, operation, read, name in [
                (
                    "share",
                    "share",
                    ("h", "FRA"),
                    "Gross ODA (France, Health) as a share of gross ODA (France)",
                ),
                ("share", "quotient", ("FRA", "DEU"), "Gross ODA (France) per gross ODA (Germany)"),
                ("compare", "sum", ("FRA", "DEU"), "Gross ODA (France) plus gross ODA (Germany)"),
                (
                    "compare",
                    "difference",
                    ("h", "gni"),
                    "Gross ODA (France, Health) minus gross national income",
                ),
            ]
        ),
        # The parties alone would hide that the codes, the years or the members differ too.
        *(
            (
                [
                    _FRANCE,
                    _GERMANY,
                    _step("f", "filter", "FRA", where=first),
                    _step("g", "filter", "DEU", where=second),
                    _step("d", "compare", "f", "g", operation="difference"),
                ],
                name,
            )
            for first, second, name in [
                (_HEALTH, _EDUCATION, "Difference in gross ODA"),
                (_YEAR, {**_YEAR, "value": 2019}, "Difference in gross ODA"),
                (_HEALTH, _HEALTH, "Gross ODA, France minus Germany"),
            ]
        ),
        (
            [
                _FRANCE,
                _step("h", "filter", "FRA", where=_HEALTH),
                _GERMANY,
                _step("d", "compare", "h", "DEU", operation="difference"),
            ],
            "Difference in gross ODA",
        ),
        (
            [
                _FRANCE,
                _step("t", "rank", "FRA", limit=3),
                _GERMANY,
                _step("d", "compare", "t", "DEU", operation="difference"),
            ],
            "Difference in gross ODA",
        ),
        (
            [_DIVIDED, _step("g", "growth", "each")],
            "Change in gross ODA as a share of gross national income",
        ),
        (
            [_step("g", "growth", "aid"), _step("s", "share", "g", "gni", operation="share")],
            "Change in gross ODA as a share of gross national income",
        ),
        (
            [_DIVIDED, _step("s", "share", "each", "gni", operation="quotient")],
            "Gross ODA as a share of gross national income per gross national income",
        ),
        (
            [_DIVIDED, _step("r", "rank", "each", **_POSITIONS)],
            "Rank by gross ODA as a share of gross national income",
        ),
        (
            [
                _DIVIDED,
                _step("r", "rank", "each", **_POSITIONS),
                _step("f", "filter", "r", where=_YEAR),
                _step("g", "growth", "f", operation="difference"),
            ],
            "Change in rank by gross ODA as a share of gross national income",
        ),
        (
            [
                _DIVIDED,
                _step("r", "rank", "each", **{**_POSITIONS, "limit": 3, "output": "amount"}),
            ],
            "Gross ODA as a share of gross national income",
        ),
        *(
            (
                [
                    _step("r", "rank", "aid", **_POSITIONS),
                    {**_FRANCE, "input": "r"},
                    {**_GERMANY, "input": second},
                    _step("d", "compare", "FRA", "DEU", operation="difference"),
                ],
                name,
            )
            for second, name in [
                ("r", "Rank by gross ODA, France minus Germany"),
                ("aid", "Rank by gross ODA (France) minus gross ODA (Germany)"),
            ]
        ),
        # The title is shortened, and no member. The year of its prices is no filter.
        (
            [
                _step("a", "filter", "long", where={**_DONOR, "in": ["country/GNB"]}),
                _step("b", "filter", "long", where=_YEAR),
                _step("s", "share", "a", "b", operation="share"),
            ],
            f"{_LONG_TITLE[:81]} (Guinea-Bissau) as a share of n{_LONG_TITLE[1:81]} (2020)",
        ),
        (
            [
                _step("a", "filter", "long", where={**_DONOR, "in": ["country/GNB"]}),
                _step("b", "filter", "long", where=_DONOR),
                _step("s", "compare", "a", "b", operation="difference"),
                _step("g", "growth", "s"),
            ],
            f"Change in n{_LONG_TITLE[1:162]}, Guinea-Bissau minus France",
        ),
        # Each step after a sum names who the sum leaves out.
        (
            [_WITHOUT_FRANCE, _step("s", "share", "rest", "gni", operation="share")],
            "Gross ODA excluding France as a share of gross national income",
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


@pytest.mark.parametrize(
    "bound",
    [
        "CRSPurposeCode110",
        {"set": ["CRSPurposeCode110", "CRSPurposeCode120"]},
        {"exact": "CRSPurposeCode110"},
        {"absent": True},
    ],
)
def test_a_step_has_its_name_however_its_dataset_binds_a_code_column(named, bound) -> None:
    assert named([_DIVIDED], bound=bound) == {_REF: "Gross ODA as a share of gross national income"}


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


def test_a_sum_that_leaves_members_out_names_them_for_the_dataset_it_adds_up(named) -> None:
    assert named([_WITHOUT_FRANCE], (_AID,)) == {_AID: "Gross ODA excluding France"}


def test_each_measure_of_a_dataset_summed_apart_has_its_own_name(named) -> None:
    codes = "CRSTypeOfFlow10_CRSTypeOfFinance110_CRSCooperationModalityA01_CRSPurposeCode24010"
    given = f"{_AID}.Amount_FinancialFlow_Gross_Disbursement_{codes}_Nominal"
    mobilised = f"{_AID}.AmountMobilised_FinancialFlow_Gross_Disbursement_DAC1AidType2233_Nominal"
    assert named([_step("r", "rank", "aid")], (given, mobilised)) == {
        given: "Gross disbursements",
        mobilised: "Private finance mobilised by gross disbursements",
    }


def _by(*by: object, read: str = "aid", name: str = "each") -> dict:
    return _step(name, "aggregate", read, operation="sum", by=[*by])


def _purposes(level: int) -> dict:
    return {"role": "crsPurpose", "level": level}


_ALONE = {"CRSPurposeCode110": "education, no further detail given (CRS Purpose)"}
_TWO = {"set": ["CRSPurposeCode110", "CRSPurposeCode120"]}
_LARGEST = {"order": "desc", "period": "latest", "limit": 3}


@pytest.mark.parametrize(
    ("steps", "bound", "labels"),
    [
        ([_by(_purposes(2))], "CRSPurposeCode110", _ALONE),
        ([_by("crsPurpose")], "CRSPurposeCode110", _ALONE),
        ([_by("crsPurpose")], None, _ALONE),
        ([_by(_purposes(1))], "CRSPurposeCode110", {}),
        ([_by(_purposes(1))], None, {}),
        ([_by(_purposes(2)), _step("r", "rank", "each", **_LARGEST)], None, _ALONE),
        ([_step("r", "rank", "aid", **_LARGEST)], _TWO, _ALONE),
        ([_by(_purposes(1)), _by("crsPurpose", read="each", name="again")], None, {}),
        (
            [
                _by(_purposes(2)),
                _by(_purposes(1), read="gni", name="whole"),
                _step("s", "share", "each", "whole", by="crsPurpose", operation="share"),
            ],
            None,
            _ALONE,
        ),
        (
            [
                _by(_purposes(2)),
                _by(_purposes(1), read="gni", name="whole"),
                _step("d", "join", "each", "whole", by="crsPurpose"),
            ],
            None,
            {},
        ),
    ],
)
def test_amounts_recorded_on_a_code_with_others_below_it_are_named_apart_from_its_total(
    named, steps, bound, labels
) -> None:
    codes = {
        "CRSPurposeCode110": "education (CRS Purpose)",
        "CRSPurposeCode11220": "primary education (CRS Purpose)",
    }

    assert named(steps, refs=(), codes=codes, bound=bound) == labels
    # A card whose label was made without the words still maps.
    assert named(steps, refs=(), codes=codes, bound=bound, led=False) == {}


def _over(named, monkeypatch, steps, *refs, codes=None):
    """The file of a version of `steps` with a row under each of `refs`, and the version, which
    records the names of its variables and `codes`."""
    names = named(steps, refs, codes=codes)
    stream, version = source((_ETH, "2020", 10), variables=tuple(f"dcid:{ref}" for ref in refs))
    lineage, definitions = variable_names._read_lineage(None, None, also=())
    calculation = lineage[_cv(_OVER)]
    version = Version(
        **{
            **vars(version),
            "inputs": calculation.inputs,
            "dataset_id": _OVER,
            "version_id": _cv(_OVER),
            "facts": {
                **version.facts,
                **facts_of(build=BuildFacts(names=names)),
                "data_built_at": "2025-01-02T00:00:00Z",
            },
        }
    )
    lineage = {**lineage, version.version_id: variable_names.naming_of(version)}
    monkeypatch.setattr(variable_names, "_read_lineage", lambda tx, v, also: (lineage, definitions))
    monkeypatch.setattr(
        "dfo_apis.presentation.components.chart.chart_manifest", lambda *_, **__: {"computed": True}
    )
    return stream, version


@pytest.mark.parametrize(
    "steps, ref, name",
    [
        ([_DIVIDED], _REF, "Gross ODA as a share of gross national income"),
        ([_step("r", "rank", "aid", **_POSITIONS)], _AID, "Rank by gross ODA"),
    ],
)
def test_a_drawing_shows_the_name_in_its_axis_and_its_picker(
    named, monkeypatch, steps, ref, name
) -> None:
    stream, version = _over(named, monkeypatch, steps, ref)

    drawn = draw_chart(
        stream, version=version, kind="line", intent={}, datasets=_STORE, enrichment=_Labels()
    ).at_revision(component_id=_COMPONENT, revision=1)

    assert drawn.names == {ref: name}
    assert drawn.public()["resolved_payload"]["component"]["y_axis"]["label"] == name
    assert "ops_" not in str(drawn.public()["resolved_payload"]["component"]["series"][0]["label"])
    stream.seek(0)
    view = frame_view(
        stream, version=version, dimension="stat_var", datasets=_STORE, enrichment=_Labels()
    )
    assert list(view["labels"].values()) == [name]


def test_a_drawing_and_its_rows_name_the_amounts_recorded_on_a_code_itself(
    named, monkeypatch
) -> None:
    codes = {"CRSPurposeCode110": "education (CRS Purpose)"}
    _, version = _over(named, monkeypatch, [_by(_purposes(2))], _AID, codes=codes)
    frame = build_frame(
        role_keys=["stat_var_crsPurpose"],
        rows=[
            {
                "stat_var": f"dcid:{_AID}",
                "stat_var_crsPurpose": "CRSPurposeCode110",
                "time_period": year,
                "unit": "CurrencyUSD",
                "value": 1.0,
                "provenance": "provenance/test",
            }
            for year in ("2020", "2021")
        ],
    )
    labels = _Named(codes)

    drawn = chart._labels(frame, version=version, datasets=_STORE, enrichment=labels, led=True)
    rows = read_enrichment(labels, None, frame.table, version=version, deadline=None)

    name = "education, no further detail given (CRS Purpose)"
    assert drawn["CRSPurposeCode110"] == name
    assert rows.fields["CRSPurposeCode110"]["label"] == name


_RANKS = [
    _step("x", "rank", "aid", **_POSITIONS),
    _step("y", "rank", "gni", **_POSITIONS),
    _step("d", "compare", "x", "y", operation="difference"),
]
_GROWN = _step("g", "growth", "aid")


@pytest.mark.parametrize(
    "steps, ref, saved, maps",
    [
        (_RANKS, _REF, "Gross ODA minus gross national income", True),
        (_RANKS, _REF, "Rank by gross ODA minus rank by gross national income", True),
        (_RANKS, _REF, "Gross national income minus gross ODA", False),
        (_RANKS[:1], _AID, "Gross ODA", True),
        ([_GROWN], _AID, "Gross ODA", True),
        ([_GROWN], _AID, "Rank by gross ODA", False),
        (
            [
                _FRANCE,
                _GERMANY,
                *(_step(f"r{name}", "rank", name, **_POSITIONS) for name in ("FRA", "DEU")),
                _step("d", "compare", "rFRA", "rDEU", operation="difference"),
            ],
            _REF,
            "Gross ODA, France minus Germany",
            True,
        ),
        # V1 named the changes under a step of two sides.
        (
            [_GROWN, _step("s", "share", "g", "gni", operation="quotient")],
            _REF,
            "Gross ODA per gross national income",
            False,
        ),
    ],
)
def test_a_saved_card_maps_where_the_same_steps_gave_its_label(
    named, monkeypatch, steps, ref, saved, maps
) -> None:
    stream, version = _over(named, monkeypatch, steps, ref)
    drawn = draw_chart(
        stream, version=version, kind="line", intent={}, datasets=_STORE, enrichment=_Labels()
    ).at_revision(component_id=_COMPONENT, revision=1)
    payload = json.loads(json.dumps(drawn.public()["resolved_payload"]))
    payload["component"]["y_axis"]["label"] = saved
    compared = _card_check(monkeypatch, stream, version, payload)
    if maps:
        assert compared() == frozenset()
        return
    with pytest.raises(MappingDeferred) as deferred:
        compared()
    assert deferred.value.code == "labels_differ"


def test_a_saved_card_maps_with_a_plain_name_beside_the_bare_id_of_a_calculation(
    named, monkeypatch
) -> None:
    steps = [
        _DIVIDED,
        _step("j", "join", "aid", "each", by="recipient"),
        _step("r", "rank", "j", **_POSITIONS),
    ]
    stream, version = _over(named, monkeypatch, steps, _AID, _REF)
    drawn = draw_chart(
        stream, version=version, kind="bar", intent={}, datasets=_STORE, enrichment=_Labels()
    ).at_revision(component_id=_COMPONENT, revision=1)
    payload = json.loads(json.dumps(drawn.public()["resolved_payload"]))
    labels = {
        "Rank by gross ODA": "Gross ODA",
        "Rank by gross ODA as a share of gross national income": f"dcid:{_REF}",
    }
    series = payload["component"]["series"]
    assert {each["label"] for each in series} == labels.keys()
    for each in series:
        each["label"] = labels[each["label"]]
    assert _card_check(monkeypatch, stream, version, payload, kind="bar")() == frozenset()


_GDP, _GDP_IN_GRAPH, _GDP_NAME = (
    "worldBank/NY_GDP_MKTP_KD",
    "GDP (constant 2010 US$)",
    "GDP (constant 2015 US$)",
)


def test_a_series_the_graph_misnames_has_its_publishers_name_on_a_card(monkeypatch) -> None:
    stream, version = source((_ETH, "2020", 10), variables=(f"dcid:{_GDP}",))
    labels = _Named({_GDP: _GDP_IN_GRAPH, _ETH: "Ethiopia"})

    drawn = draw_chart(stream, version=version, kind="line", intent={}, enrichment=labels)
    stream.seek(0)
    picker = frame_view(stream, version=version, dimension="stat_var", enrichment=labels)

    payload = json.loads(
        json.dumps(drawn.at_revision(component_id=_COMPONENT, revision=1).public())
    )["resolved_payload"]
    assert payload["component"]["y_axis"]["label"] == _GDP_NAME
    assert drawn.names[_GDP] == _GDP_NAME
    assert set(picker["labels"].values()) == {_GDP_NAME}
    # A card saved by v1 has the graph's name, and is still the same card.
    payload["component"]["y_axis"]["label"] = _GDP_IN_GRAPH
    monkeypatch.setattr(_Labels, "lookup", lambda _self, refs, **_: labels.lookup(refs, deadline=0))
    assert _card_check(monkeypatch, stream, version, payload)() == frozenset()


@pytest.mark.parametrize("stored", [{}, {"sentence": _GDP_IN_GRAPH}], ids=["untitled", "titled"])
@pytest.mark.parametrize(("led", "name"), [(True, _GDP_NAME), (False, _GDP_IN_GRAPH)])
def test_a_calculation_is_named_by_the_publishers_name_of_its_series(
    named, monkeypatch, led, name, stored
) -> None:
    under = _version(_AID, **stored)
    base = replace(under, manifest={"trace": {"resolved_stat_vars": [{"ref": f"dcid:{_GDP}"}]}})
    monkeypatch.setitem(
        globals(),
        "_version",
        lambda dataset, *args, _of=_version, **facts: (
            base if dataset == _AID else _of(dataset, *args, **facts)
        ),
    )
    monkeypatch.setattr(
        _Labels, "lookup", lambda _self, refs, **_: {ref: {"label": _GDP_IN_GRAPH} for ref in refs}
    )

    assert named([_DIVIDED], led=led) == {_REF: f"{name} as a share of gross national income"}


def _card_check(monkeypatch, stream, version, payload, *, kind="line"):
    """The check of a saved card of `kind` with `payload` over the version in `stream`."""
    frame = {"spec_id": version.dataset_id, "content_version": version.version_id}
    record = SimpleNamespace(
        component_id="cmp_card",
        revision=1,
        stored_intent={"type": f"{kind}_chart", "frame_ref": frame},
        resolved_payload=payload,
    )
    opened = SimpleNamespace(open_reader=lambda name: nullcontext(stream))
    frames = SimpleNamespace(keeping=SimpleNamespace(objects=dict.fromkeys(Tier, opened)))
    labels = NamesByServer(
        SimpleNamespace(
            lookup=lambda refs, **_: _Labels().lookup(refs, deadline=None), unread=list
        ),
        read_seconds=40.0,
    )
    check = LiveCardCheck(_STORE)
    monkeypatch.setattr(check, "_open", lambda: _Live(frames, labels, None))
    monkeypatch.setattr(stream, "close", lambda: None, raising=False)

    def compared():
        stream.seek(0)
        return check(record, kind=kind, intent={}, frame=FrameRef(**frame), version=version)

    return compared


def test_a_failed_label_read_defers_its_own_card_and_not_the_next(monkeypatch) -> None:
    stream, version = source((_ETH, "2023", 1.0))
    drawn = draw_chart(stream, version=version, kind="line", intent={}, enrichment=_Labels())
    payload = drawn.at_revision(component_id=_COMPONENT, revision=1).public()["resolved_payload"]
    compared = _card_check(monkeypatch, stream, version, payload)

    def down(*_, **__):
        raise GraphReadError("down")

    with monkeypatch.context() as patch:
        patch.setattr(_Labels, "lookup", down)
        with pytest.raises(MappingDeferred) as deferred:
            compared()
    assert deferred.value.code == "labels_unread"
    assert compared() == frozenset()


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


def _shares(first, second, denominators=("aid", "aid")):
    """A join of two shares of the filters `first` and `second`."""
    return [
        _step("a", "filter", "aid", where=first),
        _step("b", "filter", "aid", where=second),
        _step("one", "share", "a", denominators[0], operation="share"),
        _step("two", "share", "b", denominators[1], operation="share"),
        _step("both", "join", "one", "two", by="recipient"),
    ]


_UNNAMED = {"column": "purpose", "in": ["code/x"]}


def _differences(*pairs):
    """A join of the differences of each pair of filters."""
    steps = []
    for at, (first, second) in zip(("one", "two"), pairs, strict=True):
        steps += [
            _step(f"{at}a", "filter", "aid", where=first),
            _step(f"{at}b", "filter", "aid", where=second),
            _step(at, "compare", f"{at}a", f"{at}b", operation="difference"),
        ]
    return [*steps, _step("both", "join", "one", "two", by="recipient")]


@pytest.mark.parametrize(
    "steps, names",
    [
        (
            _shares(_HEALTH, _EDUCATION),
            [f"Gross ODA ({code}) as a share of gross ODA" for code in ("Health", "Education")],
        ),
        (
            _shares(_YEAR, {**_YEAR, "comparison": ">="}),
            [f"Gross ODA ({year}) as a share of gross ODA" for year in ("2020", "from 2020")],
        ),
        # Both sides keep the same, so the name of each has no filter.
        (
            _shares(_HEALTH, _EDUCATION, ("a", "b")),
            ["Share of gross ODA (Health)", "Share of gross ODA (Education)"],
        ),
        # One filter has no words, so neither side states any, and what they share is left out.
        (
            [
                _step("x", "filter", "aid", where=_UNNAMED),
                _step("a", "filter", "aid", where=_HEALTH),
                _step("b", "filter", "aid", where=_EDUCATION),
                _step("one", "share", "x", "a", operation="share"),
                _step("two", "share", "x", "b", operation="share"),
                _step("both", "join", "one", "two", by="recipient"),
            ],
            ["Share of gross ODA (of Health)", "Share of gross ODA (of Education)"],
        ),
        (
            _shares(_HEALTH, _HEALTH, ("a", "b")),
            ["Share of gross ODA (1)", "Share of gross ODA (2)"],
        ),
        (
            _differences((_HEALTH, _EDUCATION), (_DONOR, _EDUCATION)),
            [f"Difference in gross ODA ({side} minus Education)" for side in ("Health", "France")],
        ),
        (
            _differences((_HEALTH, _UNNAMED), (_DONOR, _UNNAMED)),
            ["Difference in gross ODA (1)", "Difference in gross ODA (2)"],
        ),
    ],
)
def test_two_variables_of_one_version_never_have_one_name(named, steps, names) -> None:
    ids = {_REF: "one", _OTHER: "two"}
    expected = dict(zip((_REF, _OTHER), names, strict=True))
    assert named(steps, (_REF, _OTHER), written=ids) == expected
    # One of them read alone has the same name.
    assert named(steps, (_REF,), written=ids) == {_REF: expected[_REF]}
    grown = [*steps, _step("g", "growth", "both")]
    assert named(grown, (_REF, _OTHER), written=ids) == {
        ref: f"Change in {name[0].lower()}{name[1:]}" for ref, name in expected.items()
    }


def test_two_variables_that_nothing_tells_apart_are_numbered(named) -> None:
    refs = (_REF, _OTHER)
    either = "Gross ODA as a share of gross national income or gross ODA per gross national income"
    per = {**_DIVIDED, "as": "per", "operation": "quotient"}
    steps = [_DIVIDED, per, _step("both", "join", "each", "per", by="recipient")]
    assert named(steps, refs) == {_REF: f"{either} (1)", _OTHER: f"{either} (2)"}


def test_ranks_by_a_variable_the_graph_names_say_so(named) -> None:
    refs = {"A": "Official aid (net)", _AID: None}
    ranks = _step("r", "rank", "aid", **_POSITIONS)
    grown = _step("g", "growth", "aid")
    named_ranks = {"A": "Rank by official aid (net)", _AID: "Rank by gross ODA"}

    assert named([ranks, _step("f", "filter", "r", where=_DONOR)], refs) == named_ranks
    assert named([_step("f", "filter", "made", where=_DONOR)], refs, under=[ranks]) == named_ranks
    assert named([grown, {**ranks, "input": "g"}], refs) == {
        "A": "Rank by change in official aid (net)",
        _AID: "Rank by change in gross ODA",
    }
    assert named([ranks, {**grown, "input": "r"}], refs) == {
        "A": "Change in rank by official aid (net)",
        _AID: "Change in rank by gross ODA",
    }


def test_a_join_with_a_base_of_unknown_variables_keeps_the_plain_name(named, monkeypatch) -> None:
    ranks = _step("r", "rank", "aid", **_POSITIONS)
    joined = [ranks, _step("j", "join", "r", "gni", by="recipient")]

    def without_variables(version):
        found = naming(version)
        return replace(found, resolved=()) if version.dataset_id in unknown else found

    naming = variable_names.naming_of
    monkeypatch.setattr(variable_names, "naming_of", without_variables)
    unknown = {_GNI}
    assert named(joined, {"A": "Aid"}) == {}
    unknown = {_AID}
    assert named([ranks], {"A": "Aid"}) == {"A": "Rank by aid"}


@pytest.mark.parametrize(
    "refs",
    [
        {"A": f"{'Net flows ' * 19}one", "B": f"{'Net flows ' * 19}two"},
        {"A": "Gross ODA", _AID: None},
    ],
)
def test_two_variables_never_have_one_label_after_the_words_of_a_rank(named, refs) -> None:
    labels = named([_step("r", "rank", "aid", **_POSITIONS)], refs)
    assert len(set(labels.values())) == len(labels) == 2
    assert all(label.startswith("Rank by ") and len(label) <= 200 for label in labels.values())


def test_changes_of_a_variable_the_graph_names_say_so(named) -> None:
    grown = [_step("g", "growth", "aid"), _step("t", "rank", "g", limit=3)]
    refs = {"A": "Aid", _AID: None, "B": None}
    assert named(grown, refs) == {"A": "Change in aid", _AID: "Change in gross ODA"}
    assert named([_step("t", "rank", "aid")], refs) == {_AID: "Gross ODA"}
    # Both sides of the join have the variables, so neither word is certain.
    mixed = [_step("g", "growth", "aid"), _step("j", "join", "g", "gni", by="recipient")]
    assert named(mixed, {"A": "Aid"}) == {}


_CONSTANT = {"unit": {"currency": "USD", "prices": "constant", "base_year": 2024}}
_DOLLARS, _EURO = (
    {"unit": {"currency": currency, "prices": "current"}} for currency in ("USD", "EUR")
)
_REAL = {"shape": {"measurement_qualifier": "RealValue"}}


@pytest.mark.parametrize(
    ("priced", "led", "name"),
    [
        (
            {_AID: _CONSTANT, _LOANS: _DOLLARS},
            True,
            "Change in gross ODA (constant 2024 US dollars) minus change in gross ODA (current US "
            "dollars)",
        ),
        (
            {_AID: _CONSTANT},
            True,
            "Change in gross ODA (constant 2024 US dollars) minus change in gross ODA (current "
            "prices)",
        ),
        (
            {_LOANS: _REAL},
            True,
            "Change in gross ODA (current prices) minus change in gross ODA (constant prices)",
        ),
        # Nothing says what prices the other is at.
        (
            {_AID: _CONSTANT, _LOANS: {"shape": {}}},
            True,
            "Change in gross ODA (constant 2024 US dollars) minus change in gross ODA",
        ),
        # A card saved without such words has the name it was saved with.
        ({_AID: _CONSTANT, _LOANS: _DOLLARS}, False, "Difference in change in gross ODA"),
        *(
            (priced, True, "Difference in change in gross ODA")
            for priced in (
                {},
                {_AID: _DOLLARS},
                {_AID: _CONSTANT, _LOANS: _CONSTANT},
                {_AID: _EURO, _LOANS: _DOLLARS},
                {_AID: _CONSTANT, _GNI: _DOLLARS, _LOANS: _CONSTANT},
            )
        ),
    ],
)
def test_sides_that_differ_in_prices_alone_state_them(named, priced, led, name) -> None:
    """A growth has no unit of money, so only the name can say what prices it was taken in."""
    steps = [
        _step("g", "growth", "aid", operation="relative"),
        _step("h", "growth", "loans", operation="relative"),
        _step("d", "compare", "g", "h", operation="difference"),
    ]

    assert named(steps, priced=priced, led=led) == {_REF: name}


@pytest.mark.parametrize(
    "error",
    [
        PoolTimeoutError("busy"),
        StoredBytesMismatch(spec_id=_AID),
        pg8000.exceptions.DatabaseError("cancelled"),
    ],
)
def test_a_failed_read_costs_the_names_alone(named, monkeypatch, caplog, error) -> None:
    named([_DIVIDED])

    def fail(tx, version, also):
        raise error

    monkeypatch.setattr(variable_names, "_read_lineage", fail)
    version = _version(_OVER, {"aid": _AID})
    labels = plain_labels(
        {_REF: None, "A": "Aid"},
        version=version,
        datasets=_STORE,
        enrichment=_Labels(),
        deadline=None,
    )
    assert labels == {_REF: CALCULATED}
    assert version.version_id in caplog.text


def test_a_failed_read_of_the_graph_fails_a_build_and_costs_a_reader_only_its_names(named) -> None:
    class Unread:
        def lookup(self, refs, *, deadline=None):
            raise GraphReadError("down")

    named([_FRANCE, _GERMANY, _step("d", "compare", "FRA", "DEU", operation="difference")])
    held, _ = variable_names._read_lineage(None, None, also=())
    version = _version(_OVER, {"aid": _AID, "gni": _GNI, "many": _MANY, "loans": _LOANS})
    reads = {"datasets": _STORE, "enrichment": Unread(), "deadline": None}
    # The code index names the two providers without the graph.
    names = {_REF: "Gross ODA, France minus Germany"}
    assert plain_labels({_REF: None}, version=version, **reads) == names
    top = held[_cv(_OVER)]
    lineage = stored_lineage(_STORE, deadline=None)
    # A build reads the labels before it computes its rows, and fails where a name needs one.
    unread = labels_under(top, lineage=lineage, enrichment=Unread(), deadline=None)
    with pytest.raises(GraphReadError):
        written_labels({_REF: None}, version=top, lineage=lineage, enrichment=unread, deadline=None)


def test_a_build_reads_the_name_of_every_member_that_a_sum_leaves_out(named) -> None:
    # A text can name any of them, such as one with core contributions, wherever it is in the list.
    members = [f"country/X{number:02}" for number in range(12)]
    out = [{"column": "provider", "values": members}]
    named([_step("rest", "aggregate", "aid", by="recipient", leave_out=out)])
    held, _ = variable_names._read_lineage(None, None, also=())
    lineage = stored_lineage(_STORE, deadline=None)

    labels = labels_under(
        held[_cv(_OVER)],
        lineage=lineage,
        enrichment=_Named({ref: f"Name {ref}" for ref in members}),
        deadline=None,
    )

    assert {ref for ref in members if ref in labels.fields} == {*members}


def test_the_names_of_a_build_rest_on_the_labels_read_before_it(named) -> None:
    class Counted(_Labels):
        read: ClassVar[list[list[str]]] = []

        def lookup(self, refs, *, deadline=None):
            self.read.append(list(refs))
            return super().lookup(refs, deadline=deadline)

    named([_FRANCE, _DIVIDED | {"input": "FRA", "of": "many"}])
    held, _ = variable_names._read_lineage(None, None, also=())
    top, lineage = held[_cv(_OVER)], stored_lineage(_STORE, deadline=None)
    labels = labels_under(top, lineage=lineage, enrichment=Counted(), deadline=None)
    before = len(Counted.read)
    reads = {"lineage": lineage, "deadline": None}

    names = written_labels({_REF: None}, version=top, enrichment=labels, **reads)
    words = calculation_words(top, enrichment=labels, **reads)

    assert before == len(Counted.read) == 1
    assert names == written_labels({_REF: None}, version=top, enrichment=_Labels(), **reads)
    assert words == calculation_words(top, enrichment=_Labels(), **reads)


def test_an_id_with_a_full_stop_in_its_variable_is_replaced_whole() -> None:
    ref = f"{_AID}.sdg/SH_STA_MORT.SEX--F"
    assert with_names([{"label": f"{ref}, Kenya"}], {ref: "Deaths"}) == [{"label": "Deaths, Kenya"}]


_ID = re.compile(r"(?:ops|spec|cv|mv)_[0-9a-f]")


@pytest.mark.parametrize(
    "steps, ref, name",
    [
        ([_DIVIDED], _REF, "Gross ODA as a share of gross national income"),
        (
            [_step("d", "compare", "gni", "aid", operation="difference")],
            _REF,
            "Gross national income minus gross ODA",
        ),
        ([_SUM], _AID, "Gross ODA"),
        # No step of the version writes an id, and no dataset under it has the one it names.
        ([_SUM], _REF, CALCULATED),
        ([_SUM], "spec_" + "f" * 32, CALCULATED),
    ],
    ids=["share", "difference", "sum", "unknown-step", "unknown-dataset"],
)
def test_no_label_shows_the_id_of_a_calculation(named, steps, ref, name) -> None:
    labels = named(steps, (ref,))
    assert labels == {ref: name}
    unit = f'{{"numerator":{{"stat_var":"dcid:{ref}"}}}}'

    shown = with_names([{"label": f"{ref}, Kenya", "unit": unit, "value": 1}], labels)

    assert shown[0]["label"] == f"{name}, Kenya"
    assert json.loads(shown[0]["unit"]) == {"numerator": {"stat_var": name}}
    assert shown[0]["value"] == 1
    assert not _ID.search(json.dumps(shown))


def test_a_reader_has_the_names_that_the_version_records() -> None:
    names = {_REF: "Aid per person", "A": "Rank by aid", "code/health": "Health, alone"}
    version = _version(_OVER, {"aid": _AID}, build=BuildFacts(names=names))
    unit = f'{{"numerator":{{"stat_var":"dcid:{_OTHER}"}}}}'

    read = variable_labels(
        (_REF, "A", "B"), codes=("code/health", "code/x"), version=version, units=(unit,)
    )

    assert read == {**names, _OTHER: CALCULATED}
    assert variable_labels((_REF, "A"), version=None) == {_REF: CALCULATED}


def test_a_unit_names_a_step_only_where_it_is_surely_the_one(named) -> None:
    per = _step("per", "share", "each", "gni", operation="quotient")
    unit = f'{{"numerator":{{"stat_var":"dcid:{_OTHER}"}}}}'
    share = "Gross ODA as a share of gross national income"
    result = f"{share} per gross national income"

    assert named([_DIVIDED, per], units=(unit,)) == {_REF: result, _OTHER: CALCULATED}
    ids = {_REF: "per", _OTHER: "each"}
    assert named([_DIVIDED, per], units=(unit,), written=ids) == {_REF: result, _OTHER: share}


def test_a_quoted_name_leaves_the_text_of_a_unit_readable() -> None:
    unit = f'{{"numerator":{{"stat_var":"dcid:{_REF}"}}}}'
    name = 'Aid "in kind"'

    [entry] = with_names([{"label": _REF, "unit": unit}], {_REF: name})

    assert entry["label"] == name
    assert json.loads(entry["unit"]) == {"numerator": {"stat_var": name}}
