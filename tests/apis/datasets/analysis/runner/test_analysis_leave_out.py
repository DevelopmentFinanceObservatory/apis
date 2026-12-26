"""A sum that leaves members out (`leave_out`) through the analysis runner: what each name
covers in the frames read, the refusals, the stored method text, and the stored recipe computed
again."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
from dfo_frame_grammar import Frame

from dfo_analysis_engine.refusal import AnalysisRefused
from dfo_apis.datasets.analysis.recipes.root_options import DatasetRoot
from dfo_apis.datasets.analysis.runner.answers import (
    prepare_analysis,
    run_analysis,
    run_prepared,
    stored_answer,
)
from dfo_apis.datasets.analysis.runner.computing import plan_roots
from dfo_apis.datasets.analysis.runner.covering import left_out_covers, moved_roots
from dfo_apis.datasets.analysis.runner.planning import PlannedRoot
from dfo_apis.datasets.analysis.runner.requests import AnalysisBounds, AnalysisRequest
from dfo_apis.datasets.analysis.runner.verification import verify_analysis
from dfo_apis.datasets.doors.computed.analysis import AnalysisReady
from dfo_data_tools.description.text.steps_text import describe_steps, name_computed
from dfo_data_tools.description.words.vocabulary import build_vocabulary
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import MeasureIndex, PartyClass, PartyRow
from dfo_data_tools.materialise.frames.frame_build import build_frame
from dfo_data_tools.platform.vocabulary.roles import FlowFamily
from tests.apis.datasets._analysis_doubles import AID, AID_V1, AID_V2, Stores, dataset, source, step
from tests.apis.datasets._description_doubles import read_record
from tests.data_tools.indexes.code_index.support import INDEX_FIXTURE, load_index

_IATI = "dataset/InternationalAidTransparencyInitiative"
_CRS = "provenance/OECDCreditorReportingSystem"
_DAC2A = "provenance/OECDDAC2A"
_DAC1 = "provenance/OECDDAC1"
_AGENCY = "financingExtender"
_DONOR = "financingProvider"
_SECTOR = "stat_var_crsPurpose"
_IDA = "InternationalDevelopmentAssociation"
_IBRD = "InternationalBankForReconstructionAndDevelopment"
_UNICEF = "UnitedNationsChildrensFund"
_AID_TYPE = "stat_var_dac1AidType"
_LABELS = {
    AID: "Net ODA",
    "country/GBR": "United Kingdom",
    "country/USA": "United States",
    "GroupOfSeven": "Group of Seven",
    "DACAfrica": "Africa",
}


def _index(*, bodies: tuple[str, ...], **classes: PartyClass) -> CodeIndex:
    """The recorded index, with `bodies` below the United Kingdom that publish on IATI, and each
    country of `classes`, by its code, in the class given."""
    held = load_index(INDEX_FIXTURE)
    parties = {
        **held.parties,
        **{
            (dcid := f"country/{code}"): replace(held.parties[dcid], party_class=of_class)
            for code, of_class in classes.items()
        },
    }
    below = tuple(
        PartyRow(
            dcid=dcid,
            kind="party",
            party_class="official",
            published=((_IATI, "origin"),),
            parent="country/GBR",
        )
        for dcid in bodies
    )
    return CodeIndex(
        stamp=held.stamp,
        declarations=tuple(held.declarations.values()),
        codes=held.codes,
        statvars=(),
        parties=(*parties.values(), *below),
    )


_INDEX = _index(bodies=("UKOfficeA", "UKOfficeB"))


def _flows(role: str, *rows: tuple[str, str, float], residuals: tuple[str, ...] = ()) -> Frame:
    """A frame of `(party, year, value)` rows with each party's kind, class and whole cell."""

    def cells(party: str) -> dict[str, str]:
        row = _INDEX.parties.get(party)
        return {
            f"{role}_party_kind": "party" if row is None else row.kind,
            f"{role}_party_class": (row and row.party_class) or "untyped",
            f"{role}_party_whole": "true" if row is not None and row.whole else "false",
        }

    return build_frame(
        role_keys=[role, *(f"{role}_party_{cell}" for cell in ("kind", "class", "whole"))],
        rows=[
            {
                "stat_var": "dcid:X",
                role: party,
                **cells(party),
                "time_period": year,
                "value": value,
                "unit": "USDollar",
            }
            for party, year, value in rows
        ],
    )


def _codes(column: str, *rows: tuple[str, str, float]) -> Frame:
    return build_frame(
        role_keys=[column],
        rows=[
            {
                "stat_var": "dcid:X",
                column: code,
                "time_period": year,
                "value": value,
                "unit": "USDollar",
            }
            for code, year, value in rows
        ],
    )


def _sum(data: object, *entries: tuple[str, list[str]]) -> dict:
    return step(
        "aggregate",
        data,
        aggregation="sum",
        group_by=["time_period"],
        leave_out=[{"column": column, "values": values} for column, values in entries],
    )


def _listed(tree: dict, column: str) -> dict:
    """`tree`, a sum, listing the members of `column` too."""
    arguments = tree["arguments"]
    return {**tree, "arguments": {**arguments, "group_by": [column, *arguments["group_by"]]}}


def _pooling(tree: dict) -> dict:
    return step("aggregate", tree, aggregation="sum", group_by=["time_period"])


def _reading(
    stores: Stores, frame: Frame, dataset_read: str, index: CodeIndex, *, bilateral: bool = True
) -> Any:
    return source(
        stores,
        frames={(AID, AID_V1): frame, (AID, AID_V2): frame},
        newest={AID: AID_V2},
        code_index=index,
        datasets={AID: (dataset_read,)},
        newest_years={AID: 2025},
        families={AID: "aid"},
        bilateral_flows_alone=bilateral,
    )


def _run(
    stores: Stores,
    tree: dict,
    frame: Frame,
    dataset_read: str,
    *,
    index: CodeIndex = _INDEX,
    bilateral: bool = True,
    **request: object,
) -> Any:
    return run_analysis(
        AnalysisRequest.model_validate({"tree": tree, **request}),
        source=_reading(stores, frame, dataset_read, index, bilateral=bilateral),
        stores=stores.analysis(),
    )


def _values(stores: Stores, result: Any) -> dict[str, float]:
    from tests.apis.datasets.analysis.runner.test_analysis import _stored_frame_of

    table = _stored_frame_of(stores, result.evaluation.ref).table
    periods, values = table.column("time_period"), table.column("value")
    return dict(zip(periods.to_pylist(), values.to_pylist(), strict=True))


def _left_out_messages(body: dict[str, Any]) -> list[str]:
    """The messages of the served `leave_out_notes` warnings of an answer's `body`."""
    ready = AnalysisReady.model_validate(body)
    return [one.message for one in ready.warnings if one.code == "leave_out_notes"]


def _described(stores: Stores, result: Any) -> tuple[str, str | None]:
    """The method text of the sum's stored step, and the name its steps give the result."""
    ref = result.evaluation.ref
    record = read_record(stores.store, subject_id=ref.spec_id, content_version=ref.content_version)
    assert record is not None and record.steps is not None
    vocabulary = build_vocabulary(
        index=_INDEX,
        measure_index=MeasureIndex(axes=(), values=(), partition_labels=()),
        labels=_LABELS,
        sources={},
        graph_generation=None,
        catalogue_build=None,
    )
    families: dict[str, FlowFamily] = {AID: "aid"}
    served = describe_steps(
        record.steps, vocabulary, grain=record.series.grain, families=families
    ).served
    assert served is not None
    return str(served[-1]["text"]), name_computed(record.steps, vocabulary, families=families)


_UK_ON_IATI = _flows(
    _AGENCY,
    ("country/GBR", "2023", 1.0),
    ("UKOfficeA", "2023", 2.0),
    ("UKOfficeB", "2024", 4.0),
    ("country/FRA", "2023", 8.0),
    ("country/FRA", "2024", 16.0),
    ("country/FRA", "2025", 32.0),
)
_HEALTH_ON_CRS = _codes(
    _SECTOR,
    ("CRSPurposeCode120", "2024", 1.0),
    ("CRSPurposeCode12220", "2024", 2.0),
    ("CRSPurposeCode110", "2024", 4.0),
)


@pytest.mark.parametrize(
    ("frame", "read", "column", "name", "sums", "named", "stated"),
    [
        pytest.param(
            _UK_ON_IATI,
            _IATI,
            "origin",
            "dcid:country/GBR",
            {"2023": 8.0, "2024": 16.0, "2025": 32.0},
            "net ODA from providers other than United Kingdom",
            [
                "leaving out United Kingdom",
                "figures under 3 names",
                "In 1 year the sum covers",
            ],
            id="a-donor-with-its-agencies",
        ),
        pytest.param(
            _flows(
                _DONOR,
                ("country/USA", "2023", 1.0),
                ("country/USA", "2024", 2.0),
                ("country/GBR", "2023", 4.0),
                (_UNICEF, "2024", 8.0),
            ),
            _CRS,
            "origin",
            "country/USA",
            {"2023": 4.0, "2024": 8.0},
            "net ODA from providers other than United States",
            ["leaving out United States", "Core contributions"],
            id="a-donor-under-its-own-name",
        ),
        *(
            pytest.param(
                _HEALTH_ON_CRS,
                _CRS,
                column,
                name,
                {"2024": 4.0},
                "net ODA excluding health",
                ["leaving out health", "figures under 2 names"],
                id=f"a-sector-with-its-sub-sectors-{name}",
            )
            for column, name in (("crsPurpose", "health"), (_SECTOR, "120"))
        ),
        pytest.param(
            _flows(
                _DONOR,
                ("country/GBR", "2024", 1.0),
                ("country/NLD", "2024", 2.0),
                ("GroupOfSeven", "2024", 1.0),
                ("DACPrivateDonors", "2024", 4.0),
            ),
            _DAC2A,
            "origin",
            "GroupOfSeven",
            {"2024": 6.0},
            "net ODA from providers other than Group of Seven",
            ["current members in every year", "figures under 1 name in"],
            id="a-group-by-its-members-beside-a-private-total",
        ),
        pytest.param(
            _flows(
                _DONOR,
                ("country/GBR", "2018/2022", 1.0),
                ("country/NLD", "2018/2022", 2.0),
            ),
            _DAC2A,
            "origin",
            "GroupOfSeven",
            {"2018/2022": 2.0},
            "net ODA from providers other than Group of Seven",
            ["current members in every year"],
            id="a-group-over-one-span-of-years",
        ),
        pytest.param(
            _flows(
                "financingRecipient",
                ("country/KEN", "2024", 1.0),
                ("DACAfricaUnallocated", "2024", 2.0),
                ("country/IND", "2024", 4.0),
                ("DACAsiaUnallocated", "2024", 8.0),
                ("DACAfrica", "2024", 3.0),
                ("DACAsia", "2024", 12.0),
            ),
            _DAC2A,
            "destination",
            "DACAfrica",
            {"2024": 12.0},
            "net ODA to recipients other than Africa",
            ["1 unallocated amount, which may include"],
            id="a-region-beside-another-regions-total",
        ),
    ],
)
def test_a_sum_leaves_out_what_the_name_covers_and_its_recipe_computes_it_again(
    frame: Frame,
    read: str,
    column: str,
    name: str,
    sums: dict[str, float],
    named: str,
    stated: list[str],
) -> None:
    stores = Stores()

    result = _run(stores, _sum(dataset(AID, AID_V1), (column, [name])), frame, read)

    assert _values(stores, result) == sums
    text, name_of_result = _described(stores, result)
    assert name_of_result == named
    assert [words for words in stated if words not in text] == []

    # The answer states the notes of the method text after naming who is left out.
    (message,) = _left_out_messages(result.body())
    subject, notes = message.split(". ", 1)
    assert subject.startswith("Left out of this sum: ")
    assert notes and text.endswith(f". {notes}")

    ref = result.evaluation.ref
    stored = stores.recipe_store.read_recipe(
        spec_id=ref.spec_id, content_version=ref.content_version
    )
    assert stored is not None
    # The recipe names what the caller named, once.
    parameters: Any = stored.body["tree"]["op_spec"]["parameters"]  # ty: ignore[not-subscriptable]
    ((entry,),) = (parameters["leave_out"],)
    assert len(entry["values"]) == 1
    # Computed again in stores that hold only its recipe, so no stored answer is read.
    again = Stores()
    again.recipe_store = stores.recipe_store
    replayed = _run(again, dataset(ref.spec_id, ref.content_version), frame, read)
    assert replayed.evaluation.ref == ref
    assert replayed.output_digest == result.output_digest
    assert replayed.body()["warnings"] == result.body()["warnings"]


@pytest.mark.parametrize("group_by", ["origin", _DONOR])
@pytest.mark.parametrize(
    ("name", "listed"),
    [
        ("country/USA", {_IDA, "country/FRA", "country/KOR", "DACCountriesTotal"}),
        ("groups/OECD.DAC", {_IDA}),
    ],
)
def test_a_list_leaves_out_a_member_or_a_group_with_its_total_and_notes_no_gap(
    group_by: str, name: str, listed: set[str]
) -> None:
    """A request names the column by its axis or its own name, in either place. The multilateral
    is listed with its own figure, which holds no one else's."""
    frame = _flows(
        _DONOR,
        ("country/USA", "2023", 1.0),
        ("country/FRA", "2024", 2.0),
        ("country/KOR", "2024", 2.0),
        ("DACCountriesTotal", "2024", 5.0),
        (_IDA, "2024", 8.0),
    )
    tree = _sum(dataset(AID, AID_V1), ("origin", [name]))
    tree["arguments"]["group_by"] = [group_by, "time_period"]
    stores = Stores()

    result = _run(stores, tree, frame, _CRS)

    from tests.apis.datasets.analysis.runner.test_analysis import _stored_frame_of

    table = _stored_frame_of(stores, result.evaluation.ref).table
    assert set(table.column(_DONOR).to_pylist()) == listed
    notes = " ".join(_left_out_messages(result.body()))
    for words in ("Core contributions", "has no figures", "no row"):
        assert words not in notes


_STAY = (
    "Core contributions to multilateral organisations from what was left out stay in those "
    "organisations' figures."
)


@pytest.mark.parametrize(
    ("providers", "left_out", "bilateral", "message"),
    [
        pytest.param([_IDA, "country/USA"], [_IDA], True, None, id="a-multilateral-left-out"),
        pytest.param(
            [_IDA, "country/USA"],
            ["country/USA"],
            True,
            f"Left out of this sum: United States. {_STAY}",
            id="a-country-beside-a-multilateral",
        ),
        pytest.param(
            ["country/FRA", "country/USA"],
            ["country/USA"],
            True,
            None,
            id="a-country-among-countries",
        ),
        pytest.param(
            ["unlisted", "country/USA"], ["country/USA"], True, None, id="a-provider-of-no-kind"
        ),
        pytest.param(
            [_IDA, "country/USA"],
            ["country/USA"],
            False,
            None,
            id="a-total-counting-core-contributions",
        ),
        pytest.param(
            [_IDA, "country/USA", "country/GBR"],
            ["GroupOfSeven"],
            True,
            f"Left out of this sum: Group of Seven. {_STAY} The group left out goes by current "
            "members in every year. What is left out has figures under 2 names in the data, "
            "counting the bodies, codes and members below those named.",
            id="a-group-of-countries",
        ),
        pytest.param(
            [_IDA, _UNICEF, "country/USA"],
            [_IDA, "country/USA"],
            True,
            "Left out of this sum: International Development Association and United States. Core "
            "contributions to multilateral organisations stay in those organisations' figures "
            "for these of the members left out: United States.",
            id="a-country-and-a-multilateral",
        ),
        pytest.param(
            [_IDA, "country/USA"],
            [_IBRD, _IDA],
            True,
            "Left out of this sum: International Bank for Reconstruction and Development and "
            "International Development Association. The data read here has no figures under the "
            "name International Bank for Reconstruction and Development.",
            id="a-name-with-no-row",
        ),
    ],
)
def test_core_contributions_are_noted_where_a_countrys_stay_in_a_multilaterals_figures(
    providers: list[str], left_out: list[str], bilateral: bool, message: str | None
) -> None:
    frame = _flows(_DONOR, *((provider, "2024", 1.0) for provider in providers))
    stores = Stores()
    tree = _sum(dataset(AID, AID_V1), ("origin", left_out))

    result = _run(stores, tree, frame, _CRS, bilateral=bilateral)

    assert _left_out_messages(result.body()) == ([] if message is None else [message])


@pytest.mark.parametrize("latest", [True, "stored"])
def test_a_changed_coverage_gives_a_new_id_and_a_stored_recipe_takes_it_with_new_data(
    latest: object,
) -> None:
    """One request over two code indexes is two frames under two ids. The first one's recipe
    sums what it first summed over the versions it names, and takes the index's coverage over a
    newer version or where the request has stored steps follow the tree. Both recipes share the
    normal form a card is drawn by."""
    stores, tree = Stores(), _sum(dataset(AID, AID_V1), ("origin", ["country/GBR"]))
    changed = _index(bodies=("UKOfficeA",))
    whole_uk = {"2023": 8.0, "2024": 16.0, "2025": 32.0}
    part_uk = {"2023": 8.0, "2024": 20.0, "2025": 32.0}

    first = _run(stores, tree, _UK_ON_IATI, _IATI)
    second = _run(stores, tree, _UK_ON_IATI, _IATI, index=changed)

    assert (_values(stores, first), _values(stores, second)) == (whole_uk, part_uk)
    ref = first.evaluation.ref
    assert second.evaluation.ref.spec_id != ref.spec_id

    held = dataset(ref.spec_id, ref.content_version)
    # In stores that hold only the recipes, so no stored answer is read.
    again = Stores()
    again.recipe_store = stores.recipe_store
    replayed = _run(again, held, _UK_ON_IATI, _IATI, index=changed)
    assert (replayed.evaluation.ref, _values(again, replayed)) == (ref, whole_uk)
    newest = _run(stores, held, _UK_ON_IATI, _IATI, index=changed, latest=latest)
    asked = _run(
        Stores(),
        _sum(dataset(AID, AID_V2), ("origin", ["country/GBR"])),
        _UK_ON_IATI,
        _IATI,
        index=changed,
    )
    assert (newest.evaluation.ref, _values(stores, newest)) == (asked.evaluation.ref, part_uk)
    assert newest.recipe["normal_form_hash"] == first.recipe["normal_form_hash"]
    followed = _run(stores, held, _UK_ON_IATI, _IATI, index=changed, rolling="tree")
    assert (followed.evaluation.ref, _values(stores, followed)) == (
        second.evaluation.ref,
        part_uk,
    )
    checked = verify_analysis(
        AnalysisRequest.model_validate({"tree": held, "verify": True}),
        source=_reading(stores, _UK_ON_IATI, _IATI, changed),
        stores=stores.analysis(),
    )
    assert checked.outcome == "same"


def test_a_stored_comparison_with_one_new_version_covers_a_member_alike_on_both_sides() -> None:
    """An agency listed under the United Kingdom since goes with it in both sums, or in neither."""
    other, other_v1 = "spec_" + "d" * 32, "cv_" + "4" * 32
    before = _index(bodies=("UKOfficeA",))
    stores, again = Stores(), Stores()

    def reading(held: Stores, index: CodeIndex) -> Any:
        read = _reading(held, _UK_ON_IATI, _IATI, index)
        read.frames[(other, other_v1)] = _UK_ON_IATI
        read.newest[other] = other_v1
        read.datasets[other] = (_IATI,)
        read.families[other] = "aid"
        return read

    def run(held: Stores, tree: dict, index: CodeIndex, **request: object) -> Any:
        return run_analysis(
            AnalysisRequest.model_validate({"tree": tree, **request}),
            source=reading(held, index),
            stores=held.analysis(),
        )

    def compared(version: str) -> dict:
        sums = (
            _sum(dataset(*root), ("origin", ["country/GBR"]))
            for root in ((AID, version), (other, other_v1))
        )
        return step("compare", *sums, on=[])

    stored = run(stores, compared(AID_V1), before).evaluation.ref
    again.recipe_store = stores.recipe_store
    held = dataset(stored.spec_id, stored.content_version)

    unmoved = run(again, held, _INDEX)
    moved = run(stores, held, _INDEX, latest=True)

    assert unmoved.evaluation.ref == stored
    assert moved.evaluation.ref == run(Stores(), compared(AID_V2), _INDEX).evaluation.ref


def test_a_relabelled_code_moves_no_stored_sum_over_label_cells() -> None:
    """A frame of the `axis_label` render format has labels as cells, which the index of the day
    no longer matches once a code is relabelled, so a stored sum goes by those it hashed."""
    codes = ("CRSPurposeCode120", "CRSPurposeCode12220", "CRSPurposeCode110")
    rows = {code: _INDEX.code_by_dcid(code) for code in codes}
    frame = _codes(
        _SECTOR,
        *(
            (row.label, "2024", value)
            for row, value in zip(rows.values(), (1.0, 2.0, 4.0), strict=True)
            if row is not None
        ),
    )
    relabelled = CodeIndex(
        stamp=_INDEX.stamp,
        declarations=tuple(_INDEX.declarations.values()),
        codes=tuple(
            replace(row, label="Clinics and wards") if row.dcid == "CRSPurposeCode12220" else row
            for row in _INDEX.codes
        ),
        statvars=(),
        parties=tuple(_INDEX.parties.values()),
    )
    stores, again = Stores(), Stores()
    tree = _sum(dataset(AID, AID_V1), ("crsPurpose", ["120"]))
    first = _run(stores, tree, frame, _CRS)
    again.recipe_store = stores.recipe_store
    held = dataset(first.evaluation.ref.spec_id, first.evaluation.ref.content_version)

    replayed = _run(again, held, frame, _CRS, index=relabelled)
    asked = _run(Stores(), tree, frame, _CRS, index=relabelled)

    assert (replayed.evaluation.ref, _values(again, replayed)) == (
        first.evaluation.ref,
        {"2024": 4.0},
    )
    assert asked.output_digest != first.output_digest


@pytest.mark.parametrize("pooled", [False, True], ids=["one-sum", "a-sum-of-a-list"])
def test_a_stored_sum_is_not_refused_when_a_total_may_come_to_hold_its_member(
    pooled: bool,
) -> None:
    """Which totals may hold a member decides refusals alone, so it changes no id: a new request
    refuses, the stored recipe computes, and one that takes today's coverage is checked."""
    tree = _sum(dataset(AID, AID_V1), ("origin", ["GroupOfSeven"]))
    if pooled:
        tree = _pooling(_listed(tree, "origin"))
    frame = _flows(
        _DONOR,
        ("country/GBR", "2024", 1.0),
        ("country/NLD", "2024", 2.0),
        ("DACPrivateDonors", "2024", 4.0),
    )
    changed = _index(bodies=(), USA="private")
    stores, again = Stores(), Stores()
    first = _run(stores, tree, frame, _DAC2A)
    again.recipe_store = stores.recipe_store
    held = dataset(first.evaluation.ref.spec_id, first.evaluation.ref.content_version)

    replayed = _run(again, held, frame, _DAC2A, index=changed)

    assert replayed.evaluation.ref == first.evaluation.ref
    for refused_tree, request in (
        (tree, {}),
        (held, {"latest": True}),
        (held, {"latest": "stored"}),
        (held, {"rolling": "tree"}),
    ):
        with pytest.raises(AnalysisRefused) as refused:
            _run(again, refused_tree, frame, _DAC2A, index=changed, **request)
        assert refused.value.code == "left_out_member_held"


@pytest.mark.parametrize(
    ("left_out", "start_only"),
    [
        (None, {"count": 1, "amount": 1528.8, "largest": [("GAVI", 1528.8)]}),
        ("GAVI", {"count": 0, "amount": 0, "largest": []}),
    ],
)
def test_the_answer_states_the_donors_with_a_figure_in_one_of_the_years_compared(
    left_out: str | None, start_only: dict[str, Any]
) -> None:
    """The change is asked over the sum, and again over the sum as a stored derived frame."""
    frame = _flows(
        _DONOR,
        ("GAVI", "2024", 1528.8),
        ("country/GBR", "2025", 20.0),
        ("country/FRA", "2024", 9000.0),
        ("country/FRA", "2025", 5400.0),
    )
    stores = Stores()
    data = dataset(AID, AID_V1)
    total = _sum(data, *([("origin", [left_out])] if left_out else []))
    if left_out is None:
        del total["arguments"]["leave_out"]
    held = _run(stores, total, frame, _CRS).evaluation.ref

    for read in (total, dataset(held.spec_id, held.content_version)):
        change = step(
            "growth",
            read,
            window_start="2024",
            window_end="2025",
            entity_by=[],
            change="absolute",
        )
        body = _run(stores, change, frame, _CRS).body()
        assert len(_left_out_messages(body)) == (0 if left_out is None else 1)
        ready = AnalysisReady.model_validate(body).model_dump(mode="json")

        assert ready["one_year_members"] == [
            {
                "frame": held.model_dump(),
                "window_start": "2024",
                "window_end": "2025",
                "end_is_latest": True,
                "roots": [dataset(AID, AID_V1)],
                "role": _DONOR,
                "groups_compared": 1,
                "unit": "USDollar",
                "groups": [
                    {
                        "key": {},
                        "value_start": 9000.0 if left_out else 10528.8,
                        "value_end": 5420.0,
                        "start_only": {
                            **start_only,
                            "largest": [
                                {"member": member, "amount": amount}
                                for member, amount in start_only["largest"]
                            ],
                        },
                        "end_only": {
                            "count": 1,
                            "amount": 20.0,
                            "largest": [{"member": "country/GBR", "amount": 20.0}],
                        },
                    }
                ],
                "groups_omitted": 0,
            }
        ]
    assert "one_year_members" not in _run(stores, total, frame, _CRS).body()


def test_an_answer_is_not_served_once_its_datasets_report_another_year() -> None:
    """Another request that computes the same frame writes its facts record again under the new
    release's stamp, which leaves the first request's answer standing on that record."""
    frame = _flows(_DONOR, ("GAVI", "2024", 1.0), (_IDA, "2024", 2.0), (_IDA, "2025", 4.0))
    stores = Stores()
    reading = _reading(stores, frame, _CRS, _INDEX)

    def prepared(total: dict) -> Any:
        change = step(
            "growth",
            total,
            window_start="2024",
            window_end="2025",
            entity_by=[],
            change="absolute",
        )
        return prepare_analysis(AnalysisRequest.model_validate({"tree": change}), source=reading)

    total = _sum(dataset(AID, AID_V1))
    respelled = {**total, "arguments": {**total["arguments"], "allow_sparse_breakdowns": False}}
    held = stores.analysis()
    first = run_prepared(prepared(total), source=reading, stores=held)
    assert stored_answer(prepared(total), stores=held) is not None

    reading.newest_years[AID] = 2026
    released = replace(held, facts_stamp="a-later-release")
    again = run_prepared(prepared(respelled), source=reading, stores=released)

    assert again.evaluation.ref == first.evaluation.ref
    assert stored_answer(prepared(total), stores=released) is None
    (entry,) = again.body()["one_year_members"]
    assert entry["end_is_latest"] is False


def test_a_request_may_not_state_what_a_name_covers() -> None:
    tree = _sum(dataset(AID, AID_V1), ("origin", ["country/GBR"]))
    tree["arguments"]["leave_out"][0]["covered"] = {"country/GBR": {"refs": []}}

    with pytest.raises(AnalysisRefused) as refused:
        _run(Stores(), tree, _UK_ON_IATI, _IATI)

    assert refused.value.code == "op_spec_invalid"


@pytest.mark.parametrize(
    ("frame", "read", "column", "name", "code", "fix"),
    [
        pytest.param(
            _flows(_DONOR, ("DACOfficialDonors", "2024", 1.0)),
            _DAC2A,
            "origin",
            "country/GBR",
            "left_out_member_absent",
            {"column": _DONOR, "member": "country/GBR"},
            id="a-total-alone",
        ),
        pytest.param(
            _flows(_DONOR, ("WorldBankGroup", "2024", 1.0), ("country/GBR", "2024", 1.0)),
            _DAC2A,
            "origin",
            "WorldBankGroup",
            "left_out_group_without_members",
            {"column": _DONOR, "member": "WorldBankGroup", "group": "WorldBankGroup"},
            id="a-group-with-no-declared-members",
        ),
        pytest.param(
            _codes(_AID_TYPE, ("DAC1AidType1010", "2024", 3.0), ("DAC1AidType1015", "2024", 1.0)),
            _DAC1,
            "dac1AidType",
            "DAC1AidType1015",
            "left_out_member_held",
            {
                "column": _AID_TYPE,
                "member": "DAC1AidType1015",
                "held_by": ["DAC1AidType1010"],
            },
            id="a-code-inside-its-parents-row",
        ),
    ],
)
def test_a_sum_that_may_still_include_the_member_is_refused(
    frame: Frame, read: str, column: str, name: str, code: str, fix: dict[str, object]
) -> None:
    with pytest.raises(AnalysisRefused) as refused:
        _run(Stores(), _sum(dataset(AID, AID_V1), (column, [name])), frame, read)

    assert refused.value.code == code
    assert fix.items() <= refused.value.refusal.fix.items()


@pytest.mark.parametrize(
    ("frame", "read", "column", "name", "held_by"),
    [
        pytest.param(
            _codes(_AID_TYPE, ("DAC1AidType1010", "2024", 3.0), ("DAC1AidType1015", "2024", 1.0)),
            _DAC1,
            "dac1AidType",
            "DAC1AidType1015",
            ["DAC1AidType1010"],
            id="a-parents-row",
        ),
        pytest.param(
            _flows(
                _DONOR,
                ("country/GBR", "2024", 1.0),
                ("DACOfficialDonors", "2024", 5.0),
            ),
            _DAC2A,
            "origin",
            "country/GBR",
            ["DACOfficialDonors"],
            id="a-total-left-alone",
        ),
        pytest.param(
            _flows(
                _DONOR,
                ("country/GBR", "2024", 1.0),
                ("country/FRA", "2024", 2.0),
                ("DACCountriesTotal", "2024", 5.0),
            ),
            _DAC2A,
            "origin",
            "country/GBR",
            None,
            id="a-total-the-sum-drops-beside-a-member",
        ),
    ],
)
@pytest.mark.parametrize("between", ["nothing", "filter", "sum_of"])
def test_a_list_without_a_member_is_pooled_only_where_no_row_may_include_it(
    frame: Frame, read: str, column: str, name: str, held_by: list[str] | None, between: str
) -> None:
    """The list stands with the row that includes the member. A later sum across the column
    does not, whichever steps come between."""
    tree = _listed(_sum(dataset(AID, AID_V1), (column, [name])), column)
    _run(Stores(), tree, frame, read)
    if between == "filter":
        predicate = {"kind": "category_match", "column": "time_period", "values": ["2024"]}
        tree = step("filter", tree, predicates=[predicate])
    elif between == "sum_of":
        tree = step("sum_of", tree, tree, on=[column])

    if held_by is None:
        _run(Stores(), _pooling(tree), frame, read)
        return
    with pytest.raises(AnalysisRefused) as refused:
        _run(Stores(), _pooling(tree), frame, read)
    assert refused.value.code == "left_out_member_held"
    assert {"member": name, "held_by": held_by}.items() <= refused.value.refusal.fix.items()


def test_a_name_with_no_figures_in_one_column_is_noted_under_that_column() -> None:
    """The United States gives in the data read and receives nothing. A step stored with the name
    alone states no column."""
    roles = (_DONOR, "financingRecipient")
    cells = {"kind": "party", "class": "official", "whole": "false"}
    described = {f"{role}_party_{cell}": value for role in roles for cell, value in cells.items()}
    frame = build_frame(
        role_keys=[*roles, *described],
        rows=[
            {
                "stat_var": "dcid:X",
                _DONOR: donor,
                "financingRecipient": "country/KEN",
                **described,
                "time_period": "2024",
                "value": 1.0,
                "unit": "USDollar",
            }
            for donor in ("country/USA", "country/FRA")
        ],
    )
    names = ["country/USA"]
    tree = _sum(dataset(AID, AID_V1), ("origin", names), ("destination", names))

    (message,) = _left_out_messages(_run(Stores(), tree, frame, _CRS).body())

    assert "The data read here has no figures under the recipient name United States." in message


def test_equal_sums_without_other_bodies_are_two_replays_of_one_normal_form() -> None:
    """The United Kingdom's two offices give the same amount, so which one its name covers moves
    no number. A frame still states what it left out."""
    frame = _flows(
        _AGENCY,
        ("UKOfficeA", "2024", 5.0),
        ("UKOfficeB", "2024", 5.0),
        ("country/FRA", "2024", 1.0),
    )
    stores, tree = Stores(), _sum(dataset(AID, AID_V1), ("origin", ["country/GBR"]))

    first, second = (
        _run(stores, tree, frame, _IATI, index=_index(bodies=(body,)))
        for body in ("UKOfficeA", "UKOfficeB")
    )

    assert first.output_digest == second.output_digest
    assert first.recipe["normal_form_hash"] == second.recipe["normal_form_hash"]
    for one in (first, second):
        replayed = stores.recipe_store.read_replay(replay_key=one.recipe["replay_key"])
        assert replayed is not None and replayed.spec_id == one.evaluation.ref.spec_id
    assert first.evaluation.ref.spec_id != second.evaluation.ref.spec_id


def _root(**record: object) -> Any:
    """The dataset root of the runner's doubles, whose record also has `record`."""
    tree = AnalysisRequest.model_validate({"tree": _sum(dataset(AID, AID_V1))}).tree
    resolved = source(Stores()).resolve(
        tree.inputs.data,  # ty: ignore[unresolved-attribute, invalid-argument-type]
        latest=False,
        trace_id=None,
    )
    return replace(resolved, record={**resolved.record, **record})


def _rolled_to(depth: int) -> Any:
    return _root(options={"groupby": {"levels": {"crsPurpose": depth}}})


@pytest.mark.parametrize(
    ("roots", "code", "holders"),
    [
        ([], "CRSPurposeCode12220", []),
        ([1], "CRSPurposeCode12220", ["CRSPurposeCode120"]),
        ([2], "CRSPurposeCode12220", ["CRSPurposeCode122"]),
        ([1, 2], "CRSPurposeCode12220", ["CRSPurposeCode120", "CRSPurposeCode122"]),
        ([1], "CRSPurposeCode120", []),
        ([2], "CRSPurposeCode122", []),
    ],
)
def test_a_code_is_held_by_its_ancestor_at_each_depth_a_side_is_summed_up_to(
    roots: list[int], code: str, holders: list[str]
) -> None:
    """A read rolled up to a depth moves a code's amounts to its ancestor there alone, so a
    parent's row at another depth is apart from the code's."""
    read = [_root(), *(_rolled_to(depth) for depth in roots)]
    for_roots = left_out_covers(_INDEX, read)
    assert for_roots is not None

    held_by = for_roots(frozenset(range(len(read))))(_SECTOR, code).held_by

    codes = {one.dcid for one in _INDEX.codes if one.dcid in held_by}
    assert sorted(codes) == holders


@pytest.mark.parametrize(
    ("column", "name", "unlisted", "held_by"),
    [
        (_DONOR, "UKOfficeA", False, {"country/GBR"}),
        (_DONOR, "SomewhereUnlisted", True, set()),
        (_SECTOR, "NoSuchCode", True, set()),
        ("observationAbout", "country/KEN", False, set()),
        ("observationAbout", "SomewhereUnlisted", True, set()),
    ],
)
def test_a_name_may_be_a_groups_unless_the_index_lists_it_and_a_body_is_in_its_owners_row(
    column: str, name: str, unlisted: bool, held_by: set[str]
) -> None:
    """The CRS, which the root reads, lists no agency, so an agency's money is in its country's
    row."""
    for_roots = left_out_covers(_INDEX, [replace(_root(), datasets=(_CRS,))])
    assert for_roots is not None

    covered = for_roots(frozenset({0}))(column, name)

    assert (covered.unlisted, covered.held_by) == (unlisted, held_by)


def test_a_code_covers_no_unstated_code_it_names() -> None:
    for_roots = left_out_covers(_INDEX, [_root()])
    assert for_roots is not None
    covers = for_roots(frozenset({0}))

    health, unspecified = (
        covers(_SECTOR, code).unstated for code in ("CRSPurposeCode120", "CRSPurposeCode99810")
    )

    assert "CRSPurposeCode99810" in health
    assert "CRSPurposeCode99810" not in unspecified


def test_a_root_whose_recorded_stamp_differs_has_moved() -> None:
    """A change of party kinds keeps a dataset's `content_version` and moves its stamp."""
    read = _root(enrichment_stamp="b")
    named = DatasetRoot(spec_id=read.dataset.spec_id, content_version=read.dataset.content_version)

    moved = {
        stamps: moved_roots([PlannedRoot(root=named, recorded_stamps=frozenset(stamps))], [read])
        for stamps in ((), ("b",), ("a",), (None,))
    }

    assert moved == {(): set(), ("b",): set(), ("a",): {0}, (None,): {0}}


def test_a_new_holder_keys_the_request_anew_and_a_sum_without_members_keeps_its_key() -> None:
    """An answer stored before a total came to hold the member is not served after it."""
    frame = _flows(
        _DONOR,
        ("country/GBR", "2024", 1.0),
        ("country/NLD", "2024", 2.0),
        ("DACPrivateDonors", "2024", 4.0),
    )
    changed = _index(bodies=(), USA="private")
    data = dataset(AID, AID_V1)

    def key(tree: dict, index: CodeIndex) -> str:
        return prepare_analysis(
            AnalysisRequest.model_validate({"tree": tree}),
            source=_reading(Stores(), frame, _DAC2A, index),
        ).key

    without = _sum(data, ("origin", ["GroupOfSeven"]))
    assert key(without, _INDEX) != key(without, changed)
    assert key(_sum(data), _INDEX) == key(_sum(data), changed)

    stores = Stores()
    _run(stores, without, frame, _DAC2A)
    with pytest.raises(AnalysisRefused) as refused:
        _run(stores, without, frame, _DAC2A, index=changed)
    assert refused.value.code == "left_out_member_held"


def test_a_new_holder_of_a_body_that_left_a_member_keys_the_request_anew() -> None:
    """A stored list went without an agency of the United Kingdom, which the index has since moved
    out, first under no one and then under France, whose row may then include it."""

    def moved_under(parent: str | None) -> CodeIndex:
        agency = PartyRow(dcid="UKOfficeA", kind="party", party_class="official", parent=parent)
        return CodeIndex(
            stamp=_INDEX.stamp,
            declarations=tuple(_INDEX.declarations.values()),
            codes=_INDEX.codes,
            statvars=(),
            parties=(*_index(bodies=()).parties.values(), agency),
        )

    frame = _flows(
        _AGENCY,
        ("country/GBR", "2024", 1.0),
        ("UKOfficeA", "2024", 2.0),
        ("country/FRA", "2024", 4.0),
    )
    stores = Stores()
    listed = _listed(_sum(dataset(AID, AID_V1), ("origin", ["country/GBR"])), "origin")
    ref = _run(stores, listed, frame, _IATI, index=_index(bodies=("UKOfficeA",))).evaluation.ref
    pooled = _pooling(dataset(ref.spec_id, ref.content_version))
    apart, under_france = (
        prepare_analysis(
            AnalysisRequest.model_validate({"tree": pooled}),
            source=_reading(stores, frame, _IATI, moved_under(parent)),
        ).key
        for parent in (None, "country/FRA")
    )

    assert apart != under_france
    assert _values(stores, _run(stores, pooled, frame, _IATI, index=moved_under(None))) == {
        "2024": 4.0
    }
    with pytest.raises(AnalysisRefused) as refused:
        _run(stores, pooled, frame, _IATI, index=moved_under("country/FRA"))
    assert refused.value.code == "left_out_member_held"


def test_a_code_named_with_its_dcid_prefix_is_the_code() -> None:
    stores = Stores()
    asked = [
        _run(
            stores,
            _sum(dataset(AID, AID_V1), (_SECTOR, [name])),
            _HEALTH_ON_CRS,
            _CRS,
        )
        for name in ("dcid:CRSPurposeCode120", "dcid:120", "health")
    ]

    assert len({one.evaluation.ref.spec_id for one in asked}) == 1


def test_a_left_out_axis_is_kept_apart_when_the_root_is_read() -> None:
    """The planner reads a root summed by the summable axes `leave_out` names."""
    tree = _sum(dataset(AID, AID_V1), ("crsPurpose", ["health"]), ("origin", ["country/GBR"]))

    _, roots = plan_roots(
        AnalysisRequest.model_validate({"tree": tree}),
        source=source(Stores(), code_index=_INDEX),
        bounds=AnalysisBounds(),
    )

    assert [planned.path_words for planned in roots] == [
        frozenset({"time_period", "crsPurpose", "origin"})
    ]
